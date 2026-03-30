// nlcodec — C++ unit tests

#include <gtest/gtest.h>
#include <nlcodec/bpe.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using namespace nlcodec;

// ─── UTF-8 ───────────────────────────────────────────────────────────────────

TEST(UTF8, AsciiChars) {
    std::vector<std::string> result;
    for (auto ch : utf8_chars("hello")) result.emplace_back(ch);
    ASSERT_EQ(result.size(), 5);
    EXPECT_EQ(result[0], "h");
    EXPECT_EQ(result[4], "o");
}

TEST(UTF8, MultibyteChinese) {
    std::vector<std::string> result;
    for (auto ch : utf8_chars("日本語")) result.emplace_back(ch);
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "日");
    EXPECT_EQ(result[1], "本");
    EXPECT_EQ(result[2], "語");
}

TEST(UTF8, MixedAsciiAndMultibyte) {
    std::vector<std::string> result;
    for (auto ch : utf8_chars("a日b")) result.emplace_back(ch);
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "a");
    EXPECT_EQ(result[1], "日");
    EXPECT_EQ(result[2], "b");
}

TEST(UTF8, EmptyString) {
    int count = 0;
    for ([[maybe_unused]] auto ch : utf8_chars("")) count++;
    EXPECT_EQ(count, 0);
}

// ─── Term Frequencies ────────────────────────────────────────────────────────

TEST(TermFreqs, FromLines) {
    auto [freqs, lines] = compute_term_freqs({"hello world", "world hello world"});
    EXPECT_EQ(lines, 2);
    EXPECT_EQ(freqs.at("hello"), 2);
    EXPECT_EQ(freqs.at("world"), 3);
}

TEST(TermFreqs, FromFile) {
    auto path = fs::temp_directory_path() / "nlcodec_test_input.txt";
    {
        std::ofstream ofs(path);
        ofs << "foo bar\nbar baz foo\n";
    }
    auto [freqs, lines] = compute_term_freqs_from_file(path.string());
    EXPECT_EQ(lines, 2);
    EXPECT_EQ(freqs.at("foo"), 2);
    EXPECT_EQ(freqs.at("bar"), 2);
    EXPECT_EQ(freqs.at("baz"), 1);
    fs::remove(path);
}

// ─── Vocabulary Building ─────────────────────────────────────────────────────

TEST(VocabBuilder, ReservedTokens) {
    auto vocab = Reserved::make_reserved_vocab();
    ASSERT_EQ(vocab.size(), 6);
    EXPECT_EQ(vocab[0].name, "<pad>");
    EXPECT_EQ(vocab[1].name, "<unk>");
    EXPECT_EQ(vocab[5].name, Reserved::SPACE_TOK);
}

TEST(VocabBuilder, PrepareWord) {
    auto w = prepare_word("hello");
    EXPECT_EQ(w, std::string("hello") + Reserved::SPACE_TOK);
}

TEST(VocabBuilder, CharCoverage) {
    TermFreqs freqs = {{"a", 100}, {"b", 50}, {"c", 1}};
    auto [filtered, unk] = filter_types_coverage(freqs, 0.99);
    EXPECT_TRUE(filtered.count("a"));
    EXPECT_TRUE(filtered.count("b"));
    EXPECT_EQ(unk, 1);  // 'c' excluded
}

TEST(VocabBuilder, BuildCharVocab) {
    TermFreqs char_freqs = {{"a", 100}, {"b", 50}, {"c", 10}};
    auto vocab = build_char_vocab(char_freqs, 5, 1.0, 1);
    EXPECT_GE(vocab.size(), 9u);  // 6 reserved + 3 chars
    // Reserved tokens at correct positions
    EXPECT_EQ(vocab[Reserved::PAD_IDX].name, "<pad>");
    EXPECT_EQ(vocab[Reserved::UNK_IDX].name, "<unk>");
}

// ─── BPE Learning ────────────────────────────────────────────────────────────

class BPETest : public ::testing::Test {
protected:
    std::vector<Type> vocab;

    void SetUp() override {
        TermFreqs freqs = {{"hello", 5}, {"world", 3}, {"help", 2}};
        BPELearnConfig cfg{.vocab_size = 30, .min_freq = 1, .min_co_ev = 1};
        vocab = learn_bpe_vocab(freqs, 10, cfg);
    }
};

TEST_F(BPETest, ProducesRequestedSize) {
    // May produce fewer if not enough merges possible, but should be > initial
    EXPECT_GT(vocab.size(), 6u);  // more than just reserved
    EXPECT_LE(vocab.size(), 30u);
}

TEST_F(BPETest, ReservedTokensPresent) {
    EXPECT_EQ(vocab[0].name, "<pad>");
    EXPECT_EQ(vocab[1].name, "<unk>");
}

TEST_F(BPETest, MergedTypesHaveKids) {
    bool found_merge = false;
    for (auto& t : vocab) {
        if (t.has_kids()) {
            found_merge = true;
            EXPECT_GE(t.kid_left, 0);
            EXPECT_GE(t.kid_right, 0);
            EXPECT_LT(t.kid_left, t.idx);
            EXPECT_LT(t.kid_right, t.idx);
            // Merged name = left.name + right.name
            EXPECT_EQ(t.name, vocab[t.kid_left].name + vocab[t.kid_right].name);
        }
    }
    EXPECT_TRUE(found_merge);
}

// ─── Tokenizer Encode/Decode ─────────────────────────────────────────────────

class TokenizerTest : public ::testing::Test {
protected:
    Tokenizer tok;

    void SetUp() override {
        TermFreqs freqs = {{"hello", 10}, {"world", 8}, {"test", 5},
                           {"foo", 3}, {"bar", 3}};
        BPELearnConfig cfg{.vocab_size = 50, .min_freq = 1, .min_co_ev = 1};
        auto vocab = learn_bpe_vocab(freqs, 20, cfg);
        tok = Tokenizer(std::move(vocab));
    }
};

TEST_F(TokenizerTest, EncodeProducesNonEmpty) {
    auto ids = tok.encode("hello world");
    EXPECT_FALSE(ids.empty());
    for (auto id : ids) {
        EXPECT_GE(id, 0);
        EXPECT_LT(id, tok.vocab_size());
    }
}

TEST_F(TokenizerTest, EncodeStrMatchesEncode) {
    auto ids = tok.encode("hello");
    auto pieces = tok.encode_str("hello");
    ASSERT_EQ(ids.size(), pieces.size());
    for (size_t i = 0; i < ids.size(); i++)
        EXPECT_EQ(tok.table()[ids[i]].name, pieces[i]);
}

TEST_F(TokenizerTest, DecodeRoundtrip) {
    for (auto& s : {"hello world", "test", "foo bar"}) {
        auto ids = tok.encode(s);
        auto decoded = tok.decode(ids);
        EXPECT_EQ(decoded, s);
    }
}

TEST_F(TokenizerTest, DecodeStrRoundtrip) {
    auto pieces = tok.encode_str("hello world");
    auto decoded = tok.decode_str(pieces);
    EXPECT_EQ(decoded, "hello world");
}

TEST_F(TokenizerTest, VocabSize) {
    EXPECT_GT(tok.vocab_size(), 0);
    EXPECT_LE(tok.vocab_size(), 50);
}

TEST_F(TokenizerTest, UnknownCharsHandled) {
    // Characters not in training data should not crash
    auto ids = tok.encode("xyz 123");
    EXPECT_FALSE(ids.empty());
    auto decoded = tok.decode(ids);
    // May contain UNK substitutions but should not crash
    EXPECT_FALSE(decoded.empty());
}

// ─── Vocab I/O ───────────────────────────────────────────────────────────────

class VocabIOTest : public ::testing::Test {
protected:
    std::vector<Type> original;
    fs::path tmp_dir;

    void SetUp() override {
        TermFreqs freqs = {{"hello", 5}, {"world", 3}};
        BPELearnConfig cfg{.vocab_size = 25, .min_freq = 1, .min_co_ev = 1};
        original = learn_bpe_vocab(freqs, 5, cfg);
        tmp_dir = fs::temp_directory_path() / "nlcodec_test_io";
        fs::create_directories(tmp_dir);
    }

    void TearDown() override {
        fs::remove_all(tmp_dir);
    }
};

TEST_F(VocabIOTest, TSVRoundtrip) {
    auto path = (tmp_dir / "vocab.tsv").string();
    write_vocab(original, path);
    auto loaded = read_vocab(path);
    ASSERT_EQ(loaded.size(), original.size());
    for (size_t i = 0; i < original.size(); i++) {
        EXPECT_EQ(loaded[i].name, original[i].name);
        EXPECT_EQ(loaded[i].idx, original[i].idx);
        EXPECT_EQ(loaded[i].level, original[i].level);
    }
}

TEST_F(VocabIOTest, HFJsonRoundtrip) {
    auto path = (tmp_dir / "tokenizer.json").string();
    write_hf_tokenizer(original, path);
    auto loaded = read_hf_tokenizer(path);
    ASSERT_EQ(loaded.size(), original.size());
    for (size_t i = 0; i < original.size(); i++) {
        EXPECT_EQ(loaded[i].name, original[i].name);
        EXPECT_EQ(loaded[i].idx, original[i].idx);
    }
}

TEST_F(VocabIOTest, HFJsonGzRoundtrip) {
    auto path = (tmp_dir / "tokenizer.json.gz").string();
    write_hf_tokenizer(original, path);
    auto loaded = read_hf_tokenizer(path);
    ASSERT_EQ(loaded.size(), original.size());
    for (size_t i = 0; i < original.size(); i++)
        EXPECT_EQ(loaded[i].name, original[i].name);
}

TEST_F(VocabIOTest, HFJsonHasMerges) {
    auto path = (tmp_dir / "tokenizer.json").string();
    write_hf_tokenizer(original, path);

    // Read raw JSON and verify structure
    std::ifstream ifs(path);
    std::string content((std::istreambuf_iterator<char>(ifs)), {});
    EXPECT_NE(content.find("\"type\": \"BPE\""), std::string::npos);
    EXPECT_NE(content.find("\"merges\""), std::string::npos);
    EXPECT_NE(content.find("\"vocab\""), std::string::npos);
}

// ─── Tokenizer Save/Load ────────────────────────────────────────────────────

TEST_F(VocabIOTest, TokenizerSaveLoadRoundtrip) {
    Tokenizer tok(original);
    auto path = (tmp_dir / "tok.json.gz").string();
    tok.save(path);

    auto tok2 = Tokenizer::from_file(path);
    EXPECT_EQ(tok2.vocab_size(), tok.vocab_size());

    // Encode/decode should match
    auto ids1 = tok.encode("hello world");
    auto ids2 = tok2.encode("hello world");
    EXPECT_EQ(ids1, ids2);

    EXPECT_EQ(tok2.decode(ids2), "hello world");
}

// ─── Data Structures ─────────────────────────────────────────────────────────

TEST(NodeArena, AllocAndLink) {
    NodeArena arena(4);  // small initial capacity to test block growth
    auto nodes = arena.from_seq({10, 20, 30}, 5);
    ASSERT_EQ(nodes.size(), 3);
    EXPECT_EQ(nodes[0]->val, 10);
    EXPECT_EQ(nodes[1]->val, 20);
    EXPECT_EQ(nodes[2]->val, 30);
    EXPECT_EQ(nodes[0]->freq, 5);
    // Linked correctly
    EXPECT_EQ(nodes[0]->left, nullptr);
    EXPECT_EQ(nodes[0]->right, nodes[1]);
    EXPECT_EQ(nodes[1]->left, nodes[0]);
    EXPECT_EQ(nodes[1]->right, nodes[2]);
    EXPECT_EQ(nodes[2]->right, nullptr);
}

TEST(LnNode, Unlink) {
    NodeArena arena;
    auto nodes = arena.from_seq({1, 2, 3}, 1);
    nodes[1]->unlink();
    EXPECT_EQ(nodes[0]->right, nodes[2]);
    EXPECT_EQ(nodes[2]->left, nodes[0]);
    EXPECT_TRUE(nodes[1]->is_unlinked());
}

TEST(MaxHeap, PopOrder) {
    std::unordered_map<Bigram, int64_t, BigramHash> items = {
        {{1, 2}, 100}, {{3, 4}, 200}, {{5, 6}, 50}};
    MaxHeap heap(items);

    auto [bg1, f1] = heap.pop();
    EXPECT_EQ(f1, 200);
    EXPECT_EQ(bg1, (Bigram{3, 4}));

    auto [bg2, f2] = heap.pop();
    EXPECT_EQ(f2, 100);

    auto [bg3, f3] = heap.pop();
    EXPECT_EQ(f3, 50);

    EXPECT_TRUE(heap.empty());
}

TEST(NodeArena, GrowsBeyondInitialCapacity) {
    NodeArena arena(2);  // tiny
    for (int i = 0; i < 100; i++)
        arena.alloc(i, 1);
    // Should not crash — arena grows
}
