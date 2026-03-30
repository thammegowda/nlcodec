#pragma once
// nlcodec — C++ BPE trainer: core types, vocabulary building, and I/O.

#include <nlcodec/generator.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nlcodec {

// ─── Types ───────────────────────────────────────────────────────────────────

struct Level {
    static constexpr int reserved = -1;
    static constexpr int char_level = 0;
    static constexpr int subword = 1;
    static constexpr int word = 2;
    static constexpr int phrase = 3;
};

struct Type {
    std::string name;
    int level;
    int32_t idx;
    int64_t freq;
    int32_t kid_left = -1;
    int32_t kid_right = -1;

    Type() = default;
    Type(std::string name, int level, int32_t idx, int64_t freq,
         int32_t kid_left = -1, int32_t kid_right = -1)
        : name(std::move(name)), level(level), idx(idx), freq(freq),
          kid_left(kid_left), kid_right(kid_right) {}

    auto has_kids() const -> bool { return kid_left >= 0 && kid_right >= 0; }
};

struct Reserved {
    static constexpr int PAD_IDX = 0, UNK_IDX = 1, BOS_IDX = 2;
    static constexpr int EOS_IDX = 3, CLS_IDX = 4, SPACE_IDX = 5;
    static constexpr const char* SPACE_TOK = "\xe2\x96\x81";  // ▁ (U+2581)

    static auto make_reserved_vocab() -> std::vector<Type> {
        return {
            {"<pad>",  Level::reserved, 0, -1}, {"<unk>", Level::reserved, 1, -1},
            {"<s>",    Level::reserved, 2, -1}, {"</s>",  Level::reserved, 3, -1},
            {"<cls>",  Level::reserved, 4, -1}, {SPACE_TOK, Level::reserved, 5, -1},
        };
    }
};

using TermFreqs = std::unordered_map<std::string, int64_t>;

// ─── UTF-8 ───────────────────────────────────────────────────────────────────

inline auto utf8_chars(std::string_view s) -> Generator<std::string_view> {
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        auto c = static_cast<unsigned char>(s[i]);
        if (c >= 0xF0) len = 4;
        else if (c >= 0xE0) len = 3;
        else if (c >= 0xC0) len = 2;
        if (i + len > s.size()) len = s.size() - i;
        co_yield s.substr(i, len);
        i += len;
    }
}

// ─── API ─────────────────────────────────────────────────────────────────────

auto compute_term_freqs(const std::vector<std::string>& lines) -> std::pair<TermFreqs, int64_t>;
auto compute_term_freqs_from_file(const std::string& path) -> std::pair<TermFreqs, int64_t>;

auto filter_types_coverage(const TermFreqs& types, double coverage) -> std::pair<TermFreqs, int64_t>;
auto build_char_vocab(const TermFreqs& char_freqs, int64_t line_count,
                      double coverage, int min_freq) -> std::vector<Type>;
auto prepare_word(const std::string& word) -> std::string;

void write_vocab(const std::vector<Type>& vocab, const std::string& path);
auto read_vocab(const std::string& path) -> std::vector<Type>;

// HuggingFace tokenizer.json format (auto-detects .json.gz vs .json by extension)
void write_hf_tokenizer(const std::vector<Type>& vocab, const std::string& path);
auto read_hf_tokenizer(const std::string& path) -> std::vector<Type>;

// ─── Tokenizer ───────────────────────────────────────────────────────────────

// Prefix trie node for greedy longest-match encoding
struct TrieNode {
    std::unordered_map<std::string, std::shared_ptr<TrieNode>> kids;
    int32_t type_idx = -1;

    auto has_data() const -> bool { return type_idx >= 0; }
};

// High-level tokenizer: wraps a vocabulary with encode/decode.
class Tokenizer {
public:
    Tokenizer() = default;
    explicit Tokenizer(std::vector<Type> vocab);

    // Load from file (auto-detects format by extension: .tsv, .json, .json.gz)
    static auto from_file(const std::string& path) -> Tokenizer;

    // Save to file (auto-detects format by extension)
    void save(const std::string& path) const;

    // Encode text → token IDs
    auto encode(const std::string& text) const -> std::vector<int32_t>;

    // Encode text → token strings
    auto encode_str(const std::string& text) const -> std::vector<std::string>;

    // Decode token IDs → text
    auto decode(const std::vector<int32_t>& ids) const -> std::string;

    // Decode token strings → text
    auto decode_str(const std::vector<std::string>& pieces) const -> std::string;

    auto vocab_size() const -> int32_t { return static_cast<int32_t>(table_.size()); }
    auto table() const -> const std::vector<Type>& { return table_; }

private:
    std::vector<Type> table_;
    std::unordered_map<std::string, int32_t> str_to_idx_;
    TrieNode trie_root_;

    void build_trie();
};

}  // namespace nlcodec
