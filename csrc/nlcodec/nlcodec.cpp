// nlcodec — Core implementation: term freqs, vocab building, I/O

#include <nlcodec/nlcodec.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include <nlohmann/json.hpp>
#include <zlib.h>

namespace nlcodec {

// ─── Term Frequency Counting ─────────────────────────────────────────────────

static auto count_words(const char* data, size_t len) -> TermFreqs {
    TermFreqs freqs;
    size_t i = 0;
    while (i < len) {
        while (i < len && (data[i] == ' ' || data[i] == '\t' ||
                           data[i] == '\n' || data[i] == '\r'))
            i++;
        if (i >= len) break;
        size_t start = i;
        while (i < len && data[i] != ' ' && data[i] != '\t' &&
               data[i] != '\n' && data[i] != '\r')
            i++;
        freqs[std::string(data + start, i - start)]++;
    }
    return freqs;
}

static auto count_lines(const char* data, size_t len) -> int64_t {
    int64_t n = 0;
    for (size_t i = 0; i < len; i++)
        if (data[i] == '\n') n++;
    if (len > 0 && data[len - 1] != '\n') n++;
    return n;
}

static auto read_file_buf(const std::string& path) -> std::string {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return {};
    fseek(f, 0, SEEK_END);
    auto size = static_cast<size_t>(ftell(f));
    fseek(f, 0, SEEK_SET);
    std::string buf(size, '\0');
    buf.resize(fread(buf.data(), 1, size, f));
    fclose(f);
    return buf;
}

auto compute_term_freqs(const std::vector<std::string>& lines) -> std::pair<TermFreqs, int64_t> {
    TermFreqs freqs;
    for (auto& line : lines)
        for (auto& [w, c] : count_words(line.data(), line.size()))
            freqs[w] += c;
    return {freqs, static_cast<int64_t>(lines.size())};
}

auto compute_term_freqs_from_file(const std::string& path) -> std::pair<TermFreqs, int64_t> {
    auto buf = read_file_buf(path);
    return {count_words(buf.data(), buf.size()), count_lines(buf.data(), buf.size())};
}

// ─── Vocabulary Building ─────────────────────────────────────────────────────

auto filter_types_coverage(const TermFreqs& types, double coverage) -> std::pair<TermFreqs, int64_t> {
    std::vector<std::pair<std::string, int64_t>> sorted(types.begin(), types.end());
    std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.second > b.second; });

    double total = 0;
    for (auto& [_, f] : sorted) total += f;

    TermFreqs included;
    double cum = 0;
    size_t i = 0;
    for (; i < sorted.size(); i++) {
        cum += sorted[i].second / total;
        included[sorted[i].first] = sorted[i].second;
        if (cum >= coverage) { i++; break; }
    }

    int64_t unk_count = 0;
    for (; i < sorted.size(); i++) unk_count += sorted[i].second;
    return {included, unk_count};
}

auto prepare_word(const std::string& word) -> std::string {
    return word + Reserved::SPACE_TOK;
}

auto build_char_vocab(const TermFreqs& char_freqs, int64_t line_count,
                      double coverage, int min_freq) -> std::vector<Type> {
    auto vocab = Reserved::make_reserved_vocab();
    auto [filtered, unk_count] = filter_types_coverage(char_freqs, coverage);

    std::vector<std::pair<std::string, int64_t>> sorted(filtered.begin(), filtered.end());
    std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.second > b.second; });

    for (auto& [ch, freq] : sorted) {
        if (freq < min_freq) continue;
        bool reserved = false;
        for (auto& r : vocab) if (r.name == ch) { reserved = true; break; }
        if (reserved) continue;
        vocab.emplace_back(ch, Level::char_level, static_cast<int32_t>(vocab.size()), freq);
    }

    vocab[Reserved::UNK_IDX].freq = unk_count;
    vocab[Reserved::BOS_IDX].freq = line_count;
    vocab[Reserved::EOS_IDX].freq = line_count;
    vocab[Reserved::CLS_IDX].freq = line_count;
    return vocab;
}

// ─── Vocab I/O ───────────────────────────────────────────────────────────────

void write_vocab(const std::vector<Type>& vocab, const std::string& path) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot open for writing: " + path);

    std::unordered_map<int, int> levels;
    int max_level = -1;
    for (auto& t : vocab) { levels[t.level]++; max_level = std::max(max_level, t.level); }

    ofs << "#{\"total\": " << vocab.size() << ", \"max_level\": " << max_level
        << ", \"scheme\": \"bpe\", \"levels\": {";
    bool first = true;
    for (auto& [lev, cnt] : levels) {
        if (!first) ofs << ", ";
        ofs << "\"" << lev << "\": " << cnt;
        first = false;
    }
    ofs << "}}\n";

    for (auto& t : vocab) {
        ofs << t.idx << '\t' << t.name << '\t' << t.level << '\t' << t.freq;
        if (t.has_kids()) ofs << '\t' << t.kid_left << ' ' << t.kid_right;
        ofs << '\n';
    }
}

auto read_vocab(const std::string& path) -> std::vector<Type> {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open for reading: " + path);

    std::vector<Type> vocab;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string idx_s, name, level_s, freq_s, kids_s;
        if (!std::getline(iss, idx_s, '\t') || !std::getline(iss, name, '\t') ||
            !std::getline(iss, level_s, '\t') || !std::getline(iss, freq_s, '\t'))
            continue;
        std::getline(iss, kids_s, '\t');
        int32_t kid_l = -1, kid_r = -1;
        if (!kids_s.empty()) { std::istringstream ks(kids_s); ks >> kid_l >> kid_r; }
        vocab.emplace_back(name, std::stoi(level_s), std::stoi(idx_s), std::stoll(freq_s), kid_l, kid_r);
    }
    return vocab;
}

// ─── Gzip helpers ────────────────────────────────────────────────────────────

static auto ends_with(const std::string& s, const std::string& suffix) -> bool {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static void write_gzip(const std::string& path, const std::string& data) {
    gzFile gz = gzopen(path.c_str(), "wb9");
    if (!gz) throw std::runtime_error("Cannot open for gzip writing: " + path);
    gzwrite(gz, data.data(), static_cast<unsigned>(data.size()));
    gzclose(gz);
}

static auto read_gzip(const std::string& path) -> std::string {
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open for gzip reading: " + path);
    std::string result;
    char buf[1 << 16];
    int n;
    while ((n = gzread(gz, buf, sizeof(buf))) > 0)
        result.append(buf, n);
    gzclose(gz);
    return result;
}

static void write_string_to_file(const std::string& path, const std::string& data, bool gzip) {
    if (gzip) { write_gzip(path, data); return; }
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot open for writing: " + path);
    ofs << data;
}

static auto read_string_from_file(const std::string& path) -> std::string {
    if (ends_with(path, ".gz")) return read_gzip(path);
    return read_file_buf(path);
}

// ─── HuggingFace tokenizer.json format ───────────────────────────────────────

using json = nlohmann::json;

void write_hf_tokenizer(const std::vector<Type>& vocab, const std::string& path) {
    // Build vocab dict: token_name → id
    json vocab_dict = json::object();
    for (auto& t : vocab)
        vocab_dict[t.name] = t.idx;

    // Build merges list: each merge is [left_kid_name, right_kid_name]
    json merges = json::array();
    for (auto& t : vocab) {
        if (!t.has_kids()) continue;
        merges.push_back({vocab[t.kid_left].name, vocab[t.kid_right].name});
    }

    // Build added_tokens for special/reserved tokens
    json added_tokens = json::array();
    for (auto& t : vocab) {
        if (t.level != Level::reserved) continue;
        added_tokens.push_back({
            {"id", t.idx}, {"content", t.name},
            {"single_word", false}, {"lstrip", false}, {"rstrip", false},
            {"normalized", false}, {"special", true}
        });
    }

    json root = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", added_tokens},
        {"normalizer", nullptr},
        {"pre_tokenizer", {{"type", "Metaspace"},
                           {"replacement", Reserved::SPACE_TOK},
                           {"add_prefix_space", false}}},
        {"post_processor", nullptr},
        {"decoder", {{"type", "Metaspace"},
                     {"replacement", Reserved::SPACE_TOK},
                     {"add_prefix_space", false}}},
        {"model", {
            {"type", "BPE"},
            {"dropout", nullptr},
            {"unk_token", Reserved::make_reserved_vocab()[Reserved::UNK_IDX].name},
            {"continuing_subword_prefix", nullptr},
            {"end_of_word_suffix", nullptr},
            {"fuse_unk", false},
            {"byte_fallback", false},
            {"ignore_merges", false},
            {"vocab", vocab_dict},
            {"merges", merges}
        }}
    };

    write_string_to_file(path, root.dump(2), ends_with(path, ".gz"));
}

auto read_hf_tokenizer(const std::string& path) -> std::vector<Type> {
    auto data = read_string_from_file(path);
    auto root = json::parse(data);

    auto& model = root.at("model");
    auto& vocab_dict = model.at("vocab");
    auto& merges_arr = model.at("merges");

    // Build id → name mapping, sorted by id
    std::vector<std::pair<int32_t, std::string>> id_name_pairs;
    for (auto& [name, id] : vocab_dict.items())
        id_name_pairs.emplace_back(id.get<int32_t>(), name);
    std::sort(id_name_pairs.begin(), id_name_pairs.end());

    // Determine which tokens are special from added_tokens
    std::unordered_set<int32_t> special_ids;
    if (root.contains("added_tokens")) {
        for (auto& at : root["added_tokens"])
            if (at.value("special", false))
                special_ids.insert(at["id"].get<int32_t>());
    }

    // Build name → id for merge resolution
    std::unordered_map<std::string, int32_t> name_to_id;
    for (auto& [id, name] : id_name_pairs)
        name_to_id[name] = id;

    // Build vocab: first pass — all tokens without kids
    std::vector<Type> vocab(id_name_pairs.size());
    for (auto& [id, name] : id_name_pairs) {
        int level = special_ids.count(id) ? Level::reserved : Level::char_level;
        vocab[id] = Type{name, level, id, 0};
    }

    // Apply merge info: each merge [a, b] → the merged token ab must exist in vocab
    for (auto& merge : merges_arr) {
        auto& left_name = merge[0].get_ref<const std::string&>();
        auto& right_name = merge[1].get_ref<const std::string&>();
        auto merged_name = left_name + right_name;
        auto it = name_to_id.find(merged_name);
        if (it == name_to_id.end()) continue;
        auto& t = vocab[it->second];
        t.level = Level::subword;
        t.kid_left = name_to_id.at(left_name);
        t.kid_right = name_to_id.at(right_name);
    }

    return vocab;
}

// ─── Tokenizer ───────────────────────────────────────────────────────────────

static constexpr std::string_view SPACE_CHAR = "\xe2\x96\x81";  // ▁

Tokenizer::Tokenizer(std::vector<Type> vocab) : table_(std::move(vocab)) {
    for (auto& t : table_)
        str_to_idx_[t.name] = t.idx;
    build_trie();
}

auto Tokenizer::from_file(const std::string& path) -> Tokenizer {
    if (ends_with(path, ".json") || ends_with(path, ".json.gz"))
        return Tokenizer(read_hf_tokenizer(path));
    return Tokenizer(read_vocab(path));
}

void Tokenizer::save(const std::string& path) const {
    if (ends_with(path, ".json") || ends_with(path, ".json.gz"))
        write_hf_tokenizer(table_, path);
    else
        write_vocab(table_, path);
}

void Tokenizer::build_trie() {
    for (auto& t : table_) {
        auto* node = &trie_root_;
        for (auto ch : utf8_chars(t.name)) {
            auto key = std::string(ch);
            if (!node->kids.count(key))
                node->kids[key] = std::make_shared<TrieNode>();
            node = node->kids[key].get();
        }
        node->type_idx = t.idx;
    }
}

auto Tokenizer::encode(const std::string& text) const -> std::vector<int32_t> {
    // Normalize: replace spaces with ▁, append ▁
    std::string seq;
    for (auto ch : utf8_chars(text)) {
        if (ch == " ")
            seq += SPACE_CHAR;
        else
            seq += ch;
    }
    seq += SPACE_CHAR;

    // Greedy longest-match on prefix trie
    std::vector<int32_t> result;
    size_t pos = 0;
    while (pos < seq.size()) {
        const TrieNode* node = &trie_root_;
        const TrieNode* best = nullptr;
        size_t best_end = pos;
        size_t i = pos;

        while (i < seq.size()) {
            // Read one UTF-8 char
            size_t clen = 1;
            auto c = static_cast<unsigned char>(seq[i]);
            if (c >= 0xF0) clen = 4;
            else if (c >= 0xE0) clen = 3;
            else if (c >= 0xC0) clen = 2;
            if (i + clen > seq.size()) clen = seq.size() - i;
            auto key = seq.substr(i, clen);

            auto it = node->kids.find(key);
            if (it == node->kids.end()) break;
            node = it->second.get();
            i += clen;
            if (node->has_data()) {
                best = node;
                best_end = i;
            }
        }

        if (best) {
            result.push_back(best->type_idx);
            pos = best_end;
        } else {
            result.push_back(Reserved::UNK_IDX);
            // Skip one UTF-8 char
            size_t clen = 1;
            auto c = static_cast<unsigned char>(seq[pos]);
            if (c >= 0xF0) clen = 4;
            else if (c >= 0xE0) clen = 3;
            else if (c >= 0xC0) clen = 2;
            pos += clen;
        }
    }
    return result;
}

auto Tokenizer::encode_str(const std::string& text) const -> std::vector<std::string> {
    auto ids = encode(text);
    std::vector<std::string> pieces;
    pieces.reserve(ids.size());
    for (auto id : ids)
        pieces.push_back(table_[id].name);
    return pieces;
}

auto Tokenizer::decode(const std::vector<int32_t>& ids) const -> std::string {
    std::vector<std::string> pieces;
    pieces.reserve(ids.size());
    for (auto id : ids) {
        if (id >= 0 && id < static_cast<int32_t>(table_.size()))
            pieces.push_back(table_[id].name);
    }
    return decode_str(pieces);
}

auto Tokenizer::decode_str(const std::vector<std::string>& pieces) const -> std::string {
    std::string joined;
    for (auto& p : pieces) joined += p;
    // Replace ▁ with space
    std::string result;
    size_t i = 0;
    while (i < joined.size()) {
        if (i + 3 <= joined.size() && joined.substr(i, 3) == SPACE_CHAR) {
            result += ' ';
            i += 3;
        } else {
            result += joined[i++];
        }
    }
    // Trim leading/trailing spaces
    auto start = result.find_first_not_of(' ');
    if (start == std::string::npos) return {};
    auto end = result.find_last_not_of(' ');
    return result.substr(start, end - start + 1);
}

}  // namespace nlcodec
