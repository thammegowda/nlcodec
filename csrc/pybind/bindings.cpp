// nlcodec — pybind11 Python bindings

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nlcodec/bpe.h>

namespace py = pybind11;

// Write vocab in the requested format ("tsv", "json", "json.gz")
static void save_vocab(const std::vector<nlcodec::Type>& vocab,
                       const std::string& path, const std::string& fmt) {
    if (fmt == "json" || fmt == "json.gz" || fmt == "hf")
        nlcodec::write_hf_tokenizer(vocab, path);
    else
        nlcodec::write_vocab(vocab, path);
}

PYBIND11_MODULE(_nlcodec_cpp, m) {
    m.doc() = "nlcodec C++ BPE trainer backend";

    m.def("learn_bpe_from_file",
          [](const std::string& input_path, const std::string& model_path,
             int32_t vocab_size, int min_freq, int min_co_ev, double char_coverage,
             const std::string& format) {
              py::gil_scoped_release release;
              auto [tf, lc] = nlcodec::compute_term_freqs_from_file(input_path);
              nlcodec::BPELearnConfig cfg{vocab_size, min_freq, min_co_ev, char_coverage};
              auto vocab = nlcodec::learn_bpe_vocab(tf, lc, cfg);
              if (!model_path.empty()) save_vocab(vocab, model_path, format);
              return static_cast<int>(vocab.size());
          },
          py::arg("input_path"), py::arg("model_path") = "",
          py::arg("vocab_size") = 32000, py::arg("min_freq") = 1,
          py::arg("min_co_ev") = 1, py::arg("char_coverage") = 0.9995,
          py::arg("format") = "tsv",
          "Learn BPE vocabulary from a text file. format: 'tsv', 'json', 'json.gz'.");

    m.def("learn_bpe_from_lines",
          [](const std::vector<std::string>& lines, const std::string& model_path,
             int32_t vocab_size, int min_freq, int min_co_ev, double char_coverage,
             const std::string& format) {
              py::gil_scoped_release release;
              auto [tf, lc] = nlcodec::compute_term_freqs(lines);
              nlcodec::BPELearnConfig cfg{vocab_size, min_freq, min_co_ev, char_coverage};
              auto vocab = nlcodec::learn_bpe_vocab(tf, lc, cfg);
              if (!model_path.empty()) save_vocab(vocab, model_path, format);
              return static_cast<int>(vocab.size());
          },
          py::arg("lines"), py::arg("model_path") = "",
          py::arg("vocab_size") = 32000, py::arg("min_freq") = 1,
          py::arg("min_co_ev") = 1, py::arg("char_coverage") = 0.9995,
          py::arg("format") = "tsv",
          "Learn BPE vocabulary from a list of text lines. format: 'tsv', 'json', 'json.gz'.");

    // Tokenizer class
    py::class_<nlcodec::Tokenizer>(m, "Tokenizer")
        .def(py::init<>())
        .def_static("from_file", &nlcodec::Tokenizer::from_file,
                     py::arg("path"),
                     "Load tokenizer from file (.tsv, .json, .json.gz)")
        .def("save", &nlcodec::Tokenizer::save,
             py::arg("path"),
             "Save tokenizer to file (format auto-detected by extension)")
        .def("encode", &nlcodec::Tokenizer::encode,
             py::arg("text"),
             "Encode text to token IDs")
        .def("encode_str", &nlcodec::Tokenizer::encode_str,
             py::arg("text"),
             "Encode text to token strings")
        .def("decode", &nlcodec::Tokenizer::decode,
             py::arg("ids"),
             "Decode token IDs to text")
        .def("decode_str", &nlcodec::Tokenizer::decode_str,
             py::arg("pieces"),
             "Decode token strings to text")
        .def("vocab_size", &nlcodec::Tokenizer::vocab_size)
        .def("__len__", &nlcodec::Tokenizer::vocab_size)
        .def("encode_batch", [](const nlcodec::Tokenizer& tok, const std::vector<std::string>& texts) {
                 std::vector<std::vector<int32_t>> result;
                 result.reserve(texts.size());
                 for (auto& t : texts) result.push_back(tok.encode(t));
                 return result;
             }, py::arg("texts"), "Encode a batch of texts to token IDs")
        .def("decode_batch", [](const nlcodec::Tokenizer& tok,
                                const std::vector<std::vector<int32_t>>& batch) {
                 std::vector<std::string> result;
                 result.reserve(batch.size());
                 for (auto& ids : batch) result.push_back(tok.decode(ids));
                 return result;
             }, py::arg("batch"), "Decode a batch of token ID sequences to texts");

    // Convenience: train and return a Tokenizer
    m.def("train_bpe",
          [](const std::string& input_path,
             int32_t vocab_size, int min_freq, int min_co_ev, double char_coverage) {
              py::gil_scoped_release release;
              auto [tf, lc] = nlcodec::compute_term_freqs_from_file(input_path);
              nlcodec::BPELearnConfig cfg{vocab_size, min_freq, min_co_ev, char_coverage};
              auto vocab = nlcodec::learn_bpe_vocab(tf, lc, cfg);
              return nlcodec::Tokenizer(std::move(vocab));
          },
          py::arg("input_path"),
          py::arg("vocab_size") = 32000, py::arg("min_freq") = 1,
          py::arg("min_co_ev") = 1, py::arg("char_coverage") = 0.9995,
          "Train a BPE tokenizer from a text file. Returns a Tokenizer.");

    m.def("train_bpe_from_lines",
          [](const std::vector<std::string>& lines,
             int32_t vocab_size, int min_freq, int min_co_ev, double char_coverage) {
              py::gil_scoped_release release;
              auto [tf, lc] = nlcodec::compute_term_freqs(lines);
              nlcodec::BPELearnConfig cfg{vocab_size, min_freq, min_co_ev, char_coverage};
              auto vocab = nlcodec::learn_bpe_vocab(tf, lc, cfg);
              return nlcodec::Tokenizer(std::move(vocab));
          },
          py::arg("lines"),
          py::arg("vocab_size") = 32000, py::arg("min_freq") = 1,
          py::arg("min_co_ev") = 1, py::arg("char_coverage") = 0.9995,
          "Train a BPE tokenizer from a list of text lines. Returns a Tokenizer.");
}
