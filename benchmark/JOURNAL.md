# BPE Training Benchmark: Research Journal

## 1. Motivation

We seek to benchmark and compare BPE (Byte Pair Encoding) vocabulary training speed across open-source tokenizer libraries.
The goal is to understand training performance characteristics as a precursor to developing a fast C++ BPE trainer for `nlcodec`.

## 2. Survey of Tokenizer Libraries

We surveyed five open-source tokenizer libraries to determine which support BPE vocabulary training (not just inference).

| Library | Training | Inference | Notes |
|---------|----------|-----------|-------|
| **nlcodec** | Yes | Yes | Python. BPE, char, word, class-level. PySpark support for large corpora. |
| **sentencepiece** (Google) | Yes | Yes | C++ with Python bindings. BPE and unigram models. Trains from raw sentences. |
| **sentencepiece** (Marian) | Yes | Yes | Fork of Google sentencepiece with inline case encoding extension. |
| **tiktoken** (OpenAI) | No | Yes | Loads pre-computed BPE merge tables for OpenAI models. Has an educational-only training module (`_educational.py`), not production-grade. |
| **tokenizerpp** | No | Yes | C++23 inference-only reimplementation of HuggingFace tokenizers. Loads `tokenizer.json`. Explicitly excludes trainers. |
| **fastBPE** | Yes | Yes | C++ with Cython bindings. Training via CLI only (`learnbpe`); Python API supports inference only (`apply`). Uses `@@` word-continuation and `</w>` end-of-word markers. |

We selected **nlcodec**, **sentencepiece** (Google), and **fastBPE** for benchmarking, as the three with BPE training support.

## 3. Dataset

We constructed a ~10M sentence multilingual corpus from CC-100 (Common Crawl, filtered and deduplicated).

| Language | Code | Lines | Size |
|----------|------|------:|-----:|
| English | en | 2,000,077 | 288 MB |
| German | de | 2,000,179 | 280 MB |
| Chinese (Simplified) | zh-Hans | 2,000,000 | 492 MB |
| Arabic | ar | 2,000,051 | 213 MB |
| Hindi | hi | 2,000,001 | 323 MB |
| **Total** | | **~10,000,308** | **2.0 GB** |

**Data preparation notes:**
- Data is streamed via `curl | xzcat | head` to avoid downloading full CC-100 archives (tens of GB each).
- Unicode line separators (U+2028) and paragraph separators (U+2029) in the CC-100 data were converted to newlines during download.
- The initial attempt used language code `zh` for Chinese, which does not exist on CC-100. Corrected to `zh-Hans`.
- The combined file is shuffled to interleave languages.

Setup script: `benchmark/setup.sh`

## 4. Experimental Setup

### 4.1 Configuration

- **Vocab size:** 32,000 BPE types
- **Input subset:** 100,000 lines (for preliminary runs)
- **nlcodec settings:** `min_freq=1`, `min_co_ev=1` (lowered from default 95 to prevent early stopping on small data), `char_coverage=0.9995`
- **sentencepiece settings:** `model_type='bpe'`, default thread count (16), default character coverage (0.9995)

### 4.2 Note on `min_co_ev`

nlcodec's BPE trainer has a `min_co_ev` (minimum co-occurrence evidence) parameter, defaulting to 95. This stops merging when no pair co-occurs at least 95 times — a quality filter that prevents low-evidence merges. On 100k lines, this caused early termination at ~12,700 vocab (vs target 32,000). We set `min_co_ev=1` to force both tools to produce the full 32k vocabulary for a fair comparison.

### 4.3 Parallelism

sentencepiece accepts a `num_threads` parameter (default 16). However, for BPE training the core merge loop is inherently sequential; threading primarily accelerates the initial seed piece generation. We observed no meaningful speedup varying threads from 1 to 16 for BPE mode.

nlcodec is single-threaded throughout.

## 5. Preliminary Results

### 5.1 Training Speed (100k lines, 32k vocab)

| Tool | Time (s) | Lines/sec | Relative |
|------|-------:|--------:|--------:|
| nlcodec | 28.5 | 3,511 | 1.0× |
| fastBPE | 34.6 | 2,890 | 1.2× |
| sentencepiece | 105.4 | 949 | 3.7× |

nlcodec is the fastest, followed closely by fastBPE (C++). sentencepiece is 3.7× slower despite using 16 threads — its BPE merge loop is inherently sequential, with threading only accelerating initial seed piece generation.

fastBPE is a C++ implementation that produces 32,000 merge operations (verified via output codes file). Its output format differs: it records merge pairs as `token1 token2 count` with `</w>` end-of-word markers and `@@` continuation markers, whereas nlcodec and sentencepiece use the `▁` (U+2581) convention.

### 5.2 Vocabulary Overlap

We compared the learned vocabularies to verify both tools are performing equivalent work.

**Whitespace convention:** The two tools differ in how they mark word boundaries. nlcodec attaches `▁` as a suffix (e.g., `en▁`, `the▁`), while sentencepiece uses it as a prefix (e.g., `▁the`, `▁en`). This inflates the apparent vocabulary difference.

| Metric | nlcodec | sentencepiece | Overlap |
|--------|--------:|--------------:|--------:|
| Character-level tokens | 3,547 | 3,560 | 3,281 (92%) |
| BPE merge tokens (raw, with ▁) | 28,452 | 28,437 | 7,048 (24.8%) |
| BPE merge tokens (ignoring ▁) | 25,644 | 26,207 | 18,314 (**71.4%**) |

After normalizing for the whitespace convention, 71% of the learned subword units are shared. The remaining 29% divergence stems from different merge orderings: BPE is a greedy algorithm, and small differences in frequency counting and tie-breaking cascade through the merge sequence.

### 5.3 Encoding Equivalence (100k lines)

We encoded 100,000 sentences with both trained models to verify they achieve comparable compression.

| Metric | nlcodec | sentencepiece |
|--------|--------:|--------------:|
| Total tokens | 4,128,447 | 4,201,893 |
| Avg tokens/line | 41.3 | 42.0 |
| Ratio (nlcodec / SP) | 0.983 | — |

| Per-line comparison | Count | % |
|---------------------|------:|--:|
| Exact token count match | 20,310 | 20.3% |
| nlcodec produces more tokens | 33,206 | 33.2% |
| nlcodec produces fewer tokens | 46,484 | 46.5% |
| Avg |diff| per line | 2.11 | |

The two models achieve nearly identical compression (within 1.7%). nlcodec produces slightly fewer tokens on average, likely due to its suffix-based whitespace handling creating different merge opportunities.

## 6. Next Steps

- Run full-scale benchmark on the complete 10M-line dataset.
- Profile nlcodec's BPE trainer to identify hotspots for C++ reimplementation.
- Compare fastBPE vocabulary overlap with nlcodec and sentencepiece.
- Benchmark encoding (inference) speed separately from training.
