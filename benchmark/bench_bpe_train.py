#!/usr/bin/env python3
"""Benchmark BPE training speed: nlcodec vs sentencepiece."""

import argparse
import subprocess
import time
import tempfile
from pathlib import Path

RUNS_DIR = Path(__file__).parent / "runs"
FASTBPE_BIN = Path(__file__).parent.parent.parent / "fastBPE" / "fast"
CPP_BUILD_DIR = Path(__file__).parent.parent / "csrc" / "build"


def bench_nlcodec(input_file: Path, vocab_size: int) -> float:
    import nlcodec
    from nlcodec.utils import IO

    model_path = RUNS_DIR / "nlcodec.tsv"

    start = time.monotonic()
    nlcodec.learn_vocab(
        inp=IO.read_as_stream(paths=[input_file]),
        level='bpe',
        model=model_path,
        vocab_size=vocab_size,
        min_freq=1,
        min_co_ev=1,
        term_freqs=False,
    )
    elapsed = time.monotonic() - start

    return elapsed


def bench_sentencepiece(input_file: Path, vocab_size: int, num_threads: int = 0) -> float:
    import sentencepiece as spm

    model_prefix = str(RUNS_DIR / "sp_model")

    kwargs = dict(
        input=str(input_file),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type='bpe',
    )
    if num_threads > 0:
        kwargs['num_threads'] = num_threads

    start = time.monotonic()
    spm.SentencePieceTrainer.train(**kwargs)
    elapsed = time.monotonic() - start

    return elapsed


def bench_fastbpe(input_file: Path, vocab_size: int) -> float:
    codes_path = RUNS_DIR / "fastbpe.codes"

    start = time.monotonic()
    with open(codes_path, "w") as fout:
        subprocess.run(
            [str(FASTBPE_BIN), "learnbpe", str(vocab_size), str(input_file)],
            stdout=fout, stderr=subprocess.DEVNULL, check=True,
        )
    elapsed = time.monotonic() - start

    return elapsed


def bench_nlcodec_cpp(input_file: Path, vocab_size: int) -> float:
    import sys
    sys.path.insert(0, str(CPP_BUILD_DIR))
    import _nlcodec_cpp as nc

    model_path = str(RUNS_DIR / "nlcodec_cpp.tsv")

    start = time.monotonic()
    nc.learn_bpe_from_file(
        input_path=str(input_file),
        model_path=model_path,
        vocab_size=vocab_size,
        min_freq=1,
        min_co_ev=1,
    )
    elapsed = time.monotonic() - start

    return elapsed


def main():
    parser = argparse.ArgumentParser(description="Benchmark BPE training speed")
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "data" / "train.txt",
                        help="Input text file")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-lines", type=int, default=None,
                        help="Limit input to first N lines (for quick tests)")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs per tool")
    parser.add_argument("--sp-threads", type=int, default=0,
                        help="Threads for sentencepiece (0 = default/auto)")
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    input_file = args.input.resolve()
    if not input_file.exists():
        print(f"Error: {input_file} not found. Run setup.sh first.")
        return

    # If max_lines specified, create a truncated copy
    if args.max_lines:
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        with open(input_file) as fin, open(tmp, "w") as fout:
            for i, line in enumerate(fin):
                if i >= args.max_lines:
                    break
                fout.write(line)
        input_file = tmp
        print(f"Using first {args.max_lines} lines")

    line_count = sum(1 for _ in open(input_file))
    size_mb = input_file.stat().st_size / (1024 * 1024)
    print(f"Input: {input_file}")
    print(f"  Lines: {line_count:,}  Size: {size_mb:.1f} MB")
    print(f"  Vocab size: {args.vocab_size:,}")
    print(f"  Runs: {args.runs}")
    print()

    tools = [("sentencepiece", bench_sentencepiece), ("nlcodec", bench_nlcodec)]
    if FASTBPE_BIN.exists():
        tools.append(("fastBPE", bench_fastbpe))
    else:
        print(f"Note: fastBPE binary not found at {FASTBPE_BIN}, skipping.\n")
    # C++ backend
    cpp_so = list(CPP_BUILD_DIR.glob("_nlcodec_cpp*.so"))
    if cpp_so:
        tools.append(("nlcodec_cpp", bench_nlcodec_cpp))
    else:
        print(f"Note: nlcodec C++ module not found in {CPP_BUILD_DIR}, skipping.\n")

    results = {}
    for name, fn in tools:
        times = []
        for run in range(args.runs):
            print(f"  {name} run {run+1}/{args.runs}...", end=" ", flush=True)
            if name == "sentencepiece":
                t = fn(input_file, args.vocab_size, num_threads=args.sp_threads)
            else:
                t = fn(input_file, args.vocab_size)
            times.append(t)
            print(f"{t:.1f}s")
        avg = sum(times) / len(times)
        results[name] = {"times": times, "avg": avg}
        print(f"  {name} avg: {avg:.1f}s")
        print()

    # Summary
    print("=" * 50)
    print(f"{'Tool':<20} {'Avg Time':>10} {'Lines/sec':>12}")
    print("-" * 50)
    for name, r in results.items():
        lps = line_count / r["avg"]
        print(f"{name:<20} {r['avg']:>9.1f}s {lps:>11,.0f}")
    print("=" * 50)

    if args.max_lines:
        input_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
