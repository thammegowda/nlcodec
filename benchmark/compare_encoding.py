#!/usr/bin/env python3
"""Encode sentences with both models and compare token counts."""

import argparse
from pathlib import Path

RUNS_DIR = Path(__file__).parent / "runs"


def main():
    parser = argparse.ArgumentParser(description="Compare encoding token counts")
    parser.add_argument("--input", type=Path, default=Path(__file__).parent / "data" / "train.txt")
    parser.add_argument("--max-lines", type=int, default=100000)
    args = parser.parse_args()

    # Read input lines
    lines = []
    with open(args.input) as f:
        for i, line in enumerate(f):
            if i >= args.max_lines:
                break
            lines.append(line.rstrip('\n'))
    print(f"Input: {len(lines):,} lines")

    # --- nlcodec ---
    import nlcodec
    scheme = nlcodec.load_scheme(RUNS_DIR / "nlcodec.tsv")

    nlc_counts = []
    nlc_out = RUNS_DIR / "encoded_nlcodec.txt"
    with open(nlc_out, "w") as fout:
        for line in lines:
            toks = scheme.encode_str(line)
            nlc_counts.append(len(toks))
            fout.write(" ".join(toks) + "\n")

    # --- sentencepiece ---
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(RUNS_DIR / "sp_model.model"))

    sp_counts = []
    sp_out = RUNS_DIR / "encoded_sp.txt"
    with open(sp_out, "w") as fout:
        for line in lines:
            toks = sp.encode(line, out_type=str)
            sp_counts.append(len(toks))
            fout.write(" ".join(toks) + "\n")

    # --- comparison ---
    nlc_total = sum(nlc_counts)
    sp_total = sum(sp_counts)
    print(f"\nnlcodec  total tokens: {nlc_total:,}")
    print(f"SP       total tokens: {sp_total:,}")
    print(f"Ratio (nlcodec/SP):    {nlc_total/sp_total:.3f}")
    print(f"Avg tokens/line nlcodec: {nlc_total/len(lines):.1f}")
    print(f"Avg tokens/line SP:      {sp_total/len(lines):.1f}")

    # Per-line comparison
    match = sum(1 for a, b in zip(nlc_counts, sp_counts) if a == b)
    nlc_more = sum(1 for a, b in zip(nlc_counts, sp_counts) if a > b)
    nlc_less = sum(1 for a, b in zip(nlc_counts, sp_counts) if a < b)
    print(f"\nPer-line comparison ({len(lines):,} lines):")
    print(f"  Exact match:     {match:>7,} ({100*match/len(lines):.1f}%)")
    print(f"  nlcodec more:    {nlc_more:>7,} ({100*nlc_more/len(lines):.1f}%)")
    print(f"  nlcodec fewer:   {nlc_less:>7,} ({100*nlc_less/len(lines):.1f}%)")

    # Distribution of differences
    diffs = [a - b for a, b in zip(nlc_counts, sp_counts)]
    avg_diff = sum(diffs) / len(diffs)
    abs_diffs = [abs(d) for d in diffs]
    print(f"\n  Avg diff (nlc - sp):     {avg_diff:+.2f}")
    print(f"  Avg |diff|:              {sum(abs_diffs)/len(abs_diffs):.2f}")
    print(f"  Max diff:                {max(diffs):+d}")
    print(f"  Min diff:                {min(diffs):+d}")

    # Save per-line counts
    counts_out = RUNS_DIR / "token_counts.tsv"
    with open(counts_out, "w") as f:
        f.write("line\tnlcodec\tsentencepiece\tdiff\n")
        for i, (a, b) in enumerate(zip(nlc_counts, sp_counts)):
            f.write(f"{i}\t{a}\t{b}\t{a-b}\n")

    print(f"\nFiles saved:")
    print(f"  {nlc_out}")
    print(f"  {sp_out}")
    print(f"  {counts_out}")


if __name__ == "__main__":
    main()
