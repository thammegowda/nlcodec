#!/usr/bin/env bash
# Downloads ~10M multilingual sentences from CC-100 (Common Crawl) for BPE training benchmarks.
# Languages: en, de, zh, ar, hi (~2M sentences each)
# Output: benchmark/data/train.txt (combined, shuffled)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"
LINES_PER_LANG=2000000
LANGS=(en de zh-Hans ar hi)
COMBINED="$DATA_DIR/train.txt"

mkdir -p "$DATA_DIR"

echo "Downloading CC-100 data into $DATA_DIR"
echo "Languages: ${LANGS[*]}, $LINES_PER_LANG lines each"

for lang in "${LANGS[@]}"; do
    OUT="$DATA_DIR/${lang}.txt"
    if [[ -f "$OUT" ]]; then
        echo "  $lang: already exists, skipping"
        continue
    fi

    URL="https://data.statmt.org/cc-100/${lang}.txt.xz"

    echo "  $lang: streaming from $URL (first $LINES_PER_LANG lines)"
    # pipefail + head causes SIGPIPE on curl/xzcat; ignore expected exit codes
    # sed removes Unicode line separators (U+2028) and paragraph separators (U+2029)
    (curl -sL "$URL" || true) | (xzcat 2>/dev/null || true) \
        | sed 's/\xe2\x80\xa8/\n/g; s/\xe2\x80\xa9/\n/g' \
        | head -n "$LINES_PER_LANG" > "$OUT"
    echo "  $lang: $(wc -l < "$OUT") lines"
done

echo "Combining and shuffling into $COMBINED"
cat "$DATA_DIR"/en.txt "$DATA_DIR"/de.txt "$DATA_DIR"/zh-Hans.txt "$DATA_DIR"/ar.txt "$DATA_DIR"/hi.txt \
    | shuf > "$COMBINED"
echo "Total lines: $(wc -l < "$COMBINED")"
echo "Done. Data is at $COMBINED"
