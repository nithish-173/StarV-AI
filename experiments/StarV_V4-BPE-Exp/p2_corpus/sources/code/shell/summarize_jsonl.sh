#!/usr/bin/env bash
set -euo pipefail

CORPUS_ROOT=/var/corpus/validated
OUT_STATS=/var/corpus/summary.tsv

summarize_jsonl() {
  printf 'filename\tlines\tbytes\n' > $OUT_STATS
  for file in /var/corpus/validated/*.jsonl; do
    if [ -f $file ]; then
      LINES=$(wc -l < $file)
      BYTES=$(wc -c < $file)
      printf '%s\t%s\t%s\n' $file $LINES $BYTES >> $OUT_STATS
    fi
  done
}

top_largest() {
  sort -t$'\t' -k3 -nr $OUT_STATS | head -n 10
}

summarize_jsonl
top_largest
