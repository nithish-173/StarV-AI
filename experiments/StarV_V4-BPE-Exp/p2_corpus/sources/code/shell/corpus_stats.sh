#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT=/srv/corpus/stage
REPORT_FILE=/srv/corpus/report.txt

if [ ! -d $SOURCE_ROOT ]; then
  printf 'Source directory missing\n'
  exit 1
fi

TOTAL_LINES=0
for f in /srv/corpus/stage/*.jsonl; do
  if [ -f $f ]; then
    CNT=$(wc -l < $f)
    TOTAL_LINES=$((TOTAL_LINES + CNT))
    printf '%s %s\n' $f $CNT >> $REPORT_FILE
  fi
done

sort -k2 -nr $REPORT_FILE | head -n 20 > /srv/corpus/top20.txt
grep -v '^$' /srv/corpus/top20.txt | cut -d' ' -f1 > /srv/corpus/top_names.txt
printf 'Scanned files total lines: %s\n' $TOTAL_LINES
