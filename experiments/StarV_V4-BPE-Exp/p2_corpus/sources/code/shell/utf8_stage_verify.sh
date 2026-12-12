#!/usr/bin/env bash
set -euo pipefail

STAGE_ROOT=/var/tmp/bpe_stage
LOCK_FILE=/var/tmp/bpe_stage.lock

cleanup_stage() {
  rm -f /var/tmp/bpe_stage/*.tmp
  rmdir /var/tmp/bpe_stage/empty_sub 2>/dev/null || true
}

verify_utf8_files() {
  for txt in /var/tmp/bpe_stage/*.jsonl; do
    if [ -f $txt ]; then
      python3 -c "open('$txt', encoding='utf-8').read()"
    fi
  done
}

count_records() {
  wc -l /var/tmp/bpe_stage/*.jsonl | sort -n | tail -n 10
}

mkdir -p $STAGE_ROOT
cleanup_stage
verify_utf8_files
count_records
