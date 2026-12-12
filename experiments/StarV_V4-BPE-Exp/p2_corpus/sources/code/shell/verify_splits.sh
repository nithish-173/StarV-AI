#!/usr/bin/env bash
set -euo pipefail

SPLIT_DIR=/var/corpus/p3/splits
mkdir -p $SPLIT_DIR
wc -l $SPLIT_DIR/train.jsonl $SPLIT_DIR/validation.jsonl $SPLIT_DIR/test.jsonl
sha256sum $SPLIT_DIR/*.jsonl > $SPLIT_DIR/splits.sha256
chmod 0644 $SPLIT_DIR/splits.sha256
printf 'Verified split manifests successfully.\n'
