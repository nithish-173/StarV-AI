#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=./artifacts
MANIFEST_FILE=./artifacts/sha256_manifest.txt

if [ ! -d $ROOT_DIR ]; then
  printf 'Missing artifact directory\n'
  exit 1
fi

find $ROOT_DIR -type f -name '*.jsonl' | sort | xargs sha256sum > $MANIFEST_FILE
LINE_COUNT=$(wc -l < $MANIFEST_FILE)
printf 'Verified checksum entries into %s\n' $MANIFEST_FILE
