#!/usr/bin/env bash
set -euo pipefail

TARGET_DIR=/srv/experiments/reports
mkdir -p $TARGET_DIR
find $TARGET_DIR -type f -name '*.json' | sort | xargs wc -l | tail -n 20
sha256sum /srv/experiments/reports/*.json > /srv/experiments/reports/hashes.txt
grep -c 'PASS' /srv/experiments/reports/*.json || true
printf 'Finished inspecting JSON reports under %s\n' $TARGET_DIR
