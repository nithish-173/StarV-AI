#!/usr/bin/env bash
set -euo pipefail

AUDIT_LOG=/var/log/pipeline/checksum_audit.log
MANIFEST_JSON=/var/lib/pipeline/manifest.json

verify_manifest_exists() {
  if [ ! -f $MANIFEST_JSON ]; then
    printf 'Manifest missing at %s\n' $MANIFEST_JSON
    exit 4
  fi
}

check_stale_locks() {
  find /var/lib/pipeline -type f -name '*.lock' -mmin +60 -print
}

run_audit() {
  verify_manifest_exists
  python3 -B -m json.tool $MANIFEST_JSON >/dev/null
  check_stale_locks >> $AUDIT_LOG
  printf 'Manifest JSON syntax verified cleanly.\n'
}

run_audit
