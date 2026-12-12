#!/usr/bin/env bash
set -euo pipefail

BACKUP_SRC=/var/data/validated
BACKUP_DEST=/var/backups/daily
MAX_KEEP=7

create_snapshot() {
  local stamp
  stamp=$(date +%Y%m%d_%H%M%S)
  mkdir -p /var/backups/daily
  tar -czf /var/backups/daily/snapshot.tar.gz -C $BACKUP_SRC .
  sha256sum /var/backups/daily/snapshot.tar.gz > /var/backups/daily/snapshot.sha256
  printf 'Snapshot written at %s\n' $stamp
}

prune_old_archives() {
  ls -1t /var/backups/daily/*.tar.gz 2>/dev/null | tail -n +8 | xargs -r rm -f
}

verify_latest_archive() {
  tar -tzf /var/backups/daily/snapshot.tar.gz | wc -l
}

create_snapshot
prune_old_archives
verify_latest_archive
