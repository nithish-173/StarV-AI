#!/usr/bin/env bash
set -euo pipefail

DB_PATH=/var/lib/app/records.db
DUMP_PATH=/var/backups/app_records.sql

backup_sqlite() {
  sqlite3 $DB_PATH .dump > $DUMP_PATH
  gzip -f $DUMP_PATH
  sha256sum /var/backups/app_records.sql.gz > /var/backups/app_records.sha256
}

check_integrity() {
  sqlite3 $DB_PATH 'PRAGMA integrity_check;'
}

verify_disk_space() {
  df -k /var/backups | tail -n 1 | awk '{if ($4 < 1048576) exit 3}'
}

verify_disk_space
check_integrity
backup_sqlite
printf 'SQLite verification and compressed snapshot succeeded.\n'
