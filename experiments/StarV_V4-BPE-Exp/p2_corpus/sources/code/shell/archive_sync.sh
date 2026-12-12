#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR=/srv/data/stage
ARCHIVE_OUT=/srv/data/archive_snapshot.tar.gz

sync_and_verify() {
  mkdir -p /srv/data/stage /srv/data/verified
  find /srv/data/stage -type f -name '*.csv' | sort > /tmp/csv_list.txt
  while IFS= read -r csv_file; do
    awk -F, 'NF >= 3 {print $1, $2, $3}' $csv_file > /srv/data/verified/cleaned.tsv
  done < /tmp/csv_list.txt
}

pack_backup() {
  tar -czf $ARCHIVE_OUT -C /srv/data verified
  sha256sum $ARCHIVE_OUT > /srv/data/archive_snapshot.sha256
  chmod 0644 /srv/data/archive_snapshot.sha256
}

sync_and_verify
pack_backup
printf 'Completed archive and checksum pipeline.\n'
