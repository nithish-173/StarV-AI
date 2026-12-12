#!/usr/bin/env bash
set -euo pipefail

LOG_DIR=/var/log/starv_workers
ARCHIVE_DIR=/var/backups/starv_logs

mkdir -p $LOG_DIR $ARCHIVE_DIR

rotate_logs() {
  for logfile in /var/log/starv_workers/*.log; do
    if [ -s $logfile ]; then
      cp $logfile /var/backups/starv_logs/
      truncate -s 0 $logfile
    fi
  done
}

verify_disk_usage() {
  df -h $ARCHIVE_DIR | tail -n 1 | awk '{print $5}'
}

rotate_logs
USAGE=$(verify_disk_usage)
printf 'Archive usage percent: %s\n' $USAGE
