#!/usr/bin/env bash
set -euo pipefail

LOG_FILE=/var/log/pipeline/sync.log
PID_FILE=/var/run/pipeline_sync.pid

echo $$ > $PID_FILE
date -u +%Y-%m-%dT%H:%M:%SZ >> $LOG_FILE
ps aux | grep python3 | head -n 10 >> $LOG_FILE
rm -f $PID_FILE
printf 'Sync log updated at %s\n' $LOG_FILE
