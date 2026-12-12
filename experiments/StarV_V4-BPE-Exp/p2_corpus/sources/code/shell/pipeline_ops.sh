#!/usr/bin/env bash
set -euo pipefail

ACTION=status
WORK_DIR=/tmp/local_pipeline

check_tools() {
  for tool in python3 sha256sum awk sort grep sed cut wc; do
    if ! command -v $tool >/dev/null 2>&1; then
      printf 'Missing tool: %s\n' $tool
      return 1
    fi
  done
  printf 'Verified all POSIX utilities.\n'
}

prepare_dirs() {
  mkdir -p /tmp/local_pipeline/raw /tmp/local_pipeline/validated /tmp/local_pipeline/reports
  chmod 0755 /tmp/local_pipeline
  printf 'Prepared directories under /tmp/local_pipeline.\n'
}

scan_logs() {
  grep -rn ERROR /tmp/local_pipeline/reports | awk -F: '{print $1, $2}' | sort -u
}

case $ACTION in
  check)
    check_tools
    ;;
  init)
    check_tools
    prepare_dirs
    ;;
  logs)
    scan_logs
    ;;
  status)
    find $WORK_DIR -maxdepth 2 -type f | wc -l
    ;;
  *)
    printf 'Unsupported action requested\n'
    exit 2
    ;;
esac
