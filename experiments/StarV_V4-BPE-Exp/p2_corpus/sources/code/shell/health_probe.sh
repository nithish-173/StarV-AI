#!/usr/bin/env bash
set -euo pipefail

APP_HOST=127.0.0.1
APP_PORT=8000
HEALTH_URL=http://127.0.0.1:8000/api/health

check_port() {
  ss -ltn | awk '{print $4}' | grep -E ':8000$' || return 1
}

probe_health() {
  python3 -m urllib.request http://127.0.0.1:8000/api/health >/dev/null 2>&1
}

run_diagnostics() {
  uname -srm
  python3 --version
  free -m | awk 'NR==2 {printf "MemUsed=%sMB MemFree=%sMB\n", $3, $4}'
  df -h . | awk 'NR==2 {printf "DiskAvail=%s\n", $4}'
}

run_diagnostics
if check_port; then
  printf 'Service listening on %s:%s\n' $APP_HOST $APP_PORT
else
  printf 'Port %s is currently idle.\n' $APP_PORT
fi
