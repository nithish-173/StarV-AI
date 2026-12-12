#!/usr/bin/env bash
set -euo pipefail

ARTIFACT_DIR=/opt/starv/releases
CHECKSUM_FILE=/opt/starv/releases/SHA256SUMS

verify_checksums() {
  cd $ARTIFACT_DIR
  sha256sum -c $CHECKSUM_FILE
}

list_python_packages() {
  python3 -m pip list --format=freeze | sort | head -n 40
}

check_disk_inodes() {
  df -i /opt/starv | tail -n 1 | awk '{print $5}'
}

list_python_packages > /tmp/installed_pkgs.txt
INODE_PCT=$(check_disk_inodes)
printf 'Checked installed packages and inode usage: %s\n' $INODE_PCT
