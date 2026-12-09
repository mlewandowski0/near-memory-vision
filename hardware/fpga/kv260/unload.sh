#!/usr/bin/env bash
# Remove the Cereals v1 image and return the KV260 to its stock application (on the board, as root):
#   sudo hardware/fpga/kv260/unload.sh
set -euo pipefail
if fuser /dev/cereals >/dev/null 2>&1; then echo "/dev/cereals is in use: stop that program first"; exit 2; fi
if lsmod | grep -q '^cereals_linux'; then rmmod cereals_linux; fi
if [[ -d /sys/kernel/config/device-tree/overlays/Full ]]; then fpgautil -R -n Full; fi
xmutil loadapp k26-starter-kits >/dev/null 2>&1 || true
echo IMAGE_UNLOADED
