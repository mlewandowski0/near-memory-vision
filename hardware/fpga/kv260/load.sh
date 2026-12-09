#!/usr/bin/env bash
# Load the Cereals v1 image on a KV260 (on the board, as root, from the repository root):
#   sudo hardware/fpga/kv260/load.sh <kit directory>
# <kit directory> is the unpacked cereals_v1_kv260 kit from the repository's Releases page. Build the driver first
# (make -C hardware/fpga/linux module-200mhz). The script checks the kit's hashes, replaces whatever is loaded in
# the FPGA, loads the image, inserts the driver and stops unless both FPGA clocks read 200 MHz.
set -euo pipefail
KIT=$(readlink -f "${1:?usage: load.sh <kit directory>}")
HERE=$(cd "$(dirname "$0")" && pwd)
KO=$HERE/../linux/cereals_linux.ko
[[ -f $KO ]] || { echo "build the driver first: make -C hardware/fpga/linux module-200mhz"; exit 1; }
(cd "$KIT" && sha256sum -c --quiet SHA256SUMS)
if lsmod | grep -q '^cereals_linux'; then
  if fuser /dev/cereals >/dev/null 2>&1; then echo "/dev/cereals is in use: stop that program first"; exit 2; fi
  rmmod cereals_linux
fi
if [[ -d /sys/kernel/config/device-tree/overlays/Full ]]; then fpgautil -R -n Full; fi
xmutil unloadapp >/dev/null 2>&1 || true
sleep 1
sync
fpgautil -b "$KIT/cereals_lv1_200mhz.bit.bin" -o "$KIT/cereals_lv1_200mhz.dtbo" -f Full -n Full
sleep 1
insmod "$KO" tx_bytes=16777216 rx_bytes=2097152
sleep 1
p0=$(cat /sys/kernel/debug/clk/pl0_ref/clk_rate); p1=$(cat /sys/kernel/debug/clk/pl1_ref/clk_rate)
echo "FPGA clocks: $p0 Hz and $p1 Hz"
[[ $p0 == 199999998 && $p1 == 199999998 ]] || { echo "CLOCK MISMATCH: run unload.sh and do not use the image"; exit 3; }
ls -l /dev/cereals
echo IMAGE_LOADED
