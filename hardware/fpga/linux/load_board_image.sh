#!/usr/bin/env bash
# load_board_image.sh — load a released CEREALS image on the KV260 and bind the
# native driver, in the order this board actually needs.
#
# WHY THIS EXISTS: the documented fpgautil/insmod sequence is incomplete on a
# board whose FPD_SLCR.afi_fs was left at 32-bit. The CEREALS designs drive
# M_AXI_HPM0/HPM1_FPD at 128 bits, so with a 32-bit setting every AXI-Lite read
# returns the wrong lane: the accelerator ID at 0xB0010014 reads 0, probe fails
# with -ENODEV, and the kernel reports nothing (the driver core drops -ENODEV
# silently) — no error, no /dev/cereals. PYNQ writes this register itself when
# it loads an overlay; fpgautil does not, and the value does not survive a
# reboot. Observed on kria (kernel 5.15.0-1027) on 2026-09-17.
#
# Every privileged command here is on this board's sudo NOPASSWD list, so the
# script runs as an ordinary user without prompting. It uses `sudo -n` so a
# missing rule fails loudly instead of waiting on a password prompt.
#
# Usage:
#   bash load_board_image.sh            # load image, set AXI width, insmod, verify
#   bash load_board_image.sh --unload   # rmmod, remove overlay, restore stock app
#
# Override the release directory (default: the layout beside this script) with
#   CEREALS_DEPLOY_DIR=/path/to/release-166p7/deploy
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODULE="$SCRIPT_DIR/cereals_linux.ko"
EXPECTED_HZ=166666665
AFI_FS_ADDR=0xFD615000
AFI_FS_VALUE=0x0A00   # DW_SS0_SEL=DW_SS1_SEL=2 (128-bit); also the POR default
STOCK_APP=k26-starter-kits

mode=load
if [[ "$#" -gt 1 || ( "$#" -eq 1 && "${1:-}" != --unload ) ]]; then
  echo "ERROR: usage: load_board_image.sh [--unload]" >&2; exit 2
fi
[[ "${1:-}" == --unload ]] && mode=unload

SUDO=()
if [[ "$EUID" != 0 ]]; then
  SUDO=(sudo -n)
  if ! sudo -n true 2>/dev/null && ! sudo -n xmutil listapps >/dev/null 2>&1; then
    echo "ERROR: passwordless sudo is unavailable; run the steps manually." >&2; exit 1
  fi
fi

overlay_applied() { [[ -d /sys/kernel/config/device-tree/overlays/Full ]]; }
module_loaded()   { lsmod | grep -q '^cereals_linux '; }

remove_driver_and_overlay() {
  if module_loaded; then
    # A client holding /dev/cereals open makes this fail; that protection is
    # deliberate, so surface the error rather than forcing the overlay out.
    echo "==> rmmod cereals_linux"
    "${SUDO[@]}" rmmod cereals_linux
  fi
  if overlay_applied; then
    echo "==> remove the Full overlay"
    "${SUDO[@]}" fpgautil -R -n Full
  fi
}

if [[ "$mode" == unload ]]; then
  remove_driver_and_overlay
  echo "==> restore the stock application"
  "${SUDO[@]}" xmutil loadapp "$STOCK_APP" >/dev/null
  echo "Unloaded. The stock $STOCK_APP application is loaded again."
  exit 0
fi

DEPLOY_DIR="${CEREALS_DEPLOY_DIR:-}"
if [[ -z "$DEPLOY_DIR" ]]; then
  for candidate in \
    "$SCRIPT_DIR/../release-166p7/deploy" \
    "$SCRIPT_DIR/../../build/fpga-optimized-implementation-2026-09-16/release-166p7/deploy"; do
    if [[ -d "$candidate" ]]; then DEPLOY_DIR="$(cd -- "$candidate" && pwd)"; break; fi
  done
fi
if [[ -z "$DEPLOY_DIR" || ! -d "$DEPLOY_DIR" ]]; then
  echo "ERROR: no release deploy directory; set CEREALS_DEPLOY_DIR." >&2; exit 1
fi

BIT_BIN="$DEPLOY_DIR/cereals_166p7mhz.bit.bin"
DTBO="$DEPLOY_DIR/cereals-linux-166p7mhz.dtbo"
for f in "$BIT_BIN" "$DTBO" "$DEPLOY_DIR/DEPLOY_SHA256SUMS"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done
[[ -f "$MODULE" ]] || { echo "ERROR: missing $MODULE; run 'make module' first." >&2; exit 1; }

echo "==> [1/6] verify the release files"
(cd -- "$DEPLOY_DIR" && sha256sum -c DEPLOY_SHA256SUMS >/dev/null)
echo "    $DEPLOY_DIR: hashes match"

echo "==> [2/6] release the current image"
remove_driver_and_overlay
# An XRT-owned slot makes a raw fpgautil load hang, so free it first. The
# Active_slot column is the last field: "-1" when free, otherwise "0," etc.
if "${SUDO[@]}" xmutil listapps | awk 'NR>1 && NF>0 && $NF !~ /^-1$/ {found=1} END {exit !found}'; then
  echo "    xmutil unloadapp"
  "${SUDO[@]}" xmutil unloadapp >/dev/null
fi

echo "==> [3/6] load the bitstream and overlay"
"${SUDO[@]}" fpgautil -b "$BIT_BIN" -o "$DTBO" -f Full -n Full

echo "==> [4/6] set both FPD AXI master ports to 128 bits"
"${SUDO[@]}" devmem2 "$AFI_FS_ADDR" h "$AFI_FS_VALUE" >/dev/null
# devmem2's 'w' mode does a 64-bit access that these 32-bit APB registers
# reject with a bus error, so read the low half back with 'h'.
afi_now="$("${SUDO[@]}" devmem2 "$AFI_FS_ADDR" h | sed -n 's/.*: //p' | tail -1)"
if [[ "$((afi_now))" != "$((AFI_FS_VALUE))" ]]; then
  echo "ERROR: afi_fs reads $afi_now, expected $AFI_FS_VALUE" >&2; exit 1
fi
echo "    afi_fs = $afi_now"

echo "==> [5/6] bind the driver"
"${SUDO[@]}" insmod "$MODULE"

echo "==> [6/6] verify"
probe="$("${SUDO[@]}" dmesg | grep 'cereals' | tail -1)"
if [[ ! -c /dev/cereals ]]; then
  echo "ERROR: /dev/cereals is missing; probe failed. Last kernel line:" >&2
  echo "  $probe" >&2; exit 1
fi
if [[ "$probe" != *"clocks=$EXPECTED_HZ/$EXPECTED_HZ"* ]]; then
  echo "ERROR: clocks are not $EXPECTED_HZ Hz on both PL references:" >&2
  echo "  $probe" >&2; exit 1
fi
echo "    $probe"
cat <<EOF

Loaded. /dev/cereals is ready; both PL clocks are $EXPECTED_HZ Hz.
Run the board tests with:
    bash "$SCRIPT_DIR/test.sh" board
EOF
