#!/usr/bin/env bash
# Build the GBP-DFF S11 io-boost runner for one exported bundle (software/gbp_dff/cereals/export.py).
#   software/gbp_dff/cereals/build.sh BUNDLE [sim|native] [PPA]
# sim:    host simulator modelling the iob60 image (-DCEREALS_IOB60: strict removed-word checks, 12-pixel fetch
#         beats, 3 frame slots), PPA 10 (60 x 60, N = 120; default) or 8 (48 x 48, N = 96).
# native: on the KV260 (aarch64) against the io-boost Linux driver, with the "final2" transport switches
#         (CEREALS_LITE_BARRIERS, CEREALS_DMA_LEAN; linux_xilinx_compat.cpp); the io-boost path has no RX fill.
# Extra compiler flags: GBP_FLAGS (e.g. -DGBP_FOCUS_JOINED). Prints the binary path.
# Step 2 of 3 (export.py -> build.sh -> the runner); the Makefile and run_cases.sh call it.
set -euo pipefail
bundle=$(cd "${1:?bundle directory}" && pwd); backend=${2:-sim}; ppa=${3:-10}
cd "$(dirname "$0")/../../.."
hs=hardware/fpga/hostsim
flags=(-O3 -std=c++17 -Wall -Wextra -Werror -DCEREALS_NO_MOV_GAPS -DCEREALS_IMEM_WORDS=8192 -DCEREALS_KC_BASE=64
       -DCEREALS_PPA="$ppa" -I"$bundle" -Ihardware/fpga/host -Ihardware/fpga/linux ${GBP_FLAGS:-})
if [[ $(uname -m) == aarch64 ]]; then flags+=(-mcpu=cortex-a53); fi
case "$backend" in
 sim) flags+=(-DCEREALS_HOST_SIM -DCEREALS_IOB60 -I"$hs/xinc"); sources=("$hs/sim_backend.cpp"); name=gbp_iob60_sim;;
 native) flags+=(-DCEREALS_LINUX -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN)
         sources=(hardware/fpga/host/driver.cpp hardware/fpga/linux/linux_xilinx_compat.cpp); name=gbp_iob60;;
 *) echo "ERROR: backend must be sim or native" >&2; exit 1;;
esac
g++ "${flags[@]}" software/gbp_dff/cereals/gbp_iob60_runner.cpp "${sources[@]}" -o "$bundle/$name"
echo "$bundle/$name"
