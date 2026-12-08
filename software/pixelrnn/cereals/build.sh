#!/usr/bin/env bash
# Build the PixelRNN M1 runner (software/pixelrnn/cereals/pixelrnn_m1.cpp). Prints the binary path. The Makefile
# beside it calls this script; the board sessions called it directly ("build.sh BIN native 10").
#   software/pixelrnn/cereals/build.sh [OUT_DIR=build/pixelrnn-m1] [sim|native] [PPA=10]   (OUT_DIR: from the repository root)
# sim:    host simulator of the iob60 image (-DCEREALS_HOST_SIM -DCEREALS_IOB60), PPA 10 (60 x 60) or 8 (48 x 48);
#         binary OUT_DIR/pixelrnn-m1-sim-ppaPPA.
# native: the KV260 build (aarch64, run on the board) against the io-boost Linux driver, with the "final2" transport
#         switches CEREALS_LITE_BARRIERS and CEREALS_DMA_LEAN of linux_xilinx_compat.cpp; binary
#         OUT_DIR/pixelrnn-m1-ppaPPA. On aarch64 -mcpu=cortex-a53 is added. (It also compiles on x86.)
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=${1:-build/pixelrnn-m1}; backend=${2:-sim}; ppa=${3:-10}; mkdir -p "$out"
hs=hardware/fpga/hostsim
flags=(-O3 -std=c++17 -Wall -Wextra -Wno-unused-function -Wno-sign-compare -Wno-unknown-pragmas -DCEREALS_NO_MOV_GAPS
       -DCEREALS_IMEM_WORDS=8192 -DCEREALS_KC_BASE=64 -DCEREALS_PPA="$ppa"
       -Ihardware/fpga/host -Ihardware/fpga/linux)
if [[ $(uname -m) == aarch64 ]]; then flags+=(-mcpu=cortex-a53); fi
case "$backend" in
 sim) flags+=(-DCEREALS_HOST_SIM -DCEREALS_IOB60 -I"$hs/xinc"); sources=("$hs/sim_backend.cpp"); name=pixelrnn-m1-sim-ppa$ppa;;
 native) flags+=(-DCEREALS_LINUX -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN)
         sources=(hardware/fpga/host/driver.cpp hardware/fpga/linux/linux_xilinx_compat.cpp); name=pixelrnn-m1-ppa$ppa;;
 *) echo "ERROR: backend must be sim or native" >&2; exit 1;;
esac
g++ "${flags[@]}" software/pixelrnn/cereals/pixelrnn_m1.cpp "${sources[@]}" -o "$out/$name"
echo "$out/$name"
