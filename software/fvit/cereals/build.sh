#!/usr/bin/env bash
# Build the fViT program (software/fvit/cereals/fvit_iob.cpp) for the cereals-v1 60 x 60 image. `make` in this
# folder calls it; README.md "Build and run" lists the targets.
#   software/fvit/cereals/build.sh [VARIANT] [sim|native|cross]
# VARIANT: x2 (default) is the measured design and needs no switches. The others rebuild the ablation of README.md
# ("Ablation"); each removes optimisations from x2:
#   x2b8   x2 with 8 LDG.TILE bands (for an image without the 10-band LDG.TILE)
#   x1     x2 without IMPORT.REPL.SEL in the packers
#   a6     x1 without the pipelined embedding                                (attention fully optimised)
#   a5     a6 with the score MACs in a REPEAT
#   a4     a5 with v2's pass-1 ReLU-and-shift
#   a3     a4 with the parked frames' STGs in kernels of their own
#   a2     a3 with the duplicated quad-1 q / k words made by the qkv layer
#   a1     a2 with K / V parked after the qkv layer
#   s2     a1 with v2's 24-bit q / k / v requantisation                     (stage 2: heads in lanes, nothing else)
#   s1     stage 1: v2's attention, K / V through the host every pass (26-cycle packers)
#   s1sel  s1 with IMPORT.REPL.SEL in the packers
# FVIT_FLAGS (environment) adds compiler flags. The positive switches of 59ff25a9 (-DFVIT_REQ_FAST ... -DFVIT_PACK_SEL,
# as in results/lv1_board_20261024/harness/build_lv1.sh) are no longer read: with them, x2 builds the same program.
# Backends:
#   sim     host simulator modelling the iob60 / cereals-v1 image (-DCEREALS_IOB60: SPILL.CHIP, 12-pixel fetch beats,
#           3 frame slots, strict removed words): build/fvit/fvit_sim_VARIANT
#   native  the KV260 program, built on the board (g++ 11.4, -mcpu=cortex-a53, the final2 transport switches
#           CEREALS_LITE_BARRIERS and CEREALS_DMA_LEAN): build/fvit/fvit_VARIANT. This is how the measured binary was made.
#   cross   the same program cross-compiled on the workstation with $CROSS_CXX (default aarch64-linux-gnu-g++; the
#           Makefile runs it in an Ubuntu 22.04 container whose g++ 11.4.0 is the board's): build/fvit/fvit_VARIANT.aarch64
# The model archive must be at build/fvit/tinystt_v4_layoutA.bin (../reference/fetch_archive.sh puts it there; this
# script calls it). Prints the binary path.
set -euo pipefail
variant=${1:-x2}; backend=${2:-sim}
declare -A V=(
  [x2]=""
  [x2b8]="-DFVIT_BANDS=8"
  [x1]="-DFVIT_NO_PACK_SEL"
  [a6]="-DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE"
  [a5]="-DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE -DFVIT_NO_UNROLL"
  [a4]="-DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE -DFVIT_NO_UNROLL -DFVIT_NO_RELU_FAST"
  [a3]="-DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE -DFVIT_NO_UNROLL -DFVIT_NO_RELU_FAST -DFVIT_NO_STG_FILL"
  [a2]="-DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE -DFVIT_NO_UNROLL -DFVIT_NO_RELU_FAST -DFVIT_NO_STG_FILL -DFVIT_NO_DUP_MOVE"
  [a1]="-DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE -DFVIT_NO_UNROLL -DFVIT_NO_RELU_FAST -DFVIT_NO_STG_FILL -DFVIT_NO_DUP_MOVE -DFVIT_NO_OVERLAP"
  [s2]="-DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE -DFVIT_NO_UNROLL -DFVIT_NO_RELU_FAST -DFVIT_NO_STG_FILL -DFVIT_NO_DUP_MOVE -DFVIT_NO_OVERLAP -DFVIT_NO_REQ_FAST"
  [s1]="-DFVIT_KV_HOST -DFVIT_NO_PACK_SEL -DFVIT_NO_EMBED_PIPE"
  [s1sel]="-DFVIT_KV_HOST -DFVIT_NO_EMBED_PIPE"
)
[[ -v V[$variant] ]] || { echo "ERROR: unknown variant $variant (${!V[*]})" >&2; exit 1; }
cd "$(dirname "$0")/../../.."
out=build/fvit; mkdir -p "$out"
software/fvit/reference/fetch_archive.sh >&2
hs=hardware/fpga/hostsim
flags=(-O2 -std=c++17 -Wall -Wextra -Wno-unused-function -Wno-dangling-reference -DCEREALS_NO_MOV_GAPS -DCEREALS_IMEM_WORDS=8192
       -DCEREALS_KC_BASE=64 -DCEREALS_PPA=10 -DCEREALS_GAP_PLANE=1023 -DCEREALS_LDG_TILE_BURST -DCEREALS_BCAST_INDEXED
       -Ihardware/fpga/host -Ihardware/fpga/linux ${V[$variant]} ${FVIT_FLAGS:-})
if [[ $(uname -m) == aarch64 || $backend == cross ]]; then flags+=(-mcpu=cortex-a53); fi
cxx=g++
case "$backend" in
 sim) flags+=(-DCEREALS_HOST_SIM -DCEREALS_IOB60 -I"$hs/xinc"); sources=("$hs/sim_backend.cpp"); name=fvit_sim_$variant;;
 native) flags+=(-DCEREALS_LINUX -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN)
         sources=(hardware/fpga/host/driver.cpp hardware/fpga/linux/linux_xilinx_compat.cpp); name=fvit_$variant;;
 cross) flags+=(-DCEREALS_LINUX -DCEREALS_LITE_BARRIERS -DCEREALS_DMA_LEAN); cxx=${CROSS_CXX:-aarch64-linux-gnu-g++}
        sources=(hardware/fpga/host/driver.cpp hardware/fpga/linux/linux_xilinx_compat.cpp); name=fvit_$variant.aarch64;;
 *) echo "ERROR: backend must be sim, native or cross" >&2; exit 1;;
esac
"$cxx" "${flags[@]}" software/fvit/cereals/fvit_iob.cpp "${sources[@]}" -o "$out/$name"
echo "$out/$name"
