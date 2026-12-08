#!/usr/bin/env bash
# inputs.sh — assembles the Jetson ports' inputs for a workstation check in build/jetson_inputs/ (links where the file
# already exists, the GBP-DFF conversion where it does not), then checks them against the hashes the Jetson campaigns
# recorded in their manifests. Nothing here is timed; the generators themselves are documented in
# software/common/data/README.md.
#
# Author of the conversion: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/inputs/convert.py, run in place).
#
#   software/common/jetson_harness/inputs.sh
# Sources (override with the variables):
#   PIXELRNN_BUNDLE  build/pixelrnn-packed (the 30 Sep release's diagnostic bundle: weights.i8, inputs.f32, expected.i8)
#   DIP_FRAMES       the DIP corpus dip_frames.bin (tools/dip/gen_dip_data.py; 2,948 frames of 144 x 144 in 8
#                    sequences, PyrLK uses drone144), default: this repository's hardware/fpga/host/
#   TINYSTT_ARCHIVE  build/fvit/tinystt_v4_layoutA.bin (weights and test vectors of tinySTT v4, layout A)
#   GBP_BUNDLES      the KV260's GBP-DFF S8 bundles at 96 x 96: multicase/S8/<case>/ (101 NYU cases) and S8-focus/ (the
#                    timing case), each focal_stack.raw + expected_lane{0..3}.raw (lane-interleaved 4 x 48 x 48)
#   CEREALS_BENCHMARKS  the cereals-benchmarks checkout (for convert.py)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=${OUT:-$REPO/build/jetson_inputs}
PIXELRNN_BUNDLE=${PIXELRNN_BUNDLE:-$REPO/build/pixelrnn-packed}
DIP_FRAMES=${DIP_FRAMES:-$REPO/hardware/fpga/host/dip_frames.bin}
TINYSTT_ARCHIVE=${TINYSTT_ARCHIVE:-$REPO/build/fvit/tinystt_v4_layoutA.bin}
GBP_BUNDLES=${GBP_BUNDLES:-$REPO/../cereals-io-boost/build/iob-gbp}
CEREALS_BENCHMARKS=${CEREALS_BENCHMARKS:-$REPO/../cereals-benchmarks}
mkdir -p "$OUT/gbp"
ln -sfn "$(readlink -f "$PIXELRNN_BUNDLE")" "$OUT/pixelrnn-packed"
ln -sfn "$(readlink -f "$DIP_FRAMES")" "$OUT/dip_frames.bin"
ln -sfn "$(readlink -f "$TINYSTT_ARCHIVE")" "$OUT/tinystt_v4_layoutA.bin"

# GBP-DFF: de-interleave each bundle to stack.u8 (32 x 96 x 96, plane-major) and run the A53 reference
# (tools/belief_propagation/gbp_cpu.cpp --focus-stack --mode integer) for cpu_mean.u16 (96 x 96 Q4 means).
# convert.py also checks that the array's expected bytes equal the CPU's means >> 1 on every case.
if [ ! -f "$OUT/gbp/timing/cpu_mean.u16" ]; then
    work=$OUT/gbp/work; mkdir -p "$work"
    g++ -O3 -std=c++17 -fopenmp -ffp-contract=off "$REPO/tools/belief_propagation/gbp_cpu.cpp" -o "$work/gbp_cpu"
    python3 -I "$CEREALS_BENCHMARKS/jetson/inputs/convert.py" "$GBP_BUNDLES/multicase/S8" "$OUT/gbp/cases" "$work/gbp_cpu"
    mkdir -p "$work/raw"; ln -sfn "$(readlink -f "$GBP_BUNDLES/S8-focus")" "$work/raw/S8-focus"
    python3 -I "$CEREALS_BENCHMARKS/jetson/inputs/convert.py" "$work/raw" "$work/timing" "$work/gbp_cpu"
    rm -rf "$OUT/gbp/timing"; mv "$work/timing/S8-focus" "$OUT/gbp/timing"; rm -rf "$work"
fi

# The hashes the campaigns recorded (manifest.json of every measured run), and this folder's GBP case digest.
check() { [ "$(sha256sum < "$OUT/$2" | cut -d' ' -f1)" = "$1" ] && echo "ok  $2" || { echo "BAD $2"; exit 1; }; }
check e5fcc5f186393bfac408479accd37f9d795a01c258f784a04fca71e44e2494a7 pixelrnn-packed/inputs.f32
check d001fb143bfaf21955417a14f1c9d768def65de76b25312179881e78bccf220e pixelrnn-packed/weights.i8
check 7741095c9f96b47884ebe58f40c7d3d92fb5695c2bf88ac8d293a330ec2940b6 pixelrnn-packed/expected.i8
check 71c1f466dbb09d30fadcdad4770a042cb84c6bb2268a652198ca340affa50211 dip_frames.bin
check 60d26b1b2aa24a8494882f83841723b398ba4116f9bdd59198e949ab772b5930 tinystt_v4_layoutA.bin
check 43503e60b098752c39a995142a5feca79afb1ce8f062f8aa18b2f53022070d3e gbp/timing/stack.u8
check 552bb2627cb83cd05d81e71c1f0ca0dc1f302fa8877564fd3697d84392f91c55 gbp/timing/cpu_mean.u16
# 101 cases: SHA-256 of the list of every case file's SHA-256, in sorted path order.
digest=$(cd "$OUT/gbp/cases" && find . -name '*.u16' -o -name 'stack.u8' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
[ "$digest" = 578ec5b87149add8a913eafcb671d74b9dd3ef528aafb24c2fecd0833bd201ce ] && echo "ok  gbp/cases (101 cases)" \
    || { echo "BAD gbp/cases digest $digest"; exit 1; }
echo "inputs in $OUT"
