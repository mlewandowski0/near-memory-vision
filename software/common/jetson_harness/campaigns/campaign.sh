#!/usr/bin/env bash
# Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/scripts/campaign.sh).
# Copied unchanged as the record of how the published Jetson numbers were taken; only this note was added.
# Paths are those of the board folder ~/cereals-baselines-20261021, staged by cereals-benchmarks'
# jetson/stage.sh (software/common/jetson_harness/README.md).
#
# Jetson GPU campaign (WORKLOADS, default all five): five 30 s windows per run under module-power sampling.
# For each power mode: fixed clocks (jetson_clocks) for the optimised and the naive variant of each
# workload, then default clock scaling for the optimised variant. The desktop is off throughout; the
# power mode, clocks and desktop are restored on exit, also after a failure.
#   nohup examples/gpu/campaign.sh > campaign.log 2>&1 &
set -uo pipefail
ROOT=$HOME/cereals-baselines-20261021; cd "$ROOT"
OUT=$ROOT/build/gpu/campaign-$(date +%Y%m%d-%H%M); mkdir -p "$OUT"
SECS=${SECS:-30}; WINDOWS=${WINDOWS:-5}
if [[ $(tr -d '\0' </proc/device-tree/model) == *Nano* ]]; then MODES=(0 1); CG=8; else MODES=(0); CG=1; fi
MODE0=$(sudo -n nvpmodel -q 2>/dev/null | tail -1)
restore() {
    [[ -n ${MODE_FILE:-} ]] && examples/gpu/clocks.sh restore "$MODE_FILE" >/dev/null 2>&1
    sudo -n nvpmodel -m "$MODE0" </dev/null >/dev/null 2>&1
    examples/gpu/clocks.sh restore >/dev/null 2>&1
    sudo -n systemctl isolate graphical.target
    echo "restored power mode $MODE0, clocks and desktop $(date -u +%FT%TZ)"
}
trap restore EXIT
pgrep -af "pixelrnn_gpu|dip_gpu|lkpyr_gpu|fvit_gpu|gbp_gpu|jetson_run" && { echo "another GPU client is running"; exit 1; }
echo "campaign $OUT: workloads ${WORKLOADS:-all}, modes ${MODES[*]}, PixelRNN cg=$CG, $WINDOWS x $SECS s, start $(date -u +%FT%TZ)"
sudo -n systemctl isolate multi-user.target; sleep 20
run() {   # run NAME WORKLOAD BINARY ARGS...
    local name=$1 workload=$2; shift 2
    if python3 examples/gpu/jetson_run.py --out "$OUT/$name" --workload "$workload" --label "$name" \
        --hash build/pixelrnn-packed/inputs.f32 --hash build/pixelrnn-packed/weights.i8 \
        --hash build/baselines/dip/dip_frames.bin --hash build/gbp/timing/stack.u8 -- "$@" > "$OUT/$name.log" 2>&1
    then echo "OK   $name $(grep -h PASS "$OUT/$name/run.log" | head -1)"; else echo "FAIL $name (see $OUT/$name.log)"; fi
}
P=(build/gpu/pixelrnn_gpu build/pixelrnn-packed {OUT} bench "$SECS" "$WINDOWS")
D=(build/gpu/dip_gpu build/baselines/dip/dip_frames.bin {OUT} bench "$SECS" "$WINDOWS")
L=(build/gpu/lkpyr_gpu build/baselines/dip/dip_frames.bin {OUT} bench "$SECS" "$WINDOWS")
V=(build/gpu/fvit_gpu {OUT} bench "$SECS" "$WINDOWS")
B=(build/gpu/gbp_gpu build/gbp/cases build/gbp/timing {OUT} bench "$SECS" "$WINDOWS")
WORKLOADS=${WORKLOADS:-"pixelrnn dip lkpyr fvit gbp"}
has() { [[ " $WORKLOADS " == *" $1 "* ]]; }
for m in "${MODES[@]}"; do
    sudo -n nvpmodel -m "$m" </dev/null || { echo "power mode $m unavailable"; continue; }
    sleep 10; MODE_FILE=$OUT/clocks-mode$m.conf
    echo "== mode $m: $(sudo -n nvpmodel -q 2>/dev/null | grep "Power Mode") $(date -u +%FT%TZ)"
    sudo -n jetson_clocks --store "$MODE_FILE" && sudo -n jetson_clocks && sleep 5
    # Fixed clocks: the optimised variant, then the naive one (kernel per stage, no graph) where there is one.
    has pixelrnn && run "mode$m-fixed-pixelrnn-graph-cg$CG" pixelrnn-encoder "${P[@]}" graph "$CG"
    has pixelrnn && run "mode$m-fixed-pixelrnn-stream-cg1"  pixelrnn-encoder "${P[@]}" stream 1
    has dip      && run "mode$m-fixed-dip-tiled-graph"      dip "${D[@]}" tiled-graph
    has dip      && run "mode$m-fixed-dip-stream"           dip "${D[@]}" stream
    has lkpyr    && run "mode$m-fixed-lkpyr-graph"          lkpyr "${L[@]}" graph
    has lkpyr    && run "mode$m-fixed-lkpyr-stream"         lkpyr "${L[@]}" stream
    has fvit     && run "mode$m-fixed-fvit-block"           fvit-encoder "${V[@]}"
    has gbp      && run "mode$m-fixed-gbp-graph"            gbp "${B[@]}" graph
    has gbp      && run "mode$m-fixed-gbp-stream"           gbp "${B[@]}" stream
    sudo -n jetson_clocks --restore "$MODE_FILE"; sleep 5
    # Default clock scaling: the optimised variants.
    has pixelrnn && run "mode$m-dvfs-pixelrnn-graph-cg$CG"  pixelrnn-encoder "${P[@]}" graph "$CG"
    has dip      && run "mode$m-dvfs-dip-tiled-graph"       dip "${D[@]}" tiled-graph
    has lkpyr    && run "mode$m-dvfs-lkpyr-graph"           lkpyr "${L[@]}" graph
    has fvit     && run "mode$m-dvfs-fvit-block"            fvit-encoder "${V[@]}"
    has gbp      && run "mode$m-dvfs-gbp-graph"             gbp "${B[@]}" graph
done
echo "CAMPAIGN_DONE $(date -u +%FT%TZ)"
