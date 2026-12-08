#!/usr/bin/env bash
# Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/scripts/campaign2.sh).
# Copied unchanged as the record of how the published Jetson numbers were taken; only this note was added.
# Paths are those of the board folder ~/cereals-baselines-20261021, staged by cereals-benchmarks'
# jetson/stage.sh (software/common/jetson_harness/README.md).
#
# Second Jetson campaign (22 Oct 2026): the tuned DIP, GBP-DFF and Orin fViT ports, and the vendor tier
# (VPI PyrLK, TensorRT fViT on the GPU and on Orin's DLA). Same protocol as campaign.sh: five 30 s windows
# per run under module-power sampling; per power mode, fixed clocks first, then default clock scaling. The
# desktop is off throughout; power mode, clocks and desktop are restored on exit, also after a failure.
# Start with the board's own clocks (clocks.sh restore), or the per-mode store below saves fixed clocks.
#   nohup examples/gpu/campaign2.sh > campaign2.log 2>&1 &
set -uo pipefail
ROOT=$HOME/cereals-baselines-20261021; cd "$ROOT"
OUT=$ROOT/build/gpu/campaign2-$(date +%Y%m%d-%H%M); mkdir -p "$OUT"
SECS=${SECS:-30}; WINDOWS=${WINDOWS:-5}
if [[ $(tr -d '\0' </proc/device-tree/model) == *Nano* ]]; then NANO=1; MODES=(0 1); GBPV=fused; else NANO=0; MODES=(0); GBPV=graph; fi
MODE0=$(sudo -n nvpmodel -q 2>/dev/null | tail -1)
restore() {
    [[ -n ${MODE_FILE:-} ]] && examples/gpu/clocks.sh restore "$MODE_FILE" >/dev/null 2>&1
    sudo -n nvpmodel -m "$MODE0" </dev/null >/dev/null 2>&1
    examples/gpu/clocks.sh restore >/dev/null 2>&1
    sudo -n systemctl isolate graphical.target
    echo "restored power mode $MODE0, clocks and desktop $(date -u +%FT%TZ)"
}
trap restore EXIT
pgrep -af "pixelrnn_gpu|dip_gpu|lkpyr_gpu|lkpyr_vpi|fvit_gpu|fvit_trt|gbp_gpu|jetson_run|trtexec" && { echo "another GPU client is running"; exit 1; }
echo "campaign2 $OUT: workloads ${WORKLOADS:-all}, modes ${MODES[*]}, $WINDOWS x $SECS s, start $(date -u +%FT%TZ)"
sudo -n systemctl isolate multi-user.target; sleep 20
run() {   # run NAME WORKLOAD BINARY ARGS...
    local name=$1 workload=$2; shift 2
    if python3 examples/gpu/jetson_run.py --out "$OUT/$name" --workload "$workload" --label "$name" \
        --hash build/baselines/dip/dip_frames.bin --hash build/gbp/timing/stack.u8 -- "$@" > "$OUT/$name.log" 2>&1
    then echo "OK   $name $(grep -h -E "PASS|accuracy" "$OUT/$name/run.log" | head -1)"; else echo "FAIL $name (see $OUT/$name.log)"; fi
}
D=(build/gpu/dip_gpu build/baselines/dip/dip_frames.bin {OUT} bench "$SECS" "$WINDOWS")
L=(build/gpu/lkpyr_vpi build/baselines/dip/dip_frames.bin {OUT} bench "$SECS" "$WINDOWS")
V=(build/gpu/fvit_gpu {OUT} bench "$SECS" "$WINDOWS")
B=(build/gpu/gbp_gpu build/gbp/cases build/gbp/timing {OUT} bench "$SECS" "$WINDOWS")
WORKLOADS=${WORKLOADS:-"dip gbp fvit vpi trt"}
has() { [[ " $WORKLOADS " == *" $1 "* ]]; }
T=(build/gpu/fvit_trt {OUT} bench "$SECS" "$WINDOWS")
trt_runs() {   # trt_runs CLOCKS: TensorRT fViT, best GPU engine (FP16 allowed; TensorRT picks FP32/TF32 kernels)
    run "mode$m-$1-fvit-trt" fvit-encoder "${T[@]}" build/gpu/trt/fvit_mmfp16_gpu.engine
    (( NANO )) && return
    run "mode$m-$1-fvit-trt-int8qdq" fvit-encoder "${T[@]}" build/gpu/trt/fvit_qdq17_gpu.engine
    run "mode$m-$1-fvit-trt-dla-fp16" fvit-encoder "${T[@]}" build/gpu/trt/fvit_mmfp16_dla.engine dla
}
for m in "${MODES[@]}"; do
    sudo -n nvpmodel -m "$m" </dev/null || { echo "power mode $m unavailable"; continue; }
    sleep 10; MODE_FILE=$OUT/clocks-mode$m.conf
    echo "== mode $m: $(sudo -n nvpmodel -q 2>/dev/null | grep "Power Mode") $(date -u +%FT%TZ)"
    sudo -n jetson_clocks --store "$MODE_FILE" && sudo -n jetson_clocks && sleep 5
    for c in fixed dvfs; do
        [[ $c == dvfs ]] && { sudo -n jetson_clocks --restore "$MODE_FILE"; sleep 5; }
        has dip  && run "mode$m-$c-dip-col-graph"   dip "${D[@]}" col-graph
        has gbp  && run "mode$m-$c-gbp-$GBPV"       gbp "${B[@]}" "$GBPV"
        has fvit && (( ! NANO )) && run "mode$m-$c-fvit-multi" fvit-encoder "${V[@]}" multi
        has vpi  && run "mode$m-$c-lkpyr-vpi"       lkpyr "${L[@]}"
        has trt  && trt_runs "$c"
    done
done
echo "CAMPAIGN_DONE $(date -u +%FT%TZ)"
