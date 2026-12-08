#!/usr/bin/env bash
# Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/scripts/campaign3.sh).
# Copied unchanged as the record of how the published Jetson numbers were taken; only this note was added.
# Paths are those of the board folder ~/cereals-baselines-20261021, staged by cereals-benchmarks'
# jetson/stage.sh (software/common/jetson_harness/README.md).
#
# Third Jetson campaign (22 Oct 2026): the tinySTT v4 encoder, the redesigned fViT, at 1, 3 and 6 passes, with the
# fastest bit-exact port on each board (Nano: single-int; Orin: multi-dp4a, 2 tokens x 256 threads, 20 queries).
# Same protocol as campaign.sh: five 30 s windows per run under module-power sampling; per power mode, fixed clocks
# first, then default clock scaling. The desktop is off throughout; power mode, clocks and desktop are restored on
# exit, also after a failure. Start with the board's own clocks (clocks.sh restore), or the per-mode store below
# saves fixed clocks.
#   nohup examples/gpu/campaign3.sh > campaign3.log 2>&1 &
set -uo pipefail
ROOT=$HOME/cereals-baselines-20261021; cd "$ROOT"
OUT=$ROOT/build/gpu/campaign3-$(date +%Y%m%d-%H%M); mkdir -p "$OUT"
SECS=${SECS:-30}; WINDOWS=${WINDOWS:-5}
A=build/tinystt/tinystt_v4_layoutA.bin
if [[ $(tr -d '\0' </proc/device-tree/model) == *Nano* ]]; then MODES=(0 1); VAR=(single-int); else MODES=(0); VAR=(multi-dp4a 2 256 20); fi
MODE0=$(sudo -n nvpmodel -q 2>/dev/null | tail -1)
restore() {
    [[ -n ${MODE_FILE:-} ]] && examples/gpu/clocks.sh restore "$MODE_FILE" >/dev/null 2>&1
    sudo -n nvpmodel -m "$MODE0" </dev/null >/dev/null 2>&1
    examples/gpu/clocks.sh restore >/dev/null 2>&1
    sudo -n systemctl isolate graphical.target
    echo "restored power mode $MODE0, clocks and desktop $(date -u +%FT%TZ)"
}
trap restore EXIT
pgrep -af "pixelrnn_gpu|dip_gpu|lkpyr_gpu|lkpyr_vpi|fvit_gpu|fvit_trt|gbp_gpu|tinystt_gpu|jetson_run|trtexec" && { echo "another GPU client is running"; exit 1; }
echo "campaign3 $OUT: tinystt ${VAR[*]}, modes ${MODES[*]}, $WINDOWS x $SECS s, start $(date -u +%FT%TZ)"
sudo -n systemctl isolate multi-user.target; sleep 20
run() {   # run NAME WORKLOAD BINARY ARGS...
    local name=$1 workload=$2; shift 2
    if python3 examples/gpu/jetson_run.py --out "$OUT/$name" --workload "$workload" --label "$name" --hash "$A" -- "$@" \
        > "$OUT/$name.log" 2>&1
    then echo "OK   $name $(grep -h "PASS" "$OUT/$name/run.log" | head -1)"; else echo "FAIL $name (see $OUT/$name.log)"; fi
}
for m in "${MODES[@]}"; do
    sudo -n nvpmodel -m "$m" </dev/null || { echo "power mode $m unavailable"; continue; }
    sleep 10; MODE_FILE=$OUT/clocks-mode$m.conf
    echo "== mode $m: $(sudo -n nvpmodel -q 2>/dev/null | grep "Power Mode") $(date -u +%FT%TZ)"
    sudo -n jetson_clocks --store "$MODE_FILE" && sudo -n jetson_clocks && sleep 5
    for c in fixed dvfs; do
        [[ $c == dvfs ]] && { sudo -n jetson_clocks --restore "$MODE_FILE"; sleep 5; }
        for p in 1 3 6; do
            run "mode$m-$c-tinystt-p$p" tinystt-encoder build/gpu/tinystt_gpu "$A" {OUT} bench "$SECS" "$WINDOWS" "$p" "${VAR[@]}"
        done
    done
done
echo "CAMPAIGN_DONE $(date -u +%FT%TZ)"
