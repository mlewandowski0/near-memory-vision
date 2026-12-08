#!/usr/bin/env bash
# Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, analysis/gpu_profiling/tools/campaign5b.sh).
# Copied unchanged as the record of how the published Jetson numbers were taken; only this note was added.
# Paths are those of the board folder ~/cereals-baselines-20261021, staged by cereals-benchmarks'
# jetson/stage.sh (software/common/jetson_harness/README.md).
#
# campaign5b.sh LIST [MODES...]: the full-protocol confirmation of improved mappings (as campaign3.sh: five 30 s windows
# per run under module-power sampling via jetson_run.py; per power mode, fixed clocks first, then default clock
# scaling; the desktop off throughout; power mode, clocks and desktop restored on exit, also after a failure).
# LIST has one run per line: NAME|WORKLOAD|BINARY ARGS... ({OUT} is the run folder; SECS and WINDOWS are filled in).
# MODES default: 0 1 on the Nano (MAXN, 5 W), 0 on the Orin. Output: ~/cereals_profiling/campaign5/run-DATE.
set -uo pipefail
LIST=$(readlink -f "$1"); shift; [[ -f $LIST ]] || { echo "no run list"; exit 1; }
ROOT=$HOME/cereals-baselines-20261021; cd "$ROOT"
P=$HOME/cereals_profiling
OUT=$P/campaign5/run-$(date +%Y%m%d-%H%M); mkdir -p "$OUT"; cp "$LIST" "$OUT/runs.list"
SECS=${SECS:-30}; WINDOWS=${WINDOWS:-5}
if [[ $(tr -d '\0' </proc/device-tree/model) == *Nano* ]]; then MODES=(${@:-0 1}); else MODES=(${@:-0}); fi
MODE0=$(sudo -n nvpmodel -q 2>/dev/null | tail -1)
BASE=$OUT/clocks-before.conf; sudo -n jetson_clocks --store "$BASE" </dev/null || exit 1
restore() {
    [[ -n ${MODE_FILE:-} ]] && sudo -n jetson_clocks --restore "$MODE_FILE" >/dev/null 2>&1
    sudo -n nvpmodel -m "$MODE0" </dev/null >/dev/null 2>&1; sleep 5
    sudo -n jetson_clocks --restore "$BASE" >/dev/null 2>&1
    sudo -n systemctl isolate graphical.target
    echo "restored power mode $MODE0, clocks and desktop $(date -u +%FT%TZ)"
}
trap restore EXIT
pgrep -u "$(id -un)" -af "pixelrnn_gpu|dip_gpu|lkpyr_gpu|lkpyr_vpi|fvit_gpu|fvit_trt|gbp_gpu|tinystt_gpu|jetson_run|trtexec|campaign[0-9]" | grep -v "campaign5" \
    && { echo "another GPU client is running"; exit 1; }
echo "campaign5b $OUT: modes ${MODES[*]}, $WINDOWS x $SECS s, start $(date -u +%FT%TZ)"
sudo -n systemctl isolate multi-user.target; sleep 20
H=(--hash build/pixelrnn-packed/inputs.f32 --hash build/pixelrnn-packed/weights.i8 --hash build/baselines/dip/dip_frames.bin
   --hash build/gbp/timing/stack.u8 --hash build/tinystt/tinystt_v4_layoutA.bin)
for m in "${MODES[@]}"; do
    sudo -n nvpmodel -m "$m" </dev/null || { echo "power mode $m unavailable"; continue; }
    sleep 10; MODE_FILE=$OUT/clocks-mode$m.conf
    echo "== mode $m: $(sudo -n nvpmodel -q 2>/dev/null | grep "Power Mode") $(date -u +%FT%TZ)"
    sudo -n jetson_clocks --store "$MODE_FILE" </dev/null && sudo -n jetson_clocks && sleep 5
    for c in fixed dvfs; do
        [[ $c == dvfs ]] && { sudo -n jetson_clocks --restore "$MODE_FILE"; sleep 5; }
        while IFS='|' read -r name workload cmd; do
            [[ -z $name || $name == \#* ]] && continue
            read -r -a a <<< "${cmd//SECS/$SECS}"; a=("${a[@]//WINDOWS/$WINDOWS}")
            n="mode$m-$c-$name"
            if python3 examples/gpu/jetson_run.py --out "$OUT/$n" --workload "$workload" --label "$n" "${H[@]}" -- "${a[@]}" > "$OUT/$n.log" 2>&1
            then echo "OK   $n $(grep -h "PASS" "$OUT/$n/run.log" | head -1)"; else echo "FAIL $n (see $OUT/$n.log)"; fi
        done < "$LIST"
    done
done
python3 examples/gpu/summarize.py "$OUT"/mode*-*/ --out "$OUT/summary" > "$OUT/summary.log" 2>&1
echo "CAMPAIGN_DONE $(date -u +%FT%TZ)"
