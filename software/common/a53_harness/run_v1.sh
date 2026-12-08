#!/usr/bin/env bash
# Cereals v1 CPU baselines on the KV260 (4 x Cortex-A53): check the package, verify every bundle bit-exact at 1 and
# 4 threads, then measure each workload at 1 and 4 threads with OMP_WAIT_POLICY ACTIVE and PASSIVE. Each configuration
# is two passes of run.py, each a complete run of the binary (bundle verified, one warm-up pass over the bundle, then
# WINDOWS windows of WINDOW_SECONDS s):
#   timing  no power sampler and no telemetry while the benchmark runs (run.py reads the sensors before and after);
#           the reported median and sustained time per unit come from it;
#   energy  (only with POWER_INPUT) the INA260 read by a separate nice-19 process (sampling.py) every CADENCE s;
#           energy per unit = window energy / units in the window.
# run.py takes the board lock, pins the benchmark's cores with taskset, refuses a pass at >= 80 C and records the
# manifest of each pass.
#
# The package (software/common/a53_harness/cereals_v1.py package) holds one static binary per workload,
# bin/a53-<workload> (software/<workload>/ARM_A53), and bin/legacy-a53 (the superseded baselines of examples/baselines,
# timed for the "old A53" column); binary_for picks the one that holds each app.
#
# Run from the extracted package, as root, on /tmp (RAM), with the board idle (no other
# accelerator client) and after tools/fpga/board/health_check.sh:
#   sudo ./run_v1.sh /tmp/cpu-v1/results
# Environment (all optional):
#   WORKLOADS  "dip240 dip144 pyrlk180 pyrlk144 gbp120 gbp96 pixelrnn pixelrnn-encoder fvit6 fvit3" + the optimised
#              PixelRNN / GBP-DFF apps (pixelrnn-opt*, gbp*-opt*, gbp120*-nyu0195; see APP below) (default: all)
#   THREADS    "1 4"            POLICIES "ACTIVE PASSIVE"     WINDOW_SECONDS 30     WINDOWS 5
#   POWER_INPUT  the confirmed VCC_SOM hwmon power1_input (microwatts), e.g. /sys/class/hwmon/hwmonX/power1_input;
#                without it only the timing pass runs
#   CADENCE    the energy pass's power-read interval in s (default 0.05; the INA260 updates every ~8.8 ms)
#   PASSES     run.py --passes (default: timing, then energy when POWER_INPUT is set)
#   SKIP_VERIFY=1  skip step 2 (each pass still verifies its own bundle before timing)
#   PL_EMPTY=1     measure with the programmable logic EMPTY (no overlay, no cereals_linux; e.g. after rmmod,
#                  fpgautil -R -n Full, xmutil loadapp k26-starter-kits; xmutil unloadapp): run.py --pl-empty checks
#                  it before every timed run and records pl_state in each manifest; /dev/cereals is not needed
# Results: <out>/verify/<bundle>-<threads>t/correctness.json; <out>/<workload>-<threads>t-<policy>/{build.log,
# passes.json, timing/{timing.csv, manifest.json, correctness.json, run.log}, energy/{the same, power.csv,
# sampler.log}}; summarise with summarize.py (time from timing/, energy from energy/).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?usage: run_v1.sh <out_dir>}
binary_for() {
  case $1 in
    dip-s10) echo "$HERE/bin/a53-dip" ;;
    pyrlk) echo "$HERE/bin/a53-pyrlk" ;;
    gbp-dff-opt|gbp-dff-opt-recip|gbp-dff-opt-neon) echo "$HERE/bin/a53-gbp_dff" ;;
    pixelrnn-opt|pixelrnn-opt-encoder|pixelrnn-opt-q|pixelrnn-opt-q-encoder) echo "$HERE/bin/a53-pixelrnn" ;;
    fvit-stt) echo "$HERE/bin/a53-fvit" ;;
    *) echo "$HERE/bin/legacy-a53" ;;
  esac
}
WORKLOADS=${WORKLOADS:-dip240 dip144 pyrlk180 pyrlk144 gbp120 gbp96 pixelrnn pixelrnn-encoder fvit6 fvit3
pixelrnn-opt-encoder pixelrnn-opt-q-encoder pixelrnn-opt gbp120-opt gbp96-opt gbp120-opt-recip gbp96-opt-recip
gbp120-nyu0195 gbp120-opt-nyu0195 gbp120-opt-recip-nyu0195 gbp120-opt-neon gbp96-opt-neon gbp120-opt-neon-nyu0195}
THREADS=${THREADS:-1 4}
POLICIES=${POLICIES:-ACTIVE PASSIVE}
SECONDS_PER_WINDOW=${WINDOW_SECONDS:-30}
WINDOWS=${WINDOWS:-5}

declare -A APP=(
  [dip240]=dip-s10 [dip144]=dip-s10 [pyrlk180]=pyrlk [pyrlk144]=pyrlk [gbp120]=gbp-dff [gbp96]=gbp-dff
  [pixelrnn]=pixelrnn [pixelrnn-encoder]=pixelrnn-encoder [fvit6]=fvit-stt [fvit3]=fvit-stt
  [pixelrnn-opt-encoder]=pixelrnn-opt-encoder [pixelrnn-opt-q-encoder]=pixelrnn-opt-q-encoder [pixelrnn-opt]=pixelrnn-opt
  [gbp120-opt]=gbp-dff-opt [gbp96-opt]=gbp-dff-opt [gbp120-opt-recip]=gbp-dff-opt-recip [gbp96-opt-recip]=gbp-dff-opt-recip
  [gbp120-nyu0195]=gbp-dff [gbp120-opt-nyu0195]=gbp-dff-opt [gbp120-opt-recip-nyu0195]=gbp-dff-opt-recip
  [gbp120-opt-neon]=gbp-dff-opt-neon [gbp96-opt-neon]=gbp-dff-opt-neon [gbp120-opt-neon-nyu0195]=gbp-dff-opt-neon)
declare -A BUNDLE=(
  [dip240]=dip-s10-240-drone [dip144]=dip-s10-144-drone [pyrlk180]=pyrlk-180 [pyrlk144]=pyrlk-144
  [gbp120]=gbp-dff-120 [gbp96]=gbp-dff-96 [pixelrnn]=pixelrnn-packed [pixelrnn-encoder]=pixelrnn-packed
  [fvit6]=fvit-stt-p6 [fvit3]=fvit-stt-p3
  [pixelrnn-opt-encoder]=pixelrnn-packed [pixelrnn-opt-q-encoder]=pixelrnn-packed [pixelrnn-opt]=pixelrnn-packed
  [gbp120-opt]=gbp-dff-120 [gbp96-opt]=gbp-dff-96 [gbp120-opt-recip]=gbp-dff-120 [gbp96-opt-recip]=gbp-dff-96
  [gbp120-nyu0195]=gbp-dff-120 [gbp120-opt-nyu0195]=gbp-dff-120 [gbp120-opt-recip-nyu0195]=gbp-dff-120
  [gbp120-opt-neon]=gbp-dff-120 [gbp96-opt-neon]=gbp-dff-96 [gbp120-opt-neon-nyu0195]=gbp-dff-120)
# GBP-DFF timed on one case (the array's benchmark case); the others cycle over the 26 cases.
declare -A GBP_CASE=([gbp120-nyu0195]=nyu0195 [gbp120-opt-nyu0195]=nyu0195 [gbp120-opt-recip-nyu0195]=nyu0195
  [gbp120-opt-neon-nyu0195]=nyu0195)
# Every bundle of the package is verified, the synthetic DIP clips included (they are not timed).
VERIFY="dip-s10:dip-s10-240-drone dip-s10:dip-s10-240-synth dip-s10:dip-s10-144-drone dip-s10:dip-s10-144-synth
pyrlk:pyrlk-180 pyrlk:pyrlk-144 gbp-dff:gbp-dff-120 gbp-dff:gbp-dff-96 pixelrnn:pixelrnn-packed
fvit-stt:fvit-stt-p6 fvit-stt:fvit-stt-p3 pixelrnn-opt:pixelrnn-packed pixelrnn-opt-q:pixelrnn-packed
gbp-dff-opt:gbp-dff-120 gbp-dff-opt:gbp-dff-96 gbp-dff-opt-recip:gbp-dff-120 gbp-dff-opt-recip:gbp-dff-96
gbp-dff-opt-neon:gbp-dff-120 gbp-dff-opt-neon:gbp-dff-96"

[ "$(uname -m)" = aarch64 ] || { echo "run on the KV260" >&2; exit 1; }
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run_v1.log") 2>&1
echo "== $(date -u +%FT%TZ) run_v1.sh in $HERE; workloads: $WORKLOADS; threads: $THREADS; policies: $POLICIES;" \
     "${WINDOWS} x ${SECONDS_PER_WINDOW} s; PL_EMPTY=${PL_EMPTY:-0}; POWER_INPUT=${POWER_INPUT:-none}" \
     "CADENCE=${CADENCE:-0.05} PASSES=${PASSES:-default}"

echo "== 1. package checksums"
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS) && echo "SHA256SUMS OK"
sha256sum "$HERE"/bin/* | tee "$OUT/binary.sha256"

if [ "${SKIP_VERIFY:-0}" != 1 ]; then
  echo "== 2. bit-exact verification (1 and 4 threads)"
  for t in 1 4; do
    for v in $VERIFY; do
      app=${v%%:*}; b=${v#*:}
      case $app in *-opt*) d=$OUT/verify/$b-$app-${t}t ;; *) d=$OUT/verify/$b-${t}t ;; esac
      OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE taskset --cpu-list "0-$((t - 1))" \
        "$(binary_for "$app")" "$app" "$HERE/bundles/$b" "$d" "$t" verify
    done
  done
fi

echo "== 3. timing and energy passes"
POWER=()
[ -n "${POWER_INPUT:-}" ] && POWER=(--power-input "$POWER_INPUT" --cadence "${CADENCE:-0.05}")
[ -n "${PASSES:-}" ] && POWER+=(--passes "$PASSES")
PL=()
[ "${PL_EMPTY:-0}" = 1 ] && PL=(--pl-empty)
for w in $WORKLOADS; do
  [ -n "${APP[$w]:-}" ] || { echo "unknown workload $w" >&2; exit 1; }
  for t in $THREADS; do
    for p in $POLICIES; do
      echo "-- $(date -u +%T) $w: ${APP[$w]} ${BUNDLE[$w]}, $t thread(s), OMP_WAIT_POLICY=$p"
      env ${GBP_CASE[$w]:+CEREALS_GBP_CASE=${GBP_CASE[$w]}} python3 "$HERE/run.py" "${APP[$w]}" --board --binary "$(binary_for "${APP[$w]}")" --bundle "$HERE/bundles/${BUNDLE[$w]}" \
        --threads "$t" --omp-wait "$p" --seconds "$SECONDS_PER_WINDOW" --windows "$WINDOWS" \
        --out "$OUT/$w-${t}t-$p" "${POWER[@]}" "${PL[@]}"
      for d in "$OUT/$w-${t}t-$p"/*/; do echo "   $(basename "$d"): $(tail -n 1 "$d/run.log")"; done
    done
  done
done
echo "== $(date -u +%FT%TZ) done; results in $OUT"
