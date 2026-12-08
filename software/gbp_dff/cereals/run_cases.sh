#!/usr/bin/env bash
# Every case of a directory end to end: export (Python functional check against focus_fixed + gbp_fixed, every
# level), host-simulator runner build, one io-boost list per case in the iob60 host simulator (3 passes, every
# output byte checked). At most JOBS (default 4) cases at a time, under nice.
#   software/gbp_dff/cereals/run_cases.sh CASE_DIR OUT_DIR [PPA=10]
# Writes OUT_DIR/<case>/{bundle files, export.log, hostsim.log} and OUT_DIR/summary.tsv; exit 1 if any case fails.
# `make check-all` runs it for the 26 cases at N = 120 and N = 96.
set -euo pipefail
cases=$(cd "${1:?case directory}" && pwd); out=${2:?output directory}; ppa=${3:-10}
cd "$(dirname "$0")/../../.."
mkdir -p "$out"; out=$(cd "$out" && pwd)
PY=${PY:-.venv/bin/python}
export PY ppa out
one() {
  c=$1; name=$(basename "$c" .npz); b=$out/$name; mkdir -p "$b"
  if ! nice "$PY" software/gbp_dff/cereals/export.py --ppa "$ppa" --case "$c" --out "$b" > "$b/export.log" 2>&1; then
    printf '%s\tEXPORT_FAIL\n' "$name"; return 0; fi
  bin=$(nice software/gbp_dff/cereals/build.sh "$b" sim "$ppa" 2> "$b/build.log" | tail -1) || { printf '%s\tBUILD_FAIL\n' "$name"; return 0; }
  if CEREALS_EFFECTIVE_SCRATCH_DEPTH=1024 CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1 CEREALS_SIM_LDG_HAZARD=1 \
     CEREALS_SIM_ISSUE_REG=1 nice "$bin" "$b" 3 > "$b/hostsim.log" 2>&1; then r=PASS; else r=FAIL; fi
  printf '%s\t%s\t%s\t%s\n' "$name" "$r" "$(grep -o 'mismatches [0-9]*' "$b/hostsim.log" | tail -1)" \
    "$(grep -o 'array [0-9,]* cycles, list makespan [0-9,]* cycles' "$b/export.log")"
}
export -f one
ls "$cases"/*.npz | xargs -P "${JOBS:-4}" -I{} bash -c 'one {}' | sort | tee "$out/summary.tsv"
fails=$(grep -vc $'\tPASS\t' "$out/summary.tsv" || true)
echo "cases $(wc -l < "$out/summary.tsv"), not passing $fails"
[[ $fails == 0 ]]
