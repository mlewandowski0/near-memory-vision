#!/usr/bin/env bash
# Build the measured design (x2) and every ablation variant for the host simulator (build.sh lists them), run each at
# 1, 3 and 6 passes (crop 0 stage by stage + the 16 latents, strict simulator with LDG and BCAST hazards) and time it
# with list_model.py. Results: build/fvit/results/<variant>_p<passes>/{log,model}.txt, the trace files of
# fvit_iob.cpp, and summary.md (software/fvit/cereals/summarize.py).
#   software/fvit/cereals/run_all.sh [VARIANT ...]          (default: all twelve, x2 first)
set -euo pipefail
cd "$(dirname "$0")/../../.."
names=("$@"); [[ ${#names[@]} -eq 0 ]] && names=(x2 x2b8 x1 a6 a5 a4 a3 a2 a1 s2 s1sel s1)
py=$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo python3 )
out=build/fvit/results; mkdir -p "$out"
for v in "${names[@]}"; do software/fvit/cereals/build.sh "$v" >/dev/null; done
for v in "${names[@]}"; do
  for p in 1 3 6; do
    (d=$out/${v}_p$p; mkdir -p "$d"
     env CEREALS_SIM_STRICT=1 CEREALS_SIM_LDG_HAZARD=1 CEREALS_SIM_BCAST_HAZARD=1 \
       build/fvit/fvit_sim_"$v" build/fvit/tinystt_v4_layoutA.bin $p "$d" > "$d/log.txt" 2>&1 || true
     PYTHONPATH=simulation $py software/fvit/cereals/list_model.py "$d" --json "$d/model.json" > "$d/model.txt" 2>&1 || true) &
  done
done
wait
$py software/fvit/cereals/summarize.py "$out" "${names[@]}" | tee "$out/summary.md"
