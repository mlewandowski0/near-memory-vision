#!/usr/bin/env bash
# Check every readable workload program and regenerate every report.
#
#   software/common/readable/run_all.sh            # tests only (about 1 minute)
#   software/common/readable/run_all.sh --reports  # tests, then every REPORT.md and figure (a few minutes)
#
# Each workload's tests run in their own pytest process: the workloads use the same plain module names (layout,
# program, test_identity), which must not share one interpreter. Run from anywhere; it changes to the repository root.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${PY:-.venv/bin/python}
export PYTHONPATH=simulation:software/common PYTHONDONTWRITEBYTECODE=1

WORKLOADS=(dip pixelrnn pyrlk gbp_dff fvit cnns)
status=0
"$PY" -m pytest -q -p no:cacheprovider software/common/readable || status=1
for w in "${WORKLOADS[@]}"; do
  echo "== $w"
  "$PY" -m pytest -q -p no:cacheprovider "software/$w/readable" || status=1
done

if [[ "${1:-}" == "--reports" ]]; then
  for w in "${WORKLOADS[@]}"; do
    script=software/$w/readable/make_report.py
    [[ -f $script ]] || script=software/$w/readable/make_reports.py
    echo "== report: $w"
    "$PY" "$script" || status=1
  done
  "$PY" software/common/readable/make_index.py || status=1
fi
exit $status
