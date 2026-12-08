#!/usr/bin/env bash
# Remove common reproducible local build/cache artifacts. Board and paper
# evidence under build/ is deliberately preserved.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
rm -rf sim_build sim_build_* media tmp output work wvfs .Xil
rm -rf build/sim_cache   # shared simulator builds (tests/rtl/_helpers/runner.py)
find . \
  -path ./.git -prune -o \
  -path ./.venv -prune -o \
  -path ./build -prune -o \
  -type d \( -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \) \
  -exec rm -rf {} + 2>/dev/null || true
find . -maxdepth 1 -type f \
  \( -name '*.jou' -o -name 'vivado*.log' -o -name 'synth_*.log' -o -name 'patch_profile*.log' \
     -o -name 'timing_*.rpx' -o -name 'timing_*.txt' -o -name 'util*.txt' -o -name 'utilization_*.txt' \) \
  -delete
echo "clean: removed simulator builds and caches; preserved build/ evidence"
