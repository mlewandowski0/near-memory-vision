#!/usr/bin/env bash
# Usage: bash hardware/fpga/linux/test.sh board|cocotb|emit [--match substring]
# No programming/reconfiguration, clocks, package installs or ASIC runs.
set -euo pipefail
test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$test_dir/../.." && pwd)"
mode="${1:-}"
case "$mode" in board|cocotb|emit) shift ;; *) echo "Usage: $0 board|cocotb|emit [--match substring]" >&2; exit 2 ;; esac
make -C "$test_dir" build/testbench
run_dir="$(mktemp -d "$test_dir/build/test-run-XXXXXXXX")"
date -u +%FT%TZ > "$run_dir/started_utc.txt"
sha256sum "$test_dir/testbench.cpp" "$test_dir/device.hpp" "$test_dir/cereals_uapi.h" "$test_dir/../sw/small_test/src/encoding.h" > "$run_dir/sources.sha256"
echo "Results (generated, ignored by Git): $run_dir"
if [[ "$mode" == board ]]; then
    launcher=()
    if [[ "$EUID" != 0 ]]; then launcher=(sudo); fi
    set +e
    "${launcher[@]}" "$test_dir/build/testbench" --output "$run_dir/native" "$@" 2>&1 | tee "$run_dir/run.log"
    run_status=${PIPESTATUS[0]}
elif [[ "$mode" == emit ]]; then
    "$test_dir/build/testbench" --emit --output "$run_dir/vectors" "$@"
    run_status=0
else
    "$test_dir/build/testbench" --emit --output "$run_dir/vectors" "$@"
    test_python="${CEREALS_PYTHON:-$repo_dir/.venv/bin/python}"
    if [[ ! -x "$test_python" ]]; then test_python=python3; fi
    cd -- "$repo_dir"
    set +e
    CEREALS_ASIC_RTL=0 CEREALS_SCENARIOS="$run_dir/vectors/scenarios.jsonl" CEREALS_DISCOVERY_RESULTS="$run_dir/cocotb" \
        "$test_python" -m pytest tests/rtl/test_cpp_testbench.py tests/rtl/test_axi_queue.py tests/rtl/test_news_phase.py tests/rtl/test_sequencer_optimization.py --junitxml="$run_dir/pytest.xml" -q -s 2>&1 | tee "$run_dir/run.log"
    run_status=${PIPESTATUS[0]}
    "$test_python" -m tests.rtl.test_cpp_testbench --report "$run_dir"
    report_status=$?
    if [[ "$report_status" != 0 && "$run_status" == 0 ]]; then run_status=$report_status; fi
fi
set -e
printf '%s\n' "$run_status" > "$run_dir/exit_status.txt"
if [[ "$mode" == board ]]; then echo "Report: $run_dir/native/report.html"
elif [[ "$mode" == cocotb ]]; then echo "Report: $run_dir/report.html"
fi
echo "Finished with status $run_status. Generated files: $run_dir"
exit "$run_status"
