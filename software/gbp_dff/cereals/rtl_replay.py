#!/usr/bin/env python3
"""Replay GBP-DFF S11 + focus at 120 x 120 on the 60 x 60 RTL (Verilator + cocotb; rtl_replay_test.py).

    .venv/bin/python software/gbp_dff/cereals/rtl_replay.py RTL_DIR CASE.npz [--iters 2 2 1] [--ppa 10]

RTL_DIR: a copy of hardware/rtl (use a frozen copy, e.g. from
`git archive HEAD hardware/rtl`, while that tree is being edited). Built with the
200 MHz release defines of tests/rtl/test_gbp_xop.py, MEM_DEPTH 1024, PPA_SIZE --ppa. The Verilator build is
cached in build/gbp-dff-iob60/sim_cache (CEREALS_SIM_CACHE), not the shared build/sim_cache.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "tools/belief_propagation"), str(HERE)]

DEFINES = ("CEREALS_PIPELINED_WEST", "CEREALS_LDG_TILE_BURST", "CEREALS_BCAST_INDEXED", "CEREALS_ISSUE_REG",
           "CEREALS_READ_REG", "CEREALS_WRITE_REG")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rtl", type=Path)
    p.add_argument("case", type=Path)
    p.add_argument("--iters", nargs=3, type=int, default=[2, 2, 1])
    p.add_argument("--ppa", type=int, default=10)
    p.add_argument("--run-dir", type=Path, default=ROOT / "build/gbp-dff-iob60/rtl_replay")
    p.add_argument("--testcase", default=None, help="run one cocotb test (test_program_on_rtl / test_launch_cycles_match_model)")
    a = p.parse_args()
    os.environ.setdefault("CEREALS_SIM_CACHE", str(ROOT / "build/gbp-dff-iob60/sim_cache"))
    os.environ["CEREALS_PPA_SIZE"] = str(a.ppa)
    if a.testcase:
        os.environ["COCOTB_TEST_FILTER"] = a.testcase
    from tests.rtl._helpers import cocotb_run, hardware_accelerator_sources
    rtl = a.rtl.resolve()
    a.run_dir.mkdir(parents=True, exist_ok=True)
    cocotb_run(
        sources=hardware_accelerator_sources(rtl),
        hdl_toplevel="hardware_accelerator",
        test_module="rtl_replay_test",
        defines={name: 1 for name in DEFINES},
        parameters={"MEM_DEPTH": 1024},
        build_dir=str(a.run_dir / "run"),
        inherit_extra_defines=False,
        rtl_dir=rtl,
        extra_env={"GBP_CASE": str(a.case.resolve()), "GBP_RTL_ITERS": " ".join(map(str, a.iters)),
                   **({"COCOTB_TEST_FILTER": a.testcase} if a.testcase else {})},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
