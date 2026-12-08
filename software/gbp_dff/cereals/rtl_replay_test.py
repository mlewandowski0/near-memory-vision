"""cocotb module: GBP-DFF S11 + focus stage at 120 x 120 on the 60 x 60 RTL (run by rtl_replay.py, not by pytest).

The 60 x 60 counterpart of tests/rtl/gbp_xop_test.py (which is 8 x 8 only), extended by the focus stage:

* test_program_on_rtl -- the whole program uploaded once and run launch by launch as gbp_iob60_runner.cpp's
  list does (focus init; 32 slices x 4 lane frames, each loaded through the input stream then its LDG
  launch; the slice update after lane 3; threshold + clear; restriction; GBP_RTL_ITERS iterations per
  level with read-outs and transfers; the four STG launches). The NumPy functional model runs the same
  launches; the full 1,024-plane scratchpad is compared after the focus stage, the restriction and each
  level, and the four output frames with focus_fixed + gbp_fixed.run_pipeline at GBP_RTL_ITERS.
* test_launch_cycles_match_model -- every distinct launch of the list, run once from address 0:
  execute-to-READY cycles on the RTL against cereals.timing at the iob60 configuration (10 x 10 patches,
  issue register, no driver gaps).

Inputs from the environment: GBP_CASE (an n120 case .npz with sensor_float), GBP_RTL_ITERS ("2 2 1").
Part of the RTL evidence of this program, kept next to it: tests/rtl/ does not collect it (pytest never imports
it); `make rtl` or rtl_replay.py runs it.
"""
from __future__ import annotations

import os
from pathlib import Path

import cocotb
import numpy as np

from sim.simulator_ir import Program
from tests.rtl._helpers import DifferentialRunner
from tests.rtl._helpers.discovery import DiscoveryHarness

import export as gx  # noqa: E402  (software/gbp_dff/cereals/export.py; rtl_replay.py puts it on the path)
import focus_cereals as fc  # noqa: E402
import focus_fixed as ff  # noqa: E402
import gbp_cereals_fast as fast  # noqa: E402
import gbp_cereals_pipeline as gp  # noqa: E402
import gbp_fixed as fx  # noqa: E402
import list_model as lm  # noqa: E402

ITERS = tuple(int(v) for v in os.getenv("GBP_RTL_ITERS", "2 2 1").split())


def _build(dut):
    ppa = int(dut.PPA_SIZE.value)
    cfg = gx.iob60_config(ppa)
    pb = fast.FastPipelineBuilder("S11")
    pb.build()
    fc.FocusStage(pb, cfg.grid_side).emit()
    return cfg, pb, pb.b.build()


def _stack(cfg):
    n = 2 * cfg.grid_side
    stack, _ = gx.load_stack(Path(os.environ["GBP_CASE"]), n)
    return stack


async def _assert_scratchpad(runner, tag):
    depth = int(runner.rtl.MEM_DEPTH)
    for base in range(0, depth, 32):
        rtl = runner.rtl.read_memory(base, min(32, depth - base))
        ref = runner.numpy.read_memory(base, min(32, depth - base))
        if not np.array_equal(rtl, ref):
            bad = np.argwhere(rtl != ref)
            y, x = bad[0]
            diff = int(rtl[y, x]) ^ int(ref[y, x])
            plane = base + (diff & -diff).bit_length() - 1
            raise AssertionError(f"{tag}: planes [{base}, {base + 32}) differ at {len(bad)} PEs; "
                                 f"first PE ({y}, {x}), first plane {plane}")
    dut_log(runner).info("GBP120 %s: scratchpad (1,024 planes) matches the functional model", tag)


def dut_log(runner):
    return runner.dut._log


@cocotb.test()
async def test_program_on_rtl(dut):
    cfg, pb, kernel = _build(dut)
    stack = _stack(cfg)
    focus = ff.streaming_focus(stack, fc.RESPONSE_BITS)
    _, mu_ref = fx.run_pipeline(focus.observed, focus.label.astype(np.int64), ITERS)
    want = gp.expected_output_frames(mu_ref)
    seg = pb.segments

    runner = DifferentialRunner(dut)
    await runner.initialize()
    program = kernel.program
    # Both backends start from an all-zero scratchpad (as tests/rtl/gbp_xop_test.py; leftovers from an earlier
    # output are covered by focus_cereals.focus_on_fabric(garbage_seed=...) in the functional model).
    zero = Program().setp()
    for base in range(0, int(runner.rtl.MEM_DEPTH), 32):
        zero = zero.movi(rd=base, imm=0, bits=32)
    await runner.run(zero)
    runner.numpy.load_program(program)
    await runner.rtl.load_program(program)

    async def go(a, z=None):
        start, end = seg[a][0], seg[z or a][1]
        runner.numpy.execute(start=start, end=end)
        await runner.rtl.execute(start=start, end=end, timeout_cycles=400_000)

    await go("focus.init")
    for k, frame in enumerate(stack):
        for l, lane in enumerate(fc.lane_frames(frame)):
            await runner.load_input(lane)
            await go(f"focus.load{l}")
        await go("focus.slice")
    await go("focus.threshold", "focus.clear")
    await _assert_scratchpad(runner, "focus stage")
    await go("restrict")
    await _assert_scratchpad(runner, "restriction")
    for lvl, n_it, t in (("level8", ITERS[0], "t8_48"), ("level48", ITERS[1], "t48_96"), ("level96", ITERS[2], None)):
        for _ in range(n_it):
            await go(f"{lvl}.belief", f"{lvl}.messages")
        await go(f"{lvl}.belief")
        if t:
            await go(t)
        await _assert_scratchpad(runner, f"{lvl} ({n_it} iterations)")
    for lane in range(4):
        await go(f"store{lane}")
        got = await runner.rtl.read_output()
        assert np.array_equal(got, want[lane]), \
            f"output frame {lane}: {int(np.sum(got != want[lane]))} bytes differ from focus_fixed + gbp_fixed"
    dut._log.info("GBP120 RTL output frames match focus_fixed + gbp_fixed.run_pipeline at %s iterations "
                  "(threshold %d, %d observed)", ITERS, focus.threshold, int(focus.observed.sum()))


@cocotb.test()
async def test_launch_cycles_match_model(dut):
    cfg, pb, kernel = _build(dut)
    h = DiscoveryHarness(dut)
    await h.initialize()
    stack = _stack(cfg)
    rows, seen = [], set()
    for name, names, kind in lm.launches(pb.segments, (1, 1, 1), split_slice=True) + \
            [("focus.load3+slice", ["focus.load3", "focus.slice"], None)]:
        key = tuple(names)
        if key in seen:
            continue
        seen.add(key)
        if name.startswith("focus.load"):
            await h.rtl.load_input(fc.lane_frames(stack[0])[int(name[10])])
        part = gp.segment_kernel(kernel, pb.segments, names, name)
        model = part.timing(cfg).command_cycles
        await h.execute_edge(part.rtl_words(cfg), timeout=100_000)
        rows.append((name, len(h.events), model))
        dut._log.info("GBP120_CYCLES %s rtl %d model %d", "+".join(names), len(h.events), model)
        if kind == "unload":
            await h.drain_capture()
    bad = [r for r in rows if r[1] != r[2]]
    assert not bad, f"RTL / model cycle mismatch (launch, rtl, model): {bad}"
