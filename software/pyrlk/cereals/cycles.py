#!/usr/bin/env python3
"""Array cycles of one lkpyr flow field (one stream command list) and a list-timeline estimate of the device time.

    CEREALS_PYRLK_EMIT=<dir> <optical_flow_iob sim> <frames.u8> stream <out> 1     # writes <dir>/kernels.txt, *_list.txt
    PYTHONPATH=simulation python software/pyrlk/cereals/cycles.py <dir> --ppa 10 [--json out.json] [--jsonl progs.jsonl]

Every launched program is timed with cereals.timing.model_words (CMD_EXECUTE -> READY; the RTL-exact
sequencer model) at the iob60 / io-boost configuration: issue register, pipelined WEST, LDG tile burst, indexed
BCAST, no driver MOV gaps (the words are the ones kc_add uploads, so transform_driver=False), patches per side
from --ppa. The list adds one queue seam cycle per launch (sequencer DRAIN + FETCH states, as the iob3 study).

The timeline (an estimate; only the fetch-engine and store-DMA rates are measured) runs the list in order:
  store DMA of the unit's frame at --store-gbs (iob60 board: 3.0 GB/s) from t = 0; each FETCH starts when the
  whole frame is stored (its watermark), the fetch engine is free and a frame slot is free (--slots, 3 on iob60;
  a slot frees when its LDG kernel ends), and takes --fetch cycles (RTL: 306 for a 60 x 60 SX 3 frame, 198 at
  48 x 48 on the iob60 engine); an LDG kernel waits for its FETCH; an UNLOAD starts after its STG kernel and the
  previous unload and moves --unload-bpc bytes per cycle (estimate 16); an STG waits for the previous unload.
--jsonl writes the distinct programs as {"program": name, "words": [...]} for the RTL check
(tests/rtl/test_profiler_validation.py::test_program_cycles with PC_JSONL / PC_OUT).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from dataclasses import replace
from pathlib import Path

from cereals.config import FabricConfig
from cereals.timing import model_words

STAGES = OrderedDict([
    ("products: fine fprod x2, coarse cprod x3, lkinit x2", ("kc_fprod", "kc_cprod", "kc_lkinit")),
    ("warps and gathers: warpx, warpy, cwarp1, kladder, kshift", ("kc_warpx", "kc_warpy", "kc_cwarp1", "kc_kladder", "kc_kshift")),
    ("smoothing: sshift, sblend, medians", ("kc_sshift", "kc_sblend", "kc_med")),
    ("solve x5", ("kc_solve",)),
    ("window sums: box", ("kc_box",)),
    ("split: upsample, residual codes", ("kc_split",)),
    ("divisions: divu, divv (DIVSTEP)", ("kc_divu", "kc_divv")),
    ("norm (block floating point)", ("kc_norm",)),
    ("field updates and hand-overs", ("kc_cfield", "kc_hand", "kc_ffield")),
    ("images, edges, level-2 presmooth", ("kc_edges", "kc_block", "kc_l2img", "kc_pre2", "kc_bwc2")),
    ("input (shift, 9 LDG) and output (zero24, 3 STG)", ("kc_shift", "kc_ldg", "kc_zero24", "kc_stg")),
])


def stage_of(name: str) -> str:
    for stage, prefixes in STAGES.items():
        if any(name.startswith(p) for p in prefixes):
            return stage
    raise KeyError(name)


def read_emit(d: Path):
    kernels = {}
    for line in (d / "kernels.txt").read_text().splitlines():
        f = line.split()
        kid, name, n = int(f[0]), f[1], int(f[3])
        kernels[kid] = (f"{name}#{kid}", [int(x, 16) for x in f[4:4 + n]])
    ops = []
    for line in (d / "stream_list.txt").read_text().splitlines():
        f = line.split()
        ops.append((f[0], int(f[1]) if len(f) > 1 else None))
    return kernels, ops


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("emit_dir", type=Path)
    ap.add_argument("--ppa", type=int, default=10)
    ap.add_argument("--clock", type=float, default=200e6)
    ap.add_argument("--fetch", type=int, default=None, help="fetch-engine cycles per frame (default 306 / 198)")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--store-gbs", type=float, default=3.0)
    ap.add_argument("--unload-bpc", type=float, default=16.0)
    ap.add_argument("--json", type=Path); ap.add_argument("--jsonl", type=Path)
    a = ap.parse_args()
    side = 6 * a.ppa
    fetch = a.fetch or (306 if a.ppa == 10 else 198)
    cfg = replace(FabricConfig.deployed_kv260(), patches_per_side=a.ppa, issue_register=True,
                  driver_mov_gaps=False, clock_hz=a.clock)
    kernels, ops = read_emit(a.emit_dir)
    launched = Counter(k for op, k in ops if op == "LAUNCH")
    cyc = {k: model_words(kernels[k][1], cfg, transform_driver=False).command_cycles for k in launched}
    if a.jsonl:
        a.jsonl.write_text("".join(json.dumps({"program": kernels[k][0], "words": kernels[k][1]}) + "\n" for k in sorted(launched)))

    # array cycles and the stage breakdown
    stages = OrderedDict((s, {"launches": 0, "cycles": 0}) for s in STAGES)
    for k, n in launched.items():
        s = stages[stage_of(kernels[k][0])]
        s["launches"] += n; s["cycles"] += n * cyc[k]
    array = sum(cyc[k] * n for k, n in launched.items())
    n_launch = sum(launched.values())
    per_kernel = sorted(((kernels[k][0], n, cyc[k], len(kernels[k][1])) for k, n in launched.items()),
                        key=lambda r: -r[1] * r[2])

    # list timeline
    frame = 9 * side * side            # (3 side)^2 bytes
    pitch = (frame + 31) // 32 * 32
    store_done = pitch / (a.store_gbs * 1e9) * a.clock
    out_bytes = side * side
    arr_t = fetch_t = unload_t = capture_free = 0.0
    fetch_done, ldg_end = [], []
    stall_in = stall_out = 0.0
    for op, k in ops:
        if op == "FETCH":
            j = len(fetch_done)
            slot = ldg_end[j - a.slots] if j >= a.slots else 0.0
            start = max(fetch_t, store_done, slot)
            fetch_t = start + fetch
            fetch_done.append(fetch_t)
        elif op == "LAUNCH":
            name = kernels[k][0]
            start = arr_t
            if name.startswith("kc_ldg"):
                start = max(arr_t, fetch_done[len(ldg_end)])
                stall_in += start - arr_t
            elif name.startswith("kc_stg"):
                start = max(arr_t, capture_free)
                stall_out += start - arr_t
            arr_t = start + cyc[k] + 1
            if name.startswith("kc_ldg"):
                ldg_end.append(arr_t)
        elif op == "UNLOAD":
            unload_t = max(arr_t, unload_t) + out_bytes / a.unload_bpc
            capture_free = unload_t
    end = max(arr_t, unload_t)
    us = lambda c: c / a.clock * 1e6
    res = {
        "ppa": a.ppa, "side": side, "frame_px": 3 * side, "clock_hz": a.clock,
        "config": {"issue_register": True, "pipelined_west": cfg.pipelined_west, "ldg_tile_burst": cfg.ldg_tile_burst,
                   "bcast_indexed": cfg.bcast_indexed, "driver_mov_gaps": False},
        "launches": n_launch, "distinct_programs": len(launched),
        "array_cycles": array, "array_cycles_with_seams": array + n_launch, "array_us": us(array + n_launch),
        "stages": stages,
        "input": {"store_dma_bytes": pitch, "store_dma_cycles": store_done, "fetch_cycles_per_frame": fetch,
                  "fetches": len(fetch_done), "fetch_cycles_per_field": fetch * len(fetch_done),
                  "array_wait_for_input": stall_in},
        "output": {"unload_bytes": 3 * out_bytes, "stg_wait_for_unload": stall_out, "tail_after_array": end - arr_t},
        "list_cycles": end, "list_us": us(end),
        "kernels": [{"name": n, "launches": c, "cycles": y, "words": w} for n, c, y, w in per_kernel],
    }
    print(f"{side} x {side} ({3 * side} px): {n_launch} launches, {len(launched)} distinct programs")
    print(f"array {array} cycles + {n_launch} seams = {array + n_launch} ({us(array + n_launch):.1f} us at {a.clock / 1e6:.0f} MHz)")
    for s, v in stages.items():
        print(f"  {s:60s} {v['launches']:4d} {v['cycles']:8d}  {100 * v['cycles'] / array:5.1f} %")
    print(f"input: store DMA {pitch} B = {store_done:.0f} cycles, {len(fetch_done)} x {fetch} fetch cycles; "
          f"array waits {stall_in:.0f} for input; STG waits {stall_out:.0f}; tail {end - arr_t:.0f}")
    print(f"list timeline {end:.0f} cycles = {us(end):.1f} us")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
