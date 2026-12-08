"""Cycle model of one GBP-DFF depth map on the iob60 I/O path (one store DMA, one command list).

Called by export.py (the "model" fields of manifest.json) and by rtl_replay_test.py (the launch list). An
estimate: every launch kind's cycles are RTL-checked, the list-level timing is not (README.md section 6).

Kernel cycles: simulation/cereals/timing.py (CMD_EXECUTE to READY, issue register, no driver gaps; the
model the io-boost profiling checked against the RTL for the 48 x 48 S11 programs) at the array size of
the config, for each launch of gbp_iob60_runner.cpp's list, + 1 queue seam cycle per launch
(sequencer.sv DRAIN + FETCH states; tools/profiling/iob3_study.timeline in cereals-io-boost).

List timeline (event model, same structure as iob3_study.timeline, iob60 constants):
  * store DMA of the raster stack from list start at STORE_BYTES_PER_CYCLE (iob60 board smoke 24 Oct:
    3.0 GB/s = 15 B per 200 MHz cycle); a FETCH.CHIP waits for its watermark (its lane's last byte);
  * fetch engine: FETCH_CYCLES_PER_FRAME = 306 per 60 x 60 frame (RTL replay of the smoke list and board
    FETCH_CYCLES; 48 x 48: 198), one frame at a time, FRAME_SLOTS = 3 (iob60 INPUT_FRAMES), a slot freed
    when the LDG kernel that read it ends;
  * kernels in list order; an STG kernel waits until the previous UNLOAD has drained the capture memory;
  * UNLOAD.DRAM dense: wide drain, 16 B per cycle + 8 (cereals-v1 FEATURES[1]; not RTL-replayed here).
Not modelled: list fetch/dispatch latency, the S2MM tail after the last beat, host work.
"""

from __future__ import annotations

import gbp_cereals_pipeline as gp

STORE_BYTES_PER_CYCLE = 3.0e9 / 200e6
FETCH_CYCLES_PER_FRAME = {10: 306, 8: 198}
FRAME_SLOTS = 3
SEAM = 1
UNLOAD_BYTES_PER_CYCLE, UNLOAD_OVERHEAD = 16, 8
SLICES = 32


def launches(segments, iters, split_slice=True):
    """The runner's list: (name, [segment names], fetch) per LAUNCH; fetch = (slice, lane) for the frame
    that LAUNCH's LDGs read (its FETCH.CHIP precedes it), "unload" after an STG kernel. split_slice
    (the runner's default): lane 3's LDG kernel and the slice update are two launches, so lane 3's frame
    slot is freed (frame_pop at the end of a kernel that used LDG, sequencer.sv) before the update runs;
    False = one launch, as the 48 x 48 io-boost runner (gbp_iob_runner.cpp) does."""
    out = [("focus.init", ["focus.init"], None)]
    for k in range(SLICES):
        for l in range(4):
            if l == 3 and not split_slice:
                out.append(("focus.load3+slice", ["focus.load3", "focus.slice"], (k, l)))
                continue
            out.append((f"focus.load{l}", [f"focus.load{l}"], (k, l)))
            if l == 3:
                out.append(("focus.slice", ["focus.slice"], None))
    out.append(("focus.threshold+clear", ["focus.threshold", "focus.clear"], None))
    out.append(("restrict", ["restrict"], None))
    for lvl, n_it, t in (("level8", iters[0], "t8_48"), ("level48", iters[1], "t48_96"), ("level96", iters[2], None)):
        out += [(f"{lvl} iteration", [f"{lvl}.belief", f"{lvl}.messages"], None)] * n_it
        out.append((f"{lvl} read-out", [f"{lvl}.belief"], None))
        if t:
            out.append((t, [t], None))
    for l in range(4):
        out.append((f"store{l}", [f"store{l}"], "unload"))
    return out


def kernel_cycles(kernel, segments, cfg, names):
    for a, b in zip(names, names[1:]):
        assert segments[a][1] == segments[b][0], f"{a} and {b} are not contiguous"
    return gp.segment_kernel(kernel, segments, names, "+".join(names)).timing(cfg).command_cycles


def model(kernel, segments, cfg, iters, split_slice=True):
    """Per-launch command cycles and the list timeline of one depth map.

    Walks launches() in list order with three clocks: the store DMA (bytes arrive at STORE_BYTES_PER_CYCLE from
    list start), the fetch engine (one frame at a time, at most FRAME_SLOTS frames fetched and not yet consumed)
    and the array (kernels back to back, plus SEAM per launch). A launch that reads a frame starts when its frame
    is fetched; an STG launch starts when the previous UNLOAD has drained. Returns the dict stored in
    manifest.json["model"] (cycles at cfg.clock_hz)."""
    side = cfg.grid_side
    n = 2 * side
    fetch_cyc = FETCH_CYCLES_PER_FRAME.get(cfg.patches_per_side)
    lst = launches(segments, iters, split_slice)
    memo = {}
    cyc = []
    for name, names, _ in lst:
        key = tuple(names)
        if key not in memo:
            memo[key] = kernel_cycles(kernel, segments, cfg, names)
        cyc.append(memo[key] + SEAM)

    # ---- timeline
    fetch_of = [i for i, (_, _, f) in enumerate(lst) if isinstance(f, tuple)]
    frame = {i: j for j, i in enumerate(fetch_of)}

    def ready(j):
        k, l = lst[fetch_of[j]][2]
        last = k * n * n + (l // 2) * n + (l % 2) + (side - 1) * 2 * n + (side - 1) * 2
        return (last + 1) / STORE_BYTES_PER_CYCLE

    unload_cyc = side * side / UNLOAD_BYTES_PER_CYCLE + UNLOAD_OVERHEAD
    fetch_end, t_fe, kend = [], 0.0, [0.0] * len(lst)
    t = 0.0
    wait_in = wait_out = 0.0
    unload_end = 0.0
    phase_wait = {}
    for i, (name, _, f) in enumerate(lst):
        start = t
        if i in frame:
            j = frame[i]
            while len(fetch_end) <= j:
                q = len(fetch_end)
                free = kend[fetch_of[q - FRAME_SLOTS]] if q >= FRAME_SLOTS else 0.0
                t_fe = max(t_fe, ready(q), free) + fetch_cyc
                fetch_end.append(t_fe)
            start = max(start, fetch_end[j])
            wait_in += start - t
        if f == "unload":
            start = max(start, unload_end)
            wait_out += start - t
        phase_wait[name] = phase_wait.get(name, 0.0) + (start - t)
        kend[i] = start + cyc[i]
        t = kend[i]
        if f == "unload":
            unload_end = t + unload_cyc
    makespan = max(t, unload_end)
    focus_end = kend[max(i for i, (nm, _, _) in enumerate(lst) if nm == "focus.threshold+clear")]

    # ---- breakdown (kernel cycles incl. seams, by phase)
    def total(pred):
        return sum(c for (nm, _, _), c in zip(lst, cyc) if pred(nm))

    per_launch = {"/".join(k): v for k, v in memo.items()}
    c, m, f = f"{n // 12} x {n // 12}", f"{side} x {side}", f"{n} x {n}"
    br = {
        "focus: init": total(lambda s: s == "focus.init"),
        "focus: 128 LDG launches (one per lane frame)": total(lambda s: s in ("focus.load0", "focus.load1",
                                                                                "focus.load2", "focus.load3")),
        "focus: 32 slice updates (response, running max)": total(lambda s: s == "focus.slice"),
        "focus: 32 LDG lane 3 + slice update launches (joined)": total(lambda s: s == "focus.load3+slice"),
        "focus: threshold search + clear": total(lambda s: s == "focus.threshold+clear"),
        f"restriction ({n} -> {side} -> {n // 12})": total(lambda s: s == "restrict"),
        f"level {c}: {iters[0]} iterations": total(lambda s: s == "level8 iteration"),
        f"level {c}: read-out belief + transfer to {m}": total(lambda s: s in ("level8 read-out", "t8_48")),
        f"level {m}: {iters[1]} iterations": total(lambda s: s == "level48 iteration"),
        f"level {m}: read-out belief + transfer to {f}": total(lambda s: s in ("level48 read-out", "t48_96")),
        f"level {f}: {iters[2]} iterations": total(lambda s: s == "level96 iteration"),
        f"level {f}: read-out belief": total(lambda s: s == "level96 read-out"),
        "output: 4 STG launches": total(lambda s: s.startswith("store")),
    }
    array = sum(cyc)
    assert array == sum(br.values())
    br = {k: v for k, v in br.items() if v}
    per_iter = {lvl: memo[(f"{lvl}.belief", f"{lvl}.messages")] for lvl in ("level8", "level48", "level96")}
    return {
        "config": {"patches_per_side": cfg.patches_per_side, "issue_register": cfg.issue_register,
                   "driver_mov_gaps": cfg.driver_mov_gaps, "clock_hz": cfg.clock_hz},
        "list": "lane 3 LDG and slice update as two launches" if split_slice else "lane 3 LDG + slice update in one launch",
        "launches": len(lst), "fetches": len(fetch_of),
        "per_launch_command_cycles": per_launch,
        "per_iteration_cycles": {f"level {c}": per_iter["level8"], f"level {m}": per_iter["level48"],
                                 f"level {f}": per_iter["level96"]},
        "breakdown_cycles_incl_seams": br,
        "array_cycles": array,
        "seam_cycles": len(lst) * SEAM,
        "timeline": {
            "store_dma_bytes": SLICES * n * n,
            "store_dma_cycles": SLICES * n * n / STORE_BYTES_PER_CYCLE,
            "fetch_cycles_per_frame": fetch_cyc,
            "fetch_engine_busy_cycles": len(fetch_of) * fetch_cyc,
            "frame_slots": FRAME_SLOTS,
            "first_fetch_watermark_wait_cycles": ready(0),
            "array_idle_waiting_for_input_cycles": wait_in,
            "array_idle_waiting_for_unload_cycles": wait_out,
            "focus_stage_end_cycle": focus_end,
            "focus_stage_kernel_cycles": sum(v for k, v in br.items() if k.startswith("focus")),
            "unload_cycles_each": unload_cyc,
            "output_tail_cycles": makespan - t,
            "makespan_cycles": makespan,
            "makespan_us": makespan / cfg.clock_hz * 1e6,
            "waits_by_launch_kind": {k: v for k, v in phase_wait.items() if v},
        },
    }
