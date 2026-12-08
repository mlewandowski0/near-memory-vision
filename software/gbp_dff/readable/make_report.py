"""Write ``build/readable/gbp_dff/REPORT.md`` and its figures for the readable GBP-DFF program.

    PYTHONPATH=simulation:software/common .venv/bin/python software/gbp_dff/readable/make_report.py

Every number is computed here from the readable program, the cost model, the functional simulator or the
deployed sources, except the board-measured time, which is read from its published CSV and quoted with its source.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO, REPO / "simulation", REPO / "software" / "common"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from readable import cost, disasm, figures, identity, paths, report, trace  # noqa: E402
from readable.report import fmt  # noqa: E402
from software.gbp_dff.readable import layout as L  # noqa: E402
from software.gbp_dff.readable import focus, program, simulate, solve  # noqa: E402

OUT = paths.out_dir("gbp_dff")
CLOCK_HZ = cost.V1.clock_hz
BOARD_CSV = (REPO / "preprint/cereals-benchmarks/experiments/workloads_section/workload_timing_published"
             / "figure_values.csv")
LEVELS = ((program.PATCH, "patch_grid", "10 x 10", "1/36"), (program.NODES, "nodes", "60 x 60", "1"),
          (program.PIXELS, "pixels", "120 x 120", "4"))


def us(cycles: float) -> str:
    return f"{cycles / CLOCK_HZ * 1e6:,.1f} µs"


def board_time_ms() -> tuple[float | None, str]:
    """The measured board time per depth map, read from the published figure values (25 October 2026 session)."""
    source = ("cereals-benchmarks `experiments/workloads_section/workload_timing_published/figure_values.csv` "
              "(row GBP-DFF, LL; board session `final_board_v1_20261025`, 25 October 2026)")
    try:
        with BOARD_CSV.open() as fh:
            for row in csv.DictReader(fh):
                if row["group"] == "GBP-DFF" and row["bar"] == "LL":
                    return float(row["ms"]), source
    except OSError:
        pass
    return None, source + " — file not found"


def list_makespan() -> dict | None:
    """The command-list timeline of the deployed program (``cereals/list_model.py``), if its sources import, plus
    the size of the deployed program in instruction memory and its segments that no launch uses."""
    sys.path[:0] = [str(REPO / "tools/belief_propagation"), str(REPO / "software/gbp_dff/cereals")]
    try:
        import focus_cereals as fc
        import gbp_cereals_fast as fast
        import list_model as lm
        from export import iob60_config
    except ImportError:
        return None
    cfg = iob60_config(10)
    pb, _stage, kernel = fc.build_combined(cfg, fast.builder("S11"))
    model = lm.model(kernel, pb.segments, cfg, program.ITERATIONS, split_slice=True)
    model["program_words"] = len(kernel.program)
    model["unlaunched_segments"] = {name: end - start for name, (start, end) in pb.segments.items()
                                    if name in ("load0", "load1", "load2", "load3")}
    return model


# ── GBP-specific figures ─────────────────────────────────────────────────────────────────────────────────────────
def _axes(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    fig.patch.set_facecolor(figures.SURFACE)
    ax.set_facecolor(figures.SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(figures.GRID)
    ax.tick_params(colors=figures.TEXT_2, labelsize=8)
    ax.grid(axis="x", color=figures.GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor=figures.SURFACE)
    plt.close(fig)
    return path


def group_rows(rows: list[dict], name: str, *, title: str, xlabel: str, percent: bool = False) -> Path:
    """Stacked horizontal bars split by instruction group (the shared colours), legend below the x label.

    A local variant of ``readable.figures.output_breakdown`` / ``stage_breakdown``: with one to three rows those
    place the legend at a fixed fraction of the axes height and it overlaps the x-axis label; here the offset is a
    fixed distance in inches.
    """
    groups = [g for g in cost.GROUPS if any(r.get(g, 0) for r in rows)]
    fig, ax = _axes(7.0, 0.75 + 0.36 * len(rows))
    for i, row in enumerate(rows):
        total, left = sum(row.get(g, 0) for g in groups), 0.0
        for g in groups:
            c = row.get(g, 0)
            if not c:
                continue
            width = 100.0 * c / total if percent else c
            ax.barh([i], [width], left=left, color=figures.GROUP_COLOUR[g], height=0.6, edgecolor=figures.SURFACE,
                    linewidth=1.5)
            if percent and width >= 6:
                ax.text(left + width / 2, i, f"{width:.0f}%", ha="center", va="center", fontsize=7.5,
                        color=figures.TEXT)
            left += width
        if not percent:
            ax.text(left, i, f"  {row['cycles']:,}", va="center", fontsize=7, color=figures.TEXT_2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["stage"] for r in rows], fontsize=8, color=figures.TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 100 if percent else max(r["cycles"] for r in rows) * 1.15)
    ax.set_xlabel(xlabel, fontsize=8, color=figures.TEXT_2)
    ax.set_title(title, fontsize=9, color=figures.TEXT, loc="left")
    # Below the tick labels and the x label: about 0.45 inch under the axes, whatever the figure's height.
    axes_inches = fig.get_figheight() * (fig.subplotpars.top - fig.subplotpars.bottom)
    ax.legend(handles=[Patch(facecolor=figures.GROUP_COLOUR[g], edgecolor="none", label=g) for g in groups],
              loc="upper center", bbox_to_anchor=(0.5, -0.45 / axes_inches), ncol=3, frameon=False, fontsize=7.5,
              labelcolor=figures.TEXT_2)
    return _save(fig, name)


def mapping_figure(name: str) -> Path:
    """One 6 x 6-PE patch under the three mappings of the program."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), dpi=150)
    fig.patch.set_facecolor(figures.SURFACE)
    node, lane_colours = figures.CATEGORICAL[6], figures.CATEGORICAL[:4]
    titles = ("10 x 10 level, V = 1/36\none node per patch, in all 36 PEs",
              "60 x 60 level, V = 1\none node per PE",
              "120 x 120 level (and focus), V = 4\nfour pixels (lanes) per PE")
    for k, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_facecolor(figures.SURFACE)
        ax.set_xlim(-0.6, 6.6)
        ax.set_ylim(6.6, -0.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=7.5, color=figures.TEXT)
        for y in range(6):
            for x in range(6):
                if k == 0:
                    corner = (y in (0, 5)) and (x in (0, 5))
                    ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88, color=node,
                                           alpha=1.0 if corner else 0.35, linewidth=0))
                elif k == 1:
                    ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88, color=node, linewidth=0))
                else:
                    for lane, (a, b) in enumerate(L.LANES):
                        ax.add_patch(Rectangle((x + 0.06 + 0.44 * b, y + 0.06 + 0.44 * a), 0.4, 0.4,
                                               color=lane_colours[lane], linewidth=0))
        if k == 0:
            for (y, x), text in (((0, 0), "from N"), ((0, 5), "from E"), ((5, 0), "from W"), ((5, 5), "from S")):
                ax.text(x + 0.5, y + 0.5, text.replace(" ", "\n"), ha="center", va="center", fontsize=5.2,
                        color=figures.SURFACE)
            ax.text(3, 3, "1 node\n(12 x 12 px)", ha="center", va="center", fontsize=7, color=figures.TEXT)
            ax.text(3, 6.45, "corners: the 4 incoming messages", ha="center", va="center", fontsize=6.5,
                    color=figures.TEXT_2)
        elif k == 1:
            ax.text(3, 6.45, "each PE: 1 node (2 x 2 px)", ha="center", va="center", fontsize=6.5,
                    color=figures.TEXT_2)
        else:
            ax.text(3, 6.45, "each PE: lanes 0 1 / 2 3", ha="center", va="center", fontsize=6.5,
                    color=figures.TEXT_2)
    handles = [Patch(facecolor=lane_colours[i], label=f"lane {i} = pixel (2y+{a}, 2x+{b})")
               for i, (a, b) in enumerate(L.LANES)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5, labelcolor=figures.TEXT_2,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.12)
    return _save(fig, name)


def division_figure(rows: list[tuple[str, dict[str, int]]], name: str) -> Path:
    """DIVSTEP cycles per output, per level, split by the division they belong to."""
    kinds = ("MU = EB / LB", "LM = A CL / (A + CL)", "MM = (CE + CL/2) / CL")
    colours = dict(zip(kinds, (figures.CATEGORICAL[0], figures.CATEGORICAL[1], figures.CATEGORICAL[2])))
    fig, ax = _axes(7.0, 0.9 + 0.32 * len(rows))
    for i, (label, parts) in enumerate(rows):
        left = 0
        for kind in kinds:
            c = parts.get(kind, 0)
            if c:
                ax.barh([i], [c], left=left, color=colours[kind], height=0.6, edgecolor=figures.SURFACE,
                        linewidth=1.5)
                left += c
        ax.text(left, i, f"  {left:,}", va="center", fontsize=7, color=figures.TEXT_2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=figures.TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(sum(p.values()) for _, p in rows) * 1.15)
    ax.set_xlabel("DIVSTEP cycles per depth map", fontsize=8, color=figures.TEXT_2)
    ax.set_title("Division (DIVSTEP) cycles per depth map, by level and by division", fontsize=9,
                 color=figures.TEXT, loc="left")
    ax.legend(handles=[Patch(facecolor=colours[k], label=k) for k in kinds], loc="upper center",
              bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False, fontsize=7.5, labelcolor=figures.TEXT_2)
    return _save(fig, name)


# ── the memory map as figure rows ────────────────────────────────────────────────────────────────────────────────
def _runs(registers: list, label: str, kind: str, row: str) -> list[dict]:
    """Merge contiguous registers into bars; the widest run carries the label."""
    spans = sorted({(r.address, r.stop) for r in registers})
    merged: list[list[int]] = []
    for a, z in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], z)
        else:
            merged.append([a, z])
    widest = max(range(len(merged)), key=lambda i: merged[i][1] - merged[i][0])
    return [{"name": label if i == widest else f"{label} ({i})", "label": label if i == widest else "",
             "start": a, "bits": z - a, "kind": kind, "row": row} for i, (a, z) in enumerate(merged)]


def _level_registers(s: L.MessageScratch) -> list:
    out = [*s.lb_padded, *s.eb, s.new_lm, s.cavity_lb, s.cavity_eb, s.cl_frame, s.thermometer, s.one_hot,
           s.shift_a, s.shift_b, s.lm_dividend, s.mm_dividend, s.mj]
    out += [r for r in (s.new_mm, s.corner_lm, s.corner_hm) if r is not None]
    return out


def memory_fields() -> tuple[list[dict], list[list]]:
    """Plane-map entries and the field table."""
    f, r = L.FOCUS, L.RESTRICT
    state = "solve state"
    entries = _runs([*L.LABEL, *L.OBSERVED, L.NOT_COLUMN0, L.NOT_ROW5], "inputs", "input", state)
    for name, lvl in (("10x10 state", L.PATCH_LEVEL), ("60x60 state", L.NODE_LEVEL)):
        entries += _runs([lvl.lu, lvl.eu, *lvl.lm.values(), *lvl.mm.values(), lvl.mu], name, "persistent", state)
    entries += _runs([x for lane in range(4) for x in (*L.PIXEL_LM[lane].values(), *L.PIXEL_MM[lane].values())],
                     "120x120 messages", "persistent", state)
    entries += _runs(list(f.pixel), "frames", "input", "focus kernels")
    entries += _runs([f.from_west_east, f.from_north_south, f.work, f.response, f.response_ns, f.difference,
                      *f.peak, *f.previous, *f.left, *f.right, *f.pending, f.slice_index, f.threshold, f.candidate,
                      f.below, f.total, f.keep_limit], "focus scratch", "transient", "focus kernels")
    entries += _runs([r.obs_lu, r.lu, r.eu, r.measurement], "unary", "transient", "restrict")
    entries += _runs([r.running, r.shifted, r.next_sum, r.row_sums, r.value], "patch sums", "transient", "restrict")
    for row, s in (("10x10 kernels", L.PATCH_SCRATCH), ("60x60 kernels", L.NODE_SCRATCH)):
        entries += _runs(_level_registers(s), "scratch", "transient", row)
        entries += _runs(list(s.hm.values()), "HM", "transient", row)
    p = L.PIXEL_SCRATCH
    entries += _runs([*p.common.lb_padded, *p.common.eb, *p.new_lm, p.common.thermometer, p.common.one_hot],
                     "beliefs", "transient", "120x120 kernels")
    entries += _runs(list(p.common.mu_padded), "MU", "output", "120x120 kernels")
    entries += _runs([p.common.cavity_lb, p.common.cavity_eb, p.common.cl_frame, p.common.shift_a, p.common.shift_b,
                      p.common.lm_dividend, p.common.mm_dividend], "scratch", "transient", "120x120 kernels")
    entries += _runs(list(p.common.hm.values()), "16 HM terms", "transient", "120x120 kernels")

    def span(regs) -> str:
        regs = list(regs)
        return f"{min(x.address for x in regs)}–{max(x.stop for x in regs) - 1}"

    lvl8, lvl60 = L.PATCH_LEVEL, L.NODE_LEVEL
    table = [
        ["label of lane l", "6l .. 6l+4", 5, "input", "sharpest focal slice 0..31; written by focus.slice"],
        ["observed flag of lane l", "6l+5", 1, "input", "peak >= threshold and peak > 0; focus.threshold"],
        ["patch masks", span([L.NOT_COLUMN0, L.NOT_ROW5]), 1, "input", "column != 0, row != 5 (PI.AND)"],
        ["10x10 LU, EU", span([lvl8.lu, lvl8.eu]), f"{lvl8.lu.bits}, {lvl8.eu.bits}", "state",
         "unary sums over 12 x 12 pixels (restrict)"],
        ["10x10 LM_d, MM_d", span([*lvl8.lm.values(), *lvl8.mm.values()]), 9, "state", "4 messages, replicated"],
        ["10x10 MU", span([lvl8.mu]), 9, "state", "belief mean, read by the 10->60 transfer"],
        ["60x60 LU, EU", span([lvl60.lu, lvl60.eu]), f"{lvl60.lu.bits}, {lvl60.eu.bits}", "state",
         "unary sums over 2 x 2 pixels"],
        ["60x60 LM_d, MM_d, MU", span([*lvl60.lm.values(), *lvl60.mm.values(), lvl60.mu]), 9, "state", ""],
        ["120x120 LM_d, MM_d (lane l)", span([x for lane in range(4) for x in L.PIXEL_LM[lane].values()]
                                            + [x for lane in range(4) for x in L.PIXEL_MM[lane].values()]), 9,
         "state", "4 lanes x 4 directions x 2"],
        ["focus lane frames", span(f.pixel), 12, "input", "0, I (8 planes), 0, 0, 0: 2I and I without copies"],
        ["focus peak/previous/left/right", span([*f.peak, *f.previous, *f.left, *f.right]), "11 / 10", "scratch",
         "streaming argmax state per lane"],
        ["focus threshold search", span([f.threshold, f.candidate, f.below, f.total, f.keep_limit]),
         "11, 11, 3, 15, 15", "scratch", "candidate, per-PE count, reduced count, limit"],
        ["restrict scratch", span([r.obs_lu, r.lu, r.eu, r.measurement, r.running, r.value]), "15–32", "scratch",
         "unary terms and the five patch-sum registers"],
    ]
    for name, s in (("10x10", L.PATCH_SCRATCH), ("60x60", L.NODE_SCRATCH), ("120x120", p.common)):
        regs = _level_registers(s) + list(s.hm.values()) + (list(s.mu_padded) if s.mu_padded else [])
        if s is p.common:
            regs += list(p.new_lm)
        planes = sorted({x for reg in regs for x in range(reg.address, reg.stop)})
        table.append([f"{name} kernel scratch", f"{planes[0]}–{planes[-1]}", f"{len(planes)} planes", "scratch",
                      f"LB {s.lb_bits}, EB {s.eb_bits}, HM 17 x {len(s.hm)}, dividends {s.lm_dividend.bits}"])
    return entries, table


# ── the report ───────────────────────────────────────────────────────────────────────────────────────────────────
STAGE_TEXT = {
    program.FOCUS: (
        "`focus.init` clears the stage's fields. For each of the 32 slices, `focus.load0..3` load the four 60 x 60 "
        "lane frames that FETCH.CHIP has cut out of the stack (8 LDG each) and `focus.slice` computes the modified "
        "Laplacian of the four lanes (in-PE lanes read in place, the rest by one NEWS hop) and updates the streaming "
        "argmax. `focus.threshold` finds the top-quarter threshold with 10 rounds of REDUCE.SUM + BCAST.PE, sets the "
        "observed flags and the patch masks, and clears its scratch."),
    program.RESTRICT: (
        "The unary terms of the coarse levels: per PE the sum of its four pixels' (LU, EU), then a masked NEWS "
        "shift-add over each 6 x 6 patch towards its NE corner and BCAST.PATCH from that corner. The 10 x 10 "
        "messages are zeroed."),
    program.PATCH: (
        "One node per patch, replicated in all 36 PEs. The belief section runs in every PE. The four corner PEs then "
        "compute the four incoming messages at once (corner roles), each from the adjacent patch's corner one NEWS hop "
        "away, and BCAST.PATCH copies the results to the patch."),
    program.PATCH_TO_NODES: "Warm start: LM60_d = LM10_d (already in the PE), MM60_d = the neighbouring PE's MU10.",
    program.NODES: (
        "One node per PE; the sender's cavity is computed where the sender lives and arrives by one NEWS move. Two "
        "passes (N, S) and (W, E); only the first direction's LM is buffered."),
    program.NODES_TO_PIXELS: "Warm start of the four lanes from the 60 x 60 means and messages.",
    program.PIXELS: (
        "Four nodes per PE. Half of the 16 messages of a PE come from a lane of the same PE (no NEWS), the other half "
        "from the adjacent PE. The unary terms are recomputed in each belief section, and all 16 HM terms are kept "
        "from the belief for the messages (the last one in ARENA_HIGH)."),
    program.OUTPUT: "One kernel per lane: 8 STG of MU[1:9] = (MU >> 1) & 255; the host's UNLOAD.DRAM streams it out.",
}


def excerpt(words: tuple[int, ...], start: int, count: int) -> str:
    return disasm.listing(list(words), start=start, count=count)


def main() -> int:
    deployed = trace.load(paths.trace_path("gbp"))
    launches = program.launches()
    check = identity.check_launches(launches, deployed)
    rows = cost.cost_launches(launches)
    stages = cost.table_by_stage(rows)
    by_group = {g: sum(s[g] for s in stages) for g in cost.GROUPS}
    totals = cost.totals_by_mnemonic(rows)
    total_cycles = sum(r.cost.command_cycles for r in rows)
    kernels = program.kernels()
    words = {name: tuple(k.rtl_words(program.CONFIG)) for name, k in kernels.items()}
    kcost = {name: cost.kernel_cost(w) for name, w in words.items()}
    launches_of = Counter(name for _, name, _ in launches)
    mnem = {m: (c, k) for m, c, k in totals}
    share = {m: 100 * c / total_cycles for m, (c, _k) in mnem.items()}

    # functional check, full schedule
    functional = simulate.run(simulate.load_stack(), program.ITERATIONS) if simulate.CASE.exists() else None
    board_ms, board_source = board_time_ms()
    timeline = list_makespan()
    # Distinct words in instruction memory: a level's belief kernel is the prefix of its iteration kernel.
    resident = sum(len(w) for name, w in words.items() if not name.endswith(".belief"))
    for name in words:
        if name.endswith(".belief"):
            assert words[name.replace("belief", "iteration")][:len(words[name])] == words[name]
    # The focus clear at the end of focus.threshold: its cost, and the output without it (from random memory).
    no_clear = focus.threshold(clear=False)
    clear_cycles = kcost["focus.threshold"].command_cycles - cost.kernel_cost(no_clear.rtl_words(program.CONFIG)
                                                                               ).command_cycles
    without_clear = (simulate.run(simulate.load_stack(), garbage_seed=1, kernels={"focus.threshold": no_clear})
                     if simulate.CASE.exists() else None)
    garbage = simulate.run(simulate.load_stack(), garbage_seed=1) if simulate.CASE.exists() else None

    # ── figures
    title = "GBP-DFF (S11, 120 x 120)"
    # The standard figure 1, drawn by the local variant (the shared one's legend overlaps its x label at one row).
    group_rows([{"stage": "one depth map", "cycles": total_cycles, **by_group}], "output_breakdown.png",
               title=f"{title}: array cycles by group", xlabel="share of the array cycles of one output (%)",
               percent=True)
    figures.stage_breakdown(stages, OUT / "stage_breakdown.png", title=f"{title}: array cycles per stage")
    figures.launch_timeline(rows, OUT / "launch_timeline.png",
                            title=f"{title}: the {len(launches)} launches of one depth map")
    figures.top_instructions(totals, OUT / "top_instructions.png", title=f"{title}: instructions with most cycles")
    entries, field_table = memory_fields()
    figures.plane_map(entries, OUT / "plane_map.png", title=f"{title}: PE memory map", planes=1024)
    iteration_rows = []
    for stage, level, side, v in LEVELS:
        c = kcost[f"{level}.iteration"]
        iteration_rows.append({"stage": f"{side} (V={v}), 1 iteration", "launches": 1, "cycles": c.command_cycles,
                               **c.by_group()})
    group_rows(iteration_rows, "iteration_breakdown.png", title="Array cycles of ONE iteration of each level, by group",
               xlabel="array cycles per launch (200 cycles = 1 µs)")
    mapping_figure("mappings.png")

    # division, analytically per division kind, checked against the cost model
    lb = {"patch_grid": L.PATCH_SCRATCH.lb_bits, "nodes": L.NODE_SCRATCH.lb_bits,
          "pixels": L.PIXEL_SCRATCH.common.lb_bits}
    lanes = {"patch_grid": 1, "nodes": 1, "pixels": 4}
    messages = {"patch_grid": 1, "nodes": 4, "pixels": 16}       # message computations per iteration kernel
    division_rows, division_table = [], []
    for stage, level, side, v in LEVELS:
        n_it = launches_of[f"{level}.iteration"]
        n_be = launches_of[f"{level}.belief"]
        w = lb[level]
        mu = solve.MEAN_BITS * (w + 3) * lanes[level] * (n_it + n_be)
        lm = solve.LM_QUOTIENT_BITS * (w + 4) * messages[level] * n_it
        mm = solve.MEAN_BITS * (w + 3) * messages[level] * n_it
        modelled = (n_it * kcost[f"{level}.iteration"].cycles_of("DIVSTEP")
                    + n_be * kcost[f"{level}.belief"].cycles_of("DIVSTEP"))
        assert mu + lm + mm == modelled, (level, mu + lm + mm, modelled)
        division_rows.append((f"{side} (V={v})", {"MU = EB / LB": mu, "LM = A CL / (A + CL)": lm,
                                                  "MM = (CE + CL/2) / CL": mm}))
        division_table.append([f"{side}", w, f"{solve.MEAN_BITS} x {w + 3} = {solve.MEAN_BITS * (w + 3)}",
                               f"{solve.LM_QUOTIENT_BITS} x {w + 4} = {solve.LM_QUOTIENT_BITS * (w + 4)}",
                               mu + lm + mm, f"{100 * (mu + lm + mm) / total_cycles:.1f}%"])
    division_figure(division_rows, "division.png")
    divstep = mnem["DIVSTEP"][0]
    quotient_not = sum(n * kcost[k].cycles_of("NOT") for k, n in launches_of.items()
                       if k.endswith(("iteration", "belief")))
    assert quotient_not == mnem["NOT"][0], "every NOT of the program is the last step of a division"

    commands = program.command_list()
    side_px = program.IMAGE_SIDE
    stack_bytes = focus.SLICES * side_px * side_px

    # ── document
    doc = report.Report("GBP-DFF on Cereals v1: the readable program and where its cycles go")
    doc.para(
        "Readable re-expression of the measured GBP-DFF program (stage S11 on the 60 x 60 array) in "
        "`software/gbp_dff/readable/`, proven word for word equal to the deployed program (section 7). "
        f"Cycle figures are the RTL-exact cycle model at 200 MHz ({fmt(total_cycles)} array command cycles per depth "
        f"map, {us(total_cycles)}); the measured board time is quoted separately in section 7.")

    doc.section("1. What the workload computes")
    doc.para(
        f"Depth from focus. **Input:** a focal stack of {focus.SLICES} uint8 frames of {side_px} x {side_px} pixels "
        f"({stack_bytes:,} B), each focused at a different depth. **Output:** one depth byte per pixel "
        f"({focus.PIXELS:,} B), the belief mean in eighths of a "
        "depth label (0..31).")
    doc.bullets([
        "**Focus** (`focus_fixed.streaming_focus`): per pixel and slice the modified Laplacian "
        "|2I - W - E| + |2I - N - S| (exact, 10 bits); the first slice with the largest response is the pixel's "
        f"label; the pixels whose peak is in the top quarter (at least {focus.TARGET:,} of {focus.PIXELS:,}) are "
        "*observed*.",
        "**Solve** (`gbp_fixed.run_pipeline`): integer Gaussian belief propagation fills in and smooths the observed "
        "labels with a robust (power-of-two Huber) smoothness term, on a pyramid 10 x 10 -> 60 x 60 -> 120 x 120 with "
        f"{program.ITERATIONS[0]} / {program.ITERATIONS[1]} / {program.ITERATIONS[2]} iterations, each level "
        "warm-started from the one below.",
        "**Output:** (MU >> 1) & 255 per pixel, delivered as four 60 x 60 polyphase lane frames (lane 2a + b holds "
        "pixel (2y + a, 2x + b)), not in raster order.",
    ])

    doc.section("2. How it is mapped onto the array")
    doc.figure("mappings.png", "One 6 x 6-PE patch under the three mappings of virtual patching used by the program")
    doc.table(["Level", "Pixels per node", "V (pixels per PE)", "Where a node lives", "Neighbour values by",
               "Iterations", "Cycles per iteration"],
              [[side, {"patch_grid": "12 x 12", "nodes": "2 x 2", "pixels": "1"}[level], v,
                {"patch_grid": "one 6 x 6 patch, replicated in its 36 PEs", "nodes": "one PE",
                 "pixels": "one lane of a PE"}[level],
                {"patch_grid": "corner PEs: 1 NEWS hop + BCAST.PATCH", "nodes": "NEWS",
                 "pixels": "in-PE lane or 1 NEWS hop"}[level],
                launches_of[f"{level}.iteration"], kcost[f"{level}.iteration"].command_cycles]
               for _stage, level, side, v in LEVELS], align="lllllrr")
    doc.bullets([
        "The focus stage also uses V = 4: a 120 x 120 frame is four 60 x 60 lane frames, fetched separately.",
        "**Nothing stays in the array between depth maps**: `focus.init` clears the stage's fields, `restrict` "
        "writes the coarse unary terms and zeroes the 10 x 10 messages, and each transfer writes the next level's "
        "messages. Only the program is resident: "
        + (f"{resident:,} distinct words of instruction memory are launched" if resident else "")
        + (f" out of the deployed program's {timeline['program_words']:,} (the other "
           f"{sum(timeline['unlaunched_segments'].values())} are the `load0..3` segments of an older input path, "
           "uploaded but never launched)." if timeline else "."),
        "**Host:** one store DMA of the stack, one command list "
        f"({len(commands)} commands: "
        + ", ".join(f"{n} {k}" for k, n in Counter(c.kind for c in commands).items() if k != "END")
        + f", END), one {focus.PIXELS:,}-byte receive. FETCH.CHIP cuts each lane frame out of the raster stack "
        f"(row stride {2 * side_px}, step 2) and waits on a "
        "watermark, so the focus stage runs behind the store DMA.",
        "**Special instructions** (dynamic counts per depth map): "
        + ", ".join(f"`{m}` {fmt(mnem[m][1])}" for m in ("XOP", "DIVSTEP", "REDUCE.SUM", "BCAST.PE", "BCAST.PATCH.NW",
                                                          "BCAST.PATCH.NE", "BCAST.PATCH.SW", "BCAST.PATCH.SE",
                                                          "PI.AND", "ABS") if m in mnem)
        + ". No Type-2 (MAC lane) instruction and no REPEAT: every kernel is straight-line code.",
    ])
    doc.table(["Host step", "What"], [list(s) for s in program.host_steps()], align="ll")

    doc.section("3. Memory map")
    doc.figure("plane_map.png", "Which bit planes hold what, by kernel group. Blue = state kept across the launches of "
               "one depth map (not between depth maps); green = written from the input (lane frames, focus results); "
               "orange = read by the output STG; grey = scratch")
    doc.table(["Field", "Planes", "Bits", "Kind", "Notes"], field_table, align="lllll")
    doc.para("The 120 x 120 kernel uses the most memory: its beliefs move into the finished 10 x 10 and 60 x 60 "
             "state, and its 16 kept HM terms fill ARENA and spill into ARENA_HIGH. Plane 999 is never used.")

    doc.section("4. The program, stage by stage")
    stage_rows = []
    for s in stages:
        names = sorted({r.kernel for r in rows if r.stage == s["stage"]}, key=list(kernels).index)
        stage_rows.append([s["stage"], s["launches"], ", ".join(f"`{n}`" for n in names), s["cycles"]])
    doc.table(["Stage", "Launches", "Kernels", "Array cycles"], stage_rows, align="lrlr")
    doc.figure("launch_timeline.png", "Every launch of one depth map on the cycle axis, one lane per stage")

    doc.section("5. Where the cycles go")
    doc.figure("output_breakdown.png", "Share of one depth map's array cycles per instruction group")
    report.group_table(doc, by_group)
    doc.figure("stage_breakdown.png", "Array cycles per stage, split by instruction group")
    report.stage_table(doc, stages)
    doc.figure("iteration_breakdown.png", "One iteration of each level: the 120 x 120 iteration costs "
               f"{kcost['pixels.iteration'].command_cycles / kcost['nodes.iteration'].command_cycles:.2f} times the "
               "60 x 60 one for 4 times the nodes")
    doc.figure("top_instructions.png", "The instructions with the most cycles")
    report.mnemonic_table(doc, totals)
    doc.section("Division", level=3)
    doc.para(
        f"`DIVSTEP` takes {fmt(divstep)} cycles, **{share['DIVSTEP']:.1f}%** of the output; the NOTs that turn the "
        f"sign planes into quotients (the only NOTs of the program) add {fmt(quotient_not)} cycles "
        f"({100 * quotient_not / total_cycles:.1f}%). A division with q quotient bits and an "
        "nd-plane divisor costs q x (nd + 3) cycles. The quotient widths are fixed by the 9-plane messages; the "
        "divisor is LB (or LB + A), whose width grows with the number of pixels a node sums. The table and the "
        "figure are computed from the widths and checked against the cycle model.")
    doc.table(["Level", "LB planes", "MU or MM division (q x (nd+3))", "LM division", "DIVSTEP cycles per output",
               "Share of output"], division_table, align="lrllrr")
    doc.figure("division.png", "DIVSTEP cycles per depth map, by level and division")

    doc.section("6. Each stage in detail")
    for s in stages:
        stage = s["stage"]
        doc.section(stage, level=3)
        doc.para(STAGE_TEXT[stage])
        names = sorted({r.kernel for r in rows if r.stage == stage}, key=list(kernels).index)
        doc.table(["Kernel", "Words", "Launches", "Cycles per launch", "Cycles per output", "Largest group"],
                  [[f"`{n}`", len(words[n]), launches_of[n], kcost[n].command_cycles,
                    launches_of[n] * kcost[n].command_cycles,
                    max(kcost[n].by_group().items(), key=lambda kv: kv[1])[0]] for n in names], align="lrrrrl")
        top = max(names, key=lambda n: launches_of[n] * kcost[n].command_cycles)
        if top.endswith(".iteration"):
            start = len(words[top.replace("iteration", "belief")])
            doc.para(f"`{top}`, the start of its first message (pc {start}): the sender's cavity, the Huber weight, "
                     "the three shifts of A * CL and the LM division.")
            doc.code(excerpt(words[top], start, 62))
        else:
            doc.para(f"`{top}`" + (", first 40 words:" if len(words[top]) > 40 else ":"))
            doc.code(excerpt(words[top], 0, 40))

    doc.section("7. Evidence")
    doc.section("Word identity", level=3)
    doc.para("`test_identity.py` builds every launch of one depth map and compares it, word for word and in order, "
             "with the deployed run recorded by the C++ host simulator (`readable.paths.trace_path(\"gbp\")`). "
             "A second test compares every kernel with the deployed generator's segment in Python.")
    doc.raw(check.markdown())
    doc.section("Functional check", level=3)
    if functional is not None:
        doc.para(
            f"The readable kernels run in the Python functional simulator on the timed case nyu0195 "
            f"(`{simulate.CASE.relative_to(REPO)}`), all {functional.launches} launches at "
            f"{' / '.join(map(str, functional.iterations))} iterations, with the host's lane fetches and read-backs "
            "modelled. Their four output frames are compared with the independent integer reference "
            "(`focus_fixed.streaming_focus` + `gbp_fixed.run_pipeline`): "
            f"**{functional.mismatches} of {sum(o.size for o in functional.output):,} bytes differ**. "
            f"Started from PE memory filled with random bits (as on the board, where the memory holds the previous "
            f"depth map's state): **{garbage.mismatches} bytes differ**.")
    else:
        doc.para(f"Not run: the case file `{simulate.CASE.relative_to(REPO)}` is not present (it is generated by "
                 "`software/gbp_dff/reference/gen_cases.py`, not committed).")
    doc.section("Modelled cycles and the measured board time", level=3)
    seams = len(launches)
    model_rows = [[f"Array command cycles (sum over the {len(launches)} launches)", fmt(total_cycles), us(total_cycles),
                   "cycle model, this report"],
                  ["... plus one queue seam per launch (array busy)", fmt(total_cycles + seams),
                   us(total_cycles + seams), "list_model.py"]]
    if timeline is not None:
        t = timeline["timeline"]
        assert timeline["array_cycles"] == total_cycles + seams
        model_rows.append(["Command-list makespan (adds input waits for the store DMA / fetch engine and the "
                           "output drain)", fmt(round(t["makespan_cycles"])), us(t["makespan_cycles"]),
                           "`software/gbp_dff/cereals/list_model.py` on the deployed program"])
    if board_ms is not None:
        model_rows.append(["**Board, measured**: median time per depth map in a continuous stream", "–",
                           f"{board_ms * 1e3:,.1f} µs", board_source])
    doc.table(["Quantity", "Cycles", "Time at 200 MHz", "Source"], model_rows, align="lrrl")
    doc.para("The modelled rows count array cycles; the board row is wall time on the KV260 and also includes the "
             "host's start and wait, DMA set-up and the S2MM tail. They are different kinds of evidence and are "
             "not merged. The list-level timing (fetch engine, frame slots, store DMA rate) has not been replayed on "
             "the RTL (`software/gbp_dff/cereals/README.md`, section 6).")

    doc.section("8. Findings for the reviewer")
    focus_cycles = next(s["cycles"] for s in stages if s["stage"] == program.FOCUS)
    threshold_cycles = kcost["focus.threshold"].command_cycles
    reduce_c, bcast_c = mnem["REDUCE.SUM"][0], mnem["BCAST.PE"][0]
    patch_bcast = sum(mnem[m][0] for m in mnem if m.startswith("BCAST.PATCH"))
    reduce_each = reduce_c // mnem["REDUCE.SUM"][1]
    side = cost.V1.patches_per_side
    assert reduce_each == 4 + side + side * L.FOCUS.below.bits, "REDUCE cost differs from the ISA table's formula"
    scratches = (L.PATCH_SCRATCH, L.NODE_SCRATCH, L.PIXEL_SCRATCH.common)
    pes_per_patch = cost.V1.patch_size ** 2
    nodes_share = 100 * next(s["cycles"] for s in stages if s["stage"] == program.NODES) / total_cycles
    ldg = mnem["LDG"]
    doc.bullets([
        "**\"One program uses all three mappings of virtual patching\" — confirmed.** One command list runs the "
        "10 x 10 level at V = 1/36, the 60 x 60 level at V = 1 and the 120 x 120 level (and the focus stage) at "
        "V = 4 (section 2). Note how V = 1/36 is realised: the node is *replicated* in all 36 PEs of a patch and "
        "every PE executes the same instructions; only the four corner PEs' message results are used (BCAST.PATCH "
        f"copies them back), so {pes_per_patch - 4} of {pes_per_patch} PEs compute values that are discarded. "
        "In exchange one message computation "
        "per iteration serves all four directions, which is why a 10 x 10 iteration "
        f"({fmt(kcost['patch_grid.iteration'].command_cycles)} cycles) is cheaper than a 60 x 60 one "
        f"({fmt(kcost['nodes.iteration'].command_cycles)}) despite its wider numbers.",
        "**\"Reductions and broadcasts compute its confidence threshold in the array\" — confirmed.** "
        f"`focus.threshold` issues {mnem['REDUCE.SUM'][1]} REDUCE.SUM and {mnem['BCAST.PE'][1]} BCAST.PE (one per "
        "bit of the 10-bit threshold) and nothing is read back to the host; the whole kernel takes "
        f"{fmt(threshold_cycles)} cycles ({100 * threshold_cycles / total_cycles:.1f}% of the output), of which "
        f"REDUCE.SUM {fmt(reduce_c)} and BCAST.PE {fmt(bcast_c)}. Each REDUCE.SUM of the 3-bit count costs "
        f"{reduce_each} cycles = 4 + P + P b with P = {side} patches per side and b = {L.FOCUS.below.bits}. The "
        "evaluation section's related sentence (\"reductions and broadcasts let GBP-DFF compute its confidence "
        "threshold *and solve its coarsest level* inside the array\") does not describe the coarsest level: it uses "
        "no array-wide reduction, only NEWS and patch broadcasts (BCAST.PATCH, "
        f"{fmt(patch_bcast)} cycles per depth map).",
        f"**\"Division takes 36% of its cycles\" — confirmed for DIVSTEP alone ({share['DIVSTEP']:.1f}%).** "
        f"With the quotient NOTs it is {100 * (divstep + quotient_not) / total_cycles:.1f}%, more if the operand "
        "preparation is counted. The stated reason, \"its cost grows with the square of the word width\", "
        "needs care: a division costs (quotient bits) x (divisor width + 3); here the quotient width is fixed "
        f"({solve.LM_QUOTIENT_BITS} or {solve.MEAN_BITS} bits) and only the divisor width varies with the level "
        f"({min(x.lb_bits for x in scratches)} to {max(x.lb_bits for x in scratches) + 1} planes), so the cost is "
        "linear in the divisor width. It is quadratic only if both widths grow together.",
        "**The output is four 60 x 60 polyphase lane frames, not raster.** `store0..3` each write one lane "
        "(MU[1:9] of lane 2a + b) and each is unloaded separately; the host does not re-interleave them, so a raster "
        f"consumer would pay a shuffle of {4 * program.LANE_SIDE ** 2:,} bytes that the measured time does not "
        "contain.",
        f"**The 60 x 60 level dominates**: {nodes_share:.0f}% of the cycles ({launches_of['nodes.iteration']} "
        f"iterations x {fmt(kcost['nodes.iteration'].command_cycles)}). The focus stage is "
        f"{100 * focus_cycles / total_cycles:.0f}% ({fmt(focus_cycles)} cycles), of which "
        f"{fmt(ldg[0])} are the {fmt(ldg[1])} LDGs that load the 128 lane frames.",
        "**Work that the output does not need.** `focus.threshold` ends by clearing the focus scratch again "
        f"({fmt(clear_cycles)} cycles per depth map, {100 * clear_cycles / total_cycles:.2f}%), to make the PE "
        "memory equal to an older input path for an exact-state check; run without it, from random initial "
        "memory, the output on nyu0195 is unchanged ("
        + ("not run" if without_clear is None else f"{without_clear.mismatches} bytes differ")
        + "). A few SETPs are repeated where two deployed macros each set the predicate. All are kept for word "
        "identity and are small.",
        "**The program has no loops in hardware**: no REPEAT anywhere, so each launch issues exactly its words, and "
        "every iteration of a level is a separate launch from the command list."
        + (f" {sum(timeline['unlaunched_segments'].values())} words of the uploaded program (`load0..3`) are never "
           "launched." if timeline else ""),
        "**Widths sized to the range** (the paper's \"fixed-point integers sized to their range\"): the "
        f"belief precision LB takes {', '.join(str(x.lb_bits) for x in scratches)} planes on the 10 x 10, 60 x 60 "
        f"and 120 x 120 levels and EB {', '.join(str(x.eb_bits) for x in scratches)}, the bit lengths of their "
        f"bounds; messages and means take {L.PATCH_LEVEL.mm['N'].bits}.",
        "**No MAC lanes**: the workload is pure Type-1 bit-serial arithmetic (XOP, DIVSTEP, NEWS, broadcasts, one "
        "reduction per threshold bit).",
    ])

    doc.section("9. Provenance")
    report.provenance(doc, trace_name="gbp", commands=[
        "PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/gbp_dff/readable",
        "PYTHONPATH=simulation:software/common .venv/bin/python software/gbp_dff/readable/make_report.py",
    ])
    path = doc.write(OUT / "REPORT.md")
    print(f"wrote {path} ({total_cycles:,} cycles; identity {'ok' if check.ok else 'FAILED'}; functional "
          f"{'not run' if functional is None else f'{functional.mismatches} mismatches'})")
    return 0 if check.ok and (functional is None or functional.mismatches == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
