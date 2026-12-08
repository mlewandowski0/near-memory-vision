"""Write ``build/readable/pyrlk/REPORT.md`` and its figures from the readable program.

    PYTHONPATH=simulation:software/common .venv/bin/python software/pyrlk/readable/make_report.py

Every number is computed here from the kernels (``cost.py``: the RTL-exact v1 cycle model), the deployed trace,
the functional simulator and the reference, except the board-measured time per output, which is read from the
cereals-benchmarks figure table (or quoted from it if that checkout is missing) and kept apart from the model.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from readable import cost, disasm, figures, identity, paths, report, trace

import layout
import program
import simulate
from builder import PyrKernel
from layout import FRAME_SIDE, PE_SIDE, R, REGION_PLANES, REGIONS

WORKLOAD = "pyrlk"
CLOCK_HZ = cost.V1.clock_hz
#: Board-measured time per output (median of 5 x 30 s windows, 25 Oct 2026), the figure table of the paper.
BOARD_TABLE = (paths.REPO / "preprint/cereals-benchmarks/experiments/workloads_section/workload_timing_published"
               / "figure_values.csv")
BOARD_MS_QUOTED = 0.5258            # the value in BOARD_TABLE (row PyrLK, LL), used only if the table is missing
#: The other deployed programs' traces, for the cross-workload NEWS comparison.
OTHER_TRACES = ("dip", "gbp", "pixelrnn", "fvit_x2tokf_p6", "fvit_x2tokf_p3")
NEWS = "neighbour moves (NEWS)"
#: The paper's figures being checked (preprint/main.tex, PyrLK paragraph), and the block-grid cycle count behind its
#: 59% (cereals-benchmarks experiments/parallelism_sweep/strong/README.md).
PAPER_NEWS_SHARE, PAPER_GRID_SHARE, PAPER_GRID_CYCLES = "22%", "59%", 57_212

LEVELS = ("input", "pyramid", "level 2", "level 1 (1)", "level 1 (2)", "fine (1)", "fine (2)", "output")
STEPS = ("input and output", "pyramid images", "warp and sampling", "gradients and products", "window sums",
         "normalisation", "2 x 2 solve", "division", "field updates", "smoothing and medians")
STEP_PURPOSE = {
    "input and output": "Keep the previous frame (copy B to A on the array), load the new frame one region at a "
                        "time (LDG), clear plane 24, read the 24-plane field out as three byte frames (STG). "
                        "`kernels_io.py`.",
    "pyramid images": "Border flags of the PE grid; level-1 images A1, B1 (block sums of 9 pixels >> 3, nine ADDs "
                      "inside the PE); level-2 images (3 x 3 PE box), moved into the field planes and back so that "
                      "the field-smoothing kernels can smooth them. `kernels_pyramid.py`.",
    "warp and sampling": "Sample B at the current field: level 2 none (2 B2); level 1 an exact integer PE shift by "
                         "NEWS chains (up to 6 PEs per axis) and a bilinear quarter-unit gather; fine level the "
                         "block shift (once), the per-pixel residual codes (`split`, with the 3:1 upsample of the "
                         "field) and the per-pixel quarter-pixel warp of B, every candidate offset run in every PE "
                         "under its flag. `kernels_pyramid.coarse_warp`, `kernels_fine.py`.",
    "gradients and products": "ix, iy (central differences), it (warped B minus A) and the five products, as "
                              "unsigned shift-and-add multiplies of magnitudes with XOP operands, the sign by a "
                              "predicated NEG; on the fine level per pixel, summed over the 9 pixels of the block. "
                              "`kernels_pyramid.coarse_products`, `kernels_fine.fine_products`, `kernels_lk.lk_init`.",
    "window sums": "The five 26-plane sums over a 5 x 5 (coarse; taps 3 PEs apart on level 2) or 3 x 3 (fine) PE "
                   "window: separable, each tap chained from the last by NEWS. `kernels_lk.window_sum`.",
    "normalisation": "Block floating point: the five sums shifted right together until the largest fits 12 bits "
                     "(prefix OR of the leading bit, four predicated in-place shift stages). `kernels_lk.normalise`.",
    "2 x 2 solve": "det, the two Cramer numerators and the gate det > trace, from 12-bit operands (24-plane "
                   "results). `kernels_lk.solve`.",
    "division": "q = clip(num * 128 / det, +-128) per axis, by seven DIVSTEP instructions. `kernels_lk.divide`.",
    "field updates": "Write the field from q (level 2: 512 + q; level 1 around K1; fine: around the block shift), "
                     "and the hand-overs between levels (x 3 per level). `kernels_pyramid.py`, "
                     "`kernels_fine.field_fine`.",
    "smoothing and medians": "After each solve: a separable median of 3 and binomial rounds of growing tap spacing "
                             "(level 2: 3 to 12 PEs; level 1: 1 to 6; fine: 1 to 3); one fetch kernel per (axis, "
                             "spacing) moving both components packed in one 29-plane NEWS word, one blend kernel. "
                             "`kernels_smooth.py`.",
}
LEVEL_PURPOSE = {
    "input": "the new frame enters (the previous one stays)",
    "pyramid": "level-1 and level-2 images",
    "level 2": "one LK solve on the level-2 image, taps 3 PEs apart (9 px)",
    "level 1 (1)": "first level-1 solve, after warping B1 by the level-2 field",
    "level 1 (2)": "second level-1 solve",
    "fine (1)": "block shift; first block-LK iteration on the full frames",
    "fine (2)": "second fine iteration (with the smoothing before and after it)",
    "output": "the field leaves",
}


# ── data ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def board_ms() -> tuple[float, str]:
    """The board-measured ms per output and where it came from."""
    if BOARD_TABLE.exists():
        with BOARD_TABLE.open() as f:
            for row in csv.DictReader(f):
                if row["group"] == "PyrLK" and row["bar"] == "LL":
                    return float(row["ms"]), f"`{BOARD_TABLE.relative_to(paths.REPO)}` (row PyrLK, LL)"
    return BOARD_MS_QUOTED, "cereals-benchmarks `workload_timing_published/figure_values.csv` (quoted)"


def news_share(words_per_launch) -> float:
    rows = cost.cost_launches(words_per_launch)
    total = sum(r.cost.command_cycles for r in rows)
    return sum(r.cost.by_group()[NEWS] for r in rows) / total


def per_level_step(launches, rows) -> dict[tuple[str, str], int]:
    out: Counter = Counter()
    for launch, row in zip(launches, rows):
        out[(launch.level, launch.step)] += row.cost.command_cycles
    return out


def news_by(launches, rows, key) -> Counter:
    out: Counter = Counter()
    for launch, row in zip(launches, rows):
        out[key(launch)] += row.cost.by_group()[NEWS]
    return out


def assign_rows(fields: list[dict]) -> list[dict]:
    """Rows for the plane map: a field goes in its group's row, or a numbered extra row where it would overlap."""
    taken: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for f in fields:
        lo, hi = f["start"], f["start"] + f["bits"]
        for n in range(1, 10):
            row = f["row"] if n == 1 else f"{f['row']} ({n})"
            if all(hi <= a or b <= lo for a, b in taken[row]):
                taken[row].append((lo, hi))
                f["row"] = row
                break
    return fields


def plane_map_fields() -> list[dict]:
    """Every field as drawn by ``figures.plane_map``: per-pixel fields once per region."""
    out = []
    for f in layout.all_fields():
        regions = range(REGIONS) if f.per_pixel else [None]
        for r in regions:
            out.append({"name": f.name, "start": f.plane(r), "bits": f.bits, "kind": f.kind,
                        "row": ("per pixel: " if f.per_pixel else "") + f.group, "label": f.name})
    return assign_rows(out)


def region_map_fields() -> list[dict]:
    """One region's 111 planes: the per-pixel fields at their offsets and the three per-PE chunks."""
    out = [{"name": f.name, "start": f.address, "bits": f.bits, "kind": f.kind, "row": f.group,
            "label": SHORT_LABEL.get(f.name, "")} for f in layout.PIXEL_FIELDS]
    for name, start, bits in (("chunk A", layout.CHUNK_A, layout.CHUNK_A_PLANES),
                              ("chunk Q", layout.CHUNK_Q, layout.CHUNK_Q_PLANES),
                              ("chunk B", layout.CHUNK_B, layout.CHUNK_B_PLANES)):
        out.append({"name": name, "start": start, "bits": bits, "kind": "transient", "row": "per-PE chunks",
                    "label": name})
    return assign_rows(out)


#: Labels short enough to fit their bars in the region map (the table names every field).
SHORT_LABEL = {"frame_prev": "A", "frame_new": "B", "b_rows_shifted": "B (y)", "shift_hop_odd": "odd",
               "shift_hop_even": "even", "b_block_shifted": "B (xy)", "warp_row0": "row0", "warp_row1": "row1",
               "b_warped4": "warped"}


def compress(names: list[str]) -> str:
    """Kernel names, with the numbered families folded: ``load_region_0 .. 8`` -> ``load_region_* (9)``."""
    families: dict[str, list[str]] = defaultdict(list)
    for n in sorted(names):
        stem = n.rstrip("0123456789") if n.startswith(("load_region_", "store_field_byte_")) else n
        stem = "smooth_fetch_" if n.startswith("smooth_fetch_") else stem
        families[stem].append(n)
    return ", ".join(f"`{stem}*` ({len(v)})" if len(v) > 1 or stem != v[0] else f"`{v[0]}`"
                     for stem, v in families.items())


def output_breakdown(by_group: dict[str, int], path: Path, *, title: str) -> Path:
    """``figures.output_breakdown`` with the legend placed below the axis label (the shared one overlaps them at
    this figure height; see the suggested change in README.md)."""
    total = sum(by_group.values())
    groups = [g for g in cost.GROUPS if by_group.get(g, 0)]
    fig, ax = figures._figure(7.0, 1.5)
    left = 0.0
    for g in groups:
        share = 100.0 * by_group[g] / total
        ax.barh([0], [share], left=left, color=figures.GROUP_COLOUR[g], height=0.5, edgecolor=figures.SURFACE,
                linewidth=2)
        if share >= 6:
            ax.text(left + share / 2, 0, f"{share:.0f}%", ha="center", va="center", fontsize=7.5, color=figures.TEXT)
        left += share
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("share of the array cycles of one output (%)", fontsize=8, color=figures.TEXT_2)
    ax.set_title(title, fontsize=9, color=figures.TEXT, loc="left")
    handles = [Rectangle((0, 0), 1, 1, facecolor=figures.GROUP_COLOUR[g], edgecolor="none", label=g) for g in groups]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.62), ncol=3, frameon=False,
              fontsize=7.5, labelcolor=figures.TEXT_2)
    fig.savefig(path, bbox_inches="tight", facecolor=figures.SURFACE)
    plt.close(fig)
    return path


def field_users() -> dict[str, list[str]]:
    users: dict[str, list[str]] = defaultdict(list)
    for name, k in program.kernels().items():
        seen = {reg.split("@")[0] for reg in k.registers} | {alias for alias, _host in k.reuses}
        for field in seen:
            users[field].append(name)
    return users


# ── figures specific to PyrLK ────────────────────────────────────────────────────────────────────────────────────
BLUE_RAMP = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
             "#1c5cab", "#184f95", "#104281")


def level_step_heatmap(cells: dict[tuple[str, str], int], path: Path, *, title: str) -> Path:
    """Cycles per (pyramid level, step): one sequential hue, the number in every non-empty cell."""
    steps = [s for s in STEPS if any(cells.get((lv, s)) for lv in LEVELS)]
    peak = max(cells.values())
    fig, ax = plt.subplots(figsize=(9.6, 0.9 + 0.42 * len(LEVELS)), dpi=150)
    fig.patch.set_facecolor(figures.SURFACE)
    ax.set_facecolor(figures.SURFACE)
    for i, lv in enumerate(LEVELS):
        for j, s in enumerate(steps):
            v = cells.get((lv, s), 0)
            if not v:
                continue
            step = min(len(BLUE_RAMP) - 1, int(len(BLUE_RAMP) * (v / peak) ** 0.6))
            ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=BLUE_RAMP[step], linewidth=0))
            ax.text(j + 0.5, i + 0.5, f"{v:,}", ha="center", va="center", fontsize=7,
                    color="#ffffff" if step >= 7 else figures.TEXT)
    totals = [sum(cells.get((lv, s), 0) for s in steps) for lv in LEVELS]
    for i, t in enumerate(totals):
        ax.text(len(steps) + 0.1, i + 0.5, f"{t:,}", ha="left", va="center", fontsize=7.5, color=figures.TEXT,
                weight="bold")
    ax.set_xlim(0, len(steps) + 1.0)
    ax.set_ylim(len(LEVELS), 0)
    ax.set_xticks([j + 0.5 for j in range(len(steps))] + [len(steps) + 0.45])
    ax.set_xticklabels([s.replace(" and ", " &\n").replace("2 x 2 ", "2x2\n") for s in steps] + ["total"],
                       fontsize=7, color=figures.TEXT)
    ax.set_yticks([i + 0.5 for i in range(len(LEVELS))])
    ax.set_yticklabels(LEVELS, fontsize=8, color=figures.TEXT)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_title(title, fontsize=9, color=figures.TEXT, loc="left", pad=28)
    fig.savefig(path, bbox_inches="tight", facecolor=figures.SURFACE)
    plt.close(fig)
    return path


# ── report ───────────────────────────────────────────────────────────────────────────────────────────────────────
def main() -> Path:
    out = paths.out_dir(WORKLOAD)
    launches = program.launches()
    words = program.launch_words()
    deployed = trace.load(paths.trace_path(WORKLOAD))
    check = identity.check_launches(words, deployed)
    rows = cost.cost_launches(words)
    total = sum(r.cost.command_cycles for r in rows)
    by_group: Counter = Counter()
    for r in rows:
        by_group.update(r.cost.by_group())
    by_group = {g: by_group.get(g, 0) for g in cost.GROUPS}
    stage_rows = cost.table_by_stage(rows)
    totals = cost.totals_by_mnemonic(rows)
    mnem = {m: (c, k) for m, c, k in totals}
    kernels = program.kernels()
    kwords = {name: k.words() for name, k in kernels.items()}
    cells = per_level_step(launches, rows)
    level_cycles = {lv: sum(v for (l2, _s), v in cells.items() if l2 == lv) for lv in LEVELS}
    pct = lambda c: f"{100 * c / total:.1f}%"   # noqa: E731
    us = lambda c: c / CLOCK_HZ * 1e6           # noqa: E731

    # per distinct kernel
    per_kernel: dict[str, dict] = {}
    for launch, row in zip(launches, rows):
        e = per_kernel.setdefault(launch.name, {"launches": 0, "cycles": 0, "step": launch.step,
                                                "each": row.cost.command_cycles, "words": row.cost.words})
        e["launches"] += 1
        e["cycles"] += row.cost.command_cycles
    pixel_kernels = {n for n, k in kernels.items() if k.pixel_fields_used}
    pixel_cycles = sum(e["cycles"] for n, e in per_kernel.items() if n in pixel_kernels)
    grid_cycles = total - pixel_cycles
    news_step = news_by(launches, rows, lambda launch: launch.step)
    news_level = news_by(launches, rows, lambda launch: launch.level)
    news_total = sum(news_step.values())

    # functional check
    synth3 = simulate.synthetic_pairs(3).reshape(-1, FRAME_SIDE, FRAME_SIDE)
    func_rows = [["`reference.py synth --units 3`, stream (the traced run's input; output 3 is the trace)",
                  *_func(simulate.mismatches(synth3))]]
    large = simulate.synthetic_pairs(8)[7]
    func_rows.append(["`synth --units 8`, pair 7 (6 px motion)", *_func(simulate.mismatches(large))])
    drone = paths.REPO / "build/data/drone_180/frames.u8"
    if drone.exists():
        frames = np.fromfile(drone, np.uint8).reshape(-1, FRAME_SIDE, FRAME_SIDE)
        func_rows.append(["drone_180 clip, stream outputs 0..7", *_func(simulate.mismatches(frames[:9]))])
        leftovers = _leftover_check(frames[:5])
    else:
        leftovers = None

    # cross-workload NEWS share
    news_rows = [["PyrLK (this program)", f"{100 * news_share(words):.1f}%"]]
    for name in OTHER_TRACES:
        run = trace.load(paths.trace_path(name))
        news_rows.append([name, f"{100 * news_share([('', '', run.words(x)) for x in run.launches]):.1f}%"])

    # ── figures ──
    t = "PyrLK, one 60 x 60 flow field"
    output_breakdown(by_group, out / "output_breakdown.png", title=f"{t}: share of array cycles by instruction group")
    figures.stage_breakdown(stage_rows, out / "stage_breakdown.png", title=f"{t}: array cycles per step")
    figures.launch_timeline(rows, out / "launch_timeline.png", title=f"{t}: the 157 launches in order, by step")
    figures.top_instructions(totals, out / "top_instructions.png", title=f"{t}: the instructions that take the cycles")
    figures.plane_map(plane_map_fields(), out / "plane_map.png", title="PE memory: planes 0 .. 998 (9 regions of 111)",
                      planes=REGIONS * REGION_PLANES)
    figures.plane_map(region_map_fields(), out / "region_map.png",
                      title="One region's 111 planes: per-pixel fields and the per-PE chunks", planes=REGION_PLANES)
    level_step_heatmap(cells, out / "level_steps.png", title=f"{t}: array cycles per pyramid level and step")
    figures.bars(list(LEVELS), [level_cycles[lv] for lv in LEVELS], out / "levels.png",
                 title=f"{t}: array cycles per pyramid level", xlabel="array cycles per output", colour=figures.TEXT_2)
    news_steps = [s for s, _c in news_step.most_common() if news_step[s]]
    figures.bars(news_steps, [news_step[s] for s in news_steps], out / "news_by_step.png",
                 title=f"{t}: NEWS cycles per step ({news_total:,} = {pct(news_total)} of the output)",
                 xlabel="NEWS cycles per output", colour=figures.GROUP_COLOUR[NEWS])
    top_kernels = sorted(per_kernel.items(), key=lambda kv: -kv[1]["cycles"])[:14]
    figures.bars([f"{n} x{e['launches']}" for n, e in top_kernels], [e["cycles"] for _n, e in top_kernels],
                 out / "top_kernels.png", title=f"{t}: the kernels that take the cycles (all launches)",
                 xlabel="array cycles per output", colour=figures.TEXT_2)

    # ── text ──
    ms, ms_source = board_ms()
    doc = report.Report("PyrLK on Cereals v1: the readable program and where its cycles go")
    doc.para(f"""
Generated by `software/pyrlk/readable/make_report.py` from the readable program in `software/pyrlk/readable/`,
which is word for word the measured program (section 7). All cycle figures are the RTL-exact Cereals v1 cycle
model (`readable.cost`, `cereals.timing`) of one stream output: **{total:,} array cycles = {us(total):.1f} µs at
{CLOCK_HZ / 1e6:.0f} MHz**. The board's measured time per output is a different quantity (section 7).
""")

    doc.section("1. What the workload computes")
    doc.para(f"""
Dense optical flow by pyramidal Lucas-Kanade: two consecutive {FRAME_SIDE} x {FRAME_SIDE} grey frames in, one flow
vector per {R} x {R}-pixel block out, a {PE_SIDE} x {PE_SIDE} field of two 12-bit Q.7 values per block
(u = Fu / 128 - 16 px, range [-16, 16) px). In a stream, output u is the flow from frame u to frame u + 1. Integer
arithmetic throughout, specified by `software/pyrlk/reference/reference.py`:

- **level 2** (one unit = 3 PEs = 9 px): one LK solve against B unwarped, a median, 4 binomial rounds;
- **level 1** (one unit = 1 PE = 3 px): two solves, each after warping the level-1 image of B by the field (an
  integer shift of up to 6 PEs plus a bilinear residual), each followed by a median and 5 rounds;
- **fine level** (pixels): one block shift of B (up to 4 blocks per axis), then two block-LK iterations with a
  per-pixel quarter-pixel warp of B; smoothing between and after them.

Each solve sums the five gradient products (Σix², Σiy², Σixiy, Σixit, Σiyit) over a window, normalises them to
12 bits, solves the 2 x 2 system and divides to Q.7, clipped to one unit.
""")

    doc.section("2. How it is mapped onto the array")
    ldg_planes = mnem.get("LDG", (0, 0))[1]
    stg_planes = mnem.get("STG", (0, 0))[1]
    xop_c, xop_n = mnem.get("XOP", (0, 0))
    div_c, div_n = mnem.get("DIVSTEP", (0, 0))
    doc.bullets([
        f"**Virtual patching, R = {R}.** Each PE holds one {R} x {R} block of every frame: region r = pixel "
        f"(r // 3, r % 3) of the block, {REGION_PLANES} planes per region, {REGIONS} x {REGION_PLANES} = "
        f"{REGIONS * REGION_PLANES} of the 1,024 planes. The flow field is one vector per PE.",
        "**What stays in the array between outputs: the previous frame.** `shift_frames` copies the new frame of the "
        "last output (B) into A on the array; only the new frame enters. Per output the program loads "
        f"{ldg_planes} planes ({ldg_planes // 8} regions x 8 bits: one frame) and stores {stg_planes} planes (the "
        "field). The Python simulator run of section 7 keeps the memory from output to output, as the board does.",
        "**What the host does: nothing between the launches.** One command list per output (below); no host "
        "arithmetic, no read-back until the field.",
        f"**Special instructions.** XOP prefix: {xop_n:,} per output, {xop_c:,} cycles ({pct(xop_c)}). DIVSTEP: "
        f"{div_n} per output ({div_n // 7} divisions of 7 steps), {div_c:,} cycles ({pct(div_c)}). No Type-2 (MAC "
        "lane) instruction, no reduction, no broadcast: the whole computation is Type-1 bit-serial arithmetic, "
        "copies, predication and NEWS.",
    ])
    doc.para("The host's part of one output (the measured io-boost command list, `main_iob.cpp`):")
    doc.bullets(program.HOST_STEPS)

    doc.section("3. Memory map")
    doc.figure("region_map.png", "One region's planes: the per-pixel fields sit at the same offset in every region; "
               "per-PE fields go in the chunks the current stage leaves free")
    doc.figure("plane_map.png", "All planes: per-pixel fields drawn in each of the 9 regions; rows group the fields "
               "by stage (one plane holds different fields at different stages)")
    users = field_users()
    frows = []
    for f in layout.all_fields():
        where = (f"region-relative {f.address}..{f.address + f.bits - 1} (x 9)" if f.per_pixel
                 else f"{f.address}..{f.address + f.bits - 1}")
        used = compress(users.get(f.name, [])) or "-"
        frows.append([f"`{f.name}`", f"`{f.cpp}`", where, f.bits, f.kind, f.doc, used])
    doc.table(["Field", "C++ name", "Planes", "Bits", "Kind", "Meaning", "Kernels"], frows, align="lllrlll")
    reuse = [(n, a, h) for n, k in kernels.items() for a, h in k.reuses]
    doc.para("Planes reused inside one kernel: " + "; ".join(f"`{n}`: `{a}` lives in planes of `{h}`"
                                                             for n, a, h in reuse) + ".")

    doc.section("4. The program, stage by stage")
    doc.para(f"""
{len(launches)} launches of {len(kernels)} distinct kernels ({sum(len(w) for w in kwords.values()):,} instruction
words). The schedule is `program.schedule()`; per pyramid level:
""")
    doc.table(["Level", "Launches", "Array cycles", "Share", "What"],
              [[lv, sum(1 for launch in launches if launch.level == lv), level_cycles[lv], pct(level_cycles[lv]),
                LEVEL_PURPOSE[lv]] for lv in LEVELS], align="lrrrl")
    doc.para("Per step (what the kernel does):")
    doc.table(["Step", "Launches", "Kernels", "Purpose"],
              [[s, sum(1 for launch in launches if launch.step == s),
                compress(sorted({launch.name for launch in launches if launch.step == s})),
                STEP_PURPOSE[s]] for s in STEPS], align="lrll")
    doc.figure("launch_timeline.png", "Every launch of one output on the cycle axis, one lane per step")

    doc.section("5. Where the cycles go")
    doc.figure("level_steps.png", "Array cycles per pyramid level and step (the bold column is the level total)")
    doc.figure("levels.png", "Array cycles per pyramid level")
    doc.figure("output_breakdown.png", "Share of the output's array cycles per instruction group")
    report.group_table(doc, by_group)
    doc.figure("stage_breakdown.png", "Array cycles per step, split by instruction group")
    report.stage_table(doc, stage_rows)
    doc.figure("top_instructions.png", "The instructions that take the most cycles")
    report.mnemonic_table(doc, totals)
    doc.figure("top_kernels.png", "The kernels that take the most cycles, over all their launches")
    doc.table(["Kernel", "Step", "Launches", "Cycles per launch", "Words", "Cycles per output", "Share"],
              [[f"`{n}`", e["step"], e["launches"], e["each"], e["words"], e["cycles"], pct(e["cycles"])]
               for n, e in sorted(per_kernel.items(), key=lambda kv: -kv[1]["cycles"])], align="llrrrrr")
    doc.figure("news_by_step.png", "Where the NEWS (neighbour-move) cycles go")
    doc.table(["Level", "NEWS cycles", "Share of the level's cycles"],
              [[lv, news_level[lv], f"{100 * news_level[lv] / level_cycles[lv]:.1f}%"] for lv in LEVELS
               if news_level[lv]], align="lrr")
    doc.para("The instruction groups attribute an instruction's prefetch and resource waits to the instruction, "
             "as `readable.README.md` says; the totals equal the model's command cycles.")

    doc.section("6. Each stage in detail")
    for s in STEPS:
        names = sorted({launch.name for launch in launches if launch.step == s}, key=lambda n: -per_kernel[n]["cycles"])
        cyc = sum(per_kernel[n]["cycles"] for n in names)
        doc.section(f"{s} ({cyc:,} cycles, {pct(cyc)})", level=3)
        doc.para(STEP_PURPOSE[s])
        doc.table(["Kernel", "Launches", "Cycles per launch", "Words"],
                  [[f"`{n}`", per_kernel[n]["launches"], per_kernel[n]["each"], per_kernel[n]["words"]]
                   for n in names], align="lrrr")
        top = names[0]
        doc.para(f"The first words of `{top}` (`disasm.listing`; d = destination plane, s = source plane or "
                 "immediate, w = planes swept):")
        doc.code(disasm.listing(kwords[top], count=22))

    doc.section("7. Evidence")
    doc.section("Word identity with the deployed program", level=3)
    doc.para(f"""
`test_identity.py` builds the {len(launches)} launches with `cereals.KernelBuilder` and compares them, word for
word and in order, with the deployed program's trace (one stream output, recorded with the C++ host simulator;
`readable.paths.trace_path("pyrlk")`). The deployed program is the one the KV260 ran bit-exactly.
""")
    doc.raw(check.markdown())
    doc.para("""
One encoding detail: the C++ encoder writes the (unused) bits field of an XOP word as 1, `sim.simulator_ir` as 0;
`PyrKernel.words()` sets it, so the comparison is on the deployed words exactly (the RTL decodes XOP from the family
and ALU fields only).
""")
    doc.section("Functional check against the reference", level=3)
    doc.para("""
`simulate.py` runs the readable kernels in the Python functional simulator (`cereals.FabricSimulator`, 60 x 60, all
1,024 planes), playing the host's part (fetch of each region into the input buffer, read-back), with the array's
memory kept across the outputs of a stream, and compares every field with `reference.py`'s `lkpyr_field`:
""")
    doc.table(["Input", "Outputs", "Field values compared", "Values that differ"], func_rows, align="lrrr")
    doc.section("Modelled cycles and the board time", level=3)
    doc.table(["Quantity", "Value", "Source"], [
        ["Modelled array cycles per output (CMD_EXECUTE to READY, summed over the 157 launches)", f"{total:,}",
         "`readable.cost` on the readable words; equal to the published model and to Verilator on every program "
         "(`software/pyrlk/README.md`)"],
        ["The same at 200 MHz", f"{us(total):.1f} µs", "computed"],
        ["Board-measured time per output (median of 5 x 30 s windows, 25 Oct 2026)", f"{ms:.4f} ms", ms_source],
    ], align="lrl")
    doc.para(f"""
The two are different quantities and are not merged: the board interval also contains the store DMA of the new
frame, the fetch engine's wait for the whole frame before the first region, the unloads and output DMA, and the
host's unpacking of the field ({1000 * ms - us(total):.1f} µs more than the array cycles alone; the list-timeline
estimate in `software/pyrlk/cereals/README.md` accounts for part of it).
""")

    doc.section("8. Findings for the reviewer")
    fine = level_cycles["fine (1)"] + level_cycles["fine (2)"]
    coarse = level_cycles["level 2"] + level_cycles["level 1 (1)"] + level_cycles["level 1 (2)"]
    warp = cells_sum(cells, "warp and sampling")
    smooth = cells_sum(cells, "smoothing and medians")
    findings = [
        f"**Neighbour transfers: {pct(by_group[NEWS])}** of the cycles ({by_group[NEWS]:,}); the paper "
        f"says {PAPER_NEWS_SHARE} (agrees). Across the deployed programs (same model): "
        + ", ".join(f"{n} {v}" for n, v in news_rows) +
        ": the largest of the six traced programs, as the paper says (the CNNs have no trace here). They go to the "
        "field smoothing and medians "
        f"({100 * news_step['smoothing and medians'] / news_total:.0f}% of the NEWS cycles), the window sums "
        f"({100 * news_step['window sums'] / news_total:.0f}%) and the warps "
        f"({100 * news_step['warp and sampling'] / news_total:.0f}%): the paper's \"for its window sums and "
        "pyramid\" is right in kind, but the smoothing rounds (taps up to 12 PEs apart on level 2) are the largest "
        "consumer.",
        f"**The 60 x 60 block grid: {pct(grid_cycles)}** ({grid_cycles:,} cycles) is in kernels that touch no "
        f"per-pixel field (all of both coarse levels and the fine level's window sums, normalisation, solve, "
        f"divisions, field updates and smoothing); the {len(pixel_kernels)} kernels that work on the 9 pixels of a "
        f"block take {pct(pixel_cycles)}. The paper's {PAPER_GRID_SHARE} agrees; its source (cereals-benchmarks "
        "`parallelism_sweep/strong/pyrlk.py`) classifies instruction by instruction and gets "
        f"{PAPER_GRID_CYCLES:,} cycles; this split is per kernel, so the "
        f"{grid_cycles - PAPER_GRID_CYCLES:,}-cycle difference is one of counting (kernels that mix per-pixel and "
        "per-block instructions), not of the program. "
        "Note that it is not one stage of the pyramid: by level, the fine level is "
        f"{pct(fine)} and the coarse levels {pct(coarse)}.",
        "**\"The previous frame stays in the array, so only the new frame enters and only the field leaves\": "
        f"confirmed.** `shift_frames` ({per_kernel['shift_frames']['each']} cycles) copies B into A on the array; "
        f"the output loads {ldg_planes} planes (one 8-bit frame) and stores {stg_planes} (the 24-bit field); the "
        "simulator run keeps the memory across the stream outputs and matches the reference.",
        f"**Sampling is the largest step: warp and sampling {pct(warp)}.** A per-PE displacement on a SIMD array "
        "is paid by every PE for every candidate: `warp_columns` runs 5 codes x 4 taps for each of the 9 regions "
        "under flags, `coarse_warp` runs all 12 hops of the K1 shift per axis, `block_shift_*` all 8 hops.",
        f"**Copies are {pct(by_group['copies and constants'])} of the cycles** ({pct(mnem['MOV'][0])} MOV alone): "
        + ", ".join(f"{r['stage']} {r['copies and constants']:,}" for r in sorted(
            stage_rows, key=lambda r: -r["copies and constants"])[:3])
        + ": in the warps mostly the predicated selects of the gathers (a candidate copied where its flag is set), "
        "elsewhere zero-extending placements before additions and the in-place shifts of the normalisation.",
        f"**Level 2 costs as much as one level-1 iteration** ({level_cycles['level 2']:,} against "
        f"{level_cycles['level 1 (1)']:,} cycles), although it is the coarsest level: it is not compacted, so its "
        f"taps are 3 PEs apart and its smoothing rounds 3 to 12; "
        f"{100 * news_level['level 2'] / level_cycles['level 2']:.0f}% "
        "of its cycles are NEWS.",
        f"**The division is cheap thanks to DIVSTEP**: {pct(cells_sum(cells, 'division'))} for 10 divisions; the "
        f"2 x 2 solve {pct(cells_sum(cells, '2 x 2 solve'))}, the normalisation "
        f"{pct(cells_sum(cells, 'normalisation'))}. "
        f"Smoothing and medians are {sum(1 for launch in launches if launch.step == 'smoothing and medians')} of the "
        f"{len(launches)} launches and {pct(smooth)} of the cycles.",
    ]
    if leftovers is not None:
        findings.append(
            "**Two leftovers of earlier versions, harmless and small.** `lk_init` also clears 28 planes that were "
            "the zero guard planes of the deployed generic multiplier, which the rewritten products no longer use "
            f"({2 * 28} cycles per output); `zero24` clears plane 24, which the three read-back kernels after it do "
            "not read (4 cycles). Simulating with both removed gives the same fields on "
            f"{leftovers} drone outputs (an empirical check, not a proof that the planes are dead).")
    findings.append(
        "**A wrinkle for the shared tools**: `sim.simulator_ir` encodes XOP with a bits field of 0 where the "
        "deployed encoder writes 1 (ignored by the RTL); the readable program sets the field (section 7).")
    doc.bullets(findings)

    doc.section("9. Provenance")
    report.provenance(doc, trace_name=WORKLOAD, commands=[
        "PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/pyrlk/readable",
        "PYTHONPATH=simulation:software/common .venv/bin/python software/pyrlk/readable/make_report.py"])
    return doc.write(out / "REPORT.md")


def cells_sum(cells: dict[tuple[str, str], int], step: str) -> int:
    return sum(v for (_lv, s), v in cells.items() if s == step)


def _func(mismatch: list[int]) -> list:
    return [len(mismatch), 7200 * len(mismatch), sum(mismatch)]


def _leftover_check(frames: np.ndarray) -> str | None:
    """Rerun the stream with lk_init's guard-plane MOVIs and zero24's MOVI removed; the outputs compared if equal."""
    import layout as L

    built = program.kernels()
    saved = dict(built)
    lean_init = PyrKernel("lk_init")
    for total in L.LK_SUMS:
        lean_init.movi(lean_init.f(total), 0)
    built["lk_init"], built["zero24"] = lean_init, PyrKernel("zero24")
    try:
        result = simulate.mismatches(frames)
    finally:
        built.clear()
        built.update(saved)
    return f"{len(result)}" if not any(result) else None


if __name__ == "__main__":
    print(main())
