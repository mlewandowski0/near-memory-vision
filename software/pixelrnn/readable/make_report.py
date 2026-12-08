"""Write ``build/readable/pixelrnn/REPORT.md`` and its figures.

    PYTHONPATH=simulation:software/common .venv/bin/python software/pixelrnn/readable/make_report.py [--quick]

Every number is computed here from the readable program (which the identity check proves equal to the deployed
one), the cycle model (``readable.cost``), the functional simulator, or a recorded board file read at run time; the
board files are named where they are used. ``--quick`` skips the 106-sequence TULIPS1 functional run (~1 minute).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter

import numpy as np
from cereals import FabricSimulator

import analysis
import kernels_cnn
import layout
import plans
import simulate
from program import BUNDLE, STAGES, V1, Program, load_weights
from readable import cost, disasm, figures, identity, paths, report, trace

WORKLOAD = "pixelrnn"
CLOCK_MHZ = V1.clock_hz / 1e6
BOARD_TIMES = paths.REPO / "preprint/cereals-benchmarks/experiments/workloads_section/workload_timing_published/" \
                           "figure_values.csv"
BOARD_PHASES = paths.REPO / "research/paper/cereals_v1_2026_10/results/final_board_20261025/verify/" \
                            "cereals_pixelrnn_iob.json"
EVALUATION = paths.REPO / "build" / "pixelrnn-evaluation"

STAGE_PURPOSE = {
    "reset": "x = h = +1 inside R, 0 outside (start of the sequence)",
    "input (LDG)": "4 input packets per round (2-bit sign codes, 16 pixels per PE) into the PE memory",
    "prepare": "per round: the 64 shifted input copies, the 5 x 5 box sums, A and NG",
    "CNN taps": "per round, one kernel per region: the 16 channels' sign tests, AND-ed into the pooled maps",
    "staging": "per round, one kernel per channel: pooled 16 x 16 maps -> each frame's 32 x 32 polyphase image",
    "move to R": "per frame: the frame's staged mosaic into the recurrent region",
    "recurrent copies": "per frame: the 8 neighbour offsets of x and h",
    "conv16 (x)": "per frame: K + conv16(x), by popcounts",
    "conv17 (h)": "per frame: + conv17(h)",
    "gate + update": "per frame: gate = sign(sum) inside R; h = h * gate",
    "output (conv18/19, save)": "frame 15: conv18(x) + conv19(h) into the output planes",
    "readout (STG)": "the 4 output phases to the capture buffer (UNLOAD.DRAM sends the 32 x 32 window)",
}


def output_breakdown(by_group: dict[str, int], path, *, title: str) -> None:
    """``readable.figures.output_breakdown`` with the legend moved below the axis label.

    The shared figure anchors its legend at -0.18 axis heights, which on its 1.5-inch-tall figure overlaps the x
    label; this local copy only changes that anchor (suggested shared change: anchor it from the figure height).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    total = sum(by_group.values())
    groups = [g for g in cost.GROUPS if by_group.get(g, 0)]
    fig, ax = plt.subplots(figsize=(7.0, 1.7), dpi=150)
    fig.patch.set_facecolor(figures.SURFACE)
    ax.set_facecolor(figures.SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(figures.GRID)
    ax.tick_params(colors=figures.TEXT_2, labelsize=8)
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
    ax.legend(handles=[Patch(facecolor=figures.GROUP_COLOUR[g], edgecolor="none", label=g) for g in groups],
              loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=4, frameon=False, fontsize=7.5,
              labelcolor=figures.TEXT_2)
    fig.savefig(path, bbox_inches="tight", facecolor=figures.SURFACE)
    plt.close(fig)


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%"


def board_time_ms() -> float:
    with BOARD_TIMES.open() as f:
        for row in csv.DictReader(f):
            if row["group"] == "PixelRNN" and row["bar"] == "LL":
                return float(row["ms"])
    raise KeyError("no PixelRNN LL row in " + str(BOARD_TIMES))


def group_rows(rows: list[cost.LaunchRow], label) -> list[dict]:
    """Like cost.table_by_stage, but keyed by an arbitrary label of each launch (None = skip)."""
    out: dict[str, dict] = {}
    for row in rows:
        key = label(row)
        if key is None:
            continue
        entry = out.setdefault(key, {"stage": key, "launches": 0, "cycles": 0, **{g: 0 for g in cost.GROUPS}})
        entry["launches"] += 1
        entry["cycles"] += row.cost.command_cycles
        for g, c in row.cost.by_group().items():
            entry[g] += c
    return list(out.values())


def functional_runs(p: Program, quick: bool) -> list[list]:
    """Rows for the evidence table: bundle, sequences, values compared, mismatches, seconds."""
    weights = [int(v) for v in p.weights]
    out = []

    def fresh() -> FabricSimulator:
        fabric = FabricSimulator(V1, trace=False)
        for address, plane in simulate.constant_planes(weights).items():
            fabric.backend.set_register_content_ints_grid(address, 1, plane.tolist())
        return fabric

    inputs = np.fromfile(BUNDLE / "inputs.f32", dtype=np.float32).reshape(-1, 16, 64, 64)
    expected = np.fromfile(BUNDLE / "expected.i8", dtype=np.int8).reshape(-1, 16, 23, 64, 64)
    fabric, t0 = fresh(), time.time()
    bad = sum(not np.array_equal(simulate.run_sequence(p, s, fabric), expected[i, 15, 20])
              for i, s in enumerate(inputs))
    out.append(["`pixelrnn-packed` (diagnostic; `expected.i8`, frame-15 output)", len(inputs), 4096 * len(inputs),
                bad, f"{time.time() - t0:.1f}"])
    if not quick and (EVALUATION / "inputs.f32").exists():
        x = np.fromfile(EVALUATION / "inputs.f32", dtype=np.float32).reshape(-1, 16, 64, 64)
        e = np.fromfile(EVALUATION / "expected_final.i8", dtype=np.int8).reshape(-1, 64, 64)
        fabric, t0 = fresh(), time.time()
        bad = sum(not np.array_equal(simulate.run_sequence(p, s, fabric), e[i]) for i, s in enumerate(x))
        out.append(["`pixelrnn-evaluation` (106 TULIPS1; `expected_final.i8`)", len(x), 4096 * len(x), bad,
                    f"{time.time() - t0:.1f}"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="skip the 106-sequence TULIPS1 functional run")
    args = ap.parse_args()
    out = paths.out_dir(WORKLOAD)

    p = Program(load_weights())
    launch_list = p.launch_list()
    launches = p.launches()
    deployed = trace.load(paths.trace_path(WORKLOAD))
    check = identity.check_launches(launches, deployed)
    check.raise_if_failed()
    rows = cost.cost_launches(launches)
    stage_rows = cost.table_by_stage(rows)
    total = sum(r.cost.command_cycles for r in rows)
    by_group = Counter()
    for r in rows:
        by_group.update(r.cost.by_group())
    by_group = {g: by_group.get(g, 0) for g in cost.GROUPS}
    mnemonics = cost.totals_by_mnemonic(rows)
    words_installed = sum(len(k.program) for k in p.kernels.values())

    # ── figures ───────────────────────────────────────────────────────────────────────────────────────────────────
    title = f"PixelRNN M1, one output ({total:,} array cycles)"
    output_breakdown(by_group, out / "output_breakdown.png", title=title + ": share by instruction group")
    figures.stage_breakdown(stage_rows, out / "stage_breakdown.png",
                            title="Array cycles per stage, by instruction group")
    figures.launch_timeline(rows, out / "launch_timeline.png", title="The 178 launches of one output, by stage")
    figures.top_instructions(mnemonics, out / "top_instructions.png", title="Instructions with the most cycles")
    short = {"compaction_masks": "cmp", "row_block_masks": "row", "column_block_masks": "col", "tile_edges": "",
             "staged_x": "staged x"}
    plane_fields = [{"name": f.name, "start": f.start, "bits": f.bits, "kind": f.kind, "row": f.row,
                     "label": short.get(f.name, f.name.replace("_", " "))} for f in layout.FIELDS]
    figures.plane_map(plane_fields, out / "plane_map.png", title="PE memory map (planes 0 .. 998)",
                      planes=layout.USABLE_PLANES)
    low = [f for f in plane_fields if f["start"] < 300]
    figures.plane_map(low, out / "plane_map_state.png", title="PE memory map, planes 0 .. 299: state, constants, "
                      "staging", planes=300)

    def phase_of(row: cost.LaunchRow) -> str:
        launch = launch_list[row.index]
        if launch.round is not None:
            return f"CNN, round {launch.round} ({len(p.rounds[launch.round])} frames)"
        if launch.frame is not None:
            return "recurrence, 16 frame steps" if launch.stage != "output (conv18/19, save)" else \
                "output convolutions (frame 15)"
        return "reset" if launch.stage == "reset" else "readout"
    phase_rows = group_rows(rows, phase_of)
    figures.stage_breakdown(phase_rows, out / "cnn_vs_recurrence.png",
                            title="CNN rounds, recurrence and output, by instruction group")

    def frame_of(row: cost.LaunchRow) -> str | None:
        launch = launch_list[row.index]
        if launch.frame is None:
            return None
        return f"frame {launch.frame:2d} (tile {p.tile_of(launch.frame)})"
    frame_rows = group_rows(rows, frame_of)
    figures.stage_breakdown(frame_rows, out / "frame_steps.png",
                            title="One recurrent frame step: array cycles (move, copies, conv16/17, gate, update)")

    # ── numbers for the text ──────────────────────────────────────────────────────────────────────────────────────
    stage_cycles = {r["stage"]: r["cycles"] for r in stage_rows}
    phase_cycles = {r["stage"]: r["cycles"] for r in phase_rows}
    frame_cycles = [r["cycles"] for r in frame_rows]
    phase_names = [k for k in phase_cycles if k.startswith("CNN")]
    cnn = sum(phase_cycles[k] for k in phase_names)
    recurrence = phase_cycles["recurrence, 16 frame steps"]
    per_frame_launches = Counter(launch_list[r.index].frame for r in rows if launch_list[r.index].frame is not None)
    model_us = total / CLOCK_MHZ
    board_ms = board_time_ms()
    phases = json.loads(BOARD_PHASES.read_text())["phases_us"]
    kinds = Counter()
    for name, k in p.kernels.items():
        kinds[name.split("[")[0]] += len(k.program)

    macros = analysis.stream(launches)
    b2b = analysis.back_to_back(macros)
    n_launch = Counter(name for _, name, _ in launches)
    dead = analysis.dead_writes(macros)
    unscheduled = 0
    original = plans.schedule
    try:
        plans.schedule = lambda units: (list(units), -1)
        for r in range(16):
            k, _ = kernels_cnn.taps(r, p.channels, p.cse)
            unscheduled += 2 * cost.kernel_cost(k.rtl_words(V1)).command_cycles
    finally:
        plans.schedule = original
    scheduled = stage_cycles["CNN taps"]

    # ── the report ────────────────────────────────────────────────────────────────────────────────────────────────
    doc = report.Report("PixelRNN on Cereals v1: the readable M1 program")
    doc.para(f"""
This report describes the program measured on the KV260 for PixelRNN (`software/pixelrnn/cereals/`, mapping "M1"),
through its readable re-expression in `software/pixelrnn/readable/`. The readable program builds every kernel with
`cereals.KernelBuilder` and is **word-for-word identical** to the deployed one ({check.launches_deployed} of
{check.launches_deployed} launches, section 7). Cycle numbers are the RTL-exact v1 cycle model at
{CLOCK_MHZ:.0f} MHz; the board time is a separate measurement and is never added to them.""")

    doc.section("1. What the workload computes")
    doc.para(f"""
PixelRNN (So et al., CVPR 2024; checkpoint `lips_no_noise.pt`) is a convolutional recurrent encoder with binary
weights. One output is one sequence of {layout.FRAMES} frames of 64 x 64 pixels, reduced to one 64 x 64 int8 feature
map (a classifier off the array then reads it). Per frame (`software/pixelrnn/reference/reference.py`):""")
    doc.bullets([
        "the input is the sign of each pixel: -1, 0 or +1;",
        "a 16-channel 5 x 5 convolution with weights ±1, 4 x 4 max-pool, threshold (0.14): a 16 x 16 ±1 map per "
        "channel, tiled 4 x 4 into a 64 x 64 *mosaic* x;",
        "the recurrence, h = +1 at the start: gate = sign(conv16(x) + conv17(h)) (+1 when >= 0), h = h * gate;",
        "after frame 15, output = conv18(x) + conv19(h) with the old h, in [-50, 50].",
    ])
    doc.para("""
All arithmetic is exact integer arithmetic; the weights (500 values of ±1) are read from the bundle the board used,
`build/pixelrnn-packed/weights.i8`.""")

    doc.section("2. How it is mapped onto the array")
    doc.bullets([
        f"**CNN, frame-parallel, 16 pixels per PE.** A frame fits one 16 x 16-PE tile (PE (y, x) holds pixels "
        f"(4y + ry, 4x + rx), *region* r = 4 ry + rx). The {layout.TILES} tiles of the {layout.SIDE} x {layout.SIDE} "
        f"array hold {layout.TILES} different frames: round 0 frames 0..6 in tiles {list(p.rounds[0])}, round 1 "
        f"frames 7..15 in all nine. The array is SIMD, so a round costs the same for 7 frames as for 9.",
        "**Sign tests instead of correlations.** With ±1 weights a channel's correlation is Box - 2P or 2P - Box "
        "(Box = plain 5 x 5 sum, P = sum over the channel's minority-sign taps), so only the sign of a 5-plane value "
        f"is computed. {len(p.cse.terms)} shared sub-sums (\"terms\") of tap pairs cut the additions per channel "
        "(`plans.plan_cse`). The 4 x 4 max-pool is an AND over the 16 regions of \"conv <= 0\".",
        "**Staging.** Each channel's pooled 16 x 16 map is decimated into 4 phases and moved, for all tiles at once, "
        "into each frame's 32 x 32 *polyphase* image (`plans.plan_stage` plans the walk).",
        f"**Recurrence, 4 pixels per PE, one frame at a time** on R, the {layout.REGION_SIDE} x {layout.REGION_SIDE}"
        f" PEs at ({layout.REGION_ORIGIN}, {layout.REGION_ORIGIN}). A ±1 convolution is K - 2(Q+ - Q-) with Q± "
        "popcounts of sign planes and K a constant plane; popcounts are full adders under XOP prefixes.",
        "**State kept in the array.** h stays in its 8 planes for the whole sequence; the constants (K of the four "
        "recurrent convolutions, tile-edge, compaction and block masks, region) are loaded once at start-up.",
        "**Host.** Per output, the CPU sign-packs the 16 float frames (NEON, 2-bit codes, 4 pixels per byte) into "
        "the store and unpacks the 4 output phases. Everything else (8 FETCH.CHIP, 178 LAUNCH, 4 UNLOAD.DRAM) is one "
        "stored command list run by the fetch engine, without host round trips.",
        "**Special instructions**: XOP (narrow / sign-extended sources and three-address results, "
        f"{sum(c for m, c, k in mnemonics if m == 'XOP'):,} cycles per output), NEWS, predicates, one REPEAT with "
        "strides (gate). No Type-2 MAC lanes, no DIVSTEP, no reductions or broadcasts.",
    ])

    doc.section("3. Memory map")
    doc.figure("plane_map.png", "PE memory map: fields that alias each other (the recurrence re-uses the CNN "
                                "scratch) are drawn on separate rows")
    doc.figure("plane_map_state.png", "The first 300 planes enlarged: the persistent state, the constants and the "
                                      "staging planes")
    doc.table(["Field", "Planes", "Bits", "Kind", "Contents"],
              [[f"`{f.name}`", f"{f.start}..{f.start + f.bits - 1}", f.bits, f.kind, f.meaning]
               for f in layout.FIELDS], align="llrll")
    doc.para(f"""
The shared tap terms occupy {len(p.cse.terms)} four-plane slots from plane {layout.term_slots(1)[0]}; plane
{layout.HAZARD_PLANE} (the driver's hazard-gap plane) is never used. Installed kernels: {len(p.kernels)} distinct,
{words_installed:,} instruction words (of 8,192), by kind:
{", ".join(f"{k} {v:,}" for k, v in kinds.most_common())}.""")

    doc.section("4. The program, stage by stage")
    doc.table(["Stage", "Launches", "Kernels", "Purpose"],
              [[s, sum(1 for launch in launch_list if launch.stage == s),
                ", ".join(sorted({launch.kernel.name.split("[")[0] for launch in launch_list if launch.stage == s})),
                STAGE_PURPOSE[s]] for s in STAGES], align="lrll")
    doc.figure("launch_timeline.png", "Every launch of one output on the cycle axis, one lane per stage")
    doc.para("Host and fetch-engine steps between the launches (`pixelrnn_m1.cpp`, `Path::update`):")
    doc.bullets(p.host_steps())

    doc.section("5. Where the cycles go")
    doc.figure("output_breakdown.png", "Share of one output's array cycles per instruction group")
    report.group_table(doc, by_group)
    doc.figure("stage_breakdown.png", "Array cycles per stage, by instruction group")
    report.stage_table(doc, stage_rows)
    doc.figure("cnn_vs_recurrence.png", "The two CNN rounds against the 16 recurrent steps and the output")
    doc.table(["Part", "Launches", "Array cycles", "Share", "Per frame"],
              [[r["stage"], r["launches"], r["cycles"], pct(r["cycles"], total),
                f"{r['cycles'] / layout.FRAMES:,.0f}" if r["stage"].startswith(("CNN", "recurrence")) else ""]
               for r in phase_rows], align="lrrrr")
    doc.para(f"""
The CNN (both rounds) takes {cnn:,} cycles ({pct(cnn, total)}), the recurrence {recurrence:,}
({pct(recurrence, total)}). The CNN rounds cost the same although round 0 holds 7 frames and round 1 holds 9
(SIMD); per frame that is {cnn / layout.FRAMES:,.0f} CNN cycles against {recurrence / layout.FRAMES:,.0f} recurrent
cycles.""")
    doc.figure("frame_steps.png", "Array cycles of each recurrent frame step (frame 15 includes conv18/19 and save)")
    doc.para(f"""
A frame step takes {min(frame_cycles):,} to {max(frame_cycles):,} cycles; the spread is the move of the staged
mosaic into R (0 to 24 NEWS hops, depending on the frame's tile) and, for frame 15, the output convolutions. A step
is {per_frame_launches[0]} launches ({per_frame_launches[15]} for frame 15).""")
    doc.figure("top_instructions.png", "The instructions with the most cycles")
    report.mnemonic_table(doc, mnemonics)
    doc.para("""
An instruction's prefetch and resource waits are attributed to it, so the groups can differ by about a percentage
point from the paper's breakdown figure, which counts waits separately; the totals are identical.""")

    doc.section("6. Each stage in detail")
    by_stage: dict[str, list[cost.LaunchRow]] = {}
    for r in rows:
        by_stage.setdefault(r.stage, []).append(r)
    for s in STAGES:
        rs = by_stage[s]
        top = max(rs, key=lambda r: r.cost.command_cycles)
        words = launches[top.index][2]
        doc.section(s, level=3)
        doc.para(f"{STAGE_PURPOSE[s]}. {len(rs)} launches, {sum(r.cost.command_cycles for r in rs):,} cycles. "
                 f"Most expensive kernel: `{top.kernel}`, {top.cost.command_cycles:,} cycles, {len(words)} words "
                 f"({top.cost.dynamic_instructions:,} dynamic instructions).")
        doc.code(disasm.listing(words, count=24) + ("\n  ..." if len(words) > 24 else ""))

    doc.section("7. Evidence")
    doc.section("Word identity (primary evidence)", level=3)
    doc.para("""
`test_identity.py` compares every launch the readable program builds with the deployed program's recorded launches
(C++ host-simulator trace of update 7 of the `pixelrnn-packed` bundle, cereals-benchmarks
`experiments/cycle_model_accuracy/model`). The deployed program is the one whose every timed output was checked
bit-exact on the board.""")
    doc.raw(check.markdown())
    doc.section("Functional check (Python simulator against the references)", level=3)
    doc.para("""
`simulate.py` runs the readable program in `cereals.FabricSimulator` (the 178 launches in order, the memory
persisting between launches and between sequences, the host packing and unpacking in NumPy) and compares the
decoded output with the bundles' expected outputs, which `reference.py` generates (`make -C
software/pixelrnn/reference check` re-derives them byte for byte). `test_identity.py` also compares the outputs of
the diagnostic sequences and of seeded random sequences with `reference.py` directly, and the frame-15 gate and
hidden state with `expected.i8`.""")
    doc.table(["Bundle", "Sequences", "Values compared", "Mismatches", "Seconds"], functional_runs(p, args.quick),
              align="lrrrr")
    doc.section("Modelled cycles and measured time", level=3)
    doc.table(["Quantity", "Value", "Kind of evidence"], [
        ["Array cycles per output (sum of the 178 launches, CMD_EXECUTE to READY)", f"{total:,}",
         "v1 cycle model (RTL-exact per launch)"],
        [f"The same at {CLOCK_MHZ:.0f} MHz", f"{model_us:.1f} µs", "model"],
        ["With one command-list seam per launch", f"{total + len(rows):,}", "model (as cereals-benchmarks)"],
        ["Board time per output, median", f"{board_ms} ms", "measured, KV260, 25 Oct 2026 session"],
        ["Board phases (median): CPU pack / store load / tail / unpack / total",
         f"{phases['pack']:.1f} / {phases['load']:.1f} / {phases['tail']:.1f} / {phases['unpack']:.1f} / "
         f"{phases['total']:.1f} µs", "measured, same day (session A)"],
    ], align="lrl")
    doc.para("""
Sources: the board time is cereals-benchmarks
`experiments/workloads_section/workload_timing_published/figure_values.csv` (row PixelRNN, LL); the phases are
`research/paper/cereals_v1_2026_10/results/final_board_20261025/verify/cereals_pixelrnn_iob.json`
(`Path::update`'s clock reads). The two numbers are of different kinds and are not merged: the model counts only the
array's launches; the board interval runs from the float frames in DRAM to the int8 output in DRAM. In it, the CPU
packs round 0's 7 frames while the array waits at its first FETCH.CHIP; round 1's pack and DMA overlap round 0 on the
array; the "tail" (the rest of the list, the output DMA and the last store DMA) is measured from the end of the pack
loop, so it does not contain the array's whole time. The command-list seams, FETCH.CHIP and UNLOAD.DRAM are not in
the cycle model.""")

    doc.section("8. Findings for the reviewer")
    reset_cost = cost.kernel_cost(p.kernels["reset"].rtl_words(V1)).command_cycles
    dead_reset = [m for m in dead if m.kernel == "reset"]
    dead_stage = [m for m in dead if m.kernel.startswith("stage")]
    dead_update = [m for m in dead if m.kernel == "update"]
    dead_cycles = sum(m.cycles for m in dead) + 2 * len(dead_stage)     # + the MOVP / ANDP of each deposit
    trailing = sum(1 for _, name, words in launches if disasm.name(words[-1]) == "SETP")
    doc.bullets([
        f"**The tap scheduler buys no cycles.** `plans.schedule` reorders each tap kernel so that no macro reads "
        f"what the previous one wrote (0 such pairs remain). Emitting the same macros in plain order gives "
        f"{unscheduled:,} cycles for the 32 tap launches against {scheduled:,} scheduled: "
        f"the v1 cycle model charges no "
        f"read-after-write penalty for these macros. Back-to-back pairs per launch elsewhere: "
        + ", ".join(f"{k} {b2b[k] // n_launch[k]}" for k in ("prepare", "conv16", "conv17", "conv18", "conv19",
                                                            "stage[15]", "move[t6]") if k in b2b)
        + " (`prepare` is software-pipelined; `stage` and `move` are chains of NEWS hops). The board results are "
        "bit-exact with them; `docs/ISA.md` section 7 covers MOV followed by a reader only by tested cases.",
        f"**Dead writes (plane-level dataflow of one output, `analysis.py`).** "
        f"{len(dead_reset)} of the {len(p.kernels['reset'].program) - 1} instructions of `reset` "
        f"({reset_cost} cycles) write planes that the timed list never reads: x's low planes (never read by any "
        f"kernel; only the sign planes are), x's sign planes (overwritten by `move` before they are read) and h's "
        f"low planes (read only by the untimed verification readback). In round 0, {len(dead_stage)} deposits in the "
        f"`stage` kernels (MOV of 4 planes, with 2 predicate words each) fill the staging images of tiles 0 and 2, "
        f"which hold no frame in that round; the same kernels are used in both rounds. The frame-15 `update` "
        f"({len(dead_update)} XOR) writes an h that no later kernel of the output reads (it is checked only by the "
        f"verification readback). Their issue cycles total {dead_cycles} ({pct(dead_cycles, total)} of the {total:,}).",
        f"**Redundant predicate resets.** {trailing} of the {len(launches)} launches end with SETP, but every "
        f"kernel starts with SETP (1 cycle each).",
        f"**Round 0 is not cheaper than round 1.** With {len(p.rounds[0])} frames in {layout.TILES} tiles, "
        f"{2 * layout.TILES - layout.FRAMES} of the {2 * layout.TILES} tile-rounds of the CNN do no useful work; on a "
        f"SIMD array this costs nothing extra ({phase_cycles[phase_names[0]]:,} cycles per round either way), and the "
        f"round order ({len(p.rounds[0])} then {len(p.rounds[1])}) is chosen so that the array waits for the host to "
        f"pack the smaller round.",
        f"**Paper, §PixelRNN (`preprint/main.tex`).** \"the recurrent state stays in the PE memories from one frame "
        f"to the next, so a step needs no launch and no transfer\": in the measured program the state does stay in "
        f"the array and a step needs no host transfer, but each frame step is {per_frame_launches[0]} kernel "
        f"launches (move, copies, conv16, conv17, gate, update), issued by the stored command list rather than by "
        f"the host. \"16 frames in 0.311 ms; 19 µs per frame is a throughput\": {board_ms} ms / 16 = "
        f"{1000 * board_ms / 16:.1f} µs, consistent; the array part alone is {model_us / 16:.1f} µs per frame "
        f"(model).",
        "**The XOP word.** The deployed generator encodes XOP with the predicate family's raw width field 1 "
        "(`enc_raw(1, P_OP, ...)`); `cereals` encodes it with 0. The RTL decodes XOP from the family and ALU fields "
        "only, so the two are the same instruction; the readable program re-encodes the prefix (`isa._DeployedXop`) "
        "to keep the words identical.",
        "**Not proven here.** The deployed programs were not replayed on the RTL simulator (the board runs are the "
        "hardware evidence; `software/pixelrnn/cereals/README.md` section 10). The functional check uses the "
        "Python simulator and replays the FETCH.CHIP and UNLOAD.DRAM data movement in NumPy, not the fetch engine.",
    ])

    doc.section("9. Provenance")
    report.provenance(doc, trace_name=WORKLOAD, commands=[
        "PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/pixelrnn/readable",
        "PYTHONPATH=simulation:software/common .venv/bin/python software/pixelrnn/readable/make_report.py",
    ])
    doc.table(["Input", "Value"], [
        ["Weights", f"`build/pixelrnn-packed/weights.i8`, SHA-256 `{paths.sha256(BUNDLE / 'weights.i8')}`"],
        ["Board time", f"`{BOARD_TIMES.relative_to(paths.REPO)}`"],
        ["Board phases", f"`{BOARD_PHASES.relative_to(paths.REPO)}`"],
    ], align="ll")
    path = doc.write(out / "REPORT.md")
    print(f"wrote {path}: {total:,} cycles, identity {'ok' if check.ok else 'FAILED'}")


if __name__ == "__main__":
    main()
