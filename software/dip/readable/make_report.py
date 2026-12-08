"""Write ``build/readable/dip/REPORT.md`` and its figures: how the measured DIP program is organised.

    PYTHONPATH=simulation:software/common .venv/bin/python software/dip/readable/make_report.py [--drone]

Every number is computed here, from the readable program (which ``test_identity.py`` proves equal to the deployed
one), the cycle model of ``readable.cost`` and runs of the Python functional simulator. The one exception is the
board-measured time, read from (or, if that file is absent, quoted with) its source.

``--drone`` also runs the 834-frame drone clip through the functional simulator (about 3 minutes) and stores the
result in ``build/readable/dip/functional_drone240.json``; without it, a stored result is reused if present.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from readable import cost, disasm, figures, identity, paths, report, trace

import analysis
import functional
import kernels as K
import layout
import program
import regions

TRACE_FRAME = 4
CLOCK_HZ = cost.V1.clock_hz
BENCH = paths.REPO / "preprint" / "cereals-benchmarks"
BOARD_CSV = BENCH / "experiments/workloads_section/workload_timing_published/figure_values.csv"
#: Quoted board time (ms per frame, timed from DRAM, 8 Nov 2026 session), used only if BOARD_CSV is absent.
BOARD_MS_QUOTED = 0.2472
PAPER = paths.REPO / "preprint" / "main.tex"
DRONE = paths.REPO / "build" / "data" / "drone_240" / "frames.u8"

STAGE_PURPOSE = {
    "layout": "the search code for the cells without a feature, then every feature's descriptor spread over its "
              "11 x 11 patch (20 one-pixel dilation steps), and the birth exclusion (12 more steps on X1)",
    "input": "16 LDG kernels, one per region: the polyphase sub-image the fetch engine placed in a frame slot",
    "response": "the blur, then the descriptor response MAP (8 rays, signs from the laid-out descriptor)",
    "isolation": "the maximum of MAP over the 16-point ring, ISO = MAP - that maximum, the birth gate ISO >= 31",
    "tracking": "the objective, the four move flags, two rounds of W, E, N, S hill climbing, the survival test",
    "detection": "the border sentinel, the 5 x 5 maximum, the births",
    "end and readback": "F = tracked OR born, and the two STG kernels that pack F of 8 regions per byte for the host",
}


# ── helpers ───────────────────────────────────────────────────────────────────────────────────────────────────────
def family(name: str) -> str:
    """Kernel names without the region / direction suffix (``k_ldg_3`` -> ``k_ldg``, ``k_layout_W`` -> ``k_layout``)."""
    return re.sub(r"_([0-9]+|[WENS])$", "", name)


def us(cycles: float) -> float:
    return cycles / CLOCK_HZ * 1e6


def board_times() -> tuple[float, float | None, str]:
    """(Cereals ms per frame from DRAM, A53 ms or None, source text)."""
    source = ("cereals-benchmarks `experiments/workloads_section/workload_timing_published/figure_values.csv`, "
              "8 Nov 2026 session")
    if not BOARD_CSV.exists():
        return BOARD_MS_QUOTED, None, source + " (file not present here: value quoted)"
    rows = {r["bar"]: float(r["ms"]) for r in csv.DictReader(BOARD_CSV.open()) if r["group"] == "DIP"}
    assert abs(rows["LL"] - BOARD_MS_QUOTED) < 5e-5, rows["LL"]
    return rows["LL"], rows.get("A53"), source


def paper_line(pattern: str) -> tuple[int, str] | None:
    """The first uncommented line of the paper that matches ``pattern`` (line number, matching sentence)."""
    if not PAPER.exists():
        return None
    for number, line in enumerate(PAPER.read_text().splitlines(), start=1):
        if line.lstrip().startswith("%"):
            continue
        m = re.search(pattern, line)
        if m:
            start = max(line.rfind(". ", 0, m.start()) + 2, 0)
            stop = line.find(". ", m.end())
            return number, line[start:stop + 1 if stop > 0 else None].strip()
    return None


ROLE_CATEGORY = {
    "copy between sub-images": "shift: copy between sub-images (MOV inside the PE)",
    "NEWS hop": "shift: NEWS hop to the neighbouring PE",
    regions.FILLER_SHIFT: "SETP fillers",
    regions.FILLER_CARRY: "SETP fillers",
    "MOVP": "per-region predicate (MOVP, INVP, restoring SETP)",
    "INVP": "per-region predicate (MOVP, INVP, restoring SETP)",
    regions.SETP_RESTORE: "per-region predicate (MOVP, INVP, restoring SETP)",
    "LDG": "input / output (LDG, STG)",
    "STG": "input / output (LDG, STG)",
    "REPEAT (header and stride words)": "loops, launches, first SETP",
    "launch+fence": "loops, launches, first SETP",
    regions.SETP_START: "loops, launches, first SETP",
}
CATEGORY_ORDER = (
    "arithmetic and logic on values",
    "shift: copy between sub-images (MOV inside the PE)",
    "shift: NEWS hop to the neighbouring PE",
    "copies of values (MOV, SEXT, MOVI)",
    "per-region predicate (MOVP, INVP, restoring SETP)",
    "SETP fillers",
    "input / output (LDG, STG)",
    "loops, launches, first SETP",
)


def category(role: str) -> str:
    if role in ROLE_CATEGORY:
        return ROLE_CATEGORY[role]
    if role in ("MOV", "SEXT", "MOVI"):
        return "copies of values (MOV, SEXT, MOVI)"
    return "arithmetic and logic on values"


# ── DIP-specific figures ──────────────────────────────────────────────────────────────────────────────────────────
def region_figure(path: Path) -> Path:
    """Left: which region holds which pixel (2 x 2 PEs). Right: the words of a shift by one pixel to the left."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.3), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor(figures.SURFACE)
    for a in (ax, bx):
        a.set_facecolor(figures.SURFACE)
        a.set_aspect("equal")
        a.axis("off")
    side = 2 * layout.R
    for y in range(side):
        for x in range(side):
            r = layout.region_of_pixel(y % layout.R, x % layout.R)
            ax.add_patch(Rectangle((x, side - 1 - y), 1, 1, facecolor=figures.SURFACE, edgecolor=figures.GRID, lw=0.6))
            ax.text(x + 0.5, side - 0.5 - y, str(r), ha="center", va="center", fontsize=7, color=figures.TEXT)
    for k in range(0, side + 1, layout.R):
        ax.plot([k, k], [0, side], color=figures.TEXT_2, lw=1.6)
        ax.plot([0, side], [k, k], color=figures.TEXT_2, lw=1.6)
    for py in range(2):
        for px in range(2):
            ax.text(px * layout.R + 2, side - py * layout.R + 0.25 - (0 if py == 0 else 0), "",
                    ha="center", fontsize=6)
    ax.set_xlim(-0.2, side + 0.2)
    ax.set_ylim(-0.6, side + 0.2)
    ax.text(side / 2, -0.45, "8 x 8 pixels = 2 x 2 PEs; number = region (bit-plane block) of the pixel",
            ha="center", va="center", fontsize=6.5, color=figures.TEXT_2)
    ax.set_title("pixel (y, x) lives in PE (y//4, x//4), region 4(y%4) + x%4", fontsize=8, color=figures.TEXT,
                 loc="left")

    # right: dst(p) = src(p + (0, +1)) for one block row of two neighbouring PEs
    mov_c, news_c = figures.CATEGORICAL[1], figures.CATEGORICAL[2]
    for row, label in ((1.6, "src"), (0.0, "dst")):
        for x in range(side):
            bx.add_patch(Rectangle((x, row), 1, 0.8, facecolor=figures.SURFACE, edgecolor=figures.GRID, lw=0.6))
            bx.text(x + 0.5, row + 0.4, f"r{x % layout.R}", ha="center", va="center", fontsize=6.5,
                    color=figures.TEXT)
        bx.text(-0.2, row + 0.4, label, ha="right", va="center", fontsize=7, color=figures.TEXT_2)
        for k in (0, layout.R, side):
            bx.plot([k, k], [row, row + 0.8], color=figures.TEXT_2, lw=1.6)
    for x in range(side - 1):
        colour = news_c if (x + 1) % layout.R == 0 else mov_c
        bx.add_patch(FancyArrowPatch((x + 1.5, 1.6), (x + 0.5, 0.8), arrowstyle="-|>", mutation_scale=7,
                                     color=colour, lw=1.0))
    bx.text(layout.R / 2, 2.75, "PE (0, 0)", ha="center", fontsize=7, color=figures.TEXT_2)
    bx.text(layout.R * 1.5, 2.75, "PE (0, 1)", ha="center", fontsize=7, color=figures.TEXT_2)
    bx.set_xlim(-1.0, side + 0.3)
    bx.set_ylim(-1.2, 3.1)
    bx.legend(handles=[Patch(facecolor=mov_c, label="MOV inside the PE (copy between sub-images)"),
                       Patch(facecolor=news_c, label="NEWS hop from the east neighbour")],
              loc="lower center", bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=6.5, labelcolor=figures.TEXT_2)
    bx.set_title("dst = shift(src, 0, +1): 3 MOV + 1 NEWS per block row", fontsize=8, color=figures.TEXT, loc="left")
    fig.tight_layout()
    return figures._save(fig, path)


def output_breakdown(by_group: dict[str, int], path: Path, *, title: str) -> Path:
    """``readable.figures.output_breakdown`` with the legend moved below the axis label.

    The shared figure places its legend at 0.18 axes-heights below a 1.5-inch-high axis, where it overlaps the
    x-axis label; this local copy only changes the figure height and the legend position (a suggested shared fix).
    """
    total = sum(by_group.values())
    groups = [g for g in cost.GROUPS if by_group.get(g, 0)]
    fig, ax = figures._figure(7.0, 1.9)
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
    handles = [Patch(facecolor=figures.GROUP_COLOUR[g], edgecolor="none", label=g) for g in groups]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, frameon=False, fontsize=7.5,
              labelcolor=figures.TEXT_2)
    return figures._save(fig, path)


def plane_rows() -> list[dict]:
    """The plane-map fields, each row named with its one-plane fields (too narrow to carry a label in the figure)."""
    small: dict[str, list[str]] = {}
    for f in layout.FIELDS:
        if f.bits < 3:
            small.setdefault(f.row, []).append(f.name)
    names = {row: f"{row} ({', '.join(n)})" for row, n in small.items()}
    return [{"name": f.name, "start": f.offset, "bits": f.bits, "kind": f.kind, "row": names.get(f.row, f.row)}
            for f in layout.FIELDS]


def category_figure(by_category: dict[str, int], path: Path) -> Path:
    labels = [c for c in CATEGORY_ORDER if by_category.get(c)]
    return figures.bars(labels, [by_category[c] for c in labels], path,
                        title="DIP: modelled cycles of one frame by what the words do", xlabel="array cycles per frame")


# ── the report ────────────────────────────────────────────────────────────────────────────────────────────────────
def drone_result(run_it: bool, out: Path) -> dict | None:
    store = out / "functional_drone240.json"
    if run_it:
        clip = np.fromfile(DRONE, np.uint8).reshape(-1, layout.N, layout.N)
        t0 = time.time()
        checks, h_sim, h_ref = functional.run(clip)
        result = {"frames": len(checks), "feature_mismatches": sum(c.feature_mismatches for c in checks),
                  "descriptor_mismatches": sum(c.descriptor_mismatches for c in checks),
                  "features_per_frame": float(np.mean([c.features for c in checks])),
                  "sha256_simulator": h_sim, "sha256_reference": h_ref, "seconds": round(time.time() - t0, 1),
                  "commit": paths.git_head(), "clip_sha256": paths.sha256(DRONE)}
        store.write_text(json.dumps(result, indent=1))
    return json.loads(store.read_text()) if store.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drone", action="store_true", help="run the 834-frame drone clip in the simulator (~3 min)")
    args = ap.parse_args()
    out = paths.out_dir("dip")
    layout.check()

    # the program and its proof
    deployed = trace.load(paths.trace_path("dip"))
    search = program.search_code_of_frame(TRACE_FRAME)
    commands = program.frame_list(search)
    launch_cmds = [c for c in commands if c.op == "LAUNCH"]
    readable = [(c.stage, c.kernel.name, c.kernel.rtl_words()) for c in launch_cmds]
    check = identity.check_launches(readable, deployed)
    check.raise_if_failed()

    # cycles
    rows = cost.cost_launches(readable)
    stages = cost.table_by_stage(rows)
    total = sum(r.cost.command_cycles for r in rows)
    by_group = Counter()
    for r in rows:
        by_group.update(r.cost.by_group())
    by_group = {g: by_group.get(g, 0) for g in cost.GROUPS}
    totals = cost.totals_by_mnemonic(rows)
    kernels_by_name = {c.kernel.name: c.kernel for c in launch_cmds}
    attributions = {name: analysis.attribute(kern) for name, kern in kernels_by_name.items()}
    role = Counter()
    for c in launch_cmds:
        role.update(attributions[c.kernel.name].by_role)
    by_cat = Counter()
    for r_name, cyc in role.items():
        by_cat[category(r_name)] += cyc
    assert sum(role.values()) == total

    # figures
    title = "DIP S10, 240 x 240 on the 60 x 60 array, one frame"
    output_breakdown(by_group, out / "output_breakdown.png", title=title)
    figures.stage_breakdown(stages, out / "stage_breakdown.png", title="DIP: array cycles per stage, by group")
    figures.launch_timeline(rows, out / "launch_timeline.png", title="DIP: the 65 launches of one frame")
    figures.top_instructions(totals, out / "top_instructions.png", title="DIP: instructions with the most cycles")
    figures.plane_map(plane_rows(), out / "plane_map.png", title="DIP: the 63 planes of one region (pixel)",
                      planes=layout.RS)
    fam_cycles: dict[str, int] = {}
    fam_launches: Counter[str] = Counter()
    for r in rows:
        fam_cycles[family(r.kernel)] = fam_cycles.get(family(r.kernel), 0) + r.cost.command_cycles
        fam_launches[family(r.kernel)] += 1
    labels = [f"{f} (x{fam_launches[f]})" if fam_launches[f] > 1 else f for f in fam_cycles]
    figures.bars(labels, list(fam_cycles.values()), out / "kernel_cycles.png",
                 title="DIP: modelled cycles per kernel in one frame (launch order)", xlabel="array cycles per frame")
    region_figure(out / "regions.png")
    category_figure(dict(by_cat), out / "cycle_roles.png")

    # functional checks
    t0 = time.time()
    trace_clip = functional.synthetic_clip(TRACE_FRAME)
    fc_trace, h_sim, h_ref = functional.run(trace_clip)
    clip30 = functional.synthetic_clip(30)
    fc_30, h30_sim, h30_ref = functional.run(clip30)
    t_functional = time.time() - t0
    drone = drone_result(args.drone, out)
    log_hash = re.search(r"sha256_fabric=([0-9a-f]{64})",
                         gzip.open(paths.TRACES / "dip" / "run.log.gz", "rt").read()).group(1)

    # what-if: no fillers
    no_carry = sum(analysis.attribute(analysis.without_fillers(c.kernel, [regions.FILLER_CARRY])).command_cycles
                   for c in launch_cmds)
    no_fill = sum(analysis.attribute(analysis.without_fillers(c.kernel)).command_cycles for c in launch_cmds)
    wf_trace = functional.run(trace_clip, analysis.without_fillers)
    wf_30 = functional.run(clip30, analysis.without_fillers)
    dead = analysis.dead_writes([c.kernel for c in launch_cmds])
    assert all(d.planes < d.written for d in dead), "an instruction whose whole result is unread"

    board_ms, a53_ms, board_src = board_times()
    write_report(out, locals())


def write_report(out: Path, v: dict) -> None:
    rows, stages, total, launch_cmds = v["rows"], v["stages"], v["total"], v["launch_cmds"]
    attributions, role, by_cat = v["attributions"], v["role"], v["by_cat"]
    doc = report.Report("DIP (S10): descriptor-in-pixel feature tracking on Cereals v1")
    fields_persistent = [f for f in layout.FIELDS if f.kind in ("persistent", "output")]
    pers_planes = sum(f.bits for f in fields_persistent)
    ops = Counter(c.op for c in v["commands"])
    used = {m for m, c, _ in v["totals"] if c and m not in ("REPEAT.STRIDE", "launch+fence")}
    doc.para(f"""
The readable program in `software/dip/readable/` is the program the KV260 measured, rewritten in Python with the
public `cereals.KernelBuilder`. Its {len(rows)} launches per frame are word for word those of the deployed trace
(section 7), and in the Python functional simulator it computes what the independent NumPy reference computes, bit
for bit. All cycle counts are those of the RTL-calibrated cycle model (`readable.cost`), at {CLOCK_HZ / 1e6:.0f} MHz;
they are modelled, not measured. The one measured number, the board time, is kept apart in section 7.
""")

    # 1
    doc.section("1. What the workload computes")
    doc.para(f"""
Descriptor-In-Pixel (Bose, Chen and Dudek, CVPR 2025) tracks point features inside the pixel array; setting S10
follows the authors' released SCAMP-7 code (`software/dip/README.md`). The input is one {layout.N} x {layout.N}
8-bit grey frame; the output of a frame is the feature plane F ({layout.N} x {layout.N}, 0 or 1). Every feature also
carries an 8-bit binary descriptor, which is tracker state: it stays in the array from frame to frame and is not
delivered. Per frame:
""")
    doc.bullets([
        "**layout**: cells without a feature take the frame's search code s (the official +1 counter); every feature's "
        f"descriptor is then spread over its {2 * K.LAYOUT_R + 1} x {2 * K.LAYOUT_R + 1} patch (the descriptor each "
        "cell's response is read with);",
        f"**response**: the image is blurred ([1,4,6,4,1]/16 per axis, {K.BLUR_PASSES} floored two-tap passes); "
        "MAP = sum over 8 rays of +-(I(p) - I(p + ray)), the sign from the laid-out descriptor's bit;",
        "**isolation**: ISO = MAP - the maximum of MAP over the official 16-point radius-3 ring;",
        f"**tracking**: each feature climbs {K.LMT_ROUNDS} rounds of W, E, N, S one-pixel moves on 4 ISO - 4096 "
        f"outside the {functional.BORDER}-pixel border, and survives where ISO >= {K.KTHR} inside it;",
        f"**detection**: a feature is born at an isolated (ISO >= {K.THR_ISO}) {2 * K.PATCH_R + 1} x "
        f"{2 * K.PATCH_R + 1} maximum of MAP inside the border, at least "
        f"{K.LAYOUT_R + K.EXCL_R + 1} pixels (Chebyshev) from every feature of the frame start;",
        "**end**: F = tracked OR born; a newborn keeps the search code as its descriptor.",
    ])
    doc.para("Integer arithmetic throughout, so every platform's output is compared bit for bit with "
             "`software/dip/reference/reference.py`.")

    # 2
    doc.section("2. How it is mapped onto the array")
    doc.para(f"""
**Virtual patching, {layout.V} pixels per PE.** The array has {layout.ARRAY_SIDE} x {layout.ARRAY_SIDE} PEs, so each
PE holds a {layout.R} x {layout.R} block of pixels. The pixel at offset (ry, rx) of the block is the PE's *region*
r = {layout.R} ry + rx, and it owns the {layout.RS} bit planes {layout.RS} r .. {layout.RS} r + {layout.RS - 1}
({layout.V} x {layout.RS} = {layout.V * layout.RS:,} of the {layout.PLANES:,} planes). Region r over the whole array
is the sub-image `frame[ry::4, rx::4]`. An operation on a whole image is one REPEAT of {layout.V} iterations with an
address stride of {layout.RS} planes. A one-pixel shift of an image is, per block row, {layout.R - 1} copies between
regions of the same PE (MOV) and one NEWS hop from the neighbouring PE (figure below).
""")
    doc.figure("regions.png", "Virtual patching: the region of every pixel, and the words of a one-pixel shift")
    doc.para(f"""
**What stays in the array between frames**: {', '.join(f'{f.name} ({f.bits} plane{"s" if f.bits > 1 else ""})'
                                                       for f in fields_persistent)}, {pers_planes} planes per pixel.
The image is loaded every frame (16 LDG kernels); everything else is transient.

**What the host does per frame**: it uploads the frame's search-code kernel `k_sdesc` ({len(K.k_sdesc(0).rtl_words())}
words) and starts one command list of {len(v['commands'])} commands ({ops['FETCH.CHIP']} FETCH.CHIP,
{ops['LAUNCH']} LAUNCH, {ops['UNLOAD.DRAM']} sparse UNLOAD.DRAM, END), then decodes the sparse feature records into
the {layout.N} x {layout.N} plane. Meanwhile the next frame is DMA'd into the on-chip store.

**Instructions it relies on**: bit-serial Type-1 arithmetic and logic, NEWS, per-pixel predication (MOVP, INVP,
SETP), REPEAT, LDG and STG. It uses no Type-2 (MAC lane) instruction, no reduction or broadcast, and none of
Cereals v1's additions (XOP, DIVSTEP, IMPORT.REPL.SEL): the {len(used)} mnemonics it executes are
{', '.join(f'`{m}`' for m in sorted(used))}.
""")

    # 3
    doc.section("3. Memory map")
    doc.figure("plane_map.png", "The 63 planes of one region; rows that share planes are live in different stages")
    doc.table(["Field", "Planes", "Bits", "Signed", "Kind", "Live", "Meaning"],
              [[f"`{f.name}`", f"{f.offset}..{f.offset + f.bits - 1}" if f.bits > 1 else str(f.offset), f.bits,
                f.signed, f.kind, f.live, f.meaning] for f in layout.FIELDS], align="llrllll")
    doc.para("Exact widths follow from the 8-bit image (|I(p) - I(q)| <= 255): |MAP| <= 8 x 255 = 2,040 (12 bits + a "
             "sign plane), |ISO| <= 4,080 (13 bits), the tracking objective 16 planes (`kernels.k_trk`). The "
             "derivation of the 63-plane layout (peak 63 live planes, in `k_isomax`) is "
             "`research/paper/cereals_v1_2026_10/studies/2026-10-24_dip_plane_lifetimes.md`.")

    # 4
    doc.section("4. The program, stage by stage")
    stage_kernels: dict[str, list[str]] = {}
    for c in launch_cmds:
        stage_kernels.setdefault(c.stage, [])
        fam = family(c.kernel.name)
        if fam not in stage_kernels[c.stage]:
            stage_kernels[c.stage].append(fam)
    doc.table(["Stage", "Launches", "Kernels", "Purpose"],
              [[s["stage"], s["launches"], ", ".join(f"`{k}`" for k in stage_kernels[s["stage"]]),
                STAGE_PURPOSE[s["stage"]]] for s in stages], align="lrll")
    doc.para("""
The command list interleaves the layout with the input: the layout never touches the image planes, so about two
layout kernels run before each of the 16 LDGs, while the fetch engine copies the next region's sub-image from the
store into a free frame slot (three slots; `program.frame_list`). The compute stages then run back to back; tracking
runs before the 5 x 5 maximum so that ISO is dead before the maximum needs scratch planes.
""")
    doc.figure("launch_timeline.png", "Every launch of one frame on the cycle axis, one lane per stage")

    # 5
    doc.section("5. Where the cycles go")
    doc.para(f"One frame is **{total:,} modelled array cycles** ({us(total):.1f} µs at {CLOCK_HZ / 1e6:.0f} MHz), "
             f"in {len(rows)} launches.")
    doc.figure("output_breakdown.png", "Share of one frame's array cycles per instruction group")
    report.stage_table(doc, stages)
    doc.figure("stage_breakdown.png", "Array cycles per stage, split by instruction group")
    report.group_table(doc, v["by_group"])
    doc.figure("top_instructions.png", "The instructions with the most cycles")
    report.mnemonic_table(doc, v["totals"])
    doc.para("Per kernel (all launches of a kernel family added up):")
    fam_rows = []
    seen: dict[str, list] = {}
    for r in rows:
        fam = family(r.kernel)
        if fam not in seen:
            seen[fam] = [fam, r.stage, 0, 0, r.cost.words]
            fam_rows.append(seen[fam])
        seen[fam][2] += 1
        seen[fam][3] += r.cost.command_cycles
    doc.table(["Kernel", "Stage", "Launches", "Cycles", "Words (one launch)"],
              [[f"`{a}`", b, c, d, e] for a, b, c, d, e in fam_rows], align="llrrr")
    doc.figure("kernel_cycles.png", "Modelled cycles per kernel family in one frame")
    doc.para("""
**By what the words do.** The groups above follow the paper's breakdown figure, where a shift's MOV words count as
copies. The table below separates them by the role each word was built with (`regions.py` labels): a MOV that moves
a pixel's value between two regions of the same PE is the cost of holding 16 pixels per PE ("copy between
sub-images"); a MOV that copies a value inside one pixel (for example `MXI = MAP`) is not.
""")
    doc.figure("cycle_roles.png", "Modelled cycles of one frame by role")
    doc.table(["Role", "Cycles", "Share"],
              [[c, by_cat[c], f"{100 * by_cat[c] / total:.1f}%"] for c in CATEGORY_ORDER if by_cat.get(c)],
              align="lrr")

    # 6
    doc.section("6. Each stage in detail")
    for s in stages:
        stage = s["stage"]
        doc.section(f"6.{stages.index(s) + 1} {stage}", level=3)
        doc.para(f"{STAGE_PURPOSE[stage][0].upper()}{STAGE_PURPOSE[stage][1:]}. {s['launches']} launches, "
                 f"{s['cycles']:,} cycles ({100 * s['cycles'] / total:.1f}% of the frame).")
        names = []
        for c in launch_cmds:
            if c.stage == stage and c.kernel.name not in names:
                names.append(c.kernel.name)
        groups: dict[str, list[str]] = {}          # k_ldg_0 .. k_ldg_15 on one row: the same words but one address
        for n in names:
            groups.setdefault(re.sub(r"_[0-9]+$", "_r", n), []).append(n)
        kern_rows = []
        for g, members in groups.items():
            count = sum(1 for c in launch_cmds if c.kernel.name in members)
            per = sorted({attributions[n].command_cycles for n in members})
            cycles = sum(attributions[c.kernel.name].command_cycles for c in launch_cmds if c.kernel.name in members)
            kern_rows.append([f"`{g}`" + (f" ({len(members)} kernels)" if len(members) > 1 else ""), count,
                              " / ".join(f"{p:,}" for p in per), cycles,
                              len(v["kernels_by_name"][members[0]].program.instructions),
                              attributions[members[0]].prefetch_wait])
        doc.table(["Kernel", "Launches", "Cycles per launch", "Cycles", "Words", "Prefetch-wait cycles"], kern_rows,
                  align="lrrrrr")
        top = max(names, key=lambda n: attributions[n].command_cycles)
        kern = v["kernels_by_name"][top]
        a = attributions[top]
        if len(a.by_section) > 1:
            doc.para(f"Sections of `{top}` (one launch, {a.command_cycles:,} cycles):")
            doc.table(["Section", "Cycles", "Share"],
                      [[f"{sec}", cyc, f"{100 * cyc / a.command_cycles:.1f}%"] for sec, cyc in a.by_section.items()],
                      align="lrr")
        words = kern.rtl_words()
        count = min(len(words), 30)
        doc.para(f"The first {count} of the {len(words)} words of `{top}` (`readable.disasm`; indented words are "
                 "loop bodies):")
        doc.code(disasm.listing(words, count=count))

    # 7
    doc.section("7. Evidence")
    doc.para(f"**Word identity with the deployed program.** The trace `dip.itrace.gz` holds frame {TRACE_FRAME} of a "
             f"{TRACE_FRAME}-frame run of the synthetic clip (`reference.py synth --n 240 --frames 4`), recorded by "
             "the C++ host simulator on 29 October 2026 (cereals-benchmarks "
             "`experiments/cycle_model_accuracy/model`). `test_identity.py` compares every launch:")
    doc.raw(v["check"].markdown())
    doc.para(f"""
The one data-dependent kernel is `k_sdesc` (the search code as immediates, rebuilt every frame). Its code in the
trace, decoded from the trace's words (OR = bit 1, AND = bit 0), is 0x{v['search']:02X}, which is the official
counter's code of frame {TRACE_FRAME} (`program.search_code_of_frame`); the test checks both. The kernels outside the
traced frame (`k_init`, the 16 border-mask loads of the tracker start, the 16 checking-only descriptor readbacks)
are not in the trace: the test checks only that the 74 cached kernels total the 1,774 instruction words of the host
log, and the functional runs below execute them.
""")
    fc_trace, fc_30, drone = v["fc_trace"], v["fc_30"], v["drone"]
    func_rows = [
        ["synthetic clip of the trace", len(fc_trace), f"{np.mean([c.features for c in fc_trace]):.1f}",
         sum(c.feature_mismatches for c in fc_trace), sum(c.descriptor_mismatches for c in fc_trace),
         f"`{v['h_sim'][:16]}…`", "= reference = host-simulator log of the trace run"
         if v["h_sim"] == v["h_ref"] == v["log_hash"] else "**differs**"],
        ["synthetic, seed 2026", len(fc_30), f"{np.mean([c.features for c in fc_30]):.1f}",
         sum(c.feature_mismatches for c in fc_30), sum(c.descriptor_mismatches for c in fc_30),
         f"`{v['h30_sim'][:16]}…`", "= reference" if v["h30_sim"] == v["h30_ref"] else "**differs**"],
    ]
    if drone:
        func_rows.append(["drone_240 (the measured input)", drone["frames"], f"{drone['features_per_frame']:.1f}",
                          drone["feature_mismatches"], drone["descriptor_mismatches"],
                          f"`{drone['sha256_simulator'][:16]}…`",
                          "= reference = board, host simulator, A53 (`software/dip/README.md`)"
                          if drone["sha256_simulator"] == drone["sha256_reference"] ==
                          "82073c005e91822e047e08f554e20f4a5bef1889ddc5f382e8864ac5dfa7f1f7" else "**differs**"])
    doc.para("**Functional check.** The readable kernels run launch by launch in `cereals.FabricSimulator` (the "
             "NumPy model of the 60 x 60 array) with the host's side of the command lists played by "
             "`functional.py`; F and the descriptors of every frame are compared with "
             "`software/dip/reference/reference.py` (setting S10), and the canonical SHA-256 (per frame the feature "
             "bytes, then the descriptors at the features) with the reference's:")
    doc.table(["Clip", "Frames", "Features per frame", "Feature mismatches", "Descriptor mismatches",
               "Canonical SHA-256", "Equal to"], func_rows, align="lrrrrll")
    if drone:
        doc.para(f"The drone run took {drone['seconds']:.0f} s (`make_report.py --drone`, commit "
                 f"`{drone['commit']}`, clip SHA-256 `{drone['clip_sha256'][:16]}…`).")
    else:
        doc.para("The 834-frame drone clip was not run here (`make_report.py --drone`, about 3 minutes).")
    board_ms, a53_ms = v["board_ms"], v["a53_ms"]
    doc.para(f"""
**Modelled cycles and measured time, kept apart.** The model gives {total:,} array cycles per frame,
{us(total):.1f} µs at {CLOCK_HZ / 1e6:.0f} MHz: the sum of the {len(rows)} launches' command cycles (CMD_EXECUTE to
READY), with no host work and no transfers. The board measured **{board_ms:.4f} ms per frame**, timed from DRAM
({v['board_src']}): that interval also holds the host's steps (`program.HOST_STEPS`: the search-code upload, the
store DMA of the next frame and the wait for it, the output receive and the sparse decode) and any time the
command list spends outside the launches. The two are different quantities and are not combined here. (The DIP
README's 0.2341 ms is another boundary: the median with frame t already in the on-chip store.) The DIP README's
38,870 cycles is the C++ host simulator's own cost model; the RTL-calibrated model used here gives {total:,}
(cereals-benchmarks `experiments/cycle_model_accuracy/model/README.md` explains the difference). No DIP kernel has
been replayed on the 60 x 60 RTL.
""")

    # 8 findings
    doc.section("8. Findings for the reviewer")
    copies = by_cat["shift: copy between sub-images (MOV inside the PE)"]
    news = by_cat["shift: NEWS hop to the neighbouring PE"]
    fill_carry, fill_shift = role.get(regions.FILLER_CARRY, 0), role.get(regions.FILLER_SHIFT, 0)
    claim = paper_line(r"copies between sub-images cost (\d+)\\?%")
    claim_txt = (f"The paper (`preprint/main.tex` line {claim[0]}) says: \"{claim[1]}\"" if claim else
                 "The paper's claim about the cost of the copies was not found in `preprint/main.tex`.")
    findings = [
        f"**Copies between sub-images: {100 * copies / total:.1f}% of the cycles.** {claim_txt} The model gives "
        f"{copies:,} cycles for the MOV words that move a pixel's value between two regions of one PE, "
        f"{100 * copies / total:.1f}% of {total:,}, which supports the paper's figure. The NEWS hops of the same "
        "shifts "
        f"add {news:,} ({100 * news / total:.1f}%), so all shift data words are {100 * (copies + news) / total:.1f}%. "
        "Note that the paper's breakdown figure counts these MOVs under \"copies and constants\", together with "
        f"copies inside a pixel ({role.get('MOV', 0):,} more cycles).",
        f"**SETP fillers: {fill_carry + fill_shift:,} cycles ({100 * (fill_carry + fill_shift) / total:.1f}%).** "
        f"{fill_carry:,} cycles are SETPs after a carry operation that ends a loop body, a compatibility rule of older "
        "drivers (`docs/ISA.md`: \"REPEAT body ending in carry operation: current RTL supports it\"); "
        f"{fill_shift:,} are the SETP at the end of every shift body, which has no documented reason. Without the "
        f"carry fillers the model gives {v['no_carry']:,} cycles ({100 * (total - v['no_carry']) / total:.1f}% "
        f"fewer), without both {v['no_fill']:,} ({100 * (total - v['no_fill']) / total:.1f}% fewer). The variant "
        "without both was run in the Python simulator (`analysis.without_fillers`): "
        + ("identical outputs on the trace clip and the 30 synthetic frames"
           if v["wf_trace"][1] == v["h_sim"] and v["wf_30"][1] == v["h30_sim"] else "**outputs differ**")
        + ". It has not been run on the RTL or the board.",
        "**No instruction whose result is unused.** A plane-liveness pass over two consecutive frames "
        f"(`analysis.dead_writes`) finds {len(v['dead'])} instructions that write planes nobody reads "
        f"({sum(d.planes for d in v['dead']):,} plane writes per frame), and in every one only part of the result is "
        "unread, as bit-serial arithmetic requires: the low planes of a comparison whose result is its sign plane ("
        + ", ".join(sorted({f'`{d.kernel}`' for d in v['dead'] if d.kernel != 'k_blur'}))
        + "), and the least-significant plane of the blur's sum, dropped by the halving (`k_blur`). The pass looks "
        "for unread writes only; it does not look for writes of a value the plane already holds, and the SETP "
        "fillers above write no plane.",
        f"**A recomputed sign extension.** `k_trk` rebuilds GT = ISO from ANN (a 13-plane MOV and a SEXT per region, "
        f"{trk_copy_cycles(v):,} cycles) right after `k_gate` left GT = ISO - {K.THR_ISO} in the same planes; "
        f"`GT += {K.THR_ISO - K.KTHR}` would give ISO - ({K.KTHR}) directly (both fit the 14 planes). A possible "
        "saving of about this many cycles; not tried.",
        f"**A constant plane in the objective.** With S10's hyst = {K.HYST}, plane 0 of TRK is always 0, so the four "
        f"16-plane shifts and subtractions of `k_lmt_flags` could use 15 planes: about "
        f"{lmt_flag_plane_cycles(v):,} cycles (1/16 of their data words). Not tried.",
        "**Two kernels unroll the 16 regions.** `k_trk` (the border penalty) and `k_mask_map` write a predicated "
        "immediate per region, because a REPEAT has one source stride for its whole body: the immediate needs 0, "
        f"the MOVP 63. This costs instruction memory ({len(K.k_mask_map().rtl_words())} words for `k_mask_map`), "
        "not cycles.",
        f"**Prefetch waits.** {sum(attributions[c.kernel.name].prefetch_wait for c in launch_cmds):,} cycles of the "
        "frame are instruction-prefetch waits of loop bodies; the largest are in "
        + ", ".join(f"`{n}` ({attributions[n].prefetch_wait})" for n in sorted(
            {c.kernel.name for c in launch_cmds}, key=lambda n: -attributions[n].prefetch_wait)[:3])
        + ". The C++ host simulator's model does not count them (part of its 38,870 against 39,379).",
    ]
    published = paper_line(r"reimplemented it from its published description")
    if published:
        findings.append(f"**Provenance of the algorithm.** The paper (line {published[0]}) says \"We reimplemented "
                        "it from its published description\"; `software/dip/README.md` says setting S10 \"follows the "
                        "authors' released code (lauriebose/DIP-shared)\" and uses its official search code, ring and "
                        "blur. One of the two should change.")
    speed = paper_line(r"gains the most over the A53 \(([\d.]+) times\)")
    if speed and a53_ms:
        findings.append(f"**The speed-up over the A53.** The paper (line {speed[0]}) gives "
                        f"{speed[1].split('(')[-1].split(')')[0]}; the board times of the figure give "
                        f"{a53_ms:.4f} / {board_ms:.4f} = {a53_ms / board_ms:.2f} (from DRAM). The DIP README's "
                        "6.33x uses the 0.2341 ms median with the input already in the store: a different boundary.")
    typo = paper_line(r"make DIP ([\d.]+) times faster \(raising from ([\d.,]+) frames/s to ([\d,]+) FPS\)")
    if typo:
        m = re.search(r"([\d.]+) times faster \(raising from ([\d.,]+) frames/s to ([\d,]+) FPS", typo[1])
        factor, low, high = float(m.group(1)), m.group(2), float(m.group(3).replace(",", ""))
        findings.append(f"**A number to check.** Line {typo[0]} reads \"{factor} times faster (raising from {low} "
                        f"frames/s to {m.group(3)} FPS)\"; {m.group(3)} / {factor} = {high / factor:,.0f}, so "
                        f"\"{low}\" is presumably {low.replace('.', ',')}.")
    findings.append("**Unused v1 features.** The program uses none of XOP, DIVSTEP or IMPORT.REPL.SEL. Whether XOP's "
                    "narrow, sign-extended or three-address forms would remove some of the MOV + SEXT copies was not "
                    "studied.")
    doc.bullets(findings)

    # 9 provenance
    doc.section("9. Provenance")
    report.provenance(doc, trace_name="dip", commands=[
        "PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/dip/readable",
        "PYTHONPATH=simulation:software/common .venv/bin/python software/dip/readable/make_report.py [--drone]",
    ])
    doc.para(f"Functional runs of this report: {v['t_functional']:.0f} s (trace clip and 30 synthetic frames).")
    doc.write(out / "REPORT.md")
    print(f"wrote {out / 'REPORT.md'}: {total:,} cycles, identity {'ok' if v['check'].ok else 'FAILED'}")


def trk_copy_cycles(v: dict) -> int:
    """Cycles of the MOV GT = ANN and the SEXT at the start of k_trk (and their loop words)."""
    words = tuple(v["kernels_by_name"]["k_trk"].rtl_words())
    steps = analysis.steps_of(words).steps
    total = 0
    seen_ops = []
    for step in steps:
        name = disasm.name(step.word) if step.inserted_reason != "REPEAT stride word" else "REPEAT.STRIDE"
        if name in ("ADDI", "SUBI"):
            break
        if name in ("MOV", "SEXT", "REPEAT.L0", "REPEAT.STRIDE"):
            total += step.issue_cycles + step.wait_cycles
            seen_ops.append(name)
    assert "MOV" in seen_ops and "SEXT" in seen_ops
    return total


def lmt_flag_plane_cycles(v: dict) -> int:
    """1/16 of the cycles of the shift and subtract data words of k_lmt_flags."""
    steps = analysis.steps_of(tuple(v["kernels_by_name"]["k_lmt_flags"].rtl_words())).steps
    data = sum(s.issue_cycles for s in steps
               if s.inserted_reason != "REPEAT stride word" and disasm.width(s.word) == 16)
    return round(data / 16)


if __name__ == "__main__":
    main()
