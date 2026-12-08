"""Write ``build/readable/fvit/REPORT.md`` and its figures: how the measured fViT program works and where its cycles go.

    PYTHONPATH=simulation:software/common .venv/bin/python software/fvit/readable/make_report.py [--quick]

Every number is computed here from the readable program (which the tests prove identical to the deployed one), the
cycle model (``readable.cost``), the model archive and the functional simulation; the only numbers quoted are the
board-measured times per output, read from cereals-benchmarks ``figure_values.csv`` (26 October 2026 session).
``--quick`` skips the functional run of all 16 crops (the stage-by-stage run of crop 16 is always done).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from readable import cost, disasm, figures, identity, paths, report, trace

import attention
import layout
import model
import program
import simulate
from model import D, HEAD_DIM, HIDDEN, LATENT, PICTURE, TOKENS

TRACES = {6: "fvit_x2tokf_p6", 3: "fvit_x2tokf_p3"}
CLOCK_HZ = 200e6
BOARD_CSV = paths.REPO / ("preprint/cereals-benchmarks/experiments/workloads_section/"
                          "workload_timing_published/figure_values.csv")
QUOTED_BOARD_MS = {6: 1.743, 3: 0.951}          # the same values, if the CSV is not available
CROP = 15

#: Useful int8 MACs per token of each stage (the model's arithmetic, software/fvit/README.md): stage -> MACs.
USEFUL_MACS_PER_TOKEN = {
    "embed": PICTURE * D, "qkv": D * 3 * D, "attn.scores": model.HEADS * TOKENS * HEAD_DIM,
    "attn.pv": model.HEADS * TOKENS * HEAD_DIM, "proj": D * D, "ff1": D * HIDDEN, "ff2": HIDDEN * D,
    "latent": D * LATENT,
}
DENSE_STAGES = ("embed", "qkv", "proj", "ff1", "ff2", "latent")
BIT_SERIAL = {"ADD", "ADDI", "SUB", "SUBI", "OR", "ORI", "AND", "ANDI", "XOR", "XORI", "NOT", "NEG"}
CLASSES = ("MAC lanes", "weight streaming", "key / value streaming", "word / bit-plane conversion",
           "bit-serial arithmetic", "everything else")
CLASS_COLOUR = {
    "MAC lanes": figures.GROUP_COLOUR["MAC lanes (Type-2)"],
    "weight streaming": figures.GROUP_COLOUR["I/O (LDG, STG)"],
    "key / value streaming": figures.GROUP_COLOUR["I/O (LDG, STG)"],
    "word / bit-plane conversion": figures.GROUP_COLOUR["word / bit-plane conversion"],
    "bit-serial arithmetic": figures.GROUP_COLOUR["bit-serial arithmetic"],
    "everything else": figures.NEUTRAL,
}

STAGE_PURPOSE = {
    "tokenise": "crop -> 100 token pictures: 15 fetched frames (4 phases + fovea per colour) and one 292-word kernel",
    "embed": "3 packers (pictures -> activation words), the embedding layer 108 -> 72, x0 = embedding + extra",
    "inject": "x = x + x0 before passes 2..P (bit-serial)",
    "norm1": "the folded norm (gain and offset from a tile frame), then the packer",
    "qkv": "the qkv layer 72 -> 216 (54 output groups, heads-in-lanes order), K words parked meanwhile",
    "qkv_post": "q, k, v: EXPORT, rounding shift, IMPORT as operand words; quad-1 q / k copies by NEWS",
    "attn.scores": "10 rows of keys: 3 strips each (FETCH + LDG.TILE), 20 score words by 240 MACs",
    "attn.relu": "ReLU (and pass 1's shift) on the 200 score words, through 23 EXPORT / IMPORT chunks",
    "attn.pv": "3 groups: 10 value strips, then 6 output words of 100 MACs",
    "apply": "the 18 P.V words EXPORTed into t1, then the packer",
    "proj": "the proj layer 72 -> 72 (columns permuted to the apply order), x = x + attn_out",
    "norm2": "the folded norm, then the packer",
    "ff1": "ff1 72 -> 144, ReLU and shift, the 144-channel packer",
    "ff2": "ff2 144 -> 72, x = x + mlp_out",
    "latent": "the latent layer 72 -> 16 and its read-back (one STG kernel, one UNLOAD.DRAM)",
}


# ── data ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def board_ms() -> tuple[dict[int, float], str]:
    if BOARD_CSV.exists():
        values = {}
        for row in csv.DictReader(BOARD_CSV.open()):
            if row["bar"] == "LL" and row["group"] in ("fViT-6", "fViT-3"):
                values[int(row["group"][-1])] = float(row["ms"])
        if len(values) == 2:
            return values, f"`{BOARD_CSV.relative_to(paths.REPO)}` (rows fViT-6 / fViT-3, bar LL)"
    return QUOTED_BOARD_MS, "cereals-benchmarks `figure_values.csv` (quoted; the file was not found)"


def relabel(rows: list[cost.LaunchRow], label) -> list[cost.LaunchRow]:
    return [cost.LaunchRow(r.index, label(r), r.kernel, r.cost) for r in rows]


def classes_of(commands: list, rows: list[cost.LaunchRow]) -> dict[str, int]:
    """The paper's cycle classes (fViT section): every cycle of every launch in exactly one class."""
    launches = [c for c in commands if isinstance(c, program.Launch)]
    out = Counter()
    for c, r in zip(launches, rows, strict=True):
        for mnem, cycles in r.cost.by_mnemonic:
            if mnem in ("T2.START", "T2.MAC", "T2.SCALE_CLIP"):
                out["MAC lanes"] += cycles
            elif mnem == "LDG.TILE" and c.stage in DENSE_STAGES:
                out["weight streaming"] += cycles
            elif mnem == "LDG.TILE" and c.stage in ("attn.scores", "attn.pv"):
                out["key / value streaming"] += cycles
            elif mnem in ("T2.IMPORT", "T2.EXPORT", "T2.IMPORT_REPL_SEL"):
                out["word / bit-plane conversion"] += cycles
            elif mnem in BIT_SERIAL:
                out["bit-serial arithmetic"] += cycles
            else:
                out["everything else"] += cycles
    return {k: out.get(k, 0) for k in CLASSES}


def counts_by_stage(rows: list[cost.LaunchRow], mnemonic: str) -> dict[str, int]:
    out = Counter()
    for r in rows:
        out[r.stage] += dict(r.cost.count_by_mnemonic).get(mnemonic, 0)
    return out


# ── figures specific to fViT ──────────────────────────────────────────────────────────────────────────────────────
def output_breakdown(by_group: dict[str, int], path: Path, *, title: str) -> Path:
    """``figures.output_breakdown`` with its legend moved below the axis label (in the shared version the two
    overlap at this figure height); same bar, colours and labels."""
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
    handles = [Patch(facecolor=figures.GROUP_COLOUR[g], edgecolor="none", label=g) for g in groups]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=3, frameon=False, fontsize=7.5,
              labelcolor=figures.TEXT_2)
    return figures._save(fig, path)


def class_figure(shares: dict[int, dict[str, int]], path: Path) -> Path:
    """One 100 % bar per pass count, split into the paper's classes."""
    fig, ax = figures._figure(7.0, 1.9)
    for y, (n, by_class) in enumerate(sorted(shares.items(), reverse=True)):
        total, left = sum(by_class.values()), 0.0
        for name in CLASSES:
            share = 100 * by_class[name] / total
            hatch = "////" if name == "key / value streaming" else None
            ax.barh([y], [share], left=left, color=CLASS_COLOUR[name], height=0.55, edgecolor=figures.SURFACE,
                    linewidth=2, hatch=hatch)
            if share >= 4:
                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=7.5,
                        color=figures.TEXT)
            left += share
    ax.set_yticks(range(len(shares)))
    ax.set_yticklabels([f"fViT-{n}" for n in sorted(shares, reverse=True)], fontsize=8, color=figures.TEXT)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the modelled command cycles of one output (%)", fontsize=8, color=figures.TEXT_2)
    ax.set_title("Where fViT's cycles go, in the paper's classes", fontsize=9, color=figures.TEXT, loc="left")
    handles = [Patch(facecolor=CLASS_COLOUR[c], edgecolor=figures.SURFACE,
                     hatch="////" if c == "key / value streaming" else None, label=c) for c in CLASSES]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False,
              fontsize=7.5, labelcolor=figures.TEXT_2)
    return figures._save(fig, path)


def qkv_layout_figure(path: Path) -> Path:
    """How the 72 -> 216 qkv layer sits in the weight stream and in the result words."""
    layer = program.layers().blocks["A"]["qkv"]
    n_in, frames_, per = layer.stream.n_in, layer.frames, layout.WORDS_PER_TILE
    rows = attention.qkv_rows()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.4, 5.6), dpi=150, gridspec_kw={"height_ratios": [2.3, 1]})
    fig.patch.set_facecolor(figures.SURFACE)
    for ax in (top, bottom):
        figures._style(ax)
        ax.grid(False)
    shades = ("#d9d8d3", "#bfbeb8")
    tensor_of = {0: "k", 18: "q", 36: "v"}
    # top: frames (x) by word in the frame (y); a word belongs to group x // 72
    for f in range(frames_):
        for j in range(per):
            x = per * f + j
            g = x // n_in
            colour = shades[g % 2] if g < layer.groups else figures.SURFACE
            top.add_patch(Rectangle((f, j), 1, 1, facecolor=colour, edgecolor="none"))
    for f in range(0, frames_ + 1, layer.stream.period):
        top.axvline(f, color=figures.TEXT_2, linewidth=0.8, linestyle=(0, (2, 2)))
    for first, name in tensor_of.items():
        x0 = first * n_in / per
        x1 = (first + 18) * n_in / per
        top.annotate("", (x0, per + 3), (x1, per + 3), arrowprops=dict(arrowstyle="<->", color=figures.TEXT_2, lw=0.8))
        top.text((x0 + x1) / 2, per + 5, f"{name}: groups {first}..{first + 17} (output rows 4g..4g+3)",
                 ha="center", fontsize=7, color=figures.TEXT)
    fk = program.qkv_park_frame(layer)
    marks = ((fk, -20, "post_k: K words made, frame 0 parked"), (fk + 3, -14, "K frame 1 parked"),
             (fk + 6, -8, "K frame 2 parked"))
    for f, y, label in marks:
        top.annotate(label, (f + 0.5, 0), (f + 0.3, y), ha="left", va="center", fontsize=6.5,
                     color=figures.CATEGORICAL[0],
                     arrowprops=dict(arrowstyle="->", color=figures.CATEGORICAL[0], lw=0.8))
    top.set_xlim(0, frames_)
    top.set_ylim(-25, per + 9)
    top.set_yticks([0, 40, 79])
    top.set_xticks(range(0, frames_ + 1, layer.stream.period))
    top.set_xlabel(f"tile frame (one FETCH.CHIP, then 10 LDG.TILE bursts); dashed: every {layer.stream.period} "
                   f"frames hold {layer.stream.groups_per_period} whole groups", fontsize=7.5, color=figures.TEXT_2)
    top.set_ylabel("word in the frame", fontsize=7.5, color=figures.TEXT_2)
    top.set_title(f"A. The qkv weight stream: {layer.n_words:,} packed words in {frames_} frames of 80 "
                  "(grey bands: one group each)", fontsize=8.5, color=figures.TEXT, loc="left")
    # bottom: result word g (x) by lane (y): head of the output channel
    for g in range(layer.groups):
        for lane in range(4):
            row = rows[4 * g + lane]
            head = (row % D) // HEAD_DIM
            bottom.add_patch(Rectangle((g, lane), 1, 1, facecolor=shades[0], edgecolor=figures.SURFACE,
                                       linewidth=0.6))
            bottom.text(g + 0.5, lane + 0.5, str(head), ha="center", va="center", fontsize=5.2,
                        color=figures.TEXT if head < 4 else figures.CATEGORICAL[1])
    for first, name in tensor_of.items():
        bottom.text(first + 9, 4.5, f"{name} words ({'K, parked' if name == 'k' else 'q' if name == 'q' else 'V'})",
                    ha="center", fontsize=7, color=figures.TEXT)
        bottom.axvline(first, color=figures.TEXT_2, linewidth=0.8)
    bottom.set_xlim(0, layer.groups)
    bottom.set_ylim(4.9, 0)
    bottom.set_yticks([0.5, 1.5, 2.5, 3.5])
    bottom.set_yticklabels([f"lane {i}" for i in range(4)], fontsize=7, color=figures.TEXT)
    bottom.set_xticks([0, 12, 18, 30, 36, 48, 54])
    bottom.set_xlabel("result word g in every patch (SCALE_CLIP -> out + g); number = head of the lane's channel",
                      fontsize=7.5, color=figures.TEXT_2)
    bottom.set_title("B. Each result word's four lanes: heads in lanes (per tensor: 12 words of heads 0..3, "
                     "6 of heads 4, 5)", fontsize=8.5, color=figures.TEXT, loc="left")
    fig.tight_layout()
    return figures._save(fig, path)


# ── report ────────────────────────────────────────────────────────────────────────────────────────────────────────
def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="skip the functional run of all 16 crops")
    args = parser.parse_args()
    out = paths.out_dir("fvit")
    archive = model.load_archive()
    board, board_source = board_ms()

    runs = {}
    for n, name in TRACES.items():
        commands, store = program.one_output(archive, n)
        launches = program.launches(commands)
        deployed = trace.load(paths.trace_path(name))
        rows = cost.cost_launches(launches)
        runs[n] = dict(commands=commands, store=store, launches=launches, rows=rows,
                       check=identity.check_launches(launches, deployed), deployed=deployed,
                       list_run=program.deployed_run(n))
    r6 = runs[6]
    rows6, commands6 = r6["rows"], r6["commands"]
    stage_rows = cost.table_by_stage(rows6)
    by_group = {g: sum(r[g] for r in stage_rows) for g in cost.GROUPS}
    totals = cost.totals_by_mnemonic(rows6)
    total6 = sum(r.cost.command_cycles for r in rows6)
    total3 = sum(r.cost.command_cycles for r in runs[3]["rows"])
    launch_pass = [c.pass_no for c in commands6 if isinstance(c, program.Launch)]
    stage_of = {r.index: r.stage for r in rows6}

    def pass_label(r: cost.LaunchRow) -> str:
        p = launch_pass[r.index]
        if p:
            return f"pass {p} ({'A' if p == 1 else 'B'})"
        return "tokenise + embed" if stage_of[r.index] in ("tokenise", "embed") else "latent"
    pass_rows = cost.table_by_stage(relabel(rows6, pass_label))
    classes = {n: classes_of(runs[n]["commands"], runs[n]["rows"]) for n in runs}

    # figures
    output_breakdown(by_group, out / "output_breakdown.png",
                             title=f"fViT-6, one output: {total6:,} modelled command cycles by instruction group")
    figures.stage_breakdown(stage_rows, out / "stages.png", title="fViT-6: array cycles per stage (all passes)")
    figures.stage_breakdown(pass_rows, out / "passes.png", title="fViT-6: array cycles per pass")
    figures.launch_timeline(rows6, out / "timeline.png", title="fViT-6: the 1,561 launches of one output")
    figures.top_instructions(totals, out / "top_instructions.png", title="fViT-6: the instructions that take the "
                             "most cycles")
    figures.plane_map([dict(name=f.name, start=f.start, bits=f.bits, kind=f.kind, row=f.row,
                            label=f.name if f.bits >= 60 else "") for f in layout.FIELDS],
                      out / "plane_map.png", title="PE memory map (1,024 planes; rows overlay in time)",
                      planes=layout.PLANES)
    class_figure(classes, out / "classes.png")
    qkv_layout_figure(out / "qkv_layout.png")

    # functional simulation
    t0 = time.time()
    checks = {n: simulate.check_output(archive, n, CROP)[0] for n in runs}
    all_crops: dict[int, tuple[int, int]] = {}
    if not args.quick:
        for n in runs:
            bad = values = 0
            for crop in range(archive["tv.input_u8"].shape[0]):
                c = simulate.check_output(archive, n, crop)[0][-1]
                bad, values = bad + c.mismatches, values + c.values
            all_crops[n] = (bad, values)
    sim_seconds = time.time() - t0

    # MAC accounting
    mac_count = counts_by_stage(rows6, "T2.MAC")
    useful = _useful(6)
    useful_total = sum(useful.values())
    mac_total = sum(mac_count.values())
    slots = mac_total * layout.LANES * layout.PATCHES ** 2
    n_import = sum(dict(r.cost.count_by_mnemonic).get("T2.IMPORT", 0) for r in rows6)
    n_export = sum(dict(r.cost.count_by_mnemonic).get("T2.EXPORT", 0) for r in rows6)
    n_repl = sum(dict(r.cost.count_by_mnemonic).get("T2.IMPORT_REPL_SEL", 0) for r in rows6)
    converted_words = n_repl + layout.WORDS_PER_SLOT * n_import
    model_layers = program.layers()
    bias_macs = Counter()
    c64 = layout.FIELD["c64"].start
    for stage, _, words in runs[6]["launches"]:
        bias_macs[stage] += sum(1 for w in words if disasm.name(w) == "T2.MAC" and disasm.Fields.of(w).src == c64)

    doc = report.Report("fViT on Cereals v1: the measured program, readable")
    doc.para(f"""
This report describes the fViT program the paper measures (the **x2tokf** build: `fvit_iob.cpp` x2 with the
on-array FETCH.CHIP tokeniser) through its readable re-expression in `software/fvit/readable/`. The readable program
is proven to be the deployed one: all {len(runs[6]['launches']):,} launches of a 6-pass output and all
{len(runs[3]['launches']):,} of a 3-pass output equal the recorded trace word for word, its command list equals the
deployed list byte for byte, and its store image the deployed one (section 7). Cycle counts are the RTL-exact
per-launch model (`readable.cost`, IMPORT 81 / EXPORT 80); board times are quoted separately and never merged with
them.""")

    # 1
    doc.section("1. What the workload computes")
    doc.para(f"""
fViT is the encoder of a foveated vision transformer (tinySTT v4, layout A; N. Fry), quantised to int8 with
power-of-two scales. **Input:** one 120 x 120 RGB crop. **Output:** a {TOKENS} x {LATENT} int8 latent
({TOKENS * LATENT:,} bytes) for the host's decoder. The crop is cut into {TOKENS} foveated tokens (64 of 6 x 6 pixels
in the centre, 20 of 12 x 12 and 16 of 24 x 24 around them), each resampled to a {PICTURE}-value picture (3 colours x
6 x 6); an embedding ({PICTURE} -> {D}) plus a per-token constant gives the residual stream; then P passes of a
pre-norm transformer block (D = {D}, {model.HEADS} heads of {HEAD_DIM}, ReLU instead of softmax, MLP {HIDDEN}) whose
first pass uses weight set A and the later passes the shared set B, each pass with its own norms, x0 added back
before passes 2..P; a latent layer ({D} -> {LATENT}). **fViT = 6 passes, fViT-small = 3.** Every layer is
clip8((32 + sum a w + 64 b) >> 6) and every requantisation a rounding shift with saturation, so the array reproduces
the archive's test vectors exactly.""")
    doc.table(["", "fViT (6 passes)", "fViT-small (3 passes)"], [
        ["useful int8 MACs per output (model arithmetic)", f"{useful_total:,}", f"{_useful_total(3):,}"],
        ["launches per output", len(runs[6]["launches"]), len(runs[3]["launches"])],
        ["commands in the list (with END)", len(runs[6]["commands"]), len(runs[3]["commands"])],
        ["modelled command cycles", total6, total3],
        ["the same at 200 MHz", f"{total6 / CLOCK_HZ * 1e3:.3f} ms", f"{total3 / CLOCK_HZ * 1e3:.3f} ms"],
        ["board, measured, per output (separate kind of evidence)", f"{board[6]:.3f} ms", f"{board[3]:.3f} ms"],
    ], align="lrr")

    # 2
    doc.section("2. How it is mapped onto the array")
    doc.para(f"""
**One token per patch.** The 100 tokens fill the 10 x 10 patches one to one (patch_of_token is decided by the
tokeniser). A token's {D} channels are stored "channels across": a slot of 8 planes holds 36 int8 channels, one per
PE, so D is 2 slots and the MLP's {HIDDEN} channels 4 slots. All 100 tokens are processed at once by every
instruction (SIMD), and no data moves between patches except in the tokeniser and in the key / value fetches.

**Matrix products on the MAC lanes.** Every patch has 4 int8 MAC lanes. A dense layer (embed, qkv, proj, ff1, ff2,
latent) computes output rows four at a time (a *group*): the token's inputs are first turned into lane-replicated
*activation words* by the packer (IMPORT.REPL.SEL, 17 cycles a word), the weights arrive as packed words streamed
from the on-chip store (FETCH.CHIP of a 6-row tile frame, then LDG.TILE: 10 bursts of 8 words give *every* patch
the same 80 words), and each group is START, one MAC per input, a bias MAC and SCALE_CLIP (figure below and
`dense.py`). The scores and P.V of the attention are MACs too: the qkv layer's rows are permuted so that the lanes
of a q, k or v word are four heads ("heads in lanes", `attention.py`).

**K and V never leave the chip.** Each patch holds only its own token's keys, but every query needs all 100. The K
and V words are captured (STG) and parked in the store (SPILL.CHIP) as whole frames while other work runs; for the
scores one patch row of 10 keys is fetched back as a 6-row strip, and LDG.TILE band t hands key t's words to every
patch. With the 10-band LDG.TILE one strip carries a whole row.

**Bit-serial work** is everything elementwise: the folded norms (a predicated shift-and-add multiply by a
per-channel gain), the residual adds with rounding and saturation, the ReLUs, and the tokeniser's box filter
and pixel routing. **Corner turns** (EXPORT 80, IMPORT 81 cycles) convert packed result words back to slots
wherever a bit-serial step follows a MAC step.

**The host** splits the crop into three colour planes and loads them into the store (LOAD.DRAM), starts one recorded
command list, and unpacks the latent from the one frame it receives (UNLOAD.DRAM). The weights
({r6['store'].resident_bytes:,} bytes of tile frames and constants) are written into the store once, untimed, and stay
resident. Special instructions it relies on: Type-2 START / MAC / SCALE_CLIP / IMPORT / EXPORT / IMPORT.REPL.SEL,
BCAST.SELECT, the 10-band LDG.TILE burst, SPILL.CHIP and strided FETCH.CHIP (no XOP, DIVSTEP or reductions).""")
    doc.figure("qkv_layout.png", "How a 72 x 216 dense layer (qkv) is laid out: the weight stream and the result words")
    layer = model_layers.blocks["A"]["qkv"]
    doc.para(f"""
Reading the figure: the stream of the qkv layer is {layer.groups} groups x {layer.stream.n_in} inputs =
{layer.n_words:,} packed words (each the int8 weights of 4 output rows for one input), {layout.WORDS_PER_TILE} to a
tile frame, so {layer.frames} frames. Every frame is fetched once and loaded into all 100 patches at once; in each
patch the body kernel then issues MAC(activation word k, weight word) for the words of the previous frame, and the
four lanes accumulate four output rows of the patch's own token. One MAC instruction is thus {layout.LANES} lanes x
{layout.PATCHES ** 2} patches = {layout.LANES * layout.PATCHES ** 2} multiply-accumulates. Every
{layer.stream.period} frames hold exactly {layer.stream.groups_per_period} whole groups, so the layer needs only
{layer.stream.period} distinct body kernels (shared by every 72-input layer). The K groups come first so that the K
words can be made and parked while q and v are still streaming.""")
    doc.table(["Layer", "Inputs (stream)", "Groups", "Words", "Tile frames", "Period (frames / groups)",
               "Body kernels used"],
              [[name, layer_.stream.n_in, layer_.groups, layer_.n_words, layer_.frames,
                f"{layer_.stream.period} / {layer_.stream.groups_per_period}",
                min(layer_.frames, layer_.stream.period) + 1]
               for name, layer_ in (("embed (108 -> 72)", model_layers.embed),
                                    ("qkv (72 -> 216)", model_layers.blocks["A"]["qkv"]),
                                    ("proj (72 -> 72)", model_layers.blocks["A"]["proj"]),
                                    ("ff1 (72 -> 144)", model_layers.blocks["A"]["ff1"]),
                                    ("ff2 (144 -> 72)", model_layers.blocks["A"]["ff2"]),
                                    ("latent (72 -> 16)", model_layers.latent))], align="lrrrrrr")

    # 3
    doc.section("3. Memory map")
    doc.figure("plane_map.png", "Which planes hold which value; rows that share planes are live at different times")
    doc.table(["Field", "Planes", "Bits", "Kind", "Lives in", "Meaning"],
              [[f"`{f.name}`", f"{f.start}..{f.stop - 1}", f.bits, f.kind, f.row, f.meaning] for f in layout.FIELDS],
              align="llrlll")
    used = np.zeros(layout.PLANES, bool)
    for f in layout.FIELDS:
        used[f.start:f.stop] = True
    doc.para(f"{int(used.sum())} of {layout.PLANES} planes are used by some field ({layout.PLANES - int(used.sum())} "
             "free, including the driver's gap plane 1023).")
    store = r6["store"]
    groups_bytes = Counter()
    for key, addresses in store.frames.items():
        kind = ("weights and biases" if any(key.startswith(p) for p in ("embed", "latent", "A.", "B."))
                else "norms" if "norm" in key else key)
        groups_bytes[kind] += len(addresses) * (layout.FRAME_BYTES if key in ("extra", "tokeniser masks")
                                                else layout.TILE_BYTES)
    doc.para("The on-chip store (512 KB URAM), written by the host once (fViT-6):")
    doc.table(["Store content", "Bytes (unpadded)"], [[k, v] for k, v in groups_bytes.items()] + [
        ["resident image, padded to 32-byte frames", store.resident_bytes],
        ["crop (3 colour planes, per output)", 3 * program.CROP_PLANE],
        ["two K / V spill areas (6 frames each)", 12 * layout.FRAME_BYTES]], align="lr")

    # 4
    doc.section("4. The program, stage by stage")
    stage_kernels: dict[str, Counter] = defaultdict(Counter)
    for c in runs[6]["launches"]:
        stage_kernels[c[0]][c[1]] += 1
    doc.table(["Stage", "Launches", "Distinct kernels", "Purpose"],
              [[r["stage"], r["launches"], len({tuple(w) for s, _, w in runs[6]["launches"] if s == r["stage"]}),
                STAGE_PURPOSE[r["stage"]]] for r in stage_rows], align="lrrl")
    n_fetch = Counter(("tile" if c.rows else "strided" if c.step != 1 or c.row_stride != 60 else "frame")
                      for c in commands6 if isinstance(c, program.Fetch))
    kinds = Counter(type(c).__name__ for c in commands6)
    doc.para(f"""
The command list of one fViT-6 output: {kinds['Fetch']:,} FETCH.CHIP ({n_fetch['tile']:,} tile strips,
{n_fetch['strided']} strided crop frames, {n_fetch['frame']} full frames), {kinds['Launch']:,} LAUNCH,
{kinds['Spill']} SPILL.CHIP (6 parked K / V frames a pass), {kinds['Unload']} UNLOAD.DRAM and END. The host does
nothing between the commands; `program.py` lists them as plain data.""")
    doc.figure("timeline.png", "Every launch of one output on the cycle axis, one lane per stage")

    # 5
    doc.section("5. Where the cycles go")
    doc.figure("output_breakdown.png", "One output by instruction group")
    report.group_table(doc, by_group)
    doc.figure("stages.png", "Cycles per stage, split by instruction group")
    report.stage_table(doc, stage_rows)
    doc.figure("passes.png", "Cycles per pass (the tokeniser and embedding before, the latent after)")
    report.stage_table(doc, pass_rows)
    doc.figure("classes.png", "The paper's cycle classes (fViT section of the paper)")
    doc.table(["Class", "Definition", "fViT-6 cycles", "Share", "fViT-3 cycles", "Share"], [
        [name, _class_definition(name), classes[6][name], pct(classes[6][name], total6), classes[3][name],
         pct(classes[3][name], total3)] for name in CLASSES], align="llrrrr")
    doc.figure("top_instructions.png", "The instructions with the most cycles")
    report.mnemonic_table(doc, totals, n=18)

    doc.section("The MAC lanes: work and utilisation", level=3)
    doc.table(["Stage", "MAC instructions", "of which bias MACs", "Lane slots (x 400)", "Useful int8 MACs",
               "Utilisation"],
              [[s, mac_count[s], bias_macs.get(s, 0), mac_count[s] * 400, useful[s],
                pct(useful[s], mac_count[s] * 400)] for s in USEFUL_MACS_PER_TOKEN] +
              [["**total**", mac_total, sum(bias_macs.values()), slots, useful_total, pct(useful_total, slots)]],
              align="lrrrrr")
    doc.para(f"""
Useful MACs per modelled command cycle: {useful_total / total6:.1f} (peak {layout.LANES * layout.PATCHES ** 2}).
Where the unused lane slots go: the bias MAC of every group (counted as an instruction, not as useful work); the
embedding's padding from 108 to 128 inputs (zero weights); the attention scores' quad 1, whose lanes 2 and 3 repeat
heads 4 and 5 (25 % of the score slots); padding groups at the end of a stream period; and one body per layer that
runs the MACs of a stale staging buffer (section 6, dense layers). Conversions: {n_repl:,} IMPORT.REPL.SEL
(one activation word each), {n_import} dense IMPORT (9 words each) and {n_export} EXPORT, so
{mac_total / converted_words:.1f} MAC instructions per corner-turned word.""")

    # 6
    doc.section("6. Each stage in detail")
    cycles_by_kernel: dict[str, Counter] = defaultdict(Counter)
    words_of: dict[str, tuple[int, ...]] = {}
    for (stage, name, words), r in zip(runs[6]["launches"], rows6, strict=True):
        cycles_by_kernel[stage][name] += r.cost.command_cycles
        words_of[name] = tuple(words)
    for row in stage_rows:
        stage = row["stage"]
        doc.section(f"{stage}", level=3)
        doc.para(STAGE_PURPOSE[stage] + ".")
        doc.para(_stage_text(stage))
        top = cycles_by_kernel[stage].most_common()
        doc.table(["Kernel", "Launches", "Cycles (all launches)", "Words"],
                  [[f"`{k}`", stage_kernels[stage][k], c, len(words_of[k])] for k, c in top[:8]] +
                  ([[f"... {len(top) - 8} more kernels", sum(stage_kernels[stage][k] for k, _ in top[8:]),
                     sum(c for _, c in top[8:]), ""]] if len(top) > 8 else []), align="lrrr")
        name = top[0][0]
        doc.para(f"The start of `{name}` (the stage's most expensive kernel), disassembled:")
        doc.code(disasm.listing(words_of[name], count=22))

    # 7
    doc.section("7. Evidence")
    doc.section("Word identity with the deployed program (the primary evidence)", level=3)
    for n in (6, 3):
        doc.para(f"fViT-{n}, trace `{TRACES[n]}`:")
        doc.raw(runs[n]["check"].markdown())
    lists_ok = {n: runs[n]["list_run"] is not None and
                [program.comparable(c) for c in runs[n]["commands"]] ==
                [program.comparable(c) for c in runs[n]["list_run"].commands] for n in runs}
    resident_ok = {n: runs[n]["list_run"] is not None and
                   program.resident_image(archive, n) == runs[n]["list_run"].resident for n in runs}
    doc.table(["Check", "fViT-6", "fViT-3"], [
        ["every launch's words, in order (trace)", runs[6]["check"].ok, runs[3]["check"].ok],
        ["command list = the deployed list's bytes (`lists.txt`, every field)", lists_ok[6], lists_ok[3]],
        ["store image = the deployed `resident.bin`", resident_ok[6], resident_ok[3]],
    ], align="lll")
    doc.para("""
The command-list check decodes the 16-byte commands the deployed C++ list builder recorded in the 26 October session
(`sim_runs/x2tokf_p{6,3}/lists.txt` of the tokeniser results folder; its `programs.txt` is byte-identical to the
trace's kernels) and compares every FETCH.CHIP (base, row stride, step, rows, watermark), every LAUNCH (resolved
through that session's kernel cache to its words), every SPILL.CHIP address, the UNLOAD.DRAM and END. The store
check compares every byte of the resident weight / bias / norm / constant frames.""")
    doc.section("Functional check against the model's test vectors", level=3)
    doc.para("""
The readable command list was executed in the Python functional simulator (`simulate.py`): FETCH.CHIP gathers
frames from a store image, LAUNCH runs the KernelBuilder kernels, SPILL.CHIP writes the capture memory back. The
simulator's own Type-2 model is an exploration model (one value per PE, no packed words), so the MAC-lane
instructions run on a small model of the RTL semantics (`simulate.LaneModel`, after the C++ host simulator). After
each stage the PE memory was compared with the archive's stored intermediates (`tv.*`, which the C++ reference
`tinystt_reference.hpp` reproduces, `make -C software/fvit/reference check`), crop 16:""")
    for n in (6, 3):
        ch = checks[n]
        bad = sum(c.mismatches for c in ch)
        doc.para(f"fViT-{n}: {len(ch)} stage checks, {sum(c.values for c in ch):,} values, **{bad} mismatches**.")
    doc.table(["Stage", "Pass", "Test vector", "Values", "Mismatches"],
              [[c.stage, c.pass_no or "", f"`tv.{c.reference}`", c.values, c.mismatches]
               for c in checks[6] if c.pass_no in (0, 1)], align="lrlrr")
    doc.para("(Passes 2..6 have the same 14 checks each, all with 0 mismatches; listed in the test output.)"
             if all(c.mismatches == 0 for c in checks[6]) else "Some checks of passes 2..6 differ; see the test.")
    if all_crops:
        doc.para("Latents of all 16 test crops: " + "; ".join(
            f"fViT-{n}: {b} mismatches in {v:,} values" for n, (b, v) in sorted(all_crops.items(), reverse=True))
                 + f" (functional runs took {sim_seconds:.0f} s).")
    doc.section("Modelled cycles and the board", level=3)
    doc.table(["", "fViT-6", "fViT-3"], [
        ["modelled command cycles (sum over launches)", total6, total3],
        ["at 200 MHz", f"{total6 / CLOCK_HZ * 1e3:.3f} ms", f"{total3 / CLOCK_HZ * 1e3:.3f} ms"],
        ["measured on the KV260, median per output", f"{board[6]:.3f} ms", f"{board[3]:.3f} ms"],
        ["measured / modelled", f"{board[6] / (total6 / CLOCK_HZ * 1e3):.3f}",
         f"{board[3] / (total3 / CLOCK_HZ * 1e3):.3f}"]], align="lrr")
    doc.para(f"""
Board source: {board_source}. The two are different kinds of evidence and are not merged. The board interval
includes what the per-launch model does not: the host's split of the crop and its three LOAD.DRAM transfers (the
first fetches wait on their watermarks), one queue seam per launch, the fetch engine and spill drains where they do
not overlap the array, the UNLOAD.DRAM and RX DMA, and the latent unpack.""")
    doc.section("What is not proven", level=3)
    doc.bullets([
        "The host program (colour-plane split, LOAD.DRAM, RX arm and unpack, the untimed set-up) is described, not "
        "checked; only the set-up kernels are checked against the deployed kernel cache.",
        "Timing beyond the per-launch model: watermark waits, seams, fetch and spill overlap. The model reproduces "
        "the recorded RTL command cycles of every launch (`software/common/readable` self-test); the board time is "
        "quoted, not derived.",
        "The functional check runs Type-1 instructions in the repository's Python simulator and the MAC lanes in "
        "`simulate.LaneModel` (written for this report from the host simulator's model); neither is the RTL. Crop 16 "
        "is checked stage by stage, the other crops by their latent.",
        "The instruction-memory placement of the kernels (LAUNCH start / end addresses) is taken from the deployed "
        "session's kernel cache: it depends on the order in which the deployed program first built its kernels, "
        "including the check-mode kernels that the production list never launches.",
    ])

    # Findings
    doc.section("Findings for the reviewer")
    doc.bullets(_findings(archive, runs, classes, total6, useful_total, slots, mac_total, converted_words, n_repl,
                          n_import, rows6, commands6))

    # 8
    doc.section("8. Provenance")
    report.provenance(doc, trace_name=TRACES[6], commands=[
        "software/fvit/reference/fetch_archive.sh",
        "PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/fvit/readable",
        "PYTHONPATH=simulation:software/common .venv/bin/python software/fvit/readable/make_report.py",
    ])
    doc.table(["Item", "Value"], [
        ["fViT-3 trace SHA-256", f"`{paths.sha256(paths.trace_path(TRACES[3]))}`"],
        ["Model archive SHA-256", f"`{model.ARCHIVE_SHA256}`"],
        ["Deployed list / store session", f"`{program.DEPLOYED_SESSION.relative_to(paths.REPO)}`"],
    ], align="ll")
    path = doc.write(out / "REPORT.md")
    print(f"wrote {path}")
    return 0


def _useful(n_passes: int) -> dict[str, int]:
    """Useful int8 MACs per output and stage (the per-pass stages n_passes times)."""
    return {s: v * TOKENS * (n_passes if s not in ("embed", "latent") else 1) for s, v in USEFUL_MACS_PER_TOKEN.items()}


def _useful_total(n_passes: int) -> int:
    return sum(_useful(n_passes).values())


def _class_definition(name: str) -> str:
    return {
        "MAC lanes": "START, MAC, SCALE_CLIP",
        "weight streaming": "LDG.TILE in the dense-layer stages (weights and biases)",
        "key / value streaming": "LDG.TILE of the parked K and V strips",
        "word / bit-plane conversion": "IMPORT, EXPORT, IMPORT.REPL.SEL",
        "bit-serial arithmetic": "ADD, SUB, logic (and their immediate forms)",
        "everything else": "copies, NEWS, predication, frame LDG / STG, REPEAT, BCAST.SELECT, launch and fence",
    }[name]


def _stage_text(stage: str) -> str:
    return {
        "tokenise": "Kernels: 15 frame loads (8 LDGs each) and `tokenise` (`tokeniser.py`): XOR 128, box filter, "
                    "four routes by masked translating copies. The fetch engine does the 2 x 2 phase split and the "
                    "fovea crop with strided FETCH.CHIP, so the kernel never moves fovea pixels.",
        "embed": "The packers make 108 activation words (36 per colour slot); the 128-input stream's words 108..127 "
                 "carry zero weights, so whatever those activation words hold adds nothing. Then 29 weight frames "
                 "and `embed_post` (x0 = add_requant(embedding, extra)).",
        "inject": "One add_requant of two 2-slot values in 24-bit arithmetic (`bitserial.add_requant`).",
        "norm1": "`load_norm` brings 64 patch-uniform planes (gain, offset) from one tile frame; `norm` is the "
                 "predicated shift-and-add multiply; the packer turns t1 into 72 activation words.",
        "norm2": "As norm1, with the pass's second norm.",
        "qkv": "49 weight frames through 9 distinct body kernels (period 9 = 10 groups) and 6 period kernels. "
               "Frames 31 and 34 use body variants with K frame 1 / 2's STGs placed among the MACs "
               "(`isa.place_stores`, a one-word MAC REPEAT split where an STG falls due).",
        "qkv_post": "`post_k` (in the middle of the qkv stream) and `post_qv`: EXPORT 18 words, an (8 + sh)-bit "
                    "rounding shift, IMPORT; for q and k four masked NEWS moves build the duplicated quad-1 words.",
        "attn.scores": "Per key row: 3 strips (K words 0..7, 8..15, 16..23 of the 10 keys), 3 `load_keys`, then "
                       "`scores`: 20 x (START, 12 MACs, SCALE_CLIP), unrolled. Rows 1..3 carry the STGs of V frames "
                       "0..2.",
        "attn.relu": "23 chunks: EXPORT 9 words, predicated clear of the negatives, (pass 1) unsigned rounding add "
                     "and shift, IMPORT back.",
        "attn.pv": "Per group of 6 output words: 10 value strips and 10 `load_values`, then `pv`: 6 x (START, a "
                   "REPEAT of 100 MACs with strides 1 / 6, SCALE_CLIP).",
        "apply": "Two EXPORTs into t1 (in the two-dim channel order; proj's columns are permuted to match), then "
                 "the packer.",
        "proj": "17 weight frames, then `residual` (EXPORT and add_requant into x).",
        "ff1": "33 weight frames (144 outputs), then `ff1_post` (4 EXPORTs, ReLU and rounding shift) and the "
               "144-word packer.",
        "ff2": "33 weight frames of the 144-input stream (period 9 = 5 groups), then `residual`.",
        "latent": "x copied to t1, the packer, 4 weight frames, one EXPORT, the STG kernel and the UNLOAD.DRAM of "
                  "the frame that holds the latent in PEs 0..15 of each patch.",
    }[stage]


def _findings(archive, runs, classes, total6, useful_total, slots, mac_total, converted_words, n_repl, n_import,
              rows6, commands6) -> list[str]:
    w_ab = sum(archive[f"{b}.{n}.w"].size for b in "AB" for n in ("qkv", "proj", "ff1", "ff2"))
    w_all = w_ab + archive["embed.w"].size + archive["latent.w"].size
    biases = sum(v.size for k, v in archive.items() if k.endswith(".bw"))
    norms = sum(v.size for k, v in archive.items() if k.endswith(".g") or (k.endswith(".b") and "norm" in k))
    params = w_all + biases + norms + archive["extra"].size
    c6, c3 = classes[6], classes[3]
    t3 = sum(c3.values())
    weight_like = c6["weight streaming"] + c6["key / value streaming"]
    stale = _stale_cycles(commands6, rows6)
    ldg_tile = sum(dict(r.cost.by_mnemonic).get("LDG.TILE", 0) for r in rows6)
    board, _ = board_ms()
    gap = {n: board[n] * 1e-3 * CLOCK_HZ - sum(r.cost.command_cycles for r in runs[n]["rows"]) for n in runs}
    return [
        f"**\"102,992 int8 weights in two sets\" (marked \"verify\" in the paper) does not match the archive.** The "
        f"matrix weights are {w_all:,} int8 (embedding {archive['embed.w'].size:,}, set A "
        f"{w_ab // 2:,}, set B {w_ab // 2:,}, latent {archive['latent.w'].size:,}); sets A and B alone are "
        f"{w_ab:,}. With the {biases:,} int8 biases, the {norms:,} norm gains and offsets and the "
        f"{archive['extra'].size:,} per-token constants the archive holds {params:,} parameters; 102,992 exceeds "
        f"that by {102_992 - params:,}, which equals the bias count ({biases:,}): the biases may have been counted "
        "twice.",
        f"**\"A 1.6 KB latent goes to the host\"** is the latent's size ({TOKENS} x {LATENT} = {TOKENS * LATENT:,} B), "
        f"but the array sends a whole {layout.FRAME_BYTES:,}-byte frame (one UNLOAD.DRAM of the capture memory; "
        "the latent sits in PEs 0..15 of each patch) and the host unpacks it.",
        f"**Cycle shares.** Modelled here (fViT-6, waits attributed to their instruction): MAC lanes "
        f"{pct(c6['MAC lanes'], total6)}, weight streaming {pct(c6['weight streaming'], total6)} plus keys / values "
        f"{pct(c6['key / value streaming'], total6)} (together {pct(weight_like, total6)}; every LDG.TILE, norms "
        f"included, {pct(ldg_tile, total6)}), conversion {pct(c6['word / bit-plane conversion'], total6)}, "
        f"bit-serial arithmetic {pct(c6['bit-serial arithmetic'], total6)}, everything else "
        f"{pct(c6['everything else'], total6)}. The paper's 30 %, 36 %, 22 % and 3 % agree if \"streaming weights\" "
        "includes the parked keys and values (the 36 % is `T2_AREA.md`'s every-LDG.TILE share of the x2 build, "
        "116,862 / 326,882 = 35.8 %). The paper gives the conversion share as 22 % in the fViT paragraph and 23 % "
        "in the MAC-lane paragraph; both are the same 73,806 cycles, over the x2tokf (22.4 %) and the x2 build "
        f"(22.6 %). fViT-3: {pct(c3['MAC lanes'], t3)} / "
        f"{pct(c3['weight streaming'] + c3['key / value streaming'], t3)} / "
        f"{pct(c3['word / bit-plane conversion'], t3)} / {pct(c3['bit-serial arithmetic'], t3)}.",
        f"**Board against model.** The board time exceeds the modelled command cycles by "
        f"{gap[6]:,.0f} cycles at 6 passes and {gap[3]:,.0f} at 3 (at 200 MHz): nearly the same, so the "
        "difference is a per-output overhead (the crop's LOAD.DRAM and the tokeniser's wait for it, seams, the "
        "read-back and unpack), not per-pass work. The paper's statement that the matrix products all run on the "
        "MAC lanes holds: the only bit-serial multiplies are the norms' per-channel gains (elementwise).",
        f"**\"105 useful MACs per cycle\"** is the x2 build (34.4 M MACs / 326,882 cycles incl. seams, "
        f"`hardware/asic/cereals_v1_lp45/notes/T2_AREA.md`). For the measured x2tokf build it is "
        f"{useful_total / total6:.1f} per modelled command cycle ({useful_total:,} / {total6:,}; the tokeniser adds "
        f"cycles but no MACs). The lane slots issued are {slots:,} ({mac_total:,} MAC instructions x 400), so "
        f"{pct(useful_total, slots)} of the slots do useful work.",
        f"**\"Each converted activation word is reused by about 23 MACs\"** holds: {mac_total:,} MAC instructions "
        f"per {converted_words:,} corner-turned words ({n_repl:,} IMPORT.REPL.SEL + 9 x {n_import} IMPORT) = "
        f"{mac_total / converted_words:.1f}. It counts MAC *instructions* (each 400 lane MACs), and both counts "
        "include the attention (its MACs, and the dense IMPORTs of q, k, v and P words), not only activation words.",
        "**Wasted but harmless MACs, kept for word identity.** The first body kernel of every dense layer also runs "
        "the MACs of the last staging buffer (left over from the previous layer); the results are overwritten "
        f"before they are filed. Modelled cost: {stale:,} cycles per fViT-6 output ({pct(stale, total6)}). The "
        "embedding streams 128 inputs for 108 real ones (zero weights), and the scores' quad 1 computes heads 4 and "
        "5 twice.",
        "**The K words are parked later than needed.** The frame at which `post_k` runs is derived from 24 k groups "
        "(the count of the ablation without the on-array duplication), so it waits one stream period (9 frames) "
        "longer than the 18 k groups need. It costs no cycles here (the work only moves within the qkv stream).",
        "**The spill areas depend on the number of passes.** Pass i parks K / V in area (P + i) mod 2, because the "
        "deployed counter also counted the passes of the stage-by-stage check run that precedes the production "
        "list. Harmless (both areas are free), but the 6- and 3-pass lists differ in more than their length.",
        "**IMPORT and EXPORT are 81 / 80 cycles on the v1 image, not 17** (corner-turn style 1). The paper's ISA "
        "table and Type-2 text say 17; only IMPORT.REPL(.SEL) costs 17. With 17 cycles the model would be "
        f"{_cycles_at_17(rows6):,} cycles lower per fViT-6 output.",
        "**Other paper text in the MAC-lane paragraph** (not computed here): bit-serial MAC cost is given as 160 "
        "cycles in one place and 176 in another; \"fully bit-serial execution (T = 4)\" should read T = 0; \"instead "
        "of X %\" is a placeholder.",
    ]


def _stale_cycles(commands6, rows6) -> int:
    """Cycles of the MAC section (Type-2 and REPEAT words) of the first body of every layer, which works on a stale
    staging buffer."""
    total, after_period0 = 0, False
    for c, r in zip([c for c in commands6 if isinstance(c, program.Launch)], rows6, strict=True):
        if c.kernel.startswith("period[") and c.kernel.endswith(",c=0]"):
            after_period0 = True
        elif after_period0 and c.kernel.startswith("body["):
            after_period0 = False
            total += sum(cyc for m, cyc in r.cost.by_mnemonic if m.startswith("T2.") or m.startswith("REPEAT"))
    return total


def _cycles_at_17(rows6) -> int:
    return sum(dict(r.cost.count_by_mnemonic).get("T2.IMPORT", 0) * 64 +
               dict(r.cost.count_by_mnemonic).get("T2.EXPORT", 0) * 63 for r in rows6)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
