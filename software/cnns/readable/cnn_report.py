"""The parts of a CNN report that both networks share: board and paper numbers read from their files, the standard
sections and figures, the per-layer cycle table, the PE work maps, and provenance.

Kinds of number are kept apart (``AGENTS.md``, "Keep evidence boundaries explicit"): *modelled* array cycles (the
RTL-exact cycle model, equal to the v1 RTL's count on every launch), *measured* board times (KV260, host wall clock,
cereals-benchmarks ``cnn_workloads``), and *modelled* 45 nm times (``workloads_section``). None is derived from
another here.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import cnn_common  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cnn_common import LAUNCH_PART, Field, Launch  # noqa: E402
from readable import cost, disasm, figures, identity, paths, report  # noqa: E402

CLOCK_HZ = 200e6                      # the KV260 image's array clock
CLOCK_45NM_HZ = 375e6                 # the a2k chip's sign-off clock
SEAM = 1                              # queue seam per launch, measured on the RTL (lltk.SEAM)

CNN_WORKLOADS = cnn_common.EXPERIMENTS / "cnn_workloads" / "results"
FIGURE_VALUES = (cnn_common.EXPERIMENTS / "workloads_section" / "workload_timing_published" / "figure_values.csv")
ASSUMPTIONS = cnn_common.EXPERIMENTS / "workloads_section" / "ASSUMPTIONS.md"
PAPER = cnn_common.REPO / "preprint" / "main.tex"
CHH_RESULTS = cnn_common.EXPERIMENTS / "chip_head_to_head" / "results"


def rel(path: Path) -> str:
    """A path relative to the repository (or to the benchmarks checkout), for citing a source."""
    path = Path(path)
    for base, prefix in ((cnn_common.BENCHMARKS, "cereals-benchmarks/"), (cnn_common.REPO, "")):
        try:
            return prefix + str(path.relative_to(base))
        except ValueError:
            continue
    return str(path)


# ── numbers from files ─────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class BoardNumbers:
    """Measured on the KV260 (median per digit), and the 45 nm model's bar, with their sources."""

    unit_us: float                    # the timed unit, summary.csv (the paper's figure)
    n_outputs: int
    mismatches: int
    session: str
    breakdown_us: dict[str, float]    # pack, input_dma, empty_list, compute_list, unit (breakdown.csv)
    list_bytes: int
    figure_us: float                  # figure_values.csv, bar LL
    system_45nm_us: float             # figure_values.csv, bar LL45 system
    list_waits_45nm: int              # ASSUMPTIONS.md section 5.1
    published: tuple[str, float] | None   # (bar, us) of the published chip


def board_numbers(net: str, label: str) -> BoardNumbers:
    rows = [r for r in csv.DictReader((CNN_WORKLOADS / "summary.csv").open())
            if r["platform"] == "cereals_v1" and r["workload"] == net and r["impl"] == "cereals"]
    assert len(rows) == 1, rows
    s = rows[0]
    parts = {r["part"]: float(r["median_us"]) for r in csv.DictReader((CNN_WORKLOADS / "breakdown.csv").open())
             if r["platform"] == "cereals_v1" and r["workload"] == net}
    fig = {r["bar"]: r for r in csv.DictReader(FIGURE_VALUES.open()) if r["group"] == label}
    published = next(((bar, float(r["us"])) for bar, r in fig.items() if bar.startswith("published") and r["us"]),
                     None)
    m = re.search(rf"^\| {re.escape(label)} \| [\d,]+ \| ([\d,]+) \|", ASSUMPTIONS.read_text(), re.M)
    return BoardNumbers(float(s["median_ms"]) * 1e3, int(s["n_outputs"]), int(s["mismatches"]),
                        s["timing_src"].split("/runs/")[0], parts, int(parts.pop("list_bytes")),
                        float(fig["LL"]["us"]), float(fig["LL45 system"]["us"]),
                        int(m.group(1).replace(",", "")) if m else -1, published)


def paper_cnn_paragraph() -> str:
    """The paper's ``\\paragraph*{CNNs}`` (preprint/main.tex), as text."""
    for line in PAPER.read_text().splitlines():
        if line.startswith(r"\paragraph*{CNNs}"):
            text = re.sub(r"~?\\cite\{[^}]*\}", "", line[len(r"\paragraph*{CNNs}"):])
            text = text.replace(r"\name{}", "Cereals").replace(r"\%", "%").replace("--", "-")
            return text.strip()
    return ""


def published_accuracy(net: str) -> tuple[str, str]:
    for r in csv.DictReader((CHH_RESULTS / "accuracy.csv").open()):
        if r["network"] == net:
            return r["published_accuracy"], r["published_source"].split(";")[0]
    return "", ""


def reference_accuracy(net: str, **kwargs) -> dict[str, float]:
    """Top-1 accuracy of the integer reference (``nets.py``) on the 10,000 MNIST test digits, computed in chunks.
    Keys: ``logits`` (the argmax of the last layer's sums, which Cereals returns) and any extra output."""
    nets, data = cnn_common.benchmarks_module("nets"), cnn_common.benchmarks_module("data")
    images, labels = data.load("test")
    p = cnn_common.weights(net)
    correct: Counter[str] = Counter()
    for lo in range(0, len(images), 500):
        out = nets.FORWARD[net](nets.preprocess(net, images[lo:lo + 500]), p, **kwargs)
        for key in ("logits", "out4"):
            if key in out:
                correct[key] += int(np.sum(nets.predict(out[key]) == labels[lo:lo + 500]))
    return {k: v / len(images) for k, v in correct.items()}


# ── cycle tables ───────────────────────────────────────────────────────────────────────────────────────────────────
def layer_of(part: str) -> str:
    """``"CONV2: add quadrants"`` -> ``"CONV2"``."""
    return part.split(":")[0]


def cycles_by_part(launches: Sequence[Launch]) -> dict[str, int]:
    """Modelled command cycles of one output, by part, in first-appearance order (launch overheads last)."""
    total: dict[str, int] = {}
    for launch in launches:
        for part, c in cnn_common.part_cycles(launch).items():
            total[part] = total.get(part, 0) + c
    launch_part = total.pop(LAUNCH_PART)
    total[LAUNCH_PART] = launch_part
    return total


def cycles_by_layer(by_part: dict[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for part, c in by_part.items():
        out[layer_of(part)] = out.get(layer_of(part), 0) + c
    return out


def total_with_seams(rows: Sequence[cost.LaunchRow]) -> int:
    return sum(r.cost.command_cycles for r in rows) + SEAM * len(rows)


# ── figures ────────────────────────────────────────────────────────────────────────────────────────────────────────
ACTIVE = "#2a78d6"     # sequential blue (step 450 of the reference palette)
IDLE = "#ecebe7"


def work_maps(panels: Sequence[tuple[str, np.ndarray]], path: Path, *, title: str, columns: int = 3) -> Path:
    """Small multiples of the 60 x 60 array, one per layer: the PEs that compute (blue) and the idle PEs (grey).
    Patch boundaries every 6 PEs are drawn as faint lines."""
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2.45 * columns, 2.65 * rows + 0.35), dpi=150)
    fig.patch.set_facecolor(figures.SURFACE)
    cmap = matplotlib.colors.ListedColormap([IDLE, ACTIVE])
    for ax, (name, mask) in zip(np.ravel(axes), panels):
        ax.imshow(np.asarray(mask, dtype=bool), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for k in range(0, cnn_common.SIDE + 1, cnn_common.PATCH):
            ax.axhline(k - 0.5, color=figures.SURFACE, linewidth=0.35)
            ax.axvline(k - 0.5, color=figures.SURFACE, linewidth=0.35)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(figures.GRID)
        ax.set_title(name, fontsize=7, color=figures.TEXT, loc="left")
    for ax in np.ravel(axes)[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=9, color=figures.TEXT, x=0.02, ha="left")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, bbox_inches="tight", facecolor=figures.SURFACE)
    plt.close(fig)
    return path


def output_breakdown(by_group: dict[str, int], path: Path, *, title: str) -> Path:
    """``readable.figures.output_breakdown`` with its legend moved below the axis label.

    The shared version anchors the legend at -0.18 of a 1.5-inch axis, where it covers the x-axis label; this local
    copy differs only in that anchor (suggested as a shared fix)."""
    from matplotlib.patches import Patch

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
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=4, frameon=False,
              fontsize=7.5, labelcolor=figures.TEXT_2)
    return figures._save(fig, path)


def plane_map_fields(fields: Sequence[Field], row_of: dict[str, str] | None = None) -> list[dict]:
    """The ``figures.plane_map`` input: one bar per field, rows from ``Field.row`` (or ``row_of``), in the order the
    rows first appear in ``fields``.

    Fields of a named group (``Field.row``: the 100 CONV2 weights, the 80 FC masks, ...) that are next to each other
    and of the same kind are drawn as one bar, else they would be hairlines."""
    rank: dict[str, int] = {}
    out: list[dict] = []
    for f in fields:
        rank.setdefault((row_of or {}).get(f.name) or f.row or f.name, len(rank))
    for f in sorted(fields, key=lambda f: f.start):
        row = (row_of or {}).get(f.name) or f.row or f.name
        last = out[-1] if out else None
        if (f.row is not None and last is not None and last["row"] == row and last["kind"] == f.kind
                and last["start"] + last["bits"] == f.start):
            last["bits"] += f.bits
            last["count"] += 1
            last["widths"].add(f.bits)
            continue
        out.append(dict(name=f.name, start=f.start, bits=f.bits, kind=f.kind, row=row, count=1, widths={f.bits}))
    for d in out:
        many = d.pop("count")
        widths = d.pop("widths")
        d["label"] = d["name"] if many == 1 else (f"{many} x {min(widths)}" if len(widths) == 1 else f"{many} fields")
    return sorted(out, key=lambda d: rank[d["row"]])


def field_table(doc: report.Report, fields: Sequence[Field]) -> None:
    """One line per field, runs of fields of the same row (16 masks, 80 FC masks, ...) collapsed into one line."""
    lines: list[list] = []
    group: list[Field] = []

    def flush() -> None:
        if not group:
            return
        if len(group) == 1:
            f = group[0]
            lines.append([f"`{f.name}`", f"{f.start}-{f.stop - 1}", f.bits, f.kind, f.meaning])
        else:
            widths = sorted({g.bits for g in group})
            w = str(widths[0]) if len(widths) == 1 else f"{widths[0]}-{widths[-1]}"
            lines.append([f"`{group[0].name}` ... `{group[-1].name}` ({len(group)})",
                          f"{group[0].start}-{group[-1].stop - 1}", w + " each", group[0].kind, group[0].row])
        group.clear()

    for f in sorted(fields, key=lambda f: (f.start, f.name)):
        if group and f.row is not None and f.row == group[-1].row and f.start == group[-1].stop:
            group.append(f)
            continue
        flush()
        group.append(f)
    flush()
    doc.table(["Field", "Planes", "Bits", "Kind", "Holds"], lines, align="lrrll")


# ── sections shared by both reports ────────────────────────────────────────────────────────────────────────────────
def cycles_section(doc: report.Report, out: Path, launches: Sequence[Launch], title: str) -> list[cost.LaunchRow]:
    """Section 5: where the cycles go (the standard figures and tables, plus cycles per layer part)."""
    rows = cost.cost_launches([(ln.stage, ln.name, ln.words) for ln in launches])
    stage_rows = cost.table_by_stage(rows)
    by_group = {g: sum(r[g] for r in stage_rows) for g in cost.GROUPS}
    totals = cost.totals_by_mnemonic(rows)
    command = sum(r.cost.command_cycles for r in rows)
    doc.section("5. Where the cycles go")
    doc.para(f"Modelled array cycles of one inference: **{command:,}** command cycles (CMD_EXECUTE to READY, summed "
             f"over the {len(rows)} launches), plus one queue seam per launch: **{total_with_seams(rows):,}** cycles, "
             f"{total_with_seams(rows) / CLOCK_HZ * 1e6:.2f} µs at 200 MHz. The model equals the v1 RTL's count on "
             f"every launch (section 7). These are array cycles only: the host's packing, DMA and list handling are "
             f"not in them.")
    output_breakdown(by_group, out / "output_breakdown.png", title=f"{title}: one inference by group")
    doc.figure("output_breakdown.png", "Share of one inference's array cycles per instruction group")
    report.group_table(doc, by_group)
    figures.stage_breakdown(stage_rows, out / "stage_breakdown.png", title=f"{title}: array cycles per stage")
    doc.figure("stage_breakdown.png", "Array cycles per stage, split by instruction group")
    report.stage_table(doc, stage_rows)

    by_part = cycles_by_part(launches)
    assert sum(by_part.values()) == command
    figures.bars(list(by_part), list(by_part.values()), out / "layer_cycles.png",
                 title=f"{title}: array cycles per layer part", xlabel="array cycles per inference")
    doc.para("Cycles per layer part: each instruction is tagged with the part of the network it belongs to "
             "(`with draft.part(...)` in the kernels), and charged its issue cycles and the waits before it. "
             f"`{LAUNCH_PART}` is each launch's first SETP, launch edge and completion fence (the fence after an "
             "STG or a REDUCE waits for the capture or the reduction to drain).")
    doc.figure("layer_cycles.png", "Array cycles per layer part (one inference)")
    by_layer = cycles_by_layer(by_part)
    doc.table(["Layer part", "Cycles", "Share"],
              [[p, c, f"{100 * c / command:.1f}%"] for p, c in by_part.items()] + [["**total**", command, "100%"]],
              align="lrr")
    doc.table(["Layer", "Cycles", "Share"], [[k, c, f"{100 * c / command:.1f}%"] for k, c in by_layer.items()],
              align="lrr")
    figures.top_instructions(totals, out / "top_instructions.png", title=f"{title}: the instructions that take "
                             "the cycles")
    doc.figure("top_instructions.png", "Instructions with the most cycles in one inference")
    report.mnemonic_table(doc, totals)
    return rows


def type2_and_special(rows: Sequence[cost.LaunchRow]) -> dict[str, int]:
    """Dynamic counts of the instruction classes the paper's 'only Type-1' claim is about."""
    counts: Counter[str] = Counter()
    for r in rows:
        counts.update(dict(r.cost.count_by_mnemonic))
    return dict(counts)


def stage_detail(doc: report.Report, launches: Sequence[Launch], purposes: dict[str, str], lines: int = 28,
                 also: dict[str, Sequence[str]] | None = None) -> None:
    """Section 6: per stage, its kernels with words and cycles, its parts, and a disassembly excerpt of the most
    expensive kernel, starting at its most expensive part (and at the parts named in ``also``)."""
    doc.section("6. Each stage in detail")
    stages: list[str] = []
    for ln in launches:
        if ln.stage not in stages:
            stages.append(ln.stage)
    for stage in stages:
        ls = [ln for ln in launches if ln.stage == stage]
        doc.section(stage, level=3)
        doc.para(purposes.get(stage, ""))
        doc.table(["Kernel", "Words", "Cycles", "Parts (cycles)"],
                  [[f"`{ln.name}`", len(ln.words), cost.kernel_cost(ln.words).command_cycles,
                    "; ".join(f"{p} {c:,}" for p, c in cnn_common.part_cycles(ln).most_common())] for ln in ls],
                  align="lrrl")
        big = max(ls, key=lambda ln: cost.kernel_cost(ln.words).command_cycles)
        part = next((p for p, _ in cnn_common.part_cycles(big).most_common() if p != LAUNCH_PART), LAUNCH_PART)
        start = big.parts.index(part)
        doc.para(f"Excerpt of `{big.name}` from pc {start}, the first instruction of its most expensive part "
                 f"(*{part}*):")
        doc.code(disasm.listing(big.words, start=start, count=lines))
        for extra in (also or {}).get(stage, ()):
            start = big.parts.index(extra)
            doc.para(f"Excerpt of `{big.name}` from pc {start}, the first instruction of *{extra}*:")
            doc.code(disasm.listing(big.words, start=start, count=lines))


def command_list_table(doc: report.Report, cmds: Sequence[tuple[str, str]]) -> None:
    doc.table(["#", "Command", "What it does"], [[i, c, w] for i, (c, w) in enumerate(cmds)], align="rll")


def evidence_section(doc: report.Report, net: str, label: str, program, rows: Sequence[cost.LaunchRow],
                     check: cnn_common.FunctionalCheck, board: BoardNumbers) -> None:
    """Section 7: identity, frozen hashes, RTL cycles, the functional check, and modelled against measured time."""
    record = cnn_common.load_deployed(net)
    result = identity.check_launches(program.readable_launches(), cnn_common.deployed_run(net))
    result.raise_if_failed()
    doc.section("7. Evidence")
    doc.section("Word identity with the measured program", level=3)
    doc.para(f"`test_identity.py` compares every launch, word for word, with the measured bundle's words "
             f"(`software/cnns/readable/deployed/{net}.json`, written by `deployed/export_deployed.py` from "
             f"cereals-benchmarks `{record['source'].split(' ', 1)[1]}`, which refuses to write unless the words "
             "reproduce both recorded hashes below).")
    doc.raw(result.markdown())
    words = [w for ln in program.launches for w in ln.words]
    doc.table(["Check", "Readable program", "Recorded", "Where recorded"], [
        ["program.bin SHA-256 (all launches)", f"`{cnn_common.words_sha256(words)[:16]}...`",
         f"`{record['program_sha256'][:16]}...`", f"cereals-benchmarks `{record['program_sha256_recorded_in']}`"],
        ["resident.bin SHA-256", f"`{cnn_common.resident_bin_sha256(program.resident)[:16]}...`",
         f"`{record['resident_bin_sha256'][:16]}...`", "regenerated by `export_deployed.py` (same generator)"],
        ["resident planes", len(program.resident), record["resident_planes"], "bundle"],
    ], align="llll")
    doc.section("Cycles: model and RTL", level=3)
    doc.table(["#", "Kernel", "Words", "Model cycles", "RTL cycles", "Launch SHA-256 (recorded)"],
              [[r.index, f"`{r.kernel}`", r.cost.words, r.cost.command_cycles, d["cycles_rtl"],
                f"`{d['sha256'][:12]}...`"] for r, d in zip(rows, record["launches"])], align="rlrrrl")
    doc.para(f"RTL cycles: cereals-benchmarks `{record['launch_sha256_recorded_in']}` (Verilator, release "
             "defines, 60 x 60). Every launch's modelled command cycles equal them.")
    doc.section("Functional check", level=3)
    vals = ", ".join(f"{k} {v:,}" for k, v in check.values_checked.items())
    doc.para(f"The readable program run in the hardware repository's Python functional simulator on the first "
             f"{check.digits:,} MNIST test digits, one after another on one array without a reset: values compared "
             f"with chip_head_to_head's NumPy integer reference ({vals}); digits with any mismatch: "
             f"**{sum(check.mismatched_digits.values())}**; correct classes {check.correct} of {check.digits}. Since "
             "the words are identical, chip_head_to_head's own check of the measured program (all 10,000 digits, "
             "`results/verification.csv`) and the board's (below) apply to it unchanged.")
    doc.section("Modelled array time and measured board time", level=3)
    compute = [r for r, ln in zip(rows, program.launches) if not ln.frame and not ln.unload]
    compute_cycles = total_with_seams(compute)
    b = board.breakdown_us
    doc.table(["Quantity", "Value", "Kind", "Source"], [
        ["Array cycles per inference (command + 1 seam per launch)", f"{total_with_seams(rows):,} cycles",
         "modelled (= RTL per launch)", "this report"],
        ["the same at 200 MHz", f"{total_with_seams(rows) / CLOCK_HZ * 1e6:.2f} µs", "modelled", "this report"],
        ["Compute launches only (no LDG, STG)", f"{compute_cycles:,} cycles = "
         f"{compute_cycles / CLOCK_HZ * 1e6:.2f} µs", "modelled", "this report"],
        ["Compute launches only, list start to list wait, on the board", f"{b['compute_list']:.3f} µs",
         "measured (median)", f"`{rel(CNN_WORKLOADS / 'breakdown.csv')}`"],
        ["A list holding only END, on the board", f"{b['empty_list']:.2f} µs", "measured (median)",
         f"`{rel(CNN_WORKLOADS / 'breakdown.csv')}`"],
        ["Pack the digit / input DMA, on the board", f"{b['pack']:.2f} / {b['input_dma']:.2f} µs",
         "measured (median)", f"`{rel(CNN_WORKLOADS / 'breakdown.csv')}`"],
        ["Whole timed unit (digit in host memory to logits in host memory), breakdown pass",
         f"{b['unit']:.2f} µs", "measured (median)", f"`{rel(CNN_WORKLOADS / 'breakdown.csv')}`"],
        ["**Whole timed unit, timing windows (the paper's figure)**", f"**{board.unit_us:.3f} µs**",
         f"measured (median of {board.n_outputs:,} outputs, {board.mismatches} mismatches)",
         f"`{rel(CNN_WORKLOADS / 'summary.csv')}`, session `{board.session}`"],
        ["Paper figure bar 'LL'", f"{board.figure_us:.3f} µs", "measured", f"`{rel(FIGURE_VALUES)}`"],
        ["45 nm system bar (a2k at 375 MHz, sensor and Arm host)", f"{board.system_45nm_us:.3f} µs",
         f"modelled: ({total_with_seams(rows):,} + {board.list_waits_45nm} assumed list-wait cycles) / 375 MHz "
         f"= {(total_with_seams(rows) + board.list_waits_45nm) / CLOCK_45NM_HZ * 1e6:.2f} µs, plus host",
         f"`{rel(FIGURE_VALUES)}`, `{rel(ASSUMPTIONS)}` 5.1"],
    ], align="lrll")
    doc.para("The modelled compute launches plus the measured cost of an empty list "
             f"({compute_cycles / CLOCK_HZ * 1e6:.2f} + {b['empty_list']:.2f} µs) can be set beside the measured "
             f"compute list ({b['compute_list']:.3f} µs); the two are different kinds of number and are not merged. "
             "The rest of the board's time per digit is the host's packing and DMA, the FETCH.CHIP of the frame, "
             "the LDG and STG launches, the two UNLOAD.DRAMs and the 32-byte receive.")


def provenance_section(doc: report.Report, net: str, commands: Sequence[str]) -> None:
    record = cnn_common.load_deployed(net)
    deployed = cnn_common.DEPLOYED_DIR / f"{net}.json"
    weights_file = cnn_common.EXPERIMENTS / "chip_head_to_head" / "weights" / f"{net}.npz"
    doc.section("9. Provenance")
    doc.table(["Item", "Value"], [
        ["Repository commit", f"`{paths.git_head()}`"],
        ["Measured program (frozen words)", f"`{rel(deployed)}`, SHA-256 `{paths.sha256(deployed)[:16]}...`"],
        ["Generated from", f"cereals-benchmarks commit `{record['benchmarks_commit'][:10]}`"
                           + (" (sources unchanged)" if not record["benchmarks_changes_in_sources"] else
                              " (**sources had local changes**)")],
        ["Weights", f"`{rel(weights_file)}`, SHA-256 `{paths.sha256(weights_file)[:16]}...`"],
        ["Cycle model", "`cereals.timing` at `FabricConfig.cereals_v1()`, IMPORT 81 / EXPORT 80 (v1 corner turn; "
                        "no Type-2 here, so it does not matter)"],
    ], align="ll")
    doc.para("Regenerate:")
    doc.code("\n".join(commands), "bash")
