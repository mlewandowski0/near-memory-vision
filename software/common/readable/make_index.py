"""Write ``build/readable/README.md``: one page that compares the seven readable workloads and links their reports.

    PYTHONPATH=simulation:software/common .venv/bin/python software/common/readable/make_index.py

Every number is computed here from the deployed programs (the recorded traces, or the CNNs' frozen words) with the
same cycle model the reports use; the board times are read from cereals-benchmarks' plotted figure values.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from readable import cost, figures, paths, report, trace


@dataclass(frozen=True)
class Workload:
    title: str
    folder: str               # software/<folder>/readable, build/readable/<report>
    report: str               # report path relative to build/readable/
    deployed: str             # trace name, or a frozen-words JSON relative to the repository
    board_key: str            # figure_values.csv group
    output: str               # what one output is


WORKLOADS = (
    Workload("DIP (feature tracking)", "dip", "dip/REPORT.md", "dip", "DIP", "one 240 × 240 frame"),
    Workload("PixelRNN", "pixelrnn", "pixelrnn/REPORT.md", "pixelrnn", "PixelRNN", "16 frames of 64 × 64"),
    Workload("PyrLK (optical flow)", "pyrlk", "pyrlk/REPORT.md", "pyrlk", "PyrLK", "180 × 180 pair → 60 × 60 field"),
    Workload("GBP-DFF (depth from focus)", "gbp_dff", "gbp_dff/REPORT.md", "gbp", "GBP-DFF",
             "32 × 120 × 120 stack → depth map"),
    Workload("fViT-6", "fvit", "fvit/REPORT.md", "fvit_x2tokf_p6", "fViT-6", "120 × 120 crop → latent, 6 passes"),
    Workload("fViT-3", "fvit", "fvit/REPORT.md", "fvit_x2tokf_p3", "fViT-3", "the same, 3 passes"),
    Workload("MNIST CNN (SCAMP-5's)", "cnns", "cnns/mnist/REPORT.md",
             "software/cnns/readable/deployed/bose2l.json", "MNIST CNN", "one digit"),
    Workload("RETINE CNN", "cnns", "cnns/retine/REPORT.md",
             "software/cnns/readable/deployed/retine.json", "RETINE CNN", "one digit"),
)

FIGURE_VALUES = (paths.REPO / "preprint/cereals-benchmarks/experiments/workloads_section/"
                 "workload_timing_published/figure_values.csv")


def board_ms() -> dict[str, float]:
    """Measured time per output of the FPGA prototype (rows ``LL``), in ms."""
    out = {}
    if not FIGURE_VALUES.exists():
        return out
    for row in csv.DictReader(FIGURE_VALUES.open()):
        if row["bar"] == "LL":
            out[row["group"]] = float(row["ms"]) if row["ms"] else float(row["us"]) / 1000
    return out


def deployed_run(w: Workload) -> trace.DeployedRun:
    if w.deployed.endswith(".json"):
        return trace.load_frozen(paths.REPO / w.deployed)
    return trace.load(paths.trace_path(w.deployed))


def main() -> Path:
    out = paths.BUILD
    out.mkdir(parents=True, exist_ok=True)
    measured = board_ms()
    rows, shares = [], []
    for w in WORKLOADS:
        run = deployed_run(w)
        costs = [cost.kernel_cost(run.words(l)) for l in run.launches]
        cycles = sum(c.command_cycles for c in costs)
        groups = {g: 0 for g in cost.GROUPS}
        for c in costs:
            for g, v in c.by_group().items():
                groups[g] += v
        top = sorted(((v, g) for g, v in groups.items() if v), reverse=True)[:2]
        board = measured.get(w.board_key)
        rows.append([f"[{w.title}]({w.report})", w.output, len(run.launches), len(run.programs), cycles,
                     f"{cycles / cost.V1.clock_hz * 1e6:,.1f}", "–" if board is None else f"{board * 1000:,.1f}",
                     "; ".join(f"{g} {100 * v / cycles:.0f}%" for v, g in top),
                     f"`software/{w.folder}/readable/`"])
        shares.append((w.title, groups))

    fig_path = _share_figure(shares, out / "all_workloads.png")

    doc = report.Report("Readable Cereals v1 workload programs")
    doc.para(
        "Each workload of the paper has a readable Python program (`software/<workload>/readable/`) that rebuilds the "
        "program measured on the KV260 with the public `cereals.KernelBuilder` API, and a report on how it is built: "
        "stages, memory map, where the cycles go. Every readable program is proven identical to the deployed one, "
        "word for word and launch by launch; most also reproduce their reference bit for bit in the Python simulator "
        "(each report's *Evidence* section says exactly what is checked). Shared tools and conventions: "
        "`software/common/readable/README.md`.")
    doc.section("The workloads")
    doc.table(["Workload (report)", "One output", "Launches", "Distinct kernels", "Modelled array cycles",
               "Modelled µs at 200 MHz", "Measured on the board, µs", "Largest instruction groups", "Code"], rows,
              align="llrrrrrll")
    doc.para(
        "*Modelled* cycles are the sum of the launches' command cycles (CMD_EXECUTE → READY) from the RTL-exact v1 "
        "cycle model, without list seams or fetch-engine waits; a report may also quote a list-level figure. "
        "*Measured* is the board's median time per output from input in DRAM to result in host memory "
        f"(`{FIGURE_VALUES.relative_to(paths.REPO)}`), which adds host work and transfers. The two are different "
        "quantities and are never merged.")
    doc.section("Where the cycles go, all workloads")
    doc.figure(fig_path.name, "Share of each workload's modelled array cycles per instruction group")
    doc.section("Checking everything")
    doc.code("software/common/readable/run_all.sh            # every identity and functional test\n"
             "software/common/readable/run_all.sh --reports  # ... and regenerate every report", "bash")
    return doc.write(out / "README.md")


def _share_figure(shares, path: Path) -> Path:
    fig, ax = figures.figure(7.0, 0.9 + 0.32 * len(shares))
    used = [g for g in cost.GROUPS if any(groups[g] for _, groups in shares)]
    for i, (_title, groups) in enumerate(shares):
        total = sum(groups.values())
        left = 0.0
        for g in used:
            share = 100.0 * groups[g] / total
            if share:
                ax.barh([i], [share], left=left, color=figures.GROUP_COLOUR[g], height=0.6,
                        edgecolor=figures.SURFACE, linewidth=1.5)
                if share >= 8:
                    ax.text(left + share / 2, i, f"{share:.0f}", ha="center", va="center", fontsize=6.5,
                            color=figures.TEXT)
                left += share
    ax.set_yticks(range(len(shares)))
    ax.set_yticklabels([t for t, _ in shares], fontsize=8, color=figures.TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the modelled array cycles of one output (%)", fontsize=8, color=figures.TEXT_2)
    ax.set_title("Where each workload's array cycles go", fontsize=9, color=figures.TEXT, loc="left")
    from matplotlib.patches import Patch

    figures.legend_below(ax, [Patch(facecolor=figures.GROUP_COLOUR[g], label=g) for g in used], ncol=3)
    return figures.save(fig, path)


if __name__ == "__main__":
    print(main())
