"""The standard figures of a per-workload report, in one style.

Every report draws the same five figures, so workloads can be compared at a glance:

``output_breakdown``   one horizontal bar: the share of an output's array cycles in each instruction group;
``stage_breakdown``    one bar per program stage, cycles split by instruction group (where the time goes);
``launch_timeline``    every launch of one output on a cycle axis, coloured by stage (the program's shape);
``top_instructions``   the mnemonics that take the most cycles, coloured by their group;
``plane_map``          the PE memory map: which bit planes hold which value, persistent or transient.

Style (the repository's dataviz rules): the eight instruction groups take the eight categorical slots of the reference
palette in a fixed order, and "launch, fence and control" is neutral grey, so a colour means the same group in every
figure of every report. Thin bars with a 2 px surface gap between stacked segments, a recessive grid, a legend
whenever there are two or more series, and the numbers are always also in a table of the report (the figures are
static PNGs, so the table is the accessible view).
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .cost import GROUPS, LaunchRow  # noqa: E402

# ── palette (reference instance, light mode) ──────────────────────────────────────────────────────────────────────
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#a3a29c"
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

#: Colour of each instruction group; fixed for every report.
GROUP_COLOUR: dict[str, str] = {g: CATEGORICAL[i] for i, g in enumerate(GROUPS[:8])}
GROUP_COLOUR["launch, fence and control"] = NEUTRAL


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _figure(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    return fig, ax


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def _legend_below(ax, handles, *, ncol: int, inches: float = 0.42) -> None:
    """A legend a fixed distance (in inches) below the axes, so it clears the x-axis label at any figure height."""
    height = ax.get_position().height * ax.figure.get_figheight()
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -inches / height), ncol=ncol,
              frameon=False, fontsize=7.5, labelcolor=TEXT_2)


def _group_legend(ax, groups: Sequence[str], *, ncol: int = 3) -> None:
    handles = [Patch(facecolor=GROUP_COLOUR[g], edgecolor="none", label=g) for g in groups]
    _legend_below(ax, handles, ncol=ncol)


def _used_groups(rows: Sequence[Mapping[str, float]]) -> list[str]:
    return [g for g in GROUPS if any(r.get(g, 0) for r in rows)]


# ── 1. one output, by group ───────────────────────────────────────────────────────────────────────────────────────
def output_breakdown(by_group: Mapping[str, float], path: Path, *, title: str) -> Path:
    """A single 100 % bar: the share of one output's array cycles per instruction group."""
    total = sum(by_group.values())
    groups = [g for g in GROUPS if by_group.get(g, 0)]
    fig, ax = _figure(7.0, 1.9)
    left = 0.0
    for g in groups:
        share = 100.0 * by_group[g] / total
        ax.barh([0], [share], left=left, color=GROUP_COLOUR[g], height=0.5, edgecolor=SURFACE, linewidth=2)
        if share >= 6:
            ax.text(left + share / 2, 0, f"{share:.0f}%", ha="center", va="center", fontsize=7.5, color=TEXT)
        left += share
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("share of the array cycles of one output (%)", fontsize=8, color=TEXT_2)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    _group_legend(ax, groups, ncol=4)
    return _save(fig, path)


# ── 2. by stage ───────────────────────────────────────────────────────────────────────────────────────────────────
def stage_breakdown(stage_rows: Sequence[Mapping], path: Path, *, title: str, unit_cycles: bool = True) -> Path:
    """One horizontal bar per stage (``cost.table_by_stage`` rows), length = cycles, split by group."""
    groups = _used_groups(stage_rows)
    n = len(stage_rows)
    fig, ax = _figure(7.0, 0.9 + 0.32 * n)
    for i, row in enumerate(stage_rows):
        left = 0
        for g in groups:
            c = row.get(g, 0)
            if c:
                ax.barh([i], [c], left=left, color=GROUP_COLOUR[g], height=0.6, edgecolor=SURFACE, linewidth=1.5)
                left += c
        ax.text(left, i, f"  {row['cycles']:,}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["stage"] for r in stage_rows], fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("array cycles per output (200 MHz on the KV260: 200 cycles = 1 µs)", fontsize=8, color=TEXT_2)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    xmax = max(r["cycles"] for r in stage_rows)
    ax.set_xlim(0, xmax * 1.15)
    _group_legend(ax, groups)
    return _save(fig, path)


# ── 3. launch timeline ────────────────────────────────────────────────────────────────────────────────────────────
def launch_timeline(rows: Sequence[LaunchRow], path: Path, *, title: str) -> Path:
    """Every launch of one output, end to end on a cycle axis; one lane per stage, so the program's shape shows."""
    stages: list[str] = []
    for r in rows:
        if r.stage not in stages:
            stages.append(r.stage)
    # One colour: the lane already names the stage, and the group colours must keep their single meaning.
    fig, ax = _figure(7.0, 0.8 + 0.28 * len(stages))
    t = 0
    for r in rows:
        lane = stages.index(r.stage)
        ax.barh([lane], [r.cost.command_cycles], left=t, color=TEXT_2, height=0.62, edgecolor=SURFACE,
                linewidth=0.4)
        t += r.cost.command_cycles
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels(stages, fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, t)
    ax.set_xlabel(f"cycle within one output ({len(rows)} launches, {t:,} cycles)", fontsize=8, color=TEXT_2)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    return _save(fig, path)


# ── 4. top instructions ───────────────────────────────────────────────────────────────────────────────────────────
def top_instructions(totals: Sequence[tuple[str, int, int]], path: Path, *, title: str, n: int = 12) -> Path:
    """The ``n`` mnemonics with the most cycles (``cost.totals_by_mnemonic``), coloured by group."""
    from .cost import group_of

    totals = [t for t in totals if t[1] > 0][:n]
    total_all = sum(t[1] for t in totals) or 1
    fig, ax = _figure(7.0, 0.7 + 0.25 * len(totals))
    for i, (mnem, cycles, _count) in enumerate(totals):
        ax.barh([i], [cycles], color=GROUP_COLOUR[group_of(mnem)], height=0.6)
        ax.text(cycles, i, f"  {cycles:,}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(range(len(totals)))
    ax.set_yticklabels([t[0] for t in totals], fontsize=8, color=TEXT, family="monospace")
    ax.invert_yaxis()
    ax.set_xlim(0, max(t[1] for t in totals) * 1.18)
    ax.set_xlabel("array cycles per output", fontsize=8, color=TEXT_2)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    used = []
    for mnem, _c, _k in totals:
        g = group_of(mnem)
        if g not in used:
            used.append(g)
    _group_legend(ax, [g for g in GROUPS if g in used])
    del total_all
    return _save(fig, path)


# ── 5. plane map ──────────────────────────────────────────────────────────────────────────────────────────────────
#: Kinds of memory field, and their colour in the plane map.
FIELD_KINDS = {
    "persistent": CATEGORICAL[0],   # kept from one output to the next (state, previous frame, ...)
    "input": CATEGORICAL[2],        # written by LDG from the input frame
    "output": CATEGORICAL[1],       # read out by STG
    "constant": CATEGORICAL[6],     # weights, masks, constants loaded once
    "transient": NEUTRAL,           # scratch, re-used stage by stage
}


def plane_map(fields: Sequence[Mapping], path: Path, *, title: str, planes: int | None = None) -> Path:
    """The PE memory layout.

    ``fields``: dicts with ``name``, ``start`` (first plane), ``bits`` (planes), ``kind`` (a ``FIELD_KINDS`` key),
    and optional ``row`` (fields that share a row are drawn on one line, e.g. scratch re-used by several stages).
    """
    rows: list[str] = []
    for f in fields:
        r = f.get("row", f["name"])
        if r not in rows:
            rows.append(r)
    top = planes or max(f["start"] + f["bits"] for f in fields)
    fig, ax = _figure(7.0, 0.8 + 0.24 * len(rows))
    for f in fields:
        y = rows.index(f.get("row", f["name"]))
        thin = f["bits"] < top * 0.01          # a surface-coloured edge would hide a one-plane field
        ax.barh([y], [f["bits"]], left=f["start"], color=FIELD_KINDS[f["kind"]], height=0.66,
                edgecolor="none" if thin else SURFACE, linewidth=0 if thin else 1)
        if f["bits"] >= top * 0.04:
            ax.text(f["start"] + f["bits"] / 2, y, f.get("label", f["name"]), ha="center", va="center",
                    fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=7.5, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, top)
    ax.set_xlabel(f"bit plane (address) in every PE's memory, 0 .. {top - 1}", fontsize=8, color=TEXT_2)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    kinds = [k for k in FIELD_KINDS if any(f["kind"] == k for f in fields)]
    _legend_below(ax, [Patch(facecolor=FIELD_KINDS[k], label=k) for k in kinds], ncol=len(kinds))
    return _save(fig, path)


#: Public names for workload-specific figures drawn in the same style.
figure = _figure
save = _save
legend_below = _legend_below


# ── shared helper for workload-specific bar charts ─────────────────────────────────────────────────────────────────
def bars(labels: Sequence[str], values: Sequence[float], path: Path, *, title: str, xlabel: str,
         colour: str = CATEGORICAL[0], fmt: str = "{:,.0f}") -> Path:
    """A plain horizontal bar chart with values at the bar ends (one series, so no legend)."""
    fig, ax = _figure(7.0, 0.7 + 0.25 * len(labels))
    for i, v in enumerate(values):
        ax.barh([i], [v], color=colour, height=0.6)
        ax.text(v, i, "  " + fmt.format(v), va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.18 if values else 1)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT_2)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    return _save(fig, path)
