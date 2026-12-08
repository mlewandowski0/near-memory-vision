"""A small Markdown writer for the per-workload ``REPORT.md``.

Every report has the same sections, in this order (``README.md`` here explains each):

1. What the workload computes          5. Where the cycles go (by stage, by group, top instructions)
2. How it is mapped onto the array     6. Each stage in detail
3. Memory map                          7. Identity and correctness evidence
4. The program, stage by stage         8. Provenance (commit, trace hash, commands)

Usage::

    doc = report.Report("DIP: descriptor-in-pixel tracking")
    doc.section("1. What the workload computes")
    doc.para("...")
    doc.table(["Stage", "Cycles"], [["layout", "5,953"]])
    doc.figure("stages.png", "Array cycles per stage")
    doc.write(paths.out_dir("dip") / "REPORT.md")
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from . import cost, paths


def fmt(value) -> str:
    """Numbers with thousands separators; floats to three significant figures; anything else as text."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 100:
            return f"{value:,.0f}"
        return f"{value:.3g}"
    return str(value)


def cell(value) -> str:
    """A table cell: formatted, with any ``|`` escaped so it cannot split the Markdown table."""
    return fmt(value).replace("|", "\\|")


class Report:
    def __init__(self, title: str) -> None:
        self.parts: list[str] = [f"# {title}\n"]

    def section(self, heading: str, level: int = 2) -> "Report":
        self.parts.append(f"\n{'#' * level} {heading}\n")
        return self

    def para(self, text: str) -> "Report":
        self.parts.append(text.strip() + "\n")
        return self

    def bullets(self, items: Iterable[str]) -> "Report":
        self.parts.append("\n".join(f"- {i}" for i in items) + "\n")
        return self

    def table(self, header: Sequence[str], rows: Iterable[Sequence], *, align: str | None = None) -> "Report":
        """``align``: one character per column, ``l`` or ``r`` (default: right for numbers, left otherwise)."""
        rows = [list(r) for r in rows]
        if align is None:
            align = "".join("r" if rows and isinstance(rows[0][i], (int, float)) else "l" for i in range(len(header)))
        sep = ["--:" if a == "r" else "---" for a in align]
        lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
        lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
        self.parts.append("\n".join(lines) + "\n")
        return self

    def figure(self, filename: str, caption: str) -> "Report":
        self.parts.append(f"![{caption}]({filename})\n\n*{caption}*\n")
        return self

    def code(self, text: str, lang: str = "") -> "Report":
        self.parts.append(f"```{lang}\n{text.rstrip()}\n```\n")
        return self

    def raw(self, text: str) -> "Report":
        self.parts.append(text)
        return self

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts))
        return path


# ── standard tables built from the cost model ─────────────────────────────────────────────────────────────────────
def stage_table(doc: Report, stage_rows: Sequence[dict]) -> None:
    """Cycles and launches per stage, with the share of the output and the two largest groups."""
    total = sum(r["cycles"] for r in stage_rows) or 1
    rows = []
    for r in stage_rows:
        groups = sorted(((r[g], g) for g in cost.GROUPS if r[g]), reverse=True)[:2]
        main = ", ".join(f"{g} {100 * c / r['cycles']:.0f}%" for c, g in groups)
        rows.append([r["stage"], r["launches"], r["cycles"], f"{100 * r['cycles'] / total:.1f}%", main])
    rows.append(["**total**", sum(r["launches"] for r in stage_rows), total, "100%", ""])
    doc.table(["Stage", "Launches", "Array cycles", "Share", "Largest groups (share of the stage)"], rows,
              align="lrrrl")


def group_table(doc: Report, by_group: dict[str, int]) -> None:
    total = sum(by_group.values()) or 1
    doc.table(["Instruction group", "Cycles", "Share"],
              [[g, c, f"{100 * c / total:.1f}%"] for g, c in by_group.items() if c], align="lrr")


def mnemonic_table(doc: Report, totals: Sequence[tuple[str, int, int]], n: int = 15) -> None:
    total = sum(t[1] for t in totals) or 1
    doc.table(["Instruction", "Group", "Dynamic count", "Cycles", "Share"],
              [[f"`{m}`", cost.group_of(m), k, c, f"{100 * c / total:.1f}%"] for m, c, k in totals[:n]],
              align="llrrr")


def provenance(doc: Report, *, commands: Sequence[str], trace_name: str | None = None,
               deployed_path: Path | None = None) -> None:
    """The provenance table. Give ``trace_name`` (a recorded trace) or ``deployed_path`` (frozen deployed words)."""
    if (trace_name is None) == (deployed_path is None):
        raise ValueError("give exactly one of trace_name and deployed_path")
    path = paths.trace_path(trace_name) if trace_name else Path(deployed_path)
    shown = path.relative_to(paths.REPO) if path.is_relative_to(paths.REPO) else path
    doc.table(["Item", "Value"], [
        ["Repository commit", f"`{paths.git_head()}`"],
        ["Deployed program", f"`{shown}`"],
        ["Its SHA-256", f"`{paths.sha256(path)}`"],
        ["Cycle model", "`cereals.timing` at `FabricConfig.cereals_v1()`, IMPORT 81 / EXPORT 80 (v1 corner turn)"],
    ], align="ll")
    doc.para("Regenerate:")
    doc.code("\n".join(commands), "bash")
