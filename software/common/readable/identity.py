"""Prove that a readable program *is* the deployed program.

Two checks, both exact:

1. **Kernels, word for word.** Every distinct program the board launched must equal, word for word, a kernel that the
   readable program builds; ``compare_words`` reports the first differing word with both disassemblies around it.
2. **Launch order.** The readable program's sequence of launches for one output must equal the recorded one, launch
   by launch (same words in the same order).

Usage (one output)::

    deployed = trace.load(paths.trace_path("dip"))
    result = identity.check_launches(readable_launches, deployed)   # [(stage, name, words), ...]
    result.raise_if_failed()
    print(result.markdown())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from . import disasm
from .trace import DeployedRun


@dataclass(frozen=True)
class WordDiff:
    """Where two programs first differ."""

    pc: int
    readable: int | None
    deployed: int | None
    context: str

    def __str__(self) -> str:
        r = "-" if self.readable is None else f"{self.readable:08x}"
        d = "-" if self.deployed is None else f"{self.deployed:08x}"
        return f"first difference at pc {self.pc}: readable {r}, deployed {d}\n{self.context}"


def compare_words(readable: Sequence[int], deployed: Sequence[int], *, around: int = 4) -> WordDiff | None:
    """``None`` if the two programs are identical, else the first difference with a side-by-side listing."""
    readable = [int(w) & 0xFFFFFFFF for w in readable]
    deployed = [int(w) & 0xFFFFFFFF for w in deployed]
    n = max(len(readable), len(deployed))
    for pc in range(n):
        r = readable[pc] if pc < len(readable) else None
        d = deployed[pc] if pc < len(deployed) else None
        if r != d:
            lo, hi = max(0, pc - around), min(n, pc + around + 1)
            rows = [f"{'pc':>5}  {'readable':<34}  deployed"]
            rt = {l.pc: l.text for l in disasm.disassemble(readable)}
            dt = {l.pc: l.text for l in disasm.disassemble(deployed)}
            for p in range(lo, hi):
                mark = ">>" if p == pc else "  "
                rows.append(f"{mark}{p:>3}  {rt.get(p, '-'):<34}  {dt.get(p, '-')}")
            return WordDiff(pc, r, d, "\n".join(rows))
    return None


@dataclass
class LaunchCheck:
    """The result of comparing a readable output with a recorded one."""

    workload: str
    launches_readable: int
    launches_deployed: int
    distinct_deployed: int
    mismatches: list[tuple[int, str, WordDiff]] = field(default_factory=list)   # (launch index, kernel name, diff)
    names: list[str] = field(default_factory=list)                            # readable name of each launch

    @property
    def ok(self) -> bool:
        return not self.mismatches and self.launches_readable == self.launches_deployed

    def raise_if_failed(self) -> None:
        if self.ok:
            return
        lines = [f"{self.workload}: the readable program is NOT the deployed one"]
        if self.launches_readable != self.launches_deployed:
            lines.append(f"  launches: readable {self.launches_readable}, deployed {self.launches_deployed}")
        for index, name, diff in self.mismatches[:3]:
            lines.append(f"  launch {index} ({name}): {diff}")
        if len(self.mismatches) > 3:
            lines.append(f"  ... and {len(self.mismatches) - 3} more launches differ")
        raise AssertionError("\n".join(lines))

    def markdown(self) -> str:
        verdict = "**identical**" if self.ok else "**DIFFERENT**"
        return (f"| Check | Result |\n|---|---|\n"
                f"| Launches per output (readable / deployed) | {self.launches_readable} / {self.launches_deployed} |\n"
                f"| Distinct deployed programs | {self.distinct_deployed} |\n"
                f"| Launches whose words differ | {len(self.mismatches)} |\n"
                f"| Verdict | {verdict} |\n")


def check_launches(readable: Sequence[tuple[str, str, Sequence[int]]], deployed: DeployedRun) -> LaunchCheck:
    """Compare ``[(stage, kernel_name, words), ...]`` with the recorded launches, in order."""
    result = LaunchCheck(deployed.name, len(readable), len(deployed.launches), len(deployed.programs))
    for index, (_stage, name, words) in enumerate(readable):
        result.names.append(name)
        if index >= len(deployed.launches):
            break
        diff = compare_words(words, deployed.words(index))
        if diff is not None:
            result.mismatches.append((index, name, diff))
    return result
