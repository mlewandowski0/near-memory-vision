"""The Cereals v1 cycle model, per instruction, grouped into what each instruction does.

How a launch's time is made up
------------------------------
The host starts a kernel with CMD_EXECUTE and waits for READY. In between, the sequencer issues the kernel's
instructions one after another to every patch at once (SIMD). ``cereals.timing.model_words`` reproduces that schedule
cycle by cycle, and it reproduces the RTL's command cycles exactly for the deployed programs (checked on every launch
of every workload in cereals-benchmarks ``experiments/cycle_model_accuracy``). A launch's command cycles are::

    command = launch (1) + sum over the dynamic instructions of (issue + wait) + completion fence

* *issue*: the cycles the instruction occupies the sequencer: ``b`` for a ``b``-bit Type-1 operation, 1 for a
  predicate update, 10 per plane for LDG, ... (``docs/ISA.md``, Table I of the paper);
* *wait*: cycles it waits before issuing: for the two-word instruction prefetcher, or for a busy resource (the capture
  path after an STG, the reducer after a REDUCE);
* *fence*: cycles after the last issue until READY (a store or reduction still draining).

REPEAT bodies are expanded: a body of ``n`` words run ``k`` times contributes ``n * k`` dynamic instructions.

One correction: ``cereals.timing`` charges 17 cycles for every corner turn, which holds for corner-turn style 0. The
v1 image is built with style 1 (``hardware/rtl/patch_1b.sv``, ``CORNER_TURN_STYLE = 1``), where a dense IMPORT takes
81 cycles and EXPORT 80 (IMPORT.REPL and IMPORT.REPL.SEL stay at 17). ``v1_corner_turn()`` applies it, exactly as
cereals-benchmarks ``experiments/common/v1_cycle_model.py`` does.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import cereals.timing as _timing
from cereals import FabricConfig

from . import disasm

#: The deployed image: 60 x 60 PEs (10 x 10 patches of 6 x 6), 1,024 planes per PE, 4 MAC lanes, 200 MHz.
V1 = FabricConfig.cereals_v1()

_TYPE2, _IMPORT, _EXPORT = 7, 4, 5
_V1_COST = {_IMPORT: 81, _EXPORT: 80}
_original_issue_cycles = _timing._issue_cycles


def _v1_issue_cycles(decoded, config, patch_hops: int = 1) -> int:
    if not decoded.nop and decoded.family == _TYPE2 and decoded.op in _V1_COST:
        return _V1_COST[decoded.op]
    return _original_issue_cycles(decoded, config, patch_hops)


@contextlib.contextmanager
def v1_corner_turn():
    """Within this block ``cereals.timing`` charges IMPORT 81 and EXPORT 80 cycles, as the v1 RTL does."""
    _timing._issue_cycles = _v1_issue_cycles
    try:
        yield
    finally:
        _timing._issue_cycles = _original_issue_cycles


# ── what each instruction does ────────────────────────────────────────────────────────────────────────────────────
#: The groups of the paper's cycle-breakdown figure (cereals-benchmarks ``experiments/bottlenecks``), in plot order,
#: with its two I/O groups (LDG, STG) merged so that eight colours suffice; the mnemonic tables keep them apart.
GROUPS = (
    "bit-serial arithmetic",
    "copies and constants",
    "neighbour moves (NEWS)",
    "broadcasts and reductions",
    "predication",
    "I/O (LDG, STG)",
    "MAC lanes (Type-2)",
    "word / bit-plane conversion",
    "launch, fence and control",
)

_GROUP_OF_NAME = {
    **{n: "bit-serial arithmetic" for n in (
        "ADD", "SUB", "NEG", "ADDI", "SUBI", "ABS", "DIVSTEP", "XOP", "OR", "AND", "XOR", "NOT", "ORI", "ANDI",
        "XORI", "NOTI", "NEGI")},
    **{n: "copies and constants" for n in ("MOV", "MOVI", "SEXT")},
    **{n: "broadcasts and reductions" for n in (
        "BCAST.PE", "BCAST.PATCH.NW", "BCAST.PATCH.NE", "BCAST.PATCH.SW", "BCAST.PATCH.SE", "BCAST.SELECT",
        "BCAST.LOCAL", "PATCH.E", "PATCH.HOPS")},
    **{n: "predication" for n in (
        "SETP", "INVP", "EVALP.OR", "EVALP.AND", "EVALP.XOR", "ORP", "ANDP", "XORP", "MOVP", "STP", "PI.OR",
        "PI.AND", "PI.XOR")},
    **{n: "I/O (LDG, STG)" for n in ("LDG", "LDG.TILE", "STG", "STG_ASYNC")},
    **{n: "MAC lanes (Type-2)" for n in ("T2.START", "T2.MAC", "T2.SCALE_CLIP", "T2.SYS_STEP")},
    **{n: "word / bit-plane conversion" for n in ("T2.IMPORT", "T2.EXPORT", "T2.IMPORT_REPL", "T2.IMPORT_REPL_SEL")},
    **{n: "launch, fence and control" for n in ("NOP", "REPEAT.L0", "REPEAT.L1", "REPEAT.STRIDE", "launch+fence")},
}


def group_of(mnemonic: str) -> str:
    """The figure group of a mnemonic from ``disasm.name`` (or ``REPEAT.STRIDE`` / ``launch+fence``)."""
    if mnemonic.startswith("NEWS."):
        return "neighbour moves (NEWS)"
    if mnemonic.startswith("REDUCE"):
        return "broadcasts and reductions"
    try:
        return _GROUP_OF_NAME[mnemonic]
    except KeyError as exc:
        raise KeyError(f"no group for instruction {mnemonic!r}; add it to cost._GROUP_OF_NAME") from exc


# ── per-launch cost ───────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class KernelCost:
    """The modelled cost of one launch of a kernel."""

    command_cycles: int                       # CMD_EXECUTE -> READY
    words: int                                # instruction words in instruction memory
    dynamic_instructions: int                 # after expanding REPEAT bodies (stride words included)
    by_mnemonic: tuple[tuple[str, int], ...]  # cycles (issue + wait) per mnemonic, plus "launch+fence"
    count_by_mnemonic: tuple[tuple[str, int], ...]   # dynamic instruction count per mnemonic

    def by_group(self) -> dict[str, int]:
        out = Counter()
        for mnem, cycles in self.by_mnemonic:
            out[group_of(mnem)] += cycles
        return {g: out.get(g, 0) for g in GROUPS}

    def cycles_of(self, mnemonic: str) -> int:
        return dict(self.by_mnemonic).get(mnemonic, 0)


@lru_cache(maxsize=4096)
def _kernel_cost(words: tuple[int, ...], config: FabricConfig) -> KernelCost:
    with v1_corner_turn():
        report = _timing.model_words(list(words), config)
    cycles: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for step in report.steps:
        if step.inserted_reason == "REPEAT stride word":
            mnem = "REPEAT.STRIDE"
        else:
            mnem = disasm.name(step.word)
        cycles[mnem] += step.issue_cycles + step.wait_cycles
        counts[mnem] += 1
    accounted = sum(cycles.values())
    cycles["launch+fence"] += report.command_cycles - accounted
    return KernelCost(
        command_cycles=report.command_cycles,
        words=len(words),
        dynamic_instructions=len(report.steps),
        by_mnemonic=tuple(sorted(cycles.items(), key=lambda kv: -kv[1])),
        count_by_mnemonic=tuple(sorted(counts.items(), key=lambda kv: -kv[1])),
    )


def kernel_cost(words: Sequence[int], config: FabricConfig = V1) -> KernelCost:
    """Model one launch of a program given as instruction words (cached by content)."""
    return _kernel_cost(tuple(int(w) & 0xFFFFFFFF for w in words), config)


@dataclass(frozen=True)
class LaunchRow:
    """One launch of an output, with the names the readable program gives it."""

    index: int
    stage: str
    kernel: str
    cost: KernelCost


def cost_launches(launches: Iterable[tuple[str, str, Sequence[int]]], config: FabricConfig = V1) -> list[LaunchRow]:
    """Cost a sequence of ``(stage, kernel_name, words)`` launches (one output, in order)."""
    return [LaunchRow(i, stage, kernel, kernel_cost(words, config))
            for i, (stage, kernel, words) in enumerate(launches)]


def table_by_stage(rows: Sequence[LaunchRow]) -> list[dict]:
    """One dict per stage (in first-appearance order): launches, cycles, and cycles per figure group."""
    stages: dict[str, dict] = {}
    for row in rows:
        entry = stages.setdefault(row.stage, {"stage": row.stage, "launches": 0, "cycles": 0,
                                              **{g: 0 for g in GROUPS}})
        entry["launches"] += 1
        entry["cycles"] += row.cost.command_cycles
        for g, c in row.cost.by_group().items():
            entry[g] += c
    return list(stages.values())


def totals_by_mnemonic(rows: Sequence[LaunchRow]) -> list[tuple[str, int, int]]:
    """``(mnemonic, cycles, dynamic count)`` over all launches, largest first."""
    cycles: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for row in rows:
        cycles.update(dict(row.cost.by_mnemonic))
        counts.update(dict(row.cost.count_by_mnemonic))
    return [(m, c, counts.get(m, 0)) for m, c in cycles.most_common()]
