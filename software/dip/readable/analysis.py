"""Analyses behind the report: where each kernel's cycles go, which writes are never read, and a what-if.

Everything here works on the *dynamic* instruction stream of the cycle model (``cereals.timing.model_words`` under
``readable.cost.v1_corner_turn``, the model that reproduces the recorded RTL-exact cycles of every launch): one
record per executed instruction, with the effective (REPEAT-strided) word and its issue and wait cycles.

* ``attribute``: the cycles of one kernel by *role* (the label a word was built with in ``regions.py``, e.g. "copy
  between sub-images", "NEWS hop", a SETP filler, else its mnemonic) and by *section* (``RegionKernel.section``).
* ``dead_writes``: a plane write that is overwritten before anything reads it, over two consecutive frames (so that
  the state kept from one frame to the next counts as read).
* ``without_fillers``: the same kernel without the SETP fillers, for the what-if in the findings.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Iterable, Sequence

import cereals.timing as timing
from cereals import Kernel
from readable import cost, disasm
from sim.simulator_ir import InstructionKind, Program

import regions


@lru_cache(maxsize=512)
def steps_of(words: tuple[int, ...]) -> timing.TimingReport:
    """The cycle model of one program (cached by its words)."""
    with cost.v1_corner_turn():
        return timing.model_words(list(words), cost.V1)


@dataclass(frozen=True)
class Attribution:
    command_cycles: int
    by_role: dict[str, int]
    by_section: dict[str, int]
    prefetch_wait: int


def attribute(kernel: Kernel) -> Attribution:
    """Cycles of one launch of ``kernel`` by role and by section; launch and fence go to "launch+fence"."""
    words = tuple(kernel.rtl_words())
    report = steps_of(words)
    labels = regions.labels_by_pc(kernel)
    where = regions.sections_by_pc(kernel)
    role: Counter[str] = Counter()
    section: Counter[str] = Counter()
    accounted = 0
    for step in report.steps:
        cycles = step.issue_cycles + step.wait_cycles
        accounted += cycles
        if step.inserted_reason == "REPEAT stride word":
            name = "REPEAT (header and stride words)"
        else:
            name = labels[step.source_pc] or disasm.name(step.word)
            if name.startswith("REPEAT"):
                name = "REPEAT (header and stride words)"
        role[name] += cycles
        section[where[step.source_pc]] += cycles
    rest = report.command_cycles - accounted
    role["launch+fence"] += rest
    section["(outside the named sections)"] += rest
    return Attribution(report.command_cycles, dict(role), dict(section), report.prefetch_wait_cycles)


# ── which planes an instruction reads and writes ──────────────────────────────────────────────────────────────────
_READS_DST = {"OR", "AND", "XOR", "ADD", "SUB", "DIVSTEP", "ADDI", "SUBI", "ORI", "ANDI", "XORI"}


def planes(word: int) -> tuple[set[int], set[int], str | None]:
    """``(read planes, written planes, predicate effect)`` of one effective word.

    Predicate effect: "set" (SETP: every PE writes), "cond" (MOVP / INVP: a per-pixel condition), or None.
    """
    f = disasm.Fields.of(word)
    name = disasm.name(word)
    w = disasm.width(word)
    dst = set(range(f.dest, f.dest + w))
    src = set(range(f.src, f.src + w))
    if name in ("SETP",):
        return set(), set(), "set"
    if name in ("MOVP",):
        return {f.src}, set(), "cond"
    if name in ("INVP",):
        return set(), set(), "cond"
    if name == "LDG":
        return set(), {f.dest}, None
    if name == "STG":
        return {f.dest}, set(), None
    if name == "SEXT":
        return {f.src}, dst, None
    if name == "MOVI":
        return set(), dst, None
    if name.startswith("NEWS.") or name in ("MOV", "NOT", "NEG"):
        return src, dst, None
    if name in _READS_DST:
        return (dst | src) if f.family == disasm.S else dst, dst, None
    if name in ("NOP",) or name.startswith("REPEAT"):
        return set(), set(), None
    raise ValueError(f"no read/write rule for {name}")


@dataclass(frozen=True)
class DeadWrite:
    launch: int
    kernel: str
    pc: int
    text: str
    planes: int        # plane writes of this word (all its loop iterations) that are never read
    written: int       # plane writes of this word in all


def dead_writes(launch_kernels: Sequence[Kernel], frames: int = 2) -> list[DeadWrite]:
    """Plane writes of the first frame that are overwritten (unconditionally) before any read, or never read.

    The frame's launches are run ``frames`` times in a row, so that persistent state (DESC, F, BM, ...) written in one
    frame and read in the next counts as live. A conditional write (under MOVP) reads the old value and so keeps it
    alive; the STGs read the feature plane for the host.
    """
    stream: list[tuple[int, int, int]] = []          # (launch index, source pc, effective word)
    for _ in range(frames):
        for li, kern in enumerate(launch_kernels):
            for step in steps_of(tuple(kern.rtl_words())).steps:
                if step.inserted_reason != "REPEAT stride word":
                    stream.append((li, step.source_pc, step.word))
    first = len(stream) // frames
    written: Counter[tuple[int, int]] = Counter()
    for li, pc, word in stream[:first]:
        written[(li, pc)] += len(planes(word)[1])
    pending: dict[int, int] = {}                     # plane -> index of its last unread write
    dead: Counter[int] = Counter()                   # stream index -> dead planes
    conditional = False
    for i, (_li, _pc, word) in enumerate(stream):
        reads, writes, pred = planes(word)
        if pred == "set":
            conditional = False
        elif pred == "cond":
            conditional = True
        if conditional:
            reads = reads | writes
        for p in reads:
            pending.pop(p, None)
        for p in writes:
            if p in pending and not conditional:
                dead[pending[p]] += 1
            pending[p] = i
    for i in pending.values():                       # written in the first frame, never read or overwritten since
        if i < first:
            dead[i] += 1
    out: dict[tuple[int, int], DeadWrite] = {}
    for i, count in dead.items():
        if i >= first:
            continue
        li, pc, word = stream[i]
        key = (li, pc)
        prev = out.get(key)
        out[key] = DeadWrite(li, launch_kernels[li].name, pc, disasm.text(word), count + (prev.planes if prev else 0),
                             written[key])
    return sorted(out.values(), key=lambda d: (d.launch, d.pc))


# ── what-if: the same kernel without the SETP fillers ─────────────────────────────────────────────────────────────
def without_fillers(kernel: Kernel, labels: Iterable[str] = (regions.FILLER_CARRY, regions.FILLER_SHIFT)) -> Kernel:
    """Drop the words labelled as fillers and shorten the REPEAT bodies that held them (no REPEAT is nested)."""
    drop = set(labels)
    ins = list(kernel.program.instructions)
    out = []
    i = 0
    while i < len(ins):
        x = ins[i]
        if x.kind == InstructionKind.REPEAT:
            length = int(x.metadata["body_length"])
            body = [y for y in ins[i + 2:i + 2 + length] if y.name not in drop]
            assert all(y.kind != InstructionKind.REPEAT for y in body), "nested REPEAT"
            out += [replace(x, metadata={**x.metadata, "body_length": len(body)}), ins[i + 1], *body]
            i += 2 + length
            continue
        if x.name not in drop:
            out.append(x)
        i += 1
    return Kernel(kernel.name, Program(out), dict(kernel.registers), kernel.constants, kernel.description)
