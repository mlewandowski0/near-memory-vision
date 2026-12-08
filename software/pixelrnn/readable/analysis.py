"""Plane-level dataflow of the deployed words, for the report's findings (not needed to read the program).

``stream(launches)`` expands every launch into its dynamic macros (REPEAT bodies unrolled with their strides, XOP
prefixes folded into the macro they modify) with the planes each one reads and writes and whether it writes under a
partial predicate. Two questions are answered from it:

* ``back_to_back``: how many macros read a plane the macro right before them wrote (the "adjacent RAW" the tap
  scheduler avoids);
* ``dead_writes``: writes whose value no instruction reads before an unpredicated write replaces it, following the
  launch order of one output cyclically (the next output runs the same list). The constant planes, loaded once by
  the host, are outside this list and never written by it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from readable import disasm
from readable.disasm import NEWS, PI, REDUCE, SI, SOP, T2, Fields, P, S

Span = tuple[int, int]
_NO_DEST_READ = {0xC, 0xE, 0xF}        # NEG, NOT, MOV read only their source


@dataclass(frozen=True)
class Macro:
    launch: int
    kernel: str
    pc: int
    text: str
    reads: tuple[Span, ...]
    writes: tuple[Span, ...]
    masked: bool                       # written under a predicate that may be partial
    cycles: int                        # issue cycles (b for a b-plane sweep, 1 otherwise; WEST + 2)


def _decode(word: int, xop: tuple[int, int] | None) -> tuple[list[Span], list[Span], int]:
    f = Fields.of(word)
    w = disasm.width(word)
    name = disasm.name(word)
    reads: list[Span] = []
    writes: list[Span] = []
    cycles = w
    if f.family in (S, SI):
        target = f.dest
        n = w
        if xop is not None:
            c, fields = xop
            if fields & 0x40:
                target = c
            if f.family == S and fields & 0x1F:
                n = fields & 0x1F
        if f.family == S:
            reads.append((f.src, f.src + n))
        if f.op not in _NO_DEST_READ:
            reads.append((f.dest, f.dest + w))
        writes.append((target, target + w))
    elif f.family == NEWS:
        reads.append((f.src, f.src + w))
        writes.append((f.dest, f.dest + w))
        cycles = w + 2 if name == "NEWS.W" else w
    elif f.family == SOP and name == "SEXT":
        reads.append((f.src, f.src + 1))
        writes.append((f.dest, f.dest + w))
    elif f.family == SOP and name == "LDG":
        writes.append((f.dest, f.dest + 1))
    elif f.family == SOP and name == "STG":
        reads.append((f.dest, f.dest + 1))
    elif f.family == P and name in ("MOVP", "ANDP", "ORP", "XORP"):
        reads.append((f.src, f.src + 1))
        cycles = 1
    elif f.family in (P, PI, REDUCE, T2, SOP):
        cycles = 1
    return reads, writes, cycles


def stream(launches: Sequence[tuple[str, str, Sequence[int]]]) -> list[Macro]:
    """Every dynamic macro of one output, in execution order."""
    out: list[Macro] = []
    for index, (_stage, kernel, words) in enumerate(launches):
        words = [int(w) & 0xFFFFFFFF for w in words]
        partial = False
        xop: tuple[int, int] | None = None
        pc = 0
        while pc < len(words):
            word = words[pc]
            if disasm.is_repeat_header(word):
                f = Fields.of(word)
                ds, ss = disasm.stride_of(words[pc + 1])
                body = words[pc + 2: pc + 3 + f.src]
                seq = [(bw + ((ds * k) << 10) + ss * k if Fields.of(bw).family in (S, NEWS, SOP) else bw)
                       for k in range(f.dest + 1) for bw in body]
                todo, pc = [(pc, w) for w in seq], pc + 3 + f.src
            else:
                todo, pc = [(pc, word)], pc + 1
            for at, w in todo:
                name = disasm.name(w)
                if name == "XOP":
                    f = Fields.of(w)
                    xop = (f.dest, f.src)
                    continue
                if name == "SETP":
                    partial = False
                elif name in ("MOVP", "ANDP", "ORP", "XORP", "INVP"):
                    partial = True
                reads, writes, cycles = _decode(w, xop)
                xop = None
                out.append(Macro(index, kernel, at, disasm.text(w), tuple(reads), tuple(writes), partial, cycles))
    return out


def _overlap(a: Sequence[Span], b: Sequence[Span]) -> bool:
    return any(x[0] < y[1] and y[0] < x[1] for x in a for y in b)


def back_to_back(macros: Sequence[Macro]) -> dict[str, int]:
    """Per kernel name: macros that read what the macro right before them (same launch) wrote."""
    counts: dict[str, int] = {}
    for prev, cur in zip(macros, macros[1:]):
        counts.setdefault(cur.kernel, 0)
        if prev.launch == cur.launch and prev.writes and _overlap(prev.writes, cur.reads):
            counts[cur.kernel] += 1
    return counts


def dead_writes(macros: Sequence[Macro]) -> list[Macro]:
    """Writes none of whose planes is read before being replaced (cyclically over the output's launches)."""
    events: dict[int, list[tuple[int, str]]] = {}
    for i, m in enumerate(macros):
        read = {p for lo, hi in m.reads for p in range(lo, hi)}
        for p in read:
            events.setdefault(p, []).append((i, "read"))
        for lo, hi in m.writes:
            for p in range(lo, hi):
                if p not in read:
                    events.setdefault(p, []).append((i, "masked" if m.masked else "write"))

    def live(p: int, i: int) -> bool:
        ev = events[p]
        start = next(k for k, (j, _) in enumerate(ev) if j == i)
        for k in range(1, len(ev) + 1):
            kind = ev[(start + k) % len(ev)][1]
            if kind == "read":
                return True
            if kind == "write":
                return False
        return False

    return [m for i, m in enumerate(macros) if m.writes
            and not any(live(p, i) for lo, hi in m.writes for p in range(lo, hi))]
