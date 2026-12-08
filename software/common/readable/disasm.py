"""Turn Cereals v1 instruction words into mnemonics a reader can follow.

A word is 32 bits (``docs/ISA.md`` section 2)::

    [31:27] bits-1   [26:24] family   [23:20] op   [19:10] dest   [9:0] src

The *family* says what kind of instruction it is (0 S: two-operand arithmetic/logic, 1 SI: with an immediate,
2 REDUCE, 3 NEWS, 4 P: predicate, 5 PI: predicate immediate, 6 S_OP: I/O, broadcasts, REPEAT, ..., 7 Type-2: the
MAC lanes). A REPEAT header (family 6, op 6 or 7) is always followed by one *stride word* that is not an instruction
but two signed 10-bit address strides; ``disassemble`` knows this and prints it as such.

The names are those of the profiler (``tools/profiling/profiler.py: op_name``), so the instruction classes in the
reports match the paper's breakdown figure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

S, SI, REDUCE, NEWS, P, PI, SOP, T2 = range(8)
_NEWS = {0: "N", 1: "E", 2: "S", 3: "W"}
_ALU = {0: "OR", 1: "AND", 2: "XOR", 3: "ADD", 4: "SUB", 6: "DIVSTEP", 0xC: "NEG", 0xE: "NOT", 0xF: "MOV"}
_P = {0: "SETP", 2: "INVP", 3: "XOP", 4: "EVALP.OR", 5: "EVALP.AND", 6: "EVALP.XOR", 8: "ORP", 9: "ANDP",
      0xA: "XORP", 0xE: "MOVP", 0xF: "STP"}
_PI = {0: "PI.OR", 1: "PI.AND", 2: "PI.XOR"}
_SOP = {0: "LDG", 1: "STG", 2: "STG_ASYNC", 3: "PATCH.E", 4: "ABS", 5: "SEXT", 6: "REPEAT.L0", 7: "REPEAT.L1",
        8: "BCAST.PE", 9: "BCAST.PATCH.NW", 10: "BCAST.PATCH.NE", 11: "BCAST.PATCH.SW", 12: "BCAST.PATCH.SE",
        13: "BCAST.SELECT", 14: "BCAST.LOCAL", 15: "PATCH.HOPS"}
_T2 = {1: "T2.START", 2: "T2.MAC", 3: "T2.SCALE_CLIP", 4: "T2.IMPORT", 5: "T2.EXPORT", 6: "T2.SYS_STEP",
       7: "T2.IMPORT_REPL", 8: "T2.IMPORT_REPL_SEL"}
#: Families/ops whose ``bits`` field is a width (the instruction sweeps that many planes).
_SWEPT_SOP = {3, 4, 5, 8, 9, 10, 11, 12, 14}


@dataclass(frozen=True)
class Fields:
    """The raw fields of one word."""

    word: int
    family: int
    op: int
    bits_field: int        # the encoded value: width - 1 for swept instructions
    dest: int
    src: int

    @classmethod
    def of(cls, word: int) -> "Fields":
        word &= 0xFFFFFFFF
        return cls(word, (word >> 24) & 7, (word >> 20) & 0xF, (word >> 27) & 0x1F, (word >> 10) & 0x3FF,
                   word & 0x3FF)


def _signed10(value: int) -> int:
    value &= 0x3FF
    return value - 0x400 if value & 0x200 else value


def stride_of(word: int) -> tuple[int, int]:
    """The (destination, source) strides held by a REPEAT stride word."""
    return _signed10(word >> 22), _signed10(word >> 12)


def is_repeat_header(word: int) -> bool:
    f = Fields.of(word)
    return f.family == SOP and f.op in (6, 7) and word != 0


def name(word: int) -> str:
    """The mnemonic of one instruction word (not of a stride word: see ``disassemble``)."""
    f = Fields.of(word)
    if f.word == 0:
        return "NOP"
    if f.family in (S, SI):
        base = _ALU.get(f.op, f"ALU{f.op}")
        return base + ("I" if f.family == SI else "")
    if f.family == REDUCE:
        return ("REDUCE_ROW." if f.op & 4 else "REDUCE.") + ("SUM", "AND", "OR", "XOR")[f.op & 3]
    if f.family == NEWS:
        return "NEWS." + _NEWS[f.op & 3]
    if f.family == P:
        return _P.get(f.op, f"P{f.op}")
    if f.family == PI:
        return _PI.get(f.op, f"PI{f.op}")
    if f.family == SOP:
        if f.op == 0 and (f.src & 0xC0) == 0xC0:
            return "LDG.TILE"
        return _SOP[f.op]
    return _T2.get(f.op, f"T2.OP{f.op}")


def width(word: int) -> int:
    """Planes the instruction sweeps (1 for single-cycle and control instructions)."""
    f = Fields.of(word)
    swept = f.family in (S, SI, REDUCE, NEWS) or (f.family == SOP and (f.op in _SWEPT_SOP or
                                                                         (f.op == 0 and (f.src & 0xC0) == 0xC0)))
    return f.bits_field + 1 if swept else 1


def text(word: int) -> str:
    """One readable line for an instruction word, e.g. ``ADD   d=13 s=31 w=9``."""
    f = Fields.of(word)
    mnem = name(word)
    if mnem == "NOP":
        return "NOP"
    if mnem.startswith("REPEAT"):
        return f"{mnem:<14} x{f.dest + 1} body={f.src + 1}"
    w = width(word)
    if f.family == SI:
        return f"{mnem:<14} d={f.dest} imm={f.src} w={w}"
    if f.family in (P, PI) or mnem in ("BCAST.SELECT", "PATCH.HOPS"):
        return f"{mnem:<14} d={f.dest} s={f.src}"
    return f"{mnem:<14} d={f.dest} s={f.src} w={w}"


@dataclass(frozen=True)
class Line:
    pc: int
    word: int
    text: str
    depth: int      # REPEAT nesting depth of the word (0 outside every loop)


def disassemble(words: Sequence[int]) -> list[Line]:
    """Disassemble a program, recognising REPEAT headers, their stride words and their bodies."""
    lines: list[Line] = []
    ends: list[int] = []          # pc after the last body word of each open REPEAT
    pc = 0
    while pc < len(words):
        while ends and pc >= ends[-1]:
            ends.pop()
        word = words[pc]
        lines.append(Line(pc, word, text(word), len(ends)))
        if is_repeat_header(word) and pc + 1 < len(words):
            ds, ss = stride_of(words[pc + 1])
            lines.append(Line(pc + 1, words[pc + 1], f"  (stride dest {ds:+d}, src {ss:+d})", len(ends)))
            ends.append(pc + 2 + Fields.of(word).src + 1)
            pc += 2
            continue
        pc += 1
    return lines


def listing(words: Sequence[int], *, start: int = 0, count: int | None = None) -> str:
    """A plain-text listing: pc, hex word, indented mnemonic."""
    rows = []
    for line in disassemble(words):
        if line.pc < start or (count is not None and line.pc >= start + count):
            continue
        rows.append(f"{line.pc:5d}  {line.word:08x}  {'  ' * line.depth}{line.text}")
    return "\n".join(rows)


def mnemonics(words: Iterable[int]) -> list[str]:
    """Mnemonic of every word, with stride words named ``REPEAT.STRIDE``."""
    out, skip = [], False
    for word in words:
        if skip:
            out.append("REPEAT.STRIDE")
            skip = False
            continue
        out.append(name(word))
        skip = is_repeat_header(word)
    return out
