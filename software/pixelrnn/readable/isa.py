"""Three small instruction helpers shared by the kernels.

* ``direction(dy, dx)``: the NEWS direction that moves data by one PE (``out[p] = in[p - (dy, dx)]``).
* ``prefixed(...)``: an S-type instruction behind an XOP prefix (docs/ISA.md 4.1). The prefix does two things for
  the one instruction after it: it can *narrow* the source (planes at and above ``n`` read as 0, or as plane
  ``n - 1`` when sign-extending), so a 2-plane count can be added to a 5-plane sum without first widening it; and it
  can redirect the result (*three-address* form ``into = dst op src``, ``dst`` unchanged), which saves a copy.
* ``hop(...)``: move a value several PEs, one NEWS instruction per PE, ping-ponging between two buffers.

One trick forced by the word identity: the deployed generator encodes XOP with the raw ``bits`` field 1, as it does
for every other predicate-family word (``enc_raw(1, P_OP, ...)``), while ``cereals`` encodes it with 0. The RTL
ignores that field for XOP (``hardware/rtl/sequencer.sv``, ``is_xop`` decodes only the family and the ALU code), so
both words do the same thing; ``_DeployedXop`` re-encodes the prefix with field 1 so the words are identical.
"""

from __future__ import annotations

from dataclasses import fields

from cereals import KernelBuilder, Register
from sim.golden_module import NEWS_DIR
from sim.simulator_ir import Instruction, InstructionKind

from layout import Planes

NORTH, EAST, SOUTH, WEST = NEWS_DIR.NORTH, NEWS_DIR.EAST, NEWS_DIR.SOUTH, NEWS_DIR.WEST


def direction(dy: int, dx: int) -> NEWS_DIR:
    """The NEWS direction that moves data by (dy, dx), one of which is zero (south = +y, east = +x)."""
    return NORTH if dy < 0 else SOUTH if dy > 0 else EAST if dx > 0 else WEST


class _DeployedXop(Instruction):
    """An XOP word with the predicate family's raw ``bits`` field set to 1, as the deployed generator writes it."""

    def encode_rtl(self) -> int | None:
        word = super().encode_rtl()
        return None if word is None else word | (1 << 27)


def xop(b: KernelBuilder, *, into: Register | None = None, width: int = 0, sign_extend: bool = False) -> None:
    """``KernelBuilder.xop`` with the deployed encoding (see the module docstring)."""
    b.xop(into=into, width=width, sign_extend=sign_extend)
    plain = b.program.instructions.pop()
    assert plain.kind == InstructionKind.XOP
    b.emit(_DeployedXop(**{f.name: getattr(plain, f.name) for f in fields(plain)}))


def prefixed(b: KernelBuilder, pl: Planes, op: str, dst: Register, src: Register, *,
             into: Register | None = None, sign_extend: bool = False, narrow: bool = True) -> None:
    """``dst op= src`` (or ``into = dst op src``) behind an XOP prefix.

    ``op`` is a ``KernelBuilder`` method name (``add``, ``sub``, ``mov``, ``xor``, ``and_``, ``or_``). With
    ``narrow`` the prefix reads ``src`` as ``src.bits`` planes, zero- or sign-extended to the width of ``dst``;
    without it the source is read at full width and the prefix only redirects the result.
    """
    xop(b, into=into, width=src.bits if narrow else 0, sign_extend=sign_extend)
    getattr(b, op)(dst, pl.window(src, dst.bits))


def hop(b: KernelBuilder, pl: Planes, src: Register, toward: NEWS_DIR, steps: int,
        last: Register | None = None) -> Register:
    """Move ``src`` by ``steps`` PEs; returns where the value now is.

    Each step is one NEWS instruction into the other of the two buffers ``hop_a`` / ``hop_b``; ``last``, if
    given, receives the final step instead (so the value lands where it is needed without a copy).
    """
    a, b_ = pl.field("hop_a", 0, src.bits), pl.field("hop_b", 0, src.bits)
    current = src
    for i in range(steps):
        nxt = last if (i == steps - 1 and last is not None) else (b_ if current.address == a.address else a)
        b.news(nxt, current, toward)
        current = nxt
    return current
