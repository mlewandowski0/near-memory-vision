"""Bit-serial building blocks used by every GBP-DFF kernel: clearing, constants, multiplication, division.

The array has no multiplier or divider for these values (the MAC lanes are int8 and unused here). A ``b``-bit
Type-1 operation sweeps ``b`` planes, one per cycle, in every PE at once, so arithmetic is built from additions:

* **clearing / constants**: ``MOVI`` writes an immediate of at most 10 bits into at most 32 planes;
* **multiplication** ``p = x * y``: shift-and-add, one predicated ADD of ``x`` per bit of ``y``;
* **division** ``q = floor(r / d)``: non-restoring division, one ``DIVSTEP`` per quotient bit.

Two instructions of the io-boost ISA (``docs/ISA.md`` section 4.1) appear throughout:

* ``XOP`` is a one-cycle prefix for the next arithmetic instruction. It can read the source *narrower* than the
  destination (``width``: the planes above read as zero, or as the source's top plane when ``sign_extend``), and
  it can write the result to a third field ``C`` (``C = predicate ? dst op src : dst``). ``KernelBuilder.op_ext``
  emits it when needed: ``op_ext(ADD, dst, src)`` with a narrower ``src`` is ``dst += zero_extend(src)``.
* ``DIVSTEP`` adds or subtracts the divisor depending on the sign of the window it updates (below).

Predication: every PE has one predicate bit; an instruction changes a PE's planes only where it is 1. ``setp``
sets it to 1 everywhere, ``predicate_from(field, bit)`` (MOVP) copies one plane into it.
"""

from __future__ import annotations

from cereals import ALUOps, KernelBuilder, Register

#: The widest plane range a single MOVI clears (the encoded width field is 5 bits).
MOVI_PLANES = 32
#: The immediate field is 10 bits, so a wider constant is written 10 planes at a time.
IMMEDIATE_BITS = 10


def zero(b: KernelBuilder, field: Register) -> None:
    """``field = 0``, 32 planes per instruction."""
    for offset in range(0, field.bits, MOVI_PLANES):
        b.movi(field.view(offset, min(MOVI_PLANES, field.bits - offset)), 0)


def constant(b: KernelBuilder, field: Register, value: int) -> None:
    """``field = value`` for a constant wider than the 10-bit immediate, 10 planes at a time."""
    for offset in range(0, field.bits, IMMEDIATE_BITS):
        n = min(IMMEDIATE_BITS, field.bits - offset)
        b.movi(field.view(offset, n), (value >> offset) & ((1 << n) - 1))


def multiply(b: KernelBuilder, product: Register, x: Register, y: Register) -> None:
    """``product = x * y`` (unsigned; ``product`` has ``x.bits + y.bits`` planes). Predicate all ones before and after.

    Shift-and-add: the partial product of bit ``i`` of ``y`` is ``x`` shifted by ``i`` planes, so it is added into the
    view of ``product`` that starts at plane ``i``, only in PEs where that bit is 1 (the predicate).
    The first partial product needs no addition: it is ``x AND y[0]``, with ``y``'s plane 0 sign-extended across
    ``x``'s width by XOP, written by XOP straight into the low planes of ``product``.
    """
    assert product.bits == x.bits + y.bits
    b.op_ext(ALUOps.AND, x, y.view(0, 1), signed=True, into=product.view(0, x.bits))
    zero(b, product.view(x.bits, y.bits))
    for bit in range(1, y.bits):
        b.predicate_from(y, bit=bit)
        # x read one plane wider (zero-extended by XOP), so the carry out of the partial sum is kept.
        b.op_ext(ALUOps.ADD, product.view(bit, x.bits + 1), x)
    b.setp()


def message_information(b: KernelBuilder, hm: Register, lm: Register, mm: Register) -> None:
    """``hm = lm * mm`` for a message (LM <= 255 in 9 planes, MM 9 planes, HM 17 planes).

    The same shift-and-add, but each partial sum ``(hm >> i) + lm`` is added in 9 planes without XOP: because
    LM <= 255 the sum stays below 512 and never carries out of the 9 planes (a property of the contract,
    ``gbp_fixed.LM_QUOTIENT_BITS = 8``).
    """
    b.op_ext(ALUOps.AND, lm, mm.view(0, 1), signed=True, into=hm.view(0, 9))
    zero(b, hm.view(9, 8))
    for bit in range(1, 9):
        b.predicate_from(mm, bit=bit)
        b.add(hm.view(bit, 9), lm)
    b.setp()


def divide(b: KernelBuilder, quotient: Register, remainder: Register, divisor: Register, quotient_bits: int) -> None:
    """``quotient[0:q] = floor(R / D)`` by non-restoring division, one DIVSTEP per quotient bit.

    ``remainder`` holds the dividend R and is overwritten; ``divisor`` holds D with **two zero planes on top**
    (``nd = divisor.bits - 2`` significant planes). The caller guarantees R < D * 2^q, so the quotient fits.

    Quotient bit ``k`` (from the top) is decided on the window ``remainder[k : k + nd + 2]``, which is the partial
    remainder ``R >> k`` as a signed number: DIVSTEP adds D if the window is negative and subtracts it otherwise
    (a non-restoring step, so no "undo" is needed). The window of the next step starts one plane lower, so it
    includes the next dividend bit: the shift of long division is done by addressing, not by moving data. The
    partial remainder stays in (-D, D), so it fits ``nd + 1`` signed planes and the next window's top plane is still
    its sign. The top plane of each step's window (plane ``k + nd + 1``) is never written again: it keeps the sign
    of that step's result, which is the inverted quotient bit, and one NOT at the end turns those ``q`` sign planes
    into the quotient.

    Cost: ``q`` steps of ``nd + 3`` cycles (``nd + 2`` planes plus one to capture the sign), so a division costs
    about (quotient bits) x (divisor width) cycles.
    """
    nd = divisor.bits - 2
    assert remainder.bits >= nd + quotient_bits + 1
    b.setp()
    for k in range(quotient_bits - 1, -1, -1):
        b.divstep(remainder.view(k, nd + 2), divisor)
    b.not_(quotient.view(0, quotient_bits), remainder.view(nd + 1, quotient_bits))
