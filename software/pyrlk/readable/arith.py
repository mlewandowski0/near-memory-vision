"""Bit-serial arithmetic the kernels share: multiplication, conditional negation, clamping.

The array has no multiplier for wide values: a b-bit addition takes b cycles, one bit plane at a time, in every PE at
once. So a product is a sum of shifted copies, one per set bit of the multiplier, and the bit decides *per PE*
whether the copy is added: the bit is loaded into the predicate (MOVP), and the predicated ADD writes only the PEs
where it is 1. The shift costs nothing: ``p[bit ..] += a`` simply starts the addition ``bit`` planes higher.

Two instructions added for this workload make it cheap (they are part of Cereals v1):

- **XOP** (one cycle, a prefix for the next S or SI instruction) lets the source be narrower than the destination,
  zero- or sign-extended (``op_ext``), and lets the result go to a third register (``into``: ``c = a op b``), so
  no copy is needed to keep ``a``;
- **DIVSTEP** (``kernels_lk.divide``) is one step of non-restoring division.

Signed products are formed from magnitudes (``ABS``) and the sign applied afterwards by a predicated in-place NEG.
"""

from __future__ import annotations

from cereals import ALUOps
from cereals.program import Register

from builder import PyrKernel


def multiply_unsigned(k: PyrKernel, product: Register, a: Register, b: Register, *, extra: int = 0) -> None:
    """product[0 : a.bits + b.bits + extra] = a * b for unsigned a and b (``umul`` in the C++).

    The first partial product needs no addition: ``product[0:a] = a AND (all ones where b[0] = 1)``, one
    three-address AND with b's plane 0 sign-extended across a's width (XOP, sign extend from 1 plane). The planes
    above are cleared, then for each further bit of b: predicate on that bit and add a, zero-extended by one plane,
    ``bit`` planes up (XOP narrows the source to a's width). The next MOVP replaces the predicate, so a SETP is
    needed only after the last bit. Exact when a * b < 2^(a.bits + b.bits), which the bounds of every caller give.
    """
    wa, m = a.bits, b.bits
    k.op_ext(ALUOps.AND, a, b.view(0, 1), signed=True, into=product.view(0, wa))
    k.movi(product.view(wa, m + extra), 0)
    for bit in range(1, m):
        k.predicate_from(b, bit)
        k.op_ext(ALUOps.ADD, product.view(bit, wa + 1), a)
    k.setp()


def negate_where(k: PyrKernel, value: Register, sign: Register) -> None:
    """value = -value where the 1-plane ``sign`` is 1 (a predicated in-place NEG)."""
    with k.where(sign):
        k.neg(value, value)


def sign_of_product(k: PyrKernel, sign: Register, sign_a: Register, sign_b: Register) -> None:
    """sign = sign_a XOR sign_b, written to a third plane by one XOP-prefixed XOR."""
    k.op_ext(ALUOps.XOR, sign_a, sign_b, into=sign)


def clamp(k: PyrKernel, out: Register, value: Register, lo: int, hi: int, tmp: Register, diff: Register) -> None:
    """out = clamp(value, lo, hi), with out, tmp and diff one plane wider than value (``emit_clamp_w`` in the C++).

    The comparisons are subtractions whose sign plane is loaded into the predicate: where value - lo < 0, out = lo;
    where hi - out < 0, out = hi.
    """
    w = value.bits + 1
    assert out.bits == tmp.bits == diff.bits == w
    k.place(out, value)
    k.movi_wide(tmp, lo)
    k.mov(diff, out).sub(diff, tmp)
    with k.where(diff.view(w - 1, 1)):
        k.mov(out, tmp)
    k.movi_wide(tmp, hi)
    k.mov(diff, tmp).sub(diff, out)
    with k.where(diff.view(w - 1, 1)):
        k.mov(out, tmp)
