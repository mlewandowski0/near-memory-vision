"""Smoothing the flow field between the solves: binomial rounds and separable medians of 3.

After every solve the field is regularised, as in the reference (``binom`` and ``median3``):

- a **binomial round** with tap spacing s along one axis: ``F = (F(-s) + 2 F + F(+s) + 2) >> 2``, the centre
  replacing a neighbour outside the array; a level runs rounds of growing spacing (level 2: 3, 6, 9, 12 PEs;
  level 1: 1, 2, 3, 4, 6; fine level: 1, 2, 3), y then x;
- a **median of 3** per axis (x then y), taps s apart, a neighbour outside the array counting as the bias (the
  zero of the field).

Both need, for both components of the field, the values s PEs before and after along one axis. ``fetch`` moves them
as one packed 29-plane value ``[u 12 | 0 0 | v 12 | 0 0 | exists 1]``: the first hop reads field_u, field_v and the
constant-1 plane, every further hop moves the whole packed word, so one NEWS instruction serves both components.
The chained 1 is 0 where the neighbour lies beyond the edge (NEWS fills zeros), and there the value is replaced.

One ``smooth_fetch(axis, s)`` kernel exists for each (axis, spacing) the schedules use, and one ``smooth_blend``
serves all of them: a round is four launches (fetch y, blend, fetch x, blend).
"""

from __future__ import annotations

from cereals import ALUOps
from cereals.program import Register

from builder import PyrKernel
from layout import ACC, FETCH_A, FETCH_HI, FETCH_LO, FIELD_U, FIELD_V, MED_CENTRE, MED_DIFF, MED_FLAGS, ONES

#: The packed neighbour value: u at planes 0..11, v at 14..25, the 'exists' flag at 28 (29 planes).
PACKED_BITS, V_OFFSET, EXISTS = 29, 14, 28
FIELD_BITS = 12


def _chain(k: PyrKernel, dy: int, dx: int, dst: Register, tmp: Register, s: int) -> None:
    """dst = the packed (u, v, exists) of the PE s hops away along (dy, dx), through the ping-pong temp tmp.

    The first hop packs: three NEWS (field_u, field_v, the ones plane) and two MOVIs for the zero gaps. The remaining
    s - 1 hops alternate between tmp and dst so that the last lands in dst; pairs of hops are a 2-word REPEAT body,
    so the kernel does not grow with s.
    """
    n = s - 1
    pairs = n // 2
    first, other = (tmp, dst) if n % 2 else (dst, tmp)
    k.news_from(first.view(0, FIELD_BITS), k.f(FIELD_U), dy, dx)
    k.news_from(first.view(V_OFFSET, FIELD_BITS), k.f(FIELD_V), dy, dx)
    k.news_from(first.view(EXISTS, 1), k.f(ONES), dy, dx)
    k.movi(first.view(FIELD_BITS, 2), 0).movi(first.view(V_OFFSET + FIELD_BITS, 2), 0)
    if pairs >= 2:
        with k.repeat(pairs):
            k.news_from(other, first, dy, dx).news_from(first, other, dy, dx)
    elif pairs == 1:
        k.news_from(other, first, dy, dx).news_from(first, other, dy, dx)
    if n % 2:
        k.news_from(dst, tmp, dy, dx)


def fetch(k: PyrKernel, axis: int, s: int, outside_bit: int | None) -> None:
    """fetch_lo / fetch_hi = the field s PEs before / after along ``axis`` (0 = y, 1 = x), packed.

    Where the neighbour is outside the array: the centre value (``outside_bit`` None, the binomial rounds), or
    the bias 1 << outside_bit (the medians: the field's zero, as the reference's zero-filled shifts of F - bias).
    """
    for d, name in ((-1, FETCH_LO), (+1, FETCH_HI)):
        dst = k.f(name)
        dy, dx = (d, 0) if axis == 0 else (0, d)
        _chain(k, dy, dx, dst, k.f(FETCH_A), s)
        exists = dst.view(EXISTS, 1)
        k.xori(exists, 1)
        with k.where(exists):                                           # now 1 where the neighbour is missing
            if outside_bit is None:
                k.mov(dst.view(0, FIELD_BITS), k.f(FIELD_U)).mov(dst.view(V_OFFSET, FIELD_BITS), k.f(FIELD_V))
            else:
                k.movi(dst.view(outside_bit, 1), 1).movi(dst.view(V_OFFSET + outside_bit, 1), 1)


def smooth_fetch(axis: int, s: int) -> PyrKernel:
    """The neighbours s PEs away along ``axis`` for a binomial round (replicate at the edge)."""
    k = PyrKernel(f"smooth_fetch_{'yx'[axis]}{s}")
    fetch(k, axis, s, None)
    return k


def smooth_blend() -> PyrKernel:
    """F = (lo + 2 F + hi + 2) >> 2 for both components, in a 14-plane accumulator (4 x 4095 + 2 < 2^14).

    lo + hi goes straight into the accumulator (a three-address ADD of the two packed 14-plane halves, whose top
    two planes are the zero gaps); 2 F is F added one plane up, zero-extended; + 2 is + 1 one plane up.
    """
    k = PyrKernel("smooth_blend")
    acc = k.f(ACC)
    for field, offset in ((FIELD_U, 0), (FIELD_V, V_OFFSET)):
        f = k.f(field)
        k.op_ext(ALUOps.ADD, k.f(FETCH_LO, offset=offset, bits=14), k.f(FETCH_HI, offset=offset, bits=14), into=acc)
        k.op_ext(ALUOps.ADD, acc.view(1, 13), f)
        k.addi(acc.view(1, 13), 1)
        k.mov(f, acc.view(2, FIELD_BITS))
    return k


def _median3(k: PyrKernel, field: Register, offset: int) -> None:
    """field = median(lo, field, hi), lo / hi the fetched neighbours (13-plane signed comparisons).

    With s1 = lo < c, s2 = c < hi, s3 = lo < hi: the median is c when s1 == s2, else hi when s1 == s3, else lo.
    So: where s1 ^ s2, take hi; where (s1 ^ s2) and (s1 ^ s3), take lo instead.
    """
    lo, hi = k.f(FETCH_LO, offset=offset, bits=13), k.f(FETCH_HI, offset=offset, bits=13)
    centre, diff, flags = k.f(MED_CENTRE), k.f(MED_DIFF), k.f(MED_FLAGS)
    s1, s2, s3, g = (flags.view(i, 1) for i in range(4))
    sign = diff.view(12, 1)
    k.place(centre, field)
    k.mov(diff, lo).sub(diff, centre).mov(s1, sign)
    k.mov(diff, centre).sub(diff, hi).mov(s2, sign)
    k.mov(diff, lo).sub(diff, hi).mov(s3, sign)
    k.mov(g, s1).xor(g, s3)
    k.xor(s1, s2)
    k.and_(g, s1)
    with k.where(s1):
        k.mov(field, hi.view(0, FIELD_BITS))
    with k.where(g):
        k.mov(field, lo.view(0, FIELD_BITS))


def median(s: int, bias: int) -> PyrKernel:
    """Separable median of 3 of both components, x then y, taps s PEs apart, a missing neighbour = ``bias``."""
    k = PyrKernel(f"median_s{s}")
    outside_bit = bias.bit_length() - 1
    assert bias == 1 << outside_bit, "the bias is set as one plane"
    for axis in (1, 0):
        fetch(k, axis, s, outside_bit)
        _median3(k, k.f(FIELD_U), 0)
        _median3(k, k.f(FIELD_V), V_OFFSET)
    return k

