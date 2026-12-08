"""The recurrent half: one frame at a time, on the 32 x 32-PE region R (4 mosaic pixels per PE, one per phase).

Per frame f (``h`` is +1 at the start of a sequence)::

    gate = sign(conv16(x) + conv17(h))      (+1 when the sum is >= 0)
    h    = h * gate
    frame 15 only, with the old h:  output = conv18(x) + conv19(h)

The kernels of one frame step are ``move[t]`` (``kernels_cnn``: the frame's mosaic into R), ``copies``, ``conv16``,
``conv17``, ``gate``, ``update``; frame 15 adds ``conv18_19`` (two launches: conv18, conv19) and ``save`` before its
``update``. ``reset`` starts a sequence, ``stg_out[q]`` reads out the output.

How a binary convolution becomes counting. x and h are ±1 inside R and 0 outside, held as a *sign plane*
``n`` (1 for -1). With ``v = 1 - 2n`` inside the image::

    conv = sum_t w_t v_t = K - 2 (Q+ - Q-),   Q± = number of set sign planes among the taps of weight ±1,

where K, the sum of the weights whose tap lies inside the 64 x 64 image, depends only on the pixel position and is
loaded once as constant planes. So a convolution is two popcounts of one-plane inputs, done with full adders (three
planes -> a two-plane count) and narrow additions under XOP prefixes; subtracting ``2 Q`` is subtracting Q from the
planes above bit 0.
"""

from __future__ import annotations

from typing import Sequence

from cereals import Kernel, KernelBuilder, Register

import layout
import plans
from isa import EAST, NORTH, SOUTH, WEST, prefixed
from layout import Planes


def _builder(name: str) -> tuple[KernelBuilder, Planes]:
    b = KernelBuilder(name)
    return b, Planes(b)


def _plane(pl: Planes, address: int, name: str) -> Register:
    return pl.at(address, 1, name)


def reset() -> Kernel:
    """``x = h = +1`` inside R and 0 outside: the code's low planes = region, the sign planes = 0."""
    b, pl = _builder("reset")
    region = pl.field("region")
    b.setp()
    b.sext(pl.field("x", 0, 4, label="x.ones"), region)
    b.movi(pl.field("x", 4, 4, label="x.sign"), 0)
    b.sext(pl.field("hidden", 0, 4, label="h.ones"), region)
    b.movi(pl.field("hidden", 4, 4, label="h.sign"), 0)
    return b.build()


def copies() -> Kernel:
    """The 8 neighbour-offset copies of the sign planes of x and of h: ``copy[s][o] = shift(sign_s, -o)``.

    Diagonals are made from the horizontal copies (two hops). No mask is needed: x and h are zero outside R (x is
    moved in from zeroed staging planes, h only changes inside R), so a copy that lands inside R is already zero-padded.
    """
    b, pl = _builder("copies")
    b.setp()
    for state, name in ((0, "x"), (1, "hidden")):
        sign = pl.field(name, 4, 4, label=f"{name}.sign")
        east, west = pl.neighbour_copy(state, 0, 1), pl.neighbour_copy(state, 0, -1)
        b.news(east, sign, WEST)                                    # the east neighbour's value, moved west
        b.news(west, sign, EAST)
        b.news(pl.neighbour_copy(state, 1, 0), sign, NORTH)         # the south neighbour's value, moved north
        b.news(pl.neighbour_copy(state, -1, 0), sign, SOUTH)
        b.news(pl.neighbour_copy(state, 1, 1), east, NORTH)         # diagonals: a horizontal copy, moved again
        b.news(pl.neighbour_copy(state, 1, -1), west, NORTH)
        b.news(pl.neighbour_copy(state, -1, 1), east, SOUTH)
        b.news(pl.neighbour_copy(state, -1, -1), west, SOUTH)
    return b.build()


def _full_adder(b: KernelBuilder, pl: Planes, a: int, c: int, d: int, total: Register) -> None:
    """``total (2 planes) = a + c + d`` for three one-plane inputs: sum = a ^ c ^ d, carry = ac | (a ^ c) d.

    Three-address XOPs write ``a ^ c`` and ``a & c`` straight into the two planes of ``total``.
    """
    s, carry, temp = (_plane(pl, total.address, "sum"), _plane(pl, total.address + 1, "carry"),
                      _plane(pl, layout.TEMP, "T"))
    pa, pc, pd = _plane(pl, a, "in"), _plane(pl, c, "in"), _plane(pl, d, "in")
    prefixed(b, pl, "xor", pa, pc, into=s, narrow=False)
    prefixed(b, pl, "and_", pa, pc, into=carry, narrow=False)
    prefixed(b, pl, "and_", s, pd, into=temp, narrow=False)
    b.xor(s, pd)
    b.or_(carry, temp)


def _count(b: KernelBuilder, pl: Planes, planes: Sequence[int], counter: Register, *, first: bool) -> None:
    """``counter (+)= number of set planes among planes``, three at a time.

    A triple goes through a full adder into the two-plane chunk L (the very first one straight into the counter);
    a pair is a half adder; a single plane is added directly. Each chunk is then added zero-extended (XOP n = 2 or
    1). When the first chunk lands in the counter itself, the counter's upper planes are cleared with one MOVI.
    """
    chunk = pl.at(layout.CHUNK, 2, "L")
    w = counter.bits
    for i in range(0, len(planes), 3):
        part = planes[i:i + 3]
        if len(part) == 1:
            prefixed(b, pl, "mov" if first else "add", counter, _plane(pl, part[0], "in"))
            first = False
            continue
        target = pl.window(counter, 2) if first else chunk
        s, carry = _plane(pl, target.address, "sum"), _plane(pl, target.address + 1, "carry")
        pa, pc = _plane(pl, part[0], "in"), _plane(pl, part[1], "in")
        prefixed(b, pl, "xor", pa, pc, into=s, narrow=False)
        prefixed(b, pl, "and_", pa, pc, into=carry, narrow=False)
        if len(part) == 3:
            temp, pd = _plane(pl, layout.TEMP, "T"), _plane(pl, part[2], "in")
            prefixed(b, pl, "and_", s, pd, into=temp, narrow=False)
            b.xor(s, pd)
            b.or_(carry, temp)
        if not first:
            prefixed(b, pl, "add", counter, chunk)
        elif w > 2:
            b.movi(pl.at(counter.address + 2, w - 2, "Q.upper"), 0)
        first = False


def convolution(index: int, weights: Sequence[int], name: str | None = None) -> Kernel:
    """Recurrent convolution ``index`` (16..19) on the four phases, into ``conv_sum``.

    conv16 and conv18 read x and start the sum from K; conv17 and conv19 read h and add to it, so after the pair
    ``conv_sum = conv16 + conv17`` (or ``conv18 + conv19``). Per phase q and weight sign:
    ``Q = popcount(inputs[q][sign])`` with ``w = bit_length(len)`` planes, then ``conv_sum[q] (+/-)= 2 Q`` (as
    ``conv_sum[q][1:] (+/-)= Q``). Triples shared by two or more of the 8 (phase, sign) sets
    (``plans.shared_triples``) are counted once, first, and added where they occur.
    """
    conv = index - 16
    reads_x = conv % 2 == 0
    b, pl = _builder(name or f"conv{index}")
    b.setp()
    inputs = plans.recurrent_inputs(weights, index)
    triples, used = plans.shared_triples(inputs)
    chunk_reg = [pl.at(layout.SHARED_CHUNKS + 2 * i, 2, f"shared{i}") for i in range(len(triples))]
    for triple, total in zip(triples, chunk_reg):
        _full_adder(b, pl, *triple, total)
    for q in range(4):
        acc, k = pl.conv_sum(q), pl.k_constant(conv, q)
        from_k = reads_x                                  # the first update of the phase reads K, not conv_sum
        if not from_k:
            b.add(acc, k)
        for negative in (0, 1):
            n = len(inputs[q][negative]) + 3 * len(used[q][negative])
            if n == 0:
                continue
            counter = pl.at(layout.COUNTER, n.bit_length(), "Q")
            first = True
            for i in used[q][negative]:                   # Q (+)= zext(shared chunk)
                prefixed(b, pl, "mov" if first else "add", counter, chunk_reg[i])
                first = False
            if inputs[q][negative]:
                _count(b, pl, inputs[q][negative], counter, first=first)
            # conv_sum = K - 2 Q+ + 2 Q-: subtract (weight +1) or add (weight -1) Q at plane 1.
            op = "add" if negative else "sub"
            if from_k:                                    # conv_sum[1:] = K[1:] -/+ Q, then conv_sum[0] = K[0]
                prefixed(b, pl, op, pl.at(k.address + 1, 6, k.name), counter,
                         into=pl.at(acc.address + 1, 6, acc.name))
                b.mov(pl.window(acc, 1), pl.window(k, 1))
            else:
                prefixed(b, pl, op, pl.at(acc.address + 1, 6, acc.name), counter)
            from_k = False
    return b.build()


def gate() -> Kernel:
    """``gate[q] = sign plane of conv_sum[q]`` inside R (1 where conv16 + conv17 < 0, i.e. gate = -1).

    One MOV in a REPEAT of 4: destination stride 1 (the next gate plane), source stride 7 (the next phase's 7-plane
    sum). Written only under the region predicate: outside R, conv_sum is not zero, and gate must stay 0 there.
    """
    b, pl = _builder("gate")
    b.setp()
    b.predicate_from(pl.field("region"))
    sign = pl.field("conv_sum", layout.CONV_BITS - 1, 1, label="sign(conv_sum[q])")
    with b.repeat(4, destination_stride=1, source_stride=layout.CONV_BITS):
        b.mov(pl.field("gate", 0, 1, label="gate[q]"), sign)
    b.setp()
    return b.build()


def update() -> Kernel:
    """``h = h * gate``: for ±1 values the sign of a product is the XOR of the signs."""
    b, pl = _builder("update")
    b.setp()
    b.xor(pl.field("hidden", 4, 4, label="h.sign"), pl.field("gate"))
    return b.build()


def save() -> Kernel:
    """Frame 15: ``output = conv18(x) + conv19(h)`` (all four phases, 28 planes), written inside R only."""
    b, pl = _builder("save")
    b.setp()
    b.predicate_from(pl.field("region"))
    b.mov(pl.field("output"), pl.field("conv_sum"))
    b.setp()
    return b.build()


def stg_out(phase: int) -> Kernel:
    """The 7-bit output of phase q to the capture buffer, as one byte per PE (bit 7 from the zero plane)."""
    b, pl = _builder(f"stg_out[q{phase}]")
    b.setp()
    b.store_u8(pl.field("output", layout.CONV_BITS * phase, layout.CONV_BITS, label=f"output[q{phase}]"))
    # store_u8 takes bit b from plane b of the register; bit 7 comes from another plane, so it is a raw STG.
    b.program.stg(pl.field("zero").address, bit_index=7)
    return b.build()
