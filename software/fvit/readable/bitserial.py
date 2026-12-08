"""The bit-serial kernels: requantisation, norms and residual adds, done by the 3,600 PEs themselves.

Everything between two matrix products is elementwise on int8 values with power-of-two scales, so it is done
bit-serially by every PE on its own channel (a slot holds 36 channels of a token, one per PE). Each operation on a
``b``-bit value takes ``b`` cycles, whatever the number of PEs. The arithmetic is exact: every intermediate fits the
24-bit accumulator, and the final rounding and saturation are the reference's
``clip8(shift_round(v, s))`` = min(max((v + 2^(s-1)) >> s, -128), 127).

The kernels (one launch each; ``x`` is the residual stream, ``t1`` the next layer's input):

=============  ==================================================================================================
``norm``        t1 = clip8(shift_round(g_c x + b_c, shift)): the folded norm, gain g (int8) and offset b (24 bit) per
                channel, both loaded from a tile frame into planes that are the same in every patch
``inject``      x = add_requant(x, x0): the first stream value added back before passes 2-6
``residual``    x = add_requant(x, layer output): after proj and after ff2 (the output EXPORTed from packed words)
``embed_post``  x0 = add_requant(embedding, extra); x = x0
``ff1_post``    hidden = shift_round(max(ff1, 0), hidden_shift) (the MLP's ReLU), 4 slots
=============  ==================================================================================================

where add_requant(a at e_a, b at e_b -> e_out) aligns both to the smaller exponent m (a << (e_a - m) + b << (e_b - m))
in 24 bits, then shifts by e_out - m with rounding and saturates: the reference's definition.

These kernels are v2's (N. Fry), word for word; the tricks they contain are explained where they occur.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from cereals import KernelBuilder
from cereals.program import Kernel, Register

import isa
from layout import bind, builder, plane, slot


# ── building blocks ───────────────────────────────────────────────────────────────────────────────────────────────
def clip_to_int8(b: KernelBuilder, src: Register, dst: Register) -> None:
    """dst (8 planes) = clip8(src), src a w-bit signed value (w > 8).

    It overflows int8 if any of bits 8 .. w-1 differs from bit 7: ``flag`` = OR over (bits above 7) XOR (bit 7). Copy
    the low byte, then where the flag is set write 127, and where it is set *and* the value is negative write -128.
    """
    n = src.bits - 8
    above, sign_copy, flag = bind(b, "clip_t").view(0, n), bind(b, "clip_s").view(0, n), bind(b, "clip_flag")
    b.setp()
    b.mov(above, src.view(8, n))
    b.sext(sign_copy, src, source_bit=7)
    b.xor(above, sign_copy)
    b.mov(flag, plane(above, 0))
    for i in range(1, n):
        b.or_(flag, plane(above, i))
    b.mov(dst, src.view(0, 8))
    b.predicate_from(flag)
    b.movi(dst, 127)
    b.and_predicate(src, src.bits - 1)
    b.movi(dst, 0x80)
    b.setp()


def sign_extend_24(b: KernelBuilder, src: Register) -> Register:
    """xs (24 planes) = the int8 ``src`` sign-extended; returns xs."""
    xs = bind(b, "xs")
    b.mov(xs.view(0, 8), src)
    b.sext(xs.view(8, 16), src, source_bit=7)
    return xs


def add_requant(b: KernelBuilder, terms: Sequence[tuple[Register, int]], e_out: int, dst: Register,
                n_slots: int = 2) -> None:
    """dst = clip8(shift_round(sum_t x_t << (e_t - m), e_out - m)) per slot, m = the smallest exponent.

    ``terms``: (2-slot int8 register, exponent). Each term is sign-extended to 24 bits and added at plane offset
    e_t - m (a shift for free: the add simply starts higher up), then 2^(sh-1) is added and the result is read from
    plane sh on (the shift), saturated to int8.
    """
    m = min(e for _, e in terms)
    sh = e_out - m
    if not 0 <= sh <= 8:
        raise ValueError(f"add_requant shift {sh} out of range")
    acc = bind(b, "acc")
    for s in range(n_slots):
        b.setp()
        b.movi(acc, 0)
        for reg, e in terms:
            k = e - m
            xs = sign_extend_24(b, slot(reg, s))
            b.add(acc.view(k, 24 - k), xs.view(0, 24 - k))
        if sh > 0:
            b.addi(acc, 1 << (sh - 1))
        clip_to_int8(b, acc.view(sh, 24 - sh), slot(dst, s))


def relu_requant(b: KernelBuilder, src: Register, sh: int, dst: Register, n_slots: int) -> None:
    """dst = (max(src, 0) + 2^(sh-1)) >> sh per slot, in a 16-bit window.

    The result is at most (127 + 128) >> 1 < 128, so it never needs a clip. The ReLU is a predicated clear: where bit
    7 (the sign) is set, the low byte of the window is overwritten with 0.
    """
    acc = bind(b, "acc")
    window = acc.view(0, 16)
    for s in range(n_slots):
        x = slot(src, s)
        b.setp()
        b.movi(window, 0)
        b.mov(acc.view(0, 8), x)
        b.predicate_from(x, 7)
        b.movi(acc.view(0, 8), 0)
        b.setp()
        if sh > 0:
            b.addi(window, 1 << (sh - 1))
        b.mov(slot(dst, s), acc.view(sh, 8))


def folded_norm(b: KernelBuilder, src: Register, sh: int, dst: Register, n_slots: int = 2) -> None:
    """dst = clip8(shift_round(g_c x + b_c, sh)) per slot and channel c (one channel per PE).

    g_c x is a shift-and-add multiply predicated on each bit of the gain g_c (its bit 7 has weight -128, so the last
    partial product is subtracted): acc = b_c; for i in 0..6: where g_c has bit i, acc += x << i; where bit 7,
    acc -= x << 7. Exact in 24 bits.
    """
    acc, gain, offset = bind(b, "acc"), bind(b, "norm_gain"), bind(b, "norm_offset")
    for s in range(n_slots):
        g = slot(gain, s)
        b.setp()
        xs = sign_extend_24(b, slot(src, s))
        b.mov(acc, offset.view(24 * s, 24))
        for i in range(7):
            b.predicate_from(g, i)
            b.add(acc.view(i, 24 - i), xs.view(0, 24 - i))
        b.predicate_from(g, 7)
        b.sub(acc.view(7, 17), xs.view(0, 17))
        b.setp()
        if sh > 0:
            b.addi(acc, 1 << (sh - 1))
        clip_to_int8(b, acc.view(sh, 24 - sh), slot(dst, s))


def export_slots(b: KernelBuilder, words: Register, n_words: int, dst: Register) -> None:
    """Packed words ``words`` (9 per slot of 36 channels) -> slots of bit planes at ``dst``."""
    for i in range((n_words + 8) // 9):
        isa.export_words(b, slot(dst, i), plane(words, 9 * i))


def requant_shift(b: KernelBuilder, x: Register, n_slots: int, sh: int) -> None:
    """x = clip8(shift_round(x, sh)) in place, for int8 x and sh >= 1.

    The clip is never needed (|x + 2^(sh-1)| >> sh <= 64), so this is a rounding shift in an (8 + sh)-bit window:
    sign-extend by sh planes, add 2^(sh-1), read the byte from plane sh on. Used for q, k and v.
    """
    if sh == 0:
        return
    if not 0 < sh <= 8:
        raise ValueError(f"requant shift {sh} out of range")
    acc = bind(b, "acc")
    for s in range(n_slots):
        xs = slot(x, s)
        b.setp()
        b.mov(acc.view(0, 8), xs)
        b.sext(acc.view(8, sh), xs, source_bit=7)
        b.addi(acc.view(0, 8 + sh), 1 << (sh - 1))
        b.mov(xs, acc.view(sh, 8))


# ── kernels ───────────────────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def norm(shift: int) -> Kernel:
    """t1 = norm(x): the folded norm of the stream (gain and offset already loaded by ``dense.load_norm``)."""
    b = builder(f"norm[shift={shift}]")
    folded_norm(b, bind(b, "x"), shift, bind(b, "t1"))
    return b.build()


@lru_cache(maxsize=None)
def inject(e_stream: int) -> Kernel:
    """x = add_requant(x, x0): passes 2-6 start from the stream plus its first value (both at e_stream)."""
    b = builder("inject")
    x = bind(b, "x")
    add_requant(b, [(x, e_stream), (bind(b, "x0"), e_stream)], e_stream, x)
    return b.build()


@lru_cache(maxsize=None)
def residual(e_stream: int, e_layer: int) -> Kernel:
    """x = add_requant(x, y): y = the layer's 18 result words, EXPORTed to t1 (proj -> attn_out, ff2 -> mlp_out)."""
    b = builder(f"residual[e={e_layer}]")
    t1, x = bind(b, "t1"), bind(b, "x")
    export_slots(b, bind(b, "out"), 18, t1)
    add_requant(b, [(x, e_stream), (t1, e_layer)], e_stream, x)
    return b.build()


@lru_cache(maxsize=None)
def embed_post(e_embed_out: int, e_extra: int, e_stream: int) -> Kernel:
    """x0 = add_requant(embedding, extra); x = x0."""
    b = builder("embed_post")
    t1, x0 = bind(b, "t1"), bind(b, "x0")
    export_slots(b, bind(b, "out"), 18, t1)
    add_requant(b, [(t1, e_embed_out), (bind(b, "extra"), e_extra)], e_stream, x0)
    b.mov(bind(b, "x"), x0)
    return b.build()


@lru_cache(maxsize=None)
def ff1_post(hidden_shift: int) -> Kernel:
    """hidden = shift_round(max(ff1(t1), 0), hidden_shift): the 36 result words EXPORTed to 4 slots, then ReLU."""
    b = builder(f"ff1_post[shift={hidden_shift}]")
    hidden = bind(b, "hidden")
    export_slots(b, bind(b, "out"), 36, hidden)
    relu_requant(b, hidden, hidden_shift, hidden, 4)
    return b.build()


@lru_cache(maxsize=None)
def stream_to_t1() -> Kernel:
    """t1 = x (the latent layer's input)."""
    b = builder("stream_to_t1")
    b.setp()
    b.mov(bind(b, "t1"), bind(b, "x"))
    return b.build()


@lru_cache(maxsize=None)
def latent_post() -> Kernel:
    """The latent's 4 result words (16 channels) EXPORTed to slot 0 of t1, for the read-back."""
    b = builder("latent_post")
    export_slots(b, bind(b, "out"), 4, bind(b, "t1"))
    return b.build()
