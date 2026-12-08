"""The eleven kernels of one RETINE CNN inference (Lepecq et al. 2023, LeNet-5-like), in launch order.

    load            digit = LDG(input frame)                     12 x 12 bytes, one 2 x 2 block of pixels per byte
    conv1           a1 = clip((b1 + conv4x4/2(x, w1)) >> n1, 0, 15)             16 channels, one per 12 x 12 region
    conv2_gather    each patch receives its 5 x 5 x 4 input window
    conv2           acc2 = sum over the window of w2 * a1 (one quadrant's 4 channels), per patch and output channel
    conv2_reduce    a2 = clip((b2 + sum of the four quadrants' acc2) >> n2, 0, 15)
    fc1_distribute  the 4 x 4 x 24 map is rearranged into five 2 x 8 blocks of patches
    fc1             acc3 = sum over 24 channels of w3 * a2, per position and output
    fc1_reduce      a3 = clip((b3 + sum of the 16 positions' acc3) >> n3, 0, 15)
    fc2             data_buffer[k] = sum over the 150 FC1 outputs of (128 + w4[k] * a3)
    fc2_out         logits = data_buffer - 150 x 128, at PEs (k // 6, k % 6); STG of bits 0..7
    fc2_out_hi      STG of bits 8..15

Multiplication without a multiplier. A 4-bit weight is ``w = -8 w3 + 4 w2 + 2 w1 + w0`` (two's complement bits).
So ``sum_i w_i x_i = sum_k 2^k (+-) sum_{i : bit k of w_i set} x_i``: for every input, four predicated 8-bit adds of
``x`` into four *counters* (one per weight bit, the predicate being that weight bit), and, every 17 inputs, the
counters are added into the wide accumulator at plane offset ``k`` (``<< k`` is free), the sign-bit counter subtracted.
The input value reaches all PEs of a patch by BCAST.SELECT + BCAST.LOCAL (one PE's value copied to the 36 PEs of
its patch, in every patch at once). CONV1's binary inputs need no counters: each pixel predicates one add of the
sign-extended weight.

All of it is Type-1 work plus broadcasts, one REDUCE.SUM per logit and BCAST.PE: no MAC lane is used.
"""

from __future__ import annotations

from typing import Callable, Sequence

from cereals.program import Register
from cnn_common import KernelDraft, Launch, add_narrow, broadcast_slot, finish, requantise, select_pe, shift_image, view
from sim.golden_module import NEWS_DIR
from sim.simulator_ir import ReductionOp

from .layout import (
    ACT_BITS,
    CONV2_INPUTS,
    FC1_INPUTS,
    FC2_OUTPUTS,
    FLUSH_EVERY,
    LOGIT_BITS,
    PRODUCT_BITS,
    WEIGHT_BITS,
    Layout,
)
from .resident import QUADRANT, REGION, conv2_input

#: FC2 products are offset by 2^7 so that REDUCE.SUM, which adds unsigned numbers, sees no negative value.
PRODUCT_OFFSET = 1 << (PRODUCT_BITS - 1)
#: The FC2 outputs live in 150 PEs, so the reduced sums carry 150 offsets.
FC1_OUTPUTS = 150


def add_constant(d: KernelDraft, acc: Register, value: int) -> None:
    """``acc += value`` (a layer's shared bias); nothing for 0."""
    if value > 0:
        d.builder.addi(acc, value)
    elif value < 0:
        d.builder.subi(acc, -value)


def load(layout: Layout) -> Launch:
    """``digit = LDG(frame)``: four planes, one per pixel of a 2 x 2 block."""
    d = KernelDraft("load", layout.fields)
    with d.part("load: digit (LDG)"):
        d.builder.load_u8(d.reg("digit"))
    return finish(d, "load", frame=True)


def conv1(layout: Layout, bias: int, shift: int) -> Launch:
    """``a1 = clip((bias + sum_{ky, kx} w1[ky, kx] * x[2y + ky, 2x + kx]) >> shift, 0, 15)`` in all 16 regions.

    1. Replicate the 12 x 12 block image into the 4 x 4 grid of regions: OR it with itself moved 12 and 24 PEs right,
       then 12 and 24 PEs down.
    2. The 4 x 4 window at stride 2 is the PE's own 2 x 2 block and those of its east, south and south-east neighbours
       (three NEWS moves). Pixel (ky, kx) of the window is bit ``2 (ky % 2) + kx % 2`` of block ``(ky // 2, kx // 2)``.
    3. ``acc1 = bias``; for each of the 16 window pixels, where it is 1, ``acc1 += w1[ky, kx]`` (the weight, 4 bits,
       sign-extended by XOP to the 7 bits of ``acc1``). The weights are resident and differ from region to region.
    4. Requantise to 4 bits.
    """
    d = KernelDraft("conv1", layout.fields)
    b = d.builder
    digit = d.reg("digit")
    with d.part("CONV1: replicate input"):
        for dy, dx in ((0, REGION), (0, 2 * REGION), (REGION, 0), (2 * REGION, 0)):
            b.setp()
            shift_image(b, d.reg("replica"), digit, d.reg("replica_tmp"), dy, dx)
            b.or_(digit, d.reg("replica"))
    east, south, southeast = d.reg("east_block"), d.reg("south_block"), d.reg("southeast_block")
    with d.part("CONV1: window (NEWS)"):
        b.news(east, digit, NEWS_DIR.WEST)
        b.news(south, digit, NEWS_DIR.NORTH)
        b.news(southeast, east, NEWS_DIR.NORTH)
    blocks = ((digit, east), (south, southeast))
    acc1 = d.reg("acc1")
    with d.part("CONV1: multiply-accumulate"):
        b.movi(acc1, bias % (1 << acc1.bits))
        for ky in range(4):
            for kx in range(4):
                b.predicate_from(blocks[ky // 2][kx // 2], 2 * (ky % 2) + kx % 2)
                add_narrow(b, acc1, d.reg(f"w1_{ky}{kx}"), signed=True)
    with d.part("CONV1: ReLU, 4 bits"):
        requantise(b, d.reg("a1"), acc1, shift)
    return finish(d, "CONV1")


def conv2_gather(layout: Layout) -> Launch:
    """Give each CONV2 patch the 5 x 5 x 4 window it needs, in its local PEs (i, j), i, j <= 4.

    Gather: quadrant (a, b) needs CONV1 channels ``4 (2a + b) + s``, which live in its four regions; moving ``a1``
    12 PEs left and up brings them to the quadrant's top-left region, as the four 4-bit slots of ``quadrant_maps``.

    Expand: patch (oy, ox) of a quadrant needs rows 2 oy .. 2 oy + 4 and columns 2 ox .. 2 ox + 4 of the map. Moving
    the map 4 PEs down per step puts row 2 oy + i at local row i of patch row oy (patch rows are 6 PEs apart, a step is
    4: 6 oy - 2 oy = 4 oy); each step's rows are kept under a resident row mask. The same is then done for columns.
    """
    d = KernelDraft("conv2_gather", layout.fields)
    b = d.builder
    a1, maps, tmp = d.reg("a1"), d.reg("quadrant_maps"), d.reg("gather_tmp")
    slot = [view(maps, ACT_BITS * s, ACT_BITS) for s in range(4)]
    with d.part("CONV2: gather channels"):
        b.mov(slot[0], a1)
        shift_image(b, slot[1], a1, tmp, 0, -REGION)
        shift_image(b, slot[2], a1, tmp, -REGION, 0)
        shift_image(b, slot[3], slot[1], tmp, -REGION, 0)
    rows, windows = d.reg("row_expanded"), d.reg("windows")
    cur, cur_tmp = d.reg("expand_cur"), d.reg("expand_tmp")
    with d.part("CONV2: expand windows"):
        for target, source, mask, step in ((rows, maps, "row_mask", (4, 0)), (windows, rows, "col_mask", (0, 4))):
            b.predicate_from(d.reg(f"{mask}0"))
            b.mov(target, source)
            for k in range(1, 4):
                b.setp()
                shift_image(b, cur, source, cur_tmp, *step)
                source = cur
                b.predicate_from(d.reg(f"{mask}{k}"))
                b.mov(target, cur)
            b.setp()
    return finish(d, "CONV2")


def inner_products(d: KernelDraft, layer: str, inputs: Sequence[tuple[int, int]],
                   source: Callable[[int], Register], weights: Callable[[int], Register], acc: Register) -> None:
    """``acc = sum_t weight_t * x_t`` in every PE, for the inputs ``t`` = (PE of the patch that holds x_t, slot).

    Per input: BCAST.SELECT picks the patch PE, BCAST.LOCAL copies its 4-bit value into ``bcast_tmp`` of all 36 PEs
    of the patch (in every patch at once); then, for each weight bit k, where that bit of the PE's resident weight is
    set, ``counter_k += x`` (8 bits). Every 17 inputs (17 x 15 = 255 fits 8 bits) and after the last, the counters
    are flushed: ``acc[k:] += counter_k`` (``acc[3:] -= counter_3``, the sign bit) and reset.

    ``bcast_tmp`` has 8 planes of which BCAST.LOCAL writes 4; planes 4-7 are resident zeros, so the 8-bit counter
    adds read a zero-extended input without an XOP prefix (kept for word identity).
    """
    b = d.builder
    counters = [d.reg(f"counter{k}") for k in range(WEIGHT_BITS)]
    tmp = d.reg("bcast_tmp")
    with d.part(f"{layer}: clear accumulator"):
        b.setp()
        b.movi(acc, 0)
        for counter in counters:
            b.movi(counter, 0)
    for i, (pe, slot) in enumerate(inputs):
        with d.part(f"{layer}: multiply-accumulate"):
            b.setp()
            b.select_broadcast_pe(pe)
            b.broadcast_local(view(tmp, 0, ACT_BITS), source(slot))
            w = weights(i)
            for k, counter in enumerate(counters):
                b.predicate_from(w, k)
                b.add(counter, tmp)
        if (i + 1) % FLUSH_EVERY == 0 or i + 1 == len(inputs):
            with d.part(f"{layer}: counter flush"):
                b.setp()
                for k, counter in enumerate(counters):
                    add_narrow(b, view(acc, k, acc.bits - k), counter, subtract=k == WEIGHT_BITS - 1)
                    b.movi(counter, 0)


def conv2(layout: Layout) -> Launch:
    """``acc2 = sum over the 5 x 5 window and the quadrant's 4 channels of w2 * a1``, in PEs L < 24 of the 64 CONV2
    patches (output channel L, position (oy, ox) of the patch). 100 inputs per output."""
    d = KernelDraft("conv2", layout.fields)
    windows = d.reg("windows")
    inputs = []
    for t in range(CONV2_INPUTS):
        i, j, s = conv2_input(t)
        inputs.append((6 * i + j, s))
    inner_products(d, "CONV2", inputs, lambda s: view(windows, ACT_BITS * s, ACT_BITS),
                   lambda t: d.reg(f"w2_{t:03d}"), d.reg("acc2"))
    return finish(d, "CONV2")


def add_partial_sums(d: KernelDraft, acc: Register, moved: Register, tmp: Register,
                     moves: Sequence[tuple[int, int]]) -> None:
    """``acc += shift(acc, dy, dx)`` for each move, in order: a tree of partial sums folded towards the top-left."""
    b = d.builder
    b.setp()
    for dy, dx in moves:
        shift_image(b, moved, acc, tmp, dy, dx)
        b.add(acc, moved)


def conv2_reduce(layout: Layout, bias: int, shift: int) -> Launch:
    """``a2 = clip((bias + acc2 of the four quadrants) >> shift, 0, 15)``, in quadrant (0, 0): 24 PEs up, 24 left."""
    d = KernelDraft("conv2_reduce", layout.fields)
    acc = d.reg("acc2")
    with d.part("CONV2: add quadrants"):
        add_partial_sums(d, acc, d.reg("acc2_moved"), d.reg("acc2_tmp"), ((-QUADRANT, 0), (0, -QUADRANT)))
    with d.part("CONV2: ReLU, 4 bits"):
        add_constant(d, acc, bias)
        requantise(d.builder, d.reg("a2"), acc, shift)
    return finish(d, "CONV2")


def fc1_distribute(layout: Layout) -> Launch:
    """Rearrange CONV2's 4 x 4 patches of outputs into a 2 x 8 block of patches, and copy it to five such blocks.

    Patch (rr, cc) of a block must hold position (2 rr + cc // 4, cc % 4): CONV2 patch rows 0 and 1 go to block row 0
    (columns 0-3 and 4-7), rows 2 and 3 to block row 1. Moves of 6 PEs (one patch) up and 24 PEs (four patches) right
    do this, each result kept under a resident patch mask; then four moves of 12 PEs down make the copies for blocks
    1 .. 4 (patch rows 2 h, 2 h + 1).
    """
    d = KernelDraft("fc1_distribute", layout.fields)
    b = d.builder
    a2, x = d.reg("a2"), d.reg("fc1_inputs")
    u, v, tmp = d.reg("dist_u"), d.reg("dist_v"), d.reg("dist_tmp")
    with d.part("FC1: distribute inputs"):
        b.mov(x, a2)
        shift_image(b, u, a2, tmp, -6, 0)            # CONV2 row 2 -> block row 1, columns 0-3
        b.predicate_from(d.reg("mask_r1_c0_3"))
        b.mov(x, u)
        b.setp()
        shift_image(b, v, u, tmp, 0, 4 * 6)          # CONV2 row 1 -> block row 0, columns 4-7
        b.predicate_from(d.reg("mask_r0_c4_7"))
        b.mov(x, v)
        b.setp()
        shift_image(b, u, v, tmp, -6, 0)             # CONV2 row 3 -> block row 1, columns 4-7
        b.predicate_from(d.reg("mask_r1_c4_7"))
        b.mov(x, u)
        source = x
        for h in range(1, 5):
            b.setp()
            shift_image(b, v, source, tmp, 2 * 6, 0)
            source = v
            b.predicate_from(d.reg(f"mask_block{h}"))
            b.mov(x, v)
        b.setp()
    return finish(d, "FC1")


def fc1(layout: Layout) -> Launch:
    """``acc3 = sum over the 24 channels of w3 * a2`` at the patch's position, in PEs L < 30 (output 30 h + L)."""
    d = KernelDraft("fc1", layout.fields)
    x = d.reg("fc1_inputs")
    inner_products(d, "FC1", [(t, 0) for t in range(FC1_INPUTS)], lambda _slot: x,
                   lambda t: d.reg(f"w3_{t:02d}"), d.reg("acc3"))
    return finish(d, "FC1")


def fc1_reduce(layout: Layout, bias: int, shift: int) -> Launch:
    """``a3 = clip((bias + acc3 of the 16 positions) >> shift, 0, 15)`` in patch (2 h, 0): 6 PEs up, then 6, 12 and
    24 left (eight patch columns folded in three steps)."""
    d = KernelDraft("fc1_reduce", layout.fields)
    acc = d.reg("acc3")
    with d.part("FC1: add positions"):
        add_partial_sums(d, acc, d.reg("acc3_moved"), d.reg("acc3_tmp"), ((-6, 0), (0, -6), (0, -12), (0, -24)))
    with d.part("FC1: bias, ReLU, 4 bits"):
        add_constant(d, acc, bias)
        requantise(d.builder, d.reg("a3"), acc, shift)
    return finish(d, "FC1")


def fc2(layout: Layout) -> Launch:
    """``data_buffer[k] = sum over the 150 FC1 outputs of (128 + w4[k] * a3)``.

    In each of the 150 PEs: ``product_k = 128 + sum_bit 2^bit (+-) a3`` where bit ``bit`` of the weight is set (four
    predicated adds at plane offset ``bit``, the sign bit subtracted). Then REDUCE.SUM over the 150 PEs, one per logit.
    """
    d = KernelDraft("fc2", layout.fields)
    b = d.builder
    a3 = d.reg("a3")
    products = [d.reg(f"product{k}") for k in range(FC2_OUTPUTS)]
    with d.part("FC2: products"):
        for k, product in enumerate(products):
            b.setp()
            b.movi(product, PRODUCT_OFFSET)
            for bit in range(WEIGHT_BITS):
                b.predicate_from(d.reg(f"w4_{k}"), bit)
                add_narrow(b, view(product, bit, PRODUCT_BITS - bit), a3, subtract=bit == WEIGHT_BITS - 1)
    with d.part("FC2: sum over PEs (REDUCE)"):
        for k, product in enumerate(products):
            b.predicate_from(d.reg("fc1_out_mask"))
            b.reduce(ReductionOp.SUM, product, slot=k)
    return finish(d, "FC2")


def logits_out(layout: Layout) -> tuple[Launch, Launch]:
    """``logits[k] = data_buffer[k] - 150 x 128`` at PE (k // 6, k % 6); two STG launches of 8 planes.

    150 x 128 = 75 x 2^8, so the offset is removed by subtracting 75 from planes 8 .. 15 alone (an 8-bit SUBI).
    """
    offset = PRODUCT_OFFSET * FC1_OUTPUTS
    assert offset % (1 << PRODUCT_BITS) == 0
    d = KernelDraft("fc2_out", layout.fields)
    b = d.builder
    logits = d.reg("logits")
    with d.part("out: logits to PEs"):
        for k in range(FC2_OUTPUTS):
            select_pe(b, k)
            broadcast_slot(b, logits, k)
        b.setp()
        b.subi(view(logits, PRODUCT_BITS, LOGIT_BITS - PRODUCT_BITS), offset >> PRODUCT_BITS)
    with d.part("out: STG"):
        b.store_u8(view(logits, 0, 8))
    low = finish(d, "logits out", unload=True)

    d = KernelDraft("fc2_out_hi", layout.fields)
    with d.part("out: STG"):
        d.builder.store_u8(view(d.reg("logits"), 8, 8))
    return low, finish(d, "logits out", unload=True)
