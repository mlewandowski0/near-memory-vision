"""The five kernels of one MNIST CNN inference (Bose et al., ECCV 2020, two-layer network), in launch order.

    load        digit = LDG(input frame)                                     8-bit, one pixel per PE
    conv        for c in 0..63:  y = maxpool4(clip(conv_c(digit) >> n1, 0, 7)), stored in an FC slot
    fc          for o in 0..9:   data_buffer[o] = sum over PEs of (32 + sum_s w_o(s) * fc_inputs(s))
    fc_out      logits = data_buffer - 32,768 at PEs (k // 6, k % 6); STG of bits 0..7
    fc_out_hi   STG of bits 8..15

Everything is Type-1 (bit-serial) work plus one REDUCE.SUM per output and one BCAST.PE per logit: no MAC lane is
used. A ``b``-bit add takes ``b`` cycles for all 1,024 pixels at once, so the cost of the CONV layer is set by how many
bits are added per channel, which ``conv_plan`` keeps small.
"""

from __future__ import annotations

from cereals.program import Register
from cnn_common import (
    KernelDraft,
    Launch,
    add_narrow,
    broadcast_slot,
    finish,
    mov_narrow,
    requantise,
    select_pe,
    shift_image,
    view,
)
from sim.golden_module import NEWS_DIR
from sim.simulator_ir import ReductionOp

from .conv_plan import TAPS, ConvPlan
from .layout import ACT_BITS, CHANNELS, CLASSES, IMAGE, LOGIT_BITS, POOL, SLOTS, Layout, item_name, tap_name

#: Each PE's FC sum starts at 32, so that 32 + (4 inputs of at most 7, times -1, 0 or +1) is in 4 .. 60: an
#: unsigned 6-bit number, which REDUCE.SUM needs. The offset of all 1,024 PEs is 32 x 1,024 = 2^15.
FC_OFFSET = 32


def load(layout: Layout) -> Launch:
    """``tap11 = digit``: eight LDGs move the input frame's 8 bit planes into the PEs (10 cycles each)."""
    d = KernelDraft("load", layout.fields)
    with d.part("load: digit (LDG)"):
        d.builder.load_u8(view(d.reg(tap_name(1, 1)), 0, 8))
    return finish(d, "load", frame=True)


# ── CONV ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def make_taps(d: KernelDraft) -> None:
    """``tap(i, j)[y, x] = digit[y + i - 1, x + j - 1]``: the 16 values of the 4 x 4 window at every PE.

    Fifteen one-PE NEWS moves of 8 bits: the three column moves of the digit, then the row moves of each column copy.
    The zeros that NEWS shifts in at the array edge, and the zeros of the frame beyond the 32 x 32 digit, are the
    layer's padding (1 before, 2 after).
    """
    b = d.builder
    tap = {(i, j): view(d.reg(tap_name(i, j)), 0, 8) for i in range(4) for j in range(4)}
    b.news(tap[1, 2], tap[1, 1], NEWS_DIR.WEST)
    b.news(tap[1, 3], tap[1, 2], NEWS_DIR.WEST)
    b.news(tap[1, 0], tap[1, 1], NEWS_DIR.EAST)
    for j in range(4):
        b.news(tap[2, j], tap[1, j], NEWS_DIR.NORTH)
        b.news(tap[3, j], tap[2, j], NEWS_DIR.NORTH)
        b.news(tap[0, j], tap[1, j], NEWS_DIR.SOUTH)


def item(d: KernelDraft, plan: ConvPlan, k: int, planes: int | None = None) -> Register:
    """The register of plan item ``k``, seen as ``planes`` planes (its written width by default)."""
    return view(d.reg(item_name(k)), 0, plan.width[k] if planes is None else planes)


def sum_items(d: KernelDraft, plan: ConvPlan, items: tuple[int, ...], dst: Register) -> None:
    """``dst = sum of the items``. The first add is three-address (``dst = a + b``) and reads ``a`` at the width of
    ``dst``: the planes above ``a``'s own width are its register's zero headroom (``conv_plan.need``)."""
    b = d.builder
    if len(items) == 1:
        mov_narrow(b, dst, item(d, plan, items[0]))
        return
    add_narrow(b, item(d, plan, items[0], dst.bits), item(d, plan, items[1]), into=dst)
    for k in items[2:]:
        add_narrow(b, dst, item(d, plan, k))


def shared_sums(d: KernelDraft, plan: ConvPlan) -> None:
    """``term_t = item_a + item_b`` for every shared term, in plan order, then ``box = sum of all 16 taps``."""
    b = d.builder
    b.setp()
    for t, (a, bb) in enumerate(plan.terms):
        target = item(d, plan, TAPS + t)
        add_narrow(b, item(d, plan, a, target.bits), item(d, plan, bb), into=target)
    sum_items(d, plan, plan.box_items, view(d.reg("box"), 0, plan.box_width))


def convolve(d: KernelDraft, plan: ConvPlan, c: int) -> None:
    """``conv = conv_c(digit) = Box - 2 * sum(items of c)`` (negated if ``c`` sums its +1 taps).

    Times two is free: ``conv[1:] = box[1:] - sum`` and ``conv[0] = box[0]``, i.e. ``(Box >> 1 - sum) * 2 + Box & 1``,
    one subtraction written three-address into the planes of ``conv`` above its lowest. ``box`` has one more plane
    than Box needs, always zero, because the subtraction reads it at the width of ``conv``.
    """
    b = d.builder
    w = plan.conv_width
    conv, box = d.reg("conv"), d.reg("box")
    items = plan.channel_items[c]
    if not items:
        b.mov(conv, box)
    else:
        if len(items) == 1:
            subset = item(d, plan, items[0])
        else:
            subset = view(d.reg("channel_sum"), 0, plan.sum_width[c])
            sum_items(d, plan, items, subset)
        add_narrow(b, view(box, 1, w - 1), subset, into=view(conv, 1, w - 1), subtract=True)
        b.mov(view(conv, 0, 1), view(box, 0, 1))
    if plan.negate[c]:
        b.neg(conv, conv)


def max_pool(d: KernelDraft) -> None:
    """``pooled = max over the 4 x 4 window starting at each PE``, by four shift-and-compare steps: with the image
    moved 1 and then 2 columns west, then 1 and 2 rows north. After them, the top-left PE of each 4 x 4 block holds
    the block's maximum (the other PEs hold maxima of overlapping windows, which are not used).

    A step is ``pooled = max(pooled, shifted)``: ``difference = pooled - shifted`` over 4 planes (``pooled``'s fourth
    plane is always zero, so both are read as non-negative 4-bit numbers), and where its sign plane is set the
    shifted value is copied in.
    """
    b = d.builder
    pooled = view(d.reg("pooled"), 0, ACT_BITS)
    pooled_4 = d.reg("pooled")
    shifted, tmp, difference = d.reg("shifted"), d.reg("shift_tmp"), d.reg("difference")
    for dy, dx in ((0, -1), (0, -2), (-1, 0), (-2, 0)):
        b.setp()
        shift_image(b, shifted, pooled, tmp, dy, dx)
        add_narrow(b, pooled_4, shifted, into=difference, subtract=True)
        b.predicate_from(difference, ACT_BITS)
        b.mov(pooled, shifted)
    b.setp()


def store_pooled(d: KernelDraft, c: int) -> None:
    """Move the block maxima of channel ``c`` to offset ``(jy, jx) = divmod(c % 16, 4)`` of their block, and keep them
    in slot ``c // 16`` of ``fc_inputs`` (only where ``block_mask_jy_jx`` is set)."""
    b = d.builder
    j, slot = c % (POOL * POOL), c // (POOL * POOL)
    pooled = view(d.reg("pooled"), 0, ACT_BITS)
    if j == 0:
        source = pooled
    else:
        source = d.reg("moved")
        shift_image(b, source, pooled, d.reg("shift_tmp"), j // POOL, j % POOL)
    b.predicate_from(d.reg(f"block_mask_{j // 4}{j % 4}"))
    b.mov(view(d.reg("fc_inputs"), ACT_BITS * slot, ACT_BITS), source)
    b.setp()


def conv(layout: Layout, plan: ConvPlan, shift: int) -> Launch:
    """The whole first layer, CONV + ReLU + 3 bits + 4 x 4 max pool, for all 64 channels, in one launch.

    ``shift`` is ``n1`` of the trained network: ``y = clip(conv >> n1, 0, 7)``.
    """
    d = KernelDraft("conv", layout.fields)
    b = d.builder
    with d.part("CONV: taps (NEWS)"):
        make_taps(d)
    with d.part("CONV: shared sums and box"):
        shared_sums(d, plan)
    pooled = view(d.reg("pooled"), 0, ACT_BITS)
    for c in range(CHANNELS):
        with d.part("CONV: channel sums"):
            b.setp()
            convolve(d, plan, c)
        with d.part("CONV: ReLU, 3 bits"):
            requantise(b, pooled, d.reg("conv"), shift)
        with d.part("POOL: 4 x 4 maximum"):
            max_pool(d)
        with d.part("POOL: store as FC inputs"):
            store_pooled(d, c)
    return finish(d, "CONV + pool")


# ── FC ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def fully_connected(layout: Layout) -> Launch:
    """``data_buffer[o] = 2^15 + logit_o`` for the ten outputs.

    Each PE adds its four inputs where their weight is +1 and subtracts them where it is -1 (one predicated add or
    subtract per slot and sign, 6 bits each), then REDUCE.SUM adds the 1,024 PEs of the digit region through the
    reduction tree into data-buffer slot ``o``. The +32 offset per PE keeps every PE's value non-negative.
    """
    d = KernelDraft("fc", layout.fields)
    b = d.builder
    fc_sum, inputs = d.reg("fc_sum"), d.reg("fc_inputs")
    for o in range(CLASSES):
        with d.part("FC: products"):
            b.setp()
            b.movi(fc_sum, FC_OFFSET)
            for s in range(SLOTS):
                x = view(inputs, ACT_BITS * s, ACT_BITS)
                b.predicate_from(d.reg(f"fc_plus_{o}_{s}"))
                add_narrow(b, fc_sum, x)
                b.predicate_from(d.reg(f"fc_minus_{o}_{s}"))
                add_narrow(b, fc_sum, x, subtract=True)
        with d.part("FC: sum over PEs (REDUCE)"):
            b.predicate_from(d.reg("region"))
            b.reduce(ReductionOp.SUM, fc_sum, slot=o)
    return finish(d, "FC")


def logits_out(layout: Layout) -> tuple[Launch, Launch]:
    """``logits[k] = data_buffer[k] - 2^15`` at PE (k // 6, k % 6), then two STG launches of 8 planes each.

    BCAST.PE writes slot ``k`` into the one PE that ``select_pe`` enables. The offset 2^15 is removed by flipping
    plane 15: the reduced value ``2^15 + logit`` lies in 0 .. 2^16 - 1, and inverting its top bit gives the 16-bit
    two's complement of ``logit``. An output frame carries 8 bits per pixel, so the 16-bit logits leave in two
    launches, each followed by an UNLOAD.DRAM of the 2 x 8-pixel window that holds them.
    """
    assert FC_OFFSET * IMAGE * IMAGE == 1 << (LOGIT_BITS - 1)
    d = KernelDraft("fc_out", layout.fields)
    b = d.builder
    logits = d.reg("logits")
    with d.part("out: logits to PEs"):
        for k in range(CLASSES):
            select_pe(b, k)
            broadcast_slot(b, logits, k)
        b.setp()
        b.xori(view(logits, LOGIT_BITS - 1, 1), 1)
    with d.part("out: STG"):
        b.store_u8(view(logits, 0, 8))
    low = finish(d, "logits out", unload=True)

    d = KernelDraft("fc_out_hi", layout.fields)
    with d.part("out: STG"):
        d.builder.store_u8(view(d.reg("logits"), 8, 8))
    return low, finish(d, "logits out", unload=True)
