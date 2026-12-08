"""Stage 1, depth from focus: 32 focal slices in, a depth label and an "observed" flag per pixel out.

What it computes (the contract ``tools/belief_propagation/focus_fixed.py``, ``streaming_focus(stack, 10)``)
-----------------------------------------------------------------------------------------------------------
For every slice ``k`` (0..31) and pixel, the modified Laplacian, a sharpness measure::

    response = |2 I - W - E| + |2 I - N - S|          (W, E, N, S: the four neighbours, 0 outside the image)

and, streaming over the slices, per pixel the largest response (``peak``) and the first slice reaching it
(``label``, the depth estimate), with the responses of the slices before and after the peak (``left``,
``right``). After the last slice the *confidence threshold* ``t`` is the largest value with at least
ceil(14,400 / 4) = 3,600 peaks >= t, and a pixel is ``observed`` where ``peak >= t`` and ``peak > 0``.

How it runs on the array
------------------------
The 120 x 120 frame is four 60 x 60 lane frames (``layout.LANES``); the host's fetch engine cuts them out of the
stack (row stride 240, column step 2), and each is loaded with eight LDG (one per bit). A Laplacian neighbour is
either another lane of the same PE (read in place) or a lane of the adjacent PE (one NEWS move); NEWS shifts in
zeros at the array edge, which is exactly the contract's zero padding.

The threshold needs a count over the whole image. It is found bit by bit, most significant first: for each
candidate, every PE counts its lanes below the candidate, REDUCE.SUM adds the counts of all 3,600 PEs, BCAST.PE
sends the sum back to every PE, and every PE decides the bit. Nothing is read back to the host.

Launches: ``init`` once; per slice ``load(0..3)`` and ``slice_update``; ``threshold`` (with the final clear) once.
"""

from __future__ import annotations

from cereals import ALUOps, Kernel, ReductionOp

from . import arith
from . import layout as L
from .neighbours import lane_neighbour, value_from

SLICES = 32
#: The response is kept exact in 10 bits (0..1,020); ``focus_fixed`` calls this response_bits = 10.
RESPONSE_BITS = 10
#: Pixels of the image: the threshold keeps at least a quarter of them.
PIXELS = 120 * 120
#: The threshold's target count, ceil(PIXELS / 4) = 3,600.
TARGET = (PIXELS + 3) // 4
#: Bits of the image-wide count (0..14,400).
COUNT_BITS = PIXELS.bit_length()
#: A candidate bit is kept when count_below <= PIXELS - TARGET, i.e. when count_below - KEEP_LIMIT < 0.
KEEP_LIMIT = PIXELS - TARGET + 1
#: Data-buffer slot that receives the reduction (the kernels have no constants there).
REDUCE_SLOT = 0


def init() -> Kernel:
    """Clear everything the stage uses (``scratch = 0``, ``inputs = 0``) and load ``keep_limit = 10,801``.

    The PE memory holds the previous depth map's state, so every field the stage reads must start at zero.
    """
    f, b = L.FOCUS, L.new_kernel("focus.init")
    b.setp(label="focus init: zero scratch and inputs")
    for region in f.scratch:
        arith.zero(b, region)
    arith.zero(b, L.INPUTS)
    arith.constant(b, f.keep_limit, KEEP_LIMIT)
    return b.build()


def load(lane: int) -> Kernel:
    """``pixel[lane] = frame`` (planes 1..8): one LDG per bit of the 60 x 60 lane frame in the input slot.

    The sample goes to planes 1..8 of a 12-plane field whose planes 0 and 9..11 stay zero, so the same field read
    at offset 0 is ``2 I`` and at offset 1 is ``I``, both zero-extended: the Laplacian needs no copies.
    """
    f, b = L.FOCUS, L.new_kernel(f"focus.load{lane}")
    b.setp(label=f"focus: LDG lane {lane} of the current focal slice")
    for bit in range(8):
        b.program.ldg(f.pixel[lane].bit(1 + bit), bit_index=bit)   # LDG to one plane (load_u8 needs a field at bit 0)
    return b.build()


def _response(b, lane: int) -> None:
    """``response = |2I - W - E| + |2I - N - S|`` for one lane (0..1,020; plane 10 stays zero)."""
    f = L.FOCUS
    for pair, fetched, out in ((("W", "E"), f.from_west_east, f.response), (("N", "S"), f.from_north_south,
                                                                                f.response_ns)):
        operands = []
        for d in pair:
            other, outside = lane_neighbour(lane, d)
            pixel = f.pixel[other]
            if outside:
                value_from(b, fetched.view(0, 8), pixel.view(1, 8), d)   # that lane of the adjacent PE, one hop
                operands.append(fetched)
            else:
                operands.append(pixel.view(1, 11))                  # another lane of this PE: I, read in place
        b.mov(f.work, f.pixel[lane].view(0, 11))                    # 2 I
        for operand in operands:
            b.sub(f.work, operand)
        b.abs(out, f.work)
    b.add(f.response, f.response_ns)


def _streaming_update(b, lane: int) -> None:
    """One slice of the streaming argmax, exactly ``focus_fixed.streaming_focus``::

        right = response              where pending        (the slice after the old peak)
        better = response > peak
        left, right, label, peak = previous, 0, k, response   where better
        pending, previous = better, response
    """
    f, r = L.FOCUS, L.FOCUS.response
    b.predicate_from(f.pending[lane])
    b.mov(f.right[lane], r.view(0, RESPONSE_BITS))
    b.setp().mov(f.difference, f.peak[lane]).sub(f.difference, r)   # plane 10 (sign): response > peak
    b.predicate_from(f.difference, bit=10)
    b.mov(f.left[lane], f.previous[lane].view(0, RESPONSE_BITS))
    b.movi(f.right[lane], 0)
    b.mov(L.LABEL[lane], f.slice_index)                            # the label is written straight into the inputs
    b.mov(f.peak[lane], r)
    b.setp()
    b.mov(f.pending[lane], f.difference.view(10, 1))
    b.mov(f.previous[lane], r)


def slice_update() -> Kernel:
    """For each lane: the response of this slice, then the streaming update; finally ``slice_index += 1``.

    A separate launch from ``load(3)``: the input slot of lane 3 is freed only when the kernel that loaded it ends,
    so loading and updating in one launch would hold the slot for the whole update and stall the fetch engine.
    """
    b = L.new_kernel("focus.slice")
    for lane in range(4):
        b.setp(label=f"focus slice: lane {lane} response and streaming update")
        _response(b, lane)
        _streaming_update(b, lane)
    b.setp().addi(L.FOCUS.slice_index, 1)
    return b.build()


def threshold(*, clear: bool = True) -> Kernel:
    """The confidence threshold, the observed flags and the patch masks; then the scratch is cleared.

    Threshold, MSB first (``focus_fixed.top_quarter_threshold``)::

        for bit = 9 .. 0:
            candidate = threshold | 2^bit
            below     = sum over the whole image of [peak < candidate]       (REDUCE.SUM, then BCAST.PE)
            if below <= PIXELS - TARGET:  threshold = candidate              (at least TARGET peaks >= candidate)

    Then ``observed = (peak >= threshold) and (peak > 0)`` per lane, and the two patch masks used by ``restrict``.

    ``clear``: the deployed kernel ends by clearing the stage's scratch (``clear=False`` builds it without, for the
    report's measurement of that part; the deployed program always has it).
    """
    f, b = L.FOCUS, L.new_kernel("focus.threshold")
    b.setp(label="focus threshold: MSB-first count search, REDUCE.SUM + BROADCAST.PE")
    for bit in reversed(range(RESPONSE_BITS)):
        b.setp()
        b.mov(f.candidate, f.threshold)
        b.movi(f.candidate.view(bit, 1), 1)                       # the threshold's bit is still zero
        b.movi(f.below, 0)
        for lane in range(4):
            b.mov(f.difference, f.peak[lane]).sub(f.difference, f.candidate)
            b.predicate_from(f.difference, bit=10)                # peak < candidate
            b.addi(f.below, 1)
            b.setp()
        b.reduce(ReductionOp.SUM, f.below, slot=REDUCE_SLOT)
        # BCAST.PE of the reduction's data-buffer slot. KernelBuilder.broadcast would allocate a kernel constant;
        # here the slot is the reduction result, so the instruction is emitted directly.
        b.program.broadcast(f.total.address, REDUCE_SLOT, f.total.bits)
        b.sub(f.total, f.keep_limit)                              # sign: below < KEEP_LIMIT
        b.predicate_from(f.total, bit=COUNT_BITS)
        b.movi(f.threshold.view(bit, 1), 1)
    for lane in range(4):
        b.setp(label=f"focus observed flag, lane {lane}")
        b.movi(L.OBSERVED[lane], 1)
        b.mov(f.difference, f.peak[lane]).sub(f.difference, f.threshold)
        b.predicate_from(f.difference, bit=10).movi(L.OBSERVED[lane], 0)      # peak < threshold
        b.setp().mov(f.difference, f.peak[lane]).subi(f.difference, 1)
        b.predicate_from(f.difference, bit=10).movi(L.OBSERVED[lane], 0)      # peak == 0
    b.setp(label="patch-local masks from predicate immediates")
    b.movi(L.NOT_COLUMN0, 0).movi(L.NOT_ROW5, 0)
    # PI.AND with a row mask and a column mask (bit i = row / column i of the 6 x 6 patch).
    b.predicate_immediate(ALUOps.AND, 0b111111, 0b111110).movi(L.NOT_COLUMN0, 1)   # column != 0
    b.predicate_immediate(ALUOps.AND, 0b011111, 0b111111).movi(L.NOT_ROW5, 1)      # row != 5
    b.setp()
    if clear:
        # Clear the scratch again, so that the PE memory is exactly what the older input path (four LDG kernels of
        # packed (observed, label) frames) left: an exact-state check of the focus stage. The output does not
        # depend on it (the report runs the program without it). The SETP repeats the one above: the clear was a
        # separate segment of the deployed generator, launched together with the threshold.
        b.setp(label="focus clear: scratch back to zero")
        for region in f.scratch:
            arith.zero(b, region)
    return b.build()
