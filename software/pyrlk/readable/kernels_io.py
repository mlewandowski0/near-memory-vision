"""Input and output: keep the previous frame, load the new one, read the flow field out.

Stream mode (the measured configuration): output u is the flow from frame u to frame u + 1. Frame u is already in the
array, in ``frame_new``, from output u - 1. So an output starts by copying ``frame_new`` into ``frame_prev`` on the
array (``shift_frames``); then only the new frame enters, one region at a time: the host's fetch engine gathers pixel
(r // 3, r % 3) of every 3 x 3 block (a 60 x 60 sub-image of the 180 x 180 frame) into the input buffer, and
``load_region(r)`` writes its 8 bit planes into region r of every PE.

At the end the 24 planes of the field (``field_u`` then ``field_v``, contiguous) leave as three 8-plane read-back
frames, ``store_field_byte(k)`` for k = 0, 1, 2: one byte per PE each, which the host reassembles into (Fu, Fv).
"""

from __future__ import annotations

from builder import PyrKernel
from layout import FIELD_U, FIELD_V, FRAME_NEW, FRAME_PREV, ZERO24


def shift_frames() -> PyrKernel:
    """frame_prev = frame_new in every region: the new frame of the last output becomes this output's old frame."""
    k = PyrKernel("shift_frames")
    with k.each_region():
        k.mov(k.f(FRAME_PREV, 0), k.f(FRAME_NEW, 0))
    return k


def load_region(region: int) -> PyrKernel:
    """frame_new[region] = the 8 bit planes of the input frame now in the buffer (pixel ``region`` of every block).

    LDG copies one bit of every PE's input byte into one plane. The deployed kernel is one LDG inside an 8-iteration
    REPEAT whose stride advances both the plane (destination) and the byte's bit (the source field holds the bit
    index), 4 words instead of 9. ``KernelBuilder.load_u8`` would emit the 8 LDGs unrolled, so the loop is written
    with the IR's ``ldg`` directly.
    """
    k = PyrKernel(f"load_region_{region}")
    plane = k.f(FRAME_NEW, region)
    with k.repeat(8, destination_stride=1, source_stride=1):
        k.program.ldg(plane.address, bit_index=0)
    return k


def zero24() -> PyrKernel:
    """Plane 24 = 0 before the read-back. (The C++ calls it the STG zero source; no later kernel of the output reads
    it: the three read-back kernels read only the field.)"""
    k = PyrKernel("zero24")
    return k.movi(k.f(ZERO24), 0)


def store_field_byte(index: int) -> PyrKernel:
    """Read-back frame ``index``: planes 8 index .. 8 index + 7 of the 24-plane field (field_u, then field_v).

    One STG in an 8-iteration REPEAT (plane and output bit advance together), as for the input.
    """
    k = PyrKernel(f"store_field_byte_{index}")
    u, v = k.f(FIELD_U), k.f(FIELD_V)
    assert v.address == u.stop, "field_v follows field_u: the 24 planes are one run"
    first = u.address + 8 * index
    with k.repeat(8, destination_stride=1, source_stride=1):
        k.program.stg(first, bit_index=0)
    return k
