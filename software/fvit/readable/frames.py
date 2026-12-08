"""The two plain frame kernels: LDG of a fetched frame into a slot, and STG of a slot into the capture memory.

A full input frame is 60 x 60 bytes, one per PE; LDG bit i writes bit i of each PE's byte to one plane, so 8 LDGs
load a slot (8 planes). STG is the reverse into the capture memory, which UNLOAD.DRAM sends to the host (or
SPILL.CHIP to the store). Each LDG costs 12 cycles and each STG 11 plus the capture fence (10 x 10 patches).
"""

from __future__ import annotations

from functools import lru_cache

from cereals.program import Kernel

from layout import bind, builder


@lru_cache(maxsize=None)
def load_frame(field: str, first_slot: int) -> Kernel:
    """Bits 0..7 of each PE's byte of the fetched frame -> slot ``first_slot`` of ``field``."""
    b = builder(f"load_frame[{field} slot {first_slot}]")
    b.setp()
    b.load_u8(bind(b, field).view(8 * first_slot, 8))
    return b.build()


@lru_cache(maxsize=None)
def store_frame(field: str, first_slot: int) -> Kernel:
    """Slot ``first_slot`` of ``field`` -> bits 0..7 of the capture memory (the latent read-back)."""
    b = builder(f"store_frame[{field} slot {first_slot}]")
    b.setp()
    b.store_u8(bind(b, field).view(8 * first_slot, 8))
    return b.build()
