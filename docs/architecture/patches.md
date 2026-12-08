# Patches and patch memory

A patch is 36 PEs that share one memory of 1,024 words × 36 bits. Word k holds bit k of all 36 PEs, so a single read hands every PE its bit in the same cycle, and a b-bit value occupies b consecutive words.
{: .lead }

{{ video("patch_structure") }}

## From image to patches

A 60 × 60 image is split into 10 × 10 patches of 6 × 6 pixels on the deployed Cereals v1 array (the
animation above shows the earlier 48 × 48 array, 8 × 8 patches). Each PE holds one pixel of its patch
(more than one with [virtual patching](virtual-patching.md)). Each patch is:

- a **memory block** of M = 1,024 words, each S² = 36 bits wide;
- a **SIMD core** of 36 bit-serial PEs, each a 1-bit ALU with a carry and a predicate;
- a little **patch logic**: the instruction register that receives instructions from the
  sequencer, the NEWS links to neighbouring patches, a data register for reductions and I/O, and
  four int8 MAC lanes ([Type-2](type2.md)).

All 100 patches execute the same instruction in lock-step: 3,600 PEs, one instruction stream.

## The bit-plane layout

Logically each PE owns M independent bits. A separate narrow memory for every PE would be
inefficient, because SRAM and FPGA memory blocks are built to read and write wide words
([memory is the chip](../design/memory-first.md)). Cereals therefore stores the memory of all 36
PEs of a patch in one wide memory, **bit-sliced**:

- each 36-bit word holds the same bit position for every PE in the patch, a *bit plane*;
- a b-bit value of a PE occupies b consecutive words, least-significant bit first;
- an 8-bit image occupies 8 words: the first holds bit 0 of all 36 pixels, the next bit 1, and
  so on.

This is the vertical layout that processing-in-memory systems use for bulk bitwise computation
[@seshadri_-dram_2020; @simdram]. It lets each PE work bit-serially while the memory is built from
ordinary wide-word structures.

| Address | Contents (one bit per PE, 36 PEs) |
|---|---|
| A | bit 0 of variable x, for PEs 0 … 35 |
| A + 1 | bit 1 of x |
| … | … |
| A + b − 1 | bit b − 1 of x (the sign bit, if x is signed) |

## Two reads and one write per cycle

Each patch scratchpad behaves as a 1,024 × 36-bit memory with two read ports and one write port
(2R1W). In one cycle two source words are read, their bits are distributed to the 36 PE ALUs, and
the resulting 36-bit word is written back. On the FPGA this is one block RAM per patch, double-pumped:
it runs at 400 MHz, twice the 200 MHz array clock, and serves both reads and the write in each array
cycle. (The 30 September 2026 48 × 48 image used two mirrored block RAMs instead; the copies added
ports, not capacity.) The logical capacity of the whole array is 450 KiB (288 KiB at 48 × 48).

Importantly, the M bits of a PE need not belong to a single pixel. How a program assigns them to
image locations is the subject of [virtual patching](virtual-patching.md).

Next: [the programmer's view](programmers-view.md).
