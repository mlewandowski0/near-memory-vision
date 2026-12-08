# Memory is the chip

In the placed and routed 45 nm Cereals v1, SRAM is {{ num("asic45.sram_share") }} of the area taken by cells and memories. The 1-bit ALUs are almost free; the bits they work on are not. So Cereals gives every PE a large memory, builds it from wide macros shared by groups of PEs, and shares the multipliers too.
{: .lead }

## The bits, not the processors, set the cost

We placed and routed Cereals v1, 60 × 60 PEs with 1,024 bits each and four MAC lanes per patch, in an open
45 nm flow ([details](../results/area.md)). Of its {{ num("asic45.cell_macro") }} of cells and memories, the 100
patch memories take {{ num("asic45.patch_sram") }} and the logic of all 100 patches only
{{ num("asic45.patch_logic") }}; most of the rest is the 512 KiB I/O store ({{ num("asic45.store") }}).
{{ badge("asic") }}

Spreading the same memory over more PEs shifts the balance but does not remove it: sixteen times as many PEs, with a
sixteenth of the memory each, cost {{ num("asic45.sweep.growth") }} the area. {{ badge("asic") }}

Meanwhile the workloads want more memory, not less: PixelRNN on SCAMP-5 is limited by the state
each pixel can hold [@So_2024_CVPR], and a small vision transformer has
{{ num("fvit.params") }} int8 parameters plus its activations. The design question is therefore not
"how many processors?" but "how should a fixed amount of memory be organised and shared?"

## What a memory macro looks like

{{ video("sram_macro") }}

A standard SRAM macro is a block of *M rows* by *W bits*. Every access reads or writes one whole
row. The row decoder, the sense amplifiers, the write drivers and the control logic are paid once
per macro and shared by all W columns.

Giving every PE its own memory would mean an *M × 1* macro per PE: 36 decoders, 36 sets of sense
amplifiers and 36 control blocks to read 36 bits. The periphery would dominate, and memory
generators do not even build 1-bit-wide macros. A CACTI model of the 45 nm memories finds no valid
organisation for a 1-bit-wide array; the area per stored bit falls from {{ num("cacti.bit8") }} at
8 bits wide to {{ num("cacti.bit16") }} at 16, {{ num("cacti.bit36") }} at 36 and
{{ num("cacti.bit72") }} at 72. {{ badge("asic") }}

So Cereals gives a group of PEs one *M × 36* memory, **one bit per PE in every row**: row *k*
holds bit *k* of all 36 PEs, and a single read feeds every one of them. That group is the
[patch](../architecture/patches.md). One 1,024 × 36 macro, the memory of a whole patch, is
{{ num("cacti.macro36") }}.

The same organisation fits FPGAs: the KV260's block RAMs are 1,024 words of 36 bits, which is why
the FPGA design has 6 × 6 PEs per patch and 1,024 bits per PE.

## Share the multipliers too

The area of a multiplier grows roughly with the square of its operand width; at 45 nm an 8-bit
multiplier occupies about eight times the area of an 8-bit adder [@energy_problem_horowitz].
Replicating one at every PE would reduce the number of PEs that fit in a given area, so Cereals
shares *T* multiply–accumulate lanes across each patch instead.

The trade is favourable. In the 45 nm layout of Cereals v1, the four int8 lanes of every patch, with their
accumulators and the IMPORT / EXPORT logic, are {{ num("asic45.t2_share") }} of the patch logic and
{{ num("asic45.t2_share_cm") }} of the chip's cells and memories, and the 400 lanes complete 400
multiply–accumulates per cycle. Done bit-serially, one signed 8-bit multiply–accumulate takes
{{ num("mac.bitserial_cycles") }} cycles, so the shared lanes give {{ num("mac.gain") }} the multiply–accumulate
throughput of all PEs working bit-serially. {{ badge("asic") }}

!!! success "The principle"
    Design around memory: give pixels a lot of it, build it from wide macros shared by a group of
    PEs, keep the processors tiny, share the expensive arithmetic, and let software decide how the
    bits are used.

Next: [three levels for three scopes](three-levels.md).
