# How it works

Cereals is one instruction stream driving a grid of patches. Each patch is a wide memory shared by 36 bit-serial PEs and four int8 MAC lanes. NEWS links, reductions and broadcasts move data across the array, and a CPU on the same chip loads the kernels and streams frames in and results out.
{: .lead }

## The one-minute model

<figure class="ll-fig" markdown>
[![The Cereals architecture](../assets/figures/architecture.png)](../assets/figures/architecture.png)
<figcaption>(a) The array and its system interface. (b) One patch. (c) Its scratchpad memory: M
words of S² bits, one bit plane per word. (d) Type-1 bit-serial execution with a predicate per PE.
(e) Type-2 execution: the same words read as packed int8 values feed the MAC lanes. (f) The data
register that carries NEWS, reduction and I/O traffic. Click to enlarge.</figcaption>
</figure>

1. **One instruction stream.** A sequencer holds the kernels in its instruction memory and issues
   one instruction at a time to every patch.
2. **Patches.** The array is a grid of P patches. Each has S × S PEs, one shared scratchpad
   of M words × S² bits, and T multiply–accumulate lanes.
3. **Two execution modes over one memory.** *Type-1* instructions run bit-serially on every PE:
   one bit plane per cycle, at a width chosen by the instruction. *Type-2* instructions read the
   same memory as packed int8 words and run on the shared MAC lanes.
4. **Moving and combining data.** NEWS moves a plane one PE in any direction, across patch borders.
   A central reducer sums or combines values from the whole array; broadcasts send scalars back.
5. **The host.** Four Arm cores on the same chip load kernels over AXI-Lite and stream frames in
   and results out over two AXI streams with DMA.

## Watch a kernel run

The same edge filter as in the [PPA primer](../motivation/ppa-primer.md), on a small Cereals of 3 × 3
patches, cycle by cycle. The memory in the middle is one patch's: 36 columns, one per PE, and one row per
bit plane. Watch the rows being written one at a time, the image shift east across patch borders, and the
predicate deciding which PEs write. Click any PE to inspect its memory.

--8<-- "docs/includes/widgets/mini.html"

The toy executes the instruction set of the real design with its costs per instruction. When it finishes, it
compares the memory of every PE with the result of the Python simulator for the same program.

## The deployed configuration

The deployed design is Cereals v1, the KV260 image of 25 October 2026
([release](../../hardware/fpga/release_cereals_v1_2026_10_25/README.md)).

| Quantity | Cereals v1 value |
|---|---:|
| Patch side, S | 6 PEs |
| Patches, P | 100 (10 × 10) |
| PEs | 3,600 (60 × 60) |
| Memory per PE, M | 1,024 bits |
| MAC lanes per patch, T | 4 signed int8 lanes, 24-bit accumulators (400 in total) |
| Clock | 200 MHz for the array and 400 MHz for the patch memories, on the AMD Kria KV260 |
| Host | four Arm Cortex-A53 cores at {{ num("proto.a53_clock") }}, Linux, C++ runtime |
| Instruction memory | 8,192 32-bit words |
| Host streams | two 128-bit AXI streams, with an I/O subsystem that holds a 512 KB on-chip store |

On the FPGA, each patch memory is one block RAM of 1,024 × 36 bits, double-pumped: it runs at twice
the array clock, so it serves two reads and one write in every array cycle. The earlier 48 × 48
image of 30 September 2026 (8 × 8 patches, 2,304 PEs) used two mirrored block RAMs per patch for the
same ports; several workload pages and results on this site still describe that image and say so.
The [architecture reference](../architecture.md) records every parameter, checked against the RTL.

## Read in order

| Page | What it explains | Animation |
|---|---|---|
| [Patches and patch memory](patches.md) | why 36 PEs share one memory, and the bit-plane layout | patch structure |
| [The programmer's view](programmers-view.md) | why the patches disappear for Type-1 code | equivalent model, bit-plane explorer |
| [Type-1 bit-serial arithmetic](type1.md) | one bit plane per cycle, precision per instruction | a real DIP sequence |
| [Predication](predication.md) | per-PE conditions in a SIMD array | thresholding |
| [Neighbours, reductions, broadcast](communication.md) | NEWS, the central reducer, broadcasts | two clips |
| [Virtual patching](virtual-patching.md) | more pixels than PEs, and more PEs than pixels | resolution sweep, seams |
| [Type-2 shared MACs](type2.md) | packed int8 arithmetic on the same memory | IMPORT, MAC, EXPORT |
| [Systolic mode](systolic.md) | an output-stationary dataflow over the patch grid | |
| [Host, I/O and the CPU next door](host-io.md) | how frames, weights and results move | |
| [Programming model and ISA tour](programming-model.md) | the sequencer, instruction classes, loops and costs | |

Next: [patches and patch memory](patches.md).
