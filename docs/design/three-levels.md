# Three levels for three scopes

Vision operations act on a pixel, on a neighbourhood, or on the whole frame. Cereals has a level of hardware for each: bit-serial PEs, patches of PEs that share memory and multipliers, and array-wide reductions and broadcasts. Four parameters, `(S, P, M, T)`, describe an instance.
{: .lead }

## Matching the hardware to the scope of an operation

| Scope | Typical operations | Cereals level | Hardware |
|---|---|---|---|
| **Pixel** | thresholds, comparisons, small sums, state updates, shifts to neighbours | **PE** | a 1-bit ALU with carry and predicate, M bits of memory, NEWS links |
| **Neighbourhood** | convolutions and filters over larger windows, patch embeddings, per-patch statistics, dense int8 products | **Patch** of S × S PEs | one shared M × S² memory, T int8 MAC lanes, a patch broadcast |
| **Frame** | image statistics, counts, global thresholds, pooling, normalising sums in attention | **Array** of P patches | a central reducer, a global broadcast, input and capture buffers |

Simple kernels run efficiently on the neighbour-connected bit-serial PEs, which offer flexible
precision and stay small, so many fit. Operations over larger neighbourhoods, such as the patch
embeddings of a transformer, exceed what a PPA pixel can hold and compute, and are served by the
patch's shared memory and multipliers. Frame-wide information exchange uses the array-wide
collectives.

<figure class="ll-fig" markdown>
[![The Cereals architecture: the array and its system interface, an expanded patch, its scratchpad memory, Type-1 and Type-2 execution, and the data/NEWS path](../assets/figures/architecture.png)](../assets/figures/architecture.png)
<figcaption>The Cereals architecture (the paper's main figure). <b>(a)</b> A sequencer issues
one instruction stream to a grid of P = P<sub>x</sub>P<sub>y</sub> patches; input and capture
buffers connect the fabric to the host, and a central reducer combines results from all patches.
<b>(b)</b> One patch, drawn with S = 4 and T = 2 for clarity. <b>(c)</b> The scratchpad holds M
words of S² bits; each word is a bit plane containing the same bit of every PE's value.
<b>(d)</b> Type-1 bit-serial execution: every PE combines one bit of each operand per cycle, and its
predicate decides whether the result is written. <b>(e)</b> Type-2 execution: the same memory
words, read as packed int8 values, feed T MAC lanes. <b>(f)</b> A data register in each patch
carries values to and from neighbouring patches (NEWS), the reduction network and the I/O
buffers.</figcaption>
</figure>

## Four parameters describe an instance

Cereals is a family of designs. A configuration is the tuple **(S, P, M, T)**, and the number of
PEs is N<sub>PE</sub> = P · S².

| Parameter | Meaning | Raising it | Lowering it | Cereals v1 |
|---|---|---|---|---|
| **S**, patch side | S × S PEs per patch | fewer patches, so cheaper loads, stores and reductions; but a wider memory word and patch datapath | the reverse; the right value depends on the memories available in the technology | 6 (36 PEs) |
| **P**, patches | P<sub>x</sub> × P<sub>y</sub> grid | more PEs and more parallel work | shorter global paths: loading, readout and reductions all cross the grid | 100 (10 × 10) |
| **M**, bits per PE | local memory of each PE | more state on chip, more pixels per PE; but more area | less area, but programs may have to move state off chip, giving up the locality the design is for | 1,024 |
| **T**, MAC lanes per patch | shared int8 multiply–accumulate lanes | more MAC throughput for learned layers | less area | 4 (400 in total) |

The deployed FPGA design, Cereals v1, is `(6, 100, 1024, 4)`: a 60 × 60 array, 1,024 bits per PE,
four int8 lanes per patch, on a low-cost FPGA whose block RAMs are organised as 1,024 words of 36
bits. Each patch double-pumps one of them; the earlier 30 September 2026 image, `(6, 64, 1024, 4)`
with 48 × 48 PEs, used two mirrored block RAMs per patch. `(6, 64, 1024, 4)` is the deepest
configuration of the earlier design-space study. The same RTL
builds other configurations; [the 45 nm chip](../results/area.md) and
[memory vs parallelism](../results/memory-vs-parallelism.md) compare them.

## One instruction stream for all three levels

All three levels are driven by the same sequencer and the same instruction stream. Type-1 (PE)
and Type-2 (patch MAC) instructions read and write the same patch memory, and collectives run
alongside them. A program therefore moves between scopes without copying data between separate
accelerators: a convolution's output planes can be reduced, broadcast, packed into int8 words for
a matrix product and unpacked again, all in place.

Next: [one budget: resolution, state, precision](budget.md).
