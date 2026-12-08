# Virtual patching

The number of physical PEs sets the parallelism of Cereals, not the image resolution. A program can store several logical image regions in different address ranges of every PE and process them in turn, or let several PEs serve one pixel. It trades memory and time for resolution, and can choose differently at every stage.
{: .lead }

{{ video("virtual_patching") }}

## More pixels than PEs

Consider a physical H × W array of PEs with M bits each. Partitioning every PE's memory among an
A × A set of *virtual regions* lets the same fabric represent a logical image of

\[
AH \times AW
\]

with V = A² logical locations per PE. Each location then has about M / V bits, so a stage that
keeps variables of widths b<sub>i</sub> at every location must satisfy V · Σ b<sub>i</sub> ≤ M
([the budget](../design/budget.md)). On the deployed 60 × 60 Cereals v1 array:

| Logical image | Pixels per PE (V) | Bits per pixel | Cycles per b-bit operation |
|---|---:|---:|---:|
| 60 × 60 | 1 | 1,024 | b |
| 120 × 120 | 4 | 256 | 4b |
| 180 × 180 | 9 | 113 | 9b |
| 240 × 240 | 16 | 64 | 16b |

The 30 September 2026 48 × 48 image gave 48 × 48, 96 × 96, 144 × 144 and 192 × 192 in the same way;
the workload pages on this site describe programs written for it.

The same kernel is run once per region. Cereals's hardware loops repeat an instruction sequence
without unrolling it and advance the memory addresses on every iteration, so a compact kernel
walks through the regions (`REPEAT`, see the [programming model](programming-model.md)).

## Seams between regions

The workloads use a *blocked* layout: each PE holds a small block of adjacent pixels, one per
region. In Descriptor-in-Pixel and optical flow at 144 × 144, region r = 3i + j of the PE at (x, y)
holds pixel (3y + i, 3x + j); GBP's 96 × 96 level uses 2 × 2 blocks.

A NEWS instruction moves a whole region by one *physical* PE, which is three logical pixels. To
shift the logical image by one pixel, the program builds the shifted copy region by region: a `MOV`
between regions where the neighbouring pixel is in the same PE, and a NEWS from the neighbouring
PE's opposite region at the edge of the block, the seam. At V = 9 a one-pixel shift costs three
NEWS and six MOVs, so no separate repair step is needed. The predicate is a single bit per PE, so
each region keeps its own mask in its own memory, and the program loads it with `MOVP`, one cycle,
before working on that region ([predication](predication.md)).

{{ video("virtual_seams") }}

All of this bookkeeping is software. It is also cheap in practice: profiling the workloads
estimates that hardware support for virtual regions (a predicate bank per region, zero padding at
region edges) would shorten their active time by only {{ num("cf.dip.vr") }} for DIP,
{{ num("cf.pixelrnn.vr") }} for PixelRNN and {{ num("cf.gbp.vr") }} for GBP-DFF
([where the time goes](../results/profile.md)). {{ badge("model") }}

## More PEs than pixels

The mapping also works in the other direction. With V < 1, a group of 1/V neighbouring PEs serves
one logical location. The group can hold more than M bits for it, at the cost of neighbour
transfers whenever those values are used, as in the Silicon Retina's superpixels, where some PEs
only store data [@lewandowski2026programmablesiliconretinapixel]. Alternatively, the group holds one
coarse variable replicated in all its PEs, which gives a coarser processing grid. The patch
broadcast makes the replicated form cheap ([broadcasts](communication.md#broadcasts-one-value-to-many-pes)).

<figure class="ll-fig" markdown>
![Three mappings of the same array](../assets/figures/virtual_patching_regimes.png)
<figcaption>The same 48 × 48 array (the 30 September 2026 image) as 48 × 48, 96 × 96 or 192 × 192
logical PEs. Memory per logical PE falls and cycles per operation rise by the same factor.</figcaption>
</figure>

## A software decision, made per stage

Virtual patching is controlled by software rather than fixed in hardware, so different stages of a
program partition the memory differently. One stage may use many regions for a high-resolution
image; a later one fewer regions with more memory each. The
[depth-from-focus workload](../workloads/gbp-dff.md) runs a coarse level with one node per patch
(V = 1/36), a 48 × 48 level (V = 1) and a 96 × 96 level (V = 4) in one resident program, and
[optical flow](../workloads/pyrlk.md) holds its 144 × 144 frames nine pixels to a PE, both on the
48 × 48 image. Their Cereals v1 ports do the same at 10 × 10, 60 × 60 and 120 × 120, and at 180 × 180.

{{ video("mapping_regimes") }}

!!! info "Where the idea comes from"
    The Connection Machine's *virtual-processor ratio* divided each PE's memory into regions and
    time-sliced the PE over them, so a program could use more processors than the machine had
    [@tucker_connection_machine]. Virtual patching applies the idea to a PPA and extends it to
    several PEs per pixel.

Next: [Type-2 shared MACs](type2.md).
