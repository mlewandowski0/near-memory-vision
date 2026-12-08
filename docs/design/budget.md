# One budget: resolution, state, precision

Each PE has M bits of memory. A program stage that places V image locations on each PE and keeps variables of widths b<sub>i</sub> at every location needs V · Σ b<sub>i</sub> ≤ M. The program chooses V for every stage, so one program can run at several resolutions.
{: .lead }

## The budget

On existing PPAs, the hardware binds each PE to one pixel. In Cereals, the mapping between image
locations and PEs is set in software. Each PE operates on a scratchpad of *M* bits, and a program
divides them three ways:

- **resolution**: how many logical locations *V* each PE holds;
- **state**: how many variables each location keeps;
- **precision**: how many bits *b<sub>i</sub>* each variable has.

A stage of a program fits when

\[
V \sum_i b_i \le M .
\]

## Three regimes

**V > 1: several pixels per PE.** A small array processes images larger than itself. The PE's
memory is split into V regions, one per logical pixel, and every instruction is repeated once per
region, so a *b*-bit operation costs *V·b* cycles. This is how the 48 × 48 image of 30 September 2026 runs
Descriptor-in-Pixel and optical flow at 144 × 144 (V = 9); the 60 × 60 Cereals v1 array runs optical
flow at 180 × 180 (V = 9) and Descriptor-in-Pixel at 240 × 240 (V = 16). No existing PPA can do this.

**V = 1: one pixel per PE**, as on SCAMP.

**V < 1: several PEs per pixel.** A group of 1/V neighbouring PEs serves one location. The group can
hold more than M bits for it, at the cost of neighbour transfers whenever the stored values are
used, as in the superpixels of the Silicon Retina [@lewandowski2026programmablesiliconretinapixel].
Alternatively, the group holds one coarse variable replicated in all its PEs, which gives a coarser
processing grid that can carry information across the image in few iterations.

<figure class="ll-fig" markdown>
![Three mappings of the same array: 48 × 48 logical PEs with 1,024 bits each, 96 × 96 with 256 bits and 4b cycles per operation, 192 × 192 with 64 bits and 16b cycles](../assets/figures/virtual_patching_regimes.png)
<figcaption>Virtual patching on a 48 × 48 array with 1,024 bits per PE. Holding 2 × 2 or 4 × 4
logical PEs in each physical PE quadruples or multiplies by sixteen the resolution, divides the
memory per logical PE by the same factor, and multiplies the cycles of every operation by it.
Neighbours inside a physical PE are reached by local copies (light arrows); neighbours across
physical PEs by NEWS (dark arrows).</figcaption>
</figure>

## Try it

The calculator below starts from the production layout of
[Descriptor-in-Pixel](../workloads/dip.md): 109 bits per pixel, nine pixels per PE. Change the number
of pixels per PE or the variables and watch the 1,024-bit column fill.

{{ widget("budget") }}

## Different stages, different budgets

Because V is chosen per stage, one program can run at several resolutions: coarse levels summarise
regions of the image and propagate information across it in a few iterations, and fine levels
refine the result at full resolution.

The [depth-from-focus workload](../workloads/gbp-dff.md) uses all three regimes in one resident
program: a coarse level with one node per patch (V = 1/36), a 48 × 48 level (V = 1) and a 96 × 96
level (V = 4) on the 48 × 48 image; 10 × 10, 60 × 60 and 120 × 120 on Cereals v1.

{{ video("mapping_regimes") }}

How full the memory gets is a property of each mapping. Each workload reserves most of the 1,024
planes of every PE:

| Workload | Pixels per PE | Planes reserved per PE |
|---|---|---:|
| [Descriptor-in-Pixel](../workloads/dip.md), 144 × 144 | 9 | {{ num("dip.planes") }} |
| [PixelRNN](../workloads/pixelrnn.md), 64 × 64 | several, per stage | {{ num("pixelrnn.planes") }} |
| [GBP depth from focus](../workloads/gbp-dff.md), 96 × 96 | 1/36, 1 and 4 | {{ num("gbp.planes") }} |
| [Pyramidal optical flow](../workloads/pyrlk.md), 144 × 144 | 9, then 1 | {{ num("pyrlk.planes") }} |
| [Foveated ViT](../workloads/fvit.md) | one token per patch | {{ num("fvit.planes") }} |

[Virtual patching](../architecture/virtual-patching.md) explains how the regions are laid out, how
the loop hardware walks them, and how a program repairs the seams between them.

Next: [how it works](../architecture/index.md).
