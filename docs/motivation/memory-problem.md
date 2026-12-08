# The memory problem at the pixel

The algorithms that make pixel-processor arrays interesting keep state at every pixel, across frames or iterations. On existing PPAs that state is small and tied to one pixel per PE, and this, more than arithmetic, is what limits them.
{: .lead }

## PPA algorithms keep state at every pixel

Conventional image-processing pipelines are mostly stencils: a filter reads a small neighbourhood
of one frame and writes a result. Such a pipeline can be implemented with line buffers that hold
only a few rows of the image [@ma_camj_2023], so its memory grows with the size of the stencil, not
with the image.

The algorithms run on PPAs are different. They keep state at every pixel, and keep it across
frames or iterations:

| Algorithm | State kept at every pixel |
|---|---|
| Descriptor-in-Pixel feature tracking [@Bose_2025_CVPR] | a descriptor and feature flags, carried from frame to frame |
| Neural sensors [@martel_neural_2020] | accumulated exposures |
| PixelRNN [@So_2024_CVPR] | the recurrent hidden state |
| Belief propagation for depth [@lewandowski_inpainting_2026] | messages to and from each neighbour |

Gaussian belief propagation (GBP) in particular has been proposed as a general framework for
spatial AI, because both its computation and its storage are distributed across a graph, which
suits hardware with distributed processing and memory better than a GPU
[@future_mapping; @Ortiz2021visualGBP; @ortiz2020bundle; @alzugaray2024pixro; @kim2026pixvod]. In a
simple mapping, each pixel becomes a variable connected to its four neighbours, which matches the
grid and nearest-neighbour communication of a PPA exactly. The memory such algorithms need
therefore grows with the number of pixels, not with the size of a stencil.

## Existing PPAs provide this state in a small, fixed form

Each of the 256 × 256 PEs of SCAMP-5 has a photodiode, six general-purpose analogue registers and
13 one-bit registers [@SCAMP], and the hardware assigns each PE to exactly one pixel. An algorithm
that needs more state per pixel must group neighbouring PEs and give up resolution. The Silicon
Retina, for example, groups PEs into 2 × 2 superpixels in which three of every four PEs serve only
as storage [@lewandowski2026programmablesiliconretinapixel]: only 128 × 128 of the 256 × 256 PEs
compute.

The algorithms built for these devices show the limit from several sides:

- **PixelRNN was designed to fit within the registers of SCAMP-5** [@So_2024_CVPR]. Larger or more
  precise models of the same kind would need more memory per PE.
- **Depth from focus on SCAMP produces sparse depth**, and the host reconstructs the dense depth
  map [@martel_DFF]. Belief propagation, whose local message passing suits PPAs, has been proposed
  for this reconstruction, but evaluated only in simulation, because SCAMP lacks the memory
  [@lewandowski_inpainting_2026].
- **PixVOD distributes Gaussian belief propagation over pixels for visual odometry**, and its
  authors note that current PPAs do not provide enough memory per pixel to run it
  [@kim2026pixvod].
- **Models that need many 8-bit multiply–accumulates, communication across the whole image, or
  many parameters**, such as vision transformers, cannot be mapped at all.

## SCAMP's own trajectory points the same way

SCAMP's successor, SCAMP-7, adds digital memory to each PE [@bose_live_2023], and Descriptor-in-Pixel
was developed for SCAMP-7: it does not run on SCAMP-5 [@Bose_2025_CVPR]. On Cereals, the
production Descriptor-in-Pixel kernel uses 109 bits per pixel (see its
[memory layout](../workloads/dip.md)).

!!! success "The recurring constraint"
    Across these works, the recurring constraint is **the memory available at each pixel**,
    together with **the fixed mapping of one PE to one pixel**, which determines how that memory
    can be used.

    Wide arithmetic is different. Most operations in these algorithms do not need it, so
    multipliers can be shared between groups of PEs rather than replicated at each one.

These two observations are the design brief for Cereals: give every PE a large, exact memory,
let software decide how many pixels share it, and share the expensive arithmetic within small
groups of PEs. [Design principles](../design/index.md) turns them into an architecture.

Next: [vision workloads are heterogeneous](heterogeneous.md).
