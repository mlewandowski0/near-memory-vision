# Memory vs parallelism

For the same total memory, an array of many small PEs costs up to {{ num("area.s6.growth") }} the area of an array of few deep ones. On a 192 × 192 input, the many small PEs win for convolutions with few channels, but once an encoder reduces the resolution and grows the channels, a balanced 256 bits per PE becomes the most efficient. {{ badge("model") }}
{: .lead }

## The question

[The 45 nm chip](area.md#the-same-memory-divided-between-more-or-fewer-pes) showed what the extra PEs of a
shallow configuration cost. This page asks what they buy. Peak throughput assumes every PE has useful work every cycle, which depends on how the
work is divided. In a SIMD array this is simplest when each PE holds its own pixels, and the most
successful PPA mappings rely on it [@bose2020fully; @Bose_2025_CVPR]: a convolution applies the same
weights to every pixel, so all PEs execute the same instruction, with the weight in the instruction.

The difficulty arises when **several PEs must share one pixel**: when the image has fewer pixels than
the array has PEs, or when a pixel's data (input and output channels, accumulator) does not fit in one
PE. Consider four PEs sharing a pixel, each computing a quarter of its output channels. At each step
all four add the same input value, but each with a different weight, so they need four different
weights at once, which one instruction cannot supply. The weights must instead be stored in each PE,
the input copied to all four, and each PE needs its own accumulator. These costs grow with the number
of PEs that share a pixel.

A convolution at constant resolution with few channels avoids this. An encoder does not: each stage
halves the resolution and doubles the channels, so the number of pixels falls by four while the data
per pixel doubles, and an array of many small PEs must share each pixel among more and more PEs.

<figure class="ll-fig" markdown>
![The two kinds of workload on a 192 × 192 input, with the pixels per PE at each layer for the three configurations](../assets/figures/workloads_vc.png){ width="520" }
<figcaption>(a) Convolutions at constant resolution keep the pixels per PE, V, constant. (b) Each
encoder stage applies a 3 × 3 convolution, and the first three end with a stride-2 convolution that
halves the resolution and doubles the channels. Shaded entries (V < 1): several PEs share each
pixel.</figcaption>
</figure>

## Method

We compare three S = 6 configurations that hold the same 288 KiB: 192 × 192 PEs with 64 bits each, 96 × 96
with 256 bits, and 48 × 48 with 1,024 bits. Every workload starts from a 192 × 192 input, the size of the largest
array. This study predates Cereals v1: its areas are the component areas (synthesised logic plus CACTI SRAM, without
routing and without MAC lanes) of the earlier 48 × 48 RTL, estimated with the same open 45 nm flow. For the cost of
the current design, see [the 45 nm chip](area.md).

| P | M (bits) | PE array | Component area | SRAM share |
|---:|---:|---|---:|---:|
| 1,024 | 64 | 192 × 192 | {{ num("area.s6.p1024") }} | {{ num("area.s6.sram.p1024") }} |
| 256 | 256 | 96 × 96 | {{ num("area.s6.p256") }} | {{ num("area.s6.sram.p256") }} |
| 64 | 1,024 | 48 × 48 | {{ num("area.s6.p64") }} | {{ num("area.s6.sram.p64") }} |

- **Convolutions at constant resolution:** single 1 × 1, 3 × 3 and 5 × 5 layers with 2 to 6 channels,
  and stacks of four 3 × 3 layers with 4 to 7 channels.
- **An encoder:** two to four stages with 4, 8, 16 and 32 channels, each a 3 × 3 convolution ending
  with a stride-2 convolution, so the image shrinks from 192 × 192 to 24 × 24 after four stages.

Weights are binary, so each multiply–accumulate is a bit-serial addition or subtraction and the MAC
lanes are not used; activations are 4 bits. All configurations use the same mapping strategy: with
more pixels than PEs, each PE holds a block of adjacent pixels and the weights stay in the instruction
stream; with fewer, a group of PEs shares each pixel, with per-PE weights encoded as predicates and
inputs delivered by neighbour shifts or a patch broadcast; when a pixel does not fit in the group even
then, one PE computes and the others store its channels. Cycles come from the cycle-level model at
400 MHz, and the comparison is throughput per mm² of component area.

## Results

--8<-- "docs/includes/widgets/chart-192.html"

| Workload | 64-bit | 256-bit | 1,024-bit |
|---|---:|---:|---:|
| *Convolutions at constant resolution (layers per second per mm²)* | | | |
| 3 × 3, 2 channels | **{{ num("r192.k3_C2.A") }}** | {{ num("r192.k3_C2.B") }} | {{ num("r192.k3_C2.D") }} |
| 3 × 3, 4 channels | **{{ num("r192.k3_C4.A") }}** | {{ num("r192.k3_C4.B") }} | {{ num("r192.k3_C4.D") }} |
| 3 × 3, 6 channels | n.f. | **{{ num("r192.k3_C6.B") }}** | {{ num("r192.k3_C6.D") }} |
| 5 × 5, 2 channels | **{{ num("r192.k5_C2.A") }}** | {{ num("r192.k5_C2.B") }} | {{ num("r192.k5_C2.D") }} |
| 5 × 5, 4 channels | **{{ num("r192.k5_C4.A") }}** | {{ num("r192.k5_C4.B") }} | {{ num("r192.k5_C4.D") }} |
| 5 × 5, 6 channels | n.f. | **{{ num("r192.k5_C6.B") }}** | {{ num("r192.k5_C6.D") }} |
| four 3 × 3 layers, 4 channels | **{{ num("r192.stack_C4.A") }}** | {{ num("r192.stack_C4.B") }} | {{ num("r192.stack_C4.D") }} |
| four 3 × 3 layers, 5 channels | **{{ num("r192.stack_C5.A") }}** | {{ num("r192.stack_C5.B") }} | {{ num("r192.stack_C5.D") }} |
| four 3 × 3 layers, 6 channels | n.f. | **{{ num("r192.stack_C6.B") }}** | {{ num("r192.stack_C6.D") }} |
| four 3 × 3 layers, 7 channels | n.f. | **{{ num("r192.stack_C7.B") }}** | {{ num("r192.stack_C7.D") }} |
| *Encoder (passes per second per mm²)* | | | |
| two stages | **{{ num("r192.enc_E2.A") }}** | {{ num("r192.enc_E2.B") }} | {{ num("r192.enc_E2.D") }} |
| three stages | {{ num("r192.enc_E3.A") }}¹ | **{{ num("r192.enc_E3.B") }}** | {{ num("r192.enc_E3.D") }} |
| four stages | {{ num("r192.enc_E4.A") }}¹ | **{{ num("r192.enc_E4.B") }}**¹ | {{ num("r192.enc_E4.D") }} |

Best value per row in bold; n.f.: no mapping fits. ¹ Excludes the transfer of per-PE weight patterns
from the host ({{ num("r192.enc_E3.A.frames") }}, {{ num("r192.enc_E4.A.frames") }} and
{{ num("r192.enc_E4.B.frames") }} frames). Counted at the DMA cost of the 30 September 2026 FPGA image, the lead of the
256-bit configuration over the 64-bit one with three and four stages widens to about 2.3 and 1.4
times.

**Convolutions with few channels favour many small PEs.** With one pixel per PE, every PE applies the
shared weights to its own pixel, and the 64-bit configuration leads for 1 × 1, 3 × 3 and 5 × 5 kernels
with 2 and 4 channels.

**When the PEs fill up, the picture changes.** In a stack of four layers with 5 channels, the 64-bit
configuration uses {{ num("r192.stack_C5.A.planes") }} of its 64 bits per PE, and its lead over the
256-bit configuration shrinks. With 6 channels, none of our mappings runs a 3 × 3 or 5 × 5 layer on
it: the input, output and accumulator of a pixel already take most of its 64 bits. The 256-bit
configuration runs up to 7 channels in place and leads the 1,024-bit one by about 2 to 3 times. The
1,024-bit configuration uses {{ num("r192.k1_C2.D.planes") }} to {{ num("r192.stack_C7.D.planes") }}
of its bits per PE, so at this resolution up to half its memory is unused.

**Encoders are harder for many small PEs.** With two stages the 64-bit configuration still leads.
Adding a third stage costs it a factor of about 3.4, against about 1.9 and 1.6 for the 256-bit and
1,024-bit configurations, and with four stages the 256-bit configuration leads.

!!! success "What we found"
    The best division of memory depends on what the computation does with the image. Many small PEs
    are the most efficient for convolutions that keep the resolution and need few channels. Once the
    channels fill a small PE, or a computation reduces the resolution, sharing each pixel among
    several small PEs removes the benefit of massive parallelism, and a balanced 256 bits per PE is
    the most efficient in this design space. The deepest memory is never the most efficient at this
    input size, but it keeps its PEs busiest and was the easiest to map.

The FPGA design sits at the deep end for a practical reason: the FPGA's block RAMs are 1,024 words of
36 bits, which set its memory per PE. In the RTL, memory per PE is a parameter, which is what made
this study possible. The results cover 4-bit activations, the S = 6 family and three divisions of
memory; better mappings, which a compiler could produce, could change them.

Next: [performance on the KV260](performance.md).
