# Host, I/O and the CPU next door

On the KV260 the array sits next to four Arm Cortex-A53 cores on the same chip. The host installs kernels once, queues kernel launches, and moves frames, weights and results by DMA over two 128-bit AXI streams. It also does what the array is bad at, so programs can be hybrids of array and CPU work.
{: .lead }

## Why fast, general I/O matters

A practical goal of Cereals is that the compute fabric can be built, programmed and evaluated
without a complete image-sensor front end. The prototype therefore has a digital I/O interface: it
receives captured images from memory and returns results, so the architecture can be studied on an
FPGA without a custom sensor.

Fast external communication also becomes more important as the computation near the sensor becomes
more complex. Modern vision workloads move model parameters, coefficients, intermediate
representations and full-precision outputs between the fabric and the rest of the system.
SCAMP-5 can load binary and grey-level images from a host, but these operations are described as
slow and intended for development and debugging [@Chen2018Scamp5dVS], which becomes restrictive when
arbitrary state or weights must be transferred often.

## Three paths between the host and the fabric

<figure class="ll-fig" markdown>
![The host's Arm cores and DRAM, and the fabric in programmable logic: AXI-Lite to the sequencer, DMA into the input buffer, LDG into the PE array, STG into the capture buffer, DMA back to DRAM](../assets/figures/host_io.svg)
<figcaption>Control travels over AXI-Lite to the sequencer, which drives the array with one instruction
stream. Data travels by DMA into the input buffer, by <code>LDG</code> into the PEs, by <code>STG</code>
into the capture buffer, and by DMA back to host memory.</figcaption>
</figure>

1. **AXI-Lite** carries control: the host writes kernels into the sequencer's instruction memory
   (8,192 words), writes scalars, starts kernels or pushes them into a launch queue, and reads
   status and the latest reduction result.
2. **An input stream** fills the input buffer by DMA. `LDG` then moves one bit of every byte into a
   bit plane of every PE: an ordinary frame is 3,600 bytes on the 60 × 60 array, one per PE.
   `LDG.TILE` replicates a tile of one patch row (6 × 60 = 360 bytes) to every patch row, which suits
   weights; it selects one of ten bands.
3. **An output stream** drains the capture buffer. `STG` copies one bit plane into it; the capture
   runs in the background while independent computation continues.

| Instruction | Moves | Cost on the deployed 10 × 10-patch grid |
|---|---|---|
| `LDG` | one bit plane from the input frame into every PE | 12 cycles per plane |
| `LDG.TILE` | one bit plane of a tile, replicated to every patch row | 3 cycles per plane |
| `STG` | one bit plane from every PE into the capture buffer | 11 cycles to issue; draining overlaps later work |

`LDG` and `STG` grow with the number of patch columns: the [ISA](../ISA.md) cycle table, stated for
the 8 × 8 grid of the RTL regression, gives 10 and 9. The deployed values come from the RTL-calibrated
cycle model of `simulation/cereals`.

Data movement is decoupled from computation where dependencies allow. Within a kernel, computation
continues while earlier results drain out of the fabric. Between kernels, a launch queue lets the
host line up work without waiting for each kernel to finish. `LDG` and `STG` move data between the
array and its buffers only; they do not access DRAM, which is the DMA engine's job.

## The I/O subsystem of Cereals v1

Between the two streams and those buffers, Cereals v1 adds an I/O subsystem
([ISA §4.8](../ISA.md)):

- a **512 KB on-chip store** in URAM, which the input stream can fill (`LOAD.DRAM`);
- a **fetch engine** that builds an input frame from the store (`FETCH.CHIP`), with a row stride and a
  subsampling step, so the host does not have to send each frame separately;
- **command lists** in the store, which sequence fetches, kernel launches, scalar writes and unloads
  without the host taking part in each step;
- `UNLOAD.DRAM`, which sends the capture buffer to host memory, and `SPILL.CHIP`, which writes it back
  into the store instead, so planes can be saved and restored on chip;
- an **output packer** and a **wide capture drain** that moves a dense frame out one 16-byte beat per
  cycle: 225 cycles for a 60 × 60 frame instead of 900 four-pixel words.

`LDG` and `STG` still reach only the frame slots and the capture buffer; the store sits behind them.

## A CPU in the loop

The host does what the array is bad at:

- tiling and packing images for [virtual patching](virtual-patching.md);
- the floating-point decoder of the [vision transformer](../workloads/fvit.md), and the parts of each
  transformer block that need communication across the whole image;
- the classifier that reads [PixelRNN](../workloads/pixelrnn.md)'s latent;
- holding state in DRAM when 1,024 bits per pixel are not enough.

A pixel-processor array with a CPU and DRAM next to it enables hybrid algorithms that SCAMP cannot
express. It also has a cost: in a workload that exchanges data with the host in every layer, the
interface rather than the arithmetic sets the pace, as the
[profile of the workloads](../results/profile.md) shows.

!!! warning "What the prototype does not have"
    There is no image sensor. Frames are written to DRAM and transferred to the array by DMA, which
    stands in for the stacked link of a future chip. All board timings on this site include those
    transfers ([how to read our numbers](../results/reading-numbers.md)).

[FPGA deployment](../fpga_deployment.md) describes the Linux driver and runtime, and the
[architecture reference](../architecture.md#axi-host-interface) gives the register map.

Next: [programming model and ISA tour](programming-model.md).
