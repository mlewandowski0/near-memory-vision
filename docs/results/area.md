# Cereals v1 as a 45 nm chip

We placed and routed Cereals v1 in an open 45 nm flow. The chip measures {{ num("asic45.die") }}, meets timing at
{{ num("asic45.clock") }} with margin, and needs {{ num("asic45.dip.uj") }} for a DIP frame, while it idles at
{{ num("asic45.idle") }}. SRAM is {{ num("asic45.sram_share") }} of the area that holds cells and memories.
{{ badge("asic") }}
{: .lead }

All numbers on this page come from the open 45 nm flow described in
[how to read our numbers](reading-numbers.md#the-45-nm-estimates). They estimate cost and scaling; they do not
describe a fabricated or tape-out-ready chip. The study, its scripts and its full report are in
`hardware/asic/cereals_v1_lp45/`.

## The chip

The design is the deployed RTL, `(6,100,1024,4)`: 100 patches of 6 × 6 PEs, 1,024 bits per PE and four int8 MAC lanes
per patch. Low-power changes are added as generated overlays behind defines, and they change no cycle count:
- clock gates on the patches, the staging buffers and the Type-2 state;
- reads only for valid micro-ops;
- a sleep gate for the whole core;
- low-standby SRAM.

Two register slices on the capture stream, added to close timing across the die, delay each unload by one cycle.

The flow is Yosys and OpenROAD on the NanGate45 cell library, with CACTI models for the 218 SRAM macros. The patch is
hardened once as a 350 × 270 µm tile and placed 100 times.

| | Result |
|---|---:|
| Die | {{ num("asic45.die") }} (5.60 × 3.21 mm) |
| Placed cells and memories | {{ num("asic45.cell_macro") }} |
| Clock | {{ num("asic45.clock") }} |
| Setup / hold slack after detailed routing, extracted parasitics | {{ num("asic45.setup") }} / {{ num("asic45.hold") }} |
| Setup slack of the same layout at 400 MHz | {{ num("asic45.setup400") }} |
| Design-rule violations | 0 |

The routed netlist is formally equivalent to the synthesised one. In gate-level simulation it passes the
host-interface tests. At 400 MHz the same layout has less than the +0.1 ns margin we require: one handshake between
the output packer and the capture buffer crosses the die. We therefore quote {{ num("asic45.clock") }}. Timing
covers only the typical corner, and the SRAM timing is a CACTI model: at 375 MHz the patch still meets timing with its
SRAM access time increased by half, but not doubled.

## Where the area goes

| Component | Area |
|---|---:|
| Patch SRAM (200 macros, 2 per patch) | {{ num("asic45.patch_sram") }} |
| Patch logic (100 tiles) | {{ num("asic45.patch_logic") }} |
| I/O store (512 KiB) | {{ num("asic45.store") }} |
| Top-level logic: frame slots, capture buffer, control | {{ num("asic45.top_logic") }} |
| Instruction memory and data buffer | 0.21 mm² |
| Buffers, clock tree, hold buffers | 0.17 mm² |
| Free space inside the tiles, channels and margins | 6.58 mm² |
| **Die** | **{{ num("asic45.die") }}** |

--8<-- "docs/includes/widgets/chart-area.html"

Memory sets the cost. The bit-serial ALUs are almost free: patch SRAM takes {{ num("asic45.patch_sram_share") }} of
each patch's cells and memory. The four shared MAC lanes, with their accumulators and the IMPORT/EXPORT logic, are
{{ num("asic45.t2_share") }} of the patch logic and only {{ num("asic45.t2_share_cm") }} of the chip's cells and
memories.

The I/O store, which receives frames from the host, costs area and leakage, not energy: under 1 % of any
workload's energy.

## The same memory, divided between more or fewer PEs

The chart above divides the same 450 KiB of patch memory three ways: 60 × 60 PEs with 1,024 bits each (Cereals v1),
120 × 120 with 256 bits, and 240 × 240 with 64 bits. Sixteen times as many PEs cost
{{ num("asic45.sweep.growth") }} the area. At 1,024 bits per PE, SRAM is {{ num("asic45.sweep.p100.sram") }} of the
area. At 64 bits it is {{ num("asic45.sweep.p1600.sram") }}, because the patch logic and the frame-slot and capture
flip-flops grow with the number of PEs, while the I/O store and the instruction memory do not.

| PEs × bits per PE | Cell and macro area | SRAM share | Idle (sleep gate) | Type-2 kernel, energy per MAC |
|---|---:|---:|---:|---:|
| 60 × 60 × 1,024 | {{ num("asic45.sweep.p100.area") }} | {{ num("asic45.sweep.p100.sram") }} | {{ num("asic45.sweep.p100.idle") }} | {{ num("asic45.sweep.p100.t2") }} |
| 120 × 120 × 256 | {{ num("asic45.sweep.p400.area") }} | {{ num("asic45.sweep.p400.sram") }} | {{ num("asic45.sweep.p400.idle") }} | {{ num("asic45.sweep.p400.t2") }} |
| 240 × 240 × 64 | {{ num("asic45.sweep.p1600.area") }} | {{ num("asic45.sweep.p1600.sram") }} | {{ num("asic45.sweep.p1600.idle") }} | does not fit |

These are areas before layout, from the same RTL and the same models. Only the 60 × 60 configuration was placed and
routed. It is also the only one that runs DIP, PixelRNN and GBP-DFF: in the shallower configurations their state does
not fit in the PEs.

## Energy and power

With outputs back to back at {{ num("asic45.clock") }}:

| Workload | Time per output | Energy per output | Power | Board, above idle (B1) ÷ chip |
|---|---:|---:|---:|---:|
| DIP S10, 240 × 240 frame | {{ num("asic45.dip.us") }} | {{ num("asic45.dip.uj") }} | {{ num("asic45.dip.mw") }} | {{ num("asic45.dip.vs_b1") }} |
| PyrLK, 60 × 60 flow field | {{ num("asic45.pyrlk.us") }} | {{ num("asic45.pyrlk.uj") }} | {{ num("asic45.pyrlk.mw") }} | {{ num("asic45.pyrlk.vs_b1") }} |
| GBP-DFF S11, 120 × 120 depth map | {{ num("asic45.gbp.us") }} | {{ num("asic45.gbp.uj") }} | {{ num("asic45.gbp.mw") }} | {{ num("asic45.gbp.vs_b1") }} |
| PixelRNN, 16 frames of 64 × 64 | {{ num("asic45.pixelrnn.us") }} | {{ num("asic45.pixelrnn.uj") }} | {{ num("asic45.pixelrnn.mw") }} | {{ num("asic45.pixelrnn.vs_b1") }} |
| fViT, 6 passes | {{ num("asic45.fvit.us") }} | {{ num("asic45.fvit.uj") }} | {{ num("asic45.fvit.mw") }} | {{ num("asic45.fvit.vs_b1") }} |

Times are the array's counted cycles at {{ num("asic45.clock") }}; host work is outside the chip. The last column
divides the energy the KV260 board adds above its idle power with the image loaded ([energy](energy.md)) by the chip's
energy. That compares an FPGA system-on-module at 200 MHz with a chip model, so it is a scale, not a saving from the
low-power changes alone.

With its core clock stopped by the sleep gate, the chip idles at {{ num("asic45.idle") }}, almost all of it leakage.
Below about 1,000 outputs per second, idle power therefore sets the energy per output: at 30 DIP frames per second the
chip draws about 59 mW.

The energy model prices each instruction class with energies measured at gate level on the routed patch. Replaying
real workload data through the routed patch gives {{ num("asic45.model_bias") }} less patch-logic energy, so the
figures above are an upper bound for the logic.

## Peak rates against SCAMP-5

| Design | PEs | Memory per PE | 1-bit ops/s | 8-bit adds/s | int8 MACs/s |
|---|---:|---|---:|---:|---:|
| SCAMP-5, 180 nm {{ badge("cited") }} | 256² | 6 analogue + 13 bits | {{ num("peak.scamp5") }} | {{ num("peak.scamp5") }}¹ | —² |
| FPGA, Cereals v1 `(6,100,1024,4)`, {{ num("v1.clock") }} | 60² | 1,024 bits | {{ num("v1.peak.bit") }} | {{ num("v1.peak.add8") }} | {{ num("v1.peak.mac") }} |
| 45 nm, Cereals v1 `(6,100,1024,4)`, {{ num("asic45.clock") }} | 60² | 1,024 bits | {{ num("asic45.peak.bit") }} | {{ num("asic45.peak.add8") }} | {{ num("asic45.peak.mac") }} |

¹ Analogue additions, negations and halvings, each comparable to an 8-bit operation [@SCAMP].
² No multiplier; products are composed from additions and halvings.

Peak rates assume that every PE has useful work in every cycle. SCAMP-5's 65,536 PEs execute one instruction per cycle
at 10 MHz [@SCAMP]. At 45 nm the 60 × 60 chip performs about twice as many one-bit operations per second as SCAMP-5:
a clock 37.5 times faster outweighs 18 times fewer PEs. For 8-bit additions, which take eight bit-serial cycles, it
performs about a quarter as many. In exchange it provides exact arithmetic and int8 multiply–accumulates, which
SCAMP-5 must compose from additions and halvings. These are peak throughputs in different technologies.
[Memory vs parallelism](memory-vs-parallelism.md) asks how much of the extra parallelism real workloads can use.

Next: [memory vs parallelism](memory-vs-parallelism.md).
