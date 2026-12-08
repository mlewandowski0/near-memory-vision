# How to read our numbers

Every number on this site is one of a few distinct kinds of evidence, marked with a badge and with its provenance in a tooltip: hover over any underlined number. Do not combine kinds into one figure: a board measurement, a cycle count from the model and a 45 nm estimate answer different questions.
{: .lead }

## Kinds of evidence

| Badge | What it is | How it was obtained |
|---|---|---|
| {{ badge("measured") }} | a measurement on the KV260 prototype | host-side timing, or the board's INA260 power monitor |
| {{ badge("model") }} | the cycle-level model | counts of what the array does, per instruction class |
| {{ badge("rtl") }} | RTL simulation | Verilator and cocotb on the same RTL as the FPGA image |
| {{ badge("asic") }} | a 45 nm estimate | an open predictive flow; cost and scaling, not a tape-out |
| {{ badge("sim") }} | the functional simulator | exact values the programs compute, bytes they move, memory they use |
| {{ badge("derived") }} | arithmetic on numbers of the kinds above | a ratio or sum, stated in the tooltip |
| {{ badge("cited") }} | another system's published result | from the cited paper; different hardware and boundaries |
| {{ badge("gpu") }} | a measurement on a Jetson GPU by N. Fry | cereals-benchmarks `1318bf3`; not re-measured here, other power rail |

## The evaluated image

The reported board results are those of **Cereals v1**, from its final board session on 25 October
2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
The image is `cereals_lv1_200mhz` ([release](../../hardware/fpga/release_cereals_v1_2026_10_25/README.md)):
60 × 60 PEs in 10 × 10 patches, one double-pumped block RAM per patch, 128-bit streams and an I/O
subsystem, with the array at {{ num("v1.clock") }} and the patch memories at 400 MHz. The Cortex-A53
cores run at {{ num("v1.a53_clock") }}. All five Cereals workloads and the A53 baselines were built from
one commit and measured in that one session, together with both idle references.

The image meets timing with {{ num("v1.setup_slack") }} setup and {{ num("v1.hold_slack") }} hold slack,
below the project's 0.200 ns guard band. It was validated on one KV260 at up to {{ num("v1.max_temp") }} and
has not been characterised across process, voltage, temperature or boards.

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    Some pages also show results from the 48 × 48 image of the 30 September 2026 release (bitstream
    `09055c58…`, array at {{ num("proto.clock") }}), measured with the earlier protocol (five 10 s
    windows) and against A53 baselines that have since been superseded because they were weak. These
    numbers appear only where they are labelled with that image, for historical analyses such as the
    activity profile and the sensor-path model. They are not the reported comparison.

## Timing on the board

- **Same work on every platform.** Each workload's size fills the 60 × 60 array exactly: DIP S10 at
  240 × 240, PyrLK from 180 × 180 frames to a 60 × 60 field, GBP-DFF at 120 × 120, PixelRNN at 16 frames of
  64 × 64, and fViT at 100 tokens. Every platform processes exactly that and is checked against the same
  reference. These are resized, partly co-designed workloads.
- **Timed interval.** The interval runs from the input in RAM to the output in RAM, one output per unit,
  in a continuous stream. Each platform starts from its own preferred input layout. Tokenisation, layout
  preparation, model loading, weight packing and output checks are outside the interval. On Cereals, the
  interval includes the input DMA, the command list, the output DMA with cache invalidation, and the host
  decode. Each workload README states the interval for every platform
  ([`software/README.md`](../../software/README.md#evaluation-protocol-one-page)).
- **Statistic.** Each configuration gets one warm-up pass, then five windows of 30 s. Within a window,
  the latency is the median of the per-output times, and the **sustained** time is the window span
  divided by the number of outputs. The reported **median** and sustained times are the medians of those
  values over the five windows.
- **A53 baselines.** The A53 baselines are the competent implementations in `software/*/ARM_A53/`: static
  GCC 13.4 `-O3 -mcpu=cortex-a53` binaries with OpenMP. They run on four threads and on one thread with
  active waiting, with the PL empty. Each A53 configuration has a **timing pass**, with nothing of ours
  running beside the benchmark, and a separate **energy pass**, so that the power sampler does not slow the
  timed run. Cereals's host is one thread and its power logger a separate process. Its outputs with
  and without a logger sample have the same median, so one pass serves both purposes. A speed-up is the A53's time divided by Cereals's.
- **Checking.** Cereals checks every timed output bit for bit against the reference, between timed
  outputs and outside the interval. The A53 checks every bundle output before timing, at the thread
  count of the run, and does not re-check its timed outputs: "verified before timing".
- **Published PPA results** are quoted where they exist. They come from different hardware, resolutions
  and measurement boundaries, so they are indicative only.

## Energy on the board

The INA260 monitor measures VCC_SOM, the supply of the board's system-on-module, which feeds the CPU
cores, the programmable logic and the DRAM, but not the carrier board. Energy per output is measured over
the same five 30 s windows as the times. **Total** energy (∫P divided by the number of outputs) is the
headline figure. Energy above an idle reference subtracts that idle power over the window. Two
references were measured in the same session: **B1**, idle with the Cereals image loaded
({{ num("v1.b1") }}), and **B0**, idle with the PL empty ({{ num("v1.b0") }}). Values above B0 are
given for both Cereals and the A53. Above B0, Cereals carries the PL's own idle power of
{{ num("v1.pl_idle_w") }}. Above-idle values carry the idle uncertainty, and total energies do not.
Jetson energies are measured on another rail and are indicative only. See [energy](energy.md).

## The cycle-level model

Event counts and time breakdowns come from a cycle-level model of the array. It reproduces the cycle
counts of RTL simulation on the 51 microbenchmarks that cover every opcode used by the workloads. On the
30 September 2026 image, it also agreed with a hardware activity counter, built into a diagnostic image,
to within {{ num("model.counter_diff") }} on DIP, PixelRNN and fViT. For Cereals v1, the model equals the
60 × 60 RTL on every launch kind of GBP-DFF and on every distinct PyrLK program. The DIP and PixelRNN
programs have not been replayed on the 60 × 60 RTL, and fViT's board time is
{{ num("v1.prof.fvit6.gap") }} above its list model, a difference not yet explained
([where the time goes](profile.md)).
The prototype and a chip run the same RTL, so their cycle counts are identical; they differ in host,
clock frequency and energy.

## The 45 nm estimates

Area, timing and energy of Cereals as a chip come from an open predictive flow: the FreePDK45
design kit [@stine_freepdk_2007] and NanGate45 cell library [@nangate45], Yosys for synthesis
[@wolf2013yosys], OpenROAD for placement and routing [@kahng_openroad_nodate], and CACTI for the SRAM
macros, since no memory compiler exists for this library [@balasubramonian_cacti_2017].

- **The chip.** Cereals v1 `(6, 100, 1024, 4)` is synthesised from the deployed RTL, with low-power changes as
  generated overlays. It is placed, clock-tree synthesised and detail-routed, with the patch hardened as a tile.
  Timing is static timing analysis on the extracted parasitics, at the typical corner only. The chip meets
  {{ num("asic45.clock") }} with {{ num("asic45.setup") }} setup slack, and the routed netlist is formally
  equivalent to the synthesised one.
- **Area** is the placed area of the routed chip. The configurations that were not routed give cell and macro area
  before layout.
- **Energy** is event counts times per-event energies:
  - memory energies come from CACTI;
  - logic energies per instruction class come from the routed patch, with gate-level switching activity replayed
    from the RTL and analysed with OpenSTA [@OpenSTA];
  - the clock trees and the leakage of the top level are measured on the routed chip.

  Replaying real workload data through the routed patch gives {{ num("asic45.model_bias") }} less patch-logic energy
  than the per-class model, so the model is an upper bound for the logic.
- **Time** is the counted array cycles at {{ num("asic45.clock") }}. Host, DMA and DRAM work are outside the chip.

The SRAM macros are models, not compiled memories. No multi-corner, IR-drop or layout-versus-schematic sign-off was
run. These figures estimate cost and scaling. They do not describe a tape-out-ready design.

## What is not measured

- There is no image sensor: frames come from DRAM by DMA.
- Board power is the whole system-on-module, not the accelerator alone.
- Configurations other than `(6, 64, 1024, 4)` (the 30 September 2026 image) and `(6, 100, 1024, 4)`
  (Cereals v1) are estimated with the models, not built.
- fViT's tokeniser is excluded on every platform, and no end-to-end fViT time was measured.
- The Jetson GPU numbers were not re-measured here, and only PixelRNN and fViT have matched-size ports.
- The current timeline is sequential: do not infer overlap of CPU, DMA and array work beyond what the
  measurements show.
