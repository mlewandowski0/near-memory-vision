# Performance on the KV260

Cereals v1 runs all five workloads faster than the four Cortex-A53 cores of the same chip running competent baselines: {{ num("v1.speedup_min") }} (PixelRNN) to {{ num("v1.speedup_max") }} (DIP) per output, at the median. None of the five maps one PE to one pixel. The workloads were resized to fill the 60 × 60 array, and the two sides did not receive equal optimisation effort. {{ badge("measured") }}
{: .lead }

All numbers on this page come from the final board session of Cereals v1, 25 October 2026
([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
In that session the five Cereals workloads and the A53 baselines were built from one commit and measured
with the protocol described in [how to read our numbers](reading-numbers.md#the-evaluated-image). The full rows,
with window spreads and mean power, are in [`software/README.md`](../../software/README.md) and in each
workload's README.

## Time per output

| Workload | Size per output | Cereals, median / sustained | A53 × 4, median / sustained | A53 × 1, median | Speed-up over × 4, median; sustained | Speed-up over × 1 |
|---|---|---:|---:|---:|---:|---:|
| [DIP](../workloads/dip.md) S10 | one 240 × 240 frame | **{{ num("v1.dip.ll_ms") }}** / {{ num("v1.dip.ll_sus_ms") }} ¹ | {{ num("v1.dip.a53_4t_ms") }} / {{ num("v1.dip.a53_4t_sus_ms") }} | {{ num("v1.dip.a53_1t_ms") }} | **{{ num("v1.dip.speedup") }}**; {{ num("v1.dip.speedup_sus") }} | {{ num("v1.dip.speedup1") }} |
| [PyrLK](../workloads/pyrlk.md) | one 60 × 60 flow field from 180 × 180 frames | **{{ num("v1.pyrlk.ll_ms") }}** / {{ num("v1.pyrlk.ll_sus_ms") }} | {{ num("v1.pyrlk.a53_4t_ms") }} / {{ num("v1.pyrlk.a53_4t_sus_ms") }} | {{ num("v1.pyrlk.a53_1t_ms") }} | **{{ num("v1.pyrlk.speedup") }}**; {{ num("v1.pyrlk.speedup_sus") }} | {{ num("v1.pyrlk.speedup1") }} |
| [GBP-DFF](../workloads/gbp-dff.md) S11 | one 120 × 120 depth map | **{{ num("v1.gbp.ll_ms") }}** / {{ num("v1.gbp.ll_sus_ms") }} | {{ num("v1.gbp.a53_4t_ms") }} / {{ num("v1.gbp.a53_4t_sus_ms") }} ² | {{ num("v1.gbp.a53_1t_ms") }} | **{{ num("v1.gbp.speedup") }}**; {{ num("v1.gbp.speedup_sus") }} | {{ num("v1.gbp.speedup1") }} |
| [PixelRNN](../workloads/pixelrnn.md) encoder | one sequence of 16 frames of 64 × 64 | **{{ num("v1.pixelrnn.ll_ms") }}** / {{ num("v1.pixelrnn.ll_sus_ms") }} | {{ num("v1.pixelrnn.a53_4t_ms") }} / {{ num("v1.pixelrnn.a53_4t_sus_ms") }} | {{ num("v1.pixelrnn.a53_1t_ms") }} | **{{ num("v1.pixelrnn.speedup") }}**; {{ num("v1.pixelrnn.speedup_sus") }} | {{ num("v1.pixelrnn.speedup1") }} |
| [fViT](../workloads/fvit.md) encoder | 100 tokens, 6 passes ³ | **{{ num("v1.fvit6.ll_ms") }}** / {{ num("v1.fvit6.ll_sus_ms") }} | {{ num("v1.fvit6.a53_4t_ms") }} / {{ num("v1.fvit6.a53_4t_sus_ms") }} | {{ num("v1.fvit6.a53_1t_ms") }} | **{{ num("v1.fvit6.speedup") }}**; {{ num("v1.fvit6.speedup_sus") }} | {{ num("v1.fvit6.speedup1") }} |
| fViT-small encoder | 100 tokens, 3 passes ³ | **{{ num("v1.fvit3.ll_ms") }}** / {{ num("v1.fvit3.ll_sus_ms") }} | {{ num("v1.fvit3.a53_4t_ms") }} / {{ num("v1.fvit3.a53_4t_sus_ms") }} | {{ num("v1.fvit3.a53_1t_ms") }} | **{{ num("v1.fvit3.speedup") }}**; {{ num("v1.fvit3.speedup_sus") }} | {{ num("v1.fvit3.speedup1") }} |

Cereals v1 at {{ num("v1.clock") }} (patch memories at 400 MHz), 60 × 60 PEs. The A53 runs at
{{ num("v1.a53_clock") }} with OpenMP active waiting, and the PL is empty during its runs. **Median** is
the median time per output in a continuous stream (the median over five 30 s windows of each window's
median); **sustained** is the window span divided by the number of outputs. A speed-up is the A53's time
divided by Cereals's; above one favours Cereals. Every interval runs from the input in RAM to the
output in RAM, and each platform starts from its own preferred input layout.

¹ DIP's sustained time includes about 91 µs of untimed output checking per frame. Without that check it
was {{ num("v1.dip.sus_checkfree_ms") }} (24 October).
² GBP-DFF's baseline is `gbp-dff-opt-neon`, the faster of the two measured A53 variants: the other,
`gbp-dff-opt`, takes {{ num("v1.gbp.a53_opt_4t_ms") }} on four cores.
³ Encoder only. The tokeniser is excluded on every platform (see below).

!!! warning "Read the table with these caveats"
    - **Baselines and effort.** The A53 numbers come from the competent baselines in
      `software/*/ARM_A53/`: a bit-sliced PixelRNN, an int8-GEMM fViT, the NEON-division GBP-DFF, and
      DIP S10 and PyrLK written for speed. They replace the weaker baselines that earlier versions of this
      page used ([superseded baselines](../../software/README.md#superseded-baselines)). The two sides did
      not receive equal effort: the Cereals mappings went through several optimisation rounds, and ISA
      features were added for them, whereas each A53 baseline had one competent pass and runs
      {{ num("v1.a53_bound_min") }} to {{ num("v1.a53_bound_max") }} slower than a simple throughput bound
      ([optimisation effort](../../software/README.md#optimisation-effort-audit-b4)).
    - **Co-designed sizes.** Every size was chosen to fill the 60 × 60 array exactly, so these are
      resized and partly co-designed workloads. fViT's model was designed for the array, and three
      instructions (SPILL.CHIP, IMPORT.REPL.SEL and the 10-band LDG.TILE) were added with it in mind.
      PyrLK and GBP-DFF use XOP and DIVSTEP, which were added after profiling them.
    - **fViT excludes its tokeniser** on every platform. The tokeniser takes {{ num("v1.fvit.tokeniser_ms") }}
      on one A53, about {{ num("v1.fvit.tokeniser_share") }} of Cereals's 6-pass encoder time, so the
      encoder-only ratios overstate the end-to-end ones for Cereals against the A53. The end-to-end time
      was not measured.
    - **Synthetic, slow-moving input.** The DIP and PyrLK inputs are synthetic re-renders of a drone
      flyover at 833⅓ and 625 frames per second, so the image moves only {{ num("v1.drone.motion_px") }}
      per frame (median). Every platform processes the same frames.
    - **Checking.** Cereals checks every timed output bit for bit, outside the timed interval. The A53 is
      verified before timing and does not re-check its timed outputs.
    - **Timing margin.** The Cereals v1 image meets timing at 200 / 400 MHz with
      {{ num("v1.setup_slack") }} setup and {{ num("v1.hold_slack") }} hold slack, below the project's
      0.200 ns guard band. It was validated on one KV260 at up to {{ num("v1.max_temp") }} and has not
      been characterised across process, voltage, temperature or boards.

## Against the Jetson GPUs

Nicholas Fry measured GPU ports of the workloads on a Jetson Nano and a Jetson AGX Orin
(cereals-benchmarks `1318bf3`). These measurements were not repeated here. A matched comparison, with
the same task at the same size, exists only for PixelRNN and fViT.

| Workload | Cereals median | Jetson Nano (MAXN) | AGX Orin (MAXN) | Nano time / Cereals time | Orin speed-up over Cereals |
|---|---:|---:|---:|---:|---:|
| PixelRNN encoder | {{ num("v1.pixelrnn.ll_ms") }} | {{ num("v1.pixelrnn.nano_ms") }} | {{ num("v1.pixelrnn.orin_ms") }} | {{ num("v1.pixelrnn.vs_nano") }} | {{ num("v1.pixelrnn.orin_faster") }} |
| fViT, 6 passes | {{ num("v1.fvit6.ll_ms") }} | {{ num("v1.fvit6.nano_ms") }} | {{ num("v1.fvit6.orin_ms") }} | {{ num("v1.fvit6.vs_nano") }} | {{ num("v1.fvit6.orin_faster") }} |
| fViT-small, 3 passes | {{ num("v1.fvit3.ll_ms") }} | {{ num("v1.fvit3.nano_ms") }} | {{ num("v1.fvit3.orin_ms") }} | {{ num("v1.fvit3.vs_nano") }} | {{ num("v1.fvit3.orin_faster") }} |
| PyrLK | {{ num("v1.pyrlk.ll_ms") }} | n.c. | n.c. | n.c. | n.c. |
| GBP-DFF | {{ num("v1.gbp.ll_ms") }} | n.c. | n.c. | n.c. | n.c. |
| DIP S10 | {{ num("v1.dip.ll_ms") }} | no port | no port | — | — |

n.c. = not comparable. The PyrLK and GBP-DFF ports ran at other sizes (144 × 144 and 96 × 96), and no
port of either exists at the Cereals v1 size. At those sizes the Jetson Nano was faster than an earlier
Cereals image ([where the GPU appears](../../software/README.md#results)). No GPU port of DIP setting S10
exists. The Nano times are from runs at fixed clocks. The AGX Orin is {{ num("v1.pixelrnn.orin_faster") }}
faster than Cereals on PixelRNN and {{ num("v1.fvit3.orin_faster") }} to {{ num("v1.fvit6.orin_faster") }}
faster on fViT. The Nano is slower than Cereals on PixelRNN and on a par on fViT.

## Workload by workload

**Descriptor-in-Pixel** (setting S10) takes {{ num("v1.dip.ll_ms") }} per 240 × 240 frame at the median,
{{ num("v1.dip.speedup") }} faster than four cores, the largest gain of the five. That median corresponds to
{{ num("v1.dip.rate_med") }} frames per second. The sustained rate of {{ num("v1.dip.rate_sus") }}
frames per second includes the untimed per-frame check. SCAMP-7 runs DIP at over 3,000 frames per second
[@Bose_2025_CVPR]. Ours is a reimplementation at a different resolution, on synthetic input, so the comparison
is only indicative. DIP suits the design: its tracker state stays in the array between frames, its
operations are local, and only the input frame and a sparse list of feature positions cross the
interface.

**PyrLK** takes {{ num("v1.pyrlk.ll_ms") }} per 60 × 60 flow field computed from 180 × 180 frames,
{{ num("v1.pyrlk.speedup") }} faster than four cores, or {{ num("v1.pyrlk.rate_sus") }} fields per second
sustained. Its kernels and the previous frame stay resident, so only one new frame enters per field and
only the field leaves. Nine of its kernels were rewritten for two instructions added in Cereals v1: the
three-address XOP form and the DIVSTEP division step.

**GBP-DFF** takes {{ num("v1.gbp.ll_ms") }} per 120 × 120 depth map, {{ num("v1.gbp.speedup") }} faster
than four cores running the NEON-division baseline. Like DIP, it keeps its state in the array, but it
performs far more arithmetic per pixel, including bit-serial divisions, with every quantity an unsigned
fixed-point integer sized to its range. The focal stack is reloaded into the on-chip store for every
depth map.

**PixelRNN** takes {{ num("v1.pixelrnn.ll_ms") }} per sequence of 16 frames, or
{{ num("v1.pixelrnn.frame_us") }} per frame, and is {{ num("v1.pixelrnn.speedup") }} faster than four cores.
This is the smallest gain of the five. The A53 baseline is bit-sliced, a good fit for PixelRNN's binary
weights and sign inputs. On Cereals, the host packs the input frames inside the timed interval: that
phase takes {{ num("v1.prof.pixelrnn.pack_us") }}, and the array cannot start until the first part of it is done
([where the time goes](profile.md)). The PixelRNN authors report 3.5 ms per frame on SCAMP-5
[@So_2024_CVPR]. It is not stated whether that includes the image transfer, so this comparison is also
only indicative.

**fViT**, the vision-transformer encoder, takes {{ num("v1.fvit6.ll_ms") }} per output at six passes and
{{ num("v1.fvit3.ll_ms") }} at three: {{ num("v1.fvit6.speedup") }} and {{ num("v1.fvit3.speedup") }} faster
than four cores. In the earlier evaluation fViT was the one workload slower than the CPU, but the two
results do not measure the same thing. Cereals v1 runs a different model, co-designed with the array:
100 tokens fill the 10 × 10 patches one to one, and every layer shift matches the MAC lanes' fixed shift.
The A53 baseline is now an int8-GEMM program. On Cereals, one output is a single command list replayed
from the on-chip store: the weights stay resident in the store, and keys and values stay on chip
(SPILL.CHIP), so the host no longer takes part between blocks
([`software/fvit/`](../../software/fvit/README.md)). The board time is
{{ num("v1.prof.fvit6.gap") }} above the cycle model's estimate, and that difference has not been explained.
The encoder-only ratios exclude the tokeniser (see the caveats above).

!!! success "What we found"
    Against competent four-core A53 baselines on the same chip, Cereals v1 is faster at every
    workload: {{ num("v1.dip.speedup") }} for DIP, {{ num("v1.gbp.speedup") }} for GBP-DFF,
    {{ num("v1.pyrlk.speedup") }} for PyrLK, {{ num("v1.fvit3.speedup") }} to {{ num("v1.fvit6.speedup") }}
    for fViT and {{ num("v1.pixelrnn.speedup") }} for PixelRNN, at the median. None of these mappings uses
    one PE per pixel: DIP, PyrLK and PixelRNN hold several pixels in each PE, GBP-DFF changes the pixels
    per PE between pyramid levels, and fViT places one token in each patch. The gain is largest for DIP,
    whose state stays in the array and whose output is sparse. It is smallest for PixelRNN, where the host
    packs the input frames inside the timed interval. These are resized,
    partly co-designed workloads, and the optimisation effort was unequal. A matched GPU comparison
    exists only for PixelRNN and fViT, and there the Jetson AGX Orin is several times faster than
    Cereals v1.

Next: [where the time goes](profile.md).
