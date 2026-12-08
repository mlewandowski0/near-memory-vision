# Workloads

Five vision workloads run on the prototype, each checked bit for bit against an independent reference. Two are published PPA algorithms, which show that Cereals runs existing PPA programs; three are new, and need more state per pixel, wider arithmetic or global communication than existing PPAs provide.
{: .lead }

!!! note "Cereals v1 numbers, earlier mappings"
    **The times, speed-ups and energies on these pages are Cereals v1's**: the deployed 60 × 60-PE
    image, measured in the final board session of 25 October 2026
    ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md))
    against competent A53 baselines on the same chip. Cereals v1 runs every workload at a size that fills
    the 60 × 60 array exactly: DIP setting S10 at 240 × 240 (16 pixels per PE), PyrLK from 180 × 180
    frames to a 60 × 60 field, PixelRNN at 64 × 64 (the M1 mapping), GBP-DFF stage S11 at 120 × 120, and
    fViT as a different, co-designed model (tinySTT v4, layout A: 100 tokens, 6 or 3 passes). Their
    programs, baselines and full results are in [`software/`](../../software/README.md).

    **The mappings each page describes in depth** (memory maps, kernels, sizes) are the earlier 48 × 48
    ones of the 30 September 2026 image, kept because they show how each algorithm maps onto the array.
    Each page says what differs in v1.

Cereals's design follows two goals: algorithms developed for existing PPAs should run on it without
changes to their structure, and it should enable algorithms that existing PPAs cannot run. The
workloads cover both.

<figure class="ll-fig" markdown>
[![The five workloads' procedures](../assets/figures/workloads_overview.png){ width="760" }](../assets/figures/workloads_overview.png)
<figcaption>How each workload proceeds (the paper's workload figure; click to enlarge). <b>(a)</b> DIP
evaluates a local filter around each feature tracked in the previous frame, then blob detection and a
local maximum find where each feature moved. <b>(b)</b> fViT encodes the image into tokens whose regions
grow with distance from the centre, one token per patch; attention is non-local. <b>(c)</b> PyrLK
estimates motion from local gradients, coarse to fine. <b>(d)</b> PixelRNN binarises each frame,
applies binary 5 × 5 convolutions and a recurrent layer whose state stays in PE memory for 16 frames.
<b>(e)</b> GBP-DFF measures focus over a 32-frame sweep, keeps confident depth, and fills in the rest
by Gaussian belief propagation, coarse to fine.</figcaption>
</figure>

The times below are medians per output on the KV260, and the speed-ups are over a competent baseline
on the four Cortex-A53 cores of the same chip {{ badge("measured") }}.

<div class="grid cards" markdown>

-   **[Descriptor-in-Pixel](dip.md)** · *existing PPA algorithm*

    ---

    Point-feature tracking with an 8-bit descriptor kept in every pixel, setting S10 at 240 × 240.
    {{ num("v1.dip.ll_ms") }} per frame, {{ num("v1.dip.speedup") }} faster than four Arm cores.

-   **[PixelRNN](pixelrnn.md)** · *existing PPA algorithm*

    ---

    A convolutional recurrent encoder whose state stays in the array for 16 frames of 64 × 64.
    {{ num("v1.pixelrnn.ll_ms") }} per sequence, {{ num("v1.pixelrnn.speedup") }} faster.

-   **[Depth from focus with GBP](gbp-dff.md)** · *new*

    ---

    Dense 120 × 120 depth from a focal sweep by multi-resolution Gaussian belief propagation, using one,
    many and fractional pixels per PE in one program. {{ num("v1.gbp.ll_ms") }}, {{ num("v1.gbp.speedup") }} faster.

-   **[Pyramidal optical flow](pyrlk.md)** · *new*

    ---

    Lucas–Kanade flow computed entirely in the array, with a least-squares solve at every PE: 180 × 180
    frames to a 60 × 60 field. {{ num("v1.pyrlk.ll_ms") }} per field, {{ num("v1.pyrlk.speedup") }} faster.

-   **[Foveated ViT encoder](fvit.md)** · *new*

    ---

    A transformer encoder co-designed with the array: 100 foveated tokens, one per patch, linear layers
    on the MAC lanes, attention on the bit-serial PEs. {{ num("v1.fvit6.ll_ms") }} for six passes,
    {{ num("v1.fvit6.speedup") }} faster, encoder only: the tokeniser is excluded on every platform.

</div>

## Cereals v1 at a glance

Measured in the final board session of 25 October 2026 {{ badge("measured") }}. Time is the median per
output in a continuous stream; energy is per output on the SOM supply rail (VCC_SOM). Ratios are A53 over
Cereals, so above 1 favours Cereals {{ badge("derived") }}. *Above B0* subtracts the idle power with
the programmable logic empty: Cereals then still carries the idle power of its loaded image, the A53
nothing extra.

| | DIP | PixelRNN | GBP-DFF | PyrLK | fViT, 6 / 3 passes |
|---|---|---|---|---|---|
| Size per output | 240 × 240 frame | 16 × 64 × 64 frames | 32 × 120 × 120 sweep | 180 × 180 frame → 60 × 60 field | 100 tokens of a 120 × 120 crop |
| Cereals v1 | {{ num("v1.dip.ll_ms") }} | {{ num("v1.pixelrnn.ll_ms") }} | {{ num("v1.gbp.ll_ms") }} | {{ num("v1.pyrlk.ll_ms") }} | {{ num("v1.fvit6.ll_ms") }} / {{ num("v1.fvit3.ll_ms") }} |
| Four Cortex-A53 cores | {{ num("v1.dip.a53_4t_ms") }} | {{ num("v1.pixelrnn.a53_4t_ms") }} | {{ num("v1.gbp.a53_4t_ms") }} | {{ num("v1.pyrlk.a53_4t_ms") }} | {{ num("v1.fvit6.a53_4t_ms") }} / {{ num("v1.fvit3.a53_4t_ms") }} |
| Speed-up over four cores | {{ num("v1.dip.speedup") }} | {{ num("v1.pixelrnn.speedup") }} | {{ num("v1.gbp.speedup") }} | {{ num("v1.pyrlk.speedup") }} | {{ num("v1.fvit6.speedup") }} / {{ num("v1.fvit3.speedup") }} |
| Total energy, A53's lowest (four threads) / Cereals | {{ num("v1.dip.e_ratio") }} | {{ num("v1.pixelrnn.e_ratio") }} | {{ num("v1.gbp.e_ratio") }} | {{ num("v1.pyrlk.e_ratio") }} | {{ num("v1.fvit6.e_ratio") }} / {{ num("v1.fvit3.e_ratio") }} |
| Energy above B0, A53's lowest (one thread) / Cereals | {{ num("v1.dip.e_ratio_b0") }} | {{ num("v1.pixelrnn.e_ratio_b0") }} | {{ num("v1.gbp.e_ratio_b0") }} | {{ num("v1.pyrlk.e_ratio_b0") }} | {{ num("v1.fvit6.e_ratio_b0") }} / {{ num("v1.fvit3.e_ratio_b0") }} |
| Matched-size GPU comparison | none: no S10 port | Jetson Nano and AGX Orin | none: GPU at 96 × 96 only | none: GPU at 144 × 144 only | Jetson Nano and AGX Orin |

Read these numbers with their caveats, which each page states next to its tables:

- **Competent baselines, unequal effort.** The A53 baselines are the optimised ones in `software/*/ARM_A53/`,
  not the superseded ones that earlier versions of these pages used; the Cereals programs still had
  more optimisation rounds ([`software/README.md`](../../software/README.md),
  "Optimisation effort").
- **Sizes chosen for the array.** Every size fills the 60 × 60 array exactly: resized, partly co-designed
  workloads. fViT's model was designed for the array, and PyrLK, GBP-DFF and fViT use instructions added
  with them in mind.
- **GBP-DFF** is compared with `gbp-dff-opt-neon`, the faster of the two A53 variants measured.
- **fViT** excludes the tokeniser on every platform; it costs {{ num("v1.fvit.tokeniser_ms") }} on one
  A53, about {{ num("v1.fvit.tokeniser_share") }} of Cereals's six-pass time, so the encoder-only ratios
  overstate the end-to-end ones.
- **DIP and PyrLK** run on synthetic re-renders of a drone flyover at high frame rates, with small motion
  per frame.
- **Timing margin.** The Cereals v1 image meets timing at 200 / 400 MHz with {{ num("v1.setup_slack") }}
  setup and {{ num("v1.hold_slack") }} hold slack, below the project's 0.200 ns guard band; it was
  validated on one KV260, not characterised across process, voltage, temperature or boards.
- **GPU numbers** are N. Fry's measurements, not re-measured here, on another power rail. At the sizes
  where the PyrLK and GBP-DFF ports were measured, the Jetson Nano was faster than the earlier Cereals
  image.

## The 48 × 48 mappings at a glance

This table describes the programs of the 30 September 2026 image that the workload pages describe in
depth, not the Cereals v1 programs: the input sizes, plane counts and bytes per output are theirs.

| | DIP | PixelRNN | GBP-DFF | PyrLK | fViT |
|---|---|---|---|---|---|
| *Algorithm* | | | | | |
| Origin | SCAMP-7 | SCAMP-5 | new | new | new |
| Input | 144² | 16 × 64² | 32 × 96² | 2 × 144² | 48² RGB |
| Result | feature positions | latent | depth map | flow field | latent |
| Parameters | — | binary weights | — | — | {{ num("fvit.params") }} int8 |
| *Mapping* | | | | | |
| Planes reserved per PE, of 1,024 | {{ num("dip.planes") }} | {{ num("pixelrnn.planes") }} | {{ num("gbp.planes") }} | {{ num("pyrlk.planes") }} | {{ num("fvit.planes") }} |
| Resolution set by | memory | model | memory | memory | model |
| *Bytes per output* {{ badge("sim") }} | | | | | |
| Sensor data | {{ num("dip.sensor_bytes") }} | {{ num("pixelrnn.sensor_bytes") }} | {{ num("gbp.sensor_bytes") }} | {{ num("pyrlk.sensor_bytes") }}¹ | {{ num("fvit.sensor_bytes") }} |
| Result, minimal dense encoding | {{ num("dip.result_bytes") }}² | {{ num("pixelrnn.result_bytes") }} | {{ num("gbp.result_bytes") }} | {{ num("pyrlk.result_bytes") }} | {{ num("fvit.result_bytes") }} |
| *Mechanisms beyond NEWS and predication* | | | | | |
| Reductions, broadcasts | — | — | ✓ | — | broadcasts |
| MAC lanes | — | — | — | — | ✓ |
| Host work outside the timed interval | — | classifier | — | — | tokenizer, decoder |

Sensor data counts 8 bits per pixel and channel. ¹ One new frame per flow field when frames stream;
{{ num("pyrlk.sensor_bytes_pairs") }} for an independent pair. ² Sending only the positions of the
{{ num("dip.features_mean") }} tracked features would take {{ num("dip.sparse_bytes") }}. In every
workload the host also tiles, packs and unpacks the transferred data, inside the timed interval.

The [results](../results/index.md) section compares all five: [performance](../results/performance.md),
[where the time goes](../results/profile.md) and [energy](../results/energy.md).
