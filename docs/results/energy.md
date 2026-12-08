# Energy

Cereals v1 uses less total energy per output than the A53's lowest-energy configuration at every workload: from {{ num("v1.e_ratio_min") }} less (PixelRNN) to {{ num("v1.e_ratio_max") }} less (DIP). This holds even though Cereals is charged with the idle power of the programmable logic. Measured above the idle power of the chip with the programmable logic empty, the ranking changes for two workloads: one A53 core needs less energy than Cereals for PixelRNN and fViT. {{ badge("measured") }}
{: .lead }

The numbers come from the final board session of Cereals v1, 25 October 2026
([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
The protocol is described in [how to read our numbers](reading-numbers.md#energy-on-the-board).

## How energy is measured

The board's INA260 monitor measures VCC_SOM, the supply of the system-on-module: the Cortex-A53 cores,
the programmable logic (PL) and the DRAM, but not the carrier board. Each configuration runs five 30 s
windows of back-to-back outputs. The energy per output is the integral of the power over a window divided
by the number of outputs, and the median over the five windows is reported.

- **Total** energy per output includes everything the system-on-module draws. Total energy is the
  headline comparison: it needs no idle reference, so it carries no idle uncertainty.
- **Above an idle reference B**, the energy per output is (∫P − B·T) / outputs. Two references were
  measured in the same session. **B1** is the idle power with the Cereals v1 image loaded,
  {{ num("v1.b1") }}. **B0** is the idle power with the PL empty (no overlay, no driver),
  {{ num("v1.b0") }}. Each is the mean ± half the spread of six 30 s readings.
- The difference, B1 − B0 = {{ num("v1.pl_idle_w") }}, is the PL's own idle power with the image loaded.
  Above B0, Cereals carries this idle power and the A53 carries nothing extra, because the A53 ran with
  the PL empty. Above B1 is given only for Cereals. The A53 never ran with the image loaded, so an
  A53 value above B1 does not exist.
- The A53 was measured at four threads and at one thread, both with OpenMP active waiting. Its time
  comes from a timing pass and its energy from a separate energy pass, so that the power sampler does
  not slow the timed run. Four threads gave the lowest total energy at every workload, and one thread
  the lowest energy above B0.

## Measured energy per output

| Workload | Cereals total / above B1 / above B0 | A53 × 4 total / above B0 | A53 × 1 total / above B0 | Total ratio (A53 × 4 / Cereals) | Above-B0 ratio (A53 × 1 / Cereals; × 4 / Cereals) |
|---|---:|---:|---:|---:|---:|
| DIP S10, 240 × 240 frame | **{{ num("v1.dip.ll_mj") }}** ¹ / {{ num("v1.dip.ll_mj_b1") }} / {{ num("v1.dip.ll_mj_b0") }} | {{ num("v1.dip.a53_4t_mj") }} / {{ num("v1.dip.a53_4t_mj_b0") }} | {{ num("v1.dip.a53_1t_mj") }} / {{ num("v1.dip.a53_1t_mj_b0") }} | **{{ num("v1.dip.e_ratio") }}** | {{ num("v1.dip.e_ratio_b0") }}; {{ num("v1.dip.e_ratio_b0_4t") }} |
| PyrLK, 60 × 60 field | **{{ num("v1.pyrlk.ll_mj") }}** / {{ num("v1.pyrlk.ll_mj_b1") }} / {{ num("v1.pyrlk.ll_mj_b0") }} | {{ num("v1.pyrlk.a53_4t_mj") }} / {{ num("v1.pyrlk.a53_4t_mj_b0") }} | {{ num("v1.pyrlk.a53_1t_mj") }} / {{ num("v1.pyrlk.a53_1t_mj_b0") }} | **{{ num("v1.pyrlk.e_ratio") }}** | {{ num("v1.pyrlk.e_ratio_b0") }}; {{ num("v1.pyrlk.e_ratio_b0_4t") }} |
| GBP-DFF S11, 120 × 120 depth map | **{{ num("v1.gbp.ll_mj") }}** / {{ num("v1.gbp.ll_mj_b1") }} / {{ num("v1.gbp.ll_mj_b0") }} | {{ num("v1.gbp.a53_4t_mj") }} / {{ num("v1.gbp.a53_4t_mj_b0") }} | {{ num("v1.gbp.a53_1t_mj") }} / {{ num("v1.gbp.a53_1t_mj_b0") }} | **{{ num("v1.gbp.e_ratio") }}** | {{ num("v1.gbp.e_ratio_b0") }}; {{ num("v1.gbp.e_ratio_b0_4t") }} |
| PixelRNN, 16 frames of 64 × 64 | **{{ num("v1.pixelrnn.ll_mj") }}** / {{ num("v1.pixelrnn.ll_mj_b1") }} / {{ num("v1.pixelrnn.ll_mj_b0") }} | {{ num("v1.pixelrnn.a53_4t_mj") }} / {{ num("v1.pixelrnn.a53_4t_mj_b0") }} | {{ num("v1.pixelrnn.a53_1t_mj") }} / **{{ num("v1.pixelrnn.a53_1t_mj_b0") }}** | **{{ num("v1.pixelrnn.e_ratio") }}** | **{{ num("v1.pixelrnn.e_ratio_b0") }}** (A53 lower); {{ num("v1.pixelrnn.e_ratio_b0_4t") }} |
| fViT, 6 passes ² | **{{ num("v1.fvit6.ll_mj") }}** / {{ num("v1.fvit6.ll_mj_b1") }} / {{ num("v1.fvit6.ll_mj_b0") }} | {{ num("v1.fvit6.a53_4t_mj") }} / {{ num("v1.fvit6.a53_4t_mj_b0") }} | {{ num("v1.fvit6.a53_1t_mj") }} / **{{ num("v1.fvit6.a53_1t_mj_b0") }}** | **{{ num("v1.fvit6.e_ratio") }}** | **{{ num("v1.fvit6.e_ratio_b0") }}** (A53 lower); {{ num("v1.fvit6.e_ratio_b0_4t") }} |
| fViT-small, 3 passes ² | **{{ num("v1.fvit3.ll_mj") }}** / {{ num("v1.fvit3.ll_mj_b1") }} / {{ num("v1.fvit3.ll_mj_b0") }} | {{ num("v1.fvit3.a53_4t_mj") }} / {{ num("v1.fvit3.a53_4t_mj_b0") }} | {{ num("v1.fvit3.a53_1t_mj") }} / **{{ num("v1.fvit3.a53_1t_mj_b0") }}** | **{{ num("v1.fvit3.e_ratio") }}** | **{{ num("v1.fvit3.e_ratio_b0") }}** (A53 lower); {{ num("v1.fvit3.e_ratio_b0_4t") }} |

Ratios are the A53's energy divided by Cereals's, so a ratio above one means Cereals uses less. The
total ratio uses the A53's lowest-total configuration (four threads). The first above-B0 ratio uses the
A53's lowest configuration above B0 (one thread).

¹ DIP's energy per frame includes about 91 µs of untimed output checking per frame. Without that check it
was {{ num("v1.dip.mj_checkfree") }} in total (24 October).
² Encoder only. The tokeniser is excluded on every platform: it takes {{ num("v1.fvit.tokeniser_ms") }} on
one A53, about {{ num("v1.fvit.tokeniser_share") }} of Cereals's 6-pass encoder time.

## Why the two references disagree

Total energy is power multiplied by time. Cereals v1 draws more power than the A53, both because it
carries the PL's idle power of {{ num("v1.pl_idle_w") }} and because it runs the array as well as the host.
It still finishes each output {{ num("v1.speedup_min") }} to {{ num("v1.speedup_max") }} faster than four
cores, so its total energy per output is lower at every workload. Above B0, the A53's idle power is
removed but the PL's is not, and the A53's lowest configuration is a single core that runs slowly but adds little
power. In that comparison, Cereals still needs less energy for DIP ({{ num("v1.dip.e_ratio_b0") }}),
GBP-DFF ({{ num("v1.gbp.e_ratio_b0") }}) and PyrLK ({{ num("v1.pyrlk.e_ratio_b0") }}). For PixelRNN and
fViT, where its speed-up is smallest, one A53 core needs less: {{ num("v1.pixelrnn.e_ratio_b0") }} of
Cereals's energy for PixelRNN, and {{ num("v1.fvit3.e_ratio_b0") }} to {{ num("v1.fvit6.e_ratio_b0") }} for
fViT.

Above B1, which removes the PL's idle power as well, Cereals's work adds only
{{ num("v1.pixelrnn.ll_mj_b1") }} per PixelRNN output and {{ num("v1.fvit6.ll_mj_b1") }} per 6-pass fViT
output. There is no A53 value above B1 to compare these with (see above).

!!! warning "Limits of these numbers"
    - **One rail.** VCC_SOM covers the CPU cores, the PL and the DRAM of the system-on-module, not the
      carrier board and not the accelerator alone.
    - **Idle uncertainty.** An idle error of δ watts changes a value above idle by δ times the sustained
      time per output. In this session the drift of B1 moves Cereals's values above B1 by 1–1.4 %, and
      the drift of B0 moves the A53's values above B0 by at most 3.7 %
      ([idle uncertainty](../../software/README.md#evaluation-protocol-one-page)).
    - **Baselines and effort.** The A53 runs the competent baselines of `software/*/ARM_A53/`. Cereals
      had more optimisation effort, and the workloads were resized and partly co-designed for the array
      ([performance](performance.md)).
    - **Checking.** Cereals's windows include untimed checking of every output, which its energy
      per output pays for (about 91 µs a frame for DIP). The A53 is verified before timing.

## Jetson GPUs (indicative)

N. Fry measured the energy of the GPU ports on the module input power of each Jetson
(cereals-benchmarks `1318bf3`, not re-measured here). That rail is not equivalent to the KV260's
VCC_SOM, so these values are indicative and not like-for-like ratios. A matched-size comparison exists
only for PixelRNN and fViT.

| Workload | Cereals total | Jetson Nano total / above its idle | AGX Orin total / above its idle |
|---|---:|---:|---:|
| PixelRNN | {{ num("v1.pixelrnn.ll_mj") }} | {{ num("v1.pixelrnn.nano_mj") }} / {{ num("v1.pixelrnn.nano_mj_idle") }} | {{ num("v1.pixelrnn.orin_mj") }} / {{ num("v1.pixelrnn.orin_mj_idle") }} |
| fViT, 6 passes | {{ num("v1.fvit6.ll_mj") }} | {{ num("v1.fvit6.nano_mj") }} / {{ num("v1.fvit6.nano_mj_idle") }} | {{ num("v1.fvit6.orin_mj") }} / {{ num("v1.fvit6.orin_mj_idle") }} |
| fViT-small, 3 passes | {{ num("v1.fvit3.ll_mj") }} | {{ num("v1.fvit3.nano_mj") }} / {{ num("v1.fvit3.nano_mj_idle") }} | {{ num("v1.fvit3.orin_mj") }} / {{ num("v1.fvit3.orin_mj_idle") }} |

The Jetson energies come from runs at the default clock scaling, separate from the fixed-clock runs that
gave their times. No comparable GPU port exists for PyrLK, GBP-DFF or DIP S10.

!!! success "What we found"
    Charged with the PL's idle power, Cereals v1 uses less total energy per output than the A53's
    lowest-total configuration at every workload, from {{ num("v1.e_ratio_min") }} less for PixelRNN to
    {{ num("v1.e_ratio_max") }} less for DIP. Measured above the PL-empty idle (B0), Cereals still uses
    less energy for DIP, GBP-DFF and PyrLK, but one A53 core uses less for PixelRNN
    ({{ num("v1.pixelrnn.e_ratio_b0") }}) and fViT ({{ num("v1.fvit3.e_ratio_b0") }} to
    {{ num("v1.fvit6.e_ratio_b0") }}). Where the speed-up is small, the PL's idle power of
    {{ num("v1.pl_idle_w") }}, which Cereals carries for the whole of every output, weighs heavily in
    the comparison above B0. A design that gated the idle logic would change this term; we did not
    measure one.

## Earlier analysis: sensor path against CPU path, 30 September 2026 image

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    This section is a modelling argument built on the 48 × 48 image of the 30 September 2026 release,
    its earlier workload sizes, and energies measured above that image's idle (B1) on 5–7 October 2026.
    It was not repeated for Cereals v1. Its CPU-path energies and CPU ratios were measured against the
    superseded A53 baselines, which were weak
    ([superseded baselines](../../software/README.md#superseded-baselines)). They are not the comparison
    and are omitted here. What remains is the size of the interface terms relative to the computation.

The primary motivation for Cereals is new algorithms for fast robotic perception. Energy is often given
as a second motivation for computing in a sensor: a byte sent from a stacked sensor to a logic die costs
about {{ num("e.stack") }}, whereas sending it over MIPI costs about {{ num("e.mipi") }}
[@feng_invited_2023]. The analysis compared two ways of producing the same result in system memory:

- **Sensor path.** The pixel array delivers its frames to Cereals over a stacked interconnect, and
  Cereals sends its result to the system-on-chip, which writes it to DRAM.
- **CPU path.** The sensor sends its frames to the system-on-chip, which writes them to DRAM and
  computes the result on the CPU.

The energy per output of each path is

\[
E_\mathrm{S} = n_\mathrm{in}\,e_\mathrm{3D} + E_\mathrm{A} + n_\mathrm{out}\,e_\mathrm{L},
\qquad
E_\mathrm{C} = n_\mathrm{in}\,e_\mathrm{L} + E_\mathrm{CPU},
\]

where n<sub>in</sub> and n<sub>out</sub> are the bytes of sensor data and result, e<sub>3D</sub> is the
stacked link ({{ num("e.stack") }}), and e<sub>L</sub> is MIPI ({{ num("e.mipi") }}) plus a write into
the board's LPDDR4 DRAM ({{ num("e.dramw") }}). The difference,

\[
E_\mathrm{C} - E_\mathrm{S} = (n_\mathrm{in} - n_\mathrm{out})\,e_\mathrm{L} - n_\mathrm{in}\,e_\mathrm{3D}
+ (E_\mathrm{CPU} - E_\mathrm{A}),
\]

separates the interface (the first two terms) from the computation (the last).

| Per output, 30 September image and sizes | DIP (144 × 144) | PixelRNN | GBP-DFF (96 × 96) | PyrLK (144 × 144) | fViT (September model) |
|---|---:|---:|---:|---:|---:|
| n<sub>in</sub> e<sub>3D</sub>, modelled | {{ num("dip.e_in3d") }} | {{ num("pixelrnn.e_in3d") }} | {{ num("gbp.e_in3d") }} | {{ num("pyrlk.e_in3d") }} | {{ num("fvit.e_in3d") }} |
| n<sub>out</sub> e<sub>L</sub>, modelled | {{ num("dip.e_outL") }} | {{ num("pixelrnn.e_outL") }} | {{ num("gbp.e_outL") }} | {{ num("pyrlk.e_outL") }} | {{ num("fvit.e_outL") }} |
| n<sub>in</sub> e<sub>L</sub>, modelled | {{ num("dip.e_inL") }} | {{ num("pixelrnn.e_inL") }} | {{ num("gbp.e_inL") }} | {{ num("pyrlk.e_inL") }} | {{ num("fvit.e_inL") }} |
| E<sub>A</sub>, measured above B1 | {{ num("dip.e_array") }} | {{ num("pixelrnn.e_array") }} | {{ num("gbp.e_array") }} | {{ num("pyrlk.e_array") }} | {{ num("fvit.e_array") }} |

The interface terms are at most tens of microjoules per output, whereas the array's computation cost a
quarter of a millijoule to several millijoules. The cheaper stacked link therefore saves almost nothing,
and the sign of E<sub>C</sub> − E<sub>S</sub> is set by the computation, E<sub>CPU</sub> − E<sub>A</sub>.
This agrees with CamJ, which makes the same comparison with modelled energies and concludes that computing
inside the sensor saves energy only when the application is dominated by communication
[@ma_camj_2023]. The Cereals v1 energies above B1 in the table above are of the same order, but the
interface terms were not recomputed for the v1 sizes.

## As a 45 nm chip

Cereals v1 has also been placed and routed in an open 45 nm flow ([the 45 nm chip](area.md)). At
{{ num("asic45.clock") }} the chip needs {{ num("asic45.dip.uj") }} per DIP frame,
{{ num("asic45.pixelrnn.uj") }} per PixelRNN sequence and {{ num("asic45.gbp.uj") }} per GBP-DFF depth map.
That is {{ num("asic45.pixelrnn.vs_b1") }} to {{ num("asic45.dip.vs_b1") }} less than the energy Cereals v1 adds
above B1 on the board. {{ badge("asic") }}

With the sleep gate closed, the chip idles at {{ num("asic45.idle") }}, almost all of it leakage. At 30 outputs per
second, idle power is most of the energy per output, so gating between outputs matters more than the active energy.
We do not compare the 45 nm estimate with the CPU, which is built in a different technology.

!!! warning "Limitation"
    The comparison is with a general-purpose core on the same device. An accelerator on the
    system-on-chip would use less energy than the A53, and the outcome would then depend on how
    efficient that accelerator is relative to Cereals.

Next: the [workloads](../workloads/index.md) behind these numbers, or the
[limitations and roadmap](../project/limitations.md).
