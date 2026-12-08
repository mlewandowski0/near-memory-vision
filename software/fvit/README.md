# fViT: the tinySTT v4 layout A encoder

> **Scope, first.** Cereals, the Arm Cortex-A53 and the Jetson GPUs run the same task at the same size (100 tokens,
> 6 and 3 passes) with the same model archive, and every platform's output is checked bit for bit against the same
> test vectors. Two things are not equal and are disclosed: **the model was co-designed with this array** (below), and
> **each platform is timed from its own preferred input layout** (tokenisation and layout preparation untimed on all
> three; protocol decision of 25 October 2026, audit finding 11). The reported Cereals and A53 numbers were
> measured in one session from this tree's source (fork commit `5874f933`), [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (audit B3). **The tokeniser is
> excluded on every platform** and costs
> 0.65 ms on one A53, about 38 % of Cereals's 1.687 ms ("End to end" below). The Jetson numbers are N. Fry's
> measurements (cereals-benchmarks) and cannot be re-taken here.

## The task

A small vision-transformer encoder (tinySTT v4, layout A; N. Fry): one 120 × 120 RGB crop, cut into 100 foveated
tokens (boxes of different sizes, each resampled to 3 × 6 × 6 int8 "token pictures"), to a 100 × 16 int8 latent.

- **Model:** embedding 108 → 72 plus a per-token constant; then P passes of a pre-norm block, D = 72, 6 heads of 12
  with ReLU in place of softmax, MLP 144; pass 1 uses block A's weights, passes 2–6 the shared block B (each pass its
  own norms; the first stream value x0 is added back before passes 2–6); a latent layer 72 → 16. **fViT = 6 passes**
  (34.4 M MACs), **fViT-small = 3 passes** (17.7 M MACs).
- **Arithmetic:** int8 tensors with power-of-two scales; every layer is clip8((32 + Σ a·w + 64·b) >> 6), every norm a
  folded per-channel scale and offset, every requantisation a round-half-up shift with saturation. Integer
  throughout, so every platform reproduces the reference exactly. [`reference/README.md`](reference/README.md) states
  each stage.
- **Data:** the model archive `tinystt_v4_layoutA.bin` (weights and the test vectors of 16 crops, every intermediate),
  SHA-256 `60d26b1b…5930`, from cereals-benchmarks commit `1318bf3`; not in this repository.
  [`reference/fetch_archive.sh`](reference/fetch_archive.sh) puts it at `build/fvit/`.

**Co-design, disclosed.** tinySTT v4 layout A was designed for this array: 100 tokens fill the 10 × 10 patches one to
one, D = 72 is two slots of 36 PEs, and every layer shift is 6, the MAC's fixed SCALE_CLIP shift. Three cereals-v1
features were added with this workload family in mind and are used by the measured program: **SPILL.CHIP** (K and V
stay on chip), **IMPORT.REPL.SEL** (17-cycle packers) and the **10-band LDG.TILE** (one strip carries a whole patch row
of keys). The ablation in [`cereals/README.md`](cereals/README.md) rebuilds the program without each (model only:
1.504 → 1.533 ms without the 10 bands, → 1.609 ms without IMPORT.REPL.SEL, 2.169 ms + host K / V for the version with
neither on-chip K / V nor the new packers).

## Folders

| Folder | Contents |
|---|---|
| [`reference/`](reference/README.md) | the data step (`fetch_archive.sh`), the archive reader and reference arithmetic (`tinystt_reference.hpp`: N. Fry's `cpu_baseline.cpp` ported unchanged), `make check` against every `tv.*` |
| [`cereals/`](cereals/README.md) | the measured Cereals program `fvit_iob.cpp` (x2, the default build) and its 11 ablation variants, the list cycle model, `make` / `make check` |
| [`ARM_A53/`](ARM_A53/README.md) | the measured A53 baseline `fvit-stt`: int8 GEMMs on a 4 × 4 SMULL / SMLAL2 / SADALP kernel, fused epilogues |
| [`Jetson/`](Jetson/README.md) | N. Fry's GPU port (cereals-benchmarks `1318bf3`, `tinystt_gpu.cu`, the measured program), restructured for review |

## Contract on each platform

| | Cereals (KV260 PL, 60 × 60 PEs, 200 MHz) | A53 (KV260 PS, 4 × 1.333 GHz) | Jetson Nano / AGX Orin |
|---|---|---|---|
| Input when timing starts | the crop's **60 × 60 × 3 token mosaic** (10.8 KB: each token's 108 values over its patch's 36 PEs, 3 frames) in host RAM | the crop's **padded token-picture rows** (100 rows of 112 bytes: 108 values + 4 zeros) in RAM | the crop's **100 × 108 token pictures** in device memory (the same DRAM on a Jetson) |
| Output when timing stops | the 100 × 16 int8 latent in host RAM, unpacked from the cacheable RX buffer | the 100 × 16 int8 latent in RAM | the 100 × 16 int8 latent in pinned, mapped host memory |
| Inside the interval (one output) | copy of the mosaic into the TX buffer, its LOAD.DRAM, one recorded command list (2,812 commands at 6 passes: 1,548 launches, 1,226 FETCH.CHIP, 36 SPILL.CHIP), the UNLOAD.DRAM and RX DMA with cache invalidation, the latent unpack | `Encoder::encode_padded`: one OpenMP region | Nano: one kernel launch; Orin: one CUDA graph of 1 + 2P kernels; then `cudaStreamSynchronize` |
| Excluded | tokeniser and the scatter into the mosaic; archive load; the resident store image of every weight, bias and norm frame (130,112 B, written once); kernel upload; list recording; the per-output check | tokeniser and `Encoder::prepare`; archive load; weight packing; allocation; the checks | tokeniser; archive load; weight and picture upload; allocation; graph capture; the checks |
| Correctness | every timed latent checked between outputs (final session: 88,386 at 6 passes, 165,402 at 3; 0 mismatches), plus crop 0 stage by stage and the 16 latents before timing | every stage of the 16 crops at 1, 3 and 6 passes and 24 synthetic sets, before timing at the run's thread count; the timed outputs are not re-checked | before timing and again after the windows (1,116,000 / 655,200 values) |

Statistic, every platform: a warm-up (on Cereals, the untimed checks), then five 30 s windows of back-to-back outputs cycling through the 16 crops;
reported is the median time per output in that continuous stream, with the sustained time (window span / outputs).
Cereals's windows also contain the untimed latent check and the next mosaic copy, so its sustained time is the
window throughput.

## Results

Reported numbers: [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) for Cereals and the A53 (one session; ratios A53 / Cereals, recomputed from its
`final.json`). Jetson: cereals-benchmarks, not re-measured.

| Platform | 6 passes: median ms (sustained) | 3 passes: median ms (sustained) | mJ total, 6 / 3 | mJ above B0, 6 / 3 | Evidence |
|---|--:|--:|--:|--:|---|
| **Cereals** (cereals-v1, x2) | **1.6870** (1.6976) | **0.8970** (0.9071) | **9.691** / **5.143** | 4.330 / 2.279 | [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md): 88,386 / 165,402 latents, every one checked |
| **A53** `fvit-stt`, 4 threads ACTIVE, PL empty | **2.9726** (2.9848) | **1.5144** (1.5239) | 12.176 / 6.238 | 2.712 / 1.399 | the same; verified before timing |
| A53 `fvit-stt`, 1 thread ACTIVE, PL empty | 11.5802 (11.5850) | 5.9172 (5.9194) | 39.134 / 19.983 | **2.537** / **1.286** | the same |
| Jetson Nano, MAXN | 1.740 | 0.918 | 12.04 / 6.31 | (above its idle: 7.83 / 4.09) | cereals-benchmarks `docs/results.md`, campaign `2026-10-22_campaign3_fvit-tinystt-v4` |
| AGX Orin, MAXN | 0.122 | 0.072 | 3.17 / 1.80 | (above its idle: 2.27 / 1.31) | same |

Further Cereals values (final session): window spread 0.03 % / 0.05 % (sustained), mean power 5.709 / 5.668 W,
2.487 / 1.294 mJ above B1. A53 window spread at 4 threads 0.11 % / 0.18 %.

**Energy.** Cereals and A53: INA260 on VCC_SOM (the SOM supply, not the whole board), hwmon; per window ∫P / outputs.
**Total** leads. Above an idle reference B: (∫P − B·T) / outputs, with **B1** = idle with the Cereals image loaded
(4.2429 ± 0.0099 W) and **B0** = idle with the PL empty (3.1572 ± 0.0045 W), both measured in the same session;
B1 − B0 = 1.086 W is the PL's idle, which Cereals carries above B0. An idle error δ moves an above-idle value by
δ × the sustained time per output ([`../README.md`](../README.md), "Idle uncertainty"). Jetson: module input power,
20 ms sampling, at the default clock scaling, from runs separate from the fixed-clock timing runs (the Nano's
fixed-clock runs logged 11.63 / 5.91 mJ); "above idle" subtracts that board's idle with nothing running. The rails
differ (VCC_SOM against module input; Orin: VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0), so Jetson energies are indicative,
not a like-for-like ratio ([`Jetson/README.md`](Jetson/README.md)).

**Comparison.**

- **Against the A53** (the competent baseline): Cereals is **1.76× / 1.69× faster** at 4 threads (6 / 3 passes:
  2.9726 / 1.6870 and 1.5144 / 0.8970; sustained 1.76× / 1.68×) and uses **1.26× / 1.21× less total energy** per output
  than the A53's lowest-total configuration, 4 threads (12.176 / 9.691 and 6.238 / 5.143). **Above B0 the A53 uses
  less**: its lowest, 1 thread, needs 0.59× / 0.56× of Cereals's energy (2.537 / 4.330 and 1.286 / 2.279; 0.63× /
  0.61× at 4 threads), because Cereals carries the PL's idle. Against cereals-benchmarks' `cpu_baseline.cpp`
  (14.03 / 7.14 ms) the factors would be 8×; that baseline was weak and is withdrawn (audit finding 3).
- **Against the Jetson Nano**: **on par** in time (Cereals 1.03× / 1.02× faster: 1.740 / 1.687, 0.918 / 0.897);
  total energy per output 9.69 against 12.04 mJ (6 passes), on different rails.
- **Against the AGX Orin**: the Orin is **12–14× faster** (13.8× / 12.5×: 1.687 / 0.122, 0.897 / 0.072) and uses about
  3× less total energy per output (9.691 / 3.17 = 3.06, 5.143 / 1.80 = 2.86).
- **The A53's distance from its limit**: 1.8× its simple bound (1.64 / 0.84 ms against the 25 October medians; 2.3×
  against the MAC kernel alone, 34.4 M / 17.7 M MACs at 3 NEON operations per 16; [`../README.md`](../README.md),
  "Optimisation effort").

**Earlier sessions.** Cereals 1.687 / 0.897 ms median, 9.726 / 5.161 mJ total (lv1, 24 Oct,
[`lv1_board_20261024`](../../research/paper/cereals_v1_2026_10/results/lv1_board_20261024/README.md)); A53 4t ACTIVE,
pre-move binary `01195a23…`: 2.942 / 1.497 ms (sustained 3.201 / 1.634), 12.962 / 6.619 mJ total, 2.825 / 1.449 mJ above
B0 (25 Oct, [`final_board_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md)).
The final A53 medians are 1.0 / 1.2 % higher with the binary built from this tree (cause not investigated).

**End to end (audit B8).** Every row above is the encoder alone: the tokeniser (camera image → token pictures) is
excluded on every platform, and it is not small: 0.65 ms on one A53 (cereals-benchmarks `docs/protocol.md`), about
38 % of Cereals's 1.687 ms. On the KV260 the host would run it; serially before the array that makes ≈ 2.34 ms per
output, overlapped on another A53 core (not implemented) it could hide behind the array. The A53 and GPU rows would
add their own tokeniser time, so the encoder-only ratios overstate the end-to-end ones against the A53. Not measured.

**Model against board.** The board's 1.687 / 0.897 ms are 12.2 % / 14.9 % above the list model's makespan (1.504 /
0.781 ms, `cereals/list_model.py`). The same model is within 1 % of the board for GBP-DFF; the difference for fViT is
**not explained** (candidates in [`cereals/README.md`](cereals/README.md) "Model against board"; the deciding check
is an RTL replay of the 1-pass list). The board number is the one reported.

## Reproduce

```bash
make -C software/fvit/reference check   # fetch the archive (cereals-benchmarks 1318bf3), reference vs every tv.*
make -C software/fvit/cereals         # host-simulator x2 + KV260 binary (cross, board GCC 11.4 in a container)
make -C software/fvit/cereals check   # x2 at 1, 3, 6 passes, strict simulator: every stage of crop 0, 16 latents
make -C software/fvit/cereals ablation  # x2 and the 11 ablation variants -> build/fvit/results/summary.md
make -C software/fvit/ARM_A53 check     # x86 1 / 4 threads at 6 and 3 passes, qemu-aarch64 6 passes
make -C software/fvit/Jetson check      # the local GPU (see Jetson/README.md)
```

Board procedures: [`cereals/README.md`](cereals/README.md) "Run" (the measured session used
`lv1_board_20261024/harness/`), [`../common/a53_harness/README.md`](../common/a53_harness/README.md), and
`docs/board_care.md`.

## Identity of the move

`build/software_fvit_identity/` (in the private fork's untracked `build/`, not in this repository; README and scripts
there; before = `git archive` of fork HEAD `dbed1560`):

- **Cereals:** x2 and the 11 ablation variants at 1, 3 and 6 passes, 36 / 36 identical: every kernel word
  (`programs.txt`), the recorded list (`events.txt`, `lists.txt`), the resident store image (`resident.bin`), every
  check line and the model's cycles. The aarch64 x2 binary built with the board's compiler version is byte-identical
  (`b42247a1…`) to the build of the source before the move.
- **A53:** the latents and every traced stage of the 16 crops (1, 3, 6 passes) and of 24 synthetic sets identical
  before and after the polish, on x86 and aarch64 (qemu), at 1 and 4 threads; the machine code of the timed path
  changed slightly, hence the re-measurement.
- **Jetson:** see [`Jetson/README.md`](Jetson/README.md) "Identity".
