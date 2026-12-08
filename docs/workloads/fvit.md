# Foveated ViT encoder

<p class="ll-meta">New workload, introduced with Cereals · Cereals v1: a foveated ViT encoder co-designed with the array (tinySTT v4, layout A) · input: a 120 × 120 RGB crop as 100 tokens · output: a 100 × 16 int8 latent · 6 passes (fViT) or 3 (fViT-small)</p>

fViT runs the encoder of a small foveated vision transformer in the array, one token per patch: the linear layers use the shared Type-2 MAC lanes, and the norms and attention run on the bit-serial PEs. On the KV260, Cereals v1 runs the six-pass encoder in {{ num("v1.fvit6.ll_ms") }} (median), {{ num("v1.fvit6.speedup") }} faster than a competent int8 baseline on the four Cortex-A53 cores of the same chip. The tokeniser is excluded on every platform, and it is not small: {{ num("v1.fvit.tokeniser_ms") }} on one A53 core.
{: .lead }

!!! note "Two versions on this page: a different model in v1"
    **The measured numbers on this page are Cereals v1's**: the 60 × 60-PE image, final board
    session of 25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
    Cereals v1 runs a **different model** from the one described below, designed by N. Fry for this
    array (tinySTT v4, layout A; [`software/fvit/`](../../software/fvit/README.md) has the program, the
    contract and the full results):

    - a 120 × 120 RGB crop is cut into 100 foveated tokens, each resampled to a 3 × 6 × 6 int8 "token
      picture"; an embedding maps the 108 values to 72 channels;
    - then 6 passes (fViT) or 3 passes (fViT-small) of a pre-norm transformer block with 72 channels,
      6 heads of 12 with ReLU in place of softmax, and an MLP with 144 hidden units; the first pass has
      its own weights, the others share one block;
    - a last layer maps each token to a 16-value int8 latent.

    **The model was co-designed with the array**: 100 tokens fill the 10 × 10 patches one to one,
    72 channels are two slots of 36 PEs, and every layer's shift is the MAC lanes' fixed SCALE_CLIP shift.
    Three Cereals v1 features were added with this workload family in mind and are used by the measured
    program: SPILL.CHIP (keys and values stay on chip), IMPORT.REPL.SEL (faster packing for the MAC lanes)
    and a 10-band LDG.TILE. All weights stay resident in the on-chip store.

    **The model and mapping described below are the earlier ones**: the September 2026 six-block encoder
    over 40 tokens on the 48 × 48 array of the 30 September 2026 image, where the host streamed the
    weights and exchanged keys and values in every block. They are kept because they show how a
    transformer block maps onto the patches and the MAC lanes.

## Watch it run

There is no video of this workload yet. The figure shows one pass of the earlier encoder described below, on its reference input, from the tokens to the mask.

<figure class="ll-fig" markdown>
![One fViT pass: the input with its 40 foveated tokens, the placement of one token per patch, the 40 × 64 latent read back from the KV260, and the mask decoded on the host](../assets/workloads/fvit_pipeline.png)
<figcaption>One encoder pass on the reference input. a) The 48 × 48 image and its 40 tokens: small ones at the centre (red, L0), larger ones around them (orange, L1) and coarse ones at the edge (white, L2). b) Token t is placed in patch t, so 40 of the 64 patches work and 24 stay idle; L2 tokens are grey here. c) The latent that the KV260 returned for this input with the measured program (5 October 2026), identical to the reference latent; red is positive, blue negative. d) The mask that the host decoder produces from this latent (logits above zero); the board's decoder output matches the reference logits used here to within 10⁻⁴. Only step c runs on Cereals.</figcaption>
</figure>

## What it computes

fViT is the encoder of a foveated vision transformer for point-prompted segmentation, after "Segment This Thing" [@schmidt2025segment]. *Foveated* means that the image is cut into tokens whose size grows with the distance from the point of interest, here the image centre: the encoder sees the centre in detail and the surroundings coarsely, with far fewer tokens than a uniform grid would need.

- **Tokenizer (host, outside the timed interval).** A 3 × 3, stride-3 convolution with 64 output channels turns the 48 × 48 RGB image into a 16 × 16 grid of features. Each token averages a group of grid cells and adds a positional encoding: 16 tokens of one cell (3 × 3 pixels) cover the central 12 × 12 pixels, 12 tokens of 2 × 2 cells form a ring around them, and 12 tokens of 4 × 4 cells cover the outer ring. The result is 40 tokens of 64 int8 values.
- **Encoder (Cereals).** Six transformer blocks with {{ num("fvit.params") }} int8 parameters, 64 channels, 8 attention heads of 8 channels each and an MLP with 128 hidden units. Every block applies LayerNorm, multi-head self-attention, a residual connection, LayerNorm again, the MLP and a second residual connection. All arithmetic is integer, with a fixed scale of 1/64 and requantisation to int8 after each layer.
- **Decoder (host, outside the timed interval).** A small floating-point transformer decoder turns the 40 × 64 latent into 48 × 48 mask logits; the mask is where the logits are positive.

Attention is the part that does not suit a pixel processor array: every token attends to every other token, so the computation is global, and its matrix products need multiply-accumulate operations that bit-serial PEs perform slowly. This workload tests the parts of Cereals that existing PPAs lack: deep memory per PE, the shared Type-2 MAC lanes, and patch-level broadcasts.

<figure class="ll-fig" markdown>
![fViT panel of the paper's workload figure: input and foveated tokens, an attention map, per-head outputs, the encoder output, mask logits and the segmentation](../assets/workloads/fvit_diagram.png)
<figcaption>fViT in the paper's workload figure (panel b). Left to right: the input with its foveated tokens (L0 red, L1 orange, L2 white); the attention of one central query token in block 5; the outputs of the eight heads in block 5; the encoder output, shown as the first principal components of the 40 tokens; the decoder's mask logits; and the segmentation against the ground truth. The first four panels come from the encoder, the last two from the host decoder.</figcaption>
</figure>

## How it maps onto Cereals

**One token per patch.** Token t sits in patch t, in row-major order, so the 40 tokens fill the first five rows of the 8 × 8 patch grid: 40 × 36 = 1,440 active PEs. The placement does not follow the image layout, because attention connects every token with every other one anyway. Pixels per PE are therefore not a meaningful measure here. Inside a patch a token is stored in two forms:

- **Channels across the PEs.** PE p holds channel p and channel 36 + p, so the 64 channels occupy 36 + 28 PEs and the last eight PEs of the second slot hold zeros. The residual stream lives in this form, 16 planes per PE, and stays in the array for all six blocks.
- **Replicated.** All 36 PEs hold the whole 64-channel vector (512 planes). This copy feeds the Type-2 MAC lanes, which need every input channel in every patch, and serves as the query in attention.

**One transformer block, step by step:**

| Step | Runs on | How |
|---|---|---|
| LayerNorm | Type-1 PEs | Each PE sums its channels; a masked NEWS tree inside the patch and a patch broadcast give all 36 PEs the token's mean and variance. The inverse standard deviation comes from a bit-serial square root and division. Scale and shift use γ and β, which the host sends as per-PE images. |
| Q, K, V projections, 64 → 192 | Type-2 MAC lanes | IMPORT packs the replicated token into int8 words. For each group of four output channels the host streams one 288-byte weight tile, which a single LDG.TILE writes into every patch at once. Then 64 MACs, the bias, SCALE_CLIP and EXPORT back to bit planes. |
| Exchange K and V | host | The host reads the keys and values back, rearranges their bytes into tiles and sends them back, so that every patch holds the keys and values of all 40 tokens. |
| Scores Q·Kᵀ | Type-1 PEs | Patch i holds query i; its PE p holds key p (and key 36 + p for p < 4). Each head's 8-term dot product accumulates in 13 bits. |
| Softmax | Type-1 PEs | The row maximum and the row sum are formed by NEWS windows inside the patch and spread by a patch broadcast. The exponential is a look-up table evaluated with chains of predicate operations; the division is bit-serial. |
| Weighted sum P·V | Type-1 PEs | 9-bit products, summed over the keys by a NEWS reduction inside the patch, then a patch broadcast puts the result in all 36 PEs. |
| Output projection, 64 → 64 | Type-2 MAC lanes | As for Q, K and V. |
| Residual add | Type-1 PEs | Into the resident residual stream. |
| LayerNorm, MLP 64 → 128 → 64 | Type-1, Type-2 | LayerNorm as above. Both MLP layers use the MAC lanes; GELU between them is a quadratic approximation computed bit-serially. |
| Residual add | Type-1 PEs | |

The linear layers use the [Type-2 MAC lanes](../architecture/type2.md), because their weights are shared by all tokens and can be broadcast to every patch. The attention products QKᵀ and P·V differ for every pair of tokens, so they run bit-serially on the PEs, at the narrowest widths that are exact for every input: 13 bits for the scores and 9 bits for P·V.

**Memory map.** All 1,024 planes of every PE are assigned, and several regions are reused by stages that never run at the same time (address map in [`address_map.h`](../../hardware/fpga/sw/encoder_app/src/address_map.h)):

<div class="ll-memmap" data-total="1024"
     data-segments='[["replicated token", 512, "#2266B0"], ["scratch", 188, "#4393C3"], ["scores", 128, "#C8641E"], ["residual", 18, "#14907A"], ["P·V sums", 49, "#E08214"], ["outputs", 48, "#7A4FA0"], ["weights", 65, "#B43C3C"], ["Type-2 misc.", 16, "#8C96A5"]]'></div>

- *Replicated token*, planes 0–511: the 64-channel vector in all 36 PEs. In turn it holds the first LayerNorm's output, the query, the softmax scratch, the attention output, the second LayerNorm's output and the input of the MLP's second layer.
- *Scratch*, 512–699: Type-1 accumulators, products and the LayerNorm statistics. During a linear layer the packed Type-2 activations overlay it.
- *Scores*, 700–827: scores and then probabilities, eight heads × two key slots × 8 bits. During a linear layer the second weight bank and the bias words use it.
- *Residual*, 828–845: the residual stream, the only data that survives from one block to the next, with the mask of the padding PEs and the mask of the active patches.
- *P·V sums*, 846–894: the accumulators of the weighted sum and its int8 result, and planes this program leaves unused.
- *Outputs*, 895–942: the result of a linear layer in up to six passes of 8 planes, with its channels spread across the PEs, back in bit planes after EXPORT.
- *Weights*, 943–1007: the streamed Type-2 weight tiles. The LayerNorm γ and β images and the K and V tiles also pass through it.
- *Type-2 misc.*, 1008–1023: packed results, a constant word for the bias and the six masks of the LayerNorm reduction tree.

At most {{ num("fvit.live_peak") }} planes hold live data at any moment, but the reuse pattern needs fixed addresses, so the whole memory is reserved.

**Mechanisms.** The Type-2 MAC lanes with IMPORT, SCALE_CLIP and EXPORT; NEWS shifts and predication inside the patch; patch broadcasts for the LayerNorm statistics, the softmax maximum and sum, and the attention output. There are no array-wide reductions: everything a token needs from the other tokens arrives through the host.

**What the host does inside the timed interval.** Data movement and kernel launches only; every arithmetic operation of the encoder runs in the array. Per encoder pass the host:

- places the 40 tokens and reads the final latent back;
- streams every weight tile of all six blocks, because the parameters do not fit beside the activations: each patch's memory holds 4,608 bytes, and every active patch needs all {{ num("fvit.params") }} parameters;
- sends the LayerNorm γ and β images;
- reads K and V back after each QKV projection, rearranges them into tiles and sends them back;
- launches {{ num("fvit.launches") }} kernels.

In total it moves {{ num("fvit.bytes_in") }} into the array and {{ num("fvit.bytes_out") }} out of it per pass {{ badge("sim") }}, against {{ num("fvit.sensor_bytes") }} of RGB input and a result of {{ num("fvit.result_bytes") }}. The tokenizer and the decoder run on the host before and after the timed interval. See [Host, I/O and the CPU next door](../architecture/host-io.md).

## Results

Cereals v1 against the A53 baseline, both measured on the same KV260 in the final board session of
25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md))
{{ badge("measured") }}, on the tinySTT v4 model described in the note at the top of this page. One output
is one encoder pass over a crop's 100 tokens, from the tokens in host memory to the 100 × 16 latent in host
memory; **the tokeniser is outside the interval on every platform**, and each platform starts from its own
preferred input layout (a token mosaic on Cereals, padded token rows on the A53). **Median** is the median
time per output in a continuous stream (five windows of 30 s); **sustained** is the window span divided by
the outputs. Cereals runs at {{ num("v1.clock") }} on 60 × 60 PEs and checks every timed latent bit for
bit ({{ num("v1.fvit6.outputs") }} at six passes, {{ num("v1.fvit3.outputs") }} at three). The A53 baseline,
[`fvit-stt`](../../software/fvit/ARM_A53/README.md), computes the same integer encoder with int8 matrix
kernels on NEON, on the Cortex-A53 cores of the same chip at 1.333 GHz, with the programmable logic (PL)
empty; it is verified before timing. The timed interval of each platform is stated side by side in
[`software/fvit/`](../../software/fvit/README.md).

| Platform | 6 passes: median | sustained | 3 passes: median | sustained |
|---|--:|--:|--:|--:|
| Cereals v1, KV260, 60 × 60 PEs | {{ num("v1.fvit6.ll_ms") }} | {{ num("v1.fvit6.ll_sus_ms") }} | {{ num("v1.fvit3.ll_ms") }} | {{ num("v1.fvit3.ll_sus_ms") }} |
| Four Cortex-A53 cores | {{ num("v1.fvit6.a53_4t_ms") }} | {{ num("v1.fvit6.a53_4t_sus_ms") }} | {{ num("v1.fvit3.a53_4t_ms") }} | {{ num("v1.fvit3.a53_4t_sus_ms") }} |
| One Cortex-A53 core | {{ num("v1.fvit6.a53_1t_ms") }} | {{ num("v1.fvit6.a53_1t_sus_ms") }} | {{ num("v1.fvit3.a53_1t_ms") }} | {{ num("v1.fvit3.a53_1t_sus_ms") }} |
| *Cereals speed-up over four cores* | {{ num("v1.fvit6.speedup") }} | {{ num("v1.fvit6.speedup_sus") }} | {{ num("v1.fvit3.speedup") }} | {{ num("v1.fvit3.speedup_sus") }} |
| *Cereals speed-up over one core* | {{ num("v1.fvit6.speedup1") }} | | {{ num("v1.fvit3.speedup1") }} | |

**End to end.** A complete output also needs the tokeniser: {{ num("v1.fvit.tokeniser_ms") }} on one A53
core, about {{ num("v1.fvit.tokeniser_share") }} of Cereals's six-pass encoder time. On the KV260 the host
would run it, serially before the array or overlapped with it on another core (not implemented); neither
was measured. The A53 would add the same work to its own time, so **the encoder-only ratios above overstate
the end-to-end ones for Cereals against the A53**.

**Energy per output**, INA260 on the SOM supply rail (VCC_SOM), median over the five windows
{{ badge("measured") }}. *Total* is all the energy the SOM drew per output. *Above B0* subtracts the idle
power with the PL empty, B0 = {{ num("v1.b0") }}.

| Platform | 6 passes: total | above B0 | 3 passes: total | above B0 |
|---|--:|--:|--:|--:|
| Cereals v1 | {{ num("v1.fvit6.ll_mj") }} | {{ num("v1.fvit6.ll_mj_b0") }} | {{ num("v1.fvit3.ll_mj") }} | {{ num("v1.fvit3.ll_mj_b0") }} |
| Four Cortex-A53 cores | {{ num("v1.fvit6.a53_4t_mj") }} | {{ num("v1.fvit6.a53_4t_mj_b0") }} | {{ num("v1.fvit3.a53_4t_mj") }} | {{ num("v1.fvit3.a53_4t_mj_b0") }} |
| One Cortex-A53 core | {{ num("v1.fvit6.a53_1t_mj") }} | {{ num("v1.fvit6.a53_1t_mj_b0") }} | {{ num("v1.fvit3.a53_1t_mj") }} | {{ num("v1.fvit3.a53_1t_mj_b0") }} |

Above B1, the idle power with the Cereals v1 image loaded (B1 = {{ num("v1.b1") }}), Cereals needs
{{ num("v1.fvit6.ll_mj_b1") }} at six passes and {{ num("v1.fvit3.ll_mj_b1") }} at three; B1 does not apply
to the A53, which ran with the PL empty.

In total energy, Cereals v1 needs {{ num("v1.fvit6.e_ratio") }} (six passes) and
{{ num("v1.fvit3.e_ratio") }} (three passes) less per output than the A53's lowest-total configuration,
four threads {{ badge("derived") }}. **Above B0 the A53 needs less.** Cereals carries the PL's own idle
power ({{ num("v1.pl_idle_w") }}) and the A53 nothing extra, so the A53's lowest configuration above B0,
{{ num("v1.fvit6.e_lowest_b0") }}, needs {{ num("v1.fvit6.e_ratio_b0") }} (six passes) and
{{ num("v1.fvit3.e_ratio_b0") }} (three passes) of Cereals's energy ({{ num("v1.fvit6.e_ratio_b0_4t") }}
and {{ num("v1.fvit3.e_ratio_b0_4t") }} at four threads).

!!! warning "Read the comparison with these caveats"
    - **The tokeniser is excluded** on every platform, and it costs about {{ num("v1.fvit.tokeniser_share") }}
      of Cereals's encoder time (above).
    - **A co-designed model.** The model was designed for this array and three instructions were added
      with it in mind (note at the top). The numbers say how well Cereals runs this model, not an
      arbitrary transformer.
    - **The baseline is the competent one.** The A53 numbers come from int8 matrix kernels with fused
      epilogues ([`software/fvit/ARM_A53/`](../../software/fvit/ARM_A53/README.md)), not from the
      superseded ones: the September encoder's baseline, which earlier versions of this page used (a
      different model), and cereals-benchmarks' weak `cpu_baseline.cpp`. The two sides did not get
      equal effort: the Cereals program went through several optimisation rounds, the A53 code had one
      competent pass ([`software/README.md`](../../software/README.md), "Optimisation effort").
    - **Checking differs.** Cereals checks every timed latent; the A53 is verified before timing.
    - **Energy** is VCC_SOM only, not the whole board; above-idle values carry the uncertainty of the
      idle readings.
    - **Timing margin.** The Cereals v1 image meets timing at 200 / 400 MHz with
      {{ num("v1.setup_slack") }} setup and {{ num("v1.hold_slack") }} hold slack, below the project's
      0.200 ns guard band. It was validated on one KV260 at no more than {{ num("v1.max_temp") }}, not
      characterised across process, voltage, temperature or boards.

**GPUs.** The same model, at the same size and checked against the same test vectors, was measured by
N. Fry on a Jetson Nano and a Jetson AGX Orin ([`software/fvit/Jetson/`](../../software/fvit/Jetson/README.md))
{{ badge("gpu") }}. These numbers were not re-measured here, and the GPUs also exclude the tokeniser.

| Platform (MAXN) | 6 passes: median | total energy | above idle | 3 passes: median | total energy | above idle |
|---|--:|--:|--:|--:|--:|--:|
| Jetson Nano | {{ num("v1.fvit6.nano_ms") }} | {{ num("v1.fvit6.nano_mj") }} | {{ num("v1.fvit6.nano_mj_idle") }} | {{ num("v1.fvit3.nano_ms") }} | {{ num("v1.fvit3.nano_mj") }} | {{ num("v1.fvit3.nano_mj_idle") }} |
| Jetson AGX Orin | {{ num("v1.fvit6.orin_ms") }} | {{ num("v1.fvit6.orin_mj") }} | {{ num("v1.fvit6.orin_mj_idle") }} | {{ num("v1.fvit3.orin_ms") }} | {{ num("v1.fvit3.orin_mj") }} | {{ num("v1.fvit3.orin_mj_idle") }} |

Cereals v1 and the Nano are on par in time (the Nano's time is {{ num("v1.fvit6.vs_nano") }} and
{{ num("v1.fvit3.vs_nano") }} of Cereals's). The AGX Orin is {{ num("v1.fvit6.orin_faster") }} (six passes)
and {{ num("v1.fvit3.orin_faster") }} (three passes) faster than Cereals v1. Each GPU time comes from a run
at fixed clocks and each energy from a separate run at the default clock scaling, on the module's input
power: another rail than the KV260's VCC_SOM, so the energies are indicative, not a like-for-like ratio.

!!! success "What we found"
    A transformer encoder co-designed with the array runs one token per patch, with its linear layers on
    the MAC lanes and its weights, keys and values kept on chip, {{ num("v1.fvit6.speedup") }} faster than a
    competent four-core A53 baseline (encoder only). Keeping the data on chip is what changed from the
    earlier encoder, whose host took part in every block (note under Limits). Two qualifications: the
    tokeniser, outside the interval, would add a large share to a complete output, and above B0 the A53
    needs less energy.

## Limits

- **The tokeniser and the decoder stay on the host.** They are outside the timed interval on every
  platform; the tokeniser alone would add a large share to Cereals's time per output (above).
- **Idle power.** Above B0 the A53 needs less energy than Cereals, which carries the PL's idle power.
- **A co-designed model.** The model, its sizes and three instructions were shaped for this array.
- **Model against board.** The board's times are further above the program's list-timing model than for
  the other workloads, and the difference is not explained yet
  ([`software/fvit/`](../../software/fvit/README.md), "Model against board"). The board number is the
  one reported.

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    These observations concern the earlier encoder described above, on the 48 × 48 image; its profile
    figures come from the cycle-level model {{ badge("model") }} and were not repeated for Cereals v1.

    - **Slower than four CPU cores.** On that image the encoder was slower than four A53 cores running the
      September encoder's CPU baseline, a different model and a baseline now superseded
      ([`software/README.md`](../../software/README.md), "Superseded baselines"); that is not the
      comparison. The host took part in every transformer block: it streamed the weights, which did not fit
      beside the activations, and exchanged the keys and values between patches. Together this was
      {{ num("fvit.bytes_in") }} in and {{ num("fvit.bytes_out") }} out per pass {{ badge("sim") }}.
    - **The host boundary.** The array was active for {{ num("fvit.active") }} of the pass. While it
      waited, the host was mostly transferring data, then doing its own bookkeeping for the weight stream
      and the K/V tiles, and launching kernels ([Where the time goes](../results/profile.md)).
    - **Inside the array the gains were small.** Arithmetic took {{ num("fvit.arith_total") }} of the
      active time, including {{ num("fvit.type2") }} on the MAC lanes, and predication left only
      {{ num("fvit.coverage") }} of the possible Type-1 writes enabled. Even infinitely fast MAC lanes
      would have shortened the pass by only {{ num("fvit.mac_saving_pct") }}.
    - **What helped.** Moving the softmax from the host into the array, with patch broadcasts, cut the
      pass by {{ num("fvit.softmax_saving_pct") }}. Removing the remaining host time needed the weights
      to stay resident and a better way to exchange keys and values, which is what Cereals v1 and its
      co-designed model provide.
    - **Idle patches.** 24 of the 64 patches held no token, so three eighths of the PEs did nothing for the
      whole pass. The [Systolic mode](../architecture/systolic.md) of the Type-2 lanes is implemented in
      RTL but not used.

## Run it yourself

!!! example "Cereals v1"
    The measured program, the A53 baseline and their checks are in
    [`software/fvit/`](../../software/fvit/README.md#reproduce). The model archive comes from
    cereals-benchmarks and is fetched by the first command:

    ```bash
    make -C software/fvit/reference check     # fetch the archive, reference against every test vector
    make -C software/fvit/cereals           # host simulator and the KV260 binary
    make -C software/fvit/cereals check     # 1, 3 and 6 passes: every stage of crop 0, 16 latents
    make -C software/fvit/ARM_A53 check       # the A53 baseline at 6 and 3 passes
    ```

    Board runs need the Cereals v1 image: see [`software/fvit/cereals/`](../../software/fvit/cereals/README.md)
    and read [Looking after a KV260](../board_care.md) first.

!!! example "Earlier image: 30 September 2026 (48 × 48)"
    These commands reproduce the earlier encoder described above; they are not the Cereals v1
    measurement.

    **Inputs.** The reference model, input image and golden outputs are in the release's input archive. Unpack it at the repository root; it extracts to `build/baselines/fvit-model/`:

    ```bash
    tar -xzf hardware/fpga/release_200mhz_2026_09_30/workload-inputs.tar.gz
    ```

    **C++ host simulator.** This builds the evaluated encoder program (`fvit-fabric`) against the simulator backend and runs one pass, comparing every block with the reference:

    ```bash
    bash examples/utilization/hardware/build.sh build/fvit-sim sim fvit optimized
    CEREALS_SIM_STRICT=1 build/fvit-sim/fvit-fabric build/baselines/fvit-model build/fvit-sim-run 0.000000001 1
    ```

    Expect `0/2560 mismatches` for each of the six blocks, `ENCODER E2E PASS` and `FVIT WINDOWS PASS`. The simulator's wall time is not device time.

    **The softmax kernel on its own**, in the Python functional simulator, against the host softmax it replaced:

    ```bash
    PYTHONPATH=simulation .venv/bin/python simulation/examples/fvit_softmax_cf7.py
    ```

    **KV260.** Load the 30 September 2026 image at 200 MHz ([Run on a KV260](../fpga_deployment.md)) and read [Looking after a KV260](../board_care.md) first. The one-command reproduction builds every variant of that encoder and its (superseded) CPU baseline on the board, checks 101 inputs against the CPU implementation of the same integer encoder, and measures latency and energy in five 10-second windows. It takes about 30 minutes; start it and leave the board alone until it prints `REPRODUCTION_DONE`:

    ```bash
    sudo nohup bash tools/fvit_fabric/reproduce_on_board.sh /tmp/fvit-repro > /tmp/fvit-repro.log 2>&1 &
    ```

    Copy the output directory to a workstation and summarise it with `tools/fvit_fabric/reproduce_report.py`.

## Source

Cereals v1 (measured): the program and its ablations in [`software/fvit/cereals/`](../../software/fvit/cereals/README.md),
the reference arithmetic in [`software/fvit/reference/`](../../software/fvit/reference/README.md), the A53 baseline in
[`software/fvit/ARM_A53/`](../../software/fvit/ARM_A53/README.md) and the GPU port in [`software/fvit/Jetson/`](../../software/fvit/Jetson/README.md).

The earlier encoder described above:

- [`main.cpp`](../../hardware/fpga/sw/encoder_app/src/main.cpp): the encoder program and its host orchestration; the compile-time flags in [`build.sh`](../../examples/utilization/hardware/build.sh) select the evaluated `fabric` variant.
- [`kernels.h`](../../hardware/fpga/sw/encoder_app/src/kernels.h) and [`fvit_softmax_cf7.h`](../../hardware/fpga/sw/encoder_app/src/fvit_softmax_cf7.h): the array kernels; the softmax is generated from [`fvit_softmax_cf7.py`](../../simulation/examples/fvit_softmax_cf7.py).
- [`address_map.h`](../../hardware/fpga/sw/encoder_app/src/address_map.h): the memory map.
- [`foveated_host.cpp`](../../hardware/fpga/linux/foveated_host.cpp): the tokenizer and the decoder on the host.
- [`fvit.cpp`](../../examples/utilization/hardware/fvit.cpp): the timed harness; its superseded CPU baseline is in [`examples/baselines/`](../../examples/baselines/).
- [`simulation/models/foveated_transformer/`](../../simulation/models/foveated_transformer/): the model, its int8 quantisation and the reference outputs.

The numbers on this page come from `docs/data/numbers.json`. The measured ones are Cereals v1's (final board session of 25 October 2026); the figures in the note labelled "Earlier image" describe the 30 September 2026 release (bitstream `09055c58`). Hover over a number for its boundary and source.

Next: [Depth from focus with GBP](gbp-dff.md) · [All workloads](index.md)
