# PixelRNN

<p class="ll-meta">Origin: So, Bose, Dudek and Wetzstein, CVPR 2024, on SCAMP-5, ported from the authors' implementation · 16 frames of 64 × 64 pixels per output · Cereals v1: the frame-parallel M1 mapping on 60 × 60 PEs</p>

PixelRNN is a small binary convolutional recurrent network that condenses 16 frames into one feature map, keeping its recurrent state in the pixels between frames. On the KV260, Cereals v1 processes a 16-frame sequence of 64 × 64 pixels in {{ num("v1.pixelrnn.ll_ms") }} (median), {{ num("v1.pixelrnn.speedup") }} faster than a competent bit-sliced baseline on the four Cortex-A53 cores of the same chip.
{: .lead }

!!! note "Two versions on this page"
    **The measured numbers on this page are Cereals v1's**: the 60 × 60-PE image, final board
    session of 25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
    Cereals v1 runs the same task, 16 frames of 64 × 64 pixels with the published weights, with the
    frame-parallel "M1" mapping: nine 16 × 16-PE tiles hold nine different frames for the convolutions,
    in two rounds of seven and nine frames. Its program, contract and full results are in
    [`software/pixelrnn/`](../../software/pixelrnn/README.md).

    **The mapping described below is the earlier one**: the 48 × 48 array of the 30 September 2026 image,
    where the nine tiles hold nine channels of one frame. It is kept because it shows how each layer
    of a SCAMP network is laid out at the number of pixels per PE that suits it.

## Watch it run

{{ video("pixelrnn_latent") }}

## What it computes

PixelRNN [@So_2024_CVPR] is a neural network designed to run inside a pixel-processor array, so that a
camera sends out a compact feature map instead of frames. We run the authors' lip-reading model: it watches
16 frames of a speaker's mouth, 64 × 64 pixels each, and a small classifier decides which of the digits one
to four was spoken (the TULIPS1 dataset).

Each frame is first reduced to signs (+1, −1, or 0 where the normalised pixel is exactly zero). Sixteen
5 × 5 convolutions with binary weights (±1) then produce sixteen feature channels. Each channel is
max-pooled over 4 × 4 pixels and thresholded to ±1, and the sixteen 16 × 16 results are rearranged into one
64 × 64 *mosaic*. The recurrent layer keeps a hidden state *h* of ±1 per mosaic pixel. Every frame, two
more binary 5 × 5 convolutions, one of the mosaic and one of *h*, form a *forget gate*; wherever the gate is
negative, *h* flips its sign. After the 16th frame, a last pair of convolutions produces the output: one
64 × 64 map of small signed integers. Only this map leaves the array; the classifier on the host turns it
into the decision. The whole network in the array has 500 binary weights: twenty 5 × 5 kernels.

<figure class="ll-fig" markdown>
![PixelRNN stages: input sequence, binarised input, CNN features, forget gate, hidden state, readout and decision](../assets/workloads/pixelrnn_diagram.png)
<figcaption>Panel d of the paper's workload figure, at frame 16 of a sequence. From left: the 16 input
frames; the binarised input; the sixteen convolution channels, arranged as the mosaic; the forget gate
(red where it flips the hidden state); the hidden state; and the output map with the classifier's
decision.</figcaption>
</figure>

## How it maps onto Cereals

The network changes shape from layer to layer, so the mapping changes with it. Each stage puts a different
number of pixels on each processing element (PE):

- **Convolutions: 16 pixels per PE.** The 64 × 64 frame fits on a tile of 16 × 16 PEs, with a 4 × 4 block
  of pixels in each PE. The 48 × 48 array holds nine such tiles, each with its own copy of the frame and the
  weights of one channel, so nine channels are computed at once; a second pass computes the other seven.
  A convolution is computed as the sum of the 25 inputs minus twice the inputs under negative weights,
  so every tap is one predicated subtraction.
- **Pooling: one value per PE.** A 4 × 4 max-pool of a PE's own 16 pixels needs no communication. The
  threshold lies between 0 and 1, so the pooled sign is simply "is any of the 16 sums positive".
- **Mosaic: data moves between tiles.** NEWS shifts of 1, 2 and 4 PEs under masks compact each channel's
  16 × 16 result, and further NEWS moves carry it to its place in the mosaic, across patch borders and
  without help from the host.
- **Recurrent layer: 4 pixels per PE.** The 64 × 64 mosaic lives on a 32 × 32-PE region, a 2 × 2 block of
  pixels per PE. The block is interleaved (pixel (2*y* + *a*, 2*x* + *b*) sits in PE (*y*, *x*) as
  phase *a* + 2*b*), so moving the mosaic by one pixel is a change of phase plus at most one PE hop, and no
  seams need repair. The recurrent weights are compiled into the kernels as add or subtract instructions
  when the program starts.

The memory of one PE holds everything at once: the input, the state, the weights and the working values,
{{ num("pixelrnn.planes") }} of 1,024 bit planes.

<div class="ll-memmap" data-total="1024"
     data-segments='[["input (16 px × 2 bits)", 32, "#2266B0"], ["spare", 8, "#CBD2DC"], ["mosaic, state, gate, output (4 phases)", 48, "#C8641E"], ["constants and block masks", 16, "#4393C3"], ["convolution sums", 112, "#14907A"], ["scratch", 24, "#B43C3C"], ["tile masks, pooling", 23, "#4393C3"], ["CNN weight signs", 50, "#7A4FA0"], ["recurrent constants", 84, "#9970AB"], ["compaction masks, zero", 21, "#4393C3"], ["recurrent constants", 28, "#9970AB"], ["spare", 4, "#CBD2DC"], ["shifted input copies", 384, "#D6604D"], ["box sums", 112, "#1A9850"]]'></div>

| Planes | Holds | Kept across frames |
|---|---|---|
| 0–31 | the frame's 16 pixels, 2 bits each (−1, 0, +1) | no |
| 40–87 | the recurrent layer, 4 phases each: mosaic input, hidden state *h*, gate, 7-bit output | **the sign of *h*** |
| 104–215 | 16 convolution sums, 7 bits each; the recurrent sums reuse them | no |
| 263–312 | the CNN weight signs, 2 × 25 taps; each tile holds its own channel's | weights |
| 313–445 | edge constants of the four recurrent convolutions (the sum of the weights that fall inside the image), 7 bits × 4 phases each, and the compaction masks | constants |
| 450–833 | 64 sign-extended copies of the input at the neighbouring offsets, 6 bits each | no |
| 834–945 | the 5 × 5 box sums of the input, 16 × 7 bits | no |

Within a sequence, the only state carried from frame to frame is the sign of *h*: 4 planes, one bit per
mosaic pixel. The weights and constants stay resident for every sequence. Most of the memory holds
shifted copies of the input, which let each convolution tap be a single predicated subtraction instead of
a shift, a copy and a sign test.

**Mechanisms.** NEWS shifts and predication only, as on SCAMP-5: no reductions, broadcasts or MAC lanes.
See [neighbours](../architecture/communication.md), [predication](../architecture/predication.md) and
[virtual patching](../architecture/virtual-patching.md).

**On the host.** The ARM host converts each normalised frame to 2-bit sign codes, copies them into each of
the nine tiles, and uploads them in four 2,304-byte transfers per frame. After frame 16 it reads the output
map back (four transfers, one per phase) and runs the classifier (a 1 × 1 convolution, batch
normalisation, tanh and a linear layer from 4,096 values to four classes). The classifier is outside the
timed interval.

## Results

Cereals v1 against the A53 baseline, both measured on the same KV260 in the final board session of
25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md))
{{ badge("measured") }}. One output is the 64 × 64 output map of one 16-frame sequence, from the float
frames in host memory to the map in host memory; the classifier is outside every interval. **Median** is
the median time per sequence in a continuous stream (five windows of 30 s); **sustained** is the window
span divided by the sequences. Cereals runs at {{ num("v1.clock") }} on 60 × 60 PEs and checks every
timed output bit for bit ({{ num("v1.pixelrnn.outputs") }} outputs). The A53 baseline,
[`pixelrnn-opt-q-encoder`](../../software/pixelrnn/ARM_A53/README.md), computes the same network with
bit-sliced NEON code on the Cortex-A53 cores of the same chip at 1.333 GHz, with the programmable logic
(PL) empty; it is verified before timing. The timed interval of each platform is stated side by side in
[`software/pixelrnn/`](../../software/pixelrnn/README.md).

| Platform | Median time per sequence | Sustained | Speed-up, median | Speed-up, sustained |
|---|--:|--:|--:|--:|
| Cereals v1, KV260, 60 × 60 PEs | {{ num("v1.pixelrnn.ll_ms") }} | {{ num("v1.pixelrnn.ll_sus_ms") }} | | |
| Four Cortex-A53 cores | {{ num("v1.pixelrnn.a53_4t_ms") }} | {{ num("v1.pixelrnn.a53_4t_sus_ms") }} | {{ num("v1.pixelrnn.speedup") }} | {{ num("v1.pixelrnn.speedup_sus") }} |
| One Cortex-A53 core | {{ num("v1.pixelrnn.a53_1t_ms") }} | {{ num("v1.pixelrnn.a53_1t_sus_ms") }} | {{ num("v1.pixelrnn.speedup1") }} | |

That is {{ num("v1.pixelrnn.frame_us") }} per frame. So et al. report 3.5 ms per frame on SCAMP-5, or
56 ms for a 16-frame sequence [@So_2024_CVPR] {{ badge("cited") }}. Their paper does not say whether this
includes transferring the images, so the comparison is only indicative.

**Energy per sequence**, INA260 on the SOM supply rail (VCC_SOM), median over the five windows
{{ badge("measured") }}. *Total* is all the energy the SOM drew per sequence. *Above B0* subtracts the
idle power with the PL empty, B0 = {{ num("v1.b0") }}; *above B1* subtracts the idle power with the
Cereals v1 image loaded, B1 = {{ num("v1.b1") }}.

| Platform | Total | Above B0 | Above B1 |
|---|--:|--:|--:|
| Cereals v1 | {{ num("v1.pixelrnn.ll_mj") }} | {{ num("v1.pixelrnn.ll_mj_b0") }} | {{ num("v1.pixelrnn.ll_mj_b1") }} |
| Four Cortex-A53 cores | {{ num("v1.pixelrnn.a53_4t_mj") }} | {{ num("v1.pixelrnn.a53_4t_mj_b0") }} | does not apply¹ |
| One Cortex-A53 core | {{ num("v1.pixelrnn.a53_1t_mj") }} | {{ num("v1.pixelrnn.a53_1t_mj_b0") }} | does not apply¹ |

¹ The A53 ran with the PL empty, so B1, idle with the image loaded, is not its idle.

In total energy, Cereals v1 needs {{ num("v1.pixelrnn.e_ratio") }} less per sequence than the A53's
lowest-total configuration, four threads {{ badge("derived") }}. **Above B0 the A53 needs less.**
Cereals carries the PL's own idle power ({{ num("v1.pl_idle_w") }}) and the A53 nothing extra, so the
A53's lowest configuration above B0, {{ num("v1.pixelrnn.e_lowest_b0") }}, needs
{{ num("v1.pixelrnn.e_ratio_b0") }} of Cereals's energy ({{ num("v1.pixelrnn.e_ratio_b0_4t") }} at four
threads).

!!! warning "Read the comparison with these caveats"
    - **The baseline is the competent one.** The A53 numbers come from a bit-sliced port
      ([`software/pixelrnn/ARM_A53/`](../../software/pixelrnn/ARM_A53/README.md)), not from the superseded
      int16 baseline that earlier versions of this page used, which was far slower and inflated the
      speed-up. The two sides did not get equal effort: the Cereals program went through several
      optimisation rounds, the A53 code had one competent pass
      ([`software/README.md`](../../software/README.md), "Optimisation effort").
    - **A small, partly co-designed workload.** 64 × 64 frames fit the 60 × 60 array as tiles of
      16 × 16 PEs.
    - **Checking differs.** Cereals checks every timed output; the A53 is verified before timing.
    - **Energy** is VCC_SOM only, not the whole board; above-idle values carry the uncertainty of the
      idle readings.
    - **Timing margin.** The Cereals v1 image meets timing at 200 / 400 MHz with
      {{ num("v1.setup_slack") }} setup and {{ num("v1.hold_slack") }} hold slack, below the project's
      0.200 ns guard band. It was validated on one KV260 at no more than {{ num("v1.max_temp") }}, not
      characterised across process, voltage, temperature or boards.

**GPUs.** The same task, at the same size and checked against the same reference, was measured by
N. Fry on a Jetson Nano and a Jetson AGX Orin ([`software/pixelrnn/Jetson/`](../../software/pixelrnn/Jetson/README.md))
{{ badge("gpu") }}. These numbers were not re-measured here.

| Platform (MAXN) | Median time per sequence | Total energy | Above the board's idle |
|---|--:|--:|--:|
| Jetson Nano | {{ num("v1.pixelrnn.nano_ms") }} | {{ num("v1.pixelrnn.nano_mj") }} | {{ num("v1.pixelrnn.nano_mj_idle") }} |
| Jetson AGX Orin | {{ num("v1.pixelrnn.orin_ms") }} | {{ num("v1.pixelrnn.orin_mj") }} | {{ num("v1.pixelrnn.orin_mj_idle") }} |

Cereals v1 is {{ num("v1.pixelrnn.vs_nano") }} faster than the Nano; the AGX Orin is
{{ num("v1.pixelrnn.orin_faster") }} faster than Cereals v1. The GPU port computes the correlations with
FP32 multiply-adds (exact, because every operand is −1, 0 or +1), not with the bit-level operations of
Cereals and the A53. Each GPU time comes from a run at fixed clocks and each energy from a separate run
at the default clock scaling, on the module's input power: another rail than the KV260's VCC_SOM, so the
energies are indicative, not a like-for-like ratio.

!!! success "What we found"
    The recurrent state and the weights stay in the array for the whole sequence, and only one feature map
    per sequence leaves it. A network written for SCAMP-5 runs without changes to its structure, and
    Cereals v1 runs it {{ num("v1.pixelrnn.speedup") }} faster than a competent four-core A53 baseline.
    This is the smallest margin of the five workloads, and above B0 the A53 needs less energy.

## Limits

- **The host prepares every frame.** Inside the interval the host packs each float frame into sign codes
  before it is transferred; on Cereals v1 that packing is a large part of the time per sequence
  ([`software/pixelrnn/cereals/`](../../software/pixelrnn/cereals/README.md), section 5).
- **Idle power.** The array's idle power outweighs the A53's dynamic energy for this small workload:
  above B0 the A53 needs less energy than Cereals.
- **The classifier runs on the host**, outside the timed interval, on every platform.

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    These figures come from the cycle-level model of the earlier mapping described above, on the 48 × 48
    image {{ badge("model") }}; they were not re-profiled for Cereals v1.

    - **Arithmetic dominated the array's time.** The array was active for {{ num("pixelrnn.active") }} of
      the time per sequence, and {{ num("pixelrnn.arith") }} of that was bit-serial arithmetic, mostly the
      convolution taps.
    - **Predication idled half of the PEs.** Only {{ num("pixelrnn.coverage") }} of the possible Type-1
      writes were enabled: each tap's subtraction runs only in the tiles whose weight is negative, the
      second convolution pass used seven of the nine tiles, and the recurrent layer used a 32 × 32-PE
      region of the 48 × 48 array.
    - **Control overhead.** Instruction-fetch stalls, loop headers and launches took
      {{ num("pixelrnn.control") }} of the active time, the largest share of the five workloads.
    - **The host prepared every frame.** While the array waited, the host spent most of its time on the
      transfers and on packing the frames (see [Where the time goes](../results/profile.md)).

## Run it yourself

!!! example "Cereals v1"
    The measured program, the A53 baseline and their checks are in
    [`software/pixelrnn/`](../../software/pixelrnn/README.md#reproduce):

    ```bash
    make -C software/pixelrnn/reference check       # bundles = reference.py, byte for byte
    make -C software/pixelrnn/cereals check       # Cereals host simulator: PIXELRNN M1 PASS (about 80 s)
    make -C software/pixelrnn/ARM_A53 check         # A53 baseline, x86 and qemu-aarch64
    ```

    Board runs need the Cereals v1 image: see the README's "Reproduce" and read
    [Looking after a KV260](../board_care.md) first.

!!! example "Earlier image: 30 September 2026 (48 × 48)"
    These commands reproduce the earlier mapping described above; they are not the Cereals v1
    measurement. First export the model and test sequences from the authors' code at a pinned revision (needs PyTorch):

    ```bash
    git clone https://github.com/computational-imaging/PixelRNN.git /tmp/PixelRNN-upstream
    git -C /tmp/PixelRNN-upstream checkout de43ac024fd55f4d443c9635bb37efca60a3a120
    bash examples/pixelrnn/run.sh reference build/pixelrnn /tmp/PixelRNN-upstream
    ```

    The evaluated program is [`examples/pixelrnn`](../../examples/pixelrnn/README.md) built with the
    optimisation flags below; `run.sh sim` and `run.sh board` build an earlier, slower mapping of the same
    network. In the host simulator, `verify` checks every intermediate result of every frame against the
    reference and ends with `PIXELRNN PASS`:

    ```bash
    PIXELRNN_FLAGS="-O3 -std=c++17 -Wall -Wextra -Wno-comment -DCEREALS_IMEM_WORDS=8192 -DCEREALS_KC_BASE=512 \
      -DCEREALS_NO_MOV_GAPS -DPIXELRNN_REUSE_ROWS -DPIXELRNN_FUSE_KERNELS -DPIXELRNN_STATIC_PROLOGUES \
      -DPIXELRNN_CNN_FAST_TAPS -DPIXELRNN_POLYPHASE_RECURRENT -DPIXELRNN_NO_FRAME_SYNC -DPIXELRNN_FAST_INPUT_PACK"
    make -C examples/pixelrnn simulator BUILD=../../build/pixelrnn-fabric FLAGS="$PIXELRNN_FLAGS"
    CEREALS_SIM_STRICT=1 build/pixelrnn-fabric/pixelrnn_sim build/pixelrnn build/pixelrnn/sim-verify verify
    ```

    On a KV260 running the 30 September 2026 release image (see [Run on a KV260](../fpga_deployment.md)), with the bundle
    copied to the board:

    ```bash
    make -C examples/pixelrnn native BUILD=../../build/pixelrnn-fabric FLAGS="$PIXELRNN_FLAGS"
    sudo build/pixelrnn-fabric/pixelrnn build/pixelrnn build/pixelrnn/board-verify verify
    sudo build/pixelrnn-fabric/pixelrnn build/pixelrnn build/pixelrnn/board-normal benchmark
    ```

    Its CPU baseline, now superseded: `make -C examples/baselines`, then
    `build/baselines/cpu pixelrnn build/pixelrnn build/baselines/check-pixelrnn 4 verify`.

## Source

Cereals v1 (measured): the M1 program [`software/pixelrnn/cereals/`](../../software/pixelrnn/cereals/README.md),
the reference [`software/pixelrnn/reference/`](../../software/pixelrnn/reference/README.md) and the A53 baseline
[`software/pixelrnn/ARM_A53/`](../../software/pixelrnn/ARM_A53/README.md).

The earlier 48 × 48 mapping described above:

- Kernels and plane map: [`kernels.hpp`](../../examples/pixelrnn/kernels.hpp)
- Host program (packing, schedule, readback, classifier): [`main.cpp`](../../examples/pixelrnn/main.cpp)
- Independent NumPy reference: [`reference.py`](../../software/pixelrnn/reference/reference.py) (moved from `examples/pixelrnn/`)
- Model export from the authors' code: [`export.py`](../../software/pixelrnn/reference/export.py)
- Its superseded CPU baseline (still used as an independent check): [`cpu.hpp`](../../examples/baselines/cpu.hpp)

Next: [Depth from focus with GBP](gbp-dff.md), a new workload that needs more state per pixel than SCAMP has.
