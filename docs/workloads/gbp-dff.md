# Depth from focus with GBP

<p class="ll-meta">New workload, introduced with Cereals · Cereals v1: a 32-frame focal sweep at 120 × 120 in, a dense 120 × 120 depth map out, four pixels per PE (program stage S11)</p>

GBP-DFF turns a sweep of 32 differently focused frames into a dense depth map without any frame leaving the array: every PE measures focus at its own pixels and remembers the sharpest plane, and Gaussian belief propagation then fills in the three quarters of the image where focus cannot be measured. On the KV260, Cereals v1 produces one 120 × 120 depth map in {{ num("v1.gbp.ll_ms") }} (median), {{ num("v1.gbp.speedup") }} faster than a competent NEON baseline on the four Cortex-A53 cores of the same chip.
{: .lead }

!!! note "Two versions on this page"
    **The measured numbers on this page are Cereals v1's**: the 60 × 60-PE image, final board
    session of 25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
    Cereals v1 runs program stage S11 on a 120 × 120 focal stack, four pixels per PE, solved on a
    10 × 10 → 60 × 60 → 120 × 120 pyramid with 20, 40 and 5 iterations. It keeps the 1,024-plane map of
    the earlier program and uses two instructions added in the io-boost work that profiled this workload,
    XOP (a narrow source operand with a three-address write) and DIVSTEP (one division step). Its program,
    contract and full results are in [`software/gbp_dff/`](../../software/gbp_dff/README.md).

    **The algorithm sizes and mapping described below are the earlier ones**: 96 × 96 on the 48 × 48
    array of the 30 September 2026 image, with an 8 × 8 → 48 × 48 → 96 × 96 pyramid (stage S8). The
    structure, three mapping regimes in one resident program, is the same in v1.

## Watch it run

{{ video("gbp_dff") }}

## What it computes

Depth from focus reads depth from a focus sweep [@martel_DFF]. A tunable lens steps its focus from near to far, and a surface looks sharpest in the frame focused at its own distance. Measuring sharpness at every pixel of every frame and taking the frame where it peaks gives a depth label from 0 (near) to 31 (far). This only works where the surface has texture. On a blank wall every frame looks the same and the peak is noise, so the algorithm keeps only the pixels with the strongest peaks and must reconstruct depth everywhere else.

Martel et al. measured focus on a SCAMP pixel processor array and reconstructed the full map on the host [@martel_DFF]. Lewandowski and Dudek proposed doing the reconstruction in the array with discrete belief propagation, but could only simulate it, because a SCAMP pixel has too little memory [@lewandowski_inpainting_2026]. GBP-DFF keeps both stages in the array:

- **Focus stage.** Every pixel computes a Laplacian focus measure in each of the 32 frames and keeps the frame where it peaks. A confidence threshold, computed in the array, keeps the strongest quarter of these peaks as sparse depth measurements.
- **Gaussian belief propagation (GBP).** Each pixel's depth is treated as a Gaussian, described by a precision (inverse variance) and a mean, and neighbouring pixels exchange messages that are also just a precision and a mean. Discrete belief propagation instead sends one value per depth label, so GBP needs far less memory per pixel. Smoothing between neighbours is robust: its weight halves each time two neighbours' depths differ by more than 1, 2, 4, 8 and 16 labels, so depth edges are not smoothed away.
- **Coarse to fine.** GBP runs first on an 8 × 8 grid, then at 48 × 48, then at 96 × 96. Each level starts from the previous one's result, which saves iterations: the program runs 20, 40 and 5 of them respectively.

The focal sweeps are simulated with the released code of Lewandowski and Dudek [@lewandowski_inpainting_2026]: 32 focus planes are rendered from an RGB image and its depth map from the NYU Depth v2 dataset, and reduced to 96 × 96 grey frames, which is what the array receives.

<figure class="ll-fig" markdown>
![GBP-DFF on one NYU Depth v2 scene: five planes of the focus sweep with the pixels assigned to each, then the kept measurements, the depth after each pyramid level, the true depth and the error](../assets/workloads/gbp-dff_diagram.png)
<figcaption>GBP-DFF on one NYU Depth v2 scene (panel e of the paper's workload figure). Top: five of the 32 focus planes, with the pixels assigned to each plane in blue and their count. Bottom, left to right: all kept measurements; the mean depth after 20 iterations on the 8 × 8 grid, 40 at 48 × 48 and 5 at 96 × 96, each with its mean absolute error in depth labels; the true depth; and the error of the output. Look at how little of the image is measured, and at how the coarse grid already places the large surfaces before the finer levels recover their edges.</figcaption>
</figure>

## How it maps onto Cereals

Cereals's 48 × 48 array holds the 96 × 96 image as four pixels per PE: each PE owns a 2 × 2 block of pixels, stored as four *lanes* in its memory (lane 2a + b holds pixel (2y + a, 2x + b)). This is [virtual patching](../architecture/virtual-patching.md) with V = 4 pixels per PE. The GBP pyramid then changes V from stage to stage within one resident program, and it is the one workload that uses all three mapping regimes of the paper: V < 1, V = 1 and V > 1.

| Stage | Grid | Pixels per PE (V) | How a neighbour's value is reached | Repeats |
|---|---|---|---|---|
| Focus measure and running maximum | 96 × 96 | 4 | read in place inside the PE; one NEWS shift across PEs | 32 frames |
| Confidence threshold | 96 × 96 | 4 | ten array-wide sum reductions, each broadcast back to every PE | once |
| Measurements to the coarse grids | 96 → 48 → 8 | 4 → 1 → 1/36 | sums in the PE; masked NEWS shift-and-add into one PE per patch, then a patch broadcast | once |
| GBP on the patch grid | 8 × 8 | 1/36 | one NEWS hop across the patch border, then a patch broadcast | 20 iterations |
| GBP on the full array | 48 × 48 | 1 | NEWS | 40 iterations |
| GBP at full resolution | 96 × 96 | 4 | read in place inside the PE; NEWS across PEs | 5 iterations |

**Focus stage.** Each focus plane arrives as four 48 × 48 frames, one per lane, and LDG instructions write them into PE memory. Each PE computes the focus measure |2I − W − E| + |2I − N − S| for its four pixels, where I is the pixel and W, E, N, S are its neighbours. A neighbour inside the PE's 2 × 2 block is another lane read in place, and one outside it arrives by a single [NEWS](../architecture/communication.md) shift. The 10-bit result is compared with the running maximum, and [predicated](../architecture/predication.md) moves update the maximum and the plane index where it occurred. The frame itself is then overwritten by the next one, so only the running maximum and its 5-bit depth label stay in memory.

**Threshold in the array.** The kept set is the strongest quarter of the peaks: the largest threshold t for which at least a quarter of the 9,216 pixels have a peak of at least t (ties are kept). The array builds t one bit at a time, from the most significant of its ten bits. For each bit it tries setting the bit, every PE counts its pixels below that candidate, a [sum reduction](../architecture/communication.md) adds the counts over the whole array, a global broadcast returns the total to every PE, and every PE makes the same decision on whether the bit stays. Nothing is read back to the host. Each PE then marks its pixels as observed when their peak is at least t and above zero.

**Coarse grids.** On the 8 × 8 grid there is one node per patch, that is, per 6 × 6 PEs or 12 × 12 pixels, and all 36 PEs of the patch hold a copy of its state. This is the replicated V < 1 regime. The measurements are first summed over each PE's four pixels, which gives the 48 × 48 level. Masked NEWS shift-and-add steps then accumulate each patch's sum in one corner PE, and a patch broadcast copies it to the other 35. During the iterations, a neighbouring node's values cross the patch border with one NEWS hop and are spread over the receiving patch by a patch broadcast. The measured program lets the four corner PEs of each patch compute the four incoming messages at once, one direction each, and returns them to the whole patch with patch broadcasts. At 48 × 48 every PE is one node, and messages travel by NEWS.

**Precision.** All quantities are unsigned fixed-point integers sized to their range, because a bit-serial operation costs one cycle per bit ([Type-1 arithmetic](../architecture/type1.md)):

- Messages are 9-bit numbers in Q5.4, that is, depth labels with four fractional bits.
- The precision and information sums of the unary (measurement) terms are 15 and 24 bits at 96 × 96, 17 and 26 bits at 48 × 48, and 22 and 31 bits on the 8 × 8 grid, where each node sums more pixels.
- Every message update needs two bit-serial restoring divisions, one quotient bit per step, and every belief needs a third.
- At 96 × 96 the unary terms are not stored: every iteration rebuilds them from the 5-bit label and the observed flag.

**Memory map.** The program has a fixed map for the state that must survive between stages, and each stage carves its scratch space from regions that are dead while it runs. The 96 × 96 level needs the most memory. It reuses the planes of the finished 8 × 8 and 48 × 48 levels for the beliefs of its four pixels and its message buffers. The focus stage, which runs before any GBP state exists, carves its scratch from the same regions.

Fixed map ([`gbp_cereals_pipeline.py`](../../tools/belief_propagation/gbp_cereals_pipeline.py)):

<div class="ll-memmap" data-total="1024"
     data-segments='[["inputs", 26, "#2266B0"], ["8×8 node state", 134, "#C8641E"], ["48×48 node state", 124, "#14907A"], ["96×96 messages", 288, "#7A4FA0"], ["scratch (572–998)", 427, "#8C96A5"], ["plane 999, never used", 1, "#DDE1E7"], ["scratch (1000–1023)", 24, "#8C96A5"]]'></div>

During a 96 × 96 iteration, with {{ num("gbp.planes") }} planes allocated:

<div class="ll-memmap" data-total="1024"
     data-segments='[["inputs", 26, "#2266B0"], ["reused 8×8", 132, "#E8A87C"], ["unused", 2, "#DDE1E7"], ["reused 48×48", 124, "#7CC5B5"], ["96×96 messages", 288, "#7A4FA0"], ["scratch", 408, "#8C96A5"]]'></div>

- *Inputs*, planes 0–25: for each of the four pixels, its 5-bit depth label and its observed flag, plus two patch-local masks used by the shift-and-add.
- *Node state* of a coarse level: the unary precision and information sums, a precision and a mean message from each of the four directions (9 + 9 bits each) and the node's mean.
- *96 × 96 messages*, planes 284–571: four pixels × four directions × 18 bits.
- *Reused 8 × 8 and 48 × 48*: during the 96 × 96 level, the planes of the finished coarse levels hold the beliefs of the four pixels (precision, information and mean) and the buffers for new messages.
- *Scratch*: the cavity terms of the message updates, the operands and remainders of the divisions, and temporaries.

**Mechanisms.** NEWS shifts, predication, sum reductions with a global broadcast, and patch broadcasts. The Type-2 MAC lanes are not used: every operation is Type-1 bit-serial arithmetic.

**What the host does.** The whole program, 4,820 instruction words, is uploaded once and stays resident in the instruction memory; the timed interval excludes that upload, as it does for every workload. Per depth map the host then:

- sends 128 DMA frames of 2,304 bytes, the 32 focus planes as four lane frames each (the input preparation splits each 96 × 96 plane into its four lanes);
- launches {{ num("gbp.launches") }} kernels, 130 of them in the focus stage;
- reads back four frames, {{ num("gbp.result_bytes") }}: the 96 × 96 depth map as one byte per pixel, in eighths of a label.

The host does no arithmetic, and it reads nothing back before the final map. The runner uses the driver's queue mode, so it can push launches and start the next transfer while the array is still busy; the array's frame FIFO keeps them in order. See [Host, I/O and the CPU next door](../architecture/host-io.md).

## Results

Cereals v1 against the A53 baseline, both measured on the same KV260 in the final board session of
25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md))
{{ badge("measured") }}, on the NYU Depth v2 case nyu0195 (every case runs the same program; only the bytes
differ). One output is one 120 × 120 depth map, from the 32-frame stack in host memory to the depth bytes
in host memory. **Median** is the median time per depth map in a continuous stream (five windows of 30 s);
**sustained** is the window span divided by the depth maps. Cereals runs at {{ num("v1.clock") }} on
60 × 60 PEs and checks every byte of every timed output ({{ num("v1.gbp.outputs") }} depth maps). The A53
baseline, [`gbp-dff-opt-neon`](../../software/gbp_dff/ARM_A53/README.md), runs the same integer algorithm
on the Cortex-A53 cores of the same chip at 1.333 GHz, with the programmable logic (PL) empty; it is
verified before timing. The timed interval of each platform is stated side by side in
[`software/gbp_dff/`](../../software/gbp_dff/README.md).

| Platform | Median time per depth map | Sustained | Speed-up, median | Speed-up, sustained |
|---|--:|--:|--:|--:|
| Cereals v1, KV260, 60 × 60 PEs | {{ num("v1.gbp.ll_ms") }} | {{ num("v1.gbp.ll_sus_ms") }} | | |
| Four Cortex-A53 cores | {{ num("v1.gbp.a53_4t_ms") }} | {{ num("v1.gbp.a53_4t_sus_ms") }} | {{ num("v1.gbp.speedup") }} | {{ num("v1.gbp.speedup_sus") }} |
| One Cortex-A53 core | {{ num("v1.gbp.a53_1t_ms") }} | {{ num("v1.gbp.a53_1t_sus_ms") }} | {{ num("v1.gbp.speedup1") }} | |

Cereals's sustained time is longer than its median because the windows include the untimed check of
every output.

**Energy per depth map**, INA260 on the SOM supply rail (VCC_SOM), median over the five windows
{{ badge("measured") }}. *Total* is all the energy the SOM drew per depth map. *Above B0* subtracts the
idle power with the PL empty, B0 = {{ num("v1.b0") }}; *above B1* subtracts the idle power with the
Cereals v1 image loaded, B1 = {{ num("v1.b1") }}.

| Platform | Total | Above B0 | Above B1 |
|---|--:|--:|--:|
| Cereals v1 | {{ num("v1.gbp.ll_mj") }} | {{ num("v1.gbp.ll_mj_b0") }} | {{ num("v1.gbp.ll_mj_b1") }} |
| Four Cortex-A53 cores | {{ num("v1.gbp.a53_4t_mj") }} | {{ num("v1.gbp.a53_4t_mj_b0") }} | does not apply¹ |
| One Cortex-A53 core | {{ num("v1.gbp.a53_1t_mj") }} | {{ num("v1.gbp.a53_1t_mj_b0") }} | does not apply¹ |

¹ The A53 ran with the PL empty, so B1, idle with the image loaded, is not its idle.

Cereals v1 needs {{ num("v1.gbp.e_ratio") }} less total energy per depth map than the A53's
lowest-total configuration, four threads {{ badge("derived") }}. Above B0, Cereals still carries the
PL's own idle power ({{ num("v1.pl_idle_w") }}) and the A53 nothing extra; against the A53's lowest
configuration above B0, {{ num("v1.gbp.e_lowest_b0") }}, Cereals needs {{ num("v1.gbp.e_ratio_b0") }}
less ({{ num("v1.gbp.e_ratio_b0_4t") }} against four threads).

Every timed output is compared byte for byte with the integer reference
([`gbp_fixed.py`](../../tools/belief_propagation/gbp_fixed.py) after
[`focus_fixed.py`](../../tools/belief_propagation/focus_fixed.py)), and it is exact.

!!! warning "Read the comparison with these caveats"
    - **The baseline is the competent one, and the faster of two.** The A53 baseline is
      `gbp-dff-opt-neon`, which does the message divisions as exact four-lane NEON divisions: at four
      threads it takes {{ num("v1.gbp.a53_4t_ms") }} against {{ num("v1.gbp.a53_opt_4t_ms") }} for the
      other measured variant, `gbp-dff-opt` ([`software/gbp_dff/ARM_A53/`](../../software/gbp_dff/ARM_A53/README.md)).
      It replaces the superseded uint64 baseline that earlier versions of this page used, which was far
      slower. The two sides did not get equal effort: the Cereals program went through several
      optimisation rounds and gained two instructions, the A53 code had one competent pass
      ([`software/README.md`](../../software/README.md), "Optimisation effort").
    - **Co-designed size and instructions.** 120 × 120 fills the 60 × 60 array exactly with four pixels
      per PE, and XOP and DIVSTEP were added in work that profiled this workload.
    - **Checking differs.** Cereals checks every timed output; the A53 is verified before timing.
    - **Energy** is VCC_SOM only, not the whole board; above-idle values carry the uncertainty of the
      idle readings.
    - **Timing margin.** The Cereals v1 image meets timing at 200 / 400 MHz with
      {{ num("v1.setup_slack") }} setup and {{ num("v1.hold_slack") }} hold slack, below the project's
      0.200 ns guard band. It was validated on one KV260 at no more than {{ num("v1.max_temp") }}, not
      characterised across process, voltage, temperature or boards.

**GPUs.** There is no matched-size GPU comparison. N. Fry's Jetson port was measured only at 96 × 96,
not at 120 × 120, so its numbers are not comparable with the rows above and are not given here
([`software/gbp_dff/Jetson/`](../../software/gbp_dff/Jetson/README.md)). At 96 × 96 the Jetson Nano was
faster than the earlier Cereals image.

!!! success "What we found"
    GBP-DFF keeps all of its state in the array, like Descriptor-in-Pixel, but performs far more
    arithmetic per pixel, including divisions, and Cereals v1 still runs it
    {{ num("v1.gbp.speedup") }} faster than a competent four-core NEON baseline, with
    {{ num("v1.gbp.e_ratio") }} less total energy, while holding four pixels per PE. Its state per pixel is
    far more than a shallow PE offers: the 96 × 96 program described above allocates
    {{ num("gbp.planes") }} of the 1,024 planes of every PE at its peak, and the v1 program keeps that map.

## Limits

- **Memory sets the resolution.** 120 × 120 is the largest size whose program keeps the 1,024-plane map
  unchanged and whose focal stack fits the on-chip store; a finer grid would need fewer variables or
  narrower ones. See [One budget: resolution, state, precision](../design/budget.md).
- **Input traffic on the prototype.** The prototype has no sensor, so the 32 frames (460,800 bytes per
  depth map) come from DRAM over the AXI stream, inside the timed interval. On a sensor they would arrive
  over the pixel interconnect.
- **Idle power.** Above B0 the margin is smaller than in total energy, because Cereals carries the PL's
  idle power whether or not the array is busy. At a low output rate that idle power, not the dynamic
  energy, decides the comparison unless the array is clock-gated between outputs
  ([Energy](../results/energy.md)).
- **Image border.** NEWS shifts bring zeros in at the edge of the array, so the focus measure is strong
  along the image border. The kept set therefore includes a frame of unreliable border pixels (visible in
  the video).
- **Accuracy is not the claim.** The program reproduces its integer reference exactly; how good that
  reference is as a depth-completion method is a separate question, which this page does not evaluate.

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    These figures come from the cycle-level model of the 96 × 96 program described above, on the 48 × 48
    image {{ badge("model") }}; they were not re-profiled for Cereals v1.

    The array was active for {{ num("gbp.active") }} of the time per depth map. Within that active time,
    Type-1 arithmetic took {{ num("gbp.arith") }}, much of it bit-serial division, and predication left
    {{ num("gbp.coverage") }} of the possible Type-1 writes enabled. A three-address instruction form,
    which writes a result to a separate destination without a copy, would have shortened the active time
    by only {{ num("gbp.three_addr_pct") }}. While the array waited, the host was mostly moving the 128
    input frames, and otherwise launching kernels ([Where the time goes](../results/profile.md)).

## Run it yourself

!!! example "Cereals v1"
    The measured program, the A53 baselines and their checks are in
    [`software/gbp_dff/`](../../software/gbp_dff/README.md#reproduce):

    ```bash
    make -C software/gbp_dff/reference check     # case hashes + the reference's tests
    make -C software/gbp_dff/cereals check     # export nyu0195 (every Python check) + host simulator
    make -C software/gbp_dff/cereals check-all # 26 cases at 120 and at 96
    make -C software/gbp_dff/ARM_A53 check       # the A53 apps, 120 and 96, x86 and qemu-aarch64
    ```

    Board runs need the Cereals v1 image: see [`software/gbp_dff/cereals/`](../../software/gbp_dff/cereals/README.md)
    and read [Looking after a KV260](../board_care.md) first.

!!! example "Earlier image: 30 September 2026 (48 × 48)"
    These commands reproduce the 96 × 96 program described above (stage S8); they are not the
    Cereals v1 measurement.

    **Functional simulator, synthetic inputs** (a 12 × 12 array, no data needed). These tests check the focus stage and every level of the GBP program, including the measured faster variant, against the integer reference:

    ```bash
    .venv/bin/python -m pytest tests/sim/test_focus_fixed.py tests/sim/test_focus_cereals.py \
        tests/sim/test_gbp_cereals_pipeline.py tests/sim/test_gbp_cereals_fast.py
    ```

    **A NYU Depth v2 case.** Put `nyu_depth_v2_labeled.mat` and `splits.mat` from the NYU Depth v2 release in `build/external/nyuv2/`, then build the 96 × 96 set (this needs `h5py`) and export the program measured on that image for one case. The exporter runs the whole program in the functional simulator, checks every level against the integer reference, and only then writes a bundle: the program words, the focal stack as 128 lane frames, the expected output and a README with build commands.

    ```bash
    python3 tools/belief_propagation/build_nyuv2_dff_set.py --array-size 96 --out build/gbp-vs-discrete/nyuv2_v2_96
    PYTHONPATH=simulation:tools/belief_propagation .venv/bin/python tools/belief_propagation/export_gbp_pipeline.py \
        --case build/gbp-vs-discrete/nyuv2_v2_96/test/nyu0195.npz --focus --stage S8 --out build/gbp-dff/nyu0195
    ```

    **C++ host simulator.** It runs the same program words through the production driver API and checks the output bytes. Its wall time is not device time.

    ```bash
    B=build/gbp-dff/nyu0195
    g++ -O3 -std=c++17 -DCEREALS_HOST_SIM -DCEREALS_NO_MOV_GAPS -DCEREALS_IMEM_WORDS=8192 -DCEREALS_KC_BASE=64 \
        -I$B -Ihardware/fpga/host -Ihardware/fpga/hostsim \
        -Ihardware/fpga/hostsim/xinc \
        $B/runner.cpp hardware/fpga/hostsim/sim_backend.cpp -o $B/runner_hostsim
    CEREALS_EFFECTIVE_SCRATCH_DEPTH=1024 CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1 $B/runner_hostsim $B
    ```

    Expect `output bytes checked 9216, mismatches 0`.

    **KV260.** Load the 30 September 2026 image at 200 MHz ([Run on a KV260](../fpga_deployment.md)) and read [Looking after a KV260](../board_care.md) first. Then, on the idle board, from a copy of the repository and the bundle, build the runner natively with queue mode, as measured:

    ```bash
    g++ -O3 -std=c++17 -DCEREALS_LINUX -DCEREALS_NO_MOV_GAPS -DCEREALS_IMEM_WORDS=8192 -DCEREALS_KC_BASE=64 \
        -DGBP_QUEUE_MODE -I$B -Ihardware/fpga/host -Ihardware/fpga/linux \
        $B/runner.cpp hardware/fpga/host/driver.cpp hardware/fpga/linux/linux_xilinx_compat.cpp -o $B/runner
    $B/runner $B                            # one pass; exits non-zero on any output mismatch
    GBP_REPEAT_SECONDS=10 $B/runner $B      # back-to-back depth maps for 10 s, each one checked
    ```

    Run one accelerator client at a time. The runner prints its input, solve and output times for the first pass, and the repeat mode writes the start and end of every update to `repeat_timing.csv`.

## Source

Cereals v1 (measured): [`software/gbp_dff/`](../../software/gbp_dff/README.md), with the S11 export, runner and
RTL replay in [`cereals/`](../../software/gbp_dff/cereals/README.md) and the A53 baselines in
[`ARM_A53/`](../../software/gbp_dff/ARM_A53/README.md). The program generator is shared with the earlier program:

- [`focus_fixed.py`](../../tools/belief_propagation/focus_fixed.py): the integer contract of the focus stage (focus measure, running maximum, top-quarter threshold).
- [`focus_cereals.py`](../../tools/belief_propagation/focus_cereals.py): the focus stage on the array.
- [`gbp_fixed.py`](../../tools/belief_propagation/gbp_fixed.py): the integer GBP reference that the array matches bit for bit.
- [`gbp_cereals_pipeline.py`](../../tools/belief_propagation/gbp_cereals_pipeline.py): the program builder, with the memory map, the segments and the lock-step check against the reference; [`gbp_cereals.py`](../../tools/belief_propagation/gbp_cereals.py) holds its arithmetic macros.
- [`gbp_cereals_fast.py`](../../tools/belief_propagation/gbp_cereals_fast.py): faster rewrites with the same output, memory map and launches; the earlier image ran stage S8, Cereals v1 runs S11.
- [`export_gbp_pipeline.py`](../../tools/belief_propagation/export_gbp_pipeline.py) and [`gbp_native_runner.cpp`](../../tools/belief_propagation/gbp_native_runner.cpp): the bundle exporter and the host runner (host simulator or KV260).
- [`gbp_cpu.cpp`](../../tools/belief_propagation/gbp_cpu.cpp): the CPU baseline of the earlier measurement. [`build_nyuv2_dff_set.py`](../../tools/belief_propagation/build_nyuv2_dff_set.py) and [`run_fixed_point_poc.py`](../../tools/belief_propagation/run_fixed_point_poc.py): the NYU Depth v2 focal-sweep data.
- [`examples/belief_propagation/`](../../examples/belief_propagation/) holds the earlier discrete belief-propagation kernels, not this program.

The numbers on this page come from `docs/data/numbers.json`. The measured ones are Cereals v1's (final board session of 25 October 2026); the figures in the notes labelled "Earlier image" describe the 30 September 2026 release (bitstream `09055c58`). Hover over a number for its boundary and source.

Next: [Pyramidal optical flow](pyrlk.md) · [Foveated ViT encoder](fvit.md)
