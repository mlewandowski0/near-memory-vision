# Pyramidal optical flow

<p class="ll-meta">Origin: new mapping of pyramidal Lucas–Kanade (Lucas and Kanade 1981; Bouguet 2001) · Cereals v1: 180 × 180 frames in, a 60 × 60 flow field out, nine pixels per PE</p>

Pyramidal Lucas–Kanade estimates motion from local image gradients, coarse to fine, and every step of it, including sampling the second frame at each pixel's own displacement, runs in the array. On the KV260, Cereals v1 produces a 60 × 60 flow field from 180 × 180 frames in {{ num("v1.pyrlk.ll_ms") }} per new frame (median), {{ num("v1.pyrlk.speedup") }} faster than a competent baseline on the four Cortex-A53 cores of the same chip.
{: .lead }

!!! note "Two versions on this page"
    **The measured numbers on this page are Cereals v1's**: the 60 × 60-PE image, final board
    session of 25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
    Cereals v1 runs the same algorithm at 180 × 180 (nine pixels per PE, one vector per 3 × 3-pixel
    block). Nine of its kernels were rewritten bit-exactly for v1, using two instructions added in the
    io-boost work that profiled this workload: XOP (a narrow source operand with a three-address write)
    and DIVSTEP (one division step). Its program, contract and full results are in
    [`software/pyrlk/`](../../software/pyrlk/README.md).

    **The sizes and mapping described below are the earlier ones**: 144 × 144 frames and a 48 × 48 field
    on the 48 × 48 array of the 30 September 2026 image. The layout, nine virtual pixels per PE with
    coarse levels at one value per PE, is the same in v1.

## Watch it run

{{ video("pyrlk_flow") }}

## What it computes

Optical flow is the apparent motion of image content between two frames. The Lucas–Kanade method
[@lucas1981iterative] assumes that the motion is constant in a small window. Each pixel then has a
spatial gradient (*I<sub>x</sub>*, *I<sub>y</sub>*) and a temporal difference *I<sub>t</sub>*, and summing
their products over the window gives a 2 × 2 linear system whose solution is the window's displacement.
It is only valid for motions of about a pixel, so the pyramidal version [@bouguet2001pyramidal] first
solves on strongly smoothed, coarse images, where large motions look small, and refines the estimate on
finer ones. Before each refinement, the second frame is sampled at the current estimate, so each level
only has to measure what is left.

Our program uses three levels. Two coarse levels estimate the large motions; the full-resolution level
refines them in two iterations. Where a window has too little texture to fix the motion, because the
determinant of its 2 × 2 system does not exceed its trace, the PE discards the update and keeps its
previous value; the median and smoothing passes that follow every solve then blend it with its
neighbours. The result is a 48 × 48 field with one vector per 3 × 3-pixel block, encoded with a range of
±16 pixels in steps of 1/128 pixel.

<figure class="ll-fig" markdown>
![PyrLK stages: input, level 2 (coarsest), level 1, level 0 (the chip output, 48 × 48), ground truth and the flow colour key](../assets/workloads/pyrlk_diagram.png)
<figcaption>Panel c of the paper's workload figure, on a sequence with known motion. From left: the
input; the estimate after the coarsest level; after the middle level; the final 48 × 48 field (level 0);
the ground truth; and the colour key (hue is the direction of motion, saturation its speed). Each level
adds detail to the one before it.</figcaption>
</figure>

## How it maps onto Cereals

**Two layouts in one program.** The full-resolution frames hold 9 pixels per processing element (PE): a
3 × 3 block of each 144 × 144 frame, stored as nine *virtual pixels* (see
[virtual patching](../architecture/virtual-patching.md)). The coarse levels and the output hold one value
per PE:

| Level | Unit of motion | Image | Window |
|---|---|---|---|
| 2, coarsest | 9 pixels | 3 × 3 PE box of level 1, then a binomial filter; taps 3 PEs apart | 5 × 5 taps, 3 PEs apart |
| 1 | 3 pixels | the sum of each PE's 3 × 3 pixels | 5 × 5 PEs |
| 0, full resolution | 1 pixel | the frames themselves, 9 pixels per PE | each PE's 3 × 3 pixels, then a 3 × 3 PE box (9 × 9 pixels) |

The coarse images are not shrunk: they stay on the 48 × 48 grid, and a level is coarse because its
filters and differences reach 3 PEs instead of one. At each level every PE forms the gradients by
differences with its neighbours, multiplies them bit-serially into the five products
*I<sub>x</sub>*², *I<sub>y</sub>*², *I<sub>x</sub>I<sub>y</sub>*, *I<sub>x</sub>I<sub>t</sub>* and
*I<sub>y</sub>I<sub>t</sub>*, and sums them over its window. A shared shift scales the five sums to
12 bits (block floating point), so that the determinant and the two numerators fit in 24-bit products.
A restoring division, one quotient bit at a time, gives the update in 1/128 units, limited to one unit
per solve.

**Sampling the second frame at each PE's own displacement.** A NEWS shift moves the whole array in one
direction, but every PE needs a different displacement. The program therefore builds each warp from
predicated gathers: it shifts the frame step by step through every displacement in range, and each PE
copies the value whose offset matches its own. The cost depends on the range, not on the motion in the
image. Level 1 gathers integer shifts of up to ±6 PEs plus a bilinear remainder in quarter units. The
full-resolution level first moves each 3 × 3 block by up to ±4 blocks (±12 pixels), then warps every
pixel by a quarter-pixel bilinear remainder of up to ±2 pixels.

Each PE's memory is nine blocks of 111 planes, one per virtual pixel, {{ num("pyrlk.planes") }} of the
1,024 planes in all:

<div class="ll-memmap" data-total="1024" data-repeat="9"
     data-segments='[["frame A pixel", 8, "#2266B0"], ["frame B pixel", 8, "#4393C3"], ["sums, products, solver", 45, "#14907A"], ["warped frame B", 10, "#C8641E"], ["coarse images, shifted B", 10, "#7A4FA0"], ["fields, gradients, temporaries", 30, "#B43C3C"]]'></div>

| Planes in each block of 111 | Holds |
|---|---|
| 0–7, 8–15 | the pixel's 8-bit value in frame A and in frame B |
| 16–60 | per-PE working values: the five 26-bit window sums, the solver's 24-bit products, the divider and the smoothing buffers; during the fine warp, the pixel's warp codes and gathers |
| 61–70 | frame B warped to the pixel's displacement, times 4 |
| 71–80 | the coarse images early in each field; later frame B moved by the block shift |
| 81–110 | per-PE values: the 12-bit flow components, the normalised 12-bit sums, the gradients, edge flags and temporaries |

The 111-plane blocks keep the full-resolution data in a regular stride, so one instruction inside a
hardware loop (`REPEAT`) processes all nine virtual pixels. The per-PE values of the coarse levels, which
exist once per PE, are spread over the same chunks of the nine blocks.

**Mechanisms.** NEWS shifts and predication only: no reductions, broadcasts or MAC lanes. Shifting the
full-resolution image by one pixel is a copy between virtual pixels of the same PE, plus a one-PE NEWS hop
where the neighbour lives in the next PE, so the virtual-pixel seams need no repair. See
[neighbours](../architecture/communication.md) and [predication](../architecture/predication.md).

**On the host.** The ARM host only splits each new frame into nine 48 × 48 sub-images (nine 2,304-byte
transfers), starts the kernels, reads the field back in three transfers and unpacks it. All 69 kernels stay
in the instruction memory. When frames stream, the array keeps the newer frame as the next field's first
frame, so only one new frame, {{ num("pyrlk.sensor_bytes") }}, enters per field, and the
{{ num("pyrlk.result_bytes") }} field leaves it.

## Results

Cereals v1 against the A53 baseline, both measured on the same KV260 in the final board session of
25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md))
{{ badge("measured") }}, on a rendered drone sequence of 180 × 180 frames streaming at one new frame per
field. One output is one 60 × 60 field, from the new frame in DRAM to the unpacked field in host memory;
the previous frame is already in place. **Median** is the median time per field in a continuous stream
(five windows of 30 s); **sustained** is the window span divided by the fields. Cereals runs at
{{ num("v1.clock") }} on 60 × 60 PEs and checks every timed field ({{ num("v1.pyrlk.outputs") }} fields).
The A53 baseline, [`pyrlk.hpp`](../../software/pyrlk/ARM_A53/README.md), runs the same integer algorithm,
bit-exact with the array, on the Cortex-A53 cores of the same chip at 1.333 GHz, with the programmable
logic (PL) empty; it is verified before timing. The timed interval of each platform is stated side by
side in [`software/pyrlk/`](../../software/pyrlk/README.md).

| Platform | Median time per field | Sustained | Speed-up, median | Speed-up, sustained |
|---|--:|--:|--:|--:|
| Cereals v1, KV260, 60 × 60 PEs | {{ num("v1.pyrlk.ll_ms") }} | {{ num("v1.pyrlk.ll_sus_ms") }} | | |
| Four Cortex-A53 cores | {{ num("v1.pyrlk.a53_4t_ms") }} | {{ num("v1.pyrlk.a53_4t_sus_ms") }} | {{ num("v1.pyrlk.speedup") }} | {{ num("v1.pyrlk.speedup_sus") }} |
| One Cortex-A53 core | {{ num("v1.pyrlk.a53_1t_ms") }} | {{ num("v1.pyrlk.a53_1t_sus_ms") }} | {{ num("v1.pyrlk.speedup1") }} | |

That is about {{ num("v1.pyrlk.rate_sus") }} fields per second sustained, faster than the 625 frames per
second of the rendered sequence. Cereals's sustained time includes the untimed copy of the next frame and
the check of each field. There is no published PPA result to compare with: this mapping is new.

**Energy per field**, INA260 on the SOM supply rail (VCC_SOM), median over the five windows
{{ badge("measured") }}. *Total* is all the energy the SOM drew per field. *Above B0* subtracts the idle
power with the PL empty, B0 = {{ num("v1.b0") }}; *above B1* subtracts the idle power with the Cereals
v1 image loaded, B1 = {{ num("v1.b1") }}.

| Platform | Total | Above B0 | Above B1 |
|---|--:|--:|--:|
| Cereals v1 | {{ num("v1.pyrlk.ll_mj") }} | {{ num("v1.pyrlk.ll_mj_b0") }} | {{ num("v1.pyrlk.ll_mj_b1") }} |
| Four Cortex-A53 cores | {{ num("v1.pyrlk.a53_4t_mj") }} | {{ num("v1.pyrlk.a53_4t_mj_b0") }} | does not apply¹ |
| One Cortex-A53 core | {{ num("v1.pyrlk.a53_1t_mj") }} | {{ num("v1.pyrlk.a53_1t_mj_b0") }} | does not apply¹ |

¹ The A53 ran with the PL empty, so B1, idle with the image loaded, is not its idle.

Cereals v1 needs {{ num("v1.pyrlk.e_ratio") }} less total energy per field than the A53's lowest-total
configuration, four threads {{ badge("derived") }}. Above B0 the margin shrinks: Cereals carries the
PL's own idle power ({{ num("v1.pl_idle_w") }}) and the A53 cores draw little above B0, so against the
A53's lowest configuration above B0, {{ num("v1.pyrlk.e_lowest_b0") }}, Cereals needs only
{{ num("v1.pyrlk.e_ratio_b0") }} less ({{ num("v1.pyrlk.e_ratio_b0_4t") }} against four threads).

!!! warning "Read the comparison with these caveats"
    - **The baseline is the competent one.** The A53 numbers come from a speed-written integer port with
      separable windows and hoisted invariants ([`software/pyrlk/ARM_A53/`](../../software/pyrlk/ARM_A53/README.md)),
      run at the v1 size in the same session. The two sides did not get equal effort: the
      Cereals program went through several optimisation rounds and gained two instructions, the A53 code
      had one competent pass ([`software/README.md`](../../software/README.md), "Optimisation effort").
    - **Co-designed size and instructions.** 180 × 180 fills the 60 × 60 array exactly with nine pixels per
      PE, and XOP and DIVSTEP were added in work that profiled this workload.
    - **Synthetic input.** The frames are a re-render of a drone flyover at 625 frames per second, so the
      motion per frame is small (median {{ num("v1.drone.motion_px") }}); every platform processes the same
      frames ([`software/common/data/`](../../software/common/data/README.md)). The warps step through every
      displacement in range whatever the motion, so the array's time does not depend on it.
    - **Checking differs.** Cereals checks every timed field; the A53 is verified before timing.
    - **Energy** is VCC_SOM only, not the whole board; above-idle values carry the uncertainty of the
      idle readings.
    - **Timing margin.** The Cereals v1 image meets timing at 200 / 400 MHz with
      {{ num("v1.setup_slack") }} setup and {{ num("v1.hold_slack") }} hold slack, below the project's
      0.200 ns guard band. It was validated on one KV260 at no more than {{ num("v1.max_temp") }}, not
      characterised across process, voltage, temperature or boards.

**GPUs.** There is no matched-size GPU comparison. N. Fry's Jetson ports were measured only at
144 × 144 (a 48 × 48 field), not at 180 × 180, so their numbers are not comparable with the rows above and
are not given here ([`software/pyrlk/Jetson/`](../../software/pyrlk/Jetson/README.md)). At 144 × 144 the
Jetson Nano was faster than the earlier Cereals image.

!!! success "What we found"
    A coarse-to-fine algorithm with per-pixel warping, 24-bit products and divisions runs entirely in a
    pixel-parallel array, {{ num("v1.pyrlk.speedup") }} faster than a competent four-core A53 baseline.
    Like DIP, it keeps all its data in the array, so only one new frame enters and one field leaves per
    output.

## Limits

- **Gathers cost the same whatever the motion.** Each warp shifts the frame through every displacement in
  range, so the cost is set by the range, not by the motion in the image.
- **Idle power.** Above B0 the margin over the A53 is small, because Cereals carries the PL's idle power
  whether or not the array is busy.
- **Accuracy on standard benchmarks is not evaluated.** The fields are bit-exact with the reference on
  both platforms. Their endpoint error has been measured only against the ground truth of the synthetic
  drone renders ([`software/pyrlk/`](../../software/pyrlk/README.md), "Accuracy against ground truth").

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    These figures come from the cycle-level model of the 144 × 144 program described above, on the 48 × 48
    image {{ badge("model") }}; they were not re-profiled for Cereals v1, whose rewritten kernels are
    faster.

    - **Arithmetic and gathers.** The array was active for {{ num("pyrlk.active") }} of the time per
      field. Bit-serial arithmetic (gradients, products, the solve and the division) took
      {{ num("pyrlk.arith") }} of that. Moving data took {{ num("pyrlk.movement") }}: the shifts of the
      window sums and filters, and the gathers of the warps.
    - **Memory set the resolution.** That mapping used {{ num("pyrlk.planes") }} of the 1,024 planes. The
      next size up, 192 × 192 with 16 pixels per PE, would have needed {{ num("pyrlk.planes_192") }}
      planes per PE under the same mapping.

## Run it yourself

!!! example "Cereals v1"
    The measured program, the A53 baseline and their checks are in
    [`software/pyrlk/`](../../software/pyrlk/README.md#reproduce). From the repository root, with the drone
    clips generated as [`DRONE.md`](../../software/common/data/DRONE.md) describes:

    ```bash
    make -C software/pyrlk/cereals             # host simulators (60 x 60 and 48 x 48)
    make -C software/pyrlk/cereals check       # synthetic pairs, then every unit of drone_180 and drone_144
    make -C software/pyrlk/ARM_A53               # the A53 baseline
    make -C software/pyrlk/ARM_A53 check         # every field at 180 and 144, 1 and 4 threads
    ```

    Board runs need the Cereals v1 image: see [`software/pyrlk/cereals/`](../../software/pyrlk/cereals/README.md)
    and read [Looking after a KV260](../board_care.md) first.

!!! example "Earlier image: 30 September 2026 (48 × 48)"
    These commands reproduce the 144 × 144 program described above; they are not the Cereals v1
    measurement. A dataset-free check: it writes eight synthetic frame pairs (0.3 to 6 pixels of motion), runs them in
    the host simulator, which checks each field against the C reference, and compares the fields byte for
    byte with the independent NumPy reference. It ends with `8/8 units byte-identical`:

    ```bash
    make -C examples/optical_flow test
    ```

    The same on any file of 144 × 144 frame pairs:

    ```bash
    python examples/optical_flow/reference.py expect pairs_144.bin expected.bin
    make -C examples/optical_flow simulator
    build/optical_flow/optical_flow_sim pairs_144.bin pairs sim
    python examples/optical_flow/reference.py check sim expected.bin
    ```

    On a KV260 running the 30 September 2026 release image (see [Run on a KV260](../fpga_deployment.md)); copy `board/` back
    and run `reference.py check` on it. Pass `stream` instead of `pairs` for a file of consecutive frames:

    ```bash
    make -C hardware/fpga/linux optical-flow
    sudo -n make -s -C hardware/fpga/linux run-optical_flow RUN_ARGS="$PWD/pairs_144.bin pairs $PWD/board"
    ```

    Its CPU baseline against the C reference, with one and four threads: `make -C examples/optical_flow cpu-test`.

## Source

Cereals v1 (measured): the rewritten program in [`software/pyrlk/cereals/`](../../software/pyrlk/cereals/README.md),
the NumPy and C++ references and the accuracy script in [`software/pyrlk/reference/`](../../software/pyrlk/reference/README.md),
and the A53 baseline in [`software/pyrlk/ARM_A53/`](../../software/pyrlk/ARM_A53/README.md).

The earlier 48 × 48 program described above:

- Stage generators, plane map and the bit-exact C reference: [`kernels.hpp`](../../examples/optical_flow/kernels.hpp)
- Lucas–Kanade building blocks (products, solve, divider, warp): [`lk_kernels.hpp`](../../examples/optical_flow/lk_kernels.hpp)
- Host program (tiling, schedule, readback, checks): [`main.cpp`](../../examples/optical_flow/main.cpp)
- Independent NumPy reference: [`reference.py`](../../examples/optical_flow/reference.py)
- Its CPU baseline: [`cpu_lkpyr.hpp`](../../examples/optical_flow/cpu_lkpyr.hpp)
- A detailed walk-through of the program, stage by stage: [`lkpyr` in depth](../optical_flow_lkpyr.md)

Next: [Foveated ViT encoder](fvit.md), the workload that needs the MAC lanes and the host.
