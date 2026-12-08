# Descriptor-in-Pixel

<p class="ll-meta">Origin: Bose, Chen and Dudek, CVPR 2025, on SCAMP-7 · Cereals v1: setting S10, which follows the authors' released code, 240 × 240 pixels on 60 × 60 PEs, 16 pixels per PE</p>

Descriptor-in-Pixel (DIP) tracks point features with all of its state inside the pixels: every pixel keeps an 8-bit descriptor and a feature flag, and features move using only neighbour shifts and predicated updates. On the KV260, Cereals v1 tracks a 240 × 240 frame in {{ num("v1.dip.ll_ms") }} (median), {{ num("v1.dip.speedup") }} faster than a competent baseline on the four Cortex-A53 cores of the same chip.
{: .lead }

!!! note "Two versions on this page"
    **The measured numbers on this page are Cereals v1's**: the 60 × 60-PE image, final board
    session of 25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)).
    Cereals v1 runs setting S10, which follows the authors' released SCAMP-7 code (a blurred image,
    a 16-point isolation ring, two rounds of hill climbing), at 240 × 240 with 16 pixels per PE in
    63 planes each. Its program, contract and full results are in [`software/dip/`](../../software/dip/README.md).

    **The algorithm and mapping described below are the earlier ones**: our DIP v1.2 at 144 × 144 on the
    48 × 48 array of the 30 September 2026 image, nine pixels per PE. They are kept because they show
    how a SCAMP algorithm maps onto Cereals; the v1 program follows the same principles with a
    different plane map.

## Watch it run

{{ video("dip_flight") }}

## What it computes

DIP [@Bose_2025_CVPR] is a point-feature tracker designed for pixel-processor arrays (PPAs). A feature is
not a list entry in a CPU's memory. It is a flag set in one pixel, together with an 8-bit binary descriptor
stored in that pixel. Every frame, each pixel compares its brightness with eight pixels on a ring of radius
three around it (four along the axes, four on the diagonals). One descriptor bit says whether a ring pixel
should be brighter or darker than the centre. The *response* of a pixel is the sum of these differences,
each taken with the sign its descriptor bit predicts. A pixel that looks like the feature therefore has a
large response.

Each feature spreads its descriptor over its 5 × 5 neighbourhood, so every pixel near a feature evaluates
that feature's descriptor. The feature then moves to the pixel of its neighbourhood with the largest
response; a small bonus for staying put stops it from jittering. If the best response is too weak, the
feature dies. Pixels that belong to no feature use a random search code, a new one every frame. A blob
filter on that response map (four times the centre minus four samples three pixels away) followed by a
5 × 5 local-maximum test finds new features away from existing ones. A new feature stores, as its
descriptor, the brighter/darker pattern of the image at its own position. No step needs anything beyond a
pixel's neighbours, so the whole tracker stays in the array, and only the feature map leaves it.

<figure class="ll-fig" markdown>
![DIP stages: input, descriptor response map, blob detection, non-maximum suppression, tracked features, feature trajectories](../assets/workloads/dip_diagram.png)
<figcaption>Panel a of the paper's workload figure. From left: the input frame; the descriptor response,
bright where a pixel matches the descriptor it evaluates; the blob filter on that response; the local maxima
that survive non-maximum suppression; the tracked features, coloured by descriptor; and their positions over
the next 100 frames. Every stage is a local filter.</figcaption>
</figure>

## How it maps onto Cereals

**Nine pixels per PE.** The 144 × 144 frame is three times wider than the 48 × 48 array, so every
processing element (PE) holds a 3 × 3 block of pixels. These are nine *virtual pixels* (see
[virtual patching](../architecture/virtual-patching.md)). Pixel (3*y* + *a*, 3*x* + *b*) lives in PE
(*y*, *x*) as virtual pixel *r* = 3*a* + *b*. Each virtual pixel owns a block of 109 bit planes, and the
nine blocks sit one after another, {{ num("dip.planes") }} of the PE's 1,024 planes in all. The rest are left
free. An instruction runs once per virtual pixel inside a hardware loop (`REPEAT`) whose address stride is
109.

<div class="ll-memmap" data-total="1024" data-repeat="9"
     data-segments='[["image", 8, "#2266B0"], ["working values", 79, "#14907A"], ["descriptor", 8, "#B43C3C"], ["image descriptor bits", 8, "#D6604D"], ["flags and masks", 6, "#E08214"]]'></div>

The same block of one virtual pixel, plane by plane (addresses relative to the block's start, 109 × *r*):

<div class="ll-memmap" data-total="109"
     data-segments='[["I", 8, "#2266B0"], ["P", 8, "#4393C3"], ["Z", 1, "#9AA5B4"], ["T", 15, "#C8641E"], ["RSP", 12, "#14907A"], ["BLOB", 15, "#1A9850"], ["MX", 14, "#7A4FA0"], ["MXP", 14, "#9970AB"], ["DESC", 8, "#B43C3C"], ["IDESC", 8, "#D6604D"], ["F", 1, "#E08214"], ["M", 1, "#8C510A"], ["C", 1, "#B8860B"], ["BM", 1, "#5AAE61"], ["X1", 1, "#66A61E"], ["X2", 1, "#3288BD"]]'></div>

| Field | Planes | Holds | Kept across frames |
|---|---|---|---|
| `I` | 0–7 | the pixel's 8-bit grey value, loaded each frame | no |
| `P` | 8–15 | a shifted copy of the image (the ring sample being compared) | no |
| `Z` | 16 | a constant zero plane, which lets one subtraction read `P` as 9 bits | constant |
| `T` | 17–31 | 15-bit signed temporary (differences, comparisons) | no |
| `RSP` | 32–43 | the 12-bit signed response | no |
| `BLOB` | 44–58 | the 15-bit blob filter; reused for the tracking score | no |
| `MX`, `MXP` | 59–86 | 5 × 5 maxima and the patch maximum spread from each feature | no |
| `DESC` | 87–94 | the 8-bit descriptor this pixel evaluates (its feature's, or the search code) | **yes** |
| `IDESC` | 95–102 | the image's own brighter/darker pattern at this pixel | no |
| `F` | 103 | feature flag | **yes** |
| `M`, `C`, `X1`, `X2` | 104–105, 107–108 | patch membership and temporary masks | no |
| `BM` | 106 | valid-area mask (a 6-pixel border), loaded once per sequence | constant |

Only `DESC` and `F`, 9 bits per pixel, carry information from one frame to the next. Most of the block holds
intermediate results whose widths are set by their range (a 12-bit response, a 15-bit filter), which is how
the [bit-serial](../architecture/type1.md) PEs keep memory and time in proportion to the precision needed.

**Mechanisms.** DIP uses the part of the programming model that Cereals shares with SCAMP:

- **NEWS shifts.** Shifting the virtual 144 × 144 image by one pixel is a copy between virtual pixels of the
  same PE, plus a one-PE NEWS hop for the virtual pixels whose neighbour lives in the next PE; a shift by
  three pixels is exactly one NEWS hop. Every virtual pixel takes its neighbour from the right place, so
  the image needs no seam repair, and NEWS hops cross patch borders like any other PE border.
- **Predication.** A descriptor bit decides whether a difference is added or subtracted, the 5 × 5
  maximum takes the larger value where it wins, and births, moves and deaths are predicated writes.
  See [predication](../architecture/predication.md).
- **No reductions, broadcasts or MAC lanes.** The per-frame search code is an immediate operand in a
  small kernel that the host writes each frame.

**On the host.** The ARM host splits each frame into the nine 48 × 48 sub-images (every third pixel) and
uploads them as nine 2,304-byte transfers. It writes the search-code kernel, starts 26 kernel launches, and
reads the feature flags back in two transfers (nine flag planes, packed into bytes). The kernels themselves
stay cached in the instruction memory between frames.

## Results

Cereals v1 against the A53 baseline, both measured on the same KV260 in the final board session of
25 October 2026 ([`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md))
{{ badge("measured") }}. One output is the 240 × 240 feature plane of one frame, in host memory; the
descriptors stay where the tracker keeps them. **Median** is the median time per frame in a continuous
stream (five windows of 30 s); **sustained** is the window span divided by the frames. Cereals runs at
{{ num("v1.clock") }} on 60 × 60 PEs and checks every timed frame bit for bit
({{ num("v1.dip.outputs") }} frames). The A53 baseline, [`dip_s10.hpp`](../../software/dip/ARM_A53/README.md),
runs the same S10 tracker on the same frames on the Cortex-A53 cores of the same chip at 1.333 GHz, with
the programmable logic (PL) empty; it is verified on the whole clip before timing. The timed interval of
each platform is stated side by side in [`software/dip/`](../../software/dip/README.md).

| Platform | Median time per frame | Sustained | Speed-up, median | Speed-up, sustained |
|---|--:|--:|--:|--:|
| Cereals v1, KV260, 60 × 60 PEs | {{ num("v1.dip.ll_ms") }} | {{ num("v1.dip.ll_sus_ms") }}¹ | | |
| Four Cortex-A53 cores | {{ num("v1.dip.a53_4t_ms") }} | {{ num("v1.dip.a53_4t_sus_ms") }} | {{ num("v1.dip.speedup") }} | {{ num("v1.dip.speedup_sus") }} |
| One Cortex-A53 core | {{ num("v1.dip.a53_1t_ms") }} | {{ num("v1.dip.a53_1t_sus_ms") }} | {{ num("v1.dip.speedup1") }} | |

¹ The sustained time includes the untimed decoding and hashing of every frame's feature plane between
timed frames; the median does not. Without that check (24 October) the sustained time was
{{ num("v1.dip.sus_checkfree_ms") }} per frame.

That is about {{ num("v1.dip.rate_sus") }} frames per second sustained, checks included. Bose et al.
report more than 3,000 frames per second for DIP on SCAMP-7, a 256 × 256 analogue array
[@Bose_2025_CVPR] {{ badge("cited") }}. The two are context, not a comparison: SCAMP-7 captures the frame
in its pixels and computes in analogue registers, while Cereals's interval includes the input transfer
and computes exactly.

**Energy per frame**, INA260 on the SOM supply rail (VCC_SOM), median over the five windows
{{ badge("measured") }}. *Total* is all the energy the SOM drew per frame. *Above B0* subtracts the idle
power with the PL empty, B0 = {{ num("v1.b0") }}; *above B1* subtracts the idle power with the Cereals
v1 image loaded, B1 = {{ num("v1.b1") }}.

| Platform | Total | Above B0 | Above B1 |
|---|--:|--:|--:|
| Cereals v1 | {{ num("v1.dip.ll_mj") }}¹ | {{ num("v1.dip.ll_mj_b0") }} | {{ num("v1.dip.ll_mj_b1") }} |
| Four Cortex-A53 cores | {{ num("v1.dip.a53_4t_mj") }} | {{ num("v1.dip.a53_4t_mj_b0") }} | does not apply² |
| One Cortex-A53 core | {{ num("v1.dip.a53_1t_mj") }} | {{ num("v1.dip.a53_1t_mj_b0") }} | does not apply² |

¹ Includes the untimed per-frame check; without it (24 October) the total was {{ num("v1.dip.mj_checkfree") }}.
² The A53 ran with the PL empty, so B1, idle with the image loaded, is not its idle.

Cereals v1 needs {{ num("v1.dip.e_ratio") }} less total energy per frame than the A53's
lowest-total configuration, four threads {{ badge("derived") }}. Above B0, Cereals still carries the
PL's own idle power ({{ num("v1.pl_idle_w") }}) and the A53 nothing extra; against the A53's lowest
configuration above B0, {{ num("v1.dip.e_lowest_b0") }}, Cereals needs {{ num("v1.dip.e_ratio_b0") }}
less ({{ num("v1.dip.e_ratio_b0_4t") }} against four threads).

!!! warning "Read the comparison with these caveats"
    - **The baseline is the competent one.** The A53 numbers come from a speed-written S10 port
      ([`software/dip/ARM_A53/`](../../software/dip/ARM_A53/README.md)), not from the superseded DIP v1.2
      baseline that earlier versions of this page used. The two sides did not get equal effort: the
      Cereals program went through several optimisation rounds, the A53 code had one competent pass
      ([`software/README.md`](../../software/README.md), "Optimisation effort").
    - **The size was chosen for the array.** 240 × 240 fills the 60 × 60 array exactly: a resized
      workload.
    - **Synthetic input.** The frames are a re-render of a drone flyover at 833⅓ frames per second, so the
      motion per frame is small (median {{ num("v1.drone.motion_px") }}); every platform processes the same
      frames ([`software/common/data/`](../../software/common/data/README.md)).
    - **Checking differs.** Cereals checks every timed frame; the A53 is verified before timing. The
      check adds to Cereals's sustained time and energy, not to its median.
    - **Energy** is VCC_SOM only, not the whole board; above-idle values carry the uncertainty of the
      idle readings.
    - **Timing margin.** The Cereals v1 image meets timing at 200 / 400 MHz with
      {{ num("v1.setup_slack") }} setup and {{ num("v1.hold_slack") }} hold slack, below the project's
      0.200 ns guard band. It was validated on one KV260 at no more than {{ num("v1.max_temp") }}, not
      characterised across process, voltage, temperature or boards.

**GPUs.** There is no GPU number for this workload: no GPU port of setting S10 exists, and the Jetson
ports in cereals-benchmarks run the older DIP v1.2 on a smaller frame
([`software/dip/Jetson/`](../../software/dip/Jetson/README.md)).

!!! success "What we found"
    DIP is the workload that suits the design best: its state stays in the array between frames, every
    operation is local, and only the frame and the feature map cross the interface. Holding 16 pixels in
    each PE, Cereals v1 runs it {{ num("v1.dip.speedup") }} faster than four A53 cores and with
    {{ num("v1.dip.e_ratio") }} less total energy per frame.

## Limits

- **The host's share.** Cereals's interval includes the frame's input transfer, the command list, the
  output transfer and decoding the feature records on the host; the array is not busy for all of it
  ([`software/dip/cereals/`](../../software/dip/cereals/README.md) breaks one frame down).
- **Idle power.** Above B0 the margin is smaller than in total energy, because Cereals carries the PL's
  idle power ({{ num("v1.pl_idle_w") }}) whether or not the array is busy.
- **Synthetic, slow motion.** The input is a rendered sequence with small motion per frame, not camera
  footage.

!!! note "Earlier image: 30 September 2026 (48 × 48)"
    These figures come from the cycle-level model of the earlier DIP v1.2 program described above, on the
    48 × 48 image {{ badge("model") }}; they were not re-profiled for Cereals v1.

    - **The array waits more than it works.** It was active for only {{ num("dip.active") }} of the time
      per frame. The rest went to the host: preparing the input (splitting each frame into nine
      sub-images), the transfers, and the kernel launches.
    - **Data movement inside the array.** Of the array's active time, {{ num("dip.movement") }} was spent
      moving data (mostly copies, plus NEWS shifts) and {{ num("dip.arith") }} on arithmetic. Instructions
      in Cereals have two addresses (`a = a + b`), so many intermediate values must first be copied. A
      three-address form would have shortened the active time by about {{ num("cf.dip.three_addr") }}.
    - **Dense readout.** The host read all nine flag planes although a frame held only about
      {{ num("dip.features_mean") }} features. Sending only their positions, {{ num("dip.sparse_bytes") }}
      per frame, would have saved up to {{ num("cf.dip.sparse") }} of the time per frame. The v1 program
      reads the features back as sparse records.

    More in [Where the time goes](../results/profile.md).

## Run it yourself

!!! example "Cereals v1"
    The measured program, the A53 baseline and their checks are in
    [`software/dip/`](../../software/dip/README.md#reproduce). From the repository root, with the drone
    clip generated as [`DRONE.md`](../../software/common/data/DRONE.md) describes:

    ```bash
    make -C software/dip/cereals          # host simulators and the board binary
    make -C software/dip/cereals check    # synthetic frames, the windows mode, the 834-frame drone clip
    make -C software/dip/ARM_A53            # the A53 baseline
    make -C software/dip/ARM_A53 check      # every bundle at 1 and 4 threads
    ```

    Board runs need the Cereals v1 image: see [`software/dip/cereals/`](../../software/dip/cereals/README.md)
    and read [Looking after a KV260](../board_care.md) first.

!!! example "Earlier image: 30 September 2026 (48 × 48)"
    These commands reproduce the DIP v1.2 program described above, on the earlier image; they are not
    the Cereals v1 measurement. The DIP application in
    [`hardware/fpga/sw/dip_app`](../../hardware/fpga/host/README.txt) has a host simulator that
    runs all eight embedded sequences (synthetic camera motion over a photograph, a rendered drone flight
    and frame-interpolated footage; 144 × 144 and 48 × 48) and compares every frame bit for bit with the
    Python model. It takes a few minutes on a workstation:

    ```bash
    cd hardware/fpga/host
    HS=../../../demo_sw/encoder/hostsim
    g++ -O2 -std=c++17 -DCEREALS_HOST_SIM -DCEREALS_IMEM_WORDS=4096 -DCEREALS_KC_BASE=128 \
        -I $HS/xinc -I . main.cpp dip_data.cpp $HS/sim_backend.cpp -o /tmp/dip_hs
    /tmp/dip_hs /tmp/dip-run      # ends with: DIP E2E PASS — every frame bit-exact vs the Python model
    ```

    On a KV260 running the 30 September 2026 release image (see [Run on a KV260](../fpga_deployment.md)):

    ```bash
    make -C hardware/fpga/linux descriptor-in-pixel-old
    sudo make -C hardware/fpga/linux run-descriptor_in_pixel_old
    ```

    Its CPU baseline, now superseded, with one or four threads:

    ```bash
    make -C examples/baselines
    build/baselines/cpu dip-affine unused build/baselines/check-dip 4 verify
    ```

## Source

Cereals v1 (measured):

- The S10 program, 63 planes per pixel, and its host program: [`software/dip/cereals/`](../../software/dip/cereals/README.md)
- The NumPy specification and the C++ reference: [`software/dip/reference/`](../../software/dip/reference/README.md)
- The A53 baseline: [`software/dip/ARM_A53/`](../../software/dip/ARM_A53/README.md)

The earlier 48 × 48 program described above:

- Kernels and plane map: [`dip_kernels.h`](../../hardware/fpga/host/dip_kernels.h)
- Host program (tiling, launches, readback, checks): [`main.cpp`](../../hardware/fpga/host/main.cpp)
- Bit-exact Python model, the ground truth: [`dip_model.py`](../../tools/dip/dip_model.py)
- Synthetic camera sequences: [`camera_sim.py`](../../tools/dip/camera_sim.py)
- Its superseded CPU baseline: [`dip.hpp`](../../examples/baselines/dip.hpp)

Next: [PixelRNN](pixelrnn.md), the other workload ported from SCAMP.
