# DIP: Descriptor-In-Pixel feature tracking, setting S10

> **Scope, first.** Cereals and the Arm Cortex-A53 run the same task: S10 at 240 × 240 on the same 834-frame clip,
> with every output checked against the same reference. **There is no Jetson number.** No GPU port of S10 exists; the
> GPU ports in cereals-benchmarks run the older DIP v1.2 at 144 × 144, a different algorithm on a smaller frame
> ([`Jetson/`](Jetson/README.md)). The reported Cereals and A53 figures were measured in one session from this tree's
> source (fork commit `5874f933`): [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md). The workload size was chosen to fill the 60 × 60 array exactly: a resized
> workload (audit finding 7).

## The task

Descriptor-In-Pixel (Bose, Chen and Dudek, *Descriptor-In-Pixel: Point-Feature Tracking for Pixel Processor
Arrays*, CVPR 2025) tracks point features inside the pixel array. Each feature carries an 8-bit binary descriptor.
In every frame, each feature moves to the best response of its own descriptor near its old position, and new features
are born at isolated response maxima.

- **Setting S10** follows the authors' released SCAMP-7 code (lauriebose/DIP-shared), not our earlier v1.2 design.
  S10 uses:
  - the official +1-counter search code;
  - the 16-point radius-3 isolation ring;
  - the [1,4,6,4,1] blur;
  - two rounds of W, E, N, S 1-px hill climbing (LMT);
  - births at isolated 5 × 5 maxima, at least 9 px from every existing feature.

  [`reference/reference.py`](reference/reference.py) states the algorithm in full;
  [`ARM_A53/dip_s10.hpp`](ARM_A53/dip_s10.hpp) restates one frame in a dozen lines.
- **Input:** 240 × 240 `uint8` grey frames.
- **Output of one frame: the feature positions only.** This is the 240 × 240 feature plane F (0 or 1 per pixel). The
  descriptors are tracker state: they stay where the tracker keeps them (on the array, or in the A53's memory) from
  frame to frame and are not delivered. This is the designer's decision on audit finding 9
  ([`2026-10-25_evaluation_audit.md`](../../research/paper/cereals_v1_2026_10/studies/2026-10-25_evaluation_audit.md)).
  Both platforms are still checked on the descriptors as well, outside the timed interval.
- **Data:** `build/data/drone_240/frames.u8`, 834 frames (sha256 `3da5dff7…`). It is the 144-px drone flyover
  (500 fps) re-rendered at 240 px and **833⅓ fps**, so the image motion per frame in pixels is unchanged. Generator
  and hashes: [`../common/data/DRONE.md`](../common/data/DRONE.md), [`../common/data/README.md`](../common/data/README.md).
  Expected canonical SHA-256 of the clip's outputs (features, then descriptors, per frame):
  `82073c005e91822e047e08f554e20f4a5bef1889ddc5f382e8864ac5dfa7f1f7`.
- **Integer arithmetic throughout**, so every platform's output is compared bit for bit.

## The contract on each platform

| | **Cereals** ([`cereals/`](cereals/README.md)) | **Arm Cortex-A53** ([`ARM_A53/`](ARM_A53/README.md)) | **Jetson** ([`Jetson/`](Jetson/README.md)) |
|---|---|---|---|
| Machine | KV260, `cereals-v1` image (60 × 60 PEs, array 200 MHz, memory 400 MHz). Host program on the A53, built on the board with the final2 switches | the same KV260's 4 × A53 at 1.333 GHz, 4 threads, `OMP_WAIT_POLICY=ACTIVE`, **PL empty** | none: no S10 port |
| Mapping | R = 4: each PE holds a 4 × 4 pixel block as 16 regions of 63 planes (below) | row bands per thread | – |
| Input in memory when timing starts | frame t is already in the accelerator's URAM store (its DMA ran inside frame t − 1's interval). Frame t + 1 is in its TX DMA buffer in DRAM, placed there before the timer like a camera's DMA | frame t in RAM (the whole clip is resident) | – |
| Inside the timed interval | arming the output DMA; the **store DMA of frame t + 1** (57,600 B, overlapping frame t's list) and the wait for it; the 25-word search-code upload; frame t's command list (84 commands: 16 FETCH.CHIP + LDG, 65 launches, 2 sparse UNLOAD.DRAM); the output receive with the cache invalidate; decoding the sparse records into the 240 × 240 plane | one call of `Tracker::frame` (all stages, OpenMP) | – |
| Output in memory when timing stops | the 240 × 240 feature plane (0 / 1 bytes) in host RAM | the 240 × 240 feature plane in RAM | – |
| Excluded | placing frame t + 1 in the TX buffer; the per-frame hash check; the descriptor readback (checking only; it would add ≈ 240 µs); the init list at each window start | loading the bundle; the verification pass before timing; the reset at each pass over the clip | – |
| Correctness | every timed frame's feature plane is decoded and hashed outside the timed span and compared with the C++ reference's hashes of the same cyclic sequence: 461,051 frames, 0 mismatches in the final session (541,590 + 21,634 in the earlier sessions). An untimed single pass checks features and descriptors against both references | every frame of the clip verified before timing at the run's thread count (834 digests of features and descriptors); the timed frames are not re-checked | – |
| Statistic | median time per output over 5 × 30 s windows of a continuous stream; sustained = window span / outputs | the same | – |
| Energy | INA260 on VCC_SOM, hwmon polled every 2 ms (`ina260_logger.py`, a separate process; the sensor updates every ~8.8 ms) | INA260 on VCC_SOM, hwmon: the energy pass, a separate nice-19 process every 50 ms (the 25 Oct runs: 20 ms, inside the runner) | – |

**The timed interval is a steady-state period, not a single-frame latency.** Frame t's interval carries frame
t + 1's input DMA. Between two timed frames the host stages the next frame and checks the output, untimed (audit
finding 10). In the 24 October session that check hashed the sparse records: an **untimed gap of 39.8 µs per frame**,
a sustained period of 0.2769 ms against the 0.2342 ms median. From the final session the check also decodes and
hashes the 240 × 240 plane, which adds about 91 µs per frame: the **sustained period is 0.3253 ms** against the
0.2341 ms median. The energy windows include that gap, so the gap adds to Cereals's energy per frame rather than
hiding any. A single pass on the board times 239.4 µs per frame: the command list 214.0 µs and the decode 25.4 µs.

## Energy definitions

Per window, with P the VCC_SOM power (the SOM supply, not the whole board) and T the window span:
- **total** = ∫P / outputs;
- **above an idle reference B** = (∫P − B · T) / outputs.

There are two idle references:
- **B1**, idle with the Cereals image loaded: 4.2429 ± 0.0099 W (final session, mean ± half the spread of six
  30 s readings).
- **B0**, idle with the PL empty (no overlay, no driver): 3.1572 ± 0.0045 W (final session).

An idle error δ moves an above-idle value by δ × the sustained time per output ([`../README.md`](../README.md), "Idle
uncertainty").

B1 − B0 = 1.086 W is the PL's idle power, which Cereals carries and the A53 does not. Total energy is the lead
figure. Both idle references were measured in the same session as the workloads, so Cereals's energy above B0 is
measured directly (earlier sessions derived it as mJ total × (1 − B0 / mean W)). The A53 ran with the PL empty, so its
above-idle figure is above B0.

## Results

Reported numbers: [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md) (Cereals and A53 in one session; ratios A53 / Cereals, recomputed from its `final.json`).

| | Cereals 240 | A53 240, 4t ACTIVE, PL empty | A53 240, 1t ACTIVE, PL empty | Jetson |
|---|--:|--:|--:|--:|
| ms per frame (median) | **0.2341** | **1.4816** | 4.8813 | none |
| sustained ms per frame | 0.3253 ¹ | 1.5057 | 4.8933 | |
| window spread (sustained) | 0.01 % | 0.13 % | 0.01 % | |
| mean power, W | 5.473 | 4.800 | 3.614 | |
| mJ per frame, total | **1.780** ¹ | **7.304** | 17.693 | |
| mJ above B1 | 0.400 | – (PL empty) | – | |
| mJ above B0 | 0.753 | 2.501 | **2.238** | |
| evidence | [`final_board_v1_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md): 461,051 frames, every one checked | the same; 834 digests verified before timing | the same | [`Jetson/`](Jetson/README.md) |

¹ Includes the untimed decode-and-hash check of every frame (about 91 µs per frame, above). The check-free figures of
24 October ([`lv1_board_20261024`](../../research/paper/cereals_v1_2026_10/results/lv1_board_20261024/README.md),
0.2342 ms median) are 0.2769 ms sustained and 1.565 mJ total (0.384 above B1).

**Cereals against the A53, same task, same board:**

| | Ratio |
|---|--:|
| Speed-up, median (1.4816 / 0.2341) | **6.33×** |
| Speed-up, sustained (1.5057 / 0.3253) | 4.63× |
| Total energy per frame, against the A53's lowest total (4 threads: 7.304 / 1.780) | **4.10× lower** |
| Energy above B0, against the A53's lowest above B0 (1 thread: 2.238 / 0.753) | **2.97× lower** |
| Energy above B0, against 4 threads (2.501 / 0.753) | 3.32× lower |

Cereals is 6.3× faster and needs 4.1× less total energy per frame, with the conservative energy figure that
includes the check. With both sides' idle power removed it still needs 3.0× less than the A53's lowest-energy
configuration (1 thread). The sustained speed-up (4.6×) is lower than the median one because Cereals's sustained
period includes the per-frame check. The A53 baseline is a competent one: narrow planes, NEON auto-vectorisation,
separable morphology. It is 3.5× from a simple throughput bound (0.42 ms; [`../README.md`](../README.md),
"Optimisation effort"), more than the ~2× the first audit estimated. The superseded 5.914 ms of Table V was a weak
port of a different algorithm (v1.2 at 144).

**Earlier sessions.** Cereals 0.2342 ms median (lv1, 24 Oct); the A53 4t ACTIVE with the pre-move binary
`cpu-a53` (`01195a23…`): 1.484 ms median, 1.682 ms sustained, 7.99 mJ total, 2.669 mJ above B0 (25 Oct, PL empty,
[`final_board_20261025`](../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md)), 1.483 ms
with the PL loaded (24 Oct).

**Inputs (audit B12).** The clip is a synthetic re-render of the drone flyover at 833⅓ fps (240 px), so the motion per frame is small: median 0.13 px ([`../common/data/README.md`](../common/data/README.md)).

**Board binaries (audit B3).** The reported numbers were measured with binaries built from this tree's source (fork
commit `5874f933`): Cereals `bin/dip` (`2c6f0a6d9cb0…`, built on the board, `make board-iob60`) and the A53
`a53-dip` (`90e14ffde7d2…`, cross-built), in the final session ([`../README.md`](../README.md), "Results").

**Board windows check** (timing and energy): every timed frame is reduced, outside the timed span, to an
order-independent hash compared with the C++ reference's hashes of the same sequence (`check_windows.py`). The 24–25
October board sessions before the final one hashed the sparse output records, not the decoded plane (whose decode,
`records_to_map`, is inside the timed span); the final session also hashes the decoded 240 × 240 plane and requires it
to equal the records' hash (untimed; [`cereals/README.md`](cereals/README.md), "How correctness is checked"):
461,051 frames against 220,000 reference hashes, 0 mismatches (`dip_window_hash_check.txt` of the final session).

## Context: DIP on SCAMP-7

The DIP paper runs the tracker on SCAMP-7: a 256 × 256 pixel-processor array, a 180 nm mixed-signal chip at about
1 W. Its Table 1 gives **321 µs per frame**: response map 192 µs, feature initialisation 31, NMS 41, the rest 57.
Cereals's 234 µs per frame at 240 × 240 sits in the same range, but the two numbers are context, not a comparison:

- SCAMP-7 computes the response in analogue registers, with their noise. Cereals computes it exactly, in 12-bit
  digital arithmetic, bit-identical to the reference.
- SCAMP-7 captures the frame in the pixels for free. Cereals's interval includes the input DMA and the output
  decode on the host.
- SCAMP-7 is a 256 × 256 ASIC; Cereals is a 60 × 60 FPGA array with 4 × 4 virtual pixels per PE.
- The 321 µs is the paper's figure for the authors' own configuration, not re-measured here. S10 follows the authors'
  released code, but per-stage costs need not match.

## The array program: 63 planes per pixel

At R = 4 each PE holds 16 virtual pixels (regions), so every region gets 1,024 / 16 = 64 planes. The original
program needs 110 planes per region (`cereals/kernels.hpp`, still used at R = 1 and R = 3). The measured program
(`cereals/kernels_rs63.hpp`) re-lays S10 out in **63 planes per region**, giving 16 × 63 = 1,008 planes:
- every field at its exact width (response 12 bits + sign, isolation 13, tracking objective 15 + sign);
- one transient block reused stage by stage;
- tracking moved before the window maximum;
- an order-equivalent tracking objective.

The peak of 63 live planes is in `k_isomax`. The derivation, plane by plane, is
[`2026-10-24_dip_plane_lifetimes.md`](../../research/paper/cereals_v1_2026_10/studies/2026-10-24_dip_plane_lifetimes.md);
the plane map and the per-kernel formulas are in the header of `kernels_rs63.hpp`. One frame is 65 launches and
38,870 array cycles in the host simulator's cost model (194.4 µs at 200 MHz). Stage table, command list and sparse
readback: [`cereals/README.md`](cereals/README.md).

## Folders

| Folder | Contents |
|---|---|
| [`reference/`](reference/README.md) | `reference.py` (the NumPy specification; `synth`, `expect`, `check`) and `reference.hpp` (the independent C++ reference the Cereals program checks every frame against) |
| [`cereals/`](cereals/README.md) | the measured Cereals program: kernel generators (`kernels_rs63.hpp`, `kernels.hpp`), the host program (`main.cpp`: single pass, `--windows`, `--ref-hashes`), `check_windows.py`, the build |
| [`ARM_A53/`](ARM_A53/README.md) | the measured A53 baseline (`dip_s10.hpp`, app `dip-s10`) |
| [`Jetson/`](Jetson/README.md) | no port: why the v1.2 GPU ports are not comparable |

What stayed in `examples/`: in the private fork, nothing of DIP: its `examples/descriptor_in_pixel/` moved here
completely on 25 October 2026 (the program to `cereals/`, the references to `reference/`). This repository keeps its
own `examples/descriptor_in_pixel/`: the 48 × 48 DIP program of the 30 September 2026 release, which that release's
tools still build ([`../../examples/descriptor_in_pixel/README.md`](../../examples/descriptor_in_pixel/README.md)); it
is not the measured v1 program. Some things still name the old path and are not
rewritten:
- the board sessions' frozen scripts (`results/{lv1,v1_ports}_board_20261024/harness/build_*.sh`, `dip_windows.cpp`),
  which record what ran at their commits;
- the documentation of the superseded baselines (`examples/baselines/README.md`), which describes the state before
  the move.

The host runtime stays in `hardware/` ([`../common/cereals_runtime/README.md`](../common/cereals_runtime/README.md)).

## Identity of the move

Before is a `git archive` of `dbed1560` (`examples/descriptor_in_pixel`, `software/`); after is commit `d703d36e`.
Scripts and outputs are in `build/software_dip_identity/` (`SUMMARY.txt`, `tool/`).

- **Cereals: the measured code is unchanged, byte for byte.** Every host-simulator build is byte-identical before
  and after, and so is the aarch64 board binary: 27 binaries and their 30 objects. The builds cover the 8 settings
  × {48 × 48 legacy, 60 × 60 io-boost, 60 × 60 legacy} and the two RS = 63 at R = 3 checks. The edits were include
  paths and comments only.
- **Cereals: the runs agree file for file.** Every case of the 25 October clean-up's DIP set, plus the windows mode
  and the NumPy checks: 196 files, with an API tracer on every driver
  call. All 196 files are identical: every kernel word and IMEM slot, every command-list byte, every DMA payload
  hash, the output planes, the cost-model lines (`CYCLES` / `STAGES` / `OVERLAP`), the windows mode and its
  reference hashes, and `reference.py check` of each tree.
- **A53: outputs identical, machine code changed.** 17 of 17 job pairs are byte-identical: x86 and qemu-aarch64, 1
  and 4 threads, with the C++ reference in lock step. The machine code differs by member offsets only in the timed
  body; the unused XorShift was removed. Details: [`ARM_A53/README.md`](ARM_A53/README.md#identity-of-the-move-and-the-polish).
- **`make check`** passes for this folder's Cereals program and for the `ARM_A53` folders of all five workloads.
  The A53 folders were re-checked because the shared harness's include path changed.

## Reproduce

From the repository root, with `build/data` in place ([`../common/data/DRONE.md`](../common/data/DRONE.md)):

```bash
make -C software/dip/cereals          # host simulators (48 x 48, 60 x 60 io-boost and legacy), board binary, aarch64 check build
make -C software/dip/cereals check    # 240 synthetic, the windows mode, the 834-frame drone clip (82073c00...), 144 regression
make -C software/dip/ARM_A53            # A53 binaries (x86_64 and the static KV260 one)
make -C software/dip/ARM_A53 check      # every bundle at 1 and 4 threads; the 240 drone clip under qemu-aarch64
```

Board runs: [`cereals/README.md`](cereals/README.md#board-kv260-cereals-v1-image) (Cereals: `board-iob60`,
`--windows ... 30 5`, `check_windows.py`) and [`../common/a53_harness/README.md`](../common/a53_harness/README.md)
(A53: `run_v1.sh PL_EMPTY=1`). Follow `docs/board_care.md`.
