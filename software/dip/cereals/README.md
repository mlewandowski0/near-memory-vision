# Descriptor-In-Pixel (DIP) on Cereals v1: S10 at 240 × 240 on the 60 × 60 array

> The measured Cereals program (moved from `examples/descriptor_in_pixel/` on 25 October 2026). The task, the
> contract on every platform and the results: [`../README.md`](../README.md). The host runtime it builds against stays
> in `hardware/`: [`../../common/cereals_runtime/README.md`](../../common/cereals_runtime/README.md).

Descriptor-In-Pixel (Bose, Chen and Dudek, CVPR 2025) tracks point features entirely inside the pixel array. Every
feature carries an 8-bit binary descriptor; each frame it moves to the best response of that descriptor near its old
position, and new features are born at isolated response maxima. This directory runs the tracker on a grayscale clip,
checks every frame against two independent references, and holds the program the board measured.

**The reported configuration** is setting **S10** (the one that follows the authors' released code,
lauriebose/DIP-shared) at **n = 240** on the **60 × 60** iob60 / cereals-v1 array (R = 4: 4 × 4 pixels per PE),
on the **io-boost** I/O path, built with `make board-iob60`. Everything else here (other settings, R = 1 / 3, the
48 × 48 array, the legacy I/O path) is a regression or cross-check.

## What it computes

Per frame, for an n × n `uint8` image (S10):

1. **Search code.** Every cell without a feature takes the frame's search code s, the next value of the official +1
   counter (mapped to our ray order, `ctr_code` in `main.cpp`). Each feature's descriptor is then laid out over its
   11 × 11 patch (a radius-5 dilation; a cell keeps the descriptor of the feature it was reached from).
2. **Response.** The image is blurred with [1,4,6,4,1]/16 along each axis (four two-tap passes, floored). MAP(p) =
   Σᵢ ±(I(p) − I(p + rayᵢ)) over the 8 radius-3 rays, + where bit i of the laid-out descriptor is set.
3. **Isolation.** ISO = MAP − the maximum of MAP over the official 16-point radius-3 ring.
4. **Tracking.** Each feature climbs a 1-px hill on the objective 4·ISO + hyst·F (−4096 outside the 6-px border) for
   two rounds of W, E, N, S strict moves; it survives while ISO ≥ −10 (kthr) inside the border at its new cell.
5. **Birth.** A cell becomes a feature if ISO ≥ 31, it is a 5 × 5 maximum of the border-masked map, it lies inside the
   border, and it is at least 9 px (Chebyshev) from every feature of the frame start. A newborn keeps s as its
   descriptor.

**Output of one frame:** the feature positions, i.e. the n × n feature plane F (0/1), delivered as sparse feature
records (Contract, below). The descriptors are tracker state: they stay on the array from frame to frame and are not
delivered.

**References** (in [`../reference/`](../reference/)). `reference.py` is the NumPy specification (NumPy only; `synth`, `expect`, `check`). `reference.hpp`
is an independent C++ reference written from that specification: scalar loops over whole planes, sharing no code
with the kernel generators or the driver. Every run checks every frame against `reference.hpp`; `reference.py check`
is the second, separate check.

**Inputs.** `build/data/drone_240` (834 frames, rendered at 833⅓ fps) and `build/data/drone_180` (625 frames at 625
fps) are re-renders of the 144-px drone sequence (500 fps) with the frame rate scaled with the size, so the image
motion in pixels per frame is unchanged (`build/data/README.md`). The synthetic clips come from `reference.py synth`
(seed 2026).

## Contract

| | |
|---|---|
| Input | `frames.u8`: frames × n × n `uint8`, n = 240 (n = 60 and 180 also run on the 60 × 60 array; 48, 144, 192 on 48 × 48) |
| **Output (one per frame)** | **the feature positions only**: the n × n feature plane F (0/1), leaving the array as sparse feature records (one 32-bit record {flags ≪ 16 \| PE index} per PE with a feature in any of its regions) and decoded by the host into the plane; written to `<out_stem>.u8`, n² bytes per frame |
| Not an output | the descriptors: tracker state that stays on chip. Their readback (16 dense frames per frame) exists only for checking against the references, runs outside the timed interval, and is written to `<out_stem>-descriptors.u8` (meaningful where F = 1) |
| Operands | `thr_init thr_track thr_iso hyst sseq start kthr`, all seven or none (then the setting's row) |
| Program | S10, RS 63, 1,008 planes; 74 cached kernels, 1,774 / 8,064 IMEM words + the 25-word search-code kernel rewritten in its fixed slot every frame; one command list per frame |

This output definition is the designer's decision on audit finding 9
(`research/paper/cereals_v1_2026_10/studies/2026-10-25_evaluation_audit.md`); the GPU protocol uses the same one.

## Array mapping (S10, n = 240, R = 4)

Virtual patching: PE (y, x) holds the 4 × 4 pixel block at (4y.., 4x..); **region r** of the PE holds pixel
(r / 4, r % 4) of the block, so each region is a 60 × 60 polyphase sub-image frame[(r/4)::4, (r%4)::4]. A region has
**RS = 63** planes (`kernels_rs63.hpp`); 16 × 63 = 1,008 of the 1,024 planes. Every kernel applies its operation to
all 16 regions with one REPEAT (stride 63); a shift by |d| ≤ 4 pixels is, per region, a MOV inside the PE or one
NEWS hop from the neighbouring PE.

| Planes | Contents (live from → to) |
|---|---|
| 0–12 | layout temporaries M, T0, T1, NF (frame start → layout end); then MAP, the response: 12 bits + sign plane (`k_response` → `k_detect`) |
| 13–51 | one transient block, reused stage by stage: response I (8 + zero ninth plane), Q, P → isolation ANN / ISO, MXI, SCI, GT, CGATE → tracking TRK, SC16, G, PARK, CTRK, LMT temporaries → detection MX, SC, NEWP |
| 52 | X1: the birth exclusion (laid-out patches dilated by 3 more) |
| 53–60 | DESC, the descriptor (persistent) |
| 61 | F, the feature plane (persistent) |
| 62 | BM, the border mask (persistent, loaded once) |

The kernel-by-kernel map with exact offsets, widths and the reason each width is exact is in the header and the kernel
comments of `kernels_rs63.hpp`; the derivation (peak 63 live planes, in `k_isomax`) is
`research/paper/cereals_v1_2026_10/studies/2026-10-24_dip_plane_lifetimes.md`. In short: the response is at most
8 × 255 = 2,040 in magnitude (12 bits + sign), ISO at most 4,080 (13), and the tracking objective is kept as the
order-equivalent TRK'' = 2·(ISO + (hyst≫2)·F − 1024·!BM) + [hyst & 3 ≠ 0]·F in 16 planes. The build sets
`-DCEREALS_GAP_PLANE=1023` because the driver's default hazard-gap plane 999 lies inside region 15.

### Kernels of one frame, in list order, with their cost

Host-simulator cost model at the iob60 configuration (the `STAGES` line, 25 Oct 2026):

| Stage | Kernels | Cycles |
|---|---|--:|
| input | 16 × `k_ldg` (8 planes of region r from the fetched frame slot) | 1,584 |
| layout | `k_start`, `k_sdesc` (uploaded each frame), 20 layout-dilation steps, `k_m2_init`, 12 exclusion steps | 5,857 |
| response | `k_blur`, `k_response` | 10,390 |
| isolation | `k_isomax`, `k_gate` | 9,761 |
| tracking | `k_trk`, `k_lmt_flags`, `k_lmt`, `k_track` | 4,185 |
| detection | `k_mask_map`, `k_max`, `k_detect` | 6,584 |
| end + readback | `k_end`, 2 × `k_stg_f` | 509 |
| **array, 65 launches** | | **38,870** (194.4 µs at 200 MHz) |
| descriptor readback (checking only) | 16 × `k_stg_desc` | 3,760 |

74 cached kernels, 1,774 / 8,064 IMEM words (+ the 25-word search-code kernel rewritten in its fixed slot every
frame). Cost switches: 39,838 without the pipelined WEST, 38,886 with `CEREALS_SIM_ISSUE_REG=1`; the legacy path at
240 (whole dilation kernels instead of 33 step kernels): 38,780. The cost model's issue costs were calibrated against
cocotb RTL runs of production kernels on the 48 × 48 RTL (`tests/rtl/test_kernel_timing.py`); no DIP kernel has been
replayed on the 60 × 60 RTL. These counts are 436 cycles above the 38,434 the 24 October README gave: commit
505f11f1, after the port, changed the simulator's cost model (LDG / STG costs follow the array size, the iob60 WEST
as `timing.py`; +256 in the 16 LDGs, +180 elsewhere). The program is unchanged.

## The command list of one frame (io-boost path)

One list per frame, 84 commands = 16 FETCH.CHIP, 65 LAUNCH, 2 UNLOAD.DRAM, END (`dip_iob::Path::build_frame_list`):

```
FETCH r0, r1, r2                       fill the three frame slots of the fetch engine
LAUNCH k_start, k_sdesc                k_sdesc = this frame's search code, uploaded into its fixed IMEM slot
for r = 0..15:  LAUNCH ~2 layout items; LAUNCH k_ldg[r]; FETCH r+3 (while r+3 < 16)
                (layout items in order: the 20 layout-dilation steps, k_m2_init, the 12 exclusion steps)
LAUNCH k_blur, k_response, k_isomax, k_gate, k_trk, k_lmt_flags, k_lmt, k_track, k_mask_map, k_max, k_detect, k_end
LAUNCH k_stg_f[0]; UNLOAD sparse; LAUNCH k_stg_f[1]; UNLOAD sparse, last; END
```

FETCH.CHIP of region r reads the raw 240 × 240 frame in the URAM store at base (r/4)·240 + r%4, row stride 960, SX 4
(306 fetch-engine cycles per 60 × 60 slot, RTL and board). The layout stage does not touch the image planes, so it is
split into its dilation steps and interleaved with the input LDGs: the fetch engine fills a slot while the array runs
about two steps. In the overlap model (`OVERLAP` line) the last fetch completes at cycle 7,078 and the last LDG ends at
7,441; no array cycle waits for input.

The **sparse readback**: each `k_stg_f` puts F of 8 regions in the 8 bits of one byte per PE; the sparse UNLOAD.DRAM
sends one 32-bit record {flags ≪ 16 | PE index} per PE with a non-zero byte, a terminator and padding to 16 bytes
(≤ 28,832 B; on drone_240 1,663 B per frame on average). The host decodes the records into the 240 × 240 plane
(`records_to_map`). Store layout (512 KB): input buffers at 0 and 64 KB, border mask at 128 KB, lists at 192–232 KB.

## What is timed

The board figure is the **median time per output in a continuous stream** of the windows mode (`--windows`): the
tracker processes the clip cyclically, and each frame t is timed from before `rx_arm` to the feature plane decoded in
host memory (`dip_iob::Path::frame` + `records_to_map`):

| Inside the timed interval | Outside |
|---|---|
| `rx_arm` of the output DMA | placing frame t + 1 in its TX slot (the "sensor" writing DRAM), before the timer |
| the store DMA (LOAD.DRAM) of **frame t + 1**, overlapping frame t's list, and the wait for it | the descriptor readback (checking only; not run in the windows mode) |
| the 25-word search-code upload over AXI-Lite | the window check (the records' hash; since 25 Oct 2026 also the decoded plane's) and bookkeeping |
| frame t's command list: input FETCH.CHIP + LDG, compute, STG, sparse UNLOAD.DRAM | the reference checks |
| the output receive (including the cache invalidate of the RX buffer) | the init list at the start of every window |
| the sparse decode into the 240 × 240 0/1 plane (memset + set) | |

Consequences a reader should know:

- **Output definition.** The timed interval ends when the frame's output, the feature positions (the decoded feature
  plane), is in host memory. The descriptors are tracker state that stays on chip and is not delivered; their
  readback exists only for checking, is outside the timed interval and would add ≈ 240 µs per frame on the board (16
  dense frames; the `TIMED` line's "descriptor readback 240.1 us extra, not counted").
- **Steady-state period, not single-frame latency.** Frame t's interval carries frame t + 1's input DMA (57,600 B,
  ≈ 19 µs at 3.0 GB/s, overlapping the list); the first frame's input DMA is before the loop.
- **Untimed gap.** Between two timed frames the host stages the next frame and hashes the records (since 25 October
  2026 also the decoded plane; "How correctness is checked"): 39.8 µs per frame
  on the board, so the sustained rate is 0.277 ms per frame (541,590 frames in 5 × 30 s) against the 0.2342 ms median
  (`research/paper/cereals_v1_2026_10/studies/2026-10-25_evaluation_audit.md`, finding 10). The energy windows include
  that untimed host work.

The single-pass mode prints the same interval as `TIMED` (mean per frame, split into list and decode).

## How correctness is checked

- **Single pass** (default mode, host simulator and board): after the clip, every frame's feature plane, the
  descriptor at every feature, and a canonical SHA-256 (per frame the n² feature bytes, then the n² descriptors with
  feature-free cells zeroed) against `reference.hpp`: `REFERENCE PASS`. Then `reference.py check` against the NumPy
  expectation (0 feature and 0 descriptor mismatches). The reference runs after the clip, not between frames, so it
  does not disturb the host caches of the timed loop.
- **Windows mode** (board timing): every timed frame is reduced, outside the timed span, to an order-independent hash
  (count, Σ splitmix64(pixel index)) written to `hashes.csv`; `--ref-hashes` writes the same hashes from
  `reference.hpp` for the same cyclic sequence, and `check_windows.py` compares every frame of every window. What the
  hash covers, precisely:
  - **In the board sessions of 24–25 October 2026** (session tool `harness/dip_windows.cpp`): the hash was computed
    from the **sparse records** in the RX buffer, walking them with the decode's own index rule. The decoded n × n
    plane that `records_to_map` writes inside the timed span (the timed output) was not itself hashed: those sessions
    check the records the plane is decoded from (and that the decode accepted them as well formed), not the plane.
  - **From 25 October 2026 (this tree, after those sessions):** the decoded plane is hashed as well (`plane_hash`:
    every non-zero byte of the n × n plane, zero 8-byte words skipped) and must give exactly the records' hash, or the
    run stops (exit 8); `hashes.csv` is unchanged, so `check_windows.py` against `--ref-hashes` now covers the timed
    output itself. The extra scan is untimed (between timed frames, like the record hash), so the per-frame time is
    unchanged; it lengthens the untimed gap below by the scan of 57,600 mostly-zero bytes, which the sustained rate
    and the energy windows include. Host simulator (`build/audit_fixes_20261025/dip/` in the private fork's untracked `build/`): the 834-frame
    drone clip, 2 windows, 0 mismatches against `--ref-hashes`; `hashes.csv` byte-identical to the build before the
    change; a deliberately corrupted plane (one flipped pixel) stops the run at frame 0.

  The host-simulator windows hashes of the 834 drone frames equal the reference's, and the reference hashes equal the
  first 3,000 rows of the board session's `dip_ref220k.csv`.

## Files

| File | Role |
|---|---|
| `main.cpp` | host program: kernel cache, legacy and io-boost I/O paths, the three modes (single pass, `--windows`, `--ref-hashes`), the reference check, the host-simulator stage breakdown and overlap model |
| `kernels_rs63.hpp` | the measured program: S10's 63-plane generator (R = 4), with the plane map and per-kernel formulas and widths |
| `kernels.hpp` | the settings table, the geometry constants and step order, and the 110-plane generator (R = 1, 3; every setting) |
| `../reference/reference.hpp` | independent C++ reference, written from the NumPy specification |
| `../reference/reference.py` | independent NumPy specification; `synth`, `expect`, `check` |
| `check_windows.py` | windows-mode hashes against `--ref-hashes` |
| `Makefile` | `simulator` (48 × 48), `simulator-iob60` (60 × 60, io-boost), `simulator-ppa10` (60 × 60, legacy), `board-iob60` (KV260), `cross-iob60` (workstation aarch64 build check), `test`, `test-iob60`, `test-windows` |

Driver and instruction encoding: `hardware/fpga/host` (`CEREALS_PPA` sets the array side); io-boost API:
`hardware/fpga/linux/io_boost.hpp`; board transport: `hardware/fpga/linux/linux_xilinx_compat.cpp`.

### Two plane layouts, settings and I/O paths

| Layout | File | Planes per pixel | Used for |
|---|---|--:|---|
| re-laid out | `kernels_rs63.hpp` (`rs63::Gen63`) | 63 | R = 4, **S10 only** (the measurement); `-DDIP_RS63_AT_R3=1` also runs it at R = 3 on the legacy path (a check) |
| original | `kernels.hpp` (`Gen`) | 110 | R = 1 and R = 3, every setting |

16 × 110 planes do not fit, so any other setting is refused at R = 4. The settings table (`SETTING=<name>`;
`reference.py`'s `PRESETS` is the same table) holds the official-diff study's variants: `s10` (default), `ctrl`
(the earlier steered tracker `dipmotion_h96`), `a10p`, `a3`, `best`, and the recalibrated S10 variants `s8`, `s9`,
`t4`. Their evidence is the main repository's (48 × 48, 144 × 144); on cereals-v1 they are host-simulator
regressions at 144 and 180. The seven run-time operands `thr_init thr_track thr_iso hyst sseq start kthr` default to
the setting's row; immediates are 10-bit and zero-extended, so operands are range-checked and negative ones emitted as
ADDs.

I/O paths: **io-boost** (`-DDIP_IOB`, iob60 image) as above. **Legacy** (default): per frame 16 tiled DMA frames +
LDG kernels, the kernels one by one, 2 STG + DMA frames; it is the 48 × 48 regression path and, at 60 × 60, a
cross-check of the io-boost outputs.

## Reproduce

From the repository root, with `build/data` in place:

```bash
make -C software/dip/cereals                   # the host simulators and the board binary (+ aarch64 cross build)
make -C software/dip/cereals check             # test-iob60, test-windows, test-drone240, test (all below)
make -C software/dip/cereals test              # 144 x 144, 48 x 48 host simulator (R = 3 regression)
make -C software/dip/cereals test-iob60        # 240 x 240, 60 x 60 host simulator, io-boost path
make -C software/dip/cereals test-windows      # the windows mode on the host simulator, hash check
make -C software/dip/cereals test SETTING=ctrl
```

The drone clip at 240 (834 frames):

```bash
D=build/descriptor_in_pixel; P=.venv/bin/python; E=software/dip/cereals; R=software/dip/reference
make -C $E simulator-iob60
CEREALS_SIM_STRICT=1 CEREALS_SIM_LDG_HAZARD=1 CEREALS_SIM_WEST_PIPELINE=1 \
  $D/descriptor_in_pixel_iob60_sim_s10 build/data/drone_240/frames.u8 240 834 $D/test/iob_drone240
$P $R/reference.py expect build/data/drone_240/frames.u8 240 834 $D/test/exp_drone240
$P $R/reference.py check $D/test/iob_drone240 $D/test/exp_drone240 240 834
```

The binary prints `[KC]`, `[DIP]`, `[IOB]` (list and buffer layout), `CYCLES`, `STAGES`, `OVERLAP` and `REFERENCE`.

### Board (KV260, cereals-v1 image)

Follow `docs/board_care.md` and run the health check before and after. Build on the board after
`make module-200mhz` in `hardware/fpga/linux` and loading the image, with the module's TX buffer ≥ 128 KB and RX
buffer ≥ 64 KB (the sessions used 16 MiB / 2 MiB):

```bash
make -C software/dip/cereals board-iob60           # -DCEREALS_LINUX, PPA 10, io-boost, final2 transport
B=build/descriptor_in_pixel/descriptor_in_pixel_iob60_s10
sudo -n $B data/drone_240/frames.u8 240 834 out/drone240                     # correctness + TIMED
sudo -n $B --windows data/drone_240/frames.u8 240 834 30 5 out/dipw           # 5 x 30 s windows
$B --ref-hashes data/drone_240/frames.u8 240 834 220000 ref.csv              # any host
python software/dip/cereals/check_windows.py out/dipw/hashes.csv ref.csv
```

`board-iob60` uses the "final2" transport switches of `linux_xilinx_compat.cpp` (opt-in, default off for every
other program): `CEREALS_LITE_BARRIERS` (no barriers on the accelerator registers) and `CEREALS_DMA_LEAN` (DMA
control / address registers written only when they change).

### Evidence

| Session | Image | Result |
|---|---|---|
| `research/paper/cereals_v1_2026_10/results/lv1_board_20261024/` | cereals-v1 (`cereals_lv1_200mhz`), 200 MHz | **0.2342 ms** per frame (median of 5 × 30 s windows, 541,590 frames, every one hash-checked: 0 mismatches); 1.565 mJ per frame, 0.384 mJ above idle; single pass `REFERENCE PASS`, canonical SHA-256 `82073c00…a5dfa7f1f7` (= host simulator), `TIMED` 239.4 µs = list 214.0 + decode 25.4 µs |
| `research/paper/cereals_v1_2026_10/results/v1_ports_board_20261024/` | iob60 (`cereals_iob60_200mhz`), 200 MHz | 0.2342 ms; 1.627 mJ, 0.446 mJ above idle; the same checks |
| `research/paper/cereals_v1_2026_10/results/v1_cpu_board_20261024/` | 4 × Cortex-A53, 1.333 GHz | 1.483 ms per frame (4 threads, OMP ACTIVE), the same canonical SHA-256 |

Both board sessions ran the windows mode as the session tool `harness/dip_windows.cpp`, which included this
`main.cpp` (fe458b61) unchanged; `--windows` and `--ref-hashes` are that tool moved into `main.cpp` on 25 Oct 2026
with the same calls in the same order (checked on the host simulator: identical driver-call traces, `timing.csv`,
`hashes.csv` and log). The binaries the sessions ran are recorded in each session's `logs/binaries.sha256`; a
rebuild from this source is not byte-identical to them (source lines moved), but it generates the same programs,
lists and outputs.

### Host-simulator results (25 Oct 2026)

`REFERENCE PASS` and `reference.py check` 0 / 0 for every row:

| Run | Array | Path | Frames | Features / frame | Canonical SHA-256 |
|---|---|---|--:|--:|---|
| drone_240 | 60 × 60 | io-boost | 834 | 410.8 | `82073c00…a5dfa7f1f7` |
| synthetic 240 | 60 × 60 | io-boost and legacy | 60 | 259.0 | `038db1c7…f7e547b2` |
| drone_180 (RS 110) | 60 × 60 | io-boost | 625 | 219.4 | `8341a35f…413a3655` |
| synthetic 180 (RS 110) | 60 × 60 | io-boost | 60 | 144.1 | `4d942a0d…6f089434` |
| synthetic 144 (regression) | 48 × 48 | legacy | 60 | 88.3 | `fa53e203…0fe520e9` |
| synthetic 192 (RS 63) | 48 × 48 | legacy | 20 | 155.2 | – |
| `ctrl` at 144 / 180 | 48 × 48 / 60 × 60 | legacy / io-boost | 60 | 38.1 / 58.3 | `b20e13ad…` (144) |

Operand sweep at 240 on the drone clip (30 frames each, all PASS): hyst 7, 96, 1023; thr_iso 0 with kthr −1000;
thr_iso 40 with kthr 1000; the XorShift search code (sseq 0).
