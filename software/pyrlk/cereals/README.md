# PyrLK (`lkpyr`) on Cereals v1: 180 × 180 in, 60 × 60 flow field out

The measured Cereals program. The task, the contract on every platform, the results and the comparison are in
[`../README.md`](../README.md); the references are in [`../reference/`](../reference/). This page is the program:
what it computes on the array, how the array is mapped, what each kernel costs, the command list, the timed interval
and how to rebuild and check it. Moved here from `examples/optical_flow/` on 25 October 2026 (`git mv`; generated
programs, command lists and outputs byte-identical, [`../README.md`](../README.md#identity-of-the-move)).

`lkpyr` is the pyramidal Lucas–Kanade program of Tables II / V, unchanged in algorithm and contract, built for the
iob60 / cereals-v1 image (60 × 60 PEs, `-DCEREALS_PPA=10`) with the bit-exact iob3 rewrite of nine kernels
(`lk_rewrite.hpp`). Every kernel is geometry-independent, so the same sources build the 48 × 48 / 144 × 144 program
(`-DCEREALS_PPA=8`) as a regression.

**The reported configuration**: stream mode (one new frame per output), 180 × 180 frames on the **60 × 60** array,
**io-boost** I/O path (one command list per output), the rewrite kernels, built with `make board60`, timed by the
bench mode (`<bundle_dir> <out_dir> <seconds> <windows>`). It ran on the KV260 on 24 October 2026 (Evidence, below).

## What it computes

- **Input:** consecutive 180 × 180 `uint8` frames. Stream unit u is the pair (u, u + 1); pairs mode (two frames per
  unit) is also supported.
- **Output of one unit:** one flow vector per PE, i.e. per 3 × 3-pixel block: a 60 × 60 field of two 12-bit Q.7
  values, u = Fu / 128 − 16 px, v = Fv / 128 − 16 px, range [−16, 16) px. `out_NNNNN.u8` holds the 3,600 records as
  two little-endian `uint16` (Fu, Fv), row-major.
- **Algorithm** (`kernels.hpp`, stages c1–f4 in its header): two coarse LK levels on the PE grid (level 2 with taps 3
  PEs apart from 9 × 9-pixel units; level 1 with two solves after a per-PE integer shift K1 ∈ [−6, 6] PEs), then two
  block-LK iterations on the full frames after a per-block shift K ∈ [−4, 4] blocks (±12 px) and a quarter-pixel
  warp; each LK solve is a 5-sum window (Σix², Σiy², Σixiy, Σixit, Σiyit), block floating point to 12 bits, the 2 × 2
  solve and a Q.7 division clipped to one unit; medians and binomial smoothing between the stages. The gather ranges
  are the 48 × 48 program's (the same ranges in PEs and blocks).
- **References** (in [`../reference/`](../reference/)). `reference.py` is the independent NumPy specification
  (integer arithmetic mirroring the program step for step, written separately from the C++ code; `synth`, `expect`,
  `stream`, `check`; `--size 144 | 180`). `lkpyr_reference.hpp` is a bit-exact scalar C++ reference (plain loops
  over arrays; it shares no code with the generators), which the runner checks every unit against. `accuracy.py`
  measures the endpoint error against the drone simulator's ground truth.
- **Inputs.** `build/data/drone_180` (625 frames = 624 units) is a re-render of the 144-px drone sequence
  (`build/data/drone_144`, 500 fps) at 180 px and 625 fps, so the image motion in pixels per frame is unchanged
  ([`../../common/data/DRONE.md`](../../common/data/DRONE.md)); the accuracy in [`../README.md`](../README.md)
  shows the two pose the same task. Synthetic pairs come from `reference.py synth`.

## Array mapping (R = 3)

Virtual patching with R = 3: PE (y, x) holds the 3 × 3 pixel block at (3y.., 3x..); **region r** = pixel
(r / 3, r % 3) of the block, RS = 111 planes per region, 9 × 111 = 999 of the 1,024 planes (`lk_kernels.hpp`).
Per-pixel quantities live at region-relative planes in every region; per-PE quantities (one per PE: the coarse levels,
the LK sums, the field) live at absolute planes inside one region's free chunk.

| Region-relative planes | Per pixel (every region) | Per-PE fields placed here (absolute, in region r's copy) |
|---|---|---|
| 0–7, 8–15 | A (`F_S0`, the older frame), B (`F_S1`, the newer frame) | – |
| 16–60, "chunk A" `CA(r)` | fine warp codes `F_KY`, `F_KX`, `F_WX`, `F_WY` and y-stage gathers `F_X0`, `F_X1` (16–41); the y-shifted B during the block shift (16–23) | the five 26-plane LK sums `SUMP(0..4)` = `CA(0..4)`, then DET, NUMU, NUMV; gradient, product, division and smoothing temporaries; the quotients `QU_`, `QV_` (`CA(8)`) |
| 61–70 | `F_BW4`: 4 × the warped B (10 planes) | – |
| 71–80, `Q(r)` | `F_BS`: B shifted per block (71–78, fine level) | coarse images A1 `Q(1)`, B1 `Q(2)`, A2 `Q(3)`, B2 `Q(4)`, 2 × warped B `Q(7)`, the K1-shifted B1 `Q(0)` (coarse levels) |
| 81–110, "chunk B" `CB(r)` / `PB(r)` | – | the normalised sums `SXX_ … SYT_` (`CB(0..2)`), the field **FU_, FV_** + edge flags (`PB(3)`, persistent through the unit), K + 4 per axis, the gradients IX / IY / IT (`CB(7)`), upsample rows, accumulators |

The exact offsets, widths and value bounds are in `lk_kernels.hpp` and `kernels.hpp` (each field with its width and
the static_asserts that keep the fields apart) and in the kernel comments of `lk_rewrite.hpp`.

### Kernels of one unit, by stage, with their cost

The stream unit's list launches 157 kernels (69 distinct, 6,901 / 8,128 IMEM words). Array cycles per unit from
`cycles.py` (`cereals.timing.model_words` at the iob60 configuration: issue register, pipelined WEST, LDG tile burst,
no MOV gaps, 10 patches per side). **Verilator: the model equals the RTL on all 60 distinct programs** (97,088 =
97,088 cycles per field at PPA 10; 96,800 = 96,800 at PPA 8). A queue seam of one cycle per launch is added.

| Stage | Kernels (launches) | 60 × 60, rewrite | % | 60 × 60, deployed kernels | 48 × 48, rewrite |
|---|---|--:|--:|--:|--:|
| products | fine `fprod` ×2, coarse `cprod` ×3, `lkinit` ×2 (7) | 18,544 | 19.1 | 40,879 | 18,544 |
| warps and gathers | `warpx`, `warpy`, `cwarp1`, `kladder`, `kshift` (9) | 20,439 | 21.1 | 21,663 | 20,439 |
| smoothing | `sshift` ×42, `sblend` ×42, medians ×3 (87) | 18,449 | 19.0 | 19,625 | 18,449 |
| solve | `solve` ×5 (5) | 7,065 | 7.3 | 14,420 | 7,065 |
| window sums | `box` ×5 (5) | 11,835 | 12.2 | 11,835 | 11,835 |
| split | upsample, residual codes (2) | 7,918 | 8.2 | 9,726 | 7,918 |
| divisions | `divu`, `divv` (10) | 2,900 | 3.0 | 9,380 | 2,900 |
| norm | block floating point (5) | 4,670 | 4.8 | 4,670 | 4,670 |
| field updates and hand-overs | (7) | 2,561 | 2.6 | 2,561 | 2,561 |
| images, edges, level-2 presmooth | (6) | 886 | 0.9 | 886 | 886 |
| input and output | `shift`, 9 LDG; `zero24`, 3 STG (14) | 1,821 | 1.9 | 1,821 | 1,533 |
| **array** | 157 | **97,088** | 100 | 137,466 | 96,800 |
| **+ queue seams** | | **97,245** | | 137,623 | 96,957 |

Only LDG, STG and their capture fences depend on the array size (+288 cycles at 60 × 60). The rewrite saves 40,378
cycles (−29.3 %) at 60 × 60. The host simulator's own cost model (a separate, older model) gives 96,992 cycles for the
first unit (`HOSTSIM MODEL` line); the figure to quote is `cycles.py`'s, which the RTL confirms.

**List timeline** (`cycles.py`; an estimate: store DMA rate 3.0 GB/s and the fetch engine's 306 cycles per 60 × 60 SX 3
region measured, unload at 16 B/cycle assumed, 3 frame slots): the array waits 4,021 cycles for input (the first FETCH
waits for the whole 32,416-byte frame, ≈ 2,161 cycles of store DMA), STGs wait 450 for unloads, the last unload adds
225: **101,941 cycles = 509.7 µs at 200 MHz** (array alone 486.2 µs).

### The original program and the rewrite

`kernels.hpp` and `lk_kernels.hpp` are the deployed lkpyr program; their versions of nine kernels are named
`build_*_base`. `lk_rewrite.hpp` (copied word for word from `cereals-io-boost/tools/profiling/iob3_pyrlk_variants.cpp`,
`cereals-io-boost/build/profiling-iob3/REPORT.md`, Table 8b, levers 1 + 2 + 3) computes the same values in the same
planes with two instructions of the iob3 / iob60 / cereals-v1 images: the XOP prefix (narrow zero- or sign-extended
source operand, three-address write) and DIVSTEP (one non-restoring division step). Its last block maps the names
`main.cpp` calls to the rewrite: products (`fprod`, `cprod`: offset adds at the contract widths instead of a generic
multiplier), `solve`, the divisions (`divu` / `divv`: 7 DIVSTEPs), `sblend`, `split` and `warpx`. `-DLKPYR_BASELINE`
maps them back to the deployed kernels (the "deployed kernels" column above; the outputs are byte-identical).

## The command list of one unit (io-boost path, stream)

The list is not hand-written: `main_iob.cpp` replays `main.cpp`'s `run_unit` once with the driver calls recorded and
translates them, so it carries the legacy unit's exact kernel sequence. 170 commands = 9 FETCH.CHIP, 157 LAUNCH, 3
UNLOAD.DRAM, END:

```
LAUNCH shift                                  B -> A on the array (stream: the previous frame stays on chip)
for r = 0..8:  FETCH region r of the new frame (base (r/3)*180 + r%3, row stride 540, SX 3, waits for the whole
               frame); LAUNCH ldg[B][r]       8 planes of region r
LAUNCH edges, block, l2img, pre2, smoothing, ..., ffield, smoothing, zero24     144 launches (run_unit, stages c1..f4)
for k = 0..2:  LAUNCH stg[k]; UNLOAD dense 3,600 B (byte k of the 24-bit field of every PE; the last flagged last)
END
```

Store layout: the unit's new frame at [0, 32,416) (the frame padded to whole 32-byte words; pairs: A then B), the
lists at 256 KB (stream), 264 KB (pairs), 272 KB (prime: the first frame of a pass into B).

## What is timed

The board figure is the **median time per output in a continuous stream** of the bench mode: the runner cycles over
the 624 units for 30 s per window, and each unit is timed by `run_unit_iob`:

| Inside the timed interval | Outside |
|---|---|
| `rx_arm` of the output DMA | placing the unit's new frame in the TX buffer (a copy: the 20 MB clip does not fit the 16 MB buffer), before the timer |
| the store DMA (LOAD.DRAM) of the unit's **own** new frame, 32,416 B | the comparison of the output with the NumPy expectation |
| the command list: FETCH.CHIP + LDG, the 144 compute launches, STG + UNLOAD.DRAM | the sample bookkeeping |
| the output receive, 10,800 B (including the cache invalidate of the RX buffer) and the store-DMA wait | the untimed prime (the first frame of each pass into B on the array), once per 624 units |
| the host unpack of the three bytes per PE into (Fu, Fv) `uint16` records (NEON on aarch64) | the verification pass before the windows |

So the interval is the latency from "the new frame is in DRAM" to "the field is in DRAM" for one stream unit; the
previous frame is already on the array (the stream design: `shift` moves it from B to A). Between two timed units
the host copies the next frame and checks the output: 22.9 µs per unit on the board, so the sustained rate is 0.553
ms per field (271,240 fields in 5 × 30 s) against the 0.5286 ms median
(`research/paper/cereals_v1_2026_10/studies/2026-10-25_evaluation_audit.md`, finding 10). The energy windows include
that untimed host work. `timing.csv` columns: `kernel_ns` = `rx_arm` … store-DMA wait, `readback_ns` = the unpack,
`load_ns` = 0 (the store DMA overlaps the list).

## How correctness is checked

- **Bench mode** (board timing): an untimed verification pass compares every unit with `expected_stream.bin`
  (`reference.py stream`) and with `lkpyr_ref::reference_lkpyr`; then every output of every timed window is compared with
  the expectation after its end time stamp, and every receive's length is checked (`correctness.json`,
  `PASS: … 0 mismatching units/receives`).
- **File mode**: every unit against `lkpyr_ref::reference_lkpyr`, and `out_NNNNN.u8` for `reference.py check` (byte
  comparison with the NumPy expectation) and `accuracy.py`.

## Files

| File | Role |
|---|---|
| `main_iob.cpp` | the measured runner: command lists, store / TX layout, the timed unit, NEON unpack, checks; file and bench modes; `CEREALS_PYRLK_EMIT` dumps the kernels and lists for `cycles.py` |
| `main.cpp` | the program: the kernel cache (`build_kernels`) and the per-unit schedule (`run_unit`), which `main_iob.cpp` records once; its own `main()` is a legacy-path runner (cross-check; `sim60-legacy`) |
| `kernels.hpp` | kernel generators of the stages c1–f4 and the plane map of the field and the coarse levels |
| `lk_kernels.hpp` | LK building blocks: the R = 3 plane layout, products, solve, divide, warp (deployed versions `*_base`) |
| `lk_rewrite.hpp` | the nine rewritten kernels and the builder-name selection |
| `vp_codegen.h` | the virtual-patching helpers lkpyr uses (`Lay`, `repV`, `vshift_one`, `mul_pe`) |
| `cycles.py` | model cycles per field, stage breakdown, list timeline; writes the programs for the RTL check |
| `Makefile` | `all` (= `sim60`, `sim48`), `check` (= `test`, `drone180`, `drone144`), `sim60-legacy`, `sim48-legacy`, `cycles`, `board60`, `cross60` |

The references the program is checked against, `reference.py`, `lkpyr_reference.hpp` and `accuracy.py`, are in
[`../reference/`](../reference/). Until 25 October 2026 the C++ reference was the last function of `kernels.hpp`
(`pyr::reference_lkpyr`, using the generators' constants); it moved to `../reference/` with its own constants, which
`main.cpp` static_asserts equal to the program's. Being host code, the move cannot change a generated word, and the
identity check confirms it.

Sources copied from `cereals-io-boost` (explore/io-boost 9f1c43f2): `main.cpp`, `main_iob.cpp`, `kernels.hpp`
(with the C++ reference), `lk_kernels.hpp`, `reference.py`, `hardware/fpga/sw/onchip_common/vp_codegen.h` (reduced to the helpers used) and the
builders of `tools/profiling/iob3_pyrlk_variants.cpp`. Driver and encoding: `hardware/fpga/host`
(`CEREALS_PPA`); host simulator: `hardware/fpga/hostsim/sim_backend.cpp` with `-DCEREALS_IOB60`.

## Reproduce

From this directory, with `build/data` in place ([`../../common/data/DRONE.md`](../../common/data/DRONE.md)):

```bash
make                      # host simulators, build/optical_flow60/optical_flow_iob_sim{60,48} (repository root)
make check                # test + drone180 + drone144
make test                 # synthetic pairs at 180 and 144: C++ reference + NumPy byte check
make drone180 drone144    # every stream unit: bench + file mode, NumPy byte check, accuracy
make cycles               # model cycles per field (after drone180 / drone144)
make board60              # the KV260 binary (build on the board)
make cross60              # the same, cross-compiled on the workstation (a build check)
```

The simulators run with `CEREALS_SIM_STRICT=1 CEREALS_SIM_WEST_PIPELINE=1 CEREALS_SIM_ISSUE_REG=1
CEREALS_SIM_LDG_HAZARD=1` and the iob60 build flags (`-DCEREALS_NO_MOV_GAPS -DCEREALS_IMEM_WORDS=8192
-DCEREALS_KC_BASE=64`). Command lines:

```bash
optical_flow_iob_sim60 <frames.u8> <pairs|stream> <out_dir> [max_units]    # file mode, out_NNNNN.u8
optical_flow_iob_sim60 <bundle_dir> <out_dir> <seconds> <windows>          # bench: frames.u8 + expected_stream.bin
python ../reference/reference.py stream <frames.u8> <expected_stream.bin> --size 180
python ../reference/reference.py check <out_dir> <expected_stream.bin> --size 180
python ../reference/accuracy.py <out_dir> <drone_truth.npz> [--json out.json]
PYTHONPATH=../../../simulation python cycles.py <emit_dir> --ppa 10 [--json ...] [--jsonl programs.jsonl]
```

RTL check of the model (Verilator, every distinct program, CMD_EXECUTE → READY):

```bash
CEREALS_RTL_DIR=<copy of hardware/rtl> CEREALS_PPA_SIZE=10 \
PC_JSONL=$PWD/build/optical_flow60/programs_emit60.jsonl PC_OUT=<out.json> \
  python -m pytest -q -p no:cacheprovider tests/rtl/test_profiler_validation.py::test_program_cycles   # from the repo root
```

### Board (KV260, cereals-v1 image)

Follow `docs/board_care.md` and run the health check before and after. Load the image and the module with
`rx_bytes ≥ 11,824` and `tx_bytes ≥ 16,384 + 65,536 + 2 × 32,416` (the sessions used 16 MiB / 2 MiB), build on the
board, then (bundle = `frames.u8` + `expected_stream.bin` of `reference.py stream`):

```bash
make -C software/pyrlk/cereals board60   # iob60 flags + final2 transport + -Wno-error=aggressive-loop-optimizations
CEREALS_PYRLK_MODE=stream sudo -n build/optical_flow60/optical_flow_iob60 data/drone180 out/pyrlk 30 5
```

`board60` is the board sessions' command line (`harness/build_lv1.sh`): the "final2" transport switches
`CEREALS_LITE_BARRIERS` / `CEREALS_DMA_LEAN` of `linux_xilinx_compat.cpp`, and the board's gcc 11.4 diagnostic on the
NEON unpack's scalar tail (never run on aarch64) downgraded to a warning.

### Evidence

The comparison with the A53 (PL empty, B0) and the energy definitions are in [`../README.md`](../README.md).

| Session | Image | Result |
|---|---|---|
| `research/paper/cereals_v1_2026_10/results/lv1_board_20261024/` | cereals-v1 (`cereals_lv1_200mhz`), 200 MHz | **0.5286 ms** per field (median of 5 × 30 s windows, 271,240 fields, every one checked: 0 mismatches); 3.165 mJ per field, 0.805 mJ above idle (B1); 624 / 624 units against NumPy and the C reference |
| `research/paper/cereals_v1_2026_10/results/v1_ports_board_20261024/` | iob60 (`cereals_iob60_200mhz`), 200 MHz | 0.5384 ms (device part 525.5 µs, NEON unpack 12.8 µs); 3.344 mJ, 0.944 mJ above idle |

The host-simulator estimate before the board run, 0.52–0.53 ms (the list timeline + 22 µs of host and device residual
measured at 48 × 48), contains the cereals-v1 board median. The binaries the sessions ran are recorded in each session's
`logs/binaries.sha256`; a rebuild from this source is not byte-identical to them (comments and `-g` line
information changed), but it generates the same programs, lists and outputs.

### Host-simulator results (25 Oct 2026)

| Set | Units | vs C++ reference | vs NumPy (`reference.py`) | Output sha256 (concatenated) |
|---|--:|---|---|---|
| drone_180, stream, 60 × 60 | 624 | 0 mismatches | 624 / 624 byte-identical | `2da56521…` |
| drone_144, stream, 48 × 48 (regression) | 499 | 0 mismatches | 499 / 499 byte-identical | `576a8623…` (= the deployed program's expectation) |
| synthetic pairs, 180 / 144, pairs mode | 8 / 8 | 0 / 0 | byte-identical | `4f901093…` / `a59ed171…` |

The endpoint error against the drone simulator's ground truth at 180 and 144 is in [`../README.md`](../README.md#accuracy-against-ground-truth).
