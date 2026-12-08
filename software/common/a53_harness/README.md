# A53 harness: shared timing and verification for the Arm Cortex-A53 baselines

Every A53 baseline (`software/<workload>/ARM_A53/`) is one small app on this harness. The harness owns everything
that is not the workload's algorithm: argument parsing, the OpenMP thread check, bundle file loading, the
verification-before-timing rule, the timing windows, `correctness.json`, the board runner, the packaging and the
summary. Moved here on 25 October 2026 from `examples/baselines/` (which keeps the superseded baselines, built on this
same harness).

## Files

| File | What it is |
|---|---|
| `harness.hpp` | **Read first.** The app interface (`a53::Run`, `a53::Registrar`), the correctness bookkeeping (`checked`, `extra_json`, `check`), `read<T>` for bundle files, `sha256_hex`, and `benchmark()`: the timing windows |
| `main.cpp` | The `main()` of every A53 binary: `BINARY APP BUNDLE OUT THREADS verify\|bench [seconds=30] [windows=5]` |
| `harness.cpp` | `sha256_hex` (the SHA-256 of the DIP C++ reference, [`software/dip/reference/reference.hpp`](../../dip/reference/reference.hpp)) |
| `a53.mk` | Shared build rules, included by each `ARM_A53/Makefile`: the native binary, the static KV260 binary, `make check` |
| `cereals_v1.py` | `bundles`: writes the A53 bundles (`build/baselines-v1/bundles/*`); `package`: the board archive (binaries, bundles, scripts, `SHA256SUMS`) |
| `run_v1.sh` | The board campaign: package checksums, verification of every bundle at 1 and 4 threads, then every workload × threads × `OMP_WAIT_POLICY` through `run.py` (a timing pass, then an energy pass) |
| `run.py` | One configuration on the board, as two passes (below): board lock, PL state (`--pl-empty`), `taskset`, temperature limit, a manifest per pass (binary's compiler string, hashes, sensors before and after) |
| `sampling.py` | The energy pass's power sampler: a separate process at nice 19 reading hwmon `power1_input` every 50 ms (`--cadence`) |
| `summarize.py` | Per-window latency, sustained time, energy (trapezoidal, only where samples bracket the window); `by_pass.csv`: medians over the windows per pass |

## The app interface

```cpp
#include "harness.hpp"
static void my_app(const a53::Run &run) {
    // 1. load run.bundle with a53::read<T>(...)                                   (untimed)
    // 2. run the implementation on every unit; compare every value (check / ++checked; throw on a mismatch)
    // 3. a53::extra_json = ",\"key\":value...";                                   (fields for correctness.json)
    // 4. if (run.bench()) a53::benchmark([&](int unit) { ...one unit...; return a53::ns(); },
    //                                    units, run.seconds, run.windows, run.dir);
}
static const a53::Registrar registered{"my-app", my_app};
```

A binary is `main.cpp` + `harness.cpp` + the workload's `app.cpp`; static registration means `main.cpp` lists no
workloads. `main.cpp` checks the arguments and that OpenMP gives exactly the requested 1 or 4 threads before the app
runs, and writes `OUT/correctness.json` (`application`, `threads`, `actual_openmp_threads`, `checked_values`,
`mismatches: 0`, the app's fields) only if the app returned; any mismatch exits with status 1.

**Timing** (`benchmark`): one untimed warm-up pass over every unit of the bundle, in order (for DIP the whole clip,
whose units must run in order from reset), then `windows` windows of `seconds` s; each window runs whole units until its time is up. Each
unit's start and end (`steady_clock`, i.e. CLOCK_MONOTONIC, ns) are kept in memory and written to `OUT/timing.csv`
after the last window. The timed lambda is the only code inside a window; every app marks it with a
`==== TIMED` banner.

## Timing pass and energy pass

`run.py` measures each configuration (workload × threads × `OMP_WAIT_POLICY`) twice, as two separate runs of the
binary, each verifying its bundle and then running the warm-up pass and the windows:

| Pass | What runs beside the benchmark | What it gives |
|---|---|---|
| `timing/` | nothing of ours: no power sampler, no telemetry thread; `run.py` is blocked in `wait()` and reads the sensors (temperatures, CPU frequencies) before and after the pass only | the reported median and sustained time per unit |
| `energy/` (with `--power-input`) | `sampling.py`, a separate process at nice 19, pinned to a core the benchmark does not use when there is one (1 thread), reading the INA260 every 50 ms (the sensor updates every ~8.8 ms) | energy per unit = window energy / units in the window, total and above the pass's own sampled idle; its own median and sustained time, for reference only |

Why: until 25 October 2026 `run.py` ran the 20 ms INA260 sampler and a 1 Hz telemetry thread (every hwmon
temperature and cpufreq file) as threads of itself during the single timed run. `taskset` pinned only the benchmark,
so at 4 threads those threads took cycles from the OpenMP workers: in the board session of 25 October the units that
contained a power sample were 1.07–2.48× slower (median) than the others (PixelRNN 2.4×, DIP 1.6×, PyrLK 1.5×,
fViT 1.2–1.3×, GBP-DFF 1.07–1.15×), and sustained / median was 1.04–1.13 at 4 threads against 1.004 at 1 thread
(DIP, 24 October).
The Cereals runs are not affected: their host is one thread and their logger (`tools/energy/board/ina260_logger.py`,
a separate process) finds idle cores; units with and without a logger sample have the same median (ratio 1.000 on
PixelRNN and PyrLK). Analysis (private fork only, untracked `build/`): `build/audit_fixes_20261025/sampler_contention/` (`contend.py`,
`result.txt`).

A pass is refused at or above `--temp-limit` (80 °C, any sensor) and reported as failed if it ends there.
`OUT/passes.json` lists the passes completed. `summarize.py` reads both passes of a run directory (and the combined
directories of the runs before the split, as pass `combined`); report time from `timing` and energy from `energy`.

## Build and check

```bash
make -C software/<workload>/ARM_A53          # build/software_a53/x86_64/a53-<workload> + aarch64-static/a53-<workload>
make -C software/<workload>/ARM_A53 check    # bundles at 1 and 4 threads (x86), then the static binary under qemu-aarch64
```

The KV260 binary: AMD Vitis 2025.2 AArch64 Linux GCC 13.4, `-O3 -std=c++17 -fopenmp -mcpu=cortex-a53`, fully
static. The Vitis sysroot has no libgomp, so `make cross-toolchain` (run automatically) takes `libgomp.a` / `omp.h`
from Ubuntu 24.04's `libgcc-13-dev` 13.3.0-6ubuntu2~24.04.1 arm64 package (SHA-256 `609a9410…` checked) into
`build/software_a53/toolchain/`. `make check` uses the Vitis `qemu-aarch64` (8.2.7; `QEMU_AARCH64=` to override; the
check is skipped with a message if it is absent).

## Board campaign

```bash
for w in dip pyrlk gbp_dff pixelrnn fvit; do make -C software/$w/ARM_A53 cross; done
make -C examples/baselines cross-a53                                    # bin/legacy-a53: the "old A53" column
.venv/bin/python software/common/a53_harness/cereals_v1.py package   # build/software_a53/cereals-v1-cpu.tar.gz
```

On the board (after `tools/fpga/board/health_check.sh`, in `/tmp`, board idle; `PL_EMPTY=1` for the protocol of
25 October 2026: the PL empty, see `research/paper/cereals_v1_2026_10/results/final_board_20261025/`):

```bash
tar -xzf cereals-v1-cpu.tar.gz -C /tmp && cd /tmp/cereals-v1-cpu
PW=$(dirname "$(grep -lx ina260_u14 /sys/class/hwmon/hwmon*/name)")/power1_input
sudo PL_EMPTY=1 POWER_INPUT=$PW ./run_v1.sh /tmp/cpu-v1/results
#   WORKLOADS / THREADS / POLICIES / WINDOW_SECONDS / WINDOWS / CADENCE / PASSES / SKIP_VERIFY
```

Keep anything else quiet during the timing passes: a session side log (temperatures, frequencies) should run only
between configurations, not as a 1 Hz loop beside the benchmark; `run.py` already records the sensors before and after
each pass and enforces the temperature limit.

Copy the results to `build/` and summarise with `summarize.py`. The workload names of `run_v1.sh` (`dip240`,
`pyrlk180`, `gbp120-opt`, `gbp120-opt-nyu0195`, `pixelrnn-opt-q-encoder`, `fvit6`, `fvit3`, …) map to an app, a bundle
and, through `binary_for`, the binary that holds the app.

## Environment switches

| Variable | Effect |
|---|---|
| `CEREALS_DIP_CPPREF=1` | DIP: also run the C++ reference (`reference.hpp`) in lock step during verification |
| `CEREALS_GBP_CASE=<name>` | GBP-DFF: time only that case of `cases.txt` (the array's benchmark case is `nyu0195`) |
| `CEREALS_GBP_RANDOM=<n>` | GBP-DFF: random focal stacks checked against the superseded uint64 code (default 2) |
| `CEREALS_PIXELRNN_RANDOM=<n>` | PixelRNN: random ternary sequences checked in lock step (default 32; 8 under qemu) |
| `CEREALS_FVIT_SAFE_KERNELS=1` | fViT, test only: the overflow-safe kernel variant everywhere |
