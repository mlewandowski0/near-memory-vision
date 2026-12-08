# Native Linux C++ bring-up

This directory serves two images. The deployed image is Cereals v1
(60 × 60, [`../release_cereals_v1_2026_10_25/`](../release_cereals_v1_2026_10_25/README.md)):
build its driver with `make module-200mhz` and its 60 × 60 tools
(`build/testbench10`, `build/io_boost_test10`, `build/iob_power_probe10`,
`build/iob_spill_test10`) with `make iob60`, normally through
`tools/fpga/board/cereals_v1/build.sh`; its workload programs are in
`software/<workload>/cereals/`. The applications and measurements described
below (the default targets, 48 × 48 frames, 2,304 PEs, 166.667 MHz) are those
of the 48 × 48 design of the 30 September 2026 release and earlier
([`../release_200mhz_2026_09_30/`](../release_200mhz_2026_09_30/README.md),
RTL in `hardware/legacy/rtl_48x48_20260930/`, tag `fpga-200mhz-20260930`).
See [the deployment reference](../../docs/fpga_deployment.md) and
[current results](../../docs/current_results.md). PixelRNN commands and
CPU baseline instructions live in [examples/pixelrnn](../../examples/pixelrnn/README.md)
and [examples/baselines](../../examples/baselines/README.md).
The optimized fViT build target is `foveated-encoder-reuse`; original and
optimized benchmark configurations have separate measurements.

## Foveated transformer example

The foveated demo now has a native C++ path from RGB pixels to a decoded mask:

1. a strict-integer 3x3 patch embed, FineSym pooling and positional encoding;
2. the optimized six-block encoder on CEREALS; and
3. a multithreaded FP32 SAM-style mask decoder on the Cortex-A53.

Export the tracked checkpoint once on the development machine (the generated
model bundle is ignored by Git):

```bash
python3 tools/export_cereals_fvt_model.py \
  --checkpoint simulation/models/foveated_transformer/best.pt \
  --image simulation/models/foveated_transformer/duck.png \
  --out-dir hardware/fpga/linux/build/foveated_vit_model
```

Build and validate the native tokenizer/decoder without an FPGA:

```bash
make -C hardware/fpga/linux foveated-host-test
hardware/fpga/linux/build/foveated_host_test \
  hardware/fpga/linux/build/foveated_vit_model/foveated_vit_model.bin \
  hardware/fpga/linux/build/foveated_vit_model/input.ppm \
  hardware/fpga/linux/build/foveated_vit_model/reference_tokens_i16.bin \
  hardware/fpga/linux/build/foveated_vit_model/reference_type2_latent_i16.bin \
  hardware/fpga/linux/build/foveated_vit_model/reference_decoder_logits_f32.bin \
  hardware/fpga/linux/build/foveated_vit_model/reference_iou_f32.bin
```

On the configured board, build `make foveated-encoder` and run the complete
pipeline as root. The output directory is created automatically:

```bash
sudo ./build/foveated_encoder --pipeline \
  build/foveated_vit_model/foveated_vit_model.bin \
  build/foveated_vit_model/input.ppm \
  build/foveated-run | tee build/foveated-run.log
```

The reported pipeline interval starts with the 48x48 RGB pixels already in
memory and ends after native decoding. It includes tokenization, FPGA encoder
execution and latent readback, and FP32 decoding. PPM file input and output-file
writes are intentionally outside the interval. The current CLI accepts a 48x48
binary P6 PPM image; image-format decoding and resize should be done before it.
The checked duck example also compares its tokens and latent with tracked golden
values.

Encoder-only mode remains available by passing the latent output filename:

```bash
sudo ./build/foveated_encoder hardware_latent_i16.bin | tee encoder.log
```

Its timed window starts when the fixed duck-image tokens are placed and ends
after the 40x64 encoded latent is back in userspace. For an independent PyTorch
decode and HTML report of either mode:

```bash
python tools/decode_cereals_latent.py \
  --latent hardware_latent_i16.bin \
  --checkpoint simulation/models/foveated_transformer/best.pt \
  --image simulation/models/foveated_transformer/duck.png \
  --board-log encoder.log --out-dir hardware/fpga/linux/build/foveated-demo
```

The output directory contains the input, probability map, binary mask,
overlay, latent tensor/CSV and a machine-readable `metrics.json`.

## Optical flow and Descriptor-In-Pixel

The optical-flow and Descriptor-In-Pixel applications use the same `/dev/cereals` backend.
Build them natively on the configured Kria:

```bash
make optical-flow optical-flow-old descriptor-in-pixel descriptor-in-pixel-old
sudo make run-optical_flow RUN_ARGS="pairs.bin pairs ../results/optical-flow"
sudo ./build/optical_flow_old ../results/optical-flow-old | tee ../results/optical-flow-old/run.log
sudo make run-descriptor_in_pixel RUN_ARGS="clip.u8 144 640 ../results/descriptor-in-pixel/clip"
sudo ./build/descriptor_in_pixel_old ../results/dip | tee ../results/dip/run.log
```

`optical-flow` is lkpyr, pyramidal Lucas-Kanade flow (`examples/optical_flow/`): 144×144 frame pairs
in, the 48×48 field out, every pair checked against its C reference; see that README for the input and
output formats and the independent NumPy check. `optical-flow-old` is Flow192, the earlier block
matcher: it runs the embedded Middlebury/synthetic corpus at 192×192, 96×96
and 48×48, checking every forward and streaming-reverse output against both
the Python golden data and the independent C reference. `descriptor-in-pixel` is
the DIP tracker (`examples/descriptor_in_pixel/`) in its official-faithful setting
S10; `SETTING=<name>` builds another setting of its table. It takes a grayscale clip
and writes the feature and descriptor planes, checking every frame against its C++
reference; see that README for the formats and the independent NumPy check.
`descriptor-in-pixel-old` is the earlier DIP application: it runs all eight embedded
sequences at 144×144 and 48×48, checking every feature plane and the descriptor CRC
for every frame. Flow192 and the earlier DIP application create PGM/PPM
visualization artifacts outside their timing windows.

After copying both result directories beneath one local directory, convert the
images to PNG and create the combined HTML/JSON report:

```bash
python3 tools/report_cereals_vision_apps.py \
  --results hardware/fpga/linux/build/deployed_apps_20260907
```

The report script requires Pillow. Generated binaries, logs, model bundles,
reports and images remain under ignored `build/` or result directories and
must not be committed.

## One-command instruction testing

The normal entry point is now **`test.sh`**, backed by one native C++17
testbench, `testbench.cpp`. On an already configured FPGA, from the repository root:

```bash
bash hardware/fpga/linux/test.sh board
```

On the development PC, replay the same C++-generated scenarios against FPGA RTL:

```bash
bash hardware/fpga/linux/test.sh cocotb
# Optional focused reproduction (queue/interface checks still run in cocotb):
bash hardware/fpga/linux/test.sh board --match extra_async_ldg_tile
# Generate one JSONL fixture stream without opening the FPGA:
bash hardware/fpga/linux/test.sh emit
```

Board execution requires `g++`, `make`, the existing `/dev/cereals` driver and
root device access; it does not run Python or PYNQ. Host replay uses the repo
`.venv` (override with `CEREALS_PYTHON`) and its cocotb/Verilator dependencies.
The script does **not** program the FPGA, change clocks, install software, run
Vivado or run ASIC tests. Do not run another accelerator client concurrently.

Every invocation creates a fresh ignored `build/test-run-*/` directory. Board
HTML is `native/report.html`; the host's combined report is `report.html`,
linking the C++ cases and AXI queue/backpressure checks. Each testcase has a
description, result and mismatch count; JSON and logs retain failure details.
Exit 0 means all selected checks passed, 1 means test failure, 2 indicates a
native setup/transport/usage abort (host tooling errors are also nonzero).
Known defects remain ordinary failures, not skips or expected failures.
**Do not commit generated reports, fixtures, logs, images or binaries.**
`build/` and `hardware/fpga/board_results/` are ignored. Keep only source and the
[correction checklist](CORRECTIONS.md) in Git.

The directed matrix covers widths 1–32, arithmetic/immediates, predicates,
NEWS/seams/dependencies, patch broadcasts, global/row reductions, loop limits,
nesting/strides, scratchpad/IMEM boundaries, capture overlaps, Type-2 and small
systolic GEMMs. All memory comparisons cover 2,304 PEs. The deployed HWH sets
the reducer width to **32**, unlike the standalone RTL default of 24; host
replay explicitly matches the deployment. Type-2 accumulation remains 24-bit.

This is finite directed coverage, not exhaustive formal/functional coverage.
The earlier seeded Type-1 corpus remains available under `tests/discovery/`;
it is not rerun by this script. Arbitrary instruction combinations, undefined
power-up RAM, cold PL reload, physical-corner/soak testing and complete native
demo ports remain outside this closing matrix. Native DMA does not let this
runner force individual AXIS stall edges; cocotb supplies those controls.
No cycle-cost claim is inferred from Linux elapsed time.

## Deployment background

No PYNQ, XRT runtime or Python execution loop. This section describes the
preserved initial board baseline. The later RTL-007 functional freeze is
recorded in [the 7 September report](../../research/paper/FOR_PAPER_WRITING_2026-09-07.md);
its current results must not be attributed to the earlier firmware below.
The small, root-only bring-up backend was validated with the exact
[`deployment_187p5mhz_2026_09_04`](../deployment_187p5mhz_2026_09_04/) image on
Ubuntu 22.04 / kernel `5.15.0-1027-xilinx-zynqmp`.

**The approved operating profile is now 166,666,665 Hz (166.7 MHz).**
`cereals-linux-166mhz.dts` changes only the PL0/PL1 dividers, retaining Ubuntu's
999,999,990 Hz IOPLL. The original `cereals-linux.dts` remains the 100 MHz recovery
profile; initial tests at 99,999,999 Hz are preserved separately.

On this board, requesting 187,500,000 through `assigned-clock-rates` produced
199,999,998 Hz. The driver rejects clocks above the signed-off range. Do not
retune shared PS PLLs casually; matching the release clock under Linux remains
separate work. The bitstream does not program the Linux-managed PS clock tree.

## Components

- `control_test.cpp`: the smallest experiment, using AXI-Lite through `/dev/mem`.
  Checks ID, completion, boundary and aggregate arithmetic/reduction results;
  no DMA allocator is needed.
- `cereals_linux.c`: small kernel module owning two MMIO resources, two clock
  references and one 16 KiB coherent DMA allocation; exposes `/dev/cereals`.
- `device.hpp`: C++ direct-mode AXI-DMA transport, raw instruction upload,
  completion-counter polling, LDG/STG and exact 2,304-byte raster transfers.
- `testbench.cpp`: deterministic CPU references and actual full-frame
  comparisons, plus reduction destination checks. Reuses the unchanged Vitis
  encoders in `../sw/small_test/src/encoding.h`.

This is not a production multi-user driver or a complete port of `small_test`.
The trusted C++ client can program DMA registers; keep the device root-only.

## Build and copy

On the development PC, with AMD `bootgen` and `dtc` on PATH:

```bash
cd hardware/fpga/linux
make all firmware
```

`firmware` converts a copy of the release `.bit` into `.bit.bin`; it does not
run synthesis or modify the release. Copy this directory (sources, generated
`.bit.bin` and `.dtbo`) and `../sw/small_test/src/encoding.h` to the board,
preserving the relative `linux/` and `sw/` layout. Also retain the release bit,
HWH and hash manifest to identify what was deployed. Do not copy host executables
as ARM binaries: run `make -B all` on the board.

The initial workspace is `/home/ubuntu/cereals-linux-20260906/`, with generated
firmware/overlays directly inside `linux/` and results in `results/`.

On the board:

```bash
cd /home/ubuntu/cereals-linux-20260906/linux
make -B all
make module
mkdir -p ../results
dtc -@ -I dts -O dtb -o cereals-linux.dtbo cereals-linux.dts
dtc -@ -I dts -O dtb -o cereals-linux-166mhz.dtbo cereals-linux-166mhz.dts
dtc -@ -I dts -O dtb -o cereals-control.dtbo cereals-control.dts
```

Matching headers must exist at `/lib/modules/$(uname -r)/build`. Do not install
or rebuild the OS kernel merely to run this example. The initial build emitted
an expected GCC package-revision warning and skipped BTF because `vmlinux` was
absent. The unsigned, out-of-tree module taints this development kernel.

## Load safely

These commands are for this verified board/image, not arbitrary FPGA images.
First inspect `sudo xmutil listapps` and `/sys/kernel/config/device-tree/overlays/`.
Stop all accelerator clients. When replacing the stock starter-kit application,
`sudo xmutil unloadapp` releases its overlay. Preserve the stock firmware under
`/lib/firmware/xilinx/k26-starter-kits/`.

The accelerator control aperture is `0xB0010000..0xB001FFFF`, DMA control is
`0xB0000000..0xB000FFFF`, DMA is simple/direct mode, and ID is 42. Before first
MMIO access verify the release hashes and HWH, clocks, and released resets.
Unclocked/unmapped FPGA bus accesses can hang below a userspace timeout.

For the minimal control-only gate, with PL0/PL1 independently verified at 100 MHz:

```bash
sudo fpgautil -b "$PWD/cereals_187p5mhz.bit.bin" -o "$PWD/cereals-control.dtbo" -f Full -n Full
sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate /sys/kernel/debug/clk/pl1_ref/clk_rate
sudo timeout 30s ./build/control_test --confirm-loaded
sudo fpgautil -R -n Full
```

The control-only overlay inherits the current clock rates; it does not set them.
Do not run that test with the native driver bound: its MMIO resources are owned.

For full-frame tests, starting with no previous CEREALS overlay/module active:

```bash
sudo fpgautil -b "$PWD/cereals_187p5mhz.bit.bin" -o "$PWD/cereals-linux-166mhz.dtbo" -f Full -n Full
sudo insmod ./cereals_linux.ko
sudo cat /sys/kernel/debug/clk/pl0_ref/clk_rate /sys/kernel/debug/clk/pl1_ref/clk_rate
ls -l /dev/cereals
bash test.sh board --match s_add_w8
bash test.sh board
```

On this kernel the assigned rate takes effect when the platform driver probes,
not necessarily at `fpgautil` completion. Verify **both** rates after `insmod`;
expect `166666665`. Verify their mux parents are still `iopll` and IOPLL remains
`999999990`. The recorded clock-tree comparison confirms all non-PL0/PL1 rates
unchanged. If these conditions differ, stop before running tests.

To return to the 100 MHz baseline, stop clients, successfully `rmmod cereals_linux`,
remove `Full`, then use the same load sequence with `cereals-linux.dtbo` instead.
After `insmod`, verify both rates are `99999999`. Do not change clocks on a running
kernel or remove an overlay with the driver/client active.

Use fresh output directories. `insmod` success does not prove probe success:
check `/dev/cereals` and the kernel log. All polls have two-second deadlines,
with status diagnostics and nonzero exit on failure; the outer `timeout` is
additional protection, not recovery from a dead AXI bus. After a hardware timeout,
stop and reload the image before continuing dependent tests.

Both clients use `/run/lock/cereals.lock`; the kernel interface also permits only
one open client. This cannot prevent another root process using `/dev/mem` or
reconfiguring the FPGA. Never run PYNQ, DMAengine, XRT or another raw DMA client
against these resources concurrently.

## DMA and completion contract

The kernel allocates with `dma_alloc_coherent` and maps with `dma_mmap_coherent`.
This avoids guessed physical addresses and userspace cache-maintenance tricks.
Ordering barriers are still required. See the
[Linux DMA API guide](https://docs.kernel.org/core-api/dma-api-howto.html).

The hardware address bus is 32 bits, but its HWH DDR aperture ends at
`0x7fffffff`. Linux on this board rejected a 31-bit DMA mask; the module requests
32 bits and **rejects any allocated range outside the lower 2 GiB** before
exposing it. A 16 KiB allocation holds nonoverlapping TX and RX regions.
Neither ordinary `malloc` pointers nor `/dev/mem` mappings are DMA buffers.

DMA completion checks IOC and error bits, not a stale pre-transfer IDLE bit.
Kernel completion checks the DONE counter increment and READY. Instruction RAM
is write-only over AXI-Lite; reading it back as zero is not a loading failure.
Uploads are raw: no hidden MOV-to-reader filler. Explicit filler and drain
controls are labeled separately. Ordinary memory observation uses STG and waits
for kernel completion (current RTL schedules capture asynchronously and fences terminal completion);
capture tests also unload directly. Linux latency can hide early-completion
races, so earliest-edge acceptance is additionally checked in cocotb.

## Outputs and coverage

The unified runner saves `report.html`, `summary.json`, `cases.jsonl` and
expected/actual arrays for failures. Independent value checks continue after a
mismatch; transport errors abort. Native values are actual exported FPGA data.
Three superseded one-off runners (`instruction_test.cpp`,
`capture_discovery_test.cpp`, `reduce_bcast_repro.py`) are archived on the development host in
ignored `build/legacy_test_sources/`, recoverable by restoring their original
paths. They are not required by the unified runner or included in its source
set. `control_test.cpp` remains the minimal bring-up gate; `corpus_test.cpp`
retains compatibility with the earlier random fixtures. Application visualizers and
ports of flow/encoder/DIP are subsequent stages.

## Unload and recover

**Exit all clients, then unload the module before removing the overlay.** The
module's open-file references prevent normal `rmmod` while a client is active;
force-removing the device-tree overlay bypasses that protection. Never do so.
Manual sysfs bind/unbind is disabled. If DMA reset fails during removal the module
retains its allocation rather than freeing memory potentially still being written.

```bash
sudo rmmod cereals_linux
sudo fpgautil -R -n Full
sudo xmutil loadapp k26-starter-kits
```

Do not proceed to overlay removal if `rmmod` fails. The stock application is not
automatically restored after a passing test; CEREALS is deliberately left loaded
for the next session. No boot-time service, persistent kernel installation,
boot-firmware change, package installation, or reboot is performed.
