# FPGA deployment

!!! tip "Just want to run it?"
    The bitstream is on the [Releases page](https://github.com/mlewandowski0/near-memory-vision/releases), and
    [`hardware/fpga/kv260/`](https://github.com/mlewandowski0/near-memory-vision/tree/main/hardware/fpga/kv260) gives the five steps to load it and run a first program.

The deployed image is **Cereals v1**, built on 25 October 2026 (its full release directory,
`hardware/fpga/release_cereals_v1_2026_10_25/`, will be published with the RTL):
60 × 60 PEs (10 × 10 patches), one double-pumped block RAM per patch, 128-bit AXI streams and the
I/O subsystem, at 200 MHz for the array and 400 MHz for the patch memories. Its README gives the
identity, the timing, the regressions and the board validation, and the commands to load it with the
`tools/fpga/board/cereals_v1/` scripts. Its setup slack, +0.182 ns, is below the repository's
0.250 ns guard band; the designer accepted it, and the image has been validated on one KV260 at up
to 36 °C, not across process, voltage, temperature or other boards. The image is built with
`hardware/fpga/cereals_v1/` (to be released with the RTL); the workload programs that
run on it are under [`software/`](../software/README.md).

The previous image, the **30 September 2026 release** in
[`hardware/fpga/release_200mhz_2026_09_30/`](../hardware/fpga/release_200mhz_2026_09_30/README.md)
(48 × 48 PEs, bitstream `09055c58…`, tag `fpga-200mhz-20260930`), is legacy. Its RTL is in
`hardware/legacy/rtl_48x48_20260930/`. It runs at 200 MHz and at 166.67 MHz; 200 MHz needs the
driver built with `make -C hardware/fpga/linux module-200mhz`, and its
[QUICKSTART](../hardware/fpga/release_200mhz_2026_09_30/QUICKSTART.md) walks through loading it.
Most measurements on this site still come from it, and say so; [performance](results/performance.md)
gives them. Older images (7 September at 166.67 MHz, 4 September at 187.5 MHz) are earlier
implementation snapshots.

## Applications

`hardware/fpga/linux/README.md` documents the kernel module, firmware,
device setup and native C++ applications using `/dev/cereals`.
Targets include `foveated-encoder`, `optical-flow` (lkpyr), `optical-flow-old`
(Flow192), `descriptor-in-pixel` (S10), `descriptor-in-pixel-old` (the earlier
DIP application) and `foveated-encoder-reuse`, which build the 48 × 48 applications of the
30 September release, and `iob60`, which builds the 60 × 60 testbench, I/O smoke, spill and power
tests for Cereals v1 after `make module-200mhz`. The Cereals v1 workload hosts are built from
`software/*/cereals/`.
PixelRNN, the pyramidal Lucas-Kanade flow program `lkpyr`, Descriptor-In-Pixel and
CPU baselines have instructions in `examples/pixelrnn/`, `examples/optical_flow/`,
`examples/descriptor_in_pixel/` and `examples/baselines/`.

Match firmware, register map and instruction encoding. Swept widths encode
width minus one; older generated kernels are not interchangeable. Run
round-trip and validation tests after loading an image. Clock or firmware
changes require fresh timing and functional evidence.

## Board care

Every KV260 session follows [KV260 board care](board_care.md): a health
check before and after, results copied off the board, and limits on card
use, temperature and clocks.

## Rebuild entry point

With Vivado closed, the checked-in batch entry point is:

```bash
JOBS=1 ./hardware/fpga/force_rebuild_accel.sh --run
```

It synchronizes RTL to packaged IP, removes relevant caches/run outputs
and launches Vivado. It still invokes `run_safe_187p5mhz_impl.tcl`;
that named flow is not a promise to reproduce the later 166.667 MHz
benchmark deployment. This flow and the other `fpga_impl.xpr` flows belong to the 48 × 48 design,
but `hardware/rtl/` and the packaged IP are now Cereals v1: to rebuild the 30 September release,
check out tag `fpga-200mhz-20260930` first. Cereals v1 is built with
`hardware/fpga/cereals_v1/` instead.

The script defaults to a timestamped
`hardware/fpga/linux/build/deployment_*` artifact directory, overridable
with `ARTIFACT_DIR`. Read the generated build summary for actual clocks,
timing gates and outputs. `CEREALS_VALIDATED_RTL_SHA256`, when supplied,
checks a validation manifest before build-state changes. No-argument mode
cleans without launching implementation.

`hardware/fpga/SAFE_187P5MHZ_BUILD.md` and
`hardware/fpga/CURRENT_200MHZ_RESULT.md` describe the preserved 4 September
flow; their filenames do not make them current benchmark evidence.

## Other host paths

Bare-metal setup is in `hardware/fpga/sw/README_BRINGUP.md`; Python setup
is in `hardware/pynq/CEREALS_PYNQ_GUIDE.md`. Keep matching bitstream/HWH pairs
for PYNQ and the corresponding XSA for Vitis. These paths share hardware
interfaces but differ in software support; latest Linux measurements do
not automatically validate every older wrapper.

Timing closure and functional validation are separate checks. A generated
bitstream alone is not a benchmark result.
