# Algorithm development without RTL

The `cereals` Python package is the public path for exploring algorithms before
running Verilator, Vivado, or the board. It executes the canonical ISA through
the existing NumPy functional model, keeps host work and transfers explicit,
and exports the same 32-bit words to the native KV260 driver.

The framework has four layers:

| Layer | Python object | Purpose |
|---|---|---|
| Kernel construction | `KernelBuilder` | Named scratch registers and readable ISA operations |
| Fabric execution | `FabricSimulator` | Exact functional PE state plus RTL-calibrated command-cycle scheduling |
| System boundary | `SocSimulator` | Ordered CPU, control, stream-transfer, and fabric phases |
| Deployment | `Kernel.export()` | Encoded words, register manifest, input, listing, C++ header, and native runner |

The functional backend and cycle scheduler are separate. The backend computes
values; the scheduler mirrors the current sequencer from accepted
`CMD_EXECUTE` through `READY`, including Cereals v1's credit-based four-entry
instruction fetch queue, production uploader gaps where the target has them,
capture/reduction ownership, and terminal fences.
RTL tests remain the calibration oracle, and the board remains the authority
for host-visible latency and physical measurements.

## A complete small kernel

The hardware uses two-address arithmetic: `add(a, b)` means `a = a + b`.
Register widths are declared once and then inferred by every instruction.

```python
import numpy as np
from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator

builder = KernelBuilder("threshold_u8")
source = builder.reg("source", 8)
delta = builder.reg("delta", 8, signed=True)
output = builder.reg("output", 8)

builder.setp()
builder.load_u8(source)
builder.mov(delta, source).subi(delta, 128)
builder.predicate_from(delta, bit=7)
builder.movi(output, 0)
builder.invp().movi(output, 255)
builder.setp().store_u8(output)
kernel = builder.build()

config = FabricConfig.deployed_kv260()      # Cereals v1: 60 x 60, 200 MHz
side = config.grid_side
image = np.arange(side * side, dtype=np.uint16).reshape(side, side).astype(np.uint8)

soc = SocSimulator(SocConfig(fabric=config))
soc.send(image)
soc.install(kernel)
soc.run()
result = soc.receive()

np.testing.assert_array_equal(result, np.where(image >= 128, 255, 0))
print(soc.report().format())
```

The runnable version is
`simulation/examples/threshold.py`.
It includes a debugger mode and deployment export. For a first read, the paired tutorial in
[`examples/hello_cereals/`](../examples/hello_cereals/README.md) (an event camera and the Game of Life, each
in Python and in C++ for the host simulator and the KV260) walks through bit planes, two-address arithmetic,
predication, NEWS, sparse readout and the cycle count.

## Target configurations

Two configurations describe built KV260 images. Every other configuration is an
analytical model.

| Factory | Image | Geometry and clock | DMA |
|---|---|---|---|
| `FabricConfig.cereals_v1()` = `FabricConfig.deployed_kv260()` | Cereals v1, 25 October 2026 (deployed) | 10 × 10 patches (60 × 60), 200 MHz, issue register, no driver MOV gaps | `DmaConfig.cereals_v1()` = `DmaConfig.deployed_kv260()`: 128-bit memory and stream, 26-bit length, one 3,600-byte frame per Linux API call; **no calibration points** |
| `FabricConfig.release_20260930()` (also the field defaults, `FabricConfig()`) | 48 × 48 release of 30 September 2026 (legacy) | 8 × 8 patches (48 × 48), 166.67 MHz, no issue register, driver MOV gaps | `DmaConfig.release_20260930()`: 32-bit, the calibrated 8 September 2026 API intervals |

`SocConfig()` pairs the two deployed defaults; `SocConfig.release_20260930()`
pairs the two release configurations. `FabricConfig.cereals_v1(8)` is the same
RTL at the 8 × 8 geometry of the RTL regression; it is not a board image. Programs,
hashes and studies tied to the 48 × 48 release pin `release_20260930()`. Its cycle
schedules are labelled as extrapolations: the scheduler models Cereals v1's
fetch queue, not the release's two-slot prefetch.

## Named local state

`builder.reg(name, bits)` allocates consecutive bit planes and detects overlap.
An explicit address can be supplied when matching an existing mapping:

```python
pixels = builder.reg("pixels", 8, address=64)
score = builder.reg("score", 16, signed=True)
```

Plane 999 is reserved by default because the production upload path uses it for
its current dependency-gap policy. Pass `reserved_planes=()` only for a model
that deliberately does not use that board path. The final manifest records
every name, address, width, and signedness.

The most common builder methods are:

| Operation | Meaning |
|---|---|
| `setp`, `clrp`, `invp`, `predicate_from` | Predicate control |
| `mov`, `movi`, `add`, `sub`, `addi`, `subi` | Type-1 data and arithmetic |
| `and_`, `or_`, `xor`, `not_`, `neg`, `abs` | Type-1 logic and signed helpers |
| `news(dst, src, direction)` | Nearest-neighbour movement |
| `load_u8`, `store_u8` | Expand/pack the normal byte-per-pixel stream boundary |
| `reduce` and `broadcast` | Central reduction and scalar return |
| `type2` | Explicit Type-2 instruction for experienced mappings |

`kernel.listing()` shows the PC, exact RTL word, instruction family, operands,
and optional source label. `kernel.rtl_words()` fails if any instruction is
simulator-only or outside the selected target's address space.

## Clock-cycle model

A full kernel run returns the command-boundary cycle count used by the current
KV260 RTL:

```python
timing = kernel.timing(FabricConfig.deployed_kv260())
print(timing.format())
print(timing.table())

timing.write_json("build/threshold-timing.json")
timing.write_csv("build/threshold-timing.csv")
```

The summary separates useful instruction issue cycles, instruction-prefetch
waits, capture/reduction resource waits, the terminal completion fence, and the
final edge on which `READY` becomes visible. The table gives an inclusive start
and exclusive end for every deployed word, including instructions inserted by
the production uploader.

For the threshold example on the deployed configuration, the schedule is 406
cycles: 220 issue, 1 prefetch wait, 161 resource wait, 23 terminal
capture-fence, and one `READY` notification cycle. At 200 MHz this command
boundary is 2.030 us. This is not the complete application latency: host calls,
DMA setup and stream service remain explicit phases in `SocSimulator`.

`issue_register=True` models the `CEREALS_ISSUE_REG` RTL stage. It adds one
cycle only to capture and reduction completion fences (including resource waits
on those fences); kernels with neither tail keep the same command-cycle count.
Cereals v1 forces this stage in its RTL, so `cereals_v1()` sets it; the
48 × 48 release did not have it, so `release_20260930()` leaves it `False`.

Three cycle boundaries must remain distinct:

| Quantity | Meaning |
|---|---|
| `FabricRun.cycles` | RTL-calibrated `CMD_EXECUTE` to `READY` command cycles |
| `FabricRun.service_cycles` | Older functional backend work tally, retained for diagnostics |
| activity-monitor counters | Board-observed array-service active and capture elapsed cycles |

The analytical scheduler expands structured `REPEAT.L0/L1` into the dynamic
execution schedule while preserving the compact deployed words. It applies signed
raw-field strides, models loop-cache replay without taken-iteration refetches, and
supports L1→L0 nesting. RTL traces and board measurements remain the authority for
multi-word redirect and queue-overlap timing.

## Modeling a larger fabric

Change the number of patches without editing the kernel:

```python
large = FabricConfig.cereals_v1(patches_per_side=16)  # 96 x 96 PEs, Cereals v1 switches
soc = SocSimulator(SocConfig(fabric=large))
```

The functional state and NEWS boundaries scale to the new geometry. Current
LDG/STG and reduction service formulas extrapolate with patch-grid width. These
are architectural sensitivity estimates, not measurements of a placed larger
FPGA. The fixed ISA still provides 1,024 scratch addresses and 8,192
instruction addresses.

## Memory and AXI-DMA model

The simulator keeps three memory boundaries separate:

1. MM2S reads the coherent host buffer and writes an AXI-Stream frame into the
   fabric input buffer.
2. `LDG` reads that input buffer into PE-local planes; `STG` inserts PE bits
   into the capture buffer. Neither instruction directly accesses DRAM.
3. A later output command streams the capture buffer to S2MM, which writes the
   coherent host buffer.

The deployed interface description in `DmaConfig.deployed_kv260()`
(= `DmaConfig.cereals_v1()`) is taken from the Cereals v1 block design
(`hardware/fpga/release_cereals_v1_2026_10_25/provenance/design_1_single_bram.tcl`)
and the legacy Linux transport: 128-bit memory and stream ports, 16-beat maximum
bursts, a 26-bit length field, 4 KiB AXI boundaries, simple/direct mode,
store-and-forward enabled, no DRE, and the coherent `S_AXI_HPC0_FPD` path. The
model splits bursts at both the 16-beat limit and 4 KiB boundaries. It counts
AR, R, AW, W and B handshakes separately.

**On Cereals v1, DMA is counted but not timed.** No board DMA API interval has
been calibrated for this image in the model's terms, so `DmaConfig.cereals_v1()`
has no calibration points: transfers keep their deterministic counts and stay
untimed, and the SoC total is reported as partial. The io-boost command-list path
(`LOAD.DRAM`, `FETCH.CHIP`, `UNLOAD.DRAM`, `SPILL.CHIP`) is not modelled here; the
measured Cereals v1 programs in `software/` use it through
`hardware/fpga/linux/io_boost.hpp`.

For one deployed 60 × 60 byte frame, the deterministic counts are:

| Direction | Payload | Stream beats | Memory bursts | AXI memory handshakes | No-stall payload floor | Linux host bytes touched | Board API median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Host to fabric, MM2S | 3,600 B | 225 | 15 | 15 AR + 225 R = 240 | 225 cycles, 1.125 us | 7,200 B | not calibrated |
| Fabric to host, S2MM | 3,600 B | 225 | 15 | 15 AW + 225 W + 15 B = 255 | 225 cycles, 1.125 us | 10,800 B | not calibrated |

The no-stall floor is payload beats divided by the 200 MHz interface clock. It is
not a prediction of complete DMA latency, because arbitration, DMA
store-and-forward behaviour, stream backpressure, and completion polling add
time.

The 48 × 48 release (`DmaConfig.release_20260930()`) keeps its calibration: for
one 2,304-byte frame over 32-bit ports (576 beats, 36 bursts), the board API
medians are 6.110 us host to fabric and 22.411 us fabric to host, 1,018 and 3,735
periods of the 166.666665 MHz interface clock. These are comparison units, not
claims that the DMA remained active for that many cycles. They are exact-payload
matches from the accepted serialised production-queue characterisation (5,000
input and 10,000 output samples) and include userspace copies and fills, MMIO
setup, polling and interface completion. The model does not interpolate or reuse
them for another payload, clock, port width, or burst limit. The original
evidence and its overlap caveat are in
`research/paper/WORKLOAD_PROFILE_HARDWARE_2026-09-08.md`.

Inspect a kernel's on-fabric buffer work and a complete SoC trace separately:

```python
timing = kernel.timing()
print(timing.memory_table())       # LDG/STG by deployed instruction

report = soc.report()
print(report.memory_table())       # MM2S/S2MM and coherent-buffer path
report.write_memory_csv("build/memory-transfers.csv")
report.write_json("build/soc-report.json")
```

For the threshold example on the deployed grid, eight LDGs make 80
input-buffer requests and write 28,800 PE bits. Eight STGs capture 28,800 PE
bits through 7,200 logical 32-bit capture-buffer word updates. These counts reuse one input frame and produce one
output buffer; they do not imply eight DMA calls. Running
`python simulation/examples/threshold.py --memory` prints both views.

Interface-width exploration is explicit. Changing the width of the calibrated
release configuration drops its 32-bit board calibration:

```python
from dataclasses import replace
from cereals import DmaConfig, model_dma_transfer

dma64 = replace(
    DmaConfig.release_20260930(),
    memory_data_width_bits=64,
    stream_data_width_bits=64,
)
estimate = model_dma_transfer(
    2304, "host_to_fabric", dma64, clock_hz=166_666_665.0
)
print(estimate.format())
```

This changes the deterministic beat and burst counts. It deliberately leaves
board API latency unavailable until a matching 64-bit design is implemented
and measured.

## CPU and transfer phases

A host callback runs as Python so the complete algorithm can include operations
such as tokenization, softmax, decoding, scheduling, or message normalization:

```python
probabilities = soc.cpu(
    "softmax",
    softmax,
    logits,
    cycles=84_000,  # elapsed cycles from an A53 measurement/model
)
```

Alternatively provide `seconds=...`, use `measure_local=True`, or provide no
timing. Local Python wall time is labelled as local-machine timing. An untimed
callback remains in the report and prevents the total from being described as a
complete modeled latency.

Stream and control timing is similar. With `SocConfig.release_20260930()`, the
288-byte and 2,304-byte DMA cases use only the exact-matching accepted KV260 API
measurements. Other payloads, and every payload on the deployed Cereals v1
configuration, remain untimed while retaining deterministic AXI counts. A sensitivity study can override stream duration with explicit
assumptions:

```python
from cereals import LinkConfig

link = LinkConfig(
    stream_bytes_per_second=800e6,
    stream_call_latency_s=2e-6,
    control_bytes_per_second=20e6,
)
soc = SocSimulator(SocConfig(fabric=config, link=link))
```

A user-configured stream model takes precedence over board calibration and is
labelled as an assumption. The current timeline is sequential. It does not infer
CPU/fabric/DMA overlap; queue-mode overlap needs an explicit schedule model.

## Debugging

The debugger steps at macro-instruction granularity and uses register names:

```python
fabric = soc.fabric
fabric.reset(reload_kernel=True)
fabric.load_input(image)

debugger = fabric.debugger().watch("source", "delta", "output")
debugger.break_at("select input below 128")
debugger.run()
print(debugger.format("delta"))
print(debugger.trace_table(last=10))

debugger.step()
debugger.assert_equal("output", expected)
debugger.export_trace("build/threshold-trace.jsonl")
```

Each step reports its PC, label, instruction family, functional-backend tally,
calibrated elapsed/issue cycles, prefetch waits, resource waits, predicate
population, and the number/range of changed values in watched registers. The
complete schedule can be viewed or exported without executing RTL:

```python
print(debugger.timing_table())
debugger.export_timing("build/threshold-timing.csv")
debugger.export_timing("build/threshold-timing.json")
```

Direct `fabric.write()` is useful for unit-level setup; it is marked as a debug
operation and does not pretend to be an SoC transfer.

## Moving the same kernel to the KV260

```python
kernel.export(
    "build/threshold-kv260",
    config=FabricConfig.deployed_kv260(),
    input_frame=image,
)
```

The bundle contains:

- `program.bin`: source-level little-endian 32-bit ISA words;
- `program.deployed.bin`: the exact post-uploader stream used for timing;
- `program.json` and `listing.txt`: reviewable instruction metadata;
- `manifest.json`: geometry, scratch layout, constants, hashes, and I/O use;
- `kernel.hpp`: a self-contained C++ word array;
- `runner.cpp`: a native `/dev/cereals` application, **only** for
  `config=FabricConfig.release_20260930()` (the 48 × 48 image of 30 September
  2026);
- `input.raw`, when an input is supplied.

`cereals.deploy` emits the generated runner only for `release_20260930()`. The
runner is built on the 48 × 48 `optical_flow_old` driver path, and no generated
runner has been checked on the Cereals v1 image. For the deployed
configuration (the default above) and for any modelled grid, the bundle has the
words, listing and manifest for analysis but no runner. The Cereals v1
programs in `software/*/cereals/` have their own host runners.

The generated runner uses the production driver `upload()` function, so it also
uses the driver's current RAW-hazard insertion policy. Its README contains the
exact native build command.

When the 48 × 48 activity-monitor image is loaded, the generated runner also
prints the board's exact array-active and capture-elapsed counters (Cereals v1
is built without the activity monitor). To compare the Python
schedule with a cycle-by-cycle RTL trace of an exported bundle:

```bash
python tools/kernel_timing/trace_program.py \
  build/algorithm-framework-threshold \
  --out build/algorithm-framework-threshold/rtl-cycle-trace.csv
```

The trace records sequencer state, PC, microstep, commit, prefetch wait,
resource stall, capture state, reduction state, and look-ahead slots on every
clock. It compiles the `CEREALS_PIPELINED_WEST`, `CEREALS_LDG_TILE_BURST`, and
`CEREALS_BCAST_INDEXED` feature set and fails if its command count differs from
the manifest. It has not been re-checked against Cereals v1 for this document;
run it on a bundle of the configuration you want to compare.

## Current boundary and migration path

The public release covers every deployed instruction family, structured
`REPEAT.L0/L1`, named scratch allocation, full and tile-typed uint8 input,
persistent fabric state, scalable square grids, sequential SoC phases, debugging,
and native export. See [the ISA coverage audit](simulator_isa_coverage.md) for the
operation-by-operation boundary.

Three boundaries remain deliberately explicit:

- **Removed instructions are not rejected by `FabricConfig`.** Cereals v1
  retires `SYS.STEP`, `PATCH.E` and `PATCH.HOPS` as reported NOPs, but
  `FabricConfig.cereals_v1()` / `deployed_kv260()` still encodes, simulates and
  times them. The Python model rejects them (`RemovedInstructionError`, raised
  from `Kernel.rtl_words()` as an RTL-compatibility error) only when
  `sim.build_features` says so: through the environment variables
  `CEREALS_NO_SYSTOLIC=1` and `CEREALS_NO_PATCH_MOVE=1`, or with
  `sim.build_features.build_without("systolic", "patch_move")` /
  `set_removed(...)`. Set them when writing for the deployed image, as the RTL
  test runner does. `KernelBuilder.patch_move_east` / `patch_hops` and the
  `SYS.STEP` Type-2 operation exist for the 48 × 48 release and for studies.
- The generic NumPy backend functionally models `SYS.INIT`, `SYS.STEP` and the
  packed `SCALE_CLIP` drain, including signed edge operands, operand-register
  propagation, 24-bit accumulator wrap and seeded rounding. The dedicated
  systolic reference and RTL differential remain the independent correctness
  authorities; the native C++ host simulator now executes the same complete
  `SYS.INIT`/`SYS.STEP`/packed-drain state transition.
- The memory model counts deterministic DMA transactions and uses board timing
  only for exact calibrated payloads, which exist only for the 48 × 48 release.
  On Cereals v1 every transfer is untimed, and the io-boost command lists are
  not modelled. Queue-mode overlap, arbitrary-payload DMA timing, Linux control
  overhead and CPU work remain separate boundaries. Board wall time remains the
  performance authority.

The five Cereals v1 workloads live in `software/`, with their own program
generators and host runners; some use `FabricConfig` and `cereals.timing`
for their cycle models, but none is written with `KernelBuilder` and
`SocSimulator`. Flow, DIP, and PixelRNN should
first be wrapped without changing their mappings, which gives regression cases
for the public interface. fViT can then move its
host softmax and fabric kernels into explicit `SocSimulator` phases. Belief
propagation is the best first algorithm authored directly in the new API: its
message buffers become named registers, CPU normalization is an explicit host
phase, and patch-count scaling can be explored before selecting an FPGA target.
