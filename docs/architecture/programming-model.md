# Programming model and ISA tour

Kernels live in the sequencer's instruction memory. The host launches kernels, not instructions; the sequencer streams each instruction to every patch, expands it over its bit width, and runs hardware loops. Instructions fall into six classes, each with a simple cost.
{: .lead }

## Sequencer and SIMD execution

When the host launches a kernel, the sequencer fetches its instructions and distributes them to every
patch, which applies each instruction to its own scratchpad under the control of the PE predicates.
A Type-1 instruction names the operation, the source and destination addresses, and the width.
Instructions use a two-address form, `Rd ← Rd op Rs`.

To avoid a long global control path, instruction distribution is pipelined across patch columns: as
one column executes an instruction, its control information moves on to the next, so the whole array
sees the same ordered stream without broadcast wires. Adjacent columns execute one cycle apart.

Long-latency instructions, such as reductions and transfers, run alongside Type-1 and Type-2 work: the
sequencer issues the next instruction in the following cycle unless it depends on the operation in
progress.

## Instruction classes

| Class | Representative operations | Issue cost | Typical use |
|---|---|---|---|
| Type-1 | b-bit arithmetic and logic | b cycles | arithmetic, comparisons |
| Movement | copy, constant (`MOV`, `MOVI`) | b cycles | separate destinations, constants |
| Movement | NEWS north, east, south | b cycles | image shifts, filters |
| Movement | NEWS west | b + 2 cycles | image shifts, filters |
| Predicate | update, save, restore | 1 cycle | conditional updates, per-region masks |
| Type-2 | `START`, `MAC`, `SCALE_CLIP` | 1 cycle | matrix products |
| Conversion | `IMPORT`, `EXPORT` | 17 cycles | bit planes ↔ packed int8 |
| Collective | reduction | 14 + 10b cycles | statistics, thresholds, pooling |
| Collective | patch broadcast | b cycles | per-patch values, coarse levels (V < 1) |
| Collective | global broadcast | b + 1 cycles | reduced statistics, constants |
| I/O | `LDG` | 12 cycles per plane | frame input |
| I/O | `LDG.TILE` | 3 cycles per plane | weight tiles |
| I/O | `STG` | 11 cycles per plane to issue | result output |

b is the operand width in bit planes. Costs are issue costs on the deployed 10 × 10-patch Cereals v1
array, from the RTL-calibrated cycle model; reduction, `LDG` and `STG` grow with the number of patch
columns, and on the 8 × 8 grid of the RTL regression they are 12 + 8b, 10 and 9. Cereals v1 also adds
`DIVSTEP` (one division step, b + 1 cycles), the `XOP` prefix (1 cycle) and `IMPORT.REPL.SEL`, and
removes `SYS.STEP`, `PATCH.E` and `PATCH.HOPS`. Complete kernel latency also includes launch,
pipeline fill and dependency waits. Every
instruction is one 32-bit word; the [ISA reference](../ISA.md) gives encodings, hazards and exact
costs.

## Hardware loops

`REPEAT` repeats a block of instructions without unrolling it, and each iteration can advance the
source and destination addresses by signed strides. A compact kernel can therefore walk through
consecutive bit planes, channels, or the regions of [virtual patching](virtual-patching.md). Two loop
levels nest. Control flow and address generation stay inside the accelerator; the host launches
kernels and moves data rather than submitting individual operations.

## Three ways to write a kernel

| Tool | For | Where |
|---|---|---|
| Python `KernelBuilder` | algorithm development: named registers, the functional SoC model, a cycle model calibrated against the RTL, a debugger, export to the board | [`simulation/cereals/`](../../simulation/cereals/), [algorithm development](../algorithm_development.md) |
| Low-level Python IR and NumPy simulator | instruction-level work and validation | [`simulation/sim/`](../../simulation/sim/), [simulator guide](../simulator_programming_guide.md) |
| C++ encoders and host simulator | production applications on the KV260 | [`hardware/fpga/sw/`](../../hardware/fpga/sw/), [`hardware/fpga/linux/`](../../hardware/fpga/linux/) |

The [first-kernel tutorial](../guide/first-kernel.md) starts with the Python builder.

Next: the [workloads](../workloads/index.md) that put all of this together.
