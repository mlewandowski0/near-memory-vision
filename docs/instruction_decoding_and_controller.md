# Instruction decoding and controller

This page describes the current sequencer and host execution contract.
The [ISA reference](ISA.md) owns the opcode and timing tables; the
[architecture page](architecture.md) owns the register map.

## Word format and decode

```text
31        27 26    24 23      20 19        10 9           0
+-----------+--------+----------+------------+------------+
| width - 1 | type   | ALU/sub  | dest       | src/imm    |
+-----------+--------+----------+------------+------------+
     5          3        4          10           10
```

For swept instructions, the width field is the zero-based final plane:
0 means one bit, 31 means 32 bits. Only the exact all-zero word is NOP.
P/PI, global I/O, REPEAT and Type-2 use family-specific field interpretations.

| Type | Family | Main field interpretation |
|---|---|---|
| 000 | S | Two-address register ALU |
| 001 | SI | Register/immediate ALU |
| 010 | REDUCE | Destination is a scalar slot; source is a local plane |
| 011 | COMM | NEWS direction in ALU bits 1:0 |
| 100 | P | Predicate operation, source plane or two EVALP operands |
| 101 | PI | Destination/source fields are row/column masks |
| 110 | S_OP | Global I/O, ABS, SEXT, loops and broadcasts |
| 111 | Type-2 | Shared MAC, corner turns and systolic step |

For LDG/STG, the local address is in dest and the transfer-plane selector
is in src. LDG.TILE additionally uses src bit 6 and tile selector bits 5:3.
PI masks address positions within a patch. REPEAT uses two words: a header
with iteration count minus one and body length minus one, followed by
signed destination/source strides in bits 31:22 and 21:12.

`hardware/rtl/sequencer.sv` expands these words into plane addresses, immediate
bits, ALU controls and valid microinstructions. It consumes the stride
word as data, suppressing opcode side effects even if its bits resemble
another instruction. SI arithmetic immediates use raw_src and are not strided. PI mask fields
use instr_base_dest/src and do receive loop offsets, as do I/O selectors;
use zero strides to keep these constant. Effective fields wrap to ten bits.

## Instruction pipeline

Microinstructions enter the western patch column and propagate east through
registers in `hardware/rtl/small_unit_grid.sv`. Each successive column executes
one cycle later, so the rightmost column executes `PPA_SIZE − 1` cycles after
the first: nine on the deployed Cereals v1 grid of ten patch columns (seven on
the 48 × 48 release). Cereals v1 also registers the column-0 issue bundle
once per patch row (`CEREALS_ISSUE_REG`, forced in its RTL), one more cycle
between the sequencer and the array.

`hardware/rtl/patch_1b.sv` aligns instruction control with synchronous memory
reads from its double-pumped patch BRAM (`hardware/rtl/psmem_dp.sv`) and commits
writes through the predicate mask. The controller
interlocks dependencies on transfers and scalar results. In particular,
lockstep LDG commits its plane across the grid before retirement; consecutive
LDGs and immediate consumers require no manual drain padding.

NEWS west runs against the instruction wavefront: it costs `b+2` cycles with
the pipelined west path of the deployed build, and two issues per plane when it
falls back to the legacy schedule. The west-drain interlock can delay a following NEWS while allowing
independent work. Such waits are part of actual scheduling and must not be
omitted when converting issue counts to complete-kernel latency.

## Launch and completion

Host start and end registers specify instruction indices in the half-open
interval `[start, end)`. EXECUTE launches directly; FIFO_PUSH queues a
descriptor and RUN_FIFO starts queued execution. DONE_COUNT records completed
kernels. Queue status also reports complete input frames, descriptor
occupancy and pending output.

READY/DONE includes the final effects of the kernel: a terminal store
must finish capture, and a terminal reduction must commit its scalar result.
It does not mean output DMA has already consumed the frame. The host must
still request unloading and wait for the output transfer.

STG and STG_ASYNC use the same scheduler-managed capture. Once a snapshot
has been accepted, independent compute can proceed while it drains. LDG,
STG and REDUCE wait for conflicting capture ownership. Each store executes
once, including inside a one-word REPEAT body. Output VALID, DATA and LAST
remain stable while the receiver applies backpressure.

A queued input frame used by LDG is retained through the kernel and popped
at its completion; several LDGs in one kernel select planes from that same
frame. Input frame type must match ordinary versus tile loads. Output frame
ownership persists until the last unload beat is accepted. Store every bit
plane needed by the next consumer because untouched output bits are preserved.

REDUCE streams masked planes to the central reducer. A global result writes
one data-buffer slot; row mode writes PPA_SIZE slots. BROADCAST.PE waits for
an in-flight reduction and a fresh synchronous scalar read. The host can
read the latest reduction register, not arbitrary scalar slots.

## Example: threshold an input byte

This mnemonic example creates a one-bit result for unsigned pixel values
at least 128. The most-significant input bit already represents that test,
so no subtraction, sign extension or predicate manipulation is needed.

```text
0: SETP
1: LDG  Rd=0, plane=7
2: STG  Rs=0, plane=0
```

Execute `[0,3)` with one ordinary input frame, then unload. Only output
bit 0 is defined by this program. To emit complete 0/1 bytes, first allocate
a zero plane with MOVI and store it into output planes 1..7, or explicitly
mask bit 0 in the host consumer. This distinction matters because capture
preserves output bits not written by the kernel.

## Source map

| Concern | Repository file |
|---|---|
| Python encoding | `simulation/sim/simulator_ir.py` |
| Decode, loops, interlocks and completion | `hardware/rtl/sequencer.sv` |
| Column pipeline | `hardware/rtl/small_unit_grid.sv` |
| Patch memory and execution | `hardware/rtl/patch_1b.sv`, `hardware/rtl/psmem_dp.sv` (48 × 48 release: `patch_2b.sv`) |
| Bit-serial arithmetic | `hardware/rtl/alu.sv`, `hardware/rtl/alu_block.sv` |
| AXI register map | `hardware/rtl/hardware_accelerator_slave_lite_v1_0_S_AXI_config.v` |
| Frame ownership and streaming | `hardware/rtl/hardware_accelerator.sv`, `hardware/rtl/input_column_memory.sv`, `hardware/rtl/capture_memory.sv` |
