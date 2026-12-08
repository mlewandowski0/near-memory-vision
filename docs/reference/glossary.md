# Glossary

**Bit plane.** One address of the patch memory: a word holding the same bit of every PE in the patch.
A b-bit value occupies b consecutive bit planes, least-significant bit first.
See [patches](../architecture/patches.md).

**Bit-serial.** Processing one bit of an operand per cycle. A b-bit operation takes b cycles.

**BCAST.PATCH (patch broadcast).** Copies the value of one corner PE of each patch to all 36 PEs of
that patch, in b cycles.

**BROADCAST.PE (global broadcast).** Sends a scalar from the sequencer's buffer to every PE, one bit
per cycle, in b + 1 cycles.

**CEREALS.** The code name of the project, kept in code identifiers: the `cereals` Python package,
`CEREALS_*` RTL defines, the `/dev/cereals` Linux device.

**Component area.** Synthesized logic plus SRAM macro area, without routing and whitespace. A placed
and routed die is about 2.2 times larger.

**Corner turn.** The transposition between bit planes and packed words, done by `IMPORT` and `EXPORT`.

**Cycle-level model.** A model of the array that counts cycles per instruction class; it reproduces RTL
cycle counts and attributes time. See [how to read our numbers](../results/reading-numbers.md).

**FLAG.** SCAMP's per-pixel condition register; Cereals's predicate plays the same role.

**`IMPORT` / `EXPORT`.** Type-2 instructions that turn 8 bit planes into 9 packed int8 words, and back,
in 17 cycles each.

**KV260.** The AMD Kria KV260 Vision AI Starter Kit: a Zynq UltraScale+ device with four Cortex-A53
cores and programmable logic, on which the prototype runs.

**LDG / STG.** Instructions that move one bit plane between every PE and the input or capture buffer.
DMA moves those buffers to and from host memory.

**M.** Bits of memory per PE (1,024 on the prototype).

**MAC lane.** One shared signed int8 multiply–accumulate unit with a 24-bit accumulator. Each patch has
T of them (four on the prototype).

**NEWS.** North, east, west, south: an instruction that reads a value from the neighbouring PE,
shifting a whole bit plane by one PE. It crosses patch borders.

**P.** Number of patches (100 on the deployed Cereals v1, as 10 × 10; 64, as 8 × 8, on the 30 September 2026 image).

**Patch.** S × S PEs sharing one wide memory, a data register, NEWS links to neighbouring patches, and
T MAC lanes. The prototype's patches are 6 × 6.

**PE (processing element).** A 1-bit ALU with carry and predicate state and its own column of M bits.

**PPA (pixel-processor array).** A grid of PEs, one per pixel of an image sensor, executing one
instruction stream. SCAMP is the best-known example. See the [primer](../motivation/ppa-primer.md).

**Predicate.** A 1-bit register per PE; when it is 0, the PE does not write the results of ordinary
instructions. See [predication](../architecture/predication.md).

**REDUCE.** Combines a value from every selected PE (sum, AND, OR or XOR) into one scalar, or one per
row of patches, in the central reducer.

**`REPEAT`.** A hardware loop over a block of instructions, with signed address strides per iteration.

**S.** Patch side, in PEs (6 on the prototype).

**`SCALE_CLIP`.** Shifts each accumulator right and clamps it to int8: the requantisation step.

**Seam.** The edge of the block of pixels held by one PE. A one-pixel shift of the logical image uses
`MOV` between regions inside a PE and NEWS across seams.

**Sequencer.** The controller that holds kernels, issues instructions to all patches, runs loops and
reductions, and talks to the host.

**T.** MAC lanes per patch (4 on the prototype).

**Type-1.** Bit-serial execution on every PE: logic, arithmetic, copies, NEWS, predicates.

**Type-2.** Word-parallel int8 execution on the shared MAC lanes of each patch, over the same memory.

**V.** Logical image locations per PE. V > 1 holds several pixels in each PE; V < 1 spreads one pixel
over several PEs. A stage fits when V · Σ b<sub>i</sub> ≤ M. See [the budget](../design/budget.md).

**Virtual patching.** The software-defined mapping between image locations and PEs, which lets a small
array process large images or give one pixel the memory of several PEs. See
[virtual patching](../architecture/virtual-patching.md).

**Virtual region.** The part of a PE's memory that holds one logical pixel when V > 1.
