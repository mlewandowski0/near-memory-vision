# Python simulator ISA coverage

This page is the audit boundary between the deployed Cereals instruction set
and the public Python algorithm framework. “Encodes” means that
`Instruction.encode_rtl()` emits the same 32-bit word consumed by
`hardware/rtl/sequencer.sv`. “Functional” means that
`FunctionalCPUSimulatorGridNumpy` updates array state. “Timed” means that the
command scheduler assigns issue, prefetch, resource-wait and completion cycles.
Those are separate claims.

## Deployed instruction families

| ISA operation | Public construction | RTL encoding | NumPy functional model | Command timing |
|---|---|:---:|:---:|:---:|
| S register ALU: MOV, NOT, OR, AND, XOR, ADD, SUB, NEG | `mov`, `add`, `sub`, `and_`, `or_`, `xor`, `neg` | Yes | Yes | Yes |
| SI immediate ALU | `movi`, `addi`, `subi`, `andi`, `ori`, `xori` | Yes | Yes | Yes |
| Predicate state, memory, logic and PI masks | `setp`, `clrp`, `invp`, predicate helpers | Yes | Yes | Yes |
| NEWS north/east/south/west | `news` | Yes | Yes | Yes |
| Global and per-row reductions | `reduce` | Yes | Yes | Yes, including result/capture dependencies |
| `LDG`, `STG`, `STG_ASYNC` | `load_u8`, `store_u8` | Yes | Yes | Yes |
| `LDG.TILE`, including optimized multi-plane burst | `load_tile` | Yes | Yes, full and tile-typed inputs | Yes |
| `ABS.PE`, `SEXT.PE` | `abs`, `sext` | Yes | Yes | Yes |
| data-buffer and fixed-corner patch broadcasts | `broadcast`, `broadcast_patch` | Yes | Yes | Yes |
| indexed patch broadcast SELECT/LOCAL | `select_broadcast_pe`, `broadcast_local` | Yes | Yes | Yes |
| whole-patch move east `PATCH.HOPS`/`PATCH.E` (48 × 48 release; removed from Cereals v1, see below) | `patch_hops`, `patch_move_east` | Yes | Yes | Yes; the hop count is tracked through the kernel from its reset value |
| `DIVSTEP` (Cereals v1) | `divstep` | Yes | Yes | Yes, `b+1` |
| `XOP` prefix (Cereals v1) | `xop`, `op_ext` | Yes | Yes, narrow and sign-extended sources and the three-address target | Yes, one cycle |
| `REPEAT.L0` and `REPEAT.L1` | `with builder.repeat(...):` | Yes | Yes, including signed raw-field strides and L1→L0 nesting | Yes; dynamic loop-cache replays are expanded in the report |
| NOP | `nop` | Yes | Yes | Yes |

## Native C++ host-simulator audit (28 September 2026)

The native backend now has no known gap for a deployed RTL opcode. “Fixed”
below means this audit added or corrected the functional path. “Modelled” means
the path already existed and was re-covered. “Strict reject” is intentional:
the encoding is reserved/undefined in RTL, or is an internal micro-op that must
not appear as a top-level word.

### Raw opcode classification

| Family / code | RTL meaning | Native C++ status |
|---|---|---|
| S/SI `0000` | OR | Modelled |
| S/SI `0001` | AND | Modelled |
| S/SI `0010` | XOR | Modelled |
| S/SI `0011` | ADD | Modelled |
| S/SI `0100` | SUB | Modelled |
| S/SI `0101` | internal frozen/pass form | Fixed: normalized to the RTL pass operation |
| S/SI `0110` | undefined | Strict reject |
| S/SI `0111` | internal ABS bit operation | Strict reject as a top-level S/SI word; `ABS.PE` is S_OP `0100` |
| S/SI `1000/1001/1010` | OR/AND/XOR aliases | Fixed |
| S/SI `1011` | undefined | Strict reject |
| S/SI `1100` | NEG | Fixed for SI and audited for S |
| S/SI `1101` | undefined | Strict reject |
| S/SI `1110` | NOT | Fixed for SI and audited for S |
| S/SI `1111` | MOV | Modelled |
| COMM `00/01/10/11` | NEWS north/east/south/west | Modelled; in-place source preservation fixed |
| REDUCE `000..011` | global SUM/AND/OR/XOR | Fixed |
| REDUCE `100..111` | per-row SUM/AND/OR/XOR | Fixed, including eight wrapping scalar writes |
| P `0000` | SETP | Modelled |
| P `0010` | INVP | Fixed |
| P `0100/0101/0110` | EVALP OR/AND/XOR | Fixed |
| P `1000/1001/1010` | ORP/ANDP/XORP | Modelled |
| P `1110/1111` | MOVP/STP | Modelled; STP destination routing re-audited |
| other P codes | undefined | Strict reject |
| PI `0000/0001/0010` | row-mask OR/AND/XOR with column mask | Fixed; `dest[y]`, `src[x]`, low bit is index zero |
| other PI codes | undefined | Strict reject |
| S_OP `0000` | LDG / LDG.TILE burst | Modelled; data-register behavior and selector truncation fixed |
| S_OP `0001/0010` | STG / STG_ASYNC | Fixed full data-register capture semantics |
| S_OP `0011` | free | Strict reject |
| S_OP `0100/0101` | ABS / SEXT | Modelled; 32-bit ABS made unsigned-safe |
| S_OP `0110/0111` | REPEAT.L0 / REPEAT.L1 | Fixed nested execution and combined signed offsets |
| S_OP `1000` | BROADCAST.PE | Fixed with host-writable 1,024-word scalar RAM |
| S_OP `1001..1100` | four fixed-corner patch broadcasts | Modelled |
| S_OP `1101/1110` | indexed SELECT / LOCAL | Modelled when the optimized feature is enabled |
| S_OP `1111` | free | Strict reject |
| Type-2 `0001` | START = SYS.INIT | Fixed SYS operand capture; existing START seed retained |
| Type-2 `0010` | MAC | Modelled; signed 24-bit accumulator wrap fixed |
| Type-2 `0011` | SCALE_CLIP = SYS.DRAIN | Modelled |
| Type-2 `0100/0101` | IMPORT / EXPORT | Modelled |
| Type-2 `0110` | SYS.STEP | Fixed |
| Type-2 `0111` | IMPORT.REPL | Modelled |
| Type-2 `1000` | IMPORT.REPL.SEL (Cereals v1) | Modelled under `-DCEREALS_IOB60` |
| other Type-2 codes | unallocated | Strict reject |
| exact word `0x00000000` | NOP | Modelled; repeat offsets never turn it into an operation |

The host model also preserves the RTL rule that REPEAT source offsets apply to
PI masks and I/O selector fields but not to SI immediates. Plain LDG/STG consume
the effective selector's low three bits. All swept addresses and scalar slots
use their deployed ten-bit wrap.

### `InstructionKind` classification

| `InstructionKind` | Native C++ classification | Differential evidence |
|---|---|---|
| `TYPE1`, `TYPE1_IMM` | Modelled/fixed for every public op, widths 1 and 32, plus RTL aliases | `test_type1_all_ops_cover_one_and_thirty_two_bit_widths`, `test_alu_alias_encodings_match_their_canonical_operations` |
| `PREDICATE_STATE` | SET modelled; CLEAR-through-PI and INV fixed/audited | `test_predicate_state_eval_and_immediate_masks_are_bit_exact` |
| `PREDICATE_IO` | MOVP/STP modelled | same predicate differential |
| `PREDICATE_UPDATE` | ANDP/ORP/XORP modelled | same predicate differential |
| `PREDICATE_EVAL` | Fixed | same predicate differential |
| `PREDICATE_IMM` | Fixed, including exact row/column bit ordering | same predicate differential |
| `NEWS` | Modelled; in-place alias behavior fixed | `test_io_news_abs_sext_and_all_broadcast_forms_are_bit_exact` |
| `REDUCTION` | Fixed for all eight operations, 1/32-bit inputs and wrapping row slots | `test_global_and_row_reductions_feed_scalar_broadcast` |
| `LDG`, `STG`, `STG_ASYNC`, `LDG_TILE` | Modelled/fixed data-register, capture and burst behavior | I/O differential plus nested-repeat selector case |
| `ABS`, `SEXT` | Modelled; 32-bit ABS edge fixed | I/O differential |
| `BROADCAST` | Fixed scalar RAM and REDUCE-result path | reduction and I/O differentials |
| `BROADCAST_PATCH` | Modelled for NW/NE/SW/SE | I/O differential |
| `BROADCAST_SELECT`, `BROADCAST_LOCAL` | Modelled | I/O differential |
| `PATCH_HOPS`, `PATCH_MOVE` | Modelled, including predicated write and overlapping ranges | `test_patch_move_east_with_hops_predicate_and_overlap_is_bit_exact` |
| `REPEAT`, `REPEAT_STRIDE` | Fixed L1 -> L0 nesting, signed combined offsets and SI exception; stride word is data, never independently executed | `test_nested_repeat_uses_signed_combined_strides_but_not_for_si_immediates` |
| `TYPE2` deployed subset | START/MAC/SCALE_CLIP/IMPORT/EXPORT/IMPORT.REPL modelled; SYS.INIT/SYS.STEP and 24-bit wrap fixed | `test_systolic_init_step_drain_and_signed_24_bit_wrap_are_bit_exact`; packed regular Type-2 retains its RTL differential evidence |
| `TYPE2` exploration-only subset | Still unmodelled by native C++ because COPY/ADD/SUB/MUL/DIV/PATCH_SUM/MAX/MIN/LUT/APPLY have no RTL word | Export returns/rejects `None`; these are not deployed opcodes |
| `NOP` | Modelled | predicate differential and existing compact-repeat tests |

The binary bridge in `tests/sim/hostsim_differential_main.cpp` seeds identical
state in both implementations and compares all 1,024 PE planes, predicate,
capture, and all scalar slots. `CEREALS_SIM_STRICT=1` is exercised separately
with an undefined ALU code and must terminate rather than silently execute it.

Two Python-versus-RTL disagreements were found and corrected during this audit:
plain LDG/STG selector values after REPEAT striding now truncate to the RTL's
three-bit port, and per-row reduction writes now wrap the ten-bit scalar slot
instead of dropping results above slot 1023. No unresolved disagreement was
observed in the encodable subset covered by the full-state differential. The
regular packed Type-2 NumPy representation remains the documented high-level
abstraction; packed-word scheduling evidence still comes from RTL tests.

`REPEAT` is stored compactly as a header, raw stride word and one body. The
functional trace and timing report contain every executed body occurrence. The
export bundle keeps the compact physical words; it does not replace the loop
with an unrolled program. Destination and source strides apply to the two raw
10-bit fields. This is why SI immediates remain literal, while PI masks and I/O
selectors can move.

`LDG.TILE` accepts either a normal `grid_side × grid_side` byte frame or a
`patch_size × grid_side` tile-typed frame: `60 × 60` and `6 × 60` on the
deployed Cereals v1 grid (`48 × 48` and `6 × 48` on the 48 × 48 release). With
more than eight patch rows the band select has four bits (`src[8]`). A tile frame is replicated
across patch rows on input, and the selected patch-width column band is
replicated across patch columns.

The optimized tile-burst and indexed-broadcast encodings are checked against
`FabricConfig.ldg_tile_burst` and `FabricConfig.bcast_indexed`. A kernel cannot
silently target a firmware profile that lacks those features.

## Type-2 boundary

The Type-2 enum includes both deployed instructions and Python-only exploration
helpers. They must not be combined into one hardware-support claim.

| Type-2 operation | RTL word | Generic NumPy backend | Evidence boundary |
|---|:---:|:---:|---|
| START | Yes, sub-op 1 | Yes; no-op in the unpacked high-level accumulator model | RTL differential tests establish the DSP seed behavior |
| MAC | Yes, sub-op 2 | Yes | High-level patch-value semantics; RTL tests cover packed lanes |
| SCALE_CLIP | Yes, sub-op 3 | Yes | Signed round, shift and clipping modeled |
| IMPORT_T1 / EXPORT_T1 | Yes, sub-ops 4/5 | Yes | High-level corner-turn state; RTL tests cover packed words |
| IMPORT_REPL | Yes, sub-op 7 | Yes, same values as IMPORT_T1 | RTL tests cover the optimized replication schedule |
| IMPORT_REPL_SEL | Yes, sub-op 8 (Cereals v1) | Yes | Selected PE's byte in every lane, select advances by one PE; `tests/sim/test_import_repl_sel.py` |
| SYS.INIT / SYS.STEP | Yes, sub-ops 1/6 | Yes | Packed signed edge taps, operand-register wavefront, 24-bit accumulators and seeded state modeled. `SYS.STEP` is not built in Cereals v1 (see below) |
| COPY, ADD, SUB, MUL, DIV, PATCH_SUM/MAX/MIN, LUT, APPLY | No | Yes | Python exploration operations only; native export rejects them |

The generic backend folds the RTL column-skewed instruction pipeline into an
architectural tile-instruction transition: A advances east with the instruction,
while B advances one patch row per `SYS` issue. `SYS.INIT` seeds the physical
rounding bias and clocks the edge operands, `SYS.STEP` performs the four-lane
outer product with signed int8 operands and 24-bit wrap, and a following
`SCALE_CLIP` drains one packed 32-bit word per patch. The result is checked
against the independent GEMM reference for back-to-back tiles. This is a
functional ISA model; operand staging cost, DMA service and full sequencer
wall-time remain separate performance boundaries.

## Instructions removed from Cereals v1

Cereals v1 is built without the systolic step and the whole-patch move
(`CEREALS_NO_SYSTOLIC`, `CEREALS_NO_PATCH_MOVE`): `SYS.STEP`, `PATCH.E` and
`PATCH.HOPS` retire there as one-cycle NOPs and set REMOVED_OP. The Python model
still encodes, simulates and times them under every `FabricConfig`, including
`cereals_v1()` / `deployed_kv260()`. It rejects them (`RemovedInstructionError`)
only when `sim.build_features` removes them: the environment variables
`CEREALS_NO_SYSTOLIC=1` / `CEREALS_NO_PATCH_MOVE=1`, or `build_without(...)` /
`set_removed(...)`. The rows above describe what the model supports, not what the
deployed image executes. See [algorithm development](algorithm_development.md),
current boundary.

## Automated audit

`tests/sim/test_isa_coverage.py` requires an explicit encoding sample for every
`InstructionKind`; adding a new kind without classifying it fails the test. It
also verifies the complete Type-2 partition and exercises compact and nested
REPEAT, SI literal behavior, tile-frame geometry, indexed broadcast, target
feature gates, and the complete `SYS.INIT` → repeated `SYS.STEP` → packed drain
path. `tests/sim/test_hostsim_isa_differential.py` compiles the independent C++
backend and performs the complete-state comparisons listed above.

Run the audit and the complete simulator suite with:

```bash
PYTHONPATH=simulation .venv/bin/pytest \
  tests/sim/test_isa_coverage.py \
  tests/sim/test_hostsim_isa_differential.py -q
make test-sim
```

The instruction scheduler remains an analytical mirror. Board wall time and RTL
cycle traces remain the performance authority, especially for multi-word loop
redirects, queue overlap, and the systolic path.
