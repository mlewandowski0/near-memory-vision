from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

from .golden_module import ALUOps, NEWS_DIR


class InstructionKind(str, Enum):
    TYPE1 = "type1"
    TYPE1_IMM = "type1_imm"

    # Predicate operations, split by operand shape:
    #   PREDICATE_STATE   — no operands; SET/CLEAR/INV
    #   PREDICATE_IO      — predicate <-> memory transfer
    #                       LOAD:  pred       <- mem[rs1]
    #                       STORE: mem[rd]    <- pred (predicated write)
    #   PREDICATE_UPDATE  — pred <- pred OP mem[rs1];  OP in {AND, OR, XOR}
    #   PREDICATE_EVAL    — pred <- mem[rs1] OP mem[rs2]; OP in {AND, OR, XOR}
    #   PREDICATE_IMM     — pred <- imm1 OP imm2 (unchanged shape)
    PREDICATE_STATE = "predicate_state"
    PREDICATE_IO = "predicate_io"
    PREDICATE_UPDATE = "predicate_update"
    PREDICATE_EVAL = "predicate_eval"
    PREDICATE_IMM = "predicate_imm"

    NEWS = "news"
    REDUCTION = "reduction"
    LDG = "ldg"
    STG = "stg"
    # STG_ASYNC: same semantics as STG (mem[Rs] -> data_register, then
    # data_register -> AXI output buffer via capture_memory) but the
    # sequencer advances the PC after the systolic latch phase rather
    # than waiting for the capture drain. Numpy reference uses the same
    # STG_PE body — the difference is timing-only.
    STG_ASYNC = "stg_async"
    LDG_TILE = "ldg_tile"
    # ABS.PE Rd, Rs, #bits — bit-serial conditional negate.
    # Encoded under the S_OP family with alu_op = 4'b0100 (sign-capture sub-op,
    # which the sequencer expands into 1 capture cycle + `bits` ABS bit-op
    # cycles). See research/archive/development_notes/rtl_extensions_for_foveated_transformer.md Phase 1.
    ABS = "abs"
    # SEXT.PE Rd, Rs, #bits — frozen-operand MOV (sign-extend FILL). Writes
    # mem[Rs] into each of mem[Rd], mem[Rd+1], ..., mem[Rd+bits-1]. Used to
    # fill the upper bits of a sign-extended value after copying the low bits
    # with a normal MOV. Encoded under S_OP, alu_op = 4'b0101.
    SEXT = "sext"
    # BROADCAST.PE Rd, #bits, <data_buffer_word_addr> — host-side constant
    # broadcast. The sequencer reads one 32-bit word from its data_buffer at
    # the supplied address, then writes the lowest `bits` bits of that word
    # into mem[Rd..Rd+bits] of every (predicate-active) PE. Encoded under
    # S_OP, alu_op = 4'b1000.
    BROADCAST = "broadcast"
    # BCAST.PATCH.{NW,NE,SW,SE} Rd, Rs, #bits — per-patch corner-PE
    # broadcast. Reads one bit per cycle from a fixed corner-PE of every
    # patch and writes that bit to mem[Rd+k] in every PE of the same patch.
    # Encoded under S_OP with alu_op = 4'b1001..1100; the corner is the
    # `corner` field on the Instruction's metadata. Phase 4 §8.1.
    BROADCAST_PATCH = "broadcast_patch"
    BROADCAST_SELECT = "broadcast_select"
    BROADCAST_LOCAL = "broadcast_local"
    # PATCH.E Rd, Rs, #bits — move each bit-plane k whole patches east (zeros enter at the west
    # edge), k set by PATCH.HOPS. Predicated write. S_OP sub-ops 0011 / 1111; bits * (k + 1) cycles.
    PATCH_MOVE = "patch_move"
    PATCH_HOPS = "patch_hops"
    REPEAT = "repeat"
    REPEAT_STRIDE = "repeat_stride"
    TYPE2 = "type2"
    NOP = "nop"
    # XOP prefix (io-boost): P_OP, alu_op = 4'b0011. Modifies the next Type-1
    # macro only: source width n with zero/sign extension, and a three-address
    # write target C. Fields: rd = C (REPEAT-strided like any destination);
    # imm = n | sign_extend << 5 | three_address << 6 (raw, never strided).
    XOP = "xop"


class PatchCorner(str, Enum):
    """The four BCAST.PATCH corner-PE selections."""
    NW = "nw"   # PE(0,    0)       — alu_op = 4'b1001
    NE = "ne"   # PE(0,    N-1)     — alu_op = 4'b1010
    SW = "sw"   # PE(N-1,  0)       — alu_op = 4'b1011
    SE = "se"   # PE(N-1,  N-1)     — alu_op = 4'b1100


class RepeatLevel(int, Enum):
    """The two hardware loop frames (L0 is the inner frame)."""

    L0 = 0
    L1 = 1


_BCAST_PATCH_ALU = {
    PatchCorner.NW: 0b1001,
    PatchCorner.NE: 0b1010,
    PatchCorner.SW: 0b1011,
    PatchCorner.SE: 0b1100,
}


class PredicateStateOp(str, Enum):
    """Pure predicate-register state changes — no operands."""
    SET = "set"
    CLEAR = "clear"
    INV = "inv"


class PredicateIOOp(str, Enum):
    """Predicate <-> memory transfers."""
    LOAD = "load"    # pred       <- mem[rs1]
    STORE = "store"  # mem[rd]    <- pred (predicated write)


# PREDICATE_UPDATE, PREDICATE_EVAL, and PREDICATE_IMM all use a logic op drawn
# from ALUOps.{AND, OR, XOR}. Anything else is rejected by validate().
_PREDICATE_LOGIC_OPS = {ALUOps.AND, ALUOps.OR, ALUOps.XOR}


class ReductionOp(str, Enum):
    SUM = "sum"
    AND = "and"
    OR = "or"
    XOR = "xor"
    # Per-PPA-row variants (Phase 3): instead of collapsing the 8 per-row
    # chain outputs into a single global scalar, the reduction tree keeps
    # PPA_SIZE independent accumulators and emits them sequentially. The
    # sequencer parks them at data_buffer[slot..slot+PPA_SIZE-1].
    SUM_ROW = "sum_row"
    AND_ROW = "and_row"
    OR_ROW = "or_row"
    XOR_ROW = "xor_row"


class Type2Op(str, Enum):
    IMPORT_T1 = "import_t1"
    # IMPORT_REPL: IMPORT whose source planes are LANE-REPLICATED (the same int8 in every PE of
    # the patch) — the activation-broadcast case. Every packed word it would produce is identical,
    # so the hardware builds ONE and stamps it across all NWORDS destinations: 17 micro-cycles
    # instead of the build-register sweep's 81. Memory image is identical to IMPORT_T1 of the same
    # source, so it is safe to substitute wherever the replication precondition holds — and under
    # CORNER_TURN_STYLE=0 it decodes to the staged IMPORT unchanged.
    IMPORT_REPL = "import_repl"
    # IMPORT_REPL_SEL (cereals-v1, Type-2 sub-op 8): IMPORT.REPL whose lanes all take the BCAST.SELECT PE's byte,
    # so the source need not be replicated first (same packed words as BCAST.LOCAL + IMPORT_REPL, 17 cycles).
    # The select then advances by one PE, wrapping at the patch size.
    IMPORT_REPL_SEL = "import_repl_sel"
    EXPORT_T1 = "export_t1"
    START = "start"           # seed the DSP accumulators with the round bias (RTL sidecar; round-in-DSP)
    COPY = "copy"
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    MAC = "mac"               # fused multiply-accumulate: rd += rs1*rs2 (DSP P-reg model)
    SCALE_CLIP = "scale_clip" # signed round-shift (x + 2^(s-1)) >> s, then clip to width
    # Systolic GEMM (output-stationary). SYS.INIT reuses the RTL's START sub-op -- it already seeds
    # the round bias -- but unlike START it CARRIES the staging addresses, because the prefill zero
    # word it reads is what flushes the operand pipeline. SYS.DRAIN is plain SCALE_CLIP.
    SYS_INIT = "sys_init"
    SYS_STEP = "sys_step"
    DIV = "div"
    PATCH_SUM = "patch_sum"
    PATCH_MAX = "patch_max"
    PATCH_MIN = "patch_min"
    LUT = "lut"
    APPLY = "apply"


S_INSTR_TYPE = 0
SI_INSTR_TYPE = 1
REDUCE_OP = 2
COMM_OP = 3
P_OP = 4
PI_OP = 5
S_OP = 6
TYPE2_OP = 7   # 3'b111 — Type-2 DSP MAC family (patch sidecar)

# Type-2 sub-op codes in the ALU_operation field, matching the patch sidecar decode
# (rtl/patch_2b.sv): 1 START (seed round), 2 MAC, 3 SCALE_CLIP, 4 IMPORT, 5 EXPORT, 6 SYS.STEP.
# Systolic adds exactly ONE new sub-op: SYS.INIT is START (sub-op 1, already seeds the round bias)
# and SYS.DRAIN is SCALE_CLIP (sub-op 3).
_TYPE2_SUBOP = {
    Type2Op.START: 1,
    Type2Op.MAC: 2,
    Type2Op.SCALE_CLIP: 3,
    Type2Op.IMPORT_T1: 4,
    Type2Op.EXPORT_T1: 5,
    Type2Op.IMPORT_REPL: 7,
    Type2Op.IMPORT_REPL_SEL: 8,
    Type2Op.SYS_INIT: 1,
    Type2Op.SYS_STEP: 6,
}

ALU_MOV = 0xF
ALU_NOT = 0xE

_REDUCE_ALU = {
    ReductionOp.SUM: 0,
    ReductionOp.AND: 1,
    ReductionOp.OR: 2,
    ReductionOp.XOR: 3,
    # Row variants: ALU bit 2 set selects the row-family in reduction_tree.sv.
    # Bits [1:0] still pick SUM/AND/OR/XOR semantics within the family.
    ReductionOp.SUM_ROW: 0b0100,
    ReductionOp.AND_ROW: 0b0101,
    ReductionOp.OR_ROW:  0b0110,
    ReductionOp.XOR_ROW: 0b0111,
}

_ROW_REDUCTION_OPS = {
    ReductionOp.SUM_ROW,
    ReductionOp.AND_ROW,
    ReductionOp.OR_ROW,
    ReductionOp.XOR_ROW,
}

_NEWS_ALU = {
    NEWS_DIR.NORTH: 0,
    NEWS_DIR.EAST: 1,
    NEWS_DIR.SOUTH: 2,
    NEWS_DIR.WEST: 3,
}


@dataclass
class Instruction:
    kind: InstructionKind
    op: Any = None
    rd: Optional[int] = None
    rs1: Optional[int] = None
    rs2: Optional[int] = None
    imm: Optional[int] = None
    bits: int = 1
    patch_mask: Optional[Sequence[Sequence[int]]] = None
    name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self, memory_size: Optional[int] = None, imm_width: Optional[int] = None) -> None:
        if self.bits < 0:
            raise ValueError("bits must be non-negative")

        if self.kind == InstructionKind.REPEAT:
            level = self.op if isinstance(self.op, RepeatLevel) else RepeatLevel(self.op)
            iterations = int(self.metadata.get("iterations", 0))
            body_length = int(self.metadata.get("body_length", 0))
            if not 1 <= iterations <= 1024:
                raise ValueError("REPEAT iterations must be in 1..1024")
            if not 1 <= body_length <= 1024:
                raise ValueError("REPEAT body length must be in 1..1024 words")
            if level not in (RepeatLevel.L0, RepeatLevel.L1):
                raise ValueError("REPEAT level must be L0 or L1")
        elif self.kind == InstructionKind.REPEAT_STRIDE:
            for key in ("destination_stride", "source_stride"):
                value = int(self.metadata.get(key, 0))
                if not -512 <= value <= 511:
                    raise ValueError(f"{key} must fit the signed 10-bit field")
        elif self.kind == InstructionKind.LDG_TILE:
            tile = int(self.metadata.get("tile", -1))
            first_bit = int(self.metadata.get("first_bit", -1))
            if not 0 <= tile <= 15:
                # 8..15 set src[8] (band bit 3): bands 8 and 9 of a 60 x 60 cereals-v1 image. Builds with at most
                # 8 patch columns ignore src[8]; the framework rejects a band outside the target (cereals.program).
                raise ValueError("LDG.TILE tile must be in 0..15")
            if not 0 <= first_bit <= 7 or not 1 <= self.bits <= 8 or first_bit + self.bits > 8:
                raise ValueError("LDG.TILE must select 1..8 byte-contained planes")

        for field_name in ("rd", "rs1", "rs2"):
            value = getattr(self, field_name)
            if value is None:
                continue
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")
            if value >= (1 << 10):
                raise ValueError(f"{field_name} exceeds the 10-bit ISA field")

        if self.kind == InstructionKind.PREDICATE_IO:
            predicate_op = (
                self.op if isinstance(self.op, PredicateIOOp) else PredicateIOOp(self.op)
            )
            address_fields = ("rs1",) if predicate_op == PredicateIOOp.LOAD else ("rd",)
        elif self.kind == InstructionKind.TYPE2:
            address_fields = tuple(
                field_name for field_name in ("rd", "rs1", "rs2")
                if getattr(self, field_name) is not None
            )
        else:
            address_fields = {
                InstructionKind.TYPE1: ("rd", "rs1"),
                InstructionKind.TYPE1_IMM: ("rd",),
                InstructionKind.PREDICATE_UPDATE: ("rs1",),
                InstructionKind.PREDICATE_EVAL: ("rs1", "rs2"),
                InstructionKind.NEWS: ("rd", "rs1"),
                InstructionKind.REDUCTION: ("rs1",),
                InstructionKind.LDG: ("rd",),
                InstructionKind.LDG_TILE: ("rd",),
                InstructionKind.STG: ("rs1",),
                InstructionKind.STG_ASYNC: ("rs1",),
                InstructionKind.ABS: ("rd", "rs1"),
                InstructionKind.SEXT: ("rd", "rs1"),
                InstructionKind.BROADCAST: ("rd",),
                InstructionKind.BROADCAST_PATCH: ("rd", "rs1"),
                InstructionKind.BROADCAST_LOCAL: ("rd", "rs1"),
                InstructionKind.PATCH_MOVE: ("rd", "rs1"),
            }.get(self.kind, ())
        if memory_size is not None:
            for field_name in address_fields:
                value = getattr(self, field_name)
                if value is not None and value + max(self.bits, 1) > memory_size:
                    raise ValueError(f"{field_name}+bits exceeds memory size")

        if self.imm is not None:
            if self.imm < 0:
                raise ValueError("imm must be non-negative")
            if imm_width is not None and self.imm >= (1 << imm_width):
                raise ValueError("imm exceeds IMM_WIDTH")
        if self.kind in (InstructionKind.LDG, InstructionKind.STG, InstructionKind.STG_ASYNC):
            if self.imm is None or not 0 <= self.imm <= 7:
                raise ValueError("LDG/STG bit index must be in 0..7")

    # Every InstructionKind whose RTL micro-sweep length comes from the
    # five-bit field. A4 freezes that field as (width - 1), giving an exact
    # programmer-visible range of 1..32 planes. An intentional no-op is the
    # exact all-zero word produced by Program.nop(). Kinds whose sweep ignores
    # `bits` (predicates, LDG/STG, Type-2) retain their legacy raw field.
    _BITS_SWEPT_KINDS = frozenset({
        "TYPE1", "TYPE1_IMM", "NEWS", "REDUCTION",
        "ABS", "SEXT", "BROADCAST", "BROADCAST_PATCH", "BROADCAST_LOCAL", "PATCH_MOVE",
    })

    def encode_rtl(self) -> Optional[int]:
        """Best-effort RTL macro-instruction encoding for hardware-like ops.

        The deployed Type-2 subset is encoded. Python-only Type-2 exploration
        helpers such as APPLY and LUT return ``None``.

        Raises :class:`sim.build_features.RemovedInstructionError` for an instruction the modelled RTL build
        has removed (iob60: SYS.STEP, PATCH.E, PATCH.HOPS).
        """
        from .build_features import check_instruction
        check_instruction(self)
        is_bits_swept = self.kind.name in self._BITS_SWEPT_KINDS
        if is_bits_swept and not (1 <= self.bits <= 32):
            raise ValueError(
                f"{self.kind.name} with bits={self.bits} is not encodable: the "
                f"width must be in 1..32. Use Program.nop() for an intentional "
                f"no-op."
            )
        bits = ((self.bits - 1) if is_bits_swept else self.bits) & 0x1F
        rd = (self.rd or 0) & 0x3FF

        if self.kind == InstructionKind.TYPE1:
            op = self.op.value if isinstance(self.op, ALUOps) else int(self.op)
            rs = (self.rs1 or 0) & 0x3FF
            return (bits << 27) | (S_INSTR_TYPE << 24) | (op << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.TYPE1_IMM:
            op = self.op.value if isinstance(self.op, ALUOps) else int(self.op)
            imm = (self.imm or 0) & 0x3FF
            return (bits << 27) | (SI_INSTR_TYPE << 24) | (op << 20) | (rd << 10) | imm

        if self.kind == InstructionKind.PREDICATE_IMM:
            op = self.op.value if isinstance(self.op, ALUOps) else int(self.op)
            imm1 = (self.rd if self.rd is not None else self.metadata.get("imm1_word", 0)) & 0x3FF
            imm2 = (self.rs1 if self.rs1 is not None else self.metadata.get("imm2_word", 0)) & 0x3FF
            return (bits << 27) | (PI_OP << 24) | (op << 20) | (imm1 << 10) | imm2

        if self.kind == InstructionKind.PREDICATE_STATE:
            # Sequencer's P_INSTR_TYPE state-only branch:
            #   alu_in_a = predicate_reg, alu_in_b = '1
            #     SETP -> OR (0b0000)  : pred | 1s = 1s
            #     INVP -> XOR (0b0010) : pred ^ 1s = ~pred
            # CLRP can't ride P_OP under this wiring (no path to '0 on B),
            # so we synthesise it as a PI_OP with AND, imm1=imm2=0 which the
            # patch's predicate_imm mux evaluates to all-zeros.
            op = self.op if isinstance(self.op, PredicateStateOp) else PredicateStateOp(self.op)
            if op == PredicateStateOp.SET:
                return (bits << 27) | (P_OP << 24) | (ALUOps.OR.value << 20)
            if op == PredicateStateOp.INV:
                return (bits << 27) | (P_OP << 24) | (ALUOps.XOR.value << 20)
            if op == PredicateStateOp.CLEAR:
                return (bits << 27) | (PI_OP << 24) | (ALUOps.AND.value << 20)
            return None

        if self.kind == InstructionKind.PREDICATE_UPDATE:
            # ANDP/ORP/XORP rs1: pred <- pred OP mem[rs1].
            # ALU code carries bit[3]=1 as the "memory variant" flag the
            # sequencer dispatches on; alu.sv aliases 0b1xxx back to OR/AND/XOR.
            # The sequencer routes our src field into dest_addr so the patch's
            # scratchpad2 port-A reads mem[rs1] onto read_data_src2 (=alu_in_b).
            op = self.op if isinstance(self.op, ALUOps) else ALUOps(int(self.op))
            alu_code = 0b1000 | (op.value & 0b111)
            rs = (self.rs1 or 0) & 0x3FF
            return (bits << 27) | (P_OP << 24) | (alu_code << 20) | rs

        if self.kind == InstructionKind.PREDICATE_IO:
            # Both MOVP and STP carry the memory address in the src field
            # (bits 9:0). The sequencer's P_INSTR_TYPE case routes
            # instr_base_src into either `operand` (MOVP -> scratchpad port-A
            # read) or `dest_addr` (STP -> scratchpad2 port-B write). Putting
            # the address anywhere else (e.g. in instr_base_dest) makes the
            # sequencer use a stale 0, which silently corrupts the test.
            op = self.op if isinstance(self.op, PredicateIOOp) else PredicateIOOp(self.op)
            if op == PredicateIOOp.LOAD:
                # MOVP rs1: pred <- mem[rs1].
                # Encoded as P_OP + ALU=NOT (sequencer rewrites NOT -> MOV
                # before the ALU sees it, so the ALU computes identity).
                rs = (self.rs1 or 0) & 0x3FF
                return (bits << 27) | (P_OP << 24) | (ALU_NOT << 20) | rs
            elif op == PredicateIOOp.STORE:
                # STP rd: mem[rd] <- pred. ALU=MOV (identity); sequencer
                # routes src field into dest_addr for the BRAM write port.
                return (bits << 27) | (P_OP << 24) | (ALU_MOV << 20) | rd
            return None

        if self.kind == InstructionKind.XOP:
            return (P_OP << 24) | (0b0011 << 20) | (rd << 10) | (int(self.imm or 0) & 0x7F)

        if self.kind == InstructionKind.PREDICATE_EVAL:
            # EVALP pred <- mem[rs1] OP mem[rs2].
            # Encoded ALU codes: 0100 = OR, 0101 = AND, 0110 = XOR (low
            # 2 bits = ALUOps value, high 2 bits = 01 selects the EVALP
            # family — disjoint from SETP/INVP/CLRP and ANDP/ORP/XORP).
            # dest field = Rs1 (sequencer routes to `operand` so
            # scratchpad port A reads mem[Rs1]).
            # src field  = Rs2 (sequencer routes to `dest_addr` so
            # scratchpad2 port A reads mem[Rs2]).
            op = self.op if isinstance(self.op, ALUOps) else ALUOps(int(self.op))
            if op not in _PREDICATE_LOGIC_OPS:
                raise ValueError(f"EVALP op must be AND/OR/XOR, got {op}")
            alu_code = 0b0100 | (op.value & 0b011)
            rs1 = (self.rs1 or 0) & 0x3FF
            rs2 = (self.rs2 or 0) & 0x3FF
            return (bits << 27) | (P_OP << 24) | (alu_code << 20) | (rs1 << 10) | rs2

        if self.kind == InstructionKind.NEWS:
            direction = self.op if isinstance(self.op, NEWS_DIR) else NEWS_DIR[self.op]
            rs = (self.rs1 or 0) & 0x3FF
            return (bits << 27) | (COMM_OP << 24) | (_NEWS_ALU[direction] << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.REDUCTION:
            # Phase 3 result-buffer path: the `rd` field encodes the
            # data_buffer slot the sequencer should park the result in once
            # the reduction tree finishes (default 0 to preserve the legacy
            # encoding of programs that don't use the slot).
            op = self.op if isinstance(self.op, ReductionOp) else ReductionOp(self.op)
            rs = (self.rs1 or 0) & 0x3FF
            return (bits << 27) | (REDUCE_OP << 24) | (_REDUCE_ALU[op] << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.ABS:
            # S_OP family (3'b110), sub-op = 4'b0100. The patch decodes:
            #   counter == 0          -> sign-capture (read mem[Rs+bits-1] into
            #                            sign_latch; no BRAM write)
            #   counter in [1..bits]  -> ABS bit-op (ALU.0111: out = (a^b)+cin)
            # `bits` field holds the operand width. dest_field = Rd, src = Rs.
            rd = (self.rd or 0) & 0x3FF
            rs = (self.rs1 or 0) & 0x3FF
            return (bits << 27) | (S_OP << 24) | (0x4 << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.SEXT:
            # S_OP family, sub-op = 4'b0101. Frozen-operand MOV: writes mem[Rs]
            # into mem[Rd..Rd+bits-1]. `bits` cycles total. Caller passes Rs as
            # the address of the sign-bit plane to broadcast.
            rd = (self.rd or 0) & 0x3FF
            rs = (self.rs1 or 0) & 0x3FF
            return (bits << 27) | (S_OP << 24) | (0x5 << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.BROADCAST:
            # S_OP family, sub-op = 4'b1000. The `bits` field controls the
            # broadcast width (number of bits drawn from data_buffer[mem_src]
            # to write into mem[Rd..Rd+bits]). dest_field = Rd, src = mem_src.
            rd = (self.rd or 0) & 0x3FF
            mem_src = (self.imm if self.imm is not None else 0) & 0x3FF
            return (bits << 27) | (S_OP << 24) | (0x8 << 20) | (rd << 10) | mem_src

        if self.kind == InstructionKind.BROADCAST_PATCH:
            # S_OP family, sub-op = 4'b1001 (NW), 1010 (NE), 1011 (SW), 1100 (SE).
            # Per-patch corner-PE broadcast — see PatchCorner.
            corner = self.op if isinstance(self.op, PatchCorner) else PatchCorner(self.op)
            sub_op = _BCAST_PATCH_ALU[corner]
            rd = (self.rd or 0) & 0x3FF
            rs = (self.rs1 or 0) & 0x3FF
            return (bits << 27) | (S_OP << 24) | (sub_op << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.LDG_TILE:
            # Single-plane LDG.TILE retains the legacy raw bits field of one.
            # The optimized burst form sets src[7:6]=11 and uses width-minus-one.
            tile = int(self.metadata["tile"])
            first_bit = int(self.metadata["first_bit"])
            burst = bool(self.metadata.get("burst", self.bits > 1))
            raw_bits = (self.bits - 1) if burst else 1
            selector = ((0xC0 if burst else 0x40) | ((tile & 8) << 5) | ((tile & 7) << 3) | first_bit)
            return ((raw_bits & 0x1F) << 27) | (S_OP << 24) | (rd << 10) | selector

        if self.kind == InstructionKind.BROADCAST_SELECT:
            selector = int(self.imm or 0) & 0x3FF
            return (S_OP << 24) | (0xD << 20) | selector

        if self.kind == InstructionKind.BROADCAST_LOCAL:
            rs = int(self.rs1 or 0) & 0x3FF
            return (bits << 27) | (S_OP << 24) | (0xE << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.PATCH_MOVE:
            rs = int(self.rs1 or 0) & 0x3FF
            return (bits << 27) | (S_OP << 24) | (0x3 << 20) | (rd << 10) | rs

        if self.kind == InstructionKind.PATCH_HOPS:
            return (S_OP << 24) | (0xF << 20) | (int(self.imm or 0) & 0x3FF)

        if self.kind == InstructionKind.REPEAT:
            level = self.op if isinstance(self.op, RepeatLevel) else RepeatLevel(self.op)
            iterations = int(self.metadata["iterations"])
            body_length = int(self.metadata["body_length"])
            sub_op = 0x6 + int(level.value)
            return (S_OP << 24) | (sub_op << 20) | ((iterations - 1) << 10) | (body_length - 1)

        if self.kind == InstructionKind.REPEAT_STRIDE:
            destination_stride = int(self.metadata.get("destination_stride", 0)) & 0x3FF
            source_stride = int(self.metadata.get("source_stride", 0)) & 0x3FF
            return (destination_stride << 22) | (source_stride << 12)

        if self.kind in (InstructionKind.LDG, InstructionKind.STG, InstructionKind.STG_ASYNC):
            # S_OP ALU codes: 0 = LDG, 1 = STG (sync), 2 = STG_ASYNC.
            #
            # Encoding shape (matches docs §3.7):
            #   dest field (bits 19:10) holds the memory address —
            #     LDG: Rd (= mem write destination)
            #     STG / STG_ASYNC: Rs (= mem read source)
            #   src field (bits 9:0) holds bit_index for the column memory
            #     packers/unpackers (sequencer routes its low 3 bits to
            #     target_bit_index_in/out).
            #
            # The patch-side BRAM read port for STG is addressed by
            # `in_operand`, so the sequencer also has to mirror this slot
            # into operand for STG/STG_ASYNC — see rtl/sequencer.sv's
            # S_OP case.
            if self.kind == InstructionKind.LDG:
                alu = 0
                dest_field = (self.rd or 0) & 0x3FF
            elif self.kind == InstructionKind.STG:
                alu = 1
                dest_field = (self.rs1 or 0) & 0x3FF
            else:
                alu = 2
                dest_field = (self.rs1 or 0) & 0x3FF
            rs = (self.imm if self.imm is not None else 0) & 0x3FF
            return (bits << 27) | (S_OP << 24) | (alu << 20) | (dest_field << 10) | rs

        if self.kind == InstructionKind.NOP:
            return 0

        if self.kind == InstructionKind.TYPE2:
            # Type-2 DSP MAC family -> 3'b111. START, MAC, SCALE_CLIP,
            # IMPORT, EXPORT, SYS.STEP and IMPORT.REPL are RTL-backed; the
            # wider convenience operations stay simulator-only. Address
            # mapping matches the sidecar's read taps: operand([9:0]) ->
            # read_data_src1 (A-word), dest([19:10]) -> read_data_src2 (B-word)
            # and the SCALE_CLIP / write destination.
            op = self.op if isinstance(self.op, Type2Op) else Type2Op(self.op)
            sub = _TYPE2_SUBOP.get(op)
            if sub is None:
                return None
            rs1 = (self.rs1 or 0) & 0x3FF
            rs2 = (self.rs2 or 0) & 0x3FF
            if op in (Type2Op.MAC, Type2Op.SYS_STEP, Type2Op.SYS_INIT):
                # Same address shape as MAC: rs1 -> operand -> read_data_src1, rs2 -> dest_addr ->
                # read_data_src2. For the systolic ops those two reads are the A and B EDGE TAPS
                # (only the edge patches' taps are consumed by the grid).
                return (1 << 27) | (TYPE2_OP << 24) | (sub << 20) | (rs2 << 10) | rs1
            if op == Type2Op.SCALE_CLIP:
                return (1 << 27) | (TYPE2_OP << 24) | (sub << 20) | (rd << 10)
            if op in (Type2Op.IMPORT_T1, Type2Op.IMPORT_REPL, Type2Op.IMPORT_REPL_SEL, Type2Op.EXPORT_T1):
                # IMPORT: read bit-planes @ rs1 -> write packed words @ rd.
                # EXPORT: read packed words @ rs1 -> write bit-planes @ rd.
                # The sequencer sweeps the micro-cycles (bits field unused; it uses
                # the fixed T2_BITS/T2_NWORDS shape). raw_src=rs1, raw_dest=rd.
                return (1 << 27) | (TYPE2_OP << 24) | (sub << 20) | (rd << 10) | rs1
            return (1 << 27) | (TYPE2_OP << 24) | (sub << 20)  # START

        return None

    def to_dict(self) -> Dict[str, Any]:
        def enum_value(value: Any) -> Any:
            return value.value if isinstance(value, Enum) else value

        return {
            "kind": enum_value(self.kind),
            "op": enum_value(self.op),
            "rd": self.rd,
            "rs1": self.rs1,
            "rs2": self.rs2,
            "imm": self.imm,
            "bits": self.bits,
            "patch_mask": self.patch_mask,
            "name": self.name,
            "metadata": self.metadata,
            "word": self.encode_rtl(),
        }


def apply_repeat_offsets(
    instruction: Instruction,
    destination_offset: int,
    source_offset: int,
) -> Instruction:
    """Return one instruction with the RTL's effective REPEAT fields.

    Offsets apply to the two raw ten-bit fields, not uniformly to the IR's
    semantic names. In particular, STG's memory source rides the raw destination
    field, predicate stores ride the raw source field, and SI immediates are not
    strided. Effective fields wrap exactly as the ten-bit hardware adders do.
    """

    if destination_offset == 0 and source_offset == 0:
        return instruction

    def d(value):
        return None if value is None else (int(value) + destination_offset) & 0x3FF

    def s(value):
        return None if value is None else (int(value) + source_offset) & 0x3FF

    kind = instruction.kind

    if kind == InstructionKind.TYPE1:
        return replace(instruction, rd=d(instruction.rd), rs1=s(instruction.rs1))
    if kind in (InstructionKind.TYPE1_IMM, InstructionKind.XOP):
        return replace(instruction, rd=d(instruction.rd))
    if kind == InstructionKind.NEWS:
        return replace(instruction, rd=d(instruction.rd), rs1=s(instruction.rs1))
    if kind == InstructionKind.REDUCTION:
        return replace(instruction, rd=d(instruction.rd), rs1=s(instruction.rs1))
    if kind == InstructionKind.PREDICATE_UPDATE:
        return replace(instruction, rs1=s(instruction.rs1))
    if kind == InstructionKind.PREDICATE_IO:
        op = instruction.op if isinstance(instruction.op, PredicateIOOp) else PredicateIOOp(instruction.op)
        return (replace(instruction, rs1=s(instruction.rs1)) if op == PredicateIOOp.LOAD
                else replace(instruction, rd=s(instruction.rd)))
    if kind == InstructionKind.PREDICATE_EVAL:
        return replace(instruction, rs1=d(instruction.rs1), rs2=s(instruction.rs2))
    if kind == InstructionKind.PREDICATE_IMM:
        rd, rs1 = d(instruction.rd), s(instruction.rs1)
        metadata = dict(instruction.metadata)
        metadata["imm1_word"], metadata["imm2_word"] = rd, rs1
        return replace(instruction, rd=rd, rs1=rs1, metadata=metadata)
    if kind in (InstructionKind.LDG, InstructionKind.LDG_TILE):
        return replace(instruction, rd=d(instruction.rd), imm=s(instruction.imm))
    if kind in (InstructionKind.STG, InstructionKind.STG_ASYNC):
        return replace(instruction, rs1=d(instruction.rs1), imm=s(instruction.imm))
    if kind in (InstructionKind.ABS, InstructionKind.SEXT,
                InstructionKind.BROADCAST_PATCH, InstructionKind.BROADCAST_LOCAL,
                InstructionKind.PATCH_MOVE):
        return replace(instruction, rd=d(instruction.rd), rs1=s(instruction.rs1))
    if kind == InstructionKind.BROADCAST:
        return replace(instruction, rd=d(instruction.rd), imm=s(instruction.imm))
    if kind in (InstructionKind.BROADCAST_SELECT, InstructionKind.PATCH_HOPS):
        return replace(instruction, imm=s(instruction.imm))
    if kind == InstructionKind.TYPE2:
        op = instruction.op if isinstance(instruction.op, Type2Op) else Type2Op(instruction.op)
        if op in (Type2Op.MAC, Type2Op.SYS_INIT, Type2Op.SYS_STEP):
            return replace(instruction, rs2=d(instruction.rs2), rs1=s(instruction.rs1))
        if op == Type2Op.SCALE_CLIP:
            return replace(instruction, rd=d(instruction.rd))
        if op in (Type2Op.IMPORT_T1, Type2Op.IMPORT_REPL, Type2Op.IMPORT_REPL_SEL, Type2Op.EXPORT_T1):
            return replace(instruction, rd=d(instruction.rd), rs1=s(instruction.rs1))
    return instruction


class Program:
    def __init__(self, instructions: Optional[Iterable[Instruction]] = None):
        self.instructions: List[Instruction] = list(instructions or [])

    def __len__(self) -> int:
        return len(self.instructions)

    def __iter__(self) -> Iterator[Instruction]:
        return iter(self.instructions)

    def __getitem__(self, idx: int) -> Instruction:
        return self.instructions[idx]

    def append(self, instr: Instruction) -> "Program":
        self.instructions.append(instr)
        return self

    def write(self, addr: int, instr: Instruction) -> "Program":
        if addr < 0:
            raise ValueError("addr must be non-negative")
        while len(self.instructions) <= addr:
            self.instructions.append(Instruction(InstructionKind.NOP))
        self.instructions[addr] = instr
        return self

    def validate(self, memory_size: Optional[int] = None, imm_width: Optional[int] = None) -> None:
        for instr in self.instructions:
            instr.validate(memory_size=memory_size, imm_width=imm_width)

        def validate_range(start: int, end: int, active: tuple[RepeatLevel, ...]) -> None:
            pc = start
            while pc < end:
                instr = self.instructions[pc]
                if instr.kind == InstructionKind.REPEAT_STRIDE:
                    raise ValueError(f"orphan REPEAT stride word at pc {pc}")
                if instr.kind != InstructionKind.REPEAT:
                    pc += 1
                    continue
                if pc + 1 >= end or self.instructions[pc + 1].kind != InstructionKind.REPEAT_STRIDE:
                    raise ValueError(f"REPEAT header at pc {pc} is not followed by its stride word")
                level = instr.op if isinstance(instr.op, RepeatLevel) else RepeatLevel(instr.op)
                if active and not (active[-1] == RepeatLevel.L1 and level == RepeatLevel.L0):
                    raise ValueError("only an L0 loop may be nested directly inside an L1 loop")
                body_length = int(instr.metadata["body_length"])
                body_start, body_end = pc + 2, pc + 2 + body_length
                if body_end > end:
                    raise ValueError(f"REPEAT body at pc {pc} extends beyond its containing program")
                validate_range(body_start, body_end, active + (level,))
                pc = body_end

        validate_range(0, len(self.instructions), ())

    def to_words(self) -> List[Optional[int]]:
        return [instr.encode_rtl() for instr in self.instructions]

    def to_dicts(self) -> List[Dict[str, Any]]:
        return [instr.to_dict() for instr in self.instructions]

    def type1(self, op: ALUOps, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.TYPE1, op=op, rd=rd, rs1=rs1, bits=bits, name=name))

    def type1_imm(self, op: ALUOps, rd: int, imm: int, bits: int, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.TYPE1_IMM, op=op, rd=rd, imm=imm, bits=bits, name=name))

    def mov(self, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.TYPE1, op=ALU_MOV, rd=rd, rs1=rs1, bits=bits, name=name))

    def movi(self, rd: int, imm: int, bits: int, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.TYPE1_IMM, op=ALU_MOV, rd=rd, imm=imm, bits=bits, name=name))

    def divstep(self, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        """DIVSTEP Rd, Rs: Rd <- Rd + Rs if Rd (bits planes) is negative, else Rd - Rs."""
        return self.append(Instruction(InstructionKind.TYPE1, op=ALUOps.DIVSTEP, rd=rd, rs1=rs1, bits=bits, name=name))

    def not_(self, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.TYPE1, op=ALU_NOT, rd=rd, rs1=rs1, bits=bits, name=name))

    def xop(self, c: Optional[int] = None, n: int = 0, sign_extend: bool = False,
            name: Optional[str] = None) -> "Program":
        """XOP prefix (io-boost) for the NEXT Type-1 macro (S or SI), one cycle.

        n: source width; planes >= n of an S-type source read as 0, or as plane
           n-1 with sign_extend (0 = the macro's full width). Ignored for SI.
        c: three-address target. The macro writes C + i instead of Rd + i, so
           C = pred ? (Rd op Rs) : Rd. C must not lie in (Rd, Rd+bits) or
           (Rs, Rs+n): those planes would be overwritten before they are read.
        Not for DIVSTEP or non-Type-1 macros; the prefix expires at the next
        macro of any kind (including a REPEAT header).
        """
        if not 0 <= n < 32:
            raise ValueError("XOP source width must be in 0..31")
        imm = n | (int(bool(sign_extend)) << 5) | (int(c is not None) << 6)
        return self.append(Instruction(InstructionKind.XOP, rd=c or 0, imm=imm, bits=1, name=name))

    def neg_(self, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        """NEG.PE Rd, Rs1, #bits — Rd <- -Rs1 in `bits` cycles.

        Single-pass two's complement; replaces the legacy NOT + ADD #1 sequence
        (2*bits cycles).
        """
        return self.append(Instruction(InstructionKind.TYPE1, op=ALUOps.NEG, rd=rd, rs1=rs1, bits=bits, name=name))

    def abs_(self, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        """ABS.PE Rd, Rs1, #bits — Rd <- |Rs1| in `bits + 1` cycles.

        One sign-capture cycle followed by `bits` bit-serial conditional-negate
        cycles; replaces the legacy MOV + SET_PRED + NOT + ADD #1 sequence
        (3*bits + 1 cycles) used by the foveated transformer's per-MAC kernel.
        """
        return self.append(Instruction(InstructionKind.ABS, rd=rd, rs1=rs1, bits=bits, name=name))

    def broadcast(self, rd: int, mem_src: int, bits: int, name: Optional[str] = None) -> "Program":
        """BROADCAST.PE Rd, #bits, mem_src — broadcast `bits` LSBs of
        data_buffer[mem_src] into mem[Rd..Rd+bits] of every (active) PE.

        Used to deliver compile-time constants (weights, biases, reduction
        results) into the PE scratchpads without burning instruction-memory
        words. Phase 2 of the foveated-transformer plan.
        """
        return self.append(Instruction(
            InstructionKind.BROADCAST, rd=rd, imm=mem_src, bits=bits, name=name,
        ))

    def broadcast_patch(self, rd: int, rs1: int, bits: int,
                        corner: PatchCorner | str = PatchCorner.NW,
                        name: Optional[str] = None) -> "Program":
        """BCAST.PATCH.{corner} Rd, Rs, #bits — per-patch corner-PE broadcast.

        For each cycle k in [0, bits), every PE in every patch writes the
        chosen corner-PE's bit at mem[Rs+k] into its own mem[Rd+k]. All 64
        patches do this in parallel, each from their own corner-PE.

        `corner` selects which of NW/NE/SW/SE PEs of every patch is the
        source. Phase 4 §8.1.
        """
        if isinstance(corner, str):
            corner = PatchCorner(corner)
        return self.append(Instruction(
            InstructionKind.BROADCAST_PATCH, op=corner,
            rd=rd, rs1=rs1, bits=bits, name=name,
        ))

    def broadcast_select(self, pe_index: int, name: Optional[str] = None) -> "Program":
        """Select one PE index (0..35 on S6) for indexed patch broadcast."""
        return self.append(Instruction(
            InstructionKind.BROADCAST_SELECT, imm=pe_index, bits=1, name=name,
        ))

    def broadcast_local(self, rd: int, rs1: int, bits: int,
                        name: Optional[str] = None) -> "Program":
        """Broadcast the selected PE's local value throughout every patch."""
        return self.append(Instruction(
            InstructionKind.BROADCAST_LOCAL, rd=rd, rs1=rs1, bits=bits, name=name,
        ))

    def patch_hops(self, hops: int, name: Optional[str] = None) -> "Program":
        """PATCH.HOPS #k — set the sticky hop count used by PATCH.E (1..15; reset value 1)."""
        if not 1 <= hops <= 15:
            raise ValueError("PATCH.HOPS takes 1..15 patches")
        return self.append(Instruction(InstructionKind.PATCH_HOPS, imm=hops, bits=1, name=name))

    def patch_move(self, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        """PATCH.E Rd, Rs, #bits — every patch's plane mem[Rs+p] moves k patches east into mem[Rd+p].

        k is the current PATCH.HOPS value; patches within k of the west edge receive zeros. The
        write is predicated. Cost: bits * (k + 1) cycles.
        """
        return self.append(Instruction(InstructionKind.PATCH_MOVE, rd=rd, rs1=rs1, bits=bits, name=name))

    def sext(self, rd: int, rs1: int, bits: int, name: Optional[str] = None) -> "Program":
        """SEXT.PE Rd, Rs1, #bits — frozen-operand MOV.

        Writes mem[Rs1] (a single bit per PE) into mem[Rd], mem[Rd+1], ...,
        mem[Rd+bits-1]. Typical use: caller copies the low N bits of a signed
        value into mem[Rd..Rd+N], then calls sext(Rd+N, Rs+N-1, fill_count) to
        fill the upper fill_count bits with the source's sign bit.
        """
        return self.append(Instruction(InstructionKind.SEXT, rd=rd, rs1=rs1, bits=bits, name=name))

    def news(self, rd: int, rs1: int, direction: NEWS_DIR, bits: int, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.NEWS, op=direction, rd=rd, rs1=rs1, bits=bits, name=name))

    # ------------------------------------------------------------------
    # Predicate builders (one per ISA opcode, no overloading)
    # ------------------------------------------------------------------
    def setp(self, name: Optional[str] = None) -> "Program":
        """SETP.PE — pred <- 1."""
        return self.append(Instruction(
            InstructionKind.PREDICATE_STATE, op=PredicateStateOp.SET, bits=1, name=name,
        ))

    def clrp(self, name: Optional[str] = None) -> "Program":
        """CLRP.PE — pred <- 0."""
        return self.append(Instruction(
            InstructionKind.PREDICATE_STATE, op=PredicateStateOp.CLEAR, bits=1, name=name,
        ))

    def invp(self, name: Optional[str] = None) -> "Program":
        """INVP.PE — pred <- ~pred."""
        return self.append(Instruction(
            InstructionKind.PREDICATE_STATE, op=PredicateStateOp.INV, bits=1, name=name,
        ))

    def movp(self, rs1: int, name: Optional[str] = None) -> "Program":
        """MOVP.PE Rs — pred <- mem[rs1]."""
        return self.append(Instruction(
            InstructionKind.PREDICATE_IO, op=PredicateIOOp.LOAD, rs1=rs1, bits=1, name=name,
        ))

    def stp(self, rd: int, name: Optional[str] = None) -> "Program":
        """STP.PE Rd — mem[rd] <- pred (predicated)."""
        return self.append(Instruction(
            InstructionKind.PREDICATE_IO, op=PredicateIOOp.STORE, rd=rd, bits=1, name=name,
        ))

    def _pred_update(self, op: ALUOps, rs1: int, name: Optional[str] = None) -> "Program":
        if op not in _PREDICATE_LOGIC_OPS:
            raise ValueError(f"predicate update op must be AND/OR/XOR, got {op}")
        return self.append(Instruction(
            InstructionKind.PREDICATE_UPDATE, op=op, rs1=rs1, bits=1, name=name,
        ))

    def andp(self, rs1: int, name: Optional[str] = None) -> "Program":
        """ANDP.PE Rs — pred <- pred & mem[rs1]."""
        return self._pred_update(ALUOps.AND, rs1, name=name)

    def orp(self, rs1: int, name: Optional[str] = None) -> "Program":
        """ORP.PE Rs — pred <- pred | mem[rs1]."""
        return self._pred_update(ALUOps.OR, rs1, name=name)

    def xorp(self, rs1: int, name: Optional[str] = None) -> "Program":
        """XORP.PE Rs — pred <- pred ^ mem[rs1]."""
        return self._pred_update(ALUOps.XOR, rs1, name=name)

    def evalp(self, op: ALUOps, rs1: int, rs2: int, name: Optional[str] = None) -> "Program":
        """EVALP.PE OP, Rs1, Rs2 — pred <- mem[rs1] OP mem[rs2]. OP in {AND, OR, XOR}."""
        if op not in _PREDICATE_LOGIC_OPS:
            raise ValueError(f"EVALP op must be AND/OR/XOR, got {op}")
        return self.append(Instruction(
            InstructionKind.PREDICATE_EVAL, op=op, rs1=rs1, rs2=rs2, bits=1, name=name,
        ))

    def predicate_imm(self, op: ALUOps, imm1: int, imm2: int, n: int = 6,
                      name: Optional[str] = None) -> "Program":
        imm1_bits = [((imm1 >> i) & 1) for i in range(n)]
        imm2_bits = [((imm2 >> i) & 1) for i in range(n)]
        return self.append(Instruction(
            InstructionKind.PREDICATE_IMM,
            op=op,
            rd=imm1,
            rs1=imm2,
            bits=1,
            name=name,
            metadata={
                "imm1": imm1_bits,
                "imm2": imm2_bits,
                "imm1_word": imm1,
                "imm2_word": imm2,
            },
        ))

    def reduction(self, op: ReductionOp, rs1: int, bits: int,
                  slot: int = 0, name: Optional[str] = None) -> "Program":
        """REDUCE.OP Rs1, #bits[, slot=N] — reduce mem[Rs1:Rs1+bits] across
        every predicate-active PE; the resulting scalar is parked at
        data_buffer[slot] so a later BROADCAST.PE (or the host via AXI) can
        consume it. Default slot=0 preserves the legacy single-result behaviour.
        """
        return self.append(Instruction(
            InstructionKind.REDUCTION, op=op, rd=slot, rs1=rs1, bits=bits, name=name,
        ))

    def ldg(self, rd: int, bit_index: int = 0, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.LDG, rd=rd, bits=1, imm=bit_index, name=name))

    def ldg_tile(self, rd: int, bit_index: int, tile: int, *, bits: int = 1,
                 burst: Optional[bool] = None, name: Optional[str] = None) -> "Program":
        """Load one tile band, optionally using the optimized multi-plane burst."""
        use_burst = bits > 1 if burst is None else bool(burst)
        selector = (0xC0 if use_burst else 0x40) | ((tile & 8) << 5) | ((tile & 7) << 3) | (bit_index & 7)
        return self.append(Instruction(
            InstructionKind.LDG_TILE, rd=rd, imm=selector, bits=bits, name=name,
            metadata={"tile": tile, "first_bit": bit_index, "burst": use_burst},
        ))

    def stg(self, rs1: int, bit_index: int = 0, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.STG, rs1=rs1, bits=1, imm=bit_index, name=name))

    def stg_async(self, rs1: int, bit_index: int = 0, name: Optional[str] = None) -> "Program":
        """STG_ASYNC.PE Rs — non-blocking STG.

        The sequencer pulses the systolic valid for one cycle (each column
        latches mem[Rs] into its data_register one cycle after the
        preceding column), then advances the PC and pulses start_capture
        without waiting for capture_done. Subsequent ALU / NEWS /
        predicate / reduction ops are free to interleave with the
        capture drain. A subsequent LDG / STG / STG_ASYNC stalls in the
        sequencer until the prior drain finishes (capture_busy interlock).
        """
        return self.append(Instruction(InstructionKind.STG_ASYNC, rs1=rs1, bits=1, imm=bit_index, name=name))

    def repeat(self, iterations: int, body: Iterable[Instruction] | "Program", *,
               destination_stride: int = 0, source_stride: int = 0,
               level: RepeatLevel | int | str = RepeatLevel.L0,
               name: Optional[str] = None) -> "Program":
        """Append a two-word hardware REPEAT followed by its physical body."""
        if isinstance(level, str):
            level = RepeatLevel[level.upper()]
        else:
            level = RepeatLevel(level)
        body_words = list(body.instructions if isinstance(body, Program) else body)
        header = Instruction(
            InstructionKind.REPEAT, op=level, bits=0, name=name,
            metadata={"iterations": iterations, "body_length": len(body_words)},
        )
        strides = Instruction(
            InstructionKind.REPEAT_STRIDE, bits=0,
            metadata={
                "destination_stride": destination_stride,
                "source_stride": source_stride,
            },
        )
        self.instructions.extend((header, strides, *body_words))
        return self

    def nop(self, name: Optional[str] = None) -> "Program":
        return self.append(Instruction(InstructionKind.NOP, name=name))

    def type2(self, op: Type2Op | str, rd: Optional[int] = None, rs1: Optional[int] = None,
              rs2: Optional[int] = None, bits: int = 1,
              patch_mask: Optional[Sequence[Sequence[int]]] = None,
              name: Optional[str] = None, **metadata: Any) -> "Program":
        return self.append(Instruction(
            InstructionKind.TYPE2,
            op=op,
            rd=rd,
            rs1=rs1,
            rs2=rs2,
            bits=bits,
            patch_mask=patch_mask,
            name=name,
            metadata=metadata,
        ))
