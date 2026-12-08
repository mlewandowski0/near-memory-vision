// Instruction encoding helpers for the CEREALS accelerator.
//
// One 32-bit instruction has this layout (matches rtl/instruction_decoder.sv):
//
//   [31:27] bits      — bits-to-process for ALU ops, or bit_index for LDG/STG
//   [26:24] type      — S_INSTR, SI_INSTR, REDUCE_OP, COMM_OP, P_OP, PI_OP, S_OP
//   [23:20] alu/sop   — ALUOp for ALU-type, sub-opcode for S_OP, direction for COMM_OP
//   [19:10] dest      — 10-bit dest address
//   [ 9: 0] src       — 10-bit source address (or immediate for SI_INSTR)
//
// REPEAT.L0 (S_OP, sop=6) repurposes the header word:
//   header:  [31:27] = 0  [type=S_OP] [sop=6] [iter_m1 in dest field] [body_m1 in src field]
//   strides: [31:22]=dest_stride [21:12]=src_stride  (next word after header)
//
// Lifted verbatim from hardware/fpga/sw/precheck/src/main.cpp (which passes all
// 20 preflight tests against the bitstream).

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace cereals {

// Type field encodings.
enum InstrType {
  S_INSTR   = 0,  // ALU PE op (memory source)
  SI_INSTR  = 1,  // ALU PE op (immediate source)
  REDUCE_OP = 2,
  COMM_OP   = 3,  // NEWS
  P_OP      = 4,  // predicate
  PI_OP     = 5,  // predicate-immediate (PI_AND etc.)
  S_OP      = 6,  // misc PE op (LDG/STG/ABS/SEXT/BCAST/REPEAT...)
};

// ALU sub-opcodes (alu field).
enum ALUOp {
  ALU_OR  = 0,
  ALU_AND = 1,
  ALU_XOR = 2,
  ALU_ADD = 3,
  ALU_SUB = 4,
  ALU_NEG = 0xC,  // S_INSTR with this alu code: Rd <- -Rs1 in `bits` cycles.
  ALU_DIVSTEP = 6,  // S_INSTR (io-boost): Rd <- Rd + Rs if Rd < 0 else Rd - Rs, bits + 1 cycles.
  ALU_NOT = 0xE,  // S_INSTR with this alu code: Rd <- ~Rs1 in `bits` cycles.
  ALU_MOV = 0xF,
};

// S_OP sub-opcodes.
enum SOPOp {
  SOP_LDG            = 0,
  SOP_STG            = 1,
  SOP_REPEAT_L0      = 6,
  SOP_ABS            = 4,
  SOP_SEXT           = 5,
  SOP_BCAST_PE       = 8,
  SOP_BCAST_PATCH_NW = 9,
  SOP_BCAST_PATCH_NE = 10,
  SOP_BCAST_PATCH_SW = 11,
  SOP_BCAST_PATCH_SE = 12,
  SOP_PATCH_E        = 3,   // PATCH.E Rd, Rs, #bits: planes move k patches east
  SOP_PATCH_HOPS     = 15,  // PATCH.HOPS #k: sticky hop count for PATCH.E (reset 1)
};

// NEWS direction (rtl/patch_2b.sv).
enum NEWSDir {
  NEWS_NORTH = 0,
  NEWS_EAST  = 1,
  NEWS_SOUTH = 2,
  NEWS_WEST  = 3,
};

// P_OP sub-opcodes (alu field).
//
// IMPORTANT — the RTL sequencer (rtl/sequencer.sv:1004) decodes MOVP via
// `op == 4'b1110` (= 0xE). The precheck's POP_MOVP=0xF accidentally works
// because test_08c can't distinguish MOVP-broken-but-SETP-active from
// MOVP-working (both leave pred=1 everywhere for the all-ones input).
// We use the RTL-correct 0xE here because the encoder uses MOVP with
// non-trivial pattern inputs (sign bit) where the wrong encoding WILL fail.
enum POPOp {
  POP_SETP = 0,
  POP_MOVP = 0xE,
  POP_STP  = 0xF,  // mem[rd] <- pred
};

// Patch-broadcast corner mnemonic.
enum PatchCorner {
  PC_NW = 0, PC_NE = 1, PC_SW = 2, PC_SE = 3,
};

// --------------------------------------------------------------------------
// Raw encoder — every helper below funnels through this.
// --------------------------------------------------------------------------
// For bits-swept instructions [31:27] stores (width - 1), so the complete
// programmer-visible range 1..32 is representable. enc_raw() remains raw for
// REPEAT and other families that repurpose or ignore this field.
inline uint32_t enc_raw(uint32_t bits, uint32_t type, uint32_t alu,
                        uint32_t dest, uint32_t src) {
  return ((bits & 0x1F) << 27)
       | ((type & 0x7)  << 24)
       | ((alu  & 0xF)  << 20)
       | ((dest & 0x3FF) << 10)
       | (src  & 0x3FF);
}

// --------------------------------------------------------------------------
// A4 freeze: validate the public width and return the width-minus-one field.
// An intentional no-op is the exact all-zero word (enc_nop()).
inline uint32_t enc_bits_checked(int b) {
  if (b < 1 || b > 32) {
    std::fprintf(stderr,
                 "encoding.h: illegal bits=%d (encodable range 1..32)\n", b);
    std::abort();
  }
  return (uint32_t)(b - 1);
}

inline uint32_t enc_nop() { return 0u; }

// --------------------------------------------------------------------------
// Single-instruction encoders.
// --------------------------------------------------------------------------
inline uint32_t enc_setp()              { return enc_raw(1, P_OP, POP_SETP, 0, 0); }
inline uint32_t enc_movp(int rs)        { return enc_raw(1, P_OP, POP_MOVP, 0, rs); }

inline uint32_t enc_movi(int rd, int imm, int b) { return enc_raw(enc_bits_checked(b), SI_INSTR, ALU_MOV, rd, imm); }
inline uint32_t enc_addi(int rd, int imm, int b) { return enc_raw(enc_bits_checked(b), SI_INSTR, ALU_ADD, rd, imm); }
inline uint32_t enc_subi(int rd, int imm, int b) { return enc_raw(enc_bits_checked(b), SI_INSTR, ALU_SUB, rd, imm); }

inline uint32_t enc_add(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_ADD, rd, rs); }
inline uint32_t enc_sub(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_SUB, rd, rs); }
inline uint32_t enc_mov(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_MOV, rd, rs); }
inline uint32_t enc_or (int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_OR,  rd, rs); }
inline uint32_t enc_and(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_AND, rd, rs); }
inline uint32_t enc_xor(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_XOR, rd, rs); }
inline uint32_t enc_neg(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_NEG, rd, rs); }
// io-boost DIVSTEP: Rd += Rs where Rd (b planes) is negative, else Rd -= Rs; b + 1 cycles.
inline uint32_t enc_divstep(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_DIVSTEP, rd, rs); }
// io-boost XOP prefix for the NEXT Type-1 macro (one cycle): source width n
// (0 = full; planes >= n read 0, or plane n-1 with sx) and, with three, the
// write target C (C = pred ? Rd op Rs : Rd). Expires at the next macro.
inline uint32_t enc_xop(int c, int n, bool sx, bool three) {
  return enc_raw(1, P_OP, 0x3, three ? c : 0, (n & 0x1F) | (sx ? 0x20 : 0) | (three ? 0x40 : 0));
}
inline uint32_t enc_not(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_INSTR, ALU_NOT, rd, rs); }
inline uint32_t enc_xori(int rd, int imm, int b) { return enc_raw(enc_bits_checked(b), SI_INSTR, ALU_XOR, rd, imm); }
inline uint32_t enc_ori (int rd, int imm, int b) { return enc_raw(enc_bits_checked(b), SI_INSTR, ALU_OR,  rd, imm); }
inline uint32_t enc_andi(int rd, int imm, int b) { return enc_raw(enc_bits_checked(b), SI_INSTR, ALU_AND, rd, imm); }

inline uint32_t enc_abs (int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_OP, SOP_ABS, rd, rs); }
inline uint32_t enc_sext(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_OP, SOP_SEXT, rd, rs); }

inline uint32_t enc_ldg(int rd, int bit_idx) { return enc_raw(1, S_OP, SOP_LDG, rd, bit_idx); }
inline uint32_t enc_stg(int rs, int bit_idx) { return enc_raw(1, S_OP, SOP_STG, rs, bit_idx); }

inline uint32_t enc_news(int rd, int rs, int dir, int b) {
  return enc_raw(enc_bits_checked(b), COMM_OP, dir, rd, rs);
}

inline uint32_t enc_reduce_sum_slot(int slot, int rs, int b) {
  return enc_raw(enc_bits_checked(b), REDUCE_OP, 0, slot, rs);
}
inline uint32_t enc_reduce_sum(int rs, int b) {
  return enc_reduce_sum_slot(0, rs, b);
}

// LDG from a chosen tile of a MULTI-TILE input frame.
//   src[2:0] bit index, src[5:3] tile (0..7), src[6] tile-mode enable.
// One 2304-byte DMA carries eight 288-byte patch-uniform tiles, so a weight
// load costs one frame and one launch instead of eight of each.
// tile = column band 0..7, plus src[8] as band bit 3 (bands 8, 9 of a 60 x 60 cereals-v1 image); builds with at
// most 8 patch columns ignore src[8], so tiles 8..15 alias 0..7 there exactly as before.
inline uint32_t enc_ldg_tile(int rd, int bit_index, int tile) {
  return enc_raw(1, S_OP, SOP_LDG, rd, (1 << 6) | ((tile & 0x8) << 5) | ((tile & 0x7) << 3) | (bit_index & 0x7));
}

inline uint32_t enc_bcast_pe(int rd, int slot, int b) {
  return enc_raw(enc_bits_checked(b), S_OP, SOP_BCAST_PE, rd, slot);
}

inline uint32_t enc_bcast_patch(int rd, int rs, int corner, int b) {
  static const int sops[4] = {
    SOP_BCAST_PATCH_NW, SOP_BCAST_PATCH_NE,
    SOP_BCAST_PATCH_SW, SOP_BCAST_PATCH_SE,
  };
  return enc_raw(enc_bits_checked(b), S_OP, sops[corner], rd, rs);
}

// PATCH.HOPS #k (1..15), then PATCH.E Rd, Rs, #bits: each plane moves k whole patches east,
// zeros enter at the west edge, predicated write; bits * (k + 1) cycles.
inline uint32_t enc_patch_hops(int k) { return enc_raw(1, S_OP, SOP_PATCH_HOPS, 0, k & 0xF); }
inline uint32_t enc_patch_e(int rd, int rs, int b) {
  return enc_raw(enc_bits_checked(b), S_OP, SOP_PATCH_E, rd, rs);
}

// PI_AND: predicate-immediate AND (2x N-bit mask of patch rows and cols).
inline uint32_t enc_pi_and(int imm1, int imm2) {
  return enc_raw(1, PI_OP, ALU_AND, imm1, imm2);
}

// AND_PRED_Rs1: predicate <- predicate AND mem[rs1] (1 bit).
// RTL (rtl/sequencer.sv:984): ALU[3]=1 + low 3 bits select OR/AND/XOR.
// ANDP: ALU = 0b1001 = 0x9. ORP: 0b1000 = 0x8. XORP: 0b1010 = 0xA.
inline uint32_t enc_andp(int rs1) { return enc_raw(1, P_OP, 0x9, 0, rs1); }
inline uint32_t enc_orp (int rs1) { return enc_raw(1, P_OP, 0x8, 0, rs1); }
inline uint32_t enc_xorp(int rs1) { return enc_raw(1, P_OP, 0xA, 0, rs1); }

// --------------------------------------------------------------------------
// REPEAT.L0 — header + strides pair.
// --------------------------------------------------------------------------
inline uint32_t enc_repeat_hdr(int iter_m1, int body_m1) {
  return enc_raw(0, S_OP, SOP_REPEAT_L0, iter_m1, body_m1);
}
inline uint32_t enc_repeat_strides(int dest_stride, int src_stride) {
  return ((uint32_t)(dest_stride & 0x3FF) << 22) |
         ((uint32_t)(src_stride  & 0x3FF) << 12);
}

// --------------------------------------------------------------------------
// Type-2 DSP family (instruction type 3'b111) — the DSP MAC sidecar.
//
// Mirrors sim/simulator_ir.py::Instruction.encode_rtl for InstructionKind.TYPE2
// and the decode in rtl/patch_2b.sv:
//
//   bits field = 1 (a single micro-cycle for the compute ops; IMPORT/EXPORT/
//                   IMPORT.REPL expand internally via the sequencer's sweep)
//   type       = 7 (TYPE2_OP)
//   alu field  = the Type-2 sub-op below
//
// Operand shape per sub-op (this is the part that is easy to get wrong — the
// patch taps `operand` -> read_data_src1 and `dest_addr` -> read_data_src2):
//
//   START        no operands           seed P with the round bias 2^(s-1)
//   MAC          src=A-word, dest=B-word     P += A*B, 4 lanes at once
//   SCALE_CLIP   dest=result addr      write clip8(P >> s) as one packed word
//   IMPORT       src=plane base, dest=packed base   8 planes -> 9 packed words
//   EXPORT       src=packed base, dest=plane base   9 words  -> 8 planes
//   IMPORT_REPL  src=plane base, dest=packed base   lane-replicated source:
//                build ONE word, stamp it across all 9 destinations (17 vs 81
//                micro-cycles). Only valid when every lane of the source holds
//                the same value — which is exactly the encoder's activation
//                broadcast. See research/archive/development_notes/encoder_m5_type2_spec.md.
//
// NOTE the asymmetry: MAC's second operand rides in the DEST field. That is not
// a typo — the sidecar reads B from the second (mirrored) BRAM port, which is
// addressed by dest_addr.
// --------------------------------------------------------------------------
enum Type2Op {
  T2_START       = 1,
  T2_MAC         = 2,
  T2_SCALE_CLIP  = 3,
  T2_IMPORT      = 4,
  T2_EXPORT      = 5,
  T2_SYS_STEP    = 6,   // systolic; unused by the encoder (Phase 3)
  T2_IMPORT_REPL = 7,
  T2_IMPORT_REPL_SEL = 8,  // cereals-v1: IMPORT.REPL of the BCAST.SELECT PE, select advances by one
};

constexpr uint32_t TYPE2_OP = 7;

inline uint32_t enc_t2_start() {
  return enc_raw(1, TYPE2_OP, T2_START, 0, 0);
}
// P += A*B for the 4 lanes of the packed words at `a_word` / `b_word`.
inline uint32_t enc_t2_mac(int a_word, int b_word) {
  return enc_raw(1, TYPE2_OP, T2_MAC, b_word, a_word);
}
// clip8(P >> scale_shift) -> one packed word at `rd`. Also clears nothing:
// the next START is what reseeds P.
inline uint32_t enc_t2_scale_clip(int rd) {
  return enc_raw(1, TYPE2_OP, T2_SCALE_CLIP, rd, 0);
}
inline uint32_t enc_t2_import(int rd_packed, int rs_planes) {
  return enc_raw(1, TYPE2_OP, T2_IMPORT, rd_packed, rs_planes);
}
inline uint32_t enc_t2_export(int rd_planes, int rs_packed) {
  return enc_raw(1, TYPE2_OP, T2_EXPORT, rd_planes, rs_packed);
}
inline uint32_t enc_t2_import_repl(int rd_packed, int rs_planes) {
  return enc_raw(1, TYPE2_OP, T2_IMPORT_REPL, rd_packed, rs_planes);
}
// IMPORT.REPL.SEL (Type-2 sub-op 8, cereals-v1 images, FEATURES[3]): every lane of the stamped word takes the
// BCAST.SELECT PE's byte (planes rs_planes..+7), so no BCAST.LOCAL is needed first; 17 cycles, and the select then
// advances by one PE (wrapping at 36). Same packed words as BCAST.SELECT pe + BCAST.LOCAL + IMPORT.REPL.
inline uint32_t enc_t2_import_repl_sel(int rd_packed, int rs_planes) {
  return enc_raw(1, TYPE2_OP, T2_IMPORT_REPL_SEL, rd_packed, rs_planes);
}

// --------------------------------------------------------------------------
// NEG.PE — actually encoded as SUB from 0 (see precheck note).
// Emulated as: MOV temp=0 (movi); SUB rd = 0 - rs. The simulator
// recognises NEG_PE as a dedicated op but on the bitstream it lowers to
// (MOV_Rd_Imm, SUB_Rd_Rs1) — we emit the same expansion here.
// --------------------------------------------------------------------------
// (No standalone helper — call sites that need NEG.PE inline the expansion
// because the temp slot is layout-specific.)

}  // namespace cereals
