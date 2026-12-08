// Per-PE scratchpad address map for the v2 (per-patch) encoder.
//
// Compressed to FIT INSIDE the hardware's 10-bit address field (max 1023).
// The previous map (mirroring layout_v2's PerPatchAddressMap) reserved
// 1024 bits for `norm_base` (64 ch × 16) which alone overshoots the
// hardware capacity. On the FPGA, the upper bits of the encoded address
// silently wrap modulo 1024, causing silent collisions between scratch
// regions and producing garbage output.
//
// In this revision:
//   * `norm_base` is a SINGLE-CHANNEL 16-bit scratch (not 64 ch). The
//     LN normalize/affine loop in main.cpp now fuses normalize_ch and
//     affine_ch into ONE per-channel pass, so the norm_base slot is
//     reused for every channel. See `run_layernorm()`.
//   * QKV output is NOT all scattered to PE memory (in_base only holds
//     D_MODEL=64 ch × 8 bits = 512 bits). Only Q is scattered to in_base
//     for attention. K and V stay on the host and are streamed into
//     k_col_8pe / v_col_8pe per-j during attention. See `run_attention`.
//   * FF1 (HIDDEN=128 channels) is gathered to host, then GELU runs
//     in-place on the in_base region in two halves of 64 channels. FF2
//     reads 128 in-channels by swapping the two halves into in_base
//     mid-pass (the accumulator persists across the two halves). See
//     `run_ff1_gelu` and `run_ff2_matmul`.
//   * `out_base` is just 6 × 8 bits — the matmul stages need at most
//     6 passes (QKV).
//
// All addresses are bit-indices (NOT byte addresses) — SIMD ops take a
// `bits` operand width and stride through the planes.

#pragma once

#include "driver.h"

namespace cereals {

struct AddressMap {
  // Per-patch-replicated token input (d_model bytes).
  int in_base;
  int weight;
  int bias;
  // 16-bit accumulator for matmul output channel.
  int acc;
  int temp;
  int abs_t;
  int abs_b;
  int prod;
  int sign;
  int clip_flag;
  int clip_temp;
  // LayerNorm scratch.
  int mean;
  int var_acc;
  int inv_std;
  int norm_sign;
  int norm_base;     // SINGLE-CH 16 bits (reused per channel by fused LN loop)
  // Attention scratch.
  int bcast;
  int att_acc_base;  // head_dim * 16 bits
  // Fast attention scratch (rows-{0,1} x cols-0..3 layout).
  int q_col_8pe;
  int k_col_8pe;
  int pred_8pe;
  int pred_2pe;
  int pred_1pe;
  int acc_temp;
  int v_col_8pe;
  int att_acc_pe;
  int apply_int8;
  // Per-pass matmul output bank (6 passes max for QKV).
  int out_base;
  int total_used;

  // ── Type-2 (DSP) linear-layer slots ─────────────────────────────────
  // See research/archive/development_notes/encoder_m5_type2_spec.md §2. These hold PACKED words (4 int8
  // lanes per 36-bit BRAM word), not bit-planes.
  int t2_a;      // packed activations, one word per input channel
  int t2_a2;     // second activation bank — FF2's in_dim=128 needs two
  int t2_b;      // packed weights for the CURRENT group + the bias word
  int t2_out;    // packed SCALE_CLIP results of the current 9-group super-pass
  int t2_c64;    // constant {64,64,64,64} — the bias-MAC multiplicand
  // Six static 1-bit masks gating the intra-patch NEWS tree reduce; see
  // build_patch_reduce_kernel. Set up once per run, never rewritten.
  int ln_pred;
};

// Compressed compile-time map. Hand-verified to keep every bit-plane
// address < 1024 (the hardware's encodable address range).
constexpr AddressMap make_address_map() {
  constexpr int BITS8  = 8;
  constexpr int BITS16 = 16;
  constexpr int BITS32 = 32;
  AddressMap a{};
  a.in_base      = 0;                                  // 0..511   (64 ch × 8)
  a.weight       = a.in_base + D_MODEL * BITS8;        // 512..519
  a.bias         = a.weight + BITS8;                   // 520..527
  a.acc          = a.bias + BITS8;                     // 528..543
  a.temp         = a.acc + BITS16;                     // 544..559
  a.abs_t        = a.temp + BITS16;                    // 560..575
  a.abs_b        = a.abs_t + BITS16;                   // 576..591
  a.prod         = a.abs_b + BITS16;                   // 592..623 (32 bits)
  a.sign         = a.prod + BITS32;                    // 624
  a.clip_flag    = a.sign + 1;                         // 625
  a.clip_temp    = a.clip_flag + 1;                    // 626
  a.mean         = a.clip_temp + 1;                    // 627..642
  a.var_acc      = a.mean + BITS16;                    // 643..658
  a.inv_std      = a.var_acc + BITS16;                 // 659..674
  a.norm_sign    = a.inv_std + BITS16;                 // 675
  a.norm_base    = a.norm_sign + 1;                    // 676..691 (SINGLE CH, reused)
  a.bcast        = a.norm_base + BITS16;               // 692..699
  a.att_acc_base = a.bcast + BITS8;                    // 700..827 (8 × 16)
  a.q_col_8pe    = a.att_acc_base + 8 * BITS16;        // 828..835
  a.k_col_8pe    = a.q_col_8pe + BITS8;                // 836..843
  a.pred_8pe     = a.k_col_8pe + BITS8;                // 844
  a.pred_2pe     = a.pred_8pe + 1;                     // 845
  a.pred_1pe     = a.pred_2pe + 1;                     // 846
  a.acc_temp     = a.pred_1pe + 1;                     // 847..862
  a.v_col_8pe    = a.acc_temp + BITS16;                // 863..870
  a.att_acc_pe   = a.v_col_8pe + BITS8;                // 871..886
  a.apply_int8   = a.att_acc_pe + BITS16;              // 887..894
  a.out_base     = a.apply_int8 + BITS8;               // 895..942 (6 × 8)
  a.total_used   = a.out_base + 6 * BITS8;             // 943

  // ── Type-2 packed slots ─────────────────────────────────────────────
  // Only 81 addresses (943..1023) are free, and the Type-2 path needs 147,
  // so the activation bank OVERLAYS the bit-serial MAC scratch. That is safe
  // because the two engines never run at once: when Type-2 computes a linear,
  // `weight/bias/acc/temp/abs_t/abs_b` are all idle, and the packed
  // activations are dead again the moment the layer's EXPORT completes (LN /
  // GELU / attention reclaim the region untouched). The SOURCE bit-planes at
  // in_base (0..511) are NOT overlaid, so an activation can always be
  // re-imported.
  a.t2_a   = a.weight;                     // 512..583 (72 words) over weight..abs_b
  // FF2 contracts 128 input channels, which does not fit one 72-word bank. The
  // second bank overlays abs_b/prod/sign + the LayerNorm scalars (584..655):
  // during a Type-2 FF2 the bit-serial MAC scratch is idle and LN has already
  // run, so both are dead. Two banks means the activations are imported ONCE
  // (2 host placements) instead of once per output group (32).
  a.t2_a2  = a.t2_a + 72;                  // 584..655
  a.t2_b   = a.total_used;                 // 943..1007 (65 = 64 weights + 1 bias)
  a.t2_out = a.t2_b + 65;                  // 1008..1016 (9 packed out-words)
  a.t2_c64 = a.t2_out + 9;                 // 1017
  a.ln_pred = a.t2_c64 + 1;                // 1018..1023 (6 masks)
  return a;
}

constexpr AddressMap AM = make_address_map();

// Hard guarantee: every named slot, plus the highest-addressed bit-plane
// touched by any kernel, MUST satisfy addr < 1024. The single-ch
// norm_base lets the per-channel LN fused loop fit. The split-FF2 plan
// keeps in_base bounded to 0..511 throughout.
static_assert(AM.total_used <= 1024,
              "Address map exceeds the hardware's 10-bit address field");
// And the highest individual address used by any kernel is
//   max(out_base + 5*8 + 7) = 942 — also < 1024.
static_assert(AM.out_base + 6 * 8 - 1 < 1024, "out_base region overflows");
// FF2's in_base reads cap at AM.in_base + (D_MODEL-1)*8 + 7 = 511 in the
// split scheme (we keep only 64 channels in in_base at a time).
static_assert(AM.in_base + D_MODEL * 8 - 1 < 1024, "in_base region overflows");

// ── Type-2 slot guarantees ────────────────────────────────────────────
// t2_a is 72 words, not 64: IMPORT.REPL stamps its built word across
// T2_NWORDS(=9) consecutive destinations, so importing channel k writes
// t2_a+k .. t2_a+k+8. Channels are imported in ASCENDING order, which leaves
// t2_a+k holding channel k (import k is the last writer of that address) and
// spills 8 words past the end.
static_assert(AM.t2_c64 < 1024, "Type-2 packed slots overflow the 10-bit field");
static_assert(AM.ln_pred + 6 <= 1024, "LN reduce predicates overflow the address space");
static_assert(AM.t2_a + D_MODEL + 8 <= AM.acc + 16 + 16 + 16 + 16,
              "t2_a overhang escapes the bit-serial MAC scratch it overlays");
static_assert(AM.t2_b >= AM.total_used, "t2_b collides with the Type-1 map");
static_assert(AM.t2_a2 + D_MODEL + 8 <= AM.bcast,
              "t2_a2 overruns into the attention broadcast slot");
// FF2 has in_dim=128 > 64 packed activation slots — it is handled by the
// P-persistence half-split (spec §2), NOT by widening t2_a.
static_assert(HIDDEN > D_MODEL, "FF2 split assumption changed");

}  // namespace cereals
