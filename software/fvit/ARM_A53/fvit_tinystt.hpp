#pragma once
// fViT tinySTT v4 layout A on the Arm Cortex-A53: the optimised int8 encoder of the A53 baseline (app.cpp checks and
// times it). Input: the padded int8 token-picture rows of one crop (Encoder::prepare); output: the 100 x 16 int8
// latent. Every stage is bit-exact with the reference, ../reference/tinystt_reference.hpp (the arithmetic of
// cereals-benchmarks cereals/workloads/fvit/cpu_baseline.cpp, N. Fry, commit 1318bf3).
//
// Read first: ../reference/README.md (the model and what each stage computes). Then this file in order: the vector
// helpers (each requantisation, instruction by instruction), the GEMM micro-kernel (and why its 16-bit pair sums
// cannot overflow), the encoder (one OpenMP region per output, every requantisation fused into a GEMM epilogue).
//
// Work per output: 100 tokens, D 72, 6 heads x 12, MLP 144, latent 16; block A for pass 1, the shared block B for
// passes 2-6, per-pass norms. MACs: embed 0.78 M, a pass 5.59 M (qkv 1.56, Q.K 0.72, P.V 0.72, proj 0.52, ff1 1.04,
// ff2 1.04), latent 0.12 M: 34.4 M at 6 passes, 17.7 M at 3.
//
// What makes it fast (Cortex-A53: ARMv8.0-A, no SDOT, 64-bit NEON datapath, in order):
//  * int8 x int8 products only (every operand is a clip8 value or an int8 weight): SMULL (8 products into int16
//    lanes), SMLAL2 (8 more into the same lanes), SADALP (pairwise into int32) = 16 MACs in 3 instructions, on a
//    4 token x 4 output register tile (16 int32x4 accumulators, depth 16 a step; ruy's / gemmlowp's ARMv8.0 int8
//    kernel). The 4-row tile is hand-scheduled assembly (tile4_asm).
//  * weights packed once at load time (4 output rows interleaved, depth chunks of 16 and 8, zero padded): a
//    precomputation outside the timed interval, like any inference library's weight prepacking.
//  * attention as two small GEMMs per head on the same kernel: Q.K^T (depth 12 padded to 16) and P.V^T (depth 100
//    keys padded to 104), with K and V^T written in the B-operand layout directly by the qkv epilogue.
//  * every requantisation fused into the epilogue of the GEMM that produces its input (q / k / v shifts, ReLU and
//    shift, the residual add_requant, the next norm, the x0 injection), with the reference's exact rounding.
//  * OpenMP: one parallel region per output; each thread owns a contiguous block of tokens (25 at 4 threads) in every
//    stage, since everything but attention's K / V is token-local. One barrier per pass (after qkv); K and V^T
//    alternate between two buffers by pass parity, so no second barrier is needed before they are rewritten.
//
// Exactness, in three parts (each argued where the code is):
//  1. products and pair sums: "the GEMM micro-kernel" below (int16 lanes; Packed and the constructor pick the
//     overflow-safe variant where a pair sum could reach 2^15; this archive needs it nowhere);
//  2. accumulators: int32; at most 144 products of |a w| <= 2^14 plus |64 b| <= 2^13, far below 2^31;
//  3. requantisations: "vector helpers" below, each against the reference's clip8(shift_round(., s)); the int16
//     add_requant is bounded at load time (Encoder::requant_terms).
//
// Timed interval (Encoder::encode_padded; protocol decision of 25 Oct 2026: each platform is timed from its own
// preferred input layout, tokenisation and layout preparation untimed): from the padded token-picture rows in RAM
// (Encoder::prepare: 100 rows of 112 bytes, the 108 picture values then 4 zeros) to the 100 x 16 int8 latent in RAM:
// embed, the passes, the latent layer. Outside it: the tokeniser, prepare, archive load, weight packing, allocation.
// Without NEON (x86) a portable C++ emulation of the same kernels and epilogues is compiled, for workstation checks.

#include "../reference/tinystt_reference.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <omp.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define FVIT_STT_NEON 1
#else
#define FVIT_STT_NEON 0
#endif

#define FVIT_STT_INLINE __attribute__((always_inline))   // the GEMM epilogues: inline into the tile loops

namespace fvit_stt {

// ───────────────────────────────────────────────────────── vector helpers (NEON, or a portable emulation)
// acc4: 4 int32 sums for 4 consecutive output columns of one token. v4: 4 int16 values (int8 range after clip8).
// g4 / b4: 4 columns of a norm's int8 gain / int32 offset. w8: 8 int8 values (two tokens' 4 columns).
//
// Exactness of the requantisations. The reference computes clip8(shift_round(v, s)): (v + 2^(s-1)) >> s (arithmetic)
// for s > 0, v << -s for s <= 0, then a clip to [-128, 127]. The rounding shifts used here (SQRSHRN, SRSHL, SQRSHL)
// add 2^(s-1) and shift without intermediate overflow (the Arm pseudocode works on unbounded integers before
// narrowing), so a right shift equals shift_round for every input. Saturating to int16 before the final clip8
// (SQRSHRN, SQXTN) cannot change the result: the clip is monotone and [-128, 127] lies inside int16. Left shifts:
// SQRSHL on int8 saturates, which is clip8(v << -s) for |v| <= 128, -s <= 7; SRSHL on int32 wraps exactly like the
// reference's int32 <<; on int16 (add_requant) the load-time bound of Encoder::requant_terms rules out a wrap. This
// archive's requantisation shifts are all right shifts (s >= 0).
#if FVIT_STT_NEON
using acc4 = int32x4_t;
using v4 = int16x4_t;
using g4 = int16x4_t;
using b4 = int32x4_t;
inline v4 clip8(v4 v) { return vmax_s16(vmin_s16(v, vdup_n_s16(127)), vdup_n_s16(-128)); }
// clip8(shift_round(acc, 6)) of a lane layer (bias already in acc): SQRSHRN #6 = saturate16((acc + 32) >> 6).
inline v4 lane_out(acc4 acc) { return clip8(vqrshrn_n_s32(acc, 6)); }
// clip8(shift_round(acc, s)) for s of either sign: SRSHL by -s, SQXTN to int16, clip8.
inline v4 sr_clip(acc4 acc, int32x4_t neg_s) { return clip8(vqmovn_s32(vrshlq_s32(acc, neg_s))); }
inline v4 sr_clip(v4 v, int16x4_t neg_s) { return clip8(vrshl_s16(v, neg_s)); }
inline v4 relu(v4 v) { return vmax_s16(v, vdup_n_s16(0)); }
inline v4 add(v4 a, v4 b) { return vadd_s16(a, b); }
inline v4 shl(v4 v, int16x4_t s) { return vshl_s16(v, s); }
inline int16x4_t dup16(int s) { return vdup_n_s16(int16_t(s)); }
inline int32x4_t dup32(int s) { return vdupq_n_s32(s); }
inline g4 ld_g(const int16_t *p) { return vld1_s16(p); }
inline b4 ld_b(const int32_t *p) { return vld1q_s32(p); }
inline v4 load4(const int8_t *p) {
    int32_t w; std::memcpy(&w, p, 4);
    return vget_low_s16(vmovl_s8(vreinterpret_s8_s32(vdup_n_s32(w))));
}
inline void store4(int8_t *p, v4 v) {   // UZP1 of the bytes: the low byte of each int16 (in int8 range)
    const int8x8_t b = vreinterpret_s8_s16(v);
    const int32_t w = vget_lane_s32(vreinterpret_s32_s8(vuzp1_s8(b, b)), 0);
    std::memcpy(p, &w, 4);
}
inline int8_t lane_of(v4 v, int i) {
    switch (i) { case 0: return int8_t(vget_lane_s16(v, 0)); case 1: return int8_t(vget_lane_s16(v, 1));
                 case 2: return int8_t(vget_lane_s16(v, 2)); default: return int8_t(vget_lane_s16(v, 3)); }
}
// The folded norm clip8(shift_round(x * g + b, shift)): SMLAL (|x g| <= 2^14, int32), then as sr_clip.
inline v4 norm(v4 x, g4 g, b4 b, int32x4_t neg_shift) { return sr_clip(vmlal_s16(b, x, g), neg_shift); }
// w8: two rows' 4 columns as int8 (row a in bytes 0-3, row b in 4-7). lane2: two lane-layer outputs (SQRSHRN #6 to
// int16, SQXTN to int8 = clip8). sr2: two clip8(shift_round(acc, s)) (SRSHL, SQXTN, SQXTN). On int8 values each
// clip8(shift_round(v, s)) is one instruction, SQRSHL by -s (sq8), for both signs of s.
using w8 = int8x8_t;
inline int8x8_t dup8(int s) { return vdup_n_s8(int8_t(s)); }
inline w8 lane2(acc4 a, acc4 b) { return vqmovn_s16(vqrshrn_high_n_s32(vqrshrn_n_s32(a, 6), b, 6)); }
inline w8 sr2(acc4 a, acc4 b, int32x4_t neg_s) {
    return vqmovn_s16(vcombine_s16(vqmovn_s32(vrshlq_s32(a, neg_s)), vqmovn_s32(vrshlq_s32(b, neg_s))));
}
inline w8 sq8(w8 v, int8x8_t neg_s) { return vqrshl_s8(v, neg_s); }
inline w8 relu8(w8 v) { return vmax_s8(v, vdup_n_s8(0)); }
inline void store_lo(int8_t *p, w8 v) { const int32_t w = vget_lane_s32(vreinterpret_s32_s8(v), 0); std::memcpy(p, &w, 4); }
inline void store_hi(int8_t *p, w8 v) { const int32_t w = vget_lane_s32(vreinterpret_s32_s8(v), 1); std::memcpy(p, &w, 4); }
inline void to_bytes(int8_t *p, w8 v) { vst1_s8(p, v); }
#else
struct acc4 { int32_t v[4]; };
struct v4 { int16_t v[4]; };
struct g4 { int16_t v[4]; };
struct b4 { int32_t v[4]; };
struct int16x4s { int s; };
struct int32x4s { int s; };
inline int16x4s dup16(int s) { return {s}; }
inline int32x4s dup32(int s) { return {s}; }
inline int32_t rshl(int64_t x, int neg_s) {   // SRSHL semantics: shift left by neg_s, rounding when right
    return neg_s >= 0 ? int32_t(x * (int64_t(1) << neg_s)) : int32_t((x + (int64_t(1) << (-neg_s - 1))) >> -neg_s);
}
inline int16_t c8(int64_t x) { return int16_t(x < -128 ? -128 : x > 127 ? 127 : x); }
inline v4 clip8(v4 a) { for (auto &x : a.v) x = c8(x); return a; }
inline v4 lane_out(acc4 acc) { v4 r; for (int i = 0; i < 4; ++i) r.v[i] = c8(rshl(acc.v[i], -6)); return r; }
inline v4 sr_clip(acc4 acc, int32x4s ns) { v4 r; for (int i = 0; i < 4; ++i) r.v[i] = c8(rshl(acc.v[i], ns.s)); return r; }
inline v4 sr_clip(v4 a, int16x4s ns) { v4 r; for (int i = 0; i < 4; ++i) r.v[i] = c8(rshl(a.v[i], ns.s)); return r; }
inline v4 relu(v4 a) { for (auto &x : a.v) x = std::max<int16_t>(x, 0); return a; }
inline v4 add(v4 a, v4 b) { for (int i = 0; i < 4; ++i) a.v[i] = int16_t(a.v[i] + b.v[i]); return a; }
inline v4 shl(v4 a, int16x4s s) { for (auto &x : a.v) x = int16_t(x * (1 << s.s)); return a; }
inline g4 ld_g(const int16_t *p) { g4 r; std::memcpy(r.v, p, sizeof r.v); return r; }
inline b4 ld_b(const int32_t *p) { b4 r; std::memcpy(r.v, p, sizeof r.v); return r; }
inline v4 load4(const int8_t *p) { v4 r; for (int i = 0; i < 4; ++i) r.v[i] = p[i]; return r; }
inline void store4(int8_t *p, v4 a) { for (int i = 0; i < 4; ++i) p[i] = int8_t(a.v[i]); }
inline int8_t lane_of(v4 a, int i) { return int8_t(a.v[i]); }
inline v4 norm(v4 x, g4 g, b4 b, int32x4s ns) {
    v4 r; for (int i = 0; i < 4; ++i) r.v[i] = c8(rshl(int64_t(x.v[i]) * g.v[i] + b.v[i], ns.s)); return r;
}
struct w8 { int8_t v[8]; };
struct int8x8s { int s; };
inline int8x8s dup8(int s) { return {s}; }
inline w8 lane2(acc4 a, acc4 b) { w8 r; for (int i = 0; i < 4; ++i) { r.v[i] = int8_t(c8(rshl(a.v[i], -6))); r.v[i + 4] = int8_t(c8(rshl(b.v[i], -6))); } return r; }
inline w8 sr2(acc4 a, acc4 b, int32x4s ns) { w8 r; for (int i = 0; i < 4; ++i) { r.v[i] = int8_t(c8(rshl(a.v[i], ns.s))); r.v[i + 4] = int8_t(c8(rshl(b.v[i], ns.s))); } return r; }
inline w8 sq8(w8 a, int8x8s ns) { for (auto &x : a.v) x = int8_t(c8(rshl(x, ns.s))); return a; }
inline w8 relu8(w8 a) { for (auto &x : a.v) x = std::max<int8_t>(x, 0); return a; }
inline void store_lo(int8_t *p, w8 v) { std::memcpy(p, v.v, 4); }
inline void store_hi(int8_t *p, w8 v) { std::memcpy(p, v.v + 4, 4); }
inline void to_bytes(int8_t *p, w8 v) { std::memcpy(p, v.v, 8); }
#endif
// Row pairs of a tile of M rows: (0, 1), (2, 3); an odd last row is paired with itself.
#define FVIT_STT_PAIRS for (int e = 0, f = 1 < M ? 1 : 0; e < M; e += 2, f = e + 1 < M ? e + 1 : e)

// ───────────────────────────────────────────────────────── the int8 GEMM micro-kernel
// C[r][n] = bias[n] + sum_k A[r * lda + k] * B(n, k) for MR (1-4) rows and one 4-column block of B, depth
// 16 C + 8 T8. B block layout ("packed"): C + T8 chunks of [n0 16 B][n1 16 B][n2 16 B][n3 16 B]; a depth-8 tail
// chunk has zero upper halves (only its SMULL is issued). The kernels read up to 16 bytes past an A row and 64
// past a B block (preloads): every operand buffer has that much slack.
//
// Why the 16-bit lanes are exact. One step multiplies a 16-byte A chunk by a 16-byte B chunk: SMULL puts the products
// of depths i and SMLAL2 those of depths i + 8 (i = 0..7) into int16 lane i, then SADALP adds lane pairs into the
// int32 accumulators. A single int8 x int8 product lies in [-128 * 127, 128 * 128] = [-16256, 16384], so SMULL never
// overflows; the lane sum of two lies in [-32512, 32768] and overflows int16 only at 32768, i.e. if both products
// are (-128)(-128). Every A operand here is an int8 activation that can be -128, so the condition is on the B side:
//  * lane layers (B = weights): `Packed` marks a layer `safe` if some output row has -128 at both depths i and i + 8
//    of a chunk; such a layer runs the SAFE variant (each SMULL widened by its own SADALP). This archive has none;
//  * Q.K^T (B = k): |q| <= bound(s_q), |k| <= bound(s_k) after their requantisation shifts; the SAFE variant is
//    chosen unless 2 bound(s_q) bound(s_k) <= 32767 (qk_safe); this archive's shifts (s_q 2, s_k 3) give |q| <= 33,
//    |k| <= 17;
//  * P.V^T (B = V^T): P = ReLU output in [0, 127], so |p v| <= 127 * 128 and a pair sum <= 32512: always exact.
// The depth-8 tail issues SMULL only (one product a lane). The int32 accumulators hold at most 144 products plus the
// bias, below 2^22.
constexpr int SLACK = 64;
alignas(16) inline const int32_t ZERO_BIAS[4] = {0, 0, 0, 0};
inline int packed_offset(int n, int k, int C, int T8) {
    return (n / 4) * 64 * (C + T8) + (k / 16) * 64 + (n % 4) * 16 + k % 16;
}
#if FVIT_STT_NEON
template <int MR, bool SAFE, int C, int T8>
FVIT_STT_INLINE inline void tile(const int8_t *A, int lda, const int8_t *B, const int32_t *bias, acc4 out[MR]) {
    int32x4_t acc[MR][4];
    for (int r = 0; r < MR; ++r) for (int n = 0; n < 4; ++n) acc[r][n] = vdupq_n_s32(0);
    for (int c = 0; c < C; ++c) {
        int8x16_t b[4];
        for (int n = 0; n < 4; ++n) b[n] = vld1q_s8(B + 64 * c + 16 * n);
        for (int r = 0; r < MR; ++r) {
            const int8x16_t a = vld1q_s8(A + r * lda + 16 * c);
            for (int n = 0; n < 4; ++n) {
                if (SAFE) {
                    acc[r][n] = vpadalq_s16(acc[r][n], vmull_s8(vget_low_s8(a), vget_low_s8(b[n])));
                    acc[r][n] = vpadalq_s16(acc[r][n], vmull_high_s8(a, b[n]));
                } else {
                    // |p| <= 2 * 128 * 127 unless both weights of the lane pair are -128 (checked at load time)
                    const int16x8_t p = vmlal_high_s8(vmull_s8(vget_low_s8(a), vget_low_s8(b[n])), a, b[n]);
                    acc[r][n] = vpadalq_s16(acc[r][n], p);
                }
            }
        }
    }
    if (T8) {
        int8x8_t b[4];
        for (int n = 0; n < 4; ++n) b[n] = vld1_s8(B + 64 * C + 16 * n);
        for (int r = 0; r < MR; ++r) {
            const int8x8_t a = vld1_s8(A + r * lda + 16 * C);
            for (int n = 0; n < 4; ++n) acc[r][n] = vpadalq_s16(acc[r][n], vmull_s8(a, b[n]));
        }
    }
    const int32x4_t bv = vld1q_s32(bias);
    for (int r = 0; r < MR; ++r)
        out[r] = vaddq_s32(vpaddq_s32(vpaddq_s32(acc[r][0], acc[r][1]), vpaddq_s32(acc[r][2], acc[r][3])), bv);
}
// The 4-row tile in assembly: GCC (13.4, -mcpu=cortex-a53) issues all 16 SMULL / SMLAL2 products of a step before
// their SADALPs, which needs 40 vector registers, and spills 4 accumulators to the stack inside the depth loop.
// Here: accumulators v16-v31 (row r, column n: v16 + 4 r + n), A rows v0-v3, B columns v4-v7, products v8-v15.
// Rows 0-1, then rows 2-3: 8 products in flight, so each SMLAL2 / SADALP issues 8 instructions after its producer,
// and rows 0-1's SADALPs interleave with rows 2-3's SMULLs. The first step starts the accumulators with SADDLP.
// The next step's A rows and B block load as soon as their registers are free (the last step's preloads are the
// depth-8 tail, or unused). Results (with the bias) stay in v16 / v20 / v24 / v28 for the inlined epilogue.
template <bool T8>
FVIT_STT_INLINE inline void tile4_asm(const int8_t *A, long lda, const int8_t *B, long C, const int32_t *bias, acc4 out[4]) {
    const int8_t *a0 = A, *a1 = A + lda, *a2 = A + 2 * lda, *a3 = A + 3 * lda;
    register int32x4_t o0 asm("v16"), o1 asm("v20"), o2 asm("v24"), o3 asm("v28");
    asm volatile(
        "ld1 {v4.16b, v5.16b, v6.16b, v7.16b}, [%[b]], #64\n"
        "ldr q0, [%[a0]], #16\n ldr q1, [%[a1]], #16\n ldr q2, [%[a2]], #16\n ldr q3, [%[a3]], #16\n"
        // step 1 starts the accumulators (SADDLP)
        "subs %[c], %[c], #1\n smull v8.8h, v0.8b, v4.8b\n smull v9.8h, v0.8b, v5.8b\n"
        "smull v10.8h, v0.8b, v6.8b\n smull v11.8h, v0.8b, v7.8b\n smull v12.8h, v1.8b, v4.8b\n"
        "smull v13.8h, v1.8b, v5.8b\n smull v14.8h, v1.8b, v6.8b\n smull v15.8h, v1.8b, v7.8b\n"
        "smlal2 v8.8h, v0.16b, v4.16b\n smlal2 v9.8h, v0.16b, v5.16b\n smlal2 v10.8h, v0.16b, v6.16b\n"
        "smlal2 v11.8h, v0.16b, v7.16b\n smlal2 v12.8h, v1.16b, v4.16b\n smlal2 v13.8h, v1.16b, v5.16b\n"
        "smlal2 v14.8h, v1.16b, v6.16b\n smlal2 v15.8h, v1.16b, v7.16b\n ldr q0, [%[a0]], #16\n"
        "saddlp v16.4s, v8.8h\n smull v8.8h, v2.8b, v4.8b\n saddlp v17.4s, v9.8h\n"
        "smull v9.8h, v2.8b, v5.8b\n saddlp v18.4s, v10.8h\n smull v10.8h, v2.8b, v6.8b\n"
        "saddlp v19.4s, v11.8h\n smull v11.8h, v2.8b, v7.8b\n ldr q1, [%[a1]], #16\n"
        "saddlp v20.4s, v12.8h\n smull v12.8h, v3.8b, v4.8b\n saddlp v21.4s, v13.8h\n"
        "smull v13.8h, v3.8b, v5.8b\n saddlp v22.4s, v14.8h\n smull v14.8h, v3.8b, v6.8b\n"
        "saddlp v23.4s, v15.8h\n smull v15.8h, v3.8b, v7.8b\n smlal2 v8.8h, v2.16b, v4.16b\n"
        "smlal2 v9.8h, v2.16b, v5.16b\n smlal2 v10.8h, v2.16b, v6.16b\n smlal2 v11.8h, v2.16b, v7.16b\n"
        "smlal2 v12.8h, v3.16b, v4.16b\n smlal2 v13.8h, v3.16b, v5.16b\n smlal2 v14.8h, v3.16b, v6.16b\n"
        "smlal2 v15.8h, v3.16b, v7.16b\n ld1 {v4.16b, v5.16b, v6.16b, v7.16b}, [%[b]], #64\n ldr q2, [%[a2]], #16\n"
        "saddlp v24.4s, v8.8h\n saddlp v25.4s, v9.8h\n saddlp v26.4s, v10.8h\n"
        "saddlp v27.4s, v11.8h\n ldr q3, [%[a3]], #16\n saddlp v28.4s, v12.8h\n"
        "saddlp v29.4s, v13.8h\n saddlp v30.4s, v14.8h\n saddlp v31.4s, v15.8h\n"
        "b.eq 3f\n"
        "1:\n"
        "subs %[c], %[c], #1\n smull v8.8h, v0.8b, v4.8b\n smull v9.8h, v0.8b, v5.8b\n"
        "smull v10.8h, v0.8b, v6.8b\n smull v11.8h, v0.8b, v7.8b\n smull v12.8h, v1.8b, v4.8b\n"
        "smull v13.8h, v1.8b, v5.8b\n smull v14.8h, v1.8b, v6.8b\n smull v15.8h, v1.8b, v7.8b\n"
        "smlal2 v8.8h, v0.16b, v4.16b\n smlal2 v9.8h, v0.16b, v5.16b\n smlal2 v10.8h, v0.16b, v6.16b\n"
        "smlal2 v11.8h, v0.16b, v7.16b\n smlal2 v12.8h, v1.16b, v4.16b\n smlal2 v13.8h, v1.16b, v5.16b\n"
        "smlal2 v14.8h, v1.16b, v6.16b\n smlal2 v15.8h, v1.16b, v7.16b\n ldr q0, [%[a0]], #16\n"
        "sadalp v16.4s, v8.8h\n smull v8.8h, v2.8b, v4.8b\n sadalp v17.4s, v9.8h\n"
        "smull v9.8h, v2.8b, v5.8b\n sadalp v18.4s, v10.8h\n smull v10.8h, v2.8b, v6.8b\n"
        "sadalp v19.4s, v11.8h\n smull v11.8h, v2.8b, v7.8b\n ldr q1, [%[a1]], #16\n"
        "sadalp v20.4s, v12.8h\n smull v12.8h, v3.8b, v4.8b\n sadalp v21.4s, v13.8h\n"
        "smull v13.8h, v3.8b, v5.8b\n sadalp v22.4s, v14.8h\n smull v14.8h, v3.8b, v6.8b\n"
        "sadalp v23.4s, v15.8h\n smull v15.8h, v3.8b, v7.8b\n smlal2 v8.8h, v2.16b, v4.16b\n"
        "smlal2 v9.8h, v2.16b, v5.16b\n smlal2 v10.8h, v2.16b, v6.16b\n smlal2 v11.8h, v2.16b, v7.16b\n"
        "smlal2 v12.8h, v3.16b, v4.16b\n smlal2 v13.8h, v3.16b, v5.16b\n smlal2 v14.8h, v3.16b, v6.16b\n"
        "smlal2 v15.8h, v3.16b, v7.16b\n ld1 {v4.16b, v5.16b, v6.16b, v7.16b}, [%[b]], #64\n ldr q2, [%[a2]], #16\n"
        "sadalp v24.4s, v8.8h\n sadalp v25.4s, v9.8h\n sadalp v26.4s, v10.8h\n"
        "sadalp v27.4s, v11.8h\n ldr q3, [%[a3]], #16\n sadalp v28.4s, v12.8h\n"
        "sadalp v29.4s, v13.8h\n sadalp v30.4s, v14.8h\n sadalp v31.4s, v15.8h\n"
        "b.ne 1b\n"
        "3:\n"
        "cbz %w[t8], 2f\n"   // depth-8 tail: the preloaded step, lower halves only (SMULL + SADALP)
        "smull v8.8h, v0.8b, v4.8b\n smull v9.8h, v0.8b, v5.8b\n smull v10.8h, v0.8b, v6.8b\n"
        "smull v11.8h, v0.8b, v7.8b\n smull v12.8h, v1.8b, v4.8b\n smull v13.8h, v1.8b, v5.8b\n"
        "smull v14.8h, v1.8b, v6.8b\n smull v15.8h, v1.8b, v7.8b\n sadalp v16.4s, v8.8h\n"
        "smull v8.8h, v2.8b, v4.8b\n sadalp v17.4s, v9.8h\n smull v9.8h, v2.8b, v5.8b\n"
        "sadalp v18.4s, v10.8h\n smull v10.8h, v2.8b, v6.8b\n sadalp v19.4s, v11.8h\n"
        "smull v11.8h, v2.8b, v7.8b\n sadalp v20.4s, v12.8h\n smull v12.8h, v3.8b, v4.8b\n"
        "sadalp v21.4s, v13.8h\n smull v13.8h, v3.8b, v5.8b\n sadalp v22.4s, v14.8h\n"
        "smull v14.8h, v3.8b, v6.8b\n sadalp v23.4s, v15.8h\n smull v15.8h, v3.8b, v7.8b\n"
        "sadalp v24.4s, v8.8h\n sadalp v25.4s, v9.8h\n sadalp v26.4s, v10.8h\n"
        "sadalp v27.4s, v11.8h\n sadalp v28.4s, v12.8h\n sadalp v29.4s, v13.8h\n"
        "sadalp v30.4s, v14.8h\n sadalp v31.4s, v15.8h\n"
        "2:\n"
        "addp v16.4s, v16.4s, v17.4s\n addp v18.4s, v18.4s, v19.4s\n addp v20.4s, v20.4s, v21.4s\n"
        "addp v22.4s, v22.4s, v23.4s\n addp v24.4s, v24.4s, v25.4s\n addp v26.4s, v26.4s, v27.4s\n"
        "addp v28.4s, v28.4s, v29.4s\n addp v30.4s, v30.4s, v31.4s\n ld1 {v0.4s}, [%[bias]]\n"
        "addp v16.4s, v16.4s, v18.4s\n addp v20.4s, v20.4s, v22.4s\n addp v24.4s, v24.4s, v26.4s\n"
        "addp v28.4s, v28.4s, v30.4s\n add v16.4s, v16.4s, v0.4s\n add v20.4s, v20.4s, v0.4s\n"
        "add v24.4s, v24.4s, v0.4s\n add v28.4s, v28.4s, v0.4s\n"
        : [a0] "+r"(a0), [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3), [b] "+r"(B), [c] "+r"(C),
          "=w"(o0), "=w"(o1), "=w"(o2), "=w"(o3)
        : [t8] "r"(int(T8)), [bias] "r"(bias)
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v17", "v18", "v19", "v21", "v22", "v23", "v25", "v26", "v27", "v29", "v30", "v31");
    out[0] = o0; out[1] = o1; out[2] = o2; out[3] = o3;
}
#else
template <int MR, bool SAFE, int C, int T8>
inline void tile(const int8_t *A, int lda, const int8_t *B, const int32_t *bias, acc4 out[MR]) {
    for (int r = 0; r < MR; ++r)
        for (int n = 0; n < 4; ++n) {
            int32_t s = bias[n];
            for (int c = 0; c < C; ++c)
                for (int i = 0; i < 16; ++i) s += A[r * lda + 16 * c + i] * B[64 * c + 16 * n + i];
            if (T8) for (int i = 0; i < 8; ++i) s += A[r * lda + 16 * C + i] * B[64 * C + 16 * n + i];
            out[r].v[n] = s;
        }
}
#endif
template <int M> using rows_t = std::integral_constant<int, M>;
// Rows [r0, r1) of A (A0 = row r0), all nb column blocks of B, bias per column (or none):
// epi(first row, first column, acc4 o[M], rows_t<M>) for each tile of M = 4 rows (and a 1-3 row remainder).
template <bool SAFE, int C, int T8, class E>
inline void gemm(const int8_t *A0, int lda, int r0, int r1, const int8_t *B, int nb, const int32_t *bias, E &&epi) {
    constexpr int BS = 64 * (C + T8);
    for (int j = 0; j < nb; ++j) {
        const int8_t *Bj = B + j * BS;
        const int32_t *bj = bias ? bias + 4 * j : ZERO_BIAS;
        int r = r0;
        acc4 o[4];
        for (; r + 4 <= r1; r += 4) {
#if FVIT_STT_NEON
            if (!SAFE) tile4_asm<T8 != 0>(A0 + (r - r0) * lda, lda, Bj, C, bj, o);
            else
#endif
            tile<4, SAFE, C, T8>(A0 + (r - r0) * lda, lda, Bj, bj, o);
            epi(r, 4 * j, o, rows_t<4>());
        }
        switch (r1 - r) {
        case 3: tile<3, SAFE, C, T8>(A0 + (r - r0) * lda, lda, Bj, bj, o); epi(r, 4 * j, o, rows_t<3>()); break;
        case 2: tile<2, SAFE, C, T8>(A0 + (r - r0) * lda, lda, Bj, bj, o); epi(r, 4 * j, o, rows_t<2>()); break;
        case 1: tile<1, SAFE, C, T8>(A0 + (r - r0) * lda, lda, Bj, bj, o); epi(r, 4 * j, o, rows_t<1>()); break;
        default: break;
        }
    }
}

// ───────────────────────────────────────────────────────── the optimised encoder
struct Packed {   // a lane layer: packed weights, 64 b, and whether the 16-bit pair sums could overflow
    std::vector<int8_t> w;
    std::vector<int32_t> bias;
    int nb = 0;
    bool safe = false;
    Packed() = default;
    Packed(const Lane &l, int C, int T8) : w(size_t(l.out / 4) * 64 * (C + T8) + SLACK, 0), bias(size_t(l.out)), nb(l.out / 4) {
        if (l.out % 4 || 16 * C + 8 * T8 < l.in || 16 * C + 8 * T8 >= l.in + 8) throw std::runtime_error("bad packing");
        for (int n = 0; n < l.out; ++n) {
            bias[size_t(n)] = 64 * l.bw[n];
            for (int k = 0; k < l.in; ++k) w[size_t(packed_offset(n, k, C, T8))] = l.w[n * l.in + k];
            // SMULL + SMLAL2 put the products of depth k and k + 8 (k % 16 < 8) in one int16 lane: they can reach
            // 32768 only if both weights are -128 (activations are clip8 values, products >= -128 * 127).
            for (int k = 0; k + 8 < 16 * C && k + 8 < l.in; ++k)
                if (k % 16 < 8 && l.w[n * l.in + k] == -128 && l.w[n * l.in + k + 8] == -128) safe = true;
        }
    }
};

// One epilogue body for every tile: all loads and arithmetic of the M rows first, then the stores (int8 stores may
// alias everything, so this order is what lets the compiler interleave the rows' dependency chains).
#define FVIT_STT_EPI [&](int r, int n, const acc4 *o, auto mr) FVIT_STT_INLINE
#define FVIT_STT_ROWS constexpr int M = decltype(mr)::value

class Encoder {
public:
    Encoder(const Params &p, int n_passes, int threads) : P(p), np(n_passes), nthreads(threads) {
        if (n_passes < 1 || n_passes > p.n_passes) throw std::runtime_error("bad pass count");
        if (threads < 1 || threads > NT) throw std::runtime_error("bad thread count");
        embed = Packed(p.embed, 7, 0);       // depth 108 -> 112
        latent = Packed(p.latent, 4, 1);     // depth 72 = 4 x 16 + 8
        for (int i = 0; i < np; ++i) {
            const PassP &q = p.passes[size_t(i)];
            PassK k;
            k.qkv = Packed(q.qkv, 4, 1); k.proj = Packed(q.proj, 4, 1); k.ff1 = Packed(q.ff1, 4, 1); k.ff2 = Packed(q.ff2, 9, 0);
            for (int c = 0; c < D; ++c) {
                k.g1[c] = int16_t(q.n1.g[size_t(c)]); k.b1[c] = q.n1.b[size_t(c)];
                k.g2[c] = int16_t(q.n2.g[size_t(c)]); k.b2[c] = q.n2.b[size_t(c)];
                if (q.n1.g[size_t(c)] < -128 || q.n1.g[size_t(c)] > 127 || q.n2.g[size_t(c)] < -128 || q.n2.g[size_t(c)] > 127)
                    throw std::runtime_error("norm gain outside int8");
            }
            k.sh1 = q.n1.shift; k.sh2 = q.n2.shift;
            k.sq = q.e_q - q.e_qkv; k.sk = q.e_k - q.e_qkv; k.sv = q.e_v - q.e_qkv;
            k.s_sh = q.e_s - q.e_q - q.e_k; k.p_sh = q.e_p - (q.e_s - 6); k.o_sh = q.e_ao - q.e_p - q.e_v;
            k.hid_sh = q.e_hid - q.e_ff1;
            requant_terms(p.e_stream, q.e_attn, p.e_stream, k.attn_sa, k.attn_sb, k.attn_sh);
            requant_terms(p.e_stream, q.e_mlp, p.e_stream, k.mlp_sa, k.mlp_sb, k.mlp_sh);
            for (int s : {k.sq, k.sk, k.sv, k.p_sh, k.hid_sh})
                if (s < -7 || s > 15) throw std::runtime_error("unsupported int8 requantisation shift");
            for (int s : {k.s_sh, k.o_sh, k.sh1, k.sh2})
                if (s < -15 || s > 30) throw std::runtime_error("unsupported int32 requantisation shift");
            // Q.K pairs two products per int16 lane: the SAFE kernel unless 2 |q| |k| stays below 2^15.
            k.qk_safe = bound(k.sq) * bound(k.sk) > 16383;
            if (127 * bound(k.sv) > 16383) throw std::runtime_error("P.V operand bound");   // P in [0, 127]
            pk.push_back(k);
        }
        requant_terms(p.e_embed, p.e_extra, p.e_stream, e_sa, e_sb, e_sh);
        for (int i = 0; i < NT * D; ++i) extra[i] = p.extra[i];
        for (int i = 0; i < 2; ++i) { std::fill_n(kb[i], H * NT * 16, int8_t(0)); std::fill_n(vt[i], H * VT_HEAD, int8_t(0)); }
        std::fill_n(qb, NT * H * 16, int8_t(0));
        pb.assign(size_t(threads) * NT * 104 + SLACK, 0);
    }
    bool any_safe_kernel() const {
        bool s = embed.safe || latent.safe;
        for (auto &k : pk) s = s || k.qkv.safe || k.proj.safe || k.ff1.safe || k.ff2.safe || k.qk_safe;
        return s;
    }
    void force_safe_kernels() {   // tests only: the overflow-safe variant everywhere (unused by this archive)
        embed.safe = latent.safe = true;
        for (auto &k : pk) k.qkv.safe = k.proj.safe = k.ff1.safe = k.ff2.safe = k.qk_safe = true;
    }
    // The input layout (untimed): 100 rows of ROW bytes, the 108 picture values then 4 zeros. A buffer of n crops
    // needs n * PADDED + SLACK bytes (the kernel reads up to 16 bytes past a row).
    static constexpr int ROW = 112;
    static constexpr size_t PADDED = size_t(NT) * ROW;
    static void prepare(const int8_t *pictures, int8_t *padded) {
        for (int r = 0; r < NT; ++r) {
            std::memcpy(padded + r * ROW, pictures + r * NPIC, NPIC);
            std::memset(padded + r * ROW + NPIC, 0, ROW - NPIC);
        }
    }
    // ════════ TIMED: padded rows (prepare) -> 100 x 16 latent. The whole timed interval is this call.
    void encode_padded(const int8_t *padded, int8_t *lat) { run<false>(padded, lat, nullptr); }
    // Checks only: the same code with every stage also stored into tr.
    void encode_trace(const int8_t *padded, int8_t *lat, Trace &tr) { run<true>(padded, lat, &tr); }

private:
    static constexpr int VT_HEAD = 3 * 7 * 64;   // one head's V^T: 3 blocks of 4 dims x 104 keys, packed
    struct PassK {
        Packed qkv, proj, ff1, ff2;
        alignas(16) int16_t g1[D], g2[D];
        alignas(16) int32_t b1[D], b2[D];
        int sh1, sh2, sq, sk, sv, s_sh, p_sh, o_sh, hid_sh, attn_sa, attn_sb, attn_sh, mlp_sa, mlp_sb, mlp_sh;
        bool qk_safe;
    };
    static int bound(int s) { return s <= 0 ? 128 : (128 >> s) + 1; }   // max |clip8(shift_round(int8, s))| (+1 slack)
    // add_requant(A, ea, B, eb, e_out) = clip8(shift_round((A << sa) + (B << sb), sh)), computed in int16 lanes
    // (SSHL, ADD, SRSHL, clip8). Exact if nothing wraps in int16: |A|, |B| <= 128, so |sum| <= 128 (2^sa + 2^sb), and
    // a left shift (sh < 0) multiplies that by 2^-sh; a right shift cannot overflow (see the vector helpers).
    static void requant_terms(int ea, int eb, int e_out, int &sa, int &sb, int &sh) {
        const int mm = std::min(ea, eb);
        sa = ea - mm; sb = eb - mm; sh = e_out - mm;
        if (sa > 6 || sb > 6 || sh < -7 || sh > 15 || ((128L << sa) + (128L << sb)) << std::max(0, -sh) > 32767)
            throw std::runtime_error("unsupported add_requant exponents");
    }
    template <int C, int T8, class E>
    static void lane_gemm(const Packed &L, const int8_t *A0, int lda, int r0, int r1, E &&e) {
        if (L.safe) gemm<true, C, T8>(A0, lda, r0, r1, L.w.data(), L.nb, L.bias.data(), e);
        else gemm<false, C, T8>(A0, lda, r0, r1, L.w.data(), L.nb, L.bias.data(), e);
    }

    template <bool TR> void run(const int8_t *rows, int8_t *lat, Trace *tr) {
        #pragma omp parallel num_threads(nthreads)
        body<TR>(omp_get_thread_num(), omp_get_num_threads(), rows, lat, tr);
    }

    // One output, executed by every thread on its own tokens [r0, r1): rows = the padded picture rows (ROW bytes).
    template <bool TR> void body(int tid, int nt, const int8_t *rows, int8_t *lat, Trace *tr) {
        const int r0 = tid * NT / nt, r1 = (tid + 1) * NT / nt;
        // embed; x0 = add_requant(tok, e_embed, extra, e_extra, e_stream); x = x0; z = norm1 of pass 1
        {
            const PassK &k1 = pk[0];
            const auto esa = dup16(e_sa), esb = dup16(e_sb), nsh = dup16(-e_sh);
            const auto n1 = dup32(-k1.sh1);
            lane_gemm<7, 0>(embed, rows + r0 * ROW, ROW, r0, r1, FVIT_STT_EPI {
                FVIT_STT_ROWS;
                const g4 g = ld_g(k1.g1 + n); const b4 b = ld_b(k1.b1 + n);
                v4 v[M], zz[M];
                for (int i = 0; i < M; ++i) {
                    v[i] = sr_clip(add(shl(lane_out(o[i]), esa), shl(load4(extra + (r + i) * D + n), esb)), nsh);
                    zz[i] = norm(v[i], g, b, n1);
                }
                for (int i = 0; i < M; ++i) {
                    const int at = (r + i) * D + n;
                    store4(x0 + at, v[i]); store4(x + at, v[i]); store4(z + at, zz[i]);
                    if (TR) { store4(tr->x0 + at, v[i]); store4(tr->pass[0].stream_in + at, v[i]); store4(tr->pass[0].norm1 + at, zz[i]); }
                }
            });
        }
        for (int i = 0; i < np; ++i) {
            const PassK &k = pk[size_t(i)];
            int8_t *K = kb[i & 1], *V = vt[i & 1];
            // qkv: q -> qb[t][h][16], k -> K[h][t][16] (the Q.K B operand), v -> V^T packed per head (P.V B operand)
            {
                const auto nq = dup8(-k.sq), nk = dup8(-k.sk), nv = dup8(-k.sv);
                lane_gemm<4, 1>(k.qkv, z + r0 * D, D, r0, r1, FVIT_STT_EPI {
                    FVIT_STT_ROWS;
                    w8 y[2];
                    const auto sh = n < D ? nq : n < 2 * D ? nk : nv;
                    FVIT_STT_PAIRS y[e / 2] = sq8(lane2(o[e], o[f]), sh);
                    if (n < D) {
                        int8_t *dst = qb + r * (H * 16) + (n / HD) * 16 + n % HD;
                        FVIT_STT_PAIRS {
                            store_lo(dst + e * (H * 16), y[e / 2]); if (f != e) store_hi(dst + f * (H * 16), y[e / 2]);
                            if (TR) { store_lo(tr->pass[i].q + (r + e) * D + n, y[e / 2]); if (f != e) store_hi(tr->pass[i].q + (r + f) * D + n, y[e / 2]); }
                        }
                    } else if (n < 2 * D) {
                        const int c = n - D;
                        int8_t *dst = K + (c / HD) * (NT * 16) + r * 16 + c % HD;
                        FVIT_STT_PAIRS {
                            store_lo(dst + e * 16, y[e / 2]); if (f != e) store_hi(dst + f * 16, y[e / 2]);
                            if (TR) { store_lo(tr->pass[i].k + (r + e) * D + c, y[e / 2]); if (f != e) store_hi(tr->pass[i].k + (r + f) * D + c, y[e / 2]); }
                        }
                    } else {
                        const int c = n - 2 * D, h = c / HD, d = c % HD;
                        int8_t *base = V + h * VT_HEAD;
                        FVIT_STT_PAIRS {
                            int8_t b[8]; to_bytes(b, y[e / 2]);
                            for (int l = 0; l < 4; ++l) base[packed_offset(d + l, r + e, 6, 1)] = b[l];
                            if (f != e) for (int l = 0; l < 4; ++l) base[packed_offset(d + l, r + f, 6, 1)] = b[4 + l];
                            if (TR) { std::memcpy(tr->pass[i].v + (r + e) * D + c, b, 4); if (f != e) std::memcpy(tr->pass[i].v + (r + f) * D + c, b + 4, 4); }
                        }
                    }
                });
            }
            #pragma omp barrier
            // attention, per head: S = Q K^T (scores), P = clip8(shift_round(relu(S), p_sh)), O = P V
            {
                int8_t *P8 = pb.data() + size_t(tid) * NT * 104;
                const auto ns = dup32(-k.s_sh), no = dup32(-k.o_sh);
                const auto npp = dup8(-k.p_sh);
                for (int h = 0; h < H; ++h) {
                    auto qk = FVIT_STT_EPI {
                        FVIT_STT_ROWS;
                        w8 s[2], p[2];
                        FVIT_STT_PAIRS { s[e / 2] = sr2(o[e], o[f], ns); p[e / 2] = sq8(relu8(s[e / 2]), npp); }
                        int8_t *dst = P8 + (r - r0) * 104 + n;
                        FVIT_STT_PAIRS {
                            store_lo(dst + e * 104, p[e / 2]); if (f != e) store_hi(dst + f * 104, p[e / 2]);
                            if (TR) {
                                int8_t *ts = tr->pass[i].scores + (h * NT + r) * NT + n, *ta = tr->pass[i].attn + (h * NT + r) * NT + n;
                                store_lo(ts + e * NT, s[e / 2]); store_lo(ta + e * NT, p[e / 2]);
                                if (f != e) { store_hi(ts + f * NT, s[e / 2]); store_hi(ta + f * NT, p[e / 2]); }
                            }
                        }
                    };
                    const int8_t *qa = qb + r0 * (H * 16) + h * 16;
                    if (k.qk_safe) gemm<true, 1, 0>(qa, H * 16, r0, r1, K + h * NT * 16, NT / 4, nullptr, qk);
                    else gemm<false, 1, 0>(qa, H * 16, r0, r1, K + h * NT * 16, NT / 4, nullptr, qk);
                    gemm<false, 6, 1>(P8, 104, r0, r1, V + h * VT_HEAD, HD / 4, nullptr, FVIT_STT_EPI {
                        FVIT_STT_ROWS;
                        w8 a[2];
                        FVIT_STT_PAIRS a[e / 2] = sr2(o[e], o[f], no);
                        FVIT_STT_PAIRS {
                            store_lo(ob + (r + e) * D + h * HD + n, a[e / 2]); if (f != e) store_hi(ob + (r + f) * D + h * HD + n, a[e / 2]);
                            if (TR) { store_lo(tr->pass[i].apply + (r + e) * D + h * HD + n, a[e / 2]); if (f != e) store_hi(tr->pass[i].apply + (r + f) * D + h * HD + n, a[e / 2]); }
                        }
                    });
                }
            }
            // proj; x = add_requant(x, e_stream, a, e_attn, e_stream); z = norm2(x)
            {
                const auto sa = dup16(k.attn_sa), sb = dup16(k.attn_sb), nsh = dup16(-k.attn_sh);
                const auto n2 = dup32(-k.sh2);
                lane_gemm<4, 1>(k.proj, ob + r0 * D, D, r0, r1, FVIT_STT_EPI {
                    FVIT_STT_ROWS;
                    const g4 g = ld_g(k.g2 + n); const b4 b = ld_b(k.b2 + n);
                    v4 a[M], xx[M], zz[M];
                    for (int e = 0; e < M; ++e) {
                        a[e] = lane_out(o[e]);
                        xx[e] = sr_clip(add(shl(load4(x + (r + e) * D + n), sa), shl(a[e], sb)), nsh);
                        zz[e] = norm(xx[e], g, b, n2);
                    }
                    for (int e = 0; e < M; ++e) {
                        const int at = (r + e) * D + n;
                        store4(x + at, xx[e]); store4(z + at, zz[e]);
                        if (TR) { store4(tr->pass[i].attn_out + at, a[e]); store4(tr->pass[i].stream_mid + at, xx[e]); store4(tr->pass[i].norm2 + at, zz[e]); }
                    }
                });
            }
            // ff1; hid = clip8(shift_round(relu(y), e_hid - e_ff1))
            {
                const auto nh = dup8(-k.hid_sh);
                lane_gemm<4, 1>(k.ff1, z + r0 * D, D, r0, r1, FVIT_STT_EPI {
                    FVIT_STT_ROWS;
                    w8 hh[2];
                    FVIT_STT_PAIRS hh[e / 2] = sq8(relu8(lane2(o[e], o[f])), nh);
                    FVIT_STT_PAIRS {
                        store_lo(hid + (r + e) * HID + n, hh[e / 2]); if (f != e) store_hi(hid + (r + f) * HID + n, hh[e / 2]);
                        if (TR) { store_lo(tr->pass[i].hidden + (r + e) * HID + n, hh[e / 2]); if (f != e) store_hi(tr->pass[i].hidden + (r + f) * HID + n, hh[e / 2]); }
                    }
                });
            }
            // ff2; x = add_requant(x, e_stream, m, e_mlp, e_stream); then the next pass's x += x0 and norm1
            {
                const auto sa = dup16(k.mlp_sa), sb = dup16(k.mlp_sb), nsh = dup16(-k.mlp_sh);
                const bool next = i + 1 < np;
                const PassK &kn = pk[size_t(next ? i + 1 : i)];
                const auto n1 = dup32(-kn.sh1);
                lane_gemm<9, 0>(k.ff2, hid + r0 * HID, HID, r0, r1, FVIT_STT_EPI {
                    FVIT_STT_ROWS;
                    const g4 g = ld_g(kn.g1 + n); const b4 b = ld_b(kn.b1 + n);
                    v4 m[M], out[M], xn[M] = {}, zz[M] = {};   // xn, zz: only with a next pass
                    for (int e = 0; e < M; ++e) {
                        const int at = (r + e) * D + n;
                        m[e] = lane_out(o[e]);
                        out[e] = sr_clip(add(shl(load4(x + at), sa), shl(m[e], sb)), nsh);
                        if (next) { xn[e] = clip8(add(out[e], load4(x0 + at))); zz[e] = norm(xn[e], g, b, n1); }
                    }
                    for (int e = 0; e < M; ++e) {
                        const int at = (r + e) * D + n;
                        if (TR) { store4(tr->pass[i].mlp_out + at, m[e]); store4(tr->pass[i].stream_out + at, out[e]); }
                        if (next) {
                            store4(x + at, xn[e]); store4(z + at, zz[e]);
                            if (TR) { store4(tr->pass[i + 1].stream_in + at, xn[e]); store4(tr->pass[i + 1].norm1 + at, zz[e]); }
                        } else {
                            store4(x + at, out[e]);
                        }
                    }
                });
            }
        }
        lane_gemm<4, 1>(latent, x + r0 * D, D, r0, r1, FVIT_STT_EPI {
            FVIT_STT_ROWS;
            w8 l[2];
            FVIT_STT_PAIRS l[e / 2] = lane2(o[e], o[f]);
            FVIT_STT_PAIRS {
                store_lo(lat + (r + e) * LAT + n, l[e / 2]); if (f != e) store_hi(lat + (r + f) * LAT + n, l[e / 2]);
                if (TR) { store_lo(tr->latent + (r + e) * LAT + n, l[e / 2]); if (f != e) store_hi(tr->latent + (r + f) * LAT + n, l[e / 2]); }
            }
        });
    }

    const Params &P;
    int np, nthreads;
    Packed embed, latent;
    std::vector<PassK> pk;
    int e_sa = 0, e_sb = 0, e_sh = 0;
    alignas(64) int8_t extra[NT * D], x0[NT * D], x[NT * D], z[NT * D], ob[NT * D], hid[NT * HID];
    alignas(64) int8_t qb[NT * H * 16];
    alignas(64) int8_t kb[2][H * NT * 16];
    alignas(64) int8_t vt[2][H * VT_HEAD];
    alignas(64) int8_t slack[SLACK];   // kernel over-reads past the last operand above
    std::vector<int8_t> pb;   // per thread: P of one head, own tokens x 104 keys (100..103 stay zero)
};
#undef FVIT_STT_EPI
#undef FVIT_STT_ROWS
#undef FVIT_STT_PAIRS
}  // namespace fvit_stt
