#pragma once
// GBP-DFF (depth from focus + integer Gaussian belief propagation) on the Arm Cortex-A53: the measured A53 baseline.
//
// What it is. One depth map from a 32-slice focal stack: the focus measure (exact 10-bit modified Laplacian, first
// argmax over the slices, top-quarter threshold), then integer GBP on three levels N/12 -> N/2 -> N (10 -> 60 -> 120
// at N = 120) with 20 / 40 / 5 iterations, each level warm-started from the one below. Output byte per pixel =
// (MU >> 1) & 255, MU the finest belief mean in Q4 labels.
// Where it sits. The algorithm of the harness apps gbp-dff-opt (Div::Udiv), gbp-dff-opt-recip (Div::Recip) and
// gbp-dff-opt-neon (Div::Neon) in app.cpp; built by the Makefile on ../../common/a53_harness/. Read ../README.md (the
// task and the timed interval), then Pipeline::run_t below (the timed unit), then iterate() (the inner loop, 9
// divisions per pixel-iteration) and iterate4() (the same with 8 of them in NEON).
// Contract. Bit-exact with the integer reference focus_fixed.streaming_focus(stack, 10) +
// gbp_fixed.run_pipeline(observed, label, (20, 40, 5)) (tools/belief_propagation/, see ../reference/README.md), with
// tools/belief_propagation/gbp_cpu.cpp's integer focus-stack path and with the superseded uint64 baseline
// examples/baselines/gbp_dff.hpp (app.cpp checks all three); only the organisation differs.
//
// Why uint32 is exact (check_bounds() evaluates this for the schedule and refuses one that does not fit).
//   Take a level whose cell pools f x f finest pixels; the coarsest level has the largest f (12 at N = 120).
//   Unaries: count <= f^2 observed pixels, sum <= 31 count, LU = 1 + 21333 count, EU = 248 + 21333 * 16 * sum.
//   Messages: LM' = floor(A CL / (A + CL)) < A <= 256, so LM <= 255; MM' = floor((2 CE + CL) / (2 CL)) <= 511 (below),
//   off the grid 511; the warm start copies a coarse LM and a coarse MU, both within the same bounds.
//   Beliefs: LB = LU + sum of 4 LM <= 1 + 21333 f^2 + 4 * 255,  EB = EU + sum of 4 LM * MM <= 248 + 341328 * 31 f^2 +
//   4 * 255 * 511. Every quotient is <= 511: EU <= 511 LU (248 <= 511, and 10,581,168 <= 10,901,163 per observed
//   pixel) and LM MM <= 511 LM, so EB <= 511 LB and MU = EB / LB <= 511; the cavity CL = LB_j - LM, CE = EB_j - LM MM
//   keeps CE <= 511 CL, so MM' <= floor(511.5).
//   The divisions, as dividend + divisor (the reciprocal division forms q y <= x + y, so it needs the sum < 2^32):
//     LM' = A CL / (A + CL):        <= 256 LB + 256 + LB
//     MM' = (2 CE + CL) / (2 CL):    <= 2 EB + LB + 2 LB          (the largest)
//     MU  = EB / LB:                 <= EB + LB
//   At f = 12: LB <= 3,072,973, EB <= 1,524,209,660, 2 EB + 3 LB = 3,057,638,239 = 0.71 * 2^32. The largest pooling
//   that fits is f = 14 (2 EB + 3 LB = 4,161,407,659).
//
// The padded grid. Each level is an (n + 2) x (n + 2) array of cells whose outer ring is zero and is never written
// (start, warm and iterate write interior cells only). A neighbour in the ring has LB = EB = LM = 0, so CL = CE = 0,
// LM' = floor(0 / A) = 0, and the flag z = (CL == 0) sets MM' = 511: exactly gbp_cpu.cpp's border branch
// (`if (j < 0) { nl = 0; nm = 511; }`). An interior neighbour always has CL >= LU >= 1, so z marks the ring and
// nothing else. The inner loop therefore has no bounds checks and no data-dependent branch.
//
// Data layout and loop structure.
// - One cell per pixel (LU, EU, LB, EB, MU, 4 messages LM | MM << 16: 36 bytes), so a pixel-iteration reads its
//   cell and three words of each neighbour from four pointers (no register spills on AArch64), and writes one cell.
//   One pass per iteration: the four messages and the new belief (LB, EB, MU) of a pixel in the same loop, Jacobi
//   with two buffers. The Huber weight A = 256 >> #{t in 16..256 : |MU - MJ| > t} comes from a 258-entry table.
// - One OpenMP parallel region per depth map; rows split statically, a barrier per iteration (65 + 10).
// - Focus: row by row over the 32 slices, the modified Laplacian and first argmax 8 pixels per vector (the
//   left/right responses that gbp_cpu.cpp computes but never uses are not computed). The top-quarter threshold
//   is the same order statistic, from a 1024-bin histogram instead of nth_element.
// - Unary terms of every level directly from the finest observations; no belief pass that warm() recomputes.
//
// Division: 9 per pixel-iteration, three exact variants; the first two measured on the KV260 (4 threads, ACTIVE, PL
// empty, research/paper/cereals_v1_2026_10/results/final_board_20261025/):
//   Div::Udiv   the 32-bit hardware divide. gbp-dff-opt, THE BASELINE: 5.941 ms per depth map on nyu0195.
//   Div::Recip  q = trunc(float(x) * r), r a reciprocal estimate of float(y) refined by one Newton step (FRECPE +
//               FRECPS: relative error < 2^-14; SSE: RCPSS + Newton, < 2^-20), then one exact integer correction each
//               way (q y > x: q - 1; x - q y >= y: q + 1). With every quotient <= 511 the estimate is within 0.04 of
//               x / y, so the corrected q is floor(x / y), using q y <= x + y < 2^32 (above). gbp-dff-opt-recip:
//               12.225 ms, 2.06x SLOWER than Udiv (two conversions, the estimate, a Newton step, a conversion back,
//               a multiply and the correction cost more than the A53's 32-bit UDIV). Kept, measured, as the
//               documented alternative; not the comparison.
//   Div::Neon   iterate4(): the eight message divisions of a pixel as two 4-lane v4::div, MU by UDIV.
//               gbp-dff-opt-neon. NOT YET TIMED ON THE BOARD. Estimate (llvm-mca 21 on the GCC 13.4 loops, cycles
//               per pixel-iteration, Udiv / Recip / Neon): Cortex-A55 model 134 / 300 / 74, Cortex-A53 model
//               99 / 376 / 80. The board's 5.941 / 12.225 ms are 145 / 299 cycles per pixel-iteration with all
//               other work included (218,000 per depth map, 4 cores at 1.333 GHz); the A55 model fits both with one
//               scale and offset (0.93 x model + 21) and so predicts ~90 cycles, ~3.7 ms, ~1.6x for Neon. The A53
//               model (UDIV at 4 cycles, NEON at 6) fits neither measured variant.

//
// Why v4::div is exact. Lanes of floor(x / y) with 1 <= y < 2^31, x < 2^32 and x / y <= 511.5 (iterate4's operands
// meet these: LM' x <= 256 LB, x / y < 256; MM' x / y <= 511.5; see iterate4). In IEEE single precision, round to
// nearest, u = 2^-24:
//   xf = x (1 + d1), yf = y (1 + d2)                     UCVTF
//   r = (1 + e) / yf                                     FRECPE: |e| <= E = 0.00285 (2^-8.45), the maximum over
//                                                        every float in [1, 2) (check_neon_division() recomputes it
//                                                        at run time; FRECPE scales exactly with the exponent)
//   s = (1 - e) (1 + d3)                                 FRECPS: 2 - yf r, fused, one rounding
//   qf = xf r (1 + d4) s (1 + d5)                        two FMUL
// so qf = (x / y) (1 - e^2) (1 + d1)(1 + d3)(1 + d4)(1 + d5) / (1 + d2), |qf / (x / y) - 1| <= E^2 + 6u, and
// |qf - x / y| <= 511.5 (E^2 + 6u) = 0.0043 < 1/2 (the run-time check allows E^2 + 8u, which also covers x86's
// unfused Newton step: RCPPS, documented |e| <= 1.5 * 2^-12). With k = floor(x / y), qf lies in (k - 1/2, k + 3/2),
// so q0 = FCVTNU(qf) (round to nearest) is k or k + 1. Then t = x - q0 y, computed mod 2^32, has its true value in
// [-y, y) (t = x - k y in [0, y) or that minus y), inside the int32 range because y < 2^31: so t < 0 as int32 exactly
// when q0 = k + 1, and q = q0 + (t >> 31, arithmetic) = k (MLS, SSRA). 10 NEON operations per 4 divisions.
//   A 4-lane NEON division had been dropped earlier on x86 timing alone ("A53's 64-bit NEON datapath gives four
//   lanes no throughput advantage"). That was not A53 evidence: the A53 issues one 128-bit NEON operation per cycle
//   (two 64-bit halves in parallel; GCC's and LLVM's Cortex-A53 models), while its integer divider is iterative and
//   not pipelined.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace gbp_dff_opt {

enum class Div { Udiv, Recip, Neon };

struct HwDiv { static uint32_t div(uint32_t x, uint32_t y) { return x / y; } };

// Four lanes of floor(x / y) for 1 <= y < 2^31, x < 2^32, x / y <= 511.5 (Div::Neon; the proof is in the header).
// AArch64: NEON. Elsewhere the same lanes with GCC vector types (x86: RCPPS + a Newton step), so `make check` on the
// workstation runs the same algorithm; only the reciprocal estimate differs, and the result is exact either way.
namespace v4 {
#if defined(__aarch64__)
typedef uint32x4_t u32;
typedef float32x4_t f32;
inline u32 dup(uint32_t v) { return vdupq_n_u32(v); }
inline u32 load_dup(const uint32_t* p) {   // LD1R. In asm because GCC otherwise pairs neighbouring scalar loads into
    u32 v;                                 // an LDP and adds a DUP per vector on the NEON pipe
    asm("ld1r {%0.4s}, [%1]" : "=w"(v) : "r"(p), "m"(*p));
    return v;
}
inline u32 gather(const uint32_t* a, const uint32_t* b, const uint32_t* c, const uint32_t* d) {   // LD1R + 3 LD1 lane
    u32 v = load_dup(a);
    v = vld1q_lane_u32(b, v, 1); v = vld1q_lane_u32(c, v, 2); return vld1q_lane_u32(d, v, 3);
}
typedef uint32x2_t u32x2;
// Fields 0..2 of four 16-byte records (lane i from record i): four LDR Q and a 4 x 4 transpose (four TRN, three ZIP).
inline void gather3(const uint32_t* a, const uint32_t* b, const uint32_t* c, const uint32_t* d, u32& f0, u32& f1, u32& f2) {
    const u32 ra = vld1q_u32(a), rb = vld1q_u32(b), rc = vld1q_u32(c), rd = vld1q_u32(d);
    const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(ra, rb)), t1 = vreinterpretq_u64_u32(vtrn2q_u32(ra, rb));
    const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(rc, rd)), t3 = vreinterpretq_u64_u32(vtrn2q_u32(rc, rd));
    f0 = vreinterpretq_u32_u64(vzip1q_u64(t0, t2)); f1 = vreinterpretq_u32_u64(vzip1q_u64(t1, t3));
    f2 = vreinterpretq_u32_u64(vzip2q_u64(t0, t2));
}
template<int k> inline u32 add_shr(u32 a, u32 b) { return vsraq_n_u32(a, b, k); }   // a + (b >> k), USRA
// add[0..1] + (sum of a, sum of b): two ADDP and one 64-bit add.
inline u32x2 sums(u32 a, u32 b, const uint32_t* add) {
    const u32 s = vpaddq_u32(a, b);
    return vadd_u32(vget_low_u32(vpaddq_u32(s, s)), vld1_u32(add));
}
inline void store2(uint32_t* p, u32x2 v) { vst1_u32(p, v); }
inline uint64_t bits(u32x2 v) {   // lane 0 | lane 1 << 32 in one general register (one FMOV)
    uint64_t r = vget_lane_u64(vreinterpret_u64_u32(v), 0);
    asm("" : "+r"(r));
    return r;
}
inline u32 absdiff(u32 a, u32 b) { return vabdq_u32(a, b); }
// log2 of the Huber weight in the low byte of each lane (USHL reads only that byte): CLZ over bytes of
// w = (d -sat 1) >> 4 <= 31, so the low byte is clz8(w); the upper bytes are zero, so they read 8 and are ignored.
inline u32 huber_log2(u32 d) {
    const u32 w = vshrq_n_u32(vqsubq_u32(d, vdupq_n_u32(1)), 4);
    return vreinterpretq_u32_u8(vclzq_u8(vreinterpretq_u8_u32(w)));
}
inline u32 shl(u32 a, u32 e) { return vshlq_u32(a, vreinterpretq_s32_u32(e)); }   // e in [0, 31]
inline u32 eqz(u32 a) { return vceqzq_u32(a); }             // all ones where a == 0
inline u32 pack(u32 lo, u32 hi) { return vsliq_n_u32(lo, hi, 16); }   // lo | hi << 16 (lo < 2^16)
inline void store(uint32_t* p, u32 v) { vst1q_u32(p, v); }
inline f32 to_f32(u32 a) { return vcvtq_f32_u32(a); }       // UCVTF, round to nearest
inline f32 recip_estimate(f32 y) { return vrecpeq_f32(y); }   // FRECPE
inline f32 recip_step(f32 y, f32 r) { return vrecpsq_f32(y, r); }   // FRECPS: 2 - y r, fused (one rounding)
inline f32 mul(f32 a, f32 b) { return vmulq_f32(a, b); }
inline u32 to_u32_nearest(f32 a) { return vcvtnq_u32_f32(a); }   // FCVTNU, ties to even
// q + (x - q y < 0 ? -1 : 0) with x - q y taken as int32: MLS, SSRA.
inline u32 correct(u32 q, u32 x, u32 y) {
    return vreinterpretq_u32_s32(vsraq_n_s32(vreinterpretq_s32_u32(q), vreinterpretq_s32_u32(vmlsq_u32(x, q, y)), 31));
}
#else
typedef uint32_t u32 __attribute__((vector_size(16)));
typedef int32_t i32 __attribute__((vector_size(16)));
typedef float f32 __attribute__((vector_size(16)));
inline u32 dup(uint32_t v) { return u32{} + v; }
inline u32 load_dup(const uint32_t* p) { return u32{} + *p; }
inline u32 gather(const uint32_t* a, const uint32_t* b, const uint32_t* c, const uint32_t* d) { return u32{*a, *b, *c, *d}; }
typedef uint32_t u32x2 __attribute__((vector_size(8)));
inline void gather3(const uint32_t* a, const uint32_t* b, const uint32_t* c, const uint32_t* d, u32& f0, u32& f1, u32& f2) {
    f0 = u32{a[0], b[0], c[0], d[0]}; f1 = u32{a[1], b[1], c[1], d[1]}; f2 = u32{a[2], b[2], c[2], d[2]};
}
template<int k> inline u32 add_shr(u32 a, u32 b) { return a + (b >> k); }
inline u32x2 sums(u32 a, u32 b, const uint32_t* add) {
    return u32x2{add[0] + a[0] + a[1] + a[2] + a[3], add[1] + b[0] + b[1] + b[2] + b[3]};
}
inline void store2(uint32_t* p, u32x2 v) { std::memcpy(p, &v, 8); }
inline uint64_t bits(u32x2 v) { return v[0] | uint64_t(v[1]) << 32; }
inline u32 absdiff(u32 a, u32 b) { return a > b ? a - b : b - a; }
inline u32 huber_log2(u32 d) {
    u32 r;
    for (int i = 0; i < 4; ++i) { const uint32_t w = (d[i] ? d[i] - 1 : 0) >> 4; r[i] = w ? uint32_t(__builtin_clz(w)) - 24 : 8; }
    return r;
}
inline u32 shl(u32 a, u32 e) { return a << e; }
inline u32 eqz(u32 a) { return (u32)(a == 0); }
inline u32 pack(u32 lo, u32 hi) { return lo | hi << 16; }
inline void store(uint32_t* p, u32 v) { std::memcpy(p, &v, 16); }
inline f32 to_f32(u32 a) { return __builtin_convertvector(a, f32); }
#if defined(__SSE2__)
inline f32 recip_estimate(f32 y) { return (f32)_mm_rcp_ps((__m128)y); }   // RCPPS, |r y - 1| <= 1.5 * 2^-12
inline f32 recip_step(f32 y, f32 r) { return 2.0f - y * r; }        // not fused: two roundings
inline u32 to_u32_nearest(f32 a) { return (u32)_mm_cvtps_epi32((__m128)a); }   // CVTPS2DQ (a < 2^31), nearest
#else
inline f32 recip_estimate(f32 y) { return 1.0f / y; }
inline f32 recip_step(f32, f32) { return f32{} + 1.0f; }
inline u32 to_u32_nearest(f32 a) { return __builtin_convertvector(a + 0.5f, u32); }
#endif
inline f32 mul(f32 a, f32 b) { return a * b; }
inline u32 correct(u32 q, u32 x, u32 y) {
    return q + (u32)((i32)(x - q * y) >> 31);
}
#endif

// floor(x / y), lane by lane: the estimate q0 = round(x * r0 * (2 - y r0)) is floor(x / y) or one more; one exact
// integer correction (q0 y > x: q0 - 1) makes it floor(x / y).
inline u32 div(u32 x, u32 y) {
    const f32 yf = to_f32(y), r = recip_estimate(yf);
    const f32 q = mul(mul(to_f32(x), r), recip_step(yf, r));
    const u32 q0 = to_u32_nearest(q);
    return correct(q0, x, y);
}

// max |r0 y - 1| of the reciprocal estimate over every float y in [1, 2). FRECPE depends on y only through its
// significand and scales exactly with its exponent (Arm ARM RecipEstimate), so on AArch64 this is the bound for every
// y in [1, 2^32]. r0 y is exact in double (24 x 24 bits).
inline double recip_estimate_error() {
    double worst = 0;
    for (uint32_t m = 0; m < (1u << 23); m += 4) {
        const uint32_t bits[4] = {0x3F800000u | m, 0x3F800000u | (m + 1), 0x3F800000u | (m + 2), 0x3F800000u | (m + 3)};
        f32 y; std::memcpy(&y, bits, 16);
        const f32 r = recip_estimate(y);
        float rs[4], ys[4]; std::memcpy(rs, &r, 16); std::memcpy(ys, &y, 16);
        for (int i = 0; i < 4; ++i) worst = std::max(worst, std::abs(double(rs[i]) * double(ys[i]) - 1.0));
    }
    return worst;
}
// The run-time check of the header's bound: with e0 = recip_estimate_error(), the estimate of x / y <= 511.5 is
// within 511.5 (e0^2 + 8 u) of it (u = 2^-24), which must stay below 1/2. Once per process, before any timing.
inline double check_neon_division() {
#if defined(__aarch64__) || !defined(__SSE2__)
    static const double e0 = recip_estimate_error();
#else
    static const double e0 = std::max(recip_estimate_error(), 1.5 / 4096);   // RCPPS: the documented bound
#endif
    const double slack = 511.5 * (e0 * e0 + 8.0 / (1 << 24));
    if (!(slack < 0.5)) throw std::runtime_error("gbp_dff_opt: reciprocal estimate too coarse for the exact division");
    return e0;
}
}  // namespace v4
struct RecipDiv {   // floor(x / y) for y >= 1, x / y < 512, x + y < 2^32
    static float recip(float y) {
#if defined(__aarch64__)
        const float r = vrecpes_f32(y);
        return r * vrecpss_f32(y, r);
#elif defined(__SSE2__)
        const float r = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(y)));
        return r * (2.0f - y * r);
#else
        return 1.0f / y;
#endif
    }
    static uint32_t div(uint32_t x, uint32_t y) {
        const uint32_t q = uint32_t(float(x) * recip(float(y)));
        const uint32_t p = q * y, over = p > x, under = (x - p >= y) & (over ^ 1);   // branch-free
        return q - over + under;
    }
};

struct Cell { uint32_t lu, eu, lb, eb, mu, m[4]; };   // m[d]: the message from neighbour d, LM | MM << 16
// The cell as nine words (iterate4 loads LU, EU and LB, EB, MU, m[0] as runs).
inline const uint32_t* words(const Cell* c) { return reinterpret_cast<const uint32_t*>(c); }
inline uint32_t* words(Cell* c) { return reinterpret_cast<uint32_t*>(c); }
static_assert(sizeof(Cell) == 36 && offsetof(Cell, eu) == 4 && offsetof(Cell, lb) == 8 && offsetof(Cell, mu) == 16 &&
              offsetof(Cell, m) == 20, "iterate4 relies on the word layout of Cell");

struct Level {
    int n = 0, pitch = 0;
    std::array<std::vector<Cell>, 2> buf;              // LU, EU in both; the rest alternates (Jacobi)
    explicit Level(int side): n(side), pitch(side + 2) {
        for (auto& b: buf) b.assign(size_t(pitch) * (side + 2), Cell{});   // the padding stays zero
    }
};

class Pipeline {
 public:
    Pipeline(int n, std::vector<int> sides, std::vector<int> iters, int threads, Div div = Div::Udiv)
        : n_(n), threads_(threads), div_(div), sides_(sides), iters_(iters) {
        if (n < 12 || n > 512 || sides.empty() || sides.size() != iters.size() || sides.back() != n)
            throw std::invalid_argument("gbp_dff_opt: bad schedule");
        for (size_t k = 0; k < sides.size(); ++k)
            if (sides[k] < 1 || n % sides[k] || iters[k] < 0 || (k && (sides[k] <= sides[k - 1] || sides[k] % sides[k - 1])))
                throw std::invalid_argument("gbp_dff_opt: levels must increase by integer ratios");
        check_bounds();
        if (div == Div::Neon) v4::check_neon_division();
        for (int side: sides) levels_.emplace_back(side);
        const size_t nn = size_t(n) * n;
        peak_.assign(nn, 0); label_.assign(nn, 0); obs_.assign(nn, 0);
        hist_.assign(size_t(threads) * HBINS, 0);
    }
    // The Cereals / Table V schedule: N/12, N/2, N at 20 / 40 / 5.
    Pipeline(int n, int threads, Div div = Div::Udiv): Pipeline(n, {n / 12, n / 2, n}, {20, 40, 5}, threads, div) {
        if (n % 12) throw std::invalid_argument("gbp_dff_opt: N must be a multiple of 12");
    }

    // One depth map: 32 x N x N stack (slice-major) -> out[i] = (MU >> 1) & 255.
    void run(const uint8_t* stack, uint8_t* out) {
        if (div_ == Div::Udiv) run_t<HwDiv>(stack, out);
        else if (div_ == Div::Recip) run_t<RecipDiv>(stack, out);
        else run_t<HwDiv, true>(stack, out);   // iterate4; start / warm (0.5 % of the divisions) keep UDIV
    }
    // The finest level's MU (Q4 labels), unpadded (for checking; not part of the timed unit).
    void mean(uint16_t* dst) const {
        const Level& g = levels_.back();
        const Cell* c = g.buf[iters_.back() & 1].data();
        for (int y = 0; y < n_; ++y) for (int x = 0; x < n_; ++x) dst[y * n_ + x] = uint16_t(c[(y + 1) * g.pitch + x + 1].mu);
    }
    int n() const { return n_; }

 private:
    static constexpr int HBINS = 1024;   // focus responses are <= 2 * 510 = 1020

    // The uint32 bound of the header for this schedule: the coarsest level pools f x f pixels; `worst` is the largest
    // dividend + divisor of the three divisions (MM': 2 EB + 3 LB; LM': 257 LB + 256).
    void check_bounds() const {
        const uint64_t f = uint64_t(n_ / sides_[0]), c = f * f;
        const uint64_t lb = 1 + 21333 * c + 4 * 255, eb = 248 + 21333ull * 16 * 31 * c + 4 * 255 * 511;
        const uint64_t worst = std::max(2 * eb + lb + 2 * lb, 256 * lb + 256 + lb);   // dividend + divisor
        if (worst >= (uint64_t(1) << 32))
            throw std::invalid_argument("gbp_dff_opt: the coarsest level overflows uint32 (" + std::to_string(worst) + ")");
    }

    template<class D, bool V4 = false> void run_t(const uint8_t* stack, uint8_t* out) {
        #pragma omp parallel num_threads(threads_) if(threads_ > 1)
        {
            focus(stack);                  // every omp for below ends with its barrier
            #pragma omp single
            threshold();
            unary();
            for (size_t k = 0; k < levels_.size(); ++k) {
                if (k == 0) start<D>(levels_[0]); else warm<D>(levels_[k], levels_[k - 1], iters_[k - 1] & 1);
                for (int it = 0; it < iters_[k]; ++it) {   // level k ends in buffer iters & 1
                    if constexpr (V4) iterate4(levels_[k], it & 1); else iterate<D>(levels_[k], it & 1);
                }
            }
            const Level& g = levels_.back();
            const Cell* c = g.buf[iters_.back() & 1].data();
            #pragma omp for schedule(static)
            for (int y = 0; y < n_; ++y)
                for (int x = 0; x < n_; ++x) out[y * n_ + x] = uint8_t((c[(y + 1) * g.pitch + x + 1].mu >> 1) & 255);
        }
    }

    // Modified Laplacian (exact, 10-bit, zero padding) of every slice; first argmax over the slices; per-thread
    // histogram of the peaks.
    typedef int16_t i16x8 __attribute__((vector_size(16)));
    typedef uint8_t u8x8 __attribute__((vector_size(8)));
    static i16x8 ld8(const uint8_t* p) {   // 8 bytes, zero-extended
#if defined(__aarch64__)
        const int16x8_t w = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)));   // GCC 13 lane-inserts a convertvector
        i16x8 v; std::memcpy(&v, &w, 16); return v;
#else
        u8x8 v; std::memcpy(&v, p, 8); return __builtin_convertvector(v, i16x8);
#endif
    }
    void focus(const uint8_t* stack) {
        const int n = n_; const size_t nn = size_t(n) * n;
        uint32_t* hist = &hist_[size_t(omp_get_thread_num()) * HBINS];
        std::fill_n(hist, HBINS, 0);
        static const uint8_t zero[512] = {};
        #pragma omp for schedule(static)
        for (int y = 0; y < n; ++y) {
            uint16_t* peak = &peak_[size_t(y) * n];
            uint8_t* label = &label_[size_t(y) * n];
            std::fill_n(peak, n, 0); std::fill_n(label, n, 0);
            const uint8_t* row = stack + size_t(y) * n;
            for (int k = 0; k < 32; ++k) {   // the two edge columns
                const uint8_t* c = row + k * nn;
                const uint8_t* u = y > 0 ? c - n : zero;
                const uint8_t* d = y + 1 < n ? c + n : zero;
                for (int x: {0, n - 1}) {
                    const int cc = 2 * c[x], l = x > 0 ? c[x - 1] : 0, r = x + 1 < n ? c[x + 1] : 0;
                    const int fm = std::abs(cc - u[x] - d[x]) + std::abs(cc - l - r);
                    if (fm > peak[x]) { peak[x] = uint16_t(fm); label[x] = uint8_t(k); }
                }
            }
            // Interior, 8 pixels per vector, the 32 slices with the running maximum in registers; the last vector
            // overlaps (it recomputes the same values).
            for (int x0 = 1; x0 < n - 1; x0 += 8) {
                const int x = std::min(x0, n - 9);
                i16x8 pk{}, lb{};
                for (int k = 0; k < 32; ++k) {
                    const uint8_t* c = row + k * nn + x;
                    const uint8_t* u = y > 0 ? c - n : zero;
                    const uint8_t* d = y + 1 < n ? c + n : zero;
                    const i16x8 cc = 2 * ld8(c);
                    const i16x8 v = cc - ld8(u) - ld8(d), h = cc - ld8(c - 1) - ld8(c + 1);
                    const i16x8 fm = (v < 0 ? -v : v) + (h < 0 ? -h : h);
                    const i16x8 better = fm > pk;
                    pk = better ? fm : pk; lb = better ? i16x8{} + int16_t(k) : lb;
                }
                std::memcpy(peak + x, &pk, 16);
                const u8x8 l8 = __builtin_convertvector(lb, u8x8); std::memcpy(label + x, &l8, 8);
            }
            for (int x = 0; x < n; ++x) ++hist[peak[x]];
        }
    }
    // gbp_cpu.cpp: threshold = the ((N^2 + 3) / 4)-th largest peak (ties retained); observed = peak > 0 && >= it.
    void threshold() {
        const size_t nn = size_t(n_) * n_, target = (nn + 3) / 4 - 1;
        const int nt = omp_get_num_threads();
        size_t seen = 0; int t = HBINS - 1;
        for (; t > 0; --t) {
            for (int i = 0; i < nt; ++i) seen += hist_[size_t(i) * HBINS + t];
            if (seen > target) break;
        }
        threshold_ = uint16_t(t);
    }
    // Observations, then LU = 1 + 21333 count, EU = 248 + 21333 * 16 * (sum of labels) per cell of every level.
    void unary() {
        const int n = n_;
        const uint16_t th = threshold_;
        #pragma omp for schedule(static)
        for (int i = 0; i < n * n; ++i) obs_[i] = peak_[i] > 0 && peak_[i] >= th;
        for (auto& g: levels_) {
            const int f = n / g.n;
            #pragma omp for schedule(static)
            for (int y = 0; y < g.n; ++y)
                for (int x = 0; x < g.n; ++x) {
                    uint32_t count = 0, sum = 0;
                    for (int yy = y * f; yy < (y + 1) * f; ++yy)
                        for (int xx = x * f; xx < (x + 1) * f; ++xx) {
                            const int j = yy * n + xx;
                            count += obs_[j]; sum += obs_[j] ? label_[j] : 0;
                        }
                    const int i = (y + 1) * g.pitch + x + 1;
                    for (auto& b: g.buf) { b[i].lu = 1 + 21333 * count; b[i].eu = 248 + 21333 * 16 * sum; }
                }
        }
    }
    // Coarsest level: zero messages (a fresh grid), belief. Buffer 0.
    template<class D> void start(Level& g) {
        Cell* b = g.buf[0].data();
        #pragma omp for schedule(static)
        for (int y = 1; y <= g.n; ++y)
            for (int x = 1; x <= g.n; ++x) {
                Cell& c = b[y * g.pitch + x];
                for (int d = 0; d < 4; ++d) c.m[d] = 0;
                c.lb = c.lu; c.eb = c.eu; c.mu = D::div(c.eu, c.lu);
            }
    }
    // gbp_cpu.cpp's warm(): LM from the coarse cell, MM = the coarse mean of the neighbour's cell (0 off the grid);
    // then the belief, in the same loop. Writes buffer 0 of the fine level.
    template<class D> void warm(Level& fine, const Level& coarse, int cb) {
        const int f = fine.n / coarse.n;
        static const int dy[4] = {-1, 1, 0, 0}, dx[4] = {0, 0, -1, 1};
        const Cell* cc = coarse.buf[cb].data();
        Cell* fb = fine.buf[0].data();
        #pragma omp for schedule(static)
        for (int y = 0; y < fine.n; ++y)
            for (int x = 0; x < fine.n; ++x) {
                Cell& c = fb[(y + 1) * fine.pitch + x + 1];
                const Cell& parent = cc[(y / f + 1) * coarse.pitch + x / f + 1];
                uint32_t l = c.lu, e = c.eu;
                for (int d = 0; d < 4; ++d) {
                    const int yy = y + dy[d], xx = x + dx[d];
                    const bool in = yy >= 0 && xx >= 0 && yy < fine.n && xx < fine.n;
                    const uint32_t mean = in ? cc[(yy / f + 1) * coarse.pitch + xx / f + 1].mu : 0;
                    const uint32_t lm = parent.m[d] & 0xFFFF;
                    c.m[d] = lm | mean << 16;
                    l += lm; e += lm * mean;
                }
                c.lb = l; c.eb = e; c.mu = D::div(e, l);
            }
    }
    // One synchronous iteration, buffer b -> b ^ 1: the four messages into each pixel, then its belief.
    template<class D> void iterate(Level& g, int b) {
        static const struct Huber {     // A = 256 >> #{t in 16, 32, 64, 128, 256 : diff > t}, diff clamped to 257
            uint32_t a[258];
            Huber() { for (int d = 0; d < 258; ++d) { int v = 256; for (int t: {16, 32, 64, 128, 256}) if (d > t) v >>= 1; a[d] = uint32_t(v); } }
        } huber;
        const int P = g.pitch, n = g.n;
        const Cell* src = g.buf[b].data();
        Cell* dst = g.buf[b ^ 1].data();
        #pragma omp for schedule(static)
        for (int y = 1; y <= n; ++y) {
            const Cell* c = src + y * P + 1;
            Cell* o = dst + y * P + 1;
            for (int x = 0; x < n; ++x, ++c, ++o) {
                // Straight-line (no branch): the operands of all four directions, then the eight divisions, so an
                // in-order core can overlap them.
                const Cell* nb[4] = {c - P, c + P, c - 1, c + 1};   // neighbour d sends m[d]; it holds ours in m[d ^ 1]
                const uint32_t mui = c->mu;
                uint32_t cl[4], ce[4], a[4], nl[4], nm[4];
                for (int d = 0; d < 4; ++d) {
                    const Cell* j = nb[d];
                    const uint32_t m = j->m[d ^ 1], lmb = m & 0xFFFF;
                    cl[d] = j->lb - lmb; ce[d] = j->eb - lmb * (m >> 16);
                    const uint32_t muj = j->mu, diff = mui > muj ? mui - muj : muj - mui;
                    a[d] = huber.a[std::min(diff, 257u)];
                }
                for (int d = 0; d < 4; ++d) {
                    const uint32_t z = cl[d] == 0;                       // off the grid: MM = 511
                    nl[d] = D::div(a[d] * cl[d], a[d] + cl[d]);
                    nm[d] = D::div(2 * ce[d] + cl[d], 2 * cl[d] + z) | ((0u - z) & 511);
                }
                uint32_t ls = c->lu, es = c->eu;
                for (int d = 0; d < 4; ++d) { o->m[d] = nl[d] | nm[d] << 16; ls += nl[d]; es += nl[d] * nm[d]; }
                o->lb = ls; o->eb = es; o->mu = D::div(es, ls);
            }
        }
    }

    // iterate() with the eight message divisions of a pixel in two 4-lane exact divisions (v4::div; lane d =
    // direction d): LM' of the four directions in one vector, MM' in the other. MU = EB / LB stays one 32-bit UDIV.
    // Same cells, same arithmetic, bit-identical results to iterate<HwDiv>; only these rewrites differ:
    //   Gathers. LB, EB, MU of the four neighbours: one 16-byte load from each neighbour's LB (LB, EB, MU, m[0] are
    //   consecutive) and a 4 x 4 transpose; m[d ^ 1] of neighbour d: one LD1R and three LD1 lane loads.
    //   Huber weight. A = 256 >> #{k in 4..8 : diff > 2^k}. diff > 2^k <=> w = (diff -sat 1) >> 4 >= 2^(k - 4), so
    //   the count is bitlen(w) (w <= 31, since every MU <= 511, header) and A = 2^(8 - bitlen(w)) = 2^clz8(w),
    //   i.e. A = 2^e with e = clz8(w) in [3, 8] (diff = 0 too: w = 0, e = 8). LM' = floor((CL << e) / ((1 << e) +
    //   CL)), dividend <= 256 LB < 2^32.
    //   MM'. floor((2 CE + CL) / (2 CL)) = floor((CE + floor(CL / 2)) / CL) (k CL <= CE + CL / 2 <=> k CL <= CE +
    //   floor(CL / 2) for integer k CL), so one USRA forms the dividend and CL is the divisor. A ring neighbour
    //   (CL = CE = 0, z = all ones) gets dividend + (z >> 23) = 511 and divisor CL - z = 1, i.e. MM' = 511, as
    //   iterate()'s q | (z & 511); interior neighbours have CL >= 1 and z = 0.
    //   Belief. LB, EB = (LU, EU) + the lane sums of LM' and LM' MM' (two ADDP and a 64-bit add), mod 2^32 as before.
    //   Schedule. U4 pixels per step, all their loads before any store (the in-order A53 then interleaves U4
    //   independent ~25-deep chains), and each step's MU divisions issued during the next step.
    static constexpr int U4 = 3;   // llvm-mca cycles per pixel (A55 / A53 model): U4 = 1: 100 / 144, 2: 81 / 95,
                                   // 3: 74 / 80, 4: 73 / 75 with spills (build/gbp_neon_div/model/sweep/)
    struct Consts4 { v4::u32 one, low; };
    struct Pixel4 { v4::u32 m; v4::u32x2 lse; };   // the four messages (LM | MM << 16) and (LB, EB) of one pixel
    __attribute__((always_inline)) static Pixel4 pixel4(const Cell* c, int P, const Consts4& k) {
        using namespace v4;
        const Cell *up = c - P, *dn = c + P, *lt = c - 1, *rt = c + 1;   // neighbour d holds ours in m[d ^ 1]
        const u32 m = gather(&up->m[1], &dn->m[0], &lt->m[3], &rt->m[2]);
        u32 lb, eb, muj;
        gather3(words(up) + 2, words(dn) + 2, words(lt) + 2, words(rt) + 2, lb, eb, muj);   // LB, EB, MU (m[0] unused)
        const u32 lmb = m & k.low, cl = lb - lmb, ce = eb - lmb * (m >> 16);
        const u32 e = huber_log2(absdiff(load_dup(&c->mu), muj));                            // A = 2^e
        const u32 z = eqz(cl);                                                               // off the grid
        const u32 nl = v4::div(shl(cl, e), shl(k.one, e) + cl);
        const u32 nm = v4::div(add_shr<23>(add_shr<1>(ce, cl), z), cl - z);   // z lanes: 511 / 1
        return {pack(nl, nm), sums(nl, nl * nm, words(c))};   // LU, EU: words 0, 1
    }
    void iterate4(Level& g, int b) {
        const int P = g.pitch, n = g.n;
        const Cell* src = g.buf[b].data();
        Cell* dst = g.buf[b ^ 1].data();
        const Consts4 k{v4::dup(1), v4::dup(0xFFFF)};
        #pragma omp for schedule(static)
        for (int y = 1; y <= n; ++y) {
            const Cell* c = src + y * P + 1;
            Cell* o = dst + y * P + 1;
            int x = 0;
            // U4 pixels per step, every load before every store, so the in-order A53 can interleave independent
            // chains (one pixel is a ~25-deep dependent chain of 3-4 cycle operations). The MU divisions of a step
            // are issued in the next one (`last`), so the non-pipelined divider runs beside its NEON work.
            uint64_t last[U4] = {};
            Cell* lo = nullptr;
            for (; x + U4 <= n; x += U4, c += U4, o += U4) {
                uint32_t mu[U4];
                #pragma GCC unroll 8
                for (int u = 0; u < U4; ++u) mu[u] = uint32_t(last[u] >> 32) / (uint32_t(last[u]) | !lo);
                Pixel4 r[U4];
                #pragma GCC unroll 8
                for (int u = 0; u < U4; ++u) r[u] = pixel4(c + u, P, k);
                #pragma GCC unroll 8
                for (int u = 0; u < U4; ++u) {
                    v4::store(o[u].m, r[u].m); v4::store2(words(o + u) + 2, r[u].lse); last[u] = v4::bits(r[u].lse);
                    if (lo) lo[u].mu = mu[u];
                }
                lo = o;
            }
            if (lo) for (int u = 0; u < U4; ++u) lo[u].mu = uint32_t(last[u] >> 32) / uint32_t(last[u]);
            for (; x < n; ++x, ++c, ++o) {
                const Pixel4 a = pixel4(c, P, k);
                const uint64_t l = v4::bits(a.lse);
                v4::store(o->m, a.m); v4::store2(words(o) + 2, a.lse); o->mu = uint32_t(l >> 32) / uint32_t(l);
            }
        }
    }

    int n_, threads_;
    Div div_;
    std::vector<int> sides_, iters_;
    std::vector<Level> levels_;
    std::vector<uint16_t> peak_;
    std::vector<uint8_t> label_, obs_;
    std::vector<uint32_t> hist_;
    uint16_t threshold_ = 0;
};

}  // namespace gbp_dff_opt
