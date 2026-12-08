// pyrlk.hpp — the Arm Cortex-A53 baseline of lkpyr (pyramidal Lucas-Kanade optical flow): one NC x NC flow field
// (one vector per 3 x 3-pixel block) from two 3 NC x 3 NC grey frames, OpenMP over the PE rows.  This is the
// algorithm; app.cpp is the harness app that loads the bundle, checks every field and times it.  Read
// ../reference/reference.py's docstring (the algorithm in prose) or ../reference/lkpyr_reference.hpp (the same in
// plain loops) first, then LkpyrT::field below, which lists the stages in order.
//
// Origin: a size-generic copy of the main repository's examples/optical_flow/cpu_lkpyr.hpp (the Table V baseline at
// 144 x 144).  The class is a template on NC, the PEs per side (N = 3 NC pixels): LkpyrT<48> is that baseline
// unchanged, LkpyrT<60> the 180 x 180 -> 60 x 60 Cereals v1 size.  Only the plane sizes follow NC; every constant
// of the algorithm (gather ranges, schedules, margins) is the same at both sizes, as in the references.
//
// It computes exactly the integer algorithm of the C++ reference (lkpyr_ref::reference_lkpyr) and returns the same
// field (out[2p] = Fu, out[2p + 1] = Fv, 12-bit Q.7, bias 2048 = 16 px).  It is an independent, optimised
// implementation, not a port: no ISA, driver or simulator dependencies; app.cpp compares every field with the NumPy
// expectation (reference.py stream) value for value before timing.
//
// The stages of one field (LkpyrT::field; one OpenMP barrier after each `omp for`):
//   images        A1, B1 = (3 x 3 block sum) >> 3; the earlier frame's fine gradients (zero on the outer 1-px ring)
//                 and their per-block products Sxx, Syy, Sxy (stage_images); level-2 images (3 x 3 PE box + 4) >> 3
//                 and the level-1 gradients over +-1 PE (stage_box); one binomial round of the level-2 images, taps
//                 3 PEs apart (stage_pre).
//   level 2       gradients over +-3 PEs, it = 2 B2 - 2 A2, a 5 x 5 window of taps 3 apart, the solve; F2 - BIASF = q,
//                 a separable median of 3, binomial rounds SCHED2; then F1 = BIAS1 + 3 (F2 - BIASF) and the first
//                 level-1 shift (level1_prep).
//   level 1 (x2)  B1 shifted per PE by K1 (two-stage gather), the quarter-unit bilinear warp (2 x value), it = bw2 -
//                 2 A1, a 5 x 5 window, the solve; F1 = 128 K1 + (the quarter-rounded residual) + q; a median of 3,
//                 binomial rounds SCHED1; then either the next level-1 shift or the fine field and the block shift
//                 of B (fine_prep).
//   fine (x2)     binomial rounds SCHED0 (second iteration only); the per-region upsample of F, the residual codes,
//                 the quarter-pixel warp of the block-shifted B (4 x grey), it = (bw4 - 4 A) >> 1, products summed per
//                 block and over a 3 x 3 PE window, the solve; F = C + (the quarter-rounded residual) + q, clipped
//                 to 12 bits (stage_fine_products, stage_fine_solve).
//   output        binomial rounds SCHED0, the last one writing the uint16 pairs.
// The solve: block floating point to WS = 12 bits, det = sxx syy - sxy^2, gate det > sxx + syy, q = clip(sign(num)
// (|num| << 7) / det, +-128) for num = sxy syt - syy sxt and sxy sxt - sxx syt.
//
// How it differs from the reference (each change is exact):
//  * int32 instead of int64 everywhere. Bounds: windowed LK sums < 2^24 (fine: |ix it| <= 255 * 510, 81 px;
//    level 2: 322 * 644 x 25 taps; level 1: 286 * 572 x 25 taps). After block floating point every sum lies
//    in [-2048, 2047], so det and the numerators are < 2^23 in magnitude and |num| << 7 < 2^30.
//  * Separable windows (5 taps along x, then along y) instead of brute-force 2-D windows; zero-filled margins
//    give the reference's "zero outside the array" without bounds checks. Integer addition is associative.
//  * Loop-invariant hoisting: the gradient products Sxx, Syy, Sxy depend only on the earlier frame, so they are
//    computed once for both level-1 solves and once for both fine iterations; only Sxt, Syt are recomputed.
//  * Fused, row-local stages: every stencil pass along y is followed in the same loop by the passes along x, so
//    one OpenMP barrier separates stages that need other rows (36 barriers per field in total).
//  * Padded planes (zero margins that are never written) and interior/border splits instead of per-element
//    bounds checks, so the inner loops auto-vectorise (NEON on the A53). No intrinsics, no fast-math.
// The two-stage gathers (rows by the destination's own shift, then columns of the row-gathered neighbours), the
// separable median (zero outside), the binomial rounds (an outside neighbour is the centre), the per-region
// upsample (replicate), the block floating point and the gate det > trace follow the reference rule for rule.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>
#include <omp.h>

namespace lkpyr_cpu {

constexpr int R = 3;                                       // pixels per PE per side (N = 3 NC pixels, NC PEs per side)
constexpr int QF = 7, WS = 12, QCLIP = 1 << QF;            // Q.7 quotients, 12-bit normalised sums, |q| <= 128
constexpr int BIASF = 4 << QF, BIAS1 = 16 << QF, BIASP = 16 << QF;
constexpr int FMIN = 2 << QF, FMAX = 6 << QF;              // fine residual clamp (bias 4 px, +-2 px)
constexpr int KMAX1 = 2, K1MAX = 6, KMAXB = 4;
constexpr int SCHED0[] = {1, 2, 3, 0}, SCHED1[] = {1, 2, 3, 4, 6, 0}, SCHED2[] = {3, 6, 9, 12, 0};
static_assert((-3 >> 1) == -2 && (-1 >> 5) == -1, "right shifts of negative values must floor, as in the reference");

// Coarse NC x NC planes: row stride NC + 16 with an 8-element zero margin on every side. Margins are never written, so
// any read up to 8 PEs outside the array returns the reference's zero fill.
constexpr int CM = 8;
// Fine B shifted per block: stride 160, 8-pixel zero margin (the quarter-pixel warp reads up to 3 px outside).
constexpr int BM = 8;
// Thread-local rows: 16-element zero margin on both sides (the per-block shift reads up to 12 px outside).
constexpr int PM = 16;

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
inline int med3(int lo, int c, int hi) { return std::max(std::min(lo, c), std::min(std::max(lo, c), hi)); }

// |num| << QF / det clipped to one unit. |num| < 2^23 (see above), so the dividend fits int32.
inline int32_t quot(int32_t num, int32_t det) {
  const int32_t a = num < 0 ? -num : num;
  const int32_t q = a >= det ? QCLIP : (a << QF) / det;   // a >= det <=> (a << 7) / det >= 128: the clip, no divide
  return num < 0 ? -q : q;
}
// Block floating point to WS bits, Cramer's rule, gate det > trace.
inline void solve(int32_t sxx, int32_t syy, int32_t sxy, int32_t sxt, int32_t syt, int32_t &qu, int32_t &qv) {
  const uint32_t mx = uint32_t(std::abs(sxx)) | uint32_t(std::abs(syy)) | uint32_t(std::abs(sxy)) |
                      uint32_t(std::abs(sxt)) | uint32_t(std::abs(syt));
  const int bl = mx ? 32 - __builtin_clz(mx) : 0;
  const int sh = bl > WS - 1 ? bl - (WS - 1) : 0;
  sxx >>= sh; syy >>= sh; sxy >>= sh; sxt >>= sh; syt >>= sh;   // floor shift, also for negative sums
  const int32_t det = sxx * syy - sxy * sxy;
  if (!(det > sxx + syy)) { qu = qv = 0; return; }
  qu = quot(sxy * syt - syy * sxt, det);
  qv = quot(sxy * sxt - sxx * syt, det);
}

template <int NC_>
class LkpyrT {
 public:
  // NC PEs per side, N = 3 NC pixels. Padded coarse plane stride CS; fine B shifted per block: stride BSS;
  // thread-local rows CW (coarse) and FW (fine). The margins (CM, BM, PM) do not depend on the size: the gather
  // ranges in PEs and blocks are the same at every size (../cereals/README.md, "What it computes").
  static constexpr int NC = NC_, N = R * NC, CS = NC + 2 * CM, CSIZE = CS * CS, BSS = N + 2 * BM;
  static constexpr int CW = NC + 2 * PM, FW = N + 2 * PM;
  static_assert(NC > 2 * 12 + 2, "binomial taps up to 12 PEs apart must stay inside the array");
  explicit LkpyrT(int threads) : threads_(threads) {
    if (threads < 1) throw std::invalid_argument("Lkpyr: threads must be >= 1");
    pool_.assign(size_t(NPLANES) * CSIZE, 0);
    ix_.assign(N * N, 0); iy_.assign(N * N, 0);
    bs_.assign(size_t(BSS) * BSS, 0);
    scratch_.resize(threads);
    for (auto &s : scratch_) { s.c.assign(NCROW * CW, 0); s.f.assign(NFROW * FW, 0); s.acc.assign(NACC * N, 0); }
  }

  void field(const uint8_t *f1, const uint8_t *f2, uint16_t *out) {
    #pragma omp parallel num_threads(threads_)
    {
      Scratch &s = scratch_[omp_get_thread_num()];
      // Ping-pong planes of the two field components (every thread keeps identical private copies).
      int32_t *fu = P(FU0), *fv = P(FV0), *gu = P(FU1), *gv = P(FV1);
      // Images and the earlier frame's fine gradients and their block sums.
      #pragma omp for schedule(static)
      for (int Y = 0; Y < NC; ++Y) stage_images(Y, s, f1, f2);
      #pragma omp for schedule(static)
      for (int Y = 0; Y < NC; ++Y) stage_box(Y, s);
      #pragma omp for schedule(static)
      for (int Y = 0; Y < NC; ++Y) stage_pre(Y, s);
      // ---- level 2: one solve from B2 unwarped, median, SCHED2 ----
      #pragma omp for schedule(static)
      for (int Y = 0; Y < NC; ++Y) stage_l2_products(Y, s);
      #pragma omp for schedule(static)
      for (int Y = 0; Y < NC; ++Y) stage_l2_solve(Y, s);
      #pragma omp for schedule(static)
      for (int Y = 0; Y < NC; ++Y) { median_y(P(MTU), fu, Y, 3, BIASF); median_y(P(MTV), fv, Y, 3, BIASF); }
      for (int i = 0; SCHED2[i]; ++i) {
        const bool last = !SCHED2[i + 1];
        #pragma omp for schedule(static)
        for (int Y = 0; Y < NC; ++Y) {
          binom_row(fu, gu, Y, SCHED2[i], s.crow(0)); binom_row(fv, gv, Y, SCHED2[i], s.crow(0));
          if (last) {   // F1 = BIAS1 + 3 (F2 - BIASF), then the first level-1 shift and warp codes
            int32_t *u = s.crow(1), *v = s.crow(2);
            for (int x = 0; x < NC; ++x) { u[x] = BIAS1 + 3 * (gu[Y * CS + x] - BIASF); v[x] = BIAS1 + 3 * (gv[Y * CS + x] - BIASF); }
            level1_prep(Y, s, u, v);
          }
        }
        std::swap(fu, gu); std::swap(fv, gv);
      }
      // ---- level 1: two solves, each after the per-PE shift K1 and the quarter-unit warp ----
      for (int it = 0; it < 2; ++it) {
        #pragma omp for schedule(static)
        for (int Y = 0; Y < NC; ++Y) stage_l1_warp(Y, s);
        #pragma omp for schedule(static)
        for (int Y = 0; Y < NC; ++Y) stage_l1_solve(Y, s);
        #pragma omp for schedule(static)
        for (int Y = 0; Y < NC; ++Y) { median_y(P(MTU), fu, Y, 1, BIAS1); median_y(P(MTV), fv, Y, 1, BIAS1); }
        for (int i = 0; SCHED1[i]; ++i) {
          const bool last = !SCHED1[i + 1];
          #pragma omp for schedule(static)
          for (int Y = 0; Y < NC; ++Y) {
            binom_row(fu, gu, Y, SCHED1[i], s.crow(0)); binom_row(fv, gv, Y, SCHED1[i], s.crow(0));
            if (last && it == 0) level1_prep(Y, s, gu + Y * CS, gv + Y * CS);
            else if (last) fine_prep(Y, s, f2, gu + Y * CS, gv + Y * CS);
          }
          std::swap(fu, gu); std::swap(fv, gv);
        }
      }
      // ---- fine level: two block-LK iterations; the field lives in FU / FV (written by fine_prep) ----
      fu = P(FU); fv = P(FV); gu = P(FU1); gv = P(FV1);
      for (int it = 0; it < 2; ++it) {
        if (it > 0)
          for (int i = 0; SCHED0[i]; ++i) {
            #pragma omp for schedule(static)
            for (int Y = 0; Y < NC; ++Y) { binom_row(fu, gu, Y, SCHED0[i], s.crow(0)); binom_row(fv, gv, Y, SCHED0[i], s.crow(0)); }
            std::swap(fu, gu); std::swap(fv, gv);
          }
        #pragma omp for schedule(static)
        for (int Y = 0; Y < NC; ++Y) stage_fine_products(Y, s, f1, fu, fv);
        #pragma omp for schedule(static)
        for (int Y = 0; Y < NC; ++Y) stage_fine_solve(Y, fu, fv);   // in place: reads only its own row
      }
      for (int i = 0; SCHED0[i]; ++i) {
        const bool last = !SCHED0[i + 1];
        #pragma omp for schedule(static)
        for (int Y = 0; Y < NC; ++Y) {
          binom_row(fu, gu, Y, SCHED0[i], s.crow(0)); binom_row(fv, gv, Y, SCHED0[i], s.crow(0));
          if (last) {
            const int32_t *u = gu + Y * CS, *v = gv + Y * CS;
            uint16_t *o = out + 2 * Y * NC;
            for (int x = 0; x < NC; ++x) { o[2 * x] = uint16_t(u[x]); o[2 * x + 1] = uint16_t(v[x]); }
          }
        }
        std::swap(fu, gu); std::swap(fv, gv);
      }
    }
  }

  int threads() const { return threads_; }

 private:
  // Coarse planes (each CSIZE int32, origin at (CM, CM)). Aliases share storage between stages that never
  // overlap: the level-2 window rows reuse the level-1 invariant rows (dead after stage_pre) and the Hxt/Hyt rows.
  enum Plane {
    A1, B1, TA, TB, A2, B2, GX1, GY1, H1XX, H1YY, H1XY, S1XX, S1YY, S1XY, HFXX, HFYY, HFXY, SFXX, SFYY, SFXY,
    HXT, HYT, MTU, MTV, FU0, FV0, FU1, FV1, BS1, BASEU, BASEV, KU1, KV1, WU1, WV1, KUB, KVB, CUB, CVB, FU, FV, NPLANES
  };
  static constexpr int H2[5] = {H1XX, H1YY, H1XY, HXT, HYT};
  static constexpr int NCROW = 12, NFROW = 16, NACC = 6;
  struct Scratch {
    std::vector<int32_t> c, acc;   // coarse rows (CW each, zero margins), fine int32 accumulators (N each)
    std::vector<int16_t> f;        // fine rows (FW each, zero margins)
    int32_t *crow(int i) { return c.data() + i * CW + PM; }
    int16_t *frow(int i) { return f.data() + i * FW + PM; }
    int32_t *accum(int i) { return acc.data() + i * N; }
  };

  int threads_;
  std::vector<int32_t> pool_;
  std::vector<int16_t> ix_, iy_, bs_;
  std::vector<Scratch> scratch_;

  int32_t *P(int id) { return pool_.data() + size_t(id) * CSIZE + CM * CS + CM; }
  int16_t *BS() { return bs_.data() + BM * BSS + BM; }

  // ---- row kernels ----
  // One binomial round, rows of `in` -> row Y of `out`: [1 2 1]/4 along y then x, taps s apart, an outside
  // neighbour is the centre. t: a thread-local row.
  static void binom_row(const int32_t *in, int32_t *out, int Y, int s, int32_t *t) {
    const int32_t *c = in + Y * CS, *lo = Y - s >= 0 ? c - s * CS : c, *hi = Y + s < NC ? c + s * CS : c;
    #pragma omp simd
    for (int x = 0; x < NC; ++x) t[x] = (lo[x] + 2 * c[x] + hi[x] + 2) >> 2;
    int32_t *o = out + Y * CS;
    for (int x = 0; x < s; ++x) o[x] = (3 * t[x] + t[x + s] + 2) >> 2;   // s <= 12, so x + s < NC
    #pragma omp simd
    for (int x = s; x < NC - s; ++x) o[x] = (t[x - s] + 2 * t[x] + t[x + s] + 2) >> 2;
    for (int x = NC - s; x < NC; ++x) o[x] = (t[x - s] + 3 * t[x] + 2) >> 2;
  }
  // Median of 3 along y (taps s apart, zero outside: the margins of mt) + bias -> row Y of F.
  static void median_y(const int32_t *mt, int32_t *F, int Y, int s, int bias) {
    const int32_t *c = mt + Y * CS, *lo = c - s * CS, *hi = c + s * CS;
    int32_t *o = F + Y * CS;
    #pragma omp simd
    for (int x = 0; x < NC; ++x) o[x] = med3(lo[x], c[x], hi[x]) + bias;
  }
  // Median of 3 along x of g (a padded thread row: zero outside), taps s apart -> row Y of mt.
  static void median_x(const int32_t *g, int32_t *mt, int Y, int s) {
    int32_t *o = mt + Y * CS;
    #pragma omp simd
    for (int x = 0; x < NC; ++x) o[x] = med3(g[x - s], g[x], g[x + s]);
  }
  // 5-tap window along x (taps s apart) of a padded row p (zero margins) -> row Y of h.
  static void xwin5(const int32_t *p, int32_t *h, int Y, int s) {
    int32_t *o = h + Y * CS;
    #pragma omp simd
    for (int x = 0; x < NC; ++x) o[x] = p[x - 2 * s] + p[x - s] + p[x] + p[x + s] + p[x + 2 * s];
  }
  // 5-tap window along y (taps s apart) of plane h (zero margins), row Y -> o.
  static void ywin5(const int32_t *h, int32_t *o, int Y, int s) {
    const int32_t *c = h + Y * CS;
    #pragma omp simd
    for (int x = 0; x < NC; ++x) o[x] = c[x - 2 * s * CS] + c[x - s * CS] + c[x] + c[x + s * CS] + c[x + 2 * s * CS];
  }

  // ---- stages (each loops over the NC PE rows) ----
  // A1, B1 = (3x3 block sum) >> 3; fine gradients of A (zero on the outer 1-px ring) and their block sums,
  // 3-tap window along x.
  void stage_images(int Y, Scratch &s, const uint8_t *f1, const uint8_t *f2) {
    int32_t *ca = s.accum(0), *cb = s.accum(1), *cxx = s.accum(2), *cyy = s.accum(3), *cxy = s.accum(4);
    const uint8_t *a0 = f1 + 3 * Y * N, *b0 = f2 + 3 * Y * N;
    #pragma omp simd
    for (int x = 0; x < N; ++x) {
      ca[x] = a0[x] + a0[x + N] + a0[x + 2 * N]; cb[x] = b0[x] + b0[x + N] + b0[x + 2 * N];
      cxx[x] = 0; cyy[x] = 0; cxy[x] = 0;
    }
    int32_t *a1 = P(A1) + Y * CS, *b1 = P(B1) + Y * CS;
    for (int X = 0; X < NC; ++X) {
      a1[X] = (ca[3 * X] + ca[3 * X + 1] + ca[3 * X + 2]) >> 3;
      b1[X] = (cb[3 * X] + cb[3 * X + 1] + cb[3 * X + 2]) >> 3;
    }
    for (int r = 0; r < R; ++r) {
      const int y = 3 * Y + r;
      int16_t *gx = ix_.data() + y * N, *gy = iy_.data() + y * N;
      if (y == 0 || y == N - 1) { std::fill_n(gx, N, int16_t(0)); std::fill_n(gy, N, int16_t(0)); continue; }
      const uint8_t *row = f1 + y * N;
      gx[0] = gy[0] = gx[N - 1] = gy[N - 1] = 0;
      #pragma omp simd
      for (int x = 1; x < N - 1; ++x) { gx[x] = int16_t(row[x + 1] - row[x - 1]); gy[x] = int16_t(row[x + N] - row[x - N]); }
      #pragma omp simd
      for (int x = 0; x < N; ++x) { cxx[x] += gx[x] * gx[x]; cyy[x] += gy[x] * gy[x]; cxy[x] += gx[x] * gy[x]; }
    }
    int32_t *pxx = s.crow(0), *pyy = s.crow(1), *pxy = s.crow(2);
    for (int X = 0; X < NC; ++X) {
      pxx[X] = cxx[3 * X] + cxx[3 * X + 1] + cxx[3 * X + 2];
      pyy[X] = cyy[3 * X] + cyy[3 * X + 1] + cyy[3 * X + 2];
      pxy[X] = cxy[3 * X] + cxy[3 * X + 1] + cxy[3 * X + 2];
    }
    int32_t *hxx = P(HFXX) + Y * CS, *hyy = P(HFYY) + Y * CS, *hxy = P(HFXY) + Y * CS;
    #pragma omp simd
    for (int X = 0; X < NC; ++X) {
      hxx[X] = pxx[X - 1] + pxx[X] + pxx[X + 1]; hyy[X] = pyy[X - 1] + pyy[X] + pyy[X + 1]; hxy[X] = pxy[X - 1] + pxy[X] + pxy[X + 1];
    }
  }
  // Level-2 images before smoothing: (3x3 PE box of A1, B1, zero outside, + 4) >> 3. Level-1 gradients over +-1 PE
  // (zero on the outer PE ring) and their products, 5-tap window along x. Fine 3x3 PE window along y.
  void stage_box(int Y, Scratch &s) {
    for (int k = 0; k < 2; ++k) {
      const int32_t *c = P(k ? B1 : A1) + Y * CS, *u = c - CS, *d = c + CS;
      int32_t *o = P(k ? TB : TA) + Y * CS;
      #pragma omp simd
      for (int x = 0; x < NC; ++x)
        o[x] = (u[x - 1] + u[x] + u[x + 1] + c[x - 1] + c[x] + c[x + 1] + d[x - 1] + d[x] + d[x + 1] + 4) >> 3;
    }
    const int32_t *a = P(A1) + Y * CS;
    int32_t *gx = P(GX1) + Y * CS, *gy = P(GY1) + Y * CS;
    int32_t *pxx = s.crow(0), *pyy = s.crow(1), *pxy = s.crow(2);
    gx[0] = gy[0] = gx[NC - 1] = gy[NC - 1] = 0;
    if (Y >= 1 && Y < NC - 1) {
      #pragma omp simd
      for (int x = 1; x < NC - 1; ++x) { gx[x] = a[x + 1] - a[x - 1]; gy[x] = a[x + CS] - a[x - CS]; }
    } else {
      for (int x = 1; x < NC - 1; ++x) gx[x] = gy[x] = 0;
    }
    #pragma omp simd
    for (int x = 0; x < NC; ++x) { pxx[x] = gx[x] * gx[x]; pyy[x] = gy[x] * gy[x]; pxy[x] = gx[x] * gy[x]; }
    xwin5(pxx, P(H1XX), Y, 1); xwin5(pyy, P(H1YY), Y, 1); xwin5(pxy, P(H1XY), Y, 1);
    for (int k = 0; k < 3; ++k) {
      const int32_t *c = P(HFXX + k) + Y * CS;
      int32_t *o = P(SFXX + k) + Y * CS;
      #pragma omp simd
      for (int x = 0; x < NC; ++x) o[x] = c[x - CS] + c[x] + c[x + CS];
    }
  }
  // Level-2 binomial round (taps 3 apart) -> A2, B2; level-1 invariant sums Sxx, Syy, Sxy (5 taps along y).
  void stage_pre(int Y, Scratch &s) {
    binom_row(P(TA), P(A2), Y, 3, s.crow(0));
    binom_row(P(TB), P(B2), Y, 3, s.crow(0));
    for (int k = 0; k < 3; ++k) ywin5(P(H1XX + k), P(S1XX + k) + Y * CS, Y, 1);
  }
  // Level-2 gradients over +-3 PEs (zero where a +-3 neighbour is outside), it = 2 B2 - 2 A2, five products,
  // 5-tap window along x with taps 3 apart.
  void stage_l2_products(int Y, Scratch &s) {
    int32_t *p[5];
    for (int k = 0; k < 5; ++k) { p[k] = s.crow(k); std::fill_n(p[k], NC, 0); }
    if (Y >= 3 && Y < NC - 3) {
      const int32_t *a = P(A2) + Y * CS, *b = P(B2) + Y * CS;
      #pragma omp simd
      for (int x = 3; x < NC - 3; ++x) {
        const int32_t gx = a[x + 3] - a[x - 3], gy = a[x + 3 * CS] - a[x - 3 * CS], gt = 2 * b[x] - 2 * a[x];
        p[0][x] = gx * gx; p[1][x] = gy * gy; p[2][x] = gx * gy; p[3][x] = gx * gt; p[4][x] = gy * gt;
      }
    }
    for (int k = 0; k < 5; ++k) xwin5(p[k], P(H2[k]), Y, 3);
  }
  // Level-2 5-tap window along y, solve, F2 - BIASF = q, median along x.
  void stage_l2_solve(int Y, Scratch &s) {
    int32_t *S[5];
    for (int k = 0; k < 5; ++k) { S[k] = s.crow(k); ywin5(P(H2[k]), S[k], Y, 3); }
    int32_t *gu = s.crow(5), *gv = s.crow(6);
    for (int x = 0; x < NC; ++x) solve(S[0][x], S[1][x], S[2][x], S[3][x], S[4][x], gu[x], gv[x]);
    median_x(gu, P(MTU), Y, 3); median_x(gv, P(MTV), Y, 3);
  }
  // Level-1 per-PE shift K1 and warp codes from the field row (u, v); B1 shifted by K1 in two stages: rows by
  // the PE's own K1v, then the columns of the row-gathered neighbours by K1u.
  void level1_prep(int Y, Scratch &s, const int32_t *u, const int32_t *v) {
    constexpr int lo = BIAS1 - (KMAX1 << QF), hi = BIAS1 + (KMAX1 << QF);
    int32_t *k1u = s.crow(3), *xr = s.crow(4);
    int32_t *base_u = P(BASEU) + Y * CS, *base_v = P(BASEV) + Y * CS;
    int32_t *ku = P(KU1) + Y * CS, *kv = P(KV1) + Y * CS, *wu = P(WU1) + Y * CS, *wv = P(WV1) + Y * CS;
    const int32_t *b1 = P(B1);
    for (int x = 0; x < NC; ++x) {
      const int cu = clampi((u[x] - BIAS1 + 64) >> 7, -K1MAX, K1MAX), cv = clampi((v[x] - BIAS1 + 64) >> 7, -K1MAX, K1MAX);
      const int fqu = (clampi(u[x] - cu * 128, lo, hi) + 16) >> 5, fqv = (clampi(v[x] - cv * 128, lo, hi) + 16) >> 5;
      base_u[x] = cu * 128 + (fqu << 5); base_v[x] = cv * 128 + (fqv << 5);   // 128 K1 + the quarter-rounded residual
      ku[x] = (fqu >> 2) - (BIAS1 >> QF); wu[x] = fqu & 3;
      kv[x] = (fqv >> 2) - (BIAS1 >> QF); wv[x] = fqv & 3;
      k1u[x] = cu;
      xr[x] = b1[(Y + cv) * CS + x];                                           // |K1| <= 6 < CM: zero outside
    }
    int32_t *bs1 = P(BS1) + Y * CS;
    for (int x = 0; x < NC; ++x) bs1[x] = xr[x + k1u[x]];                     // xr: zero margins
  }
  // Level-1 warp: 2 x bilinear(BS1) at the quarter-unit residual (two-stage gather), it = bw2 - 2 A1, products
  // with the fixed level-1 gradients, 5-tap window along x.
  void stage_l1_warp(int Y, Scratch &s) {
    int32_t *x0 = s.crow(0), *x1 = s.crow(1), *pxt = s.crow(2), *pyt = s.crow(3);
    const int32_t *bs1 = P(BS1) + Y * CS, *ku = P(KU1) + Y * CS, *kv = P(KV1) + Y * CS;
    const int32_t *wu = P(WU1) + Y * CS, *wv = P(WV1) + Y * CS, *a = P(A1) + Y * CS;
    const int32_t *gx = P(GX1) + Y * CS, *gy = P(GY1) + Y * CS;
    for (int x = 0; x < NC; ++x) { x0[x] = bs1[kv[x] * CS + x]; x1[x] = bs1[(kv[x] + 1) * CS + x]; }
    for (int x = 0; x < NC; ++x) {
      const int k = ku[x];
      const int ya = x0[x + k], yb = x0[x + k + 1], yc = x1[x + k], yd = x1[x + k + 1];
      const int r0 = 4 * ya + wu[x] * (yb - ya), r1 = 4 * yc + wu[x] * (yd - yc);
      const int gt = ((4 * r0 + wv[x] * (r1 - r0)) >> 3) - 2 * a[x];
      pxt[x] = gx[x] * gt; pyt[x] = gy[x] * gt;
    }
    xwin5(pxt, P(HXT), Y, 1); xwin5(pyt, P(HYT), Y, 1);
  }
  // Level-1 5-tap window along y, solve with the hoisted Sxx, Syy, Sxy; F1 = 128 K1 + base + q; median along x.
  void stage_l1_solve(int Y, Scratch &s) {
    int32_t *sxt = s.crow(0), *syt = s.crow(1), *gu = s.crow(5), *gv = s.crow(6);
    ywin5(P(HXT), sxt, Y, 1); ywin5(P(HYT), syt, Y, 1);
    const int32_t *sxx = P(S1XX) + Y * CS, *syy = P(S1YY) + Y * CS, *sxy = P(S1XY) + Y * CS;
    const int32_t *bu = P(BASEU) + Y * CS, *bv = P(BASEV) + Y * CS;
    for (int x = 0; x < NC; ++x) {
      int32_t qu, qv;
      solve(sxx[x], syy[x], sxy[x], sxt[x], syt[x], qu, qv);
      gu[x] = bu[x] + qu - BIAS1; gv[x] = bv[x] + qv - BIAS1;
    }
    median_x(gu, P(MTU), Y, 1); median_x(gv, P(MTV), Y, 1);
  }
  // Fine field F = clip(BIASP + 3 (F1 - BIAS1)) and the block shift K; B shifted per block by (3 Kv, 3 Ku) px in
  // two stages (rows by the block's own Kv, then the columns of the row-shifted neighbours by Ku).
  void fine_prep(int Y, Scratch &s, const uint8_t *f2, const int32_t *u, const int32_t *v) {
    int32_t *Fu = P(FU) + Y * CS, *Fv = P(FV) + Y * CS, *Ku = P(KUB) + Y * CS, *Kv = P(KVB) + Y * CS;
    int32_t *cu = P(CUB) + Y * CS, *cv = P(CVB) + Y * CS;
    auto kblock = [](int F) { int k = F - BIASP + 192; k = k >= 0 ? k / 384 : -((-k + 383) / 384); return clampi(k, -KMAXB, KMAXB); };
    for (int x = 0; x < NC; ++x) {
      Fu[x] = clampi(BIASP + 3 * (u[x] - BIAS1), 0, 4095); Fv[x] = clampi(BIASP + 3 * (v[x] - BIAS1), 0, 4095);
      Ku[x] = kblock(Fu[x]); Kv[x] = kblock(Fv[x]);
      cu[x] = BIASP + 384 * Ku[x]; cv[x] = BIASP + 384 * Kv[x];
    }
    int16_t *xr = s.frow(0);
    for (int r = 0; r < R; ++r) {
      const int y = 3 * Y + r;
      for (int X = 0; X < NC; ++X) {
        const int yy = y + 3 * Kv[X];
        if (yy < 0 || yy >= N) { xr[3 * X] = xr[3 * X + 1] = xr[3 * X + 2] = 0; continue; }
        const uint8_t *src = f2 + yy * N + 3 * X;
        xr[3 * X] = src[0]; xr[3 * X + 1] = src[1]; xr[3 * X + 2] = src[2];
      }
      int16_t *bs = BS() + y * BSS;
      for (int X = 0; X < NC; ++X) {
        const int16_t *src = xr + 3 * X + 3 * Ku[X];                          // |3 K| <= 12 < PM: zero outside
        bs[3 * X] = src[0]; bs[3 * X + 1] = src[1]; bs[3 * X + 2] = src[2];
      }
    }
  }
  // One fine iteration, products half: upsample the field to the PE's 3x3 pixels, residual codes, quarter-pixel
  // warp of BS (two-stage gather, 4 x grey), it = (bw4 - 4 A) >> 1, products with the fixed gradients summed per
  // block, 3-tap window along x.
  void stage_fine_products(int Y, Scratch &s, const uint8_t *f1, const int32_t *fu, const int32_t *fv) {
    int16_t *rvu = s.frow(0), *rvv = s.frow(1), *tu = s.frow(2), *tv = s.frow(3), *cpu = s.frow(4), *cpv = s.frow(5);
    int16_t *kx = s.frow(6), *wx = s.frow(7), *ky = s.frow(8), *wy = s.frow(9), *X0 = s.frow(10), *X1 = s.frow(11);
    int32_t *cxt = s.accum(0), *cyt = s.accum(1);
    const int32_t *cu = P(CUB) + Y * CS, *cv = P(CVB) + Y * CS;
    for (int X = 0; X < NC; ++X) {
      cpu[3 * X] = cpu[3 * X + 1] = cpu[3 * X + 2] = int16_t(cu[X]);
      cpv[3 * X] = cpv[3 * X + 1] = cpv[3 * X + 2] = int16_t(cv[X]);
    }
    #pragma omp simd
    for (int x = 0; x < N; ++x) { cxt[x] = 0; cyt[x] = 0; }
    const int16_t *bs0 = BS();
    for (int r = 0; r < R; ++r) {
      const int y = 3 * Y + r;
      // the region's row value: (3 P + P(row r - 1) + 2) >> 2 off-centre, replicate at the array edge
      for (int k = 0; k < 2; ++k) {
        const int32_t *c = (k ? fv : fu) + Y * CS, *nb = (k ? fv : fu) + clampi(Y + r - 1, 0, NC - 1) * CS;
        int16_t *rv = k ? rvv : rvu, *t = k ? tv : tu;
        if (r == 1) { for (int X = 0; X < NC; ++X) rv[X] = int16_t(c[X]); }
        else {
          #pragma omp simd
          for (int X = 0; X < NC; ++X) rv[X] = int16_t((3 * c[X] + nb[X] + 2) >> 2);
        }
        rv[-1] = rv[0]; rv[NC] = rv[NC - 1];
        for (int X = 0; X < NC; ++X) {
          t[3 * X] = int16_t((3 * rv[X] + rv[X - 1] + 2) >> 2); t[3 * X + 1] = rv[X]; t[3 * X + 2] = int16_t((3 * rv[X] + rv[X + 1] + 2) >> 2);
        }
      }
      rvu[-1] = rvu[NC] = rvv[-1] = rvv[NC] = 0;   // keep the margins of the shared scratch rows zero
      // Quarter-pixel codes of the residual 512 + clip(T - BIASP - 384 K, +-256) (already inside [FMIN, FMAX])
      #pragma omp simd
      for (int x = 0; x < N; ++x) {
        const int fqu = (clampi(tu[x] - cpu[x], -FMIN, FMIN) + BIASF + 16) >> 5, fqv = (clampi(tv[x] - cpv[x], -FMIN, FMIN) + BIASF + 16) >> 5;
        kx[x] = int16_t((fqu >> 2) - 4); wx[x] = int16_t(fqu & 3); ky[x] = int16_t((fqv >> 2) - 4); wy[x] = int16_t(fqv & 3);
      }
      // rows by the pixel's own ky (BS: zero margins). ky lies in [-2, 2]: a branch-free select among the six
      // candidate rows vectorises (an indexed load per pixel would not; the A53 has no gather instruction) ...
      const int16_t *bs = bs0 + y * BSS;
      const int16_t *rm2 = bs - 2 * BSS, *rm1 = bs - BSS, *r0p = bs, *rp1 = bs + BSS, *rp2 = bs + 2 * BSS, *rp3 = bs + 3 * BSS;
      #pragma omp simd
      for (int x = 0; x < N; ++x) {
        const int k = ky[x];
        const int16_t c0 = rm2[x], c1 = rm1[x], c2 = r0p[x], c3 = rp1[x], c4 = rp2[x], c5 = rp3[x];   // unconditional loads
        X0[x] = k == -2 ? c0 : k == -1 ? c1 : k == 0 ? c2 : k == 1 ? c3 : c4;
        X1[x] = k == -2 ? c1 : k == -1 ? c2 : k == 0 ? c3 : k == 1 ? c4 : c5;
      }
      // ... then columns of the row-gathered neighbours by kx (X0, X1: zero margins). Here plain indexed loads
      // into four rows, then a vectorised blend / it / products loop, measured faster than a 6-way select.
      const uint8_t *a = f1 + y * N;
      const int16_t *gx = ix_.data() + y * N, *gy = iy_.data() + y * N;
      int16_t *YA = s.frow(12), *YB = s.frow(13), *YC = s.frow(14), *YD = s.frow(15);
      for (int x = 0; x < N; ++x) { const int16_t *p0 = X0 + x + kx[x], *p1 = X1 + x + kx[x]; YA[x] = p0[0]; YB[x] = p0[1]; YC[x] = p1[0]; YD[x] = p1[1]; }
      #pragma omp simd
      for (int x = 0; x < N; ++x) {
        const int ya = YA[x], yb = YB[x], yc = YC[x], yd = YD[x];
        const int r0 = 4 * ya + wx[x] * (yb - ya), r1 = 4 * yc + wx[x] * (yd - yc);
        const int it = (((4 * r0 + wy[x] * (r1 - r0)) >> 2) - 4 * a[x]) >> 1;
        cxt[x] += gx[x] * it; cyt[x] += gy[x] * it;
      }
    }
    int32_t *pxt = s.crow(0), *pyt = s.crow(1);
    for (int X = 0; X < NC; ++X) { pxt[X] = cxt[3 * X] + cxt[3 * X + 1] + cxt[3 * X + 2]; pyt[X] = cyt[3 * X] + cyt[3 * X + 1] + cyt[3 * X + 2]; }
    int32_t *hxt = P(HXT) + Y * CS, *hyt = P(HYT) + Y * CS;
    #pragma omp simd
    for (int X = 0; X < NC; ++X) { hxt[X] = pxt[X - 1] + pxt[X] + pxt[X + 1]; hyt[X] = pyt[X - 1] + pyt[X] + pyt[X + 1]; }
  }
  // One fine iteration, solve half: 3-tap window along y, solve with the hoisted Sxx, Syy, Sxy,
  // F = clip(C + (the quarter-rounded residual at the PE's centre) + q, 0, 4095), C = BIASP + 384 K - BIASF.
  void stage_fine_solve(int Y, int32_t *fu, int32_t *fv) {
    const int32_t *hxt = P(HXT) + Y * CS, *hyt = P(HYT) + Y * CS;
    const int32_t *sxx = P(SFXX) + Y * CS, *syy = P(SFYY) + Y * CS, *sxy = P(SFXY) + Y * CS;
    const int32_t *cu = P(CUB) + Y * CS, *cv = P(CVB) + Y * CS;
    int32_t *Fu = fu + Y * CS, *Fv = fv + Y * CS;
    for (int x = 0; x < NC; ++x) {
      int32_t qu, qv;
      solve(sxx[x], syy[x], sxy[x], hxt[x - CS] + hxt[x] + hxt[x + CS], hyt[x - CS] + hyt[x] + hyt[x + CS], qu, qv);
      const int Cu = cu[x] - BIASF, Cv = cv[x] - BIASF;
      const int fqu = (clampi(Fu[x] - Cu, FMIN, FMAX) + 16) >> 5, fqv = (clampi(Fv[x] - Cv, FMIN, FMAX) + 16) >> 5;
      Fu[x] = clampi(Cu + (fqu << 5) + qu, 0, 4095); Fv[x] = clampi(Cv + (fqv << 5) + qv, 0, 4095);
    }
  }
};

using Lkpyr48 = LkpyrT<48>;   // 144 x 144 in, 48 x 48 field (the paper's Table V size)
using Lkpyr60 = LkpyrT<60>;   // 180 x 180 in, 60 x 60 field (Cereals v1)

}  // namespace lkpyr_cpu
