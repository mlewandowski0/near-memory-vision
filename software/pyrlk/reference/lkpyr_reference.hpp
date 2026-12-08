// lkpyr_reference.hpp — the bit-exact scalar C++ reference of lkpyr, pyramidal Lucas-Kanade optical flow: one
// 3 NC x 3 NC frame pair in, the NC x NC per-PE flow field out, in plain loops over integer arrays.
//
// Where it sits.  The Cereals runner (../cereals/main_iob.cpp, and main.cpp's legacy runner) calls
// reference_lkpyr<PEW> on every unit it computes and compares the array's field with it value for value.  It is a
// second, scalar statement of the same integer algorithm as reference.py (the independent NumPy specification,
// which produces the expectation files every platform is checked against); the two were written separately and
// agree on every unit of both drone clips and the synthetic pairs.  It shares no code with the kernel generators
// (../cereals/kernels.hpp, lk_kernels.hpp, lk_rewrite.hpp): its constants are its own, and the runner
// static_asserts that the program's constants equal them.  Read reference.py's docstring first for the algorithm
// in prose; this file follows the same stages:
//
//   images   A1, B1 = (3 x 3 pixel block sum) >> 3 per PE; A2, B2 = (3 x 3 PE box of A1, B1 + 4) >> 3, then one
//            binomial round with taps 3 PEs apart.
//   level 2  one LK solve of (A2, 2 B2) with gradients over +-3 PEs and a 5 x 5 window of taps 3 PEs apart;
//            F2 = BIASF + q, a separable median of 3 (taps 3 apart), binomial rounds SCHED2.
//   level 1  F1 = BIAS1 + 3 (F2 - BIASF); twice: K1 = clip(round((F1 - BIAS1) / 128), +-6) shifts B1 per PE (two-
//            stage gather), the quarter-unit bilinear warp of the residual (clamped to +-KMAX1 units) gives 2 x the
//            warped image, an LK solve with gradients over +-1 PE and a 5 x 5 window; F1 = 128 K1 + (the quarter-
//            rounded residual) + q, a median of 3, binomial rounds SCHED1.
//   fine     F = clip(BIASP + 3 (F1 - BIAS1), 0, 4095); the block shift K = clip(floor((F - BIASP + 192) / 384), +-4)
//            moves B per block once (two-stage gather); twice: binomial rounds SCHED0 (second time only), the
//            per-region 12-bit upsample of F, the residual BIASF + clip(T - BIASP - 384 K, +-2 px), the quarter-pixel
//            bilinear warp (4 x grey), pixel gradients (zero on the frame's outer 1-px ring), the five products
//            summed per 3 x 3 block and over a 3 x 3 PE window, the solve; F = BIASP + 384 K - BIASF + (the quarter-
//            rounded residual at the PE's centre) + q, clipped to 12 bits.  Binomial rounds SCHED0 at the end.
//
//   solve    block floating point to WS = 12 bits (every sum floor-shifted right until the largest magnitude fits
//            11 bits), det = sxx syy - sxy^2, gate det > sxx + syy, q = clip(sign(num) (|num| << 7) / det, +-128)
//            (Q.7, one unit at most; 0 where the gate is closed) for num = sxy syt - syy sxt and sxy sxt - sxx syt.
//
// Arithmetic: int32 images and fields, int64 gradients, products and window sums (below 2^26 in magnitude); after
// the block floating point every sum lies in [-2048, 2047], so det and the numerators stay below 2^23 and
// |num| << 7 below 2^30.  Nothing overflows, and every rounding is an explicit shift or clip written here.
// Output: out[2p] = Fu, out[2p + 1] = Fv for PE p (row-major), 12-bit unsigned Q.7, u = Fu / 128 - 16 px.
// NC = 48 (144 x 144 frames) or 60 (180 x 180, the Cereals v1 size); the ranges in PEs and blocks are the same at
// every size.  Not thread-safe (static work arrays); the runner calls it from one thread.
#pragma once
#include <algorithm>
#include <cstdint>

namespace lkpyr_ref {

constexpr int R = 3;                                      // pixels per PE along each axis (N = 3 NC)
constexpr int QF = 7, WS = 12, QCLIP = 1 << QF;           // Q.7 fields and quotients, 12-bit normalised sums, |q| <= 128
constexpr int BIASF = 4 << QF;                            // level-2 field and fine residual bias (4 units)
constexpr int BIAS1 = 16 << QF, BIASP = 16 << QF;         // level-1 field bias; the output field's bias (16 px)
constexpr int FMIN = 2 << QF, FMAX = 6 << QF;             // fine residual clamp: BIASF +- 2 px
constexpr int KMAX1 = 2, KMAXB = 4;                       // level-1 residual clamp (+-2 units); block shift (+-4 blocks)
// binomial rounds, tap spacing per round (0-terminated): fine field, level 1, level 2
constexpr int SCHED0[] = {1, 2, 3, 0}, SCHED1[] = {1, 2, 3, 4, 6, 0}, SCHED2[] = {3, 6, 9, 12, 0};

// floor(x / 2^s), also for negative x (the block floating point of the solve)
inline int64_t floor_shift_l(int64_t x, int s) { return x >= 0 ? (x >> s) : -((-x + ((int64_t)1 << s) - 1) >> s); }

// The NC x NC field of the frame pair (f1, f2), each 3 NC x 3 NC uint8, row-major; see the header.
template <int NC>
inline void reference_lkpyr(const uint8_t *f1, const uint8_t *f2, uint16_t *out) {
  constexpr int n = R * NC, nc = NC, M = nc * nc, WB = 2;    // WB: quarter-unit warps (2 fractional bits)
  static int32_t A[n * n], B[n * n], BS[n * n], bw4[n * n], X0[n * n], X1[n * n], U[n * n], V[n * n], Tu[n * n], Tv[n * n];
  static int64_t ix[n * n], iy[n * n], it[n * n], sb[5][M], sbox[5][M], pr[5][M];
  static int32_t a1[M], b1[M], a2[M], b2[M], bwc[M], F2u[M], F2v[M], F1u[M], F1v[M];
  static int32_t Fu[M], Fv[M], Ku[M], Kv[M], tmp[M], rv[3][M], bs1[M], k1u[M], k1v[M];
  static int16_t qu[M], qv[M];
  auto at = [&](const int32_t *a, int m, int y, int x) -> int { return (y < 0 || y >= m || x < 0 || x >= m) ? 0 : a[y * m + x]; };
  auto nbr = [&](const int32_t *a, int y, int x) -> int { return a[std::min(std::max(y, 0), nc - 1) * nc + std::min(std::max(x, 0), nc - 1)]; };
  auto clampi = [](int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; };
  // block floating point + solve + divide on the five per-PE sums (< 2^26)
  auto solve = [&]() {
    for (int p = 0; p < M; ++p) {
      int64_t Mx = 0;
      for (int k = 0; k < 5; ++k) Mx |= sbox[k][p] < 0 ? -sbox[k][p] : sbox[k][p];
      int bl = 0; while ((Mx >> bl) != 0) ++bl;
      const int sh = bl > WS - 1 ? bl - (WS - 1) : 0;
      const int64_t sxx = floor_shift_l(sbox[0][p], sh), syy = floor_shift_l(sbox[1][p], sh), sxy = floor_shift_l(sbox[2][p], sh);
      const int64_t sxt = floor_shift_l(sbox[3][p], sh), syt = floor_shift_l(sbox[4][p], sh);
      const int64_t det = sxx * syy - sxy * sxy, tr = sxx + syy;
      const bool gate = det > tr;
      const int64_t nu = sxy * syt - syy * sxt, nv = sxy * sxt - sxx * syt;
      auto quot = [&](int64_t num) -> int16_t {
        if (!gate) return 0;
        int64_t q = ((num < 0 ? -num : num) << QF) / det;
        if (q > QCLIP) q = QCLIP;
        return (int16_t)(num < 0 ? -q : q);
      };
      qu[p] = quot(nu); qv[p] = quot(nv);
    }
  };
  // win x win window of taps bs_ PEs apart on the five products, zero outside the array
  auto window = [&](int bs_, int win) {
    const int h = win / 2;
    for (int k = 0; k < 5; ++k)
      for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
        int64_t sum = 0;
        for (int dy = -h; dy <= h; ++dy) for (int dx = -h; dx <= h; ++dx) { const int yy = y + dy * bs_, xx = x + dx * bs_; if (yy >= 0 && yy < nc && xx >= 0 && xx < nc) sum += pr[k][yy * nc + xx]; }
        sbox[k][y * nc + x] = sum;
      }
  };
  // coarse LK on per-PE images: gradients over +-s PEs (zero where a +-s neighbour is outside), it = bw2 - 2 a, 5x5 window
  auto grid_lk = [&](const int32_t *a, const int32_t *bw2, int s) {
    static int64_t gx[M], gy[M], gt[M];
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
      const int p = y * nc + x;
      const bool inside = y >= s && y < nc - s && x >= s && x < nc - s;
      gx[p] = inside ? at(a, nc, y, x + s) - at(a, nc, y, x - s) : 0;
      gy[p] = inside ? at(a, nc, y + s, x) - at(a, nc, y - s, x) : 0;
      gt[p] = bw2[p] - 2 * a[p];
    }
    const int64_t *ga[5] = {gx, gy, gx, gx, gy}, *gb[5] = {gx, gy, gy, gt, gt};
    for (int k = 0; k < 5; ++k) for (int p = 0; p < M; ++p) pr[k][p] = ga[k][p] * gb[k][p];
    window(s, 5);
    solve();
  };
  // one binomial round per schedule entry: [1 2 1]/4 along y then x, taps s apart, a neighbour outside = the centre
  auto binom_sched = [&](int32_t *F, const int *sched) {
    for (int i = 0; sched[i]; ++i) {
      const int s = sched[i];
      for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) { const int lo = y - s >= 0 ? F[(y - s) * nc + x] : F[y * nc + x], hi = y + s < nc ? F[(y + s) * nc + x] : F[y * nc + x]; tmp[y * nc + x] = (lo + 2 * F[y * nc + x] + hi + 2) >> 2; }
      for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) { const int lo = x - s >= 0 ? tmp[y * nc + x - s] : tmp[y * nc + x], hi = x + s < nc ? tmp[y * nc + x + s] : tmp[y * nc + x]; F[y * nc + x] = (lo + 2 * tmp[y * nc + x] + hi + 2) >> 2; }
    }
  };
  // separable median of 3 (x then y) on F - bias, taps s apart, zero (= bias) outside the array
  auto median3_s = [&](int32_t *F, int s, int bias) {
    auto med3 = [](int lo, int c, int hi) { return std::max(std::min(lo, c), std::min(std::max(lo, c), hi)); };
    for (int p = 0; p < M; ++p) F[p] -= bias;
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) tmp[y * nc + x] = med3(at(F, nc, y, x - s), F[y * nc + x], at(F, nc, y, x + s));
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) F[y * nc + x] = med3(at(tmp, nc, y - s, x), tmp[y * nc + x], at(tmp, nc, y + s, x)) + bias;
  };
  // level-1 warp: 2 x bilinear(b at the field), offsets clamped to +-KMAX1 units, quarter units
  auto warp_grid = [&](const int32_t *b, const int32_t *Fu_, const int32_t *Fv_, int32_t *out2) {
    const int sh = QF - WB, W = 1 << WB, lo = BIAS1 - (KMAX1 << QF), hi = BIAS1 + (KMAX1 << QF);
    static int32_t x0[M], x1[M], kus[M], wus[M], wvs[M];
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
      const int p = y * nc + x;
      const int fqu = (clampi(Fu_[p], lo, hi) + (1 << (sh - 1))) >> sh, fqv = (clampi(Fv_[p], lo, hi) + (1 << (sh - 1))) >> sh;
      const int kv = (fqv >> WB) - (BIAS1 >> QF);
      kus[p] = (fqu >> WB) - (BIAS1 >> QF); wus[p] = fqu & (W - 1); wvs[p] = fqv & (W - 1);
      x0[p] = at(b, nc, y + kv, x); x1[p] = at(b, nc, y + kv + 1, x);
    }
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
      const int p = y * nc + x, ku = kus[p], wu = wus[p], wv = wvs[p];
      const int ya = at(x0, nc, y, x + ku), yb = at(x0, nc, y, x + ku + 1);
      const int yc = at(x1, nc, y, x + ku), yd = at(x1, nc, y, x + ku + 1);
      const int r0 = W * ya + wu * (yb - ya), r1 = W * yc + wu * (yd - yc);
      out2[p] = (W * r0 + wv * (r1 - r0)) >> (2 * WB - 1);
    }
  };
  auto qbase = [&](int F) { const int sh = QF - WB; return ((clampi(F, BIAS1 - (KMAX1 << QF), BIAS1 + (KMAX1 << QF)) + (1 << (sh - 1))) >> sh) << sh; };
  // ---- images ----
  for (int i = 0; i < n * n; ++i) { A[i] = f1[i]; B[i] = f2[i]; }
  for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
    int sa = 0, sbb = 0;
    for (int dy = 0; dy < R; ++dy) for (int dx = 0; dx < R; ++dx) { sa += A[(y * R + dy) * n + x * R + dx]; sbb += B[(y * R + dy) * n + x * R + dx]; }
    a1[y * nc + x] = sa >> 3; b1[y * nc + x] = sbb >> 3;
  }
  for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
    int sa = 0, sbb = 0;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) { sa += at(a1, nc, y + dy, x + dx); sbb += at(b1, nc, y + dy, x + dx); }
    a2[y * nc + x] = (sa + 4) >> 3; b2[y * nc + x] = (sbb + 4) >> 3;
  }
  { static const int pre[] = {3, 0}; binom_sched(a2, pre); binom_sched(b2, pre); }
  // ---- level 2: one solve from B2 unwarped (BWC = 2 B2), median, smoothing ----
  for (int p = 0; p < M; ++p) bwc[p] = 2 * b2[p];
  grid_lk(a2, bwc, 3);
  for (int p = 0; p < M; ++p) { F2u[p] = BIASF + qu[p]; F2v[p] = BIASF + qv[p]; }
  median3_s(F2u, 3, BIASF); median3_s(F2v, 3, BIASF);
  binom_sched(F2u, SCHED2); binom_sched(F2v, SCHED2);
  // ---- level 1: two solves, each after the warp around the per-PE integer shift K1 ----
  for (int p = 0; p < M; ++p) { F1u[p] = BIAS1 + 3 * (F2u[p] - BIASF); F1v[p] = BIAS1 + 3 * (F2v[p] - BIASF); }
  for (int i = 0; i < 2; ++i) {
    static int32_t Fr_u[M], Fr_v[M], xr[M];
    // K1 = clip(round((F - bias) / 128), +-6) per PE shifts b1; the quarter-unit gather handles F - 128 K1. Two-stage
    // gather (the fabric's predicated NEWS chains): rows by the PE's own K1v, then the column stage reads the
    // NEIGHBOUR's row-gathered value (numpy gather_axis(gather_axis(b, Kv, 0), Ku, 1))
    for (int p = 0; p < M; ++p) { k1u[p] = clampi((F1u[p] - BIAS1 + 64) >> 7, -6, 6); k1v[p] = clampi((F1v[p] - BIAS1 + 64) >> 7, -6, 6); }
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) { const int p = y * nc + x; xr[p] = at(b1, nc, y + k1v[p], x); }
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) { const int p = y * nc + x; bs1[p] = at(xr, nc, y, x + k1u[p]); }
    for (int p = 0; p < M; ++p) { Fr_u[p] = F1u[p] - (k1u[p] << 7); Fr_v[p] = F1v[p] - (k1v[p] << 7); }
    warp_grid(bs1, Fr_u, Fr_v, bwc);
    grid_lk(a1, bwc, 1);
    for (int p = 0; p < M; ++p) { F1u[p] = (k1u[p] << 7) + qbase(Fr_u[p]) + qu[p]; F1v[p] = (k1v[p] << 7) + qbase(Fr_v[p]) + qv[p]; }
    median3_s(F1u, 1, BIAS1); median3_s(F1v, 1, BIAS1);
    binom_sched(F1u, SCHED1); binom_sched(F1v, SCHED1);
  }
  for (int p = 0; p < M; ++p) { Fu[p] = clampi(BIASP + 3 * (F1u[p] - BIAS1), 0, 4095); Fv[p] = clampi(BIASP + 3 * (F1v[p] - BIAS1), 0, 4095); }
  // ---- fine level: two block-LK iterations on (A, B shifted per block) from the total field ----
  // pixel gradients (zero on the frame's outer 1-px ring), it = (bw4 - 4 A) >> 1, products summed per block, 3x3 PE window
  auto lk_full = [&]() {
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
      const int i = y * n + x;
      const bool ring = y == 0 || y == n - 1 || x == 0 || x == n - 1;
      ix[i] = ring ? 0 : at(A, n, y, x + 1) - at(A, n, y, x - 1);
      iy[i] = ring ? 0 : at(A, n, y + 1, x) - at(A, n, y - 1, x);
      it[i] = ((int64_t)bw4[i] - 4 * A[i]) >> 1;
    }
    const int64_t *ga[5] = {ix, iy, ix, ix, iy}, *gb[5] = {ix, iy, iy, it, it};
    for (int k = 0; k < 5; ++k) {
      for (int p = 0; p < M; ++p) sb[k][p] = 0;
      for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) sb[k][(y / R) * nc + x / R] += ga[k][y * n + x] * gb[k][y * n + x];
      for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
        int64_t sum = 0;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) { const int yy = y + dy, xx = x + dx; if (yy >= 0 && yy < nc && xx >= 0 && xx < nc) sum += sb[k][yy * nc + xx]; }
        sbox[k][y * nc + x] = sum;
      }
    }
    solve();
  };
  // the per-region 12-bit upsample of a per-PE field (the fabric's emit_rows12 / emit_region_value12)
  auto upsample12 = [&](const int32_t *Pf, int32_t *upsampled) {
    for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
      rv[0][y * nc + x] = (3 * Pf[y * nc + x] + nbr(Pf, y - 1, x) + 2) >> 2; rv[1][y * nc + x] = Pf[y * nc + x]; rv[2][y * nc + x] = (3 * Pf[y * nc + x] + nbr(Pf, y + 1, x) + 2) >> 2;
    }
    for (int ry = 0; ry < R; ++ry) for (int rx = 0; rx < R; ++rx)
      for (int y = 0; y < nc; ++y) for (int x = 0; x < nc; ++x) {
        const int32_t *row = rv[ry];
        upsampled[(y * R + ry) * n + x * R + rx] = rx == 1 ? row[y * nc + x] : (3 * row[y * nc + x] + nbr(row, y, x + rx - 1) + 2) >> 2;
      }
  };
  auto kblock = [&](int F) { int k = F - BIASP + 192; k = k >= 0 ? k / 384 : -((-k + 383) / 384); return clampi(k, -KMAXB, KMAXB); };
  // the block shift K is computed once, before the first iteration; B is moved by (3 Kv, 3 Ku) px in two stages
  // (rows by the block's own Kv, then the column stage reads the neighbour's row-shifted value)
  for (int p = 0; p < M; ++p) { Ku[p] = kblock(Fu[p]); Kv[p] = kblock(Fv[p]); }
  {
    static int32_t xr[n * n];
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) { const int p = (y / R) * nc + x / R; xr[y * n + x] = at(B, n, y + 3 * Kv[p], x); }
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) { const int p = (y / R) * nc + x / R; BS[y * n + x] = at(xr, n, y, x + 3 * Ku[p]); }
  }
  for (int itn = 0; itn < 2; ++itn) {
    if (itn > 0) { binom_sched(Fu, SCHED0); binom_sched(Fv, SCHED0); }
    upsample12(Fu, Tu); upsample12(Fv, Tv);
    for (int i = 0; i < n * n; ++i) {
      const int y = i / n, x = i % n, p = (y / R) * nc + x / R;
      U[i] = BIASF + clampi(Tu[i] - BIASP - 384 * Ku[p], -(2 << QF), 2 << QF);
      V[i] = BIASF + clampi(Tv[i] - BIASP - 384 * Kv[p], -(2 << QF), 2 << QF);
    }
    // quarter-pixel warp of BS at (U, V): codes, two-stage gather, blend
    static int32_t ky[n * n], wy[n * n], kx[n * n], wx[n * n];
    for (int i = 0; i < n * n; ++i) { const int fq = (clampi(V[i], FMIN, FMAX) + 16) >> 5; ky[i] = (fq >> 2) - 4; wy[i] = fq & 3; const int fu = (clampi(U[i], FMIN, FMAX) + 16) >> 5; kx[i] = (fu >> 2) - 4; wx[i] = fu & 3; }
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) { const int i = y * n + x; X0[i] = at(BS, n, y + ky[i], x); X1[i] = at(BS, n, y + ky[i] + 1, x); }
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
      const int i = y * n + x, k = kx[i];
      const int ya = at(X0, n, y, x + k), yb = at(X0, n, y, x + k + 1), yc = at(X1, n, y, x + k), yd = at(X1, n, y, x + k + 1);
      const int r0 = 4 * ya + wx[i] * (yb - ya), r1 = 4 * yc + wx[i] * (yd - yc);
      bw4[i] = (4 * r0 + wy[i] * (r1 - r0)) >> 2;
    }
    lk_full();
    for (int p = 0; p < M; ++p) {
      const int cu = BIASP + 384 * Ku[p] - BIASF, cv = BIASP + 384 * Kv[p] - BIASF;
      const int fqu = (clampi(Fu[p] - cu, FMIN, FMAX) + 16) >> 5, fqv = (clampi(Fv[p] - cv, FMIN, FMAX) + 16) >> 5;
      Fu[p] = clampi(cu + (fqu << 5) + qu[p], 0, 4095); Fv[p] = clampi(cv + (fqv << 5) + qv[p], 0, 4095);
    }
  }
  binom_sched(Fu, SCHED0); binom_sched(Fv, SCHED0);
  for (int p = 0; p < M; ++p) { out[2 * p] = (uint16_t)Fu[p]; out[2 * p + 1] = (uint16_t)Fv[p]; }
}

}  // namespace lkpyr_ref
