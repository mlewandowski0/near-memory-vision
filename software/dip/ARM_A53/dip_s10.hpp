#pragma once
// software/dip/ARM_A53/dip_s10.hpp — the measured Arm Cortex-A53 baseline of Descriptor-In-Pixel (DIP) point-feature
// tracking, setting S10 (faithful to the authors' released SCAMP-7 code; the program Cereals v1 runs at 240 x 240).
// Read this file first; app.cpp is the harness app `dip-s10` that loads a bundle, verifies this tracker on every
// frame and times it (../../common/a53_harness). Task and contract: ../README.md. Specification:
// ../reference/reference.py (NumPy); ../reference/reference.hpp (C++) is checked against it and, on request, runs in
// lock step with this tracker. This file shares no code with either; it was written from the specification for speed.
//
// One frame (Tracker::frame): an n x n uint8 grey image in, the n x n feature plane F (0/1) out (flag(y)): the feature
// positions, the delivered output. The descriptors (desc(y)) are tracker state: they stay in this object from frame
// to frame, as they stay on the array, and are verified every frame but not delivered.
//
// What one frame computes (shift(X, d)(p) = X(p + d), zero outside the n x n frame, as in the references):
//   search code  s = the official +1 counter's next code, mapped to our ray order (counter_code).
//   layout       DESC_L = the previous descriptors laid out over each previous feature's 11 x 11 patch (a radius-5
//                payload dilation); cells outside every patch take s. M2 = the previous features grown by 8 (the
//                patch radius 5 + the exclusion radius 3): the birth exclusion.       stage_layout, stage_exclusion
//   blur         I = the image after 4 two-tap passes per axis, each floor((a + b) / 2) ([1,4,6,4,1]/16 per axis,
//                floored step by step).                                                stage_blur
//   response     MAP(p) = sum over the 8 radius-3 rays of +-(I(p) - I(p + ray_i)), + where bit i of DESC_L(p) is set.
//                                                                                      stage_response
//   isolation    ISO = MAP - max of MAP over the 16-point radius-3 ring. Tracking objective TRK = 4 ISO, -4096 more
//                outside the 6-px border. Birth: ISO >= 31, a 5 x 5 maximum of the border-masked map, inside the
//                border, outside M2. Survival: ISO >= -10 inside the border.          stage_isolation
//   tracking     the previous features climb TRK: 2 rounds of strict 1-px moves W, E, N, S (LMT). F = (moved
//                features that survive at their new cell) | births; DESC = DESC_L (a newborn keeps s).  stage_track
//
// Every speed change is exact (bit-identical to the references on every frame):
//  * Narrow planes: the image stays uint8 through the blur (floor((a + b) / 2) of two bytes is a byte); the response
//    map, isolation and tracking objective are int16 (|MAP| <= 8 * 255 = 2040, |ISO| <= 4080, and
//    -4096 + 4 ISO >= -20416); masks and descriptors are bytes. Padded planes (zero margins of PAD = 16 rows and
//    columns that are never written) give the references' "zero outside the array" without bounds checks, so the
//    inner loops auto-vectorise (NEON on the A53; no intrinsics, no fast-math).
//  * Masks without payloads are plain morphology: M2 is a separable 17 x 17 OR, done by doubling. The 5 x 5 detection
//    maximum is a separable max (only border cells are ever compared, and their windows never leave the array). The
//    payload dilation (the descriptor layout) keeps the references' sequential order W,E,W,E,... then N,S,N,S,...,
//    each step reading a snapshot of the previous one, because there the order decides which payload a cell takes.
//  * LMT tracking: in sub-step d a feature at p + src enters p iff G_d(p); with tin(p - src) = G_d(p - src) & LC(p)
//    the references' rule C' = (C & !tin(p - src)) | tin(p) becomes one pass
//    C'(p) = (C(p) & !G_d(p - src)) | (G_d(p) & C(p + src)).
//  * Threads (OpenMP) own bands of rows. Stages that need other rows either recompute a halo of rows privately (blur:
//    2 rows, layout: 5, exclusion mask: 8, LMT: 5; each y-direction step can corrupt at most one more row next to the
//    halo's edge, and the halos are as deep as the number of steps in that direction) or follow one of the three
//    barriers per frame (after the image / layout / exclusion mask, after the response, after the isolation / birth /
//    tracking objective). Results do not depend on the thread count (checked at 1 and 4 threads).
// Fixed S10 operands (reference.hpp's Config defaults): iso_init 31, hyst 0, excl_r 3, response on the image (map =
// RSP), 16-point ring isolation, counter search code from 0, newborns keep the search code, 4 blur passes per axis,
// 2 clean LMT rounds, no map term in the objective, survival ISO >= -10 in the border.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>
#include <omp.h>

namespace dip_s10 {

constexpr int PAD = 16;                       // zero margin of every plane, rows and columns
constexpr int BORDER = 6, LAYOUT_R = 5, EXCL_R = 3, ISO_INIT = 31, SURV_ISO = -10, WEIGHT = 4;
constexpr int16_t MASK_VALUE = -4096;
constexpr int OFF_DY[8] = {-3, 3, 0, 0, -2, -2, 2, 2}, OFF_DX[8] = {0, 0, -3, 3, -2, 2, -2, 2};
constexpr int RING_DY[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};
constexpr int RING_DX[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
constexpr int RAY_OF_OFF[8] = {6, 2, 0, 4, 7, 5, 1, 3};
// LMT sub-steps W, E, N, S as source offsets: a feature entering p comes from p + src
constexpr int SRC_DY[4] = {0, 0, 1, -1}, SRC_DX[4] = {1, -1, 0, 0};

// the official +1 counter's code (ray i samples official ray RAY_OF_OFF[i]; our bit = centre >= sample)
constexpr uint8_t counter_code(int c) {
  int v = 0;
  for (int i = 0; i < 8; ++i) v |= (1 - ((c >> (7 - RAY_OF_OFF[i])) & 1)) << i;
  return uint8_t(v);
}
static_assert(counter_code(1) == 0xEF && counter_code(2) == 0xFE, "the official counter's first codes");

template <class T>
struct Plane {                                // n x n, row stride S, PAD zero rows / columns around it
  int n = 0, S = 0;
  std::vector<T> v;
  void init(int side) {
    n = side; S = (side + 2 * PAD + 15) & ~15;
    v.assign(size_t(n + 2 * PAD) * S, T(0));
  }
  T *row(int y) { return v.data() + size_t(y + PAD) * S + PAD; }
  const T *row(int y) const { return v.data() + size_t(y + PAD) * S + PAD; }
};
using P8 = Plane<uint8_t>;
using P16 = Plane<int16_t>;

class Tracker {
 public:
  Tracker(int n, int threads) : n_(n), threads_(threads) {
    if (n < 2 * BORDER + 8 || threads < 1 || threads > n / 8) throw std::invalid_argument("dip_s10: bad size / threads");
    for (P8 *p : {&img_, &flags_[0], &flags_[1], &desc_[0], &desc_[1], &excl_, &newalive_}) p->init(n);
    for (P16 *p : {&map_, &trk_}) p->init(n);
    scratch_.resize(threads);
    for (auto &s : scratch_) {
      for (P8 *p : {&s.bx, &s.by, &s.lm0, &s.lp0, &s.lm1, &s.lp1, &s.eh, &s.e1, &s.e2, &s.lc0, &s.lc1,
                    &s.g[0], &s.g[1], &s.g[2], &s.g[3]})
        p->init(n);
      for (auto *r : {&s.r0, &s.r1, &s.r2, &s.r3, &s.x0, &s.x1}) r->assign(n + 2 * PAD, 0);
      for (auto *r : {&s.iso, &s.vm}) r->assign(n + 2 * PAD, 0);
    }
    reset();
  }

  void reset() {
    for (P8 *p : {&flags_[0], &flags_[1], &desc_[0], &desc_[1]}) std::fill(p->v.begin(), p->v.end(), 0);
    cur_ = 0; ctr_ = 0;
  }

  // One frame (n * n bytes, row-major). Afterwards flag(y) holds this frame's feature plane (the output) and desc(y)
  // its descriptors (tracker state). The references also draw a XorShift byte every frame; S10's counter code does
  // not use it, so it is not drawn here.
  void frame(const uint8_t *image) {
    ctr_ = (ctr_ + 1) & 0xFF;
    const uint8_t code = counter_code(ctr_);
    const int prev = cur_;
    cur_ ^= 1;
    #pragma omp parallel num_threads(threads_)
    {
      const int t = omp_get_thread_num(), T = omp_get_num_threads();
      const int a = int(int64_t(n_) * t / T), b = int(int64_t(n_) * (t + 1) / T);
      Scratch &s = scratch_[t];
      stage_blur(s, image, a, b);
      stage_layout(s, prev, code, a, b);
      stage_exclusion(s, prev, a, b);
      #pragma omp barrier
      stage_response(a, b);
      #pragma omp barrier
      stage_isolation(s, a, b);
      #pragma omp barrier
      stage_track(s, prev, a, b);
    }
  }

  int n() const { return n_; }
  const uint8_t *flag(int y) const { return flags_[cur_].row(y); }   // 0 / 1
  const uint8_t *desc(int y) const { return desc_[cur_].row(y); }    // meaningful where flag

 private:
  // Per-thread planes, one set per stage, so that a plane's rows outside the thread's band and halo are never
  // written (they read as zero, exact outside the array; inside it the halo absorbs them). Only the thread's
  // band and halo rows are touched.
  struct Scratch {
    P8 bx, by;                                // blur ping-pong
    P8 lm0, lp0, lm1, lp1;                    // layout mask / payload ping-pong
    P8 eh, e1, e2;                            // exclusion mask: rows ORed along x, doubling along y
    P8 lc0, lc1, g[4];                        // LMT: features ping-pong, the four move gates
    std::vector<uint8_t> r0, r1, r2, r3;      // padded rows (blur, layout: written only in [0, n))
    std::vector<uint8_t> x0, x1;              // padded rows of the exclusion mask (written in [-8, n))
    std::vector<int16_t> iso, vm;
    template <class T> static T *row(std::vector<T> &r) { return r.data() + PAD; }
  };

  bool border_row(int y) const { return y >= BORDER && y < n_ - BORDER; }

  // 4 two-tap passes along x (E, W, E, W), then along y (S, N, S, N); floor; zero outside. Rows [a - 2, b + 2)
  // along x, then the y passes over that range (corruption at its edges reaches 2 rows: none inside [a, b)).
  void stage_blur(Scratch &s, const uint8_t *image, int a, int b) {
    const int n = n_, lo = std::max(0, a - 2), hi = std::min(n, b + 2);
    uint8_t *u = Scratch::row(s.r0), *w = Scratch::row(s.r1);
    for (int y = lo; y < hi; ++y) {
      std::memcpy(u, image + size_t(y) * n, n);
      for (int x = 0; x < n; ++x) w[x] = uint8_t((u[x] + u[x + 1]) >> 1);
      for (int x = 0; x < n; ++x) u[x] = uint8_t((w[x] + w[x - 1]) >> 1);
      for (int x = 0; x < n; ++x) w[x] = uint8_t((u[x] + u[x + 1]) >> 1);
      uint8_t *o = s.bx.row(y);
      for (int x = 0; x < n; ++x) o[x] = uint8_t((w[x] + w[x - 1]) >> 1);
    }
    P8 *src = &s.bx, *dst = &s.by;
    for (int p = 0; p < 4; ++p) {
      const int d = p % 2 == 0 ? 1 : -1;
      const bool last = p == 3;
      for (int y = last ? a : lo; y < (last ? b : hi); ++y) {
        const uint8_t *c = src->row(y), *nb = src->row(y + d);
        uint8_t *o = last ? img_.row(y) : dst->row(y);
        for (int x = 0; x < n; ++x) o[x] = uint8_t((c[x] + nb[x]) >> 1);
      }
      std::swap(src, dst);
    }
  }

  // DESCL = F ? DESC : code, then the radius-5 payload dilation: W,E x 5 along each row of [a - 5, b + 5), then
  // N,S x 5 over that range; the last step writes rows [a, b) of this frame's descriptor plane.
  void stage_layout(Scratch &s, int prev, uint8_t code, int a, int b) {
    const int n = n_, lo = std::max(0, a - LAYOUT_R), hi = std::min(n, b + LAYOUT_R);
    uint8_t *m0 = Scratch::row(s.r0), *p0 = Scratch::row(s.r1), *m1 = Scratch::row(s.r2), *p1 = Scratch::row(s.r3);
    for (int y = lo; y < hi; ++y) {
      const uint8_t *f = flags_[prev].row(y), *dd = desc_[prev].row(y);
      for (int x = 0; x < n; ++x) { m0[x] = f[x]; p0[x] = uint8_t((dd[x] & -f[x]) | (code & (f[x] - 1))); }
      for (int k = 0; k < LAYOUT_R; ++k) {
        for (int x = 0; x < n; ++x) {         // W: take from x - 1
          const uint8_t take = uint8_t(-(m0[x - 1] & (m0[x] ^ 1)));
          m1[x] = m0[x] | m0[x - 1]; p1[x] = uint8_t((p0[x - 1] & take) | (p0[x] & ~take));
        }
        uint8_t *mo = k == LAYOUT_R - 1 ? s.lm0.row(y) : m0, *po = k == LAYOUT_R - 1 ? s.lp0.row(y) : p0;
        for (int x = 0; x < n; ++x) {         // E: take from x + 1
          const uint8_t take = uint8_t(-(m1[x + 1] & (m1[x] ^ 1)));
          mo[x] = m1[x] | m1[x + 1]; po[x] = uint8_t((p1[x + 1] & take) | (p1[x] & ~take));
        }
      }
    }
    P8 *ms = &s.lm0, *ps = &s.lp0, *md = &s.lm1, *pd = &s.lp1;
    for (int k = 0; k < 2 * LAYOUT_R; ++k) {
      const int d = k % 2 == 0 ? -1 : 1;     // N (from y - 1), then S (from y + 1)
      const bool last = k == 2 * LAYOUT_R - 1;
      for (int y = last ? a : lo; y < (last ? b : hi); ++y) {
        const uint8_t *mc = ms->row(y), *mn = ms->row(y + d), *pc = ps->row(y), *pn = ps->row(y + d);
        uint8_t *po = last ? desc_[cur_].row(y) : pd->row(y);
        if (!last) {
          uint8_t *mo = md->row(y);
          for (int x = 0; x < n; ++x) mo[x] = mc[x] | mn[x];
        }
        for (int x = 0; x < n; ++x) {
          const uint8_t take = uint8_t(-(mn[x] & (mc[x] ^ 1)));
          po[x] = uint8_t((pn[x] & take) | (pc[x] & ~take));
        }
      }
      std::swap(ms, md); std::swap(ps, pd);
    }
  }

  // M2 = the previous features grown by 8 (17 x 17 OR, zero outside), rows [a, b), by doubling along x on rows
  // [a - 8, b + 8), then along y.
  void stage_exclusion(Scratch &s, int prev, int a, int b) {
    constexpr int R2 = LAYOUT_R + EXCL_R;    // 8
    const int n = n_, lo = std::max(0, a - R2), hi = std::min(n, b + R2);
    uint8_t *t1 = Scratch::row(s.x0), *t2 = Scratch::row(s.x1);
    for (int y = lo; y < hi; ++y) {
      const uint8_t *u = flags_[prev].row(y);
      // t_k[x] covers u[x .. x + 2^k - 1]; it is zero for x >= n, as the unwritten margin is
      for (int x = -R2; x < n; ++x) t1[x] = u[x] | u[x + 1];
      for (int x = -R2; x < n; ++x) t2[x] = t1[x] | t1[x + 2];
      for (int x = -R2; x < n; ++x) t1[x] = t2[x] | t2[x + 4];
      for (int x = -R2; x < n; ++x) t2[x] = t1[x] | t1[x + 8];
      uint8_t *o = s.eh.row(y);
      for (int x = 0; x < n; ++x) o[x] = t2[x - R2] | u[x + R2];
    }
    // Rows of eh outside [lo, hi) are zero, exact outside the array; inside it they are never read. The passes
    // along y also write e1 / e2 rows outside the array (up to 8 above, 6 below), always before reading them.
    auto vpass = [&](const P8 &in, P8 &out, int k, int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        const uint8_t *c = in.row(y), *f = in.row(y + k);
        uint8_t *o = out.row(y);
        for (int x = 0; x < n; ++x) o[x] = c[x] | f[x];
      }
    };
    vpass(s.eh, s.e1, 1, a - R2, b + 6);     // y .. y + 1
    vpass(s.e1, s.e2, 2, a - R2, b + 4);     // y .. y + 3
    vpass(s.e2, s.e1, 4, a - R2, b);         // y .. y + 7
    vpass(s.e1, s.e2, 8, a - R2, b - R2);    // y .. y + 15
    for (int y = a; y < b; ++y) {
      const uint8_t *c = s.e2.row(y - R2), *f = s.eh.row(y + R2);
      uint8_t *o = excl_.row(y);
      for (int x = 0; x < n; ++x) o[x] = c[x] | f[x];
    }
  }

  // RSP = sum over the 8 rays of +-(I - I(p + ray)), the sign from the laid-out descriptor's bit.
  void stage_response(int a, int b) {
    const int n = n_;
    for (int y = a; y < b; ++y) {
      const uint8_t *c = img_.row(y), *dl = desc_[cur_].row(y);
      const uint8_t *nb[8];
      for (int k = 0; k < 8; ++k) nb[k] = img_.row(y + OFF_DY[k]) + OFF_DX[k];
      const uint8_t *__restrict n0 = nb[0], *__restrict n1 = nb[1], *__restrict n2 = nb[2], *__restrict n3 = nb[3];
      const uint8_t *__restrict n4 = nb[4], *__restrict n5 = nb[5], *__restrict n6 = nb[6], *__restrict n7 = nb[7];
      int16_t *__restrict o = map_.row(y);
      for (int x = 0; x < n; ++x) {
        const int16_t cv = c[x], bits = dl[x];
        auto term = [&](int k, uint8_t v) {   // +-(centre - sample); the bit chooses the sign
          const int16_t diff = int16_t(cv - v), m = int16_t(((bits >> k) & 1) - 1);
          return int16_t((diff ^ m) - m);
        };
        o[x] = int16_t(term(0, n0[x]) + term(1, n1[x]) + term(2, n2[x]) + term(3, n3[x]) +
                       term(4, n4[x]) + term(5, n5[x]) + term(6, n6[x]) + term(7, n7[x]));
      }
    }
  }

  // ISO = MAP - max over the 16-point ring (zero outside); the tracking objective TRK; birth (5 x 5 maximum of
  // DET in the border, outside M2, ISO >= 31) and survival (ISO >= -10 in the border) flags.
  void stage_isolation(Scratch &s, int a, int b) {
    const int n = n_;
    int16_t *__restrict iso = Scratch::row(s.iso), *__restrict vm = Scratch::row(s.vm);
    for (int y = a; y < b; ++y) {
      const int16_t *m = map_.row(y);
      const int16_t *rg[16];
      for (int j = 0; j < 16; ++j) rg[j] = map_.row(y + RING_DY[j]) + RING_DX[j];
      for (int h = 0; h < 2; ++h) {           // two passes of 8 ring points over the row (in L1)
        const int16_t *__restrict q0 = rg[8 * h], *__restrict q1 = rg[8 * h + 1], *__restrict q2 = rg[8 * h + 2];
        const int16_t *__restrict q3 = rg[8 * h + 3], *__restrict q4 = rg[8 * h + 4], *__restrict q5 = rg[8 * h + 5];
        const int16_t *__restrict q6 = rg[8 * h + 6], *__restrict q7 = rg[8 * h + 7];
        for (int x = 0; x < n; ++x) {
          const int16_t v = std::max(std::max(std::max(q0[x], q1[x]), std::max(q2[x], q3[x])),
                                     std::max(std::max(q4[x], q5[x]), std::max(q6[x], q7[x])));
          iso[x] = h ? std::max(iso[x], v) : v;
        }
      }
      for (int x = 0; x < n; ++x) iso[x] = int16_t(m[x] - iso[x]);
      int16_t *t = trk_.row(y);
      uint8_t *na = newalive_.row(y);
      if (!border_row(y)) {
        for (int x = 0; x < n; ++x) { t[x] = int16_t(MASK_VALUE + WEIGHT * iso[x]); na[x] = 0; }
        continue;
      }
      for (int x = 0; x < n; ++x) t[x] = int16_t(WEIGHT * iso[x]);
      for (int x = 0; x < BORDER; ++x) t[x] = int16_t(MASK_VALUE + WEIGHT * iso[x]);
      for (int x = n - BORDER; x < n; ++x) t[x] = int16_t(MASK_VALUE + WEIGHT * iso[x]);
      for (int x = 0; x < n; ++x) na[x] = uint8_t((iso[x] >= SURV_ISO) << 1);
      for (int x = 0; x < BORDER; ++x) na[x] = 0;
      for (int x = n - BORDER; x < n; ++x) na[x] = 0;
      // Birth candidates: the 5 x 5 maximum of DET (MAP in the border, -4096 outside it) at a border cell; its
      // window never leaves the array. Separable: the maximum over the window's border rows of each column
      // (the cell's own row is one), -4096 in the two non-border columns on each side, then along x.
      const int y0 = std::max(y - 2, BORDER), y1 = std::min(y + 2, n - BORDER - 1);
      for (int x = BORDER; x < n - BORDER; ++x) vm[x] = m[x];
      for (int yy = y0; yy <= y1; ++yy) {
        if (yy == y) continue;
        const int16_t *r = map_.row(yy);
        for (int x = BORDER; x < n - BORDER; ++x) vm[x] = std::max(vm[x], r[x]);
      }
      vm[BORDER - 2] = vm[BORDER - 1] = vm[n - BORDER] = vm[n - BORDER + 1] = MASK_VALUE;
      const uint8_t *ex = excl_.row(y);
      for (int x = BORDER; x < n - BORDER; ++x) {
        const int16_t mx = std::max(std::max(std::max(vm[x - 2], vm[x - 1]), std::max(vm[x], vm[x + 1])), vm[x + 2]);
        na[x] = uint8_t(na[x] | ((ex[x] == 0) & (m[x] == mx) & (iso[x] >= ISO_INIT)));
      }
    }
  }

  // LMT: G_d(p) = border(p) & TRK(p) > TRK(p + src_d); LC = the previous features; 2 rounds of W, E, N, S on
  // rows [a - 5, b + 5) (corruption from the halo's edges reaches 4 rows); F = (LC & survive) | NEW.
  void stage_track(Scratch &s, int prev, int a, int b) {
    constexpr int H = 5;
    const int n = n_, lo = std::max(0, a - H), hi = std::min(n, b + H);
    for (int d = 0; d < 4; ++d)
      for (int y = lo; y < hi; ++y) {
        uint8_t *g = s.g[d].row(y);
        if (!border_row(y)) { std::fill_n(g, n, uint8_t(0)); continue; }
        const int16_t *t = trk_.row(y), *q = trk_.row(y + SRC_DY[d]) + SRC_DX[d];
        for (int x = 0; x < n; ++x) g[x] = t[x] > q[x];
        for (int x = 0; x < BORDER; ++x) g[x] = 0;
        for (int x = n - BORDER; x < n; ++x) g[x] = 0;
      }
    P8 *lc = &s.lc0, *ln = &s.lc1;
    for (int y = lo; y < hi; ++y) std::memcpy(lc->row(y), flags_[prev].row(y), n);
    for (int it = 0; it < 2; ++it)
      for (int d = 0; d < 4; ++d) {
        const int sy = SRC_DY[d], sx = SRC_DX[d];
        for (int y = lo; y < hi; ++y) {
          const uint8_t *c = lc->row(y), *cs = lc->row(y + sy) + sx;
          const uint8_t *g = s.g[d].row(y), *gb = s.g[d].row(y - sy) - sx;
          uint8_t *o = ln->row(y);
          for (int x = 0; x < n; ++x) o[x] = uint8_t((c[x] & (gb[x] ^ 1)) | (g[x] & cs[x]));
        }
        std::swap(lc, ln);
      }
    for (int y = a; y < b; ++y) {
      const uint8_t *c = lc->row(y), *na = newalive_.row(y);
      uint8_t *f = flags_[cur_].row(y);
      for (int x = 0; x < n; ++x) f[x] = uint8_t((c[x] & (na[x] >> 1)) | (na[x] & 1));
    }
  }

  int n_, threads_, cur_ = 0, ctr_ = 0;    // cur_: this frame's half of the double-buffered flag / descriptor planes
  P8 img_, flags_[2], desc_[2], excl_, newalive_;
  P16 map_, trk_;
  std::vector<Scratch> scratch_;
};

}  // namespace dip_s10
