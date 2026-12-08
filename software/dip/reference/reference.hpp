#pragma once
// software/dip/reference/reference.hpp — an independent C++ reference of the Descriptor-In-Pixel tracker, written
// from the NumPy specification (reference.py, next to this file) alone: scalar arithmetic over whole planes, with no
// plane allocation, no kernel code generation and nothing shared with the Cereals program (../cereals: kernels,
// driver, main.cpp) or the A53 baseline (../ARM_A53/dip_s10.hpp), so a code-generation bug cannot cancel itself out.
// Validation only, never timed: the Cereals program runs it after the clip on the planes the array wrote, and the
// A53 app runs it in lock step on request (CEREALS_DIP_CPPREF=1); both compare the feature and descriptor planes of
// every frame.  Its Sha256 also serves the A53 harness (software/common/a53_harness/harness.cpp, sha256_hex).
//
// The rules where implementations could silently differ:
//   shift(A, dy, dx)[y][x] = A[y+dy][x+dx], ZERO outside the array (never clamped, never -infinity).
//   >> on a signed value is FLOOR division (NumPy's), negative values included.
//   A dilation spreads its payloads W,E repeated r times, then N,S repeated r times; each step reads a snapshot
//     of the previous one, and an existing member keeps its own payload.  Window maxima use the same sequence.
//   masked_max accepts a neighbour only when its layout descriptor equals mine; otherwise it contributes -4096.
//   Ties are kept: every cell of the window that attains the maximum survives.  The hyst bonus at the feature's
//     own cell, applied before the maximum, is the only tie-break.
//   The isolation measure is taken on the UNMASKED map; ann33 goes through the separable two-band form, ring16
//     is a direct maximum over the 16 points.
//   The XorShift32 byte is drawn once per frame in both search-code modes, before anything else.
//   The canonical hash: per frame the n*n feature bytes, then the n*n descriptors with inactive cells zeroed.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace descriptor_in_pixel::ref {

constexpr int BORDER = 6;             // valid iff BORDER <= y, x < n - BORDER
constexpr int LAYOUT_R = 5;           // descriptor layout patch radius
constexpr int NMS_R = 2;              // detection maximum / tracking window radius
constexpr int WEIGHT = 4;             // isolation steering weight on the tracking map
constexpr int MASK_VALUE = -4096;
constexpr uint32_t XS_SEED = 0x2545F491u;
constexpr int OFF_DY[8] = {-3, 3, 0, 0, -2, -2, 2, 2};      // the descriptor rays, bit order
constexpr int OFF_DX[8] = {0, 0, -3, 3, -2, 2, -2, 2};
constexpr int RING4_DY[4] = {-3, 3, 0, 0};                  // the discrete Laplacian's ring
constexpr int RING4_DX[4] = {0, 0, -3, 3};
constexpr int RING16_DY[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};   // the radius-3 circle
constexpr int RING16_DX[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
// The official search code is a +1 counter c; our ray i samples official ray RAY_OF_OFF[i], whose value bit
// (7 - ray) means sample > centre, the complement of our bit (centre >= sample).
constexpr int RAY_OF_OFF[8] = {6, 2, 0, 4, 7, 5, 1, 3};
constexpr uint8_t ctr_code(int c) {
  int v = 0;
  for (int i = 0; i < 8; ++i) v |= (1 - ((c >> (7 - RAY_OF_OFF[i])) & 1)) << i;
  return uint8_t(v);
}
static_assert(ctr_code(1) == 0xEF && ctr_code(2) == 0xFE && ctr_code(3) == 0xEE && ctr_code(4) == 0xDF,
              "the official counter's first codes");
// LMT: W, E, N, S one-pixel moves as SOURCE offsets: a feature entering p comes from p + src
constexpr int LMT_SRC_DY[4] = {0, 0, 1, -1};
constexpr int LMT_SRC_DX[4] = {1, -1, 0, 0};

// One for one with reference.py's Config; S10 by default.
struct Config {
  int thr_init = 31, thr_track = 31, iso_init = 31, hyst = 0, excl_r = 3;
  bool resp_li = false;               // the response on L(I) (map = RSP >> 2) or on the image (map = RSP)
  bool ring16 = true;                 // isolation support: the 16-point ring, or the Chebyshev ring at 3
  bool counter = true;                // search code: the official counter (from ctr_start), or the XorShift byte
  int ctr_start = 0;
  bool new_desc_search = true;        // a newborn keeps the search code instead of the image descriptor
  int img_blur = 4;                   // two-tap passes per axis
  int lmt_iters = 2;                  // 0 = argmax tracking
  bool lmt_official = false;          // LMT merge rule: the official post-copy clear
  bool trk_obj_iso = true;            // no map term in the tracking objective
  bool label_mask = true;             // the argmax window maximum over the own label only
  int surv = 1;                       // survival: 0 map >= thr_track, 1 BM & ISO >= surv_iso_thr, 2 both
  int surv_iso_thr = -10;
  bool birth_mag = false;             // a birth also needs map >= thr_init
};

namespace detail {
template <typename T>
static inline T shift_at(const T *a, int n, int y, int x, int dy, int dx) {
  const int yy = y + dy, xx = x + dx;
  return (yy >= 0 && yy < n && xx >= 0 && xx < n) ? a[(size_t)yy * n + xx] : T(0);
}
// floor(v / 2^k) for signed v, written out so it is floor on every compiler and obviously so
static inline int32_t floor_shr(int32_t v, int k) {
  const int32_t d = int32_t(1) << k;
  return v >= 0 ? v / d : -(((-(int64_t)v) + d - 1) / d);
}
static inline void steps_of(int r, std::vector<std::pair<int, int>> &out) {
  out.clear();
  for (int i = 0; i < r; ++i) { out.push_back({0, -1}); out.push_back({0, 1}); }
  for (int i = 0; i < r; ++i) { out.push_back({-1, 0}); out.push_back({1, 0}); }
}
}  // namespace detail

// ── SHA-256 (self-contained, for the canonical hash) ─────────────────────────────────────
class Sha256 {
 public:
  Sha256() { reset(); }
  void reset() {
    static const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::memcpy(h_, iv, sizeof(h_));
    len_ = 0; fill_ = 0;
  }
  void update(const void *data, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    len_ += n;
    while (n) {
      const size_t take = std::min(n, size_t(64) - fill_);
      std::memcpy(buf_ + fill_, p, take);
      fill_ += take; p += take; n -= take;
      if (fill_ == 64) { block(buf_); fill_ = 0; }
    }
  }
  std::string hex() const {                       // does not disturb the running state
    Sha256 c = *this;
    const uint64_t bits = c.len_ * 8;
    const uint8_t one = 0x80;
    c.update(&one, 1);
    const uint8_t zero = 0;
    while (c.fill_ != 56) c.update(&zero, 1);
    uint8_t be[8];
    for (int i = 0; i < 8; ++i) be[i] = uint8_t(bits >> (56 - 8 * i));
    c.update(be, 8);
    static const char *d = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i)
      for (int b = 0; b < 4; ++b) {
        const uint8_t v = uint8_t(c.h_[i] >> (24 - 8 * b));
        out += d[v >> 4]; out += d[v & 15];
      }
    return out;
  }

 private:
  static uint32_t ror(uint32_t x, int s) { return (x >> s) | (x << (32 - s)); }
  void block(const uint8_t *p) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
             (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
  }
  uint32_t h_[8];
  uint64_t len_ = 0;
  uint8_t buf_[64];
  size_t fill_ = 0;
};

// ── the reference tracker ─────────────────────────────────────────────────────────────────
class Tracker {
 public:
  Tracker(int n, const Config &cfg) : n_(n), nn_((size_t)n * n), cfg_(cfg) {
    for (I32 *p : {&I_, &SRC_, &RSP_, &IDESC_, &DESCL_, &MAP_, &ISO_, &DET_, &MX_, &BASE_, &TRK_, &MXT_, &MXP_,
                   &Y_, &X_, &tmpa_, &tmpb_})
      p->assign(nn_, 0);
    for (U8 *p : {&F_, &DESC_, &Fnext_, &Dnext_, &M_, &M2_, &Mn_, &NEW_, &C_, &ALIVEISO_, &tmpm_, &LC_, &LCn_,
                  &TIN_, &TOUT_, &canon_})
      p->assign(nn_, 0);
    LG_.assign(4 * nn_, 0);
  }

  // One frame: `frame` is n*n row-major uint8 grey; afterwards flags() / descriptors() hold its output.
  void step(const uint8_t *frame);

  const uint8_t *flags() const { return F_.data(); }          // n*n, 0 or 1
  const uint8_t *descriptors() const { return DESC_.data(); } // n*n; meaningful where flags()

  // the canonical bytes of the current frame, appended to `h`
  void canonical_append(Sha256 &h) const {
    h.update(F_.data(), nn_);
    for (size_t i = 0; i < nn_; ++i) canon_[i] = F_[i] ? DESC_[i] : uint8_t(0);
    h.update(canon_.data(), nn_);
  }

 private:
  using I32 = std::vector<int32_t>;
  using U8 = std::vector<uint8_t>;

  // The frame's search code.  The XorShift byte is always drawn; under the counter the code is ctr_code of the
  // incremented counter (the first frame uses ctr_start + 1).
  int search_byte() {
    uint32_t x = rng_;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_ = x;
    if (!cfg_.counter) return int(x & 0xFFu);
    ctr_ = (ctr_ + 1) & 0xFF;
    return int(ctr_code(ctr_));
  }
  bool in_border(int y, int x) const { return y >= BORDER && y < n_ - BORDER && x >= BORDER && x < n_ - BORDER; }

  // `passes` two-tap passes per axis, x first then y; pass p averages with the E (x) / S (y) neighbour when p is
  // even and the W / N neighbour when p is odd; floor each time; zero fill.
  void blur_image(int passes) {
    for (int axis : {1, 0})
      for (int p = 0; p < passes; ++p) {
        const int d = (p % 2 == 0) ? 1 : -1;
        const int dy = axis == 0 ? d : 0, dx = axis == 1 ? d : 0;
        tmpa_ = I_;
        for (int y = 0; y < n_; ++y)
          for (int x = 0; x < n_; ++x) {
            const size_t i = (size_t)y * n_ + x;
            I_[i] = detail::floor_shr(tmpa_[i] + detail::shift_at(tmpa_.data(), n_, y, x, dy, dx), 1);
          }
      }
  }

  // spread `pays` from the members of `m` through radius r
  void dilate(U8 &m, std::vector<I32 *> pays, int r) {
    detail::steps_of(r, steps_);
    for (const auto &st : steps_) {
      tmpm_ = m;
      for (I32 *p : pays) snap_.push_back(*p);
      for (int y = 0; y < n_; ++y)
        for (int x = 0; x < n_; ++x) {
          const size_t i = (size_t)y * n_ + x;
          const bool take = !tmpm_[i] && detail::shift_at(tmpm_.data(), n_, y, x, st.first, st.second);
          if (!take) continue;
          m[i] = 1;
          for (size_t k = 0; k < pays.size(); ++k)
            (*pays[k])[i] = detail::shift_at(snap_[k].data(), n_, y, x, st.first, st.second);
        }
      snap_.clear();
    }
  }

  // the sequential alternating-shift window maximum, zero-filled
  void window_max(const I32 &src, I32 &dst, int r) {
    dst = src;
    detail::steps_of(r, steps_);
    for (const auto &st : steps_) {
      tmpa_ = dst;
      for (int y = 0; y < n_; ++y)
        for (int x = 0; x < n_; ++x) {
          const size_t i = (size_t)y * n_ + x;
          dst[i] = std::max(tmpa_[i], detail::shift_at(tmpa_.data(), n_, y, x, st.first, st.second));
        }
    }
  }

  // like window_max, but a neighbour contributes only when its tag equals mine, otherwise MASK_VALUE
  void masked_max(const I32 &src, const I32 &tag, I32 &dst, int r) {
    dst = src;
    detail::steps_of(r, steps_);
    for (const auto &st : steps_) {
      tmpa_ = dst;
      for (int y = 0; y < n_; ++y)
        for (int x = 0; x < n_; ++x) {
          const size_t i = (size_t)y * n_ + x;
          const bool same = detail::shift_at(tag.data(), n_, y, x, st.first, st.second) == tag[i];
          const int32_t v = same ? detail::shift_at(tmpa_.data(), n_, y, x, st.first, st.second) : MASK_VALUE;
          dst[i] = std::max(tmpa_[i], v);
        }
    }
  }

  // r alternating -1/+1 zero-filled maxima along one axis (0 = y, 1 = x)
  void seq_max(const I32 &src, I32 &dst, int r, int axis) {
    dst = src;
    for (int k = 0; k < r; ++k)
      for (int d : {-1, 1}) {
        tmpb_ = dst;
        const int dy = axis == 0 ? d : 0, dx = axis == 0 ? 0 : d;
        for (int y = 0; y < n_; ++y)
          for (int x = 0; x < n_; ++x) {
            const size_t i = (size_t)y * n_ + x;
            dst[i] = std::max(tmpb_[i], detail::shift_at(tmpb_.data(), n_, y, x, dy, dx));
          }
      }
  }

  // ISO(p) = m(p) - max over the support of m(p + q)
  void iso_map(const I32 &m, I32 &dst) {
    if (cfg_.ring16) {
      for (int j = 0; j < 16; ++j)
        for (int y = 0; y < n_; ++y)
          for (int x = 0; x < n_; ++x) {
            const size_t i = (size_t)y * n_ + x;
            const int32_t v = detail::shift_at(m.data(), n_, y, x, RING16_DY[j], RING16_DX[j]);
            dst[i] = j == 0 ? v : std::max(dst[i], v);
          }
    } else {                                     // the ring at 3: column max shifted by dx +-3, row max by dy +-3
      seq_max(m, Y_, 3, 0);
      seq_max(m, X_, 2, 1);
      bool first = true;
      for (int d : {3, -3})
        for (int band = 0; band < 2; ++band) {
          const int dy = band == 0 ? 0 : d, dx = band == 0 ? d : 0;
          const I32 &s = band == 0 ? Y_ : X_;
          for (int y = 0; y < n_; ++y)
            for (int x = 0; x < n_; ++x) {
              const size_t i = (size_t)y * n_ + x;
              const int32_t v = detail::shift_at(s.data(), n_, y, x, dy, dx);
              dst[i] = first ? v : std::max(dst[i], v);
            }
          first = false;
        }
    }
    for (size_t i = 0; i < nn_; ++i) dst[i] = m[i] - dst[i];
  }

  // Local-maxima tracking on TRK_.  The flags G_d(p) = BM(p) && TRK(p) > TRK(p + src_d) are computed once (strict,
  // zero fill); then `iters` rounds of the sub-steps W, E, N, S, each reading a snapshot of the previous one; in
  // sub-step d a feature at p + src_d enters p iff G_d(p).
  //   clean:    tin = G_d & C(p + src); tout(p) = tin(p - src); C' = (C & !tout) | tin
  //   official: newc = C | tin; C' = newc & !newc(p - src)
  void lmt_track() {
    for (int d = 0; d < 4; ++d)
      for (int y = 0; y < n_; ++y)
        for (int x = 0; x < n_; ++x) {
          const size_t i = (size_t)y * n_ + x;
          LG_[(size_t)d * nn_ + i] =
              (in_border(y, x) &&
               TRK_[i] > detail::shift_at(TRK_.data(), n_, y, x, LMT_SRC_DY[d], LMT_SRC_DX[d])) ? 1 : 0;
        }
    LC_ = F_;
    for (int it = 0; it < cfg_.lmt_iters; ++it)
      for (int d = 0; d < 4; ++d) {
        const int sy = LMT_SRC_DY[d], sx = LMT_SRC_DX[d];
        const uint8_t *G = LG_.data() + (size_t)d * nn_;
        for (int y = 0; y < n_; ++y)
          for (int x = 0; x < n_; ++x) {
            const size_t i = (size_t)y * n_ + x;
            TIN_[i] = (G[i] && detail::shift_at(LC_.data(), n_, y, x, sy, sx)) ? 1 : 0;
          }
        if (!cfg_.lmt_official) {
          for (int y = 0; y < n_; ++y)
            for (int x = 0; x < n_; ++x) {
              const size_t i = (size_t)y * n_ + x;
              const bool tout = detail::shift_at(TIN_.data(), n_, y, x, -sy, -sx);
              LCn_[i] = ((LC_[i] && !tout) || TIN_[i]) ? 1 : 0;
            }
        } else {
          for (size_t i = 0; i < nn_; ++i) TOUT_[i] = (LC_[i] || TIN_[i]) ? 1 : 0;
          for (int y = 0; y < n_; ++y)
            for (int x = 0; x < n_; ++x) {
              const size_t i = (size_t)y * n_ + x;
              LCn_[i] = (TOUT_[i] && !detail::shift_at(TOUT_.data(), n_, y, x, -sy, -sx)) ? 1 : 0;
            }
        }
        LC_.swap(LCn_);
      }
  }

  int n_;
  size_t nn_;
  Config cfg_;
  uint32_t rng_ = XS_SEED;
  int ctr_ = cfg_.ctr_start;
  U8 F_, DESC_, Fnext_, Dnext_, M_, M2_, Mn_, NEW_, C_, ALIVEISO_, tmpm_, LC_, LCn_, TIN_, TOUT_, LG_;
  I32 I_, SRC_, RSP_, IDESC_, DESCL_, MAP_, ISO_, DET_, MX_, BASE_, TRK_, MXT_, MXP_, Y_, X_, tmpa_, tmpb_;
  std::vector<I32> snap_;
  std::vector<std::pair<int, int>> steps_;
  mutable U8 canon_;
};

inline void Tracker::step(const uint8_t *frame) {
  const int n = n_;
  for (size_t i = 0; i < nn_; ++i) I_[i] = int32_t(frame[i]);
  if (cfg_.img_blur) blur_image(cfg_.img_blur);   // before L(I), the response AND IDESC

  // 1. layout: the frame's search code in every non-feature cell, then the patch dilation of DESC
  const int s = search_byte();
  for (size_t i = 0; i < nn_; ++i) DESCL_[i] = F_[i] ? int32_t(DESC_[i]) : int32_t(s);
  M_ = F_;
  dilate(M_, {&DESCL_}, LAYOUT_R);

  // 2. response and the image descriptor (always off the image)
  if (cfg_.resp_li)
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const size_t i = (size_t)y * n + x;
        int32_t v = 4 * I_[i];
        for (int j = 0; j < 4; ++j) v -= detail::shift_at(I_.data(), n, y, x, RING4_DY[j], RING4_DX[j]);
        SRC_[i] = v;
      }
  std::fill(RSP_.begin(), RSP_.end(), 0);
  std::fill(IDESC_.begin(), IDESC_.end(), 0);
  for (int k = 0; k < 8; ++k)
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const size_t i = (size_t)y * n + x;
        const int32_t diff_i = I_[i] - detail::shift_at(I_.data(), n, y, x, OFF_DY[k], OFF_DX[k]);
        if (diff_i >= 0) IDESC_[i] |= int32_t(1) << k;
        const int32_t diff =
            cfg_.resp_li ? SRC_[i] - detail::shift_at(SRC_.data(), n, y, x, OFF_DY[k], OFF_DX[k]) : diff_i;
        RSP_[i] += ((DESCL_[i] >> k) & 1) ? diff : -diff;
      }
  for (size_t i = 0; i < nn_; ++i) MAP_[i] = detail::floor_shr(RSP_[i], cfg_.resp_li ? 2 : 0);
  iso_map(MAP_, ISO_);                            // on the unmasked map

  // 3. birth: the 5x5 maximum of the masked map, outside the layout patches grown by excl_r, isolated
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x) {
      const size_t i = (size_t)y * n + x;
      DET_[i] = in_border(y, x) ? MAP_[i] : MASK_VALUE;
    }
  window_max(DET_, MX_, NMS_R);
  M2_ = M_;
  dilate(M2_, {}, cfg_.excl_r);
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x) {
      const size_t i = (size_t)y * n + x;
      NEW_[i] = (!M2_[i] && in_border(y, x) && DET_[i] == MX_[i] && (!cfg_.birth_mag || DET_[i] >= cfg_.thr_init) &&
                 ISO_[i] >= cfg_.iso_init) ? 1 : 0;
    }

  // 4. tracking on TRK = BASE (or 0, trk_obj_iso) + hyst at the feature + WEIGHT * ISO; survival at the new cell
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x) {
      const size_t i = (size_t)y * n + x;
      BASE_[i] = in_border(y, x) ? MAP_[i] : MASK_VALUE;
      TRK_[i] = cfg_.trk_obj_iso ? (in_border(y, x) ? 0 : MASK_VALUE) : BASE_[i];
      if (F_[i]) TRK_[i] += cfg_.hyst;
      TRK_[i] += WEIGHT * ISO_[i];
      ALIVEISO_[i] = (in_border(y, x) && ISO_[i] >= cfg_.surv_iso_thr) ? 1 : 0;
    }
  auto survives = [&](size_t i) {
    const bool map_ok = BASE_[i] >= cfg_.thr_track;
    return cfg_.surv == 0 ? map_ok : (cfg_.surv == 1 ? ALIVEISO_[i] != 0 : map_ok && ALIVEISO_[i] != 0);
  };
  if (cfg_.lmt_iters > 0) {
    lmt_track();
    for (size_t i = 0; i < nn_; ++i) C_[i] = (LC_[i] && survives(i)) ? 1 : 0;
  } else {
    if (cfg_.label_mask) masked_max(TRK_, DESCL_, MXT_, NMS_R);
    else window_max(TRK_, MXT_, NMS_R);
    for (size_t i = 0; i < nn_; ++i) MXP_[i] = F_[i] ? MXT_[i] : 0;
    Mn_ = F_;
    dilate(Mn_, {&MXP_}, NMS_R);
    for (size_t i = 0; i < nn_; ++i) C_[i] = (Mn_[i] && TRK_[i] == MXP_[i] && survives(i)) ? 1 : 0;
  }

  // 5. commit: the newborn takes the image descriptor unless new_desc_search (then DESCL, the search code)
  for (size_t i = 0; i < nn_; ++i) {
    Fnext_[i] = (C_[i] || NEW_[i]) ? 1 : 0;
    Dnext_[i] = uint8_t(((NEW_[i] && !cfg_.new_desc_search) ? IDESC_[i] : DESCL_[i]) & 0xFF);
  }
  F_.swap(Fnext_);
  DESC_.swap(Dnext_);
}

}  // namespace descriptor_in_pixel::ref
