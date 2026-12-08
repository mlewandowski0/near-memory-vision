#pragma once
// PixelRNN encoder on the Cortex-A53, bit-sliced: the measured A53 baseline (app pixelrnn-opt-q-encoder, app.cpp).
// Read this file first, then bitslice.hpp (the counting it relies on); app.cpp is only the harness around it.
//
// Contract (../reference/README.md): 16 sign-quantised 64 x 64 frames -> a 16-channel binary 5 x 5 CNN, 4 x 4
// max-pool and threshold into the 64 x 64 mosaic -> the rnn_1_qt recurrence with h = +1 at the start -> output
// conv18(mosaic) + conv19(h) of frame 15, int8 64 x 64. Weights must be exactly +-1 (the constructor checks). The
// outputs equal the NumPy reference and the direct int16 C++ reference (examples/baselines/cpu.hpp,
// baseline::PixelRNN) bit for bit; app.cpp checks both on every frame before timing.
//
// Representation. An image row is one 64-bit word per indicator plane, lane x = pixel x. Every sum is a population
// count of such planes, computed bit-sliced (bitslice::count: a carry-save adder tree, so 64 pixels per bitwise
// instruction, or 128 with two rows per NEON / SSE register in EncoderT<bitslice::u64x2>). The counts are exact
// integers (bitslice.hpp says why); nothing is rounded anywhere, so the result is exact by construction.
//
// CNN (the bulk of the work; the mosaic needs only conv > 0). sign() of a float is -1, 0 or +1 (the diagnostic
// bundle has 24 % zeros), so a tap value is x = u - d with u = [x > 0], d = [x < 0], and u + ~d = x + 1 in {0, 1, 2}.
// Outside the image u = 0 and ~d = 1, i.e. x = 0: the zero padding is exact. Per output pixel:
//  - shared by all 16 channels: n = sum over the 25 taps of (u + ~d) = Box + 25, Box the 5 x 5 sum of x
//    (50 one-bit planes, n <= 50: 6 bits);
//  - per channel c, only its minority-sign taps M (|M| = m <= 12; s = the minority weight, +1 or -1): with
//    C' = sum over M of (u + ~d) + (12 - m) (12 - m constant ones planes pad every channel to 24 planes, C' <= 24),
//    sum over M of x = C' - 12, so conv = s (2 (C' - 12) - Box) = s (2 C' - n + 1). Hence
//      s = -1 (sigma_[c] = false): conv > 0  <=>  2 C' <= n - 2  <=>  C' <  n >> 1
//      s = +1 (sigma_[c] = true):  conv > 0  <=>  2 C' >= n      <=>  C' >= (n + 1) >> 1
//    a 5-bit comparison per channel instead of a 25-term signed sum. (The array program's box-sum / minority-tap
//    trick, for a ternary input.)
//  - pool and threshold: the threshold lies in (0, 1) and conv is an integer, so the pooled ReLU exceeds it iff
//    some conv in the 4 x 4 block is > 0: the OR of "conv > 0" over the block (mx > 0 in baseline::PixelRNN).
//  Loop order: n and its two thresholds for every row first; then channel by channel down the rows, the channel's
//  12 tap pointers advancing with the row (u and ~d of a tap adjacent: one LDP), the pool kept in a register.
//  A53 code (GCC 13, -mcpu=cortex-a53): about 175 instructions per channel and 64-pixel row, 163 per two rows with
//  128-bit registers; 354 per row for the shared 50-plane count.
// Recurrence (mosaic and h are +-1 inside the image, 0 outside). For a +-1 image and +-1 weights w, a tap "agrees"
// when the pixel is in the image and equals w; with A the agreeing taps and V the in-image taps (V(y, x) = rows in
// range x columns in range), the correlation is s = A - (V - A) = 2 A - V. So
//  - gate: s16(mosaic) + s17(h) >= 0  <=>  A17(h) >= V - A16(mosaic) = T  (0 <= T <= 25), and h' = h * gate,
//    i.e. h' = h XNOR [gate = +1] on the sign bits;
//  - output: s18(mosaic) + s19(h) = 2 (A18 + A19 - V), from the old h, in [-50, 50].
// Threads. The CNN, T (from A16) and A18 do not depend on h: phase 1 runs them frame-parallel (OpenMP over the 16
// frames, no barrier). Phase 2 is the recurrence, image rows split over the threads, one barrier per frame. One
// parallel region per sequence.
#include "bitslice.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace pixelrnn_opt {

// u = [v > 0], d = [v < 0] for one 64-float row (lane x = v[x]; -0.0 and +0.0 give neither): the sign quantisation.
inline void pack_row_scalar(const float* v, uint64_t& u, uint64_t& d) {
    u = 0; d = 0;
    for (int x = 0; x < 64; ++x) { u |= uint64_t(v[x] > 0) << x; d |= uint64_t(v[x] < 0) << x; }
}
// The same with NEON (aarch64: compare masks ANDed with lane weights 1 << x, then a horizontal add, which is an OR
// because the bits are disjoint) or SSE2 (movemask); bit-identical to pack_row_scalar.
inline void pack_row(const float* v, uint64_t& u, uint64_t& d) {
#if defined(__aarch64__)
    uint32_t half_u[2], half_d[2];
    for (int h = 0; h < 2; ++h) {
        uint32x4_t au = vdupq_n_u32(0), ad = vdupq_n_u32(0);
        for (int i = 0; i < 8; ++i) {
            const float32x4_t x = vld1q_f32(v + 32 * h + 4 * i);
            const uint32_t s = 4 * i;
            const uint32_t wv[4] = {1u << s, 2u << s, 4u << s, 8u << s};
            const uint32x4_t w = vld1q_u32(wv);
            au = vorrq_u32(au, vandq_u32(vcgtzq_f32(x), w));
            ad = vorrq_u32(ad, vandq_u32(vcltzq_f32(x), w));
        }
        half_u[h] = vaddvq_u32(au); half_d[h] = vaddvq_u32(ad);   // disjoint bits: the sum is the OR
    }
    u = uint64_t(half_u[0]) | uint64_t(half_u[1]) << 32;
    d = uint64_t(half_d[0]) | uint64_t(half_d[1]) << 32;
#elif defined(__SSE2__)
    u = 0; d = 0;
    const __m128 z = _mm_setzero_ps();
    for (int i = 0; i < 16; ++i) {
        const __m128 x = _mm_loadu_ps(v + 4 * i);
        u |= uint64_t(_mm_movemask_ps(_mm_cmpgt_ps(x, z))) << (4 * i);
        d |= uint64_t(_mm_movemask_ps(_mm_cmplt_ps(x, z))) << (4 * i);
    }
#else
    pack_row_scalar(v, u, d);
#endif
}

// The encoder for one word type W: uint64_t (one image row per word) or bitslice::u64x2 (two rows per register).
// Construct once per weight set; sequence() is the timed unit; the diagnostics accessors serve app.cpp's checks.
template<class W> class EncoderT {
    using L = bitslice::Word<W>;
    static constexpr int R = L::R;
    static constexpr int P = 72;          // padded rows per table plane: index y + 2 for image row y
    // CNN table: for shift kx (0..4; 5 = the constant pair) and padded row p, U = u shifted by kx - 2 and
    // N = ~d shifted (1 off the image), and the pair (ones, zero) at kx = 5. One row: U and N adjacent (one LDP);
    // two rows: per (kind, kx) a plane of consecutive rows (one 128-bit load per kind).
    static constexpr int KN = R == 1 ? 1 : 6 * P;      // N relative to U
    static constexpr int RS = R == 1 ? 2 : 1;          // words per padded row in one (kind, kx) plane
    static constexpr int TABLE = 12 * P;
    static constexpr int ci(int kx, int p) { return R == 1 ? (kx * P + p) * 2 : kx * P + p; }   // U of (kx, p)
    enum { AU = 0, AD = 5, AKINDS = 10 };              // agreement tables: x = +1, x = -1 (in range), [kind][p]

 public:
    // Checks the weights, and precomputes per channel the table offsets of its minority taps (conv_tap_) and its
    // sigma_, per recurrent kernel k = 16..19 the table offset of each tap's agreement plane (agree_off_), and the
    // in-image tap counts V as bit planes (vpl_) and bytes (vbytes_).
    EncoderT(const int8_t* weights, int threads, bool diagnostics = false): threads_(threads), diag_(diagnostics) {
        for (int i = 0; i < 500; ++i)
            if (weights[i] != 1 && weights[i] != -1) throw std::invalid_argument("pixelrnn_opt: weights must be +-1");
        for (int c = 0; c < 16; ++c) {
            const int8_t* w = weights + 25 * c;
            int neg = 0;
            for (int t = 0; t < 25; ++t) neg += w[t] < 0;
            sigma_[c] = neg > 12;                   // minority = the + taps
            const int8_t minority = sigma_[c] ? 1 : -1;
            int i = 0;
            for (int t = 0; t < 25; ++t)
                if (w[t] == minority) conv_tap_[c][i++] = uint16_t(ci(t % 5, t / 5));
            while (i < 12) conv_tap_[c][i++] = uint16_t(ci(5, 0));   // 12 - m constant (ones, zero) pairs
        }
        for (int k = 0; k < 4; ++k)
            for (int t = 0; t < 25; ++t)
                agree_off_[k][t] = uint16_t(((weights[25 * (16 + k) + t] > 0 ? AU : AD) + t % 5) * P + t / 5);
        auto in_range = [](int i) { int v = 0; for (int k = 0; k < 5; ++k) v += i + k - 2 >= 0 && i + k - 2 < 64; return v; };
        vpl_.assign(5 * P, 0); vbytes_.resize(4096);
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x) {
                const int v = in_range(y) * in_range(x);
                vbytes_[y * 64 + x] = uint8_t(v);
                for (int j = 0; j < 5; ++j) vpl_[j * P + y] |= uint64_t((v >> j) & 1) << x;
            }
        for (int kx = 0; kx < 5; ++kx) colmask_[kx] = bitslice::shift(~uint64_t(0), kx - 2);
        t0_.assign(16 * 5 * P, 0); a18_.assign(16 * 5 * P, 0);
        for (auto& h : h_) h.assign(P, 0);
        out_.resize(4096);
        if (diag_) {
            dconv_.assign(16 * 16 * 5 * P, 0); dn_.assign(16 * 6 * P, 0); dmos_.assign(16 * 64, 0);
            dout_.assign(16 * 4096, 0); dhid_.assign(16 * 64, 0);
        }
    }

    // One sequence: 16 frames x 4096 floats -> output() (frame 15). every_output: also the output of frames 0..14
    // (diagnostics; implied by diagnostics = true).
    void sequence(const float* frames, bool every_output = false) {
        const bool all = every_output || diag_;
        for (int p = 0; p < P; ++p) { h_[0][p] = p >= 2 && p < 66 ? ~uint64_t(0) : 0; h_[1][p] = 0; }
        #pragma omp parallel num_threads(threads_) if(threads_ > 1)
        {
            alignas(64) uint64_t tab[TABLE];
            #pragma omp for schedule(static)
            for (int f = 0; f < 16; ++f) cnn(f, frames + f * 4096, tab, all || f == 15);
            const int nt = omp_get_num_threads(), t = omp_get_thread_num();
            const int r0 = 2 * (32 * t / nt), r1 = 2 * (32 * (t + 1) / nt);
            for (int f = 0; f < 16; ++f) {
                recur(f, r0, r1, f & 1, tab, all || f == 15);
                #pragma omp barrier
            }
        }
    }
    const int8_t* output() const { return out_.data(); }

    // Diagnostics (diagnostics = true), frame f, in baseline::PixelRNN's layouts (examples/baselines/cpu.hpp).
    void conv(int f, int16_t* dst) const {      // 16 x 64 x 64: conv = sigma (2 C' - n + 1)
        for (int c = 0; c < 16; ++c)
            for (int y = 0; y < 64; ++y) {
                uint8_t cc[64], nn[64]; uint64_t pc[5], pn[6];
                for (int j = 0; j < 5; ++j) pc[j] = dconv_[((f * 16 + c) * 5 + j) * P + y];
                for (int j = 0; j < 6; ++j) pn[j] = dn_[(f * 6 + j) * P + y];
                bitslice::unpack_row<5>(pc, cc); bitslice::unpack_row<6>(pn, nn);
                for (int x = 0; x < 64; ++x) {
                    const int v = 2 * cc[x] - nn[x] + 1;
                    dst[c * 4096 + y * 64 + x] = int16_t(sigma_[c] ? v : -v);
                }
            }
    }
    void mosaic(int f, int8_t* dst) const { rows_to_signs(&dmos_[f * 64], dst); }
    void hidden(int f, int8_t* dst) const { rows_to_signs(&dhid_[f * 64], dst); }   // after frame f's update
    const int8_t* output(int f) const { return &dout_[f * 4096]; }

 private:
    static void rows_to_signs(const uint64_t* rows, int8_t* dst) {
        for (int i = 0; i < 4096; ++i) dst[i] = (rows[i / 64] >> (i % 64)) & 1 ? 1 : -1;
    }
    // Agreement tables of a +-1 image (bit = +1), padded rows p in [p0, p1): AU = x(y + ky - 2, x + kx - 2) = +1,
    // AD = in range and -1.
    void agree_tables(const uint64_t* rows_padded, uint64_t* tab, int p0, int p1) const {
        for (int p = p0; p < p1; ++p) {
            const bool valid = p >= 2 && p < 66;
            const uint64_t r = rows_padded[p], vm = valid ? ~uint64_t(0) : 0;
            for (int kx = 0; kx < 5; ++kx) {
                const uint64_t s = bitslice::shift(r, kx - 2);
                tab[(AU + kx) * P + p] = s;
                tab[(AD + kx) * P + p] = colmask_[kx] & vm & ~s;
            }
        }
    }
    // a = A_k at image row(s) y: the 25 agreement planes of recurrent kernel 16 + k, counted (A <= 25: 5 bits).
    inline void agree(const uint64_t* tab, int k, int y, W* a) const {
        W in[25];
#pragma GCC unroll 25
        for (int t = 0; t < 25; ++t) in[t] = L::load(tab + agree_off_[k][t] + y);
        bitslice::count<25, 5>(in, a);
    }

    // Phase 1, frame f (one thread): sign-pack the frame into the u / ~d table, count n per row, then per channel
    // the C' comparisons and the 4 x 4 OR pool into the 64 x 64 mosaic (channel c in block row c % 4, block column
    // c / 4), then T = V - A16(mosaic) and, when the output is needed, A18(mosaic). All exact integer bit-plane
    // arithmetic.
    void cnn(int f, const float* frame, uint64_t* tab, bool emit) {
        uint64_t u[64], d[64];
        for (int y = 0; y < 64; ++y) pack_row(frame + 64 * y, u[y], d[y]);
        for (int p = 0; p < P; ++p) {
            const bool valid = p >= 2 && p < 66;
            const uint64_t uu = valid ? u[p - 2] : 0, dd = valid ? d[p - 2] : 0;
            for (int kx = 0; kx < 5; ++kx) {
                tab[ci(kx, p)] = bitslice::shift(uu, kx - 2);
                tab[ci(kx, p) + KN] = ~bitslice::shift(dd, kx - 2);
            }
            tab[ci(5, p)] = ~uint64_t(0); tab[ci(5, p) + KN] = 0;
        }
        // Shared by the channels, per row: n (50 planes), thresholds n >> 1 and (n + 1) >> 1.
        W thr[2][64 / R][5];
        for (int y = 0, r = 0; y < 64; y += R, ++r) {
            W in[50], n[6];
#pragma GCC unroll 25
            for (int t = 0; t < 25; ++t) {
                const uint64_t* q = tab + ci(t % 5, t / 5) + y * RS;
                in[2 * t] = L::load(q); in[2 * t + 1] = L::load(q + KN);
            }
            bitslice::count<50, 6>(in, n);
            W carry = n[0];
            for (int j = 0; j < 5; ++j) { thr[0][r][j] = n[j + 1]; thr[1][r][j] = n[j + 1] ^ carry; carry &= n[j + 1]; }
            if (diag_) for (int j = 0; j < 6; ++j) L::store(&dn_[(f * 6 + j) * P + y], n[j]);
        }
        // Per channel, down the rows: its 12 tap pointers advance with the row (24 planes: u and ~d of each).
        uint64_t mos[P] = {};
        for (int c = 0; c < 16; ++c) {
            const uint64_t* q[12];
            for (int i = 0; i < 12; ++i) q[i] = tab + conv_tap_[c][i];
            const W (*th)[5] = thr[sigma_[c]];
            const W flip = sigma_[c] ? L::ones() : W{};
            W acc{};
            for (int y = 0, r = 0; y < 64; y += R, ++r) {
                W in[24], cnt[5];
#pragma GCC unroll 12
                for (int i = 0; i < 12; ++i) { in[2 * i] = L::load(q[i]); in[2 * i + 1] = L::load(q[i] + KN); q[i] += R * RS; }
                bitslice::count<24, 5>(in, cnt);
                acc |= bitslice::less<5>(cnt, th[r]) ^ flip;       // conv > 0
                if (diag_) for (int j = 0; j < 5; ++j) L::store(&dconv_[((f * 16 + c) * 5 + j) * P + y], cnt[j]);
                if ((y + R) % 4 == 0) {          // a 4-row block is complete: pool, place in the mosaic
                    uint64_t v = L::fold(acc);
                    acc = W{};
                    v |= v >> 1; v |= v >> 2; v &= 0x1111111111111111ull;   // bit 4 px = OR of the 4 x 4 block
                    v = (v | v >> 3) & 0x0303030303030303ull;
                    v = (v | v >> 6) & 0x000F000F000F000Full;
                    v = (v | v >> 12) & 0x000000FF000000FFull;
                    v = (v | v >> 24) & 0xFFFFull;
                    mos[2 + (c % 4) * 16 + y / 4] |= v << ((c / 4) * 16);
                }
            }
        }
        if (diag_) std::memcpy(&dmos_[f * 64], mos + 2, 64 * 8);
        agree_tables(mos, tab, 0, P);        // reuses the CNN table space
        for (int y = 0; y < 64; y += R) {
            W a[5], v[5], t[5];
            agree(tab, 0, y, a);
            for (int j = 0; j < 5; ++j) v[j] = L::load(&vpl_[j * P + y]);
            bitslice::sub<5>(v, a, t);
            for (int j = 0; j < 5; ++j) L::store(&t0_[(f * 5 + j) * P + y], t[j]);
            if (emit) {
                agree(tab, 2, y, a);
                for (int j = 0; j < 5; ++j) L::store(&a18_[(f * 5 + j) * P + y], a[j]);
            }
        }
    }

    // Phase 2, frame f, image rows [r0, r1) (each thread its own rows): gate = [A17(h) >= T], h' = h XNOR gate from
    // h_[cur] into h_[cur ^ 1] (ping-pong, so rows of other threads still read the old h); if emit, the output
    // 2 (A18 + A19(h) - V) from the old h, as int8.
    void recur(int f, int r0, int r1, int cur, uint64_t* tab, bool emit) {
        const uint64_t* h = h_[cur].data();
        uint64_t* hn = h_[cur ^ 1].data();
        agree_tables(h, tab, r0, std::min(P, r1 + 4 + R));
        for (int y = r0; y < r1; y += R) {
            W a[5], t[5];
            agree(tab, 1, y, a);
            for (int j = 0; j < 5; ++j) t[j] = L::load(&t0_[(f * 5 + j) * P + y]);
            const W gate = ~bitslice::less<5>(a, t);
            const W hnew = ~(L::load(h + 2 + y) ^ gate);
            L::store(hn + 2 + y, hnew);
            if (diag_) for (int r = 0; r < R; ++r) dhid_[f * 64 + y + r] = L::lane(hnew, r);
            if (emit) {
                W b[5], s[6];
                agree(tab, 3, y, a);
                for (int j = 0; j < 5; ++j) b[j] = L::load(&a18_[(f * 5 + j) * P + y]);
                bitslice::add<5>(a, b, s);
                int8_t* dst = diag_ ? &dout_[f * 4096] : out_.data();
                for (int r = 0; r < R; ++r) {
                    uint64_t pl[6]; uint8_t sv[64];
                    for (int j = 0; j < 6; ++j) pl[j] = L::lane(s[j], r);
                    bitslice::unpack_row<6>(pl, sv);
                    const uint8_t* vb = &vbytes_[(y + r) * 64];
                    int8_t* o = dst + (y + r) * 64;
                    for (int x = 0; x < 64; ++x) o[x] = int8_t(2 * (int(sv[x]) - int(vb[x])));
                }
                if (diag_ && f == 15) std::memcpy(out_.data() + y * 64, dst + y * 64, R * 64);
            }
        }
    }

    int threads_;
    bool diag_;
    bool sigma_[16];
    uint16_t conv_tap_[16][12];   // per channel: the table offsets of its minority taps, then constant pairs
    uint16_t agree_off_[4][25];
    uint64_t colmask_[5];
    std::vector<uint64_t> vpl_;
    std::vector<uint8_t> vbytes_;
    std::vector<uint64_t> t0_, a18_;
    std::array<std::vector<uint64_t>, 2> h_;
    std::vector<int8_t> out_;
    std::vector<uint64_t> dconv_, dn_, dmos_, dhid_;
    std::vector<int8_t> dout_;
};

using Encoder = EncoderT<uint64_t>;          // one row per 64-bit word (integer pipes)
using Encoder2 = EncoderT<bitslice::u64x2>;  // two rows per 128-bit NEON / SSE register

}  // namespace pixelrnn_opt
