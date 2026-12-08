#pragma once
// PixelRNN classifier (the decoder after the encoder) on the Arm Cortex-A53, fast form. It computes exactly what
// classifier.hpp's classify computes, bit for bit, on every input; classify stays the reference. Used by the
// time-to-decision model of the documentation (the same decoder after the A53 encoder and after the array encoder);
// timed and checked by tools/pixelrnn_scaling/decoder_fast.cpp. Read classifier.hpp first (formula, layout of d).
//
// Function (classifier.hpp). For the encoder output out[0 .. L) (int8; L = 4096 for the 64 x 64 model, L = N^2 in
// the scaling study) and decoder.f32 d (d[0] sign, d[1] scale, d[2] shift, d[3] mean, d[4] variance, d[5] offset,
// d[6] threshold, d[7 .. 7 + 4L) the 4 x L weights w[c][i], then 4 biases b[c]):
//   z[i] = tanh((out[i] * sign - mean) / sqrt(variance + 1e-5) * scale + shift) - offset        (float)
//   logit c = b[c] + sum_{i = 0 .. L-1} w[c][i] * z[i], accumulated in double in that order, then rounded to float.
//
// Why it is faster than classify (which spends almost all of its time in 4,096 tanh, sqrt and divisions):
// 1. z[i] depends on out[i] only through its value, an int8: there are 256 possible z. The constructor evaluates the
//    reference's float expression once per value, a 256-entry table (model load, like the encoder's weight
//    preparation; timed separately as "fast_setup"). Per sequence there is no transcendental left: one table look-up
//    per latent value.
// 2. The dot products are two multiply-add chains per pass over the latent (classes 0, 1, then 2, 3), eight latent
//    values per block, their loads written before their multiply-adds, so that the in-order A53 has independent work
//    while each chain waits for its previous addition. With threads, each thread owns whole classes (2 threads: a
//    pair each; 4 threads: one class each); the terms of one class are never split.
// Considered and not used: grouping the terms by latent value (logit c = b[c] + sum_v z_v W_c[v], W_c[v] = the sum
// of the weights whose out[i] = v) still needs one addition per class and latent value to form W_c[v], so it saves no
// arithmetic, and it changes the rounding. Converting the weights to double at model load would remove one conversion
// per term but double the weight traffic, which is expected to bound the large latents (4 MB of float weights at
// 512^2, beyond the A53's 1 MB L2); not measured.
//
// Exactness (bit-identical logits to classify, for any latent, any finite decoder parameters, any thread count):
// - z: the table holds the reference's own expression, written identically below, evaluated in float and stored in
//   a double (exact). Equal bits are not a language guarantee (the compiler may contract a * b + c into one fused
//   operation, and GCC does so for C++ on AArch64, in this expression too), so `decoder_fast check` compares every
//   table entry with classify itself (one-hot weights make a logit equal to z(v)) for each build.
// - Products: double(w) * double(z) of two floats is exact in double (24 + 24 significant bits <= 53; the exponents of
//   float products lie well inside double's normal range). So acc + w * z gives the same double whether or not the
//   compiler fuses the multiply and the add: there is no product rounding to differ.
// - Sums: each class is accumulated in double starting from double(b[c]), adding the terms in the order i = 0 .. L-1,
//   one rounding per addition, as in classify; then the same double -> float conversion. Only whole classes are
//   interleaved or moved to another thread.
// Checked (tools/pixelrnn_scaling/decoder_fast.cpp): every sequence of the evaluation bundles, random latents and
// parameters, inputs whose float logits depend on the summation order (a reordered sum fails them), L = 64^2 to
// 512^2, 1, 2 and 4 threads: identical bits on x86 and under qemu-aarch64 (build/pixelrnn_decoder_fast/); on the
// KV260 by tools/pixelrnn_scaling/decoder_fast_board.sh.
#include <array>
#include <cmath>
#include <cstdint>

namespace pixelrnn_opt {

class FastClassifier {
public:
    // d: the decoder parameters for a latent of `latent` values (7 + 4 * latent + 4 floats), kept by pointer (not
    // copied): d must outlive the classifier. Builds the z table (256 tanh).
    explicit FastClassifier(const float *d, int latent = 4096) : d_(d), latent_(latent) {
        for (int v = -128; v <= 127; ++v) {
            // The reference's expression for out[i] = v, verbatim (classifier.hpp).
            const float z = std::tanh((v*(d[0]<0 ? -1:1)-d[3])/std::sqrt(d[4]+1e-5f)*d[1]+d[2])-d[5];
            table_[v + 128] = z;
        }
    }

    // z for an encoder output value v (the table entry; used by the checks).
    double z(int8_t v) const { return table_[v + 128]; }

    // The four logits of one latent out[0 .. latent). threads >= 4: one class per thread; 2 or 3: two pairs of
    // classes on two threads; 1: both pairs on the calling thread. Same bits in every case.
    std::array<float, 4> operator()(const int8_t *out, int threads = 1) const {
        std::array<double, 4> acc;
        if (threads >= 4) {
            #pragma omp parallel for num_threads(4) schedule(static)
            for (int c = 0; c < 4; ++c) accumulate<1>(out, c, &acc[c]);
        } else if (threads >= 2) {
            #pragma omp parallel for num_threads(2) schedule(static)
            for (int pair = 0; pair < 2; ++pair) accumulate<2>(out, 2 * pair, &acc[2 * pair]);
        } else {
            accumulate<2>(out, 0, &acc[0]);
            accumulate<2>(out, 2, &acc[2]);
        }
        std::array<float, 4> logits;
        for (int c = 0; c < 4; ++c) logits[c] = acc[c];
        return logits;
    }

private:
    // acc[k] = b[c0 + k] + sum_i w[c0 + k][i] * z(out[i]) for k < K, each class in the reference's order. Blocks of
    // eight latent values: first the 8 table look-ups and the 8K weights (converted to double, exact), then the 8K
    // multiply-adds, chain k in order i, i + 1, ... The K chains are independent, so they interleave. K = 1 or 2
    // (K = 4 in one loop exceeds the 32 FP registers for a block of 8, and GCC then vectorises it with lane inserts).
    template <int K> void accumulate(const int8_t *out, int c0, double *acc) const {
        constexpr int block = 8;
        const int L = latent_;
        const double *zt = table_.data() + 128;                 // zt[v] = z(v), v = -128 .. 127
        const float *w[K];
        double a[K];
        for (int k = 0; k < K; ++k) { w[k] = d_ + 7 + (c0 + k) * L; a[k] = d_[7 + 4 * L + c0 + k]; }
        int i = 0;
        for (; i + block <= L; i += block) {
            double zb[block], wb[K][block];
            for (int j = 0; j < block; ++j) zb[j] = zt[out[i + j]];
            for (int k = 0; k < K; ++k)
                for (int j = 0; j < block; ++j) wb[k][j] = w[k][i + j];
            for (int j = 0; j < block; ++j)
                for (int k = 0; k < K; ++k) a[k] += wb[k][j] * zb[j];
        }
        for (; i < L; ++i)                                      // the tail when L is not a multiple of 8
            for (int k = 0; k < K; ++k) a[k] += double(w[k][i]) * zt[out[i]];
        for (int k = 0; k < K; ++k) acc[k] = a[k];
    }

    const float *d_;
    int latent_;
    std::array<double, 256> table_;                             // z(v) at v + 128, float values held as double
};

}  // namespace pixelrnn_opt
