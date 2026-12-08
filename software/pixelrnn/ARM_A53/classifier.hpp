#pragma once
// PixelRNN classifier (the decoder after the encoder) on the CPU: the 64 x 64 int8 encoder output -> 4 logits.
// Moved unchanged from examples/baselines/cpu.hpp (baseline::classify), which now includes it from here (the
// superseded int16 baseline uses the same function).
// Not in the reported timed interval: the reported PixelRNN unit is the encoder only (`pixelrnn-opt-q-encoder`,
// as on Cereals); the apps without `-encoder` time encoder + classifier.
//
// decoder.f32 layout d: d[0] its sign flips the input, d[1] scale, d[2] shift, d[3] mean, d[4] variance, d[5] offset,
// d[6] the binary threshold (only checked to lie in (0, 1) by the apps), d[7 .. 7 + 4 * 4096) the 4 x 4096 linear
// weights, then 4 biases. z = tanh((out * sign - mean) / sqrt(variance + 1e-5) * scale + shift) - offset;
// logit c = bias c + sum_i w[c][i] z[i], accumulated in double.
#include <array>
#include <cmath>
#include <cstdint>

namespace pixelrnn_opt {

inline std::array<float,4> classify(const int8_t *out, const float *d) {
    std::array<float,4096> z;
    for (int i=0;i<4096;++i)
        z[i]=std::tanh((out[i]*(d[0]<0 ? -1:1)-d[3])/std::sqrt(d[4]+1e-5f)*d[1]+d[2])-d[5];
    std::array<float,4> result;
    for (int c=0;c<4;++c) {
        double acc=d[7+4*4096+c];
        for (int i=0;i<4096;++i) acc+=double(d[7+c*4096+i])*z[i];
        result[c]=acc;
    }
    return result;
}

}  // namespace pixelrnn_opt
