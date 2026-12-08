#pragma once
// Direct application algorithms. No ISA, driver, or simulator dependencies.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "../../software/pixelrnn/ARM_A53/classifier.hpp"

namespace baseline {
struct PixelRNN {
    std::array<int8_t, 500> weights;
    std::array<int16_t, 68 * 68> input{}, old{}, mosaic_pad{};
    std::array<int8_t, 4096> hidden{}, mosaic{}, output{};
    std::array<int16_t, 16 * 4096> conv{};
    int threads;
    PixelRNN(const int8_t *w, int t) : threads(t) {
        std::copy_n(w, 500, weights.begin()); reset();
    }
    void reset() { hidden.fill(1); }
    static void pad(const int8_t *src, int16_t *dst) {
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x) dst[(y+2)*68+x+2] = src[y*64+x];
    }
    static void correlate(const int16_t *p, const int8_t *w, int16_t *dst) {
        std::fill_n(dst, 4096, 0);
        // Unit-stride vector loops; exact sums are bounded by +/-25.
        for (int ky = 0; ky < 5; ++ky)
            for (int kx = 0; kx < 5; ++kx) {
                const int16_t weight = w[ky*5+kx];
                for (int y = 0; y < 64; ++y) {
                    const auto *row = p + (y+ky)*68+kx;
                    auto *out = dst + y*64;
                    #pragma omp simd
                    for (int x = 0; x < 64; ++x) out[x] += row[x]*weight;
                }
            }
    }
    void frame(const float *values, bool emit) {
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x) {
                float v = values[y*64+x];
                input[(y+2)*68+x+2] = (v>0)-(v<0);
            }
        #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
        for (int c = 0; c < 16; ++c) {
            correlate(input.data(), weights.data()+c*25, conv.data()+c*4096);
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x) {
                    int mx = 0;
                    for (int dy = 0; dy < 4; ++dy)
                        for (int dx = 0; dx < 4; ++dx)
                            mx = std::max(mx, int(conv[c*4096+(4*y+dy)*64+4*x+dx]));
                    // Exported threshold is strictly between 0 and 1.
                    mosaic[((c%4)*16+y)*64+(c/4)*16+x] = mx > 0 ? 1 : -1;
                }
        }
        pad(hidden.data(), old.data()); pad(mosaic.data(), mosaic_pad.data());
        std::array<std::array<int16_t,4096>,4> sums{};
        #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
        for (int c = 0; c < (emit ? 4 : 2); ++c)
            correlate(c%2 ? old.data() : mosaic_pad.data(), weights.data()+(16+c)*25, sums[c].data());
        #pragma omp simd
        for (int i = 0; i < 4096; ++i) {
            if (emit) output[i] = sums[2][i]+sums[3][i]; // old hidden, before update
            hidden[i] *= sums[0][i]+sums[1][i] >= 0 ? 1 : -1;
        }
    }
};

// The classifier moved to the measured PixelRNN baseline's folder; this superseded baseline uses it from there.
using pixelrnn_opt::classify;

struct Flow {
    int n, threads;
    std::vector<uint8_t> previous, output;
    std::vector<uint16_t> diff, horizontal, costs;
    Flow(int size, int t): n(size), threads(t), previous(n*n), output(n*n),
        diff(9*(n+2)*(n+2)), horizontal(9*(n+2)*n), costs(9*n*n) {}
    void reset(const uint8_t *frame) { std::copy_n(frame,n*n,previous.begin()); }
    void frame(const uint8_t *next) {
        const int pitch=n+2;
        #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
        for(int c=0;c<9;++c) {
            auto *d=diff.data()+c*pitch*pitch;
            auto *h=horizontal.data()+c*pitch*n;
            auto *cost=costs.data()+c*n*n;
            int dy=c/3-1, dx=c%3-1;
            for(int y=0;y<n;++y) {
                #pragma omp simd
                for(int x=0;x<n;++x) {
                    int yy=y+dy, xx=x+dx;
                    int v=(yy>=0 && yy<n && xx>=0 && xx<n) ? next[yy*n+xx] : 0;
                    d[(y+1)*pitch+x+1]=std::min(31,std::abs(int(previous[y*n+x])-v));
                }
            }
            for(int y=1;y<=n;++y) {
                #pragma omp simd
                for(int x=0;x<n;++x) h[y*n+x]=d[y*pitch+x]+d[y*pitch+x+1]+d[y*pitch+x+2];
            }
            for(int y=0;y<n;++y) {
                #pragma omp simd
                for(int x=0;x<n;++x) cost[y*n+x]=h[y*n+x]+h[(y+1)*n+x]+h[(y+2)*n+x];
            }
        }
        std::fill(output.begin(),output.end(),0);
        for(int c=1;c<9;++c) {
            #pragma omp simd
            for(int i=0;i<n*n;++i)
                if(costs[c*n*n+i]<costs[i]) { costs[i]=costs[c*n*n+i]; output[i]=c; }
        }
        std::copy_n(next,n*n,previous.begin()); // streaming state belongs to the implementation
    }
};
} // namespace baseline
