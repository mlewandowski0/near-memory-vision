#pragma once
// CPU baseline of GBP-DFF (depth from focus with integer Gaussian belief propagation) for the KV260's
// Cortex-A53: the integer, focus-stack path of tools/belief_propagation/gbp_cpu.cpp (the Table V baseline,
// `gbp_cpu --focus-stack --mode integer`), size-generic, as a class for examples/baselines' harness.
//
// The per-pixel code and the OpenMP structure (one `parallel for schedule(static)` per pass) are gbp_cpu.cpp's,
// unchanged: focus (32 slice passes, exact 10-bit modified Laplacian, first argmax; top-quarter threshold by
// nth_element), unary terms and restriction to every level, `belief`, `iterate` (Huber steps, integer
// divisions), `warm`. Two differences, neither in the arithmetic: the grids and focus buffers are allocated once
// (gbp_cpu.cpp allocated them in every timed run; here a run resets the coarsest level's messages to zero,
// which is what a fresh grid held), and the output is also given as the array's byte, (MU >> 1) & 255.
//
// Contract (software/gbp_dff/README.md in the fork): 32 slices x N x N uint8 (slice-major, raster) in;
// levels N/12, N/2, N with 20 / 40 / 5 iterations; out the N x N mean MU (Q4 labels, uint16) and the byte
// (MU >> 1) & 255. Bit-exact with focus_fixed.streaming_focus(response_bits=10) + gbp_fixed.run_pipeline.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <vector>
#include <omp.h>

namespace gbp_dff {

using T = uint64_t;                           // gbp_cpu.cpp's integer mode: run<uint64_t>
const int dy[4] = {-1, 1, 0, 0}, dx[4] = {0, 0, -1, 1};

struct Grid {
    int n;
    std::vector<T> lu, eu, lb, eb, mu;
    std::array<std::vector<T>,4> lm, mm, nl, nm;
    explicit Grid(int side): n(side), lu(n*n), eu(n*n), lb(n*n), eb(n*n), mu(n*n) {
        for (int d=0; d<4; ++d) { lm[d].resize(n*n); mm[d].resize(n*n); nl[d].resize(n*n); nm[d].resize(n*n); }
    }
    int neighbour(int y, int x, int d) const {
        int yy=y+dy[d], xx=x+dx[d];
        return yy<0 || xx<0 || yy>=n || xx>=n ? -1 : yy*n+xx;
    }
};

inline void belief(Grid& g) {
    #pragma omp parallel for schedule(static)
    for (int y=0; y<g.n; ++y) for (int x=0; x<g.n; ++x) {
        int i=y*g.n+x; T l=g.lu[i], e=g.eu[i];
        for (int d=0; d<4; ++d) { l+=g.lm[d][i]; e+=g.lm[d][i]*g.mm[d][i]; }
        g.lb[i]=l; g.eb[i]=e; g.mu[i]=e/l;
    }
}

inline void iterate(Grid& g) {
    #pragma omp parallel for schedule(static)
    for (int y=0; y<g.n; ++y) for (int x=0; x<g.n; ++x) {
        int i=y*g.n+x;
        for (int d=0; d<4; ++d) {
            int j=g.neighbour(y,x,d), back=d^1;
            if (j<0) { g.nl[d][i]=0; g.nm[d][i]=511; continue; }
            T cl=g.lb[j]-g.lm[back][j], ce=g.eb[j]-g.lm[back][j]*g.mm[back][j];
            T diff=g.mu[i]>g.mu[j] ? g.mu[i]-g.mu[j] : g.mu[j]-g.mu[i];
            T a=256;
            for (T t: {16,32,64,128,256}) if (diff>t) a>>=1;
            g.nl[d][i]=a*cl/(a+cl);
            g.nm[d][i]=cl ? (2*ce+cl)/(2*cl) : 511;
        }
    }
    for (int d=0; d<4; ++d) { g.lm[d].swap(g.nl[d]); g.mm[d].swap(g.nm[d]); }
    belief(g);
}

inline void warm(Grid& fine, const Grid& coarse) {
    int f=fine.n/coarse.n;
    #pragma omp parallel for schedule(static)
    for (int y=0; y<fine.n; ++y) for (int x=0; x<fine.n; ++x) {
        int i=y*fine.n+x, c=(y/f)*coarse.n+x/f;
        for (int d=0; d<4; ++d) {
            int j=fine.neighbour(y,x,d);
            T mean=j<0 ? 0 : coarse.mu[((y+dy[d])/f)*coarse.n+(x+dx[d])/f];
            fine.lm[d][i]=coarse.lm[d][c]; fine.mm[d][i]=mean;
        }
    }
    belief(fine);
}

class Pipeline {
 public:
    Pipeline(int n, std::vector<int> sides, std::vector<int> iters): n_(n), sides_(sides), iters_(iters) {
        if (n<1 || sides.empty() || sides.size()!=iters.size() || sides.back()!=n) throw std::invalid_argument("gbp_dff: bad schedule");
        for (size_t k=0;k<sides.size();++k)
            if (sides[k]<1 || n%sides[k] || iters[k]<0 || (k && (sides[k]<=sides[k-1] || sides[k]%sides[k-1])))
                throw std::invalid_argument("gbp_dff: levels must increase by integer ratios");
        for (int side:sides) grids_.emplace_back(side);
        const int pixels=n*n;
        measurements_.assign(2*pixels,0); left_.assign(pixels,0); peak_.assign(pixels,0); right_.assign(pixels,0);
        previous_.assign(pixels,0); sorted_.assign(pixels,0);
    }
    // gbp_dff::Pipeline(n) with the Cereals / Table V schedule: N/12, N/2, N at 20 / 40 / 5
    explicit Pipeline(int n): Pipeline(n,{n/12,n/2,n},{20,40,5}) {
        if (n%12) throw std::invalid_argument("gbp_dff: N must be a multiple of 12");
    }

    // One depth map: the 32 x N x N stack -> mean() (uint64 Q4 per pixel) and out[i] = (MU >> 1) & 255.
    void run(const uint8_t* stack, uint8_t* out) {
        focus(stack);
        for (size_t k=0; k<grids_.size(); ++k) {
            auto& g=grids_[k]; const int side=g.n, f=n_/side;
            #pragma omp parallel for schedule(static)
            for (int y=0; y<side; ++y) for (int x=0; x<side; ++x) {
                uint64_t count=0, sum=0;
                for (int yy=y*f; yy<(y+1)*f; ++yy) for (int xx=x*f; xx<(x+1)*f; ++xx) {
                    int j=yy*n_+xx; if (measurements_[j]) { ++count; sum+=measurements_[n_*n_+j]; }
                }
                int i=y*side+x;
                g.lu[i]=1+21333*count; g.eu[i]=248+21333*16*sum;
            }
            if (k==0) for (int d=0; d<4; ++d) {   // a fresh grid's messages (later levels are warm-started)
                std::fill(g.lm[d].begin(),g.lm[d].end(),0); std::fill(g.mm[d].begin(),g.mm[d].end(),0);
            }
            belief(g);
        }
        for (size_t k=0; k<grids_.size(); ++k) {
            if (k) warm(grids_[k],grids_[k-1]);
            for (int it=0; it<iters_[k]; ++it) iterate(grids_[k]);
        }
        const auto& mu=grids_.back().mu;
        for (int i=0;i<n_*n_;++i) out[i]=uint8_t((mu[i]>>1)&255);
    }
    const std::vector<T>& mean() const { return grids_.back().mu; }
    int n() const { return n_; }

 private:
    // gbp_cpu.cpp's focus(): exact modified Laplacian, zero padding, earliest argmax, top-quarter threshold with
    // ties retained. measurements_ = observed flags, then labels.
    void focus(const uint8_t* stack) {
        const int n=n_, pixels=n*n;
        auto& m=measurements_;
        for (int k=0; k<32; ++k) {
            #pragma omp parallel for schedule(static)
            for (int y=0; y<n; ++y) for (int x=0; x<n; ++x) {
                int i=y*n+x, offset=k*pixels;
                auto sample=[&](int yy,int xx) { return yy<0 || xx<0 || yy>=n || xx>=n ? 0 : int(stack[offset+yy*n+xx]); };
                int center=sample(y,x);
                uint16_t fm=std::abs(2*center-sample(y-1,x)-sample(y+1,x))+
                            std::abs(2*center-sample(y,x-1)-sample(y,x+1));
                if (k && m[pixels+i]==k-1) right_[i]=fm;
                if (k==0 || fm>peak_[i]) {
                    left_[i]=k ? previous_[i] : 0;
                    peak_[i]=fm; right_[i]=0; m[pixels+i]=k;
                }
                previous_[i]=fm;
            }
        }
        std::copy(peak_.begin(),peak_.end(),sorted_.begin());
        size_t target=(pixels+3)/4-1;
        std::nth_element(sorted_.begin(),sorted_.begin()+target,sorted_.end(),std::greater<uint16_t>());
        uint16_t threshold=sorted_[target];
        #pragma omp parallel for schedule(static)
        for (int i=0;i<pixels;++i) m[i]=peak_[i]>0 && peak_[i]>=threshold;
    }

    int n_;
    std::vector<int> sides_, iters_;
    std::vector<Grid> grids_;
    std::vector<uint8_t> measurements_;
    std::vector<uint16_t> left_, peak_, right_, previous_, sorted_;
};

}  // namespace gbp_dff
