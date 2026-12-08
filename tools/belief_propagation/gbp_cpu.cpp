// GBP CPU baseline, with optional provisional sensor-stack preprocessing; no board claims.
// Build: g++ -O3 -std=c++17 -fopenmp -ffp-contract=off gbp_cpu.cpp -o gbp_cpu
// Input: N*N observed bytes followed by N*N label bytes (0..31), row major.
// --focus-stack instead accepts 32*N*N uint8 samples, plane then row then column.
// --focus-state writes flag,z bytes then left,peak,right little-endian uint16.
// Output: little-endian uint16 Q4 means (integer) or IEEE754 float64 labels (float).
// --state optionally writes each level's LU,EU, then LM,MM for N,S,W,E
// as little-endian uint64 (integer); float writes lam_u,eta_u,pl,pe float64.
// Timings exclude file I/O, include allocations and restriction in preparation_ms,
// and include warm starts and final belief evaluation in the per-level times.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <omp.h>

using Clock = std::chrono::steady_clock;
const int dy[4] = {-1, 1, 0, 0}, dx[4] = {0, 0, -1, 1};
template<class T> struct Grid {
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

template<class T> void belief(Grid<T>& g) {
    #pragma omp parallel for schedule(static)
    for (int y=0; y<g.n; ++y) for (int x=0; x<g.n; ++x) {
        int i=y*g.n+x; T l=g.lu[i], e=g.eu[i];
        for (int d=0; d<4; ++d) {
            l+=g.lm[d][i];
            if constexpr (std::is_integral<T>::value) e+=g.lm[d][i]*g.mm[d][i];
            else e+=g.mm[d][i];
        }
        g.lb[i]=l; g.eb[i]=e; g.mu[i]=e/l;
    }
}

template<class T> void iterate(Grid<T>& g, double s1, double k1, double damping) {
    #pragma omp parallel for schedule(static)
    for (int y=0; y<g.n; ++y) for (int x=0; x<g.n; ++x) {
        int i=y*g.n+x;
        for (int d=0; d<4; ++d) {
            int j=g.neighbour(y,x,d), back=d^1;
            if constexpr (std::is_integral<T>::value) {
                if (j<0) { g.nl[d][i]=0; g.nm[d][i]=511; continue; }
                T cl=g.lb[j]-g.lm[back][j], ce=g.eb[j]-g.lm[back][j]*g.mm[back][j];
                T diff=g.mu[i]>g.mu[j] ? g.mu[i]-g.mu[j] : g.mu[j]-g.mu[i];
                T a=256;
                for (T t: {16,32,64,128,256}) if (diff>t) a>>=1;
                g.nl[d][i]=a*cl/(a+cl);
                g.nm[d][i]=cl ? (2*ce+cl)/(2*cl) : 511;
            } else {
                if (s1==0) { g.nl[d][i]=g.lm[d][i]; g.nm[d][i]=g.mm[d][i]; continue; }
                double l=0, e=0;
                if (j>=0) {
                    double cl=g.lb[j]-g.lm[back][j], ce=g.eb[j]-g.mm[back][j];
                    double diff=std::abs(g.mu[j]-g.mu[i]);
                    double f=0.4*s1*(diff<=k1 ? 1.0 : k1/std::max(diff,1e-12));
                    double r=f/(f+cl); l=r*cl; e=r*ce;
                }
                g.nl[d][i]=(1-damping)*l+damping*g.lm[d][i];
                g.nm[d][i]=(1-damping)*e+damping*g.mm[d][i];
            }
        }
    }
    for (int d=0; d<4; ++d) { g.lm[d].swap(g.nl[d]); g.mm[d].swap(g.nm[d]); }
    belief(g);
}

template<class T> void warm(Grid<T>& fine, const Grid<T>& coarse) {
    int f=fine.n/coarse.n;
    #pragma omp parallel for schedule(static)
    for (int y=0; y<fine.n; ++y) for (int x=0; x<fine.n; ++x) {
        int i=y*fine.n+x, c=(y/f)*coarse.n+x/f;
        for (int d=0; d<4; ++d) {
            int j=fine.neighbour(y,x,d);
            T mean=j<0 ? 0 : coarse.mu[((y+dy[d])/f)*coarse.n+(x+dx[d])/f];
            if constexpr (std::is_integral<T>::value) {
                fine.lm[d][i]=coarse.lm[d][c]; fine.mm[d][i]=mean;
            } else {
                fine.lm[d][i]=j<0 ? 0 : coarse.lm[d][c]; fine.mm[d][i]=fine.lm[d][i]*mean;
            }
        }
    }
    belief(fine);
}

std::vector<int> numbers(const std::string& s) {
    std::vector<int> v; std::stringstream in(s); std::string token;
    while (std::getline(in,token,',')) { size_t pos; int n=std::stoi(token,&pos); if (pos!=token.size()) throw std::runtime_error("invalid integer list"); v.push_back(n); }
    return v;
}
struct Options {
    std::string input, output, state, focus_state, mode="integer";
    int n=96, runs=10, threads=1;
    std::vector<int> sides={8,48,96}, iters={20,40,5};
    double s1=.03, k1=1, damping=0;
    bool focus_stack=false;
};
// Provisional WP1 sensor contract: exact modified Laplacian, zero padding,
// earliest argmax, top-quarter threshold with ties retained.
struct Focus {
    std::vector<uint8_t> measurements;
    std::vector<uint16_t> left, peak, right;
};
Focus focus(const std::vector<uint8_t>& stack, int n) {
    int pixels=n*n;
    Focus out{std::vector<uint8_t>(2*pixels), std::vector<uint16_t>(pixels),
              std::vector<uint16_t>(pixels), std::vector<uint16_t>(pixels)};
    std::vector<uint16_t> previous(pixels);
    for (int k=0; k<32; ++k) {
        #pragma omp parallel for schedule(static)
        for (int y=0; y<n; ++y) for (int x=0; x<n; ++x) {
            int i=y*n+x, offset=k*pixels;
            auto sample=[&](int yy,int xx) { return yy<0 || xx<0 || yy>=n || xx>=n ? 0 : int(stack[offset+yy*n+xx]); };
            int center=sample(y,x);
            uint16_t fm=std::abs(2*center-sample(y-1,x)-sample(y+1,x))+
                        std::abs(2*center-sample(y,x-1)-sample(y,x+1));
            if (k && out.measurements[pixels+i]==k-1) out.right[i]=fm;
            if (k==0 || fm>out.peak[i]) {
                out.left[i]=k ? previous[i] : 0;
                out.peak[i]=fm; out.right[i]=0; out.measurements[pixels+i]=k;
            }
            previous[i]=fm;
        }
    }
    auto sorted=out.peak;
    size_t target=(pixels+3)/4-1;
    std::nth_element(sorted.begin(),sorted.begin()+target,sorted.end(),std::greater<uint16_t>());
    uint16_t threshold=sorted[target];
    #pragma omp parallel for schedule(static)
    for (int i=0;i<pixels;++i) out.measurements[i]=out.peak[i]>0 && out.peak[i]>=threshold;
    return out;
}
template<class T> void write_le(std::ostream& out, T value) {
    uint64_t bits=0;
    if constexpr (std::is_floating_point<T>::value) { static_assert(sizeof(T)==8); std::memcpy(&bits,&value,8); }
    else bits=value;
    for (size_t i=0; i<sizeof(T); ++i) out.put(static_cast<char>((bits>>(8*i))&255));
}
double elapsed(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
double median(std::vector<double> v) { std::sort(v.begin(),v.end()); return (v[(v.size()-1)/2]+v[v.size()/2])/2; }

template<class T> void run(const Options& o, const std::vector<uint8_t>& input) {
    std::vector<std::vector<double>> times(o.sides.size()+2);
    std::vector<double> focus_times;
    std::vector<Grid<T>> grids;
    Focus last_focus;
    // One untimed warmup; every measured run begins from fresh unary/message state.
    for (int repeat=-1; repeat<o.runs; ++repeat) {
        auto begin=Clock::now(); grids.clear();
        Focus measured;
        if (o.focus_stack) measured=focus(input,o.n);
        const auto& measurements=o.focus_stack ? measured.measurements : input;
        if (repeat>=0) focus_times.push_back(o.focus_stack ? elapsed(begin) : 0);
        auto prep_start=Clock::now();
        for (int side:o.sides) {
            grids.emplace_back(side); auto& g=grids.back(); int f=o.n/side;
            #pragma omp parallel for schedule(static)
            for (int y=0; y<side; ++y) for (int x=0; x<side; ++x) {
                uint64_t count=0, sum=0;
                for (int yy=y*f; yy<(y+1)*f; ++yy) for (int xx=x*f; xx<(x+1)*f; ++xx) {
                    int j=yy*o.n+xx; if (measurements[j]) { ++count; sum+=measurements[o.n*o.n+j]; }
                }
                int i=y*side+x;
                if constexpr (std::is_integral<T>::value) { g.lu[i]=1+21333*count; g.eu[i]=248+21333*16*sum; }
                else { g.lu[i]=count+1e-6; g.eu[i]=sum+1e-6*15.5; }
            }
            belief(g);
        }
        double prep=elapsed(prep_start);
        if (repeat>=0) times[0].push_back(prep);
        for (size_t k=0; k<grids.size(); ++k) {
            auto start=Clock::now(); if (k) warm(grids[k],grids[k-1]);
            for (int it=0; it<o.iters[k]; ++it) iterate(grids[k],o.s1,o.k1,o.damping);
            if (repeat>=0) times[k+1].push_back(elapsed(start));
        }
        if (repeat>=0) times.back().push_back(elapsed(begin));
        if (repeat==o.runs-1 && o.focus_stack) last_focus=std::move(measured);
    }
    if (!o.focus_state.empty()) {
        std::ofstream out(o.focus_state,std::ios::binary);
        if (!out) throw std::runtime_error("cannot open focus state");
        for (uint8_t v:last_focus.measurements) write_le(out,v);
        for (const auto* values:{&last_focus.left,&last_focus.peak,&last_focus.right}) for (uint16_t v:*values) write_le(out,v);
        if (!out) throw std::runtime_error("focus state write failed");
    }
    std::ofstream output(o.output,std::ios::binary); if (!output) throw std::runtime_error("cannot open output");
    for (T x:grids.back().mu) {
        if constexpr (std::is_integral<T>::value) write_le(output,static_cast<uint16_t>(x));
        else write_le(output,x);
    }
    if (!output) throw std::runtime_error("output write failed");
    if (!o.state.empty()) {
        std::ofstream state(o.state,std::ios::binary); if (!state) throw std::runtime_error("cannot open state");
        for (const auto& g:grids) {
            for (T x:g.lu) write_le(state,x);
            for (T x:g.eu) write_le(state,x);
            for (int d=0; d<4; ++d) { for (T x:g.lm[d]) write_le(state,x); for (T x:g.mm[d]) write_le(state,x); }
        }
        if (!state) throw std::runtime_error("state write failed");
    }
    std::cout<<"{\"mode\":\""<<o.mode<<"\",\"boundary\":\""<<(o.focus_stack ? "stack-in-memory-to-mean-in-memory" : "measurements-in-memory-to-mean-in-memory")<<"\",\"threads\":"<<o.threads<<",\"runs\":"<<o.runs<<",\"focus_ms\":"<<median(focus_times)<<",\"preparation_ms\":"<<median(times[0])<<",\"level_ms\":[";
    for (size_t k=0; k<grids.size(); ++k) std::cout<<(k ? "," : "")<<median(times[k+1]);
    std::cout<<"],\"total_ms\":"<<median(times.back())<<"}\n";
}
int main(int argc,char** argv) {
    try {
        Options o;
        for (int i=1; i<argc; ++i) {
            std::string a=argv[i];
            if (a=="--focus-stack") { o.focus_stack=true; continue; }
            if (a=="--help") { std::cout<<"--input FILE --output FILE [--state FILE] [--focus-stack --focus-state FILE] --mode integer|float --size N --sides 8,48,96 --iters 20,40,5 --threads 1|4 --runs 10 [--s1 .03 --k1 1 --damping 0]\nInput: observed bytes then label bytes, or 32 uint8 focal planes with --focus-stack; output: integer uint16 Q4 or float64 labels, little endian. Focus contract is provisional WP1 exact10-bit.\n"; return 0; }
            if (++i==argc) throw std::runtime_error("missing option value");
            std::string v=argv[i];
            if (a=="--input") o.input=v; else if (a=="--output") o.output=v; else if (a=="--state") o.state=v;
            else if (a=="--focus-state") o.focus_state=v;
            else if (a=="--mode") o.mode=v; else if (a=="--size") o.n=std::stoi(v);
            else if (a=="--sides") o.sides=numbers(v); else if (a=="--iters") o.iters=numbers(v);
            else if (a=="--threads") o.threads=std::stoi(v); else if (a=="--runs") o.runs=std::stoi(v);
            else if (a=="--s1") o.s1=std::stod(v); else if (a=="--k1") o.k1=std::stod(v); else if (a=="--damping") o.damping=std::stod(v);
            else throw std::runtime_error("unknown option: "+a);
        }
        if (o.input.empty() || o.output.empty() || o.n<1 || o.n>4096 || o.runs<1 || (o.threads!=1 && o.threads!=4) || o.sides.empty() || o.sides.size()!=o.iters.size() || o.sides.back()!=o.n) throw std::runtime_error("invalid input, size, schedule, runs or thread count");
        for (size_t k=0;k<o.sides.size();++k) if (o.sides[k]<1 || o.n%o.sides[k] || o.iters[k]<0 || (k && (o.sides[k]<=o.sides[k-1] || o.sides[k]%o.sides[k-1]))) throw std::runtime_error("schedule must have increasing integer-ratio levels");
        if (!std::isfinite(o.s1) || o.s1<0 || !std::isfinite(o.k1) || o.k1<=0 || !std::isfinite(o.damping) || o.damping<0 || o.damping>=1) throw std::runtime_error("invalid float model parameters");
        if (o.mode!="integer" && o.mode!="float") throw std::runtime_error("invalid mode");
        if (!o.focus_state.empty() && !o.focus_stack) throw std::runtime_error("focus-state requires focus-stack");
        if (o.mode=="integer" && (o.s1!=.03 || o.k1!=1 || o.damping!=0)) throw std::runtime_error("integer model has fixed parameters");
        std::ifstream in(o.input,std::ios::binary); if (!in) throw std::runtime_error("cannot open input");
        std::vector<uint8_t> input((o.focus_stack ? 32 : 2)*o.n*o.n); in.read(reinterpret_cast<char*>(input.data()),input.size());
        if (in.gcount()!=static_cast<std::streamsize>(input.size()) || in.peek()!=EOF) throw std::runtime_error("input byte count does not match mode and size");
        if (!o.focus_stack) for (int i=0;i<o.n*o.n;++i) if (input[i]>1 || input[o.n*o.n+i]>31) throw std::runtime_error("invalid observed flag or label");
        omp_set_dynamic(0); omp_set_num_threads(o.threads);
        if (o.mode=="integer") run<uint64_t>(o,input); else run<double>(o,input);
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
