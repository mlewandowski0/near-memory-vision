// lkpyr_checks.hpp — the host-side correctness checks shared by both PyrLK GPU programs: the comparison of one GPU
// field with the CPU baseline, and the adversarial frame pairs.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_gpu.cu and lkpyr_gpu_v2.cu, where this
// code appears identically in main() and compare()). Moved into functions for review; no CUDA calls happen here, so
// the programs' CUDA call sequence is unchanged.
//
// Included by lkpyr_gpu.cu and lkpyr_gpu_v2.cu inside their anonymous namespace, after the device code.

uint64_t checked=0;   // values compared, reported in correctness.json

// One field against the CPU baseline (lkpyr_ref.cpp: lkpyr_cpu::Lkpyr, cpu_lkpyr.hpp) for the pair (f1, f2), value for
// value: NOUT = 48 x 48 x 2 uint16, interleaved Fu, Fv per PE.
void compare(const uint16_t *gpu_out,const uint8_t *f1,const uint8_t *f2,const std::string &what) {
    std::vector<uint16_t> ref(NOUT);
    lkpyr_reference(f1,f2,ref.data());
    for(int i=0;i<NOUT;++i) {
        ++checked;
        if(gpu_out[i]!=ref[i])
            throw std::runtime_error(what+" mismatch at PE "+std::to_string(i/2)+(i%2 ? " Fv" : " Fu")+": gpu "+
                                     std::to_string(gpu_out[i])+" cpu "+std::to_string(ref[i]));
    }
}

// 15 adversarial pairs (each 2 x 144 x 144 bytes, A then B): A = B = constant 0, 128 and 255; 0 then 255; a
// checkerboard and its inverse; four pairs of noise (a fixed LCG); vertical against horizontal stripes; and five
// translations of the drone144 frame `base` by (dy, dx) = (1, 2), (-7, 5), (15, -15), (30, 0), (-40, 25), filled
// with 77 outside.
std::vector<std::vector<uint8_t>> adversarial_pairs(const uint8_t *base) {
    std::vector<std::vector<uint8_t>> pairs;
    auto add=[&](std::vector<uint8_t> a,std::vector<uint8_t> b) { a.insert(a.end(),b.begin(),b.end()); pairs.push_back(a); };
    std::vector<uint8_t> f(N*N), h(N*N);
    for(int v:{0,128,255}) add(std::vector<uint8_t>(N*N,uint8_t(v)),std::vector<uint8_t>(N*N,uint8_t(v)));
    add(std::vector<uint8_t>(N*N,0),std::vector<uint8_t>(N*N,255));
    for(int i=0;i<N*N;++i) { f[i]=((i/N+i%N)&1) ? 255 : 0; h[i]=((i/N+i%N+1)&1) ? 255 : 0; }
    add(f,h);
    uint32_t r=12345; auto rnd=[&]{ r=r*1664525u+1013904223u; return uint8_t(r>>24); };
    for(int k=0;k<4;++k) { for(int i=0;i<N*N;++i) { f[i]=rnd(); h[i]=rnd(); } add(f,h); }
    for(int i=0;i<N*N;++i) { f[i]=uint8_t(((i%N)/4)&1 ? 220 : 30); h[i]=uint8_t(((i/N)/5)&1 ? 220 : 30); }
    add(f,h);
    for(auto d:{std::make_pair(1,2),std::make_pair(-7,5),std::make_pair(15,-15),std::make_pair(30,0),std::make_pair(-40,25)}) {
        for(int y=0;y<N;++y) for(int x=0;x<N;++x) {
            int sy=y-d.first, sx=x-d.second;
            h[y*N+x]=sy>=0 && sy<N && sx>=0 && sx<N ? base[sy*N+sx] : 77;
        }
        add(std::vector<uint8_t>(base,base+N*N),h);
    }
    return pairs;
}
