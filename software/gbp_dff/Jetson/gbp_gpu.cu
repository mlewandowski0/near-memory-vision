// gbp_gpu.cu — GBP-DFF on a Jetson GPU: a bit-exact CUDA port of the integer path of tools/belief_propagation/
// gbp_cpu.cpp (--focus-stack --mode integer, 8 -> 48 -> 96 with 20, 40 and 5 iterations), the A53 baseline of the
// 96 x 96 task. The measured program of the GBP-DFF rows of the GPU comparison (96 x 96, not Cereals v1's 120 x 120).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/gbp_gpu.cu). Restructured for review: kernels
// moved to gbp_kernels.cuh, comments and banners added; the device code and the sequence of CUDA calls are unchanged
// (README.md "Identity"). The Jetson timings come from the measured build and are not re-taken here.
//
// Read first: README.md (what is timed, the variant each Jetson used), then Gpu::depth() below (the timed work), then
// gbp_kernels.cuh.
//
// Timed unit, as for the array and the A53: the 32 x 96 x 96 focal stack in DRAM (device memory, uploaded before
// timing) to the 96 x 96 Q4 depth means (uint16) in host-visible memory. (The array returns mean >> 1 as bytes; on all
// 102 bundled cases that equals the CPU's means shifted, so the three platforms compute the same task.)
//
//   gbp_gpu CASES_DIR TIMING_CASE OUT verify|bench|profile [seconds=30] [windows=5] [stream|graph|fused]
//
// Each case directory holds stack.u8 (plane, row, column) and cpu_mean.u16 (the CPU baseline's output). verify
// runs every case under CASES_DIR and TIMING_CASE; bench then times TIMING_CASE (the S8-focus bundle the array was
// timed on). Variants:
//   stream  focus, threshold and restriction, the whole 8 x 8 level in one block, then per 48 x 48 and 96 x 96
//           iteration one kernel that computes every node's new messages and its belief from them (belief needs
//           only the node's own messages); message sets alternate between two buffers (50 launches)
//   graph   the same kernels as one CUDA graph (measured on the AGX Orin)
//   fused   one block runs the 8 x 8 level and all 40 iterations of the 48 x 48 level in shared memory (one
//           message set there, the next one in registers), so a depth map is 9 kernels; as one CUDA graph
//           (measured on the Jetson Nano)
#include "gpu_common.hpp"
#include <cstring>
#include <dirent.h>
#include <functional>
#include <iostream>

namespace {
#include "gbp_kernels.cuh"

// ---- device state ----
// One level's unaries and `sets` message sets (the unused set's pointers stay null), in device memory.
Level make_level(int n,int sets) {
    Level l; l.n=n; l.lu=gpu::device<u32>(n*n); l.eu=gpu::device<u32>(n*n);
    for(int s=0;s<2;++s) {
        Set &st=l.s[s];
        const bool on=s<sets;
        for(int d=0;d<4;++d) { st.lm[d]=on ? gpu::device<u8>(n*n) : nullptr; st.mm[d]=on ? gpu::device<u16>(n*n) : nullptr; }
        st.lb=on ? gpu::device<u32>(n*n) : nullptr; st.eb=on ? gpu::device<u32>(n*n) : nullptr; st.mu=on ? gpu::device<u16>(n*n) : nullptr;
    }
    return l;
}

// ---- launch configuration ----
// Measured best on both boards: 2 rows per focus thread with 4 slices unrolled (vs 4 or 8 rows; 1 or 2 slices),
// and 768 threads for the fused block (vs 576 and 1,024).
constexpr int FOCUS_ROWS=2, FOCUS_UNROLL=4, FUSED_THREADS=768;
// The GPU state of one run: the stream, the focus planes, the three levels, and the depth map in mapped host memory
// (where the timed path leaves its result).
struct Gpu {
    cudaStream_t stream;
    u16 *peak; u8 *label;
    Level l8=make_level(NC8,1), l48=make_level(N48,2), l96=make_level(N,2);
    gpu::Mapped<u16> out{PIX};
    Gpu() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        peak=gpu::device<u16>(PIX); label=gpu::device<u8>(PIX);
    }
    // One iteration of a fine level: set p in, set p ^ 1 out; o receives the means when not null.
    template<int n> void iterate(const Level &l,int p,u16 *o) {
        k_iterate<n><<<(n*n+255)/256,256,0,stream>>>(l.lu,l.eu,l.s[p],l.s[p^1],o);
    }
    // The timed work, one depth map: focus, threshold and unaries, then levels 8 and 48 (fused: one block; otherwise
    // level 8, warm start and 40 iterations), the 96 x 96 warm start and 5 iterations, the last writing the means to
    // mapped host memory. fused: 9 kernels; stream / graph: 50.
    void depth(const u8 *stack,bool fused) {
        cudaStream_t st=stream;
        k_focus<FOCUS_ROWS,FOCUS_UNROLL><<<N/FOCUS_ROWS,N,0,st>>>(stack,peak,label);
        k_restrict<<<1,HIST,0,st>>>(peak,label,l8,l48,l96);
        if(fused) k_coarse<FUSED_THREADS><<<1,FUSED_THREADS,0,st>>>(l8,l48);
        else {
            k_level8<<<1,256,0,st>>>(l8);
            k_warm<N48,NC8><<<(N48*N48+255)/256,256,0,st>>>(l48,l8.s[0]);
            for(int it=0;it<ITERS48;++it) iterate<N48>(l48,it&1,nullptr);
            static_assert(ITERS48%2==0,"the 48 x 48 level ends in set 0");
        }
        k_warm<N,N48><<<PIX/256,256,0,st>>>(l96,l48.s[0]);
        for(int it=0;it<ITERS96;++it) iterate<N>(l96,it&1,it==ITERS96-1 ? out.dev : nullptr);
    }
};

// ---- inputs ----
// The case directories under root that hold a stack.u8, sorted by name.
std::vector<std::string> case_dirs(const std::string &root) {
    std::vector<std::string> v;
    DIR *d=opendir(root.c_str());
    if(!d) throw std::runtime_error("Cannot list "+root);
    while(dirent *e=readdir(d)) if(e->d_name[0]!='.') {
        std::ifstream probe(root+"/"+e->d_name+"/stack.u8");
        if(probe) v.push_back(root+"/"+e->d_name);
    }
    closedir(d); std::sort(v.begin(),v.end());
    return v;
}
} // namespace

int main(int argc,char **argv) try {
    // ======== untimed set-up: arguments, device state ========
    const char *usage="usage: gbp_gpu CASES_DIR TIMING_CASE OUT verify|bench|profile [seconds=30] [windows=5] [stream|graph|fused]";
    if(argc<5) throw std::runtime_error(usage);
    std::string cases_dir=argv[1], timing_case=argv[2], dir=argv[3];
    gpu::Args args; args.parse(argc,argv,4,usage);
    std::string variant=argc>7 ? argv[7] : "graph";
    if(variant!="stream" && variant!="graph" && variant!="fused") throw std::runtime_error(usage);
    const bool fused=variant=="fused";
    gpu::make_dirs(dir);
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    Gpu g;
    u8 *d_stack=gpu::device<u8>(SLICES*PIX);

    // ======== correctness, untimed: every case, each depth map against the CPU's means, value for value ========
    uint64_t checked=0;
    auto check_case=[&](const std::string &c) {
        auto stack=gpu::read<u8>(c+"/stack.u8"); auto expected=gpu::read<u16>(c+"/cpu_mean.u16");
        if(stack.size()!=size_t(SLICES)*PIX || expected.size()!=size_t(PIX)) throw std::runtime_error("Invalid case "+c);
        gpu::to_device(d_stack,stack.data(),stack.size());
        std::memset(g.out.host,0xff,PIX*2);   // a missed output cannot pass for the previous case's
        g.depth(d_stack,fused); CUDA_CHECK(cudaStreamSynchronize(g.stream));
        for(int i=0;i<PIX;++i) {
            ++checked;
            if(g.out.host[i]!=expected[i])
                throw std::runtime_error(c+" mismatch at "+std::to_string(i)+": gpu "+std::to_string(g.out.host[i])+" cpu "+std::to_string(expected[i]));
        }
    };
    auto cases=case_dirs(cases_dir);
    for(const auto &c:cases) check_case(c);
    check_case(timing_case);
    CUDA_CHECK(cudaGetLastError());
    std::cout<<"gbp PASS cases="<<cases.size()+1<<" checked="<<checked<<" variant="<<variant<<" device="<<gpu::device_name()<<'\n';

    // ======== untimed set-up: the timing case (the S8-focus stack, as on the array and the A53) in device memory ========
    auto stack=gpu::read<u8>(timing_case+"/stack.u8"); auto expected=gpu::read<u16>(timing_case+"/cpu_mean.u16");
    gpu::to_device(d_stack,stack.data(),stack.size());
    if(args.mode=="bench") {
        // ======== untimed set-up: one CUDA graph of a depth map (graph, fused), instantiated before timing ========
        cudaGraphExec_t exec=nullptr;
        if(variant!="stream") {
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(g.stream,cudaStreamCaptureModeGlobal));
            g.depth(d_stack,fused);
            CUDA_CHECK(cudaStreamEndCapture(g.stream,&graph)); CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        }
        // ======== timed region: one output = one graph launch (or the stream launches) and its completion ========
        auto timed=[&] {
            if(exec) CUDA_CHECK(cudaGraphLaunch(exec,g.stream)); else g.depth(d_stack,fused);
            CUDA_CHECK(cudaStreamSynchronize(g.stream));
        };
        gpu::benchmark([&](int) { timed(); auto end=gpu::ns(); asm volatile("" : : "g"(g.out.host) : "memory"); return end; },
                       1,args.seconds,args.windows,dir);
        // ======== check after the windows: the timed path still produces the timing case's depth map ========
        std::memset(g.out.host,0,PIX*2); timed();
        for(int i=0;i<PIX;++i) if(g.out.host[i]!=expected[i]) throw std::runtime_error("post-window mismatch at "+std::to_string(i));
    }
    if(args.mode=="profile") {   // profiling study only: no reported number comes from this mode
        auto each=[&](const char *name,int count,std::function<void()> launch) {
            std::printf("  %-12s %.4f ms per launch (graph of 200) x %d per depth map\n",name,gpu::graph_ms_per_launch(g.stream,200,launch),count);
        };
        std::printf("PROFILE depth map (%s): %.4f ms (graph of 20 depth maps)\n",variant.c_str(),
                    gpu::graph_ms_per_launch(g.stream,20,[&]{ g.depth(d_stack,fused); }));
        each("focus",1,[&]{ k_focus<FOCUS_ROWS,FOCUS_UNROLL><<<N/FOCUS_ROWS,N,0,g.stream>>>(d_stack,g.peak,g.label); });
        each("restrict",1,[&]{ k_restrict<<<1,HIST,0,g.stream>>>(g.peak,g.label,g.l8,g.l48,g.l96); });
        each("level8",fused ? 0 : 1,[&]{ k_level8<<<1,256,0,g.stream>>>(g.l8); });
        each("warm48",fused ? 0 : 1,[&]{ k_warm<N48,NC8><<<(N48*N48+255)/256,256,0,g.stream>>>(g.l48,g.l8.s[0]); });
        each("iterate48",fused ? 0 : ITERS48,[&]{ g.iterate<N48>(g.l48,0,nullptr); });
        each("coarse",fused ? 1 : 0,[&]{ k_coarse<FUSED_THREADS><<<1,FUSED_THREADS,0,g.stream>>>(g.l8,g.l48); });
        each("warm96",1,[&]{ k_warm<N,N48><<<PIX/256,256,0,g.stream>>>(g.l96,g.l48.s[0]); });
        each("iterate96",ITERS96,[&]{ g.iterate<N>(g.l96,0,nullptr); });
    }
    gpu::write_correctness(dir,"gbp",checked,"gpu-"+variant);
    return 0;
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
