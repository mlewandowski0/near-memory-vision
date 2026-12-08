// tinystt_gpu.cu — fViT (tinySTT v4, layout A) encoder on a Jetson GPU: a bit-exact CUDA port of the int8 encoder that
// Cereals runs (tinystt_fabric.cpp on the array, cpu_baseline.cpp on the A53s). The measured program of the fViT
// and fViT-small rows of the comparison.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/tinystt_gpu.cu). Restructured for review: the
// model, the kernels and the host reference moved to tinystt_model.hpp, tinystt_kernels.cuh and tinystt_reference.hpp,
// comments and banners added; the device code and the sequence of CUDA calls are unchanged (README.md "Identity").
// The Jetson timings come from the measured build and are not re-taken here.
//
// Read first: README.md (what is timed, the variant each Jetson used), then `launch` in main() below (the timed
// work), then tinystt_kernels.cuh.
//
// Timed unit, as for the array: the 100 x 108 int8 token pictures in DRAM (device memory, uploaded before timing) to
// the 100 x 16 int8 latent in host-visible memory; the host tokeniser stays outside, as on the array (Table II's split).
//
//   tinystt_gpu ARCHIVE OUT verify|bench|profile [seconds=30] [windows=5] [passes=6] [VARIANT [TB NT QPB]]
//   VARIANT = single | multi | multi-stream, optionally with -int, -f32 or -dp4a for the products
//
// single: one thread block runs the whole encoder; activations stay in shared memory (46 KB, inside the Nano's
// 48 KB). multi: the encoder is split at the only places where tokens mix, the attention of each pass, into
// 1 + 2 n kernels that use the whole GPU, launched as one CUDA graph (multi-stream: plain stream launches).
// TB tokens per rows block, NT threads per rows block, QPB queries per attention block (defaults 2, 256, 20).
// Without a suffix the products are -dp4a on sm_61 and later, else -int: the fastest found on each board.
// Measured: Nano `single-int` (= `single` there), AGX Orin `multi-dp4a 2 256 20` (= `multi 2 256 20` there).
//
// verify (and every mode, before timing) checks every stage of crop 0 against the test vectors, the latents of
// all 16 test crops, and the latents of 100 random picture sets against the host reference.
#include "gpu_common.hpp"
#include <cstring>
#include <iostream>
#include <map>

namespace {
#include "tinystt_model.hpp"
#include "tinystt_kernels.cuh"
#include "tinystt_reference.hpp"

// ---- launch configuration: the kernel instances a variant selects ----
using SingleKernel=void(*)(const int8_t*,Model,int8_t*,int8_t*);
using RowsKernel=void(*)(const int8_t*,Model,int8_t*,int8_t*,const int8_t*,int8_t*,int,int,int8_t*,int8_t*);
using AttnKernel=void(*)(const int8_t*,Model,int,int8_t*,int8_t*);
SingleKernel pick_single(int mode) { return mode==M_DP4A ? encoder<M_DP4A> : mode==M_F32 ? encoder<M_F32> : encoder<M_INT>; }
template<int TB> RowsKernel pick_mode(int mode) { return mode==M_DP4A ? rows<M_DP4A,TB> : mode==M_F32 ? rows<M_F32,TB> : rows<M_INT,TB>; }
RowsKernel pick_rows(int tb,int mode) {
    switch(tb) { case 2: return pick_mode<2>(mode); case 4: return pick_mode<4>(mode); case 5: return pick_mode<5>(mode);
                 case 10: return pick_mode<10>(mode); case 20: return pick_mode<20>(mode); }
    throw std::runtime_error("TB must be 2, 4, 5, 10 or 20");
}
AttnKernel pick_attention(int qpb) {
    switch(qpb) { case 4: return attention<4>; case 5: return attention<5>; case 10: return attention<10>; case 20: return attention<20>; }
    throw std::runtime_error("QPB must be 4, 5, 10 or 20");
}
} // namespace

int main(int argc,char **argv) try {
    // ======== untimed set-up: arguments, product mode, model, pictures and buffers in device memory ========
    const char *usage="usage: tinystt_gpu ARCHIVE OUT verify|bench|profile [seconds=30] [windows=5] [passes=6] "
                      "[single|multi|multi-stream[-int|-f32|-dp4a] [TB NT QPB]]";
    if(argc<4) throw std::runtime_error(usage);
    const std::string archive=argv[1], dir=argv[2];
    gpu::Args args; args.parse(argc,argv,3,usage);
    const int n_passes=argc>6 ? std::stoi(argv[6]) : 6;
    std::string variant=argc>7 ? argv[7] : "single";
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    const bool dp4a=prop.major*10+prop.minor>=61;
    int mode=dp4a ? M_DP4A : M_INT;   // the fastest products found on each board
    for(auto sfx:{std::make_pair("-int",int(M_INT)),std::make_pair("-f32",int(M_F32)),std::make_pair("-dp4a",int(M_DP4A))}) {
        const std::string s=sfx.first;
        if(variant.size()>s.size() && variant.compare(variant.size()-s.size(),s.size(),s)==0) { mode=sfx.second; variant.resize(variant.size()-s.size()); }
    }
    if(variant!="single" && variant!="multi" && variant!="multi-stream") throw std::runtime_error(usage);
    if(mode==M_DP4A && !dp4a) throw std::runtime_error("__dp4a needs sm_61 or later");
    // Defaults: the fastest found on the AGX Orin (multi-dp4a); the Nano is fastest with single-int.
    const int tb=argc>8 ? std::stoi(argv[8]) : 2, nt=argc>9 ? std::stoi(argv[9]) : 256, qpb=argc>10 ? std::stoi(argv[10]) : 20;
    const bool multi=variant!="single";
    gpu::make_dirs(dir);
    load_archive(archive);
    if(!g_ar.count("patch_of_token") || S("n_tokens")!=T) throw std::runtime_error("not a tinySTT v4 (layout A) archive");
    HostModel hm; Model M{};
    build(n_passes,hm,M);
    const Tensor &pics=TT("tv.pictures");   // [crop][token][108] int8
    const int n_crops=pics.dims[0];
    int8_t *d_pics=gpu::upload(std::vector<int8_t>(pics.i8(),pics.i8()+size_t(n_crops)*T*NPIC));
    int8_t *d_dump=gpu::device<int8_t>(DUMP_SZ);
    // multi's state between kernels: the stream X, the embedded stream X0, the attention output att, q/k/v planes.
    int8_t *X=gpu::device<int8_t>(TD), *X0=gpu::device<int8_t>(TD), *att=gpu::device<int8_t>(TD), *qkv=gpu::device<int8_t>(3*TD);
    gpu::Mapped<int8_t> latent(T*LAT);   // the output, in mapped host memory
    cudaStream_t st; CUDA_CHECK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    const SingleKernel single_k=pick_single(mode);
    const RowsKernel rows_k=multi ? pick_rows(tb,mode) : nullptr;
    const AttnKernel attn_k=multi ? pick_attention(qpb) : nullptr;
    // One encoder pass over the pictures `pic`, without the wait; dump (verification only) receives every stage.
    // single: one kernel. multi: rows (embed, start pass 1), then per pass attention and rows (finish this pass, start
    // the next or the latent): 1 + 2 n_passes kernels.
    auto launch=[&](const int8_t *pic,int8_t *dump) {
        if(!multi) { single_k<<<1,1024,0,st>>>(pic,M,latent.dev,dump); return; }
        rows_k<<<T/tb,nt,0,st>>>(pic,M,X,X0,att,qkv,-1,0,latent.dev,dump);
        for(int pi=0;pi<n_passes;++pi) {
            attn_k<<<dim3(T/qpb,H),32*qpb,0,st>>>(qkv,M,pi,att,dump);
            rows_k<<<T/tb,nt,0,st>>>(pic,M,X,X0,att,qkv,pi,pi+1<n_passes ? pi+1 : -1,latent.dev,dump);
        }
    };
    // Variant multi: one CUDA graph per test crop, so each crop's pictures are an input; instantiated before timing.
    std::vector<cudaGraphExec_t> graphs;
    if(variant=="multi")
        for(int c=0;c<n_crops;++c) {
            cudaGraph_t g; cudaGraphExec_t e;
            CUDA_CHECK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
            launch(d_pics+size_t(c)*T*NPIC,nullptr);
            CUDA_CHECK(cudaStreamEndCapture(st,&g));
            CUDA_CHECK(cudaGraphInstantiate(&e,g,nullptr,nullptr,0));
            graphs.push_back(e);
        }
    // pass(c): the timed work for crop c (its graph, or the launches); run(c): the same, waited for and checked.
    auto pass=[&](int c) { if(!graphs.empty()) CUDA_CHECK(cudaGraphLaunch(graphs[c],st)); else launch(d_pics+size_t(c)*T*NPIC,nullptr); };
    auto run=[&](int c) { pass(c); CUDA_CHECK(cudaStreamSynchronize(st)); CUDA_CHECK(cudaGetLastError()); };

    // ======== correctness, untimed. 1. every stage of crop 0 (through the dump) ========
    uint64_t checked=0;
    launch(d_pics,d_dump); CUDA_CHECK(cudaStreamSynchronize(st)); CUDA_CHECK(cudaGetLastError());
    std::vector<int8_t> dump(DUMP_SZ);
    CUDA_CHECK(cudaMemcpy(dump.data(),d_dump,DUMP_SZ,cudaMemcpyDeviceToHost));
    auto cmp=[&](const std::string &what,const int8_t *got,const std::string &key,size_t n) {
        const int8_t *ref=TT("tv."+key).i8();   // crop 0
        for(size_t i=0;i<n;++i) { ++checked; if(got[i]!=ref[i]) throw std::runtime_error("crop 0 "+what+" mismatch at "+std::to_string(i)+
                                    ": got "+std::to_string(got[i])+" want "+std::to_string(ref[i])); }
    };
    cmp("x0",dump.data(),"x0",TD);
    const char *names[S_N]={"stream_in","norm1","q","k","v","apply","attn_out","stream_mid","norm2","mlp_out","stream_out"};
    for(int pi=0;pi<n_passes;++pi) {
        const std::string pn="pass"+std::to_string(pi+1)+".";
        for(int s=0;s<S_N;++s) cmp(pn+names[s],dump.data()+doff(pi,s),pn+names[s],TD);
        cmp(pn+"hidden",dump.data()+doff_hidden(pi),pn+"hidden",size_t(T)*HID);
        cmp(pn+"attn",dump.data()+doff_attn(pi),pn+"attn",size_t(H)*T*T);
    }
    const std::string lkey="tv.latent_p"+std::to_string(n_passes);
    const bool have_ref=g_ar.count(lkey)!=0;
    if(have_ref) cmp("latent",latent.host,lkey.substr(3),size_t(T)*LAT);
    // ======== correctness, untimed. 2. the latents of every test crop, through the timed path ========
    std::vector<int8_t> ref(T*LAT);
    for(int c=0;c<n_crops;++c) {
        run(c);
        const int8_t *want=have_ref ? TT(lkey).i8()+size_t(c)*T*LAT : ref.data();
        if(!have_ref) host_encode(hm,n_passes,pics.i8()+size_t(c)*T*NPIC,ref.data());
        for(int i=0;i<T*LAT;++i) { ++checked; if(latent.host[i]!=want[i]) throw std::runtime_error("crop "+std::to_string(c)+" latent mismatch at "+std::to_string(i)); }
    }
    // ======== correctness, untimed. 3. 100 random picture sets against the host reference ========
    // (the hardware path's saturation corners included)
    std::vector<int8_t> rp(T*NPIC);
    int8_t *d_rand=gpu::device<int8_t>(T*NPIC);
    uint32_t r=2026;
    for(int set=0;set<100;++set) {
        for(auto &v:rp) { r=r*1664525u+1013904223u; v=int8_t(r>>24); }
        gpu::to_device(d_rand,rp.data(),rp.size());
        launch(d_rand,nullptr); CUDA_CHECK(cudaStreamSynchronize(st)); CUDA_CHECK(cudaGetLastError());
        host_encode(hm,n_passes,rp.data(),ref.data());
        for(int i=0;i<T*LAT;++i) { ++checked; if(latent.host[i]!=ref[i]) throw std::runtime_error("random set "+std::to_string(set)+" mismatch at "+std::to_string(i)); }
    }
    std::cout<<"tinystt PASS passes="<<n_passes<<" crop0 stages, "<<n_crops<<" crops, 100 random sets; checked="<<checked
             <<" device="<<gpu::device_name()<<" variant="<<variant<<" mode="<<(mode==M_DP4A ? "dp4a" : mode==M_F32 ? "f32" : "int")<<'\n';

    if(args.mode=="bench") {
        // ======== timed region: one output = one encoder pass over a test crop (crops in turn) and its completion ====
        gpu::benchmark([&](int c) {
            pass(c);
            CUDA_CHECK(cudaStreamSynchronize(st));
            auto end=gpu::ns();
            asm volatile("" : : "g"(latent.host) : "memory");   // the latent is in host memory now
            return end;
        },n_crops,args.seconds,args.windows,dir);
        CUDA_CHECK(cudaGetLastError());
        // ======== check after the windows: the timed path still produces crop 0's latent ========
        if(have_ref) {   // the last timed pass was crop (count - 1) % n_crops; check crop 0 again after the windows
            run(0);
            for(int i=0;i<T*LAT;++i) if(latent.host[i]!=TT(lkey).i8()[i]) throw std::runtime_error("post-window latent mismatch");
        }
    }
    if(args.mode=="profile") {   // profiling study only: no reported number comes from this mode
        std::printf("PROFILE encoder %s: %.4f ms per pass (graph of 100 passes)\n",variant.c_str(),
                    gpu::graph_ms_per_launch(st,100,[&]{ launch(d_pics,nullptr); }));
        for(int i=0;i<50;++i) run(i%n_crops);
        std::vector<double> ms;
        for(int i=0;i<2000;++i) { auto t=gpu::ns(); run(i%n_crops); ms.push_back((gpu::ns()-t)/1e6); }
        std::nth_element(ms.begin(),ms.begin()+ms.size()/2,ms.end());
        std::printf("PROFILE wall: %.4f ms median per pass (2000 passes)\n",ms[ms.size()/2]);
    }
    const std::string label=std::string(multi ? "gpu-"+variant+"-tb"+std::to_string(tb)+"-nt"+std::to_string(nt)+"-qpb"+std::to_string(qpb)
                                              : "gpu-single-block")+"-"+(mode==M_DP4A ? "dp4a" : mode==M_F32 ? "f32" : "int")
                            +"-p"+std::to_string(n_passes);
    gpu::write_correctness(dir,"tinystt-encoder",checked,label);
    return 0;
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
