// pixelrnn_gpu_v2.cu — PixelRNN on a Jetson GPU: a bit-exact CUDA port of baseline::PixelRNN
// (examples/baselines/cpu.hpp, the A53 reference). The measured program of the PixelRNN rows of the comparison.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/pixelrnn_gpu_v2.cu). Restructured for review:
// kernels moved to pixelrnn_kernels.cuh, comments and banners added; the device code and the sequence of CUDA calls
// are unchanged (README.md "Identity"). The Jetson timings come from the measured build and are not re-taken here.
//
// Read first: README.md (what is timed, the variant each Jetson used), then Gpu::sequence() below (the timed work),
// then pixelrnn_kernels.cuh.
//
// Timed unit, as for the array and the A53: reset plus 16 frames from inputs in DRAM (device memory, uploaded before
// timing) to the final 64 x 64 int8 output ("latent") in host-visible memory; the classifier stays outside it.
//
//   pixelrnn_gpu_v2 BUNDLE OUT verify|bench|profile [seconds=30] [windows=5] [graph|stream] [cnn channels per block=1]
//                   [frame|batched] [i8|f32|f32x2|f32x4] [unrolled|loop]
//
// Options (version 2, from the profiling study of 22 Oct 2026; each kept only if it measured faster):
//   graph|stream   one CUDA graph per corpus sequence, or plain stream launches
//   CG             CNN channels per block: 1, 2, 4, 8 or 16
//   order          frame (per frame, CNN then recurrent step) or batched (the CNNs of all 16 frames in one launch, one
//                  mosaic per frame, then the 16 recurrent steps; a frame's CNN reads only that frame)
//   rec            i8 (int8 shared tiles), f32 (float tiles: each value converted once instead of once per tap),
//                  f32x2 / f32x4 (float tiles, each thread computing 2 or 4 adjacent pixels)
//   body           unrolled or loop: the CNN's channels in a loop, a group's code no longer unrolled CG times
// Measured: Nano `graph 16 batched f32x4 loop`, AGX Orin `graph 8 batched f32 unrolled`.
//
// verify checks every frame's convolutions, mosaic, output and hidden state against a diagnostic bundle
// (expected.i8), or the final latents of an evaluation bundle (expected_final.i8).
#include "gpu_common.hpp"
#include <cstring>
#include <functional>
#include <iostream>

namespace {
#include "pixelrnn_kernels.cuh"

// ---- launch configuration ----
// The CNN for channel groups of CG: 16 / CG blocks per frame, `frames` frames (1, or 16 when batched).
template<bool LOOP> void launch_cnn_t(int cg,cudaStream_t st,const float *input,int8_t *mosaic,int8_t *conv,int frames) {
    switch(cg) {
        case 1: cnn<1,LOOP><<<dim3(16,frames),256,0,st>>>(input,mosaic,conv); break;
        case 2: cnn<2,LOOP><<<dim3(8,frames),256,0,st>>>(input,mosaic,conv); break;
        case 4: cnn<4,LOOP><<<dim3(4,frames),256,0,st>>>(input,mosaic,conv); break;
        case 8: cnn<8,LOOP><<<dim3(2,frames),256,0,st>>>(input,mosaic,conv); break;
        case 16: cnn<16,LOOP><<<dim3(1,frames),256,0,st>>>(input,mosaic,conv); break;
        default: throw std::runtime_error("CNN channel group must be 1, 2, 4, 8 or 16");
    }
}
bool g_cnn_loop=false;   // option body: loop
void launch_cnn(int cg,cudaStream_t st,const float *input,int8_t *mosaic,int8_t *conv,int frames=1) {
    if(g_cnn_loop) launch_cnn_t<true>(cg,st,input,mosaic,conv,frames); else launch_cnn_t<false>(cg,st,input,mosaic,conv,frames);
}

// The GPU state of one run: the stream, the mosaic(s), the two hidden-state buffers, the diagnostic convolution
// planes, and the latent in mapped host memory (where the timed path leaves its result).
struct Gpu {
    cudaStream_t stream; int cg=1; bool batched=false, rec_f32=false; int rec_px=1;
    int8_t *mosaic, *mosaics, *hidden[2], *conv;
    gpu::Mapped<int8_t> latent{NN};
    Gpu() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        mosaic=gpu::device<int8_t>(NN); mosaics=gpu::device<int8_t>(FRAMES*NN); hidden[0]=gpu::device<int8_t>(NN); hidden[1]=gpu::device<int8_t>(NN);
        conv=gpu::device<int8_t>(16*NN);
    }
    // One frame in frame order (the checks use it): its CNN, then its recurrent step.
    // Frame f reads hidden[f%2] and writes hidden[(f+1)%2]; the output goes to `out` when emitted.
    void frame(const float *input,int f,bool emit,int8_t *out,bool diagnostics) {
        launch_cnn(cg,stream,input,mosaic,diagnostics ? conv : nullptr);
        step(mosaic,f,emit,out);
    }
    // One recurrent step, in the form the option rec selects (launch shapes: README.md "Kernels").
    void step(const int8_t *m,int f,bool emit,int8_t *out) {
        if(rec_px==2) recurrent_px<2><<<8,256,0,stream>>>(m,hidden[f%2],hidden[(f+1)%2],out,emit);
        else if(rec_px==4) recurrent_px<4><<<4,256,0,stream>>>(m,hidden[f%2],hidden[(f+1)%2],out,emit);
        else if(rec_f32) recurrent<float><<<16,256,0,stream>>>(m,hidden[f%2],hidden[(f+1)%2],out,emit);
        else recurrent<int8_t><<<16,256,0,stream>>>(m,hidden[f%2],hidden[(f+1)%2],out,emit);
    }
    // The timed work: reset plus 16 frames; the latent lands in mapped host memory. Batched (both Jetsons): one CNN
    // launch for all 16 frames, then 16 recurrent steps, the last one emitting — 18 kernels, captured as one graph.
    void sequence(const float *inputs) {
        reset_hidden<<<16,256,0,stream>>>(hidden[0]);
        if(batched) {
            launch_cnn(cg,stream,inputs,mosaics,nullptr,FRAMES);
            for(int f=0;f<FRAMES;++f) step(mosaics+f*NN,f,f==FRAMES-1,latent.dev);
        } else for(int f=0;f<FRAMES;++f) frame(inputs+f*NN,f,f==FRAMES-1,latent.dev,false);
    }
};

// ---- checks ----
uint64_t checked=0;   // values compared, reported in correctness.json
void check(const int8_t *got,const int8_t *ref,int n,const std::string &stage) {
    for(int i=0;i<n;++i) { ++checked; if(got[i]!=ref[i]) throw std::runtime_error(stage+" mismatch at "+std::to_string(i)); }
}
template<class T> std::vector<T> copy_back(const T *d,size_t n,cudaStream_t s) {
    std::vector<T> v(n);
    CUDA_CHECK(cudaMemcpyAsync(v.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost,s)); CUDA_CHECK(cudaStreamSynchronize(s));
    return v;
}
} // namespace

int main(int argc,char **argv) try {
    // ======== untimed set-up: arguments, bundle, weights, inputs to device memory ========
    const char *usage="usage: pixelrnn_gpu_v2 BUNDLE OUT verify|bench|profile [seconds=30] [windows=5] [graph|stream] [cnn channels per block=1] [frame|batched] [i8|f32|f32x2|f32x4] [unrolled|loop]";
    if(argc<4) throw std::runtime_error(usage);
    std::string bundle=argv[1], dir=argv[2];
    gpu::Args args; args.parse(argc,argv,3,usage);
    std::string launch=argc>6 ? argv[6] : "graph";
    if(launch!="graph" && launch!="stream") throw std::runtime_error(usage);
    const int cg=argc>7 ? std::stoi(argv[7]) : 1;
    const std::string order=argc>8 ? argv[8] : "frame", rec=argc>9 ? argv[9] : "i8", body=argc>10 ? argv[10] : "unrolled";
    if((order!="frame" && order!="batched") || (rec!="i8" && rec!="f32" && rec!="f32x2" && rec!="f32x4") || (body!="unrolled" && body!="loop"))
        throw std::runtime_error(usage);
    g_cnn_loop=body=="loop";
    gpu::make_dirs(dir);

    // The bundle (README.md "Inputs"): weights.i8 (500 values, +-1), inputs.f32 (sequences x 16 frames x 64 x 64),
    // and expected.i8 (diagnostic: 23 planes per frame) or expected_final.i8 (evaluation: one latent per sequence).
    auto weights=gpu::read<int8_t>(bundle+"/weights.i8");
    auto inputs=gpu::read<float>(bundle+"/inputs.f32");
    std::ifstream probe(bundle+"/expected.i8"); bool diagnostic=bool(probe);
    auto expected=gpu::read<int8_t>(bundle+(diagnostic ? "/expected.i8" : "/expected_final.i8"));
    size_t count=inputs.size()/(FRAMES*NN);
    if(weights.size()!=500 || !count || inputs.size()%(FRAMES*NN) || expected.size()!=count*(diagnostic ? FRAMES*23*NN : NN))
        throw std::runtime_error("Invalid model/corpus shape");
    for(auto w:weights) if(w!=1 && w!=-1) throw std::runtime_error("Nonbinary weight");
    for(auto v:inputs) if(!std::isfinite(v)) throw std::runtime_error("Nonfinite input");

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    CUDA_CHECK(cudaMemcpyToSymbol(W,weights.data(),500));
    std::vector<float> wf(weights.begin(),weights.end());
    CUDA_CHECK(cudaMemcpyToSymbol(WF,wf.data(),500*sizeof(float)));
    CUDA_CHECK(cudaDeviceSynchronize());   // as gpu::to_device: the kernels' non-blocking stream does not wait
    const float *d_inputs=gpu::upload(inputs);
    Gpu g; g.cg=cg; g.batched=order=="batched"; g.rec_f32=rec=="f32"; g.rec_px=rec=="f32x2" ? 2 : rec=="f32x4" ? 4 : 1; launch_cnn(cg,g.stream,d_inputs,g.mosaic,nullptr);   // rejects an invalid group early

    // ======== correctness, untimed: every frame's intermediates (diagnostic bundle) or every final latent ========
    int8_t *d_out=gpu::device<int8_t>(NN);
    for(size_t s=0;s<count;++s) {
        reset_hidden<<<16,256,0,g.stream>>>(g.hidden[0]);
        for(int f=0;f<FRAMES;++f) {
            bool emit=diagnostic || f==FRAMES-1;
            g.frame(d_inputs+(s*FRAMES+f)*NN,f,emit,d_out,diagnostic);
            if(diagnostic) {   // expected.i8 per frame: 16 conv planes, mosaic (plane 16), output (20), hidden (22)
                const int8_t *ref=expected.data()+(s*FRAMES+f)*23*NN;
                check(copy_back(g.conv,16*NN,g.stream).data(),ref,16*NN,"conv");
                check(copy_back(g.mosaic,NN,g.stream).data(),ref+16*NN,NN,"mosaic");
                check(copy_back(d_out,NN,g.stream).data(),ref+20*NN,NN,"output");
                check(copy_back(g.hidden[(f+1)%2],NN,g.stream).data(),ref+22*NN,NN,"hidden");
            }
        }
        const int8_t *ref=expected.data()+(diagnostic ? ((s*FRAMES+FRAMES-1)*23+20)*NN : s*NN);
        check(copy_back(d_out,NN,g.stream).data(),ref,NN,"final");
        if(diagnostic) {   // the batched CNN gives every frame's mosaic
            launch_cnn(cg,g.stream,d_inputs+s*FRAMES*NN,g.mosaics,nullptr,FRAMES);
            auto all=copy_back(g.mosaics,FRAMES*NN,g.stream);
            for(int f=0;f<FRAMES;++f) check(all.data()+f*NN,expected.data()+(s*FRAMES+f)*23*NN+16*NN,NN,"batched mosaic");
        }
        // The timed path (latent straight into mapped host memory) must give the same latent.
        std::memset(g.latent.host,0,NN);
        g.sequence(d_inputs+s*FRAMES*NN); CUDA_CHECK(cudaStreamSynchronize(g.stream));
        check(g.latent.host,ref,NN,"timed-path final");
    }
    CUDA_CHECK(cudaGetLastError());
    std::cout<<"pixelrnn PASS checked="<<checked<<" sequences="<<count<<(diagnostic ? " (diagnostic)" : " (final latents)")
             <<" device="<<gpu::device_name()<<'\n';

    if(args.mode=="bench") {
        // ======== untimed set-up: one CUDA graph per corpus sequence, instantiated before timing ========
        std::vector<cudaGraphExec_t> graphs(count);
        if(launch=="graph") for(size_t s=0;s<count;++s) {
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(g.stream,cudaStreamCaptureModeGlobal));
            g.sequence(d_inputs+s*FRAMES*NN);
            CUDA_CHECK(cudaStreamEndCapture(g.stream,&graph));
            CUDA_CHECK(cudaGraphInstantiate(&graphs[s],graph,nullptr,nullptr,0));
        }
        // ======== timed region: one output = one graph launch (or the stream launches) and its completion ========
        gpu::benchmark([&](int s) {
            if(launch=="graph") CUDA_CHECK(cudaGraphLaunch(graphs[s],g.stream));
            else g.sequence(d_inputs+size_t(s)*FRAMES*NN);
            CUDA_CHECK(cudaStreamSynchronize(g.stream));
            auto end=gpu::ns();
            asm volatile("" : : "g"(g.latent.host) : "memory");   // the latent is in host memory now
            return end;
        },int(count),args.seconds,args.windows,dir);
        // ======== check after the windows: the timed path still produces the first sequence's latent ========
        std::memset(g.latent.host,0,NN);
        if(launch=="graph") CUDA_CHECK(cudaGraphLaunch(graphs[0],g.stream));
        else g.sequence(d_inputs);
        CUDA_CHECK(cudaStreamSynchronize(g.stream));
        check(g.latent.host,expected.data()+(diagnostic ? ((FRAMES-1)*23+20)*NN : 0),NN,"post-window final");
    }
    if(args.mode=="profile") {   // profiling study only: no reported number comes from this mode
        const int reps=int(200*args.seconds);
        cudaEvent_t a,b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
        double wall=0, span=0; float ms;
        for(int rep=0;rep<reps;++rep) {
            auto t0=gpu::ns(); CUDA_CHECK(cudaEventRecord(a,g.stream));
            g.sequence(d_inputs+size_t(rep%count)*FRAMES*NN);
            CUDA_CHECK(cudaEventRecord(b,g.stream)); CUDA_CHECK(cudaStreamSynchronize(g.stream));
            wall+=(gpu::ns()-t0)/1e6; CUDA_CHECK(cudaEventElapsedTime(&ms,a,b)); span+=ms;
        }
        std::printf("PROFILE sequence (stream): wall %.4f ms, GPU event span %.4f ms\n",wall/reps,span/reps);
        auto each=[&](const char *name,int n,std::function<void()> launch) {
            std::printf("  %-10s %.4f ms per launch (graph of %d)\n",name,gpu::graph_ms_per_launch(g.stream,n,launch),n);
        };
        for(int cg:{1,2,4,8,16}) {
            std::string name="cnn cg="+std::to_string(cg);
            each(name.c_str(),200,[&]{ launch_cnn(cg,g.stream,d_inputs,g.mosaic,nullptr); });
        }
        each("recurrent",200,[&]{ recurrent<int8_t><<<16,256,0,g.stream>>>(g.mosaic,g.hidden[0],g.hidden[1],g.latent.dev,1); });
        each("rec f32",200,[&]{ recurrent<float><<<16,256,0,g.stream>>>(g.mosaic,g.hidden[0],g.hidden[1],g.latent.dev,1); });
        each("rec f32x2",200,[&]{ recurrent_px<2><<<8,256,0,g.stream>>>(g.mosaic,g.hidden[0],g.hidden[1],g.latent.dev,1); });
        each("rec f32x4",200,[&]{ recurrent_px<4><<<4,256,0,g.stream>>>(g.mosaic,g.hidden[0],g.hidden[1],g.latent.dev,1); });
        for(int cg:{1,2,4,8,16}) {
            std::string name="cnn x16 cg="+std::to_string(cg);
            each(name.c_str(),20,[&]{ launch_cnn(cg,g.stream,d_inputs,g.mosaics,nullptr,FRAMES); });
        }
        g_cnn_loop=!g_cnn_loop;
        for(int cg:{1,2,4,8,16}) {
            std::string name=std::string(g_cnn_loop ? "loop" : "unrolled")+" cnn x16 cg="+std::to_string(cg);
            each(name.c_str(),20,[&]{ launch_cnn(cg,g.stream,d_inputs,g.mosaics,nullptr,FRAMES); });
        }
        g_cnn_loop=!g_cnn_loop;
    }
    gpu::write_correctness(dir,"pixelrnn",checked,"gpu-"+launch+"-cg"+std::to_string(cg)+"-"+order+"-"+rec+"-"+body);
    return 0;
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
