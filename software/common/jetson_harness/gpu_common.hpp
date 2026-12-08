// gpu_common.hpp — the host harness shared by every Jetson GPU port (software/<workload>/Jetson/).
//
// Author: Nicholas Fry (cereals-benchmarks, jetson/src/gpu_common.hpp at commit 1318bf3). Restructured for review
// in this tree with comments only: the code, and so every CUDA call it makes, is the measured code's.
//
// Where it sits: each port's main() checks its outputs against the reference, then calls gpu::benchmark(), which runs
// the port's timed function back to back in fixed-length windows and writes one timestamp pair per output to
// timing.csv. The power sampler (jetson_run.py, next to this file) reads the board's rails on the same clock, and
// summarize.py turns both into time and energy per output (software/common/jetson_harness/README.md).
//
// Read first: benchmark() (the timed loop), then to_device() and Mapped (where inputs and outputs live).
// C++14 only: the Nano's CUDA 10.2 toolchain has no C++17.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

// Every CUDA runtime call is checked; a failure throws, main() prints it and the run exits with status 1.
#define CUDA_CHECK(call) do { cudaError_t e_=(call); \
    if(e_!=cudaSuccess) throw std::runtime_error(std::string(#call)+": "+cudaGetErrorString(e_)); } while(0)

namespace gpu {

// ---- clock ----
// steady_clock is CLOCK_MONOTONIC on Linux, the clock the power sampler stamps its readings with, so an output's
// start and end can be placed directly on the power trace (no offset or drift correction).
using Clock=std::chrono::steady_clock;
inline int64_t ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }

// ---- files ----
// The whole file as an array of T; the size must be a whole number of T.
template<class T> std::vector<T> read(const std::string &path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f || f.tellg()<0 || f.tellg()%sizeof(T)) throw std::runtime_error("Invalid file: "+path);
    std::vector<T> v(size_t(f.tellg())/sizeof(T)); f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T));
    if(!f) throw std::runtime_error("Short read: "+path);
    return v;
}

// mkdir -p.
inline void make_dirs(const std::string &dir) {
    for(size_t i=1;i<=dir.size();++i)
        if(i==dir.size() || dir[i]=='/')
            if(mkdir(dir.substr(0,i).c_str(),0775) && errno!=EEXIST) throw std::runtime_error("mkdir failed: "+dir);
}

// ---- where inputs and outputs live ----
// Inputs and state are in device memory before timing starts, as a camera's DMA would leave a frame in DRAM (on the
// Jetsons device memory is the same DRAM as host memory). Uploads are one-time set-up, outside the timed interval.
template<class T> T *device(size_t n) { void *p=nullptr; CUDA_CHECK(cudaMalloc(&p,n*sizeof(T))); return static_cast<T*>(p); }
// cudaMemcpy from pageable memory may return before the data reaches the device, and it is ordered only on the
// legacy default stream, which the ports' non-blocking streams do not wait for: wait for the device too.
inline void to_device(void *dst,const void *src,size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice)); CUDA_CHECK(cudaDeviceSynchronize());
}
template<class T> T *upload(const std::vector<T> &v) { T *d=device<T>(v.size()); to_device(d,v.data(),v.size()*sizeof(T)); return d; }

// Results go to pinned, mapped host memory: the last kernel writes them straight into host-visible DRAM, so the
// timed interval ends when the stream synchronises, with no copy back. `host` is the CPU's pointer, `dev` the GPU's.
template<class T> struct Mapped {
    T *host=nullptr,*dev=nullptr;
    explicit Mapped(size_t n) {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host),n*sizeof(T),cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev),host,0));
    }
};

inline std::string device_name() { cudaDeviceProp p; CUDA_CHECK(cudaGetDeviceProperties(&p,0)); return p.name; }

// ---- the timed loop ----
// One row of timing.csv, the columns of the A53 harness (examples/baselines/main.cpp), so summarize.py reads both.
// encoder_start / encoder_end bracket a sub-interval for programs that time one; the GPU ports leave encoder_start
// at the output's start and return their own end stamp (taken after the synchronisation) as encoder_end.
inline int64_t &encoder_start_ns() { static int64_t v=0; return v; }
struct Sample { int window, example; int64_t start, encoder_start, encoder_end, end; };

// work(i) produces output i (inputs cycle through `examples`) and returns the time it finished, taken after the
// stream synchronised and the result was visible to the host. warmup_examples outputs are produced first, untimed.
// Then `windows` windows of `seconds` each: a window starts outputs back to back, one at a time, until its time is
// used up (a do-while, so every window holds at least one output). Every output's start and end go to
// DIR/timing.csv, which summarize.py reads; the statistic reported is the median time per output over all windows.
template<class F> void benchmark(F work,int examples,double seconds,int windows,const std::string &dir,int warmup_examples=1) {
    for(int i=0;i<warmup_examples;++i) work(i%examples);
    std::vector<Sample> samples;
    samples.reserve(size_t(std::min(2e6,std::max(1000.0,seconds*windows*20000))));
    for(int w=0;w<windows;++w) {
        // ======== timed region: one window ========
        int64_t start=ns(); int i=0;
        do {
            auto t=ns(); encoder_start_ns()=t; auto encoder_end=work(i%examples); auto end=ns();
            samples.push_back({w,i%examples,t,encoder_start_ns(),encoder_end,end}); ++i;
        } while(ns()-start<seconds*1e9);
        // ======== end of the window ========
    }
    std::ofstream csv(dir+"/timing.csv");
    csv<<"window,example,start_ns,encoder_start_ns,encoder_end_ns,end_ns\n";
    for(auto s:samples) csv<<s.window<<','<<s.example<<','<<s.start<<','<<s.encoder_start<<','<<s.encoder_end<<','<<s.end<<'\n';
}

// ---- reports ----
// correctness.json: written only after every check passed (a mismatch throws first), so "mismatches" is always 0;
// summarize.py refuses a run folder without it.
inline void write_correctness(const std::string &dir,const std::string &app,uint64_t checked,const std::string &variant) {
    std::ofstream report(dir+"/correctness.json");
    report<<"{\"application\":\""<<app<<"\",\"threads\":0,\"device\":\""<<device_name()<<"\",\"variant\":\""<<variant
          <<"\",\"checked_values\":"<<checked<<",\"mismatches\":0}\n";
}

// The arguments every port takes after its inputs: MODE [seconds=30] [windows=5].
//   verify   the correctness checks only
//   bench    the checks, then the timed windows, then a check of the timed path's output
//   profile  the checks, then per-kernel GPU times (profiling study only; no reported number comes from it)
struct Args {
    std::string mode; double seconds=30; int windows=5;
    void parse(int argc,char **argv,int first,const char *usage) {
        if(argc<=first) throw std::runtime_error(usage);
        mode=argv[first];
        if(argc>first+1) seconds=std::stod(argv[first+1]);
        if(argc>first+2) windows=std::stoi(argv[first+2]);
        if((mode!="verify" && mode!="bench" && mode!="profile") || !std::isfinite(seconds) || seconds<=0 || windows<1)
            throw std::runtime_error(usage);
    }
};

// profile mode: per-kernel GPU time without the host's launch cost (nvprof needs root on the Nano). n launches are
// captured as one CUDA graph, run once to warm up, then timed with events around a second run.
template<class F> double graph_ms_per_launch(cudaStream_t s,int n,F launch) {
    cudaGraph_t graph; cudaGraphExec_t exec; cudaEvent_t a,b; float ms;
    CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
    for(int i=0;i<n;++i) launch();
    CUDA_CHECK(cudaStreamEndCapture(s,&graph)); CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    CUDA_CHECK(cudaGraphLaunch(exec,s)); CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a,s)); CUDA_CHECK(cudaGraphLaunch(exec,s)); CUDA_CHECK(cudaEventRecord(b,s));
    CUDA_CHECK(cudaStreamSynchronize(s)); CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
    CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return ms/n;
}
} // namespace gpu
