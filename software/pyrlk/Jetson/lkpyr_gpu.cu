// lkpyr_gpu.cu — PyrLK on a Jetson GPU, version 1: a bit-exact CUDA port of lkpyr_cpu::Lkpyr (cpu_lkpyr.hpp, the A53
// baseline, which computes exactly the integer algorithm of the C reference pyr::reference_lkpyr). The measured
// program of the AGX Orin PyrLK row (variant `graph`); the Nano ran version 2 (lkpyr_gpu_v2.cu).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_gpu.cu). Restructured for review: the
// code both versions share moved to lkpyr_common.cuh, lkpyr_level2.cuh, lkpyr_level1.cuh, lkpyr_fine_solve.cuh and
// lkpyr_checks.hpp, comments and banners added; the device code and the sequence of CUDA calls are unchanged
// (README.md "Identity"). The Jetson timings come from the measured build and are not re-taken here.
//
// Read first: README.md (what is timed; this is the 144 x 144 task, not Cereals v1's 180 x 180), then Gpu::field()
// below (the 36 launches of one field), then lkpyr_common.cuh and the kernels in field() order.
//
// Timed unit, as for the array and the A53 (stream mode): the new 144 x 144 frame in DRAM (device memory, uploaded
// before timing; the previous frame stays there) to the 48 x 48 field (Fu, Fv) in host-visible memory.
//
//   lkpyr_gpu FRAMES_BIN OUT verify|bench|profile [seconds=30] [windows=5] [stream|graph]
//
// verify compares every stream field of drone144 (the first 500 frames of FRAMES_BIN) and 15 adversarial pairs with
// the CPU baseline, value for value; bench times the drone144 stream, as the array and the A53 were.
//
// The CPU code is a sequence of 36 stages, each a loop over the 48 PE rows separated by OpenMP barriers. Here each
// stage is a kernel with one thread block per PE row, and each row function a block-cooperative loop; the CPU's
// thread-local scratch rows (zero margins, never written) become the block's shared rows. The ping-pong of the field
// planes between binomial rounds is resolved on the host, so a field is a fixed list of launches (graph: one CUDA
// graph per field, instantiated before timing).
#include "gpu_common.hpp"
#include <cstring>
#include <functional>
#include <iostream>
#include "dip_corpus.hpp"

void lkpyr_reference(const uint8_t *f1,const uint8_t *f2,uint16_t *out48);   // lkpyr_ref.cpp: the CPU baseline

namespace {
#include "lkpyr_common.cuh"

// ---- stages, in the original order (non-template kernels are emitted in source order) ----
// k_images: grid 48 (one block per PE row Y), 144 threads (FINE), one per pixel column x. For the row's 3 pixel rows:
//   - A1, B1 = the level-1 images: 3 x 3 pixel sums of A (f1) and B (f2) >> 3 (column sums over the 3 rows in the
//     accumulator rows ca, cb, then 3 columns per PE);
//   - ix, iy = A's fine gradients (central differences, zero on the outer 1-pixel ring), and per pixel column the
//     sums over the 3 rows of gx gx, gy gy, gx gy (each column summed by the thread that owns it: no races);
//   - per PE the 3 columns, then the 3-PE window along x into HFXX, HFYY, HFXY (k_box adds the rows).
__global__ void __launch_bounds__(FINE) k_images(Bufs b,const uint8_t *__restrict__ f1,const uint8_t *__restrict__ f2) {
    CoarseRows &s=coarse_rows(); FineRows &fs=fine_rows(); const int Y=blockIdx.x;
    int32_t *ca=fs.accum(0), *cb=fs.accum(1), *cxx=fs.accum(2), *cyy=fs.accum(3), *cxy=fs.accum(4);
    const uint8_t *a0=f1+3*Y*N, *b0=f2+3*Y*N;
    FORX(N) { ca[x]=a0[x]+a0[x+N]+a0[x+2*N]; cb[x]=b0[x]+b0[x+N]+b0[x+2*N]; cxx[x]=0; cyy[x]=0; cxy[x]=0; }
    __syncthreads();
    int32_t *a1=P(b,A1)+Y*CS, *b1=P(b,B1)+Y*CS;
    FORX(NC) { a1[x]=(ca[3*x]+ca[3*x+1]+ca[3*x+2])>>3; b1[x]=(cb[3*x]+cb[3*x+1]+cb[3*x+2])>>3; }
    for(int r=0;r<R;++r) {
        const int y=3*Y+r;
        int16_t *gx=b.ix+y*N, *gy=b.iy+y*N;
        const uint8_t *row=f1+y*N;
        FORX(N) {   // fine gradients of A, zero on the outer 1-px ring; summed by the thread that owns x
            int vx=0, vy=0;
            if(y>0 && y<N-1 && x>0 && x<N-1) { vx=row[x+1]-row[x-1]; vy=row[x+N]-row[x-N]; }
            gx[x]=int16_t(vx); gy[x]=int16_t(vy);
            cxx[x]+=vx*vx; cyy[x]+=vy*vy; cxy[x]+=vx*vy;
        }
    }
    __syncthreads();
    int32_t *pxx=s.crow(0), *pyy=s.crow(1), *pxy=s.crow(2);
    FORX(NC) { pxx[x]=cxx[3*x]+cxx[3*x+1]+cxx[3*x+2]; pyy[x]=cyy[3*x]+cyy[3*x+1]+cyy[3*x+2]; pxy[x]=cxy[3*x]+cxy[3*x+1]+cxy[3*x+2]; }
    __syncthreads();
    int32_t *hxx=P(b,HFXX)+Y*CS, *hyy=P(b,HFYY)+Y*CS, *hxy=P(b,HFXY)+Y*CS;
    FORX(NC) { hxx[x]=pxx[x-1]+pxx[x]+pxx[x+1]; hyy[x]=pyy[x-1]+pyy[x]+pyy[x+1]; hxy[x]=pxy[x-1]+pxy[x]+pxy[x+1]; }
}

#include "lkpyr_level2.cuh"

// level1_prep (called by k_binom after the last round of a schedule that leads to a level-1 solve): per PE, from the
// level-1 field (u, v): the integer shift K1 = round((u - BIAS1) / 128) clamped to +-6 PEs; the remainder clamped to
// +-KMAX1 PEs and rounded to a quarter PE (fqu, 32 in Q.7); the warp base = 128 K1 + 32 fqu; the codes KU1 = integer
// part and WU1 = quarter of fqu, relative to the bias (same for v). BS1 = B1 shifted by K1 in two gathers: rows by the
// PE's own vertical shift into a shared row, then columns by its horizontal shift (|K1| <= 6 < the 8-element zero
// margin, so a read outside the array returns zero).
// Level-1 per-PE shift K1 and warp codes from the field row (u, v); B1 shifted by K1 in two stages.
__device__ void level1_prep(const Bufs &b,int Y,CoarseRows &s,const int32_t *u,const int32_t *v) {
    constexpr int lo=BIAS1-(KMAX1<<QF), hi=BIAS1+(KMAX1<<QF);
    int32_t *k1u=s.crow(3), *xr=s.crow(4);
    int32_t *base_u=P(b,BASEU)+Y*CS, *base_v=P(b,BASEV)+Y*CS;
    int32_t *ku=P(b,KU1)+Y*CS, *kv=P(b,KV1)+Y*CS, *wu=P(b,WU1)+Y*CS, *wv=P(b,WV1)+Y*CS;
    const int32_t *b1=P(b,B1);
    FORX(NC) {
        const int cu=clampi((u[x]-BIAS1+64)>>7,-K1MAX,K1MAX), cv=clampi((v[x]-BIAS1+64)>>7,-K1MAX,K1MAX);
        const int fqu=(clampi(u[x]-cu*128,lo,hi)+16)>>5, fqv=(clampi(v[x]-cv*128,lo,hi)+16)>>5;
        base_u[x]=cu*128+(fqu<<5); base_v[x]=cv*128+(fqv<<5);
        ku[x]=(fqu>>2)-(BIAS1>>QF); wu[x]=fqu&3;
        kv[x]=(fqv>>2)-(BIAS1>>QF); wv[x]=fqv&3;
        k1u[x]=cu;
        xr[x]=b1[(Y+cv)*CS+x];   // |K1| <= 6 < CM: zero outside
    }
    __syncthreads();
    int32_t *bs1=P(b,BS1)+Y*CS;
    FORX(NC) bs1[x]=xr[x+k1u[x]];
    __syncthreads();
}

// fine_prep (called by k_binom after the last level-1 schedule): F = clamp(BIASP + 3 (F1 - BIAS1), 0, 4095) (level-1
// PEs to pixels: x 3); the block shift K = round((F - BIASP) / 384) clamped to +-KMAXB (384 = 3 pixels in Q.7) and
// its centre BIASP + 384 K (CUB, CVB); BS = B shifted per PE block by (3 Kv, 3 Ku) pixels, per pixel row in two
// gathers (rows by the PE's Kv into a shared row, then columns by its Ku), zero outside.
// Fine field F = clip(BIASP + 3 (F1 - BIAS1)) and the block shift K; B shifted per block by (3 Kv, 3 Ku) px.
__device__ void fine_prep(const Bufs &b,int Y,FineRows &s,const uint8_t *f2,const int32_t *u,const int32_t *v) {
    int32_t *Fu=P(b,FU)+Y*CS, *Fv=P(b,FV)+Y*CS, *Ku=P(b,KUB)+Y*CS, *Kv=P(b,KVB)+Y*CS;
    int32_t *cu=P(b,CUB)+Y*CS, *cv=P(b,CVB)+Y*CS;
    auto kblock=[](int F) { int k=F-BIASP+192; k=k>=0 ? k/384 : -((-k+383)/384); return clampi(k,-KMAXB,KMAXB); };
    FORX(NC) {
        Fu[x]=clampi(BIASP+3*(u[x]-BIAS1),0,4095); Fv[x]=clampi(BIASP+3*(v[x]-BIAS1),0,4095);
        Ku[x]=kblock(Fu[x]); Kv[x]=kblock(Fv[x]);
        cu[x]=BIASP+384*Ku[x]; cv[x]=BIASP+384*Kv[x];
    }
    __syncthreads();
    int16_t *xr=s.frow(0);
    for(int r=0;r<R;++r) {
        const int y=3*Y+r;
        FORX(NC) {
            const int yy=y+3*Kv[x];
            if(yy<0 || yy>=N) { xr[3*x]=xr[3*x+1]=xr[3*x+2]=0; }
            else { const uint8_t *src=f2+yy*N+3*x; xr[3*x]=src[0]; xr[3*x+1]=src[1]; xr[3*x+2]=src[2]; }
        }
        __syncthreads();
        int16_t *bs=BSP(b)+y*BSS;
        FORX(NC) { const int16_t *src=xr+3*x+3*Ku[x]; bs[3*x]=src[0]; bs[3*x+1]=src[1]; bs[3*x+2]=src[2]; }
        __syncthreads();
    }
}

// k_binom<TO_FINE>: grid 48, 64 threads. One binomial round at `step` of both field components (planes fu -> gu,
// fv -> gv; the host swaps them after each launch), then `then`: L2_TO_L1 (F1 = BIAS1 + 3 (F2 - BIASF), then
// level1_prep), L1_NEXT (level1_prep), L1_TO_FINE (fine_prep, the TO_FINE instance, the only one that needs the fine
// rows) or OUTPUT (Fu, Fv interleaved as uint16 into out48, the mapped host buffer). Shared-row margins are zeroed
// only when level1_prep reads them.
// TO_FINE: the instance for the round followed by fine_prep, the only one that needs fine rows.
template<bool TO_FINE> __global__ void __launch_bounds__(COARSE) k_binom(Bufs b,int fu,int fv,int gu,int gv,int step,int then,
                                                                       const uint8_t *__restrict__ f2,uint16_t *__restrict__ out48) {
    CoarseRows &s=coarse_rows(then==L2_TO_L1 || then==L1_NEXT); const int Y=blockIdx.x;
    binom_row(P(b,fu),P(b,gu),Y,step,s.crow(0)); binom_row(P(b,fv),P(b,gv),Y,step,s.crow(0));
    const int32_t *ru=P(b,gu)+Y*CS, *rv=P(b,gv)+Y*CS;
    if(then==L2_TO_L1) {   // F1 = BIAS1 + 3 (F2 - BIASF), then the first level-1 shift and warp codes
        int32_t *u=s.crow(1), *v=s.crow(2);
        FORX(NC) { u[x]=BIAS1+3*(ru[x]-BIASF); v[x]=BIAS1+3*(rv[x]-BIASF); }
        __syncthreads();
        level1_prep(b,Y,s,u,v);
    } else if(then==L1_NEXT) level1_prep(b,Y,s,ru,rv);
    else if(TO_FINE) fine_prep(b,Y,fine_rows(),f2,ru,rv);
    else if(then==OUTPUT) { uint16_t *o=out48+2*Y*NC; FORX(NC) { o[2*x]=uint16_t(ru[x]); o[2*x+1]=uint16_t(rv[x]); } }
}

#include "lkpyr_level1.cuh"

// k_fine_products: grid 48, 144 threads, one per pixel column x. For each of the PE row's 3 pixel rows:
//   - the field upsampled to pixels: the PE's value on its centre row, (3 c + n + 2) >> 2 with the neighbouring PE
//     row n (clamped at the array edge) on the others; then along x the same rule (the centre column takes the value,
//     the outer ones blend with the left or right PE, replicated at the edge);
//   - the residual against the block centre, clamped to +-FMIN and rounded to quarter pixels: kx, wx, ky, wy;
//   - B warped to A by it: rows of BS by the pixel's own ky (X0, X1), then columns of those rows by kx; bilinear,
//     it = (((4 r0 + wy (r1 - r0)) >> 2) - 4 A) >> 1, the time difference at twice the scale;
//   - cxt += gx it, cyt += gy it per pixel column.
// Then per PE the 3 columns and the 3-PE window along x into HXT, HYT (k_fine_solve adds the rows).
// One fine iteration, products half: upsample the field to the PE's 3x3 pixels, residual codes, quarter-pixel
// warp of BS (two-stage gather), it = (bw4 - 4 A) >> 1, products with the fixed gradients summed per block.
__global__ void __launch_bounds__(FINE) k_fine_products(Bufs b,const uint8_t *__restrict__ f1,int fu_id,int fv_id) {
    CoarseRows &s=coarse_rows(); FineRows &fs=fine_rows(); const int Y=blockIdx.x;
    const int32_t *fu=P(b,fu_id), *fv=P(b,fv_id);
    int16_t *rvu=fs.frow(0), *rvv=fs.frow(1), *tu=fs.frow(2), *tv=fs.frow(3), *cpu=fs.frow(4), *cpv=fs.frow(5);
    int16_t *kx=fs.frow(6), *wx=fs.frow(7), *ky=fs.frow(8), *wy=fs.frow(9), *X0=fs.frow(10), *X1=fs.frow(11);
    int32_t *cxt=fs.accum(0), *cyt=fs.accum(1);
    const int32_t *cu=P(b,CUB)+Y*CS, *cv=P(b,CVB)+Y*CS;
    FORX(NC) {
        cpu[3*x]=cpu[3*x+1]=cpu[3*x+2]=int16_t(cu[x]);
        cpv[3*x]=cpv[3*x+1]=cpv[3*x+2]=int16_t(cv[x]);
    }
    FORX(N) { cxt[x]=0; cyt[x]=0; }
    __syncthreads();
    const int16_t *bs0=BSP(b);
    for(int r=0;r<R;++r) {
        const int y=3*Y+r;
        // the region's row value: (3 P + P(row r - 1) + 2) >> 2 off-centre, replicate at the array edge
        for(int k=0;k<2;++k) {
            const int32_t *c=(k ? fv : fu)+Y*CS, *nb=(k ? fv : fu)+clampi(Y+r-1,0,NC-1)*CS;
            int16_t *rv=k ? rvv : rvu;
            FORX(NC) rv[x]=r==1 ? int16_t(c[x]) : int16_t((3*c[x]+nb[x]+2)>>2);
        }
        __syncthreads();
        if(threadIdx.x==0) { rvu[-1]=rvu[0]; rvu[NC]=rvu[NC-1]; rvv[-1]=rvv[0]; rvv[NC]=rvv[NC-1]; }
        __syncthreads();
        for(int k=0;k<2;++k) {
            const int16_t *rv=k ? rvv : rvu; int16_t *t=k ? tv : tu;
            FORX(NC) { t[3*x]=int16_t((3*rv[x]+rv[x-1]+2)>>2); t[3*x+1]=rv[x]; t[3*x+2]=int16_t((3*rv[x]+rv[x+1]+2)>>2); }
        }
        __syncthreads();
        if(threadIdx.x==0) rvu[-1]=rvu[NC]=rvv[-1]=rvv[NC]=0;   // keep the shared rows' margins zero
        // Quarter-pixel codes, then rows by the pixel's own ky (BS: zero margins), each by the thread that owns x.
        const int16_t *bs=bs0+y*BSS;
        FORX(N) {
            const int fqu=(clampi(tu[x]-cpu[x],-FMIN,FMIN)+BIASF+16)>>5, fqv=(clampi(tv[x]-cpv[x],-FMIN,FMIN)+BIASF+16)>>5;
            kx[x]=int16_t((fqu>>2)-4); wx[x]=int16_t(fqu&3); ky[x]=int16_t((fqv>>2)-4); wy[x]=int16_t(fqv&3);
            const int k=ky[x];
            X0[x]=bs[k*BSS+x]; X1[x]=bs[(k+1)*BSS+x];
        }
        __syncthreads();
        // ... then columns of the row-gathered neighbours by kx (X0, X1: zero margins).
        const uint8_t *a=f1+y*N;
        const int16_t *gx=b.ix+y*N, *gy=b.iy+y*N;
        FORX(N) {
            const int16_t *p0=X0+x+kx[x], *p1=X1+x+kx[x];
            const int ya=p0[0], yb=p0[1], yc=p1[0], yd=p1[1];
            const int r0=4*ya+wx[x]*(yb-ya), r1=4*yc+wx[x]*(yd-yc);
            const int it=(((4*r0+wy[x]*(r1-r0))>>2)-4*a[x])>>1;
            cxt[x]+=gx[x]*it; cyt[x]+=gy[x]*it;
        }
        __syncthreads();
    }
    int32_t *pxt=s.crow(0), *pyt=s.crow(1);
    FORX(NC) { pxt[x]=cxt[3*x]+cxt[3*x+1]+cxt[3*x+2]; pyt[x]=cyt[3*x]+cyt[3*x+1]+cyt[3*x+2]; }
    __syncthreads();
    int32_t *hxt=P(b,HXT)+Y*CS, *hyt=P(b,HYT)+Y*CS;
    FORX(NC) { hxt[x]=pxt[x-1]+pxt[x]+pxt[x+1]; hyt[x]=pyt[x-1]+pyt[x]+pyt[x+1]; }
}

#include "lkpyr_fine_solve.cuh"

// The GPU state: the stream, the plane pool and fine buffers (zeroed once: margins are never written) and the field
// in mapped host memory (NOUT = 48 x 48 x 2 uint16, Fu, Fv interleaved). field() issues one field's 36 launches:
//   k_images, k_box, k_pre, k_l2_products, k_l2_solve, k_median_y (level 2), 4 binomial rounds (SCHED2);
//   twice: k_l1_warp, k_l1_solve, k_median_y, 5 binomial rounds (SCHED1);
//   k_fine_products, k_fine_solve, 3 rounds (SCHED0), k_fine_products, k_fine_solve, 3 rounds, the last one OUTPUT.
struct Gpu {
    cudaStream_t stream; Bufs b;
    gpu::Mapped<uint16_t> out{NOUT};
    Gpu() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        b.pool=gpu::device<int32_t>(size_t(NPLANES)*CSIZE); b.ix=gpu::device<int16_t>(N*N); b.iy=gpu::device<int16_t>(N*N);
        b.bs=gpu::device<int16_t>(size_t(BSS)*BSS);
        // Margins are never written: zero everything once.
        CUDA_CHECK(cudaMemset(b.pool,0,size_t(NPLANES)*CSIZE*4)); CUDA_CHECK(cudaMemset(b.bs,0,size_t(BSS)*BSS*2));
    }
    // One field: the CPU's stage order, with its field-plane ping-pong resolved here.
    void field(const uint8_t *f1,const uint8_t *f2) {
        const dim3 g(NC), t(COARSE), tf(FINE); cudaStream_t st=stream;
        int fu=FU0, fv=FV0, gu=FU1, gv=FV1;
        auto binom=[&](int step,int then) {
            if(then==L1_TO_FINE) k_binom<true><<<g,t,0,st>>>(b,fu,fv,gu,gv,step,then,f2,out.dev);
            else k_binom<false><<<g,t,0,st>>>(b,fu,fv,gu,gv,step,then,f2,out.dev);
            std::swap(fu,gu); std::swap(fv,gv);
        };
        k_images<<<g,tf,0,st>>>(b,f1,f2);
        k_box<<<g,t,0,st>>>(b);
        k_pre<<<g,t,0,st>>>(b);
        k_l2_products<<<g,t,0,st>>>(b);
        k_l2_solve<<<g,t,0,st>>>(b);
        k_median_y<<<g,t,0,st>>>(b,fu,fv,3,BIASF);
        for(int i=0;SCHED2[i];++i) binom(SCHED2[i],SCHED2[i+1] ? PLAIN : L2_TO_L1);
        for(int it=0;it<2;++it) {
            k_l1_warp<<<g,t,0,st>>>(b);
            k_l1_solve<<<g,t,0,st>>>(b);
            k_median_y<<<g,t,0,st>>>(b,fu,fv,1,BIAS1);
            for(int i=0;SCHED1[i];++i) binom(SCHED1[i],SCHED1[i+1] ? PLAIN : it==0 ? L1_NEXT : L1_TO_FINE);
        }
        fu=FU; fv=FV; gu=FU1; gv=FV1;   // the fine field lives in FU / FV (written by fine_prep)
        for(int it=0;it<2;++it) {
            if(it>0) for(int i=0;SCHED0[i];++i) binom(SCHED0[i],PLAIN);
            k_fine_products<<<g,tf,0,st>>>(b,f1,fu,fv);
            k_fine_solve<<<g,t,0,st>>>(b,fu,fv);
        }
        for(int i=0;SCHED0[i];++i) binom(SCHED0[i],SCHED0[i+1] ? PLAIN : OUTPUT);
    }
};

#include "lkpyr_checks.hpp"
} // namespace

int main(int argc,char **argv) try {
    // ======== untimed set-up: arguments, frames (CRC-checked) to device memory, GPU state ========
    const char *usage="usage: lkpyr_gpu FRAMES_BIN OUT verify|bench|profile [seconds=30] [windows=5] [stream|graph]";
    if(argc<4) throw std::runtime_error(usage);
    std::string frames_bin=argv[1], dir=argv[2];
    gpu::Args args; args.parse(argc,argv,3,usage);
    std::string variant=argc>6 ? argv[6] : "graph";
    if(variant!="stream" && variant!="graph") throw std::runtime_error(usage);
    gpu::make_dirs(dir);
    auto raw=gpu::read<uint8_t>(frames_bin);
    const DipSeq *seq=nullptr;
    for(const auto &q:DIP_SEQS) if(!std::strcmp(q.name,"drone144")) seq=&q;
    if(!seq || seq->N!=N) throw std::runtime_error("Missing drone144");
    auto frames=baseline::dip_frames(*seq,raw);   // checks every frame's CRC
    const int fields=seq->n_frames-1;
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    const uint8_t *d_frames=gpu::upload(frames);
    Gpu g;
    auto run=[&](const uint8_t *f1,const uint8_t *f2) { g.field(f1,f2); CUDA_CHECK(cudaStreamSynchronize(g.stream)); };

    // ======== correctness, untimed: every drone144 stream field, then 15 adversarial pairs, against the CPU baseline ========
    for(int u=0;u<fields;++u) {
        run(d_frames+size_t(u)*N*N,d_frames+size_t(u+1)*N*N);
        compare(g.out.host,frames.data()+size_t(u)*N*N,frames.data()+size_t(u+1)*N*N,"drone144 field "+std::to_string(u));
    }
    const std::vector<std::vector<uint8_t>> pairs=adversarial_pairs(frames.data()+size_t(fields/2)*N*N);
    uint8_t *d_pair=gpu::device<uint8_t>(2*N*N);
    for(size_t k=0;k<pairs.size();++k) {
        gpu::to_device(d_pair,pairs[k].data(),2*N*N);
        run(d_pair,d_pair+N*N);
        compare(g.out.host,pairs[k].data(),pairs[k].data()+N*N,"adversarial pair "+std::to_string(k));
    }
    CUDA_CHECK(cudaGetLastError());
    std::cout<<"lkpyr PASS fields="<<fields<<" pairs="<<pairs.size()<<" checked="<<checked<<" device="<<gpu::device_name()<<'\n';

    if(args.mode=="bench") {
        // ======== untimed set-up: one CUDA graph per stream field, instantiated before timing ========
        std::vector<cudaGraphExec_t> graphs;
        if(variant=="graph") for(int u=0;u<fields;++u) {
            cudaGraph_t graph; cudaGraphExec_t exec;
            CUDA_CHECK(cudaStreamBeginCapture(g.stream,cudaStreamCaptureModeGlobal));
            g.field(d_frames+size_t(u)*N*N,d_frames+size_t(u+1)*N*N);
            CUDA_CHECK(cudaStreamEndCapture(g.stream,&graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
            graphs.push_back(exec);
        }
        auto timed=[&](int u) {
            if(variant=="graph") CUDA_CHECK(cudaGraphLaunch(graphs[u],g.stream));
            else g.field(d_frames+size_t(u)*N*N,d_frames+size_t(u+1)*N*N);
            CUDA_CHECK(cudaStreamSynchronize(g.stream));
        };
        // ======== timed region: one output = one graph launch (or the 36 stream launches) and its completion ========
        gpu::benchmark([&](int u) {
            timed(u);
            auto end=gpu::ns();
            asm volatile("" : : "g"(g.out.host) : "memory");
            return end;
        },fields,args.seconds,args.windows,dir);
        // ======== check after the windows: the timed path still reproduces every field ========
        for(int u=0;u<fields;++u) { timed(u); compare(g.out.host,frames.data()+size_t(u)*N*N,frames.data()+size_t(u+1)*N*N,"post-window field"); }
    }
    if(args.mode=="profile") {   // profiling study only: no reported number comes from this mode
        const int reps=int(1000*args.seconds);
        cudaEvent_t a,b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
        double wall=0, span=0; float ms;
        for(int rep=0;rep<reps;++rep) {
            int u=rep%fields; auto t0=gpu::ns(); CUDA_CHECK(cudaEventRecord(a,g.stream));
            g.field(d_frames+size_t(u)*N*N,d_frames+size_t(u+1)*N*N);
            CUDA_CHECK(cudaEventRecord(b,g.stream)); CUDA_CHECK(cudaStreamSynchronize(g.stream));
            wall+=(gpu::ns()-t0)/1e6; CUDA_CHECK(cudaEventElapsedTime(&ms,a,b)); span+=ms;
        }
        std::printf("PROFILE field (stream): wall %.4f ms, GPU event span %.4f ms\n",wall/reps,span/reps);
        const dim3 gg(NC), tt(COARSE), tf(FINE);
        auto each=[&](const char *name,int count,std::function<void()> launch) {
            std::printf("  %-16s %.4f ms per launch (graph of 200) x %d per field\n",name,gpu::graph_ms_per_launch(g.stream,200,launch),count);
        };
        each("images",1,[&]{ k_images<<<gg,tf,0,g.stream>>>(g.b,d_frames,d_frames+N*N); });
        each("binom",19,[&]{ k_binom<false><<<gg,tt,0,g.stream>>>(g.b,FU0,FV0,FU1,FV1,3,PLAIN,d_frames,g.out.dev); });
        each("l1_warp",2,[&]{ k_l1_warp<<<gg,tt,0,g.stream>>>(g.b); });
        each("fine_products",2,[&]{ k_fine_products<<<gg,tf,0,g.stream>>>(g.b,d_frames,FU,FV); });
    }
    gpu::write_correctness(dir,"lkpyr",checked,"gpu-"+variant);
    return 0;
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
