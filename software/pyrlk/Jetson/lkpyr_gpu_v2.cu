// lkpyr_gpu_v2.cu — PyrLK on a Jetson GPU, version 2: lkpyr_gpu.cu (version 1) plus two options from the profiling
// study of 22 Oct 2026, each kept only if it measured faster. The measured program of the Jetson Nano PyrLK rows
// (variant `graph small fused`); the AGX Orin kept version 1, where these options were 1% faster and 16% slower.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_gpu_v2.cu). Restructured for review: the
// code both versions share moved to lkpyr_common.cuh, lkpyr_level2.cuh, lkpyr_level1.cuh, lkpyr_fine_solve.cuh and
// lkpyr_checks.hpp, comments and banners added; the device code and the sequence of CUDA calls are unchanged
// (README.md "Identity"). The Jetson timings come from the measured build and are not re-taken here.
//
// Read first: README.md (what is timed; this is the 144 x 144 task, not Cereals v1's 180 x 180), lkpyr_gpu.cu
// (version 1, the same algorithm), then the two options below and Gpu::field().
//
// Timed unit, as for the array and the A53 (stream mode): the new 144 x 144 frame in DRAM (device memory, uploaded
// before timing; the previous frame stays there) to the 48 x 48 field (Fu, Fv) in host-visible memory.
//
//   lkpyr_gpu_v2 FRAMES_BIN OUT verify|bench|profile [seconds=30] [windows=5] [stream|graph] [full|small] [rows|fused]
//
// The options:
//   small  k_images, k_binom and k_fine_products allocate only the shared rows they use (v1 gives every kernel that
//          needs fine rows 12.9 KB, so on the Nano's single SM only 5 such blocks are resident: k_binom<true> ran at
//          0.15 achieved occupancy, k_fine_products at 0.37)
//   fused  the plain binomial rounds of a schedule in one block (the whole 48 x 48 field pair in shared memory)
//          instead of one 48-block launch per round: 9 binomial launches per field instead of 20, 25 launches in
//          all instead of 36. The round that ends a schedule with another step (level-1 set-up, fine set-up,
//          output) stays as it was. Both planes of the ping-pong end as in v1 (the last two rounds are written).
// Measured on the Nano: `graph small fused`.
//
// verify compares every stream field of drone144 (the first 500 frames of FRAMES_BIN) and 15 adversarial pairs with
// the CPU baseline, value for value; bench times the drone144 stream, as the array and the A53 were.
#include "gpu_common.hpp"
#include <cstring>
#include <functional>
#include <iostream>
#include "dip_corpus.hpp"

void lkpyr_reference(const uint8_t *f1,const uint8_t *f2,uint16_t *out48);   // lkpyr_ref.cpp: the CPU baseline

namespace {
#include "lkpyr_common.cuh"

// ---- option small: the shared rows sized per kernel ----
// CoarseRowsT<NR>: NR coarse rows; FineRowsT<NF, NA>: NF fine rows and NA accumulator rows; the accessors and the
// margin zeroing are those of CoarseRows / FineRows (lkpyr_common.cuh). Each instance is its own __shared__ object.
// The same rows, sized per kernel (option small): NR coarse rows; NF fine rows and NA accumulators.
template<int NR> struct CoarseRowsT {
    int32_t c[NR*CW];
    __device__ int32_t *crow(int i) { return c+i*CW+PM; }
};
template<int NF,int NA> struct FineRowsT {
    int16_t f[NF*FW]; int32_t acc[NA*N];
    __device__ int16_t *frow(int i) { return f+i*FW+PM; }
    __device__ int32_t *accum(int i) { return acc+i*N; }
};
template<int NR> __device__ CoarseRowsT<NR> &coarse_rows_t(bool zero_margins=true) {
    __shared__ CoarseRowsT<NR> s;
    if(zero_margins) {
        for(int i=threadIdx.x;i<NR*2*PM;i+=blockDim.x) { int r=i/(2*PM), m=i%(2*PM); s.c[r*CW+(m<PM ? m : PM+NC+m-PM)]=0; }
        __syncthreads();
    }
    return s;
}
template<int NF,int NA> __device__ FineRowsT<NF,NA> &fine_rows_t() {
    __shared__ FineRowsT<NF,NA> s;
    for(int i=threadIdx.x;i<NF*2*PM;i+=blockDim.x) { int r=i/(2*PM), m=i%(2*PM); s.f[r*FW+(m<PM ? m : PM+N+m-PM)]=0; }
    __syncthreads();
    return s;
}

// ---- stages, in the original order (templates are emitted where they are first used) ----
// k_images<SMALL>: version 1's k_images (lkpyr_gpu.cu: the level-1 images, A's fine gradients and their block sums),
// with SMALL = true reserving 3 coarse rows, 1 fine row and 5 accumulators instead of 12, 16 and 6.
template<bool SMALL> __global__ void __launch_bounds__(FINE) k_images(Bufs b,const uint8_t *__restrict__ f1,const uint8_t *__restrict__ f2) {
    auto &s=coarse_rows_t<SMALL ? 3 : NCROW>(); auto &fs=fine_rows_t<SMALL ? 1 : NFROW,SMALL ? 5 : NACC>(); const int Y=blockIdx.x;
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

// level1_prep, fine_prep: version 1's (lkpyr_gpu.cu), templated on the shared-row type so that the small instances
// can call them.
// Level-1 per-PE shift K1 and warp codes from the field row (u, v); B1 shifted by K1 in two stages.
template<class CR> __device__ void level1_prep(const Bufs &b,int Y,CR &s,const int32_t *u,const int32_t *v) {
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

// Fine field F = clip(BIASP + 3 (F1 - BIAS1)) and the block shift K; B shifted per block by (3 Kv, 3 Ku) px.
template<class FR> __device__ void fine_prep(const Bufs &b,int Y,FR &s,const uint8_t *f2,const int32_t *u,const int32_t *v) {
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

// k_binom<TO_FINE, SMALL>: version 1's k_binom (one binomial round, then `then`); SMALL = true reserves only the rows
// it uses: 5 coarse rows, or for the round followed by fine_prep 1 coarse and 1 fine row.
// TO_FINE: the instance for the round followed by fine_prep, the only one that needs fine rows.
template<bool TO_FINE,bool SMALL> __global__ void __launch_bounds__(COARSE) k_binom(Bufs b,int fu,int fv,int gu,int gv,int step,int then,
                                                                       const uint8_t *__restrict__ f2,uint16_t *__restrict__ out48) {
    if(SMALL && TO_FINE) {   // only the binomial scratch row and one fine row
        auto &s=coarse_rows_t<1>(false); const int Y=blockIdx.x;
        binom_row(P(b,fu),P(b,gu),Y,step,s.crow(0)); binom_row(P(b,fv),P(b,gv),Y,step,s.crow(0));
        fine_prep(b,Y,fine_rows_t<1,1>(),f2,P(b,gu)+Y*CS,P(b,gv)+Y*CS);
        return;
    }
    auto &s=coarse_rows_t<SMALL ? 5 : NCROW>(then==L2_TO_L1 || then==L1_NEXT); const int Y=blockIdx.x;
    binom_row(P(b,fu),P(b,gu),Y,step,s.crow(0)); binom_row(P(b,fv),P(b,gv),Y,step,s.crow(0));
    const int32_t *ru=P(b,gu)+Y*CS, *rv=P(b,gv)+Y*CS;
    if(then==L2_TO_L1) {   // F1 = BIAS1 + 3 (F2 - BIASF), then the first level-1 shift and warp codes
        int32_t *u=s.crow(1), *v=s.crow(2);
        FORX(NC) { u[x]=BIAS1+3*(ru[x]-BIASF); v[x]=BIAS1+3*(rv[x]-BIASF); }
        __syncthreads();
        level1_prep(b,Y,s,u,v);
    } else if(then==L1_NEXT) level1_prep(b,Y,s,ru,rv);
    else if(TO_FINE) fine_prep(b,Y,fine_rows_t<NFROW,NACC>(),f2,ru,rv);
    else if(then==OUTPUT) { uint16_t *o=out48+2*Y*NC; FORX(NC) { o[2*x]=uint16_t(ru[x]); o[2*x+1]=uint16_t(rv[x]); } }
}

// k_binom_rounds (option fused): one block of RT = 960 threads; thread (x, y0) handles column x of rows y0, y0 + 20,
// y0 + 40. It loads both field planes into shared memory (A: 2 x 48 x 48 int32), runs nr <= 4 rounds there, each
// exactly binom_row's two passes (along y into T, then along x back into A), and writes the results of the last two
// rounds to the planes k_binom's ping-pong would have left them in. Same integer operations in the same order per
// element, so the same field. 36,864 bytes of shared memory.
// Option fused: NR plain binomial rounds (steps s[0..NR-1]) of the field pair (fu, fv) -> ... in one block, the
// planes in shared memory. Round r writes plane g if r is odd (1-based), else f, as k_binom's ping-pong does; the
// results of the last two rounds go to their planes, so both planes end as after NR k_binom launches.
constexpr int RY=20, RT=RY*NC, NN=NC*NC;   // one thread per column x and per row group: rows y0, y0 + 20, ...
__global__ void __launch_bounds__(RT) k_binom_rounds(Bufs b,int fu,int fv,int gu,int gv,int4 steps,int nr) {
    __shared__ int32_t A[2][NN], T[2][NN];
    const int st[4]={steps.x,steps.y,steps.z,steps.w};
    const int x=threadIdx.x%NC, y0=threadIdx.x/NC;
    for(int c=0;c<2;++c) { const int32_t *src=P(b,c ? fv : fu); for(int Y=y0;Y<NC;Y+=RY) A[c][Y*NC+x]=src[Y*CS+x]; }
    __syncthreads();
    for(int r=0;r<nr;++r) {
        const int s=st[r];
        for(int c=0;c<2;++c) for(int Y=y0;Y<NC;Y+=RY) {   // binom_row's first pass: along y, the centre row where y +- s is outside
            const int j=Y*NC+x; const int32_t m=A[c][j], lo=Y-s>=0 ? A[c][j-s*NC] : m, hi=Y+s<NC ? A[c][j+s*NC] : m;
            T[c][j]=(lo+2*m+hi+2)>>2;
        }
        __syncthreads();
        for(int c=0;c<2;++c) for(int Y=y0;Y<NC;Y+=RY) {   // second pass: along x
            const int j=Y*NC+x; const int32_t *t=T[c]+j;
            A[c][j]=x<s ? (3*t[0]+t[s]+2)>>2 : x>=NC-s ? (t[-s]+3*t[0]+2)>>2 : (t[-s]+2*t[0]+t[s]+2)>>2;
        }
        __syncthreads();
        if(r>=nr-2) {   // round r+1 (1-based) went to g if odd
            const bool g=(r+1)&1;
            for(int c=0;c<2;++c) { int32_t *dst=P(b,c ? (g ? gv : fv) : (g ? gu : fu)); for(int Y=y0;Y<NC;Y+=RY) dst[Y*CS+x]=A[c][Y*NC+x]; }
        }
    }
}

#include "lkpyr_level1.cuh"

// k_fine_products<SMALL>: version 1's k_fine_products (lkpyr_gpu.cu: upsample, quarter-pixel warp of BS, time
// difference, products summed per PE); SMALL = true reserves 2 coarse rows, 12 fine rows and 2 accumulators.
// One fine iteration, products half: upsample the field to the PE's 3x3 pixels, residual codes, quarter-pixel
// warp of BS (two-stage gather), it = (bw4 - 4 A) >> 1, products with the fixed gradients summed per block.
template<bool SMALL> __global__ void __launch_bounds__(FINE) k_fine_products(Bufs b,const uint8_t *__restrict__ f1,int fu_id,int fv_id) {
    auto &s=coarse_rows_t<SMALL ? 2 : NCROW>(); auto &fs=fine_rows_t<SMALL ? 12 : NFROW,SMALL ? 2 : NACC>(); const int Y=blockIdx.x;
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

// The GPU state, as in version 1, with the two options. field() issues one field's launches in version 1's order;
// with `fused`, schedule() puts a schedule's plain rounds into one k_binom_rounds launch: 25 launches per field
// (k_images, k_box, k_pre, k_l2_products, k_l2_solve, k_median_y; rounds 2 (1 fused + 1); twice k_l1_warp,
// k_l1_solve, k_median_y, rounds 2; k_fine_products, k_fine_solve, rounds 1, k_fine_products, k_fine_solve, rounds 2).
struct Gpu {
    cudaStream_t stream; Bufs b; bool small=false, fused=false;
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
            if(then==L1_TO_FINE) { if(small) k_binom<true,true><<<g,t,0,st>>>(b,fu,fv,gu,gv,step,then,f2,out.dev);
                                   else k_binom<true,false><<<g,t,0,st>>>(b,fu,fv,gu,gv,step,then,f2,out.dev); }
            else if(small) k_binom<false,true><<<g,t,0,st>>>(b,fu,fv,gu,gv,step,then,f2,out.dev);
            else k_binom<false,false><<<g,t,0,st>>>(b,fu,fv,gu,gv,step,then,f2,out.dev);
            std::swap(fu,gu); std::swap(fv,gv);
        };
        // A schedule of rounds S (zero-terminated), the last followed by `last`; option fused: its plain rounds in
        // one k_binom_rounds launch.
        auto schedule=[&](const int *S,int last) {
            int n=0; while(S[n]) ++n;
            const int np=last==PLAIN ? n : n-1;
            if(!fused || np<2) { for(int i=0;i<n;++i) binom(S[i],i+1<n ? PLAIN : last); return; }
            if(np>4) throw std::runtime_error("at most 4 fused rounds");
            const int4 steps=make_int4(S[0],S[1],np>2 ? S[2] : 0,np>3 ? S[3] : 0);
            k_binom_rounds<<<1,RT,0,st>>>(b,fu,fv,gu,gv,steps,np);
            if(np&1) { std::swap(fu,gu); std::swap(fv,gv); }
            if(last!=PLAIN) binom(S[n-1],last);
        };
        if(small) k_images<true><<<g,tf,0,st>>>(b,f1,f2); else k_images<false><<<g,tf,0,st>>>(b,f1,f2);
        k_box<<<g,t,0,st>>>(b);
        k_pre<<<g,t,0,st>>>(b);
        k_l2_products<<<g,t,0,st>>>(b);
        k_l2_solve<<<g,t,0,st>>>(b);
        k_median_y<<<g,t,0,st>>>(b,fu,fv,3,BIASF);
        schedule(SCHED2,L2_TO_L1);
        for(int it=0;it<2;++it) {
            k_l1_warp<<<g,t,0,st>>>(b);
            k_l1_solve<<<g,t,0,st>>>(b);
            k_median_y<<<g,t,0,st>>>(b,fu,fv,1,BIAS1);
            schedule(SCHED1,it==0 ? L1_NEXT : L1_TO_FINE);
        }
        fu=FU; fv=FV; gu=FU1; gv=FV1;   // the fine field lives in FU / FV (written by fine_prep)
        for(int it=0;it<2;++it) {
            if(it>0) schedule(SCHED0,PLAIN);
            if(small) k_fine_products<true><<<g,tf,0,st>>>(b,f1,fu,fv); else k_fine_products<false><<<g,tf,0,st>>>(b,f1,fu,fv);
            k_fine_solve<<<g,t,0,st>>>(b,fu,fv);
        }
        schedule(SCHED0,OUTPUT);
    }
};

#include "lkpyr_checks.hpp"
} // namespace

int main(int argc,char **argv) try {
    // ======== untimed set-up: arguments, frames (CRC-checked) to device memory, GPU state ========
    const char *usage="usage: lkpyr_gpu_v2 FRAMES_BIN OUT verify|bench|profile [seconds=30] [windows=5] [stream|graph] [full|small] [rows|fused]";
    if(argc<4) throw std::runtime_error(usage);
    std::string frames_bin=argv[1], dir=argv[2];
    gpu::Args args; args.parse(argc,argv,3,usage);
    std::string variant=argc>6 ? argv[6] : "graph";
    if(variant!="stream" && variant!="graph") throw std::runtime_error(usage);
    const std::string rows=argc>7 ? argv[7] : "full", rounds=argc>8 ? argv[8] : "rows";
    if((rows!="full" && rows!="small") || (rounds!="rows" && rounds!="fused")) throw std::runtime_error(usage);
    gpu::make_dirs(dir);
    auto raw=gpu::read<uint8_t>(frames_bin);
    const DipSeq *seq=nullptr;
    for(const auto &q:DIP_SEQS) if(!std::strcmp(q.name,"drone144")) seq=&q;
    if(!seq || seq->N!=N) throw std::runtime_error("Missing drone144");
    auto frames=baseline::dip_frames(*seq,raw);   // checks every frame's CRC
    const int fields=seq->n_frames-1;
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    const uint8_t *d_frames=gpu::upload(frames);
    Gpu g; g.small=rows=="small"; g.fused=rounds=="fused";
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
        // ======== timed region: one output = one graph launch (or the 25 stream launches) and its completion ========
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
        each("images",1,[&]{ k_images<false><<<gg,tf,0,g.stream>>>(g.b,d_frames,d_frames+N*N); });
        each("binom",19,[&]{ k_binom<false,false><<<gg,tt,0,g.stream>>>(g.b,FU0,FV0,FU1,FV1,3,PLAIN,d_frames,g.out.dev); });
        each("l1_warp",2,[&]{ k_l1_warp<<<gg,tt,0,g.stream>>>(g.b); });
        each("fine_products",2,[&]{ k_fine_products<false><<<gg,tf,0,g.stream>>>(g.b,d_frames,FU,FV); });
        each("small images",1,[&]{ k_images<true><<<gg,tf,0,g.stream>>>(g.b,d_frames,d_frames+N*N); });
        each("small binom",19,[&]{ k_binom<false,true><<<gg,tt,0,g.stream>>>(g.b,FU0,FV0,FU1,FV1,3,PLAIN,d_frames,g.out.dev); });
        each("rounds x3",0,[&]{ k_binom_rounds<<<1,RT,0,g.stream>>>(g.b,FU0,FV0,FU1,FV1,make_int4(3,6,9,0),3); });
        each("small fine_prod",2,[&]{ k_fine_products<true><<<gg,tf,0,g.stream>>>(g.b,d_frames,FU,FV); });
    }
    gpu::write_correctness(dir,"lkpyr",checked,"gpu-"+variant+"-"+rows+"-"+rounds);
    return 0;
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
