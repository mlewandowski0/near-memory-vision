// lkpyr_level1.cuh — the level-1 Lucas-Kanade iteration of PyrLK, shared by both GPU programs: k_l1_warp and
// k_l1_solve (each run twice per field, before k_median_y and a schedule of binomial rounds).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_gpu.cu and lkpyr_gpu_v2.cu, where these
// kernels appear identically). Moved here and commented for review; the device code is unchanged.
//
// Included by lkpyr_gpu.cu and lkpyr_gpu_v2.cu after their k_binom, inside the anonymous namespace (original order).
// Both kernels: grid 48 (one block per PE row Y), 64 threads striding over the row's 48 PEs. Inputs from level1_prep
// (in the program files): BS1 = B1 shifted by the integer shift K1, and per PE the remaining shift as a quarter-PE
// code: integer part KU1, KV1 and quarter WU1, WV1 (0..3).

// k_l1_warp: B1 warped to A1 by the quarter-PE remainder, bilinearly, in two gathers (as the reference): each PE
// first takes rows Y + kv and Y + kv + 1 of BS1 at its own column into shared rows x0, x1, then columns x + ku and
// x + ku + 1 of those rows: ya, yb (upper), yc, yd (lower). r0 = 4 ya + wu (yb - ya), r1 likewise, and
// gt = ((4 r0 + wv (r1 - r0)) >> 3) - 2 A1, the time difference at twice the scale (the warped value is 16 B).
// The products gx gt, gy gt with the level-1 gradients, windowed over 5 PEs along x, into HXT, HYT.
__global__ void __launch_bounds__(COARSE) k_l1_warp(Bufs b) {
    CoarseRows &s=coarse_rows(); const int Y=blockIdx.x;
    int32_t *x0=s.crow(0), *x1=s.crow(1), *pxt=s.crow(2), *pyt=s.crow(3);
    const int32_t *bs1=P(b,BS1)+Y*CS, *ku=P(b,KU1)+Y*CS, *kv=P(b,KV1)+Y*CS;
    const int32_t *wu=P(b,WU1)+Y*CS, *wv=P(b,WV1)+Y*CS, *a=P(b,A1)+Y*CS;
    const int32_t *gx=P(b,GX1)+Y*CS, *gy=P(b,GY1)+Y*CS;
    FORX(NC) { x0[x]=bs1[kv[x]*CS+x]; x1[x]=bs1[(kv[x]+1)*CS+x]; }
    __syncthreads();
    FORX(NC) {
        const int k=ku[x];
        const int ya=x0[x+k], yb=x0[x+k+1], yc=x1[x+k], yd=x1[x+k+1];
        const int r0=4*ya+wu[x]*(yb-ya), r1=4*yc+wu[x]*(yd-yc);
        const int gt=((4*r0+wv[x]*(r1-r0))>>3)-2*a[x];
        pxt[x]=gx[x]*gt; pyt[x]=gy[x]*gt;
    }
    __syncthreads();
    xwin5(pxt,P(b,HXT),Y,1); xwin5(pyt,P(b,HYT),Y,1);
}

// k_l1_solve: Sxt, Syt = HXT, HYT windowed over 5 rows; the 2 x 2 solve with the hoisted S1XX, S1YY, S1XY; the new
// field = warp base + increment - BIAS1, then the median along x (step 1) into MTU, MTV.
__global__ void __launch_bounds__(COARSE) k_l1_solve(Bufs b) {
    CoarseRows &s=coarse_rows(); const int Y=blockIdx.x;
    int32_t *sxt=s.crow(0), *syt=s.crow(1), *gu=s.crow(5), *gv=s.crow(6);
    ywin5(P(b,HXT),sxt,Y,1); ywin5(P(b,HYT),syt,Y,1);
    const int32_t *sxx=P(b,S1XX)+Y*CS, *syy=P(b,S1YY)+Y*CS, *sxy=P(b,S1XY)+Y*CS;
    const int32_t *bu=P(b,BASEU)+Y*CS, *bv=P(b,BASEV)+Y*CS;
    FORX(NC) {
        int32_t qu, qv;
        solve(sxx[x],syy[x],sxy[x],sxt[x],syt[x],qu,qv);
        gu[x]=bu[x]+qu-BIAS1; gv[x]=bv[x]+qv-BIAS1;
    }
    __syncthreads();
    median_x(gu,P(b,MTU),Y,1); median_x(gv,P(b,MTV),Y,1);
}
