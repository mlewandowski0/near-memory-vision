// lkpyr_level2.cuh — the PyrLK stages from the level-1 images to the level-2 field, shared by both GPU programs:
// k_box, k_pre, k_l2_products, k_l2_solve and k_median_y (also used at level 1).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_gpu.cu and lkpyr_gpu_v2.cu, where these
// kernels appear identically). Moved here and commented for review; the device code is unchanged.
//
// Included by lkpyr_gpu.cu and lkpyr_gpu_v2.cu right after their k_images, inside the anonymous namespace, so the
// kernels keep their original order. Every kernel: grid 48 (one block per PE row Y), 64 threads (COARSE) striding
// over the row's 48 PEs; planes as in lkpyr_common.cuh. Integer arithmetic only.

// k_box: TA, TB = the 3 x 3 box of A1, B1, (sum + 4) >> 3 as in the reference (the smoothing before level 2);
// GX1, GY1 = central differences of A1, zero on the outer ring of PEs; their products windowed over 5 PEs along x
// into H1XX, H1YY, H1XY; and SFXX, SFYY, SFXY = the fine gradient products (HF*, from k_images) summed over 3 PE rows,
// completing the fine level's 3 x 3-PE (9 x 9-pixel) window.
__global__ void __launch_bounds__(COARSE) k_box(Bufs b) {
    CoarseRows &s=coarse_rows(); const int Y=blockIdx.x;
    for(int k=0;k<2;++k) {
        const int32_t *c=P(b,k ? B1 : A1)+Y*CS, *u=c-CS, *d=c+CS;
        int32_t *o=P(b,k ? TB : TA)+Y*CS;
        FORX(NC) o[x]=(u[x-1]+u[x]+u[x+1]+c[x-1]+c[x]+c[x+1]+d[x-1]+d[x]+d[x+1]+4)>>3;
    }
    const int32_t *a=P(b,A1)+Y*CS;
    int32_t *gx=P(b,GX1)+Y*CS, *gy=P(b,GY1)+Y*CS;
    int32_t *pxx=s.crow(0), *pyy=s.crow(1), *pxy=s.crow(2);
    FORX(NC) {
        int32_t vx=0, vy=0;
        if(Y>=1 && Y<NC-1 && x>=1 && x<NC-1) { vx=a[x+1]-a[x-1]; vy=a[x+CS]-a[x-CS]; }
        gx[x]=vx; gy[x]=vy; pxx[x]=vx*vx; pyy[x]=vy*vy; pxy[x]=vx*vy;
    }
    __syncthreads();
    xwin5(pxx,P(b,H1XX),Y,1); xwin5(pyy,P(b,H1YY),Y,1); xwin5(pxy,P(b,H1XY),Y,1);
    for(int k=0;k<3;++k) {
        const int32_t *c=P(b,HFXX+k)+Y*CS;
        int32_t *o=P(b,SFXX+k)+Y*CS;
        FORX(NC) o[x]=c[x-CS]+c[x]+c[x+CS];
    }
}

// k_pre: A2, B2 = one binomial round of TA, TB at step 3 (level 2 lives on the 48 x 48 grid at a spacing of 3 PEs);
// S1XX, S1YY, S1XY = H1* summed over 5 rows: level 1's 5 x 5 structure-tensor sums, used by both level-1 solves.
__global__ void __launch_bounds__(COARSE) k_pre(Bufs b) {
    CoarseRows &s=coarse_rows(false); const int Y=blockIdx.x;
    binom_row(P(b,TA),P(b,A2),Y,3,s.crow(0));
    binom_row(P(b,TB),P(b,B2),Y,3,s.crow(0));
    for(int k=0;k<3;++k) ywin5(P(b,H1XX+k),P(b,S1XX+k)+Y*CS,Y,1);
}

// k_l2_products: level-2 gradients gx, gy = differences of A2 at +-3 PEs and the time difference gt = 2 (B2 - A2),
// all zero where a +-3 neighbour is outside; the five products gx gx, gy gy, gx gy, gx gt, gy gt windowed over 5 taps
// at step 3 along x into the planes H2[k] (level-1 planes that are dead by now).
__global__ void __launch_bounds__(COARSE) k_l2_products(Bufs b) {
    CoarseRows &s=coarse_rows(); const int Y=blockIdx.x;
    int32_t *p[5];
    for(int k=0;k<5;++k) p[k]=s.crow(k);
    const int32_t *a=P(b,A2)+Y*CS, *bb=P(b,B2)+Y*CS;
    FORX(NC) {   // zero where a +-3 neighbour is outside
        int32_t gx=0, gy=0, gt=0;
        if(Y>=3 && Y<NC-3 && x>=3 && x<NC-3) { gx=a[x+3]-a[x-3]; gy=a[x+3*CS]-a[x-3*CS]; gt=2*bb[x]-2*a[x]; }
        p[0][x]=gx*gx; p[1][x]=gy*gy; p[2][x]=gx*gy; p[3][x]=gx*gt; p[4][x]=gy*gt;
    }
    __syncthreads();
    for(int k=0;k<5;++k) xwin5(p[k],P(b,H2[k]),Y,3);
}

// k_l2_solve: the five sums windowed along y (5 taps, step 3) into shared rows, the 2 x 2 solve per PE (qu, qv in
// Q.7, block floating point, gate det > trace), then the median along x (step 3) into MTU, MTV.
__global__ void __launch_bounds__(COARSE) k_l2_solve(Bufs b) {
    CoarseRows &s=coarse_rows(); const int Y=blockIdx.x;
    int32_t *S[5];
    for(int k=0;k<5;++k) { S[k]=s.crow(k); ywin5(P(b,H2[k]),S[k],Y,3); }
    int32_t *gu=s.crow(5), *gv=s.crow(6);
    FORX(NC) solve(S[0][x],S[1][x],S[2][x],S[3][x],S[4][x],gu[x],gv[x]);
    __syncthreads();
    median_x(gu,P(b,MTU),Y,3); median_x(gv,P(b,MTV),Y,3);
}

// k_median_y: the median along y at `step` plus `bias`, from MTU, MTV into the field planes fu, fv. Level 2: step 3,
// BIASF; level 1: step 1, BIAS1.
__global__ void __launch_bounds__(COARSE) k_median_y(Bufs b,int fu,int fv,int step,int bias) {
    const int Y=blockIdx.x;
    median_y(P(b,MTU),P(b,fu),Y,step,bias); median_y(P(b,MTV),P(b,fv),Y,step,bias);
}
