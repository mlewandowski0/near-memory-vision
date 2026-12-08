// lkpyr_fine_solve.cuh — the solve half of a fine PyrLK iteration, shared by both GPU programs (k_fine_solve), and
// the end of the device code.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_gpu.cu and lkpyr_gpu_v2.cu, where this
// kernel appears identically). Moved here and commented for review; the device code is unchanged.
//
// Included by lkpyr_gpu.cu and lkpyr_gpu_v2.cu after their k_fine_products, inside the anonymous namespace.

// k_fine_solve: grid 48, 64 threads striding over the row's PEs. Sxt, Syt = HXT, HYT summed over 3 PE rows (the
// fine window is 3 x 3 PEs = 9 x 9 pixels); the 2 x 2 solve with the hoisted SFXX, SFYY, SFXY; then the field is
// updated in place: C = the block shift's centre (CUB, CVB) - BIASF, the residual F - C clamped to [FMIN, FMAX] and
// rounded to a quarter pixel (fq), and F = clamp(C + 32 fq + q, 0, 4095).
// One fine iteration, solve half: 3-tap window along y, solve with the hoisted Sxx, Syy, Sxy, update F in place.
__global__ void __launch_bounds__(COARSE) k_fine_solve(Bufs b,int fu_id,int fv_id) {
    const int Y=blockIdx.x;
    const int32_t *hxt=P(b,HXT)+Y*CS, *hyt=P(b,HYT)+Y*CS;
    const int32_t *sxx=P(b,SFXX)+Y*CS, *syy=P(b,SFYY)+Y*CS, *sxy=P(b,SFXY)+Y*CS;
    const int32_t *cu=P(b,CUB)+Y*CS, *cv=P(b,CVB)+Y*CS;
    int32_t *Fu=P(b,fu_id)+Y*CS, *Fv=P(b,fv_id)+Y*CS;
    FORX(NC) {
        int32_t qu, qv;
        solve(sxx[x],syy[x],sxy[x],hxt[x-CS]+hxt[x]+hxt[x+CS],hyt[x-CS]+hyt[x]+hyt[x+CS],qu,qv);
        const int Cu=cu[x]-BIASF, Cv=cv[x]-BIASF;
        const int fqu=(clampi(Fu[x]-Cu,FMIN,FMAX)+16)>>5, fqv=(clampi(Fv[x]-Cv,FMIN,FMAX)+16)>>5;
        Fu[x]=clampi(Cu+(fqu<<5)+qu,0,4095); Fv[x]=clampi(Cv+(fqv<<5)+qv,0,4095);
    }
}
#undef FORX
