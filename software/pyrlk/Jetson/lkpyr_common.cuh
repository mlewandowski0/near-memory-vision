// lkpyr_common.cuh — what both PyrLK GPU programs share before their first kernel: sizes and fixed-point constants,
// the plane pool in device memory, the blocks' shared rows, the exact integer helpers (median, quotient, the 2 x 2
// solve) and the row functions every stage is built from.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/lkpyr_gpu.cu and lkpyr_gpu_v2.cu, where this
// code appears identically). Moved here and commented for review; the device code is unchanged (README.md "Identity").
//
// Included once by lkpyr_gpu.cu and by lkpyr_gpu_v2.cu, inside their anonymous namespace (one translation unit each,
// as measured). The stage kernels follow, in the original order, split between the program files and
// lkpyr_level2.cuh, lkpyr_level1.cuh and lkpyr_fine_solve.cuh (README.md "Kernels").
//
// The algorithm (lkpyr_cpu::Lkpyr in cpu_lkpyr.hpp, the A53 baseline, which computes exactly the integer algorithm of
// the C reference pyr::reference_lkpyr): pyramidal Lucas-Kanade flow from frame A (f1) to frame B (f2), 144 x 144
// pixels, on a 48 x 48 grid of "PEs" (each owns 3 x 3 pixels). Level 1 is the 48 x 48 image of 3 x 3 block means;
// level 2 is a smoothed level 1 read at a spacing of 3 PEs (a dilated grid, not a smaller image). The field is
// estimated at level 2 (one solve), refined at level 1 (two solves after an integer shift and a quarter-PE warp of B)
// and at the fine level (two block solves, each PE's 3 x 3 pixels warped by quarter pixels), with a separable median
// and binomial smoothing rounds in between. Every quantity is an integer: flows are Q.7 fixed point with a bias
// (BIASF at level 2, BIAS1 at level 1, BIASP at the fine level), clamped to 12 bits.
//
// Mapping: every stage is one kernel with one thread block per PE row Y (grid 48); the threads of a block loop over
// the row's 48 PEs (COARSE = 64 threads) or 144 pixels (FINE = 144 threads). The CPU's per-thread scratch rows become
// the block's shared rows. Exactness: integer arithmetic only, int32 throughout; cpu_lkpyr.hpp's header gives the
// bounds (windowed sums < 2^24, normalised sums within 12 bits, so det and the numerators stay below 2^23), and right
// shifts of negative values floor, as in the reference.

// ---- sizes and constants (the CPU baseline's, cpu_lkpyr.hpp) ----
//   N = 144 pixels per side, NC = 48 PEs per side, R = 3 pixels per PE per side
//   QF = 7: flows and quotients in Q.7; WS = 12: the solve normalises its sums to 12 bits; |quotient| <= QCLIP
//   BIASF, BIAS1, BIASP: the bias of a flow component at level 2, level 1 and the fine level (4, 16, 16 units)
//   FMIN, FMAX: the fine residual's clamp (bias 4 px, +-2 px); KMAX1, K1MAX, KMAXB: shift limits
//   SCHED2, SCHED1, SCHED0: the binomial rounds' steps after the level-2, level-1 and fine solves (zero-terminated)
constexpr int N=144, NC=48, R=3;
constexpr int QF=7, WS=12, QCLIP=1<<QF;
constexpr int BIASF=4<<QF, BIAS1=16<<QF, BIASP=16<<QF;
constexpr int FMIN=2<<QF, FMAX=6<<QF;
constexpr int KMAX1=2, K1MAX=6, KMAXB=4;
constexpr int SCHED0[]={1,2,3,0}, SCHED1[]={1,2,3,4,6,0}, SCHED2[]={3,6,9,12,0};
constexpr int CM=8, CS=NC+2*CM, CSIZE=CS*CS;   // coarse planes: stride 64, 8-element zero margins
constexpr int BM=8, BSS=N+2*BM;                // fine B shifted per block: stride 160, 8-pixel zero margin
constexpr int PM=16, CW=NC+2*PM, FW=N+2*PM;    // shared rows: 16-element zero margins
constexpr int NCROW=12, NFROW=16, NACC=6;
constexpr int FINE=N, COARSE=64;   // threads: kernels with 144-pixel rows, and those with 48-PE rows only
constexpr int NOUT=NC*NC*2;

// The pool of 48 x 48 int32 planes (each CSIZE = 64 x 64 with an 8-element zero margin, never written, so a read up
// to 8 PEs outside the array returns the reference's zero fill). A1, B1: level-1 images of A and B; TA, TB: their
// 3 x 3 box means; A2, B2: level 2; GX1, GY1: level-1 gradients of A; H*: products windowed along x, S*: windowed
// along y too (1 = level 1, F = fine); HXT, HYT: the time products; MTU, MTV: the median along x; FU0/FV0, FU1/FV1:
// the ping-pong field planes; BS1: B1 shifted by K1; BASE*, K*1, W*1: level-1 warp base, integer and quarter codes;
// KUB, KVB, CUB, CVB: the fine block shift and its centre; FU, FV: the fine field. NPLANES = the count.
enum Plane {
    A1, B1, TA, TB, A2, B2, GX1, GY1, H1XX, H1YY, H1XY, S1XX, S1YY, S1XY, HFXX, HFYY, HFXY, SFXX, SFYY, SFXY,
    HXT, HYT, MTU, MTV, FU0, FV0, FU1, FV1, BS1, BASEU, BASEV, KU1, KV1, WU1, WV1, KUB, KVB, CUB, CVB, FU, FV, NPLANES
};
__constant__ int H2[5]={H1XX,H1YY,H1XY,HXT,HYT};   // the level-2 window rows reuse dead level-1 planes

// The device buffers: the plane pool, the fine gradients of A (ix, iy: int16, 144 x 144) and B shifted per block
// (bs: int16, 160 x 160 with an 8-pixel zero margin). P(b, id) is plane id's (0, 0); BSP(b) is bs's (0, 0).
struct Bufs { int32_t *pool; int16_t *ix, *iy, *bs; };
__device__ __forceinline__ int32_t *P(const Bufs &b,int id) { return b.pool+size_t(id)*CSIZE+CM*CS+CM; }
__device__ __forceinline__ int16_t *BSP(const Bufs &b) { return b.bs+BM*BSS+BM; }

// The block's shared rows. As on the CPU, every interior is written before it is read and only the zero margins
// are relied on, so a kernel zeroes just the margins, and only if it reads any (zero_margins). Coarse rows
// (3.8 KB) and fine rows are separate allocations, so the many coarse-only kernels keep more blocks resident.
struct CoarseRows {
    int32_t c[NCROW*CW];
    __device__ int32_t *crow(int i) { return c+i*CW+PM; }
};
struct FineRows {
    int16_t f[NFROW*FW]; int32_t acc[NACC*N];
    __device__ int16_t *frow(int i) { return f+i*FW+PM; }
    __device__ int32_t *accum(int i) { return acc+i*N; }
};
__device__ CoarseRows &coarse_rows(bool zero_margins=true) {
    __shared__ CoarseRows s;
    if(zero_margins) {
        for(int i=threadIdx.x;i<NCROW*2*PM;i+=blockDim.x) { int r=i/(2*PM), m=i%(2*PM); s.c[r*CW+(m<PM ? m : PM+NC+m-PM)]=0; }
        __syncthreads();
    }
    return s;
}
__device__ FineRows &fine_rows() {
    __shared__ FineRows s;
    for(int i=threadIdx.x;i<NFROW*2*PM;i+=blockDim.x) { int r=i/(2*PM), m=i%(2*PM); s.f[r*FW+(m<PM ? m : PM+N+m-PM)]=0; }
    __syncthreads();
    return s;
}
// FORX(n): the block's threads stride over x = 0 .. n - 1.
#define FORX(n) for(int x=threadIdx.x;x<(n);x+=blockDim.x)

// clamp, the median of three, and the clipped quotient |num| << 7 / det (a >= det is the clip, so no divide by a
// larger value); solve: block floating point to WS bits, Cramer's rule for the 2 x 2 Lucas-Kanade system, the gate
// det > trace. All as in the reference, rule for rule.
__device__ __forceinline__ int clampi(int v,int lo,int hi) { return v<lo ? lo : v>hi ? hi : v; }
__device__ __forceinline__ int med3(int lo,int c,int hi) { return max(min(lo,c),min(max(lo,c),hi)); }
__device__ __forceinline__ int32_t quot(int32_t num,int32_t det) {
    const int32_t a=num<0 ? -num : num;
    const int32_t q=a>=det ? QCLIP : (a<<QF)/det;
    return num<0 ? -q : q;
}
__device__ __forceinline__ void solve(int32_t sxx,int32_t syy,int32_t sxy,int32_t sxt,int32_t syt,int32_t &qu,int32_t &qv) {
    const uint32_t mx=uint32_t(abs(sxx))|uint32_t(abs(syy))|uint32_t(abs(sxy))|uint32_t(abs(sxt))|uint32_t(abs(syt));
    const int bl=mx ? 32-__clz(int(mx)) : 0;
    const int sh=bl>WS-1 ? bl-(WS-1) : 0;
    sxx>>=sh; syy>>=sh; sxy>>=sh; sxt>>=sh; syt>>=sh;   // arithmetic shift: floors, as in the reference
    const int32_t det=sxx*syy-sxy*sxy;
    if(!(det>sxx+syy)) { qu=qv=0; return; }
    qu=quot(sxy*syt-syy*sxt,det);
    qv=quot(sxy*sxt-sxx*syt,det);
}

// binom_row: one binomial round at step s, (1 2 1) / 4 with rounding, along y (an outside neighbour counts as the
//   centre) into the shared row t, then along x (the same edge rule: 3 c + n at the edges) into the output plane.
// median_y / median_x: the separable 3-tap median at step s (zero outside); median_y adds the level's bias.
// xwin5 / ywin5: the 5-tap box sum at step s along x / y (the zero margins give the zero fill).
// ---- row functions: every thread of the block calls them; each ends with the block synchronised ----
__device__ void binom_row(const int32_t *in,int32_t *out,int Y,int s,int32_t *t) {
    const int32_t *c=in+Y*CS, *lo=Y-s>=0 ? c-s*CS : c, *hi=Y+s<NC ? c+s*CS : c;
    FORX(NC) t[x]=(lo[x]+2*c[x]+hi[x]+2)>>2;
    __syncthreads();
    int32_t *o=out+Y*CS;
    FORX(NC) o[x]=x<s ? (3*t[x]+t[x+s]+2)>>2 : x>=NC-s ? (t[x-s]+3*t[x]+2)>>2 : (t[x-s]+2*t[x]+t[x+s]+2)>>2;
    __syncthreads();
}
__device__ void median_y(const int32_t *mt,int32_t *F,int Y,int s,int bias) {
    const int32_t *c=mt+Y*CS, *lo=c-s*CS, *hi=c+s*CS;
    int32_t *o=F+Y*CS;
    FORX(NC) o[x]=med3(lo[x],c[x],hi[x])+bias;
    __syncthreads();
}
__device__ void median_x(const int32_t *g,int32_t *mt,int Y,int s) {
    int32_t *o=mt+Y*CS;
    FORX(NC) o[x]=med3(g[x-s],g[x],g[x+s]);
    __syncthreads();
}
__device__ void xwin5(const int32_t *p,int32_t *h,int Y,int s) {
    int32_t *o=h+Y*CS;
    FORX(NC) o[x]=p[x-2*s]+p[x-s]+p[x]+p[x+s]+p[x+2*s];
    __syncthreads();
}
__device__ void ywin5(const int32_t *h,int32_t *o,int Y,int s) {
    const int32_t *c=h+Y*CS;
    FORX(NC) o[x]=c[x-2*s*CS]+c[x-s*CS]+c[x]+c[x+s*CS]+c[x+2*s*CS];
    __syncthreads();
}

// What follows the last binomial round of a schedule (k_binom's `then`): nothing, the level-2 to level-1 step, the
// next level-1 set-up, the fine set-up, or the output.
enum Then { PLAIN, L2_TO_L1, L1_NEXT, L1_TO_FINE, OUTPUT };
