// gbp_kernels.cuh — the device code of the GBP-DFF GPU port (gbp_gpu): the focus stage, the restriction of the
// unaries to the three levels, and Gaussian belief propagation on the 8 x 8, 48 x 48 and 96 x 96 grids.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/gbp_gpu.cu). Split from that file and commented
// for review; the device code is unchanged (identical SASS and PTX, README.md "Identity").
//
// Included once, by gbp_gpu.cu, inside its anonymous namespace (one translation unit, as measured).
// Read first: message() (the integer message rule), then k_iterate() (one iteration of a fine level), then k_coarse()
// (the fused 8 x 8 + 48 x 48 block the Nano runs); the README's "Kernels" table gives each launch shape per variant.
//
// The task (gbp_cpu.cpp --focus-stack --mode integer, the A53 reference): a 32-slice focal stack of 96 x 96 pixels.
//   1. Focus: per pixel, the modified Laplacian |2c - up - down| + |2c - left - right| of every slice (zero padding);
//      the peak value and the earliest slice that reaches it (the label).
//   2. Selection: a pixel takes part if its peak is > 0 and among the top quarter of peaks (the CPU's nth_element).
//   3. Unaries per node: lu = 1 + 21333 count, eu = 248 + 21333 * 16 * (sum of selected labels), where a node of
//      level 96 / 48 / 8 covers 1 / 2 x 2 / 12 x 12 pixels.
//   4. Belief propagation, four-connected, coarse to fine: level 8 (20 iterations from zero messages), level 48 (40
//      iterations, warm-started from level 8's final messages and means), level 96 (5 iterations, warm-started from
//      level 48). Output: every 96 x 96 node's belief mean mu = floor(eb / lb), in Q4 (label x 16), as uint16.
// Every message is a (precision, mean) pair: lm (precision), mm (mean). A belief is (lb, eb, mu): precision, precision
// times mean, and the mean floor(eb / lb).
//
// Exactness. The CPU computes in uint64, but every value fits a narrower type, so state is stored compactly and all
// arithmetic is 32-bit (exact, since nothing overflows):
//   - a node covers count <= f^2 pixels (144, 4, 1 at levels 8, 48, 96) with labels <= 31, so
//     lu = 1 + 21333 count <= 3,071,953 and eu = 248 + 341,328 sum <= 1,523,688,440, a unary mean <= 496;
//   - a message precision nl = floor(a cl / (a + cl)) < a <= 256 fits a byte; its mean nm = floor(ce / cl + 1/2),
//     a weighted mean of means <= 511 (or the 511 sentinel), and a belief mean mu = floor(eb / lb) fit 16 bits;
//   - lb <= lu + 4 * 255 and eb <= eu + 4 * 255 * 511 fit 32 bits, and the largest intermediate, 2 ce + cl,
//     is below 3.06e9 < 2^32. At level 48, lb <= 86,353 < 2^17, so lb and mu share one word in shared memory.
// The focus stage's top-quarter threshold is found exactly from a histogram of the 10-bit focus values. Divisions use
// a float estimate corrected by the exact integer remainder (fix(), below), so they are exact too.

// ---- sizes ----
using u32=unsigned; using u16=uint16_t; using u8=uint8_t;
constexpr int N=96, PIX=N*N, SLICES=32, HIST=1024, NC8=8, N48=48;   // finest side, pixels, slices, focus histogram, coarse sides
constexpr int ITERS8=20, ITERS48=40, ITERS96=5;                      // iterations per level
constexpr unsigned FULL=0xffffffffu;                                 // all lanes of a warp
// Directions N, S, W, E (d = 0..3); the reverse of d is d ^ 1.

// The neighbour of node (y, x) in direction d on an n x n grid, or -1 outside.
__device__ __forceinline__ int neighbour(int y,int x,int d,int n) {
    const int dy=d<2 ? (d ? 1 : -1) : 0, dx=d<2 ? 0 : (d==3 ? 1 : -1);
    const int yy=y+dy, xx=x+dx;
    return yy<0 || xx<0 || yy>=n || xx>=n ? -1 : yy*n+xx;
}

// floor(n / d) from a float estimate e of n / d. For the quotients here (at most 511), e is within 2.5e-4 of
// n / d (__fdividef: 2 ulp, plus rounding of n and d), so its truncation is off by at most one, and the remainder
// n - q d (exact modulo 2^32 and in [-d, 2d), as n + d < 2^32 and d < 2^30) corrects it. Exact, and cheaper than
// integer division.
__device__ __forceinline__ u32 fix(u32 n,u32 d,float e) {
    u32 q=__float2uint_rz(e);
    const u32 r=n-q*d;
    if(int(r)<0) --q; else if(r>=d) ++q;
    return q;
}
__device__ __forceinline__ u32 udiv(u32 n,u32 d) { return fix(n,d,__fdividef(__uint2float_rn(n),__uint2float_rn(d))); }

// a * b for a, b < 2^16 (precisions <= 255, means <= 511): one XMAD on Maxwell instead of three.
__device__ __forceinline__ u32 mul16(u32 a,u32 b) {
    u32 r; asm("mul.wide.u16 %0, %1, %2;" : "=r"(r) : "h"((unsigned short)a), "h"((unsigned short)b)); return r;
}

// The new message from neighbour j, given j's belief (lb, eb, mu) and j's message back towards i (integer rule
// of gbp_cpu.cpp's iterate). The cavity (j's belief without i's message) is cl = lbj - lm_back, ce = ebj - lm_back
// mm_back. Its precision is damped by the robust weight a = 256 >> s, where s counts the steps 16, 32, 64, 128, 256
// that diff = |mu_i - mu_j| exceeds: diff > 2^k exactly when max(diff, 1) - 1 has more than k bits, so
// s = min(5, bits((max(diff, 1) - 1) | 15) - 4). Then nl = floor(a cl / (a + cl)) and nm = floor(ce / cl + 1/2)
// (= floor((2 ce + cl) / (2 cl))), or the sentinel 511 when cl = 0.
// Both divisions share cl as a float, exact as cl < 2^24 (so are a cl and a + cl).
__device__ __forceinline__ void message(u32 lbj,u32 ebj,u32 lm_back,u32 mm_back,u32 mui,u32 muj,u32 &nl,u32 &nm) {
    const u32 cl=lbj-lm_back, ce=ebj-mul16(lm_back,mm_back);
    const u32 diff=mui>muj ? mui-muj : muj-mui;
    const u32 s=min(5u,u32(28-__clz((max(diff,1u)-1)|15)));
    const float fcl=__uint2float_rn(cl), a=__int_as_float(int(135-s)<<23);   // a = 2^(8 - s)
    nl=fix(cl<<(8-s),(256u>>s)+cl,__fdividef(fcl*a,a+fcl));
    nm=cl ? fix(2*ce+cl,2*cl,__fdividef(2.f*__uint2float_rn(ce)+fcl,2.f*fcl)) : 511;
}

// ---- state in device memory ----
// Messages and beliefs of one level, one array per field, node i = y n + x: lm[d] (uint8) and mm[d] (uint16) are the
// messages node i received from its neighbour in direction d; lb, eb (uint32) and mu (uint16) its belief.
struct Set { u8 *lm[4]; u16 *mm[4]; u32 *lb, *eb; u16 *mu; };
// A level: side n, the unaries lu, eu, and two message sets (the iterations alternate between them).
struct Level { int n; u32 *lu, *eu; Set s[2]; };

// ---- 1. focus ----
// k_focus<FR, UNROLL>: grid N / FR blocks of N = 96 threads (three warps); thread x of block b owns column x of rows
// FR b .. FR b + FR - 1. For each slice k it holds those FR rows plus one above and one below in registers (zero
// outside), takes the left and right neighbours from the adjacent lanes (__shfl_up/down), and from memory at the
// edges of a warp (lanes 0 and 31), computes the modified Laplacian fm = |2c - up - down| + |2c - left - right|
// (zero padding), and keeps the first slice with the largest fm. Writes peak (uint16, fm <= 4 * 255) and label
// (uint8, the slice) per pixel. Integer arithmetic throughout. UNROLL unrolls the slice loop.
template<int FR,int UNROLL=1> __global__ void __launch_bounds__(N) k_focus(const u8 *__restrict__ stack,u16 *__restrict__ peak,
                                                              u8 *__restrict__ label) {
    static_assert(N%32==0 && N%FR==0,"whole warps per row, whole row groups");
    const int x=threadIdx.x, lane=x&31, y0=blockIdx.x*FR;
    int best[FR], z[FR];
    #pragma unroll UNROLL
    for(int k=0;k<SLICES;++k) {
        const u8 *s=stack+k*PIX;
        int v[FR+2];
        #pragma unroll
        for(int r=0;r<FR+2;++r) { const int y=y0-1+r; v[r]=y>=0 && y<N ? int(__ldg(s+y*N+x)) : 0; }
        #pragma unroll
        for(int r=0;r<FR;++r) {
            const int c=v[r+1], row=(y0+r)*N;
            int l=__shfl_up_sync(FULL,c,1), rt=__shfl_down_sync(FULL,c,1);
            if(lane==0) l=x>0 ? int(__ldg(s+row+x-1)) : 0;
            if(lane==31) rt=x<N-1 ? int(__ldg(s+row+x+1)) : 0;
            const int fm=abs(2*c-v[r]-v[r+2])+abs(2*c-l-rt);
            if(k==0 || fm>best[r]) { best[r]=fm; z[r]=k; }
        }
    }
    #pragma unroll
    for(int r=0;r<FR;++r) { const int i=(y0+r)*N+x; peak[i]=u16(best[r]); label[i]=u8(z[r]); }
}

// ---- 2 and 3. threshold and unaries ----
// k_restrict: one block of HIST = 1024 threads. The threshold is the CPU's nth_element: the ((PIX + 3) / 4 - 1)-th
// largest peak, i.e. the largest value v with at least RANK = (PIX + 3) / 4 peaks >= v. The block builds the peaks'
// histogram in shared memory (atomicAdd; peaks are at most 1020), turns it into suffix sums ge[v] = number of
// peaks >= v (thread t owns bin t: a shuffle scan within each warp, then over the warps' totals), and the thread
// whose bin is the last with ge >= RANK writes the threshold. Then the unaries of all three levels:
//   level 96: one pixel per node; level 48: each node sums its 2 x 2 pixels (count and label sum kept in shared
//   memory, both < 256); level 8: 16 threads per node, each adding some of the node's 6 x 6 cells of level 48, then a
//   shuffle reduction over the 16. Counts and label sums are exact integers, so coarse levels add up finer cells.
__global__ void __launch_bounds__(1024) k_restrict(const u16 *__restrict__ peak,const u8 *__restrict__ label,
                                                   Level l8,Level l48,Level l96) {
    __shared__ u32 ge[HIST], warp_total[32];   // ge[v] = number of peaks >= v
    __shared__ u8 count48[N48*N48], sum48[N48*N48];
    __shared__ int threshold;
    const int t=threadIdx.x, lane=t&31, w=t>>5;
    ge[t]=0;
    __syncthreads();
    for(int i=t;i<PIX;i+=blockDim.x) atomicAdd(ge+peak[i],1u);   // peaks are at most 1020
    __syncthreads();
    // Suffix sums: within each warp, then over the warps' totals.
    u32 v=ge[t];
    #pragma unroll
    for(int o=1;o<32;o<<=1) { const u32 u=__shfl_down_sync(FULL,v,o); if(lane+o<32) v+=u; }
    if(lane==0) warp_total[w]=v;
    __syncthreads();
    if(w==0) {
        const u32 own=warp_total[lane]; u32 s=own;
        #pragma unroll
        for(int o=1;o<32;o<<=1) { const u32 u=__shfl_down_sync(FULL,s,o); if(lane+o<32) s+=u; }
        warp_total[lane]=s-own;   // the totals of the later warps
    }
    __syncthreads();
    ge[t]=v+warp_total[w];
    __syncthreads();
    constexpr u32 RANK=(PIX+3)/4;   // 1-based rank of the threshold in descending order
    if(ge[t]>=RANK && (t==HIST-1 || ge[t+1]<RANK)) threshold=t;
    __syncthreads();
    const int th=threshold;
    auto selected=[&](int j) { return peak[j]>0 && peak[j]>=th; };
    for(int i=t;i<PIX;i+=blockDim.x) {
        const u32 c=selected(i);
        l96.lu[i]=1+21333*c; l96.eu[i]=248+21333*16*(c ? label[i] : 0);
    }
    for(int i=t;i<N48*N48;i+=blockDim.x) {
        const int y=i/N48, x=i%N48; u32 c=0, s=0;
        for(int yy=2*y;yy<2*y+2;++yy) for(int xx=2*x;xx<2*x+2;++xx) { const int j=yy*N+xx; if(selected(j)) { ++c; s+=label[j]; } }
        count48[i]=u8(c); sum48[i]=u8(s);
        l48.lu[i]=1+21333*c; l48.eu[i]=248+21333*16*s;
    }
    __syncthreads();
    {   // 8 x 8 level: 16 threads per node, each adding some of its 6 x 6 cells of the 48 x 48 level
        const int i=t>>4, part=t&15, y=i/NC8, x=i%NC8;
        u32 c=0, s=0;
        for(int k=part;k<36;k+=16) { const int j=(6*y+k/6)*N48+6*x+k%6; c+=count48[j]; s+=sum48[j]; }
        #pragma unroll
        for(int o=8;o;o>>=1) { c+=__shfl_xor_sync(FULL,c,o); s+=__shfl_xor_sync(FULL,s,o); }
        if(part==0) { l8.lu[i]=1+21333*c; l8.eu[i]=248+21333*16*s; }
    }
}

// ---- 4a. level 8 ----
// level8 (device function, called by k_level8 and k_coarse): the 8 x 8 level in shared memory, four threads per node,
// one per direction (thread t: node i = (t >> 2) & 63, direction d = t & 3; the first 256 threads, whole warps).
// Messages start at zero (precision 0, mean 0) and the beliefs at the unaries. Each of the 20 iterations: thread
// (i, d) computes the message node i receives from its neighbour in direction d (message(), from the neighbour's
// belief and its message back), the node's four threads add their (nl, nl nm) with two xor-shuffles, and thread
// d = 0 writes the node's new belief. Two state copies (p, q) alternate; threads from 256 on only take part in the
// barriers. The final state is in set 0.
struct L8 { u32 lm[2][4][64], mm[2][4][64], lb[2][64], eb[2][64], mu[2][64]; };
__device__ void level8(L8 &s,const u32 *__restrict__ lu8,const u32 *__restrict__ eu8) {
    const int t=threadIdx.x, i=(t>>2)&63, d=t&3, y=i/NC8, x=i%NC8;
    const bool active=t<4*64;   // whole warps
    u32 lu=0, eu=0;
    if(active) {
        lu=lu8[i]; eu=eu8[i];
        s.lm[0][d][i]=0; s.mm[0][d][i]=0;
        if(d==0) { s.lb[0][i]=lu; s.eb[0][i]=eu; s.mu[0][i]=udiv(eu,lu); }
    }
    __syncthreads();
    for(int it=0;it<ITERS8;++it) {
        const int p=it&1, q=p^1;
        if(active) {
            const int j=neighbour(y,x,d,NC8);
            u32 nl=0, nm=511;
            if(j>=0) message(s.lb[p][j],s.eb[p][j],s.lm[p][d^1][j],s.mm[p][d^1][j],s.mu[p][i],s.mu[p][j],nl,nm);
            s.lm[q][d][i]=nl; s.mm[q][d][i]=nm;
            u32 l=nl, e=mul16(nl,nm);
            l+=__shfl_xor_sync(FULL,l,1); e+=__shfl_xor_sync(FULL,e,1);
            l+=__shfl_xor_sync(FULL,l,2); e+=__shfl_xor_sync(FULL,e,2);
            if(d==0) { l+=lu; e+=eu; s.lb[q][i]=l; s.eb[q][i]=e; s.mu[q][i]=udiv(e,l); }
        }
        __syncthreads();
    }
    static_assert(ITERS8%2==0,"the final state is in set 0");
}

// k_level8 (stream / graph): one block of 256 threads runs level8, then writes the final message precisions and
// means to set 0 of l8 in device memory, for the warm start of level 48.
__global__ void __launch_bounds__(256) k_level8(Level l) {
    __shared__ L8 s;
    level8(s,l.lu,l.eu);
    const int t=threadIdx.x, i=t>>2, d=t&3;
    l.s[0].lm[d][i]=u8(s.lm[0][d][i]);
    if(d==0) l.s[0].mu[i]=u16(s.mu[0][i]);
}

// ---- 4b. fine levels ----
// k_warm<n, coarse_n>: warm start of a fine level (n x n) from the coarse level's final messages and means, then its
// beliefs, into set 0. One thread per fine node (blocks of 256). Fine node (y, x) lies in coarse node c (f = n /
// coarse_n fine nodes per coarse side); its message from direction d takes the precision of c's message from d and,
// as mean, the coarse mean under the fine neighbour (0 outside the grid). Belief: unary plus the four messages.
template<int n,int coarse_n> __global__ void k_warm(Level fine,Set coarse) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*n) return;
    constexpr int f=n/coarse_n;
    const int y=i/n, x=i%n, c=(y/f)*coarse_n+x/f;
    const Set &out=fine.s[0];
    u32 l=fine.lu[i], e=fine.eu[i];
    #pragma unroll
    for(int d=0;d<4;++d) {
        const int dy=d<2 ? (d ? 1 : -1) : 0, dx=d<2 ? 0 : (d==3 ? 1 : -1);
        const u32 mean=neighbour(y,x,d,n)<0 ? 0 : coarse.mu[((y+dy)/f)*coarse_n+(x+dx)/f];
        const u32 m=coarse.lm[d][c];
        out.lm[d][i]=u8(m); out.mm[d][i]=u16(mean); l+=m; e+=mul16(m,mean);
    }
    out.lb[i]=l; out.eb[i]=e; out.mu[i]=u16(udiv(e,l));
}

// k_iterate<n>: one iteration of a fine level (n = 48 or 96), one thread per node (blocks of 256). Reads set c, writes
// set o (the host alternates them): node i's four new messages (message(), from each neighbour j's belief and j's
// message back towards i, read through the read-only cache), then its belief from them (a belief needs only the
// node's own messages, so one kernel does both). `out`, when not null (the last 96 x 96 iteration), also receives mu:
// the depth map, written straight to mapped host memory.
template<int n> __global__ void k_iterate(const u32 *__restrict__ lu,const u32 *__restrict__ eu,Set c,Set o,u16 *__restrict__ out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*n) return;
    const int y=i/n, x=i%n;
    const u32 mui=__ldg(c.mu+i);
    u32 lb=lu[i], eb=eu[i];
    #pragma unroll
    for(int d=0;d<4;++d) {
        const int j=neighbour(y,x,d,n);
        u32 nl=0, nm=511;
        if(j>=0) message(__ldg(c.lb+j),__ldg(c.eb+j),__ldg(c.lm[d^1]+j),__ldg(c.mm[d^1]+j),mui,__ldg(c.mu+j),nl,nm);
        o.lm[d][i]=u8(nl); o.mm[d][i]=u16(nm); lb+=nl; eb+=mul16(nl,nm);
    }
    const u32 mu=udiv(eb,lb);
    o.lb[i]=lb; o.eb[i]=eb; o.mu[i]=u16(mu);
    if(out) out[i]=u16(mu);
}

// ---- 4c. fused (the Nano's variant): levels 8 and 48 in one block ----
// k_coarse<FUSED_THREADS>: one block of FUSED_THREADS (768) threads runs level8, the warm start of the 48 x 48 level
// (k_warm's rule, f = 6) and its 40 iterations in shared memory. Thread t owns nodes t, t + 768, t + 1536 (PER_THREAD
// = 3 slots; the last may be empty when 2304 is not a multiple). Shared memory holds one message set of the 48 x 48
// level (46,080 bytes, structure of arrays: lm bytes [4][2304], mm halves [4][2304], lb | mu << 17 and eb per node);
// each iteration computes every owned node's next messages and belief into registers (packed: four lm bytes in one
// word, four mm halves in two), waits at a barrier, then overwrites the shared set and waits again. The 8 x 8 state
// uses the same bytes before the warm start. The final messages and means go to set 0 of l48 for the 96 x 96 warm
// start. Same message rule and integer arithmetic as k_iterate, so the same results.
constexpr int NODES48=N48*N48;
template<int FUSED_THREADS> __global__ void __launch_bounds__(FUSED_THREADS) k_coarse(Level l8,Level l48) {
    constexpr int PER_THREAD=(NODES48+FUSED_THREADS-1)/FUSED_THREADS;   // node slots; the last may be empty
    constexpr bool PARTIAL=NODES48%FUSED_THREADS!=0;
    constexpr int NN=NODES48;
    __shared__ __align__(16) unsigned char raw[NN*(4+8+4+4)];
    static_assert(sizeof(L8)<=sizeof(raw),"the 8 x 8 state fits in the same bytes");
    L8 &s8=*reinterpret_cast<L8*>(raw);
    u8 *lm=raw; u16 *mm=reinterpret_cast<u16*>(raw+4*NN);
    u32 *lbmu=reinterpret_cast<u32*>(raw+12*NN), *ebs=reinterpret_cast<u32*>(raw+16*NN);
    level8(s8,l8.lu,l8.eu);
    const int t=threadIdx.x;
    auto empty=[&](int k) { return PARTIAL && k==PER_THREAD-1 && t+k*FUSED_THREADS>=NN; };
    u32 lu[PER_THREAD], eu[PER_THREAD], nlm[PER_THREAD], nmm[PER_THREAD][2], nlbmu[PER_THREAD], neb[PER_THREAD];
    #pragma unroll
    for(int k=0;k<PER_THREAD;++k) {   // warm start from the 8 x 8 level (k_warm's rule, f = 6)
        if(empty(k)) continue;
        const int i=t+k*FUSED_THREADS, y=i/N48, x=i%N48, c=(y/6)*NC8+x/6;
        u32 l=lu[k]=l48.lu[i], e=eu[k]=l48.eu[i], packed=0, halves[2]={0,0};
        #pragma unroll
        for(int d=0;d<4;++d) {
            const int dy=d<2 ? (d ? 1 : -1) : 0, dx=d<2 ? 0 : (d==3 ? 1 : -1);
            const u32 mean=neighbour(y,x,d,N48)<0 ? 0 : s8.mu[0][((y+dy)/6)*NC8+(x+dx)/6];
            const u32 m=s8.lm[0][d][c];
            packed|=m<<8*d; halves[d>>1]|=mean<<16*(d&1); l+=m; e+=mul16(m,mean);
        }
        nlm[k]=packed; nmm[k][0]=halves[0]; nmm[k][1]=halves[1]; nlbmu[k]=l|udiv(e,l)<<17; neb[k]=e;
    }
    auto store=[&] {
        #pragma unroll
        for(int k=0;k<PER_THREAD;++k) {
            if(empty(k)) continue;
            const int i=t+k*FUSED_THREADS;
            #pragma unroll
            for(int d=0;d<4;++d) { lm[d*NN+i]=u8(nlm[k]>>8*d); mm[d*NN+i]=u16(nmm[k][d>>1]>>16*(d&1)); }
            lbmu[i]=nlbmu[k]; ebs[i]=neb[k];
        }
    };
    __syncthreads(); store(); __syncthreads();
    for(int it=0;it<ITERS48;++it) {
        #pragma unroll
        for(int k=0;k<PER_THREAD;++k) {
            if(empty(k)) continue;
            const int i=t+k*FUSED_THREADS, y=i/N48, x=i%N48;
            const u32 mui=lbmu[i]>>17;
            u32 lb=lu[k], eb=eu[k], packed=0, halves[2]={0,0};
            #pragma unroll
            for(int d=0;d<4;++d) {
                const int j=neighbour(y,x,d,N48);
                u32 nl=0, nm=511;
                if(j>=0) { const u32 w=lbmu[j]; message(w&0x1ffff,ebs[j],lm[(d^1)*NN+j],mm[(d^1)*NN+j],mui,w>>17,nl,nm); }
                packed|=nl<<8*d; halves[d>>1]|=nm<<16*(d&1); lb+=nl; eb+=mul16(nl,nm);
            }
            nlm[k]=packed; nmm[k][0]=halves[0]; nmm[k][1]=halves[1]; nlbmu[k]=lb|udiv(eb,lb)<<17; neb[k]=eb;
        }
        __syncthreads(); store(); __syncthreads();
    }
    #pragma unroll
    for(int k=0;k<PER_THREAD;++k) {
        if(empty(k)) continue;
        const int i=t+k*FUSED_THREADS;
        #pragma unroll
        for(int d=0;d<4;++d) l48.s[0].lm[d][i]=u8(nlm[k]>>8*d);
        l48.s[0].mu[i]=u16(nlbmu[k]>>17);
    }
}
