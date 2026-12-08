// tinystt_kernels.cuh — the device code of the fViT GPU port (tinystt_gpu): block-wide building blocks (linear
// layers, norms, residual adds, one head's attention for one query) and the three kernels — encoder<MODE> (the whole
// encoder in one block: variant single), rows<MODE, TB> and attention<QPB> (the encoder split at its attentions:
// variant multi).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/tinystt_gpu.cu). Split from that file and
// commented for review; the device code is unchanged (identical SASS and PTX, README.md "Identity").
//
// Included once, by tinystt_gpu.cu, inside its anonymous namespace, after tinystt_model.hpp. Read first: linear()
// and attend_warp(), then encoder() (the Nano's kernel), then rows() and attention() (Orin's).
//
// Activations are int8 rows of one token each, row-major: a T x D plane is [token][channel]. q, k and v sit in one
// buffer as three planes [part][token][channel] (part 0 = q, 1 = k, 2 = v); head h owns channels 12 h .. 12 h + 11.
//
// Exactness: every operand of a product is an int8 value and a dot product has at most 144 terms, so with the bias
// (64 bw) every accumulator is below 2^22 in magnitude: exact in int32 (-int, and __dp4a for -dp4a, which adds four
// int8 x int8 products to an int32) and exact in FP32 (-f32: every partial sum is an integer below 2^24, checked at
// upload). Every other step is integer arithmetic. So all three product modes give the CPU's values bit for bit.

// dump (verification only, null when timed): copy n rows of `width` from shared memory to dump[off + t0 * width ..].
__device__ void dump_rows(int8_t *dump,int off,const int8_t *src,int width,int t0,int n) {
    if(!dump) return;
    for(int i=threadIdx.x;i<n*width;i+=blockDim.x) dump[off+t0*width+i]=src[i];
    __syncthreads();
}

// ---- block-wide building blocks over n token rows in shared memory ----
// One output o of one token: bias + sum over k of x[k] w[k][o], in the product mode MODE.
//   M_DP4A: x and w as packed int8 words (four k per word), one __dp4a per word; compiled only for sm_61 and later
//           (on sm_53 the body is empty; the host refuses -dp4a there).
//   M_F32:  FP32 FMA over k, the exact integer sum converted back.
//   M_INT:  integer multiply-adds.
template<int MODE,int IN,int OUT> __device__ __forceinline__ int dot(const int8_t *x,const Lin &L,int o) {
    int acc=L.b[o];
    if(MODE==M_DP4A) {
#if __CUDA_ARCH__>=610
        const int *x4=reinterpret_cast<const int*>(x);
        #pragma unroll 9
        for(int g=0;g<IN/4;++g) acc=__dp4a(x4[g],__ldg(L.w4+g*OUT+o),acc);
#endif
    } else if(MODE==M_F32) {
        float f=0.f;
        #pragma unroll 8
        for(int k=0;k<IN;++k) f=fmaf(float(x[k]),__ldg(L.wf+k*OUT+o),f);
        acc+=int(f);   // an exact integer
    } else {
        #pragma unroll 8
        for(int k=0;k<IN;++k) acc+=int(x[k])*int(__ldg(L.w8+k*OUT+o));
    }
    return acc;
}
// Four consecutive outputs o0 .. o0 + 3 of one token: one 16-byte (f32, dp4a) or 4-byte (int) weight load feeds four
// products. In the int form the four int8 weights w[k][o0 .. o0 + 3] arrive as one word and are sign-extended by
// shifts ((w << 24) >> 24 is the low byte, w >> 24 the high one).
template<int MODE,int IN,int OUT> __device__ __forceinline__ void dot4(const int8_t *x,const Lin &L,int o0,int *acc) {
    #pragma unroll
    for(int g=0;g<4;++g) acc[g]=L.b[o0+g];
    if(MODE==M_DP4A) {
#if __CUDA_ARCH__>=610
        const int *x4=reinterpret_cast<const int*>(x);
        #pragma unroll 9
        for(int g=0;g<IN/4;++g) {
            const int xv=x4[g];
            const int4 w=__ldg(reinterpret_cast<const int4*>(L.w4+g*OUT+o0));
            acc[0]=__dp4a(xv,w.x,acc[0]); acc[1]=__dp4a(xv,w.y,acc[1]); acc[2]=__dp4a(xv,w.z,acc[2]); acc[3]=__dp4a(xv,w.w,acc[3]);
        }
#endif
    } else if(MODE==M_F32) {
        float f0=0.f,f1=0.f,f2=0.f,f3=0.f;
        #pragma unroll 8
        for(int k=0;k<IN;++k) {
            const float xv=float(x[k]);
            const float4 w=__ldg(reinterpret_cast<const float4*>(L.wf+k*OUT+o0));
            f0=fmaf(xv,w.x,f0); f1=fmaf(xv,w.y,f1); f2=fmaf(xv,w.z,f2); f3=fmaf(xv,w.w,f3);
        }
        acc[0]+=int(f0); acc[1]+=int(f1); acc[2]+=int(f2); acc[3]+=int(f3);   // exact integers
    } else {
        #pragma unroll 8
        for(int k=0;k<IN;++k) {
            const int xv=x[k], w=__ldg(reinterpret_cast<const int*>(L.w8+k*OUT+o0));
            acc[0]+=xv*((w<<24)>>24); acc[1]+=xv*((w<<16)>>24); acc[2]+=xv*((w<<8)>>24); acc[3]+=xv*(w>>24);
        }
    }
}
// Eight consecutive outputs of one token, integer products (the Nano): two 4-byte weight loads per input.
// Used only in a -DLIN_G=8 build; the measured builds use LIN_G = 4.
template<int IN,int OUT> __device__ __forceinline__ void dot8_int(const int8_t *x,const Lin &L,int o0,int *acc) {
    #pragma unroll
    for(int g=0;g<8;++g) acc[g]=L.b[o0+g];
    #pragma unroll 8
    for(int k=0;k<IN;++k) {
        const int xv=x[k];
        const int2 w=__ldg(reinterpret_cast<const int2*>(L.w8+k*OUT+o0));
        acc[0]+=xv*((w.x<<24)>>24); acc[1]+=xv*((w.x<<16)>>24); acc[2]+=xv*((w.x<<8)>>24); acc[3]+=xv*(w.x>>24);
        acc[4]+=xv*((w.y<<24)>>24); acc[5]+=xv*((w.y<<16)>>24); acc[6]+=xv*((w.y<<8)>>24); acc[7]+=xv*(w.y>>24);
    }
}
// linear: the lane layer L (IN -> OUT) over n token rows x (row stride IN, shared memory): y = lane8(bias + x . w)
// for every (token t, output o), handed to the epilogue epi(t, o, y), which stores it (with any further rescale).
// The block's threads stride over the work items: one item per (token, group of G outputs).
// G = 1: one output per thread; G = 4 (measured): four consecutive outputs per thread (every OUT here is a multiple
// of 4); G = 8 (integer products only, OUT a multiple of 8): eight. Ends with a block barrier.
template<int MODE,int IN,int OUT,class E,int G=LIN_G> __device__ void linear(const int8_t *x,int n,const Lin &L,E epi) {
    if(G==8 && MODE==M_INT && OUT%8==0) {
        for(int i=threadIdx.x;i<n*(OUT/8);i+=blockDim.x) {
            const int t=i/(OUT/8), o0=(i%(OUT/8))*8;
            int acc[8]; dot8_int<IN,OUT>(x+t*IN,L,o0,acc);
            #pragma unroll
            for(int g=0;g<8;++g) epi(t,o0+g,lane8(acc[g]));
        }
    } else if(G>=4) {
        for(int i=threadIdx.x;i<n*(OUT/4);i+=blockDim.x) {
            const int t=i/(OUT/4), o0=(i%(OUT/4))*4;
            int acc[4]; dot4<MODE,IN,OUT>(x+t*IN,L,o0,acc);
            #pragma unroll
            for(int g=0;g<4;++g) epi(t,o0+g,lane8(acc[g]));
        }
    } else {
        for(int i=threadIdx.x;i<n*OUT;i+=blockDim.x) { const int t=i/OUT, o=i%OUT; epi(t,o,lane8(dot<MODE,IN,OUT>(x+t*IN,L,o))); }
    }
    __syncthreads();
}
// The norms: a per-channel integer affine map, y = clip8(sr(x g[c] + b[c], sh)), over n rows of D (one thread per
// value, strided). Ends with a block barrier.
__device__ void scale_rows(const int8_t *x,int n,const int *g,const int *b,int sh,int8_t *y) {
    for(int i=threadIdx.x;i<n*D;i+=blockDim.x) y[i]=int8_t(clip8(sr(int(x[i])*g[i%D]+b[i%D],sh)));
    __syncthreads();
}
// Residual add in place: x = addrq(x, a, sa, sb, sh) over n rows of D. Ends with a block barrier.
__device__ void add_rows(int8_t *x,const int8_t *a,int n,int sa,int sb,int sh) {
    for(int i=threadIdx.x;i<n*D;i+=blockDim.x) x[i]=int8_t(addrq(x[i],a[i],sa,sb,sh));
    __syncthreads();
}
// One warp: head h's attention for one query q (its 72-channel row; the head's 12 are used). K and V hold all T
// tokens (rows of stride ks, vs; the head's channels at h * 12).
//   Scores: lane j handles keys j = lane + 32 m: s = q_h . k_jh (12 products; the key's 12 int8 read as 3 words,
//   4-byte aligned because ks, HD and the bases are multiples of 4, and sign-extended by shifts); the probability is
//   ReLU attention without softmax, p_j = clip8(sr(max(clip8(sr(s, ssh)), 0), psh)), kept in the warp's row pw.
//   P.V: lane = 12 half + d (24 lanes) sums p_j v_jd over the keys j = half (mod 2); a shuffle down by 12 adds the two
//   halves; o_d = clip8(sr(sum, osh)) goes to o[h * 12 + d].
// dump_p (verification only) receives the T probabilities.
__device__ void attend_warp(int h,const int8_t *q,const int8_t *K,int ks,const int8_t *V,int vs,int8_t *pw,
                            const PassP &P,int8_t *o,int8_t *dump_p) {
    const int lane=threadIdx.x&31;
    int qv[HD];
    #pragma unroll
    for(int d=0;d<HD;++d) qv[d]=q[h*HD+d];
    for(int j=lane;j<T;j+=32) {
        const int *kr=reinterpret_cast<const int*>(K+j*ks+h*HD);   // 4-byte aligned: ks, HD and the bases are
        int s=0;
        #pragma unroll
        for(int u=0;u<3;++u) {
            const int kw=kr[u];
            s+=qv[4*u]*((kw<<24)>>24)+qv[4*u+1]*((kw<<16)>>24)+qv[4*u+2]*((kw<<8)>>24)+qv[4*u+3]*(kw>>24);
        }
        const int p=clip8(sr(max(clip8(sr(s,P.ssh)),0),P.psh));
        pw[j]=int8_t(p);
        if(dump_p) dump_p[j]=int8_t(p);
    }
    __syncwarp();
    int sum=0;
    if(lane<2*HD) { const int d=lane%HD, half=lane/HD; for(int j=half;j<T;j+=2) sum+=int(pw[j])*int(V[j*vs+h*HD+d]); }
    sum+=__shfl_down_sync(0xffffffffu,sum,HD);
    if(lane<HD) o[h*HD+lane]=int8_t(clip8(sr(sum,P.osh)));
    __syncwarp();
}

// ---- single: the whole encoder in one thread block (the Nano's variant) ----
// encoder<MODE>: grid 1, 1024 threads (32 warps). All activations stay in shared memory (46,400 bytes, inside the
// Nano's 48 KB): X the stream, X0 the stream after the embedding, Z scratch (T x D each), BIG (T x 216: the pictures,
// then q/k/v, the projection or the hidden layer), PW one probability row per warp.
//   embed: Z = linear(pictures); X = X0 = addrq(Z, extra)
//   each pass: X = clip8(X + X0) from pass 2 on; Z = norm1(X); q, k, v = linear(Z) rescaled (sq, sk, sv) into BIG;
//     attention: warp w takes (head, query) pairs w, w + 32, ... of the 600, output rows into Z; BIG = proj(Z);
//     X = addrq(X, BIG); Z = norm2(X); BIG = ReLU(ff1(Z)) >> hsh; Z = ff2(BIG); X = addrq(X, Z)
//   out = latent(X): the 100 x 16 latent, written straight to `out` (mapped host memory when timed).
template<int MODE> __global__ void __launch_bounds__(1024)
encoder(const int8_t *__restrict__ pic,Model M,int8_t *__restrict__ out,int8_t *__restrict__ dump) {
    __shared__ __align__(16) int8_t X[TD], X0[TD], Z[TD], BIG[T*QKVN], PW[32][T];
    for(int i=threadIdx.x;i<T*NPIC;i+=blockDim.x) BIG[i]=pic[i];
    __syncthreads();
    linear<MODE,NPIC,D>(BIG,T,M.embed,[&](int t,int o,int y){ Z[t*D+o]=int8_t(y); });
    for(int i=threadIdx.x;i<TD;i+=blockDim.x) X0[i]=X[i]=int8_t(addrq(Z[i],M.extra[i],M.x0a,M.x0b,M.x0s));
    __syncthreads();
    dump_rows(dump,0,X0,D,0,T);
    const int w=threadIdx.x>>5, nw=blockDim.x>>5;
    for(int pi=0;pi<M.n;++pi) {
        const PassP &P=M.p[pi];
        if(pi>0) add_rows(X,X0,T,0,0,0);                                  // x = clip8(x + x0)
        dump_rows(dump,doff(pi,S_IN),X,D,0,T);
        scale_rows(X,T,P.g1,P.b1,P.sh1,Z);
        dump_rows(dump,doff(pi,S_N1),Z,D,0,T);
        linear<MODE,D,QKVN>(Z,T,P.qkv,[&](int t,int o,int y){
            const int part=o/D, s=part==0 ? P.sq : part==1 ? P.sk : P.sv;
            BIG[part*TD+t*D+o%D]=int8_t(clip8(sr(y,s))); });
        for(int s=0;s<3;++s) dump_rows(dump,doff(pi,S_Q+s),BIG+s*TD,D,0,T);
        for(int i=w;i<H*T;i+=nw) {
            const int h=i/T, q=i%T;
            attend_warp(h,BIG+q*D,BIG+TD,D,BIG+2*TD,D,PW[w],P,Z+q*D,dump ? dump+doff_attn(pi)+(h*T+q)*T : nullptr);
        }
        __syncthreads();
        dump_rows(dump,doff(pi,S_APPLY),Z,D,0,T);
        linear<MODE,D,D>(Z,T,P.proj,[&](int t,int o,int y){ BIG[t*D+o]=int8_t(y); });
        dump_rows(dump,doff(pi,S_AO),BIG,D,0,T);
        add_rows(X,BIG,T,P.a1a,P.a1b,P.a1s);
        dump_rows(dump,doff(pi,S_MID),X,D,0,T);
        scale_rows(X,T,P.g2,P.b2,P.sh2,Z);
        dump_rows(dump,doff(pi,S_N2),Z,D,0,T);
        linear<MODE,D,HID>(Z,T,P.ff1,[&](int t,int o,int y){ BIG[t*HID+o]=int8_t(clip8(sr(max(y,0),P.hsh))); });
        dump_rows(dump,doff_hidden(pi),BIG,HID,0,T);
        linear<MODE,HID,D>(BIG,T,P.ff2,[&](int t,int o,int y){ Z[t*D+o]=int8_t(y); });
        dump_rows(dump,doff(pi,S_MO),Z,D,0,T);
        add_rows(X,Z,T,P.a2a,P.a2b,P.a2s);
        dump_rows(dump,doff(pi,S_OUT),X,D,0,T);
    }
    linear<MODE,D,LAT>(X,T,M.latent,[&](int t,int o,int y){ out[t*LAT+o]=int8_t(y); });
}

// ---- multi: per-token work between two attentions, TB tokens per block (Orin's variant) ----
// rows<MODE, TB>: grid T / TB blocks (one per TB consecutive tokens, t0 = TB blockIdx.x), NT threads (the command
// line's NT; Orin: TB = 2, NT = 256). Only the attention mixes tokens, so everything between two attentions is
// per-token work. State between kernels lives in global memory: Xg the stream and X0g the embedded stream (T x D),
// att the attention output (T x D), qkv the three q/k/v planes.
//   cur >= 0: finish pass cur — projection of att, residual, norm2, MLP, residual;
//   cur < 0:  start from the pictures — embedding and x0 (to X0g).
//   nxt >= 0: start pass nxt — add x0 (from pass 2 on), store the stream to Xg, norm1, q/k/v (rescaled) to qkv;
//   nxt < 0:  the latent layer into out.
template<int MODE,int TB> __global__ void __launch_bounds__(1024)
rows(const int8_t *__restrict__ pic,Model M,int8_t *__restrict__ Xg,int8_t *__restrict__ X0g,const int8_t *__restrict__ att,
     int8_t *__restrict__ qkv,int cur,int nxt,int8_t *__restrict__ out,int8_t *__restrict__ dump) {
    __shared__ __align__(16) int8_t x[TB*D], x0[TB*D], z[TB*D], big[TB*(NPIC>HID ? NPIC : HID)];
    const int t0=blockIdx.x*TB;
    if(cur<0) {
        for(int i=threadIdx.x;i<TB*NPIC;i+=blockDim.x) big[i]=pic[t0*NPIC+i];
        __syncthreads();
        linear<MODE,NPIC,D>(big,TB,M.embed,[&](int t,int o,int y){ z[t*D+o]=int8_t(y); });
        for(int i=threadIdx.x;i<TB*D;i+=blockDim.x) x0[i]=x[i]=int8_t(addrq(z[i],M.extra[t0*D+i],M.x0a,M.x0b,M.x0s));
        for(int i=threadIdx.x;i<TB*D;i+=blockDim.x) X0g[t0*D+i]=x0[i];
        __syncthreads();
        dump_rows(dump,0,x0,D,t0,TB);
    } else {
        const PassP &P=M.p[cur];
        for(int i=threadIdx.x;i<TB*D;i+=blockDim.x) { x[i]=Xg[t0*D+i]; z[i]=att[t0*D+i]; if(nxt>0) x0[i]=X0g[t0*D+i]; }
        __syncthreads();
        dump_rows(dump,doff(cur,S_APPLY),z,D,t0,TB);
        linear<MODE,D,D>(z,TB,P.proj,[&](int t,int o,int y){ big[t*D+o]=int8_t(y); });
        dump_rows(dump,doff(cur,S_AO),big,D,t0,TB);
        add_rows(x,big,TB,P.a1a,P.a1b,P.a1s);
        dump_rows(dump,doff(cur,S_MID),x,D,t0,TB);
        scale_rows(x,TB,P.g2,P.b2,P.sh2,z);
        dump_rows(dump,doff(cur,S_N2),z,D,t0,TB);
        linear<MODE,D,HID>(z,TB,P.ff1,[&](int t,int o,int y){ big[t*HID+o]=int8_t(clip8(sr(max(y,0),P.hsh))); });
        dump_rows(dump,doff_hidden(cur),big,HID,t0,TB);
        linear<MODE,HID,D>(big,TB,P.ff2,[&](int t,int o,int y){ z[t*D+o]=int8_t(y); });
        dump_rows(dump,doff(cur,S_MO),z,D,t0,TB);
        add_rows(x,z,TB,P.a2a,P.a2b,P.a2s);
        dump_rows(dump,doff(cur,S_OUT),x,D,t0,TB);
    }
    if(nxt>=0) {
        const PassP &P=M.p[nxt];
        if(nxt>0) add_rows(x,x0,TB,0,0,0);
        dump_rows(dump,doff(nxt,S_IN),x,D,t0,TB);
        for(int i=threadIdx.x;i<TB*D;i+=blockDim.x) Xg[t0*D+i]=x[i];
        scale_rows(x,TB,P.g1,P.b1,P.sh1,z);
        dump_rows(dump,doff(nxt,S_N1),z,D,t0,TB);
        linear<MODE,D,QKVN>(z,TB,P.qkv,[&](int t,int o,int y){
            const int part=o/D, s=part==0 ? P.sq : part==1 ? P.sk : P.sv, v=clip8(sr(y,s));
            qkv[part*TD+(t0+t)*D+o%D]=int8_t(v);
            if(dump) dump[doff(nxt,S_Q+part)+(t0+t)*D+o%D]=int8_t(v); });
    } else {
        linear<MODE,D,LAT>(x,TB,M.latent,[&](int t,int o,int y){ out[(t0+t)*LAT+o]=int8_t(y); });
    }
}

// attention<QPB>: one pass's attention. Grid (T / QPB, H): block (bx, h) handles head h for the QPB queries
// bx QPB .. +QPB - 1, one warp per query (32 QPB threads; Orin: QPB = 20, grid 5 x 6, 640 threads). The block loads
// head h's K and V for all T tokens (T x 12 each) and each warp's query row into shared memory, then runs
// attend_warp; K - h * 12 and V - h * 12 with stride 12 make attend_warp's "+ h * 12" land on the head's columns.
// Output: att[query][h * 12 + d] for the head's 12 channels (o is the warp's private 72-value row; only those 12 are
// written and read).
template<int QPB> __global__ void __launch_bounds__(32*QPB)
attention(const int8_t *__restrict__ qkv,Model M,int pass,int8_t *__restrict__ att,int8_t *__restrict__ dump) {
    __shared__ __align__(16) int8_t K[T*HD], V[T*HD], q[QPB][D], P[QPB][T];
    const int h=blockIdx.y, w=threadIdx.x>>5, lane=threadIdx.x&31, qi=blockIdx.x*QPB+w;
    for(int i=threadIdx.x;i<T*HD;i+=blockDim.x) { K[i]=qkv[TD+(i/HD)*D+h*HD+i%HD]; V[i]=qkv[2*TD+(i/HD)*D+h*HD+i%HD]; }
    if(lane<HD) q[w][h*HD+lane]=qkv[qi*D+h*HD+lane];
    __syncthreads();
    int8_t o[D];   // only o[h * HD .. h * HD + 11] is written and used
    attend_warp(h,q[w],K-h*HD,HD,V-h*HD,HD,P[w],M.p[pass],o,dump ? dump+doff_attn(pass)+(h*T+qi)*T : nullptr);
    if(lane<HD) att[qi*D+h*HD+lane]=o[h*HD+lane];
}
