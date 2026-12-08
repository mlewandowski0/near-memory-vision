// pixelrnn_kernels.cuh — the device code of the PixelRNN GPU port (pixelrnn_gpu_v2): the CNN (binarise, 16 5 x 5
// correlations, 4 x 4 max-pool into the 64 x 64 mosaic) and the recurrent step (four 5 x 5 correlations, output and
// gated sign flip of the hidden state).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/pixelrnn_gpu_v2.cu). Split from that file and
// commented for review; the device code is unchanged (identical SASS and PTX, README.md "Identity").
//
// Included once, by pixelrnn_gpu_v2.cu, inside its anonymous namespace (one translation unit, as measured).
// Read first: cnn() and recurrent(); the README's "Kernels" table gives each kernel's launch shape per variant.
//
// The model (baseline::PixelRNN, examples/baselines/cpu.hpp, the A53 reference the port is checked against): every
// frame is a 64 x 64 float picture. Its sign (-1, 0, +1) is correlated with 16 binary 5 x 5 kernels (zero padding),
// each result is max-pooled over 4 x 4 cells to 16 x 16 and thresholded to +-1, and the 16 pooled maps are tiled into
// one 64 x 64 mosaic. The recurrent step correlates the mosaic and the +-1 hidden state with four more binary 5 x 5
// kernels (gate from mosaic, gate from hidden, output from mosaic, output from hidden), emits the output
// (mosaic part + hidden part) and multiplies the hidden state by the sign of the gate. Weights are +-1.
//
// Exactness: every operand is -1, 0 or +1 and every sum has 25 terms, so each sum is an integer of magnitude <= 25,
// held exactly by FP32 (24-bit significand); fmaf adds exact products, so FP32 gives the integer result bit for bit.
// FP32 FMA runs at full rate on Maxwell (the Nano), where a 32-bit integer multiply does not.

// ---- sizes and weights ----
constexpr int N=64, P=68, NN=N*N, FRAMES=16;   // frame side, padded side (2-pixel zero margin), pixels, frames per sequence
// Weights in constant memory, 500 values: 16 CNN kernels of 25 (kernel c at 25 c, row-major 5 x 5), then the
// recurrent kernels mosaic->gate (16 * 25), hidden->gate (17 * 25), mosaic->out (18 * 25), hidden->out (19 * 25).
// W holds them as int8 and is uploaded but read by no kernel; WF holds them as floats and is what the kernels read.
// W stays: removing it would move WF in constant memory and so change the measured code.
__constant__ int8_t W[500];
__constant__ float WF[500];

// Start of a sequence: hidden state = +1 everywhere. One thread per pixel, 16 blocks of 256.
__global__ void reset_hidden(int8_t *hidden) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<NN) hidden[i]=1;
}

// ---- CNN: frame -> mosaic ----
// cnn<CG, LOOP>: one block per group of CG CNN channels (grid.x = 16 / CG) and, in the batched form, per frame
// (grid.y = frame; `frame` and `mosaic` are offset by blockIdx.y frames). 256 threads, one per 4 x 4 pooling cell
// (py, px) of the 16 x 16 pooled map.
//   1. The block binarises its frame once into a zero-padded 68 x 68 shared tile `in` (sign of each pixel).
//   2. Each thread loads its 8 x 8 input window (the 4 x 4 cell plus the 5 x 5 kernel's reach) into registers.
//   3. For each channel c of the group: the 16 correlations of the cell, their maximum, and the mosaic value
//      +1 if the maximum is >= 1, else -1. The maximum starts at 0: the exported threshold lies strictly between 0
//      and 1, so "max > 0" is the threshold test. Channel c's pooled map is the mosaic quadrant at rows
//      16 (c % 4) .. +15, columns 16 (c / 4) .. +15.
//   conv (verification only, null when timed) receives every correlation sum, plane c at conv + c * 4096.
// CG trades parallelism (16 / CG blocks per frame) against reuse of the binarised tile and the window.
// LOOP = true runs the channels of the group in a loop instead of unrolling them: unrolled, CG = 8 is 3,200 FMAs of
// straight-line code per thread, and on the Nano the kernel stalled on instruction fetch (nvprof: 38-72% of stalls).
// CNN_CHANNEL(cc) is one channel of the group; both forms below execute the same FMAs in the same order.
#define CNN_CHANNEL(cc) {                                                                                         \
        const int c=blockIdx.x*CG+(cc);                                                                          \
        float w[25];                                                                                             \
        _Pragma("unroll") for(int k=0;k<25;++k) w[k]=WF[c*25+k];                                                \
        int mx=0;   /* the exported threshold lies strictly between 0 and 1 */                                  \
        _Pragma("unroll") for(int dy=0;dy<4;++dy)                                                               \
            _Pragma("unroll") for(int dx=0;dx<4;++dx) {                                                         \
                float sf=0;                                                                                      \
                _Pragma("unroll") for(int ky=0;ky<5;++ky)                                                       \
                    _Pragma("unroll") for(int kx=0;kx<5;++kx) sf=fmaf(win[dy+ky][dx+kx],w[ky*5+kx],sf);       \
                int sum=int(sf);                                                                                 \
                mx=max(mx,sum);                                                                                  \
                if(conv) conv[c*NN+(4*py+dy)*N+4*px+dx]=int8_t(sum);   /* |sum| <= 25 */                        \
            }                                                                                                    \
        mosaic[((c%4)*16+py)*N+(c/4)*16+px]=mx>0 ? 1 : -1; }
template<int CG,bool LOOP=false> __global__ void __launch_bounds__(256) cnn(const float *__restrict__ frame,
                                                            int8_t *__restrict__ mosaic,int8_t *__restrict__ conv) {
    __shared__ float in[P*P];
    const int t=threadIdx.x;
    frame+=blockIdx.y*NN; mosaic+=blockIdx.y*NN;   // batched: one frame per grid row
    for(int i=t;i<P*P;i+=256) {   // 1. sign of the frame, zero in the 2-pixel margin
        int y=i/P-2, x=i%P-2; float v=0;
        if(y>=0 && y<N && x>=0 && x<N) { float f=frame[y*N+x]; v=float((f>0)-(f<0)); }
        in[i]=v;
    }
    __syncthreads();
    const int py=t/16, px=t%16;
    float win[8][8];   // 2. this cell's 8 x 8 window of the padded tile
    #pragma unroll
    for(int r=0;r<8;++r)
        #pragma unroll
        for(int q=0;q<8;++q) win[r][q]=in[(4*py+r)*P+4*px+q];
    if(LOOP) {         // 3. the group's channels
        #pragma unroll 1
        for(int cc=0;cc<CG;++cc) CNN_CHANNEL(cc)
    } else {
        #pragma unroll
        for(int cc=0;cc<CG;++cc) CNN_CHANNEL(cc)
    }
}

// ---- recurrent step: mosaic, hidden_in -> output, hidden_out ----
// recurrent<Tile>: 16 blocks of 256 threads; a block covers 4 rows of the 64 x 64 state, one thread per pixel
// (ly = t / 64, x = t % 64). The block stages the 8 rows it needs (its 4 plus 2 above and 2 below) of the mosaic and
// the old hidden state into shared tiles of 8 x 68, zero outside the picture. Tile = int8_t stores the values as
// they are (option rec i8); Tile = float converts each value once at the load instead of once per tap (rec f32).
// Per pixel, with the four recurrent kernels: s0 = mosaic * gate_m, s1 = hidden * gate_h, s2 = mosaic * out_m,
// s3 = hidden * out_h (5 x 5 correlations). The output is s2 + s3 (written only when emit, i.e. on the last frame);
// the new hidden value is the old one times +1 if s0 + s1 >= 0, else -1. Hidden state ping-pongs between two
// buffers, so a step never reads what it writes.
template<class Tile> __global__ void __launch_bounds__(256) recurrent(const int8_t *__restrict__ mosaic,
                                                 const int8_t *__restrict__ hidden_in,int8_t *__restrict__ hidden_out,
                                                 int8_t *__restrict__ output,int emit) {
    __shared__ Tile m[8*P], h[8*P];
    const int t=threadIdx.x, row0=4*blockIdx.x;
    for(int i=t;i<8*P;i+=256) {
        int y=row0-2+i/P, x=i%P-2;
        bool inside=y>=0 && y<N && x>=0 && x<N;
        m[i]=inside ? mosaic[y*N+x] : 0;
        h[i]=inside ? hidden_in[y*N+x] : 0;
    }
    __syncthreads();
    const int ly=t/N, x=t%N, i=(row0+ly)*N+x;
    float s0=0, s1=0, s2=0, s3=0;   // exact: |sum| <= 25
    #pragma unroll
    for(int ky=0;ky<5;++ky)
        #pragma unroll
        for(int kx=0;kx<5;++kx) {
            int k=ky*5+kx; float mv=m[(ly+ky)*P+x+kx], hv=h[(ly+ky)*P+x+kx];
            s0=fmaf(mv,WF[16*25+k],s0); s1=fmaf(hv,WF[17*25+k],s1); s2=fmaf(mv,WF[18*25+k],s2); s3=fmaf(hv,WF[19*25+k],s3);
        }
    if(emit) output[i]=int8_t(int(s2)+int(s3));
    hidden_out[i]=hidden_in[i]*(s0+s1>=0 ? 1 : -1);
}

// recurrent_px<PX> (rec f32x2, f32x4): as recurrent<float>, but each thread computes PX adjacent pixels of one row
// from a window of PX + 4 columns per kernel row, so each shared value loaded feeds up to 5 pixels' products (fewer
// shared loads per FMA). A block covers RB = 4 PX rows with TPR = 64 / PX threads per row (256 threads), so the grid
// is 16 / PX blocks; the shared tiles hold RB + 4 rows. Same sums, same order per pixel, so the same results.
template<int PX> __global__ void __launch_bounds__(256) recurrent_px(const int8_t *__restrict__ mosaic,
                                                 const int8_t *__restrict__ hidden_in,int8_t *__restrict__ hidden_out,
                                                 int8_t *__restrict__ output,int emit) {
    constexpr int RB=4*PX, TPR=N/PX;   // rows per block, threads per row
    __shared__ float m[(RB+4)*P], h[(RB+4)*P];
    const int t=threadIdx.x, row0=RB*blockIdx.x;
    for(int i=t;i<(RB+4)*P;i+=256) {
        int y=row0-2+i/P, x=i%P-2;
        bool inside=y>=0 && y<N && x>=0 && x<N;
        m[i]=inside ? mosaic[y*N+x] : 0;
        h[i]=inside ? hidden_in[y*N+x] : 0;
    }
    __syncthreads();
    const int ly=t/TPR, x0=(t%TPR)*PX;
    float s0[PX], s1[PX], s2[PX], s3[PX];   // exact: |sum| <= 25
    #pragma unroll
    for(int p=0;p<PX;++p) s0[p]=s1[p]=s2[p]=s3[p]=0;
    #pragma unroll
    for(int ky=0;ky<5;++ky) {
        float mv[PX+4], hv[PX+4];
        #pragma unroll
        for(int q=0;q<PX+4;++q) { mv[q]=m[(ly+ky)*P+x0+q]; hv[q]=h[(ly+ky)*P+x0+q]; }
        #pragma unroll
        for(int kx=0;kx<5;++kx) {
            const int k=ky*5+kx;
            #pragma unroll
            for(int p=0;p<PX;++p) {
                s0[p]=fmaf(mv[p+kx],WF[16*25+k],s0[p]); s1[p]=fmaf(hv[p+kx],WF[17*25+k],s1[p]);
                s2[p]=fmaf(mv[p+kx],WF[18*25+k],s2[p]); s3[p]=fmaf(hv[p+kx],WF[19*25+k],s3[p]);
            }
        }
    }
    #pragma unroll
    for(int p=0;p<PX;++p) {
        const int i=(row0+ly)*N+x0+p;
        if(emit) output[i]=int8_t(int(s2[p])+int(s3[p]));
        hidden_out[i]=hidden_in[i]*(s0[p]+s1[p]>=0 ? 1 : -1);
    }
}
