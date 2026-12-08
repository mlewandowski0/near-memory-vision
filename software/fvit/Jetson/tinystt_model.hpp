// tinystt_model.hpp — the model side of the fViT GPU port (tinystt_gpu): sizes, the model archive, the integer
// arithmetic shared by device and host, the parameter structs the kernels receive, the layout of the verification
// dump, the host reference encoder (for the random-input check) and the upload of the weights.
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/tinystt_gpu.cu). Split from that file and
// commented for review; the code is unchanged (identical SASS and PTX, README.md "Identity").
//
// Included once, by tinystt_gpu.cu, inside its anonymous namespace and before tinystt_kernels.cuh (one translation
// unit, as measured). Read first: the arithmetic (clip8, sr, lane8, addrq), then Lin / PassP / Model, then build().
//
// The model: tinySTT v4, layout A, the int8 encoder Cereals runs (tinystt_fabric.cpp on the array,
// cpu_baseline.cpp on the A53s). 100 tokens, each a 108-value picture, embedded to 72 channels; P passes (6 for fViT,
// 3 for fViT-small) of a transformer block — block A for pass 1, block B for passes 2 to P, each pass with its own
// per-channel scales — with six heads of 12, ReLU attention and an MLP of 144; a latent layer of 16 per token.
// Every matrix product is y = clip8((sum x w + 64 bw + 32) >> 6); every other step is an integer shift with rounding
// half up and a clip to int8.

// ---- sizes ----
// T tokens, D channels, H heads of HD, MLP width HID, latent LAT, picture values per token NPIC, the q/k/v width QKVN,
// one activation plane TD, and the most passes the archive holds MAXP.
constexpr int T=100, D=72, H=6, HD=12, HID=144, LAT=16, NPIC=108, QKVN=3*D, TD=T*D, MAXP=6;
// How the products of the linear layers are formed (the variant suffix -int, -f32, -dp4a): README.md "Exactness".
enum Mode { M_INT=0, M_F32=1, M_DP4A=2 };
// Build switch: outputs per thread in the linear layers. The measured builds use the default, 4.
#ifndef LIN_G
#define LIN_G 4      // outputs per thread in the linear layers (build with -DLIN_G=1 for one)
#endif

// ---- model archive (gen_model.py: b"TSTT", count, then 48-byte name, dtype, ndim, dims[4], offset, nbytes) ----
// Every tensor of the archive by name: the weights, the scales and exponents (e.* and pass*.e_*, int32 scalars) and
// the test vectors (tv.*: the pictures of 16 crops and every stage of crop 0).
struct Tensor { int dims[4]={1,1,1,1}; std::vector<uint8_t> data;
                const int8_t *i8() const { return reinterpret_cast<const int8_t*>(data.data()); }
                const int32_t *i32() const { return reinterpret_cast<const int32_t*>(data.data()); } };
std::map<std::string,Tensor> g_ar;
void load_archive(const std::string &path) {
    FILE *f=std::fopen(path.c_str(),"rb");
    if(!f) throw std::runtime_error("cannot open "+path);
    char magic[4]; uint32_t n;
    if(std::fread(magic,1,4,f)!=4 || std::memcmp(magic,"TSTT",4) || std::fread(&n,4,1,f)!=1) throw std::runtime_error("not a tinySTT archive");
    struct Ent { char name[48]; uint32_t dtype,ndim,dims[4]; uint64_t off,nbytes; };
    std::vector<Ent> idx(n);
    for(auto &e:idx) if(std::fread(&e,sizeof(Ent),1,f)!=1) throw std::runtime_error("short index");
    for(auto &e:idx) {
        Tensor t; for(int i=0;i<4;++i) t.dims[i]=int(e.dims[i]);
        t.data.resize(e.nbytes);
        std::fseek(f,long(e.off),SEEK_SET);
        if(std::fread(t.data.data(),1,e.nbytes,f)!=e.nbytes) throw std::runtime_error("short data");
        g_ar[std::string(e.name,strnlen(e.name,48))]=std::move(t);
    }
    std::fclose(f);
}
// A tensor by name (a reference into g_ar), and an int32 scalar by name.
const Tensor &TT(const std::string &k) { auto it=g_ar.find(k); if(it==g_ar.end()) throw std::runtime_error("missing tensor "+k); return it->second; }
int S(const std::string &k) { return TT(k).i32()[0]; }

// ---- arithmetic, shared by the device and the host reference ----
// clip8: saturate to int8. sr(v, s): v / 2^s rounded half up (arithmetic shift of v + 2^(s-1)) for s > 0, v * 2^-s
// for s <= 0. lane8: a linear layer's output from its accumulator (bias included): clip8((acc + 32) >> 6).
// addrq: the residual add of two values held at different exponents: align both (shift left by sa, sb), add, shift
// back by sh with rounding, clip.
__host__ __device__ __forceinline__ int clip8(int v) { return v<-128 ? -128 : v>127 ? 127 : v; }
__host__ __device__ __forceinline__ int sr(int v,int s) { return s>0 ? (v+(1<<(s-1)))>>s : v<<(-s); }   // arithmetic shift
__host__ __device__ __forceinline__ int lane8(int acc) { return clip8((acc+32)>>6); }
__host__ __device__ __forceinline__ int addrq(int a,int b,int sa,int sb,int sh) { return clip8(sr((a<<sa)+(b<<sb),sh)); }

// ---- parameters the kernels receive (Model by value) ----
// One lane layer: w8 int8 [k][o], wf the same as floats, w4 four k per word [k/4][o] (low byte first), b = 64 bw.
// (Each product mode reads its own copy of the same weights.)
struct Lin { const int8_t *w8; const float *wf; const int *w4; const int *b; };
// One pass: its four layers; the norms' per-channel gains and biases (g1, b1 before attention; g2, b2 before the
// MLP); and the shifts derived from the archive's exponents (build()): sh1, sh2 the norms', sq, sk, sv the q/k/v
// rescale, ssh and psh the scores' and the probabilities', osh the attention output's, a1* and a2* the two residual
// adds' (addrq), hsh the hidden layer's.
struct PassP { Lin qkv,proj,ff1,ff2; const int *g1,*b1,*g2,*b2;
               int sh1,sh2,sq,sk,sv,ssh,psh,osh,a1a,a1b,a1s,hsh,a2a,a2b,a2s; };
// The encoder: embedding (108 -> 72), latent layer (72 -> 16), the per-token additive term `extra` (T x D) with the
// shifts of the x0 add, the pass count n and the passes.
struct Model { Lin embed,latent; const int8_t *extra; int x0a,x0b,x0s,n; PassP p[MAXP]; };

// ---- verification dump: every stage of one crop, in the test vectors' layouts ----
// Offsets into the dump buffer: x0 (TD bytes), then per pass the 11 T x D stages S_IN .. S_OUT, the hidden layer
// (T x HID) and the attention probabilities (H x T x T, head-major then query then key).
enum { S_IN, S_N1, S_Q, S_K, S_V, S_APPLY, S_AO, S_MID, S_N2, S_MO, S_OUT, S_N };
constexpr int PASS_SZ=S_N*TD+T*HID+H*T*T, DUMP_SZ=TD+MAXP*PASS_SZ;
__host__ __device__ inline int doff(int pass,int s) { return TD+pass*PASS_SZ+s*TD; }
__host__ __device__ inline int doff_hidden(int pass) { return TD+pass*PASS_SZ+S_N*TD; }
__host__ __device__ inline int doff_attn(int pass) { return doff_hidden(pass)+T*HID; }
