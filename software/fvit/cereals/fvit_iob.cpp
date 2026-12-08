// fViT encoder (tinySTT v4 layout A) on the Cereals v1 60 x 60 array: the program measured on the KV260
// (research/paper/cereals_v1_2026_10/results/lv1_board_20261024: 1.687 ms at 6 passes, 0.897 ms at 3, bit-exact).
// README.md explains the mapping with tables; this header is the short version.
//
// The model. A crop is cut into 100 token pictures (3 colours x 6 x 6 int8, the host tokeniser `pictures`). The
// embedding (108 -> 72) plus a per-token constant (position and size) gives the residual stream x0. Each of up to 6
// passes is a pre-norm transformer block: folded norm, qkv (72 -> 216), 6-head attention with ReLU instead of
// softmax, proj (72 -> 72) + residual, folded norm, MLP (72 -> 144, ReLU, -> 72) + residual. Pass 1 uses block A's
// weights, passes 2-6 the shared block B, each pass its own norms; x0 is added back to the stream before passes 2-6.
// A latent layer (72 -> 16) per token ends the encoder. Everything is int8 with power-of-two scales; every
// requantisation is a round-half-up shift with saturation, so the array reproduces the archive's test vectors exactly.
//
// The mapping. Token t lives in patch g_pot[t] of the 10 x 10 patch grid (6 x 6 PEs a patch). A token's 72 channels
// are stored "channels across": slot s (8 bit-planes) holds channels 36 s .. 36 s + 35, one per PE. Dense layers use
// the patch's 4-lane int8 MAC: activations are packed lane-replicated (word ACT + k = input k in all four lanes),
// weights are packed words of four output rows streamed from the URAM store, and one result word holds four output
// channels: y = clip8((32 + sum_k a_k w_k + 64 b) >> 6).
//
// Attention, "heads in lanes" (K and V never leave the chip). The qkv layer's output rows are permuted so that its
// packed results are the attention operands: lane l of a q / k / v word belongs to head h(Q, l) (quad Q = 0: heads
// 0..3; Q = 1: heads 4, 5, 4, 5). Each token's K and V words are captured (STG) and parked in the store as whole
// frames (SPILL.CHIP); one patch row of keys is read back as a 6-row strip (FETCH.CHIP) and LDG.TILE band t bit b
// hands word b of key patch (row, t) to every patch. Scores: MAC(A = the token's own q word, B = the key's K word),
// 12 per key and quad. ReLU bit-serially, after which the P words are already MAC operands: P.V = MAC(A = P word,
// B = V word), 100 per output word. No host work inside the list.
//
// I/O and timing. Every weight, bias, norm and constant frame is resident in the URAM store (written once, untimed).
// One output = one LOAD.DRAM of the token mosaic, one recorded command list, one UNLOAD.DRAM of the latent
// (run_output, the timed unit of FVIT_REPEAT_SECONDS).
//
// Build switches. None for the measured design. FVIT_KV_HOST, the FVIT_NO_* switches and FVIT_BANDS=8 rebuild the
// development steps of README.md "Ablation" (build.sh VARIANT); code that only an ablation uses is marked
// "ablation". Derived from cereals-benchmarks cereals/workloads/fvit/tinystt_fabric_v2.cpp (Nicholas Fry's v2,
// the earlier measured program): the bit-serial arithmetic kernels and the streamed lane layers are v2's.
//
// Run: fvit_iob ARCHIVE PASSES [OUT_DIR]. OUT_DIR receives programs.txt (every kernel's instruction words),
// events.txt (the recorded list as events, for list_model.py), lists.txt (the recorded list's bytes) and resident.bin
// (the resident store image).
#include "driver.h"
#include "encoding.h"
#include "io_boost.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace cereals;

// ───────────────────────────────────────────────────────────── build switches (README.md "Ablation")
// Each switch undoes one step of the measured design's development; build.sh names the combinations (s1 ... x2b8).
#ifndef FVIT_KV_HOST
#define FVIT_KV_HOST 0          // 1: stage-1 attention, v2's (K and V through the host every pass)
#endif
#ifndef FVIT_NO_REQ_FAST
#define FVIT_NO_REQ_FAST 0      // q / k / v requantised with v2's 24-bit add and clip
#endif
#ifndef FVIT_NO_OVERLAP
#define FVIT_NO_OVERLAP 0       // K / V parked after the qkv layer, not under it
#endif
#ifndef FVIT_NO_DUP_MOVE
#define FVIT_NO_DUP_MOVE 0      // the duplicated quad-1 q / k words made by 12 extra qkv groups
#endif
#ifndef FVIT_NO_STG_FILL
#define FVIT_NO_STG_FILL 0      // the parked frames' STGs in kernels of their own
#endif
#ifndef FVIT_NO_RELU_FAST
#define FVIT_NO_RELU_FAST 0     // pass 1's ReLU-and-shift with v2's 16-bit kernel
#endif
#ifndef FVIT_NO_UNROLL
#define FVIT_NO_UNROLL 0        // score MACs in a one-word REPEAT
#endif
#ifndef FVIT_NO_EMBED_PIPE
#define FVIT_NO_EMBED_PIPE 0    // the mosaic packed after all three frames, 144 channels
#endif
#ifndef FVIT_NO_PACK_SEL
#define FVIT_NO_PACK_SEL 0      // packers with BCAST.SELECT + BCAST.LOCAL + IMPORT.REPL (26 cycles a word)
#endif
#ifndef FVIT_BANDS
#define FVIT_BANDS 10           // 8: for an image without the 10-band LDG.TILE
#endif
constexpr bool kKvHost = FVIT_KV_HOST;
constexpr bool kReqFast = !kKvHost && !FVIT_NO_REQ_FAST;     // the heads-in-lanes refinements
constexpr bool kOverlap = !kKvHost && !FVIT_NO_OVERLAP;
constexpr bool kDupMove = !kKvHost && !FVIT_NO_DUP_MOVE;
constexpr bool kStgFill = !kKvHost && !FVIT_NO_STG_FILL;
constexpr bool kReluFast = !kKvHost && !FVIT_NO_RELU_FAST;
constexpr bool kUnroll = !kKvHost && !FVIT_NO_UNROLL;
constexpr bool kEmbedPipe = !FVIT_NO_EMBED_PIPE;               // both attentions
constexpr bool kPackSel = !FVIT_NO_PACK_SEL;
static_assert(!kDupMove || kOverlap, "the on-array duplication uses the overlapped plane layout");
static_assert(!kStgFill || kDupMove, "STG_FILL places K frame 0's STGs in the duplication kernel");

// ───────────────────────────────────────────────────────────── cereals-v1 encoders not in dip_app's encoding.h
// (the image is built with CEREALS_BCAST_INDEXED and CEREALS_LDG_TILE_BURST; encoder_app's encoding.h has the same
// words under CEREALS_BCAST_INDEXED)
static inline uint32_t fv_bcast_select(int pe) { return enc_raw(0, S_OP, 13, 0, (uint32_t)pe); }
static inline uint32_t fv_bcast_local(int rd, int rs, int b) { return enc_raw(enc_bits_checked(b), S_OP, 14, rd, rs); }
// LDG.TILE of `count` consecutive bits of one band into consecutive planes: one burst (count + 2 cycles).
static inline uint32_t fv_ldg_tile_run(int rd, int first_bit, int band, int count) {
  if (count < 1 || count > 8 || first_bit + count > 8 || band < 0 || band > 15) std::abort();
  if (count == 1) return enc_ldg_tile(rd, first_bit, band);
  return enc_raw(enc_bits_checked(count), S_OP, SOP_LDG, rd,
                 (1u << 7) | (1u << 6) | ((uint32_t)(band & 8) << 5) | ((uint32_t)(band & 7) << 3) | (uint32_t)first_bit);
}

// ───────────────────────────────────────────────────────────── model archive (gen_model.py format, as v2)
struct Tensor {
  int dtype = 0, ndim = 0, dims[4] = {1, 1, 1, 1};
  std::vector<uint8_t> data;
  const int8_t *i8() const { return reinterpret_cast<const int8_t *>(data.data()); }
  const uint8_t *u8() const { return data.data(); }
  const int32_t *i32() const { return reinterpret_cast<const int32_t *>(data.data()); }
};
static std::map<std::string, Tensor> g_archive;
static void load_archive(const char *path) {
  FILE *f = std::fopen(path, "rb");
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  char magic[4]; uint32_t n;
  if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "TSTT", 4) || std::fread(&n, 4, 1, f) != 1)
    throw std::runtime_error("not a tinySTT archive");
  struct Ent { char name[48]; uint32_t dtype, ndim, dims[4]; uint64_t off, nbytes; };
  std::vector<Ent> idx(n);
  for (auto &e : idx)
    if (std::fread(&e, sizeof(Ent), 1, f) != 1) throw std::runtime_error("short index");
  for (auto &e : idx) {
    Tensor t; t.dtype = (int)e.dtype; t.ndim = (int)e.ndim;
    for (int i = 0; i < 4; ++i) t.dims[i] = (int)e.dims[i];
    t.data.resize(e.nbytes);
    std::fseek(f, (long)e.off, SEEK_SET);
    if (std::fread(t.data.data(), 1, e.nbytes, f) != e.nbytes) throw std::runtime_error("short data");
    g_archive[std::string(e.name, strnlen(e.name, 48))] = std::move(t);
  }
  std::fclose(f);
}
static bool has(const std::string &k) { return g_archive.count(k) != 0; }
static const Tensor &tensor(const std::string &k) {
  auto it = g_archive.find(k);
  if (it == g_archive.end()) throw std::runtime_error("missing tensor " + k);
  return it->second;
}
static int scalar(const std::string &k) { return tensor(k).i32()[0]; }

// ───────────────────────────────────────────────────────────── geometry
constexpr int PS = 6, PP = (int)PPA_SIZE, W = (int)PE_SIZE, D = 72, H = 6, HD = 12, HID = 144, LAT = 16, NPIC = 108;
constexpr int NTOK = 100;
constexpr int BANDS = FVIT_BANDS, WPF = 8 * BANDS;      // LDG.TILE bands; packed words per tile frame
static_assert(PP == 10, "fViT layout A places 100 tokens on the 10 x 10 patch grid");
static_assert(BANDS == 8 || BANDS == 10, "8 or 10 LDG.TILE bands");
constexpr uint32_t FB = (uint32_t)W * W;                 // full frame, bytes (3,600)
constexpr uint32_t TB = (uint32_t)PS * W;                // tile frame (6 rows), bytes (360)
static_assert(FB == FRAME_BYTES && TB == TILE_BYTES, "driver frame sizes");
static int g_pot[NTOK], g_top[NTOK];                     // patch of token t, token in patch p
static int IMG = 0;                                      // crop side, pixels
static inline int byte_of(int t, int pe) {               // full-frame byte of local PE pe in the patch of token t
  const int py = g_pot[t] / PP, px = g_pot[t] % PP;
  return (py * PS + pe / PS) * W + px * PS + pe % PS;
}
static inline int pbyte(int patch, int pe) {             // the same by patch index
  return ((patch / PP) * PS + pe / PS) * W + (patch % PP) * PS + pe % PS;
}

// ───────────────────────────────────────────────────────────── plane map (0..1022; GAP_PLANE is 1023)
// README.md "Plane map" lists the values (WPF = 80). A "slot" is 8 planes (36 int8 channels across a patch); a
// "word" is one plane holding a packed 4-lane int8 word in PEs 0..31.
// Dense layers
constexpr int WSTG = 0;                   // 3 staging buffers of WPF streamed weight words
constexpr int OUTC = WSTG + 3 * WPF;      // 16 result words of the current period
constexpr int BIASC = OUTC + 16;          // 16 bias words of the current period
constexpr int ACT = BIASC + 16;           // 180 lane-replicated activation words: 144 (+8), or (stage 1) q 72 + P 100 + 8
constexpr int AP = ACT + 72;              // stage-1 ablation: one head's probabilities, lane-replicated
constexpr int OUT = ACT + 180;            // 72 result words (qkv: 54 or 66 groups; exports read whole 9-word groups)
constexpr int PVO = OUT + 32;             // stage-1 ablation: the six heads' P.V results
constexpr int BIAS = OUT + 72;            // 72 bias words
constexpr int T1 = BIAS + 72;             // 2 slots: the 72-channel input of the next layer
constexpr int HIDB = T1 + 16;             // 4 slots: the 144-channel hidden layer (and the mosaic)
constexpr int SC_G = HIDB + 32;           // folded norm: per-channel scale, 2 slots x 8 planes
constexpr int SC_B = SC_G + 16;           // folded norm: per-channel offset, 2 slots x 24 planes
constexpr int QKV = SC_B + 48;            // 8 slots: exported q / k / v (stage 1: 6)
constexpr int DENSE_END = QKV + 64;
// Heads-in-lanes attention (overlays the dense regions, which are dead during attention)
constexpr int VS = 6;                     // V words staged per P.V group (3 groups of 6)
constexpr int PW = 0;                     // 200 P words: quad Q, key patch j at PW + 100 Q + j (+7 IMPORT overhang)
constexpr int QA = PW + 207;              // 24 q words (+3)
// The K words are made while the qkv layer still streams (ACT..ACT+79, WSTG, OUT, BIAS busy), so they go to the
// free planes above ACT + 80; the V words are parked during the scores, so they must stay clear of KST.
constexpr int VW = kOverlap ? QA + 27 : QA + 54;         // 18 V words
constexpr int KST = VW + 18;              // K staging: 10 keys x 24 words
constexpr int KW = kOverlap ? ACT + 80 : QA + 27;        // 24 K words (+3); dead before KST is first written
constexpr int DUPT = KW + 27;             // 24 planes: scratch of the on-array duplication
static_assert(!kOverlap || DUPT + 24 <= OUT, "K words and the duplication scratch clear of the streaming qkv layer");
constexpr int VST = PW + 207;             // V staging: 100 keys x VS words (after the scores)
constexpr int PVR = VST + 100 * VS;       // 18 P.V result words
constexpr int TMP = PVR + 18;             // 8 planes: one exported chunk of P words
// Persistent
constexpr int C64 = kKvHost ? DENSE_END : std::max(DENSE_END, TMP + 8);  // the constant word {64, 64, 64, 64}
constexpr int X = C64 + 1;                // residual stream, 2 slots
constexpr int X0 = X + 16;                // the stream's first value, re-injected each pass
constexpr int EXTRA = X0 + 16;            // per-token constant (position and size)
constexpr int ACC = EXTRA + 16;           // 24-bit accumulator of the bit-serial kernels
constexpr int XS = ACC + 24;              // 24-bit sign-extended operand
constexpr int CLIPT = XS + 24, CLIPS = CLIPT + 24;       // emit_clip scratch
constexpr int CF = CLIPS + 24, CT = CF + 1;
constexpr int REPL = CT + 1;              // 8 planes: BCAST.LOCAL scratch of the 26-cycle packer (ablation)
constexpr int MASKS = REPL + 8;           // 4 patch-uniform masks of the on-array duplication
constexpr int AQ = REPL + 8;              // stage-1 ablation: 12 words, one head's q, lane-replicated
constexpr int RESC = AQ + 12;             // stage-1 ablation: 3 words, one head's P.V results
constexpr int P1 = RESC + 3;              // stage-1 ablation: 3 slots, one head's probabilities
constexpr int PLANES_END = kKvHost ? P1 + 24 : MASKS + 4;
static_assert(KST + 240 <= OUT + 72 + 72 && KST + 240 <= DENSE_END, "K staging inside the dead dense regions");
static_assert(kKvHost || PVR + 18 + 8 <= C64, "V staging below the persistent planes");
static_assert(PLANES_END <= GAP_PLANE, "planes overrun the hazard-gap plane");
static_assert(SC_B == SC_G + 16, "the scale planes are loaded as one block of 64");
static_assert(QKV >= OUT + 72, "qkv exports must not overwrite the words they read");

// ───────────────────────────────────────────────────────────── kernel cache
// A kernel is built once (instruction words into the kernel cache, i.e. instruction memory) and launched by id.
// kernel_id's cache is per call site (a template per builder lambda), keyed by a hash of the kernel's parameters.
// g_kinfo keeps each kernel's stage label and words for programs.txt / list_model.py.
using Prog = std::vector<uint32_t>;
static uint64_t key(const char *name, std::initializer_list<int> v = {}) {
  uint64_t h = 1469598103934665603ull;
  for (const char *c = name; *c; ++c) { h ^= (uint8_t)*c; h *= 1099511628211ull; }
  for (int x : v) for (int i = 0; i < 4; ++i) { h ^= (uint8_t)(x >> (8 * i)); h *= 1099511628211ull; }
  return h;
}
struct KInfo { std::string name; Prog words; };
static std::vector<KInfo> g_kinfo;                       // by kernel-cache id
static bool g_kstg[KC_MAX];                              // kernel id has an STG
static const char *g_stage = "setup";                    // label of the launches being recorded
struct Stage {
  const char *saved;
  explicit Stage(const char *s) : saved(g_stage) { g_stage = s; }
  ~Stage() { g_stage = saved; }
};
template <typename F>
static int kernel_id(uint64_t k, F build) {
  static std::unordered_map<uint64_t, int> ids;
  auto it = ids.find(k);
  if (it != ids.end()) return it->second;
  Prog p;
  build(p);
  if (p.empty() || (((p[0] >> 24) & 7) == 6 && ((p[0] >> 20) & 15) <= 2))
    throw std::runtime_error("kernels must not start with LDG / STG (the driver would add a guard word)");
  const int id = kc_add(p.data(), (int)p.size());
  if (id < 0) throw std::runtime_error("kernel cache full (instruction memory)");
  if ((int)g_kinfo.size() <= id) g_kinfo.resize(id + 1);
  g_kinfo[id] = {g_stage, p};
  for (uint32_t w : p) if (((w >> 24) & 7) == 6 && (((w >> 20) & 15) == 1 || ((w >> 20) & 15) == 2)) g_kstg[id] = true;
  ids.emplace(k, id);
  return id;
}

// ───────────────────────────────────────────────────────────── command lists
// The encoder is written as io-boost command lists (L_* below append one command). A list ends at a sync point
// (sync()): a host step that needs the list's unloads (a check, the stage-1 K / V round trip, the latent). In
// immediate mode (the stage-by-stage checks) each list runs at once; in record mode the lists are written to the
// store once and replayed per output (run_output).
static std::vector<iob::Cmd> g_cmds;
static uint32_t g_rx_expect = 0;
static int g_last_unload = -1;
static std::vector<std::string> g_ev;                    // the recorded list as events, for list_model.py
static bool g_record = false, g_trace = false;
static long g_n_launch = 0, g_n_fetch = 0, g_n_unload = 0, g_n_spill = 0;
// A SPILL.CHIP placed `n` FETCH.CHIPs later in the list than its STG kernel: the fetches dispatched before it keep
// the array busy while it drains (a FETCH after a SPILL waits for it). Flushed before the next STG kernel and at a
// sync.
struct DSpill { uint32_t addr; int left; };
static std::vector<DSpill> g_dspill;
static void L_spill(uint32_t addr);
static void flush_dspill() {
  for (const DSpill &d : g_dspill) L_spill(d.addr);
  g_dspill.clear();
}
static void dspill_count() {                             // after each FETCH: emit the spills that are due, in order
  for (DSpill &d : g_dspill) --d.left;
  while (!g_dspill.empty() && g_dspill.front().left <= 0) {
    const uint32_t a = g_dspill.front().addr;
    g_dspill.erase(g_dspill.begin());
    L_spill(a);
  }
}
static void L_launch(int id) {
  if (g_kstg[id] && !g_dspill.empty()) flush_dspill();
  const KcEnt &e = g_kc[id];
  g_cmds.push_back(iob::launch(e.off, (uint32_t)e.off + e.len));
  ++g_n_launch;
  if (g_trace) g_ev.push_back("L " + std::to_string(id) + " " + g_stage);
}
template <typename F> static void run_static(uint64_t k, F build) { L_launch(kernel_id(k, build)); }
template <typename F> static void run_static(const char *name, F build) { L_launch(kernel_id(key(name), build)); }
// FETCH.CHIP of a 6-row strip (a tile frame) or a full frame. need: the watermark (0 = resident data); dma_base:
// where the LOAD.DRAM that brings the data starts (for the timing model).
static void L_fetch_tile(uint32_t addr, uint32_t need = 0, uint32_t dma_base = 0) {
  g_cmds.push_back(iob::fetch_chip(addr, W, 1, PS, 0, 0, need));
  ++g_n_fetch;
  if (g_trace) g_ev.push_back("T " + std::to_string(addr) + " " + std::to_string(need ? need - dma_base : 0));
  dspill_count();
}
static void L_fetch_frame(uint32_t addr, uint32_t need = 0, uint32_t dma_base = 0) {
  g_cmds.push_back(iob::fetch_chip(addr, W, 1, 0, 0, 0, need));
  ++g_n_fetch;
  if (g_trace) g_ev.push_back("F " + std::to_string(addr) + " " + std::to_string(need ? need - dma_base : 0));
  dspill_count();
}
static void L_unload() {                                 // a dense full frame to the output stream
  g_last_unload = (int)g_cmds.size();
  g_cmds.push_back(iob::unload_dram(false, false));
  g_rx_expect += FB;
  ++g_n_unload;
  if (g_trace) g_ev.push_back("U");
}
static void L_spill_after(uint32_t addr, int n_fetches) {
  if (n_fetches <= 0) L_spill(addr); else g_dspill.push_back({addr, n_fetches});
}
static void L_spill(uint32_t addr) {
  g_cmds.push_back(iob::spill_chip(addr));
  ++g_n_spill;
  if (g_trace) g_ev.push_back("S " + std::to_string(addr));
}

// ───────────────────────────────────────────────────────────── store layout
// [resident image][mosaic][stage 1: K / V frames][two spill areas][immediate-mode lists][recorded lists]
constexpr uint32_t STORE_BYTES = 512 * 1024;
static std::vector<uint8_t> g_resident;                  // resident image: constants and every tile frame, from byte 0
static uint32_t res_add(const uint8_t *img, uint32_t n) {
  const uint32_t a = (uint32_t)g_resident.size();
  g_resident.insert(g_resident.end(), img, img + n);
  while (g_resident.size() % 32) g_resident.push_back(0);
  return a;
}
static uint32_t g_mos = 0, g_mos_end = 0;                // the token mosaic (3 frames), loaded per output
static uint32_t g_kvh = 0, g_kvh_end = 0;                // stage-1 ablation: the heads' key / value frames, per pass
static uint32_t g_spill[2] = {0, 0};                     // heads in lanes: 6 parked frames per pass, two areas
static uint32_t g_list_base = 0, g_list_next = 0, g_list_run = 0;
// tx_buffer layout: the mosaic at 0, stage 1's K / V frames at 16 KB, lists at 64 KB; the resident image is
// uploaded through offset 0 in chunks before any of these are used. Needs tx_bytes >= 128 KB (module parameter).
constexpr uint32_t TX_MOS = 0, TX_KV = 16u << 10, TX_RES = 0, TX_LIST = 64u << 10;
static uint32_t round32(uint32_t v) { return (v + 31) & ~31u; }

// One sync point. post(rx) runs on the host after the list (rx = its unloads, in list order).
using Post = std::function<void(const uint8_t *)>;
struct Seg { uint32_t list_addr, rx_bytes; Post post; };
static std::vector<Seg> g_segs;                          // the recorded production lists of one output
struct ListDump { uint32_t at, rx; std::vector<uint8_t> bytes; };
static std::vector<ListDump> g_list_dump;                // ... and their bytes, for OUT_DIR/lists.txt
static void run_list(uint32_t addr, uint32_t rx_bytes) {
  if (rx_bytes) iob::rx_arm(rx_bytes);
  iob::list_start(addr / 32);
  iob::list_wait();
  if (rx_bytes) {
    const uint32_t n = iob::rx_wait();
    if (n != rx_bytes) throw std::runtime_error("received " + std::to_string(n) + " bytes, expected " + std::to_string(rx_bytes));
  }
}
static void sync(Post post) {
  flush_dspill();
  if (g_last_unload >= 0) {                              // the list's last unload carries TLAST
    iob::Cmd &c = g_cmds[g_last_unload];
    c.lo |= 2ull << 4;
  }
  g_cmds.push_back(iob::end());
  const std::vector<uint8_t> bytes = iob::list_bytes(g_cmds);
  if (TX_LIST + bytes.size() > iob::tx_bytes()) throw std::runtime_error("list too long for the TX staging area");
  std::memcpy(iob::tx_buffer() + TX_LIST, bytes.data(), bytes.size());
  const uint32_t at = g_record ? g_list_next : g_list_run;
  if (at + bytes.size() > STORE_BYTES) throw std::runtime_error("lists overflow the store");
  iob::store_load(at, TX_LIST, (uint32_t)bytes.size());
  iob::store_wait();
  if (g_record) {
    g_list_dump.push_back({at, g_rx_expect, bytes});
    g_segs.push_back({at, g_rx_expect, post});
    g_list_next = round32(at + (uint32_t)bytes.size());
  } else {
    run_list(at, g_rx_expect);
    if (post) post(iob::rx_buffer());
  }
  if (g_trace) g_ev.push_back("H " + std::to_string(g_rx_expect));
  g_cmds.clear(); g_rx_expect = 0; g_last_unload = -1;
}

// ───────────────────────────────────────────────────────────── host <-> array helpers
// LDG of a fetched full frame: bits 0..7 of each PE's byte -> planes dest..dest+7 (one slot).
static void ldg8(int dest) {
  run_static(key("ldg8", {dest}), [&](Prog &p) {
    p.push_back(enc_setp());
    for (int b = 0; b < 8; ++b) p.push_back(enc_ldg(dest + b, b));
  });
}
// STG of one slot: planes src..src+7 -> capture bits 0..7 (then UNLOAD.DRAM or SPILL.CHIP).
static void stg8(int src) {
  run_static(key("stg8", {src}), [&](Prog &p) {
    p.push_back(enc_setp());
    for (int b = 0; b < 8; ++b) p.push_back(enc_stg(src + b, b));
  });
}
// LDG.TILE words j0..j0+n-1 of a fetched tile frame (word j = band j / 8, bit j % 8) -> planes dest[0..n-1]; runs
// within a band become one burst.
static void emit_tile_loads(Prog &p, const int *dest, int j0, int n) {
  for (int i = 0; i < n;) {
    const int j = j0 + i, band = j / 8;
    int cnt = 1;
    while (i + cnt < n && (j + cnt) / 8 == band && dest[i + cnt] == dest[i] + cnt) ++cnt;
    p.push_back(fv_ldg_tile_run(dest[i], j % 8, band, cnt));
    i += cnt;
  }
}
static void emit_tile_loads(Prog &p, int dest0, int n) {
  std::vector<int> dest(n);
  for (int j = 0; j < n; ++j) dest[j] = dest0 + j;
  emit_tile_loads(p, dest.data(), 0, n);
}
// n_slots unloaded frames -> out[t][36 s + pe] (channels of token t; the checks and the latent).
static void unpack_slots(const uint8_t *rx, int n_slots, int8_t *out) {
  for (int s = 0; s < n_slots; ++s)
    for (int t = 0; t < NTOK; ++t)
      for (int pe = 0; pe < 36; ++pe) out[t * 36 * n_slots + 36 * s + pe] = (int8_t)rx[s * FB + byte_of(t, pe)];
}
static void read_slots(int base, int n_slots) {
  for (int s = 0; s < n_slots; ++s) { stg8(base + 8 * s); L_unload(); }
}

// ───────────────────────────────────────────────────────────── bit-serial kernels (v2's, word for word)
// Values are two's-complement, least-significant plane first. ACC, XS and the CLIP* planes are scratch.

// dst (8 planes) = clip8(src), src a w-bit signed value (w > 8): saturates to 127 / -128, exact otherwise.
// Overflow = any of bits 8..w-1 differs from bit 7.
static void emit_clip(Prog &p, int src, int w, int dst) {
  p.push_back(enc_setp());
  const int n = w - 8;
  p.push_back(enc_mov(CLIPT, src + 8, n));
  p.push_back(enc_sext(CLIPS, src + 7, n));
  p.push_back(enc_xor(CLIPT, CLIPS, n));
  p.push_back(enc_mov(CF, CLIPT, 1));
  for (int b = 1; b < n; ++b) p.push_back(enc_or(CF, CLIPT + b, 1));
  p.push_back(enc_mov(dst, src, 8));
  p.push_back(enc_movp(CF));
  p.push_back(enc_movi(dst, 127, 8));
  p.push_back(enc_andp(src + w - 1));
  p.push_back(enc_movi(dst, 0x80, 8));
  p.push_back(enc_setp());
}
// XS (24 planes) = sign-extended int8 at src.
static void emit_sext24(Prog &p, int src) {
  p.push_back(enc_mov(XS, src, 8));
  p.push_back(enc_sext(XS + 8, src + 7, 16));
}
// Requantising add, per slot s: dst = clip8(round(sum_t x_t 2^e_t / 2^e_out)), x_t the int8 slots at terms[i].base.
// Terms are aligned to the smallest exponent m in a 24-bit accumulator (x_t << (e_t - m)), then rounded half up by
// sh = e_out - m (0..8) and saturated. Exact: no intermediate step loses a bit.
struct Term { int base; int e; };
static void emit_add_requant(Prog &p, const std::vector<Term> &terms, int e_out, int dst, int n_slots) {
  int m = terms[0].e;
  for (auto &t : terms) m = std::min(m, t.e);
  const int sh = e_out - m;
  if (sh < 0 || sh > 8) throw std::runtime_error("add_requant shift out of range");
  for (int s = 0; s < n_slots; ++s) {
    p.push_back(enc_setp());
    p.push_back(enc_movi(ACC, 0, 24));
    for (auto &t : terms) {
      const int k = t.e - m;
      emit_sext24(p, t.base + 8 * s);
      p.push_back(enc_add(ACC + k, XS, 24 - k));
    }
    if (sh > 0) p.push_back(enc_addi(ACC, 1 << (sh - 1), 24));
    emit_clip(p, ACC + sh, 24 - sh, dst + 8 * s);
  }
}
// dst = (max(src, 0) + 2^(sh-1)) >> sh per slot (sh = 0: max(src, 0)), in a 16-bit window: the result is at most
// (127 + 128) >> 1 < 128, so it never needs a clip. Exact.
static void emit_relu_requant(Prog &p, int src, int sh, int dst, int n_slots) {
  if (sh < 0 || sh > 8) throw std::runtime_error("relu shift out of range");
  for (int s = 0; s < n_slots; ++s) {
    p.push_back(enc_setp());
    p.push_back(enc_movi(ACC, 0, 16));
    p.push_back(enc_mov(ACC, src + 8 * s, 8));
    p.push_back(enc_movp(src + 8 * s + 7));
    p.push_back(enc_movi(ACC, 0, 8));
    p.push_back(enc_setp());
    if (sh > 0) p.push_back(enc_addi(ACC, 1 << (sh - 1), 16));
    p.push_back(enc_mov(dst + 8 * s, ACC + sh, 8));
  }
}
// Folded norm, per slot s and channel c (one per PE): dst = clip8(round((g_c x + b_c) / 2^sh)), g_c int8 (planes
// SC_G + 8 s), b_c 24-bit (SC_B + 24 s), both patch-uniform. g x is a bit-serial shift-and-add multiply predicated on
// each bit of g (bit 7 subtracts). Exact in 24 bits.
static void emit_scale(Prog &p, int src, int sh, int dst, int n_slots) {
  for (int s = 0; s < n_slots; ++s) {
    const int G = SC_G + 8 * s, Bb = SC_B + 24 * s;
    p.push_back(enc_setp());
    emit_sext24(p, src + 8 * s);
    p.push_back(enc_mov(ACC, Bb, 24));
    for (int i = 0; i < 7; ++i) {
      p.push_back(enc_movp(G + i));
      p.push_back(enc_add(ACC + i, XS, 24 - i));
    }
    p.push_back(enc_movp(G + 7));
    p.push_back(enc_sub(ACC + 7, XS, 17));
    p.push_back(enc_setp());
    if (sh > 0) p.push_back(enc_addi(ACC, 1 << (sh - 1), 24));
    emit_clip(p, ACC + sh, 24 - sh, dst + 8 * s);
  }
}

// ───────────────────────────────────────────────────────────── STG placement
// An STG blocks the next STG (and LDG) for the capture fence, 2 x patches + 3 = 23 cycles at 10 x 10 (cereals.timing).
// fill_stg() inserts the STGs `stg` (plane, capture bit) into the words of a kernel from index `from` on, each one at
// least kFence cycles of other work after the previous, at points where the predicate is all ones (STG is
// predicated); a one-word REPEAT is split where an STG falls due. STGs left over go at the end. Only the position of
// the STGs changes: the kernel computes the same values.
constexpr int kFence = 2 * PP + 3;
static int word_cost(uint32_t w) {                       // issue cycles, as cereals.timing (approximate where it waits)
  const int ty = (w >> 24) & 7, op = (w >> 20) & 15, bits = (int)((w >> 27) & 31) + 1;
  if (w == 0) return 1;
  if (ty == 0 || ty == 1) return bits;
  if (ty == 3) return op == NEWS_WEST ? bits + 2 : bits;
  if (ty == 4 || ty == 5) return 1;
  if (ty == 6) {
    if (op == 0) return (((w >> 6) & 1) ? (((w >> 7) & 1) ? bits + 2 : 3) : PP + 2);
    if (op == 1 || op == 2) return PP + 1;
    if (op == 4 || op == 8) return bits + 1;
    if (op == 13) return 1;
    if (op == 6 || op == 7) return 0;                      // REPEAT header (the stride word follows)
    return bits;
  }
  if (ty == 7) return (op == 4 || op == 5 || op == 7 || op == 8) ? 17 : 1;
  return 1;
}
static Prog fill_stg(const Prog &in, size_t from, std::vector<std::pair<int, int>> stg) {
  Prog out(in.begin(), in.begin() + (long)from);
  bool pred_all = true;
  for (size_t i = 0; i < from; ++i) {
    const uint32_t w = in[i];
    if (((w >> 24) & 7) == 4) pred_all = ((w >> 20) & 15) == POP_SETP;
  }
  int gap = 1 << 20;
  size_t q = 0;
  auto due = [&]() { return q < stg.size() && pred_all && gap >= kFence; };
  auto emit_stg = [&]() { out.push_back(enc_stg(stg[q].first, stg[q].second)); ++q; gap = 0; };
  for (size_t i = from; i < in.size();) {
    const uint32_t w = in[i];
    const int ty = (w >> 24) & 7, op = (w >> 20) & 15;
    if (ty == 6 && (op == 6 || op == 7)) {                 // REPEAT header, stride word, body
      const int iters = (int)((w >> 10) & 0x3FF) + 1, body = (int)(w & 0x3FF) + 1;
      const uint32_t sw = in[i + 1];
      if (body == 1 && op == 6) {                          // split a one-word loop where an STG falls due
        const uint32_t bw = in[i + 2];
        const int ds = (int)((sw >> 22) & 0x3FF), ss = (int)((sw >> 12) & 0x3FF), c = word_cost(bw);
        int done = 0;
        while (done < iters) {
          if (due()) { emit_stg(); continue; }
          int n = iters - done;
          if (q < stg.size() && pred_all) n = std::min(n, std::max(1, (kFence - gap + c - 1) / c));
          const uint32_t b2 = (bw & ~0xFFFFFu) | ((((bw >> 10) & 0x3FF) + (uint32_t)(done * ds)) & 0x3FF) << 10 |
                              (((bw & 0x3FF) + (uint32_t)(done * ss)) & 0x3FF);
          out.push_back(enc_repeat_hdr(n - 1, 0));
          out.push_back(sw);
          out.push_back(b2);
          done += n; gap += n * c;
        }
        i += 3;
        continue;
      }
      if (due()) emit_stg();
      for (int k = 0; k < 2 + body; ++k) out.push_back(in[i + k]);
      int c = 0;
      for (int k = 0; k < body; ++k) c += word_cost(in[i + 2 + k]);
      gap += iters * c;
      i += 2 + body;
      continue;
    }
    if (due()) emit_stg();
    out.push_back(w);
    if (ty == 4) pred_all = op == POP_SETP;
    gap += word_cost(w);
    ++i;
  }
  if (!pred_all && q < stg.size()) out.push_back(enc_setp());
  while (q < stg.size()) emit_stg();
  return out;
}

// ───────────────────────────────────────────────────────────── tile frames (the resident image's format)
static inline uint64_t transpose8(uint64_t x) {
  uint64_t t;
  t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAull;  x ^= t ^ (t << 7);
  t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCull; x ^= t ^ (t << 14);
  t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ull; x ^= t ^ (t << 28);
  return x;
}
// WPF packed words -> one tile frame image (TB bytes): word j at band j / 8, bit j % 8, bit pe of the word in PE pe.
static void words_to_frame(uint8_t *img, const uint32_t *w) {
  std::memset(img, 0, TB);
  for (int band = 0; band < BANDS; ++band) {
    const uint32_t *wb = w + 8 * band;
    for (int i = 0; i < 4; ++i) {
      uint64_t x = 0;
      for (int b = 0; b < 8; ++b) x |= (uint64_t)((wb[b] >> (8 * i)) & 0xFF) << (8 * b);
      x = transpose8(x);
      for (int q = 0; q < 8; ++q) {
        const int pe = 8 * i + q;
        if (pe < 36) img[(pe / PS) * W + band * PS + pe % PS] = (uint8_t)(x >> (8 * q));
      }
    }
  }
}
// Words w0 .. w0 + WPF - 1 of a stream of n_words words (word x = word(x / n_in, x % n_in); 0 past the end).
template <typename WordFn>
static void build_frame(uint8_t *img, long w0, long n_words, int n_in, WordFn word) {
  uint32_t w[WPF];
  for (int j = 0; j < WPF; ++j) {
    const long x = w0 + j;
    w[j] = x < n_words ? (uint32_t)word((int)(x / n_in), (int)(x % n_in)) : 0u;
  }
  words_to_frame(img, w);
}
static inline uint32_t pack4(int8_t l0, int8_t l1, int8_t l2, int8_t l3) {
  return (uint32_t)(uint8_t)l0 | ((uint32_t)(uint8_t)l1 << 8) | ((uint32_t)(uint8_t)l2 << 16) | ((uint32_t)(uint8_t)l3 << 24);
}
// Up to WPF patch-uniform planes (pattern bit pe = PE pe of every patch) as a tile frame image.
static std::vector<uint8_t> uniform_frame(const uint64_t *pat, int n) {
  std::vector<uint8_t> img(TB, 0);
  for (int j = 0; j < n; ++j)
    for (int pe = 0; pe < 36; ++pe)
      if ((pat[j] >> pe) & 1ull) img[(pe / PS) * W + (j / 8) * PS + pe % PS] |= (uint8_t)(1u << (j % 8));
  return img;
}

// ───────────────────────────────────────────────────────────── folded norms (v2)
// A norm is a per-channel scale g (int8) and offset b (24-bit) folded by gen_model.py; one resident tile frame of 64
// patch-uniform planes (SC_G, SC_B) per norm.
struct ScaleImg { uint32_t addr; int shift; };
static ScaleImg make_scale(const std::string &name) {
  const int8_t *g = tensor(name + ".g").i8();
  const int32_t *b = tensor(name + ".b").i32();
  uint64_t pat[64] = {};
  for (int s = 0; s < 2; ++s)
    for (int pe = 0; pe < 36; ++pe) {
      const int c = 36 * s + pe;
      for (int i = 0; i < 8; ++i) if (((uint8_t)g[c] >> i) & 1) pat[8 * s + i] |= 1ull << pe;
      for (int i = 0; i < 24; ++i) if (((uint32_t)b[c] >> i) & 1) pat[16 + 24 * s + i] |= 1ull << pe;
    }
  const std::vector<uint8_t> img = uniform_frame(pat, 64);
  return {res_add(img.data(), TB), scalar(name + ".shift")};
}
static void load_scale(const ScaleImg &sc) {
  L_fetch_tile(sc.addr);
  run_static("scale_ldg", [](Prog &p) { p.push_back(enc_setp()); emit_tile_loads(p, SC_G, 64); });
}

// ───────────────────────────────────────────────────────────── Type-2 kernels
// Packer: a channels-across tensor (n_ch channels, slots at src) -> lane-replicated packed words: word a_base + c
// holds channel c of the patch's token in all four lanes (the MAC's A operand).
static void emit_pack(Prog &p, int src, int n_ch, int a_base) {
  p.push_back(enc_setp());
  if constexpr (kPackSel) {
    // IMPORT.REPL.SEL (cereals-v1): the select advances by one PE per word and wraps at 36, so one BCAST.SELECT
    // and a one-word REPEAT per slot (17 cycles a word).
    p.push_back(fv_bcast_select(0));
    for (int s = 0; s * 36 < n_ch; ++s) {
      const int n = std::min(36, n_ch - 36 * s);
      if (n > 1) {
        p.push_back(enc_repeat_hdr(n - 1, 0));
        p.push_back(enc_repeat_strides(1, 0));
      }
      p.push_back(enc_t2_import_repl_sel(a_base + 36 * s, src + 8 * s));
    }
  } else {
    for (int ch = 0; ch < n_ch; ++ch) {                   // ablation: v2's indexed packer, 26 cycles a word
      p.push_back(fv_bcast_select(ch % 36));
      p.push_back(fv_bcast_local(REPL, src + 8 * (ch / 36), 8));
      p.push_back(enc_t2_import_repl(a_base + ch, REPL));
    }
  }
}
// EXPORT: packed words (9 per slot of 36 channels) -> slots of bit-planes at dst.
static void emit_export(Prog &p, int words, int n_words, int dst) {
  for (int i = 0; i * 9 < n_words; ++i) p.push_back(enc_t2_export(dst + 8 * i, words + 9 * i));
}

// ── Streamed lane layers (v2's, with WPF words per frame). A layer type is (input width n_in, bias or not, where
// results go, where the activations are). Its weights are a stream of packed words, group g's words for inputs
// 0..n_in-1 in order, WPF words per tile frame. Every period = n_in / gcd(WPF, n_in) frames hold gpc = WPF period /
// n_in whole groups. Kernel body(pos) loads the frame at period position pos into staging buffer pos % nb and runs the
// MACs of the previous position's frame (a word loaded by LDG is not read by a MAC in the same execute). Results land
// in OUTC + j for the j-th group of the period and biases are read from BIASC + j; small period kernels file the
// results and stage the next biases. Stage 1's attention streams are one period long and write straight to their
// destination.
struct LaneType {
  const char *name;
  int n_in, period, gpc, nb;
  bool bias;
  int a_base, outc;
  int n_groups;
  mutable int ids[2][32];
};
static LaneType make_type(const char *name, int n_in, bool bias, int a_base, int outc) {
  LaneType t{name, n_in, n_in / std::gcd(WPF, n_in), 0, 0, bias, a_base, outc, 0, {}};
  for (auto &row : t.ids) for (int &x : row) x = -1;
  t.gpc = WPF * t.period / n_in;
  t.nb = (t.period % 3 == 0) ? 3 : 2;
  if (t.period % t.nb != 0 && t.period != 1) throw std::runtime_error("unsupported stream period");
  if (t.gpc > 16) throw std::runtime_error("too many groups per period");
  if (t.period > 32) throw std::runtime_error("period too long");
  return t;
}
static const LaneType L72 = make_type("d72", 72, true, ACT, OUTC);
static const LaneType L144 = make_type("d144", 144, true, ACT, OUTC);
static const LaneType L128 = make_type("d128", 128, true, ACT, OUTC);   // the embedding, 108 inputs padded to 128

// Body kernel: [LDG.TILE of this frame into its staging buffer] + for every group of the previous frame:
// START, a run of MACs (A = ACT + k, B = streamed word), [MAC(C64, bias)], SCALE_CLIP -> OUTC + j.
static void emit_body(Prog &p, const LaneType &t, int pos, bool load) {
  p.push_back(enc_setp());
  if (load) emit_tile_loads(p, WSTG + WPF * (pos % t.nb), WPF);
  const int q = (pos + t.period - 1) % t.period;           // the frame loaded one launch earlier
  const int qbuf = WSTG + WPF * (q % t.nb);
  for (int w = WPF * q; w < WPF * q + WPF;) {
    const int j = w / t.n_in, k = w % t.n_in;
    if (t.n_groups && j >= t.n_groups) break;
    if (load && q % t.nb == pos % t.nb) throw std::runtime_error("stream reads the buffer it loads");
    const int end = std::min(WPF * q + WPF, (j + 1) * t.n_in);
    if (k == 0) p.push_back(enc_t2_start());
    const int len = end - w;
    p.push_back(enc_repeat_hdr(len - 1, 0));
    p.push_back(enc_repeat_strides(1, 1));
    p.push_back(enc_t2_mac(t.a_base + k, qbuf + (w - WPF * q)));
    if (end == (j + 1) * t.n_in) {
      if (t.bias) p.push_back(enc_t2_mac(C64, BIASC + j));
      p.push_back(enc_t2_scale_clip(t.outc + j));
    }
    w = end;
  }
}
// g_body_stg: STGs (plane, capture bit) for the next body kernel to carry in its MAC section (the K frames parked
// under the qkv layer), and g_body_spill the store address of its SPILL.CHIP (two FETCHes later).
static std::vector<std::pair<int, int>> g_body_stg;
static uint32_t g_body_spill = 0;
static size_t after_loads(const Prog &p) {               // index after the leading SETP and LDG words
  size_t i = 1;
  while (i < p.size() && ((p[i] >> 24) & 7) == 6 && ((p[i] >> 20) & 15) == 0) ++i;
  return i;
}
static void run_body(const LaneType &t, int pos, bool load) {
  if (!g_body_stg.empty()) {
    const std::vector<std::pair<int, int>> stg = g_body_stg;
    g_body_stg.clear();
    run_static(key(t.name, {pos, load, t.n_in, t.n_groups, stg[0].first, (int)stg.size(), 1}), [&](Prog &p) {
      emit_body(p, t, pos, load);
      p = fill_stg(p, after_loads(p), stg);
    });
    L_spill_after(g_body_spill, 2);
    return;
  }
  int &id = t.ids[load][pos];
  if (id < 0) id = kernel_id(key(t.name, {pos, load, t.n_in, t.n_groups}), [&](Prog &p) { emit_body(p, t, pos, load); });
  L_launch(id);
}

// A dense layer: its tile frames resident in the store. Optional maps: output row r of the stream = archive row
// rows[r] (-1: zero), input k of the stream = archive column cols[k] (-1: zero).
struct Dense {
  const LaneType *t = nullptr;
  int G = 0, F = 0, C = 0;                               // groups of 4 output rows, weight frames, periods
  std::vector<uint32_t> frame_addr, bias_addr;
  mutable std::vector<int> period_ids;
};
static std::map<std::string, Dense> g_dense;
static const Dense &dense_layer(const std::string &key_, const std::string &name, int n_out_eff, int n_in_real,
                                const LaneType &t, const std::vector<int> &rows = {}, const std::vector<int> &cols = {}) {
  auto it = g_dense.find(key_);
  if (it != g_dense.end()) return it->second;
  const Tensor &wt = tensor(name + ".w");
  const int n_out = wt.dims[0];
  if (wt.dims[1] != n_in_real) throw std::runtime_error(name + ": unexpected input width");
  auto row = [&](int r) { return rows.empty() ? (r < n_out ? r : -1) : rows[r]; };
  auto col = [&](int k) { return cols.empty() ? (k < n_in_real ? k : -1) : (k < (int)cols.size() ? cols[k] : -1); };
  Dense d; d.t = &t; d.G = (n_out_eff + 3) / 4;
  if (d.G > 72) throw std::runtime_error("too many groups for OUT / BIAS");
  const long n_words = (long)d.G * t.n_in;
  d.F = (int)((n_words + WPF - 1) / WPF);
  d.C = (d.G + t.gpc - 1) / t.gpc;
  const int8_t *w = wt.i8();
  const int8_t *bw = tensor(name + ".bw").i8();
  std::vector<uint8_t> img(TB);
  for (int f = 0; f < d.F; ++f) {
    build_frame(img.data(), (long)WPF * f, n_words, t.n_in, [&](int g, int k) {
      const int c = col(k);
      if (c < 0) return (uint32_t)0;
      int8_t l[4];
      for (int i = 0; i < 4; ++i) { const int r = 4 * g + i < n_out_eff ? row(4 * g + i) : -1; l[i] = r >= 0 ? w[r * n_in_real + c] : 0; }
      return pack4(l[0], l[1], l[2], l[3]);
    });
    d.frame_addr.push_back(res_add(img.data(), TB));
  }
  for (int b = 0; b * WPF < d.G; ++b) {
    build_frame(img.data(), (long)WPF * b, d.G, 1, [&](int g, int) {
      int8_t l[4];
      for (int i = 0; i < 4; ++i) { const int r = 4 * g + i < n_out_eff ? row(4 * g + i) : -1; l[i] = r >= 0 ? bw[r] : 0; }
      return pack4(l[0], l[1], l[2], l[3]);
    });
    d.bias_addr.push_back(res_add(img.data(), TB));
  }
  return g_dense.emplace(key_, std::move(d)).first->second;
}
// Period kernel: file period c-1's results into OUT + gpc (c-1) + j and stage period c's biases.
static void run_period(const Dense &d, int c) {
  const LaneType &t = *d.t;
  if ((int)d.period_ids.size() <= c) d.period_ids.resize(c + 1, -1);
  int &id = d.period_ids[c];
  if (id < 0) id = kernel_id(key("period", {t.n_in, d.G, c, WPF}), [&](Prog &p) {
    p.push_back(enc_setp());
    if (c > 0)
      for (int j = 0; j < t.gpc; ++j) {
        const int g = t.gpc * (c - 1) + j;
        if (g < d.G) p.push_back(enc_mov(OUT + g, OUTC + j, 1));
      }
    if (t.bias && c < d.C)
      for (int j = 0; j < t.gpc; ++j) {
        const int g = t.gpc * c + j;
        if (g < d.G) p.push_back(enc_mov(BIASC + j, BIAS + g, 1));
      }
  });
  L_launch(id);
}
// The layer: out words OUT + g for every token, lane l = clip8((32 + sum_k ACT[k] W[4g+l][k] + 64 b[4g+l]) >> 6)
// (exact: the 24-bit accumulator cannot overflow for 144 int8 products, and SCALE_CLIP rounds and saturates).
// hook(f), if given, runs before frame f's FETCH (f < F) and before the last body (f == F): it may add launches
// (and deferred spills) between the layer's kernels. It must not touch the planes the layer uses.
static void dense(const Dense &d, const std::function<void(int)> &hook = nullptr) {
  const LaneType &t = *d.t;
  for (int b = 0; b < (int)d.bias_addr.size(); ++b) {
    const int n = std::min(WPF, d.G - WPF * b);
    L_fetch_tile(d.bias_addr[b]);
    run_static(key("bias_ldg", {n, b, WPF}), [&](Prog &p) { p.push_back(enc_setp()); emit_tile_loads(p, BIAS + WPF * b, n); });
  }
  run_period(d, 0);
  for (int f = 0; f < d.F; ++f) {                            // v2's TINYSTT_NO_EMPTY_FRAME
    if (hook) hook(f);
    L_fetch_tile(d.frame_addr[f]);
    run_body(t, f % t.period, true);
    if (f >= 1 && f % t.period == 0) run_period(d, f / t.period);
  }
  if (hook) hook(d.F);
  run_body(t, d.F % t.period, false);                        // the last frame's MACs, nothing to load
  run_period(d, (d.F + t.period - 1) / t.period);
}

// ───────────────────────────────────────────────────────────── checks against the archive's test vectors
static int g_check_crop = -1;                            // >= 0: the crop whose stages are checked (immediate mode)
static long g_bad_total = 0;
static void check(const char *what, const int8_t *got, const std::string &key_, int n_tok, int n_ch, int stride_ch) {
  if (g_check_crop < 0) return;
  const Tensor &t = tensor("tv." + key_);
  const int8_t *ref = t.i8() + (size_t)g_check_crop * n_tok * n_ch;
  int bad = 0, first = -1;
  for (int i = 0; i < n_tok; ++i)
    for (int c = 0; c < n_ch; ++c)
      if (got[i * stride_ch + c] != ref[i * n_ch + c]) { if (first < 0) first = i * n_ch + c; ++bad; }
  g_bad_total += bad;
  std::printf("  %-18s %6d / %6d mismatches", what, bad, n_tok * n_ch);
  if (bad) std::printf("  (first: token %d ch %d got %d want %d)", first / n_ch, first % n_ch,
                       got[(first / n_ch) * stride_ch + first % n_ch], ref[first]);
  std::printf("\n");
}
// Read back n_slots slots at base and compare (in the stream's channel order unless perm: position -> archive channel).
// Ends the list (a sync point); only in check mode.
static void check_slots(const char *what, int base, int n_slots, const std::string &key_, int n_ch,
                        std::vector<int> perm = {}) {
  if (g_check_crop < 0) return;
  read_slots(base, n_slots);
  const std::string w = what;
  sync([=](const uint8_t *rx) {
    std::vector<int8_t> buf(NTOK * 36 * n_slots), out(NTOK * n_ch, 0);
    unpack_slots(rx, n_slots, buf.data());
    if (perm.empty()) { check(w.c_str(), buf.data(), key_, NTOK, n_ch, 36 * n_slots); return; }
    for (int t = 0; t < NTOK; ++t)
      for (int pos = 0; pos < (int)perm.size(); ++pos)
        if (perm[pos] >= 0) out[t * n_ch + perm[pos]] = buf[t * 36 * n_slots + pos];
    check(w.c_str(), out.data(), key_, NTOK, n_ch, n_ch);
  });
}

// ───────────────────────────────────────────────────────────── model constants of one pass
static void pack72() { run_static("pack72", [](Prog &p) { emit_pack(p, T1, D, ACT); }); }
static void pack144() { run_static("pack144", [](Prog &p) { emit_pack(p, HIDB, HID, ACT); }); }

struct PassC {
  std::string pn;                                        // test-vector prefix, "pass<i>."
  ScaleImg norm1, norm2;
  int e_qkv, e_q, e_k, e_v, p_sh, e_ao, h_sh, e_mo;      // exponents and shifts from the archive
  const Dense *qkv, *proj, *ff1, *ff2;
};
static std::vector<PassC> g_pass;
static const Dense *g_embed, *g_latent;
static int g_e_stream, g_e_embed_out, g_e_extra;
static std::string g_latent_key;
static uint32_t g_extra_addr[2], g_c64_addr;

// ───────────────────────────────────────────────────────────── attention: heads in lanes, K / V on chip
// Quad Q, lane l -> head: Q 0: heads 0..3; Q 1: heads 4, 5, 4, 5 (the two-head quad duplicated, so that its P words
// can be A operands of P.V with two V output dims per word).
static inline int head_of(int Q, int l) { return Q == 0 ? l : 4 + (l & 1); }
constexpr int NQW = 24, NKW = 24, NVW = 18;               // q / k / v words per token (operands)
// The qkv layer makes 18 groups each of q, k and v, all in the "two-dim" layout of the V words (12 quad-0 words,
// then 6 words (4, d), (5, d), (4, d + 6), (5, d + 6)); the 12 duplicated quad-1 words of q and k are built on the
// array by masked NEWS moves (emit_post). Ablation (FVIT_NO_DUP_MOVE): 24 groups of q and k in the (Q, d) layout.
constexpr int NQG = kDupMove ? 18 : NQW, NKG = kDupMove ? 18 : NKW;
// k groups first, so the K words are ready mid-layer (ablation FVIT_NO_OVERLAP: q, k, v).
constexpr int GK = kOverlap ? 0 : NQG, GQ = kOverlap ? NKG : 0, GV = NKG + NQG;
// The two-dim word layout: word w < 12 lanes (head l, dim w); w >= 12 lanes (4, e), (5, e), (4, e + 6), (5, e + 6).
static inline int twodim_channel(int w, int l) {
  return w < HD ? HD * l + w : HD * (4 + (l & 1)) + (w - HD) + 6 * (l >> 1);
}
// Output row of the permuted qkv layer: group g, lane l -> archive row (q 0..71, k 72..143, v 144..215).
static std::vector<int> hl_qkv_rows() {
  std::vector<int> r(4 * (NQG + NKG + NVW));
  for (int g = 0; g < NQG + NKG + NVW; ++g)
    for (int l = 0; l < 4; ++l) {
      int row;
      if (g >= GV && g < GV + NVW) {                        // v word, two-dim layout
        row = 2 * D + twodim_channel(g - GV, l);
      } else {
        const bool isq = g >= GQ && g < GQ + NQG;
        const int base = isq ? 0 : D, w = isq ? g - GQ : g - GK;
        if constexpr (kDupMove) {
          row = base + twodim_channel(w, l);
        } else {                                            // ablation: q or k word (Q, d), quad 1 duplicated
          const int Q = w / HD, d = w % HD;
          row = base + HD * head_of(Q, l) + d;
        }
      }
      r[4 * g + l] = row;
    }
  return r;
}
// The P.V results come back as words in the two-dim layout. Exported, position 4 w + l of the two slots holds
// archive channel hl_apply_perm()[pos]; the proj layer's input columns are permuted the same way.
static std::vector<int> hl_apply_perm() {
  std::vector<int> v(D);
  for (int w = 0; w < NVW; ++w)
    for (int l = 0; l < 4; ++l)
      v[4 * w + l] = w < HD ? HD * l + w : HD * head_of(1, l) + (w - HD) + 6 * (l >> 1);
  return v;
}
// Channels of a qkv slot group, exported: position pos (word pos / 4, lane pos % 4) -> archive channel (or -1).
static int g_first(int which) { return which == 0 ? GQ : which == 1 ? GK : GV; }
static std::vector<int> qkv_slot_perm(int which /* 0 q, 1 k, 2 v */) {
  const std::vector<int> rows = hl_qkv_rows();
  const int g0 = g_first(which), n = which == 2 ? NVW : which == 1 ? NKG : NQG;
  std::vector<int> v(36 * ((n + 8) / 9), -1);
  for (int pos = 0; pos < 4 * n; ++pos) {
    const int g = g0 + pos / 4, l = pos % 4;
    if (n == 24 && pos / 4 >= HD && (l & 2)) continue;     // the duplicated lanes: checked through the scores
    v[pos] = rows[4 * g + l] - D * which;
  }
  return v;
}
// Requantise n_slots int8 slots in place from exponent e_in to e_out (sh = e_out - e_in): clip8(shift_round(x, sh))
// of an int8 x never clips for sh >= 1 (|x + 2^(sh-1)| >> sh <= 64) and is x for sh = 0, so a rounding shift in an
// (8 + sh)-bit window is exact. Ablation (FVIT_NO_REQ_FAST): v2's 24-bit add_requant, same values.
static void emit_requant1(Prog &p, int base, int n_slots, int e_in, int e_out) {
  if constexpr (kReqFast) {
    const int sh = e_out - e_in;
    if (sh < 0 || sh > 8) throw std::runtime_error("requant shift out of range");
    if (sh == 0) return;
    for (int s = 0; s < n_slots; ++s) {
      const int x = base + 8 * s;
      p.push_back(enc_setp());
      p.push_back(enc_mov(ACC, x, 8));
      p.push_back(enc_sext(ACC + 8, x + 7, sh));
      p.push_back(enc_addi(ACC, 1 << (sh - 1), 8 + sh));
      p.push_back(enc_mov(x, ACC + sh, 8));
    }
  } else {
    emit_add_requant(p, {{base, e_in}}, e_out, base, n_slots);
  }
}
// Masks of the on-array duplication (PE index p = 6 r + c of a patch): words 3..8 of a slot (PEs 12..35) are
// two-dim words (a, b, a', b'); DS1 takes (a, b, a, b): PEs p % 4 in {2, 3} from p - 2 (east 2 in the row, or south 1
// + west 4 across it); DS2 takes (a', b', a', b'): PEs p % 4 in {0, 1} from p + 2 (west 2, or north 1 + east 4).
static uint64_t dup_mask(int k /* 0 E2, 1 S1W4, 2 W2, 3 N1E4 */) {
  uint64_t m = 0;
  for (int p = 12; p < 36; ++p) {
    const bool hi = (p % 4) >= 2;
    const int src = hi ? p - 2 : p + 2, same_row = src / 6 == p / 6;
    if (hi && k == (same_row ? 0 : 1)) m |= 1ull << p;
    if (!hi && k == (same_row ? 2 : 3)) m |= 1ull << p;
  }
  return m;
}
// dst <- src moved n1 steps in direction d1 then n2 in d2 (8 planes, through scratch TM1 / TM2); only the last step
// is predicated (by mask), so dst changes in the masked PEs only.
static void emit_move(Prog &p, int dst, int src, int mask, int d1, int n1, int d2, int n2) {
  const int TM1 = DUPT + 8, TM2 = DUPT + 16;
  std::vector<int> dirs;
  for (int i = 0; i < n1; ++i) dirs.push_back(d1);
  for (int i = 0; i < n2; ++i) dirs.push_back(d2);
  int cur = src, other = TM1;
  p.push_back(enc_setp());
  for (size_t i = 0; i + 1 < dirs.size(); ++i) {
    p.push_back(enc_news(other, cur, dirs[i], 8));
    cur = other; other = (other == TM1) ? TM2 : TM1;
  }
  p.push_back(enc_movp(mask));
  p.push_back(enc_news(dst, cur, dirs.back(), 8));
  p.push_back(enc_setp());
}
// q / k / v post-processing (which 0 q -> QA, 1 k -> KW, 2 v -> VW): EXPORT the layer's result words OUT + group
// into slots at QKV + 24 which, requantise from e_qkv to e_q / e_k / e_v (emit_requant1, exact), IMPORT back as
// operand words. For q and k the duplicated quad-1 words (12..23) are built from slot 1 by the masked moves.
// stg: STGs to interleave once words dst..dst+8 are final (K frame 0, under the qkv layer).
static void emit_post(Prog &p, int which, const PassC &c, std::vector<std::pair<int, int>> stg = {}) {
  const int n = which == 2 ? NVW : which == 1 ? NKG : NQG, ns = (n + 8) / 9, q0 = QKV + 24 * which;
  const int dst = which == 0 ? QA : which == 1 ? KW : VW, e_out = which == 0 ? c.e_q : which == 1 ? c.e_k : c.e_v;
  p.push_back(enc_setp());
  emit_export(p, OUT + g_first(which), n, q0);
  emit_requant1(p, q0, ns, c.e_qkv, e_out);
  p.push_back(enc_setp());
  if constexpr (kDupMove) {
    if (which < 2) {                                        // words 0..11 quad 0, 12..23 the duplicated quad
      const int S1 = q0 + 8, DS = DUPT;
      p.push_back(enc_t2_import(dst, q0));                  // quad-0 dims 0..8
      const size_t mark = p.size();                         // words dst..dst+8 are final from here
      p.push_back(enc_mov(DS, S1, 8));                      // DS2: dims 6..11 -> words 3..8
      emit_move(p, DS, S1, MASKS + 2, NEWS_WEST, 2, NEWS_WEST, 0);
      emit_move(p, DS, S1, MASKS + 3, NEWS_NORTH, 1, NEWS_EAST, 4);
      p.push_back(enc_t2_import(dst + 15, DS));             // words 15..17 rewritten by DS1 below
      p.push_back(enc_mov(DS, S1, 8));                      // DS1: dims 0..5 -> words 3..8
      emit_move(p, DS, S1, MASKS + 0, NEWS_EAST, 2, NEWS_EAST, 0);
      emit_move(p, DS, S1, MASKS + 1, NEWS_SOUTH, 1, NEWS_WEST, 4);
      p.push_back(enc_t2_import(dst + 9, DS));              // quad-0 dims 9..11, duplicated dims 0..5
      if (!stg.empty()) p = fill_stg(p, mark, stg);
      return;
    }
  }
  if (!stg.empty()) throw std::runtime_error("STGs in emit_post need the on-array duplication");
  for (int s = 0; s < ns; ++s) p.push_back(enc_t2_import(dst + 9 * s, q0 + 8 * s));
}
// STG kernels of the parked frames: K words 8f..8f+7 -> capture bits 0..7; V words VS g.. -> bits 0..VS-1.
// (The measured design folds these STGs into other kernels with fill_stg; the kernels below are the ablations'.)
static void stg_k(int f) {
  run_static(key("stg_k", {f}), [&](Prog &p) {
    p.push_back(enc_setp());
    for (int b = 0; b < 8; ++b) p.push_back(enc_stg(KW + 8 * f + b, b));
  });
}
static void stg_v(int g) {
  run_static(key("stg_v", {g}), [&](Prog &p) {
    p.push_back(enc_setp());
    for (int b = 0; b < VS; ++b) p.push_back(enc_stg(VW + VS * g + b, b));
  });
}
static std::vector<std::pair<int, int>> k_frame_stgs(int f) {
  std::vector<std::pair<int, int>> v;
  for (int b = 0; b < 8; ++b) v.push_back({KW + 8 * f + b, b});
  return v;
}

// The qkv layer, with the K words made and parked (3 frames of 8 words at sp, sp + FB, sp + 2 FB) while the q and v
// groups still stream: once the period kernel has filed the last k group (frame fk), post_k EXPORTs, requantises
// and IMPORTs them, with K frame 0's STGs in its duplication moves; frames 1 and 2 ride in body kernels three frames
// apart; each SPILL.CHIP follows three (frame 0) or two FETCHes later, so its drain runs under the layer. Then q and v.
static void qkv_layer_park_k(const PassC &c, uint32_t sp) {
  if constexpr (kOverlap) {
    const int fk = ((GK + NKW - 1) / c.qkv->t->gpc + 1) * c.qkv->t->period + 1;
    if (fk + 4 >= c.qkv->F) throw std::runtime_error("the qkv stream is too short to park K inside it");
    { Stage st("qkv");
    if constexpr (kStgFill) {
      if (fk + 9 >= c.qkv->F) throw std::runtime_error("the qkv stream is too short to park K inside it");
      dense(*c.qkv, [&](int f) {
        if (f == fk) {
          Stage s2("qkv_post");
          run_static(key("post_k_stg", {c.e_qkv, c.e_k}), [&](Prog &p) { emit_post(p, 1, c, k_frame_stgs(0)); });
          L_spill_after(sp, 3);
        }
        if (f == fk + 3 || f == fk + 6) {
          g_body_stg = k_frame_stgs((f - fk) / 3);
          g_body_spill = sp + (f - fk) / 3 * FB;
        }
      });
    } else {                                                // ablation FVIT_NO_STG_FILL: STG kernels of their own
      dense(*c.qkv, [&](int f) {
        if (f == fk) {
          Stage s2("qkv_post");
          run_static(key("post_k", {c.e_qkv, c.e_k}), [&](Prog &p) { emit_post(p, 1, c); });
        }
        if (f == fk || f == fk + 2 || f == fk + 4) {
          Stage s2("kv_park");
          const int kf = (f - fk) / 2;
          stg_k(kf);
          L_spill_after(sp + kf * FB, 2);
        }
      });
    }
    }
    { Stage st("qkv_post");
    run_static(key("post_qv", {c.e_qkv, c.e_q, c.e_v}), [&](Prog &p) { emit_post(p, 0, c); emit_post(p, 2, c); });
    }
  } else {                                                  // ablation FVIT_NO_OVERLAP: the layer, then q, k, v
    { Stage st("qkv"); dense(*c.qkv); }
    { Stage st("qkv_post");
    run_static(key("qkv_post_hl", {c.e_qkv, c.e_q, c.e_k, c.e_v}), [&](Prog &p) {
      emit_post(p, 0, c); emit_post(p, 1, c); emit_post(p, 2, c);
    });
    }
  }
}

// Scores, one patch row of keys at a time: 3 strips (K words 8f..8f+7 of the row's 10 keys) -> K staging
// KST + 24 t + word, then 20 score words (key j = 10 pr + t, quad Q): P word PW + 100 Q + j, lane l =
// clip8((32 + sum_d q[h, d] k_j[h, d]) >> 6), h = head_of(Q, l). The V words are parked here (3 frames of 6 words at
// sp + 3 FB ..): V frame pr - 1's STGs ride in the score kernel of rows 1..3, each SPILL three FETCHes later.
// With an 8-band LDG.TILE (FVIT_BANDS=8) keys 8, 9 of a row come from a second strip fetched 48 bytes to the right
// (their columns as bands 0, 1).
constexpr int NPART = BANDS >= PP ? 1 : 2;
static void fetch_key_row(uint32_t frame, int pr, int part) { L_fetch_tile(frame + pr * TB + (part ? 48 : 0)); }
static void keys_of(int part, int &t0, int &t1) { t0 = part ? 8 : 0; t1 = (NPART == 1 || part) ? PP : 8; }
static void scores(uint32_t sp) {
  for (int pr = 0; pr < PP; ++pr) {
    { Stage st("attn.scores");
    for (int f = 0; f < 3; ++f) for (int part = 0; part < NPART; ++part) fetch_key_row(sp + f * FB, pr, part);
    }
    if constexpr (kOverlap && !kStgFill) {                  // ablation FVIT_NO_STG_FILL: STG kernels of their own
      if (pr >= 1 && pr <= 3) { Stage st("kv_park"); stg_v(pr - 1); L_spill(sp + (3 + pr - 1) * FB); }
    }
    Stage st("attn.scores");
    for (int f = 0; f < 3; ++f)
      for (int part = 0; part < NPART; ++part)
        run_static(key("ld_k", {f, part, NPART}), [&](Prog &p) {         // LDG.TILE band t bits 0..7 -> key t's words
          int t0, t1; keys_of(part, t0, t1);
          p.push_back(enc_setp());
          for (int t = t0; t < t1; ++t) p.push_back(fv_ldg_tile_run(KST + 24 * t + 8 * f, 0, t - t0, 8));
        });
    const bool vfold = kOverlap && kStgFill && pr >= 1 && pr <= 3;     // V frame pr - 1's STGs in this kernel
    run_static(key("scores_hl", {pr, vfold}), [&](Prog &p) {
      p.push_back(enc_setp());
      for (int t = 0; t < PP; ++t)
        for (int Q = 0; Q < 2; ++Q) {
          p.push_back(enc_t2_start());
          if constexpr (kUnroll) {
            for (int d = 0; d < HD; ++d) p.push_back(enc_t2_mac(QA + HD * Q + d, KST + 24 * t + HD * Q + d));
          } else {                                          // ablation FVIT_NO_UNROLL
            p.push_back(enc_repeat_hdr(HD - 1, 0));
            p.push_back(enc_repeat_strides(1, 1));
            p.push_back(enc_t2_mac(QA + HD * Q, KST + 24 * t + HD * Q));
          }
          p.push_back(enc_t2_scale_clip(PW + 100 * Q + PP * pr + t));
        }
      if (vfold) {
        std::vector<std::pair<int, int>> stg;
        for (int b = 0; b < VS; ++b) stg.push_back({VW + VS * (pr - 1) + b, b});
        p = fill_stg(p, 1, stg);
      }
    });
    if (vfold) L_spill_after(sp + (3 + pr - 1) * FB, 3);
  }
}
// ReLU (and pass 1's rounding shift p_sh = 2; 0 in passes 2-6) on the 200 P words: 23 chunks of EXPORT 9 words ->
// 8 planes at TMP, bit-serial, IMPORT back. P = max(s, 0), or (max(s, 0) + 2^(p_sh-1)) >> p_sh: at most 128 + 127 =
// 255 before the shift, so an unsigned 8-bit add is exact (ablation FVIT_NO_RELU_FAST: v2's 16-bit kernel).
static void relu(const PassC &c) {
  Stage st("attn.relu");
  run_static(key("relu_hl", {c.p_sh}), [&](Prog &p) {
    for (int ch = 0; ch < 23; ++ch) {
      p.push_back(enc_setp());
      p.push_back(enc_t2_export(TMP, PW + 9 * ch));
      if (c.p_sh == 0) {                                   // P = max(s, 0): clear negative values in place
        p.push_back(enc_movp(TMP + 7));
        p.push_back(enc_movi(TMP, 0, 8));
        p.push_back(enc_setp());
      } else if constexpr (kReluFast) {
        p.push_back(enc_movp(TMP + 7));
        p.push_back(enc_movi(TMP, 0, 8));
        p.push_back(enc_setp());
        p.push_back(enc_addi(TMP, 1 << (c.p_sh - 1), 8));
        p.push_back(enc_mov(TMP, TMP + c.p_sh, 8 - c.p_sh));
        p.push_back(enc_movi(TMP + 8 - c.p_sh, 0, c.p_sh));
      } else {
        emit_relu_requant(p, TMP, c.p_sh, TMP, 1);
      }
      p.push_back(enc_t2_import(PW + 9 * ch, TMP));
    }
  });
}
// P.V: three groups of 6 output words. Each group stages its V words of all 100 keys (10 strips: LDG.TILE band t
// bits 0..5 -> VST + VS (10 pr + t)), then per output word: START, 100 MACs (A = P word of key j, B = V word of key j),
// SCALE_CLIP -> PVR + word, lane l = clip8((32 + sum_j P[h, j] v_j[h, e]) >> 6).
static void pv(uint32_t sp) {
  Stage st("attn.pv");
  for (int g = 0; g < 3; ++g) {
    for (int pr = 0; pr < PP; ++pr)
      for (int part = 0; part < NPART; ++part) {
        fetch_key_row(sp + (3 + g) * FB, pr, part);
        run_static(key("ld_v", {pr, part, NPART}), [&](Prog &p) {
          int t0, t1; keys_of(part, t0, t1);
          p.push_back(enc_setp());
          for (int t = t0; t < t1; ++t) p.push_back(fv_ldg_tile_run(VST + VS * (PP * pr + t), 0, t - t0, VS));
        });
      }
    run_static(key("pv_hl", {g}), [&](Prog &p) {
      p.push_back(enc_setp());
      for (int w = 0; w < VS; ++w) {
        const int word = VS * g + w, Q = word < HD ? 0 : 1;
        p.push_back(enc_t2_start());
        p.push_back(enc_repeat_hdr(NTOK - 1, 0));
        p.push_back(enc_repeat_strides(VS, 1));            // B (V word of key j) stride VS, A (P word) stride 1
        p.push_back(enc_t2_mac(PW + 100 * Q, VST + w));
        p.push_back(enc_t2_scale_clip(PVR + word));
      }
    });
  }
}
// Check helper: the 200 P words (scores or attention weights) read back chunk by chunk through TMP and compared per
// head; the duplicated quad-1 lanes are counted separately. Check mode only.
static void check_pw(const std::string &pn, const char *what, const std::string &tv) {
  for (int ch = 0; ch < 23; ++ch) {
    run_static(key("pw_read", {ch}), [&](Prog &p) {
      p.push_back(enc_setp());
      p.push_back(enc_t2_export(TMP, PW + 9 * ch));
      for (int b = 0; b < 8; ++b) p.push_back(enc_stg(TMP + b, b));
    });
    L_unload();
  }
  const std::string w = what;
  sync([=](const uint8_t *rx) {
    const int8_t *ref = tensor("tv." + pn + tv).i8() + (size_t)g_check_crop * H * NTOK * NTOK;
    int bad = 0, dup_bad = 0;
    for (int ch = 0; ch < 23; ++ch)
      for (int pt = 0; pt < NTOK; ++pt)
        for (int pe = 0; pe < 36; ++pe) {
          const int wi = 9 * ch + pe / 4, l = pe % 4;
          if (wi >= 200) continue;
          const int Q = wi / 100, j = wi % 100, h = head_of(Q, l);
          const int8_t got = (int8_t)rx[ch * FB + pbyte(pt, pe)];
          const int8_t want = ref[((size_t)h * NTOK + g_top[pt]) * NTOK + g_top[j]];
          if (got != want) ++(Q == 1 && (l & 2) ? dup_bad : bad);
        }
    g_bad_total += bad + dup_bad;
    std::printf("  %-18s %6d / %6d mismatches (duplicated quad lanes: %d / %d)\n", w.c_str(), bad, H * NTOK * NTOK,
                dup_bad, 2 * NTOK * NTOK);
  });
}
// The qkv layer and the attention block of one pass; leaves the P.V results exported in T1 (2 slots, apply order).
static int g_pass_no = 0;
static void hl_qkv_attention(const PassC &c) {
  const std::string pn = c.pn;
  const bool chk = g_check_crop >= 0;
  const uint32_t sp = g_spill[g_pass_no++ & 1];            // this pass's spill area (alternating)
  qkv_layer_park_k(c, sp);
  if (chk) {
    check_slots("q", QKV, 3, pn + "q", D, qkv_slot_perm(0));
    check_slots("k", QKV + 24, 3, pn + "k", D, qkv_slot_perm(1));
    check_slots("v", QKV + 48, 2, pn + "v", D, qkv_slot_perm(2));
  }
  if constexpr (!kOverlap) {                                 // ablation FVIT_NO_OVERLAP: park K and V after the layer
    Stage st("kv_park");
    for (int f = 0; f < 3; ++f) { stg_k(f); L_spill(sp + f * FB); }
    for (int g = 0; g < 3; ++g) { stg_v(g); L_spill(sp + (3 + g) * FB); }
  }
  scores(sp);
  if (chk) check_pw(pn, "scores, 6 heads", "scores");
  relu(c);
  if (chk) check_pw(pn, "attn, 6 heads", "attn");
  pv(sp);
  { Stage st("apply");
  run_static("apply_hl", [&](Prog &p) { p.push_back(enc_setp()); emit_export(p, PVR, NVW, T1); });
  }
}

// ───────────────────────────────────────────────────────────── ablation s1 / s1sel: v2's attention, K / V via the host
// (FVIT_KV_HOST.) K and V are read back with UNLOAD.DRAM at the end of a list; the host builds each head's key /
// value tile frames, LOAD.DRAMs them and starts the next list (n_passes + 1 lists an output). Per head: copy q,
// stream the keys (scores), ReLU and repack the probabilities (packp), stream the values (P.V).
[[maybe_unused]] static LaneType make_attn_type(const char *name, int n_in, int n_groups, int a_base, int outc) {
  const int p0 = n_in / std::gcd(WPF, n_in), g0 = WPF * p0 / n_in;
  LaneType t{name, n_in, p0 * ((n_groups + g0 - 1) / g0), 0, 0, false, a_base, outc, n_groups, {}};
  for (auto &row : t.ids) for (int &x : row) x = -1;
  t.gpc = WPF * t.period / n_in;
  t.nb = (t.period % 3 == 0) ? 3 : 2;
  if (t.period > 32) throw std::runtime_error("period too long");
  return t;
}
static LaneType g_lqk, g_lpv;
static int g_fqk = 0, g_fpv = 0;
static void kvh_prepare() {
  g_lqk = make_attn_type("qk", HD, NTOK / 4, AQ, OUT);       // scores for keys 4g..4g+3 -> OUT + g
  g_lpv = make_attn_type("pv", NTOK, 3, AP, RESC);           // one head's 12 outputs -> RESC + 0..2
  g_fqk = (g_lqk.n_groups * HD + WPF - 1) / WPF;
  g_fpv = (3 * NTOK + WPF - 1) / WPF;
}
static uint32_t kv_frame(int h, int i) { return g_kvh + (uint32_t)(h * (g_fqk + g_fpv) + i) * TB; }
static uint32_t kv_bytes() { return round32((uint32_t)(H * (g_fqk + g_fpv)) * TB); }
// One head's K and V tile frames (v2 head_frames), written where the per-pass LOAD.DRAM takes them from.
static void head_frames(const int8_t *K, const int8_t *V, int h, uint8_t *img /* (fqk + fpv) * TB */) {
  for (int f = 0; f < g_fqk; ++f)
    build_frame(img + f * TB, (long)WPF * f, (long)g_lqk.n_groups * HD, HD, [&](int g, int d) {
      const int c = HD * h + d;
      return pack4(K[(4 * g) * D + c], K[(4 * g + 1) * D + c], K[(4 * g + 2) * D + c], K[(4 * g + 3) * D + c]);
    });
  for (int f = 0; f < g_fpv; ++f)
    build_frame(img + (g_fqk + f) * TB, (long)WPF * f, 3L * NTOK, NTOK, [&](int g, int j) {
      const int c = HD * h + 4 * g;
      return pack4(V[j * D + c], V[j * D + c + 1], V[j * D + c + 2], V[j * D + c + 3]);
    });
}
static void stream_head(const LaneType &t, int h, int i0, int n_frames) {
  for (int f = 0; f < n_frames; ++f) { L_fetch_tile(kv_frame(h, i0 + f), g_kvh_end, g_kvh); run_body(t, f, true); }
  run_body(t, n_frames % t.period, false);
}
static double g_host_kv_ms = 0;                              // host time spent on the K / V round trips
static long g_host_kv_n = 0;
static void kvh_attention(const PassC &c) {
  const std::string pn = c.pn;
  const bool chk = g_check_crop >= 0;
  { Stage st("qkv_post");
  run_static(key("qkv_post", {c.e_qkv, c.e_q, c.e_k, c.e_v}), [&](Prog &p) {
    emit_export(p, OUT, 54, QKV);
    emit_add_requant(p, {{QKV, c.e_qkv}}, c.e_q, QKV, 2);
    emit_add_requant(p, {{QKV + 16, c.e_qkv}}, c.e_k, QKV + 16, 2);
    emit_add_requant(p, {{QKV + 32, c.e_qkv}}, c.e_v, QKV + 32, 2);
    p.push_back(enc_mov(T1, QKV, 16));
  });
  pack72();                                                  // q, lane-replicated, at ACT + c
  }
  check_slots("q", QKV, 2, pn + "q", D);
  // K and V to the host and back as tile frames (the list ends here)
  { Stage st("kv_readback");
  read_slots(QKV + 16, 2);
  read_slots(QKV + 32, 2);
  sync([=](const uint8_t *rx) {
    const auto t0 = std::chrono::steady_clock::now();
    static std::vector<int8_t> kv(NTOK * 72), K(NTOK * D), V(NTOK * D);
    unpack_slots(rx, 2, kv.data()); std::memcpy(K.data(), kv.data(), K.size());
    unpack_slots(rx + 2 * FB, 2, kv.data()); std::memcpy(V.data(), kv.data(), V.size());
    uint8_t *tx = iob::tx_buffer() + TX_KV;
    for (int h = 0; h < H; ++h) head_frames(K.data(), V.data(), h, tx + (size_t)h * (g_fqk + g_fpv) * TB);
    iob::store_load(g_kvh, TX_KV, kv_bytes());
    iob::store_wait();
    g_host_kv_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g_host_kv_n;
    if (g_check_crop >= 0) { check("k", K.data(), pn + "k", NTOK, D, D); check("v", V.data(), pn + "v", NTOK, D, D); }
  });
  }
  const int nps = (NTOK + 35) / 36;
  for (int h = 0; h <= H; ++h) {
    Stage st("attention");
    run_static(key("head", {h}), [&](Prog &p) {
      p.push_back(enc_setp());
      if (h < H) for (int d = 0; d < HD; ++d) p.push_back(enc_mov(AQ + d, ACT + HD * h + d, 1));
      if (h > 0) for (int j = 0; j < 3; ++j) p.push_back(enc_mov(PVO + 3 * (h - 1) + j, RESC + j, 1));
    });
    if (h == H) break;
    { Stage s2("attn.scores"); stream_head(g_lqk, h, 0, g_fqk); }
    { Stage s2("attn.relu_pack");
    run_static(key("scores_post", {c.p_sh, NTOK}), [&](Prog &p) {
      emit_export(p, OUT, NTOK / 4, P1);
      emit_relu_requant(p, P1, c.p_sh, P1, nps);
    });
    run_static(key("packp", {NTOK}), [](Prog &p) { emit_pack(p, P1, NTOK, AP); });
    }
    if (chk) {
      read_slots(P1, nps);
      sync([=](const uint8_t *rx) {
        std::vector<int8_t> pr(NTOK * 36 * nps);
        unpack_slots(rx, nps, pr.data());
        const int8_t *ref = tensor("tv." + pn + "attn").i8() + ((size_t)g_check_crop * H + h) * NTOK * NTOK;
        int bad = 0;
        for (int t = 0; t < NTOK; ++t) for (int j = 0; j < NTOK; ++j) bad += pr[t * 36 * nps + j] != ref[t * NTOK + j];
        g_bad_total += bad;
        std::printf("  attn, head %d       %6d / %6d mismatches\n", h, bad, NTOK * NTOK);
      });
    }
    { Stage s2("attn.pv"); stream_head(g_lpv, h, g_fqk, g_fpv); }
  }
  { Stage st("apply");
  run_static("apply_post", [&](Prog &p) { emit_export(p, PVO, 18, T1); });
  }
}
static void kvh_qkv_attention(const PassC &c) {
  { Stage st("qkv"); dense(*c.qkv); }
  kvh_attention(c);
}

// ───────────────────────────────────────────────────────────── the attention in use
static void prepare_attention() { if constexpr (kKvHost) kvh_prepare(); }
static void qkv_attention(const PassC &c) { if constexpr (kKvHost) kvh_qkv_attention(c); else hl_qkv_attention(c); }
static std::vector<int> qkv_rows() { if constexpr (kKvHost) return {}; else return hl_qkv_rows(); }
static std::vector<int> apply_perm() {
  if constexpr (kKvHost) { std::vector<int> v(D); std::iota(v.begin(), v.end(), 0); return v; }
  else return hl_apply_perm();
}

// ───────────────────────────────────────────────────────────── host tokeniser (reference.py `pictures`, v2)
// Token t's picture: the crop's box (y0, x0, s) resampled to 6 x 6 per colour (box mean, rounded half away from
// zero, for s > 6; nearest sample otherwise), minus 128. tokenise() also scatters the pictures into the three mosaic
// frames (colour c, token t's patch), the per-output input of the array.
static uint8_t g_mosaic[3][FB];
static void pictures(const uint8_t *img, int8_t *pic /* [NTOK][108] */) {
  const int32_t *boxes = tensor("boxes").i32();
  for (int t = 0; t < NTOK; ++t) {
    const int y0 = boxes[3 * t], x0 = boxes[3 * t + 1], s = boxes[3 * t + 2];
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < 6; ++r)
        for (int q = 0; q < 6; ++q) {
          int v;
          if (s > 6) {
            const int f = s / 6;
            int sum = 0;
            for (int i = 0; i < f; ++i)
              for (int j = 0; j < f; ++j) sum += (int)img[((y0 + r * f + i) * IMG + (x0 + q * f + j)) * 3 + c] - 128;
            const int num = sum + f * f / 2, den = f * f;
            v = num >= 0 ? num / den : -((-num + den - 1) / den);
          } else {
            const int ry = y0 + (r * s) / 6, rx = x0 + (q * s) / 6;
            v = (int)img[(ry * IMG + rx) * 3 + c] - 128;
          }
          pic[t * NPIC + c * 36 + r * 6 + q] = (int8_t)v;
        }
  }
}
static void tokenise(const uint8_t *img, int8_t *pic) {
  pictures(img, pic);
  for (int c = 0; c < 3; ++c) {
    std::memset(g_mosaic[c], 0, FB);
    for (int t = 0; t < NTOK; ++t)
      for (int pe = 0; pe < 36; ++pe) g_mosaic[c][byte_of(t, pe)] = (uint8_t)pic[t * NPIC + c * 36 + pe];
  }
}

// ───────────────────────────────────────────────────────────── untimed set-up
static void setup_model() {
  if (!has("patch_of_token") || scalar("n_tokens") != NTOK) throw std::runtime_error("this program runs tinySTT v4 layout A (100 tokens)");
  IMG = tensor("tv.input_u8").dims[1];
  std::vector<bool> seen(NTOK, false);
  for (int t = 0; t < NTOK; ++t) {
    g_pot[t] = tensor("patch_of_token").i32()[t];
    if (g_pot[t] < 0 || g_pot[t] >= NTOK || seen[g_pot[t]]) throw std::runtime_error("patch_of_token is not a permutation");
    seen[g_pot[t]] = true; g_top[g_pot[t]] = t;
  }
}
// Builds the resident image (every tile frame and constant) and the store layout; nothing runs on the array yet.
static void prepare(int n_passes) {
  g_e_stream = scalar("e.stream"); g_e_embed_out = scalar("e.embed_out"); g_e_extra = scalar("e.extra");
  {                                                          // resident constants: EXTRA (2 frames) and C64
    std::vector<uint8_t> img(FB);
    const int8_t *extra = tensor("extra").i8();
    for (int s = 0; s < 2; ++s) {
      std::fill(img.begin(), img.end(), 0);
      for (int t = 0; t < NTOK; ++t) for (int pe = 0; pe < 36; ++pe) img[byte_of(t, pe)] = (uint8_t)extra[t * D + 36 * s + pe];
      g_extra_addr[s] = res_add(img.data(), FB);
    }
    uint64_t pat[5] = {pack4(64, 64, 64, 64), 0, 0, 0, 0};   // C64, then the duplication masks
    if constexpr (kDupMove) for (int k = 0; k < 4; ++k) pat[1 + k] = dup_mask(k);
    const std::vector<uint8_t> u = uniform_frame(pat, 5);
    g_c64_addr = res_add(u.data(), TB);
  }
  g_embed = &dense_layer("embed", "embed", D, NPIC, L128);
  g_latent = &dense_layer("latent", "latent", LAT, D, L72);
  prepare_attention();
  if (n_passes < 1 || n_passes > scalar("n_passes")) throw std::runtime_error("the archive has " + std::to_string(scalar("n_passes")) + " passes");
  const std::vector<int> rows = qkv_rows(), ap = apply_perm();
  const int qkv_out = rows.empty() ? 3 * D : (int)rows.size();
  for (int i = 0; i < n_passes; ++i) {
    PassC c;
    c.pn = "pass" + std::to_string(i + 1) + ".";
    const std::string &pn = c.pn;
    const std::string wn = scalar(pn + "block") ? "B." : "A.";
    c.norm1 = make_scale(pn + "norm1"); c.norm2 = make_scale(pn + "norm2");
    c.e_qkv = scalar(pn + "e_qkv"); c.e_q = scalar(pn + "e_q"); c.e_k = scalar(pn + "e_k"); c.e_v = scalar(pn + "e_v");
    c.p_sh = scalar(pn + "e_p") - scalar(pn + "e_s") + 6;
    c.e_ao = scalar(pn + "e_attn_out"); c.h_sh = scalar(pn + "e_hid") - scalar(pn + "e_ff1");
    c.e_mo = scalar(pn + "e_mlp_out");
    c.qkv = &dense_layer(wn + "qkv", wn + "qkv", qkv_out, D, L72, rows);
    c.proj = &dense_layer(wn + "proj", wn + "proj", D, D, L72, {}, ap);
    c.ff1 = &dense_layer(wn + "ff1", wn + "ff1", HID, D, L72);
    c.ff2 = &dense_layer(wn + "ff2", wn + "ff2", D, HID, L144);
    g_pass.push_back(std::move(c));
  }
  g_latent_key = "latent_p" + std::to_string(n_passes);
  g_mos = round32((uint32_t)g_resident.size());
  g_mos_end = g_mos + round32(3 * FB);
  g_kvh = g_mos_end;
  g_kvh_end = kKvHost ? g_kvh + kv_bytes() : g_kvh;
  g_spill[0] = g_kvh_end;
  g_spill[1] = g_spill[0] + 6 * FB;
  g_list_run = round32(g_spill[1] + 6 * FB);
  g_list_base = g_list_next = g_list_run + (64u << 10);      // immediate-mode lists below, recorded lists above
  if (g_list_base >= STORE_BYTES) throw std::runtime_error("store too small");
}
static void upload_resident() {
  const uint32_t n = (uint32_t)g_resident.size(), chunk = std::min(64u << 10, iob::tx_bytes());
  for (uint32_t a = 0; a < n; a += chunk) {
    const uint32_t m = std::min(chunk, n - a);
    std::memcpy(iob::tx_buffer() + TX_RES, g_resident.data() + a, m);
    iob::store_load(a, TX_RES, round32(m));
    iob::store_wait();
  }
}
// Persistent planes loaded once: EXTRA (2 slots), C64 and the duplication masks.
static void setup_constants() {
  Stage st("setup");
  for (int s = 0; s < 2; ++s) { L_fetch_frame(g_extra_addr[s]); ldg8(EXTRA + 8 * s); }
  L_fetch_tile(g_c64_addr);
  run_static("c64_ldg", [](Prog &p) {
    p.push_back(enc_setp());
    p.push_back(enc_ldg_tile(C64, 0, 0));
    if constexpr (kDupMove) p.push_back(fv_ldg_tile_run(MASKS, 1, 0, 4));
  });
  sync(nullptr);
}

// ───────────────────────────────────────────────────────────── the encoder (one output's command list)
// Called twice: in check mode (g_check_crop >= 0) every check_slots ends a list and compares a stage; in record mode
// the same kernels make the production list(s) of run_output. The latent read-back ends the last list.
static int8_t g_latent_out[NTOK * LAT];
static void encode() {
  const int e_stream = g_e_stream;
  { Stage st("embed");
  if constexpr (kEmbedPipe) {
    // Each mosaic slot is packed as soon as it is loaded (the next frame arrives meanwhile), and only the 108 picture
    // channels: inputs 108..127 of the embedding have zero weights, so whatever ACT + 108.. holds adds nothing.
    for (int c = 0; c < 3; ++c) L_fetch_frame(g_mos + c * FB, g_mos + (c + 1) * FB, g_mos);
    for (int c = 0; c < 3; ++c) {
      ldg8(HIDB + 8 * c);
      run_static(key("pack_mos", {c}), [c](Prog &p) { emit_pack(p, HIDB + 8 * c, 36, ACT + 36 * c); });
    }
  } else {                                                   // ablation FVIT_NO_EMBED_PIPE
    for (int c = 0; c < 3; ++c) { L_fetch_frame(g_mos + c * FB, g_mos + (c + 1) * FB, g_mos); ldg8(HIDB + 8 * c); }
    pack144();                                               // words 108..143 carry no weight
  }
  dense(*g_embed);
  run_static("embed_post", [&](Prog &p) {                    // x0 = requant(embed + extra); X = x0
    emit_export(p, OUT, 18, T1);
    emit_add_requant(p, {{T1, g_e_embed_out}, {EXTRA, g_e_extra}}, e_stream, X0, 2);
    p.push_back(enc_mov(X, X0, 16));
  });
  }
  check_slots("x0", X0, 2, "x0", D);
  const int n_passes = (int)g_pass.size();
  for (int i = 0; i < n_passes; ++i) {
    const PassC &c = g_pass[i];
    const std::string &pn = c.pn;
    if (g_check_crop >= 0) { sync(nullptr); std::printf(" pass %d\n", i + 1); }
    if (i > 0) { Stage st("inject"); run_static("inject", [&](Prog &p) { emit_add_requant(p, {{X, e_stream}, {X0, e_stream}}, e_stream, X, 2); }); }
    check_slots("stream_in", X, 2, pn + "stream_in", D);
    { Stage st("norm1");                                     // T1 = norm1(X), packed into ACT
    load_scale(c.norm1);
    run_static(key("norm", {c.norm1.shift}), [&](Prog &p) { emit_scale(p, X, c.norm1.shift, T1, 2); });
    pack72();
    }
    check_slots("norm1", T1, 2, pn + "norm1", D);
    qkv_attention(c);                                        // T1 = the six heads' P.V results
    { Stage st("apply"); pack72(); }
    check_slots("apply", T1, 2, pn + "apply", D, apply_perm());
    { Stage st("proj");                                      // X = requant(X + proj(T1))
    dense(*c.proj);
    run_static(key("residual", {c.e_ao}), [&](Prog &p) {
      emit_export(p, OUT, 18, T1);
      emit_add_requant(p, {{X, e_stream}, {T1, c.e_ao}}, e_stream, X, 2);
    });
    }
    check_slots("attn_out", T1, 2, pn + "attn_out", D);
    check_slots("stream_mid", X, 2, pn + "stream_mid", D);
    { Stage st("norm2");
    load_scale(c.norm2);
    run_static(key("norm", {c.norm2.shift}), [&](Prog &p) { emit_scale(p, X, c.norm2.shift, T1, 2); });
    pack72();
    }
    check_slots("norm2", T1, 2, pn + "norm2", D);
    { Stage st("ff1");                                       // HIDB = relu_requant(ff1(T1)), packed into ACT
    dense(*c.ff1);
    run_static(key("ff1_post", {c.h_sh}), [&](Prog &p) { emit_export(p, OUT, 36, HIDB); emit_relu_requant(p, HIDB, c.h_sh, HIDB, 4); });
    pack144();
    }
    check_slots("hidden", HIDB, 4, pn + "hidden", HID);
    { Stage st("ff2");                                       // X = requant(X + ff2(HIDB))
    dense(*c.ff2);
    run_static(key("residual", {c.e_mo}), [&](Prog &p) {
      emit_export(p, OUT, 18, T1);
      emit_add_requant(p, {{X, e_stream}, {T1, c.e_mo}}, e_stream, X, 2);
    });
    }
    check_slots("mlp_out", T1, 2, pn + "mlp_out", D);
    check_slots("stream_out", X, 2, pn + "stream_out", D);
  }
  { Stage st("latent");                                      // latent(X): 16 channels, one slot, to the host
  run_static("x_to_t1", [](Prog &p) { p.push_back(enc_setp()); p.push_back(enc_mov(T1, X, 16)); });
  pack72();
  dense(*g_latent);
  run_static("latent_post", [&](Prog &p) { emit_export(p, OUT, 4, T1); });
  read_slots(T1, 1);
  const bool chk = g_check_crop >= 0;
  sync([chk](const uint8_t *rx) {
    std::vector<int8_t> lat(NTOK * 36);
    unpack_slots(rx, 1, lat.data());
    for (int t = 0; t < NTOK; ++t) std::memcpy(&g_latent_out[t * LAT], &lat[t * 36], LAT);
    if (chk) check("latent", g_latent_out, g_latent_key, NTOK, LAT, LAT);
  });
  }
}

// ───────────────────────────────────────────────────────────── one output (the timed unit)
// g_mosaic -> TX buffer -> LOAD.DRAM into the store (the list's first FETCH.CHIPs wait on its watermarks), the
// recorded list(s), then the host step of each sync point (the latent unpacked into g_latent_out).
static void load_mosaic() {
  std::memcpy(iob::tx_buffer() + TX_MOS, g_mosaic, 3 * FB);
  iob::store_load(g_mos, TX_MOS, round32(3 * FB));
}
static void run_output() {
  load_mosaic();
  for (size_t i = 0; i < g_segs.size(); ++i) {
    run_list(g_segs[i].list_addr, g_segs[i].rx_bytes);
    if (i == 0) iob::store_wait();                         // the mosaic is in (the first list fetched it)
    if (g_segs[i].post) g_segs[i].post(iob::rx_buffer());
  }
}

// ───────────────────────────────────────────────────────────── main
static void open_device() {
  if (driver_init() != 0) throw std::runtime_error("driver_init failed");
  if (!iob::available()) throw std::runtime_error("image has no io-boost subsystem");
  const uint32_t build = iob::io_read(iob::BUILD), feat = iob::io_read(iob::FEATURES);
  if (!iob::build_is_iob60(build) || iob::build_pe_side(build) != (uint32_t)W)
    throw std::runtime_error("not a 60 x 60 iob60 / cereals-v1 image");
  if (!kKvHost && !(feat & iob::kFeatSpill)) throw std::runtime_error("image has no SPILL.CHIP (FEATURES[0])");
  if (BANDS > 8 && !(feat & iob::kFeatTileBand4)) throw std::runtime_error("image has no 10-band LDG.TILE (FEATURES[2])");
  if (kPackSel && !(feat & iob::kFeatImportSel)) throw std::runtime_error("image has no IMPORT.REPL.SEL (FEATURES[3])");
  if (iob::tx_bytes() < (128u << 10) || iob::rx_bytes() < 23 * FB)
    throw std::runtime_error("load the module with tx_bytes >= 131072 and rx_bytes >= 82944 (the checks read up to "
                             "23 frames in one list)");
  q_enable(true);
  iob::enable_store_mode(true);
  iob::io_write(iob::REMOVED_OP, 0);
}
// Check 1: crop 0 run stage by stage in immediate mode (every check_slots ends a list), against the test vectors.
static void check_crop0_stages(const Tensor &inp, std::vector<int8_t> &pic) {
  g_check_crop = 0;
  std::printf("crop 0, stage by stage:\n");
  tokenise(inp.u8(), pic.data());
  check("pictures", pic.data(), "pictures", NTOK, NPIC, NPIC);
  {
    const int8_t *ref = tensor("tv.frames_u8").i8();
    int bad = 0;
    for (int c = 0; c < 3; ++c)
      for (int i = 0; i < (int)FB; ++i) bad += (int8_t)g_mosaic[c][i] != ref[c * FB + i];
    g_bad_total += bad;
    std::printf("  %-18s %6d / %6d mismatches\n", "mosaic frames", bad, 3 * (int)FB);
  }
  load_mosaic(); iob::store_wait();
  encode();
  g_check_crop = -1;
}
// Writes OUT_DIR: programs.txt, events.txt, lists.txt, resident.bin.
static void write_trace(const std::string &out_dir) {
  std::ofstream pr(out_dir + "/programs.txt");
  for (int id = 0; id < (int)g_kinfo.size(); ++id) {
    pr << id << ' ' << g_kinfo[id].name;
    char buf[16];
    for (uint32_t w : g_kinfo[id].words) { std::snprintf(buf, sizeof buf, " %08x", w); pr << buf; }
    pr << '\n';
  }
  std::ofstream ld(out_dir + "/lists.txt");
  for (const ListDump &d : g_list_dump) {
    ld << "list " << d.at << " rx " << d.rx << " bytes " << d.bytes.size() << "\n";
    char hb[3];
    for (size_t i = 0; i < d.bytes.size(); ++i) { std::snprintf(hb, sizeof hb, "%02x", d.bytes[i]); ld << hb; if (i % 32 == 31) ld << "\n"; }
    ld << "\n";
  }
  std::ofstream rb(out_dir + "/resident.bin", std::ios::binary);
  rb.write(reinterpret_cast<const char *>(g_resident.data()), (std::streamsize)g_resident.size());
  std::ofstream ev(out_dir + "/events.txt");
  for (const std::string &e : g_ev) ev << e << '\n';
  std::printf("wrote %s/programs.txt and %s/events.txt (%zu events)\n", out_dir.c_str(), out_dir.c_str(), g_ev.size());
}

int main(int argc, char **argv) {
  try {
    if (argc < 3) throw std::runtime_error("usage: fvit_iob ARCHIVE PASSES [OUT_DIR]");
    const char *archive = argv[1];
    const int n_passes = std::atoi(argv[2]);
    const std::string out_dir = argc > 3 ? argv[3] : "";
    // ════════ UNTIMED: set-up. Archive, device, resident image (every weight frame) written once, constants loaded.
    load_archive(archive);
    setup_model();
    std::printf("fViT tinySTT v4 layout A, %d of %d passes, %d x %d array, %d LDG.TILE bands (%d words a tile frame), "
                "packer %s; %s\n", n_passes, scalar("n_passes"), W, W, BANDS, WPF,
                kPackSel ? "IMPORT.REPL.SEL (17 cycles a word)" : "BCAST.SELECT + BCAST.LOCAL + IMPORT.REPL (26)",
                kKvHost ? "stage 1: v2 attention, K / V through the host"
                        : "stage 2: heads in lanes, K / V on chip (SPILL.CHIP)");
    open_device();
    prepare(n_passes);
    upload_resident();
    setup_constants();
    std::printf("store: resident %u B (tile frames and constants), mosaic at %u, spill areas at %u / %u, lists from %u\n",
                (unsigned)g_resident.size(), g_mos, g_spill[0], g_spill[1], g_list_base);

    // ════════ UNTIMED: checks against the archive's test vectors (README.md "Correctness").
    const Tensor &inp = tensor("tv.input_u8");
    const int n_crops = inp.dims[0];
    const size_t crop_bytes = (size_t)IMG * IMG * 3;
    std::vector<int8_t> pic(NTOK * NPIC);
    check_crop0_stages(inp, pic);                            // 1. crop 0, every stage
    const long stage_bad = g_bad_total;
    g_record = true; g_trace = true;                         // 2. record the production list(s) once
    g_n_launch = g_n_fetch = g_n_unload = g_n_spill = 0;
    encode();
    g_record = false; g_trace = false;
    const long n_launch = g_n_launch, n_fetch = g_n_fetch, n_unload = g_n_unload, n_spill = g_n_spill;
    long lat_bad = 0;                                        // 3. every crop's latent from the recorded lists
    const int8_t *lref = tensor("tv." + g_latent_key).i8();
#ifdef CEREALS_HOST_SIM
    unsigned long long cyc = 0;
#endif
    for (int c = 0; c < n_crops; ++c) {
      tokenise(inp.u8() + (size_t)c * crop_bytes, pic.data());
#ifdef CEREALS_HOST_SIM
      const unsigned long long c0 = sim_cycles();
#endif
      run_output();
#ifdef CEREALS_HOST_SIM
      if (c == 1) cyc = sim_cycles() - c0;
#endif
      for (int i = 0; i < NTOK * LAT; ++i) lat_bad += g_latent_out[i] != lref[(size_t)c * NTOK * LAT + i];
    }
    std::printf("latents of %d crops (tv.%s), from the recorded lists: %ld / %d mismatches\n", n_crops,
                g_latent_key.c_str(), lat_bad, n_crops * NTOK * LAT);
    std::printf("per output: %zu list(s), %ld launches, %ld FETCH.CHIP, %ld UNLOAD.DRAM, %ld SPILL.CHIP; "
                "kernel cache %d kernels, %d of %d instruction words\n", g_segs.size(), n_launch, n_fetch, n_unload,
                n_spill, g_kc_n, g_kc_next - KC_BASE, KC_TOP - KC_BASE);
#ifdef CEREALS_HOST_SIM
    std::printf("host-simulator array cycles per output: %llu (its cost table; list_model.py times the kernels with "
                "cereals.timing and the I/O)\n", cyc);
#endif
    if constexpr (kKvHost)
      std::printf("host K / V round trip (unpack, %d tile frames, LOAD.DRAM set-up): %.1f us each on this host (not the "
                  "A53), %d per output\n", H * (g_fqk + g_fpv), 1e3 * g_host_kv_ms / std::max(1L, g_host_kv_n), n_passes);

    // ════════ TIMED (board): FVIT_REPEAT_SECONDS=s runs outputs back to back, cycling through the 16 crops. The
    // crops are tokenised into mosaics beforehand (untimed, as v2's bench mode); each timed interval is run_output()
    // alone: mosaic copy + LOAD.DRAM, the list, latent read-back and unpack. The latent check and the mosaic copy
    // into g_mosaic sit outside the interval but inside the energy windows of the board harness.
    if (const char *rep = std::getenv("FVIT_REPEAT_SECONDS"); rep && std::atof(rep) > 0) {
      std::vector<std::vector<uint8_t>> mos(n_crops, std::vector<uint8_t>(3 * FB));
      for (int c = 0; c < n_crops; ++c) {
        tokenise(inp.u8() + (size_t)c * crop_bytes, pic.data());
        std::memcpy(mos[c].data(), g_mosaic, 3 * FB);
      }
      std::vector<double> t;
      long rbad = 0;
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < std::atof(rep); ++i) {
        const int c = i % n_crops;
        std::memcpy(g_mosaic, mos[c].data(), 3 * FB);
        const auto a = std::chrono::steady_clock::now();
        run_output();                                        // ── timed
        t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        for (int k = 0; k < NTOK * LAT; ++k) rbad += g_latent_out[k] != lref[(size_t)c * NTOK * LAT + k];
      }
      std::sort(t.begin(), t.end());
      std::printf("repeat: %zu outputs, median %.3f ms, p95 %.3f ms per output (mosaic to latent), latent mismatches %ld%s\n",
                  t.size(), t[t.size() / 2], t[t.size() * 95 / 100], rbad,
#ifdef CEREALS_HOST_SIM
                  " (host-simulator wall time, not device time)"
#else
                  ""
#endif
                  );
      lat_bad += rbad;
    }
    // ════════ UNTIMED: trace files, final checks.
    if (!out_dir.empty()) write_trace(out_dir);
    const uint32_t removed = iob::io_read(iob::REMOVED_OP);
    if (removed >> 31) throw std::runtime_error("REMOVED_OP set: a removed instruction ran");
    iob::enable_store_mode(false);
    q_enable(false);
    const bool pass = stage_bad == 0 && lat_bad == 0;
    std::printf(pass ? "FVIT IOB PASS\n" : "FVIT IOB FAIL\n");
    return pass ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 2;
  }
}
