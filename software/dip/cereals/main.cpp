// software/dip/cereals/main.cpp — the measured Cereals host program of Descriptor-In-Pixel point-feature tracking
// (Bose, Chen, Dudek, CVPR 2025), setting S10: it builds the array program (kernels.hpp / kernels_rs63.hpp), streams
// a grayscale clip through it, and checks every frame's feature and descriptor planes against the independent C++
// reference (../reference/reference.hpp), which follows the NumPy specification ../reference/reference.py.
// Read first: ../README.md (task, contract, results), then README.md here (array mapping, command list, timed
// interval), then kernels_rs63.hpp (the measured kernels).  The host runtime it builds against (driver, io-boost
// API, host simulator) stays in hardware/: ../../common/cereals_runtime/README.md.
//
// Geometry: an n x n clip, n = R x the array side PE_N (48 on the deployed image, 60 on the iob60 / cereals-v1 image).
// R = 1 native, R = 3 (144 / 180) or R = 4 (192 / 240).  R = 1 and R = 3 run the 110-plane program of kernels.hpp
// (every setting); R = 4 runs S10's 63-plane program of kernels_rs63.hpp.  The reported cereals-v1 result is
// S10 at n = 240 (R = 4) on the 60 x 60 array, io-boost path.
//
// Modes:
//   descriptor_in_pixel <frames.u8> <n> <frames> <out_stem> [thr_init thr_track thr_iso hyst sseq start kthr]
//       One pass over the clip.  Writes <out_stem>.u8 (the output: the feature plane per frame, n*n bytes of 0/1)
//       and <out_stem>-descriptors.u8 (the descriptor plane per frame, meaningful where a feature is: tracker state
//       read back only for checking, outside the timed interval), then checks
//       every frame against the C++ reference (REFERENCE PASS / FAIL).  The seven operands default to the
//       setting's row in kernels.hpp; give all of them to override.  On the board it prints TIMED (mean per frame).
//   descriptor_in_pixel --windows <frames.u8> <n> <clip_frames> <seconds> <windows> <out_dir>     (DIP_IOB builds)
//       The board timing and energy windows: each window starts a fresh tracker and processes the clip cyclically
//       until `seconds` have passed; writes timing.csv (one row per frame) and hashes.csv (an order-independent
//       hash of each frame's feature plane).  The host simulator runs one pass of the clip per window.
//   descriptor_in_pixel --ref-hashes <frames.u8> <n> <clip_frames> <frames_out> <hashes.csv>
//       The same hashes from the C++ reference for `frames_out` frames of the cyclic clip (any host, no array);
//       check_windows.py compares the two files (the board sessions used the same check, harness/check_dipw.py).
//
// Two I/O paths, chosen at build time (README.md, "I/O paths"):
//   default   the legacy path: per frame V tiled DMA frames + LDG kernels, the kernels one by one, 2 STG + DMA frames;
//   DIP_IOB   the io-boost path (iob60 image, io_boost.hpp): the raw frame is DMA'd into the URAM store (double
//             buffered: frame t + 1 loads while frame t runs) and each frame is ONE command list: V polyphase
//             FETCH.CHIP + LDG kernels interleaved with the layout stage, the compute launches, and the feature
//             plane as sparse UNLOAD.DRAM records (one 32-bit record {flags << 16 | PE} per PE with a feature).
//
// What is timed (board builds): from the start of frame t's work to the feature plane decoded in host memory:
//   io-boost  rx_arm, the store DMA of frame t + 1 (overlapping the list), the search-code upload, frame t's command
//             list, the output receive, the wait for frame t + 1's store DMA, and the sparse decode into the n x n
//             plane.  Outside: placing frame t + 1 in the DMA buffer (the "sensor"), the descriptor readback (checking
//             only), the reference check.  Because frame t + 1's input DMA is inside frame t's interval, the time
//             per frame is the steady-state period of a continuous stream, not a single-frame latency.
//   legacy    the V tiled input DMAs + LDG kernels, the compute kernels and the feature readback; the descriptor
//             readback is timed separately and not counted.
// Build: see README.md (`make -C software/dip/cereals`: the host simulators and the board binary; `make check`).
#include "driver.h"
#include "../../../hardware/fpga/common/profile.hpp"
#ifdef CEREALS_HOST_SIM
#include "../../../hardware/fpga/hostsim/utilization.h"
#define CONTROL_STAGE(id) sim_profile_stage(id)
#elif defined(CEREALS_LINUX)
#define CONTROL_STAGE(id) (cereals_profile::context.stage = (id))
#else
#define CONTROL_STAGE(id) ((void)0)
#endif
#include "encoding.h"
#include "kernels.hpp"
#include "kernels_rs63.hpp"
#include "../reference/reference.hpp"
#ifdef DIP_IOB
#include "../../../hardware/fpga/linux/io_boost.hpp"
#endif

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace cereals;
using namespace descriptor_in_pixel;

// Wall clock of the board builds; the host simulator has none (0), its cost model counts cycles instead.
static inline uint64_t now_ns() {
#ifdef CEREALS_HOST_SIM
  return 0;
#else
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// Run-time operands: the setting's defaults (kernels.hpp), overridden by the seven optional arguments.
static int g_thr_init = SET.thr_init, g_thr_track = SET.thr_track, g_thr_iso = SET.thr_iso, g_hyst = SET.hyst;
static int g_s_seq = SET.sseq, g_s_ctr_start = SET.start, g_surv_iso_thr = SET.kthr;

// Build switch (a check, no reported result depends on it): -DDIP_RS63_AT_R3=1 runs S10's 63-plane layout at R = 3
// too, on the legacy path only (main() refuses it on the io-boost path, see there).  R = 3 normally keeps the
// 110-plane program.
#ifndef DIP_RS63_AT_R3
#define DIP_RS63_AT_R3 0
#endif
constexpr int MAX_V = 16;

// ══ the program: one geometry's cached kernels ═══════════════════════════════════════════════════════════════════
// Kernel ids (indices into the driver's kernel cache, g_kc); -1 = not used by this setting / layout.
struct Kernels {
  int R, V, N, n_stg_f;                                // n_stg_f: feature-readback frames, 8 regions per frame
  bool l63;                                            // the RS = 63 layout (kernels_rs63.hpp)
  Gen g; rs63::Gen63 g63;
  int init = -1, start = -1, blur = -1, lap = -1, response = -1, isomax = -1, gate = -1, maskmap = -1, max = -1,
      trk = -1, maxt = -1, mxp0 = -1, track = -1, lmtflags = -1, lmt = -1, m2init = -1, detect = -1, mnsave = -1,
      end = -1, lay = -1, mxpd = -1, m2d = -1, sdesc = -1;
  int lay_step[4] = {-1, -1, -1, -1}, m2d_step[4] = {-1, -1, -1, -1};   // io-boost: one dilation step per kernel
  int ldg_i[MAX_V], ldg_bm[MAX_V], stg_f[2], stg_desc[MAX_V];
  Kernels(int r, bool use63) : R(r), V(r * r), N(PE_N * r), n_stg_f((r * r + 7) / 8), l63(use63), g(r), g63(r) {}
  int rs() const { return l63 ? rs63::RS : RS; }
  int sdesc_words(uint32_t *o, int s) const { return l63 ? g63.k_sdesc(o, s) : g.k_sdesc(o, s); }
};
static uint32_t prog[4096];

// Fill the kernel cache, in a fixed order (the order fixes every kernel's IMEM address).  The operands that are
// immediates (thr_iso, hyst, kthr, thr_track, thr_init) are compiled into the cached kernels.
static bool build(Kernels &K) {
  bool ok = true; int n;
  auto add = [&](int &id) { id = kc_add(prog, n); ok &= id >= 0; };
#ifdef DIP_IOB
  constexpr bool steps = true;                         // the list interleaves dilation steps with the input LDGs
#else
  constexpr bool steps = false;
#endif
  if (K.l63) {
    namespace L = rs63;
    const L::Gen63 &g = K.g63;
    n = g.k_init(prog); add(K.init);
    n = g.k_start(prog); add(K.start);
    n = g.k_blur(prog, BLUR_PASSES); add(K.blur);
    n = g.k_response(prog); add(K.response);
    n = g.k_isomax(prog); add(K.isomax);
    n = g.k_gate(prog, g_thr_iso); add(K.gate);
    n = g.k_trk(prog, g_hyst, g_surv_iso_thr); add(K.trk);
    n = g.k_lmt_flags(prog); add(K.lmtflags);
    n = g.k_lmt(prog, LMT_ITERS); add(K.lmt);
    n = g.k_track(prog); add(K.track);
    n = g.k_mask_map(prog); add(K.maskmap);
    n = g.k_max(prog); add(K.max);
    n = g.k_m2_init(prog); add(K.m2init);
    n = g.k_detect(prog); add(K.detect);
    n = g.k_end(prog); add(K.end);
    if (steps) {
      for (int d = 0; d < 4; ++d) { n = g.k_dilate_step(prog, d, L::L_M, L::DESC, 8); add(K.lay_step[d]); }
      for (int d = 0; d < 4; ++d) { n = g.k_dilate_step(prog, d, L::X1, 0, 0); add(K.m2d_step[d]); }
    } else {
      n = g.k_dilate_all(prog, L::L_M, L::DESC, 8, LAYOUT_R); add(K.lay);
      n = g.k_dilate_all(prog, L::X1, 0, 0, EXCL_R); add(K.m2d);
    }
    for (int r = 0; r < g.V; ++r) {
      n = g.k_ldg(prog, r, L::I, 8); add(K.ldg_i[r]);
      n = g.k_ldg(prog, r, L::BM, 1); add(K.ldg_bm[r]);
      n = g.k_stg_desc(prog, r); add(K.stg_desc[r]);
    }
    for (int i = 0; i < K.n_stg_f; ++i) { n = g.k_stg_f(prog, 8 * i); add(K.stg_f[i]); }
  } else {
    const Gen &g = K.g;
    n = g.k_init(prog); add(K.init);
    n = g.k_start(prog); add(K.start);
    if (BLUR_PASSES) { n = g.k_blur(prog, BLUR_PASSES); add(K.blur); }
    if (RESP_LI) { n = g.k_lap(prog); add(K.lap); }
    n = g.k_response(prog); add(K.response);
    n = g.k_isomax(prog); add(K.isomax);
    n = g.k_gate(prog, g_thr_iso); add(K.gate);
    n = g.k_mask_map(prog); add(K.maskmap);
    n = g.k_max(prog); add(K.max);
    n = g.k_trk(prog, g_hyst, g_surv_iso_thr); add(K.trk);
    if (LMT_ITERS) {
      n = g.k_lmt_flags(prog); add(K.lmtflags);
      n = g.k_lmt(prog, LMT_ITERS, LMT_OFFICIAL); add(K.lmt);
      n = g.k_track_lmt(prog, g_thr_track); add(K.track);
    } else {
      n = g.k_maxt(prog); add(K.maxt);
      n = g.k_mxp0(prog); add(K.mxp0);
      n = g.k_track(prog, g_thr_track); add(K.track);
    }
    n = g.k_m2_init(prog); add(K.m2init);
    n = g.k_detect(prog, g_thr_init); add(K.detect);
    if (!LMT_ITERS) { n = g.k_mn_save(prog); add(K.mnsave); }
    n = g.k_end(prog); add(K.end);
    if (steps) {
      for (int d = 0; d < 4; ++d) { n = g.k_dilate_step(prog, d, F_M, F_DESC, 8); add(K.lay_step[d]); }
      for (int d = 0; d < 4; ++d) { n = g.k_dilate_step(prog, d, F_X1, 0, 0); add(K.m2d_step[d]); }
    } else {
      n = g.k_dilate_all(prog, F_M, F_DESC, 8, LAYOUT_R); add(K.lay);
      n = g.k_dilate_all(prog, F_X1, 0, 0, EXCL_R); add(K.m2d);
    }
    if (!LMT_ITERS) { n = g.k_dilate_all(prog, F_C, F_MXP, TRKW, PATCH_R); add(K.mxpd); }   // the MXP spread
    for (int r = 0; r < g.V; ++r) {
      n = g.k_ldg(prog, r, F_I, 8); add(K.ldg_i[r]);
      n = g.k_ldg(prog, r, F_BM, 1); add(K.ldg_bm[r]);
      n = g.k_stg_desc(prog, r); add(K.stg_desc[r]);
    }
    for (int i = 0; i < K.n_stg_f; ++i) { n = g.k_stg_f(prog, 8 * i); add(K.stg_f[i]); }
  }
#ifdef DIP_IOB
  n = K.sdesc_words(prog, 0); add(K.sdesc);            // a fixed IMEM slot, rewritten with this frame's s
#endif
  return ok;
}

// The kernels after the input load and the layout stage, in order.  RS = 63 tracks before the 5x5 maximum (ISO
// dies there); RS = 110 runs the setting's tracking construction after detection.
static std::vector<int> compute_kernels(const Kernels &K) {
  if (K.l63)
    return {K.blur, K.response, K.isomax, K.gate, K.trk, K.lmtflags, K.lmt, K.track, K.maskmap, K.max, K.detect, K.end};
  std::vector<int> v;
  if (BLUR_PASSES) v.push_back(K.blur);
  if (RESP_LI) v.push_back(K.lap);
  for (int id : {K.response, K.isomax, K.gate, K.maskmap, K.max, K.detect, K.trk}) v.push_back(id);
  if (LMT_ITERS) for (int id : {K.lmtflags, K.lmt, K.track}) v.push_back(id);
  else for (int id : {K.maxt, K.mxp0, K.mxpd, K.mnsave, K.track}) v.push_back(id);
  v.push_back(K.end);
  return v;
}

// ══ host-side helpers (both paths) ═══════════════════════════════════════════════════════════════════════════════
// Region r of the n x n plane is the PE_N x PE_N polyphase sub-image field[(r / R)::R, (r % R)::R].
static void untile(uint8_t *field, const uint8_t *img, int N, int R, int r) {
  const int oy = r / R, ox = r % R;
  for (int py = 0; py < PE_N; ++py) {
    uint8_t *row = field + (py * R + oy) * N + ox;
    for (int px = 0; px < PE_N; ++px) row[px * R] = img[py * PE_N + px];
  }
}
// The frame's search code.  The official search code is a +1 counter c.  Our offset i samples official ray
// RAY_OF_OFF[i]; the official value bit (7 - n) pairs with ray n and means sample > centre, our bit i means
// centre >= sample (its exact complement).
constexpr int RAY_OF_OFF[8] = {6, 2, 0, 4, 7, 5, 1, 3};
constexpr int ctr_code(int c) {
  int s = 0;
  for (int i = 0; i < 8; ++i) s |= (1 - ((c >> (7 - RAY_OF_OFF[i])) & 1)) << i;
  return s;
}
static_assert(ctr_code(1) == 0xEF && ctr_code(2) == 0xFE && ctr_code(3) == 0xEE && ctr_code(4) == 0xDF,
              "the official counter's first codes");
constexpr uint32_t XS_SEED = 0x2545F491u;
static uint32_t g_xs;                                  // xorshift32 state
static int g_s_ctr;                                    // counter state (sseq 1)
static void reset_search_code() { g_xs = XS_SEED; g_s_ctr = g_s_ctr_start; }
// The XorShift byte is drawn in both modes; the counter's first frame uses start + 1.
static int next_s8() {
  uint32_t x = g_xs; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_xs = x;
  if (g_s_seq) { g_s_ctr = (g_s_ctr + 1) & 0xFF; return ctr_code(g_s_ctr); }
  return (int)(x & 0xFF);
}
// The static border mask BM (1 inside the valid area), loaded once per tracker start.
static void border_mask(uint8_t *bm, int N) {
  for (int y = 0; y < N; ++y) for (int x = 0; x < N; ++x)
    bm[y * N + x] = (y >= BORDER && y < N - BORDER && x >= BORDER && x < N - BORDER) ? 1 : 0;
}

#ifndef DIP_IOB
// ══ legacy I/O path (per frame: V tiled DMA frames, the kernels one by one, DMA readback) ═══════════════════════
// host tiling (region r <- frame[(r/R)::R, (r%R)::R]) into the transmit frame buffer
static void tile_into_txbuf(const uint8_t *frame, int N, int R, int r) {
  uint8_t *img = reinterpret_cast<uint8_t *>(tx_buf);
  const int oy = r / R, ox = r % R;
  for (int py = 0; py < PE_N; ++py) {
    const uint8_t *row = frame + (py * R + oy) * N + ox;
    uint8_t *dst = img + py * PE_N;
    for (int px = 0; px < PE_N; ++px) dst[px] = row[px * R];
  }
}
// F readback: frame i carries regions 8i..8i+7 in bits 0..7
static void unpack_f_from_rxbuf(uint8_t *F, int N, int R, int first) {
  const uint8_t *img = reinterpret_cast<const uint8_t *>(rx_buf);
  for (int b = 0; b < 8; ++b) {
    const int r = first + b; if (r >= R * R) break;
    const int oy = r / R, ox = r % R;
    for (int py = 0; py < PE_N; ++py)
      for (int px = 0; px < PE_N; ++px)
        F[(py * R + oy) * N + px * R + ox] = (img[py * PE_N + px] >> b) & 1;
  }
}
// Untimed: k_init (every state plane zeroed), the border mask by LDG of a 1-plane image per region.
static void seq_init(Kernels &K) {
  kc_run(K.init);
  std::vector<uint8_t> bm((size_t)K.N * K.N);
  border_mask(bm.data(), K.N);
  for (int r = 0; r < K.V; ++r) { tile_into_txbuf(bm.data(), K.N, K.R, r); dma_send(); kc_run(K.ldg_bm[r]); }
  reset_search_code();
  q_sync_all();
}
static void load_frame(Kernels &K, const uint8_t *frame) {
  CONTROL_STAGE(0);
  for (int r = 0; r < K.V; ++r) { tile_into_txbuf(frame, K.N, K.R, r); dma_send(); kc_run(K.ldg_i[r]); }
}
static void push_frame_kernels(Kernels &K, int s) {
  CONTROL_STAGE(1);                                    // layout: search code, (M, DESC) dilation, M2
  kc_run(K.start);
  { const int n = K.sdesc_words(prog, s); upload(prog, n); execute(); }   // this frame's search code, not cached
  kc_run(K.lay);
  kc_run(K.m2init);
  kc_run(K.m2d);
  CONTROL_STAGE(2);                                    // the rest (the stage split is printed by the io-boost build)
  for (int id : compute_kernels(K)) kc_run(id);
}
static void read_f(Kernels &K, uint8_t *F) {
  CONTROL_STAGE(7);
  for (int i = 0; i < K.n_stg_f; ++i) { kc_run(K.stg_f[i]); dma_recv(); unpack_f_from_rxbuf(F, K.N, K.R, 8 * i); }
}
static void read_desc(Kernels &K, uint8_t *D) {
  for (int r = 0; r < K.V; ++r) {
    kc_run(K.stg_desc[r]); dma_recv(); untile(D, reinterpret_cast<const uint8_t *>(rx_buf), K.N, K.R, r);
  }
}
#else
// ══ io-boost path (one command list per frame) ═══════════════════════════════════════════════════════════════════
namespace dip_iob {
constexpr int kSlots = 3;                              // input frame slots of the iob60 image (BUILD[3:0])
constexpr uint32_t round_up(uint32_t x, uint32_t a) { return (x + a - 1) / a * a; }
// Store layout (bytes; the store is 512 KB).  Two input buffers (frame t+1 loads while frame t's list runs).
constexpr uint32_t kStoreImg[2] = {0, 64 * 1024};
constexpr uint32_t kStoreBm = 128 * 1024;              // border mask (preloaded once)
constexpr uint32_t kListFrame[2] = {192 * 1024, 200 * 1024};
constexpr uint32_t kListInit = 208 * 1024, kListDesc = 216 * 1024, kListProbe = 224 * 1024;
constexpr uint32_t kListBytes = 8 * 1024;              // per list
// One sparse unload: <= one record per PE + the terminator, padded to 16 bytes.
constexpr uint32_t kSparseMax = round_up((uint32_t)(PE_N * PE_N + 1) * 4, 16);

struct Counts { int fetch = 0, launch = 0, unload = 0; };
static Counts count_ops(const std::vector<iob::Cmd> &c) {
  Counts k;
  for (const auto &x : c) {
    const unsigned op = unsigned(x.lo & 15);
    k.fetch += op == 1; k.launch += op == 2; k.unload += op == 3;
  }
  return k;
}

struct Path {
  Kernels &K;
  uint32_t frame_bytes, frame_dma, tx_slot_stride, rx_frame, rx_desc;
  std::vector<iob::Cmd> frame_cmds[2], init_cmds, desc_cmds;
  std::vector<int> frame_items[2];                     // per command of the frame list: kernel id, -1 FETCH, -2 UNLOAD
  uint32_t rx_n = 0;
  explicit Path(Kernels &k) : K(k) {
    frame_bytes = uint32_t(K.N * K.N);
    frame_dma = round_up(frame_bytes, 32);             // store_load moves whole 32-byte words
    tx_slot_stride = round_up(frame_dma, 4096);
    rx_frame = uint32_t(K.n_stg_f) * kSparseMax;
    rx_desc = round_up(uint32_t(K.V * PE_N * PE_N), 16);
  }
  iob::Cmd launch(int id) const {
    if (id < 0) { std::fprintf(stderr, "kernel not cached\n"); std::exit(6); }
    return iob::launch(g_kc[id].off, g_kc[id].off + g_kc[id].len);
  }
  // polyphase sub-image r of the raw N x N frame at `base`: rows oy, oy + R, ..; columns ox, ox + R, .. (SX = R).
  // Watermark 0: the data is in the store before the list starts (store_wait-ed during the previous frame).
  iob::Cmd fetch(uint32_t base, int r) const {
    return iob::fetch_chip(base + uint32_t((r / K.R) * K.N + r % K.R), uint32_t(K.R * K.N), unsigned(K.R));
  }
  // The layout stage after start / sdesc as launch items in order: the layout steps, m2init, the M2 steps.  None of
  // them touches the image planes the input LDGs write, so the list interleaves them with the LDGs and the fetch
  // engine works while the array runs the layout.
  std::vector<int> layout_items() const {
    std::vector<int> v;
    for (int k = 0; k < nsteps(LAYOUT_R); ++k) v.push_back(K.lay_step[step_diridx_r(k, LAYOUT_R)]);
    v.push_back(K.m2init);
    for (int k = 0; k < nsteps(EXCL_R); ++k) v.push_back(K.m2d_step[step_diridx_r(k, EXCL_R)]);
    return v;
  }
  // The frame list for input buffer b (README.md, "The command list"):
  //   FETCH r0..r2; LAUNCH start, sdesc; for each region r: ~M / V layout items, LAUNCH ldg_i[r], FETCH r + 3;
  //   the remaining layout items; the compute kernels; per feature-readback frame: LAUNCH stg_f, sparse UNLOAD; END.
  void build_frame_list(int b) {
    auto &c = frame_cmds[b]; auto &it = frame_items[b];
    auto L = [&](int id) { c.push_back(launch(id)); it.push_back(id); };
    auto F = [&](int r) { c.push_back(fetch(kStoreImg[b], r)); it.push_back(-1); };
    const int V = K.V, pre = std::min(kSlots, V);
    for (int r = 0; r < pre; ++r) F(r);               // fill the frame slots during start / sdesc / the first steps
    L(K.start); L(K.sdesc);
    const std::vector<int> lay = layout_items();
    const int M = int(lay.size());
    size_t li = 0;
    for (int r = 0; r < V; ++r) {
      const size_t until = size_t((long)(r + 1) * M / V);   // the layout items before LDG r: about M / V each
      for (; li < until; ++li) L(lay[li]);
      L(K.ldg_i[r]);
      if (r + pre < V) F(r + pre);                     // its slot frees when LDG r retires
    }
    for (; li < lay.size(); ++li) L(lay[li]);
    for (int id : compute_kernels(K)) L(id);
    for (int i = 0; i < K.n_stg_f; ++i) {
      L(K.stg_f[i]);
      c.push_back(iob::unload_dram(true, i == K.n_stg_f - 1)); it.push_back(-2);
    }
    c.push_back(iob::end()); it.push_back(-3);
  }
  // Untimed: the lists and the border mask into the store; the init list (k_init + the BM LDGs) runs once.
  void init() {
    if (!iob::available()) { std::fprintf(stderr, "image has no io-boost subsystem\n"); std::exit(4); }
    if (frame_dma > kStoreImg[1] - kStoreImg[0]) { std::fprintf(stderr, "frame too large for the store layout\n"); std::exit(4); }
    build_frame_list(0); build_frame_list(1);
    init_cmds.push_back(launch(K.init));
    for (int r = 0; r < K.V; ++r) { init_cmds.push_back(fetch(kStoreBm, r)); init_cmds.push_back(launch(K.ldg_bm[r])); }
    init_cmds.push_back(iob::end());
    for (int r = 0; r < K.V; ++r) {
      desc_cmds.push_back(launch(K.stg_desc[r]));
      desc_cmds.push_back(iob::unload_dram(false, r == K.V - 1));
    }
    desc_cmds.push_back(iob::end());
    if (iob::tx_bytes() < 2 * tx_slot_stride || iob::rx_bytes() < std::max(rx_frame, rx_desc)) {
      std::fprintf(stderr, "DMA buffers too small: need TX %u and RX %u bytes\n", 2 * tx_slot_stride,
                   std::max(rx_frame, rx_desc));
      std::exit(4);
    }
    iob::enable_store_mode(true);
    uint8_t *tx = iob::tx_buffer();
    auto preload = [&](uint32_t store, const uint8_t *src, uint32_t bytes) {
      const uint32_t dma = round_up(bytes, 32);
      std::memset(tx, 0, dma);
      std::memcpy(tx, src, bytes);
      iob::store_load(store, 0, dma);
      iob::store_wait();
    };
    const uint32_t at[4] = {kListFrame[0], kListFrame[1], kListInit, kListDesc};
    const std::vector<iob::Cmd> *lists[4] = {&frame_cmds[0], &frame_cmds[1], &init_cmds, &desc_cmds};
    for (int i = 0; i < 4; ++i) {
      const std::vector<uint8_t> bytes = iob::list_bytes(*lists[i]);
      if (bytes.size() > kListBytes) { std::fprintf(stderr, "list layout overflow\n"); std::exit(4); }
      preload(at[i], bytes.data(), uint32_t(bytes.size()));
    }
    std::vector<uint8_t> bm(frame_bytes);
    border_mask(bm.data(), K.N);
    preload(kStoreBm, bm.data(), frame_bytes);
    start_tracker();
  }
  // Untimed: a fresh tracker (the init list: k_init zeroes every state plane, then the border-mask LDGs) and the
  // search-code state.
  void start_tracker() {
    iob::list_start(kListInit / 32);
    iob::list_wait();
    reset_search_code();
  }
  // "The sensor": frame t into its DMA slot (untimed); the first frame then goes into the store before the loop.
  void stage(const uint8_t *frame, int t) {
    uint8_t *dst = iob::tx_buffer() + (t & 1) * tx_slot_stride;
    std::memcpy(dst, frame, frame_bytes);
    if (frame_dma > frame_bytes) std::memset(dst + frame_bytes, 0, frame_dma - frame_bytes);
  }
  void load_first() { iob::store_load(kStoreImg[0], 0, frame_dma); iob::store_wait(); }
  // The per-frame dynamic kernel (DESC := s where !F) into its fixed slot over AXI-Lite.  The previous list has
  // drained, so nothing queued can still be reading the slot.
  void upload_sdesc(int s) {
    uint32_t raw[64], words[80];
    const int n = K.sdesc_words(raw, s);
    const int n2 = insert_raw_gaps(raw, n, words, 80, nullptr, nullptr);
    if (n2 != g_kc[K.sdesc].len) { std::fprintf(stderr, "sdesc length changed\n"); std::exit(6); }
    upload_range(words, g_kc[K.sdesc].off, n2);
  }
  // ---- TIMED: one frame (frame t is in store buffer t & 1; frame t + 1 is staged in TX slot (t + 1) & 1) ----
  // next = false only for the clip's last frame in the single-pass mode.
  void frame(int t, bool next) {
    iob::rx_arm(rx_frame);
    if (next) iob::store_load(kStoreImg[(t + 1) & 1], ((t + 1) & 1) * tx_slot_stride, frame_dma);
    upload_sdesc(next_s8());
    iob::list_start(kListFrame[t & 1] / 32);
    iob::list_wait();
    rx_n = iob::rx_wait();
    if (next) iob::store_wait();
  }
  // TIMED: sparse records -> the N x N 0/1 feature plane.  Returns false on a malformed stream.  Record rule: per
  // feature-readback part i, one record {flags << 16 | PE index} per PE with a feature in any of regions 8i..8i+7
  // (bit b = region 8i + b), a terminator, padding to 16 bytes.
  bool records_to_map(uint8_t *F) const {
    std::memset(F, 0, size_t(K.N) * K.N);
    const uint8_t *rx = iob::rx_buffer();
    const uint32_t nw = rx_n / 4;
    uint32_t k = 0;
    for (int part = 0; part < K.n_stg_f; ++part) {
      for (;;) {
        if (k >= nw) return false;
        uint32_t v; std::memcpy(&v, rx + 4 * k++, 4);
        if (v == iob::kSparseEnd) break;
        const uint32_t idx = v & 0xFFFF, flags = v >> 16;
        if (idx >= uint32_t(PE_N * PE_N) || flags == 0 || flags > 0xFF) return false;
        const int py = int(idx) / PE_N, px = int(idx) % PE_N;
        for (int b = 0; b < 8; ++b) {
          if (!((flags >> b) & 1)) continue;
          const int r = 8 * part + b;
          if (r >= K.V) return false;
          F[(py * K.R + r / K.R) * K.N + px * K.R + r % K.R] = 1;
        }
      }
      k = (k + 3) & ~3u;                               // 16-byte padding
    }
    return k == nw;
  }
  // Untimed, checking only: DESC readback through a dense-unload list.
  bool read_desc(uint8_t *D) const {
    iob::rx_arm(rx_desc);
    iob::list_start(kListDesc / 32);
    iob::list_wait();
    if (iob::rx_wait() != uint32_t(K.V * PE_N * PE_N)) return false;
    for (int r = 0; r < K.V; ++r) untile(D, iob::rx_buffer() + size_t(r) * PE_N * PE_N, K.N, K.R, r);
    return true;
  }
#ifdef CEREALS_HOST_SIM
  // Cost probe (host simulator, after the clip): a kernel of the frame list alone, as a one-kernel list.  The cost
  // model is data-independent, so this is the kernel's cycle count inside the frame list.
  uint64_t probe(int id) {
    std::vector<iob::Cmd> c;
    const bool ldg = std::find(K.ldg_i, K.ldg_i + K.V, id) != K.ldg_i + K.V;
    const bool stg = std::find(K.stg_f, K.stg_f + K.n_stg_f, id) != K.stg_f + K.n_stg_f;
    if (ldg) c.push_back(fetch(kStoreBm, 0));
    c.push_back(launch(id));
    if (stg) c.push_back(iob::unload_dram(false, true));
    c.push_back(iob::end());
    const std::vector<uint8_t> bytes = iob::list_bytes(c);
    std::memcpy(iob::tx_buffer(), bytes.data(), bytes.size());
    iob::store_load(kListProbe, 0, round_up(uint32_t(bytes.size()), 32));
    iob::store_wait();
    if (stg) iob::rx_arm(round_up(uint32_t(PE_N * PE_N), 16));
    const uint64_t c0 = sim_cycles();
    iob::list_start(kListProbe / 32);
    iob::list_wait();
    if (stg) iob::rx_wait();
    return sim_cycles() - c0;
  }
#endif
};

#ifdef CEREALS_HOST_SIM
// Host simulator, after the clip: the stage breakdown and an overlap estimate of the frame list, from the per-kernel
// cost probe (STAGES and OVERLAP lines).  FETCH.CHIP: 306 cycles per 60 x 60 frame (RTL, io_subsystem_test / board
// FETCH_CYCLES), 198 at 48 x 48; 3 frame slots (iob60); a FETCH needs a free slot, an LDG kernel its frame; UNLOAD
// drain and list dispatch are not modelled.
static void print_cost_model(Kernels &k, Path &path) {
  const int fetch_cyc = PE_N == 60 ? 306 : 198;
  std::vector<int> ids;
  for (int id : path.frame_items[0]) if (id >= 0 && std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
  std::vector<uint64_t> cost(g_kc_n + 1, 0);
  for (int id : ids) cost[id] = path.probe(id);
  auto is_ldg = [&](int id) { return std::find(k.ldg_i, k.ldg_i + k.V, id) != k.ldg_i + k.V; };
  auto stage_of = [&](int id) -> int {
    if (is_ldg(id)) return 0;
    if (id == k.start || id == k.sdesc || id == k.m2init || std::find(k.lay_step, k.lay_step + 4, id) != k.lay_step + 4 ||
        std::find(k.m2d_step, k.m2d_step + 4, id) != k.m2d_step + 4) return 1;
    if (id == k.blur || id == k.lap || id == k.response) return 2;
    if (id == k.isomax || id == k.gate) return 3;
    if (id == k.trk || id == k.lmtflags || id == k.lmt || id == k.track || id == k.maxt || id == k.mxp0 ||
        id == k.mxpd || id == k.mnsave) return 4;
    if (id == k.maskmap || id == k.max || id == k.detect) return 5;
    return 6;
  };
  const char *names[7] = {"load (LDG)", "layout", "response", "isolation", "track", "mask/max/detect", "end + F STG"};
  uint64_t stage_cyc[7] = {}, sum = 0;
  int launches = 0;
  for (int id : path.frame_items[0]) if (id >= 0) { stage_cyc[stage_of(id)] += cost[id]; sum += cost[id]; ++launches; }
  std::printf("STAGES");
  for (int s = 0; s < 7; ++s) std::printf(" | %s %llu", names[s], (unsigned long long)stage_cyc[s]);
  std::printf(" | array total %llu over %d launches\n", (unsigned long long)sum, launches);
  // overlap model: the array and the fetch engine in parallel
  std::vector<uint64_t> ldg_end, fetch_done;
  uint64_t arr = 0, eng = 0, layout_end = 0, last_ldg_end = 0, stall = 0;
  int nl = 0;
  for (int id : path.frame_items[0]) {
    if (id == -1) {
      const int nf = int(fetch_done.size());
      uint64_t s = eng;
      if (nf >= kSlots) s = std::max(s, ldg_end[nf - kSlots]);
      eng = s + fetch_cyc; fetch_done.push_back(eng);
    } else if (id >= 0) {
      if (is_ldg(id)) {
        const uint64_t s = std::max(arr, fetch_done[nl]);
        stall += s - arr;
        arr = s + cost[id]; ldg_end.push_back(arr); ++nl; last_ldg_end = arr;
      } else {
        arr += cost[id];
        if (stage_of(id) == 1) layout_end = arr;
      }
    }
  }
  std::printf("OVERLAP model: %zu FETCH.CHIP x %d = %zu fetch cycles (last done at %llu); array %llu; list makespan "
              "%llu cycles = %.1f us at 200 MHz (%llu stalled on input); layout done at %llu, last LDG at %llu\n",
              fetch_done.size(), fetch_cyc, fetch_done.size() * fetch_cyc, (unsigned long long)eng,
              (unsigned long long)sum, (unsigned long long)arr, arr / 200.0, (unsigned long long)stall,
              (unsigned long long)layout_end, (unsigned long long)last_ldg_end);
}
#endif
}  // namespace dip_iob
#endif

// ══ command line ═════════════════════════════════════════════════════════════════════════════════════════════════
// Every ALU immediate is the instruction's 10-bit source field, ZERO-extended, so an operand outside 0..1023 would
// be silently truncated; the signed ones (thr_track, kthr) are emitted as an ADD when negative.  Operands are
// range-checked before any work and refused rather than clamped.
static bool parse_int(const char *sv, int lo, int hi, const char *name, int *out) {
  char *end = nullptr;
  errno = 0;
  const long v = std::strtol(sv, &end, 10);
  if (!*sv || errno != 0 || *end != '\0') { std::fprintf(stderr, "OPERAND %s: '%s' is not an integer\n", name, sv); return false; }
  if (v < lo || v > hi) { std::fprintf(stderr, "OPERAND %s: %ld outside [%d, %d]\n", name, v, lo, hi); return false; }
  *out = (int)v;
  return true;
}
// n -> R and the layout; false (with a message) if this build cannot run n.
static bool parse_geometry(const char *nv, int *n, int *R, bool *use63) {
  if (!parse_int(nv, PE_N, 4 * PE_N, "n", n) || (*n != PE_N && *n != 3 * PE_N && *n != 4 * PE_N)) {
    std::fprintf(stderr, "n is %d (R = 1), %d (R = 3) or %d (R = 4) on this %d x %d array\n", PE_N, 3 * PE_N,
                 4 * PE_N, PE_N, PE_N);
    return false;
  }
  *R = *n / PE_N;
  *use63 = *R == 4 || (*R == 3 && DIP_RS63_AT_R3);
  if (*use63 && !rs63::RS63_SUPPORTED) {
    std::fprintf(stderr, "setting %s: R = %d needs the 63-plane layout, which is written for S10 only (16 x 110 planes "
                 "do not fit the PE memory)\n", SET.name, *R);
    return false;
  }
#ifdef DIP_IOB
  // At R = 3 the 63-plane k_stg_f fills the bits of regions >= V with a non-zero plane (no zero plane in that
  // layout), which the sparse-record decode rejects as malformed.  The check switch is for the legacy path.
  if (*use63 && *R == 3) {
    std::fprintf(stderr, "-DDIP_RS63_AT_R3 runs on the legacy path only (the io-boost sparse readback needs V = 16)\n");
    return false;
  }
#endif
  return true;
}
static bool read_clip(const char *path, size_t bytes, std::vector<uint8_t> *input) {
  input->resize(bytes);
  std::ifstream f(path, std::ios::binary);
  f.read((char *)input->data(), input->size());
  if (!f) { std::fprintf(stderr, "cannot read %zu bytes from %s\n", input->size(), path); return false; }
  return true;
}

// ══ checking ═════════════════════════════════════════════════════════════════════════════════════════════════════
// The C++ reference configured from this build's settings and operands.
static ref::Config reference_config() {
  ref::Config rc;
  rc.thr_init = g_thr_init; rc.thr_track = g_thr_track; rc.iso_init = g_thr_iso; rc.hyst = g_hyst; rc.excl_r = EXCL_R;
  rc.resp_li = RESP_LI; rc.ring16 = ISO_RING16; rc.counter = g_s_seq != 0; rc.ctr_start = g_s_ctr_start;
  rc.new_desc_search = NEWDESC; rc.img_blur = BLUR_PASSES; rc.lmt_iters = LMT_ITERS; rc.lmt_official = LMT_OFFICIAL;
  rc.trk_obj_iso = TRK_ISO; rc.label_mask = !NOLABEL; rc.surv = SURV; rc.surv_iso_thr = g_surv_iso_thr;
  rc.birth_mag = BIRTH_MAG;
  return rc;
}
// After the clip: every frame's written planes against the reference (feature plane, descriptor at every feature,
// canonical SHA-256).  Run after the clip, not between frames: its working set (several MB at 144x144) would
// evict the host caches the next frame's tiling, dispatch and unpack use, and the timed loop would no longer be the
// program alone.  Returns the process exit code.
static int check_against_reference(const std::string &stem, const std::vector<uint8_t> &input, int n, int frames) {
  ref::Tracker reference(n, reference_config());
  ref::Sha256 h_ref, h_fab;
  std::vector<uint8_t> F((size_t)n * n), D((size_t)n * n), canon((size_t)n * n);
  long flag_bad = 0, desc_bad = 0, active = 0;
  int first_bad = -1;
  std::ifstream fin(stem + ".u8", std::ios::binary), din(stem + "-descriptors.u8", std::ios::binary);
  for (int t = 0; t < frames; ++t) {
    if (!fin.read((char *)F.data(), n * n) || !din.read((char *)D.data(), n * n)) return 7;
    reference.step(input.data() + (size_t)t * n * n);
    const uint8_t *rf = reference.flags(), *rd = reference.descriptors();
    const long before = flag_bad + desc_bad;
    for (int i = 0; i < n * n; ++i) {
      flag_bad += rf[i] != F[i];
      if (F[i]) { ++active; desc_bad += rd[i] != D[i]; }
      canon[i] = F[i] ? D[i] : 0;
    }
    if (first_bad < 0 && flag_bad + desc_bad != before) first_bad = t;
    reference.canonical_append(h_ref);
    h_fab.update(F.data(), F.size());
    h_fab.update(canon.data(), canon.size());
  }
  const bool pass = !flag_bad && !desc_bad && h_ref.hex() == h_fab.hex();
  std::printf("REFERENCE %s: %d frames of %dx%d, %.1f features/frame; flags_mismatched=%ld descriptors_mismatched=%ld "
              "sha256_reference=%s sha256_fabric=%s\n", pass ? "PASS" : "FAIL", frames, n, n, (double)active / frames,
              flag_bad, desc_bad, h_ref.hex().c_str(), h_fab.hex().c_str());
  if (first_bad >= 0) std::printf("first mismatching frame: %d\n", first_bad);
  return pass ? 0 : 9;
}

// Order-independent hash of a feature plane for the windows mode: the count of feature pixels and the sum of
// splitmix64(pixel index).
namespace window_hash {
inline uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
struct Hash { uint32_t count = 0; uint64_t sum = 0; void add(uint32_t pixel) { ++count; sum += mix64(pixel); } };
}  // namespace window_hash

// The same hash of a dense 0/1 plane of `size` bytes (every non-zero byte is a feature pixel); zero 8-byte words are
// skipped, so the scan of a sparse plane is cheap.  Untimed: the windows mode's check of the decoded plane.
inline window_hash::Hash plane_hash(const uint8_t *F, size_t size) {
  window_hash::Hash h;
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    uint64_t word; std::memcpy(&word, F + i, 8);
    if (!word) continue;
    for (size_t j = i; j < i + 8; ++j) if (F[j]) h.add(uint32_t(j));
  }
  for (; i < size; ++i) if (F[i]) h.add(uint32_t(i));
  return h;
}

// ══ mode 1 (default): one pass over the clip, outputs written, checked against the reference ═════════════════════
static int run_clip(int argc, char **argv) {
  // ---- setup (untimed): operands, clip, driver, kernel cache ----
  int n = 0, R = 0, frames = 0;
  bool use63 = false;
  if (!parse_geometry(argv[2], &n, &R, &use63)) return 2;
  if (!parse_int(argv[3], 1, 1 << 24, "frames", &frames)) return 2;
  if (argc == 12) {
    constexpr int IMM_MAX = 1023;
    if (!parse_int(argv[5], 0, IMM_MAX, "thr_init", &g_thr_init) ||
        !parse_int(argv[6], -IMM_MAX, IMM_MAX, "thr_track", &g_thr_track) ||
        !parse_int(argv[7], 0, IMM_MAX, "thr_iso", &g_thr_iso) ||
        !parse_int(argv[8], 0, IMM_MAX, "hyst", &g_hyst) ||
        !parse_int(argv[9], 0, 1, "sseq", &g_s_seq) ||
        !parse_int(argv[10], 0, 255, "start", &g_s_ctr_start) ||
        !parse_int(argv[11], -IMM_MAX, IMM_MAX, "kthr", &g_surv_iso_thr)) return 2;
    if (!g_s_seq && g_s_ctr_start) { std::fprintf(stderr, "OPERAND start: inert without the counter (sseq 1)\n"); return 2; }
    if (!SURV && g_surv_iso_thr) { std::fprintf(stderr, "OPERAND kthr: inert in a setting without isolation survival\n"); return 2; }
  }
  std::vector<uint8_t> input;
  if (!read_clip(argv[1], (size_t)n * n * frames, &input)) return 3;
  const std::string stem = argv[4];
  std::ofstream out(stem + ".u8", std::ios::binary), desc(stem + "-descriptors.u8", std::ios::binary);
  if (driver_init()) return 4;
  q_enable(true);
  static Kernels k(R, use63);
  if (!build(k)) { std::fprintf(stderr, "kernel cache full (%d/%d words)\n", g_kc_next - KC_BASE, KC_TOP - KC_BASE); return 6; }
  std::printf("[KC] %d kernels, %d / %d words; raw gaps %u, in-body hazard warnings %u\n", g_kc_n,
              g_kc_next - KC_BASE, KC_TOP - KC_BASE, g_gaps_inserted, g_gap_warnings);
  std::printf("[DIP] setting %s: resp %s iso %s blur %d newdesc %d lmt %d rule %d trkiso %d nolabel %d surv %d birthmag %d "
              "exclr %d; thr_init %d thr_track %d thr_iso %d hyst %d sseq %d start %d kthr %d; n %d on %d x %d, R %d, "
              "RS %d (%d planes), %s path\n",
              SET.name, RESP_LI ? "L(I)" : "I", ISO_RING16 ? "ring16" : "ann33", BLUR_PASSES, (int)NEWDESC, LMT_ITERS,
              (int)LMT_OFFICIAL, (int)TRK_ISO, (int)NOLABEL, SURV, (int)BIRTH_MAG, EXCL_R, g_thr_init, g_thr_track,
              g_thr_iso, g_hyst, g_s_seq, g_s_ctr_start, g_surv_iso_thr, n, PE_N, PE_N, R, k.rs(), k.V * k.rs(),
#ifdef DIP_IOB
              "io-boost"
#else
              "legacy"
#endif
  );

  std::vector<uint8_t> F((size_t)n * n), D((size_t)n * n);
  double t_frame = 0, t_desc = 0;
#ifdef CEREALS_HOST_SIM
  uint64_t cyc_frame = 0, cyc_desc = 0;                // cost-model cycles of frame 1 (the first frame with features)
#endif
#ifndef DIP_IOB
  seq_init(k);
  double t_load = 0, t_comp = 0;
  for (int t = 0; t < frames; ++t) {
    // ---- timed: input, compute, feature readback ----
    const uint64_t a = now_ns();
#ifdef CEREALS_HOST_SIM
    const uint64_t c0 = sim_cycles();
#endif
    load_frame(k, input.data() + (size_t)t * n * n); q_sync_all();
    const uint64_t b = now_ns();
    push_frame_kernels(k, next_s8()); q_sync_all();
    const uint64_t c = now_ns();
    read_f(k, F.data()); q_sync_all();
    const uint64_t d = now_ns();
#ifdef CEREALS_HOST_SIM
    const uint64_t c1 = sim_cycles();
#endif
    // ---- untimed: the descriptor readback (checking only; reported separately), writing the outputs ----
    read_desc(k, D.data()); q_sync_all();
    const uint64_t e = now_ns();
#ifdef CEREALS_HOST_SIM
    if (t == 1) { cyc_frame = c1 - c0; cyc_desc = sim_cycles() - c1; }
#endif
    out.write((char *)F.data(), n * n);
    desc.write((char *)D.data(), n * n);
    t_load += (b - a) * 1e-3; t_comp += (c - b) * 1e-3; t_frame += (d - a) * 1e-3; t_desc += (e - d) * 1e-3;
  }
#ifndef CEREALS_HOST_SIM
  std::printf("TIMED %.1f us/frame = %.0f fps (frame in %.1f + compute %.1f + F readback %.1f us; descriptor readback "
              "%.1f us extra, not counted)\n", t_frame / frames, t_frame > 0 ? 1e6 * frames / t_frame : 0.0,
              t_load / frames, t_comp / frames, (t_frame - t_load - t_comp) / frames, t_desc / frames);
#endif
#else
  static dip_iob::Path path(k);
  path.init();
  {
    const auto f = dip_iob::count_ops(path.frame_cmds[0]);
    std::printf("[IOB] frame list: %zu commands (%d FETCH.CHIP, %d LAUNCH, %d sparse UNLOAD.DRAM); input %u B per frame "
                "into store buffers at %u / %u (double-buffered); output <= %u B per frame; sdesc slot IMEM [%d, %d)\n",
                path.frame_cmds[0].size(), f.fetch, f.launch, f.unload, path.frame_bytes, dip_iob::kStoreImg[0],
                dip_iob::kStoreImg[1], path.rx_frame, (int)g_kc[k.sdesc].off, (int)(g_kc[k.sdesc].off + g_kc[k.sdesc].len));
  }
  path.stage(input.data(), 0);
  path.load_first();
  long records = 0;
  double t_unpack = 0;
  for (int t = 0; t < frames; ++t) {
    const bool next = t + 1 < frames;
    if (next) path.stage(input.data() + (size_t)(t + 1) * n * n, t + 1);   // the sensor (untimed)
    // ---- timed: the frame list (incl. frame t + 1's store DMA) and the sparse decode ----
    const uint64_t a = now_ns();
#ifdef CEREALS_HOST_SIM
    const uint64_t c0 = sim_cycles();
#endif
    path.frame(t, next);
#ifdef CEREALS_HOST_SIM
    const uint64_t c1 = sim_cycles();
#endif
    const uint64_t b = now_ns();
    if (!path.records_to_map(F.data())) { std::fprintf(stderr, "malformed sparse output at frame %d\n", t); return 8; }
    const uint64_t c = now_ns();
    // ---- untimed: the descriptor readback (checking only; reported separately), writing the outputs ----
    records += path.rx_n / 4;
    if (!path.read_desc(D.data())) { std::fprintf(stderr, "descriptor readback length at frame %d\n", t); return 8; }
    const uint64_t d = now_ns();
#ifdef CEREALS_HOST_SIM
    if (t == 1) { cyc_frame = c1 - c0; cyc_desc = sim_cycles() - c1; }
#endif
    out.write((char *)F.data(), n * n);
    desc.write((char *)D.data(), n * n);
    t_frame += (b - a) * 1e-3; t_unpack += (c - b) * 1e-3; t_desc += (d - c) * 1e-3;
  }
  std::printf("[IOB] sparse output: %.1f bytes per frame on average\n", 4.0 * records / frames);
#ifndef CEREALS_HOST_SIM
  const double per = (t_frame + t_unpack) / frames;
  std::printf("TIMED %.1f us/frame = %.0f fps (command list incl. the next frame's store DMA %.1f + sparse decode %.1f "
              "us; descriptor readback %.1f us extra, not counted)\n", per, per > 0 ? 1e6 / per : 0.0,
              t_frame / frames, t_unpack / frames, t_desc / frames);
#endif
#endif
  out.close(); desc.close();
  if (!out || !desc) return 7;
  // ---- after the clip (untimed): the cost model's numbers (host simulator), then the reference check ----
#ifdef CEREALS_HOST_SIM
  if (frames > 1)
    std::printf("CYCLES %llu fabric cycles for one frame (frame 1: input LDGs, compute, F readback; host-simulator cost "
                "model, I/O engines not modelled) + %llu for the checking-only descriptor readback\n",
                (unsigned long long)cyc_frame, (unsigned long long)cyc_desc);
#endif
#if defined(DIP_IOB) && defined(CEREALS_HOST_SIM)
  dip_iob::print_cost_model(k, path);
#endif
  return check_against_reference(stem, input, n, frames);
}

#ifdef DIP_IOB
// ══ mode 2 (--windows): the board's timing and energy windows (24 Oct 2026 sessions) ═════════════════════════════
// Formerly the session tool results/v1_ports_board_20261024/harness/dip_windows.cpp, which included this file
// unchanged; the same kernels, Path and timed unit, and the same output files.  Window w starts from a fresh tracker
// (the init list and the search-code state), then frames 0, 1, 2, ... of the clip are processed cyclically (input
// frame t % clip_frames; the tracker state runs on across the wrap, a scene cut) until `seconds` have passed.
// Timed per output, as the default mode's TIMED line: the frame's command list (incl. the next frame's store DMA,
// the search-code upload, the rx / list waits) plus the sparse decode into the n x n feature plane.  Staging the
// next frame into its TX slot (the "sensor") is outside the timed span; the descriptor readback is not run.
// Check (outside the timed span): every output reduced to an order-independent hash (window_hash), computed from the
// sparse records with the decode's own index rule and written to hashes.csv; the decoded n x n plane (the timed
// output of records_to_map) is hashed too and must give the same hash, or the run stops.  --ref-hashes writes the
// same hashes from the C++ reference for the same input sequence; check_windows.py compares them.  Every window
// repeats the same sequence, so the windows must also agree.  (The board sessions of 24-25 Oct 2026 ran the earlier
// version, which hashed the records only; the plane check was added on 25 Oct 2026, after them.)
static int run_windows(int argc, char **argv) {
  if (argc != 8) return 2;
  // ---- setup (untimed) ----
  const char *clip_path = argv[2];
  const int n = std::atoi(argv[3]), clip = std::atoi(argv[4]), windows = std::atoi(argv[6]);
  const double seconds = std::atof(argv[5]);
  const std::string dir = argv[7];
  mkdir(dir.c_str(), 0755);
  int n_checked = 0, R = 0;
  bool use63 = false;
  if (!parse_geometry(argv[3], &n_checked, &R, &use63) || clip < 2 || windows < 1 || !(seconds > 0)) {
    std::fprintf(stderr, "arguments\n"); return 2;
  }
  std::vector<uint8_t> input;
  if (!read_clip(clip_path, (size_t)n * n * clip, &input)) return 3;
  if (driver_init()) return 4;
  q_enable(true);
  static Kernels k(R, use63);
  if (!build(k)) { std::fprintf(stderr, "kernel cache full\n"); return 6; }
  static dip_iob::Path path(k);
  path.init();
  std::printf("[DIPW] setting %s, n %d on %d x %d, %d kernels, %d / %d IMEM words; frame list %zu commands; "
              "%d x %.1f s windows, clip %d frames (cyclic)\n", SET.name, n, PE_N, PE_N, g_kc_n, g_kc_next - KC_BASE,
              KC_TOP - KC_BASE, path.frame_cmds[0].size(), windows, seconds, clip);
  struct Sample { int w; long t; uint64_t a, b; uint32_t count, records; uint64_t sum; };
  std::vector<Sample> s;
  s.reserve(size_t(windows) * size_t(seconds * 8000 + 1000));
  std::vector<uint8_t> F((size_t)n * n);
  const size_t px = (size_t)n * n;
  for (int w = 0; w < windows; ++w) {
    if (w > 0) path.start_tracker();                   // fresh tracker: state planes zeroed, border mask, search code
    path.stage(input.data(), 0);
    path.load_first();
    const uint64_t w0 = now_ns();
    long t = 0;
    do {
      path.stage(input.data() + (size_t)((t + 1) % clip) * px, int((t + 1) & 1));   // the sensor (untimed)
      // ---- timed: the frame list (incl. the next frame's store DMA) and the sparse decode ----
      const uint64_t a = now_ns();
      path.frame(int(t & 1), true);
      const bool ok = path.records_to_map(F.data());
      const uint64_t b = now_ns();
      // ---- untimed: the order-independent hash from the records (the decode's own index rule) ----
      if (!ok) { std::fprintf(stderr, "malformed sparse output, window %d frame %ld\n", w, t); return 8; }
      window_hash::Hash h;
      const uint8_t *rx = iob::rx_buffer();
      const uint32_t nw = path.rx_n / 4;
      uint32_t q = 0, recs = 0;
      for (int part = 0; part < k.n_stg_f; ++part) {
        for (;;) {
          uint32_t v; std::memcpy(&v, rx + 4 * q++, 4);
          if (v == iob::kSparseEnd) break;
          ++recs;
          const uint32_t idx = v & 0xFFFF, flags = v >> 16;
          const int py = int(idx) / PE_N, pxl = int(idx) % PE_N;
          for (int bb = 0; bb < 8; ++bb)
            if ((flags >> bb) & 1) {
              const int r = 8 * part + bb;
              h.add(uint32_t((py * k.R + r / k.R) * k.N + pxl * k.R + r % k.R));
            }
        }
        q = (q + 3) & ~3u;
      }
      if (q != nw) { std::fprintf(stderr, "record walk mismatch, window %d frame %ld\n", w, t); return 8; }
      // ---- untimed: the decoded plane F (the timed output) must hash to the same value as the records, so the
      // reference comparison of hashes.csv covers the plane itself, not only the records it was decoded from ----
      const window_hash::Hash hp = plane_hash(F.data(), px);
      if (hp.count != h.count || hp.sum != h.sum) {
        std::fprintf(stderr, "decoded plane differs from its records, window %d frame %ld\n", w, t); return 8;
      }
      s.push_back({w, t, a, b, h.count, recs, h.sum});
      ++t;
#ifdef CEREALS_HOST_SIM
      if (t == clip) break;                            // no wall clock in the simulator: one pass per window
#endif
    } while ((double)(now_ns() - w0) < seconds * 1e9);
    std::printf("[DIPW] window %d: %ld frames\n", w, t);
  }
  {
    FILE *c = std::fopen((dir + "/timing.csv").c_str(), "w");
    std::fprintf(c, "window,example,start_ns,encoder_start_ns,encoder_end_ns,end_ns\n");
    for (const auto &x : s)
      std::fprintf(c, "%d,%ld,%llu,%llu,%llu,%llu\n", x.w, x.t, (unsigned long long)x.a, (unsigned long long)x.a,
                   (unsigned long long)x.b, (unsigned long long)x.b);
    std::fclose(c);
    FILE *h = std::fopen((dir + "/hashes.csv").c_str(), "w");
    std::fprintf(h, "window,t,count,sum,records\n");
    for (const auto &x : s)
      std::fprintf(h, "%d,%ld,%u,%llu,%u\n", x.w, x.t, x.count, (unsigned long long)x.sum, x.records);
    std::fclose(h);
  }
  std::vector<double> us;
  for (const auto &x : s) us.push_back((x.b - x.a) * 1e-3);
  std::sort(us.begin(), us.end());
  std::printf("[DIPW] %zu timed frames; median %.2f us, p5 %.2f, p95 %.2f, min %.2f, max %.2f\n", us.size(),
              us[us.size() / 2], us[us.size() * 5 / 100], us[us.size() * 95 / 100], us.front(), us.back());
  q_enable(false);
  return 0;
}
#endif

// ══ mode 3 (--ref-hashes): the windows mode's hashes from the C++ reference (any host, no array) ═════════════════
static int write_reference_hashes(int argc, char **argv) {
  if (argc != 7) return 2;
  const int n = std::atoi(argv[3]), clip = std::atoi(argv[4]);
  const long frames = std::atol(argv[5]);
  std::vector<uint8_t> input;
  if (!read_clip(argv[2], (size_t)n * n * clip, &input)) return 3;
  ref::Tracker reference(n, reference_config());
  FILE *o = std::fopen(argv[6], "w");
  std::fprintf(o, "t,count,sum\n");
  for (long t = 0; t < frames; ++t) {
    reference.step(input.data() + (size_t)(t % clip) * n * n);
    const uint8_t *rf = reference.flags();
    window_hash::Hash h;
    for (int i = 0; i < n * n; ++i) if (rf[i]) h.add(uint32_t(i));
    std::fprintf(o, "%ld,%u,%llu\n", t, h.count, (unsigned long long)h.sum);
  }
  std::fclose(o);
  return 0;
}

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "--ref-hashes") return write_reference_hashes(argc, argv);
#ifdef DIP_IOB
  if (argc > 1 && std::string(argv[1]) == "--windows") return run_windows(argc, argv);
#endif
  if (argc != 5 && argc != 12) {
    std::fprintf(stderr, "usage: %s <frames.u8> <n> <frames> <out_stem> [thr_init thr_track thr_iso hyst sseq start kthr]\n",
                 argv[0]);
#ifdef DIP_IOB
    std::fprintf(stderr, "       %s --windows <frames.u8> <n> <clip_frames> <seconds> <windows> <out_dir>\n", argv[0]);
#endif
    std::fprintf(stderr, "       %s --ref-hashes <frames.u8> <n> <clip_frames> <frames_out> <hashes.csv>\n", argv[0]);
    return 2;
  }
  return run_clip(argc, argv);
}
