// main.cpp — lkpyr, pyramidal Lucas-Kanade optical flow on CEREALS: the program (the kernel cache and the per-unit
// kernel schedule) and a standalone runner on the legacy I/O path.  The measured runner is main_iob.cpp, which
// includes this file (its main() renamed) and records run_unit once to build its command lists; this file's own
// main() is the legacy-path cross-check (Makefile sim60-legacy / sim48-legacy) and is not used by any board result.
//
// Geometry: a 3W x 3W frame pair in (W = PEW = 6 x CEREALS_PPA: 48 x 48 PEs / 144 x 144 px, or 60 x 60 / 180 x 180
// on the iob60 / cereals-v1 array), the program's native W x W per-PE flow field out (two 12-bit Q.7 values per
// PE, u = F / 128 - 16 px).  Two coarse LK levels on the PE grid initialise two full-resolution block-LK
// iterations; kernels.hpp describes the stages, ../reference/reference.py is the independent NumPy specification.
// Every unit is also checked against the bit-exact C++ reference ../reference/lkpyr_reference.hpp
// (lkpyr_ref::reference_lkpyr).
//
//   optical_flow <frames.bin> <pairs|stream> <out_dir> [max_units]
//
// frames.bin: consecutive 3W x 3W uint8 frames. pairs: unit u = frames (2u, 2u+1); stream: unit u =
// frames (u, u+1), the array moving the newer frame into the older slot instead of reloading it.
// out_dir/out_NNNNN.u8: W x W records of two little-endian uint16 (Fu, Fv), row-major; plus
// timing.csv and summary.txt.
//
//   optical_flow <bundle_dir> <out_dir> <seconds> <windows>        (timed windows on the legacy path)
//
// bundle_dir: frames.u8 (consecutive frames) and expected_stream.bin (reference.py stream on the units (u, u+1)).
// Unit u = frames (u, u+1) in both modes; CEREALS_PYRLK_MODE=stream (default) loads one new frame per unit, =pairs
// loads both. Every unit is first checked against expected_stream.bin and the C reference; then timed windows cycle
// over the units, each output compared after its end time stamp.
// CEREALS_PYRLK_HOSTOPS=1 also times the tiling and unpacking (legacy-path diagnostic; adds clock reads).
#define LKPYR_STR2(x) #x
#define LKPYR_STR(x) LKPYR_STR2(x)
#ifdef LKPYR_BASELINE
#define LKPYR_KERNELS "deployed kernels"
#else
#define LKPYR_KERNELS "iob3 rewrite"
#endif
#define APP_VERSION "lkpyr v1.1 (" LKPYR_KERNELS "): two coarse LK levels + two block-LK iterations, 3W x 3W in, native W x W field out (12-bit Q.7), W = 6 x " LKPYR_STR(CEREALS_PPA)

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
#include "lk_rewrite.hpp"
#include "../reference/lkpyr_reference.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <filesystem>

using namespace cereals;
using namespace vp;
using namespace optical_flow;

static inline uint64_t now_ns() {
#ifdef CEREALS_HOST_SIM
  return 0;
#else
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

constexpr int N = R * PEW;          // working image (144 or 180); the field is one vector per PE (PEW x PEW)
constexpr int SMAX = 13;            // smoothing tap spacings 1..12

// The program's constants are the C++ reference's (it states them independently of the generators).
static_assert(R == lkpyr_ref::R && lk::QF == lkpyr_ref::QF && lk::WS == lkpyr_ref::WS && lk::QCLIP_ == lkpyr_ref::QCLIP &&
              lk::BIASF == lkpyr_ref::BIASF && pyr::BIAS1 == lkpyr_ref::BIAS1 && pyr::BIASP == lkpyr_ref::BIASP &&
              lk::FMIN == lkpyr_ref::FMIN && lk::FMAX == lkpyr_ref::FMAX && pyr::KMAX1 == lkpyr_ref::KMAX1 &&
              pyr::KMAXB == lkpyr_ref::KMAXB, "lkpyr constants: program vs C++ reference");

// Slot 0 = A (f1 / previous frame), slot 1 = B (f2 / new frame).
static int kc_shift, kc_edges, kc_block, kc_l2img, kc_bwc2, kc_cprod[2], kc_box[3], kc_norm, kc_solve, kc_divu, kc_divv;
static int kc_cfield2, kc_cfield1, kc_sshift[2][SMAX], kc_sblend, kc_med[2], kc_pre2[2], kc_cwarp1, kc_hand[2];
static int kc_kladder, kc_kshift[2], kc_split, kc_warpy, kc_warpx, kc_lkinit, kc_fprod, kc_ffield, kc_zero24;
static int kc_ldg[2][NREG], kc_stg[8], n_stg = 0;
static uint32_t prog[4096];
static std::vector<std::pair<std::string, std::vector<uint32_t>>> g_kc_dump;   // kernel id -> (name, uploaded words)

// LDG / STG of 8 consecutive planes as a 3-word REPEAT: dest (plane) and src (DMA byte lane) stride by 1.
static int ldg_kernel_compact(uint32_t *o, const Lay &L, int r, int field) {
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_repeat_hdr(7, 0); o[pc++] = enc_repeat_strides(1, 1);
  o[pc++] = enc_ldg(L.a(r, field), 0);
  return pc;
}
static int stg_kernel_compact(uint32_t *o, const Lay &L, int field, int bits, int k) {
  const int gb = 8 * k, r = gb / bits, p = gb % bits;
  if (p + 8 > bits || r >= L.V) { std::fprintf(stderr, "stg_kernel_compact: frame %d crosses a region\n", k); std::abort(); }
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_repeat_hdr(7, 0); o[pc++] = enc_repeat_strides(1, 1);
  o[pc++] = enc_stg(L.a(r, field) + p, 0);
  return pc;
}

// The kernel cache, in a fixed order (the order fixes every kernel's IMEM address): 69 kernels, 6,901 / 8,128 IMEM
// words at 60 x 60 (the rewrite).  The comments name the stage of kernels.hpp's header each kernel belongs to.
static bool build_kernels() {
  using namespace pyr;
  kc_reset();
  g_kc_dump.clear();
  int n; bool ok = true;
  // every cached kernel is also kept as the words kc_add uploads (insert_raw_gaps, as the driver) for the cycle model
  auto add_ = [&](int &id, const char *name) {
    id = kc_add(prog, n); ok &= id >= 0;
    static uint32_t up[4096]; int gaps = 0, warns = 0;
    const int m = insert_raw_gaps(prog, n, up, 4096, &gaps, &warns);
    g_kc_dump.push_back({name, std::vector<uint32_t>(up, up + m)});
  };
#define add(id) add_(id, #id)
  { n = 0; prog[n++] = enc_setp(); n = repV(prog, n, L3, enc_mov(L3.a(0, F_S0), L3.a(0, F_S1), 8)); add(kc_shift); }   // stream: B -> A
  n = build_pyr_edges(prog); add(kc_edges);
  n = build_pyr_blocksum(prog, F_S0, F_S1); add(kc_block);
  n = build_pyr_l2img(prog); add(kc_l2img);
  n = build_pyr_bwc_init(prog, B2_); add(kc_bwc2);                // level 2 starts from B unwarped (BWC = 2 B2)
  n = build_pyr_cprod(prog, A2_, 3); add(kc_cprod[1]);            // gradient products: level 2 (taps 3 PEs apart) / level 1
  n = build_pyr_cprod(prog, A1_, 1); add(kc_cprod[0]);
  n = build_pyr_box(prog, 1, 3); add(kc_box[0]);                  // LK windows: fine 3x3, level 1 5x5, level 2 5x5 (taps 3 apart)
  n = build_pyr_box(prog, 1, 5); add(kc_box[1]);
  n = build_pyr_box(prog, 3, 5); add(kc_box[2]);
  n = build_pyr_norm(prog); add(kc_norm);
  n = lk::build_solve(prog); add(kc_solve);
  n = lk::build_div(prog, NUMU, lk::QU_); add(kc_divu);
  n = lk::build_div(prog, NUMV, lk::QV_); add(kc_divv);
  n = build_pyr_cfield(prog, FU_, FV_, 12, lk::BIASF); add(kc_cfield2);   // level-2 field = 512 + q
  n = build_pyr_cfield_k1(prog, KMAX1); add(kc_cfield1);                  // level-1 field update around K1
  bool need[SMAX] = {};                                            // one shift kernel per distinct (axis, spacing) + one blend
  for (const int *S : {SCHED0, SCHED1, SCHED2}) for (int i = 0; S[i]; ++i) need[S[i]] = true;
  need[3] = true;                                                  // the level-2 image presmooth
  for (int axis = 0; axis < 2; ++axis)
    for (int s = 1; s < SMAX; ++s) if (need[s]) { n = build_pyr_sshift(prog, axis, s); add(kc_sshift[axis][s]); }
  n = build_pyr_sblend(prog); add(kc_sblend);
  n = build_pyr_median(prog, 3, lk::BIASF); add(kc_med[1]);
  n = build_pyr_median(prog, 1, BIAS1); add(kc_med[0]);
  n = build_pyr_pre2_copy(prog, true); add(kc_pre2[0]); n = build_pyr_pre2_copy(prog, false); add(kc_pre2[1]);
  n = build_pyr_cwarp_k1(prog, KMAX1); add(kc_cwarp1);
  n = build_pyr_handover(prog, true); add(kc_hand[1]);
  n = build_pyr_handover(prog, false); add(kc_hand[0]);
  n = build_pyr_kladder(prog); add(kc_kladder);
  n = build_pyr_kshift(prog, 0); add(kc_kshift[0]);
  n = build_pyr_kshift(prog, 1); add(kc_kshift[1]);
  n = build_pyr_split(prog); add(kc_split);
  n = lk::build_warp_y(prog, F_BS); add(kc_warpy);
  n = lk::build_warp_x(prog); add(kc_warpx);
  n = build_lk_init_kernel(prog); add(kc_lkinit);
  n = lk::build_products(prog, F_S0, EDGE_); add(kc_fprod);
  n = build_pyr_ffield(prog); add(kc_ffield);
  n = build_zero24_kernel(prog); add(kc_zero24);
  // I/O: one LDG REPEAT per (slot, region); the per-PE field (FU_ then FV_, contiguous) leaves as a V = 1 layout
  for (int slot = 0; slot < 2; ++slot)
    for (int r = 0; r < NREG; ++r) { n = ldg_kernel_compact(prog, L3, r, slot == 0 ? F_S0 : F_S1); add(kc_ldg[slot][r]); }
  static_assert(FV_ == FU_ + WF, "the per-PE field must be contiguous to stage as one run");
  const Lay LPE(1, OUTW);
  n_stg = n_stg_frames(LPE, OUTW);
  for (int k = 0; k < n_stg; ++k) { n = stg_kernel_compact(prog, LPE, FU_, OUTW, k); add(kc_stg[k]); }
#undef add
  return ok;
}

static void smooth_round(int s) { kc_run(kc_sshift[0][s]); kc_run(kc_sblend); kc_run(kc_sshift[1][s]); kc_run(kc_sblend); }
static void smooth(const int *S) { for (int i = 0; S[i]; ++i) smooth_round(S[i]); }
static void window_solve(int box) { kc_run(box); kc_run(kc_norm); kc_run(kc_solve); kc_run(kc_divu); kc_run(kc_divv); }

// R = 3 virtual patching: region r of the 144x144 frame = frame[(r / 3)::3, (r % 3)::3], one pixel per PE.
static void tile_into_txbuf(const uint8_t *frame, int r) {
  uint8_t *img = reinterpret_cast<uint8_t *>(tx_buf);
  const int oy = r / R, ox = r % R;
  for (int py = 0; py < PEW; ++py) {
    const uint8_t *row = frame + (py * R + oy) * N + ox;
    uint8_t *dst = img + py * PEW;
    for (int px = 0; px < PEW; ++px) dst[px] = row[px * R];
  }
}
// V = 1 readback: one DMA byte per PE carries 8 consecutive planes of the per-PE field.
static void untile_pe_bits(uint32_t *val, int k) {
  const uint8_t *img = reinterpret_cast<const uint8_t *>(rx_buf);
  for (int i = 0; i < PEW * PEW; ++i) val[i] |= (uint32_t)img[i] << (8 * k);
}

struct Phases { uint64_t load, kernel, readback, total; };
static bool g_hostops = false;
static uint64_t g_tile_ns = 0, g_unpack_ns = 0;
static void tile_timed(const uint8_t *frame, int r) {
  if (!g_hostops) { tile_into_txbuf(frame, r); return; }
  const uint64_t t = now_ns(); tile_into_txbuf(frame, r); g_tile_ns += now_ns() - t;
}
// The per-unit kernel schedule (157 launches at the stream unit), the order of kernels.hpp's stages c1..f4.
// Pairs: load f1 -> A, f2 -> B. Stream: A <- B on the array, then load the new frame -> B.  The three phases are
// timed separately on the legacy path (load, kernel, readback); main_iob.cpp records the whole sequence as one list.
static void run_unit(const uint8_t *frame_a, const uint8_t *frame_b, bool stream, uint16_t *out, Phases *ph) {
  CONTROL_STAGE(0);
  const uint64_t t0 = now_ns();
  if (stream) kc_run(kc_shift);
  if (frame_a) for (int r = 0; r < NREG; ++r) { tile_timed(frame_a, r); dma_send(); kc_run(kc_ldg[0][r]); }
  if (frame_b) for (int r = 0; r < NREG; ++r) { tile_timed(frame_b, r); dma_send(); kc_run(kc_ldg[1][r]); }
  q_sync_all();
  const uint64_t t1 = now_ns();
  CONTROL_STAGE(1);
  kc_run(kc_edges); kc_run(kc_block);
  // level 2 (3x3 box of the block image, taps 3 PEs apart): presmooth, one LK solve from B unwarped
  kc_run(kc_l2img);
  kc_run(kc_pre2[0]); smooth_round(3); kc_run(kc_pre2[1]);
  kc_run(kc_bwc2); kc_run(kc_cprod[1]); window_solve(kc_box[2]);
  kc_run(kc_cfield2); kc_run(kc_med[1]); smooth(pyr::SCHED2);
  kc_run(kc_hand[1]);
  // level 1 (block image): two LK solves, each after a warp around the per-PE integer shift K1
  for (int i = 0; i < 2; ++i) {
    kc_run(kc_cwarp1); kc_run(kc_cprod[0]); window_solve(kc_box[1]);
    kc_run(kc_cfield1); kc_run(kc_med[0]); smooth(pyr::SCHED1);
  }
  kc_run(kc_hand[0]);
  // fine level: two block-LK iterations on the full-resolution frames around the block shift K (computed once)
  kc_run(kc_kladder); kc_run(kc_kshift[0]); kc_run(kc_kshift[1]);
  for (int it = 0; it < 2; ++it) {
    if (it) smooth(pyr::SCHED0);
    kc_run(kc_split); kc_run(kc_warpy); kc_run(kc_warpx);
    kc_run(kc_lkinit); kc_run(kc_fprod); window_solve(kc_box[0]);
    kc_run(kc_ffield);
  }
  smooth(pyr::SCHED0);
  kc_run(kc_zero24);
  q_sync_all();
  const uint64_t t2 = now_ns();
  CONTROL_STAGE(7);
  static uint32_t pe[PEW * PEW];
  std::memset(pe, 0, sizeof(pe));
  uint64_t tu = 0;
  for (int k = 0; k < n_stg; ++k) {
    kc_run(kc_stg[k]); dma_recv();
    const uint64_t t = g_hostops ? now_ns() : 0; untile_pe_bits(pe, k); if (g_hostops) tu += now_ns() - t;
  }
  const uint64_t ts = g_hostops ? now_ns() : 0;
  for (int i = 0; i < PEW * PEW; ++i) { out[2 * i] = (uint16_t)(pe[i] & 0xFFF); out[2 * i + 1] = (uint16_t)((pe[i] >> pyr::WF) & 0xFFF); }
  if (g_hostops) g_unpack_ns += tu + (now_ns() - ts);
  q_sync_all();
  const uint64_t t3 = now_ns();
  ph->load = t1 - t0; ph->kernel = t2 - t1; ph->readback = t3 - t2; ph->total = t3 - t0;
}

static std::vector<uint8_t> read_file(const std::string &path) {
  std::vector<uint8_t> v;
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return v;
  std::fseek(f, 0, SEEK_END); const long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
  v.resize((size_t)sz);
  if (std::fread(v.data(), 1, (size_t)sz, f) != (size_t)sz) v.clear();
  std::fclose(f);
  return v;
}

static int bench_main(const std::string &bundle, const std::string &out_dir, double seconds, int windows) {
  const char *m = std::getenv("CEREALS_PYRLK_MODE");
  const std::string mode = m && *m ? m : "stream";
  if (mode != "stream" && mode != "pairs") { std::fprintf(stderr, "CEREALS_PYRLK_MODE must be stream or pairs\n"); return 2; }
  const bool stream = mode == "stream";
  g_hostops = std::getenv("CEREALS_PYRLK_HOSTOPS") != nullptr;
  std::filesystem::create_directories(out_dir);
  const std::vector<uint8_t> frames = read_file(bundle + "/frames.u8"), expected = read_file(bundle + "/expected_stream.bin");
  const size_t NPX = (size_t)N * N, NREC = (size_t)PEW * PEW, n_frames = frames.size() / NPX;
  const int n_units = (int)n_frames - 1;
  if (n_units < 1 || frames.size() % NPX || expected.size() != (size_t)n_units * NREC * 4) {
    std::fprintf(stderr, "bundle %s: need frames.u8 and expected_stream.bin for %d units\n", bundle.c_str(), n_units); return 2;
  }
  std::printf("══ CEREALS %s ══\n  bench: %s, %zu frames, %d units, mode %s, %d x %.1f s -> %s\n",
              APP_VERSION, bundle.c_str(), n_frames, n_units, mode.c_str(), windows, seconds, out_dir.c_str());
  if (driver_init() != 0) { std::printf("ERROR: driver_init failed\n"); return 1; }
  q_enable(true);
  if (!build_kernels()) { std::printf("ERROR: kernel cache full (%d/%d words)\n", g_kc_next - KC_BASE, KC_TOP - KC_BASE); return 2; }
  std::printf("  [KC] %d kernels, %d / %d IMEM words; %d readback frames per unit\n", g_kc_n, g_kc_next - KC_BASE, KC_TOP - KC_BASE, n_stg);
  std::vector<uint16_t> out(2 * NREC), ref(2 * NREC);
  auto prime = [&]() {   // stream: the first frame of the cycle -> B, the next unit moves it to A
    for (int r = 0; r < NREG; ++r) { tile_into_txbuf(frames.data(), r); dma_send(); kc_run(kc_ldg[1][r]); }
    q_sync_all();
  };
  auto unit = [&](int u, Phases *ph) {
    const uint8_t *f1 = frames.data() + (size_t)u * NPX;
    run_unit(stream ? nullptr : f1, f1 + NPX, stream, out.data(), ph);
  };
  auto differs = [&](int u) { return std::memcmp(out.data(), expected.data() + (size_t)u * NREC * 4, NREC * 4) != 0; };
  // Verification pass (untimed): every unit against the NumPy expectation and the C reference.
  long long checked_np = 0, checked_c = 0, bad_np = 0, bad_c = 0;
  if (stream) prime();
  for (int u = 0; u < n_units; ++u) {
    Phases ph; unit(u, &ph);
    bad_np += differs(u); checked_np += (long long)(2 * NREC);
    const uint8_t *f1 = frames.data() + (size_t)u * NPX;
    lkpyr_ref::reference_lkpyr<PEW>(f1, f1 + NPX, ref.data());
    bad_c += std::memcmp(out.data(), ref.data(), NREC * 4) != 0; checked_c += (long long)(2 * NREC);
  }
  std::printf("  verification: %d units, %lld values vs NumPy (%lld units differ), %lld vs C reference (%lld differ)\n",
              n_units, checked_np, bad_np, checked_c, bad_c);
  // Timed windows. The verification pass is the warm-up; a stream cycle restarts with an untimed prime().
  struct Sample { int window, example; uint64_t start, end, load, kernel, readback; };
  std::vector<Sample> samples;
  samples.reserve(200000);
  long long bad_w = 0, checked_w = 0;
  g_tile_ns = g_unpack_ns = 0;
  for (int w = 0; w < windows; ++w) {
    const uint64_t w0 = now_ns();
    int u = 0;
    if (stream) prime();
    do {
      Phases ph;
      const uint64_t t = now_ns(); unit(u, &ph); const uint64_t e = now_ns();
      samples.push_back({w, u, t, e, ph.load, ph.kernel, ph.readback});
      bad_w += differs(u); checked_w += (long long)(2 * NREC);
      if (++u == n_units) { u = 0; if (stream) prime(); }
#ifdef CEREALS_HOST_SIM
      if (u == 0) break;   // no wall clock in the simulator: one pass per window
#endif
    } while ((double)(now_ns() - w0) < seconds * 1e9);
  }
  FILE *csv = std::fopen((out_dir + "/timing.csv").c_str(), "w");
  std::fprintf(csv, "window,example,start_ns,encoder_start_ns,encoder_end_ns,end_ns,load_ns,kernel_ns,readback_ns\n");
  for (const auto &s : samples)
    std::fprintf(csv, "%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", s.window, s.example, (unsigned long long)s.start,
                 (unsigned long long)s.start, (unsigned long long)s.end, (unsigned long long)s.end,
                 (unsigned long long)s.load, (unsigned long long)s.kernel, (unsigned long long)s.readback);
  std::fclose(csv);
  const long long mism = bad_np + bad_c + bad_w;
  FILE *j = std::fopen((out_dir + "/correctness.json").c_str(), "w");
  std::fprintf(j, "{\"application\":\"pyrlk\",\"mode\":\"%s\",\"units\":%d,\"checked_values\":%lld,\"checked_values_numpy\":%lld,"
               "\"checked_values_c_reference\":%lld,\"checked_values_windows\":%lld,\"mismatches\":%lld,\"kc_words\":%d,\"kernels\":%d,"
               "\"hostops\":%s,\"tile_ns_total\":%llu,\"unpack_ns_total\":%llu,\"timed_samples\":%zu}\n",
               mode.c_str(), n_units, checked_np + checked_c + checked_w, checked_np, checked_c, checked_w, mism,
               g_kc_next - KC_BASE, g_kc_n, g_hostops ? "true" : "false", (unsigned long long)g_tile_ns,
               (unsigned long long)g_unpack_ns, samples.size());
  std::fclose(j);
  std::printf("══ %s: %zu timed fields, %lld window values checked, %lld mismatching units in all%s\n",
              mism == 0 ? "PASS" : "FAIL", samples.size(), checked_w, mism, g_hostops ? " (hostops timing on)" : "");
  return mism == 0 ? 0 : 4;
}

int main(int argc, char **argv) {
  if (argc == 5 && std::filesystem::is_directory(argv[1]))
    return bench_main(argv[1], argv[2], std::atof(argv[3]), std::atoi(argv[4]));
  if (argc < 4 || (std::string(argv[2]) != "pairs" && std::string(argv[2]) != "stream")) {
    std::fprintf(stderr, "usage: %s <frames.bin> <pairs|stream> <out_dir> [max_units]\n", argv[0]); return 2;
  }
  const std::string frames_path = argv[1], mode = argv[2], out_dir = argv[3];
  const bool stream = mode == "stream";
  std::filesystem::create_directories(out_dir);
  std::vector<uint8_t> frames;
  {
    FILE *f = std::fopen(frames_path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", frames_path.c_str()); return 2; }
    std::fseek(f, 0, SEEK_END); const long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    frames.resize((size_t)sz);
    if (std::fread(frames.data(), 1, (size_t)sz, f) != (size_t)sz) { std::fprintf(stderr, "short read\n"); return 2; }
    std::fclose(f);
  }
  const size_t NPX = (size_t)N * N, n_frames = frames.size() / NPX;
  int n_units = stream ? (int)n_frames - 1 : (int)(n_frames / 2);
  if (argc >= 5) n_units = std::min(n_units, std::atoi(argv[4]));
  std::printf("══ CEREALS %s ══\n  %s: %zu frames of %dx%d, mode %s, %d units -> %s\n",
              APP_VERSION, frames_path.c_str(), n_frames, N, N, mode.c_str(), n_units, out_dir.c_str());
  if (n_units < 1) { std::fprintf(stderr, "no complete unit in %s\n", frames_path.c_str()); return 2; }
  if (driver_init() != 0) { std::printf("ERROR: driver_init failed\n"); return 1; }
  q_enable(true);
  if (!build_kernels()) { std::printf("ERROR: kernel cache full (%d/%d words)\n", g_kc_next - KC_BASE, KC_TOP - KC_BASE); return 2; }
  std::printf("  [KC] %d kernels, %d / %d IMEM words; %d readback frames per unit\n", g_kc_n, g_kc_next - KC_BASE, KC_TOP - KC_BASE, n_stg);

  constexpr size_t NREC = (size_t)PEW * PEW;                // one record per PE: (Fu, Fv)
  std::vector<uint16_t> out_fab(2 * NREC), out_ref(2 * NREC);
  FILE *csv = std::fopen((out_dir + "/timing.csv").c_str(), "w");
  std::fprintf(csv, "unit,load_us,kernel_us,readback_us,total_us,mismatches\n");
  long long total_bad = 0; double sum_total = 0, sum_load = 0, sum_kernel = 0, sum_read = 0;
  uint64_t cyc_first = 0;
  for (int u = 0; u < n_units; ++u) {
    Phases ph;
    const uint8_t *f1 = frames.data() + (stream ? (size_t)u : (size_t)(2 * u)) * NPX, *f2 = f1 + NPX;
    if (stream && u == 0) {   // first frame -> B; the unit moves it to A
      for (int r = 0; r < NREG; ++r) { tile_into_txbuf(f1, r); dma_send(); kc_run(kc_ldg[1][r]); }
      q_sync_all();
    }
#ifdef CEREALS_HOST_SIM
    const uint64_t c0 = sim_cycles();
#endif
    run_unit(stream ? nullptr : f1, f2, stream, out_fab.data(), &ph);
#ifdef CEREALS_HOST_SIM
    if (u == 0) cyc_first = sim_cycles() - c0;
#endif
    lkpyr_ref::reference_lkpyr<PEW>(f1, f2, out_ref.data());
    int bad = 0;
    for (size_t i = 0; i < NREC; ++i) bad += out_fab[2 * i] != out_ref[2 * i] || out_fab[2 * i + 1] != out_ref[2 * i + 1];
    total_bad += bad;
    char name[64]; std::snprintf(name, sizeof(name), "/out_%05d.u8", u);
    FILE *o = std::fopen((out_dir + name).c_str(), "wb"); std::fwrite(out_fab.data(), 2, 2 * NREC, o); std::fclose(o);
    const double us = 1e-3;
    std::fprintf(csv, "%d,%.3f,%.3f,%.3f,%.3f,%d\n", u, ph.load * us, ph.kernel * us, ph.readback * us, ph.total * us, bad);
    sum_total += ph.total * us; sum_load += ph.load * us; sum_kernel += ph.kernel * us; sum_read += ph.readback * us;
    if (bad || u < 3 || u == n_units - 1)
      std::printf("  [%5d] %s vs C reference: %d/%zu mismatches   %.1f us = load %.1f + kernel %.1f + readback %.1f\n",
                  u, stream ? "stream" : "pair", bad, NREC, ph.total * us, ph.load * us, ph.kernel * us, ph.readback * us);
    for (size_t i = 0, shown = 0; bad && i < NREC && shown < 4; ++i)
      if (out_fab[2 * i] != out_ref[2 * i] || out_fab[2 * i + 1] != out_ref[2 * i + 1]) {
        std::printf("      (%zu,%zu) got (%d,%d) want (%d,%d)  [Q.7, +16 px bias]\n", i / PEW, i % PEW,
                    out_fab[2 * i], out_fab[2 * i + 1], out_ref[2 * i], out_ref[2 * i + 1]);
        ++shown;
      }
  }
  std::fclose(csv);
  std::printf("══ %s: %d units, %lld mismatching pixels; mean %.1f us/unit (load %.1f, kernel %.1f, readback %.1f)\n",
              total_bad == 0 ? "PASS — every unit bit-exact vs the C reference" : "FAIL", n_units, total_bad,
              sum_total / n_units, sum_load / n_units, sum_kernel / n_units, sum_read / n_units);
#ifdef CEREALS_HOST_SIM
  std::printf("  HOSTSIM MODEL: first unit %llu micro-cycles (= %.3f ms fabric at 200 MHz)\n",
              (unsigned long long)cyc_first, (double)cyc_first / 200000.0);
#endif
  FILE *s = std::fopen((out_dir + "/summary.txt").c_str(), "w");
  std::fprintf(s, "app=%s\nN=%d\nmode=%s\nunits=%d\nmismatches=%lld\nmean_total_us=%.3f\nmean_load_us=%.3f\nmean_kernel_us=%.3f\nmean_readback_us=%.3f\nhostsim_cycles_first_unit=%llu\nkc_words=%d\n",
               APP_VERSION, N, mode.c_str(), n_units, total_bad, sum_total / n_units, sum_load / n_units,
               sum_kernel / n_units, sum_read / n_units, (unsigned long long)cyc_first, g_kc_next - KC_BASE);
  std::fclose(s);
  return total_bad == 0 ? 0 : 4;
}
