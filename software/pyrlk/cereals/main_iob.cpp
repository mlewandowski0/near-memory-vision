// main_iob.cpp — the measured lkpyr runner: pyramidal Lucas-Kanade optical flow on the io-boost I/O path of the
// iob60 / cereals-v1 image (60 x 60 PEs, 180 x 180 frames, -DCEREALS_PPA=10) or of the iob3 image (48 x 48, 144 x 144,
// -DCEREALS_PPA=8, the regression).  Ported from cereals-io-boost examples/optical_flow/main_iob.cpp (explore/io-boost,
// 2026-10-22) to the single-BRAM fork, 24 Oct 2026; the kernels are the iob3 rewrite (lk_rewrite.hpp).
//
// Files.  main.cpp holds the program: the kernel cache (build_kernels), the per-unit kernel schedule (run_unit) and a
// standalone legacy-path runner; kernels.hpp / lk_kernels.hpp / lk_rewrite.hpp generate the kernels.  The references
// are in ../reference/: lkpyr_reference.hpp (the bit-exact C++ reference, lkpyr_ref::reference_lkpyr, which this
// runner calls on every unit) and reference.py (the independent NumPy specification, which writes the expectation
// files).  This file includes main.cpp (its main() renamed) and replaces the legacy I/O by one command list per unit.
// Read README.md first, then main.cpp's run_unit, then this file from "the timed unit".
//
// One unit = one output: a frame pair (A, B) in, the W x W per-PE flow field out (two 12-bit Q.7 values per PE,
// u = Fu / 128 - 16 px).  Stream mode (the measured one): unit u = frames (u, u + 1); the array keeps the previous
// frame, so a unit moves B into A on the array (kc_shift) and loads only the new frame.  Pairs mode loads both.
//
// The list is not hand-written: main.cpp's run_unit is replayed once with kc_run / dma_send / dma_recv recorded
// (lkrec below), and each (dma_send, LDG kernel) pair becomes FETCH.CHIP + LAUNCH, each other kernel a LAUNCH and each
// dma_recv a dense UNLOAD.DRAM, so the list carries the legacy unit's exact kernel sequence.  FETCH.CHIP of polyphase
// region r: base (r / 3) * N + r % 3, row stride 3N, SX 3 (12-pixel beats on iob60, 8 on io-boost: 5 or 6 beats per
// row, no row wrap), waiting for the whole frame (the watermark).
//
// THE TIMED UNIT (run_unit_iob; both modes): the unit's input frame(s) are already in iob::tx_buffer() (placed before
// the timer, as a sensor writing frames to DRAM would); timed: rx_arm, ONE store DMA of the raw frame(s) into the URAM
// store, ONE command list (kc_shift, 9 x FETCH.CHIP + LDG kernel, the 144 compute launches (zero24 included), 3 x STG kernel + dense
// UNLOAD.DRAM, END), ONE S2MM receive of the 3 x W*W readback bytes, the store-DMA wait, then the host unpack into
// (Fu, Fv) uint16 records.  No q_sync between phases: the frame FIFO, the capture interlock and the list's own
// queues order it.  Outside the timed unit: placing the frame in the TX buffer (a copy when the clip does not fit),
// the output check, the bookkeeping, and the untimed prime at the start of every pass over the clip.
//
// Store layout (bytes): frames at a 32-byte pitch P = roundup(N*N, 32) (20,736 at 144; 32,416 at 180): the
// unit's new frame at [0, P) (pairs: frame A, then frame B at P); lists at 256 KB (stream), 264 KB (pairs),
// 272 KB (prime: the first frame of a stream cycle -> B). TX buffer: lists staged at 0 during init; frames
// from 64 KB at pitch P, all resident when they fit, otherwise each unit's frames are copied to 64 KB before
// its timer starts. The store DMA moves whole pitches (32-byte rule); the bytes past a frame are never read.
// Host side ("final2", cereals-benchmarks 1318bf3): no RX fill (rx_arm), one store DMA per unit, NEON
// unpack on aarch64. The transport's lite barriers / lean DMA register writes are the build switches
// CEREALS_LITE_BARRIERS / CEREALS_DMA_LEAN of linux_xilinx_compat.cpp (Makefile board60).
//
// Modes:
//   optical_flow_iob <frames.bin> <pairs|stream> <out_dir> [max_units]        file mode (file_iob)
//       Every unit timed once and checked against the C reference; out_dir/out_NNNNN.u8 (W*W records of two
//       little-endian uint16 Fu, Fv), timing.csv, summary.txt.  For reference.py check and accuracy.py.
//   optical_flow_iob <bundle_dir> <out_dir> <seconds> <windows>              bench mode (bench_iob; the board windows)
//       bundle_dir: frames.u8 + expected_stream.bin (reference.py stream).  CEREALS_PYRLK_MODE=stream (default) |
//       pairs.  Untimed verification pass (every unit against NumPy and the C reference), then `windows` timed
//       windows cycling over the units for `seconds` each, every output compared after its end time stamp.
//       timing.csv keeps main.cpp's columns: load_ns = 0 (the store DMA overlaps the list), kernel_ns = rx_arm ..
//       store_wait (store DMA + list + output DMA), readback_ns = host unpack; correctness.json.  The host simulator
//       runs one pass per window.
// CEREALS_PYRLK_EMIT=<dir> (host simulator) writes the kernel cache and the stream list's launch order for the
// cycle model (cycles.py).
//
// Build: `make -C software/pyrlk/cereals sim60` (host simulator, -DCEREALS_IOB60 -DCEREALS_PPA=10) or `sim48`;
// KV260: `make -C software/pyrlk/cereals board60` on the board (the flags of the board sessions).
//   The board needs the iob60 image and the module loaded with rx_bytes >= 3 * W * W + 1024 and
//   tx_bytes >= 16384 + 65536 + 2 * P.
#include "driver.h"
#include "../../../hardware/fpga/linux/io_boost.hpp"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

// ---- record mode: main.cpp's kc_run / dma_send / dma_recv go through these hooks ----
// While `on`, the calls are recorded instead of executed (install_lists replays run_unit once per mode); otherwise
// they pass through to the driver (main.cpp's own code paths, unused by this runner's timed unit).
namespace lkrec {
enum Op { RUN, SEND, RECV };
struct Ev { Op op; int id; };
static bool on = false;
static std::vector<Ev> trace;
inline void kc_run(int id) { if (on) trace.push_back({RUN, id}); else cereals::kc_run(id); }
inline void dma_send() { if (on) trace.push_back({SEND, -1}); else cereals::dma_send(); }
inline void dma_recv() { if (on) trace.push_back({RECV, -1}); else cereals::dma_recv(); }
}  // namespace lkrec
#define kc_run(id) lkrec::kc_run(id)
#define dma_send() lkrec::dma_send()
#define dma_recv() lkrec::dma_recv()
#define main pyrlk_legacy_main
#include "main.cpp"
#undef main
#undef kc_run
#undef dma_send
#undef dma_recv

namespace {

constexpr uint32_t kFrameBytes = N * N;                    // 20,736 (144) or 32,400 (180)
constexpr uint32_t kFramePitch = (kFrameBytes + 31) / 32 * 32;   // 20,736 or 32,416: whole 32-byte store words
constexpr uint32_t kStoreImg = 0;                          // frame k of a unit at kStoreImg + k * kFramePitch
constexpr uint32_t kStoreLists = 256 * 1024, kListSlot = 8 * 1024;
enum ListId { L_STREAM = 0, L_PAIRS = 1, L_PRIME = 2, L_COUNT };
constexpr uint32_t list_word(ListId l) { return (kStoreLists + l * kListSlot) / 32; }
constexpr uint32_t kTxLists = 0, kTxFrames = 64 * 1024;
constexpr uint32_t kOutBytes = 3 * PEW * PEW;               // three dense W x W unloads
constexpr uint32_t kRxArm = kOutBytes + 1024;
static_assert(kFramePitch % 32 == 0 && kOutBytes % 16 == 0 && kRxArm % 16 == 0, "DMA alignment");
static_assert(PEW % 12 == 0 || PEW == 48, "whole fetch beats per row");
static_assert(2 * kFramePitch <= kStoreLists, "frames below the lists");
static_assert(pyr::OUTW == 24, "the field leaves as three 8-plane readback frames");

// FETCH of R = 3 polyphase region r (frame[(r / 3)::3, (r % 3)::3]) of the frame at store byte `img`;
// it waits until the whole frame is in the store.
iob::Cmd fetch_region(uint32_t img, int r) {
  return iob::fetch(img + (r / R) * N + r % R, R * N, R, 0, 0, 0, img + kFrameBytes);
}
iob::Cmd launch_kernel(int id) { return iob::launch(g_kc[id].off, g_kc[id].off + g_kc[id].len); }

struct ListStats { int fetch = 0, launch = 0, unload = 0, total = 0; };
ListStats stats(const std::vector<iob::Cmd> &cmds) {
  ListStats s;
  for (const auto &c : cmds) {
    const unsigned op = unsigned(c.lo & 15);
    s.fetch += op == 1; s.launch += op == 2; s.unload += op == 3; ++s.total;
  }
  return s;
}

// Translate a recorded run_unit into a command list. The k-th dma_send is region k % 9 of the unit's
// (k / 9)-th frame; the kernel recorded next must be that region's LDG kernel.
bool list_from_trace(const std::vector<lkrec::Ev> &t, std::vector<iob::Cmd> *cmds) {
  int sends = 0, recvs = 0;
  const int n_recv = (int)std::count_if(t.begin(), t.end(), [](const lkrec::Ev &e) { return e.op == lkrec::RECV; });
  bool fetch_next = false;
  for (const auto &e : t) {
    if (e.op == lkrec::SEND) { if (fetch_next) return false; fetch_next = true; continue; }
    if (e.op == lkrec::RECV) { cmds->push_back(iob::unload(false, ++recvs == n_recv)); continue; }
    if (fetch_next) {
      const int r = sends % NREG, frame = sends / NREG;
      if (e.id != kc_ldg[0][r] && e.id != kc_ldg[1][r]) return false;
      cmds->push_back(fetch_region(kStoreImg + frame * kFramePitch, r));
      ++sends; fetch_next = false;
    }
    cmds->push_back(launch_kernel(e.id));
  }
  cmds->push_back(iob::end());
  return !fetch_next && sends % NREG == 0 && n_recv == n_stg;
}

// ══ setup (untimed, once): the lists into the store ══════════════════════════════════════════════════════════════
// Build the three lists and load them into the store (untimed, once).
bool install_lists() {
  std::vector<iob::Cmd> lists[L_COUNT];
  std::vector<uint8_t> dummy(kFrameBytes, 0);   // run_unit reads only N x N bytes
  std::vector<uint16_t> sink(2 * PEW * PEW);
  for (int pairs = 0; pairs < 2; ++pairs) {
    Phases ph;
    lkrec::trace.clear(); lkrec::on = true;
    run_unit(pairs ? dummy.data() : nullptr, dummy.data(), !pairs, sink.data(), &ph);
    lkrec::on = false;
    if (!list_from_trace(lkrec::trace, &lists[pairs ? L_PAIRS : L_STREAM])) {
      std::printf("ERROR: unexpected run_unit trace (%zu events)\n", lkrec::trace.size()); return false;
    }
  }
  for (int r = 0; r < NREG; ++r) {   // prime: the first frame of a stream cycle -> B
    lists[L_PRIME].push_back(fetch_region(kStoreImg, r));
    lists[L_PRIME].push_back(launch_kernel(kc_ldg[1][r]));
  }
  lists[L_PRIME].push_back(iob::end());
  if (const char *dir = std::getenv("CEREALS_PYRLK_EMIT")) {   // cycle-model inputs (cycles.py)
    std::filesystem::create_directories(dir);
    FILE *k = std::fopen((std::string(dir) + "/kernels.txt").c_str(), "w");
    for (size_t i = 0; i < g_kc_dump.size(); ++i) {
      std::fprintf(k, "%zu %s %u %zu", i, g_kc_dump[i].first.c_str(), (unsigned)g_kc[i].off, g_kc_dump[i].second.size());
      for (uint32_t w : g_kc_dump[i].second) std::fprintf(k, " %08x", w);
      std::fprintf(k, "\n");
    }
    std::fclose(k);
    for (int l = 0; l < 2; ++l) {
      FILE *f = std::fopen((std::string(dir) + (l ? "/pairs_list.txt" : "/stream_list.txt")).c_str(), "w");
      for (const auto &c : lists[l ? L_PAIRS : L_STREAM]) {
        const unsigned op = unsigned(c.lo & 15);
        if (op == 2) {
          const unsigned start = unsigned((c.lo >> 4) & 0x1FFF);
          int id = -1;
          for (int i = 0; i < g_kc_n; ++i) if (g_kc[i].off == start) id = i;
          std::fprintf(f, "LAUNCH %d\n", id);
        } else std::fprintf(f, "%s\n", op == 1 ? "FETCH" : op == 3 ? "UNLOAD" : op == 15 ? "END" : "OTHER");
      }
      std::fclose(f);
    }
  }
  static const char *names[L_COUNT] = {"stream", "pairs", "prime"};
  for (int l = 0; l < L_COUNT; ++l) {
    const std::vector<uint8_t> bytes = iob::list_bytes(lists[l]);
    if (bytes.size() > kListSlot) { std::printf("ERROR: %s list is %zu bytes\n", names[l], bytes.size()); return false; }
    std::memcpy(iob::tx_buffer() + kTxLists, bytes.data(), bytes.size());
    iob::store_load(kStoreLists + l * kListSlot, kTxLists, (uint32_t)bytes.size());
    iob::store_wait();
    const ListStats s = stats(lists[l]);
    std::printf("  [IOB] %-6s list @ store %u: %d commands (%d FETCH, %d LAUNCH, %d UNLOAD, 1 END), %zu bytes\n",
                names[l], kStoreLists + l * kListSlot, s.total, s.fetch, s.launch, s.unload, bytes.size());
  }
  return true;
}

// Input frames in the TX buffer at pitch kFramePitch, placed outside the timed interval.
class TxFrames {
 public:
  TxFrames(const uint8_t *frames, size_t n) : f_(frames) {
    resident_ = (uint64_t)kTxFrames + (uint64_t)n * kFramePitch <= iob::tx_bytes();
    if (resident_) for (size_t k = 0; k < n; ++k) put(k, k);
  }
  bool fits() const { return kTxFrames + 2 * kFramePitch <= iob::tx_bytes(); }
  bool resident() const { return resident_; }
  // Frames [first, first + count) contiguous (pitch kFramePitch) in the TX buffer; returns their offset.
  uint32_t place(size_t first, size_t count) {
    if (resident_) return kTxFrames + (uint32_t)(first * kFramePitch);
    for (size_t k = 0; k < count; ++k) put(k, first + k);
    return kTxFrames;
  }
 private:
  void put(size_t slot, size_t frame) {
    uint8_t *d = iob::tx_buffer() + kTxFrames + slot * kFramePitch;
    std::memcpy(d, f_ + frame * kFrameBytes, kFrameBytes);
    std::memset(d + kFrameBytes, 0, kFramePitch - kFrameBytes);
  }
  const uint8_t *f_;
  bool resident_ = false;
};

// ══ the timed unit ══════════════════════════════════════════════════════════════════════════════════════════════
// 3 readback frames (byte k of PE i at rx[k * W*W + i]) -> (Fu, Fv) = 12-bit fields of the 24-bit value:
// Fu = b0 | (b1 & 15) << 8, Fv = b1 >> 4 | b2 << 4. NEON on aarch64 (16 PEs per step; W*W is a multiple of 16).
inline void unpack_field(const uint8_t *rx, uint16_t *out) {
  const uint8_t *b0 = rx, *b1 = rx + PEW * PEW, *b2 = rx + 2 * PEW * PEW;
  int i = 0;
#if defined(__aarch64__)
  static_assert((PEW * PEW) % 16 == 0, "whole NEON steps");
  const uint8x16_t lo4 = vdupq_n_u8(15);
  for (; i + 16 <= PEW * PEW; i += 16) {
    const uint8x16_t v0 = vld1q_u8(b0 + i), v1 = vld1q_u8(b1 + i), v2 = vld1q_u8(b2 + i);
    const uint8x16_t uh = vandq_u8(v1, lo4), vl = vshrq_n_u8(v1, 4);
    uint16x8x2_t a, b;
    a.val[0] = vorrq_u16(vmovl_u8(vget_low_u8(v0)), vshlq_n_u16(vmovl_u8(vget_low_u8(uh)), 8));
    a.val[1] = vorrq_u16(vmovl_u8(vget_low_u8(vl)), vshlq_n_u16(vmovl_u8(vget_low_u8(v2)), 4));
    b.val[0] = vorrq_u16(vmovl_u8(vget_high_u8(v0)), vshlq_n_u16(vmovl_u8(vget_high_u8(uh)), 8));
    b.val[1] = vorrq_u16(vmovl_u8(vget_high_u8(vl)), vshlq_n_u16(vmovl_u8(vget_high_u8(v2)), 4));
    vst2q_u16(out + 2 * i, a);
    vst2q_u16(out + 2 * i + 16, b);
  }
#endif
  for (; i < PEW * PEW; ++i) {
    out[2 * i] = uint16_t(b0[i] | (b1[i] & 15u) << 8);
    out[2 * i + 1] = uint16_t(b1[i] >> 4 | uint32_t(b2[i]) << 4);
  }
}

struct IobPhases { uint64_t device, unpack; uint32_t bytes; };
// THE TIMED UNIT: inputs already at tx_off; one store DMA, one list, one receive, host unpack.
inline void run_unit_iob(ListId list, uint32_t tx_off, uint32_t in_bytes, uint16_t *out, IobPhases *ph) {
  const uint64_t t0 = now_ns();
  iob::rx_arm(kRxArm);
  iob::store_load(kStoreImg, tx_off, in_bytes);
  iob::list_start(list_word(list));
  iob::list_wait();
  ph->bytes = iob::rx_wait();
  iob::store_wait();
  const uint64_t t1 = now_ns();
  unpack_field(iob::rx_buffer(), out);
  ph->device = t1 - t0; ph->unpack = now_ns() - t1;
}

// ══ untimed helpers and the two modes ══════════════════════════════════════════════════════════════════════════
// Untimed: the first frame of a stream cycle into B.
void prime_iob(TxFrames &tx, size_t frame) {
  const uint32_t off = tx.place(frame, 1);
  iob::store_load(kStoreImg, off, kFramePitch);
  iob::list_start(list_word(L_PRIME));
  iob::list_wait();
  iob::store_wait();
}

struct StoreMode {   // store mode on for the program's lifetime; legacy input path restored at exit
  StoreMode() { iob::enable_store_mode(true); }
  ~StoreMode() { iob::enable_store_mode(false); }
};

bool init_iob() {
  if (driver_init() != 0) { std::printf("ERROR: driver_init failed\n"); return false; }
  if (!iob::available()) { std::printf("ERROR: image has no io-boost subsystem\n"); return false; }
  if (iob::rx_bytes() < kRxArm) { std::printf("ERROR: RX buffer %u bytes < %u\n", iob::rx_bytes(), kRxArm); return false; }
  q_enable(true);
  if (!build_kernels()) { std::printf("ERROR: kernel cache full (%d/%d words)\n", g_kc_next - KC_BASE, KC_TOP - KC_BASE); return false; }
  if (n_stg != 3) { std::printf("ERROR: %d readback frames, expected 3\n", n_stg); return false; }
  std::printf("  [KC] %d kernels, %d / %d IMEM words; TX %u bytes, RX %u bytes\n", g_kc_n, g_kc_next - KC_BASE,
              KC_TOP - KC_BASE, iob::tx_bytes(), iob::rx_bytes());
  return true;
}

int bench_iob(const std::string &bundle, const std::string &out_dir, double seconds, int windows) {
  const char *m = std::getenv("CEREALS_PYRLK_MODE");
  const std::string mode = m && *m ? m : "stream";
  if (mode != "stream" && mode != "pairs") { std::fprintf(stderr, "CEREALS_PYRLK_MODE must be stream or pairs\n"); return 2; }
  const bool stream = mode == "stream";
  std::filesystem::create_directories(out_dir);
  const std::vector<uint8_t> frames = read_file(bundle + "/frames.u8"), expected = read_file(bundle + "/expected_stream.bin");
  const size_t NPX = (size_t)N * N, NREC = (size_t)PEW * PEW, n_frames = frames.size() / NPX;
  const int n_units = (int)n_frames - 1;
  if (n_units < 1 || frames.size() % NPX || expected.size() != (size_t)n_units * NREC * 4) {
    std::fprintf(stderr, "bundle %s: need frames.u8 and expected_stream.bin for %d units\n", bundle.c_str(), n_units); return 2;
  }
  std::printf("══ CEREALS %s [io-boost] ══\n  bench: %s, %zu frames, %d units, mode %s, %d x %.1f s -> %s\n",
              APP_VERSION, bundle.c_str(), n_frames, n_units, mode.c_str(), windows, seconds, out_dir.c_str());
  if (!init_iob()) return 1;
  StoreMode store_mode;
  if (!install_lists()) return 2;
  TxFrames tx(frames.data(), n_frames);
  if (!tx.fits()) { std::printf("ERROR: TX buffer too small\n"); return 2; }
  std::printf("  [IOB] input frames %s\n", tx.resident() ? "resident in the TX buffer" : "copied to the TX buffer before each unit");
  // ---- setup (untimed) ----
  std::vector<uint16_t> out(2 * NREC), ref(2 * NREC);
  long long bad_bytes = 0;
  // Unit u = frames (u, u+1): stream loads frame u+1 (u's A is already on the array), pairs both.
  auto place = [&](int u) { return tx.place(stream ? u + 1 : u, stream ? 1 : 2); };   // untimed
  auto unit = [&](uint32_t off, IobPhases *ph) {
    run_unit_iob(stream ? L_STREAM : L_PAIRS, off, (stream ? 1 : 2) * kFramePitch, out.data(), ph);
  };
  auto after = [&](const IobPhases &ph) { bad_bytes += ph.bytes != kOutBytes; };
  auto differs = [&](int u) { return std::memcmp(out.data(), expected.data() + (size_t)u * NREC * 4, NREC * 4) != 0; };
  // ---- verification pass (untimed; also the warm-up): every unit against NumPy and the C reference ----
  long long checked_np = 0, checked_c = 0, bad_np = 0, bad_c = 0;
  if (stream) prime_iob(tx, 0);
  for (int u = 0; u < n_units; ++u) {
    IobPhases ph; unit(place(u), &ph); after(ph);
    bad_np += differs(u); checked_np += (long long)(2 * NREC);
    const uint8_t *f1 = frames.data() + (size_t)u * NPX;
    lkpyr_ref::reference_lkpyr<PEW>(f1, f1 + NPX, ref.data());
    bad_c += std::memcmp(out.data(), ref.data(), NREC * 4) != 0; checked_c += (long long)(2 * NREC);
  }
  std::printf("  verification: %d units, %lld values vs NumPy (%lld units differ), %lld vs C reference (%lld differ)\n",
              n_units, checked_np, bad_np, checked_c, bad_c);
  // ---- timed windows: [t, e] is the timed unit; placing the frame, the check and the prime are outside ----
  struct Sample { int window, example; uint64_t start, end, device, unpack; };
  std::vector<Sample> samples;
  samples.reserve(200000);
  long long bad_w = 0, checked_w = 0;
  for (int w = 0; w < windows; ++w) {
    const uint64_t w0 = now_ns();
    int u = 0;
    if (stream) prime_iob(tx, 0);
    do {
      IobPhases ph;
      const uint32_t off = place(u);   // a copy only when the clip is not resident; outside [t, e]
      const uint64_t t = now_ns(); unit(off, &ph); const uint64_t e = now_ns();
      samples.push_back({w, u, t, e, ph.device, ph.unpack});
      after(ph);
      bad_w += differs(u); checked_w += (long long)(2 * NREC);
      if (++u == n_units) { u = 0; if (stream) prime_iob(tx, 0); }
#ifdef CEREALS_HOST_SIM
      if (u == 0) break;   // no wall clock in the simulator: one pass per window
#endif
    } while ((double)(now_ns() - w0) < seconds * 1e9);
  }
  // ---- outputs (untimed) ----
  FILE *csv = std::fopen((out_dir + "/timing.csv").c_str(), "w");
  std::fprintf(csv, "window,example,start_ns,encoder_start_ns,encoder_end_ns,end_ns,load_ns,kernel_ns,readback_ns\n");
  for (const auto &s : samples)
    std::fprintf(csv, "%d,%d,%llu,%llu,%llu,%llu,0,%llu,%llu\n", s.window, s.example, (unsigned long long)s.start,
                 (unsigned long long)s.start, (unsigned long long)s.end, (unsigned long long)s.end,
                 (unsigned long long)s.device, (unsigned long long)s.unpack);
  std::fclose(csv);
  const long long mism = bad_np + bad_c + bad_w + bad_bytes;
  FILE *j = std::fopen((out_dir + "/correctness.json").c_str(), "w");
  std::fprintf(j, "{\"application\":\"pyrlk\",\"io_path\":\"io-boost\",\"mode\":\"%s\",\"units\":%d,\"checked_values\":%lld,"
               "\"checked_values_numpy\":%lld,\"checked_values_c_reference\":%lld,\"checked_values_windows\":%lld,"
               "\"mismatches\":%lld,\"bad_output_lengths\":%lld,\"kc_words\":%d,\"kernels\":%d,\"timed_samples\":%zu}\n",
               mode.c_str(), n_units, checked_np + checked_c + checked_w, checked_np, checked_c, checked_w, mism,
               bad_bytes, g_kc_next - KC_BASE, g_kc_n, samples.size());
  std::fclose(j);
  std::printf("══ %s: %zu timed fields, %lld window values checked, %lld mismatching units/receives in all\n",
              mism == 0 ? "PASS" : "FAIL", samples.size(), checked_w, mism);
  return mism == 0 ? 0 : 4;
}

int file_iob(const std::string &frames_path, bool stream, const std::string &out_dir, int max_units) {
  std::filesystem::create_directories(out_dir);
  const std::vector<uint8_t> frames = read_file(frames_path);
  const size_t NPX = (size_t)N * N, NREC = (size_t)PEW * PEW, n_frames = frames.size() / NPX;
  int n_units = stream ? (int)n_frames - 1 : (int)(n_frames / 2);
  if (max_units >= 0) n_units = std::min(n_units, max_units);
  std::printf("══ CEREALS %s [io-boost] ══\n  %s: %zu frames of %dx%d, mode %s, %d units -> %s\n",
              APP_VERSION, frames_path.c_str(), n_frames, N, N, stream ? "stream" : "pairs", n_units, out_dir.c_str());
  if (n_units < 1) { std::fprintf(stderr, "no complete unit in %s\n", frames_path.c_str()); return 2; }
  if (!init_iob()) return 1;
  StoreMode store_mode;
  if (!install_lists()) return 2;
  TxFrames tx(frames.data(), n_frames);
  if (!tx.fits()) { std::printf("ERROR: TX buffer too small\n"); return 2; }
  std::vector<uint16_t> out_fab(2 * NREC), out_ref(2 * NREC);
  FILE *csv = std::fopen((out_dir + "/timing.csv").c_str(), "w");
  std::fprintf(csv, "unit,device_us,unpack_us,total_us,out_bytes,mismatches\n");
  // Per unit: place the frame(s) (untimed), the timed unit, then the check against the C reference and the output
  // file (untimed).
  long long total_bad = 0; double sum_dev = 0, sum_unp = 0;
  uint64_t cyc_first = 0;
  for (int u = 0; u < n_units; ++u) {
    const size_t a = stream ? (size_t)u : (size_t)(2 * u);
    const uint8_t *f1 = frames.data() + a * NPX, *f2 = f1 + NPX;
    if (stream && u == 0) prime_iob(tx, 0);
    const uint32_t off = tx.place(stream ? a + 1 : a, stream ? 1 : 2);
#ifdef CEREALS_HOST_SIM
    const uint64_t c0 = sim_cycles();
#endif
    IobPhases ph;
    run_unit_iob(stream ? L_STREAM : L_PAIRS, off, (stream ? 1 : 2) * kFramePitch, out_fab.data(), &ph);
#ifdef CEREALS_HOST_SIM
    if (u == 0) cyc_first = sim_cycles() - c0;
#endif
    lkpyr_ref::reference_lkpyr<PEW>(f1, f2, out_ref.data());
    int bad = ph.bytes != kOutBytes ? (int)NREC : 0;
    for (size_t i = 0; !bad && i < NREC; ++i) bad += out_fab[2 * i] != out_ref[2 * i] || out_fab[2 * i + 1] != out_ref[2 * i + 1];
    total_bad += bad;
    char name[64]; std::snprintf(name, sizeof(name), "/out_%05d.u8", u);
    FILE *o = std::fopen((out_dir + name).c_str(), "wb"); std::fwrite(out_fab.data(), 2, 2 * NREC, o); std::fclose(o);
    const double us = 1e-3;
    std::fprintf(csv, "%d,%.3f,%.3f,%.3f,%u,%d\n", u, ph.device * us, ph.unpack * us, (ph.device + ph.unpack) * us, ph.bytes, bad);
    sum_dev += ph.device * us; sum_unp += ph.unpack * us;
    if (bad || u < 3 || u == n_units - 1)
      std::printf("  [%5d] %s vs C reference: %d/%zu mismatches, %u output bytes   %.1f us = device %.1f + unpack %.1f\n",
                  u, stream ? "stream" : "pair", bad, NREC, ph.bytes, (ph.device + ph.unpack) * us, ph.device * us, ph.unpack * us);
  }
  std::fclose(csv);
  std::printf("══ %s: %d units, %lld mismatching pixels; mean %.1f us/unit (device %.1f, unpack %.1f)\n",
              total_bad == 0 ? "PASS — every unit bit-exact vs the C reference" : "FAIL", n_units, total_bad,
              (sum_dev + sum_unp) / n_units, sum_dev / n_units, sum_unp / n_units);
#ifdef CEREALS_HOST_SIM
  std::printf("  HOSTSIM MODEL: first unit %llu micro-cycles (= %.3f ms fabric at 200 MHz)\n",
              (unsigned long long)cyc_first, (double)cyc_first / 200000.0);
#endif
  FILE *s = std::fopen((out_dir + "/summary.txt").c_str(), "w");
  std::fprintf(s, "app=%s\nio_path=io-boost\nN=%d\nmode=%s\nunits=%d\nmismatches=%lld\nmean_total_us=%.3f\nmean_device_us=%.3f\n"
               "mean_unpack_us=%.3f\nhostsim_cycles_first_unit=%llu\nkc_words=%d\n",
               APP_VERSION, N, stream ? "stream" : "pairs", n_units, total_bad, (sum_dev + sum_unp) / n_units,
               sum_dev / n_units, sum_unp / n_units, (unsigned long long)cyc_first, g_kc_next - KC_BASE);
  std::fclose(s);
  return total_bad == 0 ? 0 : 4;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 5 && std::filesystem::is_directory(argv[1]))
    return bench_iob(argv[1], argv[2], std::atof(argv[3]), std::atoi(argv[4]));
  if (argc < 4 || (std::string(argv[2]) != "pairs" && std::string(argv[2]) != "stream")) {
    std::fprintf(stderr, "usage: %s <frames.bin> <pairs|stream> <out_dir> [max_units]\n"
                         "       %s <bundle_dir> <out_dir> <seconds> <windows>\n", argv[0], argv[0]);
    return 2;
  }
  return file_iob(argv[1], std::string(argv[2]) == "stream", argv[3], argc >= 5 ? std::atoi(argv[4]) : -1);
}
