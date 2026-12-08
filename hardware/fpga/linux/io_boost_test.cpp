// iob60 smoke test and microbenchmark (single-BRAM fork, branch iob60; private, never pushed).
//
// The io-boost smoke test (cereals-io-boost hardware/fpga/linux/io_boost_test.cpp, 48 x 48, 8-pixel fetch beats)
// ported to the iob60 image: the array side W comes from driver.h (-DCEREALS_PPA=10 gives 60 x 60), the fetch
// engine moves 12-pixel beats with SX 1..4, and the BUILD / REMOVED_OP registers describe the image.
//
// Checked byte for byte against values computed on the CPU:
//   * BUILD: an iob60 image of side W with 12-byte beats; its frame-slot count and removed words are printed;
//   * a removed word (PATCH.E, when BUILD says it is absent) retires as a NOP: REMOVED_OP holds its PC, the
//     instruction after it still runs, and a write clears the register;
//   * one raw 3W x 3W frame is DMA'd into the URAM store (one MM2S), and a command list fetches 14 sub-images
//     from it: the nine stride-3 polyphase images (SX 3), a crop (SX 1), a stride-2 image (SX 2), a stride-4
//     image with row and column wrap (SX 4, MR, MCW), SX 7 (acts as 4) and SX 0 (acts as 1) with a one-row,
//     one-beat period. Each FETCH waits only for the bytes it reads (its watermark). Every image is LDG'd into
//     its own planes, STG'd back and unloaded densely; three windowed unloads and one sparse unload (bit 7 of
//     image 0) follow, all in one S2MM transfer;
//   * REMOVED_OP stays clear and FETCH_FRAMES counts every fetch.
// Timed: the list per frame (store DMA + list + output, input already in DMA memory), an input-only list (nine
// FETCH + LDG), an output-only list (nine STG + dense unload), store DMA bandwidth, and an empty-list round
// trip. FETCH_CYCLES is reported per fetched frame (RTL simulation: 305 cycles for a 60 x 60 SX 3 frame).
//
//   io_boost_test [iterations]
#include "driver.h"
#include "encoding.h"
#include "io_boost.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <fstream>
#include <string>
#include <vector>

using namespace cereals;
using Clock = std::chrono::steady_clock;
static double us_since(Clock::time_point t) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}

namespace {
constexpr unsigned W = PE_SIZE;            // array side (pixels)
constexpr unsigned NPX = W * W;            // pixels per LDG frame
constexpr unsigned B = 12;                 // iob60 fetch beat (pixels)
constexpr unsigned P = 3 * W;              // raw frame pitch: 3W x 3W
constexpr unsigned RAW = P * P;
constexpr uint32_t round_up(uint32_t x, uint32_t a) { return (x + a - 1) / a * a; }
constexpr uint32_t RAW_DMA = round_up(RAW, 32);       // store_load wants whole 32-byte words
constexpr uint32_t FRAME_STRIDE = round_up(RAW, 4096);
static_assert(W % B == 0 && W <= 60, "iob60 geometry: whole 12-pixel beats, 6-bit row fields");

struct Region { const char *what; uint32_t base, stride; unsigned sx, rows, mr, mcw; };

// The fetch engine's address map (fetch_engine.sv): out[r][B*w + j] = store[base + (r mod MR)*stride +
// (w mod MCW)*B*SX + j*SX]; SX 0 acts as 1 and 5..7 as 4, MR 0 never wraps, MCW 0 is a whole row.
uint32_t src_addr(const Region &g, unsigned r, unsigned x) {
  const unsigned sx = g.sx == 0 ? 1 : g.sx > 4 ? 4 : g.sx;
  const unsigned mr = g.mr ? g.mr : 64, mcw = g.mcw ? g.mcw : W / B;
  return g.base + (r % mr) * g.stride + ((x / B) % mcw) * B * sx + (x % B) * sx;
}
uint32_t need_of(const Region &g) {           // watermark: one past the last byte the fetch reads
  uint32_t m = 0;
  for (unsigned r = 0; r < W; ++r)
    for (unsigned x = 0; x < W; ++x) m = std::max(m, src_addr(g, r, x));
  return m + 1;
}

std::vector<Region> regions() {
  std::vector<Region> g;
  static const char *poly[9] = {"poly00", "poly01", "poly02", "poly10", "poly11", "poly12", "poly20", "poly21", "poly22"};
  for (unsigned r = 0; r < 9; ++r) g.push_back({poly[r], (r / 3) * P + r % 3, 3 * P, 3, 0, 0, 0});
  g.push_back({"crop_sx1", (W / 4) * P + W / 3, P, 1, 0, 0, 0});
  g.push_back({"stride2_sx2", 5 * P + 7, 2 * P, 2, 0, 0, 0});
  g.push_back({"sx4_mr_mcw3", 3, 4 * P, 4, 0, W / 2 + 7, 3});
  g.push_back({"sx7_as_4", 1, 3 * P, 7, 0, 0, 0});
  g.push_back({"sx0_mr1_mcw1", (3 * W / 2) * P + 5, P, 0, 0, 1, 1});
  return g;
}

// Windowed unloads (fields in rows and 4-pixel words) of a region's STG.
struct Window { unsigned region, r0, nr, c0, nw; };
std::vector<Window> windows() {
  return {{9, 7, 20, 3, 5},                       // interior
          {12, W - 5, 5, W / 4 - 2, 2},           // bottom-right corner
          {10, 0, 0, 0, 1}};                      // every row, first word (rows 0 = all)
}
uint32_t window_bytes(const Window &w) { return (w.nr ? w.nr : W) * (w.nw ? w.nw : W / 4) * 4; }
}  // namespace

int main(int argc, char **argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
  if (driver_init()) { std::fprintf(stderr, "driver_init failed\n"); return 2; }
  if (!iob::available()) { std::fprintf(stderr, "image has no io-boost subsystem\n"); return 2; }

  // ---- BUILD ----
  const uint32_t build = iob::io_read(iob::BUILD);
  std::printf("BUILD 0x%08x: iob60 %d, side %u, beat %u B, frame slots %u, corner turn %u, SYS.STEP %s, "
              "PATCH.E %s\n", build, int(iob::build_is_iob60(build)), iob::build_pe_side(build),
              iob::build_beat_bytes(build), iob::build_frame_slots(build), iob::build_corner_turn(build),
              iob::build_has_systolic(build) ? "present" : "removed",
              iob::build_has_patch_move(build) ? "present" : "removed");
  if (!iob::build_is_iob60(build) || iob::build_pe_side(build) != W || iob::build_beat_bytes(build) != B) {
    std::printf("FAIL BUILD: this test needs an iob60 image of side %u with %u-byte beats\n", W, B);
    return 1;
  }
  std::printf("io-boost: TX %u bytes, RX %u bytes; array %u x %u, raw frame %u x %u\n",
              iob::tx_bytes(), iob::rx_bytes(), W, W, P, P);

  // ---- removed word (before queue mode: legacy execute) ----
  iob::io_write(iob::REMOVED_OP, 0);
  if (iob::io_read(iob::REMOVED_OP) != 0) { std::printf("FAIL REMOVED_OP does not clear\n"); return 1; }
  if (!iob::build_has_patch_move(build)) {
    // PATCH.E 40 <- 50 (8 bits) must not run; the MOVI after it must (planes 40..47 then hold 0xA5).
    const int at = 8000;
    const std::vector<uint32_t> w{enc_setp(), enc_movi(40, 0x5A, 8), enc_patch_e(40, 50, 8), enc_movi(40, 0xA5, 8),
                                  enc_stg(40, 0), enc_stg(41, 1), enc_stg(42, 2), enc_stg(43, 3),
                                  enc_stg(44, 4), enc_stg(45, 5), enc_stg(46, 6), enc_stg(47, 7)};
    upload_range(w.data(), at, int(w.size()));
    exec_range(at, int(w.size()));
    dma_recv();
    const uint8_t *px = reinterpret_cast<const uint8_t *>(rx_buf);
    for (unsigned i = 0; i < NPX; ++i)
      if (px[i] != 0xA5) { std::printf("FAIL removed word: pixel %u = 0x%02x, want 0xa5\n", i, px[i]); return 1; }
    const uint32_t ro = iob::io_read(iob::REMOVED_OP);
    if (ro != (0x80000000u | uint32_t(at + 2))) {
      std::printf("FAIL REMOVED_OP 0x%08x, want 0x%08x\n", ro, 0x80000000u | uint32_t(at + 2)); return 1;
    }
    iob::io_write(iob::REMOVED_OP, 0);
    if (iob::io_read(iob::REMOVED_OP) != 0) { std::printf("FAIL REMOVED_OP does not clear\n"); return 1; }
    std::printf("PASS removed word: PATCH.E at PC %d retired as a NOP, REMOVED_OP 0x%08x, cleared\n", at + 2, ro);
  }
  q_enable(true);

  // ---- kernels (raw words, uploaded once) ----
  const std::vector<Region> reg = regions();
  const std::vector<Window> win = windows();
  const unsigned R = unsigned(reg.size());
  std::vector<std::pair<int, int>> ldg(R), stg(R);
  std::pair<int, int> stg_sparse;
  int pc = 64;
  std::vector<std::pair<int, std::vector<uint32_t>>> uploaded;   // for IOB_EMIT
  auto put = [&](const std::vector<uint32_t> &w) {
    uploaded.push_back({pc, w});
    upload_range(w.data(), pc, int(w.size()));
    std::pair<int, int> r{pc, pc + int(w.size())};
    pc += int(w.size()) + 1;
    return r;
  };
  for (unsigned r = 0; r < R; ++r) {
    std::vector<uint32_t> l{enc_setp()}, s{enc_setp()};
    for (int b = 0; b < 8; ++b) { l.push_back(enc_ldg(100 + 8 * r + b, b)); s.push_back(enc_stg(100 + 8 * r + b, b)); }
    ldg[r] = put(l);
    stg[r] = put(s);
  }
  {
    std::vector<uint32_t> s{enc_setp(), enc_movi(900, 0, 1)};
    for (int b = 0; b < 7; ++b) s.push_back(enc_stg(900, b));
    s.push_back(enc_stg(107, 7));
    stg_sparse = put(s);
  }

  // ---- command lists, preloaded at store byte 256 KB ----
  const uint32_t kImg = 0, kList = 256 * 1024, kListIn = kList + 4096, kListOut = kList + 6144,
                 kListEmpty = kList + 8192;
  std::vector<iob::Cmd> cmds, in_cmds, out_cmds;
  for (unsigned r = 0; r < R; ++r) {
    const Region &g = reg[r];
    const iob::Cmd f = iob::fetch_chip(kImg + g.base, g.stride, g.sx, g.rows, g.mr, g.mcw, kImg + need_of(g));
    cmds.push_back(f);
    cmds.push_back(iob::launch(ldg[r].first, ldg[r].second));
    if (r < 9) { in_cmds.push_back(f); in_cmds.push_back(iob::launch(ldg[r].first, ldg[r].second)); }
  }
  for (unsigned r = 0; r < R; ++r) {
    cmds.push_back(iob::launch(stg[r].first, stg[r].second));
    cmds.push_back(iob::unload_dram(false, false));
    if (r < 9) {
      out_cmds.push_back(iob::launch(stg[r].first, stg[r].second));
      out_cmds.push_back(iob::unload_dram(false, r == 8));
    }
  }
  for (const Window &w : win) {
    cmds.push_back(iob::launch(stg[w.region].first, stg[w.region].second));
    cmds.push_back(iob::unload_dram(false, false, w.r0, w.nr, w.c0, w.nw));
  }
  cmds.push_back(iob::launch(stg_sparse.first, stg_sparse.second));
  cmds.push_back(iob::unload_dram(true, true));
  cmds.push_back(iob::end());
  in_cmds.push_back(iob::end());
  out_cmds.push_back(iob::end());

  iob::enable_store_mode(true);
  uint8_t *tx = iob::tx_buffer();
  const uint32_t kListTx = 0, kImgTx = 64 * 1024;
  auto preload = [&](uint32_t store_byte, const std::vector<iob::Cmd> &c) {
    const std::vector<uint8_t> bytes = iob::list_bytes(c);
    std::memcpy(tx + kListTx, bytes.data(), bytes.size());
    iob::store_load(store_byte, kListTx, uint32_t(bytes.size()));
    iob::store_wait();
  };
  preload(kList, cmds);
  preload(kListIn, in_cmds);
  preload(kListOut, out_cmds);
  preload(kListEmpty, {iob::end()});

  // ---- frames: placed in DMA memory before the timer, like a sensor would ----
  constexpr int kFrames = 8;
  if (kImgTx + kFrames * FRAME_STRIDE > iob::tx_bytes()) { std::printf("FAIL TX buffer too small\n"); return 2; }
  std::mt19937 rng(1234);
  std::vector<std::vector<uint8_t>> frames(kFrames, std::vector<uint8_t>(RAW_DMA, 0));
  for (auto &f : frames)
    for (unsigned i = 0; i < RAW; ++i) { uint8_t p = uint8_t(rng()); if (p < 200) p &= 0x7F; f[i] = p; }
  for (int f = 0; f < kFrames; ++f) std::memcpy(tx + kImgTx + f * FRAME_STRIDE, frames[f].data(), RAW_DMA);

  // Expected output length: dense images, windows (each padded to a 16-byte beat), sparse records + terminator.
  uint32_t fixed_bytes = R * NPX;
  for (const Window &w : win) fixed_bytes += round_up(window_bytes(w), 16);
  const uint32_t out_max = round_up(fixed_bytes + 4 * NPX + 4, 16);
  auto check = [&](int f, uint32_t n) {
    const uint8_t *rx = iob::rx_buffer();
    const auto &img = frames[f];
    auto pixel = [&](unsigned r, unsigned y, unsigned x) { return img[src_addr(reg[r], y, x)]; };
    uint32_t off = 0;
    for (unsigned r = 0; r < R; ++r, off += NPX)
      for (unsigned y = 0; y < W; ++y)
        for (unsigned x = 0; x < W; ++x)
          if (rx[off + y * W + x] != pixel(r, y, x)) {
            std::printf("FAIL frame %d image %u %s (%u,%u): 0x%02x, want 0x%02x\n", f, r, reg[r].what, y, x,
                        rx[off + y * W + x], pixel(r, y, x));
            return false;
          }
    for (const Window &w : win) {
      const unsigned nr = w.nr ? w.nr : W, nw = w.nw ? w.nw : W / 4;
      uint32_t k = off;
      for (unsigned y = w.r0; y < w.r0 + nr; ++y)
        for (unsigned x = 4 * w.c0; x < 4 * (w.c0 + nw); ++x, ++k)
          if (rx[k] != pixel(w.region, y, x)) {
            std::printf("FAIL frame %d window of image %u (%u,%u)\n", f, w.region, y, x); return false;
          }
      for (; k < off + round_up(window_bytes(w), 16); ++k)
        if (rx[k]) { std::printf("FAIL frame %d window of image %u: nonzero padding\n", f, w.region); return false; }
      off += round_up(window_bytes(w), 16);
    }
    const uint8_t *rec = rx + off;
    uint32_t k = 0;
    auto rd32 = [&](uint32_t i) { uint32_t v; std::memcpy(&v, rec + 4 * i, 4); return v; };
    for (unsigned i = 0; i < NPX; ++i)
      if (pixel(0, i / W, i % W) & 0x80) {
        if (rd32(k) != ((0x80u << 16) | i)) { std::printf("FAIL frame %d sparse record %u\n", f, k); return false; }
        ++k;
      }
    if (rd32(k) != iob::kSparseEnd) { std::printf("FAIL frame %d sparse terminator\n", f); return false; }
    const uint32_t want = off + round_up(4 * (k + 1), 16);
    if (n != want) { std::printf("FAIL frame %d: %u output bytes, want %u\n", f, n, want); return false; }
    return true;
  };

  // ---- timed loop: input in DRAM -> output in DRAM and visible to the CPU ----
  std::vector<double> times;
  const uint32_t ff0 = iob::io_read(iob::FETCH_FRAMES), fc0 = iob::io_read(iob::FETCH_CYCLES);
  for (int it = 0; it < iters; ++it) {
    const int f = it % kFrames;
    const auto t = Clock::now();
    iob::rx_arm(out_max);
    iob::store_load(kImg, kImgTx + f * FRAME_STRIDE, RAW_DMA);
    iob::list_start(kList / 32);
    iob::list_wait();
    const uint32_t n = iob::rx_wait();
    iob::store_wait();
    times.push_back(us_since(t));
    if (!check(f, n)) return 1;
#ifdef CEREALS_HOST_SIM
    // IOB_EMIT=DIR (host simulator only): write the first frame's inputs and output for the RTL replay
    // (tests/rtl/test_iob60_smoke_replay.py): kernels, the main list, the raw frame and the expected stream.
    if (const char *dir = std::getenv("IOB_EMIT"); dir && it == 0) {
      const std::string d(dir);
      std::ofstream k(d + "/kernels.txt");
      for (const auto &[at, words] : uploaded) {
        k << at;
        for (uint32_t x : words) { char b[16]; std::snprintf(b, sizeof b, " %08x", x); k << b; }
        k << "\n";
      }
      const std::vector<uint8_t> lb = iob::list_bytes(cmds);
      std::ofstream(d + "/list.bin", std::ios::binary).write(reinterpret_cast<const char *>(lb.data()), lb.size());
      std::ofstream(d + "/frame.bin", std::ios::binary).write(reinterpret_cast<const char *>(frames[f].data()), RAW_DMA);
      std::ofstream(d + "/expected.bin", std::ios::binary).write(reinterpret_cast<const char *>(iob::rx_buffer()), n);
      std::ofstream(d + "/meta.txt") << "side " << W << "\nlist_store_byte " << kList << "\nfetches " << R
                                     << "\noutput_bytes " << n << "\n";
      std::printf("emitted the RTL replay inputs to %s\n", dir);
    }
#endif
  }
  const uint32_t fetched = iob::io_read(iob::FETCH_FRAMES) - ff0, fcyc = iob::io_read(iob::FETCH_CYCLES) - fc0;
  if (fetched != uint32_t(iters) * R) {
    std::printf("FAIL FETCH_FRAMES advanced by %u, want %u\n", fetched, uint32_t(iters) * R); return 1;
  }
  const uint32_t ro = iob::io_read(iob::REMOVED_OP);
  if (ro) { std::printf("FAIL REMOVED_OP 0x%08x after the lists\n", ro); return 1; }
  std::sort(times.begin(), times.end());
#ifdef CEREALS_HOST_SIM
  std::printf("(host simulator: the times below are simulator wall time, not hardware)\n");
#endif
  std::printf("PASS %d frames bit-exact (%u fetches, %u windows, sparse); per frame: median %.2f us, p95 %.2f us\n",
              iters, R, unsigned(win.size()), times[times.size() / 2], times[times.size() * 95 / 100]);
  if (fcyc) std::printf("fetch engine busy %.1f cycles per fetched frame (%u frames)\n", fcyc / double(fetched), fetched);
  else std::printf("fetch engine busy cycles: not modelled (host simulator)\n");

  auto time_list = [&](uint32_t list, bool output, uint32_t out_bytes) {
    std::vector<double> ts;
    for (int k = 0; k < 100; ++k) {
      const auto t = Clock::now();
      if (output) iob::rx_arm(round_up(out_bytes, 16));
      iob::list_start(list / 32);
      iob::list_wait();
      if (output && iob::rx_wait() != out_bytes) { std::printf("FAIL output-only list length\n"); std::exit(1); }
      ts.push_back(us_since(t));
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
  };
  // ---- input only: nine FETCH + LDG from the frame already in the store ----
  {
    const uint32_t c0 = iob::io_read(iob::FETCH_CYCLES);
    const double us = time_list(kListIn, false, 0);
    const uint32_t c = iob::io_read(iob::FETCH_CYCLES) - c0;
    std::printf("input-only list (9 FETCH + LDG of %u x %u): median %.2f us, %.2f us per frame%s", W, W, us, us / 9,
                c ? "" : "\n");
    if (c) std::printf(", fetch busy %.1f cycles per frame\n", c / 900.0);
  }
  // ---- output only: nine STG + dense unload ----
  {
    const double us = time_list(kListOut, true, 9 * NPX);
    std::printf("output-only list (9 STG + dense unload, %u B): median %.2f us (%.0f MB/s)\n", 9 * NPX, us,
                9 * NPX / us);
  }

  // ---- store DMA bandwidth ----
  const uint32_t big = std::min<uint32_t>(256 * 1024, iob::tx_bytes() - kImgTx);
  double best = 1e9;
  for (int k = 0; k < 20; ++k) {
    const auto t = Clock::now();
    iob::store_load(0, kImgTx, big);
    iob::store_wait();
    best = std::min(best, us_since(t));
  }
  std::printf("store DMA %u bytes: %.1f us (%.0f MB/s)\n", big, best, big / best);

  // ---- empty list round trip (list start -> done) ----
  std::printf("empty list round trip: median %.2f us\n", time_list(kListEmpty, false, 0));
  iob::enable_store_mode(false);
  q_enable(false);
  std::printf("IOB60_SMOKE_DONE\n");
  return 0;
}
