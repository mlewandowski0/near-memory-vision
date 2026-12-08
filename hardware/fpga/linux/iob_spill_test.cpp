// cereals-v1 SPILL.CHIP test (single-BRAM fork, 60 x 60 io-boost image with on-chip spill; private, never pushed).
//
// Parks PE planes in the URAM store and brings them back without DRAM (SPILL.CHIP + FETCH.CHIP), next to the
// off-chip path (UNLOAD.DRAM), and checks every byte against values computed on the CPU:
//   * BUILD says the image has SPILL.CHIP (bit 7); otherwise the test stops before touching the store;
//   * list 1: three W x W frames are LOAD.DRAM'd into the store and FETCH.CHIP + LDG'd into plane sets 0..2;
//     save_chip (STG + SPILL.CHIP) of sets 0 and 1 and of a window of set 2, with an UNLOAD.DRAM of set 1 between
//     the spills; restore_chip (FETCH.CHIP + LDG) in a different order into sets 3..5 (the spill area was filled
//     with junk first, so a FETCH that ran before its spill would show); then sets 3, 4 and the window of set 5
//     are unloaded to DRAM. While list 1 runs, a second LOAD.DRAM streams 96 KB of filler and six frames into
//     another part of the store (the stream and the spills share the store's write port);
//   * list 2 fetches those six frames back and unloads them: nothing was lost under the arbitration;
//   * SPILL_BEATS advances by the spilled beats, REMOVED_OP stays clear.
// Timed: list 1 per iteration (both DMAs, the list and the output, inputs already in DMA memory) and a
// spill / restore list of eight full frames against the same through DRAM (UNLOAD.DRAM, then LOAD.DRAM).
//
//   iob_spill_test [iterations]
// Host simulator: IOB_EMIT=DIR writes the first iteration's kernels, lists, inputs and outputs for the RTL replay
// (tests/rtl/test_iob60_spill_replay.py).
#include "driver.h"
#include "encoding.h"
#include "io_boost.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace cereals;
using Clock = std::chrono::steady_clock;
static double us_since(Clock::time_point t) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}

namespace {
constexpr unsigned W = PE_SIZE;
constexpr unsigned NPX = W * W;
constexpr uint32_t round_up(uint32_t x, uint32_t a) { return (x + a - 1) / a * a; }
static_assert(W % 12 == 0 && W <= 60, "iob60 geometry");
// store map (bytes)
constexpr uint32_t kFrames = 0, kSpill = 64 * 1024, kSpillStride = 8 * 1024, kBlock = 128 * 1024,
                   kList1 = 384 * 1024, kList2 = kList1 + 4096, kList3 = kList1 + 8192;
constexpr unsigned kBlockFrames = 6;
// The block is 96 KB of filler followed by the six checked frames, so that its tail (about 32 us of DMA on the
// board, 6,144 cycles in the RTL replay) is still streaming while list 1 spills.
constexpr uint32_t kBlockPad = 96 * 1024;
constexpr uint32_t kFramesBytes = round_up(3 * NPX, 32), kBlockBytes = kBlockPad + round_up(kBlockFrames * NPX, 32);
// the windowed spill of plane set 2
constexpr unsigned R0 = 5, NR = 11, C0 = 2, NW = 5;
// TX buffer map
constexpr uint32_t kTxList = 0, kTxFrames = 64 * 1024, kTxBlock = 128 * 1024, kTxJunk = 256 * 1024;
constexpr uint32_t kJunkBytes = 3 * kSpillStride;
}  // namespace

int main(int argc, char **argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
  if (driver_init()) { std::fprintf(stderr, "driver_init failed\n"); return 2; }
  if (!iob::available()) { std::fprintf(stderr, "image has no io-boost subsystem\n"); return 2; }
  const uint32_t build = iob::io_read(iob::BUILD);
  std::printf("BUILD 0x%08x: side %u, SPILL.CHIP %s\n", build, iob::build_pe_side(build),
              iob::build_has_spill(build) ? "present" : "absent");
  if (!iob::build_is_iob60(build) || iob::build_pe_side(build) != W) {
    std::printf("FAIL BUILD: this test needs an iob60 image of side %u\n", W); return 1;
  }
  if (!iob::build_has_spill(build)) { std::printf("SKIP: this image has no SPILL.CHIP (BUILD[7] = 0)\n"); return 0; }
  iob::io_write(iob::REMOVED_OP, 0);
  q_enable(true);

  // ---- kernels: plane set k = planes 100 + 8k .. 100 + 8k + 7 ----
  constexpr unsigned kSets = 7;
  std::vector<iob::Kernel> ldg(kSets), stg(kSets);
  std::vector<std::pair<int, std::vector<uint32_t>>> uploaded;
  int pc = 64;
  auto put = [&](const std::vector<uint32_t> &w) {
    uploaded.push_back({pc, w});
    upload_range(w.data(), pc, int(w.size()));
    iob::Kernel k{uint32_t(pc), uint32_t(pc + int(w.size()))};
    pc += int(w.size()) + 1;
    return k;
  };
  for (unsigned k = 0; k < kSets; ++k) {
    std::vector<uint32_t> l{enc_setp()}, s{enc_setp()};
    for (int b = 0; b < 8; ++b) { l.push_back(enc_ldg(100 + 8 * k + b, b)); s.push_back(enc_stg(100 + 8 * k + b, b)); }
    ldg[k] = put(l);
    stg[k] = put(s);
  }

  // ---- list 1: load, save on chip (and once to DRAM), restore in another order, unload ----
  const uint32_t S0 = kSpill, S1 = kSpill + kSpillStride, S2 = kSpill + 2 * kSpillStride;
  std::vector<iob::Cmd> l1;
  for (unsigned k = 0; k < 3; ++k) {
    l1.push_back(iob::fetch_chip(kFrames + k * NPX, W, 1, 0, 0, 0, kFrames + 3 * NPX));
    l1.push_back(iob::launch(ldg[k].start, ldg[k].end));
  }
  iob::save_chip(l1, stg[0], S0);
  iob::save_dram(l1, stg[1], false);                 // off chip, between the spills
  iob::save_chip(l1, stg[1], S1);
  iob::save_chip(l1, stg[2], S2, R0, NR, C0, NW);
  iob::restore_chip(l1, ldg[3], S1, W);
  iob::restore_chip(l1, ldg[4], S0, W);
  iob::restore_chip(l1, ldg[5], S2, 4 * NW);         // the window lands at the top left
  iob::save_dram(l1, stg[3], false);
  iob::save_dram(l1, stg[4], false);
  iob::save_dram(l1, stg[5], true, 0, NR, 0, NW);
  l1.push_back(iob::end());
  const uint32_t win_bytes = NR * NW * 4, out1 = 3 * NPX + round_up(win_bytes, 16);
  const uint32_t spill_beats_per_list = (2 * iob::spill_bytes(W) + iob::spill_bytes(W, NR, NW)) / 16;

  // ---- list 2: the six streamed frames, back through FETCH.CHIP + LDG + STG + UNLOAD.DRAM ----
  std::vector<iob::Cmd> l2;
  for (unsigned k = 0; k < kBlockFrames; ++k) {
    iob::restore_dram(l2, ldg[6], kBlock + kBlockPad + k * NPX, W, kBlock + kBlockPad + kBlockFrames * NPX);
    iob::save_dram(l2, stg[6], k + 1 == kBlockFrames);
  }
  l2.push_back(iob::end());
  const uint32_t out2 = kBlockFrames * NPX;

  // ---- list 3 (timing): eight full-frame save_chip + restore_chip round trips of plane set 0 ----
  std::vector<iob::Cmd> l3;
  for (unsigned k = 0; k < 8; ++k) {
    iob::save_chip(l3, stg[0], S0 + (k % 2) * kSpillStride);
    iob::restore_chip(l3, ldg[0], S0 + (k % 2) * kSpillStride, W);
  }
  l3.push_back(iob::end());

  iob::enable_store_mode(true);
  uint8_t *tx = iob::tx_buffer();
  if (kTxJunk + kJunkBytes > iob::tx_bytes()) { std::printf("FAIL TX buffer too small\n"); return 2; }
  auto preload = [&](uint32_t store_byte, const std::vector<iob::Cmd> &c) {
    const std::vector<uint8_t> bytes = iob::list_bytes(c);
    std::memcpy(tx + kTxList, bytes.data(), bytes.size());
    iob::load_dram(store_byte, kTxList, uint32_t(bytes.size()));
    iob::load_dram_wait();
  };
  preload(kList1, l1);
  preload(kList2, l2);
  preload(kList3, l3);
  std::memset(tx + kTxJunk, 0xEE, kJunkBytes);       // junk in the spill area: a premature FETCH would read it
  iob::load_dram(kSpill, kTxJunk, kJunkBytes);
  iob::load_dram_wait();

  std::mt19937 rng(77);
  std::vector<uint8_t> frames(kFramesBytes, 0), block(kBlockBytes, 0);
  for (unsigned i = 0; i < 3 * NPX; ++i) frames[i] = uint8_t(rng());
  for (unsigned i = 0; i < kBlockBytes; ++i) block[i] = uint8_t(rng());
  std::memcpy(tx + kTxFrames, frames.data(), kFramesBytes);
  std::memcpy(tx + kTxBlock, block.data(), kBlockBytes);
  std::vector<uint8_t> want1;
  auto frame = [&](unsigned k) { return frames.data() + k * NPX; };
  want1.insert(want1.end(), frame(1), frame(1) + NPX);
  want1.insert(want1.end(), frame(1), frame(1) + NPX);
  want1.insert(want1.end(), frame(0), frame(0) + NPX);
  for (unsigned r = R0; r < R0 + NR; ++r)
    want1.insert(want1.end(), frame(2) + r * W + 4 * C0, frame(2) + r * W + 4 * (C0 + NW));
  want1.resize(out1, 0);

  auto check = [&](const char *what, const uint8_t *want, uint32_t want_n, uint32_t n) {
    if (n != want_n) { std::printf("FAIL %s: %u output bytes, want %u\n", what, n, want_n); return false; }
    const uint8_t *rx = iob::rx_buffer();
    for (uint32_t i = 0; i < n; ++i)
      if (rx[i] != want[i]) {
        std::printf("FAIL %s: byte %u = 0x%02x, want 0x%02x\n", what, i, rx[i], want[i]); return false;
      }
    return true;
  };

  std::vector<double> t1;
  const uint32_t sb0 = iob::io_read(iob::SPILL_BEATS);
  for (int it = 0; it < iters; ++it) {
    const auto t = Clock::now();
    iob::rx_arm(out1);
    iob::load_dram(kFrames, kTxFrames, kFramesBytes);
    iob::list_start(kList1 / 32);
    iob::load_dram_wait();
    iob::load_dram(kBlock, kTxBlock, kBlockBytes);   // streams while the list spills
    iob::list_wait();
    const uint32_t n = iob::rx_wait();
    iob::load_dram_wait();
    t1.push_back(us_since(t));
    if (!check("list 1 (spill / restore)", want1.data(), out1, n)) return 1;
#ifdef CEREALS_HOST_SIM
    std::vector<uint8_t> got1(iob::rx_buffer(), iob::rx_buffer() + n);
#endif
    iob::rx_arm(out2);
    iob::list_start(kList2 / 32);
    iob::list_wait();
    if (!check("list 2 (frames streamed during the spills)", block.data() + kBlockPad, out2, iob::rx_wait())) return 1;
#ifdef CEREALS_HOST_SIM
    if (const char *dir = std::getenv("IOB_EMIT"); dir && it == 0) {
      const std::string d(dir);
      std::ofstream k(d + "/kernels.txt");
      for (const auto &[at, words] : uploaded) {
        k << at;
        for (uint32_t x : words) { char b[16]; std::snprintf(b, sizeof b, " %08x", x); k << b; }
        k << "\n";
      }
      auto save = [&](const char *name, const void *p, size_t len) {
        std::ofstream(d + "/" + name, std::ios::binary).write(static_cast<const char *>(p), std::streamsize(len));
      };
      const std::vector<uint8_t> b1 = iob::list_bytes(l1), b2 = iob::list_bytes(l2);
      save("list1.bin", b1.data(), b1.size());
      save("list2.bin", b2.data(), b2.size());
      save("frames.bin", frames.data(), frames.size());
      save("block.bin", block.data(), block.size());
      save("expected1.bin", got1.data(), got1.size());
      save("expected2.bin", iob::rx_buffer(), out2);
      std::ofstream(d + "/meta.txt") << "side " << W << "\nlist1_byte " << kList1 << "\nlist2_byte " << kList2
                                     << "\nframes_byte " << kFrames << "\nblock_byte " << kBlock
                                     << "\njunk_byte " << kSpill << "\njunk_len " << kJunkBytes
                                     << "\nspill_beats " << spill_beats_per_list << "\n";
      std::printf("emitted the RTL replay inputs to %s\n", dir);
    }
#endif
  }
  const uint32_t sb = iob::io_read(iob::SPILL_BEATS) - sb0;
  if (sb != uint32_t(iters) * spill_beats_per_list) {
    std::printf("FAIL SPILL_BEATS advanced by %u, want %u\n", sb, uint32_t(iters) * spill_beats_per_list); return 1;
  }
  if (const uint32_t ro = iob::io_read(iob::REMOVED_OP)) { std::printf("FAIL REMOVED_OP 0x%08x\n", ro); return 1; }
  std::sort(t1.begin(), t1.end());
#ifdef CEREALS_HOST_SIM
  std::printf("(host simulator: the times below are simulator wall time, not hardware)\n");
#endif
  std::printf("PASS %d iterations bit-exact: 3 spills (2 frames + an %u x %u window), 3 restores, 1 + 3 + 6 "
              "DRAM unloads, %u spill beats per list; list 1 median %.2f us, p95 %.2f us\n", iters, NR, 4 * NW,
              spill_beats_per_list, t1[t1.size() / 2], t1[t1.size() * 95 / 100]);

  // ---- timing: 8 round trips on chip against 8 through DRAM ----
  std::vector<double> tc, td;
  for (int k = 0; k < 50; ++k) {
    auto t = Clock::now();
    iob::list_start(kList3 / 32);
    iob::list_wait();
    tc.push_back(us_since(t));
  }
  {
    // DRAM: per frame, a list STG + UNLOAD.DRAM, then LOAD.DRAM of the bytes and a list FETCH.CHIP + LDG.
    std::vector<iob::Cmd> lo{iob::launch(stg[0].start, stg[0].end), iob::unload_dram(false, true), iob::end()};
    std::vector<iob::Cmd> li{iob::fetch_chip(S0, W, 1, 0, 0, 0, S0 + NPX), iob::launch(ldg[0].start, ldg[0].end),
                             iob::end()};
    preload(kList1 + 12288, lo);
    preload(kList1 + 12288 + 1024, li);
    for (int k = 0; k < 50; ++k) {
      auto t = Clock::now();
      for (int f = 0; f < 8; ++f) {
        iob::rx_arm(NPX);
        iob::list_start((kList1 + 12288) / 32);
        iob::list_wait();
        if (iob::rx_wait() != NPX) { std::printf("FAIL DRAM round trip length\n"); return 1; }
        std::memcpy(tx + kTxJunk, iob::rx_buffer(), NPX);
        iob::load_dram(S0, kTxJunk, round_up(NPX, 32));
        iob::list_start((kList1 + 12288 + 1024) / 32);
        iob::list_wait();
        iob::load_dram_wait();
      }
      td.push_back(us_since(t));
    }
  }
  std::sort(tc.begin(), tc.end());
  std::sort(td.begin(), td.end());
  std::printf("8 save + restore round trips of a %u x %u byte frame: on chip (one list) median %.2f us, through "
              "DRAM (16 lists, 8 S2MM + 8 MM2S) median %.2f us\n", W, W, tc[tc.size() / 2], td[td.size() / 2]);
  iob::enable_store_mode(false);
  q_enable(false);
  std::printf("IOB60_SPILL_DONE\n");
  return 0;
}
