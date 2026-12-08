// Board power decomposition probe (io-boost worktree, private), ported to the single-BRAM iob60 image (fork
// branch iob60, private): the frame size follows driver.h (-DCEREALS_PPA=10 for 60 x 60, 3,600-byte frames) and
// the probe stops unless the image's BUILD register reports the same array side.
//
// Holds the KV260 in one known state per phase so the INA260 log (VCC_SOM)
// can split the power drawn above idle into CPU, AXI-Lite and array shares:
//   idle        process alive, everything asleep (B1 reference)
//   spin        one A53 core spins in a register-free loop (CPU only)
//   poll        one core spins on an AXI-Lite register read, array idle
//   <k>-sleep   the array runs kernel <k> back to back, the host sleeps
//   <k>-poll    the same kernel, the host spins on the done counter
// Kernels (every PE active: 2,304 at 48 x 48, 3,600 at 60 x 60; random 32-plane operands from LDG):
//   nop    a REPEAT of NOP words: sequencer and fetch busy, no array writes
//   add32  acc += A, 32 bits: dense bit-serial arithmetic
//   news   NEWS moves of 32 random planes from the fixed operands (north, then east)
//   mac    Type-2 MAC on the packed operands
// Each launch is 1024 x 1024 inner iterations (0.04-0.17 s); queue mode keeps
// up to 3 launches in flight so the array never idles between them.
// Phase boundaries go to OUT/phases.csv in CLOCK_MONOTONIC ns, the logger's
// time base.
//   iob_power_probe OUT [seconds per phase] [phase ...]
#include "driver.h"
#include "encoding.h"
#include "io_boost.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace cereals;
using Clock = std::chrono::steady_clock;
static int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

namespace {
constexpr int A = 100, B = 200, ACC = 300, T = 400;   // 32-plane operand blocks
constexpr int PA = 600, PB = 640, PC = 680;           // Type-2 packed words

#ifndef SETTLE_MS
#define SETTLE_MS 5000          // idle gap between phases
#endif
#ifndef PROBE_ITER_M1
#define PROBE_ITER_M1 1023      // host-simulator checks build with a small nest
#endif
// REPEAT.L1 (1024) x REPEAT.L0 (1024) x body.
std::vector<uint32_t> nest(const std::vector<uint32_t> &body) {
  std::vector<uint32_t> p{enc_setp(), enc_raw(0, S_OP, 7, PROBE_ITER_M1, 2 + int(body.size()) - 1),
                          enc_repeat_strides(0, 0), enc_repeat_hdr(PROBE_ITER_M1, int(body.size()) - 1),
                          enc_repeat_strides(0, 0)};
  p.insert(p.end(), body.begin(), body.end());
  return p;
}

struct Kernel { const char *name; int id; double seconds; };

void load_random_operands() {
  std::mt19937 rng(20261023);
  for (int f = 0; f < 8; ++f) {                       // 8 frames x 8 planes = A and B, 32 planes each
    for (uint32_t i = 0; i < FRAME_WORDS; ++i) tx_buf[i] = rng();
    dma_send();
    std::vector<uint32_t> p{enc_setp()};
    const int base = (f < 4 ? A : B) + 8 * (f % 4);
    for (int b = 0; b < 8; ++b) p.push_back(enc_ldg(base + b, b));
    upload(p.data(), int(p.size()));
    execute();
  }
  std::vector<uint32_t> p{enc_setp(), enc_mov(ACC, A, 32), enc_mov(T, B, 32),
                          enc_t2_import(PA, A), enc_t2_import(PB, B), enc_t2_import(PC, A + 8)};
  upload(p.data(), int(p.size()));
  execute();
}

void phase_mark(FILE *f, const std::string &name, int64_t a, int64_t b) {
  std::fprintf(f, "%s,%lld,%lld\n", name.c_str(), (long long)a, (long long)b);
  std::fflush(f);
}

// Keep `depth` launches of kernel `id` queued for `seconds`; the host either
// sleeps between checks or spins on the done counter.
uint64_t run_kernel(int id, double seconds, bool poll) {
  const int64_t end = now_ns() + int64_t(seconds * 1e9);
  uint64_t launches = 0;
  while (now_ns() < end) {
    for (uint32_t q = q_outstanding(); q < 3; ++q) { kc_run(id); ++launches; }
    if (poll) {
      while (q_outstanding() >= 3) {}          // spin on the done register until a slot frees
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  q_sync_all();
  return launches;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: iob_power_probe OUT [seconds] [phase ...]\n"); return 2; }
  const std::string out = argv[1];
  const double secs = argc > 2 ? std::atof(argv[2]) : 30.0;
  std::vector<std::string> phases;
  for (int i = 3; i < argc; ++i) phases.push_back(argv[i]);
  if (phases.empty())
    phases = {"idle", "spin", "poll", "nop-sleep", "add32-sleep", "news-sleep", "mac-sleep", "add32-poll", "idle"};
  if (driver_init()) { std::fprintf(stderr, "driver_init failed\n"); return 2; }
  // A frame size that differs from the image's would stall the input DMA: check the array side first.
  const uint32_t build = iob::available() ? iob::io_read(iob::BUILD) : 0;
  if (!iob::build_is_iob60(build) || iob::build_pe_side(build) != PE_SIZE) {
    std::fprintf(stderr, "image BUILD 0x%08x: not an iob60 image of side %u (rebuild with the matching CEREALS_PPA)\n",
                 build, (unsigned)PE_SIZE);
    return 2;
  }
  std::printf("BUILD 0x%08x: side %u, %u frame slots, %u-byte frames\n", build, iob::build_pe_side(build),
              iob::build_frame_slots(build), (unsigned)FRAME_BYTES);
  iob::io_write(iob::REMOVED_OP, 0);
  load_random_operands();

  const auto nop = nest(std::vector<uint32_t>(32, enc_nop()));
  const auto add = nest({enc_add(ACC, A, 32)});
  // Sources A and B are never overwritten, so every NEWS micro-op moves a different random
  // plane. (The first probe ping-ponged ACC and T: zero fill at the edge emptied both within
  // 48 passes, so its NEWS phase measured zero data.)
  const auto news = nest({enc_news(T, A, NEWS_NORTH, 32), enc_news(ACC, B, NEWS_EAST, 32)});
  const auto mac = nest({enc_t2_mac(PA, PB), enc_t2_mac(PB, PC), enc_t2_mac(PC, PA), enc_t2_mac(PA, PC)});
  const int k_nop = kc_add(nop.data(), int(nop.size()));
  const int k_add = kc_add(add.data(), int(add.size()));
  const int k_news = kc_add(news.data(), int(news.size()));
  std::vector<uint32_t> mac_k{enc_t2_start()};
  mac_k.insert(mac_k.end(), mac.begin(), mac.end());
  const int k_mac = kc_add(mac_k.data(), int(mac_k.size()));
  if (k_nop < 0 || k_add < 0 || k_news < 0 || k_mac < 0) { std::fprintf(stderr, "kernel cache full\n"); return 2; }
  q_enable(true);

  FILE *f = std::fopen((out + "/phases.csv").c_str(), "w");
  if (!f) { std::fprintf(stderr, "cannot write %s/phases.csv\n", out.c_str()); return 2; }
  std::fprintf(f, "phase,start_ns,end_ns\n");
  volatile uint64_t sink = 0;
  for (const auto &ph : phases) {
    std::this_thread::sleep_for(std::chrono::milliseconds(SETTLE_MS));   // settle between phases
    const int64_t a = now_ns(), end = a + int64_t(secs * 1e9);
    uint64_t n = 0;
    if (ph == "idle") {
      std::this_thread::sleep_for(std::chrono::nanoseconds(end - a));
    } else if (ph == "spin") {
      while (now_ns() < end) for (int i = 0; i < 1000; ++i) sink = sink * 6364136223846793005ull + 1;
    } else if (ph == "poll") {
      while (now_ns() < end) for (int i = 0; i < 100; ++i) sink += q_done();
    } else {
      const auto dash = ph.find('-');
      const std::string k = ph.substr(0, dash), mode = ph.substr(dash + 1);
      const int id = k == "nop" ? k_nop : k == "add32" ? k_add : k == "news" ? k_news : k == "mac" ? k_mac : -1;
      if (id < 0 || (mode != "sleep" && mode != "poll")) { std::fprintf(stderr, "unknown phase %s\n", ph.c_str()); return 2; }
      n = run_kernel(id, secs, mode == "poll");
    }
    const int64_t b = now_ns();
    phase_mark(f, ph, a, b);
    std::printf("%-12s %.2f s, %llu launches\n", ph.c_str(), (b - a) / 1e9, (unsigned long long)n);
    std::fflush(stdout);
  }
  std::fclose(f);
  q_enable(false);
  if (const uint32_t ro = iob::io_read(iob::REMOVED_OP)) { std::printf("REMOVED_OP 0x%08x: a kernel used a removed word\n", ro); return 1; }
  std::printf("PROBE_DONE\n");
  return 0;
}
