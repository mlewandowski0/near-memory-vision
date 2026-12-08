// Hello, Cereals: the most naive event camera, on the 60 x 60 array (C++, host simulator or KV260).
// The twin of ../python/events.py, word for word: each PE keeps the previous frame; where |new - prev| > T
// it reports an event: 1 = ON (brighter), 3 = OFF (darker), 0 = none.
#include "driver.h"     // driver_init, kc_add / kc_run, dma_send / dma_recv with tx_buf / rx_buf
#include "encoding.h"   // enc_*: one function per instruction, returning its 32-bit word
#include <cstdio>
#include <cstring>
#include <vector>
using namespace cereals;

constexpr int SIDE = PE_SIZE, N = SIDE * SIDE, T = 32;
constexpr int PREV = 0, NEW = 9, D = 18, MAG = 27, TEST = 36, EVENT = 45;   // first planes: 9 bits each, event 8

int main() {
  std::vector<uint32_t> k = {enc_setp(), enc_movi(NEW, 0, 9)};      // every PE takes part
  for (int b = 0; b < 8; ++b) k.push_back(enc_ldg(NEW + b, b));     // read the new frame (one bit plane per LDG)
  k.insert(k.end(), {
      enc_mov(D, NEW, 9), enc_sub(D, PREV, 9),                      // d = new - prev: bit-serial, 9 steps
      enc_abs(MAG, D, 9), enc_movi(TEST, T, 9), enc_sub(TEST, MAG, 9),   // test = T - |d| < 0 where it changed
      enc_movi(EVENT, 0, 8), enc_mov(EVENT, TEST + 8, 1),             // bit 0: changed (the sign plane of test)
      enc_mov(EVENT + 1, D + 8, 1), enc_and(EVENT + 1, EVENT, 1)});   // bit 1: changed and darker
  for (int b = 0; b < 8; ++b) k.push_back(enc_stg(EVENT + b, b));   // write the event byte out (one plane per STG)
  k.push_back(enc_mov(PREV, NEW, 9));                                // remember this frame

  if (driver_init() != 0) { std::fprintf(stderr, "no accelerator\n"); return 2; }
  const int kernel = kc_add(k.data(), int(k.size()));               // into instruction memory, once
  static uint8_t frames[4][N], events[N];
  bool ok = true;
  for (int t = 0; t < 4; ++t) {
    for (int i = 0; i < N; ++i) {                                  // a 10 x 10 square moving 2 pixels a frame
      const int y = i / SIDE, x = i % SIDE;
      frames[t][i] = 10 + 2 * t <= x && x < 20 + 2 * t && 20 <= y && y < 30 ? 200 : 50;
    }
    std::memcpy(tx_buf, frames[t], N);
    dma_send();                                                      // the frame into the input buffer
    kc_run(kernel);                                                  // run the kernel on all 3,600 PEs
    dma_recv();                                                      // the capture buffer back into rx_buf
    std::memcpy(events, rx_buf, N);
    for (int i = 0; t > 0 && i < N; ++i) {                           // frame 0 only fills prev
      const int d = frames[t][i] - frames[t - 1][i];
      ok &= events[i] == (d > T ? 1 : d < -T ? 3 : 0);
    }
  }
  for (int y = 18; y < 32; ++y) {                                    // the last frame's events: + ON, - OFF
    for (int x = 8; x < 32; ++x) std::putchar(".+?-"[events[y * SIDE + x]]);
    std::putchar('\n');
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
