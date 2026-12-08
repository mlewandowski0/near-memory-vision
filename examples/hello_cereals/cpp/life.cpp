// Hello, Cereals: Conway's Game of Life on the 60 x 60 array, one cell per PE (C++, host simulator or KV260).
// The twin of ../python/life.py, word for word; only the final readout differs: it is sparse (read_sparse).
#include "driver.h"      // driver_init, kc_add / kc_run, dma_send, q_enable
#include "encoding.h"    // enc_*: one function per instruction, returning its 32-bit word
#include "io_boost.hpp"  // iob::: the command list and the RX buffer, used only by read_sparse
#include <cstdio>
#include <cstring>
#include <vector>
using namespace cereals;

constexpr int SIDE = PE_SIZE, N = SIDE * SIDE, G = 30;
constexpr int CELLS = 0, COUNT = 1, BELOW = 5, ABOVE = 9, BESIDE = 13, OUT = 1;   // first planes

// The capture buffer leaves the array as one 32-bit record (byte << 16 | PE index) per non-zero byte, then
// 0xFFFFFFFF: UNLOAD.DRAM in sparse mode, run by a three-command list in the on-chip store. Returns the bytes.
static uint32_t read_sparse(int store_kernel, uint8_t *cells) {
  q_enable(true), iob::enable_store_mode(true);                      // lists need queue mode and the store
  const KcEnt &s = g_kc[store_kernel];
  const std::vector<uint8_t> list = iob::list_bytes(          // LAUNCH the store kernel, UNLOAD sparse, END
      {iob::launch(s.off, s.off + s.len), iob::unload_dram(/*sparse=*/true, /*last=*/true), iob::end()});
  std::memcpy(iob::tx_buffer(), list.data(), list.size());
  iob::load_dram(0, 0, uint32_t(list.size()));                       // the list into the store at byte 0
  iob::load_dram_wait();
  iob::rx_arm(4 * N + 16), iob::list_start(0), iob::list_wait();      // run it; the records arrive in DRAM
  const uint32_t n = iob::rx_wait() / 4, *record = reinterpret_cast<const uint32_t *>(iob::rx_buffer());
  for (uint32_t i = 0; i < n && record[i] != iob::kSparseEnd; ++i) cells[record[i] & 0xFFFF] = 1;
  iob::enable_store_mode(false), q_enable(false);
  return 4 * n;
}

int main() {
  std::vector<uint32_t> load = {enc_setp(), enc_ldg(CELLS, 0)};    // LDG: bit 0 of the input frame
  std::vector<uint32_t> gen = {enc_setp(), enc_movi(COUNT, 0, 4), enc_movi(BELOW, 0, 4), enc_movi(ABOVE, 0, 4),
      enc_movi(BESIDE, 0, 4), enc_news(BELOW, CELLS, NEWS_NORTH, 1),   // every cell moves one PE north
      enc_news(ABOVE, CELLS, NEWS_SOUTH, 1), enc_add(COUNT, BELOW, 4), enc_add(COUNT, ABOVE, 4)};
  for (int row : {ABOVE, CELLS, BELOW})                              // left and right of each row: diagonals
    for (int direction : {NEWS_EAST, NEWS_WEST})
      gen.insert(gen.end(), {enc_news(BESIDE, row, direction, 1), enc_add(COUNT, BESIDE, 4)});
  // Born with 3 neighbours, survives with 2 or 3: alive next <=> (count | alive) == 3. OR, XOR 3, test for 0:
  gen.insert(gen.end(), {enc_or(COUNT, CELLS, 1), enc_xori(COUNT, 3, 4), enc_movi(CELLS, 1, 1), enc_movp(COUNT),
      enc_orp(COUNT + 1), enc_orp(COUNT + 2), enc_orp(COUNT + 3), enc_movi(CELLS, 0, 1), enc_setp()});
  std::vector<uint32_t> store = {enc_setp(), enc_movi(OUT, 0, 8), enc_mov(OUT, CELLS, 1)};   // a byte: 0 or 1
  for (int b = 0; b < 8; ++b) store.push_back(enc_stg(OUT + b, b));

  static uint8_t start[N], final_cells[N], ref[SIDE + 2][SIDE + 2], next[SIDE + 2][SIDE + 2];
  for (int i : {122, 123, 124, 182, 243}) start[i] = 1;        // a glider (index = row * 60 + column)
  for (int i : {755, 756, 814, 815, 875}) start[i] = 1;        // an R-pentomino
  if (driver_init() != 0) { std::fprintf(stderr, "no accelerator\n"); return 2; }
  const int load_k = kc_add(load.data(), int(load.size())), gen_k = kc_add(gen.data(), int(gen.size()));
  const int store_k = kc_add(store.data(), int(store.size()));
  std::memcpy(tx_buf, start, N);
  dma_send();                                                        // the start pattern into the input buffer
  kc_run(load_k);
  for (int g = 0; g < G; ++g) kc_run(gen_k);                         // the cells never leave the array
  const uint32_t bytes = read_sparse(store_k, final_cells);

  for (int i = 0; i < N; ++i) ref[i / SIDE + 1][i % SIDE + 1] = start[i];   // the reference, a dead border
  for (int g = 0; g < G; ++g) {
    for (int y = 1; y <= SIDE; ++y)
      for (int x = 1; x <= SIDE; ++x) {
        const int n = ref[y - 1][x - 1] + ref[y - 1][x] + ref[y - 1][x + 1] + ref[y][x - 1] + ref[y][x + 1] +
                      ref[y + 1][x - 1] + ref[y + 1][x] + ref[y + 1][x + 1];
        next[y][x] = n == 3 || (ref[y][x] && n == 2);
      }
    std::memcpy(ref, next, sizeof ref);
  }
  bool ok = true; int live = 0;
  for (int i = 0; i < N; ++i) ok &= final_cells[i] == ref[i / SIDE + 1][i % SIDE + 1], live += final_cells[i];
  for (int i = 0; i < 20 * SIDE; ++i) std::printf(i % SIDE == SIDE - 1 ? "%c\n" : "%c", ".#"[final_cells[i]]);
  std::printf("%d live cells after %d generations, read out sparse: %u bytes instead of %d\n", live, G, bytes, N);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
