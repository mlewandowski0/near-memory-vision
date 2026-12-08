// CEREALS accelerator driver — implementation.
// All logic mirrors hardware/fpga/sw/precheck/src/main.cpp.

#include "driver.h"
#include "../common/profile.hpp"

#include <cstdio>
#include <cstring>

namespace cereals {

static XAxiDma Dma;
// The sequencer latches START/END at CMD time, so consecutive executes of the
// SAME cached range (the weight loop runs one kernel hundreds of times) need
// no re-write — each skipped pair saves two AXI-Lite writes (~1.5 us). Every
// function that writes REG_START/REG_END must keep this shadow coherent.
static int g_last_start = -1, g_last_end = -1;
static uint32_t tx_bufs[2][FRAME_WORDS] __attribute__((aligned(64)));
uint32_t *tx_buf = tx_bufs[0];     // the buffer the caller fills next
static int g_tx_cur = 0;
uint32_t rx_buf[FRAME_WORDS] __attribute__((aligned(64)));

// ── queue mode state (research/archive/development_notes/queue_flow_control_spec.md) ─────────────────
static bool     g_q = false;
static uint32_t g_ctrl_sticky = 0;   // ctrl[7] = queue mode; must ride every CTRL write
static uint32_t g_q_seq = 0;         // kernels pushed since q_enable (== expected REG_DONE)
static uint32_t g_q_done_base = 0;   // REG_DONE at q_enable
static bool     g_tx_inflight = false;
static inline void ctrl_wr(uint32_t v) { reg_wr(REG_CTRL, v | g_ctrl_sticky); }
static void tx_wait_idle() {
  if (!g_tx_inflight) return;
  cereals_profile::PhaseLabel phase(cereals_profile::WAIT);
  cereals_profile::Interval profile_interval("block_tx");
  uint64_t t0 = drv_tick();
  while (XAxiDma_Busy(&Dma, XAXIDMA_DMA_TO_DEVICE));
  g_ticks_wait += drv_tick() - t0;
  g_tx_inflight = false;
}

uint64_t g_ticks_execute = 0, g_ticks_upload = 0, g_ticks_dma = 0, g_ticks_wait = 0;
uint64_t g_count_execute = 0, g_count_upload = 0, g_count_dma = 0;
void reset_timing() {
  g_ticks_execute = g_ticks_upload = g_ticks_dma = g_ticks_wait = 0;
  g_count_execute = g_count_upload = g_count_dma = 0;
}

int driver_init() {
  if (!wait_ready(1000)) return -1;
  XAxiDma_Config *c = XAxiDma_LookupConfig(XPAR_AXI_DMA_0_BASEADDR);
  if (!c) return -2;
  if (XAxiDma_CfgInitialize(&Dma, c) != XST_SUCCESS) return -3;
  if (XAxiDma_HasSg(&Dma)) return -4;
  // Sanity check — ID reg reads 42 on a properly-loaded bitstream.
  uint32_t id = reg_rd(REG_ID);
  if (id != 42) return -5;
  return 0;
}

bool wait_ready(int t) {
  cereals_profile::PhaseLabel phase(cereals_profile::WAIT);
  cereals_profile::Interval profile_interval("block_ready");
  for (int i = 0; i < t; ++i) {
    if (reg_rd(REG_STATUS) & 1u) return true;
  }
  return false;
}

// ---- queue mode primitives ------------------------------------------------
uint32_t q_done() { return reg_rd(REG_DONE); }
static uint32_t q_pending() { return g_q_seq - (q_done() - g_q_done_base); }
void q_sync(uint32_t target) {
  cereals_profile::PhaseLabel phase(cereals_profile::WAIT);
  cereals_profile::Interval profile_interval("block_completion");
  // wait until (done - base) >= target, wrap-safe
  uint64_t t0 = drv_tick();
  for (uint32_t i = 0; i < 40000000u; ++i) {
    if ((int32_t)((q_done() - g_q_done_base) - target) >= 0) { g_ticks_wait += drv_tick() - t0; return; }
  }
  g_ticks_wait += drv_tick() - t0;
  std::printf("  !! q_sync timeout: seq=%lu done=%lu QSTAT=%08lx\n",
              (unsigned long)g_q_seq, (unsigned long)(q_done() - g_q_done_base),
              (unsigned long)reg_rd(REG_QSTAT));
}
void q_sync_all() { if (g_q) q_sync(g_q_seq); }
uint32_t q_seq()  { return g_q_seq; }
uint32_t q_outstanding() { return g_q ? q_pending() : 0; }
bool q_enabled() { return g_q; }
void q_enable(bool on) {
  if (on == g_q) return;
  if (!on) { q_sync_all(); tx_wait_idle(); }
  g_ctrl_sticky = on ? 0x80u : 0u;
  ctrl_wr(0);                                  // set/clear ctrl[7] (sticky)
  g_q = on;
  g_q_seq = 0;
  g_q_done_base = q_done();
  g_last_start = -1; g_last_end = -1;
}
// Push [start, start+n) as one descriptor. The FIFO is 32 deep; keep at most
// 28 in flight so a push never blocks in hardware (a full FIFO silently drops).
static void q_push(int start, int n) {
  cereals_profile::PhaseLabel phase(cereals_profile::RUNTIME);
  cereals_profile::Kernel kernel_address(start);
  cereals_profile::Interval profile_interval("command_push", 4ull * n);
  if (q_pending() >= 28) q_sync(g_q_seq - 20);
  if (start != g_last_start)   { reg_wr(REG_START, start);   g_last_start = start; }
  if (start + n != g_last_end) { reg_wr(REG_END, start + n); g_last_end = start + n; }
  ctrl_wr(0x05);                               // CMD_FIFO_PUSH | valid
  ++g_q_seq;
  g_count_execute++;
}
// Dynamic-region ring for prologue kernels / uncached uploads in queue mode:
// words in [0, KC_BASE) may still be queued, so a slot is reused only after
// the kernel that used it has completed.
struct DynSlot { uint16_t off, len; uint32_t seq; };
static DynSlot  g_dyn[64];
static int      g_dyn_head = 0, g_dyn_n = 0;
static int      g_dyn_next = 0;
static int dyn_alloc(int n) {
  if (g_dyn_next + n > KC_BASE) g_dyn_next = 0;
  const int off = g_dyn_next;
  // retire any recorded slot overlapping [off, off+n) whose kernel may be queued
  for (int i = 0; i < g_dyn_n; ++i) {
    DynSlot &d = g_dyn[(g_dyn_head + i) % 64];
    if (d.off < off + n && off < d.off + d.len)
      q_sync(d.seq);                           // its kernel must have completed
  }
  if (g_dyn_n == 64) { g_dyn_head = (g_dyn_head + 1) % 64; --g_dyn_n; }
  g_dyn[(g_dyn_head + g_dyn_n) % 64] = { (uint16_t)off, (uint16_t)n, g_q_seq + 1 };
  ++g_dyn_n;
  g_dyn_next = off + n;
  return off;
}

void execute() {
  cereals_profile::PhaseLabel phase(cereals_profile::RUNTIME);
  cereals_profile::Interval profile_interval("submit");
  if (g_q) { q_push(g_last_start, g_last_end - g_last_start); return; }
  uint64_t t0 = drv_tick();
  reg_wr(REG_CTRL, 0x03);
  wait_ready();
  g_ticks_execute += drv_tick() - t0;
  g_count_execute++;
}

uint32_t g_gaps_inserted = 0;
uint32_t g_gap_warnings  = 0;


// ============================================================================
// AUTO-MEMOIZING upload().
// ============================================================================
// Nearly every kernel in the encoder is STATIC — identical words every call.
// Rather than converting each call site to the kernel cache by hand, upload()
// recognises repeats itself: hash the (peephole-patched) words; on a match,
// set START/END to the cached copy in instruction memory and write NOTHING.
// The following execute() then runs the cached range. upload's contract —
// "make [START,END) contain this program" — is satisfied either way.
//
// Genuinely dynamic programs miss every time and fall back to a plain upload;
// when the arena or cache fills, behaviour degrades to exactly the old path.
struct UmEnt { uint32_t hash; uint16_t arena_off, len; uint16_t kc_off; };
static UmEnt    g_um[512];
static int      g_um_n = 0;
static uint32_t g_um_arena[16384];          // exact-compare copies
static int      g_um_arena_n = 0;
uint32_t        g_um_hits = 0, g_um_misses = 0;
bool            g_um_enabled = false;

static uint32_t um_hash(const uint32_t *w, int n) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < n; ++i) { h ^= w[i]; h *= 16777619u; }
  return h ^ (uint32_t)n;
}

void upload(const uint32_t *p, int n) {
  // RAW-hazard peephole (see driver.h): every program is patched here, so no
  // kernel author ever handles the MOV->reader hazard by hand.
  static uint32_t patched[4096];
  int gaps = 0, warns = 0;
  int n2 = insert_raw_gaps(p, n, patched, 4096, &gaps, &warns);
  g_gaps_inserted += (uint32_t)gaps;
  if (warns) {
    g_gap_warnings += (uint32_t)warns;
    std::printf("  !! %d RAW hazard(s) inside a REPEAT body — cannot auto-patch;"
                " restructure that kernel\n", warns);
  }

  // ---- memo lookup ----
  const uint32_t h = um_hash(patched, n2);
  for (int i = 0; i < g_um_n; ++i) {
    if (g_um[i].hash != h || g_um[i].len != n2) continue;
    if (std::memcmp(&g_um_arena[g_um[i].arena_off], patched,
                    (size_t)n2 * 4) != 0) continue;            // hash collision
    uint64_t th = drv_tick();
    if (g_um[i].kc_off != g_last_start) {
      reg_wr(REG_START, g_um[i].kc_off);   g_last_start = g_um[i].kc_off;
    }
    if (g_um[i].kc_off + n2 != g_last_end) {
      reg_wr(REG_END, g_um[i].kc_off + n2); g_last_end = g_um[i].kc_off + n2;
    }
    g_ticks_upload += drv_tick() - th;
    ++g_um_hits;
    return;                                                    // zero words written
  }
  ++g_um_misses;

  // ---- miss: cache it if room (words go into the kc region ONCE)... ----
  if (g_um_enabled && g_um_n < 512 && g_um_arena_n + n2 <= 16384 &&
      g_kc_next + n2 <= KC_TOP - 1) {
    uint64_t t0 = drv_tick();
    for (int i = 0; i < n2; ++i) reg_wr(REG_INSTR + g_kc_next + i, patched[i]);
    reg_wr(REG_INSTR + g_kc_next + n2, GUARD_WORD);   // cache tail guard (free word)
    reg_wr(REG_START, g_kc_next);
    reg_wr(REG_END, g_kc_next + n2);
    g_last_start = g_kc_next; g_last_end = g_kc_next + n2;
    g_ticks_upload += drv_tick() - t0;
    g_count_upload++;
    std::memcpy(&g_um_arena[g_um_arena_n], patched, (size_t)n2 * 4);
    g_um[g_um_n++] = { h, (uint16_t)g_um_arena_n, (uint16_t)n2,
                       (uint16_t)g_kc_next };
    g_um_arena_n += n2;
    g_kc_next += n2;
    return;
  }

  // ---- ...else the plain dynamic path (queue mode: a ring slot, so a
  //      still-queued kernel is never overwritten) ----
  uint64_t t0 = drv_tick();
  const int base = g_q ? dyn_alloc(n2 + 1) : 0;    // +1: owned IMEM[end] guard
  for (int i = 0; i < n2; ++i) reg_wr(REG_INSTR + base + i, patched[i]);
  reg_wr(REG_INSTR + base + n2, GUARD_WORD);
  reg_wr(REG_START, base);
  reg_wr(REG_END, base + n2);
  g_last_start = base; g_last_end = base + n2;
  g_ticks_upload += drv_tick() - t0;
  g_count_upload++;
}

KcEnt    g_kc[KC_MAX];
int      g_kc_n    = 0;
int      g_kc_next = KC_BASE;
uint32_t g_kc_hits = 0;

// Forget every cached / memoised kernel (the IMEM words stay, nothing refers
// to them). Queue mode: only after the queue has drained — a queued descriptor
// still points into the cache region.
void kc_reset() {
  q_sync_all();
  g_kc_n = 0; g_kc_next = KC_BASE;
  g_um_n = 0; g_um_arena_n = 0;
}

void exec_range(int start, int n) {
  if (g_q) { q_push(start, n); return; }
  uint64_t t0 = drv_tick();
  if (start != g_last_start)   { reg_wr(REG_START, start);   g_last_start = start; }
  if (start + n != g_last_end) { reg_wr(REG_END, start + n); g_last_end = start + n; }
  reg_wr(REG_CTRL, 0x03);
  wait_ready();
  g_ticks_execute += drv_tick() - t0;
  g_count_execute++;
}

int kc_add(const uint32_t *p, int n) {
  static uint32_t patched[2048];
  int gaps = 0, warns = 0;
  int n2 = insert_raw_gaps(p, n, patched, 2048, &gaps, &warns);
  g_gaps_inserted += (uint32_t)gaps;
  if (warns) g_gap_warnings += (uint32_t)warns;
  if (g_kc_n >= KC_MAX || g_kc_next + n2 > KC_TOP - 1) return -1;
  upload_range(patched, g_kc_next, n2);
  reg_wr(REG_INSTR + g_kc_next + n2, GUARD_WORD);     // cache tail guard (free word)
  g_kc[g_kc_n] = { (uint16_t)g_kc_next, (uint16_t)n2, 0 };
  g_kc_next += n2;
  return g_kc_n++;
}

void kc_run(int id) {
#if defined(CEREALS_LINUX) || defined(CEREALS_HOST_SIM)
  cereals_profile::context.kernel = id;
#endif
  ++g_kc_hits;
  exec_range(g_kc[id].off, g_kc[id].len);
}

int kc_add_pro(const uint32_t *p, int n, int npro) {
  static uint32_t patched[2048];
  int gaps = 0, warns = 0;
  int n2 = insert_raw_gaps(p, n, patched, 2048, &gaps, &warns);
  g_gaps_inserted += (uint32_t)gaps;
  if (warns) g_gap_warnings += (uint32_t)warns;
  if (g_kc_n >= KC_MAX || g_kc_next + npro + n2 > KC_TOP - 1) return -1;
  // The reserved prologue slot is the IMEM successor of the previous cache
  // entry: pre-fill it with guards so it never decodes as a stale LDG/STG.
  for (int i = 0; i < npro; ++i) reg_wr(REG_INSTR + g_kc_next + i, GUARD_WORD);
  g_kc_next += npro;                       // reserved slot, filled per launch
  upload_range(patched, g_kc_next, n2);
  reg_wr(REG_INSTR + g_kc_next + n2, GUARD_WORD);     // cache tail guard (free word)
  g_kc[g_kc_n] = { (uint16_t)g_kc_next, (uint16_t)n2, (uint16_t)npro };
  g_kc_next += n2;
  return g_kc_n++;
}

void kc_run_pro(int id, const uint32_t *pro, int np) {
#if defined(CEREALS_LINUX) || defined(CEREALS_HOST_SIM)
  cereals_profile::context.kernel = id;
#endif
  const KcEnt &e = g_kc[id];
  if (np > e.npro) np = e.npro;            // never overrun into the previous kernel
  ++g_kc_hits;
  if (g_q) {
    // The body may already be queued (same body, earlier launch), so its
    // fixed prologue slot cannot be rewritten. Push the prologue as its own
    // tiny kernel from the dynamic ring, then the body. The 8-cycle drain
    // between queued kernels covers the MOV->reader hazard.
    if (np > 0) {
      const int slot = dyn_alloc(np + 1);            // +1: owned IMEM[end] guard
      uint64_t t0 = drv_tick();
      for (int i = 0; i < np; ++i) reg_wr(REG_INSTR + slot + i, pro[i]);
      reg_wr(REG_INSTR + slot + np, GUARD_WORD);
      g_ticks_upload += drv_tick() - t0;
      q_push(slot, np);
    }
    q_push(e.off, e.len);
    return;
  }
  const int start = e.off - np;
  uint64_t t0 = drv_tick();
  for (int i = 0; i < np; ++i) reg_wr(REG_INSTR + start + i, pro[i]);
  g_ticks_upload += drv_tick() - t0;
  exec_range(start, e.len + np);
}

// Diagnostics only: bypass the peephole to measure what the RAW hardware does.
void upload_raw(const uint32_t *p, int n) {
  cereals_profile::PhaseLabel phase(cereals_profile::RUNTIME);
  cereals_profile::Interval profile_interval("upload_raw");
  uint64_t t0 = drv_tick();
  for (int i = 0; i < n; ++i) reg_wr(REG_INSTR + i, p[i]);
  reg_wr(REG_START, 0);
  reg_wr(REG_END, n);
  g_last_start = 0; g_last_end = n;
  g_ticks_upload += drv_tick() - t0;
  g_count_upload++;
}

void upload_range(const uint32_t *p, int start, int n) {
  cereals_profile::PhaseLabel phase(cereals_profile::RUNTIME);
  cereals_profile::Interval profile_interval("upload_range");
  uint64_t t0 = drv_tick();
  for (int i = 0; i < n; ++i) reg_wr(REG_INSTR + start + i, p[i]);
  reg_wr(REG_START, start);
  reg_wr(REG_END, start + n);
  g_last_start = start; g_last_end = start + n;
  g_ticks_upload += drv_tick() - t0;
  g_count_upload++;
}

void clear_reduction() {
  ctrl_wr(0x20);
  ctrl_wr(0);
}

// Tile-broadcast send: assert ctrl_reg[6] for the duration of the burst, move
// TILE_BYTES, then drop it. dma_send() blocks until the DMA is idle, so the
// mode bit is guaranteed to cover the whole fill and nothing else.
// One frame transfer of `bytes` from the CURRENT tx buffer.
//   legacy: bcast_fill level for tile frames (the RTL also types 72-word
//           frames by TLAST now, but keep the old contract), block until done;
//   queue : wait for the PREVIOUS transfer to finish (the fabric's frame FIFO
//           and TREADY throttle it — that wait is the flow control), start
//           this one, swap buffers, return. TLAST types the frame.
static void dma_send_bytes(uint32_t bytes) {
  cereals_profile::PhaseLabel phase(cereals_profile::RUNTIME);
  cereals_profile::Interval profile_interval("dma_send", bytes, 1);
  uint64_t t0 = drv_tick();
  if (g_q) {
    tx_wait_idle();
    Xil_DCacheFlushRange((UINTPTR)tx_buf, bytes);
    XAxiDma_SimpleTransfer(&Dma, (UINTPTR)tx_buf, bytes, XAXIDMA_DMA_TO_DEVICE);
    g_tx_inflight = true;
    g_tx_cur ^= 1;
    tx_buf = tx_bufs[g_tx_cur];
  } else {
    if (bytes == TILE_BYTES) ctrl_wr(1u << 6);      // bcast_fill = 1 (level)
    Xil_DCacheFlushRange((UINTPTR)tx_buf, bytes);
    XAxiDma_SimpleTransfer(&Dma, (UINTPTR)tx_buf, bytes, XAXIDMA_DMA_TO_DEVICE);
    {
      cereals_profile::PhaseLabel wait_phase(cereals_profile::WAIT);
      cereals_profile::Interval wait_interval("block_dma_tx");
      while (XAxiDma_Busy(&Dma, XAXIDMA_DMA_TO_DEVICE));
    }
    if (bytes == TILE_BYTES) ctrl_wr(0u);           // bcast_fill = 0
  }
  g_ticks_dma += drv_tick() - t0;
  g_count_dma++;
}
void dma_send_tile() { dma_send_bytes(TILE_BYTES); }
void dma_send()      { dma_send_bytes(FRAME_BYTES); }

// Queue mode: wait for A CAPTURED FRAME (QSTAT.out_pending) — not for the whole
// queue, or a second STG-kernel queued behind the first would deadlock us
// (it parks until THIS unload). If the queue drains with nothing captured,
// the firmware asked for a frame nobody produced.
static void q_wait_captured() {
  cereals_profile::PhaseLabel phase(cereals_profile::WAIT);
  cereals_profile::Interval profile_interval("block_capture");
  uint64_t t0 = drv_tick();
  for (uint32_t i = 0; i < 40000000u; ++i) {
    if ((reg_rd(REG_QSTAT) >> 12) & 1u) { g_ticks_wait += drv_tick() - t0; return; }   // out_pending
    if ((int32_t)((q_done() - g_q_done_base) - g_q_seq) >= 0) break;   // drained
  }
  g_ticks_wait += drv_tick() - t0;
  if ((reg_rd(REG_QSTAT) >> 12) & 1u) return;
  std::printf("  !! dma_recv: no captured frame (seq=%lu done=%lu QSTAT=%08lx)\n",
              (unsigned long)g_q_seq, (unsigned long)(q_done() - g_q_done_base),
              (unsigned long)reg_rd(REG_QSTAT));
}
void dma_recv() {
  cereals_profile::PhaseLabel phase(cereals_profile::RUNTIME);
  cereals_profile::Interval profile_interval("dma_recv", FRAME_BYTES, -1);
  uint64_t t0 = drv_tick();
  if (g_q) q_wait_captured();
  Xil_DCacheFlushRange((UINTPTR)rx_buf, FRAME_BYTES);
  XAxiDma_SimpleTransfer(&Dma, (UINTPTR)rx_buf, FRAME_BYTES,
                          XAXIDMA_DEVICE_TO_DMA);
  ctrl_wr(0x10);  // arm STG_PE drain — same as precheck.
  {
    cereals_profile::PhaseLabel wait_phase(cereals_profile::WAIT);
    cereals_profile::Interval wait_interval("block_dma_rx");
    while (XAxiDma_Busy(&Dma, XAXIDMA_DEVICE_TO_DMA));
  }
  Xil_DCacheInvalidateRange((UINTPTR)rx_buf, FRAME_BYTES);
  g_ticks_dma += drv_tick() - t0;
  g_count_dma++;
}

}  // namespace cereals
