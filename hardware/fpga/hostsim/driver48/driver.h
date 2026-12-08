// CEREALS accelerator driver — Vitis bare-metal.
//
// Thin wrapper around the AXI4-Lite control regs + AXI-Stream DMA. Lifted
// directly from hardware/fpga/sw/precheck/src/main.cpp (which passes all 20
// preflight tests on the actual bitstream). If anything here changes,
// re-run the preflight to validate.
//
// API summary:
//   driver_init()                       — boot DMA + sanity-check ID reg
//   reg_rd / reg_wr                     — 32-bit register I/O
//   upload(prog, n) / upload_at(...)    — push instruction words to engine
//   execute()                           — fire CTRL = 0x03 and wait
//   clear_reduction()                   — zero the RED.SUM accumulator
//   dma_send() / dma_recv()             — push/pull a 48x48 frame
//   tx_buf / rx_buf                     — caller fills tx_buf before
//                                          dma_send(); reads rx_buf after
//                                          dma_recv().

#pragma once

#include <cstdint>

extern "C" {
  #include "xaxidma.h"
  #include "xil_cache.h"
  #include "xil_io.h"
  #include "xparameters.h"
  #include "sleep.h"
}

// --------------------------------------------------------------------------
// Hardware constants
// --------------------------------------------------------------------------
namespace cereals {

// Layout (matches the working precheck test exactly).
constexpr uint32_t PE_SIZE        = 48;
constexpr uint32_t FRAME_WORDS    = PE_SIZE * (PE_SIZE / 4);   // 576
constexpr uint32_t FRAME_BYTES    = FRAME_WORDS * 4;            // 2304
// One patch-row band: PATCH_SIZE rows x WORDS_PER_ROW words.
constexpr uint32_t TILE_WORDS     = 6 * (PE_SIZE / 4);          // 72
constexpr uint32_t TILE_BYTES     = TILE_WORDS * 4;             // 288
constexpr uint32_t TOTAL_PES      = PE_SIZE * PE_SIZE;          // 2304
constexpr uint32_t PATCH_SIZE     = 6;
constexpr uint32_t PPA_SIZE       = 8;
constexpr uint32_t PES_PER_PATCH  = PATCH_SIZE * PATCH_SIZE;    // 36
constexpr uint32_t N_PATCHES      = PPA_SIZE * PPA_SIZE;        // 64

// Encoder semantic constants (from simulation/models/foveated_transformer/kernels/config.py).
constexpr int N_TOKENS  = 40;     // active patches (kid count: rows 0..4)
constexpr int D_MODEL   = 64;
constexpr int HEADS     = 8;
constexpr int HEAD_DIM  = 8;
constexpr int HIDDEN    = 128;
constexpr int N_BLOCKS  = 6;
constexpr int SCALE_DEN = 64;     // step size 1/64
constexpr int SCALE_SHIFT = 6;    // log2(SCALE_DEN)
constexpr int SCALE_ROUND = 32;   // SCALE_DEN / 2

// Register map (from rtl/hardware_accelerator.sv).
constexpr uint32_t REG_CTRL   = 0;
constexpr uint32_t REG_STATUS = 1;
constexpr uint32_t REG_START  = 2;
constexpr uint32_t REG_END    = 3;
constexpr uint32_t REG_REDUC  = 4;
constexpr uint32_t REG_ID     = 5;
constexpr uint32_t REG_INSTR  = 10;

// --------------------------------------------------------------------------
// Driver state — defined in driver.cpp.
// --------------------------------------------------------------------------
#ifdef CEREALS_HOST_SIM
extern uint32_t *tx_buf;  // stable host pointer with the queue-driver pointer ABI
#else
extern uint32_t tx_buf[];
#endif
extern uint32_t rx_buf[];

// --------------------------------------------------------------------------
// Low-level register I/O.
// --------------------------------------------------------------------------
inline uint32_t reg_rd(uint32_t w) {
  return Xil_In32(XPAR_HARDWARE_ACCELERATOR_0_BASEADDR + 4u * w);
}
inline void reg_wr(uint32_t w, uint32_t v) {
  Xil_Out32(XPAR_HARDWARE_ACCELERATOR_0_BASEADDR + 4u * w, v);
}

// --------------------------------------------------------------------------
// Public driver API.
// --------------------------------------------------------------------------
int  driver_init();                                   // returns 0 on success
#ifdef CEREALS_HOST_SIM
uint64_t sim_cycles();   // micro-cycles retired (CEREALS_SIM_CYCLES=1); host-sim only
uint64_t sim_dma_send();     // 2304-byte frames pushed to the fabric
uint64_t sim_dma_recv();     // 2304-byte frames pulled back
uint64_t sim_executes();     // host round-trips (upload + kick + poll)
uint64_t sim_instr_words();  // instruction words uploaded
uint64_t sim_dma_bytes();    // actual bytes moved (tile sends count 288, not 2304)
void upload_raw(const uint32_t *prog, int n);  // no hazard-gap rewriting
void sim_reset_architecture();
void sim_set_plane(int addr, const uint8_t *values);
void sim_set_predicate(const uint8_t *values);
void sim_set_capture(const uint8_t *values);
const uint8_t *sim_plane(int addr);
const uint8_t *sim_predicate();
const uint8_t *sim_capture();
uint32_t sim_data_word(int slot);
#endif
bool wait_ready(int timeout = 10000000);
void execute();                                       // fires CTRL=0x03 and polls
void upload(const uint32_t *prog, int n);             // start=0, end=n
void upload_range(const uint32_t *prog, int start, int n);  // start=start, end=start+n
void clear_reduction();
void dma_send();

// TILE-BROADCAST SEND. For PATCH-UNIFORM images only — anything whose 6x6 tile
// is identical in all 64 patches (weights, biases, LN gain/offset, attention
// K/V, constants, predicate masks).
//
// Transfers only the first PATCH_SIZE rows (TILE_BYTES = 288 instead of 2304)
// with ctrl_reg[6] asserted, so input_column_memory replicates each word down
// the patch-rows. 8x less AXI traffic per weight load, and weight loads are
// ~59% of this design's DMA frames.
//
// The caller must have filled tx_buf[0 .. TILE_WORDS-1] with the SAME first six
// rows a full frame would have had. Using this on a per-token image silently
// broadcasts token 0's data to every token.
void dma_send_tile();
void dma_recv();

// Read 32-bit reduction accumulator (must clear_reduction() before kernel).
inline uint32_t read_reduction() { return reg_rd(REG_REDUC); }

#ifdef CEREALS_HOST_SIM
// The host backend also serves queue/cache-capable applications. Keep these
// declarations and the upload hazard peephole beside its public debug hooks so
// the standalone demo build sees the same support contract.
#ifndef CEREALS_KC_BASE
#define CEREALS_KC_BASE 512
#endif
constexpr int KC_BASE = CEREALS_KC_BASE;
// KC_TOP is the instruction-memory size (8192 since the 2026-08-16 RTL; the
// END port is now one bit wider than the address, so END == KC_TOP is legal —
// the "-1" guards below are kept as harmless margin).
// History: with a 12-bit END port a range ending exactly at 4096 wrote END=0
// and the kernel NEVER completed — wait_ready()
// spins forever. This hung the board mid-warm-up on 2026-08-13 (v2.5); the
// guards below therefore reject any placement whose end exceeds KC_TOP - 1.
// The instruction-memory size of the BITSTREAM you are running on. The RTL
// default is 8192 (2026-08-16), but a block-design IP instance keeps the
// parameters it was created with (v1_4 shipped with INSTR_MEM_DEPTH=4096) —
// check the .hwh, and set CEREALS_IMEM_WORDS in UserConfig.cmake accordingly.
// Getting this wrong places cache kernels into the data-buffer window.
#ifndef CEREALS_IMEM_WORDS
#define CEREALS_IMEM_WORDS 8192
#endif
constexpr int KC_TOP  = CEREALS_IMEM_WORDS;
constexpr int KC_MAX  = 512;
struct KcEnt { uint16_t off, len, npro; };
extern KcEnt    g_kc[KC_MAX];
extern int      g_kc_n;
extern int      g_kc_next;
extern uint32_t g_kc_hits;          // kc_run count (for the stats printout)
extern uint32_t g_um_hits, g_um_misses;   // auto-memo upload stats
// While false, upload() never caches (misses run from the dynamic region).
// Set true right before the steady-state work so one-off setup/self-test
// programs do not occupy cache words for the whole run.
extern bool     g_um_enabled;

#ifndef CEREALS_GAP_PLANE
#define CEREALS_GAP_PLANE 999
#endif
constexpr int      GAP_PLANE = CEREALS_GAP_PLANE;
static_assert(GAP_PLANE >= 0 && GAP_PLANE < 1024, "hazard gap must be encodable");
#ifndef CEREALS_EFFECTIVE_SCRATCH_DEPTH
#define CEREALS_EFFECTIVE_SCRATCH_DEPTH 1024
#endif
constexpr int EFFECTIVE_SCRATCH_DEPTH = CEREALS_EFFECTIVE_SCRATCH_DEPTH;
#ifdef CEREALS_HOST_SIM
#ifndef CEREALS_SIM_MEM_PLANES
#define CEREALS_SIM_MEM_PLANES 1024
#endif
static_assert(EFFECTIVE_SCRATCH_DEPTH >= 1 &&
                  EFFECTIVE_SCRATCH_DEPTH <= CEREALS_SIM_MEM_PLANES,
              "effective scratch depth must fit simulator storage");
#else
static_assert(EFFECTIVE_SCRATCH_DEPTH >= 1 && EFFECTIVE_SCRATCH_DEPTH <= 1024,
              "effective scratch depth must fit deployed hardware");
#endif
static_assert(GAP_PLANE < EFFECTIVE_SCRATCH_DEPTH,
              "hazard gap lies outside the effective scratch budget");
constexpr uint32_t GAP_WORD  =            // enc_movi(GAP_PLANE, 0, 1)
    ((uint32_t)0  << 27) |                // raw bits = width - 1 = 0
    ((uint32_t)1  << 24) |                // type  = SI_INSTR
    ((uint32_t)0xF << 20) |               // alu   = MOV
    ((uint32_t)GAP_PLANE << 10);          // dest  = 999, src/imm = 0

extern uint32_t g_gaps_inserted;          // total gaps upload() has added
extern uint32_t g_gap_warnings;           // unpatchable in-body hazards seen

namespace hazard_detail {

struct W { int bits, type, alu, dest, src; bool nop; };
inline W dec(uint32_t w) {
  return { (int)((w >> 27) & 0x1F) + 1, (int)((w >> 24) & 0x7),
           (int)((w >> 20) & 0xF), (int)((w >> 10) & 0x3FF),
           (int)(w & 0x3FF), w == 0 };
}
inline bool overlap(int a, int la, int b, int lb) {
  return la > 0 && lb > 0 && a < b + lb && b < a + la;
}
// Ranges instruction `d` READS from PE memory. Conservative on purpose: a
// false positive costs one micro-cycle; a false negative is silent corruption.
inline int reads_of(const W &d, int rr[2][2]) {
  int n = 0;
  if (d.nop) return n;
  switch (d.type) {
    case 0:  // S_INSTR: reads src; 2-address ops also read dest (include all)
      rr[n][0] = d.src;  rr[n][1] = d.bits; ++n;
      rr[n][0] = d.dest; rr[n][1] = d.bits; ++n;
      break;
    case 1:  // SI_INSTR: read-modify dest (ADDI etc.; MOVI included, harmless)
      rr[n][0] = d.dest; rr[n][1] = d.bits; ++n;
      break;
    case 2:  // REDUCE reads src
    case 3:  // NEWS reads src
      rr[n][0] = d.src;  rr[n][1] = d.bits; ++n;
      break;
    case 4: case 5:                       // P ops: MOVP reads mem[src]
      rr[n][0] = d.src;  rr[n][1] = 1; ++n;
      break;
    case 6:                               // S_OP
      if (d.alu == 1 || d.alu == 2)       { rr[n][0] = d.dest; rr[n][1] = 1; ++n; }   // STG reads plane in dest field
      else if (d.alu == 4 || d.alu == 5)  { rr[n][0] = d.src;  rr[n][1] = d.bits; ++n; } // ABS/SEXT
      else if ((d.alu >= 9 && d.alu <= 12) || d.alu == 14) { rr[n][0] = d.src;  rr[n][1] = d.bits; ++n; } // BCAST.PATCH
      break;                              // LDG/BCAST.PE/REPEAT: no PE-mem reads
    case 7:                               // TYPE2: conservative 9-plane windows
      rr[n][0] = d.src;  rr[n][1] = 9; ++n;
      rr[n][0] = d.dest; rr[n][1] = 9; ++n;
      break;
  }
  return n;
}
inline bool is_mov_producer(const W &d) {
  return !d.nop && d.type == 0 && d.alu == 0xF;         // reg-reg MOV only
}
inline bool reads_overlap(const W &d, int pd, int pb) {
  int rr[2][2]; int n = reads_of(d, rr);
  for (int k = 0; k < n; ++k)
    if (overlap(pd, pb, rr[k][0], rr[k][1])) return true;
  return false;
}

}  // namespace hazard_detail

// ── IMEM successor-word guard (v1_4 silicon workaround, 2026-08-16) ────────
// At a kernel's end the sequencer commits the prefetched word past `end` into
// its macro register and keeps decoding it through DRAIN / the next launch's
// FETCH. In the shipped v1_4 RTL that decode is not gated to STATE_EXECUTE:
// if the word is an LDG and a queued frame is already complete, the NEXT
// kernel is marked "used LDG" and pops that frame at its end (the real LDG
// kernel then starves or reads the wrong frame — reproduced by RTL trace
// replay; RTL fix = rtl/sequencer.sv "decode side-effects only in EXECUTE",
// regression Q5 in tests/rtl/queue_mode_test.py). Until a bitstream carries
// the fix, the driver guarantees IMEM[end] is never an LDG/STG word:
//   (1) every kernel's FIRST word is harmless (a leading SETP is prepended to
//       LDG/STG-first kernels) — so cache neighbours guard each other;
//   (2) after placing a kernel, a GUARD_WORD is written at IMEM[end] when
//       that address is not owned by a live kernel (cache tail, dyn ring).
constexpr uint32_t GUARD_WORD =             // enc_setp(): P_OP, bits=1
    (1u << 27) | (4u << 24);
inline bool is_ldg_stg_word(uint32_t w) {
  const uint32_t ty = (w >> 24) & 7u, alu = (w >> 20) & 15u;
  return ty == 6u && alu <= 2u;             // S_OP: LDG(0) / STG(1) / STG_ASYNC(2)
}

// Copy `in[0..n)` to `out`, inserting GAP_WORD between each adjacent
// (reg-reg MOV) -> (reader of its dest range) pair, and a leading GUARD_WORD
// when the kernel would otherwise start with an LDG/STG (see above).
// Returns the new length.
inline int insert_raw_gaps(const uint32_t *in, int n, uint32_t *out, int max_out,
                           int *gaps, int *warnings) {
  using namespace hazard_detail;
  int no = 0, ng = 0, nw = 0;
  if (n > 0 && no < max_out && is_ldg_stg_word(in[0])) out[no++] = GUARD_WORD;
#ifdef CEREALS_NO_MOV_GAPS
  // Experimental source-matched RTL mode. Keep the IMEM successor guard;
  // bypass only historical MOV-to-reader padding and its warnings.
  for (int i = 0; i < n && no < max_out; ++i) out[no++] = in[i];
  if (gaps) *gaps = 0;
  if (warnings) *warnings = 0;
  return no;
#endif
  int prod_dest = -1, prod_bits = 0, prod_body = -1;   // pending producer
  int body_end[2] = {-1, -1}; int depth = 0;           // REPEAT body extents (L1>L0)

  for (int i = 0; i < n && no < max_out; ++i) {
    while (depth > 0 && i >= body_end[depth - 1]) --depth;
    const int body_id = depth ? body_end[depth - 1] : -1;
    W d = dec(in[i]);

    // REPEAT header: next word is the raw stride word, then the body.
    if (d.type == 6 && (d.alu == 6 || d.alu == 7)) {
      int body_len = (d.src & 0x3FF) + 1;
      // Producer just before the loop, first body instruction reads it: the
      // header+stride are non-issuing setup, so the pair is still adjacent.
      // Insert the gap BEFORE the header (a legal, outside-body position).
      if (prod_dest >= 0 && i + 2 < n &&
          reads_overlap(dec(in[i + 2]), prod_dest, prod_bits)) {
        if (no < max_out) { out[no++] = GAP_WORD; ++ng; }
      }
      prod_dest = -1;
      // In-body loop-back audit: a MOV inside the body whose dest overlaps ANY
      // body instruction's reads cannot be auto-patched (stride words re-address
      // injected instructions). Warn loudly; do not insert.
      for (int b = i + 2; b < i + 2 + body_len && b < n; ++b) {
        W pw = dec(in[b]);
        if (!is_mov_producer(pw)) continue;
        for (int c = i + 2; c < i + 2 + body_len && c < n; ++c) {
          if (c == b) continue;
          if (reads_overlap(dec(in[c]), pw.dest, pw.bits)) { ++nw; b = c = n; }
        }
      }
      if (no + 2 <= max_out) {
        out[no++] = in[i];
        if (i + 1 < n) out[no++] = in[i + 1];            // stride word, raw
      }
      if (depth < 2) body_end[depth++] = i + 2 + body_len;
      ++i;                                               // consumed the stride word
      continue;
    }

    // Only the exact all-zero word is non-issuing. Raw bits==0 is width 1.
    bool issuing = !d.nop;

    if (prod_dest >= 0 && issuing && reads_overlap(d, prod_dest, prod_bits)) {
      if (prod_body >= 0 && body_id == prod_body) {
        ++nw;                                            // same body: cannot patch
      } else if (no < max_out) {
        out[no++] = GAP_WORD; ++ng;
      }
    }
    if (issuing)
      { prod_dest = -1; prod_bits = 0; prod_body = -1; }
    if (is_mov_producer(d))
      { prod_dest = d.dest; prod_bits = d.bits; prod_body = body_id; }

    out[no++] = in[i];
  }
  if (gaps)     *gaps = ng;
  if (warnings) *warnings = nw;
  return no;
}

#endif

// ──────────────────────────────────────────────────────────────────────────
// Timing instrumentation — separates on-device SIMD COMPUTE time (execute(),
// i.e. CMD_EXECUTE -> poll-ready) from KERNEL-LAUNCH overhead (upload(), the
// AXI-Lite instruction writes) and DMA transfer time. Accumulated in ARM
// generic-timer ticks across every driver call; report ticks*1e3/freq for ms.
// Compute-only throughput for the poster = total / g_ticks_execute window.
// ──────────────────────────────────────────────────────────────────────────
extern uint64_t g_ticks_execute, g_ticks_upload, g_ticks_dma;
extern uint64_t g_count_execute, g_count_upload, g_count_dma;
void reset_timing();

// Low-overhead tick source shared by the driver (host build returns 0).
static inline uint64_t drv_tick() {
#ifdef CEREALS_HOST_SIM
  return 0;
#else
  uint64_t c;
  __asm__ __volatile__("mrs %0, CNTPCT_EL0" : "=r"(c));
  return c;
#endif
}

}  // namespace cereals
