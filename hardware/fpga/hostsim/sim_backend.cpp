// ─────────────────────────────────────────────────────────────────────────
// Host-side software simulator backend for the CEREALS accelerator.
//
// Implements the `driver.h` public API (driver_init / upload / execute /
// dma_send / dma_recv / ...) with an in-process bit-serial PE-grid
// interpreter, so the EXACT encoder C++ (main.cpp / kernels.h / encoding.h /
// verify.cpp / host_ops.cpp) runs natively on an x86 dev box and can be
// diffed against the embedded REF_BLOCKn_* arrays — no FPGA required.
//
// Fidelity is mirrored from two cross-validated sources:
//   * the numpy golden simulator (sim/functional_cpu_simulator_grid.py),
//     against which the RTL was verified by the cocotb suite, and
//   * rtl/sequencer.sv + the precheck's 20 on-hardware PASS tests
//     (hardware/fpga/sw/precheck) for REPEAT.L0 striding, the DMA image byte
//     layout, the STG capture byte packing, and BCAST.PATCH corner semantics.
//
// Two hardware quirks are reproduced deliberately because they are exactly
// what makes the FPGA diverge from the numpy reference:
//   1. Bits-swept instructions store (width - 1) in [31:27], supporting
//      widths 1..32. Only the exact all-zero word is NOP.
//   2. Address fields are 10 bits; every plane index wraps modulo 1024.
// ─────────────────────────────────────────────────────────────────────────

#include "driver.h"
#include <algorithm>
#include <chrono>
#include <functional>

// ─────────────────────────────────────────────────────────────────────────
// UNMODELLED-OPCODE DETECTOR (added 2026-08-04)
//
// This simulator previously fell through to `default: break;` for any opcode it
// did not implement — a SILENT NOP. That is the exact mechanism by which the
// deleted BCAST.PATCH went unnoticed: firmware emitted it, the simulator quietly
// did nothing, the test still passed, and only silicon disagreed (all 2304 PEs
// wrong on the first board run).
//
// Now every unhandled opcode is reported once, with its encoding, so a
// divergence announces itself instead of hiding. Set CEREALS_SIM_STRICT=1 to
// make it fatal — recommended in CI.
//
// Every deployed opcode is modelled below. Reserved/undefined encodings still
// reach this detector, as do any future RTL opcodes that are added without a
// matching host implementation. Python-only Type-2 exploration helpers have no
// RTL word and therefore never reach this decoder.
// ─────────────────────────────────────────────────────────────────────────
#include <cstdio>
#include <cstdlib>
#include <set>
#include "utilization.h"
#include "../common/profile.hpp"

// The board's driver_init() initialises the AXI-DMA instance. Calling any DMA
// entry point before it hangs the hardware in XAxiDma_Busy() — but this backend
// happily worked without it, so an ordering bug reached silicon and hung the
// board on its first dma_send(). Track init here so the simulator fails the same
// way (loudly, and immediately) instead of masking it.
static bool g_driver_inited = false;

static void sim_require_init(const char *fn) {
  if (g_driver_inited) return;
  std::fprintf(stderr,
      "[hostsim] FATAL: %s() called before driver_init().\n"
      "[hostsim]   On hardware this hangs: the AXI-DMA instance is uninitialised,\n"
      "[hostsim]   so XAxiDma_SimpleTransfer writes a zeroed config and\n"
      "[hostsim]   XAxiDma_Busy() spins forever. AXI-Lite reads still work, so the\n"
      "[hostsim]   symptom is a green ID-register check followed by a dead board.\n",
      fn);
  std::abort();
}

static void sim_unmodelled(const char *family, int type, int alu, int bits, int dest, int src) {
  const uint32_t word = ((uint32_t)(bits & 0x1F) << 27) | ((uint32_t)(type & 7) << 24)
                      | ((uint32_t)(alu & 0xF) << 20) | ((uint32_t)(dest & 0x3FF) << 10)
                      | (uint32_t)(src & 0x3FF);
  static std::set<unsigned> seen;
  const unsigned key = ((unsigned)(type & 7) << 8) | (unsigned)(alu & 0xF);
  if (seen.insert(key).second) {
    std::fprintf(stderr,
        "[hostsim] UNMODELLED OPCODE: %s alu=%u (word=0x%08X) — simulated as a NOP.\n"
        "[hostsim]   The hardware may well implement this. A PASS here does NOT\n"
        "[hostsim]   mean the program is correct on the board. Set CEREALS_SIM_STRICT=1\n"
        "[hostsim]   to make this fatal.\n",
        family, alu, word);
  }
  if (const char *e = std::getenv("CEREALS_SIM_STRICT"))
    if (e[0] == '1') {
      std::fprintf(stderr, "[hostsim] CEREALS_SIM_STRICT=1 — aborting.\n");
      std::abort();
    }
}

#include "encoding.h"

// ─────────────────────────────────────────────────────────────────────────
// BUILDS WITHOUT SYS.STEP / PATCH.E (iob60, hardware/rtl)
//
// The single-BRAM 10 x 10 io-boost image removes the systolic step (Type-2 sub-op 6, CEREALS_NO_SYSTOLIC)
// and the patch move (PATCH.E / PATCH.HOPS, S_OP 0011 / 1111, CEREALS_NO_PATCH_MOVE). Its RTL retires such a
// word as a one-cycle NOP and sets the sticky REMOVED_OP status. With the same environment variables set
// (CEREALS_NO_SYSTOLIC=1, CEREALS_NO_PATCH_MOVE=1) this simulator does the same, reports the word, and
// aborts under CEREALS_SIM_STRICT=1. The Python model (simulation/sim/build_features.py) rejects them too.
// Built with -DCEREALS_IOB60 the simulator models that image: both words are removed unless the variable is
// set to 0, REMOVED_OP (I/O register 17) records the first one's PC, BUILD (register 16) describes the image,
// the frame queue has three slots, and FETCH beats are 12 pixels with SX 1..4 (see the iob namespace).
// ─────────────────────────────────────────────────────────────────────────
static bool sim_env_on(const char *name, bool fallback = false) {
  const char *e = std::getenv(name);
  if (!e || !e[0]) return fallback;
  return !(e[0] == '0' && e[1] == 0);
}
#ifdef CEREALS_IOB60
static constexpr bool kIob60 = true;
#else
static constexpr bool kIob60 = false;
#endif
static uint32_t g_removed_op = 0;   // iob60 REMOVED_OP: [31] sticky, [15:0] PC of the first removed word
static int g_pc_base = 0;           // queue mode runs a kernel's words from 0; this is its IMEM start
static bool sim_removed(bool systolic, const char *what, int type, int alu, int bits, int dest, int src, int pc) {
  static const bool no_sys = sim_env_on("CEREALS_NO_SYSTOLIC", kIob60);
  static const bool no_pm  = sim_env_on("CEREALS_NO_PATCH_MOVE", kIob60);
  if (!(systolic ? no_sys : no_pm)) return false;
  if (!(g_removed_op >> 31)) g_removed_op = 0x80000000u | (uint32_t)(pc & 0xFFFF);
  const uint32_t word = ((uint32_t)(bits & 0x1F) << 27) | ((uint32_t)(type & 7) << 24)
                      | ((uint32_t)(alu & 0xF) << 20) | ((uint32_t)(dest & 0x3FF) << 10)
                      | (uint32_t)(src & 0x3FF);
  static std::set<unsigned> seen;
  if (seen.insert(((unsigned)(type & 7) << 8) | (unsigned)(alu & 0xF)).second)
    std::fprintf(stderr,
        "[hostsim] REMOVED INSTRUCTION: %s (word=0x%08X) is not in this build (%s) — executed as a NOP,\n"
        "[hostsim]   as the RTL does (it also sets REMOVED_OP). Set CEREALS_SIM_STRICT=1 to make this fatal.\n",
        what, word, systolic ? "CEREALS_NO_SYSTOLIC" : "CEREALS_NO_PATCH_MOVE");
  if (sim_env_on("CEREALS_SIM_STRICT")) {
    std::fprintf(stderr, "[hostsim] CEREALS_SIM_STRICT=1 — aborting on a removed instruction.\n");
    std::abort();
  }
  return true;
}

#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <map>
#include <deque>
#include <vector>
#include <array>
#include <string>

namespace cereals {

// DMA frame buffers the host fills/reads (declared extern in driver.h).
// The software simulator consumes a frame synchronously, so one stable host
// pointer serves both the original single-buffer demo driver and newer
// double-buffered queue drivers. Buffer swapping is a host-driver scheduling
// optimization, not accelerator architectural state; emulating it here broke
// unchanged callers that intentionally retain the demo driver's stable pointer.
static uint32_t tx_storage[FRAME_WORDS];
uint32_t *tx_buf = tx_storage;
static void tx_swap_after_send() {}
uint32_t rx_buf[FRAME_WORDS];

// Timing accumulators (drv_tick() returns 0 in the host build, so ticks stay
// 0; the call COUNTS are still populated and useful for sanity-checking).
uint64_t g_ticks_execute = 0, g_ticks_upload = 0, g_ticks_dma = 0, g_ticks_wait = 0;
uint64_t g_count_execute = 0, g_count_upload = 0, g_count_dma = 0;
void reset_timing() {
  g_ticks_execute = g_ticks_upload = g_ticks_dma = g_ticks_wait = 0;
  g_count_execute = g_count_upload = g_count_dma = 0;
}

}  // namespace cereals

namespace {

using namespace cereals;

// ── PE-grid architectural state ──────────────────────────────────────────
#ifndef CEREALS_SIM_MEM_PLANES
#define CEREALS_SIM_MEM_PLANES 1024
#endif
constexpr int MEM_PLANES = CEREALS_SIM_MEM_PLANES;
static_assert(MEM_PLANES >= 1024, "host simulator must cover deployed memory");
constexpr int NPE        = (int)TOTAL_PES;   // 2304 = 48*48
constexpr int W          = (int)PE_SIZE;     // 48
constexpr int N          = (int)PATCH_SIZE;  // 6
constexpr int PPA        = (int)PPA_SIZE;    // 8

// mem[plane][pe], pe = row*48 + col. 1 bit per entry (stored as 0/1 byte).
static uint8_t g_mem[MEM_PLANES][NPE];
static uint8_t g_pred[NPE];
static uint8_t g_carry[NPE];
static uint8_t g_input_byte[NPE];    // host_input_buffer (set by dma_send)
static bool g_input_loaded = false;
// One live bit per PE mirrors patch_2b.sv's capture/LDG data_register. LDG
// refreshes it without predicate masking; STG replaces only active PE slots
// before the complete plane is handed to capture_memory.
static uint8_t g_data_register[NPE];

// Sequencer scalar RAM: host writes land after instruction memory, REDUCE
// writes results, and BROADCAST.PE reads one slot. The separate latest-result
// latch is the only scalar value exposed through REG_REDUC on hardware.
static uint32_t g_data_buffer[1024];
static uint32_t g_latest_reduction = 0;

static uint8_t g_capture_byte[NPE];  // STG capture (drained by dma_recv)

// Capacity-study guard. The physical host simulator keeps the deployed
// 1,024-plane image, while this runtime limit makes every decoded (including
// REPEAT-strided) scratch access prove that it fits a smaller effective
// budget. It is deliberately fatal: wrapping into the installed tail would
// invalidate a capacity result.
static int g_effective_scratch_depth = MEM_PLANES;
static int g_max_scratch_address = -1;
static bool g_scratch_read[MEM_PLANES];
static bool g_scratch_write[MEM_PLANES];
static const char *g_scratch_report_path = nullptr;

static void scratch_range(int base, int count, bool write, const char *purpose) {
  if (count <= 0) return;
  if (base < 0 || base + count > MEM_PLANES || base + count > g_effective_scratch_depth) {
    std::fprintf(stderr,
        "[hostsim] FATAL: scratch %s range [%d,%d) exceeds effective depth %d\n",
        purpose, base, base + count, g_effective_scratch_depth);
    std::exit(86);
  }
  for (int a = base; a < base + count; ++a) {
    (write ? g_scratch_write : g_scratch_read)[a] = true;
    g_max_scratch_address = std::max(g_max_scratch_address, a);
  }
}

// Match the opt-in RTL width interpretation exactly; legacy LDG stays 1 plane.
#ifdef CEREALS_LDG_TILE_BURST
static constexpr bool k_ldg_tile_burst = true;
#else
static constexpr bool k_ldg_tile_burst = false;
#endif
#ifdef CEREALS_BCAST_INDEXED
static constexpr bool k_bcast_indexed = true;
#else
static constexpr bool k_bcast_indexed = false;
#endif
#ifdef CEREALS_NO_MOV_GAPS
static constexpr bool k_no_mov_gaps = true;
#else
static constexpr bool k_no_mov_gaps = false;
#endif
#ifdef CEREALS_NO_BCAST_WARMUP
static constexpr bool k_no_bcast_warmup = true;
#else
static constexpr bool k_no_bcast_warmup = false;
#endif
static int g_broadcast_pe_index = 0;
static int g_patch_hops = 1;          // PATCH.HOPS register (sequencer reset value 1)
static int ldg_planes(int bits, int src) {
  return k_ldg_tile_burst && ((src & 192) == 192) && bits > 1 && bits + (src & 7) <= 8
      ? bits : 1;
}

static void audit_scratch_access(int bits, int type, int alu, int dest, int src) {
  switch (type) {
    case S_INSTR:
      scratch_range(src, bits, false, "type1 source");
      scratch_range(dest, bits, false, "type1 destination read");
      scratch_range(dest, bits, true, "type1 destination write");
      break;
    case SI_INSTR:
      scratch_range(dest, bits, false, "type1-immediate destination read");
      scratch_range(dest, bits, true, "type1-immediate destination write");
      break;
    case COMM_OP:
      scratch_range(src, bits, false, "NEWS source");
      scratch_range(dest, bits, true, "NEWS destination");
      break;
    case P_OP:
      if (alu == POP_MOVP || alu == 0x8 || alu == 0x9 || alu == 0xA)
        scratch_range(src, 1, false, "predicate source");
      else if (alu == POP_STP)
        scratch_range(src, 1, true, "predicate destination (source encoding field)");
      else if (alu >= 0x4 && alu <= 0x6) {
        scratch_range(dest, 1, false, "predicate evaluation source A");
        scratch_range(src, 1, false, "predicate evaluation source B");
      }
      break;
    case REDUCE_OP:
      scratch_range(src, bits, false, "reduction source");
      break;
    case S_OP:
      if (alu == SOP_LDG) {
        scratch_range(dest, ldg_planes(bits, src), false, "LDG inactive destination");
        scratch_range(dest, ldg_planes(bits, src), true, "LDG destination");
      }
      else if (alu == SOP_STG || alu == 2 /* STG_ASYNC compatibility encoding */)
        scratch_range(dest, 1, false, "STG source");
      else if (alu == SOP_ABS) {
        scratch_range(src, bits, false, "ABS source");
        scratch_range(dest, bits, true, "ABS destination");
      } else if (alu == SOP_SEXT) {
        scratch_range(src, 1, false, "SEXT source");
        scratch_range(dest, bits, true, "SEXT destination");
      } else if (alu == SOP_BCAST_PE) {
        scratch_range(dest, bits, true, "BROADCAST destination");
      } else if (alu == SOP_PATCH_E) {
        scratch_range(src, bits, false, "PATCH.E source");
        scratch_range(dest, bits, false, "PATCH.E inactive destination");
        scratch_range(dest, bits, true, "PATCH.E destination");
      } else if ((alu >= SOP_BCAST_PATCH_NW && alu <= SOP_BCAST_PATCH_SE) || (k_bcast_indexed && alu == 14)) {
        scratch_range(src, bits, false, "BCAST.PATCH source");
        scratch_range(dest, bits, false, "BCAST.PATCH inactive destination");
        scratch_range(dest, bits, true, "BCAST.PATCH destination");
      }
      break;
    case TYPE2_OP:
      if (alu == T2_MAC) {
        scratch_range(src, 1, false, "Type-2 A word");
        scratch_range(dest, 1, false, "Type-2 B word");
      } else if (alu == T2_SCALE_CLIP) {
        scratch_range(dest, 1, true, "Type-2 output word");
      } else if (alu == T2_IMPORT || alu == T2_IMPORT_REPL) {
        scratch_range(src, 8, false, "Type-2 import planes");
        scratch_range(dest, 9, true, "Type-2 import words");
      } else if (alu == T2_EXPORT) {
        scratch_range(src, 9, false, "Type-2 export words");
        scratch_range(dest, 8, true, "Type-2 export planes");
      } else if (alu == T2_START || alu == T2_SYS_STEP) {
        scratch_range(src, 1, false, "systolic A edge word");
        scratch_range(dest, 1, false, "systolic B edge word");
      }
      break;
    default:
      break;
  }
}

static void write_scratch_report() {
  if (!g_scratch_report_path || !g_scratch_report_path[0]) return;
  FILE *f = std::fopen(g_scratch_report_path, "w");
  if (!f) { std::perror(g_scratch_report_path); return; }
  std::fprintf(f, "{\n  \"effective_scratch_depth\": %d,\n  \"max_accessed_address\": %d,\n  \"read_addresses\": [",
               g_effective_scratch_depth, g_max_scratch_address);
  bool comma = false;
  for (int a = 0; a < MEM_PLANES; ++a) if (g_scratch_read[a]) {
    std::fprintf(f, "%s%d", comma ? "," : "", a); comma = true;
  }
  std::fprintf(f, "],\n  \"write_addresses\": ["); comma = false;
  for (int a = 0; a < MEM_PLANES; ++a) if (g_scratch_write[a]) {
    std::fprintf(f, "%s%d", comma ? "," : "", a); comma = true;
  }
  std::fprintf(f, "]\n}\n");
  std::fclose(f);
}

// ── Type-2 (DSP sidecar) architectural state ─────────────────────────────
// Mirrors rtl/patch_2b.sv. Each PATCH owns DSP_PER_PATCH=4 lanes of a 48-bit
// accumulator (the DSP48E2 P register), NOT one per PE — a Type-2 packed word
// is a single 36-bit memory word holding 4 int8 lanes, and the 4 DSPs consume
// those lanes. So P is indexed [patch][lane], and all 64 patches compute in
// lock-step off their own memory.
constexpr int T2_LANES  = 4;
constexpr int T2_PACKW  = 8;    // bits per packed lane
constexpr int T2_NWORDS = 9;    // packed words covering a patch's 36 PEs
constexpr int T2_BITS   = 8;    // bit-planes per int8
constexpr int T2_SHIFT  = 6;    // SCALE_CLIP right-shift (scale_den = 64)
constexpr int NPATCH    = PPA * PPA;
static int64_t g_t2_p[NPATCH][T2_LANES];
// Dedicated packed systolic operand registers. Each entry holds the two int8
// lanes carried east/south by one patch. The four MAC accumulators above are
// physically shared by ordinary Type-2 and SYS.* execution.
static int8_t g_sys_a[NPATCH][2];
static int8_t g_sys_b[NPATCH][2];



// Uploaded program + the [start,end) window execute() runs.
static uint32_t g_prog[8192];
static int g_exec_start = 0;
static int g_exec_end   = 0;

// ── LDG propagation-hazard model (opt-in via CEREALS_SIM_LDG_HAZARD=1) ────
// On real hardware an LDG'd plane takes PPA_SIZE-1 cycles to propagate
// through the systolic input chain, and the sequencer's drain interlock only
// stalls a *subsequent LDG/STG* — NOT an ALU op that reads the LDG'd memory.
// So an LDG followed by an ALU read of that memory in the SAME kernel launch
// reads stale data. Kernels that put the LDG and its consumer in SEPARATE
// execute() calls (place_tokens, the smoke tests) are immune because the host
// round-trip drains the chain. We model that boundary exactly: when enabled,
// LDG writes are buffered and only committed to mem at execute()'s end.
static bool g_ldg_hazard = false;
static std::map<int, std::array<uint8_t, NPE>> g_ldg_pending;

// ── BCAST.PATCH first-bit-plane hazard model (CEREALS_SIM_BCAST_HAZARD=1) ──
// On hardware the FIRST bit-plane of the first BCAST.PATCH in an execute()
// fails to write the non-corner PEs (they keep their previous value) — a
// pipeline warm-up. Every check sampled only NW corners, so this hid until
// the matmul (the only per-PE consumer) exposed it. Modeled here: the first
// BCAST bit-plane per execute() writes the corner PE only.
static bool g_bcast_hazard = false;
static bool g_bcast_primed = false;   // per-execute: set after the 1st bcast plane

static inline int MASK(int a) { return a & 0x3FF; }

// ── micro-cycle accounting (CEREALS_SIM_CYCLES=1) ────────────────────────
// The sequencer expands one instruction into `bits` micro-cycles for the
// bit-serial classes (one clock per bit-plane), 1 for the single-cycle control
// ops, and a fixed sweep for the Type-2 corner-turns. Counting it here gives a
// cycle number derived from the REAL instruction stream rather than a
// hand-built model — the "C++ kernel is the final proof" rule.
//
// Cross-check: build_mac_only_kernel sums to 190 micro-cycles under these
// rules, against the 194 the standalone PoC (qkv_type2_poc.cpp) counts.
static bool     g_count_cycles = false;
static uint64_t g_cycles = 0;

struct UtilizationCount {
  uint64_t instructions = 0, issue_cycles = 0, enabled_pe_bits = 0, mac_slots = 0;
};
static UtilizationCount g_util[8][16];
static bool g_util_enabled = false;
static uint64_t g_util_start = 0;
static uint64_t g_util_launch = 0, g_util_repeat = 0;
static int g_profile_stage = -1, g_profile_kernel = -1;
// stage, submitted kernel address, type, opcode/direction, width; exclusive costs.
using DetailKey = std::array<int, 6>;
static std::map<int, std::vector<int>> g_movement_labels;
static int g_instruction_movement = 0;
// Region tags (AGENT_PLAN P0): per-instruction labels like the movement labels
// above, plus a scoped per-launch default. Codes: 0 untagged, 1 compute,
// 2 boundary, 3 vpred, 4 replicate, 5 io, 6 host-sync. Observation only.
static std::map<int, std::vector<int>> g_region_labels;
static int g_profile_region = 0, g_instruction_region = 0;

// ── per-instruction profiler trace (CEREALS_SIM_ITRACE=<file.gz>) ──────────
// One text record per dynamically executed word, piped through gzip. It only
// reads simulator state, so it cannot change outputs or cycle counts. Record
// layout is documented in tools/profiling/README.md.
//   CEREALS_SIM_ITRACE_VALUES=1 adds per-instruction high-plane redundancy.
static FILE *g_itrace = nullptr;
static bool g_itrace_values = false;
static bool g_itrace_width = false;    // CEREALS_SIM_ITRACE_WIDTH=1: per-PE operand widths
static uint64_t g_itrace_launch = 0;
static int g_itrace_pc = 0;
static uint64_t g_itrace_issue = 0;   // issue cycles of the last tally()
static std::set<uint64_t> g_itrace_programs;
static void itrace_close() { if (g_itrace) { pclose(g_itrace); g_itrace = nullptr; } }
static void itrace_open() {
  static bool tried = false;
  if (tried) return;
  tried = true;
  const char *e = std::getenv("CEREALS_SIM_ITRACE");
  if (!e || !e[0]) return;
  const std::string cmd = std::string("gzip -1 > '") + e + "'";
  g_itrace = popen(cmd.c_str(), "w");
  if (!g_itrace) { std::fprintf(stderr, "[hostsim] cannot open CEREALS_SIM_ITRACE\n"); std::abort(); }
  const char *v = std::getenv("CEREALS_SIM_ITRACE_VALUES");
  g_itrace_values = v && v[0] == '1';
  const char *w = std::getenv("CEREALS_SIM_ITRACE_WIDTH");
  g_itrace_width = w && w[0] == '1';
  std::fprintf(g_itrace, "# cereals-itrace v1 values=%d width=%d\n", int(g_itrace_values), int(g_itrace_width));
  std::atexit(itrace_close);
}
static std::map<DetailKey, UtilizationCount> g_detail;
struct Traffic { int stage, direction, bytes; uint64_t fingerprint; };
static std::vector<Traffic> g_traffic;
static void profile_traffic(int direction, const void *data, int bytes) {
  if (!g_util_enabled) return;
  uint64_t hash = 14695981039346656037ull;
  for (int i=0;i<bytes;++i) { hash ^= static_cast<const uint8_t*>(data)[i]; hash *= 1099511628211ull; }
  g_traffic.push_back({g_profile_stage,direction,bytes,hash});
}
static void detail_cost(int type, int alu, int bits, uint64_t cycles,
                        uint64_t enabled = 0, uint64_t macs = 0) {
  if (!g_util_enabled) return;
  auto &d = g_detail[{g_profile_stage, g_profile_kernel, type, alu, bits, g_instruction_movement}];
  ++d.instructions; d.issue_cycles += cycles;
  d.enabled_pe_bits += enabled; d.mac_slots += macs;
}

// ── host<->fabric traffic accounting ─────────────────────────────────────
// Micro-cycles say nothing about wall-clock on the board: every dma_send is a
// FRAME_BYTES (2304 B) AXI transfer and every execute() is a host round-trip
// (upload + kick + poll). Those dominate real time, so count them separately.
static uint64_t g_dma_send = 0, g_dma_recv = 0, g_exec = 0, g_instr_words = 0;
static uint64_t g_dma_bytes = 0;   // real bytes moved (tile sends are 288 B, not 2304)

// Phase-correct NEWS-WEST defaults to zero inter-macro drain, still 2*bits.
// Explicit legacy replay: CEREALS_SIM_NEWS_DRAIN_CYCLES=7. This is a model
// selector, not a command that changes the running FPGA configuration.
static int g_news_drain_cycles = 0;
// 2026-09-15 sequencer: two-word loop heads and address-specific scalar waits.
// 0 reproduces the preceding fetch/scalar protocol; no hardware is changed.
static bool g_sequencer_optimized = true;
// Opt-in projection for the separately selectable CEREALS_PIPELINED_WEST RTL.
// Default stays on the validated two-pass implementation until implementation.
static bool g_west_pipeline = false;
// RTL-calibrated optional issue stage: capture/reduction fences gain one
// cycle; instruction issue costs and the deployed default stay unchanged.
static bool g_issue_register = false;
static uint64_t g_west_streamed = 0, g_west_fallback = 0, g_west_saved_issue = 0;
static int g_reduction_slot = 0, g_reduction_slots = 1;
// Production-profile timing estimate, calibrated with freshly encoded cocotb
// kernels (2026-09-06). This is not a cycle-accurate RTL model: in particular
// arbitrary overlap and queued launch boundaries still need RTL measurement.
static uint64_t g_news_ready = 0, g_capture_ready = 0, g_reduction_ready = 0;
static constexpr int SOP_STG_COMPAT = 2; // existing STG_ASYNC encoding
// September 6 calibration: LDG issues in 10 cycles, STG hands off in 9,
// and REDUCE's final write is 13 cycles after stream retirement. Independent
// instructions can hide that tail; kernel completion and scalar readers wait.
// ── scratchpad-port activity (ASIC power model, 2026-08-21) ────────────────
// Per VALID micro-cycle each patch's mirrored macro pair does 2 port-A reads
// (one per instance; the ASIC overlay gates en_a on instruction-valid — the
// FPGA ties it high, which would add pure idle-read power) and, on writing
// cycles, 2 port-B writes (mirrored). Counted per macro ACCESS (one 36-bit
// word), per patch; multiply by 64 patches when composing chip energy.
static uint64_t g_sp_reads = 0, g_sp_writes = 0;   // per-patch macro accesses
static inline void sp_access(int reads, int writes) {
  g_sp_reads += (uint64_t)reads; g_sp_writes += (uint64_t)writes;
}

static inline void tally(int bits, int type, int alu, int src, int dest) {
  if (!g_count_cycles) return;
  int c;
  switch (type) {
    case S_INSTR: case SI_INSTR:
      c = bits ? bits : 1;             // exact NOP occupies one issue cycle
      if (type == S_INSTR && alu == ALU_DIVSTEP) c = bits + 1;  // sign capture
      break;
    case COMM_OP:
      c = (alu == NEWS_WEST) ? 2 * (bits ? bits : 0) : (bits ? bits : 0);
      // iob60 / cereals-v1 builds follow simulation/cereals/timing.py (one registered-mode setup cycle on top:
      // 2 b + 1 legacy, b + 2 pipelined). The deployed-build costs above keep their 6 Sep calibration.
      if (kIob60 && alu == NEWS_WEST && bits > 0) c = 2 * bits + 1;
      if (g_west_pipeline && alu == NEWS_WEST && bits > 0) {
        const bool forward_overlap = dest > src && dest < src + bits;
        if (!forward_overlap) c = kIob60 ? bits + 2 : bits + 1; // one trailing writeback cycle per macro
        if (g_util_enabled) {
          if (forward_overlap) ++g_west_fallback;
          else { ++g_west_streamed; g_west_saved_issue += bits - 1; }
        }
      }
      break;
    case S_OP:
      if (k_bcast_indexed && alu == 13) c = 1;
      else if (alu == SOP_PATCH_HOPS) c = 1;
      else if (alu == SOP_PATCH_E && sim_env_on("CEREALS_NO_PATCH_MOVE")) c = 1;   // removed: NOP
      else if (alu == SOP_PATCH_E) c = (bits ? bits : 1) * (g_patch_hops + 1);
      // LDG / STG follow the patch columns (timing.py: patches + 2 / patches + 1; 10 / 9 at 8 x 8, 12 / 11 at 10 x 10)
      else if (alu == SOP_LDG) c = ((src >> 6) & 1) ? ldg_planes(bits, src) + 2 : PPA + 2;
      else if (alu == SOP_STG || alu == SOP_STG_COMPAT) c = PPA + 1;
      else if (alu == SOP_ABS || alu == SOP_BCAST_PE) c = bits + 1;
      else c = bits ? bits : 1;
      break;
    case REDUCE_OP:
      c = PPA + 4 + PPA * bits;        // measured stream cost, not late writes (12 + 8 b at 8 x 8; timing.py)
      break;
    case TYPE2_OP:
      // START / MAC / SCALE_CLIP retire in one micro-cycle (the DSP does the
      // work). The corner-turns run the sequencer's staged sweep:
      // T2_BITS reads + T2_NWORDS writes = 17, and IMPORT.REPL is 17 too
      // (8 reads + a 9-long write run) — see research/archive/development_notes/encoder_m5_type2_spec.md.
      c = (alu == T2_IMPORT || alu == T2_EXPORT || alu == T2_IMPORT_REPL || alu == T2_IMPORT_REPL_SEL) ? 17 : 1;
      break;
    default:
      c = 1;
      break;
  }
  const bool store = type == S_OP && (alu == SOP_STG || alu == SOP_STG_COMPAT);
  if (g_util_enabled) {
    auto &u = g_util[type & 7][alu & 15];
    ++u.instructions;
    u.issue_cycles += c;
    if (type == S_INSTR || type == SI_INSTR) {
      uint64_t enabled = 0;
      for (int p = 0; p < NPE; ++p) enabled += g_pred[p] != 0;
      u.enabled_pe_bits += enabled * bits;
    }
    if (type == TYPE2_OP && alu == T2_MAC)
      u.mac_slots += NPATCH * T2_LANES;
  }
  uint64_t enabled = 0;
  if (g_util_enabled) {
    for (int p = 0; p < NPE; ++p) enabled += g_pred[p] != 0;
    detail_cost(type, alu, bits, c, enabled * bits,
                type == TYPE2_OP && alu == T2_MAC ? NPATCH * T2_LANES : 0);
  }
  auto wait_until = [](uint64_t ready, int cause) {
    if (ready > g_cycles) { detail_cost(-2, cause, 0, ready - g_cycles); g_cycles = ready; }
  };
  if (store || (type == S_OP && alu == SOP_LDG) || type == REDUCE_OP)
    wait_until(g_capture_ready, 0);
  if (type == COMM_OP) wait_until(g_news_ready, 1);
  const bool scalar_dependency = !g_sequencer_optimized ||
      (((src - g_reduction_slot) & 1023) < g_reduction_slots);
  if (type == REDUCE_OP || (type == S_OP && alu == SOP_BCAST_PE && scalar_dependency))
    wait_until(g_reduction_ready, 2);
  g_cycles += (uint64_t)c;
  g_itrace_issue = (uint64_t)c;
  if (store) g_capture_ready = g_cycles + 18 + int(g_issue_register);
  if (type == REDUCE_OP) {
    g_reduction_ready = g_cycles + 13 + int(g_issue_register); // not a cycle-accurate row model
    g_reduction_slot = dest & 1023;
    g_reduction_slots = (alu & 4) ? 8 : 1;
  }
  if (type == COMM_OP && alu == NEWS_WEST) g_news_ready = g_cycles + g_news_drain_cycles;

  // scratchpad accesses for this macro (per patch, both mirrored instances):
  // every executing micro-cycle reads port A on both instances (2 reads);
  // writing micro-cycles write port B on both (2 writes).
  switch (type) {
    case S_INSTR:                       // ALU op: bits cycles, each reads 2 planes + writes 1
      sp_access(2 * bits, 2 * bits); break;
    case SI_INSTR:                      // immediate: read-modify dest
      sp_access(2 * bits, 2 * bits); break;
    case COMM_OP:                       // NEWS: read src per cycle, write dest per cycle
      sp_access(2 * c, 2 * bits); break;
    case P_OP: case PI_OP:              // predicate ops: 1 read, no plane write
      sp_access(2, 0); break;
    case REDUCE_OP:                     // streams bits planes out, 1 result write
      sp_access(2 * (bits ? bits : 1), 2); break;
    case S_OP:
      if (k_bcast_indexed && alu == 13) break;
      if (alu == SOP_PATCH_HOPS) break;
      if (alu == SOP_LDG)      sp_access(0, 2 * ldg_planes(bits, src));            // One write per loaded plane, both mirrors.
      else if (alu == SOP_STG || alu == SOP_STG_COMPAT) sp_access(2 * 1, 0);
      else                      sp_access(2 * (bits ? bits : 1), 2 * (bits ? bits : 1)); // ABS/SEXT/BCAST
      break;
    case TYPE2_OP:
      if (alu == T2_IMPORT || alu == T2_IMPORT_REPL || alu == T2_IMPORT_REPL_SEL)
        sp_access(2 * 8, 2 * 9);                                                 // 8 plane reads, 9 word writes
      else if (alu == T2_EXPORT)                     sp_access(2 * 9, 2 * 8);   // 9 word reads, 8 plane writes
      else                                            sp_access(2, 2);           // START/MAC/SCALE_CLIP touch operands
      break;
    default: break;
  }
}

// Read packed lane `l` of the 36-bit word at `addr` in patch `pi`, as int8.
// Bit p of a memory word belongs to PE p of that patch (row-major), and a
// packed lane occupies bits [l*8 +: 8] — the same word, reinterpreted.
static inline int t2_read_lane(int addr, int pi, int l) {
  int py = pi / PPA, px = pi % PPA;
  const uint8_t *m = g_mem[MASK(addr)];
  int v = 0;
  for (int b = 0; b < T2_PACKW; ++b) {
    int bit = l * T2_PACKW + b;                 // bit index within the word
    int p = (py * N + bit / N) * W + (px * N + bit % N);
    v |= (m[p] & 1) << b;
  }
  return (v & 0x80) ? (v - 256) : v;            // int8
}

// Type-2 word writes on the RTL bypass the predicate mux and write the FULL
// 36-bit word: lanes into bits 0..31 and ZEROS into bits 32..35 (PEs 32..35 of
// that plane). Model exactly that (2026-08-16, found by the RTL trace replay:
// hostsim used to leave PEs 32..35 stale and honour the predicate).
static inline void t2_write_lane(int addr, int pi, int l, int val) {
  int py = pi / PPA, px = pi % PPA;
  uint8_t *m = g_mem[MASK(addr)];
  for (int b = 0; b < T2_PACKW; ++b) {
    int bit = l * T2_PACKW + b;
    int p = (py * N + bit / N) * W + (px * N + bit % N);
    m[p] = (uint8_t)(((uint8_t)val >> b) & 1);
  }
  if (l == 0) {                                   // once per word: clear bits 32..35
    for (int bit = T2_LANES * T2_PACKW; bit < N * N; ++bit) {
      int p = (py * N + bit / N) * W + (px * N + bit % N);
      m[p] = 0;
    }
  }
}
// The deployed Type-2 accumulator is signed 24-bit state even though the host
// uses int64_t for convenient arithmetic.
static inline int64_t t2_wrap(int64_t value) {
  constexpr uint64_t mask = (uint64_t{1} << 24) - 1;
  uint64_t wrapped = (uint64_t)value & mask;
  return (wrapped & (uint64_t{1} << 23))
      ? (int64_t)(wrapped - (uint64_t{1} << 24))
      : (int64_t)wrapped;
}

// Fold the RTL's column-skewed wavefront into one architectural SYS issue,
// matching FunctionalCPUSimulatorGridNumpy._advance_systolic_operands().
static void advance_systolic_operands(int a_addr, int b_addr) {
  int8_t old_b[NPATCH][2];
  std::memcpy(old_b, g_sys_b, sizeof(old_b));

  for (int py = 0; py < PPA; ++py) {
    int edge = py * PPA;
    int8_t a0 = (int8_t)t2_read_lane(a_addr, edge, 0);
    int8_t a1 = (int8_t)t2_read_lane(a_addr, edge, 1);
    for (int px = 0; px < PPA; ++px) {
      int pi = py * PPA + px;
      g_sys_a[pi][0] = a0;
      g_sys_a[pi][1] = a1;
    }
  }

  for (int px = 0; px < PPA; ++px) {
    int edge = px;
    g_sys_b[px][0] = (int8_t)t2_read_lane(b_addr, edge, 0);
    g_sys_b[px][1] = (int8_t)t2_read_lane(b_addr, edge, 1);
    for (int py = 1; py < PPA; ++py) {
      int pi = py * PPA + px;
      int prev = (py - 1) * PPA + px;
      g_sys_b[pi][0] = old_b[prev][0];
      g_sys_b[pi][1] = old_b[prev][1];
    }
  }
}


// Sign-extend a 10-bit field to int (REPEAT strides are signed 10-bit).
static inline int sext10(int v) {
  v &= 0x3FF;
  return (v & 0x200) ? (v - 0x400) : v;
}

// Bits-swept macros carry (width - 1). Other families keep their legacy raw
// field because the sequencer ignores it.
static inline int macro_width(int raw_bits, int type, int alu, int src) {
  bool swept = (k_ldg_tile_burst && type == S_OP && alu == SOP_LDG && (src & 192) == 192) || type == S_INSTR || type == SI_INSTR ||
               type == REDUCE_OP || type == COMM_OP ||
               (type == S_OP && ((k_bcast_indexed && alu == 14) || alu == SOP_ABS || alu == SOP_SEXT ||
                                 alu == SOP_BCAST_PE || alu == SOP_PATCH_E ||
                                 (alu >= SOP_BCAST_PATCH_NW &&
                                  alu <= SOP_BCAST_PATCH_SE)));
  return swept ? raw_bits + 1 : raw_bits;
}

static inline int itrace_popcount() {
  int n = 0;
  for (int p = 0; p < NPE; ++p) n += g_pred[p] != 0;
  return n;
}
// Predicate granularity seen by the memory: patches whose 36 PEs are all
// disabled, and 9-PE byte lanes (bits 9l..9l+8 of the patch word, the BRAM
// byte-write-enable granularity) that are all disabled.
static void itrace_predicate_shape(int &patches_off, int &lanes_off) {
  patches_off = lanes_off = 0;
  for (int pi = 0; pi < NPATCH; ++pi) {
    const int py = pi / PPA, px = pi % PPA;
    int lane_on[4] = {0, 0, 0, 0}, on = 0;
    for (int bit = 0; bit < N * N; ++bit) {
      const int p = (py * N + bit / N) * W + (px * N + bit % N);
      if (g_pred[p]) { ++on; ++lane_on[bit / 9]; }
    }
    patches_off += on == 0;
    for (int l = 0; l < 4; ++l) lanes_off += lane_on[l] == 0;
  }
}
// High planes of [dest, dest+bits) that are zero in every PE, and high planes
// that repeat the plane below in every PE (redundant sign extension).
static void itrace_redundancy(int dest, int bits, int &zero_top, int &sign_top) {
  zero_top = sign_top = 0;
  bool zero_run = true, sign_run = true;
  for (int i = bits - 1; i >= 0 && (zero_run || sign_run); --i) {
    const uint8_t *plane = g_mem[MASK(dest + i)];
    const uint8_t *below = i > 0 ? g_mem[MASK(dest + i - 1)] : nullptr;
    bool all_zero = true, same = below != nullptr;
    for (int p = 0; p < NPE; ++p) {
      all_zero = all_zero && plane[p] == 0;
      same = same && plane[p] == below[p];
      if (!all_zero && !same) break;
    }
    zero_run = zero_run && all_zero; sign_run = sign_run && same;
    zero_top += zero_run; sign_top += sign_run;
  }
}
static bool itrace_writes_value(int type, int alu) {
  return type == S_INSTR || type == SI_INSTR || type == COMM_OP ||
         (type == S_OP && (alu == SOP_ABS || alu == SOP_SEXT || alu == SOP_BCAST_PE ||
                           (alu >= SOP_BCAST_PATCH_NW && alu <= SOP_BCAST_PATCH_SE) ||
                           alu == 14 || alu == SOP_PATCH_E));
}
static int g_itrace_patches_off = 0, g_itrace_lanes_off = 0;   // shape before this instruction
// CEREALS_SIM_ITRACE_WIDTH=1 (with CEREALS_SIM_ITRACE): per S/SI/NEWS macro, the planes each
// enabled PE needs, from its operand and result values. A b-plane window of one PE needs
// b - z planes as unsigned (z = top planes that are 0) and b - s as signed (s = top planes
// that repeat the plane below). "Conservative" takes the larger (less waste is claimed),
// "optimistic" the smaller. The macro's per-PE need is the maximum over the windows it reads
// (Rd for two-operand ALU ops, Rs or an SI immediate) and writes. Appended to the I record:
// wmax_c, wsum_c, wmax_o, wsum_o (max and sum over enabled PEs; -1 when not logged).
// Observation only.
static std::vector<uint8_t> g_w_need_c(NPE), g_w_need_o(NPE);
static int g_w_max_c = -1, g_w_max_o = -1;
static long long g_w_sum_c = -1, g_w_sum_o = -1;
static void width_window(int base, int bits, int n_valid, bool sx) {
  // Planes >= n_valid read as 0 (or plane n_valid-1 when sx); n_valid = bits when unmodified.
  for (int p = 0; p < NPE; ++p) {
    auto plane_at = [&](int k) -> uint8_t {
      if (k >= n_valid) return sx ? g_mem[MASK(base + n_valid - 1)][p] : 0;
      return g_mem[MASK(base + k)][p];
    };
    int zero_run = 0, sign_run = 0; bool zr = true, sr = true;
    for (int i = bits - 1; i >= 0 && (zr || sr); --i) {
      const uint8_t v = plane_at(i);
      zr = zr && v == 0;
      sr = sr && i > 0 && v == plane_at(i - 1);
      zero_run += zr; sign_run += sr;
    }
    const int nu = bits - zero_run, ns = bits - sign_run;
    g_w_need_c[p] = std::max<uint8_t>(g_w_need_c[p], (uint8_t)std::max(nu, ns));
    g_w_need_o[p] = std::max<uint8_t>(g_w_need_o[p], (uint8_t)std::min(nu, ns));
  }
}
static bool width_logged(int type) { return type == S_INSTR || type == SI_INSTR || type == COMM_OP; }
// Before execution: the operand windows.
static void width_before(int bits, int type, int alu, int dest, int src, int xop_n, bool xop_sx) {
  g_w_max_c = g_w_max_o = -1; g_w_sum_c = g_w_sum_o = -1;
  if (!g_itrace_width || bits <= 0 || !width_logged(type)) return;
  std::fill(g_w_need_c.begin(), g_w_need_c.end(), 0);
  std::fill(g_w_need_o.begin(), g_w_need_o.end(), 0);
  const bool unary = type == S_INSTR && (alu == ALU_MOV || alu == ALU_NOT || alu == ALU_NEG || alu == 0x5);
  if (type == S_INSTR) {
    if (!unary) width_window(dest, bits, bits, false);
    width_window(src, bits, xop_n ? std::min(xop_n, bits) : bits, xop_sx);
  } else if (type == SI_INSTR) {
    width_window(dest, bits, bits, false);
    int imm_bits = 0;
    for (int v = src & 0x3FF; v; v >>= 1) ++imm_bits;
    imm_bits = std::min(imm_bits, bits);
    for (int p = 0; p < NPE; ++p) {
      g_w_need_c[p] = std::max<uint8_t>(g_w_need_c[p], (uint8_t)imm_bits);
      g_w_need_o[p] = std::max<uint8_t>(g_w_need_o[p], (uint8_t)imm_bits);
    }
  }
  g_w_max_c = 0;   // marks "logged"
}
// After execution: the written window, then the reduction over PEs enabled before the macro.
static void width_after(int bits, int written, const std::vector<uint8_t> &enabled) {
  if (g_w_max_c < 0) return;
  width_window(written, bits, bits, false);
  int mc = 0, mo = 0; long long sc = 0, so = 0;
  for (int p = 0; p < NPE; ++p) {
    if (!enabled[p]) continue;
    mc = std::max<int>(mc, g_w_need_c[p]); mo = std::max<int>(mo, g_w_need_o[p]);
    sc += g_w_need_c[p]; so += g_w_need_o[p];
  }
  g_w_max_c = mc; g_w_max_o = mo; g_w_sum_c = sc; g_w_sum_o = so;
}
static void itrace_instruction(int bits, int type, int alu, int dest, int src,
                               int pred_pop, uint64_t cycle_before) {
  const uint64_t wait = g_cycles - cycle_before - g_itrace_issue;
  int zero_top = -1, sign_top = -1;
  if (g_itrace_values && bits > 0 && itrace_writes_value(type, alu))
    itrace_redundancy(dest, bits, zero_top, sign_top);
  std::fprintf(g_itrace, "I,%llu,%d,%08x,%d,%d,%d,%d,%d,%d,%llu,%llu,%llu,%d,%d,%d,%d,%d,%d",
               (unsigned long long)g_itrace_launch, g_itrace_pc, g_prog[g_itrace_pc],
               type, alu, bits, dest, src, pred_pop,
               (unsigned long long)cycle_before, (unsigned long long)wait,
               (unsigned long long)g_itrace_issue, g_instruction_region,
               g_instruction_movement, zero_top, sign_top, g_itrace_patches_off, g_itrace_lanes_off);
  if (g_itrace_width)
    std::fprintf(g_itrace, ",%d,%lld,%d,%lld", g_w_max_c, g_w_sum_c, g_w_max_o, g_w_sum_o);
  std::fputc('\n', g_itrace);
  g_w_max_c = g_w_max_o = -1; g_w_sum_c = g_w_sum_o = -1;
}

// io-boost XOP prefix (sequencer.sv): latched by P_OP alu 3, consumed by the
// next macro of any kind; it modifies only an S/SI macro (not DIVSTEP).
struct XopPrefix { bool valid = false, sx = false, three = false; int n = 0, c = 0; };
static XopPrefix g_xop, g_xop_active;
static const uint8_t g_zero_plane[NPE] = {};
// Three-address macros run in place on Rd (see exec_prefixed), so their source
// is read from a snapshot: a source window below Rd would otherwise see planes
// the in-place pass already overwrote, which the RTL never writes.
static std::vector<std::array<uint8_t, NPE>> g_xop_src;
static inline const uint8_t *src_plane(int src, int i) {
  const XopPrefix &x = g_xop_active;
  if (x.valid && x.n && i >= x.n) {
    if (!x.sx) return g_zero_plane;
    i = x.n - 1;
  }
  if (x.valid && x.three && i < (int)g_xop_src.size()) return g_xop_src[i].data();
  return g_mem[MASK(src + i)];
}

// ── one fully-decoded (post-stride) instruction ──────────────────────────
static void exec_decoded_impl(int bits, int type, int alu, int dest, int src) {
  audit_scratch_access(bits, type, alu, dest, src);
  tally(bits, type, alu, src, dest);
  switch (type) {
    case S_INSTR: {  // reg-reg ALU: mem[dest] <op> mem[src], 2-address
      // alu_block.sv aliases 8/9/10 to OR/AND/XOR and 5 to the same pass-A
      // mode as MOV. Undefined encodings must not degrade into an accidental
      // XOR in the host model.
      int aop = (alu >= 0x8 && alu <= 0xA) ? alu - 0x8 : alu;
      if (aop == 0x5) aop = ALU_MOV;
      const bool valid = aop == ALU_OR || aop == ALU_AND || aop == ALU_XOR ||
                         aop == ALU_ADD || aop == ALU_SUB || aop == ALU_NEG ||
                         aop == ALU_NOT || aop == ALU_MOV || aop == ALU_DIVSTEP;
      if (!valid) {
        sim_unmodelled("S_INSTR", type, alu, bits, dest, src);
        break;
      }

      if (aop == ALU_DIVSTEP) {
        // io-boost DIVSTEP: the window's sign before the step (its top plane)
        // selects Rd + Rs (negative) or Rd - Rs; predicated writes.
        static uint8_t sign[NPE];
        const uint8_t *top = g_mem[MASK(dest + bits - 1)];
        for (int p = 0; p < NPE; ++p) { sign[p] = top[p]; g_carry[p] = (uint8_t)(1u - sign[p]); }
        for (int i = 0; i < bits; ++i) {
          uint8_t *d = g_mem[MASK(dest + i)];
          const uint8_t *s = g_mem[MASK(src + i)];
          for (int p = 0; p < NPE; ++p) {
            const int s2 = s[p] ^ (1 - sign[p]);
            const int total = d[p] + s2 + g_carry[p];
            g_carry[p] = (uint8_t)((total >> 1) & 1);
            if (g_pred[p]) d[p] = (uint8_t)(total & 1);
          }
        }
      } else if (aop == ALU_MOV) {
        for (int i = 0; i < bits; ++i) {
          uint8_t *d = g_mem[MASK(dest + i)];
          const uint8_t *s = src_plane(src, i);
          for (int p = 0; p < NPE; ++p) if (g_pred[p]) d[p] = s[p];
        }
      } else if (aop == ALU_NOT) {
        for (int i = 0; i < bits; ++i) {
          uint8_t *d = g_mem[MASK(dest + i)];
          const uint8_t *s = src_plane(src, i);
          for (int p = 0; p < NPE; ++p) if (g_pred[p]) d[p] = (uint8_t)(1u - s[p]);
        }
      } else if (aop == ALU_ADD || aop == ALU_SUB || aop == ALU_NEG) {
        for (int p = 0; p < NPE; ++p)
          g_carry[p] = (aop == ALU_ADD) ? 0 : 1;  // SUB/NEG: carry-in = 1
        for (int i = 0; i < bits; ++i) {
          uint8_t *d = g_mem[MASK(dest + i)];     // also s1 for ADD/SUB
          const uint8_t *s = src_plane(src, i);
          for (int p = 0; p < NPE; ++p) {
            int s2;
            int s1;
            if (aop == ALU_ADD) { s1 = d[p];      s2 = s[p]; }
            else if (aop == ALU_SUB) { s1 = d[p]; s2 = 1 - s[p]; }
            else { s1 = 0;                         s2 = 1 - s[p]; }  // NEG: -src
            int total = s1 + s2 + g_carry[p];
            g_carry[p] = (uint8_t)((total >> 1) & 1);
            if (g_pred[p]) d[p] = (uint8_t)(total & 1);
          }
        }
      } else {  // OR / AND / XOR
        for (int i = 0; i < bits; ++i) {
          uint8_t *d = g_mem[MASK(dest + i)];
          const uint8_t *s = src_plane(src, i);
          for (int p = 0; p < NPE; ++p) {
            if (!g_pred[p]) continue;
            if (aop == ALU_OR)       d[p] = (uint8_t)(d[p] | s[p]);
            else if (aop == ALU_AND) d[p] = (uint8_t)(d[p] & s[p]);
            else                     d[p] = (uint8_t)(d[p] ^ s[p]);
          }
        }
      }
      break;
    }

    case SI_INSTR: {  // immediate ALU: mem[dest] <op> imm (imm = raw src field)
      const int imm = src;  // 10-bit, zero-extended past bit 9
      int aop = (alu >= 0x8 && alu <= 0xA) ? alu - 0x8 : alu;
      if (aop == 0x5) aop = ALU_MOV;
      const bool valid = aop == ALU_OR || aop == ALU_AND || aop == ALU_XOR ||
                         aop == ALU_ADD || aop == ALU_SUB || aop == ALU_NEG ||
                         aop == ALU_NOT || aop == ALU_MOV;
      if (!valid) {
        sim_unmodelled("SI_INSTR", type, alu, bits, dest, src);
        break;
      }

      if (aop == ALU_MOV || aop == ALU_NOT) {
        for (int i = 0; i < bits; ++i) {
          uint8_t bit = (uint8_t)((i < 10) ? ((imm >> i) & 1) : 0);
          if (aop == ALU_NOT) bit = (uint8_t)(1u - bit);
          uint8_t *d = g_mem[MASK(dest + i)];
          for (int p = 0; p < NPE; ++p) if (g_pred[p]) d[p] = bit;
        }
      } else if (aop == ALU_ADD || aop == ALU_SUB || aop == ALU_NEG) {
        for (int p = 0; p < NPE; ++p) g_carry[p] = (aop == ALU_ADD) ? 0 : 1;
        for (int i = 0; i < bits; ++i) {
          int ib = (i < 10) ? ((imm >> i) & 1) : 0;
          uint8_t *d = g_mem[MASK(dest + i)];
          for (int p = 0; p < NPE; ++p) {
            int s1 = (aop == ALU_NEG) ? 0 : d[p];
            int s2 = (aop == ALU_ADD) ? ib : (1 - ib);
            int total = s1 + s2 + g_carry[p];
            g_carry[p] = (uint8_t)((total >> 1) & 1);
            if (g_pred[p]) d[p] = (uint8_t)(total & 1);
          }
        }
      } else {  // immediate OR / AND / XOR
        for (int i = 0; i < bits; ++i) {
          int ib = (i < 10) ? ((imm >> i) & 1) : 0;
          uint8_t *d = g_mem[MASK(dest + i)];
          for (int p = 0; p < NPE; ++p) {
            if (!g_pred[p]) continue;
            if (aop == ALU_OR)       d[p] = (uint8_t)(d[p] | ib);
            else if (aop == ALU_AND) d[p] = (uint8_t)(d[p] & ib);
            else                     d[p] = (uint8_t)(d[p] ^ ib);
          }
        }
      }
      break;
    }

    case COMM_OP: {  // NEWS shift; alu = direction
      for (int i = 0; i < bits; ++i) {
        const uint8_t *s = g_mem[MASK(src + i)];
        uint8_t *d = g_mem[MASK(dest + i)];
        // NEWS is architecturally simultaneous within a plane. Without this
        // snapshot an in-place SOUTH/EAST walk reads values already written by
        // the host loop and smears one edge across the grid.
        std::array<uint8_t, NPE> source_snapshot;
        if (s == d) {
          std::memcpy(source_snapshot.data(), s, NPE);
          s = source_snapshot.data();
        }
        for (int r = 0; r < W; ++r) {
          for (int c = 0; c < W; ++c) {
            int p = r * W + c;
            if (!g_pred[p]) continue;
            uint8_t v = 0;  // edges shift in 0 (numpy _execute_news_step)
            if (alu == NEWS_NORTH) { if (r + 1 < W) v = s[(r + 1) * W + c]; }
            else if (alu == NEWS_SOUTH) { if (r - 1 >= 0) v = s[(r - 1) * W + c]; }
            else if (alu == NEWS_EAST)  { if (c - 1 >= 0) v = s[r * W + (c - 1)]; }
            else /* WEST */             { if (c + 1 < W) v = s[r * W + (c + 1)]; }
            d[p] = v;
          }
        }
      }
      break;
    }

    case REDUCE_OP: {
      const int rop = alu & 0x3;
      const bool row_variant = (alu & 0x4) != 0;
      const uint32_t value_mask = bits == 32
          ? UINT32_MAX : ((uint32_t{1} << bits) - 1u);

      auto reduce_rows = [&](int first_row, int last_row) {
        uint32_t result = rop == 1 ? value_mask : 0u;
        for (int r = first_row; r < last_row; ++r) {
          for (int c = 0; c < W; ++c) {
            int p = r * W + c;
            if (!g_pred[p]) continue;  // identities are SUM/OR/XOR=0, AND=all ones
            uint32_t value = 0;
            for (int b = 0; b < bits; ++b)
              value |= uint32_t(g_mem[MASK(src + b)][p] & 1u) << b;
            if (rop == 0)      result += value;  // uint32 wrap = REDUCTION_WIDTH 32
            else if (rop == 1) result &= value;
            else if (rop == 2) result |= value;
            else               result ^= value;
          }
        }
        return result;
      };

      if (row_variant) {
        for (int py = 0; py < PPA; ++py) {
          uint32_t result = reduce_rows(py * N, (py + 1) * N);
          g_data_buffer[(dest + py) & 0x3FF] = result;
          g_latest_reduction = result;
        }
      } else {
        uint32_t result = reduce_rows(0, W);
        g_data_buffer[dest & 0x3FF] = result;
        g_latest_reduction = result;
      }
      break;
    }

    case P_OP: {  // predicate register ops
      if (alu == POP_SETP) {
        std::memset(g_pred, 1, sizeof(g_pred));
      } else if (alu == 0x2) {  // INVP: state-only XOR with all ones
        for (int p = 0; p < NPE; ++p) g_pred[p] ^= 1u;
      } else if (alu == POP_MOVP) {
        const uint8_t *s = g_mem[MASK(src)];
        for (int p = 0; p < NPE; ++p) g_pred[p] = (uint8_t)(s[p] & 1);
      } else if (alu == POP_STP) {  // SET_ADDR_FROM_PRED: set bit where pred
        // The deployed sequencer routes instr_base_src to the STP write port.
        uint8_t *d = g_mem[MASK(src)];
        for (int p = 0; p < NPE; ++p) if (g_pred[p]) d[p] = 1;
      } else if (alu >= 0x4 && alu <= 0x6) {  // EVALP OR / AND / XOR
        const uint8_t *a = g_mem[MASK(dest)];
        const uint8_t *b = g_mem[MASK(src)];
        int op = alu & 0x3;
        for (int p = 0; p < NPE; ++p) {
          if (op == 0)      g_pred[p] = (uint8_t)(a[p] | b[p]);
          else if (op == 1) g_pred[p] = (uint8_t)(a[p] & b[p]);
          else              g_pred[p] = (uint8_t)(a[p] ^ b[p]);
        }
      } else if (alu == 0x9) {  // ANDP
        const uint8_t *s = g_mem[MASK(src)];
        for (int p = 0; p < NPE; ++p) g_pred[p] = (uint8_t)(g_pred[p] & s[p]);
      } else if (alu == 0x8) {  // ORP
        const uint8_t *s = g_mem[MASK(src)];
        for (int p = 0; p < NPE; ++p) g_pred[p] = (uint8_t)(g_pred[p] | s[p]);
      } else if (alu == 0xA) {  // XORP
        const uint8_t *s = g_mem[MASK(src)];
        for (int p = 0; p < NPE; ++p) g_pred[p] = (uint8_t)(g_pred[p] ^ s[p]);
      } else if (alu == 0x3) {  // XOP prefix: src is the raw (unstrided) field
        g_xop = XopPrefix{true, (src & 0x20) != 0, (src & 0x40) != 0, src & 0x1F, dest};
      } else {
        sim_unmodelled("P_OP", type, alu, bits, dest, src);
      }
      break;
    }

    case PI_OP: {
      if (alu > 0x2) {
        sim_unmodelled("PI_OP", type, alu, bits, dest, src);
        break;
      }
      // RTL bit ordering: dest[y] is the patch-local row bit and src[x] is
      // the column bit. Bit zero names row/column zero in every 6x6 patch.
      for (int r = 0; r < W; ++r) {
        int row_bit = (dest >> (r % N)) & 1;
        for (int c = 0; c < W; ++c) {
          int col_bit = (src >> (c % N)) & 1;
          int p = r * W + c;
          if (alu == ALU_OR)       g_pred[p] = (uint8_t)(row_bit | col_bit);
          else if (alu == ALU_AND) g_pred[p] = (uint8_t)(row_bit & col_bit);
          else                     g_pred[p] = (uint8_t)(row_bit ^ col_bit);
        }
      }
      break;
    }

    case S_OP: {  // misc PE ops; alu = sub-opcode
      switch (alu) {
        case SOP_LDG: {  // mem[dest] = bit `src` of the host input byte
          // src layout: [2:0] bit index, [5:3] tile, [6] tile mode.
          // LDG.TILE t (2026-08-16 geometry, research/archive/development_notes/queue_flow_control_spec.md):
          // columns 6t..6t+5 of each patch-row group of the head frame are
          // broadcast to every patch column. dma_send_tile replicates rows
          // at input time, matching current input_column_memory RTL. One tile frame carries 8
          // distinct operands. Plain LDG on a tile frame still gives patch
          // column c the tile of column band c (the old bcast_fill result;
          // dma_send_tile replicates the rows here).
          int bi = src & 0x7;
          int tsel = (src >> 3) & 0x7;
          bool tmode = ((src >> 6) & 1) != 0;
          // cereals-v1: src[8] is band bit 3 on arrays with more than 8 patch columns (bands 8, 9 at 60 x 60);
          // smaller arrays ignore it, as the RTL does. A band beyond the array is undefined on the hardware.
          if (W / N > 8) tsel |= ((src >> 8) & 1) << 3;
          if (tmode && tsel >= W / N) {
            std::fprintf(stderr, "[hostsim] LDG.TILE band %d is outside the %d patch columns (undefined on the "
                         "hardware)\n", tsel, W / N);
            std::abort();
          }
          static uint8_t tile_view[NPE];
          const uint8_t *srcbytes = g_input_byte;
          if (tmode) {
            for (int r = 0; r < W; ++r)
              for (int c = 0; c < W; ++c)
                tile_view[r * W + c] = g_input_byte[r * W + tsel * N + (c % N)];
            srcbytes = tile_view;
          }
          for (int b = 0; b < ldg_planes(bits, src); ++b) {
            int plane = MASK(dest + b);
            int input_bit = bi + b;
            // A completed input frame clocks the selected bit into the private
            // data_register; only the mirrored-memory write is predicate gated.
            // With no frame ever staged, RTL emits no propagation pulse and the
            // register retains its previous STG/LDG value.
            if (g_input_loaded)
              for (int p = 0; p < NPE; ++p)
                g_data_register[p] = (uint8_t)((srcbytes[p] >> input_bit) & 1);
            if (g_ldg_hazard) {
              // Defer: stage where(pred, ldgbit, current mem) into the pending
              // buffer; it becomes visible only at execute()'s end.
              std::array<uint8_t, NPE> &buf = g_ldg_pending[plane];
              const uint8_t *cur = g_mem[plane];
              for (int p = 0; p < NPE; ++p)
                buf[p] = g_pred[p] ? g_data_register[p] : cur[p];
            } else {
              uint8_t *d = g_mem[plane];
              for (int p = 0; p < NPE; ++p)
                if (g_pred[p]) d[p] = g_data_register[p];
            }
          }
          break;
        }
        case SOP_STG:
        case SOP_STG_COMPAT: {  // STG: source is in DEST field, bit_idx in src
          const int bi = src & 0x7;
          const uint8_t *s = g_mem[MASK(dest)];
          for (int p = 0; p < NPE; ++p) {
            // Predicate-disabled PEs retain patch_2b.data_register. Capture sees
            // the complete resulting plane, not merely the active predicate.
            if (g_pred[p]) g_data_register[p] = s[p];
            if (g_data_register[p]) g_capture_byte[p] |= (uint8_t)(1u << bi);
            else                    g_capture_byte[p] &= (uint8_t)~(1u << bi);
          }
          break;
        }
        case SOP_ABS: {  // mem[dest..] = |signed bits-bit mem[src..]|
          const uint32_t mask = bits == 32
              ? UINT32_MAX : ((uint32_t{1} << bits) - 1u);
          for (int p = 0; p < NPE; ++p) {
            uint32_t u = 0;
            for (int i = 0; i < bits; ++i)
              u |= uint32_t(g_mem[MASK(src + i)][p] & 1u) << i;
            const bool sign = ((u >> (bits - 1)) & 1u) != 0;
            const uint32_t a = sign ? ((~u + 1u) & mask) : u;
            for (int i = 0; i < bits; ++i)
              if (g_pred[p]) g_mem[MASK(dest + i)][p] = (uint8_t)((a >> i) & 1u);
          }
          break;
        }
        case SOP_SEXT: {  // broadcast the single src bit into bits planes
          const uint8_t *s = g_mem[MASK(src)];
          for (int i = 0; i < bits; ++i) {
            uint8_t *d = g_mem[MASK(dest + i)];
            for (int p = 0; p < NPE; ++p) if (g_pred[p]) d[p] = s[p];
          }
          break;
        }
        case SOP_BCAST_PE: {
          const uint32_t value = g_data_buffer[src & 0x3FF];
          for (int i = 0; i < bits; ++i) {
            uint8_t *d = g_mem[MASK(dest + i)];
            const uint8_t bit = (uint8_t)((value >> i) & 1u);
            for (int p = 0; p < NPE; ++p) if (g_pred[p]) d[p] = bit;
          }
          break;
        }
        case SOP_PATCH_HOPS:
          if (sim_removed(false, "PATCH.HOPS", type, alu, bits, dest, src, g_pc_base + g_itrace_pc)) break;
          g_patch_hops = (src & 0xF) ? (src & 0xF) : 1;
          break;
        case SOP_PATCH_E: {
          if (sim_removed(false, "PATCH.E", type, alu, bits, dest, src, g_pc_base + g_itrace_pc)) break;
          // Plane by plane, as every RTL patch column retires them: latch, shift k patches east
          // (zeros at the west edge), predicated write.
          static uint8_t moved[NPE];
          const int shift = g_patch_hops * N;
          for (int k = 0; k < bits; ++k) {
            const uint8_t *s = g_mem[MASK(src + k)];
            for (int y = 0; y < W; ++y)
              for (int x = 0; x < W; ++x)
                moved[y * W + x] = x >= shift ? s[y * W + x - shift] : 0;
            uint8_t *d = g_mem[MASK(dest + k)];
            for (int p = 0; p < NPE; ++p) if (g_pred[p]) d[p] = moved[p];
          }
          break;
        }
        case 13:
          if (!k_bcast_indexed) { sim_unmodelled("S_OP", type, alu, bits, dest, src); break; }
          g_broadcast_pe_index = src & 63;
          break;
        case 14:
          if (!k_bcast_indexed) { sim_unmodelled("S_OP", type, alu, bits, dest, src); break; }
          for (int k = 0; k < bits; ++k) {
            auto *d = g_mem[MASK(dest+k)];
            const auto *s = g_mem[MASK(src+k)];
            for (int py=0; py<PPA; ++py) for (int px=0; px<PPA; ++px) {
              uint8_t value = g_broadcast_pe_index < N*N
                  ? s[(py*N+g_broadcast_pe_index/N)*W+px*N+g_broadcast_pe_index%N] : 0;
              for (int y=0; y<N; ++y) for (int x=0; x<N; ++x) {
                int p=(py*N+y)*W+px*N+x;
                if (g_pred[p]) d[p]=value;
              }
            }
          }
          break;
        case SOP_BCAST_PATCH_NW:
        case SOP_BCAST_PATCH_NE:
        case SOP_BCAST_PATCH_SW:
        case SOP_BCAST_PATCH_SE: {
          int dy = 0, dx = 0;
          if (alu == SOP_BCAST_PATCH_NE) { dy = 0;     dx = N - 1; }
          else if (alu == SOP_BCAST_PATCH_SW) { dy = N - 1; dx = 0; }
          else if (alu == SOP_BCAST_PATCH_SE) { dy = N - 1; dx = N - 1; }
          for (int k = 0; k < bits; ++k) {
            const uint8_t *s = g_mem[MASK(src + k)];
            uint8_t *d = g_mem[MASK(dest + k)];
            // HW hazard: the first BCAST bit-plane of the execute() writes only
            // the corner PE; non-corner PEs keep their old value.
            bool drop_noncorner = g_bcast_hazard && !g_bcast_primed;
            g_bcast_primed = true;
            for (int py = 0; py < PPA; ++py) {
              for (int px = 0; px < PPA; ++px) {
                int r0 = py * N, c0 = px * N;
                uint8_t corner = s[(r0 + dy) * W + (c0 + dx)];
                for (int rr = 0; rr < N; ++rr)
                  for (int cc = 0; cc < N; ++cc) {
                    int p = (r0 + rr) * W + (c0 + cc);
                    bool is_corner = (rr == dy && cc == dx);
                    if (drop_noncorner && !is_corner) continue;
                    if (g_pred[p]) d[p] = corner;
                  }
              }
            }
          }
          break;
        }
        default:
          // REPEAT.L0/L1 are expanded by the sequencer model before reaching here.
          if (alu != SOP_REPEAT_L0 && alu != 7 /* REPEAT.L1, not in encoding.h */)
            sim_unmodelled("S_OP", type, alu, bits, dest, src);
          break;
      }
      break;
    }

    case TYPE2_OP: {  // Type-2 DSP sidecar (rtl/patch_2b.sv), alu = sub-op
      switch (alu) {
        case T2_START: {
          // Seed every lane's P with the round bias 2^(s-1). The bias lives in
          // the accumulator, not in SCALE_CLIP — "round-in-DSP".
          for (int pi = 0; pi < NPATCH; ++pi)
            for (int l = 0; l < T2_LANES; ++l)
              g_t2_p[pi][l] = (int64_t)1 << (T2_SHIFT - 1);
          // SYS.INIT shares START's deployed encoding. The same instruction
          // also captures the first A/B edge pairs, but performs no multiply.
          advance_systolic_operands(src, dest);
          break;
        }
        case T2_MAC: {
          // P += A * B. A is addressed by the SRC field, B by the DEST field
          // (the sidecar reads B off the mirrored BRAM port). Raw products, no
          // per-product rounding — that is the whole point of single-round.
          for (int pi = 0; pi < NPATCH; ++pi)
            for (int l = 0; l < T2_LANES; ++l)
              g_t2_p[pi][l] = t2_wrap(
                  g_t2_p[pi][l] + (int64_t)t2_read_lane(src, pi, l) *
                                      (int64_t)t2_read_lane(dest, pi, l));
          break;
        }
        case T2_SYS_STEP: {
          if (sim_removed(true, "SYS.STEP", type, alu, bits, dest, src, g_pc_base + g_itrace_pc)) break;
          // Four physical lanes are the 2x2 outer product
          // {a0*b0, a0*b1, a1*b0, a1*b1}. Multiply the operand registers
          // installed by the previous SYS instruction, then advance them.
          for (int pi = 0; pi < NPATCH; ++pi)
            for (int l = 0; l < T2_LANES; ++l) {
              const int ay = l / 2;
              const int bx = l % 2;
              g_t2_p[pi][l] = t2_wrap(
                  g_t2_p[pi][l] + (int64_t)g_sys_a[pi][ay] * g_sys_b[pi][bx]);
            }
          advance_systolic_operands(src, dest);
          break;
        }
        case T2_SCALE_CLIP: {
          // clip8(P >> s), arithmetic shift, into one packed word at DEST.
          // P is NOT cleared — the next START is what reseeds it.
          for (int pi = 0; pi < NPATCH; ++pi)
            for (int l = 0; l < T2_LANES; ++l) {
              int64_t v = g_t2_p[pi][l] >> T2_SHIFT;
              if (v > 127) v = 127;
              if (v < -128) v = -128;
              t2_write_lane(dest, pi, l, (int)v);
            }
          break;
        }
        case T2_IMPORT:
        case T2_IMPORT_REPL: {
          // T2_BITS bit-planes at SRC -> packed words at DEST.
          // Lane l of word m carries PE (m*4 + l)'s int8, assembled from bit
          // plane b of that PE. IMPORT_REPL builds ONLY word 0 and stamps it
          // across all T2_NWORDS destinations — valid exactly when the source
          // is lane-replicated, which the caller guarantees.
          // CORNER_TURN_STYLE=0 (the shipped bitstreams): IMPORT.REPL takes the
          // staged path, i.e. it IS a full IMPORT (word m <- PEs 4m..4m+3). Only
          // STYLE=1 builds word 0 and stamps it. On a lane-replicated source the
          // two are identical (the encoder's only use); on non-uniform data the
          // board showed the STYLE=0 result (suite M2/M3, 2026-08-16), so model
          // that. Set CEREALS_SIM_CT_STYLE=1 to model the build-register style.
          static int ct_style = -1;
          if (ct_style < 0) { const char *e = std::getenv("CEREALS_SIM_CT_STYLE"); ct_style = (e && e[0] == '1') ? 1 : 0; }
          int nwords = (alu == T2_IMPORT_REPL && ct_style == 1) ? 1 : T2_NWORDS;
          for (int pi = 0; pi < NPATCH; ++pi) {
            int py = pi / PPA, px = pi % PPA;
            for (int m = 0; m < nwords; ++m)
              for (int l = 0; l < T2_LANES; ++l) {
                int pe = m * T2_LANES + l;
                if (pe >= N * N) continue;
                int p = (py * N + pe / N) * W + (px * N + pe % N);
                int v = 0;
                for (int b = 0; b < T2_BITS; ++b)
                  v |= (g_mem[MASK(src + b)][p] & 1) << b;
                int sv = (v & 0x80) ? (v - 256) : v;
                if (alu == T2_IMPORT_REPL && ct_style == 1) {
                  for (int w2 = 0; w2 < T2_NWORDS; ++w2)
                    t2_write_lane(dest + w2, pi, l, sv);
                } else {
                  t2_write_lane(dest + m, pi, l, sv);
                }
              }
          }
          break;
        }
        case T2_IMPORT_REPL_SEL: {
          // cereals-v1 (Type-2 sub-op 8): every lane of every packed word = the BCAST.SELECT PE's int8 of its
          // patch (planes SRC..SRC+7); then the select advances by one PE, wrapping at the patch size. Same words
          // in both corner-turn styles. Without CEREALS_BCAST_INDEXED the RTL uses PE 0.
          if (!kIob60) { sim_unmodelled("TYPE2", type, alu, bits, dest, src); break; }
          const int sel = k_bcast_indexed ? g_broadcast_pe_index : 0;
          for (int pi = 0; pi < NPATCH; ++pi) {
            int py = pi / PPA, px = pi % PPA;
            int sv = 0;
            if (sel < N * N) {
              int p = (py * N + sel / N) * W + (px * N + sel % N), v = 0;
              for (int b = 0; b < T2_BITS; ++b) v |= (g_mem[MASK(src + b)][p] & 1) << b;
              sv = (v & 0x80) ? (v - 256) : v;
            }
            for (int m = 0; m < T2_NWORDS; ++m)
              for (int l = 0; l < T2_LANES; ++l) t2_write_lane(dest + m, pi, l, sv);
          }
          if (k_bcast_indexed) g_broadcast_pe_index = (g_broadcast_pe_index >= N * N - 1) ? 0 : g_broadcast_pe_index + 1;
          break;
        }
        case T2_EXPORT: {
          // T2_NWORDS packed words at SRC -> T2_BITS bit-planes at DEST.
          for (int b = 0; b < T2_BITS; ++b) {
            uint8_t *d = g_mem[MASK(dest + b)];
            for (int pi = 0; pi < NPATCH; ++pi) {
              int py = pi / PPA, px = pi % PPA;
              for (int m = 0; m < T2_NWORDS; ++m)
                for (int l = 0; l < T2_LANES; ++l) {
                  int pe = m * T2_LANES + l;
                  if (pe >= N * N) continue;
                  int p = (py * N + pe / N) * W + (px * N + pe % N);
                  // RTL EXPORT writes the whole plane, predicate ignored
                  d[p] = (uint8_t)((t2_read_lane(src + m, pi, l) >> b) & 1);
                }
            }
          }
          break;
        }
        default:
          sim_unmodelled("TYPE2_OP", type, alu, bits, dest, src);
          break;
      }
      break;
    }

    default:
      break;
  }
}

// An S/SI macro under an XOP prefix. Three-address form runs the macro in
// place, then moves the result to C and restores Rd; predicated-off PEs keep
// Rd's planes, so C = pred ? Rd op Rs : Rd as in the RTL's write path.
static void exec_prefixed(int bits, int type, int alu, int dest, int src, const XopPrefix &x) {
  if (type == S_INSTR && alu == ALU_DIVSTEP) {
    std::fprintf(stderr, "[hostsim] FATAL: XOP before DIVSTEP is undefined\n");
    std::abort();
  }
  g_xop_active = x;
  if (!x.three) {
    exec_decoded_impl(bits, type, alu, dest, src);
  } else {
    std::vector<std::array<uint8_t, NPE>> old(bits), res(bits);
    for (int i = 0; i < bits; ++i) std::memcpy(old[i].data(), g_mem[MASK(dest + i)], NPE);
    g_xop_src.assign(type == S_INSTR ? bits : 0, {});
    for (size_t i = 0; i < g_xop_src.size(); ++i)
      std::memcpy(g_xop_src[i].data(), g_mem[MASK(src + (int)i)], NPE);
    exec_decoded_impl(bits, type, alu, dest, src);
    g_xop_src.clear();
    for (int i = 0; i < bits; ++i) std::memcpy(res[i].data(), g_mem[MASK(dest + i)], NPE);
    for (int i = 0; i < bits; ++i) std::memcpy(g_mem[MASK(dest + i)], old[i].data(), NPE);
    for (int i = 0; i < bits; ++i) std::memcpy(g_mem[MASK(x.c + i)], res[i].data(), NPE);
  }
  g_xop_active = XopPrefix{};
}

static void exec_decoded(int bits, int type, int alu, int dest, int src) {
  const XopPrefix prefix = g_xop;
  g_xop = XopPrefix{};
  const bool prefixed = prefix.valid && (type == S_INSTR || type == SI_INSTR);
  if (!g_itrace) {
    if (prefixed) exec_prefixed(bits, type, alu, dest, src, prefix);
    else exec_decoded_impl(bits, type, alu, dest, src);
    return;
  }
  const int pred_pop = itrace_popcount();
  itrace_predicate_shape(g_itrace_patches_off, g_itrace_lanes_off);
  static std::vector<uint8_t> enabled(NPE);
  if (g_itrace_width) {
    for (int p = 0; p < NPE; ++p) enabled[p] = g_pred[p] != 0;
    width_before(bits, type, alu, dest, src, prefixed ? prefix.n : 0, prefixed && prefix.sx);
  }
  const uint64_t before = g_cycles;
  if (prefixed) exec_prefixed(bits, type, alu, dest, src, prefix);
  else exec_decoded_impl(bits, type, alu, dest, src);
  if (g_itrace_width) width_after(bits, prefixed && prefix.three ? prefix.c : dest, enabled);
  itrace_instruction(bits, type, alu, dest, src, pred_pop, before);
}

// Run the uploaded program window [start,end), expanding both hardware loop
// levels. Address offsets accumulate across L1 -> L0 nesting. The RTL makes
// one deliberate exception: an SI source field is literal immediate data, so
// repeat source strides never alter it.
static void run_program(int start, int end) {
  g_xop = XopPrefix{};                  // a prefix never crosses kernels
  auto labels = g_movement_labels.find(g_profile_kernel);
  auto regions = g_region_labels.find(g_profile_kernel);
  auto label_instruction = [&](int pc) {
    int offset = pc - start;
    g_instruction_movement = labels != g_movement_labels.end() && offset >= 0 &&
                             offset < (int)labels->second.size()
        ? labels->second[offset] : 0;
    const int tagged = regions != g_region_labels.end() && offset >= 0 &&
                       offset < (int)regions->second.size() ? regions->second[offset] : 0;
    g_instruction_region = tagged ? tagged : g_profile_region;
    g_itrace_pc = pc;
  };

  std::function<void(int, int, int, int)> execute_range;
  execute_range = [&](int begin, int limit, int dest_offset, int source_offset) {
    int pc = begin;
    while (pc < limit) {
      label_instruction(pc);
      const uint32_t word = g_prog[pc];
      const int raw_bits = (word >> 27) & 0x1F;
      const int type = (word >> 24) & 0x7;
      const int alu = (word >> 20) & 0xF;
      const int raw_dest = (word >> 10) & 0x3FF;
      const int raw_src = word & 0x3FF;

      if (type == S_OP && (alu == SOP_REPEAT_L0 || alu == 7)) {
        if (pc + 1 >= limit) {
          std::fprintf(stderr, "[hostsim] FATAL: truncated REPEAT header at word %d\n", pc);
          std::abort();
        }
        const int iterations = raw_dest + 1;
        const int body_len = raw_src + 1;
        const uint32_t strides = g_prog[pc + 1];
        const int destination_stride = sext10((int)((strides >> 22) & 0x3FF));
        const int source_stride = sext10((int)((strides >> 12) & 0x3FF));
        const int body_begin = pc + 2;
        const int body_end = body_begin + body_len;
        if (body_end > limit) {
          std::fprintf(stderr,
              "[hostsim] FATAL: REPEAT body [%d,%d) exceeds containing range [%d,%d)\n",
              body_begin, body_end, begin, limit);
          std::abort();
        }

        if (g_itrace)
          std::fprintf(g_itrace, "R,%llu,%d,%08x,%d,%d,%llu,%d\n",
                       (unsigned long long)g_itrace_launch, pc, word, iterations, body_len,
                       (unsigned long long)g_cycles, g_instruction_region);
        g_xop = XopPrefix{};                // a REPEAT header consumes a prefix
        if (g_count_cycles) g_cycles += 2;  // header + stride word
        if (g_util_enabled) { g_util_repeat += 2; detail_cost(-1, 1, 0, 2); }
        for (int it = 0; it < iterations; ++it) {
          // Cached loop heads remove the legacy two-cycle taken-edge refill.
          if (!g_sequencer_optimized && g_count_cycles && it != 0 && body_len > 1)
            g_cycles += 2;
          if (!g_sequencer_optimized && g_util_enabled && it != 0 && body_len > 1) {
            g_util_repeat += 2;
            detail_cost(-1, 1, 0, 2);
          }
          execute_range(
              body_begin, body_end,
              (dest_offset + it * destination_stride) & 0x3FF,
              (source_offset + it * source_stride) & 0x3FF);
        }
        pc = body_end;
        continue;
      }

      const int dest = (raw_dest + dest_offset) & 0x3FF;
      // sequencer.sv explicitly selects raw_source for SI immediate ALU ops;
      // PI masks, LDG/STG selectors, Type-2 addresses, and all other sources
      // receive the combined L0/L1 source offset.
      const bool xop_word = type == P_OP && alu == 0x3;
      const int src = (type == SI_INSTR || xop_word)
          ? raw_src : ((raw_src + source_offset) & 0x3FF);
      if (word == 0) {
        g_xop = XopPrefix{};
        const uint64_t before = g_cycles;
        const int pred_pop = g_itrace ? itrace_popcount() : 0;
        if (g_itrace) itrace_predicate_shape(g_itrace_patches_off, g_itrace_lanes_off);
        tally(0, type, alu, src, dest);  // exact NOP still occupies one word
        if (g_itrace) itrace_instruction(0, type, alu, dest, src, pred_pop, before);
      }
      else
        exec_decoded(macro_width(raw_bits, type, alu, src),
                     type, alu, dest, src);
      ++pc;
    }
  };

  g_instruction_movement = 0;
  if (g_itrace) {
    ++g_itrace_launch;
    uint64_t hash = 14695981039346656037ull;
    for (int i = start; i < end; ++i) { hash ^= g_prog[i]; hash *= 1099511628211ull; }
    if (g_itrace_programs.insert(hash).second) {
      std::fprintf(g_itrace, "W,%016llx,%d", (unsigned long long)hash, end - start);
      for (int i = start; i < end; ++i) std::fprintf(g_itrace, ",%08x", g_prog[i]);
      std::fputc('\n', g_itrace);
    }
    std::fprintf(g_itrace, "L,%llu,%016llx,%d,%d,%d,%d,%d,%llu\n",
                 (unsigned long long)g_itrace_launch, (unsigned long long)hash, start, end,
                 g_profile_stage, g_profile_kernel, g_profile_region,
                 (unsigned long long)g_cycles);
  }
  // Host round trips (or the queue's inter-kernel drain) settle the NEWS wave.
  g_news_ready = g_cycles;
  if (g_count_cycles) g_cycles += 2; // measured command startup/termination overhead
  if (g_util_enabled) { g_util_launch += 2; detail_cost(-1, 0, 0, 2); }
  execute_range(start, end, 0, 0);
  g_instruction_movement = 0;
  if (g_count_cycles) {
    const auto retire = std::max({g_cycles, g_capture_ready, g_reduction_ready});
    detail_cost(-2, 3, 0, retire - g_cycles);
    g_cycles = retire;
  }
  if (g_itrace)
    std::fprintf(g_itrace, "E,%llu,%llu\n", (unsigned long long)g_itrace_launch,
                 (unsigned long long)g_cycles);
}

static void reset_architecture() {
  std::memset(g_mem, 0, sizeof(g_mem));
  std::memset(g_pred, 1, sizeof(g_pred));  // patch_2b reset value
  std::memset(g_carry, 0, sizeof(g_carry));
  std::memset(g_input_byte, 0, sizeof(g_input_byte));
  g_input_loaded = false;
  std::memset(g_data_register, 0, sizeof(g_data_register));
  std::memset(g_data_buffer, 0, sizeof(g_data_buffer));
  std::memset(g_capture_byte, 0, sizeof(g_capture_byte));
  std::memset(g_t2_p, 0, sizeof(g_t2_p));
  std::memset(g_sys_a, 0, sizeof(g_sys_a));
  std::memset(g_sys_b, 0, sizeof(g_sys_b));
  g_latest_reduction = 0;
  g_broadcast_pe_index = 0;
  g_patch_hops = 1;
  g_ldg_pending.clear();
}

}  // namespace

// ── Register model used by driver.h's inline reg_rd/reg_wr ────────────────
#ifndef CEREALS_IMEM_WORDS
#define CEREALS_IMEM_WORDS 8192
#endif
extern "C" uint32_t Xil_In32(uintptr_t addr) {
  const uintptr_t base = XPAR_HARDWARE_ACCELERATOR_0_BASEADDR;
  if (addr < base) return 0;
  const uint32_t word = (uint32_t)((addr - base) / 4u);
  if (word == cereals::REG_STATUS) return 1u;  // ready
  if (word == cereals::REG_REDUC) {
    if (g_itrace) std::fprintf(g_itrace, "D,%llu,S,4,%d\n", (unsigned long long)g_itrace_launch, g_profile_stage);
    return g_latest_reduction;
  }
  if (word == cereals::REG_ID) return 42u;
  return 0;
}
extern "C" void Xil_Out32(uintptr_t addr, uint32_t value) {
  const uintptr_t base = XPAR_HARDWARE_ACCELERATOR_0_BASEADDR;
  if (addr < base) return;
  const uint32_t word = (uint32_t)((addr - base) / 4u);
  const uint32_t data_base = cereals::REG_INSTR + CEREALS_IMEM_WORDS;
  if (word >= data_base && word < data_base + 1024u) {
    g_data_buffer[(word - data_base) & 0x3FFu] = value;
    if (g_itrace) std::fprintf(g_itrace, "D,%llu,B,4,%d\n", (unsigned long long)g_itrace_launch, g_profile_stage);
  }
}

// ── driver.h public API ──────────────────────────────────────────────────
namespace cereals {

static void trace_open();
int  driver_init() {
  reset_architecture();
  itrace_open();
  g_driver_inited = true;
  const char *depth = std::getenv("CEREALS_EFFECTIVE_SCRATCH_DEPTH");
  g_effective_scratch_depth = depth ? std::atoi(depth) : MEM_PLANES;
  if (g_effective_scratch_depth < 1 || g_effective_scratch_depth > MEM_PLANES) {
    std::fprintf(stderr, "[hostsim] FATAL: CEREALS_EFFECTIVE_SCRATCH_DEPTH must be in 1..%d\n", MEM_PLANES);
    return -6;
  }
  std::memset(g_scratch_read, 0, sizeof(g_scratch_read));
  std::memset(g_scratch_write, 0, sizeof(g_scratch_write));
  g_max_scratch_address = -1;
  g_scratch_report_path = std::getenv("CEREALS_SIM_SCRATCH_REPORT");
  static bool scratch_report_registered = false;
  if (!scratch_report_registered) {
    std::atexit(write_scratch_report);
    scratch_report_registered = true;
  }
  trace_open();
  const char *e = std::getenv("CEREALS_SIM_LDG_HAZARD");
  g_ldg_hazard = (e && e[0] == '1');
  const char *eb = std::getenv("CEREALS_SIM_BCAST_HAZARD");
  g_bcast_hazard = (eb && eb[0] == '1');
  // Cycle counting is ON by default since the board-model profiler needs it
  // (cost is one add per instruction). CEREALS_SIM_CYCLES=0 disables.
  const char *ec = std::getenv("CEREALS_SIM_CYCLES");
  g_count_cycles = !(ec && ec[0] == '0');
  const char *nd = std::getenv("CEREALS_SIM_NEWS_DRAIN_CYCLES");
  if (nd && std::strcmp(nd,"0") && std::strcmp(nd,"7")) {
    std::fprintf(stderr,"CEREALS_SIM_NEWS_DRAIN_CYCLES must be 0 (phase-correct) or 7 (legacy)\n");
    return 1;
  }
  g_news_drain_cycles = nd ? std::atoi(nd) : 0;
  const char *so = std::getenv("CEREALS_SIM_SEQUENCER_OPT");
  if (so && std::strcmp(so,"0") && std::strcmp(so,"1")) {
    std::fprintf(stderr,"CEREALS_SIM_SEQUENCER_OPT must be 0 (legacy fetch/scalar) or 1 (optimized)\n");
    return 1;
  }
  g_sequencer_optimized = !so || so[0] == '1';
  const char *wp = std::getenv("CEREALS_SIM_WEST_PIPELINE");
  if (wp && std::strcmp(wp,"0") && std::strcmp(wp,"1")) {
    std::fprintf(stderr,"CEREALS_SIM_WEST_PIPELINE must be 0 or 1\n"); return 1;
  }
  g_west_pipeline = wp ? wp[0] == '1' : kIob60;   // iob60 / cereals-v1 images are built with CEREALS_PIPELINED_WEST
  const char *ir = std::getenv("CEREALS_SIM_ISSUE_REG");
  if (ir && std::strcmp(ir,"0") && std::strcmp(ir,"1")) {
    std::fprintf(stderr,"CEREALS_SIM_ISSUE_REG must be 0 or 1\n"); return 1;
  }
  g_issue_register = ir && ir[0] == '1';
  if (g_west_pipeline && g_news_drain_cycles != 0) {
    std::fprintf(stderr,"Pipelined WEST requires the zero-drain phase protocol\n"); return 1;
  }
  g_reduction_slot = 0; g_reduction_slots = 1;

  g_cycles = 0;
  g_news_ready = g_capture_ready = g_reduction_ready = 0;
  return 0;
}

// Micro-cycles retired since driver_init(). Host-sim only — the Vitis driver
// has no equivalent, so callers must guard with CEREALS_HOST_SIM.
uint64_t sim_cycles() { return g_cycles; }
int sim_profile_stage(int stage) { int old = g_profile_stage; g_profile_stage = stage; return old; }
size_t sim_queue_pending();
// Marker fields: launches executed so far, label, kernels queued but not yet run.
void sim_itrace_mark(const char *label) {
  if (g_itrace)
    std::fprintf(g_itrace, "M,%llu,%s,%zu\n", (unsigned long long)g_itrace_launch, label,
                 sim_queue_pending());
}
void sim_utilization_begin() {
  sim_itrace_mark("begin");
  g_detail.clear();
  g_traffic.clear(); g_traffic.reserve(100000);
  for (auto &row : g_util) for (auto &u : row) u = UtilizationCount{};
  g_util_start = g_cycles;
  g_util_launch = g_util_repeat = 0;
  g_west_streamed = g_west_fallback = g_west_saved_issue = 0;
  g_util_enabled = std::getenv("CEREALS_SIM_PROFILE") != nullptr;
  if (g_util_enabled && !g_count_cycles) {
    std::fprintf(stderr, "Utilization requires cycle accounting enabled\n");
    std::exit(2);
  }
}
void sim_utilization_end() {
  sim_itrace_mark("end");
  if (!g_util_enabled) return;
  g_util_enabled = false;
  std::string model_path = std::string(std::getenv("CEREALS_SIM_PROFILE")) + ".model.json";
  FILE *model = std::fopen(model_path.c_str(), "w");
  if (!model) { std::perror(model_path.c_str()); std::exit(2); }
  std::fprintf(model, "{\"issue_register\":%d,\"news_west_issue_cycles_per_bit\":%s,\"news_west_pipeline\":%d,\"west_streamed_macros\":%llu,\"west_fallback_macros\":%llu,\"west_saved_issue_cycles\":%llu,\"news_west_inter_macro_drain_cycles\":%d,\"sequencer_optimized\":%d,\"repeat_taken_edge_cycles\":%d,\"ldg_tile_burst\":%d,\"ldg_tile_burst_encoding\":\"src7_width_minus_one_v2\",\"bcast_indexed\":%d,\"no_mov_gaps\":%d,\"no_bcast_warmup\":%d,\"queued_handoff_modeled\":false,\"evidence\":\"simulator_modeled\"}\n", int(g_issue_register), g_west_pipeline ? "null" : "2", int(g_west_pipeline), (unsigned long long)g_west_streamed, (unsigned long long)g_west_fallback, (unsigned long long)g_west_saved_issue, g_news_drain_cycles, int(g_sequencer_optimized), g_sequencer_optimized ? 0 : 2, int(k_ldg_tile_burst), int(k_bcast_indexed), int(k_no_mov_gaps), int(k_no_bcast_warmup));
  std::fclose(model);
  std::string path = std::string(std::getenv("CEREALS_SIM_PROFILE")) + ".detail.csv";
  FILE *detail = std::fopen(path.c_str(), "w");
  if (!detail) { std::perror(path.c_str()); std::exit(2); }
  std::fprintf(detail, "stage,kernel,type,alu,bits,movement,instructions,modeled_cycles,predicate_enabled_pe_bits,mac_slots\n");
  for (const auto &entry : g_detail) {
    const auto &k = entry.first; const auto &v = entry.second;
    std::fprintf(detail, "%d,%d,%d,%d,%d,%d,%llu,%llu,%llu,%llu\n", k[0],k[1],k[2],k[3],k[4],k[5],
      (unsigned long long)v.instructions,(unsigned long long)v.issue_cycles,
      (unsigned long long)v.enabled_pe_bits,(unsigned long long)v.mac_slots);
  }
  if (std::fclose(detail)) { std::perror("detail close"); std::exit(2); }
  path = std::string(std::getenv("CEREALS_SIM_PROFILE")) + ".traffic.csv";
  FILE *traffic = std::fopen(path.c_str(), "w");
  if (!traffic) { std::perror(path.c_str()); std::exit(2); }
  std::fprintf(traffic,"stage,direction,bytes,payload_fnv1a64\n");
  for (const auto &t: g_traffic) std::fprintf(traffic,"%d,%d,%d,%016llx\n",t.stage,t.direction,t.bytes,(unsigned long long)t.fingerprint);
  if (std::fclose(traffic)) { std::perror("traffic close"); std::exit(2); }
  FILE *f = std::fopen(std::getenv("CEREALS_SIM_PROFILE"), "w");
  if (!f) { std::perror("CEREALS_SIM_PROFILE"); std::exit(2); }
  std::fprintf(f, "type,alu,instructions,issue_cycles,predicate_enabled_pe_bits,issued_int8_mac_slots,total_modeled_cycles\n");
  // Synthetic type -1 rows account for sequencer overhead, not ISA opcodes.
  std::fprintf(f, "-1,0,0,%llu,0,0,%llu\n-1,1,0,%llu,0,0,%llu\n",
      (unsigned long long)g_util_launch, (unsigned long long)(g_cycles - g_util_start),
      (unsigned long long)g_util_repeat, (unsigned long long)(g_cycles - g_util_start));
  for (int t = 0; t < 8; ++t) for (int a = 0; a < 16; ++a) {
    const auto &u = g_util[t][a];
    if (u.instructions) std::fprintf(f, "%d,%d,%llu,%llu,%llu,%llu,%llu\n", t, a,
        (unsigned long long)u.instructions, (unsigned long long)u.issue_cycles,
        (unsigned long long)u.enabled_pe_bits, (unsigned long long)u.mac_slots,
        (unsigned long long)(g_cycles - g_util_start));
  }
  if (std::fclose(f)) { std::perror("CEREALS_SIM_PROFILE close"); std::exit(2); }
}
uint64_t sim_sp_reads()  { return g_sp_reads;  }
uint64_t sim_sp_writes() { return g_sp_writes; }
// Host-simulator-only architectural state hooks used by the differential
// harness. They bypass no instruction behavior; they only establish/read the
// identical initial and final state on both independent implementations.
void sim_reset_architecture() { reset_architecture(); }
void sim_set_plane(int addr, const uint8_t *values) {
  std::memcpy(g_mem[MASK(addr)], values, NPE);
}
void sim_set_predicate(const uint8_t *values) {
  std::memcpy(g_pred, values, NPE);
}
void sim_set_capture(const uint8_t *values) {
  std::memcpy(g_capture_byte, values, NPE);
}
const uint8_t *sim_plane(int addr) { return g_mem[MASK(addr)]; }
const uint8_t *sim_predicate() { return g_pred; }
const uint8_t *sim_capture() { return g_capture_byte; }
uint32_t sim_data_word(int slot) { return g_data_buffer[slot & 0x3FF]; }
uint64_t sim_dma_send()    { return g_dma_send; }
uint64_t sim_dma_recv()    { return g_dma_recv; }
uint64_t sim_executes()    { return g_exec; }
uint64_t sim_instr_words() { return g_instr_words; }
uint64_t sim_dma_bytes()   { return g_dma_bytes; }
bool wait_ready(int /*timeout*/) { return true; }

uint32_t g_gaps_inserted = 0;
uint32_t g_gap_warnings  = 0;

// ── queue mode (research/archive/development_notes/queue_flow_control_spec.md) ────────────────────────
// hostsim executes every kernel synchronously, so queue mode changes nothing
// functionally; it records what the board driver would do (pushes, frames,
// sync points) so the BOARD MODEL can price the pipelined schedule.
// The queue is MODELLED FAITHFULLY (2026-08-16): pushed kernels are executed
// lazily; a kernel containing an LDG runs only when a complete frame is in the
// frame FIFO and pops it when done; a kernel containing an STG runs only when
// no captured frame is awaiting unload (out_pending) and sets it. dma_send
// pushes frames (capacity FRAMES=2 — a third one with no consumer is the
// board's DMA-blocking condition and is reported as a driver error), dma_recv
// drains the queue and unloads. So a firmware ordering bug (frame/kernel
// mismatch, two STG-kernels before a readback) shows up here, not on silicon.
// ── command-stream trace (CEREALS_SIM_TRACE=<file>) ────────────────────
// Records exactly what the board driver would issue, in order: frames
// ("F"/"T" full/tile, hex bytes), kernels ("K", the words), readbacks ("R",
// the expected 2304 bytes). tests/rtl/replay_trace_test.py replays it against
// the RTL in queue mode and diffs every readback — the definitive
// hostsim-vs-silicon-semantics check without a board.
static FILE *g_trace = nullptr;
static long  g_trace_max = 0, g_trace_n = 0;      // CEREALS_SIM_TRACE_MAX records (0 = all)
static bool  g_trace_addr = false;                 // optional command-address annotation
static int   g_tm_lo = -1, g_tm_hi = -1;          // CEREALS_SIM_TRACE_MEM=lo,hi snapshots
static void trace_open() {
  static bool tried = false;
  if (tried) return;
  tried = true;
  const char *e = std::getenv("CEREALS_SIM_TRACE");
  if (e && e[0]) g_trace = std::fopen(e, "w");
  const char *a = std::getenv("CEREALS_SIM_TRACE_ADDR");
  g_trace_addr = a && a[0] == '1';
  const char *m = std::getenv("CEREALS_SIM_TRACE_MAX");
  if (m) g_trace_max = std::atol(m);
  const char *tm = std::getenv("CEREALS_SIM_TRACE_MEM");
  if (tm && std::sscanf(tm, "%d,%d", &g_tm_lo, &g_tm_hi) != 2) { g_tm_lo = g_tm_hi = -1; }
}
static bool trace_ok() {
  if (!g_trace) return false;
  if (g_trace_max && g_trace_n >= g_trace_max) return false;
  ++g_trace_n; return true;
}
static void trace_bytes(char tag, const uint8_t *b, int n) {
  if (!trace_ok()) return;
  std::fputc(tag, g_trace); std::fputc(' ', g_trace);
  static const char *hx = "0123456789abcdef";
  for (int i = 0; i < n; ++i) { std::fputc(hx[b[i] >> 4], g_trace); std::fputc(hx[b[i] & 15], g_trace); }
  std::fputc('\n', g_trace);
}
static void trace_words(const uint32_t *w, int n) {
  if (!trace_ok()) return;
  std::fprintf(g_trace, "K");
  for (int i = 0; i < n; ++i) std::fprintf(g_trace, " %u", w[i]);
  std::fputc('\n', g_trace);
}
// Optional memory snapshot after a kernel: CEREALS_SIM_TRACE_MEM="lo,hi" dumps
// planes [lo,hi) as an "M lo hi <hex: plane-major, NPE bytes each>" record
// (only when the queue is fully executed, so it is the state after this kernel).
static void trace_mem_after_kernel();
static bool     g_q_mode = false;
static uint64_t g_q_pushes = 0, g_q_syncs = 0, g_q_pro_words = 0;
struct QFrame  { uint8_t img[NPE]; };
struct QKernel { std::vector<uint32_t> words; bool uses_ldg, uses_stg; uint32_t seq; int stage, kernel, region; };
static std::deque<QFrame>  g_q_frames;
static std::deque<QKernel> g_q_kernels;
size_t sim_queue_pending() { return g_q_kernels.size(); }
static bool     g_q_out_pending = false;
static uint32_t g_q_seq = 0, g_q_done = 0;
static const int Q_FRAMES = kIob60 ? 3 : 4;   // io-boost image: four frame slots; iob60: three
static void run_words(const uint32_t *w, int n);   // fwd
static void q_drain() {
  while (!g_q_kernels.empty()) {
    QKernel &k = g_q_kernels.front();
    if (k.uses_ldg && g_q_frames.empty()) break;
    if (k.uses_stg && g_q_out_pending) break;
    if (k.uses_ldg) {
      std::memcpy(g_input_byte, g_q_frames.front().img, NPE);
      g_input_loaded = true;
    }
    int saved_stage = g_profile_stage, saved_kernel = g_profile_kernel;
    int saved_region = g_profile_region;
    g_profile_stage = k.stage; g_profile_kernel = k.kernel; g_profile_region = k.region;
    g_pc_base = k.kernel;
    run_words(k.words.data(), (int)k.words.size());
    g_pc_base = 0;
    g_profile_stage = saved_stage; g_profile_kernel = saved_kernel; g_profile_region = saved_region;
    if (k.uses_ldg) g_q_frames.pop_front();
    if (k.uses_stg) g_q_out_pending = true;
    ++g_q_done;
    g_q_kernels.pop_front();
  }
}
static void trace_mem_after_kernel() {
  if (!g_trace || g_tm_lo < 0) return;
  if (g_q_mode && !g_q_kernels.empty()) return;        // state not yet final
  if (g_trace_max && g_trace_n >= g_trace_max) return;
  ++g_trace_n;
  std::fprintf(g_trace, "M %d %d ", g_tm_lo, g_tm_hi);
  static const char *hx = "0123456789abcdef";
  for (int a = g_tm_lo; a < g_tm_hi; ++a)
    for (int p = 0; p < NPE; ++p) { uint8_t b = g_mem[MASK(a)][p]; std::fputc(hx[b >> 4], g_trace); std::fputc(hx[b & 15], g_trace); }
  std::fputc('\n', g_trace);
}
static void q_report_stuck(const char *who) {
  if (g_q_kernels.empty()) return;
  const QKernel &k = g_q_kernels.front();
  std::fprintf(stderr, "[hostsim] %s: queue stuck — kernel seq %u waits for %s "
               "(%zu kernels queued, %zu frames, out_pending=%d). The board would hang here.\n",
               who, k.seq, k.uses_ldg && g_q_frames.empty() ? "a FRAME" : "the OUTPUT UNLOAD",
               g_q_kernels.size(), g_q_frames.size(), (int)g_q_out_pending);
  std::abort();
}
void     q_enable(bool on) {
  if (on == g_q_mode) return;
  if (!on) { q_drain(); q_report_stuck("q_enable(false)"); }
  g_q_mode = on;
}
bool     q_enabled()       { return g_q_mode; }
uint32_t q_done()          { return g_q_done; }
uint32_t q_seq()           { return g_q_seq; }
uint32_t q_outstanding()   { return (uint32_t)g_q_kernels.size(); }
void     q_sync(uint32_t target) {
  ++g_q_syncs; q_drain();
  if ((int32_t)(g_q_done - target) < 0) q_report_stuck("q_sync");
}
void     q_sync_all()      { ++g_q_syncs; q_drain(); q_report_stuck("q_sync_all"); }
uint64_t sim_q_pushes()    { return g_q_pushes; }
uint64_t sim_q_syncs()     { return g_q_syncs; }
uint64_t sim_q_pro_words() { return g_q_pro_words; }
static bool words_use(const uint32_t *w, int n, int sop) {
  for (int i = 0; i < n; ++i) {
    int type = (w[i] >> 24) & 0x7, alu = (w[i] >> 20) & 0xF;
    if (type == S_OP && (alu == SOP_REPEAT_L0 || alu == 7)) {
      // The following word is a signed-stride payload, not an instruction.
      if (i + 1 < n) ++i;
      continue;
    }
    if (type == S_OP && alu == sop) return true;
  }
  return false;
}

// x86 wall-clock accumulated BETWEEN backend calls = host-side compute
// (softmax/LN math, residual adds, buffer shuffling). The interpreter's own
// time is excluded, so this is the honest "what would the A53 be doing"
// number, scaled by CEREALS_SIM_HOST_SCALE at report time.
static uint64_t g_host_gap_ns = 0;
static std::chrono::steady_clock::time_point g_last_api_exit;
static bool g_have_api_exit = false;
namespace { struct ApiScope {
  ApiScope() {
    auto now = std::chrono::steady_clock::now();
    if (g_have_api_exit)
      g_host_gap_ns += (uint64_t)std::chrono::duration_cast<
          std::chrono::nanoseconds>(now - g_last_api_exit).count();
  }
  ~ApiScope() {
    g_last_api_exit = std::chrono::steady_clock::now();
    g_have_api_exit = true;
  }
}; }
uint64_t sim_host_ns() { return g_host_gap_ns; }

// Auto-memoizing upload — mirrors the board driver exactly (see its comment):
// repeated static programs resolve to their cached copy in instruction memory,
// so the interpreter runs the same [start,end) the silicon would.
struct UmEnt { uint32_t hash; uint16_t arena_off, len; uint16_t kc_off; };
static UmEnt    g_um[512];
static int      g_um_n = 0;
static uint32_t g_um_arena[16384];
static int      g_um_arena_n = 0;
uint32_t        g_um_hits = 0, g_um_misses = 0;
bool            g_um_enabled = false;

static uint32_t um_hash(const uint32_t *w, int n) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < n; ++i) { h ^= w[i]; h *= 16777619u; }
  return h ^ (uint32_t)n;
}

void upload(const uint32_t *p, int n) {
  ApiScope _api;
  sim_require_init("upload");
  static uint32_t patched[4096];
  int gaps = 0, warns = 0;
  int n2 = insert_raw_gaps(p, n, patched, 4096, &gaps, &warns);
  g_gaps_inserted += (uint32_t)gaps;
  if (warns) {
    g_gap_warnings += (uint32_t)warns;
    std::fprintf(stderr, "[hostsim] %d RAW hazard(s) inside a REPEAT body — "
                 "cannot auto-patch\n", warns);
  }
  const uint32_t h = um_hash(patched, n2);
  for (int i = 0; i < g_um_n; ++i) {
    if (g_um[i].hash != h || g_um[i].len != n2) continue;
    if (std::memcmp(&g_um_arena[g_um[i].arena_off], patched,
                    (size_t)n2 * 4) != 0) continue;
    g_exec_start = g_um[i].kc_off;
    g_exec_end   = g_um[i].kc_off + n2;
    ++g_um_hits;
    return;
  }
  ++g_um_misses;
  static int trace_miss = -1;
  if (trace_miss < 0) { const char *e = std::getenv("CEREALS_SIM_TRACE_MISS"); trace_miss = (e && e[0]=='1'); }
  if (trace_miss)
    std::fprintf(stderr, "[miss] n=%d w0=%08x w1=%08x cacheable=%d\n", n2, patched[0],
                 n2 > 1 ? patched[1] : 0u,
                 (g_um_n < 512 && g_um_arena_n + n2 <= 16384 && g_kc_next + n2 <= KC_TOP - 1));
  if (g_um_enabled && g_um_n < 512 && g_um_arena_n + n2 <= 16384 && g_kc_next + n2 <= KC_TOP - 1) {
    g_instr_words += (uint64_t)n2;
    for (int i = 0; i < n2; ++i) g_prog[g_kc_next + i] = patched[i];
    g_exec_start = g_kc_next;
    g_exec_end   = g_kc_next + n2;
    g_count_upload++;
    std::memcpy(&g_um_arena[g_um_arena_n], patched, (size_t)n2 * 4);
    g_um[g_um_n++] = { h, (uint16_t)g_um_arena_n, (uint16_t)n2,
                       (uint16_t)g_kc_next };
    g_um_arena_n += n2;
    g_kc_next += n2;
    return;
  }
  g_instr_words += (uint64_t)n2;
  for (int i = 0; i < n2; ++i) g_prog[i] = patched[i];
  g_exec_start = 0;
  g_exec_end   = n2;
  g_count_upload++;
}

KcEnt    g_kc[KC_MAX];
int      g_kc_n    = 0;
int      g_kc_next = KC_BASE;
void kc_reset() {
  q_sync_all();
  g_kc_n = 0; g_kc_next = KC_BASE;
  g_um_n = 0; g_um_arena_n = 0;
}
uint32_t g_kc_hits = 0;

void exec_range(int start, int n) {
  g_exec_start = start;
  g_exec_end   = start + n;
  execute();
}

int sim_profile_region(int region) { int old = g_profile_region; g_profile_region = region; return old; }

// Same mapping as the movement labels: follows driver-inserted guard/gap words.
void sim_profile_kernel_regions(int id, const uint32_t *words, const int *labels, int n) {
  const KcEnt &e = g_kc[id];
  std::vector<int> mapped; mapped.reserve(e.len);
  int original = 0;
  for (int i=0;i<e.len;++i) {
    if (original < n && g_prog[e.off+i] == words[original]) mapped.push_back(labels[original++]);
    else {
      if (g_prog[e.off+i] != GUARD_WORD && g_prog[e.off+i] != GAP_WORD) {
        std::fprintf(stderr,"Cannot map kernel region labels through RAW patching\n"); std::abort();
      }
      mapped.push_back(original < n ? labels[original] : 0);
    }
  }
  if (original != n) { std::fprintf(stderr,"Incomplete kernel region labels\n"); std::abort(); }
  // kc_run_pro launches start np words early (prologue in front of the body), so
  // register the labels at every possible start; prologue words keep the scope default.
  for (int k = 1; k <= e.npro; ++k) {
    std::vector<int> shifted(k, 0);
    shifted.insert(shifted.end(), mapped.begin(), mapped.end());
    g_region_labels[e.off - k] = std::move(shifted);
  }
  g_region_labels[e.off] = std::move(mapped);
}

void sim_profile_kernel_movement(int id, const uint32_t *words, const int *labels, int n) {
  const KcEnt &e = g_kc[id];
  std::vector<int> mapped; mapped.reserve(e.len);
  int original = 0;
  for (int i=0;i<e.len;++i) {
    if (original < n && g_prog[e.off+i] == words[original]) mapped.push_back(labels[original++]);
    else {
      if (g_prog[e.off+i] != GUARD_WORD && g_prog[e.off+i] != GAP_WORD) {
        std::fprintf(stderr,"Cannot map kernel movement labels through RAW patching\n"); std::abort();
      }
      mapped.push_back(original < n ? labels[original] : 0);
    }
  }
  if (original != n) { std::fprintf(stderr,"Incomplete kernel movement labels\n"); std::abort(); }
  g_movement_labels[e.off] = std::move(mapped);
}

int kc_add(const uint32_t *p, int n) {
  static uint32_t patched[2048];
  int gaps = 0, warns = 0;
  int n2 = insert_raw_gaps(p, n, patched, 2048, &gaps, &warns);
  g_gaps_inserted += (uint32_t)gaps;
  if (warns) g_gap_warnings += (uint32_t)warns;
  if (g_kc_n >= KC_MAX || g_kc_next + n2 > KC_TOP - 1) return -1;
  upload_range(patched, g_kc_next, n2);
  g_kc[g_kc_n] = { (uint16_t)g_kc_next, (uint16_t)n2, 0 };
  g_kc_next += n2;
  return g_kc_n++;
}

int kc_add_pro(const uint32_t *p, int n, int npro) {
  static uint32_t patched[2048];
  int gaps = 0, warns = 0;
  int n2 = insert_raw_gaps(p, n, patched, 2048, &gaps, &warns);
  g_gaps_inserted += (uint32_t)gaps;
  if (warns) g_gap_warnings += (uint32_t)warns;
  if (g_kc_n >= KC_MAX || g_kc_next + npro + n2 > KC_TOP - 1) return -1;
  g_kc_next += npro;
  upload_range(patched, g_kc_next, n2);
  g_kc[g_kc_n] = { (uint16_t)g_kc_next, (uint16_t)n2, (uint16_t)npro };
  g_kc_next += n2;
  return g_kc_n++;
}

void kc_run_pro(int id, const uint32_t *pro, int np) {
  const KcEnt &e = g_kc[id];
  if (np > e.npro) np = e.npro;
  const int start = e.off - np;
  for (int i = 0; i < np; ++i) g_prog[start + i] = pro[i];
  g_instr_words += (uint64_t)np;           // the words the board would write
  ++g_kc_hits;
  // Queue mode on the board pushes the prologue as its own tiny kernel from a
  // ring in the dynamic region, then the body (2 descriptors, one drain
  // between). Same words, same result; count the extra push.
  if (g_q_mode && np > 0) { ++g_q_pushes; g_q_pro_words += (uint64_t)np; }
  exec_range(start, e.len + np);
}

void kc_run(int id) {
  ++g_kc_hits;
  exec_range(g_kc[id].off, g_kc[id].len);
}

void upload_raw(const uint32_t *p, int n) {
  ApiScope _api;
  sim_require_init("upload");
  g_instr_words += (uint64_t)n;
  for (int i = 0; i < n; ++i) g_prog[i] = p[i];
  g_exec_start = 0;
  g_exec_end   = n;
  g_count_upload++;
}

void upload_range(const uint32_t *p, int start, int n) {
  for (int i = 0; i < n; ++i) g_prog[start + i] = p[i];
  g_exec_start = start;
  g_exec_end   = start + n;
  g_count_upload++;
}

static void run_words(const uint32_t *w, int n) {
  // Execute a snapshot of a kernel's words (queue mode) — same interpreter,
  // fed from a private buffer so a later upload cannot alter a queued kernel.
  static uint32_t save[8192];
  static bool busy = false;
  if (busy) { std::fprintf(stderr, "[hostsim] run_words re-entered\n"); std::abort(); }
  busy = true;
  std::memcpy(save, g_prog, sizeof(uint32_t) * (size_t)n);      // preserve [0,n)
  std::memcpy(g_prog, w, sizeof(uint32_t) * (size_t)n);
  g_bcast_primed = false;
  run_program(0, n);
  std::memcpy(g_prog, save, sizeof(uint32_t) * (size_t)n);
  if (g_ldg_hazard && !g_ldg_pending.empty()) {
    for (auto &kv : g_ldg_pending) std::memcpy(g_mem[kv.first], kv.second.data(), NPE);
    g_ldg_pending.clear();
  }
  busy = false;
}
void execute() {
  cereals_profile::Kernel kernel_address(g_exec_start);
  cereals_profile::Interval profile_interval("submit");
  ApiScope _api;
  sim_require_init("execute");
  ++g_exec;
  g_count_execute++;
  if (g_trace && g_trace_addr && trace_ok())
    std::fprintf(g_trace, "A %d %d\n", g_exec_start, g_exec_end);
  trace_words(g_prog + g_exec_start, g_exec_end - g_exec_start);
  if (g_q_mode) {
    ++g_q_pushes;
    QKernel k;
    k.stage = g_profile_stage; k.kernel = g_exec_start; k.region = g_profile_region;
    k.words.assign(g_prog + g_exec_start, g_prog + g_exec_end);
    k.uses_ldg = words_use(k.words.data(), (int)k.words.size(), SOP_LDG);
    k.uses_stg = words_use(k.words.data(), (int)k.words.size(), SOP_STG)
                 || words_use(k.words.data(), (int)k.words.size(), SOP_STG_COMPAT);
    k.seq = ++g_q_seq;
    g_q_kernels.push_back(std::move(k));
    q_drain();
    trace_mem_after_kernel();
    return;
  }
  g_bcast_primed = false;   // per-execute warm-up flag for the BCAST hazard
  g_profile_kernel = g_exec_start;
  run_program(g_exec_start, g_exec_end);
  if (g_ldg_hazard && !g_ldg_pending.empty()) {
    // Commit deferred LDG writes at the execute() boundary (the host
    // round-trip is what drains the systolic chain on real hardware).
    for (auto &kv : g_ldg_pending)
      std::memcpy(g_mem[kv.first], kv.second.data(), NPE);
    g_ldg_pending.clear();
  }
  trace_mem_after_kernel();
}

void clear_reduction() {}

// Mirrors the RTL: only the first PATCH_SIZE rows are transferred, and
// input_column_memory replicates each word down the patch-rows, so PE (r,c)
// ends up with tx_buf[(r % 6)*48 + c].
void dma_send_tile() {
  cereals_profile::Interval profile_interval("dma_send", 288, 1);
  ApiScope _api;
  sim_require_init("dma_send_tile");
  ++g_dma_send; g_dma_bytes += 6 * W;
  g_count_dma++;                       // the board driver counts tiles too
  const uint8_t *src = reinterpret_cast<const uint8_t *>(tx_buf);
  trace_bytes('T', src, 6 * W);
  profile_traffic(1, src, 6 * W);
  if (g_itrace) std::fprintf(g_itrace, "D,%llu,T,%d,%d\n", (unsigned long long)g_itrace_launch, 6 * W, g_profile_stage);
  if (g_q_mode) {
    QFrame f;
    for (int r = 0; r < W; ++r)
      for (int c = 0; c < W; ++c) f.img[r * W + c] = src[(r % N) * W + c];
    tx_swap_after_send();
    q_drain();
    if ((int)g_q_frames.size() >= Q_FRAMES) {
      std::fprintf(stderr, "[hostsim] dma_send_tile: frame FIFO full (%d) and no queued kernel "
                   "can consume — the board's DMA would block forever\n", Q_FRAMES);
      std::abort();
    }
    g_q_frames.push_back(f);
    q_drain();
    return;
  }
  for (int r = 0; r < W; ++r)
    for (int c = 0; c < W; ++c)
      g_input_byte[r * W + c] = src[(r % N) * W + c];
  g_input_loaded = true;
  tx_swap_after_send();
}

void dma_send() {
  cereals_profile::Interval profile_interval("dma_send", 2304, 1);
  ApiScope _api;
  sim_require_init("dma_send");
  ++g_dma_send; g_dma_bytes += W * W;
  g_count_dma++;
  const uint8_t *src = reinterpret_cast<const uint8_t*>(tx_buf);
  trace_bytes('F', src, W * W);
  profile_traffic(1, src, W * W);
  if (g_itrace) std::fprintf(g_itrace, "D,%llu,F,%d,%d\n", (unsigned long long)g_itrace_launch, W * W, g_profile_stage);
  if (g_q_mode) {
    QFrame f;
    std::memcpy(f.img, src, NPE);
    tx_swap_after_send();
    q_drain();
    if ((int)g_q_frames.size() >= Q_FRAMES) {
      std::fprintf(stderr, "[hostsim] dma_send: frame FIFO full (%d) and no queued kernel "
                   "can consume — the board's DMA would block forever\n", Q_FRAMES);
      std::abort();
    }
    g_q_frames.push_back(f);
    q_drain();
    return;
  }
  std::memcpy(g_input_byte, src, NPE);
  g_input_loaded = true;
  tx_swap_after_send();
}

void dma_recv() {
  cereals_profile::Interval profile_interval("dma_recv", 2304, -1);
  ApiScope _api;
  sim_require_init("dma_recv");
  if (g_q_mode) {
    // The board waits for A CAPTURED FRAME (QSTAT.out_pending), not for the
    // whole queue: kernels behind the STG-kernel keep running (a second
    // STG-kernel simply parks until this unload). If nothing captured and the
    // queue is stuck/empty, there is no frame to unload — a firmware bug.
    ++g_q_syncs; q_drain();
    if (!g_q_out_pending) {
      std::fprintf(stderr, "[hostsim] dma_recv: no captured frame to unload "
                   "(%zu kernels queued, %zu frames)\n", g_q_kernels.size(), g_q_frames.size());
      q_report_stuck("dma_recv");
      std::abort();
    }
  }
  ++g_dma_recv; g_dma_bytes += W * W;
  g_count_dma++;
  uint8_t *dst = reinterpret_cast<uint8_t*>(rx_buf);
  std::memcpy(dst, g_capture_byte, NPE);
  trace_bytes('R', dst, NPE);
  profile_traffic(-1, dst, NPE);
  if (g_itrace) std::fprintf(g_itrace, "D,%llu,R,%d,%d\n", (unsigned long long)g_itrace_launch, NPE, g_profile_stage);
  if (g_q_mode) { g_q_out_pending = false; q_drain(); }
}

}  // namespace cereals

// ===========================================================================
// io-boost host API (hardware/fpga/linux/io_boost.hpp) on the simulator.
// The store is a byte array; a command list runs in order from list_start:
// FETCH frames feed the four-slot frame queue, LAUNCH queues kernels, UNLOAD
// formats the captured frame into the RX buffer once a capture is pending,
// DATA writes the scalar buffer, WAIT/END drain. Same layouts as the RTL.
// A FETCH whose watermark is beyond the store write pointer suspends the list
// (the RTL fetch engine waits); a later store_load or STORE_WPTR write resumes
// it, and waiting on a list that is still suspended is fatal (the board hangs).
// store_load completes at once, but as on the board (linux_xilinx_compat.cpp)
// only one may be outstanding: store_wait before the next.
//
// SPILL.CHIP (opcode 6, -DCEREALS_IOB60 builds unless CEREALS_NO_SPILL=1, which models the 24 Oct image without
// it; BUILD[7] follows): drains the capture like UNLOAD.DRAM but writes the formatted bytes (the same bytes,
// the last 16-byte beat zero-padded) into the store at its address, without moving STORE_WPTR; SPILL_BEATS counts
// the beats. Ordering as in io_subsystem.sv: a FETCH.CHIP waits for every earlier spill; if a spill is still
// pending once everything that can run has run, the board would wait forever (the spill's capture needs a frame
// from this or a later FETCH), so the simulator stops. A spill that overwrites the source bytes of a FETCH that
// is still queued (fetched here, not yet in a frame slot, so the board may read it after the spill) is the
// write-after-read hazard the hardware does not check: also fatal. Builds without spill reject opcode 6 as a bad
// opcode (strict, as before).
// ===========================================================================
#include "../linux/io_boost.hpp"
namespace iob {
using namespace cereals;
static std::vector<uint8_t> g_store(512 * 1024), g_tx(8u << 20), g_rx(2u << 20);
static uint32_t g_rx_len = 0, g_rx_max = 0, g_wptr16 = 0, g_io_ctrl = 0, g_unload_def = 0;
static bool g_last_unload_flagged = true;      // the most recent unload carried `last`
// Hardware queue depths (io_subsystem.sv / sequencer.sv): a list that needs more
// than these ahead of their consumers deadlocks on the board, so the simulator
// stops instead of running it.
static const size_t kFetchQueue = 4, kKernelFifo = 33, kUnloadQueue = 4;  // 32 queued + 1 running
static uint32_t g_list_ptr = 0, g_list_status = 0, g_fetch_frames = 0;
struct PendingFrame { std::vector<uint8_t> img; uint32_t lo, hi; };   // hi exclusive: the store bytes it read
static std::deque<PendingFrame> g_pending_frames;             // fetched, not yet in a slot
struct PendingUnload { uint32_t fields; bool spill; uint32_t addr; };
static std::deque<PendingUnload> g_pending_unloads;           // UNLOAD.DRAM / SPILL.CHIP, in list order
static bool spill_on() { static const bool on = kIob60 && !sim_env_on("CEREALS_NO_SPILL"); return on; }
static uint32_t g_spill_beats = 0;
static int64_t g_list_resume = -1;     // store byte of the FETCH a suspended list waits at
static uint32_t g_list_count = 0;      // commands the running list has executed
static bool g_store_busy = false;      // a store_load not yet store_wait-ed
static void list_resume();

static void sim_fatal(const char *what) {
  std::fprintf(stderr, "[hostsim] iob: %s\n", what);
  std::abort();
}
static PendingFrame fetch_frame(const uint8_t *c) {
  auto field = [&](int lo, int w) {
    uint64_t v = 0;
    for (int i = 0; i < w; ++i) v |= uint64_t((c[(lo + i) / 8] >> ((lo + i) % 8)) & 1) << i;
    return v;
  };
  const uint32_t base = (uint32_t)field(4, 24), stride = (uint32_t)field(28, 20);
  const uint32_t need = (uint32_t)field(66, 24);
  if (need > g_wptr16 * 16u)
    sim_fatal("FETCH watermark is beyond the store write pointer: it would wait forever on the board");
  unsigned sx = (unsigned)field(48, 3), rows = (unsigned)field(51, 6);
  unsigned mr = (unsigned)field(57, 6), mcw = (unsigned)field(63, 3);
  // frame-FIFO beat bytes: io-boost 8 (4 if the row is not a whole number of 8-byte beats); iob60 12
  const unsigned ob = kIob60 ? 12 : (W % 8 == 0 && (W / 4) % 2 == 0) ? 8 : 4;
  if (!sx) sx = 1;
  if (kIob60 && sx > 4) sx = 4;        // iob60 fetch engine: SX 1..4 (5..7 act as 4)
  if (!rows) rows = W;
  if (!mr) mr = 63;                    // RTL: row period 0 = 63 (no wrap within 48 rows)
  if (!mcw) mcw = W / ob;
  std::vector<uint8_t> img(NPE);
  std::vector<uint8_t> part(rows * W);
  uint32_t lo = UINT32_MAX, hi = 0;
  for (unsigned r = 0; r < rows; ++r)
    for (unsigned x = 0; x < (unsigned)W; ++x) {
      const uint32_t a = base + (r % mr) * stride + ((x / ob) % mcw) * ob * sx + (x % ob) * sx;
      part[r * W + x] = a < g_store.size() ? g_store[a] : 0;
      lo = std::min(lo, a); hi = std::max(hi, a + 1);
    }
  for (int r = 0; r < W; ++r)            // a 6-row tile frame is replicated down the patch rows
    std::memcpy(&img[r * W], &part[(rows == (unsigned)W ? r : r % N) * W], W);
  ++g_fetch_frames;
  if (std::getenv("IOB_SIM_DEBUG"))
    std::fprintf(stderr, "[iob] fetch base %u stride %u sx %u rows %u -> %02x %02x %02x %02x\n",
                 base, stride, sx, rows, img[0], img[1], img[2], img[3]);
  return {img, lo, hi};
}

static void emit_unload(const PendingUnload &u) {
  const uint32_t f = u.fields;
  const bool sparse = f & 1;
  if (!u.spill) g_last_unload_flagged = (f >> 1) & 1;
  const unsigned r0 = (f >> 2) & 63, nr = ((f >> 8) & 63) ? ((f >> 8) & 63) : W;
  const unsigned c0 = (f >> 14) & 15, nw = ((f >> 18) & 15) ? ((f >> 18) & 15) : W / 4;
  std::vector<uint8_t> out;
  auto put32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(uint8_t(v >> (8 * b))); };
  for (unsigned r = r0; r < r0 + nr; ++r)
    for (unsigned w = c0; w < c0 + nw; ++w)
      for (int b = 0; b < 4; ++b) {
        const unsigned i = r * W + 4 * w + b;
        const uint8_t v = g_capture_byte[i];
        if (!sparse) out.push_back(v);
        else if (v) put32((uint32_t(v) << 16) | i);
      }
  if (sparse) put32(kSparseEnd);
  while (out.size() % 16) out.push_back(0);
  if (u.spill) {                                   // SPILL.CHIP: into the store, 16-byte beats, wrapping
    const uint32_t n = (uint32_t)g_store.size(), a0 = u.addr & ~15u;
    for (const PendingFrame &pf : g_pending_frames)
      for (uint32_t k = 0; k < out.size(); k += 16) {
        const uint32_t a = (a0 + k) % n;
        if (a < pf.hi && a + 16 > pf.lo)
          sim_fatal("SPILL.CHIP overwrites store bytes that a queued FETCH.CHIP has not read yet (write-after-read; "
                    "the hardware does not order these)");
      }
    for (uint32_t k = 0; k < out.size(); ++k) g_store[(a0 + k) % n] = out[k];
    g_spill_beats += uint32_t(out.size() / 16);
    return;
  }
  if (g_rx_len + out.size() > g_rx_max)
    sim_fatal("output exceeds the length armed by rx_arm: the board's S2MM would stop early");
  std::memcpy(&g_rx[g_rx_len], out.data(), out.size());
  g_rx_len += (uint32_t)out.size();
}

static void pump() {
  for (bool progress = true; progress;) {
    progress = false;
    while (!g_pending_frames.empty() && (int)g_q_frames.size() < Q_FRAMES) {
      QFrame q; std::memcpy(q.img, g_pending_frames.front().img.data(), NPE);
      g_q_frames.push_back(q); g_pending_frames.pop_front(); progress = true;
    }
    const size_t before = g_q_kernels.size();
    q_drain();
    if (g_q_kernels.size() != before) progress = true;
    if (!g_pending_unloads.empty() && g_q_out_pending) {
      emit_unload(g_pending_unloads.front()); g_pending_unloads.pop_front();
      g_q_out_pending = false; progress = true;
    }
  }
}

bool available() { return true; }
uint8_t *tx_buffer() { return g_tx.data(); }
uint32_t tx_bytes() { return (uint32_t)g_tx.size(); }
const uint8_t *rx_buffer() { return g_rx.data(); }
uint32_t rx_bytes() { return (uint32_t)g_rx.size(); }
uint32_t io_read(unsigned reg) {
  switch (reg) {
    case IO_CTRL: return g_io_ctrl;
    case STORE_WPTR: return g_wptr16;
    case LIST_START: return g_list_ptr;
    case LIST_STATUS: return g_list_status;
    case UNLOAD_DEF: return g_unload_def << 4;
    case FETCH_FRAMES: return g_fetch_frames;
    case VERSION: return kVersion;
    case BUILD:
      if (!kIob60) return 0;
      // hardware_accelerator.sv BUILD_WORD: 0x60, corner-turn style 1, 12-byte words, PE side, DIVSTEP+XOP,
      // PATCH.E / SYS.STEP presence (from the same switches as sim_removed), three frame slots.
      return (kBuildIob60 << 24) | (1u << 20) | (12u << 16) | (uint32_t(W) << 8) | (uint32_t(spill_on()) << 7) |
             (1u << 6) |
             (uint32_t(!sim_env_on("CEREALS_NO_PATCH_MOVE", true)) << 5) |
             (uint32_t(!sim_env_on("CEREALS_NO_SYSTOLIC", true)) << 4) | uint32_t(Q_FRAMES);
    case REMOVED_OP: return kIob60 ? g_removed_op : 0;
    case SPILL_BEATS: return spill_on() ? g_spill_beats : 0;
    // FEATURES (cereals-v1): spill, the wide capture drain (timing only: not modelled here)
    case FEATURES: return spill_on() ? (kFeatSpill | kFeatWideDrain | kFeatImportSel | (W / N > 8 ? kFeatTileBand4 : 0u)) : 0;
                                    // CEREALS_NO_SPILL: the 24 Oct image (no FEATURES register)
    default: return 0;
  }
}
void enable_store_mode(bool on) { g_io_ctrl = on ? 3u : 0u; }
void io_write(unsigned reg, uint32_t value) {
  if (reg == IO_CTRL) g_io_ctrl = value & 3;
  else if (reg == STORE_WPTR) { g_wptr16 = value; list_resume(); }
  else if (reg == UNLOAD_DEF) g_unload_def = (value >> 4) & 0x3FFFFF;
  else if (reg == LIST_START) list_start(value);
  else if (reg == REMOVED_OP && kIob60) g_removed_op = 0;
}
static void list_run(uint32_t from);
static void list_resume() {
  if (g_list_resume >= 0) list_run((uint32_t)g_list_resume);
}
static void require_list_settled(const char *who) {
  if (g_list_resume < 0) return;
  std::fprintf(stderr, "[hostsim] iob: %s while the list waits at the FETCH at store byte %lld for "
               "data no store_load brings (watermark beyond STORE_WPTR): the board would hang\n",
               who, (long long)g_list_resume);
  std::abort();
}
void store_load(uint32_t store_byte, uint32_t tx_offset, uint32_t bytes) {
  if ((store_byte | tx_offset | bytes) & 31u) { std::fprintf(stderr, "[hostsim] store_load alignment\n"); std::abort(); }
  if (store_byte + bytes > g_store.size() || tx_offset + bytes > g_tx.size()) {
    std::fprintf(stderr, "[hostsim] store_load range\n"); std::abort();
  }
  if (g_store_busy) sim_fatal("store_load: MM2S busy (store_wait the previous load first, as the board driver requires)");
  std::memcpy(&g_store[store_byte], &g_tx[tx_offset], bytes);
  g_wptr16 = (store_byte + bytes) / 16;
  g_store_busy = true;
  list_resume();
}
void store_wait() { g_store_busy = false; }
void list_start(uint32_t word32) {
  if (!g_q_mode) { std::fprintf(stderr, "[hostsim] command lists need queue mode\n"); std::abort(); }
  require_list_settled("list_start");
  g_list_ptr = word32; g_list_status = 1; g_list_count = 0;
  sim_itrace_mark("list");               // profiler: one output's command list starts
  list_run(word32 * 32);
}
static void list_run(uint32_t from) {
  g_list_resume = -1;
  uint32_t &count = g_list_count;
  for (uint32_t a = from;; a += 16) {
    if (a + 16 > g_store.size()) { std::fprintf(stderr, "[hostsim] list ran off the store\n"); std::abort(); }
    const uint8_t *c = &g_store[a];
    const unsigned op = c[0] & 15;
    uint64_t lo = 0, hi = 0;
    for (int b = 0; b < 8; ++b) { lo |= uint64_t(c[b]) << (8 * b); hi |= uint64_t(c[8 + b]) << (8 * b); }
    if (op == 1 && uint32_t((hi >> 2) & 0xFFFFFF) > g_wptr16 * 16u) {   // watermark: wait for data
      pump();
      g_list_resume = a;
      if (std::getenv("IOB_SIM_DEBUG"))
        std::fprintf(stderr, "[iob] list waits at store byte %u: FETCH need %u > STORE_WPTR*16 %u\n", a,
                     uint32_t((hi >> 2) & 0xFFFFFF), g_wptr16 * 16u);
      return;
    }
    ++count;
    if (op == 0) continue;
    if (op == 1) {
      pump();
      for (const PendingUnload &u : g_pending_unloads)
        if (u.spill)
          sim_fatal("FETCH.CHIP after a SPILL.CHIP that cannot finish: the spill waits for a capture whose kernel "
                    "needs this or a later FETCH, and the FETCH waits for the spill (board deadlock). Fetch the "
                    "frames of kernels launched before a SPILL.CHIP ahead of it in the list");
      if (g_pending_frames.size() >= kFetchQueue)
        sim_fatal("FETCH dispatch with the fetch queue full and no LDG kernel able to drain it (board deadlock)");
      sim_itrace_mark("fetch");
      g_pending_frames.push_back(fetch_frame(c)); pump();
    }
    else if (op == 2) {
      const int start = int((lo >> 4) & 0x1FFF), end = int((lo >> 17) & 0x3FFF);
      pump();
      if (g_q_kernels.size() >= kKernelFifo)
        sim_fatal("LAUNCH dispatch with the descriptor FIFO (32 + running) full and blocked (board deadlock)");
      exec_range(start, end - start);         // queue mode: pushes the kernel
      pump();
    }
    else if (op == 3) {
      pump();
      if (g_pending_unloads.size() >= kUnloadQueue)
        sim_fatal("UNLOAD dispatch with the unload queue full and no capture pending (board deadlock)");
      sim_itrace_mark("unload");
      g_pending_unloads.push_back({uint32_t(lo >> 4) & 0x3FFFFF, false, 0}); pump();
    }
    else if (op == 6 && spill_on()) {
      pump();
      if (g_pending_unloads.size() >= kUnloadQueue)
        sim_fatal("SPILL.CHIP dispatch with the unload queue full and no capture pending (board deadlock)");
      sim_itrace_mark("spill");
      g_pending_unloads.push_back({uint32_t(lo >> 4) & 0x3FFFFF, true, uint32_t(lo >> 32) & 0xFFFFF0u}); pump();
    }
    else if (op == 4) { pump(); g_data_buffer[(lo >> 4) & 0x3FF] = uint32_t(lo >> 32); }
    else if (op == 5 || op == 15) {
      pump();
      if (!g_q_kernels.empty() || !g_pending_frames.empty() || !g_pending_unloads.empty()) {
        std::fprintf(stderr, "[hostsim] list %s: stuck with %zu kernels, %zu fetched frames, "
                     "%zu unloads pending\n", op == 5 ? "WAIT" : "END", g_q_kernels.size(),
                     g_pending_frames.size(), g_pending_unloads.size());
        std::abort();
      }
      if (op == 15) {
        if ((g_io_ctrl & 2u) && g_rx_len && !g_last_unload_flagged)
          sim_fatal("the list's final unload is not flagged `last`: no TLAST, the board's S2MM never completes");
        sim_itrace_mark("list_end");
        break;
      }
    }
    else { std::fprintf(stderr, "[hostsim] list: bad opcode %u\n", op); std::abort(); }
  }
  g_list_status = 2u | (count << 16);
}
bool list_done() { return (g_list_status & 2u) != 0; }
void list_wait() { require_list_settled("list_wait"); }
void rx_arm(uint32_t max_bytes) {
  if (max_bytes == 0 || max_bytes > g_rx.size() || (max_bytes & 15u)) sim_fatal("rx_arm: size");
  g_rx_len = 0; g_rx_max = max_bytes; g_last_unload_flagged = true;
}
uint32_t rx_wait() { require_list_settled("rx_wait"); return g_rx_len; }
}  // namespace iob

