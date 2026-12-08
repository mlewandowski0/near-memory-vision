#pragma once
// io-boost host API (2026-10-22, private worktree): whole-input DMAs into the
// accelerator's URAM store, hardware command lists, batched/sparse output.
// Implemented by linux_xilinx_compat.cpp (board) and the host simulator's
// sim_backend.cpp, so an application's timed loop is the same in both.
//
// Typical per-output loop (inputs already placed in iob::tx_buffer()):
//   iob::rx_arm(max_bytes);                    // S2MM into the cacheable RX buffer
//   iob::store_load(0, tx_offset, in_bytes);   // MM2S into the store (non-blocking)
//   iob::list_start(list_word);                // the list waits for the data it needs
//   iob::list_wait();  n = iob::rx_wait();     // output is in iob::rx_buffer()
//   iob::store_wait();
//
// Naming (cereals-v1, 24 Oct 2026): data movement is named by where it ends. Opcode numbers are unchanged.
//   on chip   FETCH.CHIP   (opcode 1)  URAM store -> input frame slot          fetch_chip()   (was fetch())
//             SPILL.CHIP   (opcode 6)  capture memory -> URAM store            spill_chip()   (new; BUILD[7])
//   off chip  LOAD.DRAM    (host DMA)  DRAM -> AXI-Stream -> URAM store         load_dram()    (= store_load())
//             UNLOAD.DRAM  (opcode 3)  capture memory -> AXI-Stream -> DRAM     unload_dram()  (was unload())
// LDG (frame slot -> PE planes) and STG (PE planes -> capture memory) are unchanged array instructions; they
// reach only these PL buffers, never DRAM. So parking planes on chip is an instruction sequence plus a transfer:
//   save_chip()    = LAUNCH of an STG kernel (planes -> capture memory) + SPILL.CHIP (capture memory -> store)
//   restore_chip() = FETCH.CHIP (store -> frame slot) + LAUNCH of an LDG kernel (frame slot -> planes)
// and the DRAM pair is unload_dram() (after an STG kernel) / load_dram() + fetch_chip() (before an LDG kernel).
#include <cstdint>
#include <vector>

namespace iob {

// I/O-subsystem registers (word offsets in the AXI-Lite window at 0x9800).
enum Reg : unsigned {
  IO_CTRL = 0, STORE_WPTR = 1, LIST_START = 2, LIST_STATUS = 3, UNLOAD_DEF = 4,
  FETCH_FRAMES = 5, FETCH_CYCLES = 6, STORE_BEATS = 7, OUT_BEATS = 8, VERSION = 9,
  FETCH_D0 = 10, FETCH_PUSH = 14, UNLOAD_PUSH = 15,
  BUILD = 16, REMOVED_OP = 17,   // iob60 (single-BRAM fork) only; read as 0 on io-boost images
  SPILL_BEATS = 18,              // spill images (BUILD[7]): 16-byte beats written to the store by SPILL.CHIP
  FEATURES = 19,                 // cereals-v1 feature bits (kFeat*); 0 on older images
};
// FEATURES: [0] SPILL.CHIP, [1] wide capture drain (UNLOAD.DRAM / SPILL.CHIP of a dense window of whole rows on
// 4-row boundaries move 16 bytes per cycle; other windows and sparse 4), [2] LDG.TILE 4-bit band select,
// [3] IMPORT.REPL.SEL (Type-2 sub-op 8).
constexpr uint32_t kFeatSpill = 1u, kFeatWideDrain = 2u, kFeatTileBand4 = 4u, kFeatImportSel = 8u;
// iob60 BUILD word: [3:0] input frame slots, [4] SYS.STEP present, [5] PATCH.E/HOPS present, [6] DIVSTEP + XOP,
// [7] SPILL.CHIP present, [15:8] PE side, [19:16] frame-FIFO word bytes (12 = one fetch beat), [23:20] corner-turn style, [31:24] 0x60.
// REMOVED_OP: [31] sticky (a removed word retired as a NOP), [15:0] its PC; any write clears it.
constexpr uint32_t kBuildIob60 = 0x60u;
inline bool build_is_iob60(uint32_t b) { return (b >> 24) == kBuildIob60; }
inline unsigned build_frame_slots(uint32_t b) { return b & 15u; }
inline bool build_has_systolic(uint32_t b) { return (b >> 4) & 1u; }
inline bool build_has_patch_move(uint32_t b) { return (b >> 5) & 1u; }
inline unsigned build_pe_side(uint32_t b) { return (b >> 8) & 255u; }
inline unsigned build_beat_bytes(uint32_t b) { return (b >> 16) & 15u; }
inline unsigned build_corner_turn(uint32_t b) { return (b >> 20) & 15u; }
inline bool build_has_spill(uint32_t b) { return build_is_iob60(b) && ((b >> 7) & 1u); }
constexpr uint32_t kVersion = 0x10B00001u;
constexpr uint32_t kSparseEnd = 0xFFFFFFFFu;   // sparse-unload terminator record

// 16-byte commands; two per 32-byte store word, low half first.
struct Cmd { uint64_t lo = 0, hi = 0; };

// FETCH.CHIP: out[r][B*w + j] = store[base + (r mod MR)*row_stride + (w mod MCW)*B*SX + j*SX], r < rows, w < side/B,
// j < B, where B is the fetch beat: 8 pixels on io-boost images, 12 on iob60 (BUILD [19:16]); iob60 takes SX 1..4
// (0 acts as 1, 5..7 as 4). rows 0 = a whole frame, MR 0 = no row wrap, MCW 0 = a whole row (MCW counts beats).
// A FETCH.CHIP is not dispatched while a SPILL.CHIP earlier in the list has not written its last beat, so it
// reads what that spill wrote (read-after-write); see spill_chip() for the rules this implies.
inline Cmd fetch_chip(uint32_t base, uint32_t row_stride, unsigned sx, unsigned rows = 0,
                      unsigned mr = 0, unsigned mcw = 0, uint32_t need = 0) {
  // [27:4] base [47:28] row stride [50:48] sx [56:51] rows [62:57] mr [65:63] mcw [89:66] need
  Cmd c;
  c.lo = 1ull | (uint64_t(base & 0xFFFFFF) << 4) | (uint64_t(row_stride & 0xFFFFF) << 28) |
         (uint64_t(sx & 7) << 48) | (uint64_t(rows & 63) << 51) | (uint64_t(mr & 63) << 57) |
         (uint64_t(mcw & 1) << 63);
  c.hi = uint64_t((mcw >> 1) & 3) | (uint64_t(need & 0xFFFFFF) << 2);
  return c;
}
// Deprecated alias (FETCH is FETCH.CHIP); kept without [[deprecated]] so -Werror runners still build.
inline Cmd fetch(uint32_t base, uint32_t row_stride, unsigned sx, unsigned rows = 0,
                 unsigned mr = 0, unsigned mcw = 0, uint32_t need = 0) {
  return fetch_chip(base, row_stride, sx, rows, mr, mcw, need);
}
inline Cmd launch(uint32_t start, uint32_t end) {
  Cmd c; c.lo = 2ull | (uint64_t(start & 0x1FFF) << 4) | (uint64_t(end & 0x3FFF) << 17); return c;
}
// Unload fields: [0] sparse [1] last [7:2] row0 [13:8] rows (0 = all)
// [17:14] word0 [21:18] words (0 = all); a word is 4 pixels.
inline uint32_t unload_fields(bool sparse, bool last, unsigned r0 = 0, unsigned nr = 0,
                              unsigned c0 = 0, unsigned nw = 0) {
  return uint32_t(sparse) | (uint32_t(last) << 1) | ((r0 & 63) << 2) | ((nr & 63) << 8) |
         ((c0 & 15) << 14) | ((nw & 15) << 18);
}
// UNLOAD.DRAM: the capture memory (a window of it) to the output stream, i.e. to the armed RX buffer in DRAM.
inline Cmd unload_dram(bool sparse, bool last, unsigned r0 = 0, unsigned nr = 0,
                       unsigned c0 = 0, unsigned nw = 0) {
  Cmd c; c.lo = 3ull | (uint64_t(unload_fields(sparse, last, r0, nr, c0, nw)) << 4); return c;
}
// Deprecated alias (UNLOAD is UNLOAD.DRAM); kept without [[deprecated]] so -Werror runners still build.
inline Cmd unload(bool sparse, bool last, unsigned r0 = 0, unsigned nr = 0,
                  unsigned c0 = 0, unsigned nw = 0) {
  return unload_dram(sparse, last, r0, nr, c0, nw);
}
// SPILL.CHIP (opcode 6; images with BUILD[7]): drain the capture memory like UNLOAD.DRAM (same window fields;
// the `last` bit is ignored) but write its 16-byte beats to consecutive store addresses from `store_byte`
// (16-byte aligned) instead of the output stream: the window in raster order, 4 pixels per word, the last beat
// zero-padded, ceil(rows * words / 4) beats when dense (a full side x side frame is side * side bytes, row
// stride side). Sparse writes the records and the terminator. STORE_WPTR does not move; SPILL_BEATS counts.
// It shares the unload queue with UNLOAD.DRAM, so the STG capture / drain handshake is the same.
// Rules: (1) a frame needed by a kernel launched BEFORE a SPILL.CHIP must be FETCHed before it in list order (the
// FETCH would otherwise wait for the spill, the spill for the kernel: deadlock); (2) no write-after-read check:
// do not spill over store bytes an earlier, possibly still queued FETCH.CHIP reads, over the list, or over a
// region a LOAD.DRAM is writing; (3) host FETCH_PUSH writes are not ordered against spills.
// Encoding: [3:0] 6, [25:4] the UNLOAD fields, [55:32] store byte address ([35:32] ignored).
inline Cmd spill_chip(uint32_t store_byte, bool sparse = false, unsigned r0 = 0, unsigned nr = 0,
                      unsigned c0 = 0, unsigned nw = 0) {
  Cmd c;
  c.lo = 6ull | (uint64_t(unload_fields(sparse, false, r0, nr, c0, nw)) << 4) |
         (uint64_t(store_byte & 0xFFFFF0u) << 32);
  return c;
}
// Store bytes a SPILL.CHIP writes (dense; full frame when nr / nw are 0).
inline uint32_t spill_bytes(unsigned side, unsigned nr = 0, unsigned nw = 0) {
  const uint32_t words = (nr ? nr : side) * (nw ? nw : side / 4);
  return (words + 3) / 4 * 16;
}
inline Cmd data(unsigned slot, uint32_t value) {
  Cmd c; c.lo = 4ull | (uint64_t(slot & 0x3FF) << 4) | (uint64_t(value) << 32); return c;
}
inline Cmd wait_idle() { Cmd c; c.lo = 5; return c; }
inline Cmd end() { Cmd c; c.lo = 15; return c; }

// On-chip save / restore of PE planes (each is an instruction sequence plus a transfer, not one instruction).
// A kernel is the [start, end) IMEM range of uploaded words, e.g. {SETP, STG p+0 bit 0 .. STG p+7 bit 7} for an
// 8-bit value at planes p.. (save), {SETP, LDG p+0 bit 0 .. LDG p+7 bit 7} (restore).
struct Kernel { uint32_t start = 0, end = 0; };
// save_chip: STG kernel (planes -> capture memory) + SPILL.CHIP (capture memory -> store at store_byte).
inline void save_chip(std::vector<Cmd> &list, Kernel stg, uint32_t store_byte, unsigned r0 = 0, unsigned nr = 0,
                      unsigned c0 = 0, unsigned nw = 0) {
  list.push_back(launch(stg.start, stg.end));
  list.push_back(spill_chip(store_byte, false, r0, nr, c0, nw));
}
// restore_chip: FETCH.CHIP (store -> frame slot) + LDG kernel (frame slot -> planes). row_stride is the
// spilled row length: the side for a full frame, 4 * words for a window (which then lands at the top left).
inline void restore_chip(std::vector<Cmd> &list, Kernel ldg, uint32_t store_byte, uint32_t row_stride) {
  list.push_back(fetch_chip(store_byte, row_stride, 1));
  list.push_back(launch(ldg.start, ldg.end));
}
// The off-chip pair, for symmetry: save_dram = STG kernel + UNLOAD.DRAM; restore_dram = (a LOAD.DRAM of the
// bytes, outside the list) + FETCH.CHIP with its watermark + LDG kernel.
inline void save_dram(std::vector<Cmd> &list, Kernel stg, bool last, unsigned r0 = 0, unsigned nr = 0,
                      unsigned c0 = 0, unsigned nw = 0) {
  list.push_back(launch(stg.start, stg.end));
  list.push_back(unload_dram(false, last, r0, nr, c0, nw));
}
inline void restore_dram(std::vector<Cmd> &list, Kernel ldg, uint32_t store_byte, uint32_t row_stride,
                         uint32_t need) {
  list.push_back(fetch_chip(store_byte, row_stride, 1, 0, 0, 0, need));
  list.push_back(launch(ldg.start, ldg.end));
}

// Serialise a list (padded to whole 32-byte words) for store_load.
inline std::vector<uint8_t> list_bytes(const std::vector<Cmd> &cmds) {
  std::vector<uint8_t> out(((cmds.size() + 1) / 2) * 32, 0);
  for (size_t i = 0; i < cmds.size(); ++i)
    for (int b = 0; b < 8; ++b) {
      out[16 * i + b] = uint8_t(cmds[i].lo >> (8 * b));
      out[16 * i + 8 + b] = uint8_t(cmds[i].hi >> (8 * b));
    }
  return out;
}

bool available();                     // image has the I/O subsystem (VERSION)
uint8_t *tx_buffer();                 // zero-copy input space (DMA-able)
uint32_t tx_bytes();
const uint8_t *rx_buffer();
uint32_t rx_bytes();

void io_write(unsigned reg, uint32_t value);
uint32_t io_read(unsigned reg);

// Store mode routes the input stream to the store and lets the fetch engine
// own the frame FIFO; TLAST then marks only unloads flagged `last`.
void enable_store_mode(bool on = true);
void store_load(uint32_t store_byte, uint32_t tx_offset, uint32_t bytes);  // 32-byte aligned
void store_wait();
// LOAD.DRAM: the same host DMA (DRAM -> AXI-Stream -> store) under its on-chip / off-chip name.
inline void load_dram(uint32_t store_byte, uint32_t tx_offset, uint32_t bytes) { store_load(store_byte, tx_offset, bytes); }
inline void load_dram_wait() { store_wait(); }
void list_start(uint32_t list_word32);
bool list_done();
void list_wait();
void rx_arm(uint32_t max_bytes);
uint32_t rx_wait();                   // bytes received; RX buffer ready for the CPU

}  // namespace iob
