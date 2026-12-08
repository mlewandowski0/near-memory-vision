// PixelRNN, frame-parallel ("M1") mapping on the 60 x 60 iob60 / cereals-v1 array: the runner.
// Kernels and plane map: m1.hpp. Mapping, costs and evidence: README.md.
//
//   pixelrnn-m1 BUNDLE OUT_DIR SECONDS WINDOWS [N_RANDOM SEED [EVAL_BUNDLE]]
//
// BUNDLE: weights.i8 (500 x +-1), inputs.f32 (sequences x 16 frames x 64 x 64), expected.i8 (every frame's 23
// intermediate maps, ../reference/export.py). EVAL_BUNDLE: weights.i8 (must be equal), inputs.f32,
// expected_final.i8 (../reference/evaluate.py). Contract: ../reference/README.md; the C++ reference is
// examples/baselines/cpu.hpp (baseline::PixelRNN, kept there: it is also the superseded A53 baseline).
//
// Program order (main):
//   0. untimed set-up: driver, kernel generation and upload (m1::Kernels), constant planes (masks, K) by the
//      legacy DMA path, then the two command lists (update, verify) written once into the store;
//   1. untimed check, step by step (legacy DMA path, one kc_run per kernel): every bundle sequence, every frame's
//      staged mosaic, mosaic at R, gate and hidden state against expected.i8, and the final output;
//   2. untimed check, io-boost path: every bundle sequence through Path::update (the timed code) plus a full
//      readback (frame-15 gate and hidden, every PE outside R zero) and the fetched-layout check;
//   3. untimed check, optional: N_RANDOM seeded random sequences and every EVAL_BUNDLE sequence through
//      Path::update, against the CPU reference (and expected_final.i8);
//   4. timing: campaign::windows (examples/utilization/hardware/windows.hpp, shared with older tools; this program
//      is its only Cereals v1 user) calls Path::update back to back for WINDOWS windows of SECONDS each, cycling
//      through the bundle sequences; timing.csv, iob.json. Every timed output is checked against expected.i8 in the
//      gap between two timed units (check_every, since commit 58e6300c; outside every measured interval). The
//      lv1_board_20261024 binary predates it and checked only the last output of each window.
//
// The timed unit, Path::update (one output = one 16-frame sequence; float frames in DRAM -> int8 output in DRAM):
//   rx_arm; STORE_WPTR = 0; list_start (the stored update list); for each round, for each tile row: CPU sign-pack
//   of that row's frames (NEON on aarch64) into the TX buffer, then store_load of the 3 KB row block (the list's
//   FETCH.CHIPs wait for their round's watermark); list_wait; rx_wait; store_wait; CPU unpack of the four 32 x 32
//   output phases into the int8 64 x 64 image. So the whole input pack (both rounds) is inside the interval; round
//   1's pack and DMA overlap round 0 on the array. The update list:
//     LAUNCH reset;
//     round 0: 4 x (FETCH.CHIP packet p, LAUNCH ldg[p]), prepare, taps[0..15], stage[0..15],
//              per frame 0..6: move, copies, conv16, conv17, gate, update; after frame 5 the 4 FETCH.CHIPs of round 1;
//     round 1: 4 x LAUNCH ldg[p], prepare, taps, stages, per frame 7..15 as above (frame 15: conv18_19 after gate,
//              then save, then update);
//     4 x (LAUNCH stg_out[q], UNLOAD.DRAM of the 32 x 32 window at R, 8 words per row; the last one closes the
//     receive), END.
//   178 launches, 8 FETCH.CHIP, 4 UNLOAD.DRAM; 4,096 output bytes.
//
// Host simulator (-DCEREALS_HOST_SIM): array cycles per output from the simulator's cost model and a per-kernel
// breakdown (stdout); M1_EMIT=DIR writes the distinct programs and the update's launch sequence for
// model_cycles.py (the RTL-calibrated cereals.timing model).
#include "m1.hpp"
#include "pack.hpp"
#include "../../../examples/baselines/cpu.hpp"
#include "io_boost.hpp"
#include "../../../examples/utilization/hardware/windows.hpp"
#ifdef CEREALS_HOST_SIM
#include "../../../hardware/fpga/hostsim/utilization.h"
#endif
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace cereals;
using Image = std::array<int8_t, 4096>;

namespace {
template <class T> std::vector<T> read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() % sizeof(T)) throw std::runtime_error("Invalid file: " + path);
    std::vector<T> data(static_cast<size_t>(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(T));
    if (!f) throw std::runtime_error("Short read: " + path);
    return data;
}
// ---- store and buffer map ----
// The store image of a round is the round's packed frames side by side, as three tile rows: row 64 Ty + y,
// bytes 16 Tx .. 16 Tx + 15 hold frame row y of tile (Ty, Tx) (16 bytes = 64 two-bit codes); 48-byte rows,
// 192 rows, 9 KB per round. Round r at store byte r * 9 KB; the update list at 64 KB, the verify list at 96 KB.
constexpr int W = m1::W, NPX = W * W;
constexpr uint32_t kRoundBytes = 192 * 48;                     // 9 KB per round
constexpr uint32_t kRowBlock = 64 * 48;                        // one tile row: 3 frames, 3 KB
constexpr uint32_t kStoreInput = 0, kStoreList = 64 * 1024, kStoreVerify = 96 * 1024;
constexpr uint32_t kTxInput = 0, kTxList = 32 * 1024, kTxBytes = 48 * 1024;   // TX buffer: inputs, list staging
constexpr unsigned kWinWords = 8;                              // output window: 8 words of 4 pixels = 32 PEs
constexpr uint32_t kPhaseBytes = 32 * kWinWords * 4, kOutputBytes = 4 * kPhaseBytes;   // 1 KB per phase, 4 KB
constexpr uint32_t kVerifyBytes = 6 * NPX;                     // verify list: 6 full frames
static_assert(kStoreInput + 2 * kRoundBytes <= kStoreList, "store map");
static_assert(m1::OY == 0 && m1::OX == 0, "the store layout assumes the tile grid at the origin");

inline int signed_value(int raw, int bits) { return raw & (1 << (bits - 1)) ? raw - (1 << bits) : raw; }
// 2-bit code of an input value.
inline unsigned code(float v) { return v < 0 ? 3u : v > 0 ? 1u : 0u; }

// The generated kernels (m1::Kernels) uploaded into the instruction memory, in this order (which fixes their
// addresses), and their kernel-cache ids. names[] are the labels of the per-kernel cycle breakdowns.
struct Installed {
    m1::Kernels k;
    int reset, ldg[4], prep, taps[16], stage[16], move[m1::TILES], copies, conv[4], gate, update, save, stg_out[4];
    int stg_gate, stg_hidden;   // verify list only: STG of the gate and hidden planes
    std::map<int, std::string> names;
    std::map<int, m1::Program> words;   // as cached (no driver transform: -DCEREALS_NO_MOV_GAPS, SETP-led)
    int add(const m1::Program &p, const std::string &name) {
        if (p.size() > 1000) throw std::runtime_error("kernel " + name + " exceeds 1000 words");
        int id = kc_add(p.data(), (int)p.size());
        if (id < 0) throw std::runtime_error("instruction memory full at kernel " + name);
        names[id] = name;
        words[id] = p;
        return id;
    }
    m1::Program gate_stg, hidden_stg;
    explicit Installed(const std::vector<int8_t> &w) : k(w) {
        reset = add(k.reset, "reset");
        for (int p = 0; p < 4; ++p) ldg[p] = add(k.ldg[p], "ldg");
        prep = add(k.prep, "prepare");
        for (int r = 0; r < 16; ++r) taps[r] = add(k.taps[r], "taps");
        for (int c = 0; c < 16; ++c) stage[c] = add(k.stages[c], "stage");
        for (int t = 0; t < m1::TILES; ++t) move[t] = add(k.move[t], "move");
        copies = add(k.copies, "copies");
        for (int c = 0; c < 4; ++c) conv[c] = add(k.conv[c], c == 0 ? "conv16" : c == 1 ? "conv17" : "conv18_19");
        gate = add(k.gate, "gate");
        update = add(k.update, "update");
        save = add(k.save, "save");
        for (int q = 0; q < 4; ++q) stg_out[q] = add(k.stg_out[q], "stg_out");
        gate_stg = {enc_setp()};
        for (int b = 0; b < 4; ++b) gate_stg.push_back(enc_stg(m1::PGATE + b, b));
        for (int b = 4; b < 8; ++b) gate_stg.push_back(enc_stg(m1::ZERO, b));
        hidden_stg = {enc_setp()};
        for (int b = 0; b < 8; ++b) hidden_stg.push_back(enc_stg(m1::PH + b, b));
        stg_gate = add(gate_stg, "verify");
        stg_hidden = add(hidden_stg, "verify");
    }
};

// ---- legacy transfers (untimed: initialisation and the step-by-step check) ----
// One 60 x 60 byte frame per dma_send / dma_recv; a cached LDG / STG kernel per (base plane, count).
using Packet = std::vector<uint8_t>;
std::map<std::pair<int, int>, int> g_load_kernels, g_store_kernels;
void load_planes(int base, int count, const Packet &bytes) {
    std::memcpy(tx_buf, bytes.data(), NPX);
    dma_send();
    auto it = g_load_kernels.find({base, count});
    if (it == g_load_kernels.end()) {
        m1::Program p{enc_setp()};
        for (int b = 0; b < count; ++b) p.push_back(enc_ldg(base + b, b));
        int id = kc_add(p.data(), (int)p.size());
        if (id < 0) throw std::runtime_error("instruction memory full (load kernel)");
        it = g_load_kernels.emplace(std::make_pair(base, count), id).first;
    }
    kc_run(it->second);
}
Packet read_planes(int base, int bits) {
    auto it = g_store_kernels.find({base, bits});
    if (it == g_store_kernels.end()) {
        m1::Program p{enc_setp()};
        for (int b = 0; b < bits; ++b) p.push_back(enc_stg(base + b, b));
        for (int b = bits; b < 8; ++b) p.push_back(enc_stg(m1::ZERO, b));
        int id = kc_add(p.data(), (int)p.size());
        if (id < 0) throw std::runtime_error("instruction memory full (store kernel)");
        it = g_store_kernels.emplace(std::make_pair(base, bits), id).first;
    }
    kc_run(it->second);
    dma_recv();
    Packet bytes(NPX);
    std::memcpy(bytes.data(), rx_buf, NPX);
    return bytes;
}
// Constant planes [base, base + count) from a per-plane predicate.
void load_constant(int base, int count, const std::function<bool(int, int, int)> &bit) {
    for (int first = 0; first < count; first += 8) {
        const int n = std::min(8, count - first);
        Packet bytes(NPX, 0);
        for (int y = 0; y < W; ++y)
            for (int x = 0; x < W; ++x)
                for (int b = 0; b < n; ++b)
                    bytes[y * W + x] |= uint8_t(bit(base + first + b, y, x)) << b;
        load_planes(base + first, n, bytes);
    }
}

// Packet p (rows 4 r + p) of a round as the PE frame: tile t of the round holds frame frames[t] (nullptr: zero).
Packet round_packet(const std::array<const float *, m1::TILES> &frames, int p) {
    Packet bytes(NPX, 0);
    for (int t = 0; t < m1::TILES; ++t) {
        if (!frames[t]) continue;
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) {
                unsigned byte = 0;
                for (int k = 0; k < 4; ++k) byte |= code(frames[t][(4 * r + p) * 64 + 4 * c + k]) << (2 * k);
                bytes[(m1::tile_y(t) + r) * W + m1::tile_x(t) + c] = uint8_t(byte);
            }
    }
    return bytes;
}

struct Checker {
    uint64_t values = 0, outside = 0;
    static void fail(const std::string &what, int i, int got, int want) {
        throw std::runtime_error(what + " mismatch at y=" + std::to_string(i / 64) + " x=" + std::to_string(i % 64) +
                                 " got=" + std::to_string(got) + " expected=" + std::to_string(want));
    }
    // A polyphase sign image (bit q of byte at PE (oy + y', ox + x') = [value < 0] of pixel (2y'+py, 2x'+px)).
    void signs(const Packet &bytes, int bit0, int oy, int ox, const int8_t *ref, const std::string &what) {
        for (int y = 0; y < 32; ++y)
            for (int x = 0; x < 32; ++x)
                for (int q = 0; q < 4; ++q) {
                    const int i = (2 * y + (q & 1)) * 64 + 2 * x + (q >> 1);
                    const int got = (bytes[(oy + y) * W + ox + x] >> (bit0 + q)) & 1 ? -1 : 1;
                    if (got != ref[i]) fail(what, i, got, ref[i]);
                    ++values;
                }
    }
    void image(const Image &got, const int8_t *ref, const std::string &what) {
        for (int i = 0; i < 4096; ++i) {
            if (got[i] != ref[i]) fail(what, i, got[i], ref[i]);
            ++values;
        }
    }
};

// ---- the io-boost path ----
struct ListStats { int fetch = 0, launch = 0, unload = 0, end = 0; size_t bytes = 0; };
struct Path {
    Installed &K;
    ListStats update_list, verify_list;
    uint64_t updates = 0, layout_checked = 0;
    bool record = false;                          // keep per-update phase times (timing windows only)
    std::vector<std::array<double, 5>> phases;   // pack, load, tail, unpack, total (us)
    static constexpr int kRound1FetchAfter = 5;   // round 1's FETCHes follow this round-0 frame's recurrence
    explicit Path(Installed &k) : K(k) {}

    static iob::Cmd launch_cmd(int id) {
        if (id < 0 || id >= g_kc_n) throw std::runtime_error("io-boost list: invalid kernel id");
        return iob::launch(g_kc[id].off, g_kc[id].off + g_kc[id].len);
    }
    static uint32_t round_base(int r) { return kStoreInput + r * kRoundBytes; }
    // FETCH.CHIP of input packet p of round r: PE row y reads store row 4 (y % 48) + p (MR 48 row wrap, so the
    // 60-row frame repeats rows; only tile rows are used), columns in beats of 12 pixels with MCW 4 (48 bytes,
    // wrapping); watermark = the end of the round, so a FETCH waits for the round's three row blocks.
    struct Fetch { uint32_t base, stride; unsigned sx, mr, mcw; uint32_t need; };
    static Fetch packet_fetch(int r, int p) {
        return {round_base(r) + 48u * p, 192u, 1u, W > 48 ? 48u : 0u, 4u, round_base(r) + kRoundBytes};
    }
    static uint32_t fetch_addr(const Fetch &d, int y, int x) {   // fetch_engine.sv address map, 12-pixel beats
        const unsigned mr = d.mr ? d.mr : 63, mcw = d.mcw ? d.mcw : W / 12;
        return d.base + (y % mr) * d.stride + ((x / 12) % mcw) * 12 * d.sx + (x % 12) * d.sx;
    }
    // The update list (see the file header). Untimed: built and stored once by install().
    std::vector<iob::Cmd> build_update(ListStats &st) const {
        std::vector<iob::Cmd> c;
        auto L = [&](int id) { c.push_back(launch_cmd(id)); ++st.launch; };
        auto F = [&](int r, int p) {
            const Fetch d = packet_fetch(r, p);
            uint32_t hi = 0;
            for (int y = 0; y < W; ++y)
                for (int x = 0; x < W; ++x) hi = std::max(hi, fetch_addr(d, y, x) + 1);
            if (hi > d.need) throw std::runtime_error("io-boost list: FETCH reads past its round");
            c.push_back(iob::fetch_chip(d.base, d.stride, d.sx, 0, d.mr, d.mcw, d.need));
            ++st.fetch;
        };
        L(K.reset);
        int f = 0;
        for (int r = 0; r < m1::ROUNDS; ++r) {
            for (int p = 0; p < 4; ++p) {
                if (r == 0) F(0, p);
                L(K.ldg[p]);
            }
            L(K.prep);
            for (int rg = 0; rg < 16; ++rg) L(K.taps[rg]);
            for (int ch = 0; ch < 16; ++ch) L(K.stage[ch]);
            for (size_t i = 0; i < K.k.round_tiles[r].size(); ++i, ++f) {
                L(K.move[K.k.tile_of(f)]);
                L(K.copies); L(K.conv[0]); L(K.conv[1]); L(K.gate);
                if (f == m1::FRAMES - 1) { L(K.conv[2]); L(K.conv[3]); L(K.save); }
                L(K.update);
                if (r == 0 && f == kRound1FetchAfter)
                    for (int p = 0; p < 4; ++p) F(1, p);
            }
        }
        for (int q = 0; q < 4; ++q) {
            L(K.stg_out[q]);
            c.push_back(iob::unload_dram(false, q == 3, m1::RY, 32, m1::RX / 4, kWinWords));
            ++st.unload;
        }
        c.push_back(iob::end());
        ++st.end;
        return c;
    }
    // The verify list (untimed check only): the 4 output phases, the gate and the hidden planes as 6 full frames.
    std::vector<iob::Cmd> build_verify(ListStats &st) const {
        std::vector<iob::Cmd> c;
        const int ids[6] = {K.stg_out[0], K.stg_out[1], K.stg_out[2], K.stg_out[3], K.stg_gate, K.stg_hidden};
        for (int i = 0; i < 6; ++i) {
            c.push_back(launch_cmd(ids[i])); ++st.launch;
            c.push_back(iob::unload_dram(false, i == 5)); ++st.unload;
        }
        c.push_back(iob::end());
        ++st.end;
        return c;
    }
    // Untimed set-up: both lists into the store.
    void install() {
        if (!iob::available()) throw std::runtime_error("image has no io-boost subsystem");
        if (iob::tx_bytes() < kTxBytes || iob::rx_bytes() < kVerifyBytes + 16)
            throw std::runtime_error("io-boost DMA buffers too small");
        update_list = verify_list = ListStats{};
        for (auto [cmds, store, st] : {std::tuple{build_update(update_list), kStoreList, &update_list},
                                       std::tuple{build_verify(verify_list), kStoreVerify, &verify_list}}) {
            const std::vector<uint8_t> bytes = iob::list_bytes(cmds);
            if (store + bytes.size() > (store == kStoreList ? kStoreVerify : 512u * 1024))
                throw std::runtime_error("io-boost list overlaps the next store region");
            st->bytes = bytes.size();
            std::memcpy(iob::tx_buffer() + kTxList, bytes.data(), bytes.size());
            iob::store_load(store, kTxList, (uint32_t)bytes.size());
            iob::store_wait();
        }
    }
    // Tile t of round r: its frame's rows in the round image.
    static uint32_t frame_offset(int r, int t) { return round_base(r) + (64 * (t / 3)) * 48 + 16 * (t % 3); }

    // ================================ TIMED: one output ================================
    // Everything from t0 to the return is the timed unit (the windows harness adds only its own clock reads).
    Image update(const float *frames) {
        using Clock = std::chrono::steady_clock;
        auto us = [](Clock::duration d) { return std::chrono::duration<double, std::micro>(d).count(); };
        Image out;
        const auto t0 = Clock::now();
        Clock::duration pack_time{}, load_time{};
        iob::rx_arm(2 * kOutputBytes);
        iob::io_write(iob::STORE_WPTR, kStoreInput / 16);
        iob::list_start(kStoreList / 32);
        // The list is running: it resets the state, then its first FETCH.CHIP waits for round 0's watermark.
        // Pack and load round 0 (the array waits), then round 1 (overlapping round 0 on the array), one tile row
        // (3 KB) per store DMA so the DMA of a row overlaps the pack of the next.
        bool finite = true;
        uint8_t *tx = iob::tx_buffer() + kTxInput;
        int f = 0;
        for (int r = 0; r < m1::ROUNDS; ++r) {
            const auto &tiles = K.k.round_tiles[r];
            for (int row = 0; row < 3; ++row) {
                const auto a = Clock::now();
                bool used = false;
                for (size_t i = 0; i < tiles.size(); ++i)
                    if (tiles[i] / 3 == row) {
                        finite &= m1_pack::frame(frames + (size_t)(f + i) * 4096, tx + frame_offset(r, tiles[i]), 48);
                        used = true;
                    }
                const auto b = Clock::now();
                if (used || row == 2) {   // the round's last row block completes its FETCH watermark
                    iob::store_wait();    // one MM2S at a time
                    const uint32_t off = round_base(r) + row * kRowBlock;
                    iob::store_load(off, kTxInput + off, kRowBlock);
                }
                pack_time += b - a;
                load_time += Clock::now() - b;
            }
            f += (int)tiles.size();
        }
        const auto c = Clock::now();   // tail: the rest of the list, the output DMA, the last store DMA
        iob::list_wait();
        const uint32_t n = iob::rx_wait();
        iob::store_wait();
        const auto d = Clock::now();
        if (!finite) throw std::runtime_error("Non-finite normalized input");
        if (n != kOutputBytes)
            throw std::runtime_error("io-boost update: " + std::to_string(n) + " output bytes, expected " +
                                     std::to_string(kOutputBytes));
        m1_pack::unpack(iob::rx_buffer(), out.data());
        if (record) {
            const auto e = Clock::now();
            phases.push_back({us(pack_time), us(load_time), us(d - c), us(e - d), us(e - t0)});
        }
        ++updates;
        return out;
    }

    // ================================ untimed checks ================================
    // The fetched frames equal the legacy packets for these inputs (tile PEs), byte for byte.
    void check_layout(const float *frames) {
        std::vector<uint8_t> store(kStoreInput + 2 * kRoundBytes, 0);
        int f = 0;
        for (int r = 0; r < m1::ROUNDS; ++r) {
            std::array<const float *, m1::TILES> slot{};
            for (int t : K.k.round_tiles[r]) {
                slot[t] = frames + (size_t)f * 4096;
                m1_pack::frame_scalar(slot[t], store.data() + frame_offset(r, t), 48);
                ++f;
            }
            for (int p = 0; p < 4; ++p) {
                const Packet legacy = round_packet(slot, p);
                const Fetch d = packet_fetch(r, p);
                for (int t : K.k.round_tiles[r])
                    for (int y = m1::tile_y(t); y < m1::tile_y(t) + 16; ++y)
                        for (int x = m1::tile_x(t); x < m1::tile_x(t) + 16; ++x) {
                            if (store[fetch_addr(d, y, x)] != legacy[y * W + x])
                                throw std::runtime_error("io-boost: fetched frame differs from the legacy packet");
                            ++layout_checked;
                        }
            }
        }
    }
    // The state the last update left: output (again), gate and hidden of frame 15, zeros outside R.
    void check_full(const Image &out, const int8_t *ref15, Checker &chk) {
        iob::rx_arm(kVerifyBytes + 16);
        iob::list_start(kStoreVerify / 32);
        iob::list_wait();
        const uint32_t n = iob::rx_wait();
        if (n != kVerifyBytes) throw std::runtime_error("io-boost readback: " + std::to_string(n) + " bytes");
        const uint8_t *rx = iob::rx_buffer();
        const uint8_t *gate = rx + 4 * NPX, *hidden = rx + 5 * NPX;
        for (int y = 0; y < W; ++y)
            for (int x = 0; x < W; ++x) {
                const int pe = y * W + x;
                if (!m1::in_region(y, x)) {
                    for (int i = 0; i < 6; ++i, ++chk.outside)
                        if (rx[i * NPX + pe]) throw std::runtime_error("io-boost: nonzero PE outside the region");
                    continue;
                }
                for (int q = 0; q < 4; ++q) {
                    const int ly = 2 * (y - m1::RY) + (q & 1), lx = 2 * (x - m1::RX) + (q >> 1), i = ly * 64 + lx;
                    const int o = signed_value(rx[q * NPX + pe], 7);
                    const int g = (gate[pe] >> q) & 1 ? -1 : 1;
                    const int h = signed_value(((hidden[pe] >> q) & 1) | (((hidden[pe] >> (4 + q)) & 1) << 1), 2);
                    if (o != out[i]) throw std::runtime_error("io-boost: window and full readback differ");
                    if (g != ref15[21 * 4096 + i]) Checker::fail("frame-15 gate", i, g, ref15[21 * 4096 + i]);
                    if (h != ref15[22 * 4096 + i]) Checker::fail("frame-15 hidden", i, h, ref15[22 * 4096 + i]);
                    chk.values += 2;
                }
            }
    }
};

// ---- the step-by-step legacy path: same kernels, DMA'd packets, every intermediate checked ----
struct Breakdown {
    std::map<std::string, uint64_t> cycles;
    std::map<std::string, uint64_t> launches;
};
Image run_steps(Installed &K, const float *frames, const int8_t *expected, Checker &chk, Breakdown *bd) {
    auto run = [&](int id) {
#ifdef CEREALS_HOST_SIM
        const uint64_t c0 = sim_cycles();
        kc_run(id);
        if (bd) {
            bd->cycles[K.names.at(id)] += sim_cycles() - c0;
            bd->launches[K.names.at(id)] += 1;
        }
#else
        (void)bd;
        kc_run(id);
#endif
    };
    run(K.reset);
    int f = 0;
    Image out{};
    for (int r = 0; r < m1::ROUNDS; ++r) {
        const auto &tiles = K.k.round_tiles[r];
        std::array<const float *, m1::TILES> slot{};
        for (size_t i = 0; i < tiles.size(); ++i) slot[tiles[i]] = frames + (size_t)(f + i) * 4096;
        for (int p = 0; p < 4; ++p) {
            std::memcpy(tx_buf, round_packet(slot, p).data(), NPX);
            dma_send();
            run(K.ldg[p]);
        }
        run(K.prep);
        for (int rg = 0; rg < 16; ++rg) run(K.taps[rg]);
        for (int c = 0; c < 16; ++c) run(K.stage[c]);
        if (expected) {   // staged mosaics of the round's frames
            const Packet xs[3] = {read_planes(m1::XST, 8), read_planes(m1::XST + 8, 8), read_planes(m1::XST + 16, 8)};
            const Packet xs2[2] = {read_planes(m1::XST + 24, 8), read_planes(m1::XST + 32, 4)};
            for (size_t i = 0; i < tiles.size(); ++i) {
                const int t = tiles[i], plane = 4 * t;
                const Packet &bytes = plane < 24 ? xs[plane / 8] : xs2[(plane - 24) / 8];
                chk.signs(bytes, plane % 8, m1::stage_y(t), m1::stage_x(t),
                          expected + (size_t)((f + i) * 23 + 16) * 4096, "staged mosaic frame " + std::to_string(f + i));
            }
        }
        for (size_t i = 0; i < tiles.size(); ++i, ++f) {
            const int8_t *ref = expected ? expected + (size_t)f * 23 * 4096 : nullptr;
            run(K.move[tiles[i]]);
            if (ref) chk.signs(read_planes(m1::PX, 8), 4, m1::RY, m1::RX, ref + 16 * 4096, "mosaic at R frame " + std::to_string(f));
            run(K.copies); run(K.conv[0]); run(K.conv[1]); run(K.gate);
            if (f == m1::FRAMES - 1) { run(K.conv[2]); run(K.conv[3]); run(K.save); }
            run(K.update);
            if (ref) {
                chk.signs(read_planes(m1::PGATE, 4), 0, m1::RY, m1::RX, ref + 21 * 4096, "gate frame " + std::to_string(f));
                chk.signs(read_planes(m1::PH, 8), 4, m1::RY, m1::RX, ref + 22 * 4096, "hidden frame " + std::to_string(f));
            }
        }
    }
    std::array<Packet, 4> ph;
    for (int q = 0; q < 4; ++q) {
#ifdef CEREALS_HOST_SIM
        const uint64_t c0 = sim_cycles();
        ph[q] = read_planes(m1::POUT + 7 * q, 7);
        if (bd) { bd->cycles["stg_out"] += sim_cycles() - c0; bd->launches["stg_out"] += 1; }
#else
        ph[q] = read_planes(m1::POUT + 7 * q, 7);
#endif
    }
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 32; ++x)
            for (int q = 0; q < 4; ++q)
                out[(2 * y + (q & 1)) * 64 + 2 * x + (q >> 1)] =
                    (int8_t)signed_value(ph[q][(m1::RY + y) * W + m1::RX + x], 7);
    return out;
}

void random_frame(std::mt19937 &rng, int kind, float *v) {   // as pixelrnn_corpus.cpp
    std::uniform_int_distribution<int> sign(-1, 1), d10(0, 9);
    const int bx = d10(rng) + 1;
    for (int i = 0; i < 4096; ++i) {
        int s;
        switch (kind % 4) {
            case 0: s = sign(rng); break;
            case 1: s = d10(rng) < 8 ? 0 : sign(rng); break;
            case 2: s = d10(rng) < 8 ? 1 : sign(rng); break;
            default: s = (((i / 64) / bx + (i % 64) / bx) % 3) - 1; break;
        }
        v[i] = 0.25f * (float)s * (1 + d10(rng));
    }
}

#ifdef CEREALS_HOST_SIM
// M1_EMIT=DIR: programs.txt (one line per installed kernel: id, name, words in hex, as passed to kc_add; with
// CEREALS_NO_MOV_GAPS the driver inserts no words) and launches.txt (the update list's launches, one kernel id per
// line), for model_cycles.py.
void emit(const Installed &K, const Path &path, const std::string &dir) {
    std::filesystem::create_directories(dir);
    std::ofstream prog(dir + "/programs.txt"), seq(dir + "/launches.txt");
    for (const auto &[id, name] : K.names) {
        prog << id << ' ' << name;
        for (uint32_t w : K.words.at(id)) prog << ' ' << std::hex << w << std::dec;
        prog << '\n';
    }
    ListStats st;
    for (const iob::Cmd &c : path.build_update(st)) {
        const unsigned op = c.lo & 15;
        if (op == 2) {
            const int start = int((c.lo >> 4) & 0x1FFF);
            for (const auto &[id, name] : K.names)
                if (g_kc[id].off == start) seq << id << '\n';
        }
    }
}
#endif
}  // namespace

int main(int argc, char **argv) try {
    if (argc != 5 && argc != 7 && argc != 8)
        throw std::runtime_error("usage: pixelrnn-m1 BUNDLE OUT SECONDS WINDOWS [N_RANDOM SEED [EVAL_BUNDLE]]");
    const std::string bundle = argv[1], dir = argv[2];
    std::filesystem::create_directories(dir);
    auto weights = read_file<int8_t>(bundle + "/weights.i8");
    auto inputs = read_file<float>(bundle + "/inputs.f32");
    auto expected = read_file<int8_t>(bundle + "/expected.i8");
    if (weights.size() != 500 || inputs.empty() || inputs.size() % (16 * 4096) || expected.size() != inputs.size() * 23)
        throw std::runtime_error("Invalid diagnostic bundle");
    for (auto w : weights)
        if (w != 1 && w != -1) throw std::runtime_error("Nonbinary weight");
    m1_pack::self_test();
    // 0. Untimed set-up: driver, the zero plane, the kernels, the constant planes.
    if (driver_init()) throw std::runtime_error("Driver init");
    q_enable(true);
    {
        m1::Program z{enc_setp(), enc_movi(m1::ZERO, 0, 1)};
        kc_run(kc_add(z.data(), (int)z.size()));
        q_sync_all();
    }
    Installed K(weights);
    kc_run(kc_add(K.k.init_zero.data(), (int)K.k.init_zero.size()));
    // Constant planes: region, tile-edge, compaction and deposit masks; K of the four recurrent convolutions.
    load_constant(m1::REGION, 1, [&](int pl, int y, int x) { return m1::mask_bit(K.k.M, pl, y, x); });
    load_constant(m1::NTOP, m1::XST - m1::NTOP, [&](int pl, int y, int x) { return m1::mask_bit(K.k.M, pl, y, x); });
    for (int c = 0; c < 4; ++c)
        load_constant(m1::K_BASE[c], 28, [&](int pl, int y, int x) {
            const int i = pl - m1::K_BASE[c], q = i / 7;
            return ((m1::k_value(c, weights, y, x, q) >> (i % 7)) & 1) != 0;
        });
    q_sync_all();
    const int count = (int)(inputs.size() / (16 * 4096));
    auto ref = [&](int s) { return expected.data() + (size_t)s * 16 * 23 * 4096; };
    auto ref15 = [&](int s) { return ref(s) + (size_t)15 * 23 * 4096; };
    int words_taps = 0, words_stage = 0;
    for (int r = 0; r < 16; ++r) words_taps += (int)K.k.taps[r].size();
    for (int c = 0; c < 16; ++c) words_stage += (int)K.k.stages[c].size();
    std::printf("PixelRNN M1 (%d x %d): IMEM words %d of %d, %d kernels; taps %d words, staging %d words; "
                "shared terms %zu (model %d cycles per region-round), adjacent RAW macros %d; round-0 tiles",
                W, W, g_kc_next, KC_TOP, g_kc_n, words_taps, words_stage, K.k.cse.terms.size(), K.k.cse.cost,
                K.k.adjacent_raw);
    for (int t : K.k.round_tiles[0]) std::printf(" %d", t);
    std::printf("\n");
    for (int c = 0; c < 16; ++c) {
        const auto &cp = K.k.cplan[c];
        const auto &sp = K.k.splan[c];
        std::printf("  channel %2d: %s minority %2zu taps", c, cp.negative_minority ? "neg" : "pos", cp.taps.size());
        std::printf("; anchor (%d,%d), %zu stops, stage model %d cycles\n", sp.ay, sp.ax, sp.stops.size(), sp.cycles);
    }

    // 1. Step by step on the legacy path, every intermediate checked.
    Checker chk;
    Breakdown bd;
    for (int s = 0; s < count; ++s) {
        const Image out = run_steps(K, inputs.data() + (size_t)s * 16 * 4096, ref(s), chk, nullptr);
        chk.image(out, ref15(s) + 20 * 4096, "step-by-step output sequence " + std::to_string(s));
    }
#ifdef CEREALS_HOST_SIM
    uint64_t steps_cycles;
    {
        q_sync_all();
        const uint64_t c0 = sim_cycles();
        const Image out = run_steps(K, inputs.data(), nullptr, chk, &bd);
        q_sync_all();
        steps_cycles = sim_cycles() - c0;
        chk.image(out, ref15(0) + 20 * 4096, "step-by-step output (timed breakdown)");
    }
#endif
    std::printf("step-by-step path: %d sequences, %llu values checked (every frame's staged mosaic, mosaic at R, "
                "gate, hidden; final output)\n", count, (unsigned long long)chk.values);

    // 2. The io-boost list path.
    q_sync_all();
    q_enable(false);
    q_enable(true);
    iob::enable_store_mode(true);
    Path path(K);
    path.install();
    std::printf("update list: %d commands (%d FETCH, %d LAUNCH, %d UNLOAD), %zu bytes; verify list %zu bytes\n",
                path.update_list.fetch + path.update_list.launch + path.update_list.unload + path.update_list.end,
                path.update_list.fetch, path.update_list.launch, path.update_list.unload, path.update_list.bytes,
                path.verify_list.bytes);
    Image result{};
    for (int s = 0; s < count; ++s) {
#ifdef CEREALS_HOST_SIM
        const uint64_t e0 = sim_executes(), c0 = sim_cycles();
#endif
        path.check_layout(inputs.data() + (size_t)s * 16 * 4096);
        result = path.update(inputs.data() + (size_t)s * 16 * 4096);
#ifdef CEREALS_HOST_SIM
        const uint64_t cy = sim_cycles() - c0;
        std::printf("sequence %d: list launches %llu, array cycles %llu (step-by-step %llu)\n", s,
                    (unsigned long long)(sim_executes() - e0), (unsigned long long)cy, (unsigned long long)steps_cycles);
#endif
        chk.image(result, ref15(s) + 20 * 4096, "io-boost output sequence " + std::to_string(s));
        path.check_full(result, ref15(s), chk);
    }
    std::printf("verified %d bundle sequences on the io-boost path (%llu values, %llu outside-region readings zero)\n",
                count, (unsigned long long)chk.values, (unsigned long long)chk.outside);
#ifdef CEREALS_HOST_SIM
    {
        uint64_t total = 0;
        std::printf("array cycles per update by kernel (host simulator model, step-by-step run of sequence 0):\n");
        for (auto &[name, cy] : bd.cycles) {
            std::printf("  %-10s %8llu cycles  %4llu launches\n", name.c_str(), (unsigned long long)cy,
                        (unsigned long long)bd.launches[name]);
            total += cy;
        }
        std::printf("  %-10s %8llu cycles\n", "total", (unsigned long long)total);
        if (const char *e = std::getenv("M1_EMIT")) emit(K, path, e);
    }
#endif

    // 3. Optional corpus against the CPU reference.
    uint64_t corpus_sequences = 0, corpus_values = 0;
    if (argc >= 7) {
        const int n_random = std::stoi(argv[5]);
        std::mt19937 rng((unsigned)std::stoul(argv[6]));
        baseline::PixelRNN cpu(weights.data(), 1);
        std::vector<float> seq(16 * 4096);
        auto compare = [&](const float *x, const int8_t *final_ref, const std::string &what) {
            path.check_layout(x);
            const Image got = path.update(x);
            cpu.reset();
            for (int f = 0; f < 16; ++f) cpu.frame(x + f * 4096, f == 15);
            for (int i = 0; i < 4096; ++i)
                if (got[i] != cpu.output[i] || (final_ref && got[i] != final_ref[i]))
                    throw std::runtime_error(what + " mismatch at " + std::to_string(i));
            ++corpus_sequences;
            corpus_values += final_ref ? 2 * 4096 : 4096;
        };
        for (int k = 0; k < n_random; ++k) {
            for (int f = 0; f < 16; ++f) random_frame(rng, k, seq.data() + f * 4096);
            compare(seq.data(), nullptr, "random sequence " + std::to_string(k));
        }
        if (argc == 8) {
            const std::string eb = argv[7];
            auto ew = read_file<int8_t>(eb + "/weights.i8");
            auto ein = read_file<float>(eb + "/inputs.f32");
            auto eexp = read_file<int8_t>(eb + "/expected_final.i8");
            if (ew != weights) throw std::runtime_error("Evaluation bundle uses different weights");
            if (ein.empty() || ein.size() % (16 * 4096) || eexp.size() != ein.size() / 16)
                throw std::runtime_error("Invalid evaluation bundle");
            for (size_t e = 0; e < ein.size() / (16 * 4096); ++e)
                compare(ein.data() + e * 16 * 4096, eexp.data() + e * 4096, "evaluation sequence " + std::to_string(e));
        }
        std::printf("corpus: %llu sequences (%d random) bit-exact against the CPU reference\n",
                    (unsigned long long)corpus_sequences, n_random);
    }

    // 4. Timing: the windows harness of the other runners.
    campaign::ActivityCapture activity("pixelrnn-m1");
    auto work = [&](int s) {
        auto a = campaign::now();
        activity.start();
        {
            cereals_profile::Phase host_phase(cereals_profile::ALGORITHM);
            result = path.update(inputs.data() + (size_t)s * 16 * 4096);
        }
        activity.stop();
        return campaign::Stamp{a, campaign::now()};
    };
    auto check = [&](int s) { chk.image(result, ref15(s) + 20 * 4096, "window output"); };
    for (int s = 0; s < count; ++s) { work(s); check(s); }
    path.record = true;
    // Every timed output is checked against the reference, between timed units (excluded from the time per output,
    // included in the energy window).
    campaign::windows(work, check, count, std::stod(argv[3]), std::stoi(argv[4]), dir, /*check_every=*/true);
    campaign::correctness(dir, "pixelrnn-m1", chk.values + corpus_values);
    {
        std::ofstream j(dir + "/iob.json");
        const auto &u = path.update_list;
        j << "{\"mapping\":\"m1\",\"side\":" << W << ",\"update_list\":{\"commands\":" << u.fetch + u.launch + u.unload + u.end
          << ",\"fetch\":" << u.fetch << ",\"launch\":" << u.launch << ",\"unload\":" << u.unload
          << ",\"bytes\":" << u.bytes << "},\"imem_words\":" << g_kc_next << ",\"kernels\":" << g_kc_n
          << ",\"updates\":" << path.updates << ",\"outside_region_values_checked\":" << chk.outside
          << ",\"fetch_layout_bytes_checked\":" << path.layout_checked << ",\"corpus_sequences\":" << corpus_sequences
          << ",\"pack\":\"" << m1_pack::implementation() << "\",\"phases_us\":{";
        const char *names[5] = {"pack", "load", "tail", "unpack", "total"};
        for (int i = 0; i < 5; ++i) {
            std::vector<double> v;
            for (const auto &p : path.phases) v.push_back(p[i]);
            std::sort(v.begin(), v.end());
            j << "\"" << names[i] << "\":" << (v.empty() ? 0.0 : v[v.size() / 2]) << ",";
        }
        j << "\"updates\":" << path.phases.size() << "}}\n";
        if (!j) throw std::runtime_error("iob.json output failed");
    }
    iob::enable_store_mode(false);
    std::printf("PIXELRNN M1 PASS\n");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
