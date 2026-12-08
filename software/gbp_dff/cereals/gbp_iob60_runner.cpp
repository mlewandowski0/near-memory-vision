// GBP-DFF (depth from focus + Gaussian belief propagation), program stage S11, on the io-boost I/O path of the
// 60 x 60 iob60 / cereals-v1 image (N = 120), and of 48 x 48 builds (N = 96) as a host-simulator regression.
// The bundle (program words, segments, focal stack, expected output) comes from
// software/gbp_dff/cereals/export.py; the mapping, costs and evidence are in README.md.
// Step 3 of 3 (export.py -> build.sh -> this runner). Read README.md sections 4-5 first, then build_list() (the
// command list) and the TIMED banner in main() (the timed unit, one_output).
//
//   gbp_iob60 <bundle-dir> [passes=1]            (GBP_REPEAT_SECONDS=<s>: also a back-to-back timing run)
//
// Per depth map: ONE store DMA, ONE command list, ONE receive.
//   * the raw focal stack -- 32 slices x N x N uint8, raster, slice-major (focal_stack.raw), as a sensor would
//     leave it in DRAM -- sits in iob::tx_buffer() before the timer starts;
//   * iob::store_load() DMAs it (N = 120: 460,800 B, 88 % of the 512 KB URAM store) to store byte 0;
//   * the command list sits in the store right behind the stack (written once at start-up, untimed):
//       LAUNCH focus.init
//       32 slices x 4 lanes l = 2a + b:
//         FETCH.CHIP base k*N*N + N*a + b, row stride 2N, SX 2 (the stride-2 polyphase lane (a, b) of slice k is
//                    one PE_SIZE x PE_SIZE frame); watermark = the lane's last byte + 1, so it waits only for
//                    its own data
//         LAUNCH focus.load{l}            (the lane's 8 LDGs)
//         after lane 3: LAUNCH focus.slice (response + running max of the 4 lanes; a separate launch, so lane 3's
//                    frame slot is freed before it runs)
//       LAUNCH focus.threshold + focus.clear, LAUNCH restrict, 20 / 40 / 5 iterations of the levels N/12, N/2, N
//       (one launch per iteration), the read-out beliefs and the two transfers
//       4 x { LAUNCH store{l}; UNLOAD.DRAM dense (`last` on lane 3) }, END
//     so the four PE_SIZE x PE_SIZE output lane frames arrive back to back in one S2MM transfer. The output stays
//     in this polyphase lane layout (lane 2a + b holds pixel (2y + a, 2x + b)); nothing re-interleaves it.
//   * the host per output (the timed unit, one_output): rx_arm, store_load, list_start, list_wait, rx_wait,
//     store_wait.
// The stack fills most of the store, so the next output's store_load starts only after list_wait (no double
// buffering: 2 x 460,800 B > 512 KB); it never overwrites bytes a FETCH of the running list still reads.
//
// Checks (all untimed): every pass byte for byte against expected_lane{0..3}.raw; on an iob60 image the BUILD word
// (PE side, DIVSTEP + XOP) before the run and REMOVED_OP after it (a removed instruction word = error). Exit: 0
// exact, 1 mismatch, 2 error.
//
// Build switch -DGBP_FOCUS_JOINED: lane 3's LDG and the slice update as ONE launch, as the 48 x 48 io-boost runner
// (cereals-io-boost tools/belief_propagation/gbp_iob_runner.cpp, board 1.560 ms) did. Kept to reproduce the
// README's split-versus-joined comparison; no 60 x 60 result uses it. In the host simulator it is bit-exact
// without CEREALS_SIM_LDG_HAZARD and fails with CEREALS_SIM_LDG_HAZARD=1, whose model makes an LDG'd plane
// visible only at the end of its launch (see README).
#include "gbp_program.hpp"

#include "driver.h"
#include "io_boost.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef GBP_FOCUS_STAGE
#error "gbp_iob60_runner needs a focus bundle (software/gbp_dff/cereals/export.py)"
#endif

using namespace cereals;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int kLane = int(PE_SIZE), kSide = 2 * kLane;
constexpr uint32_t kSliceBytes = uint32_t(kSide) * kSide;                       // 14,400 at N = 120
constexpr uint32_t kStackBytes = uint32_t(gbp::FOCUS_SLICES) * kSliceBytes;     // 460,800
constexpr uint32_t kStoreBytes = 512 * 1024;
constexpr uint32_t kStackStore = 0;                          // store: stack, then the list
constexpr uint32_t kListStore = kStackStore + kStackBytes;   // 32-byte aligned
constexpr uint32_t kStackTx = 0;                             // tx_buffer: stack, then the list staging
constexpr uint32_t kListTx = kStackBytes;
constexpr uint32_t kOutBytes = 4 * FRAME_BYTES;              // 14,400
constexpr uint32_t kRowStride = 2 * kSide, kSx = 2;
static_assert(FRAME_BYTES == uint32_t(kLane) * kLane, "one lane frame is one PE_SIZE x PE_SIZE frame");
static_assert(gbp::ARRAY_SIDE == kLane && gbp::IMAGE_SIDE == kSide, "bundle exported for another array size (--ppa)");
static_assert(kListStore % 32 == 0 && kStackBytes % 32 == 0, "store_load needs 32-byte alignment");
static_assert(kStackBytes < kStoreBytes, "the focal stack must fit the URAM store");

std::vector<uint8_t> read_file(const std::string &path, size_t bytes) {
    std::ifstream s(path, std::ios::binary | std::ios::ate);
    if (!s || static_cast<size_t>(s.tellg()) != bytes)
        throw std::runtime_error("expected a " + std::to_string(bytes) + "-byte file: " + path);
    std::vector<uint8_t> v(bytes);
    s.seekg(0);
    s.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

// FETCH.CHIP of lane (a, b) of slice k:
//   out[r][B*w + j] = store[base + r*ROW_STRIDE + (B*w + j)*SX], r < PE_SIZE (rows 0 = a whole frame), so
// the last byte read is base + (PE_SIZE - 1) * (ROW_STRIDE + SX) for any beat B (8 or 12 pixels).
struct LaneFetch { uint32_t base, last; };
LaneFetch lane_fetch(int k, int l) {
    const uint32_t base = kStackStore + uint32_t(k) * kSliceBytes + uint32_t(l / 2) * kSide + uint32_t(l % 2);
    return {base, base + uint32_t(kLane - 1) * kRowStride + uint32_t(kLane - 1) * kSx};
}

std::vector<iob::Cmd> build_list() {
    std::vector<iob::Cmd> cmds;
    auto launch = [&](int start, int words) {
        if (start < 0 || words <= 0 || start + words > CEREALS_IMEM_WORDS || start > 0x1FFF)
            throw std::runtime_error("LAUNCH range outside the PC fields / instruction memory");
        cmds.push_back(iob::launch(uint32_t(start), uint32_t(start + words)));
    };
    auto seg = [&](const gbp::Segment &s) { launch(s.start, s.words); };
    auto iteration = [&](const gbp::Segment &belief, const gbp::Segment &messages) {
        if (messages.start != belief.start + belief.words) throw std::runtime_error("segments not contiguous");
        launch(belief.start, messages.start + messages.words - belief.start);
    };
    seg(gbp::FOCUS_INIT);
    for (int k = 0; k < gbp::FOCUS_SLICES; ++k)
        for (int l = 0; l < 4; ++l) {
            const LaneFetch f = lane_fetch(k, l);
            const uint32_t need = f.last + 1;   // watermark: every byte below `need` has arrived
            if (need > kStackStore + kStackBytes) throw std::runtime_error("FETCH watermark beyond the stack");
            cmds.push_back(iob::fetch_chip(f.base, kRowStride, kSx, 0, 0, 0, need));
#ifdef GBP_FOCUS_JOINED
            seg(gbp::FOCUS_LOAD[l]);                       // lane 3: LDG + slice update in one launch
#else
            if (l < 3) {
                seg(gbp::FOCUS_LOAD[l]);
            } else {                                       // FOCUS_LOAD[3] = focus.load3 + focus.slice
                const gbp::Segment s = gbp::FOCUS_LOAD[3];
                launch(s.start, gbp::FOCUS_LOAD3_WORDS);
                launch(s.start + gbp::FOCUS_LOAD3_WORDS, s.words - gbp::FOCUS_LOAD3_WORDS);
            }
#endif
        }
    seg(gbp::FOCUS_FINISH);
    seg(gbp::RESTRICT);
    for (int i = 0; i < gbp::ITERS_8; ++i) iteration(gbp::LEVEL8_BELIEF, gbp::LEVEL8_MESSAGES);
    seg(gbp::LEVEL8_BELIEF);
    seg(gbp::T8_48);
    for (int i = 0; i < gbp::ITERS_48; ++i) iteration(gbp::LEVEL48_BELIEF, gbp::LEVEL48_MESSAGES);
    seg(gbp::LEVEL48_BELIEF);
    seg(gbp::T48_96);
    for (int i = 0; i < gbp::ITERS_96; ++i) iteration(gbp::LEVEL96_BELIEF, gbp::LEVEL96_MESSAGES);
    seg(gbp::LEVEL96_BELIEF);
    for (int l = 0; l < 4; ++l) {
        seg(gbp::STORE[l]);
        cmds.push_back(iob::unload_dram(false, l == 3));  // dense lane frame; `last` closes the one receive
    }
    cmds.push_back(iob::end());
    return cmds;
}

double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
}  // namespace

int main(int argc, char **argv) {
    try {
        const std::string dir = argc > 1 ? argv[1] : ".";
        const int passes = std::max(1, argc > 2 ? std::atoi(argv[2]) : 1);
        std::vector<uint8_t> expected(kOutBytes);
        for (int l = 0; l < 4; ++l) {
            const auto e = read_file(dir + "/expected_lane" + std::to_string(l) + ".raw", FRAME_BYTES);
            std::memcpy(&expected[size_t(l) * FRAME_BYTES], e.data(), FRAME_BYTES);
        }
        const std::vector<uint8_t> stack = read_file(dir + "/focal_stack.raw", kStackBytes);
        const std::vector<iob::Cmd> cmds = build_list();
        const std::vector<uint8_t> list = iob::list_bytes(cmds);
        if (kListStore + list.size() > kStoreBytes) throw std::runtime_error("stack + list exceed the 512 KB store");
        size_t n_launch = 0, n_fetch = 0;
        for (const iob::Cmd &c : cmds) n_launch += (c.lo & 15) == 2, n_fetch += (c.lo & 15) == 1;

        if (driver_init() != 0) throw std::runtime_error("driver_init failed");
        if (!iob::available()) throw std::runtime_error("image has no io-boost subsystem");
        const uint32_t build = iob::io_read(iob::BUILD);
        if (iob::build_is_iob60(build)) {
            if (iob::build_pe_side(build) != uint32_t(kLane))
                throw std::runtime_error("image PE side " + std::to_string(iob::build_pe_side(build)) +
                                         " != this binary's PE_SIZE " + std::to_string(kLane));
            if (!((build >> 6) & 1)) throw std::runtime_error("image has no DIVSTEP + XOP (BUILD[6])");
        } else if (kLane != 48) {
            throw std::runtime_error("not an iob60 image (BUILD), but this binary is built for PE_SIZE != 48");
        }
        if (iob::tx_bytes() < kListTx + list.size()) throw std::runtime_error("TX buffer too small (module tx_bytes)");
        if (iob::rx_bytes() < kOutBytes) throw std::runtime_error("RX buffer too small (module rx_bytes)");

        // ================ untimed set-up: program, queue + store mode, the list, the sensor's stack ================
        upload_range(gbp::WORDS, 0, gbp::WORD_COUNT);
        q_enable(true);
        iob::enable_store_mode(true);
        if (iob::build_is_iob60(build)) iob::io_write(iob::REMOVED_OP, 0);
        uint8_t *tx = iob::tx_buffer();
        std::memcpy(tx + kListTx, list.data(), list.size());
        iob::store_load(kListStore, kListTx, uint32_t(list.size()));
        iob::store_wait();
        std::memcpy(tx + kStackTx, stack.data(), kStackBytes);

        // ================ TIMED: one output: focal stack in DRAM -> depth lane frames in DRAM ================
        // Every call below is inside each timed interval; the callers read the clock just before and after.
        auto one_output = [&]() -> uint32_t {
            iob::rx_arm(kOutBytes);
            iob::store_load(kStackStore, kStackTx, kStackBytes);
            iob::list_start(kListStore / 32);
            iob::list_wait();
            const uint32_t n = iob::rx_wait();
            iob::store_wait();
            return n;
        };
        // ================ untimed: the output check (after the clock is read) ================
        auto mismatches = [&](uint32_t n, bool report) -> uint64_t {
            if (n != kOutBytes) {
                if (report) std::cerr << "received " << n << " bytes, expected " << kOutBytes << "\n";
                return kOutBytes;
            }
            const uint8_t *rx = iob::rx_buffer();
            uint64_t bad = 0;
            for (uint32_t i = 0; i < kOutBytes; ++i)
                if (rx[i] != expected[i]) {
                    if (report && bad < 8)
                        std::cerr << "lane " << i / FRAME_BYTES << " pixel " << i % FRAME_BYTES << ": expected "
                                  << int(expected[i]) << " got " << int(rx[i]) << "\n";
                    ++bad;
                }
            return bad;
        };

        const uint32_t f0 = iob::io_read(iob::FETCH_FRAMES), fc0 = iob::io_read(iob::FETCH_CYCLES);
        const uint32_t sb0 = iob::io_read(iob::STORE_BEATS), ob0 = iob::io_read(iob::OUT_BEATS);
#ifdef CEREALS_HOST_SIM
        const uint64_t c0 = sim_cycles();
#endif
        const auto t0 = Clock::now();
        const uint32_t n0 = one_output();
        const auto t1 = Clock::now();
#ifdef CEREALS_HOST_SIM
        const uint64_t list_cycles = sim_cycles() - c0;
#endif
        const uint32_t fetched = iob::io_read(iob::FETCH_FRAMES) - f0, fetch_cycles = iob::io_read(iob::FETCH_CYCLES) - fc0;
        const uint32_t store_beats = iob::io_read(iob::STORE_BEATS) - sb0, out_beats = iob::io_read(iob::OUT_BEATS) - ob0;
        const uint32_t status = iob::io_read(iob::LIST_STATUS);
        uint64_t bad = mismatches(n0, true);
        if (n0 == kOutBytes)
            for (int l = 0; l < 4; ++l)
                std::ofstream(dir + "/output_lane" + std::to_string(l) + ".raw", std::ios::binary)
                    .write(reinterpret_cast<const char *>(iob::rx_buffer() + size_t(l) * FRAME_BYTES), FRAME_BYTES);

        // Passes 2..passes: the same timed unit, each output checked after its clock read.
        std::vector<double> times{us(t0, t1)};
        for (int p = 1; p < passes; ++p) {
            const auto a = Clock::now();
            const uint32_t n = one_output();
            times.push_back(us(a, Clock::now()));
            bad += mismatches(n, bad == 0);
        }
        // Back-to-back timing / energy run: one CSV line per output (start, end of the timed unit). Between two
        // outputs the loop checks the output and writes the CSV line; that gap (about 0.13 ms on the board) is
        // outside the timed intervals but inside an energy window.
        if (const char *rep = std::getenv("GBP_REPEAT_SECONDS"); rep && std::atof(rep) > 0) {
            std::ofstream csv(dir + "/iob_repeat_timing.csv");
            csv << "update,start_ns,end_ns,mismatches\n";
            const auto start = Clock::now();
            uint64_t updates = 0, rbad = 0;
            while (us(start, Clock::now()) < std::atof(rep) * 1e6) {
                const auto a = Clock::now();
                const uint32_t n = one_output();
                const auto b = Clock::now();
                const uint64_t m = mismatches(n, false);
                rbad += m;
                csv << updates++ << ',' << std::chrono::duration_cast<std::chrono::nanoseconds>(a.time_since_epoch()).count()
                    << ',' << std::chrono::duration_cast<std::chrono::nanoseconds>(b.time_since_epoch()).count() << ',' << m << "\n";
            }
            std::cout << "repeat updates " << updates << ", mismatches " << rbad << "\n";
            bad += rbad;
        }
        const uint32_t removed = iob::build_is_iob60(build) ? iob::io_read(iob::REMOVED_OP) : 0;
        iob::enable_store_mode(false);
        q_enable(false);
        if (removed >> 31) {
            std::cerr << "REMOVED_OP set: a removed instruction retired as a NOP at pc " << (removed & 0xFFFF) << "\n";
            return 2;
        }

        std::sort(times.begin(), times.end());
        std::cout << std::fixed << std::setprecision(2)
                  << "GBP-DFF S11, " << kSide << " x " << kSide << " on " << kLane << " x " << kLane << " (BUILD 0x"
                  << std::hex << build << std::dec << ", REMOVED_OP 0x" << std::hex << removed << std::dec << ")\n"
                  << "program words " << gbp::WORD_COUNT << "; list " << cmds.size() << " commands (" << n_launch
                  << " launches, " << n_fetch << " fetches), " << list.size() << " B at store byte " << kListStore
                  << "; stack " << kStackBytes << " B at store byte " << kStackStore << "; store used "
                  << kListStore + list.size() << " of " << kStoreBytes << " B\n"
                  << "per output: 1 store DMA (" << kStackBytes << " B), 1 list, 1 receive (" << n0
                  << " B); fetch frames " << fetched << ", fetch cycles " << fetch_cycles << ", store beats "
                  << store_beats << ", out beats " << out_beats << ", list status 0x" << std::hex << status
                  << std::dec << "\n"
#ifdef CEREALS_HOST_SIM
                  << "host-sim array cycles per output " << list_cycles << " (host-simulator cost model; no DMA/fetch time)\n"
#endif
                  << "output bytes checked " << uint64_t(kOutBytes) * passes << " over " << passes
                  << " passes, mismatches " << bad << "\n"
                  << "input-to-output (us): first " << us(t0, t1) << ", min " << times.front() << ", median "
                  << times[times.size() / 2] << ", p95 " << times[times.size() * 95 / 100] << "\n";
#ifdef CEREALS_HOST_SIM
        std::cout << "host-simulator wall time is not device time\n";
#endif
        return bad == 0 ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "gbp iob60 runner: " << error.what() << "\n";
        return 2;
    }
}
