// GBP-DFF on the Arm Cortex-A53: the harness apps `gbp-dff-opt`, `gbp-dff-opt-recip` and `gbp-dff-opt-neon`
// (software/common/a53_harness/harness.hpp). Loads a bundle, verifies gbp_dff_opt::Pipeline on every case, then
// times it. The algorithm is gbp_dff_opt.hpp; read that first.
//
//   gbp-dff-opt         uint32, padded cells, one fused pass per iteration, 32-bit hardware divide (the measured,
//                       faster form)
//   gbp-dff-opt-recip   the same with the reciprocal-estimate division and its exact correction (measured on the
//                       board and 2.07x slower; kept as the documented alternative)
//   gbp-dff-opt-neon    the same pass with the eight message divisions of a pixel as two 4-lane exact divisions
//                       (FRECPE + FRECPS + one integer correction; MU keeps UDIV). Not yet timed on the board. Before
//                       the bundle it also checks v4::div against x / y on adversarial pairs (CEREALS_GBP_DIVTEST
//                       divisors, default 2000; every quotient 0..511 at the three floor boundaries of each)
//
// Bundle (common/a53_harness/cereals_v1.py bundles): shape.txt "cases N", stacks.u8 (cases x 32 x N x N),
// expected.u8 (cases x N x N: the array's output byte (MU >> 1) & 255, raster), optional expected_mu.u16 (cases x
// N x N, little-endian, gbp_fixed.run_pipeline's MU), cases.txt.
// Verification: expected.u8 and expected_mu.u16 of every case, and the superseded uint64 baseline
// (examples/baselines/gbp_dff.hpp, used here only as an independent check) on CEREALS_GBP_RANDOM (default 2) random
// focal stacks. Timed unit: one depth map, 32-slice focal stack in RAM -> depth bytes in RAM, cycling over the
// cases; CEREALS_GBP_CASE=<name from cases.txt> times that case only (the array's benchmark case is nyu0195).
#include "harness.hpp"
#include "gbp_dff_opt.hpp"
#include "baselines/gbp_dff.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>

using namespace a53;

namespace {

uint64_t env_count(const char *name, uint64_t fallback) {
    const char *v = std::getenv(name);
    return v ? std::stoull(v) : fallback;
}

// v4::div against x / y: `divisors` divisors y, log-uniform in [1, 2^31) (plus 1..64), and for each every quotient
// k <= 511 at x = k y (exact), k y + y - 1 (just below the next) and k y - 1 (just below k), and x = 511 y +
// (y - 1) / 2 (the MM' maximum 511.5), all with x + y < 2^32 (inside v4::div's domain: y < 2^31, x < 2^32, x / y <=
// 511.5). Returns the number of pairs.
uint64_t division_test(uint64_t divisors) {
    std::mt19937_64 rng(5112026);
    std::vector<uint32_t> xs, ys;
    for (uint64_t i = 0; i < divisors; ++i) {
        const uint32_t y = i < 64 ? uint32_t(i + 1) : uint32_t(std::exp2(std::uniform_real_distribution<double>(0, 31)(rng)));
        if (!y) continue;
        const uint64_t room = (uint64_t(1) << 32) - 1 - y;   // x <= room keeps x + y < 2^32
        for (uint64_t k = 0; k <= 511; ++k) {
            for (const uint64_t x: {k * y, k * y + y - 1, k * y - 1})   // k y - 1 at k = 0 wraps above room
                if (x <= room) { xs.push_back(uint32_t(x)); ys.push_back(y); }
        }
        const uint64_t x = 511 * uint64_t(y) + (y - 1) / 2;
        if (x <= room) { xs.push_back(uint32_t(x)); ys.push_back(y); }
    }
    while (xs.size() % 4) { xs.push_back(0); ys.push_back(1); }
    for (size_t i = 0; i < xs.size(); i += 4) {
        gbp_dff_opt::v4::u32 x, y;
        std::memcpy(&x, &xs[i], 16); std::memcpy(&y, &ys[i], 16);
        const gbp_dff_opt::v4::u32 q = gbp_dff_opt::v4::div(x, y);
        uint32_t qs[4]; std::memcpy(qs, &q, 16);
        for (int l = 0; l < 4; ++l) {
            ++checked;
            if (qs[l] != xs[i + l] / ys[i + l])
                throw std::runtime_error("v4::div mismatch: " + std::to_string(xs[i + l]) + " / " + std::to_string(ys[i + l]) + " gave " + std::to_string(qs[l]));
        }
    }
    return xs.size();
}

void gbp(const Run &r, gbp_dff_opt::Div div) {
    const std::string &bundle = r.bundle, &dir = r.dir, &mode = r.mode;
    const int threads = r.threads, windows = r.windows; const double seconds = r.seconds;
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "expected_mu.u16 is little-endian uint16");
    // ---- Load the bundle (untimed) ----
    std::ifstream shape(bundle + "/shape.txt"); size_t cases = 0; int n = 0;
    if (!(shape >> cases >> n) || !cases || n < 12 || n % 12) throw std::runtime_error("Invalid shape.txt");
    const size_t nn = size_t(n) * n;
    auto stacks = read<uint8_t>(bundle + "/stacks.u8"); auto expected = read<uint8_t>(bundle + "/expected.u8");
    if (stacks.size() != cases * 32 * nn || expected.size() != cases * nn) throw std::runtime_error("GBP bundle does not match shape.txt");
    std::vector<uint16_t> mu;
    if (std::filesystem::exists(bundle + "/expected_mu.u16")) {
        mu = read<uint16_t>(bundle + "/expected_mu.u16");
        if (mu.size() != cases * nn) throw std::runtime_error("Invalid expected_mu.u16");
    }
    gbp_dff_opt::Pipeline run(n, threads, div);   // Div::Neon: checks the reciprocal estimate's error bound
    uint64_t div_pairs = 0;
    if (div == gbp_dff_opt::Div::Neon) div_pairs = division_test(env_count("CEREALS_GBP_DIVTEST", 2000));
    std::vector<uint8_t> out(nn); std::vector<uint16_t> mean(nn);
    uint64_t ref_values = 0, old_values = 0;
    // ---- Verification: every case against the reference (untimed) ----
    for (size_t c = 0; c < cases; ++c) {
        run.run(stacks.data() + c * 32 * nn, out.data()); run.mean(mean.data());
        for (size_t i = 0; i < nn; ++i) {
            ++checked; ++ref_values;
            if (out[i] != expected[c * nn + i]) throw std::runtime_error("gbp-dff-opt byte mismatch case=" + std::to_string(c) + " pixel=" + std::to_string(i));
            if (!mu.empty()) {
                ++checked; ++ref_values;
                if (mean[i] != mu[c * nn + i]) throw std::runtime_error("gbp-dff-opt MU mismatch case=" + std::to_string(c) + " pixel=" + std::to_string(i));
            }
        }
    }
    // Random focal stacks (blocks of random texture at random sharpest slices, plus noise) against gbp_dff.hpp.
    const uint64_t randoms = env_count("CEREALS_GBP_RANDOM", 2);
    if (randoms) {
        gbp_dff::Pipeline old(n); std::vector<uint8_t> old_out(nn), rstack(32 * nn);
        std::mt19937_64 rng(20261025);
        for (uint64_t k = 0; k < randoms; ++k) {
            std::vector<int> best(nn);
            for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) best[y * n + x] = int((((y / 8) * 7 + (x / 8) * 3 + k) * 2654435761u) % 32);
            for (int s = 0; s < 32; ++s)
                for (size_t i = 0; i < nn; ++i) {
                    const int blur = std::abs(s - best[i]);
                    const int tex = int(rng() % 256), amp = 255 / (1 + blur);
                    rstack[s * nn + i] = uint8_t(std::clamp(128 + (tex - 128) * amp / 255 + int(rng() % 5) - 2, 0, 255));
                }
            run.run(rstack.data(), out.data()); run.mean(mean.data());
            old.run(rstack.data(), old_out.data());
            for (size_t i = 0; i < nn; ++i) {
                checked += 2; old_values += 2;
                if (out[i] != old_out[i] || mean[i] != old.mean()[i])
                    throw std::runtime_error("gbp-dff-opt mismatch against gbp_dff.hpp, random stack " + std::to_string(k) + " pixel " + std::to_string(i));
            }
        }
    }
    const char *impl = div == gbp_dff_opt::Div::Recip ? "uint32 cells, reciprocal division + exact correction"
                     : div == gbp_dff_opt::Div::Neon ? "uint32 cells, 4-lane reciprocal division + exact correction (messages), udiv (MU)"
                     : "uint32 cells, 32-bit udiv";
    extra_json = ",\"implementation\":\"" + std::string(impl) +
                 "\",\"n\":" + std::to_string(n) + ",\"levels\":[" + std::to_string(n / 12) + "," + std::to_string(n / 2) + "," + std::to_string(n) +
                 "],\"iterations\":[20,40,5],\"cases\":" + std::to_string(cases) + ",\"mu_checked\":" + (mu.empty() ? "false" : "true") +
                 ",\"reference_values_checked\":" + std::to_string(ref_values) + ",\"random_stacks\":" + std::to_string(randoms) +
                 ",\"baseline_values_checked\":" + std::to_string(old_values);
    if (div == gbp_dff_opt::Div::Neon) {
        char e0[32]; std::snprintf(e0, sizeof e0, "%.9g", gbp_dff_opt::v4::check_neon_division());
        extra_json += ",\"division_pairs_checked\":" + std::to_string(div_pairs) + ",\"recip_estimate_error\":" + e0;
    }
    size_t first = 0, count = cases;
    if (const char *only = std::getenv("CEREALS_GBP_CASE")) {
        std::ifstream names(bundle + "/cases.txt"); std::string name; size_t c = 0; count = 0;
        while (names >> name) { if (name == only) { first = c; count = 1; } ++c; }
        if (!count || c != cases) throw std::runtime_error(std::string("gbp-dff-opt: no case ") + only + " in cases.txt");
        extra_json += std::string(",\"timed_case\":\"") + only + "\"";
    }
    // ==== TIMED: one depth map per unit, cycling over the selected cases ====
    if (mode == "bench") benchmark([&](int c) {
        run.run(stacks.data() + (first + size_t(c)) * 32 * nn, out.data());
        asm volatile("" : : "g"(out.data()) : "memory"); return ns();
    }, int(count), seconds, windows, dir);
}

void gbp_udiv(const Run &r) { gbp(r, gbp_dff_opt::Div::Udiv); }
void gbp_recip(const Run &r) { gbp(r, gbp_dff_opt::Div::Recip); }
void gbp_neon(const Run &r) { gbp(r, gbp_dff_opt::Div::Neon); }

const Registrar udiv{"gbp-dff-opt", gbp_udiv};
const Registrar recip{"gbp-dff-opt-recip", gbp_recip};
const Registrar neon{"gbp-dff-opt-neon", gbp_neon};

}  // namespace
