// PixelRNN on the Arm Cortex-A53: the harness apps (software/common/a53_harness/harness.hpp, main.cpp: command line,
// windows, statistic). Where it sits: bundle -> verification (untimed) -> the timed unit, in that order below.
//
//   pixelrnn-opt-q[-encoder]   bit-sliced, two rows per 128-bit NEON register (the measured, faster form)
//   pixelrnn-opt[-encoder]     bit-sliced, one image row per 64-bit word (integer pipes; measured 8 % slower, kept as
//                              the documented alternative)
//
// "-encoder": the timed unit is reset + 16 frames -> the 64 x 64 int8 encoder output (the reported unit, as on
// Cereals); without it the classifier (classifier.hpp) is inside the timed unit too. The algorithm is
// pixelrnn_opt.hpp (+ bitslice.hpp); read that first.
//
// Bundle: weights.i8 (500, exactly +-1), decoder.f32 (16,395), inputs.f32 (sequences x 16 x 64 x 64) and either
// expected.i8 (diagnostic: every CNN output, mosaic, output and hidden state of every frame) or expected_final.i8.
// Verification (untimed, before every timed run): on every frame of every bundle sequence, the diagnostic encoder's
// 16 convolutions, mosaic, output and hidden state against the bundle's reference (expected.i8, written from
// ../reference/reference.py; the evaluation bundle has final outputs only) and against the direct int16 C++
// reference (examples/baselines/cpu.hpp's baseline::PixelRNN, the superseded A53 baseline, used here only as an
// independent check) in lock step; then the timed encoder's final output. Then CEREALS_PIXELRNN_RANDOM (default 32)
// random ternary sequences (25 % zeros, signed zeros included) against baseline::PixelRNN the same way. Every value is
// compared and the first mismatch aborts, so a PASS means bit-identical outputs. The timed outputs themselves are not
// re-checked ("verified before timing").
#include "harness.hpp"
#include "pixelrnn_opt.hpp"
#include "classifier.hpp"
#include "baselines/cpu.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <random>

using namespace a53;

namespace {

uint64_t env_count(const char *name, uint64_t fallback) {
    const char *v = std::getenv(name);
    return v ? std::stoull(v) : fallback;
}

template<class E> void pixelrnn(const Run &r, bool encoder_only, const char *implementation) {
    const std::string &bundle = r.bundle, &dir = r.dir, &mode = r.mode;
    const int threads = r.threads, windows = r.windows; const double seconds = r.seconds;
    using pixelrnn_opt::classify;
    // ---- Load the bundle (untimed) ----
    auto weights = read<int8_t>(bundle + "/weights.i8"); auto decoder = read<float>(bundle + "/decoder.f32");
    auto inputs = read<float>(bundle + "/inputs.f32");
    const bool diagnostic = std::filesystem::exists(bundle + "/expected.i8");
    auto expected = read<int8_t>(bundle + (diagnostic ? "/expected.i8" : "/expected_final.i8"));
    const size_t count = inputs.size() / (16 * 4096);
    if (weights.size() != 500 || decoder.size() != 16395 || !count || inputs.size() % (16 * 4096) ||
        expected.size() != count * (diagnostic ? 16 * 23 * 4096 : 4096) || !(decoder[6] > 0 && decoder[6] < 1))
        throw std::runtime_error("Invalid model/corpus shape or threshold");
    for (auto w: weights) if (w != 1 && w != -1) throw std::runtime_error("Nonbinary weight");
    for (auto v: inputs) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite input");
    E run(weights.data(), threads), diag(weights.data(), threads, true);
    baseline::PixelRNN old(weights.data(), threads);
    std::vector<int16_t> conv(16 * 4096); std::vector<int8_t> mos(4096), hid(4096);
    uint64_t ref_values = 0, old_values = 0;
    auto same = [&](const auto *got, const auto *want, size_t n, const std::string &what, uint64_t &tally) {
        for (size_t i = 0; i < n; ++i) {
            ++checked; ++tally;
            if (got[i] != want[i]) throw std::runtime_error("pixelrnn-opt " + what + " mismatch at " + std::to_string(i));
        }
    };
    // Every frame of one sequence against the old baseline (and the diagnostic reference when given).
    auto lock_step = [&](const float *seq, const int8_t *ref, const std::string &tag) {
        diag.sequence(seq);
        old.reset();
        for (int f = 0; f < 16; ++f) {
            old.frame(seq + f * 4096, true);
            diag.conv(f, conv.data()); diag.mosaic(f, mos.data()); diag.hidden(f, hid.data());
            const std::string at = tag + " frame " + std::to_string(f);
            same(conv.data(), old.conv.data(), 16 * 4096, "conv vs baseline, " + at, old_values);
            same(mos.data(), old.mosaic.data(), 4096, "mosaic vs baseline, " + at, old_values);
            same(diag.output(f), old.output.data(), 4096, "output vs baseline, " + at, old_values);
            same(hid.data(), old.hidden.data(), 4096, "hidden vs baseline, " + at, old_values);
            if (ref) {
                const int8_t *rf = ref + f * 23 * 4096;
                same(conv.data(), rf, 16 * 4096, "conv, " + at, ref_values);
                same(mos.data(), rf + 16 * 4096, 4096, "mosaic, " + at, ref_values);
                same(diag.output(f), rf + 20 * 4096, 4096, "output, " + at, ref_values);
                same(hid.data(), rf + 22 * 4096, 4096, "hidden, " + at, ref_values);
            }
        }
        same(diag.output(), old.output.data(), 4096, "final vs baseline, " + tag, old_values);
    };
    // ---- Verification: every bundle sequence, then random ones (untimed) ----
    std::ofstream logits(dir + "/logits.csv"); logits << std::setprecision(17) << "example,logit0,logit1,logit2,logit3\n";
    for (size_t s = 0; s < count; ++s) {
        const float *seq = inputs.data() + s * 16 * 4096;
        const int8_t *final_ref = expected.data() + (diagnostic ? (s * 16 + 15) * 23 * 4096 + 20 * 4096 : s * 4096);
        lock_step(seq, diagnostic ? expected.data() + s * 16 * 23 * 4096 : nullptr, "sequence " + std::to_string(s));
        same(diag.output(), final_ref, 4096, "final (diagnostics)", ref_values);
        run.sequence(seq);                      // the timed path
        same(run.output(), final_ref, 4096, "final", ref_values);
        auto result = classify(run.output(), decoder.data()); logits << s;
        for (auto v: result) logits << ',' << v;
        logits << '\n';
    }
    const uint64_t randoms = env_count("CEREALS_PIXELRNN_RANDOM", 32);
    std::mt19937_64 rng(20261025);
    std::vector<float> rseq(16 * 4096);
    for (uint64_t k = 0; k < randoms; ++k) {
        for (auto &v: rseq) {
            const uint64_t z = rng();
            v = z % 4 == 0 ? ((z >> 2) & 1 ? -0.0f : 0.0f) : float(int64_t((z >> 8) % 2001) - 1000) / 7.0f;
        }
        lock_step(rseq.data(), nullptr, "random " + std::to_string(k));
        run.sequence(rseq.data());
        same(run.output(), old.output.data(), 4096, "random final", old_values);
    }
    extra_json = std::string(",\"implementation\":\"") + implementation + "\",\"reference\":\"" +
                 (diagnostic ? "expected.i8" : "expected_final.i8") + "\",\"sequences\":" + std::to_string(count) +
                 ",\"reference_values_checked\":" + std::to_string(ref_values) +
                 ",\"baseline_lock_step_values_checked\":" + std::to_string(old_values) +
                 ",\"random_sequences\":" + std::to_string(randoms) + ",\"encoder_only\":" + (encoder_only ? "true" : "false");
    // ==== TIMED: reset + 16 frames (+ the classifier unless encoder_only), cycling over the bundle sequences ====
    // Input in memory: the sequence's 16 x 4096 floats; output: run.output(), 4096 int8. benchmark() (harness.hpp)
    // takes the start time, calls this per unit and records [start, returned end].
    if (mode == "bench") benchmark([&](int s) {
        run.sequence(inputs.data() + size_t(s) * 16 * 4096);
        auto end = ns();
        if (encoder_only) { asm volatile("" : : "g"(run.output()) : "memory"); return end; }
        auto result = classify(run.output(), decoder.data());
        asm volatile("" : : "g"(result.data()) : "memory"); return end;
    }, int(count), seconds, windows, dir);
}

constexpr const char *U64 = "bit-sliced, uint64 (1 row per word)";
constexpr const char *Q128 = "bit-sliced, 128-bit (2 rows per register)";
void opt(const Run &r) { pixelrnn<pixelrnn_opt::Encoder>(r, false, U64); }
void opt_encoder(const Run &r) { pixelrnn<pixelrnn_opt::Encoder>(r, true, U64); }
void opt_q(const Run &r) { pixelrnn<pixelrnn_opt::Encoder2>(r, false, Q128); }
void opt_q_encoder(const Run &r) { pixelrnn<pixelrnn_opt::Encoder2>(r, true, Q128); }

const Registrar a{"pixelrnn-opt-q-encoder", opt_q_encoder}, b{"pixelrnn-opt-q", opt_q},
                c{"pixelrnn-opt-encoder", opt_encoder}, d{"pixelrnn-opt", opt};

}  // namespace
