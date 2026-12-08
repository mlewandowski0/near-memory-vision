// fViT tinySTT v4 layout A on the Arm Cortex-A53: the harness app `fvit-stt` (software/common/a53_harness/harness.hpp).
// Loads the archive, verifies the optimised encoder (fvit_tinystt.hpp; read that first) against the test vectors and
// the reference (../reference/tinystt_reference.hpp) stage by stage, then times the encoder.
//
// Bundle: tinystt_v4_layoutA.bin (weights and every tv.* test vector), passes.txt (the timed pass count),
// archive.sha256. Checks, at 1, 3 and 6 passes and for all 16 crops: the tokeniser against tv.pictures, and every
// tv.* stage (x0, per pass stream_in .. stream_out incl. scores / attn, latent_pP) for the reference, the optimised
// encoder's trace build and its timed build; then 24 synthetic picture sets (uniform, extremes, saturated): the
// optimised encoder against the reference, every stage. The checks run at the thread count of the run.
// Timed unit: one output from the A53's preferred input layout (protocol decision of 25 Oct: each platform is timed
// from its own layout, layout preparation untimed): the padded int8 token-picture rows of one crop in RAM
// (Encoder::prepare, before the windows) -> the 100 x 16 int8 latent in RAM.
// Test only: CEREALS_FVIT_SAFE_KERNELS=1 runs the overflow-safe kernel variant everywhere (this archive needs it
// nowhere); recorded as overflow_safe_kernel_used.
#include "harness.hpp"
#include "fvit_tinystt.hpp"
#include <cstdlib>
#include <memory>

using namespace a53;

static void fvit_stt_app(const Run &r) {
    const std::string &bundle = r.bundle, &dir = r.dir, &mode = r.mode;
    const int threads = r.threads, windows = r.windows; const double seconds = r.seconds;
    namespace fs = fvit_stt;
    // ---- Load the archive and prepare the timed input layout (untimed) ----
    const std::string archive_path = bundle + "/tinystt_v4_layoutA.bin";
    std::ifstream pf(bundle + "/passes.txt"); int passes = 0;
    if (!(pf >> passes)) throw std::runtime_error("fvit-stt: no passes.txt");
    auto blob = read<uint8_t>(archive_path);
    const std::string sha = sha256_hex(blob.data(), blob.size());
    std::ifstream hf(bundle + "/archive.sha256"); std::string want;
    if (!(hf >> want) || want != sha) throw std::runtime_error("fvit-stt: archive sha256 mismatch " + sha);
    fs::Archive ar(archive_path); fs::Params prm(ar); fs::Reference reference(prm);
    if (passes < 1 || passes > prm.n_passes) throw std::runtime_error("fvit-stt: bad pass count");
    const auto &inp = ar.T("tv.input_u8"); const int crops = inp.dims[0]; const size_t crop = size_t(prm.img) * prm.img * 3;
    constexpr int NP = fs::NT * fs::NPIC, NX = fs::NT * fs::D, NS = fs::H * fs::NT * fs::NT;
    std::vector<int8_t> pics(size_t(crops) * NP), lat(fs::NT * fs::LAT), lat2(fs::NT * fs::LAT);
    std::vector<int8_t> padded(size_t(crops) * fs::Encoder::PADDED + fs::SLACK);   // the timed input layout (untimed)
    for (int c = 0; c < crops; ++c) {
        reference.pictures(inp.u8() + c * crop, pics.data() + size_t(c) * NP);
        check(pics.data() + size_t(c) * NP, ar.T("tv.pictures").i8() + size_t(c) * NP, NP, "fvit-stt tokeniser");
        fs::Encoder::prepare(pics.data() + size_t(c) * NP, padded.data() + size_t(c) * fs::Encoder::PADDED);
    }
    auto stages = [&](const fs::Trace &t, int P, auto &&expect) {
        expect("x0", t.x0, NX);
        for (int i = 0; i < P; ++i) {
            const std::string n = "pass" + std::to_string(i + 1) + "."; const auto &s = t.pass[i];
            expect(n + "stream_in", s.stream_in, NX); expect(n + "norm1", s.norm1, NX); expect(n + "q", s.q, NX);
            expect(n + "k", s.k, NX); expect(n + "v", s.v, NX); expect(n + "scores", s.scores, NS); expect(n + "attn", s.attn, NS);
            expect(n + "apply", s.apply, NX); expect(n + "attn_out", s.attn_out, NX); expect(n + "stream_mid", s.stream_mid, NX);
            expect(n + "norm2", s.norm2, NX); expect(n + "hidden", s.hidden, fs::NT * fs::HID); expect(n + "mlp_out", s.mlp_out, NX);
            expect(n + "stream_out", s.stream_out, NX);
        }
        expect("latent_p" + std::to_string(P), t.latent, fs::NT * fs::LAT);
    };
    // ---- Verification: the archive's test vectors at 1, 3 and 6 passes (untimed) ----
    auto tr_ref = std::make_unique<fs::Trace>(), tr_opt = std::make_unique<fs::Trace>();
    std::string checked_passes;
    bool wide = false;
    const char *safe_env = std::getenv("CEREALS_FVIT_SAFE_KERNELS");
    const bool force_safe = safe_env && std::string(safe_env) == "1";
    for (int P: {1, 3, 6}) {
        if (P > prm.n_passes || !ar.has("tv.latent_p" + std::to_string(P))) continue;
        checked_passes += (checked_passes.empty() ? "" : ",") + std::to_string(P);
        auto enc = std::make_unique<fs::Encoder>(prm, P, threads);
        if (force_safe) enc->force_safe_kernels();
        wide = wide || enc->any_safe_kernel();
        for (int c = 0; c < crops; ++c) {
            const int8_t *pic = pics.data() + size_t(c) * NP, *pad = padded.data() + size_t(c) * fs::Encoder::PADDED;
            auto tv = [&](const std::string &name, const int8_t *got, int n) {
                check(got, ar.T("tv." + name).i8() + size_t(c) * n, n, "fvit-stt crop " + std::to_string(c) + " " + name);
            };
            reference.encode(pic, P, lat.data(), tr_ref.get()); stages(*tr_ref, P, tv);
            enc->encode_trace(pad, lat2.data(), *tr_opt); stages(*tr_opt, P, tv);
            enc->encode_padded(pad, lat2.data()); tv("latent_p" + std::to_string(P), lat2.data(), fs::NT * fs::LAT);
        }
    }
    if (checked_passes.find(std::to_string(passes)) == std::string::npos) throw std::runtime_error("fvit-stt: no test vectors for the timed pass count");
    // ---- Verification: synthetic picture sets against the reference, every stage (untimed) ----
    auto enc = std::make_unique<fs::Encoder>(prm, passes, threads);
    if (force_safe) enc->force_safe_kernels();
    uint64_t seed = 0x9e3779b97f4a7c15ull; auto rnd = [&] { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
    constexpr int STRESS = 24; std::vector<int8_t> pic(NP), pad(fs::Encoder::PADDED + fs::SLACK);
    for (int s = 0; s < STRESS; ++s) {
        for (int i = 0; i < NP; ++i) {
            const uint64_t v = rnd();
            pic[size_t(i)] = int8_t(s == 0 ? -128 : s == 1 ? 127 : s % 3 == 0 ? ((v & 1) ? 127 : -128) : s % 3 == 1 ? int(v % 256) - 128 : int(v % 64) - 32);
        }
        reference.encode(pic.data(), passes, lat.data(), tr_ref.get());
        fs::Encoder::prepare(pic.data(), pad.data());
        enc->encode_trace(pad.data(), lat2.data(), *tr_opt);
        stages(*tr_opt, passes, [&](const std::string &name, const int8_t *got, int n) {
            const int8_t *expect = nullptr;
            stages(*tr_ref, passes, [&](const std::string &m, const int8_t *p, int) { if (m == name) expect = p; });
            check(got, expect, n, "fvit-stt synthetic " + std::to_string(s) + " " + name);
        });
        enc->encode_padded(pad.data(), lat2.data()); check(lat2.data(), lat.data(), fs::NT * fs::LAT, "fvit-stt synthetic latent");
    }
    extra_json = ",\"passes\":" + std::to_string(passes) + ",\"crops\":" + std::to_string(crops) + ",\"checked_passes\":[" +
                 checked_passes + "],\"synthetic_sets\":" + std::to_string(STRESS) + ",\"archive_sha256\":\"" + sha +
                 "\",\"neon\":" + (FVIT_STT_NEON ? "true" : "false") + ",\"overflow_safe_kernel_used\":" + (wide ? "true" : "false") +
                 ",\"timed_interval\":\"padded int8 token-picture rows (100 x 112) in RAM -> 100 x 16 int8 latent in RAM "
                 "(tokeniser and layout preparation not timed)\"";
    // ==== TIMED: one output per unit, padded token-picture rows in RAM -> latent in RAM, cycling over the crops ====
    if (mode == "bench") benchmark([&](int c) {
        enc->encode_padded(padded.data() + size_t(c) * fs::Encoder::PADDED, lat2.data());
        auto end = ns(); asm volatile("" : : "g"(lat2.data()) : "memory"); return end;
    }, crops, seconds, windows, dir);
}

static const Registrar registered{"fvit-stt", fvit_stt_app};
