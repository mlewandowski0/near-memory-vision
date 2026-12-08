// software/dip/ARM_A53/app.cpp — DIP S10 on the Arm Cortex-A53: the harness app `dip-s10`
// (../../common/a53_harness/harness.hpp). It loads a bundle, verifies dip_s10::Tracker on every frame of the clip,
// then times it. The algorithm is dip_s10.hpp; read that first. Contract: ../README.md.
//
// Bundle (../../common/a53_harness/cereals_v1.py bundles): frames.u8 (F x n x n) and expected.sha256 (F x 32 bytes:
// per frame, the SHA-256 of the n*n feature bytes then the n*n descriptors with feature-free cells zeroed, from the
// NumPy reference). Optional full planes expected.u8 / expected-descriptors.u8 (reference.py expect) are compared
// value by value; CEREALS_DIP_CPPREF=1 also runs ../reference/reference.hpp's C++ tracker in lock step.
// Timed unit: one frame, grey frame in RAM -> feature plane in RAM (the output); the descriptors are tracker state.
// Each pass over the clip starts from reset.
#include "harness.hpp"
#include "dip_s10.hpp"
#include "dip/reference/reference.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>

using namespace a53;

static std::string hex32(const uint8_t *d) {
    static const char *h = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < 32; ++i) { s += h[d[i] >> 4]; s += h[d[i] & 15]; }
    return s;
}

static void dip_s10_app(const Run &r) {
    const std::string &bundle = r.bundle, &dir = r.dir, &mode = r.mode;
    const int threads = r.threads, windows = r.windows;
    const double seconds = r.seconds;
    namespace ref = descriptor_in_pixel::ref;

    // ---- Load the bundle (untimed) ----
    auto frames = read<uint8_t>(bundle + "/frames.u8");
    auto digests = read<uint8_t>(bundle + "/expected.sha256");
    if (digests.empty() || digests.size() % 32) throw std::runtime_error("Invalid expected.sha256");
    const size_t nframes = digests.size() / 32, nn = frames.size() / nframes;
    const int n = int(std::lround(std::sqrt(double(nn))));
    if (frames.size() % nframes || size_t(n) * n != nn)
        throw std::runtime_error("frames.u8 does not match expected.sha256");
    std::vector<uint8_t> ef, ed;   // the NumPy planes, when the bundle has them (workstation)
    if (std::filesystem::exists(bundle + "/expected.u8")) {
        ef = read<uint8_t>(bundle + "/expected.u8");
        ed = read<uint8_t>(bundle + "/expected-descriptors.u8");
        if (ef.size() != frames.size() || ed.size() != frames.size()) throw std::runtime_error("Invalid expected planes");
    }
    const char *cppref_env = std::getenv("CEREALS_DIP_CPPREF");
    const bool cppref = cppref_env && std::string(cppref_env) == "1";
    dip_s10::Tracker run(n, threads);
    std::unique_ptr<ref::Tracker> reference;
    if (cppref) reference = std::make_unique<ref::Tracker>(n, ref::Config{});

    // ---- Verification: every frame of the clip (untimed) ----
    // canon = the frame's canonical bytes: the n*n feature flags, then the descriptors where a feature is (else 0).
    ref::Sha256 all;
    std::vector<uint8_t> canon(2 * nn);
    uint64_t features = 0, plane_values = 0, ref_values = 0;
    for (size_t t = 0; t < nframes; ++t) {
        run.frame(frames.data() + t * nn);
        for (int y = 0; y < n; ++y) {
            const uint8_t *f = run.flag(y), *d = run.desc(y);
            for (int x = 0; x < n; ++x) {
                canon[size_t(y) * n + x] = f[x];
                canon[nn + size_t(y) * n + x] = f[x] ? d[x] : 0;
                features += f[x];
            }
        }
        ref::Sha256 h;
        h.update(canon.data(), 2 * nn);
        all.update(canon.data(), 2 * nn);
        ++checked;
        if (h.hex() != hex32(digests.data() + 32 * t))
            throw std::runtime_error("dip-s10 digest mismatch frame=" + std::to_string(t));
        if (!ef.empty())
            for (size_t i = 0; i < nn; ++i) {
                checked += 2; plane_values += 2;
                if (canon[i] != ef[t * nn + i] || canon[nn + i] != (ef[t * nn + i] ? ed[t * nn + i] : 0))
                    throw std::runtime_error("dip-s10 plane mismatch frame=" + std::to_string(t) +
                                             " cell=" + std::to_string(i));
            }
        if (reference) {
            reference->step(frames.data() + t * nn);
            for (size_t i = 0; i < nn; ++i) {
                checked += 2; ref_values += 2;
                const uint8_t rf = reference->flags()[i], rd = rf ? reference->descriptors()[i] : 0;
                if (canon[i] != rf || canon[nn + i] != rd)
                    throw std::runtime_error("dip-s10 C++ reference mismatch frame=" + std::to_string(t) +
                                             " cell=" + std::to_string(i));
            }
        }
    }
    std::cout << "dip-s10 n=" << n << " frames=" << nframes << " features/frame=" << double(features) / nframes
              << " canonical sha256 " << all.hex() << '\n';
    extra_json = ",\"n\":" + std::to_string(n) + ",\"frames\":" + std::to_string(nframes) +
                 ",\"frame_digests_checked\":" + std::to_string(nframes) +
                 ",\"numpy_plane_values_checked\":" + std::to_string(plane_values) +
                 ",\"cpp_reference_values_checked\":" + std::to_string(ref_values) +
                 ",\"features_per_frame\":" + std::to_string(double(features) / nframes) +
                 ",\"canonical_sha256\":\"" + all.hex() + "\"";

    // ==== TIMED: one frame per unit, cycling over the clip from reset (warm-up = one whole pass) ====
    if (mode == "bench")
        benchmark([&](int t) {
            if (t == 0) run.reset();
            run.frame(frames.data() + size_t(t) * nn);
            asm volatile("" : : "g"(run.flag(0)) : "memory");   // keep the frame's output (the feature plane) live
            return ns();
        }, int(nframes), seconds, windows, dir, int(nframes));
}

static const Registrar registered{"dip-s10", dip_s10_app};
