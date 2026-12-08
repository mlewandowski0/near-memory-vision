// PyrLK (lkpyr) on the Arm Cortex-A53: the harness app `pyrlk` (software/common/a53_harness/harness.hpp). Loads a
// bundle, verifies lkpyr_cpu::LkpyrT on every field of the stream, then times it. The algorithm is pyrlk.hpp.
//
// Bundle: frames.u8 (F x N x N) and expected_stream.bin (F - 1 fields of NC x NC, two little-endian uint16 (Fu, Fv)
// per PE) from the independent NumPy reference (../reference/reference.py stream --size N).
// N = 3 NC is found from the two file sizes: 144 (48 x 48, Table V) or 180 (60 x 60, Cereals v1).
// Timed unit: one field from two frames already in RAM, cycling over all stream units.
#include "harness.hpp"
#include "pyrlk.hpp"
#include <type_traits>

using namespace a53;

static void pyrlk_app(const Run &r) {
    const std::string &bundle = r.bundle, &dir = r.dir, &mode = r.mode;
    const int threads = r.threads, windows = r.windows; const double seconds = r.seconds;
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "expected_stream.bin is little-endian uint16");
    // ---- Load the bundle (untimed) ----
    auto frames = read<uint8_t>(bundle + "/frames.u8"); auto expected = read<uint16_t>(bundle + "/expected_stream.bin");
    int nc = 0;
    for (int c: {48, 60}) {
        const size_t npx = size_t(9) * c * c, unit = size_t(2) * c * c;
        if (frames.size() >= 2 * npx && frames.size() % npx == 0 && expected.size() == (frames.size() / npx - 1) * unit) {
            if (nc) throw std::runtime_error("pyrlk: ambiguous bundle size");
            nc = c;
        }
    }
    if (!nc) throw std::runtime_error("pyrlk: frames.u8 / expected_stream.bin match neither 144 nor 180");
    auto go = [&](auto tag) {
        using L = std::remove_pointer_t<decltype(tag)>;
        constexpr size_t NPX = size_t(L::N) * L::N, UNIT = size_t(2) * L::NC * L::NC;
        const size_t units = frames.size() / NPX - 1;
        L run(threads); std::vector<uint16_t> field(UNIT);
        // ---- Verification: every field of the stream (untimed) ----
        for (size_t u = 0; u < units; ++u) {
            run.field(frames.data() + u * NPX, frames.data() + (u + 1) * NPX, field.data());
            for (size_t i = 0; i < UNIT; ++i) {
                ++checked;
                if (field[i] != expected[u * UNIT + i]) throw std::runtime_error("pyrlk mismatch unit=" + std::to_string(u) + " value=" + std::to_string(i));
            }
        }
        extra_json = ",\"image_side\":" + std::to_string(L::N) + ",\"field_side\":" + std::to_string(L::NC) + ",\"units\":" + std::to_string(units);
        // ==== TIMED: one flow field from two frames already in memory, cycling over all stream units ====
        if (mode == "bench") benchmark([&](int u) {
            run.field(frames.data() + size_t(u) * NPX, frames.data() + size_t(u + 1) * NPX, field.data());
            asm volatile("" : : "g"(field.data()) : "memory"); return ns();
        }, int(units), seconds, windows, dir);
    };
    if (nc == 48) go(static_cast<lkpyr_cpu::Lkpyr48 *>(nullptr)); else go(static_cast<lkpyr_cpu::Lkpyr60 *>(nullptr));
}

static const Registrar registered{"pyrlk", pyrlk_app};
