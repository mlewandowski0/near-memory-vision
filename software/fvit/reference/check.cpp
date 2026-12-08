// The reference check of fViT: does tinystt_reference.hpp reproduce the archive's test vectors? For the 16 crops of
// the archive and 1, 3 and 6 passes, it runs the tokeniser and the reference encoder and compares every value of
// every tv.* stage: pictures, x0, each pass's stream_in .. stream_out (incl. the 6 x 100 x 100 scores and attention
// weights) and the latent of that pass count (tv.latent_pP). The stage vectors come from the 6-pass run; a shorter
// run computes the same passes 1..P, so each run is checked against them too. Untimed; single-threaded plain C++. Read tinystt_reference.hpp first.
//   check ARCHIVE        prints one line per stage and "FVIT REFERENCE PASS" if every value matches
#include "tinystt_reference.hpp"
#include <cstdio>
#include <functional>

using namespace fvit_stt;

int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: check ARCHIVE");
        const Archive ar(argv[1]);
        const Params prm(ar);
        const Reference reference(prm);
        const Tensor &inp = ar.T("tv.input_u8");
        const int crops = inp.dims[0];
        const size_t crop = size_t(prm.img) * prm.img * 3;
        std::map<std::string, std::pair<long, long>> tally;   // stage -> (values compared, mismatches)
        auto compare = [&](const std::string &name, const int8_t *got, int c, int n) {
            const int8_t *want = ar.T("tv." + name).i8() + size_t(c) * n;
            long bad = 0;
            for (int i = 0; i < n; ++i) bad += got[i] != want[i];
            auto &t = tally[name]; t.first += n; t.second += bad;
        };
        auto trace = std::make_unique<Trace>();
        std::vector<int8_t> pic(NT * NPIC), lat(NT * LAT);
        for (int passes : {1, 3, 6}) {
            const std::string latent = "latent_p" + std::to_string(passes);
            if (passes > prm.n_passes || !ar.has("tv." + latent)) continue;
            for (int c = 0; c < crops; ++c) {
                reference.pictures(inp.u8() + c * crop, pic.data());
                reference.encode(pic.data(), passes, lat.data(), trace.get());
                compare(latent, lat.data(), c, NT * LAT);
                compare("pictures", pic.data(), c, NT * NPIC);
                compare("x0", trace->x0, c, NT * D);
                for (int i = 0; i < passes; ++i) {
                    const std::string n = "pass" + std::to_string(i + 1) + ".";
                    const Trace::P &s = trace->pass[i];
                    const std::pair<const char *, const int8_t *> nx[] = {
                        {"stream_in", s.stream_in}, {"norm1", s.norm1}, {"q", s.q}, {"k", s.k}, {"v", s.v},
                        {"apply", s.apply}, {"attn_out", s.attn_out}, {"stream_mid", s.stream_mid},
                        {"norm2", s.norm2}, {"mlp_out", s.mlp_out}, {"stream_out", s.stream_out}};
                    for (auto &[name, p] : nx) compare(n + name, p, c, NT * D);
                    compare(n + "scores", s.scores, c, H * NT * NT);
                    compare(n + "attn", s.attn, c, H * NT * NT);
                    compare(n + "hidden", s.hidden, c, NT * HID);
                }
            }
        }
        long values = 0, bad = 0;
        for (auto &[name, t] : tally) {
            std::printf("  %-20s %9ld values, %ld mismatches\n", name.c_str(), t.first, t.second);
            values += t.first; bad += t.second;
        }
        std::printf("%zu stages over %d crops: %ld values, %ld mismatches\n", tally.size(), crops, values, bad);
        std::printf(bad == 0 && values > 0 ? "FVIT REFERENCE PASS\n" : "FVIT REFERENCE FAIL\n");
        return bad == 0 && values > 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
}
