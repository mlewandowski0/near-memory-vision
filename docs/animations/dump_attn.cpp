// Dump Q, K, V, scores and probabilities of every block of the fViT integer encoder on the reference tokens.
// Uses the CPU baseline (examples/baselines/fvit.hpp), which the board corpus check matches exactly.
//   g++ -O2 -std=c++17 -I. docs/animations/dump_attn.cpp hardware/fpga/sw/encoder_app/src/reference_data.cpp -o build/stt-attention-video/dump/dump_attn
//   build/stt-attention-video/dump/dump_attn build/stt-attention-video/dump/attn.bin   (from the repository root)
#include "examples/baselines/fvit.hpp"
#include <cstdio>

int main(int argc, char **argv) {
    const char *out = argc > 1 ? argv[1] : "attn.bin";
    baseline::Fvit m(1);
    int8_t tokens[2560];
    for (int i = 0; i < 2560; ++i) tokens[i] = (int8_t)REF_TOKENS[i / 64][i % 64];
    std::copy_n(tokens, 2560, m.latent.begin());
    std::FILE *f = std::fopen(out, "wb");
    for (int bi = 0; bi < 6; ++bi) {
        const auto &b = m.blocks[bi];
        m.ln(b.ln1w, b.ln1b);
        m.linear(m.norm.data(), 64, 192, b.qkvw, b.qkvb, m.qkv.data());
        // scores and probabilities exactly as Fvit::attend
        static int16_t sc[8][40][40], pr[8][40][40];
        for (int h = 0; h < 8; ++h)
            for (int i = 0; i < 40; ++i) {
                int mx = -128, den = 0, p[40];
                for (int j = 0; j < 40; ++j) {
                    int sum = 0;
                    for (int d = 0; d < 8; ++d) sum += m.round(m.qkv[i * 192 + h * 8 + d] * m.qkv[j * 192 + 64 + h * 8 + d]);
                    sc[h][i][j] = m.clip(m.round(sum * 3));
                    mx = std::max(mx, (int)sc[h][i][j]);
                }
                for (int j = 0; j < 40; ++j) { p[j] = m.exp_lut[std::max(-32, sc[h][i][j] - mx) + 32]; den += p[j]; }
                for (int j = 0; j < 40; ++j) pr[h][i][j] = (p[j] * 64 + den / 2) / den;
            }
        std::fwrite(m.qkv.data(), 2, 40 * 192, f);
        std::fwrite(sc, 2, 8 * 40 * 40, f);
        std::fwrite(pr, 2, 8 * 40 * 40, f);
        m.attend();
        m.linear(m.attention.data(), 64, 64, b.projw, b.projb, m.projected.data());
        for (int i = 0; i < 2560; ++i) m.latent[i] = m.clip(m.latent[i] + m.projected[i]);
        m.ln(b.ln2w, b.ln2b);
        m.linear(m.norm.data(), 64, 128, b.ff1w, b.ff1b, m.ff.data());
        for (auto &v : m.ff) v = m.clip(m.round(v * (v + 128), 256));
        m.linear(m.ff.data(), 128, 64, b.ff2w, b.ff2b, m.projected.data());
        for (int i = 0; i < 2560; ++i) m.latent[i] = m.clip(m.latent[i] + m.projected[i]);
    }
    std::fclose(f);
    int bad = 0;
    for (int i = 0; i < 2560; ++i) bad += m.latent[i] != REF_ENCODER_OUTPUT_T2[i / 64][i % 64];
    std::printf("final latent vs REF_ENCODER_OUTPUT_T2: %d / 2560 differ\n", bad);
    return bad != 0;
}
