#pragma once
// tinySTT v4 layout A: the model archive reader and the independent reference arithmetic of fViT. Read README.md
// (this folder) first: it defines every stage this file computes.
//
// Where it sits. Every fViT implementation is checked against the archive's test vectors (tv.*); this file is the
// plain C++ statement of the arithmetic that produced them, used
//   * by `make check` here (check.cpp): it reproduces every tv.* stage of the 16 crops at 1, 3 and 6 passes;
//   * by the A53 baseline (../ARM_A53/app.cpp): stage-by-stage check of the optimised encoder, and the expected values
//     of 24 synthetic picture sets the archive has no vectors for.
// The Cereals program (../cereals/fvit_iob.cpp) compares with tv.* directly.
//
// Provenance. `Reference` is the arithmetic of cereals-benchmarks cereals/workloads/fvit/cpu_baseline.cpp
// (N. Fry; commit 1318bf3, sha256 30445e82…), itself "the same arithmetic as model/reference.py" of the tinySTT v4
// export, ported unchanged (plain loops, int32 everywhere); `Archive` reads the format of its loader (gen_model.py).
// Nothing here is optimised or timed.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fvit_stt {
// Tokens, model width, heads, head width, MLP width, latent width, picture values (3 colours x 6 x 6), max passes.
constexpr int NT = 100, D = 72, H = 6, HD = 12, HID = 144, LAT = 16, NPIC = 108, MAXP = 6;

// ───────────────────────────────────────────────────────── the archive ("TSTT", a name index, then the data)
struct Tensor {
    int dtype = 0, ndim = 0, dims[4] = {1, 1, 1, 1};
    std::vector<uint8_t> data;
    const int8_t *i8() const { return reinterpret_cast<const int8_t *>(data.data()); }
    const uint8_t *u8() const { return data.data(); }
    int32_t i32(size_t i) const { int32_t v; std::memcpy(&v, data.data() + 4 * i, 4); return v; }
    size_t count() const { size_t n = 1; for (int i = 0; i < ndim; ++i) n *= size_t(dims[i]); return n; }
};
struct Archive {
    std::map<std::string, Tensor> t;
    explicit Archive(const std::string &path) {
        FILE *f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        std::unique_ptr<FILE, int (*)(FILE *)> guard(f, std::fclose);
        char magic[4]; uint32_t n;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "TSTT", 4) || std::fread(&n, 4, 1, f) != 1)
            throw std::runtime_error("not a tinySTT archive: " + path);
        struct Ent { char name[48]; uint32_t dtype, ndim, dims[4]; uint64_t off, nbytes; };
        std::vector<Ent> idx(n);
        for (auto &e : idx) if (std::fread(&e, sizeof(Ent), 1, f) != 1) throw std::runtime_error("short index");
        for (auto &e : idx) {
            Tensor x; x.dtype = int(e.dtype); x.ndim = int(e.ndim);
            for (int i = 0; i < 4; ++i) x.dims[i] = int(e.dims[i]);
            x.data.resize(e.nbytes);
            if (std::fseek(f, long(e.off), SEEK_SET) || std::fread(x.data.data(), 1, e.nbytes, f) != e.nbytes)
                throw std::runtime_error("short data");
            t[std::string(e.name, strnlen(e.name, 48))] = std::move(x);
        }
    }
    const Tensor &T(const std::string &k) const {
        auto it = t.find(k);
        if (it == t.end()) throw std::runtime_error("missing tensor " + k);
        return it->second;
    }
    int S(const std::string &k) const { return T(k).i32(0); }   // a scalar (int32)
    bool has(const std::string &k) const { return t.count(k) != 0; }
};

// ───────────────────────────────────────────────────────── model parameters (as cpu_baseline.cpp's Model::load)
// A "lane layer" y = clip8(shift_round(64 bw + sum_k x_k w_k, 6)): int8 weights w (out x in, row-major), int8 bias
// bw (scaled by 64), output shift 6 (checked; the Cereals MAC's SCALE_CLIP shift).
struct Lane { const int8_t *w = nullptr, *bw = nullptr; int out = 0, in = 0; };
// A folded norm: y_c = clip8(shift_round(x_c g_c + b_c, shift)), int8 gain g, int32 offset b.
struct Norm { std::vector<int32_t> g, b; int shift = 0; };
// One pass: its two norms, its block's four lane layers (pass 1 block A, passes 2-6 the shared block B) and the
// power-of-two exponents (value = int8 x 2^e) of its tensors, from which every requantisation shift follows.
struct PassP {
    Norm n1, n2; Lane qkv, proj, ff1, ff2;
    int e_qkv, e_q, e_k, e_v, e_s, e_p, e_ao, e_attn, e_ff1, e_hid, e_mlp;
};
struct Params {
    Lane embed, latent;
    const int8_t *extra = nullptr;   // the per-token constant (position and size), 100 x 72
    std::vector<int32_t> boxes;      // per token: y0, x0, size of its box in the crop
    int e_stream = 0, e_extra = 0, e_embed = 0, img = 0, n_passes = 0;
    std::vector<PassP> passes;       // all n_passes of the archive
    Params(const Archive &a) {
        if (!a.has("patch_of_token") || a.T("boxes").dims[0] != NT || a.S("n_tokens") != NT)
            throw std::runtime_error("expected a tinySTT v4 archive with 100 tokens (one per patch)");
        img = a.T("tv.input_u8").dims[1];
        e_stream = a.S("e.stream"); e_extra = a.S("e.extra"); e_embed = a.S("e.embed_out");
        embed = lane(a, "embed", D, NPIC); latent = lane(a, "latent", LAT, D);
        extra = a.T("extra").i8();
        for (int i = 0; i < NT * 3; ++i) boxes.push_back(a.T("boxes").i32(size_t(i)));
        n_passes = a.S("n_passes");
        if (n_passes < 1 || n_passes > MAXP) throw std::runtime_error("bad pass count in archive");
        // All lane layers are y = clip8((32 + sum + 64 b) >> 6): the reference hard-codes the 6.
        for (const char *k : {"embed.shift", "latent.shift"}) if (a.S(k) != 6) throw std::runtime_error("lane shift != 6");
        for (int i = 0; i < n_passes; ++i) {
            const std::string pn = "pass" + std::to_string(i + 1) + ".";
            const std::string wn = a.S(pn + "block") ? "B." : "A.";
            for (const char *k : {"qkv.shift", "proj.shift", "ff1.shift", "ff2.shift"})
                if (a.S(pn + k) != 6) throw std::runtime_error("lane shift != 6");
            PassP p;
            p.n1 = norm(a, pn + "norm1"); p.n2 = norm(a, pn + "norm2");
            p.qkv = lane(a, wn + "qkv", 3 * D, D); p.proj = lane(a, wn + "proj", D, D);
            p.ff1 = lane(a, wn + "ff1", HID, D); p.ff2 = lane(a, wn + "ff2", D, HID);
            p.e_qkv = a.S(pn + "e_qkv"); p.e_q = a.S(pn + "e_q"); p.e_k = a.S(pn + "e_k"); p.e_v = a.S(pn + "e_v");
            p.e_s = a.S(pn + "e_s"); p.e_p = a.S(pn + "e_p"); p.e_ao = a.S(pn + "e_ao"); p.e_attn = a.S(pn + "e_attn_out");
            p.e_ff1 = a.S(pn + "e_ff1"); p.e_hid = a.S(pn + "e_hid"); p.e_mlp = a.S(pn + "e_mlp_out");
            passes.push_back(std::move(p));
        }
    }
    static Lane lane(const Archive &a, const std::string &n, int out, int in) {
        const Tensor &w = a.T(n + ".w"), &b = a.T(n + ".bw");
        if (w.count() != size_t(out) * in || b.count() != size_t(out)) throw std::runtime_error("bad shape " + n);
        return Lane{w.i8(), b.i8(), out, in};
    }
    static Norm norm(const Archive &a, const std::string &n) {
        Norm s; const int8_t *g = a.T(n + ".g").i8();
        s.g.assign(g, g + D);
        for (int c = 0; c < D; ++c) s.b.push_back(a.T(n + ".b").i32(size_t(c)));
        s.shift = a.S(n + ".shift");
        return s;
    }
};

// Every intermediate the archive has test vectors for (tv.x0, tv.passK.*, tv.latent_pP), row-major as in tv.*.
struct Trace {
    struct P {
        int8_t stream_in[NT * D], norm1[NT * D], q[NT * D], k[NT * D], v[NT * D], scores[H * NT * NT],
            attn[H * NT * NT], apply[NT * D], attn_out[NT * D], stream_mid[NT * D], norm2[NT * D],
            hidden[NT * HID], mlp_out[NT * D], stream_out[NT * D];
    };
    int8_t x0[NT * D], latent[NT * LAT];
    P pass[MAXP];
};

// ───────────────────────────────────────────────────────── the reference: cpu_baseline.cpp's arithmetic, unchanged
namespace ref {
inline int32_t clip8(int32_t v) { return v < -128 ? -128 : v > 127 ? 127 : v; }
// Round half up for s > 0 ((acc + 2^(s-1)) >> s, arithmetic shift); a plain left shift for s <= 0.
inline int32_t shift_round(int32_t acc, int s) { return s > 0 ? (acc + (1 << (s - 1))) >> s : acc << (-s); }
}
struct Reference {
    const Params &P;
    explicit Reference(const Params &p) : P(p) {}
    // The tokeniser (cpu_baseline.cpp Model::pictures): crop (img x img x 3 uint8) to the 100 x 108 pictures. Token t
    // takes its box (y0, x0, size s) and resamples it to 6 x 6 per colour: for s > 6 the mean of each f x f cell
    // (f = s / 6) of (pixel - 128), rounded half away from zero; otherwise the nearest sample. Value order: colour,
    // row, column.
    void pictures(const uint8_t *img, int8_t *pic) const {
        const int IMG = P.img;
        for (int t = 0; t < NT; ++t) {
            const int y0 = P.boxes[3 * t], xo = P.boxes[3 * t + 1], s = P.boxes[3 * t + 2];
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < 6; ++r)
                    for (int qq = 0; qq < 6; ++qq) {
                        int val;
                        if (s > 6) {
                            const int f = s / 6; int sum = 0;
                            for (int i = 0; i < f; ++i)
                                for (int j = 0; j < f; ++j) sum += int(img[((y0 + r * f + i) * IMG + (xo + qq * f + j)) * 3 + c]) - 128;
                            const int num = sum + f * f / 2, den = f * f;
                            val = num >= 0 ? num / den : -((-num + den - 1) / den);
                        } else {
                            val = int(img[((y0 + (r * s) / 6) * IMG + (xo + (qq * s) / 6)) * 3 + c]) - 128;
                        }
                        pic[t * NPIC + c * 36 + r * 6 + qq] = int8_t(val);
                    }
        }
    }
    // y[t][o] = clip8(shift_round(64 bw[o] + sum_k x[t][k] w[o][k], 6)) for all 100 tokens
    static void lane(const Lane &l, const int32_t *x, int32_t *y) {
        for (int t = 0; t < NT; ++t)
            for (int o = 0; o < l.out; ++o) {
                int32_t sum = 64 * l.bw[o];
                for (int k = 0; k < l.in; ++k) sum += x[t * l.in + k] * l.w[o * l.in + k];
                y[t * l.out + o] = ref::clip8(ref::shift_round(sum, 6));
            }
    }
    // The sum of two int8 tensors with exponents ea, eb, requantised to e_out: align both to the finer exponent
    // m = min(ea, eb), add, shift by e_out - m: dst = clip8(shift_round((A << (ea - m)) + (B << (eb - m)), e_out - m)).
    static void add_requant(const int32_t *A, int ea, const int32_t *B, int eb, int e_out, int32_t *dst, int n) {
        const int mm = std::min(ea, eb), sa = ea - mm, sb = eb - mm, sh = e_out - mm;
        for (int i = 0; i < n; ++i) dst[i] = ref::clip8(ref::shift_round((A[i] << sa) + (B[i] << sb), sh));
    }
    // The folded norm: dst[t][c] = clip8(shift_round(src[t][c] g[c] + b[c], shift)).
    static void scale(const Norm &s, const int32_t *src, int32_t *dst) {
        for (int t = 0; t < NT; ++t)
            for (int c = 0; c < D; ++c) dst[t * D + c] = ref::clip8(ref::shift_round(src[t * D + c] * s.g[c] + s.b[c], s.shift));
    }
    static void put(int8_t *dst, const int32_t *src, int n) { for (int i = 0; i < n; ++i) dst[i] = int8_t(src[i]); }
    // pictures -> latent at n_passes, every stage into tr (if given). README.md "Stages" numbers the steps.
    void encode(const int8_t *pic8, int n_passes, int8_t *lat8, Trace *tr) const {
        std::vector<int32_t> pic(NT * NPIC), tok(NT * D), x0(NT * D), x(NT * D), z(NT * D), qkv(NT * 3 * D),
            q(NT * D), k(NT * D), v(NT * D), pr(H * NT * NT), o(NT * D), a(NT * D), hid(NT * HID), m(NT * D), lat(NT * LAT);
        for (int i = 0; i < NT * NPIC; ++i) pic[i] = pic8[i];
        // embedding: x0 = add_requant(embed(pictures), e_embed, extra, e_extra -> e_stream)
        lane(P.embed, pic.data(), tok.data());
        std::vector<int32_t> extra(P.extra, P.extra + NT * D);
        add_requant(tok.data(), P.e_embed, extra.data(), P.e_extra, P.e_stream, x0.data(), NT * D);
        if (tr) put(tr->x0, x0.data(), NT * D);
        x = x0;
        for (int i = 0; i < n_passes; ++i) {
            const PassP &p = P.passes[size_t(i)];
            // inject (passes 2..): x = clip8(x + x0), both at e_stream
            if (i > 0) for (int j = 0; j < NT * D; ++j) x[j] = ref::clip8(x[j] + x0[j]);
            if (tr) put(tr->pass[i].stream_in, x.data(), NT * D);
            scale(p.n1, x.data(), z.data());
            if (tr) put(tr->pass[i].norm1, z.data(), NT * D);
            // qkv layer (72 -> 216 at e_qkv), then q, k, v each requantised to its own exponent
            lane(p.qkv, z.data(), qkv.data());
            for (int t = 0; t < NT; ++t)
                for (int c = 0; c < D; ++c) {
                    q[t * D + c] = ref::clip8(ref::shift_round(qkv[t * 3 * D + c], p.e_q - p.e_qkv));
                    k[t * D + c] = ref::clip8(ref::shift_round(qkv[t * 3 * D + D + c], p.e_k - p.e_qkv));
                    v[t * D + c] = ref::clip8(ref::shift_round(qkv[t * 3 * D + 2 * D + c], p.e_v - p.e_qkv));
                }
            // attention, per head h (channels 12 h .. 12 h + 11), ReLU in place of softmax:
            //   s[i][j] = clip8(shift_round(sum_d q[i][d] k[j][d], e_s - e_q - e_k))           (scores)
            //   p[i][j] = clip8(shift_round(max(s, 0), e_p - (e_s - 6)))                        (attn)
            //   o[i][d] = clip8(shift_round(sum_j p[i][j] v[j][d], e_ao - e_p - e_v))           (apply)
            const int s_sh = p.e_s - p.e_q - p.e_k, p_sh = p.e_p - (p.e_s - 6), o_sh = p.e_ao - p.e_p - p.e_v;
            for (int hi = 0; hi < H * NT; ++hi) {
                const int h = hi / NT, ti = hi % NT;
                int32_t *prow = pr.data() + (h * NT + ti) * NT;
                for (int j = 0; j < NT; ++j) {
                    int32_t sum = 0;
                    for (int d = 0; d < HD; ++d) sum += q[ti * D + HD * h + d] * k[j * D + HD * h + d];
                    const int32_t s = ref::clip8(ref::shift_round(sum, s_sh));
                    if (tr) tr->pass[i].scores[(h * NT + ti) * NT + j] = int8_t(s);
                    prow[j] = ref::clip8(ref::shift_round(s > 0 ? s : 0, p_sh));
                }
                for (int d = 0; d < HD; ++d) {
                    int32_t sum = 0;
                    for (int j = 0; j < NT; ++j) sum += prow[j] * v[j * D + HD * h + d];
                    o[ti * D + HD * h + d] = ref::clip8(ref::shift_round(sum, o_sh));
                }
            }
            // proj (72 -> 72 at e_attn_out), residual: x = add_requant(x, e_stream, a, e_attn_out -> e_stream)
            lane(p.proj, o.data(), a.data());
            add_requant(x.data(), P.e_stream, a.data(), p.e_attn, P.e_stream, x.data(), NT * D);
            if (tr) {
                auto &s = tr->pass[i];
                put(s.q, q.data(), NT * D); put(s.k, k.data(), NT * D); put(s.v, v.data(), NT * D);
                put(s.attn, pr.data(), H * NT * NT); put(s.apply, o.data(), NT * D); put(s.attn_out, a.data(), NT * D);
                put(s.stream_mid, x.data(), NT * D);
            }
            // MLP: norm2; ff1 (72 -> 144), hidden = clip8(shift_round(max(y, 0), e_hid - e_ff1)); ff2 (144 -> 72);
            // residual x = add_requant(x, e_stream, m, e_mlp_out -> e_stream)
            scale(p.n2, x.data(), z.data());
            lane(p.ff1, z.data(), hid.data());
            for (int j = 0; j < NT * HID; ++j) hid[j] = ref::clip8(ref::shift_round(hid[j] > 0 ? hid[j] : 0, p.e_hid - p.e_ff1));
            lane(p.ff2, hid.data(), m.data());
            add_requant(x.data(), P.e_stream, m.data(), p.e_mlp, P.e_stream, x.data(), NT * D);
            if (tr) {
                auto &s = tr->pass[i];
                put(s.norm2, z.data(), NT * D); put(s.hidden, hid.data(), NT * HID); put(s.mlp_out, m.data(), NT * D);
                put(s.stream_out, x.data(), NT * D);
            }
        }
        // latent layer (72 -> 16)
        lane(P.latent, x.data(), lat.data());
        put(lat8, lat.data(), NT * LAT);
        if (tr) put(tr->latent, lat.data(), NT * LAT);
    }
};
}  // namespace fvit_stt
