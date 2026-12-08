#pragma once
// PixelRNN, frame-parallel ("M1") mapping on the 60 x 60 iob60 / cereals-v1 array: the kernel generator.
// Used by pixelrnn_m1.cpp (the runner); README.md describes the mapping with figures and costs. Read README.md
// first, then this header's overview, then the kernels in the order of the update list (section 4 of README.md).
//
// Model contract (../reference/README.md): 64 x 64 sign input, 16 frames per output, a 16-channel binary
// (+-1) 5 x 5 CNN, 4 x 4 max-pool and threshold, the rnn_1_qt recurrence with h = +1 at the start of each
// sequence, output = conv18(x) + conv19(h) of frame 15 (int8, 64 x 64). Every value is computed exactly; the
// generator only decides where and in which order.
//
// Notation. Inputs are 2-bit codes (-1 = 11, 0 = 00, +1 = 01: two's complement). A "plane" is one bit-plane of
// PE memory; an n-bit value occupies n consecutive planes, least-significant first.
//
// 1. CNN, frame-parallel (two rounds). A 64 x 64 frame fits one 16 x 16-PE tile: tile-local PE (y, x) holds the
//    4 x 4 pixels (4y + ry, 4x + rx), "region" r = 4 ry + rx, as 16 two-plane codes. The nine tiles at
//    (16 Ty, 16 Tx) hold nine different frames: round 0 frames 0..6 (seven tiles), round 1 frames 7..15 (all
//    nine). The CNN does not read h, so frames are independent. Per round:
//      prepare      the 64 shifted, tile-edge-masked, sign-extended copies of the input and the 5 x 5 box sums
//                   Box (once for all nine frames); then A = (Box - 1) >> 1 and NG = -(Box >> 1) - 1.
//      taps[r]      region r, all 16 channels. Each channel has the same weights in every tile, so no weight
//                   masks are needed. With M the channel's minority-sign taps (|M| <= 12) and P = sum_{t in M} v_t:
//                     w = -1 on M:  conv = Box - 2P,  conv > 0  <=>  A - P >= 0
//                     w = +1 on M:  conv = 2P - Box,  conv > 0  <=>  NG + P >= 0
//                   so only the sign of a five-plane value is needed. The pooled plane (x = -1) of a channel is
//                   the AND over the 16 regions of those signs (max-pool of conv > 0 is the OR of positives).
//                   P is a sum of a few shared sub-sums ("terms", CsePlan) common to several channels.
//      stage[c]     channel c's pooled 16 x 16 map in all nine tiles -> the frame's polyphase staging planes.
// 2. Recurrence (sequential, one frame at a time) on the fixed 32 x 32 region R: move the frame's staged x to R,
//    then the polyphase recurrent kernels of the 48 x 48 program's
//    examples/pixelrnn/kernels.hpp (F1, XOP variant; re-emitted here, not included): copies, conv16 (x),
//    conv17 (h), gate, update; frame 15 also conv18, conv19 and save.
#include "driver.h"
#include "encoding.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace m1 {
using namespace cereals;
using Program = std::vector<uint32_t>;

// =====================================================================================================
// Geometry
// =====================================================================================================
constexpr int W = (int)PE_SIZE;                        // array side: 60 (iob60, PPA 10) or 48 (PPA 8)
constexpr int TILE = 16, NT = 3;                       // 3 x 3 tiles of 16 x 16 PEs
constexpr int OY = 0, OX = 0;                          // tile-grid origin (pixelrnn_m1.cpp's store layout needs 0)
static_assert(OY + NT * TILE <= W && OX + NT * TILE <= W, "tiles must fit");
constexpr int RY = W >= 60 ? 16 : 8, RX = RY;          // origin of the recurrent region R (32 x 32 PEs)
static_assert(RX % 4 == 0 && RY + 32 <= W, "output window: whole 4-pixel words");
constexpr int FRAMES = 16, ROUNDS = 2, TILES = NT * NT;
// Staging region S_t of the frame in tile t: the 32 x 32-PE polyphase image of that frame, at the tile's origin
// clamped into the array (at 60 x 60 the third tile row / column is clamped 4 PEs inwards, to 28).
inline int staging(int T, int origin) { return std::min(std::max(origin + TILE * T, 0), W - 32); }
inline int tile_y(int t) { return OY + TILE * (t / NT); }
inline int tile_x(int t) { return OX + TILE * (t % NT); }
inline int stage_y(int t) { return staging(t / NT, OY); }
inline int stage_x(int t) { return staging(t % NT, OX); }

// =====================================================================================================
// Plane map (1,024 planes per PE; everything below the driver's hazard-gap plane GAP_PLANE = 999)
// =====================================================================================================
// "x4 phases": polyphase value q = py + 2 px of a 2 x 2 pixel block of the 64 x 64 mosaic (one PE of R holds
// pixels (2y' + py, 2x' + px)); one plane (or one n-plane value) per phase.
// Persistent for the whole run: constants, recurrent state, masks, staging.
constexpr int ZERO = 0, REGION = 1;                    // all-zero plane; 1 inside R
constexpr int PX = 2, PH = 10;                         // x and h, 2-bit codes: bit 0 of the 4 phases (= REGION
                                                       // inside R), then bit 1 (the sign) of the 4 phases
constexpr int PGATE = 18, POUT = 22;                   // gate sign x4 phases; output, 7 bits x4 phases (22..49)
constexpr int K_BASE[4] = {50, 78, 106, 134};          // K (constant term) of conv 16..19, 7 bits x4 phases
constexpr int NTOP = 162, NBOTTOM = 163, NLEFT = 164, NRIGHT = 165;   // 0 on the tile's top / bottom / left /
                                                                      // right edge row or column, 1 elsewhere
constexpr int COMP = 166;                              // 12 compaction masks [dim][anchor][stage]
constexpr int ROWM = 178, COLM = 190;                  // row / column 8-block deposit masks (<= 12 each)
constexpr int XST = 202;                               // staged x sign planes, 4 phases per tile (36)
constexpr int U = 238, V = 240, T1 = 244, T2 = 248;    // compaction / translation scratch (2, 4, 4, 4 planes)
constexpr int POOL = 252;                              // pooled sign plane per channel (16)
// Per-round CNN scratch.
constexpr int INPUT = 268;                             // 16 regions x 2-bit codes (LDG target)
constexpr int VBITS = 4, HS_BITS = 6;                  // widths: a copy (sign-extended code), a horizontal 5-sum
constexpr int COPY = 300;                              // 64 copies x 4 planes (300..555)
constexpr int HS = COPY + 32 * VBITS;                  // 428: horizontal 5-sums, alias the N/S/diagonal copies
                                                       // (those are made after the box sums)
constexpr int BOX = HS + 32 * HS_BITS;                 // 620: Box, 6 planes x16 regions; later A = (Box-1)>>1 at +1
constexpr int NG = BOX + 16 * 6;                       // 716: NG, 5 planes x16, stride 6 (as A and ACC)
constexpr int PART = NG + 16 * 6;                      // 812: partial sums, 4 planes x16
constexpr int ACC = PART + 16 * 4;                     // 876: 5 planes, stride 6
constexpr int CNN_END = ACC + 16 * 6;                  // 972
// Shared tap terms (CSE_PART, CSE_ACC, term_planes below) reuse PART.. and the planes dead after prepare.
// Recurrent scratch (per frame) aliases the CNN copies and accumulator.
constexpr int RCOPIES = COPY;                          // x then h: 8 offsets x 4 phases each (64)
constexpr int RQ = COPY + 64;                          // popcount counter (5), chunk sum (2), temp (1)
constexpr int RACC = ACC;                              // 7 bits x4 phases (28)
static_assert(CNN_END <= GAP_PLANE && CNN_END <= EFFECTIVE_SCRATCH_DEPTH, "plane map exceeds the scratch");
static_assert(K_BASE[3] + 28 <= NTOP && POOL + 16 <= INPUT && INPUT + 32 <= COPY && RQ + 8 <= HS);
static_assert(RACC + 28 <= CNN_END && XST + 4 * TILES <= U);

// =====================================================================================================
// Small helpers
// =====================================================================================================
inline int dir_of(int dy, int dx) {   // data moves by (dy, dx): dst[p] = src[p - (dy, dx)]
    return dy < 0 ? NEWS_NORTH : dy > 0 ? NEWS_SOUTH : dx > 0 ? NEWS_EAST : NEWS_WEST;
}
inline void repeat(Program &p, int count, int ds, int ss, uint32_t word) {
    p.insert(p.end(), {enc_repeat_hdr(count - 1, 0), enc_repeat_strides(ds, ss), word});
}
// Issue cycles of one NEWS macro of `bits` planes (pipelined west: bits + 2; RTL, docs/ISA.md 4.2).
inline int news_cycles(int dir, int bits) { return dir == NEWS_WEST ? bits + 2 : bits; }
// Shift `src` (bits planes) by `steps` single hops, ping-ponging in T1/T2; `last` (if >= 0) receives the final hop.
inline int hop(Program &p, int src, int bits, int dir, int steps, int last = -1) {
    int current = src;
    for (int i = 0; i < steps; ++i) {
        int next = (i == steps - 1 && last >= 0) ? last : current == T1 ? T2 : T1;
        p.push_back(enc_news(next, current, dir, bits));
        current = next;
    }
    return current;
}

// =====================================================================================================
// CNN, part 1: copies and box sums (the F2 prepare of examples/pixelrnn/kernels.hpp, XOP variant)
// =====================================================================================================
// The 5 x 5 window of pixel (4y + ry, 4x + rx) reaches pixel rows 4y + ry - 2 .. 4y + ry + 2, i.e. regions of
// PE rows y - 1, y, y + 1. A "copy" is one region's code plane pair moved by a PE offset (oy, ox) in {-1, 0, 1}^2
// (sign-extended to VBITS = 4 planes so sums need no extension); copies at PE offset o are only read for source
// rows / columns s with 4o + s in [-2, 5], which leaves 64 copies.
inline bool needed(int o, int s) { return o == 0 || (o > 0 ? s < 2 : s >= 2); }
struct Layout {
    int at[3][3][4][4];   // [oy+1][ox+1][sy][sx] -> first plane of a four-plane copy, or -1
    int hs[3][4][4];      // [oy+1][sy][rx] -> six-plane horizontal 5-sum, or -1
    Layout() {
        for (auto &a : at) for (auto &b : a) for (auto &c : b) for (auto &d : c) d = -1;
        for (auto &a : hs) for (auto &b : a) for (auto &c : b) c = -1;
        int next = COPY;
        const int order[9][2] = {{0,0},{0,1},{0,-1},{1,0},{-1,0},{1,1},{1,-1},{-1,1},{-1,-1}};
        for (auto &o : order)
            for (int sy = 0; sy < 4; ++sy)
                for (int sx = 0; sx < 4; ++sx)
                    if (needed(o[0], sy) && needed(o[1], sx)) {
                        at[o[0] + 1][o[1] + 1][sy][sx] = next;
                        next += VBITS;
                    }
        if (next != COPY + 64 * VBITS) throw std::runtime_error("m1: copy count");
        next = HS;
        for (int oy : {0, 1, -1})
            for (int sy = 0; sy < 4; ++sy)
                for (int rx = 0; rx < 4; ++rx)
                    if (needed(oy, sy)) {
                        hs[oy + 1][sy][rx] = next;
                        next += HS_BITS;
                    }
        if (next > BOX) throw std::runtime_error("m1: box scratch overlaps the box sums");
    }
    // Copy holding input (4y + ry + dy, 4x + rx + dx) at PE (y, x).
    int source(int ry, int rx, int dy, int dx) const {
        int ty = ry + dy, tx = rx + dx, oy = ty < 0 ? -1 : ty >= 4 ? 1 : 0, ox = tx < 0 ? -1 : tx >= 4 ? 1 : 0;
        return at[oy + 1][ox + 1][ty - 4 * oy][tx - 4 * ox];
    }
};
struct Move { int dst, src, dir, mask; };
// Masked NEWS copies of `bits` planes, then sign extension by `ext` planes. Each job is NEWS dst <- src, AND of every
// plane with the tile-edge mask (so nothing crosses into a neighbouring tile's frame: zero padding at the frame
// edge), SEXT. Software-pipelined over the jobs so no instruction reads what the one before it wrote.
inline void moves(Program &p, const std::vector<Move> &jobs, int bits, int ext) {
    const size_t n = jobs.size();
    for (size_t k = 0; k < n + 2; ++k) {
        if (k < n)
            p.push_back(enc_news(jobs[k].dst, jobs[k].src, jobs[k].dir, bits));
        if (k >= 1 && k - 1 < n)
            for (int b = 0; b < bits; ++b)
                p.push_back(enc_and(jobs[k - 1].dst + b, jobs[k - 1].mask, 1));
        if (k >= 2)
            p.push_back(enc_sext(jobs[k - 2].dst + bits, jobs[k - 2].dst + bits - 1, ext));
    }
}
// Data at PE offset (oy, ox) is fetched by moving the plane by (-oy, -ox).
inline int fetch_dir(int oy, int ox) { return dir_of(-oy, -ox); }
inline int edge_mask(int oy, int ox) { return oy > 0 ? NBOTTOM : oy < 0 ? NTOP : ox > 0 ? NRIGHT : NLEFT; }
// Kernel `prepare` (once per round, all nine tiles at once).
//   reads   INPUT (16 regions x 2-bit codes, as LDG left them), NTOP / NBOTTOM / NLEFT / NRIGHT
//   writes  XST (zeroed: the staging planes of the round's frames), the 64 copies (4 planes each, COPY..),
//           Box (6 planes per region, values -25..25), NG = ~(Box >> 1) = -(Box >> 1) - 1 (5 planes),
//           and A = (Box - 1) >> 1 in Box's planes 1..5 (Box itself is decremented in place)
//   scratch HS (horizontal 5-sums, 6 planes), later overwritten by the vertical and diagonal copies
inline Program prepare(const Layout &L) {
    Program p{enc_setp()};
    p.push_back(enc_movi(XST, 0, 32));
    p.push_back(enc_movi(XST + 32, 0, 4 * TILES - 32));
    for (int r = 0; r < 16; ++r)
        p.push_back(enc_mov(L.at[1][1][r / 4][r % 4], INPUT + 2 * r, 2));
    for (int r = 0; r < 16; ++r) {
        int c = L.at[1][1][r / 4][r % 4];
        p.push_back(enc_sext(c + 2, c + 1, VBITS - 2));
    }
    std::vector<Move> jobs;
    for (int sy = 0; sy < 4; ++sy)
        for (int i = 0; i < 2; ++i)
            for (int ox : {1, -1}) {
                int sx = ox > 0 ? i : 2 + i;
                jobs.push_back({L.at[1][ox + 1][sy][sx], INPUT + 2 * (4 * sy + sx), fetch_dir(0, ox), edge_mask(0, ox)});
            }
    moves(p, jobs, 2, VBITS - 2);
    auto hsum = [&](int r) { return L.hs[1][r / 4][r % 4]; };
    for (int r = 0; r < 16; ++r) {      // hsum = copy(-2) + copy(-1): three-address
        p.push_back(enc_xop(hsum(r), 0, false, true));
        p.push_back(enc_add(L.source(r / 4, r % 4, 0, -2), L.source(r / 4, r % 4, 0, -1), 4));
    }
    for (int dx = 0; dx <= 2; ++dx)
        for (int r = 0; r < 16; ++r)
            p.push_back(enc_add(hsum(r), L.source(r / 4, r % 4, 0, dx), 4));
    for (int r = 0; r < 16; ++r)
        p.push_back(enc_sext(hsum(r) + 4, hsum(r) + 3, HS_BITS - 4));
    jobs.clear();
    for (int sy = 0; sy < 4; ++sy)
        for (int rx = 0; rx < 4; ++rx)
            for (int oy : {1, -1})
                if (needed(oy, sy))
                    jobs.push_back({L.hs[oy + 1][sy][rx], hsum(4 * sy + rx), fetch_dir(oy, 0), edge_mask(oy, 0)});
    moves(p, jobs, 4, HS_BITS - 4);
    auto vterm = [&](int r, int dy) {
        int ty = r / 4 + dy, oy = ty < 0 ? -1 : ty >= 4 ? 1 : 0;
        return L.hs[oy + 1][ty - 4 * oy][r % 4];
    };
    for (int r = 0; r < 16; ++r) {      // Box = hs(-2) + hs(-1): three-address, then + hs(0..2); |Box| <= 25
        p.push_back(enc_xop(BOX + 6 * r, 0, false, true));
        p.push_back(enc_add(vterm(r, -2), vterm(r, -1), HS_BITS));
    }
    for (int dy = 0; dy <= 2; ++dy)
        for (int r = 0; r < 16; ++r)
            p.push_back(enc_add(BOX + 6 * r, vterm(r, dy), HS_BITS));
    // NG = -(Box >> 1) - 1 = ~(Box >> 1); then Box -= 1, so planes 1..5 hold A = (Box - 1) >> 1.
    for (int r = 0; r < 16; ++r)
        p.push_back(enc_not(NG + 6 * r, BOX + 6 * r + 1, 5));
    for (int r = 0; r < 16; ++r)
        p.push_back(enc_subi(BOX + 6 * r, 1, 6));
    // Vertical and diagonal copies (overwrite the box scratch).
    jobs.clear();
    for (int oy : {1, -1})
        for (int sy = 0; sy < 4; ++sy)
            for (int sx = 0; sx < 4; ++sx)
                for (int ox : {0, 1, -1})
                    if (needed(oy, sy) && needed(ox, sx)) {
                        int src = ox == 0 ? INPUT + 2 * (4 * sy + sx) : L.at[1][ox + 1][sy][sx];
                        jobs.push_back({L.at[oy + 1][ox + 1][sy][sx], src, fetch_dir(oy, 0), edge_mask(oy, 0)});
                    }
    moves(p, jobs, 2, VBITS - 2);
    return p;
}

// =====================================================================================================
// CNN, part 2: the sign tests, with sub-sums shared across channels (kernels taps[0..15], one per region)
// =====================================================================================================
// Width of a partial sum of taps of total size s (values -s..s, sign-extended): 2 planes for one tap, 3 up to
// three, 4 up to seven.
inline int group_width(int k) { return k <= 1 ? 2 : k <= 3 ? 3 : 4; }
// Channel c's minority-sign tap set M (taps t = 5 ky + kx of weights[25 c + t]).
struct ChannelPlan {
    bool negative_minority = true;   // M = taps with w < 0 (ACC = A - P) or w > 0 (ACC = NG + P)
    std::vector<int> taps;           // M
};
inline ChannelPlan plan_channel(const std::vector<int8_t> &weights, int c) {
    ChannelPlan cp;
    std::vector<int> neg, pos;
    for (int t = 0; t < 25; ++t) (weights.at(25 * c + t) < 0 ? neg : pos).push_back(t);
    cp.negative_minority = neg.size() <= pos.size();
    cp.taps = cp.negative_minority ? neg : pos;
    if (cp.taps.empty()) throw std::runtime_error("m1: a channel without minority taps");
    return cp;
}

// A shared term is the sum of the tap values of a set of taps (|set| <= 7), stored per region as four
// sign-extended planes and built from two earlier terms or taps (one three-address XOP ADD, 5 cycles). A channel
// sums its minority set M as a few terms instead of single taps. The plan is the same for every region (the
// weights are), so it is made once. Greedy pairing: repeatedly make a term of the pair (of taps or terms) that
// occurs together in the most channels' current lists, while some pair occurs in at least two; ties are broken
// by a seeded generator and the cheapest of 200 seeds is kept. Deterministic: same weights, same plan.
struct CsePlan {
    struct Term { int a, b, size; };           // composite id = 25 + index; a, b: taps (< 25) or earlier terms
    std::vector<Term> terms;
    std::vector<std::vector<std::vector<int>>> groups;   // per channel: groups of term ids, first group first
    int cost = 0;                                        // model cycles per region
    int size(int id) const { return id < 25 ? 1 : terms[id - 25].size; }
};
// Best grouping of a channel's terms (sizes) into partials of total size <= 7: (cost, groups as index lists).
// Model cost per region: a single term is merged into ACC directly (XOP + 5-plane op: 6 cycles); a group of k terms
// is summed into a partial of width w = group_width(size) (XOP + k - 1 ADDs of w planes) and then merged (6).
inline std::pair<int, std::vector<std::vector<int>>> group_terms(const std::vector<int> &sizes) {
    const int n = (int)sizes.size(), full = (1 << n) - 1;
    std::vector<int> best(1 << n, 1 << 30), pick(1 << n, 0);
    best[0] = 0;
    for (int mask = 1; mask <= full; ++mask) {
        const int i = __builtin_ctz(mask), rest = mask & ~(1 << i);
        for (int sub = rest;; sub = (sub - 1) & rest) {
            const int g = sub | (1 << i);
            int s = 0, k = 0;
            for (int j = 0; j < n; ++j)
                if (g >> j & 1) { s += sizes[j]; ++k; }
            if (s <= 7) {
                const int c = (k == 1 ? 6 : 1 + (k - 1) * group_width(s) + 6) + best[mask & ~g];
                if (c < best[mask]) { best[mask] = c; pick[mask] = g; }
            }
            if (!sub) break;
        }
    }
    std::vector<std::vector<int>> groups;
    for (int mask = full; mask; mask &= ~pick[mask]) {
        groups.emplace_back();
        for (int j = 0; j < n; ++j)
            if (pick[mask] >> j & 1) groups.back().push_back(j);
    }
    // Larger groups first (the first group is merged three-address from the base).
    std::stable_sort(groups.begin(), groups.end(), [](auto &x, auto &y) { return x.size() > y.size(); });
    return {best[full], groups};
}
inline CsePlan plan_cse_seed(const ChannelPlan (&cp)[16], unsigned seed) {
    CsePlan plan;
    std::vector<std::vector<int>> lists(16);
    for (int c = 0; c < 16; ++c) lists[c] = cp[c].taps;
    uint64_t rng = seed * 6364136223846793005ull + 1442695040888963407ull;
    int build = 0;
    for (;;) {
        std::map<std::pair<int, int>, int> count;
        for (auto &l : lists)
            for (size_t i = 0; i < l.size(); ++i)
                for (size_t j = i + 1; j < l.size(); ++j) {
                    int a = std::min(l[i], l[j]), b = std::max(l[i], l[j]);
                    if (plan.size(a) + plan.size(b) <= 7) ++count[{a, b}];
                }
        int top = 0;
        for (auto &kv : count) top = std::max(top, kv.second);
        if (top < 2) break;
        std::vector<std::pair<int, int>> cands;
        for (auto &kv : count)
            if (kv.second == top) cands.push_back(kv.first);
        std::pair<int, int> pick = cands[0];
        if (seed) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            pick = cands[(rng >> 33) % cands.size()];
        } else {
            for (auto &cnd : cands)
                if (plan.size(cnd.first) + plan.size(cnd.second) > plan.size(pick.first) + plan.size(pick.second))
                    pick = cnd;
        }
        const int id = 25 + (int)plan.terms.size();
        plan.terms.push_back({pick.first, pick.second, plan.size(pick.first) + plan.size(pick.second)});
        build += 5;
        for (auto &l : lists) {
            auto ia = std::find(l.begin(), l.end(), pick.first), ib = std::find(l.begin(), l.end(), pick.second);
            if (ia != l.end() && ib != l.end()) {
                l.erase(std::remove_if(l.begin(), l.end(), [&](int x) { return x == pick.first || x == pick.second; }), l.end());
                l.push_back(id);
            }
        }
    }
    plan.cost = build;
    plan.groups.resize(16);
    for (int c = 0; c < 16; ++c) {
        std::vector<int> sizes;
        for (int t : lists[c]) sizes.push_back(plan.size(t));
        auto [cost, idx] = group_terms(sizes);
        plan.cost += cost;
        for (auto &g : idx) {
            plan.groups[c].emplace_back();
            for (int j : g) plan.groups[c].back().push_back(lists[c][j]);
        }
    }
    // Terms no channel uses any more (all uses absorbed by later terms) are still needed as operands; keep all.
    return plan;
}
inline CsePlan plan_cse(const ChannelPlan (&cp)[16]) {
    CsePlan best = plan_cse_seed(cp, 0);
    for (unsigned s = 1; s < 200; ++s) {
        CsePlan p = plan_cse_seed(cp, s);
        if (p.cost < best.cost) best = std::move(p);
    }
    return best;
}
// Plane allocation of the shared terms: CNN scratch that is dead after prepare (the per-region partial /
// accumulator area PART..ACC beyond the two working sets, the horizontal-sum scratch beyond the copies, the input
// codes). Two partial / accumulator sets (CSE_PART, CSE_ACC; c & 1 picks one) let two channels interleave.
constexpr int CSE_PART[2] = {PART, PART + 4}, CSE_ACC[2] = {PART + 8, PART + 14};
inline std::vector<int> term_planes(size_t n) {
    std::vector<int> at;
    for (int b = PART + 20; b + 4 <= GAP_PLANE && at.size() < n; b += 4) at.push_back(b);
    for (int b = COPY + 64 * VBITS; b + 4 <= BOX && at.size() < n; b += 4) at.push_back(b);
    for (int b = INPUT; b + 4 <= INPUT + 32 && at.size() < n; b += 4) at.push_back(b);
    if (at.size() < n) throw std::runtime_error("m1: too many shared terms for the free planes");
    return at;
}
// A unit: one macro (with its XOP prefix, if any) and the planes it reads and writes.
struct Unit {
    std::vector<uint32_t> words;
    std::vector<std::pair<int, int>> reads, writes;   // [lo, hi)
};
inline bool overlap(const std::vector<std::pair<int, int>> &a, const std::vector<std::pair<int, int>> &b) {
    for (auto &x : a)
        for (auto &y : b)
            if (x.first < y.second && y.first < x.second) return true;
    return false;
}
// List scheduling: keep every dependency (read-after-write, write-after-write, write-after-read on planes), and
// prefer the first ready unit that does not read what the previous unit wrote. Returns the number of adjacent
// read-after-write pairs left (0 for the deployed weights; printed by the runner).
inline int schedule(Program &p, const std::vector<Unit> &u) {
    const size_t n = u.size();
    std::vector<std::vector<int>> deps(n);
    for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < j; ++i)
            if (overlap(u[i].writes, u[j].reads) || overlap(u[i].writes, u[j].writes) || overlap(u[i].reads, u[j].writes))
                deps[j].push_back((int)i);
    std::vector<char> done(n, 0);
    int last = -1, adjacent = 0;
    for (size_t step = 0; step < n; ++step) {
        int pick = -1, fallback = -1;
        for (size_t j = 0; j < n && pick < 0; ++j) {
            if (done[j]) continue;
            bool ready = true;
            for (int d : deps[j]) ready &= done[d] != 0;
            if (!ready) continue;
            if (fallback < 0) fallback = (int)j;
            if (last < 0 || !overlap(u[last].writes, u[j].reads)) pick = (int)j;
        }
        if (pick < 0) { pick = fallback; ++adjacent; }
        done[pick] = 1;
        p.insert(p.end(), u[pick].words.begin(), u[pick].words.end());
        last = pick;
    }
    return adjacent;
}
// Kernel taps[r] (per round, region r = 4 ry + rx, all nine tiles and all 16 channels).
//   reads   the copies (4-plane tap values of region r), Box + 1 (= A) or NG of region r (5 planes)
//   writes  the shared terms (4 planes each, term_planes), POOL + c for every channel c: MOV for r = 0, then AND,
//           so after taps[15] POOL + c = AND over the 16 regions of sign(ACC) = [pooled conv <= 0] = [x = -1]
//   scratch CSE_PART (partial sums, <= 4 planes), CSE_ACC (ACC = A - P or NG + P, 5 planes; |ACC| <= 14)
// The sign is that of a five-plane value whose every intermediate stays in [-14, 12], so five planes are exact.
inline Program region_kernel(const Layout &L, const ChannelPlan (&cp)[16], const CsePlan &plan, int r, int *adjacent) {
    const auto tp = term_planes(plan.terms.size());
    auto src = [&](int id) { return id < 25 ? L.source(r / 4, r % 4, id / 5 - 2, id % 5 - 2) : tp[id - 25]; };
    std::vector<Unit> units;
    auto alu = [&](uint32_t xop, uint32_t op, int c_dst, int rd, int rs, int b, int n, bool three) {
        Unit x;
        if (xop) x.words.push_back(xop);
        x.words.push_back(op);
        x.reads = {{rd, rd + b}, {rs, rs + (n ? n : b)}};
        x.writes = {{three ? c_dst : rd, (three ? c_dst : rd) + b}};
        units.push_back(x);
    };
    for (size_t j = 0; j < plan.terms.size(); ++j) {
        const auto &t = plan.terms[j];
        alu(enc_xop(tp[j], 0, false, true), enc_add(src(t.a), src(t.b), VBITS), tp[j], src(t.a), src(t.b), VBITS, 0, true);
    }
    for (int c = 0; c < 16; ++c) {
        const bool neg = cp[c].negative_minority;
        const int part = CSE_PART[c & 1], acc = CSE_ACC[c & 1], base = (neg ? BOX + 1 : NG) + 6 * r;
        auto op = [&](int rd, int rs) { return neg ? enc_sub(rd, rs, 5) : enc_add(rd, rs, 5); };
        for (size_t g = 0; g < plan.groups[c].size(); ++g) {
            const auto &grp = plan.groups[c][g];
            const bool first = g == 0;
            const int rd = first ? base : acc;
            if (grp.size() == 1) {
                alu(enc_xop(first ? acc : 0, VBITS, true, first), op(rd, src(grp[0])), acc, rd, src(grp[0]), 5, VBITS, first);
                continue;
            }
            int s = 0;
            for (int id : grp) s += plan.size(id);
            const int w = group_width(s);
            alu(enc_xop(part, 0, false, true), enc_add(src(grp[0]), src(grp[1]), w), part, src(grp[0]), src(grp[1]), w, 0, true);
            for (size_t i = 2; i < grp.size(); ++i)
                alu(0, enc_add(part, src(grp[i]), w), part, part, src(grp[i]), w, 0, false);
            alu(enc_xop(first ? acc : 0, w, true, first), op(rd, part), acc, rd, part, 5, w, first);
        }
        Unit x;
        x.words = {r == 0 ? enc_mov(POOL + c, acc + 4, 1) : enc_and(POOL + c, acc + 4, 1)};
        x.reads = {{acc + 4, acc + 5}, {POOL + c, POOL + c + 1}};
        x.writes = {{POOL + c, POOL + c + 1}};
        units.push_back(x);
    }
    Program p{enc_setp()};
    const int adj = schedule(p, units);
    if (adjacent) *adjacent += adj;
    return p;
}

// =====================================================================================================
// CNN, part 3: staging (kernels stage[0..15], one per channel)
// =====================================================================================================
// The recurrence wants the 64 x 64 pooled "mosaic" of a frame (16 channels x 16 x 16 pooled values, channel c in
// block row c % 4, block column c / 4) as a 32 x 32-PE polyphase image: PE (y', x') of the region holds pixels
// (2y' + py, 2x' + px) in four phase planes. Per channel, the pooled 16 x 16 map of every tile is
//   1. decimated in-tile into its four 2 x 2 phases, an 8 x 8 block per phase at an anchored quadrant
//      (the F1 compaction: three masked shift-and-merge stages per axis), giving a 4-plane bundle;
//   2. translated once for all tiles (NEWS hops of the bundle) towards the channel's 8 x 8 block of each
//      frame's staging region S_t;
//   3. deposited under a row-block AND column-block predicate into XST + 4 t (four phase planes of tile t).
// Tiles whose blocks need the same translation are deposited at the same stop of the walk. At 60 x 60 the clamped
// third tile row / column gives two walk "classes" per axis. plan_stage chooses the anchors, the stop order and
// restarts (from the untouched bundle V) so that every block not yet deposited stays inside the array (NEWS
// zero-fills at the edge, so a block pushed out would be lost).
// Compaction masks (F1): stage s in {1,2,4} writes these tile-relative positions.
inline bool comp_dest(int anchor, int stage, int i) {
    int s = 1 << stage, j = anchor ? 15 - i : i;
    for (int k = 0; k < 8; ++k)
        if ((k & s) && 2 * k - (k & (2 * s - 1)) == j)
            return true;
    return false;
}
inline int comp_mask(int dim, int anchor, int stage) { return COMP + 6 * dim + 3 * anchor + stage; }
inline int toward(int dim, int anchor) {
    return dim == 0 ? (anchor ? NEWS_SOUTH : NEWS_NORTH) : (anchor ? NEWS_EAST : NEWS_WEST);
}
inline void compact(Program &p, int bundle, int bits, int dim, int anchor) {
    for (int stage = 0; stage < 3; ++stage) {
        int moved = hop(p, bundle, bits, toward(dim, anchor), 1 << stage);
        p.push_back(enc_movp(comp_mask(dim, anchor, stage)));
        p.push_back(enc_mov(bundle, moved, bits));
        p.push_back(enc_setp());
    }
}
// Row-block / column-block deposit masks: one per distinct 8-PE block start.
struct Masks {
    std::vector<int> row_starts, col_starts;
    Masks() {
        std::set<int> rs, cs;
        for (int t = 0; t < TILES; ++t)
            for (int b = 0; b < 4; ++b) {
                rs.insert(stage_y(t) + 8 * b);
                cs.insert(stage_x(t) + 8 * b);
            }
        row_starts.assign(rs.begin(), rs.end());
        col_starts.assign(cs.begin(), cs.end());
        if (row_starts.size() > 12 || col_starts.size() > 12) throw std::runtime_error("m1: too many block masks");
    }
    int row(int start) const { return ROWM + int(std::find(row_starts.begin(), row_starts.end(), start) - row_starts.begin()); }
    int col(int start) const { return COLM + int(std::find(col_starts.begin(), col_starts.end(), start) - col_starts.begin()); }
};
struct Stop { int dy, dx; std::vector<int> tiles; bool restart = false; };
struct StagePlan {
    int ay = 0, ax = 0;
    std::vector<Stop> stops;   // in walk order
    int cycles = 0;            // model estimate (compaction + walk + deposits)
};
// Channel c's mosaic block: rows 16 (c % 4) .. -> polyphase block row c % 4, column c / 4.
inline int block_y(int c) { return c % 4; }
inline int block_x(int c) { return c / 4; }
// Cost model of a leg: one NEWS macro of 4 planes per hop (only used to compare walks).
inline int leg_cycles(int dy, int dx) {
    return std::abs(dy) * 4 + std::abs(dx) * news_cycles(dx > 0 ? NEWS_EAST : NEWS_WEST, 4);
}
inline bool block_inside(int y, int x) { return y >= 0 && y + 8 <= W && x >= 0 && x + 8 <= W; }
inline StagePlan plan_stage(int c, const std::vector<int> &tiles) {
    StagePlan best;
    best.cycles = 1 << 30;
    for (int ay = 0; ay < 2; ++ay)
        for (int ax = 0; ax < 2; ++ax) {
            std::map<std::pair<int, int>, std::vector<int>> by;
            for (int t : tiles) {
                int dy = stage_y(t) + 8 * block_y(c) - (tile_y(t) + 8 * ay);
                int dx = stage_x(t) + 8 * block_x(c) - (tile_x(t) + 8 * ax);
                by[{dy, dx}].push_back(t);
            }
            std::vector<Stop> stops;
            for (auto &kv : by) stops.push_back({kv.first.first, kv.first.second, kv.second});
            std::vector<int> order(stops.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
            const int compaction = 30 + (ax ? 52 : 70);   // model: rows; columns east (52) or west (70, WEST = bits + 2)
            const int n = (int)stops.size();
            do {
                // restart bit i: stop order[i] starts a new walk from the untouched bundle V.
                for (int restart = 0; restart < (1 << n); restart += 2) {
                    int y = 0, x = 0, cost = compaction;
                    bool ok = true;
                    for (int i = 0; i < n && ok; ++i) {
                        if (restart >> i & 1) { y = 0; x = 0; }
                        // tiles deposited from here to the end of this walk segment must stay inside
                        std::vector<int> pending;
                        for (int j = i; j < n && (j == i || !(restart >> j & 1)); ++j)
                            for (int t : stops[order[j]].tiles) pending.push_back(t);
                        auto inside = [&]() {
                            for (int t : pending)
                                if (!block_inside(tile_y(t) + 8 * ay + y, tile_x(t) + 8 * ax + x)) return false;
                            return true;
                        };
                        const Stop &s = stops[order[i]];
                        cost += leg_cycles(s.dy - y, s.dx - x) + 1;
                        while (y != s.dy && ok) { y += s.dy > y ? 1 : -1; ok = inside(); }
                        while (x != s.dx && ok) { x += s.dx > x ? 1 : -1; ok = inside(); }
                        cost += 6 * (int)s.tiles.size();
                    }
                    if (ok && cost < best.cycles) {
                        best.cycles = cost;
                        best.ay = ay;
                        best.ax = ax;
                        best.stops.clear();
                        for (int i = 0; i < n; ++i) {
                            best.stops.push_back(stops[order[i]]);
                            best.stops.back().restart = (restart >> i) & 1;
                        }
                    }
                }
            } while (std::next_permutation(order.begin(), order.end()));
        }
    if (best.stops.empty()) throw std::runtime_error("m1: no valid staging walk for channel " + std::to_string(c));
    return best;
}
// Kernel stage[c] (per round).
//   reads   POOL + c; the compaction masks COMP.., the deposit masks ROWM.. / COLM..
//   writes  the channel's 8 x 8 block of XST + 4 t (phase q = py + 2 px in plane XST + 4 t + q) for every tile t
//   scratch U (2 planes), V (4 planes: the compacted bundle), T1 / T2 (4 planes each: translation ping-pong)
inline void stage(Program &p, const Masks &M, const StagePlan &sp, int c) {
    const int ay = sp.ay, ax = sp.ax;
    // Rows: U + py (py = phase of the row), the phase off the anchor's parity pre-shifted one hop.
    if (ay == 0) {
        p.push_back(enc_mov(U, POOL + c, 1));
        p.push_back(enc_news(U + 1, POOL + c, NEWS_NORTH, 1));
    } else {
        p.push_back(enc_mov(U + 1, POOL + c, 1));
        p.push_back(enc_news(U, POOL + c, NEWS_SOUTH, 1));
    }
    compact(p, U, 2, 0, ay);
    // Columns: V + 2 px + py.
    if (ax == 0) {
        p.push_back(enc_mov(V, U, 2));
        p.push_back(enc_news(V + 2, U, NEWS_WEST, 2));
    } else {
        p.push_back(enc_mov(V + 2, U, 2));
        p.push_back(enc_news(V, U, NEWS_EAST, 2));
    }
    compact(p, V, 4, 1, ax);
    // Walk: translate the bundle and deposit each tile's block into its staging planes.
    int cur = V, y = 0, x = 0;
    for (const Stop &s : sp.stops) {
        if (s.restart) { cur = V; y = 0; x = 0; }
        cur = hop(p, cur, 4, s.dy > y ? NEWS_SOUTH : NEWS_NORTH, std::abs(s.dy - y));
        cur = hop(p, cur, 4, s.dx > x ? NEWS_EAST : NEWS_WEST, std::abs(s.dx - x));
        y = s.dy;
        x = s.dx;
        for (int t : s.tiles) {
            p.push_back(enc_movp(M.row(stage_y(t) + 8 * block_y(c))));
            p.push_back(enc_andp(M.col(stage_x(t) + 8 * block_x(c))));
            p.push_back(enc_mov(XST + 4 * t, cur, 4));
        }
        p.push_back(enc_setp());
    }
}
// Kernel move[t] (per frame): the staged x of the frame in tile t to the region R.
//   reads XST + 4 t (4 phase planes); writes PX + 4 .. PX + 7 (the sign planes of x); scratch T1 / T2.
// Outside the staged 32 x 32 image the staging planes are zero (prepare zeroes them), so x is zero outside R.
inline Program move_to_region(int t) {
    Program p{enc_setp()};
    const int dy = RY - stage_y(t), dx = RX - stage_x(t);
    if (!dy && !dx) {
        p.push_back(enc_mov(PX + 4, XST + 4 * t, 4));
        return p;
    }
    int cur = XST + 4 * t;
    cur = hop(p, cur, 4, dy > 0 ? NEWS_SOUTH : NEWS_NORTH, std::abs(dy), dx ? -1 : PX + 4);
    hop(p, cur, 4, dx > 0 ? NEWS_EAST : NEWS_WEST, std::abs(dx), PX + 4);
    return p;
}

// =====================================================================================================
// Recurrence on the 32 x 32 region R (the F1 kernels of examples/pixelrnn/kernels.hpp, XOP variant)
// =====================================================================================================
// Logical mosaic pixel (2y'+py, 2x'+px) lives at PE (RY+y', RX+x'), phase q = py + 2 px. x and h are +-1 inside
// R and 0 outside, so with n the sign plane (v = 1 - 2n inside the image) a 5 x 5 convolution is
//   conv = sum w v = K - 2 (Q+ - Q-),   Q+- = number of set sign planes among the taps with weight +-1,
// with K = the sum of the weights over the taps inside the 64 x 64 image (k_value; loaded once as constant planes).
// Q+ and Q- are popcounts of one-plane inputs.
inline bool in_region(int y, int x) { return y >= RY && y < RY + 32 && x >= RX && x < RX + 32; }
constexpr int OFFSET[8][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
inline int copy_plane(int s, int ty, int tx) {
    int oy = ty < 0 ? -1 : ty >= 2 ? 1 : 0, ox = tx < 0 ? -1 : tx >= 2 ? 1 : 0;
    int q = (ty - 2 * oy) + 2 * (tx - 2 * ox);
    if (!oy && !ox)
        return (s ? PH : PX) + 4 + q;
    for (int b = 0; b < 8; ++b)
        if (OFFSET[b][0] == oy && OFFSET[b][1] == ox)
            return RCOPIES + 32 * s + 4 * b + q;
    throw std::runtime_error("m1: copy offset");
}
// Kernel copies (per frame): the 8 neighbour-offset copies of the sign planes of x and h.
//   reads PX + 4.., PH + 4.. (4 phase planes each); writes RCOPIES: x then h, offset b = OFFSET[b], 4 phases.
inline Program recurrent_copies() {
    Program p{enc_setp()};
    for (int s = 0; s < 2; ++s) {
        int b1 = (s ? PH : PX) + 4, blocks = RCOPIES + 32 * s;
        auto block = [&](int b) { return blocks + 4 * b; };
        p.push_back(enc_news(block(0), b1, NEWS_WEST, 4));
        p.push_back(enc_news(block(1), b1, NEWS_EAST, 4));
        p.push_back(enc_news(block(2), b1, NEWS_NORTH, 4));
        p.push_back(enc_news(block(3), b1, NEWS_SOUTH, 4));
        p.push_back(enc_news(block(4), block(0), NEWS_NORTH, 4));
        p.push_back(enc_news(block(5), block(1), NEWS_NORTH, 4));
        p.push_back(enc_news(block(6), block(0), NEWS_SOUTH, 4));
        p.push_back(enc_news(block(7), block(1), NEWS_SOUTH, 4));
    }
    // No AND with REGION: x and h are zero outside R (x is moved in from zeroed staging planes, h is updated
    // with gate signs written only inside R), so every copy that lands inside R is already correctly padded.
    return p;
}
inline int bit_length(size_t v) {
    int w = 0;
    while (v >> w) ++w;
    return w;
}
// Q (w planes) = number of set planes among `in` (one-plane inputs), three at a time: a full adder (sum, carry)
// into L (two planes; the first chunk goes straight into Q) with T as its temporary, then Q += L zero-extended.
inline void popcount_xop(Program &p, const std::vector<int> &in, int q, int w, int l, int t) {
    bool first = true;
    for (size_t i = 0; i < in.size(); first = false) {
        const size_t m = std::min<size_t>(3, in.size() - i);
        const int a = in[i], b = m > 1 ? in[i + 1] : -1, c = m > 2 ? in[i + 2] : -1;
        i += m;
        if (m == 1) {
            p.push_back(enc_xop(0, 1, false, false));
            p.push_back(first ? enc_mov(q, a, w) : enc_add(q, a, w));
            continue;
        }
        const int s = first ? q : l;
        p.push_back(enc_xop(s, 0, false, true));     p.push_back(enc_xor(a, b, 1));
        p.push_back(enc_xop(s + 1, 0, false, true)); p.push_back(enc_and(a, b, 1));
        if (m == 3) {
            p.push_back(enc_xop(t, 0, false, true)); p.push_back(enc_and(s, c, 1));
            p.push_back(enc_xor(s, c, 1));
            p.push_back(enc_or(s + 1, t, 1));
        }
        if (!first) {
            p.push_back(enc_xop(0, 2, false, false));
            p.push_back(enc_add(q, l, w));
        } else if (w > 2)
            p.push_back(enc_movi(q + 2, 0, w - 2));
    }
}
// Kernel conv[index - 16] (per frame; conv18_19 = conv[2] + conv[3] only for frame 15).
//   reads the copies, the centre sign planes and K_BASE[c] (7 bits x 4 phases); writes RACC (7 bits x 4 phases):
//   conv16 / conv18 start RACC from K, conv17 / conv19 add to it, so RACC = conv16 + conv17 (or conv18 + conv19).
//   scratch RQ: Q (count, <= 5 planes), L2 (2), T (1); RSHARED: the shared chunks (2 planes each).
// Recurrent convolution `index` (16..19): conv = K - 2 sum_t w_t n_t on the four phases (x for 16/18, h for 17/19).
// Per phase the one-plane inputs of each weight sign are counted into Q (popcount_xop). M1 addition: triples of
// planes that occur in two or more of the eight (phase, sign) input sets are summed once per frame into a two-plane
// chunk (one full adder) and added where they occur (greedy, deterministic); the rest is counted as before.
constexpr int RSHARED = RQ + 8;                        // shared chunks, two planes each
inline Program recurrent_convolution(int index, const std::vector<int8_t> &weights) {
    const int c = index - 16, s = c % 2;
    const int Q = RQ, L2 = RQ + 5, T = RQ + 7;
    Program p{enc_setp()};
    std::vector<int> in[4][2];
    for (int q = 0; q < 4; ++q)
        for (int ky = 0; ky < 5; ++ky)
            for (int kx = 0; kx < 5; ++kx)
                in[q][weights.at(400 + 25 * c + 5 * ky + kx) < 0].push_back(
                    copy_plane(s, (q & 1) + ky - 2, (q >> 1) + kx - 2));
    // Greedy shared triples.
    std::vector<std::array<int, 3>> shared;
    std::vector<int> chunks[4][2];   // shared chunk indices used by each set
    for (;;) {
        std::map<std::array<int, 3>, int> count;
        for (auto &qs : in)
            for (auto &v : qs) {
                std::vector<int> u(v);
                std::sort(u.begin(), u.end());
                for (size_t i = 0; i < u.size(); ++i)
                    for (size_t j = i + 1; j < u.size(); ++j)
                        for (size_t k = j + 1; k < u.size(); ++k) ++count[{u[i], u[j], u[k]}];
            }
        std::array<int, 3> best{};
        int top = 1;
        for (auto &kv : count)
            if (kv.second > top) { top = kv.second; best = kv.first; }
        if (top < 2) break;
        const int id = (int)shared.size();
        shared.push_back(best);
        for (int q = 0; q < 4; ++q)
            for (int sg = 0; sg < 2; ++sg) {
                auto &v = in[q][sg];
                if (std::count_if(v.begin(), v.end(), [&](int x) { return x == best[0] || x == best[1] || x == best[2]; }) == 3) {
                    v.erase(std::remove_if(v.begin(), v.end(), [&](int x) { return x == best[0] || x == best[1] || x == best[2]; }), v.end());
                    chunks[q][sg].push_back(id);
                }
            }
    }
    if (RSHARED + 2 * (int)shared.size() > COPY + 64 * VBITS) throw std::runtime_error("m1: shared recurrent chunks");
    for (size_t i = 0; i < shared.size(); ++i) {   // one full adder per shared triple
        const int a = shared[i][0], b = shared[i][1], cc = shared[i][2], sm = RSHARED + 2 * (int)i;
        p.push_back(enc_xop(sm, 0, false, true));     p.push_back(enc_xor(a, b, 1));
        p.push_back(enc_xop(sm + 1, 0, false, true)); p.push_back(enc_and(a, b, 1));
        p.push_back(enc_xop(T, 0, false, true));      p.push_back(enc_and(sm, cc, 1));
        p.push_back(enc_xor(sm, cc, 1));
        p.push_back(enc_or(sm + 1, T, 1));
    }
    for (int q = 0; q < 4; ++q) {
        const int acc = RACC + 7 * q, k = K_BASE[c] + 7 * q;
        bool from_k = s == 0;
        if (!from_k)
            p.push_back(enc_add(acc, k, 7));
        for (int neg = 0; neg < 2; ++neg) {
            const size_t n = in[q][neg].size() + 3 * chunks[q][neg].size();
            if (!n)
                continue;
            const int w = bit_length(n);
            bool first = true;
            for (int id : chunks[q][neg]) {   // Q (+)= zext(shared chunk)
                p.push_back(enc_xop(0, 2, false, false));
                p.push_back(first ? enc_mov(Q, RSHARED + 2 * id, w) : enc_add(Q, RSHARED + 2 * id, w));
                first = false;
            }
            if (!in[q][neg].empty()) {
                if (first)
                    popcount_xop(p, in[q][neg], Q, w, L2, T);
                else {   // continue counting into Q: every chunk of the rest is added
                    std::vector<int> rest = in[q][neg];
                    for (size_t i = 0; i < rest.size();) {
                        const size_t m = std::min<size_t>(3, rest.size() - i);
                        const int a = rest[i], b = m > 1 ? rest[i + 1] : -1, cc = m > 2 ? rest[i + 2] : -1;
                        i += m;
                        if (m == 1) {
                            p.push_back(enc_xop(0, 1, false, false));
                            p.push_back(enc_add(Q, a, w));
                            continue;
                        }
                        p.push_back(enc_xop(L2, 0, false, true));     p.push_back(enc_xor(a, b, 1));
                        p.push_back(enc_xop(L2 + 1, 0, false, true)); p.push_back(enc_and(a, b, 1));
                        if (m == 3) {
                            p.push_back(enc_xop(T, 0, false, true)); p.push_back(enc_and(L2, cc, 1));
                            p.push_back(enc_xor(L2, cc, 1));
                            p.push_back(enc_or(L2 + 1, T, 1));
                        }
                        p.push_back(enc_xop(0, 2, false, false));
                        p.push_back(enc_add(Q, L2, w));
                    }
                }
            }
            p.push_back(enc_xop(from_k ? acc + 1 : 0, w, false, from_k));
            const int rd = from_k ? k + 1 : acc + 1;
            p.push_back(neg ? enc_add(rd, Q, 6) : enc_sub(rd, Q, 6));
            if (from_k)
                p.push_back(enc_mov(acc, k, 1));
            from_k = false;
        }
    }
    return p;
}
// K of recurrent convolution 16 + c at PE (y, x), phase q: the sum of the weights whose tap lies inside the image.
inline int k_value(int c, const std::vector<int8_t> &weights, int y, int x, int q) {
    if (!in_region(y, x))
        return 0;
    int Y = 2 * (y - RY) + (q & 1), X = 2 * (x - RX) + (q >> 1), k = 0;
    for (int ky = 0; ky < 5; ++ky)
        for (int kx = 0; kx < 5; ++kx) {
            int sy = Y + ky - 2, sx = X + kx - 2;
            if (sy >= 0 && sy < 64 && sx >= 0 && sx < 64)
                k += weights.at(400 + 25 * c + 5 * ky + kx);
        }
    return k;
}

// =====================================================================================================
// Host-side constant planes (loaded once, untimed, by pixelrnn_m1.cpp)
// =====================================================================================================
// Bit of constant mask plane `plane` at PE (y, x): REGION, the four tile-edge masks, the 12 compaction masks and
// the row / column block masks.
inline bool mask_bit(const Masks &M, int plane, int y, int x) {
    const int ty = ((y - OY) % TILE + TILE) % TILE, tx = ((x - OX) % TILE + TILE) % TILE;
    if (plane == REGION) return in_region(y, x);
    if (plane == NTOP) return ty != 0;
    if (plane == NBOTTOM) return ty != TILE - 1;
    if (plane == NLEFT) return tx != 0;
    if (plane == NRIGHT) return tx != TILE - 1;
    if (plane >= COMP && plane < COMP + 12) {
        int m = plane - COMP, dim = m / 6, anchor = (m / 3) % 2, st = m % 3;
        return comp_dest(anchor, st, dim ? tx : ty);
    }
    if (plane >= ROWM && plane < ROWM + (int)M.row_starts.size()) {
        int s = M.row_starts[plane - ROWM];
        return y >= s && y < s + 8;
    }
    if (plane >= COLM && plane < COLM + (int)M.col_starts.size()) {
        int s = M.col_starts[plane - COLM];
        return x >= s && x < s + 8;
    }
    return false;
}

// =====================================================================================================
// The kernel set (all programs the runner installs; each starts with SETP, predicate all ones)
// =====================================================================================================
struct Kernels {
    Layout L;
    Masks M;
    ChannelPlan cplan[16];
    StagePlan splan[16];
    std::array<std::vector<int>, ROUNDS> round_tiles;   // tile of each frame of the round, in frame order
    CsePlan cse;
    int adjacent_raw = 0;   // tap-kernel macros that read what the previous macro wrote (after scheduling)
    Program reset;          // x = h = +1 inside R, 0 outside (start of each sequence)
    Program ldg[4];         // LDG of input packet p (pixel row 4 y + p of each PE: regions 4p..4p+3) to INPUT + 8 p
    Program prep;           // prepare: copies, Box, A, NG; zeroes the staging planes
    Program taps[16];       // taps[r]: region r of all 16 channels -> POOL
    Program stages[16];     // stages[c]: channel c -> XST
    Program move[TILES];    // move[t]: staged x of tile t -> PX sign planes in R
    Program copies, conv[4];
    Program gate;           // PGATE = sign(conv16 + conv17), inside R only
    Program update;         // h <- h * gate (XOR of the sign planes)
    Program save;           // frame 15: POUT = conv18 + conv19, inside R only
    Program stg_out[4];     // STG of output phase q (7 bits; capture bit 7 = 0)
    Program init_zero;      // once at initialisation: PGATE = POUT = 0 everywhere
    int tile_of(int f) const {   // frame f -> its tile in its round
        return f < (int)round_tiles[0].size() ? round_tiles[0][f] : round_tiles[1][f - round_tiles[0].size()];
    }
    explicit Kernels(const std::vector<int8_t> &weights) {
        // Round 0: frames 0..6 in the seven tiles with the cheapest move to R; round 1: frames 7..15 in all nine.
        // The smaller round first: the array waits for the CPU to pack round 0, while round 1 is packed and
        // loaded during round 0.
        std::vector<int> all(TILES);
        for (int t = 0; t < TILES; ++t) all[t] = t;
        round_tiles[1] = all;
        std::vector<std::pair<int, int>> cost;
        for (int t = 0; t < TILES; ++t)
            cost.push_back({leg_cycles(RY - stage_y(t), RX - stage_x(t)), t});
        std::sort(cost.begin(), cost.end());
        for (int i = 0; i < FRAMES - TILES; ++i) round_tiles[0].push_back(cost[i].second);
        std::sort(round_tiles[0].begin(), round_tiles[0].end());
        reset = {enc_setp(), enc_sext(PX, REGION, 4), enc_movi(PX + 4, 0, 4), enc_sext(PH, REGION, 4),
                 enc_movi(PH + 4, 0, 4)};
        for (int p = 0; p < 4; ++p) {
            ldg[p] = {enc_setp()};
            for (int b = 0; b < 8; ++b) ldg[p].push_back(enc_ldg(INPUT + 8 * p + b, b));
        }
        prep = prepare(L);
        for (int c = 0; c < 16; ++c) {
            cplan[c] = plan_channel(weights, c);
            splan[c] = plan_stage(c, all);
            stages[c] = {enc_setp()};
            stage(stages[c], M, splan[c], c);
        }
        cse = plan_cse(cplan);
        for (int r = 0; r < 16; ++r) taps[r] = region_kernel(L, cplan, cse, r, &adjacent_raw);
        for (int t = 0; t < TILES; ++t) move[t] = move_to_region(t);
        copies = recurrent_copies();
        for (int c = 0; c < 4; ++c) conv[c] = recurrent_convolution(16 + c, weights);
        // Gate signs and the output are written only inside R (outside, ACC is not zero any more); PGATE and POUT
        // are zeroed once at initialisation (init_zero), so h and the output stay zero outside R.
        gate = {enc_setp(), enc_movp(REGION)};
        repeat(gate, 4, 1, 7, enc_mov(PGATE, RACC + 6, 1));
        gate.push_back(enc_setp());
        update = {enc_setp(), enc_xor(PH + 4, PGATE, 4)};
        save = {enc_setp(), enc_movp(REGION), enc_mov(POUT, RACC, 28), enc_setp()};
        init_zero = {enc_setp(), enc_movi(PGATE, 0, 4), enc_movi(POUT, 0, 28)};
        for (int q = 0; q < 4; ++q) {
            stg_out[q] = {enc_setp()};
            for (int b = 0; b < 7; ++b) stg_out[q].push_back(enc_stg(POUT + 7 * q + b, b));
            stg_out[q].push_back(enc_stg(ZERO, 7));
        }
    }
};
}  // namespace m1
