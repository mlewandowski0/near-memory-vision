#pragma once
// Bit-sliced arithmetic of the PixelRNN A53 baseline (used by pixelrnn_opt.hpp; read that first): one bit per lane,
// 64 lanes per uint64_t (one 64-pixel image row) or 128 per NEON / SSE register (two rows). A B-bit number per lane
// is held as B words, bit plane j in word j (least significant first); every operation below is a fixed sequence
// of AND / OR / XOR / NOT on those words, the same for every lane.
//
// count<N, B>(in, out): the population count of N one-bit planes, lane by lane, as B bit planes (LSB first),
// with a carry-save tree of full adders (5 bitwise ops) and half adders (2). The tree is planned at compile time
// (Wallace order: inputs of each weight are consumed first-in first-out, carries go to the next weight), and its
// straight-line code works in place in the caller's array, so after inlining every operand is a register.
//
// Why the count is exact. Give every bit in the tree its weight 2^b. A full adder replaces three bits x, y, z of
// weight 2^b by sum = x ^ y ^ z (weight 2^b) and carry = majority(x, y, z) (weight 2^(b+1)); since
// x + y + z = sum + 2 carry for every combination of bits, it leaves the weighted total of all bits unchanged, and so
// does a half adder (x + y = (x ^ y) + 2 (x & y)). The tree starts with N bits of weight 1 (total = the count) and
// stops when each weight 2^b, b < B, has at most one bit left: that bit is binary digit b of the total. A carry out
// of the top weight would add 2^B to the total, which N <= 2^B - 1 rules out, so those carries are zero and are not
// computed (FULL_SUM, HALF_SUM). The same identities make less / sub / add below exact ripple-carry arithmetic.
#include <cstdint>
#include <cstring>

namespace bitslice {

typedef uint64_t u64x2 __attribute__((vector_size(16)));

// Word<W>: loads, stores and lane access for the two word types (R = image rows per word).
template<class W> struct Word;
template<> struct Word<uint64_t> {
    static constexpr int R = 1;   // image rows per word
    static uint64_t load(const uint64_t* p) { return *p; }
    static void store(uint64_t* p, uint64_t v) { *p = v; }
    static uint64_t ones() { return ~uint64_t(0); }
    static uint64_t lane(uint64_t v, int) { return v; }
    static uint64_t fold(uint64_t v) { return v; }   // OR of the rows
};
template<> struct Word<u64x2> {
    static constexpr int R = 2;
    static u64x2 load(const uint64_t* p) { u64x2 v; std::memcpy(&v, p, 16); return v; }
    static void store(uint64_t* p, u64x2 v) { std::memcpy(p, &v, 16); }
    static u64x2 ones() { return u64x2{~uint64_t(0), ~uint64_t(0)}; }
    static uint64_t lane(u64x2 v, int i) { return v[i]; }
    static uint64_t fold(u64x2 v) { return v[0] | v[1]; }
};

// The plan: full adder on slots a, b, c (sum -> a, carry -> b) or half adder on a, b; at the top weight the sum only.
enum : uint8_t { FULL, HALF, FULL_SUM, HALF_SUM };
struct Adder { uint8_t a, b, c, kind; };
template<int N, int B> struct Plan { Adder op[N + B]; int ops = 0; uint8_t out[B]; };

template<int N, int B> constexpr Plan<N, B> make_plan() {
    static_assert(N >= 1 && N < 255 && (N >> B) == 0, "count<N, B>: N must fit in B bits");
    Plan<N, B> p{};
    uint8_t q[B + 1][2 * N + 2]{};
    int head[B + 1]{}, tail[B + 1]{};
    for (int i = 0; i < N; ++i) q[0][tail[0]++] = uint8_t(i);
    for (int b = 0; b < B; ++b) {
        while (tail[b] - head[b] >= 3) {
            const uint8_t x = q[b][head[b]++], y = q[b][head[b]++], z = q[b][head[b]++];
            p.op[p.ops++] = Adder{x, y, z, uint8_t(b + 1 < B ? FULL : FULL_SUM)};
            q[b][tail[b]++] = x;
            if (b + 1 < B) q[b + 1][tail[b + 1]++] = y;
        }
        if (tail[b] - head[b] == 2) {
            const uint8_t x = q[b][head[b]++], y = q[b][head[b]++];
            p.op[p.ops++] = Adder{x, y, 0, uint8_t(b + 1 < B ? HALF : HALF_SUM)};
            q[b][tail[b]++] = x;
            if (b + 1 < B) q[b + 1][tail[b + 1]++] = y;
        }
        p.out[b] = tail[b] > head[b] ? q[b][head[b]] : 0xFF;
    }
    return p;
}

// s[0 .. N): the input planes (overwritten); out[0 .. B): the count's bit planes.
template<int N, int B, class W> inline __attribute__((always_inline)) void count(W* s, W* out) {
    static constexpr Plan<N, B> P = make_plan<N, B>();
#pragma GCC unroll 255
    for (int k = 0; k < P.ops; ++k) {
        const Adder f = P.op[k];
        const W x = s[f.a], y = s[f.b];
        if (f.kind == HALF) { s[f.a] = x ^ y; s[f.b] = x & y; }
        else if (f.kind == HALF_SUM) { s[f.a] = x ^ y; }
        else if (f.kind == FULL_SUM) { s[f.a] = x ^ y ^ s[f.c]; }
        else {
            const W z = s[f.c], u = x ^ y;
            s[f.a] = u ^ z; s[f.b] = (x & y) | (u & z);
        }
    }
#pragma GCC unroll 8
    for (int b = 0; b < B; ++b) out[b] = P.out[b] == 0xFF ? W{} : s[P.out[b]];
}

// a < b for B-bit unsigned bit-sliced numbers (the borrow out of a - b).
template<int B, class W> inline W less(const W* a, const W* b) {
    W br = b[0] & ~a[0];
#pragma GCC unroll 8
    for (int j = 1; j < B; ++j) { const W x = a[j] ^ b[j]; br = (b[j] & ~a[j]) | (br & ~x); }
    return br;
}
// d = a - b (B bits; the caller guarantees a >= b).
template<int B, class W> inline void sub(const W* a, const W* b, W* d) {
    W br{};
#pragma GCC unroll 8
    for (int j = 0; j < B; ++j) { const W x = a[j] ^ b[j]; d[j] = x ^ br; br = (b[j] & ~a[j]) | (br & ~x); }
}
// s = a + b (B-bit operands, B + 1-bit sum).
template<int B, class W> inline void add(const W* a, const W* b, W* s) {
    W c{};
#pragma GCC unroll 8
    for (int j = 0; j < B; ++j) { const W x = a[j] ^ b[j]; s[j] = x ^ c; c = (a[j] & b[j]) | (x & c); }
    s[B] = c;
}

// Lane x of the result is lane x + s of r, zero where x + s is outside 0..63 (a horizontal image shift by s with
// zero fill).
inline uint64_t shift(uint64_t r, int s) { return s >= 0 ? r >> s : r << -s; }

// spread()[b]: byte i = bit i of b (bit-plane to byte unpacking).
inline const uint64_t* spread() {
    static const struct T { uint64_t v[256]; T() { for (int b = 0; b < 256; ++b) { v[b] = 0; for (int i = 0; i < 8; ++i) v[b] |= uint64_t((b >> i) & 1) << (8 * i); } } } t;
    return t.v;
}
// Lane values of the B planes p[0..B) (one 64-lane row each) as bytes.
template<int B> inline void unpack_row(const uint64_t* p, uint8_t* dst) {
    const uint64_t* s = spread();
    for (int g = 0; g < 8; ++g) {
        uint64_t acc = 0;
        for (int j = 0; j < B; ++j) acc |= s[(p[j] >> (8 * g)) & 255] << j;
        std::memcpy(dst + 8 * g, &acc, 8);
    }
}

}  // namespace bitslice
