#pragma once
// Host input pack and output unpack of the M1 PixelRNN runner (pixelrnn_m1.cpp).
//
// pack: one 64 x 64 float frame -> 64 rows x 16 bytes of 2-bit sign codes, row y at dst + y * pitch:
// code(v) = 3 if v < 0, 1 if v > 0, else 0 (so -0.0 -> 0); byte c of a row holds pixels 4c..4c+3 with
// code(x) at bits 2 (x % 4). Returns false when any value is non-finite (the bytes are then unspecified),
// so a caller can finish its device protocol before reporting the error. Each row is one 16-byte store.
// aarch64 (__ARM_NEON): the NEON body of cereals-io-boost examples/utilization/hardware/pixelrnn_iob_pack.hpp
// (vld4q de-interleave, compare masks, VSLI byte assembly, running max for the finite test); elsewhere the
// scalar loop. M1_PACK_SCALAR forces the scalar loop.
//
// unpack: the four 32 x 32 output phases (7-bit two's complement in byte lanes) to the int8 64 x 64 image;
// NEON on aarch64 (shift-left-1 / arithmetic-shift-right-1 sign extension, zip interleave of the phases).
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if defined(__ARM_NEON) && !defined(M1_PACK_SCALAR)
#include <arm_neon.h>
#define M1_PACK_NEON 1
#endif

namespace m1_pack {
inline bool frame_scalar(const float *src, uint8_t *dst, size_t pitch) {
    bool finite = true;
    for (int y = 0; y < 64; ++y, src += 64, dst += pitch) {
        uint64_t row[2] = {0, 0};
        for (int c = 0; c < 16; ++c) {
            unsigned byte = 0;
            for (int k = 0; k < 4; ++k) {
                const float v = src[4 * c + k];
                finite &= std::isfinite(v);
                byte |= (v < 0 ? 3u : v > 0 ? 1u : 0u) << (2 * k);
            }
            row[c >> 3] |= uint64_t(byte) << (8 * (c & 7));
        }
        std::memcpy(dst, row, 16);
    }
    return finite;
}
#ifdef M1_PACK_NEON
inline uint32x4_t bytes4_neon(const float *src, uint32x4_t (&top)[4]) {
    const float32x4x4_t v = vld4q_f32(src);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    uint32x4_t code[4];
    for (int k = 0; k < 4; ++k) {
        code[k] = vsubq_u32(vcltq_f32(v.val[k], zero), vcgtq_f32(v.val[k], zero));
        top[k] = vmaxq_u32(top[k], vshlq_n_u32(vreinterpretq_u32_f32(v.val[k]), 1));
    }
    uint32x4_t b = vsliq_n_u32(code[2], code[3], 2);
    b = vsliq_n_u32(code[1], b, 2);
    return vsliq_n_u32(code[0], b, 2);
}
inline bool frame_neon(const float *src, uint8_t *dst, size_t pitch) {
    uint32x4_t top[4] = {vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0)};
    for (int y = 0; y < 64; ++y, src += 64, dst += pitch) {
        const uint32x4_t b0 = bytes4_neon(src, top), b1 = bytes4_neon(src + 16, top);
        const uint32x4_t b2 = bytes4_neon(src + 32, top), b3 = bytes4_neon(src + 48, top);
        const uint16x8_t lo = vcombine_u16(vmovn_u32(b0), vmovn_u32(b1));
        const uint16x8_t hi = vcombine_u16(vmovn_u32(b2), vmovn_u32(b3));
        vst1q_u8(dst, vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)));
    }
    const uint32x4_t m = vmaxq_u32(vmaxq_u32(top[0], top[1]), vmaxq_u32(top[2], top[3]));
    return vmaxvq_u32(m) < 0xFF000000u;
}
#endif
inline bool frame(const float *src, uint8_t *dst, size_t pitch) {
#ifdef M1_PACK_NEON
    return frame_neon(src, dst, pitch);
#else
    return frame_scalar(src, dst, pitch);
#endif
}
inline const char *implementation() {
#ifdef M1_PACK_NEON
    return "neon";
#else
    return "scalar";
#endif
}

// Output: phase q (py = q & 1, px = q >> 1) is 32 rows x 32 bytes at rx + 1024 q; pixel (2y + py, 2x + px).
inline void unpack_scalar(const uint8_t *rx, int8_t *out) {
    for (int q = 0; q < 4; ++q) {
        const uint8_t *phase = rx + q * 1024;
        const int py = q & 1, px = q >> 1;
        for (int y = 0; y < 32; ++y)
            for (int x = 0; x < 32; ++x) {
                const int raw = phase[32 * y + x] & 0x7F;
                out[(2 * y + py) * 64 + 2 * x + px] = static_cast<int8_t>(raw & 0x40 ? raw - 128 : raw);
            }
    }
}
#ifdef M1_PACK_NEON
inline void unpack_neon(const uint8_t *rx, int8_t *out) {
    for (int py = 0; py < 2; ++py) {
        const uint8_t *p0 = rx + 1024 * py, *p1 = rx + 1024 * (py + 2);   // px = 0, 1
        for (int y = 0; y < 32; ++y) {
            int8_t *row = out + (2 * y + py) * 64;
            for (int h = 0; h < 2; ++h) {
                // sign-extend 7 -> 8 bits: (b << 1) >> 1 arithmetic
                const int8x16_t a = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(vld1q_u8(p0 + 32 * y + 16 * h), 1)), 1);
                const int8x16_t b = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(vld1q_u8(p1 + 32 * y + 16 * h), 1)), 1);
                const int8x16x2_t z = vzipq_s8(a, b);
                vst1q_s8(row + 32 * h, z.val[0]);
                vst1q_s8(row + 32 * h + 16, z.val[1]);
            }
        }
    }
}
#endif
inline void unpack(const uint8_t *rx, int8_t *out) {
#ifdef M1_PACK_NEON
    unpack_neon(rx, out);
#else
    unpack_scalar(rx, out);
#endif
}

// Untimed start-up check of the selected pack / unpack against the scalar loops.
inline void self_test() {
    static float in[4096];
    static uint8_t a[64 * 48], b[64 * 48];
    const float edge[] = {0.0f, -0.0f, 1.0f, -1.0f, FLT_MIN, -FLT_MIN, FLT_MAX, -FLT_MAX,
                          1e-45f, -1e-45f, 0.25f, -0.25f, 3.0e38f, -3.0e38f, 1e-38f, -1e-38f};
    for (int i = 0; i < 4096; ++i) in[i] = edge[(i + i / 64) % 16];
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1)
            for (int i = 0; i < 4096; ++i) in[i] = float((i * 37) % 255 - 127) * 0.5f;
        std::memset(a, 0x5a, sizeof a);
        std::memset(b, 0x5a, sizeof b);
        if (!frame(in, a + 16, 48) || !frame_scalar(in, b + 16, 48) || std::memcmp(a, b, sizeof a))
            throw std::runtime_error("m1_pack self-test: pack differs from the scalar reference");
    }
    const float bad[] = {INFINITY, -INFINITY, NAN};
    const int where[] = {0, 1, 2, 3, 17, 63, 64, 2050, 4095};
    for (int pos : where)
        for (float v : bad) {
            in[pos] = v;
            if (frame(in, a, 48) || frame_scalar(in, b, 48))
                throw std::runtime_error("m1_pack self-test: non-finite value not detected");
            in[pos] = 0.5f;
        }
    static uint8_t rx[4096];
    static int8_t o1[4096], o2[4096];
    for (int i = 0; i < 4096; ++i) rx[i] = uint8_t((i * 53 + 7) & 0x7F);
    unpack(rx, o1);
    unpack_scalar(rx, o2);
    if (std::memcmp(o1, o2, sizeof o1))
        throw std::runtime_error("m1_pack self-test: unpack differs from the scalar reference");
}
}  // namespace m1_pack
