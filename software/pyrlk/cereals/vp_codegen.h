// vp_codegen.h — the virtual-patching code-generation helpers lkpyr uses: the region geometry (Lay), the all-regions
// REPEAT (repV), the single-region shift (vshift_one), the per-PE signed multiply of the deployed kernels (mul_pe) and
// the readback frame count.  Copied from cereals-io-boost hardware/fpga/sw/onchip_common/vp_codegen.h (array side PEW
// from driver.h); the helpers of that file that lkpyr does not call (vshift, shift2d, the *_hops chains, the box3
// matcher, the medians and means, ldg_kernel / stg_kernel, repV_2 / repV_n / repV_imm) were removed on 25 Oct 2026
// with every emitted word unchanged.  REPEAT carry-op rule: a SETP filler ends every body that ends in a carry op.
#pragma once
#include "driver.h"
#include "encoding.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace vp {
using namespace cereals;

constexpr int PEW = (int)PE_SIZE;           // array side: 48 (CEREALS_PPA=8) or 60 (CEREALS_PPA=10)

struct Lay {                       // geometry + region size
  int R, V, N, RS;
  Lay(int r, int rs) : R(r), V(r * r), N(PEW * r), RS(rs) {}
  int a(int region, int field) const { return region * RS + field; }
};

// The NEWS direction whose result at PE p is the source at PE p + (dpy, dpx) (one of them +-1, the other 0).
inline int news_dir(int dpy, int dpx) {
  if (dpy == 1)  return NEWS_NORTH;
  if (dpy == -1) return NEWS_SOUTH;
  if (dpx == -1) return NEWS_EAST;
  return NEWS_WEST;
}

// dst[r] op= src[r] for all V regions (REPEAT over regions, stride RS).
inline int repV(uint32_t *o, int pc, const Lay &L, uint32_t word, bool carry_op = false) {
  if (L.V == 1) { o[pc++] = word; return pc; }
  o[pc++] = enc_repeat_hdr(L.V - 1, carry_op ? 1 : 0);
  o[pc++] = enc_repeat_strides(L.RS, L.RS);
  o[pc++] = word;
  if (carry_op) o[pc++] = enc_setp();
  return pc;
}

// ---- single-region shift (R = 3 programs that process one region at a time) ------------------
// out_r(y, x) = src(y + dy, x + dx) for the virtual pixels of region r ONLY, written to the ABSOLUTE
// plane `dst_abs` (a per-PE field), zero-filled outside the array; one axis at a time, |d| <= R, so at most
// one NEWS hop (from the neighbouring PE's region) or a MOV within the PE. Exactly one word.
inline int vshift_one(uint32_t *o, int pc, const Lay &L, int dy, int dx, int src_f, int dst_abs, int bits, int r) {
  const int R = L.R, by = r / R, bx = r % R;
  if (dy != 0 && dx != 0) { std::fprintf(stderr, "vshift_one: one axis at a time\n"); std::abort(); }
  if (dy == 0 && dx == 0) { o[pc++] = enc_mov(dst_abs, L.a(r, src_f), bits); return pc; }
  if (dy == 0) {
    const int tx = bx + dx, dpx = tx >= R ? 1 : (tx < 0 ? -1 : 0), sr = ((tx % R) + R) % R;
    if (dpx == 0) o[pc++] = enc_mov(dst_abs, L.a(by * R + sr, src_f), bits);
    else          o[pc++] = enc_news(dst_abs, L.a(by * R + sr, src_f), news_dir(0, dpx), bits);
  } else {
    const int ty = by + dy, dpy = ty >= R ? 1 : (ty < 0 ? -1 : 0), sr = ((ty % R) + R) % R;
    if (dpy == 0) o[pc++] = enc_mov(dst_abs, L.a(sr * R + bx, src_f), bits);
    else          o[pc++] = enc_news(dst_abs, L.a(sr * R + bx, src_f), news_dir(dpy, 0), bits);
  }
  return pc;
}

// ---- per-PE signed multiply with a REPEAT over the multiplier bits --------------------------
// P (wp planes, two's complement) = a (wa-plane signed) * b (wb-plane signed) for ONE PE-level
// field (no region REPEAT). Layout the caller provides:
//   TA : wa data planes with wb-1 permanently-ZERO planes BELOW (TA - (wb-1) .. TA - 1) and
//        wp - wa zero planes above (TA + wa .. TA + wp - 1): the REPEAT reads a (wp)-plane window
//        starting at TA - (wb-1) + i, i.e. |a| << (wb-1-i)  -- so the multiplier bits are stored
//        REVERSED in TBR (TBR + i = bit wb-1-i of |b|) and one 2-word body serves all wb bits:
//        MOVP(TBR + i) ; ADD(P, TA - (wb-1) + i, wp)   (dest stride 0, src stride 1).
//   TB : wb planes for |b|;  TS : one plane (sign);  wp >= wa + wb.
// The zero guard planes around TA must be cleared by the caller ONCE (they are never written).
inline int mul_pe(uint32_t *o, int pc, int P, int wp, int A_, int wa, int B_, int wb, int TA, int TB, int TBR, int TS) {
  o[pc++] = enc_abs(TA, A_, wa);
  o[pc++] = enc_abs(TB, B_, wb);
  for (int i = 0; i < wb; ++i) o[pc++] = enc_mov(TBR + i, TB + wb - 1 - i, 1);   // bit-reverse |b|
  o[pc++] = enc_movi(P, 0, wp);
  o[pc++] = enc_repeat_hdr(wb - 1, 2);                 // body: MOVP, ADD, SETP (carry-op rule)
  o[pc++] = enc_repeat_strides(0, 1);
  o[pc++] = enc_movp(TBR);
  o[pc++] = enc_add(P, TA - (wb - 1), wp);
  o[pc++] = enc_setp();
  // sign fix-up: negate where sign(a) != sign(b)
  o[pc++] = enc_mov(TS, A_ + wa - 1, 1);
  o[pc++] = enc_xor(TS, B_ + wb - 1, 1);
  o[pc++] = enc_movp(TS);
  for (int p = 0; p < wp; p += 10) o[pc++] = enc_xori(P + p, 1023, wp - p >= 10 ? 10 : wp - p);
  o[pc++] = enc_addi(P, 1, wp);
  o[pc++] = enc_setp();
  return pc;
}

// Readback frames for `bits` planes of every region, 8 bits per frame.
inline int n_stg_frames(const Lay &L, int bits) { return (L.V * bits + 7) / 8; }

}  // namespace vp
