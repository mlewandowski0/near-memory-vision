// lk_kernels.hpp — the Lucas-Kanade building blocks of lkpyr (kernels.hpp): the R = 3 plane layout, the per-PE
// LK sums, the fine level's products, the 24-bit solve and Q.7 restoring division, and the quarter-pixel warp.
// Plane map (RS = 111 per region): frames A, B at 0..15; the per-PE LK fields as ABSOLUTE planes in "chunk A"
// (region-relative 16..60, CA(r)) and "chunk B" (81..110, CB(r)) of every region; BW4 at 61..70; the warp's
// per-region codes and gathers at 16..41 and its per-PE temps at 42..60 of regions 0..7.
#pragma once
#include "vp_codegen.h"
#include <cstdint>

namespace optical_flow {
using namespace cereals;
using namespace vp;

constexpr int R = 3, RS = 111, NREG = 9;
static_assert(NREG * RS <= 1000, "must fit MEM_DEPTH=1000");
// region-relative fields
constexpr int F_S0 = 0, F_S1 = 8;
inline const Lay L3(R, RS);
constexpr int ZERO_PLANE = 24;

constexpr int CA(int r) { return r * RS + 16; }   // 45 planes
constexpr int CB(int r) { return r * RS + 81; }   // 30 planes
// products phase
// The fine products carry only |ix| <= 255 and |it| <= 510, so |ix * it| <= 130,050 < 2^17: 20 planes hold
// them with a plane to spare, and the accumulate sign-extends to WSUM.
constexpr int WG = 10, WPROD = 20, WSUM = 26;
constexpr int SUMP(int k) { return CA(k); }        // k = 0..4: xx, yy, xy, xt, yt (26 planes each)
constexpr int BT0 = CA(5), BT1 = CA(6);
constexpr int TAZ = CA(7), TA = TAZ + 9;           // 9 zero planes below, 10 data, 19 zero above (38)
constexpr int PP = CA(8), GS = CA(8) + 29;         // product (WPROD planes), gradient scratch (10)
constexpr int IX = CB(7), IY = CB(7) + 10, IT = CB(7) + 20;
constexpr int TB = CB(8), TBR = CB(8) + 10, TSG = CB(8) + 20;
constexpr int DET = CA(0), NUMU = CA(1), NUMV = CA(2), P2 = CA(3);
constexpr int TRX = CA(6), GG = CA(7);
// division temps (P2, TRX and GG are dead by then)
constexpr int DZ = CA(3), REM = CA(4), NN = CA(6), TT = CA(7), QQ = CA(5);

// ---- per-PE Lucas-Kanade sums: cleared (with the multiplier guard planes) before each products pass ----
// SUMP(0..4) := 0 (26 planes each) and the zero guard planes around TA that vp::mul_pe reads (deployed products).
inline int build_lk_init_kernel(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int k = 0; k < 5; ++k) o[pc++] = enc_movi(SUMP(k), 0, WSUM);
  o[pc++] = enc_movi(TAZ, 0, 9);                       // multiplier guard planes (see vp::mul_pe)
  o[pc++] = enc_movi(TA + WG, 0, 19);
  return pc;
}

// Plane 24 := 0 before the readback (the STG zero source; plane 24 is scratch during the unit).
inline int build_zero24_kernel(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_movi(ZERO_PLANE, 0, 1);
  return pc;
}

namespace lk {

constexpr int QF = 7, QB = 8, WS = 12, WD = 24;   // Q.7 quotients (8-bit magnitude), 12-bit normalised sums, 24-bit products
constexpr int QCLIP_ = 1 << QF;
constexpr int BIASF = 4 << QF, FMIN = 2 << QF, FMAX = 6 << QF;
constexpr int F_BW4 = 61;                          // per region, 10 planes (61..70)
// per-PE persistent fields (absolute planes) in chunk B of regions 3..6
constexpr int PB(int r) { return r * RS + 81; }
constexpr int T1 = PB(4), T2 = PB(4) + 12, T3 = PB(4) + 24;               // 12 + 12 + 6 (T3 is a 1-plane flag scratch)
constexpr int FQ_U = PB(6), FQ_V = PB(6) + 5, ACC = PB(6) + 12;            // 5 + 5 + 14 (accumulator, 12 used)
// solve-phase fields for WS = 12 (chunk B of regions 0..2, chunk A)
constexpr int SXX_ = CB(0), SYY_ = CB(0) + 12, SXY_ = CB(1), SXT_ = CB(1) + 12, SYT_ = CB(2);
constexpr int TA2Z_ = CA(4), TA2_ = TA2Z_ + 11;                            // 11 zero below, 12 data, 12 zero above (35)
constexpr int TB2_ = CA(5), TBR2_ = CA(5) + 12, TS2_ = CA(5) + 24, GATE_ = CA(5) + 25;
constexpr int TSD_ = CA(5) + 8;                    // division sign scratch (QQ is CA(5)+0..7)
constexpr int QU_ = CA(8), QV_ = CA(8) + 9, QUS_ = CA(8) + 18;             // 9 + 9 + 10
// warp: per-region fields (region-relative) and per-PE temps (absolute, in 42..60 of regions 0..6)
constexpr int F_KY = 16, F_KX = 19, F_WX = 22, F_WY = 24, F_X0 = 26, F_X1 = 34;   // 3 3 2 2 8 8 -> 16..41
constexpr int WT(int r) { return r * RS + 42; }
constexpr int YA = WT(0), YB = WT(0) + 8, YC = WT(1), YD = WT(1) + 8, DD = WT(2), R0 = WT(3), R1 = WT(4), D2 = WT(5), SS = WT(6), FLG = WT(7);
static_assert(F_X1 + 8 <= 42 && F_BW4 + 10 <= 71, "per-region map");
static_assert(SS + 14 <= WT(6) + 19 && D2 + 12 <= WT(5) + 19 && R0 + 11 <= WT(3) + 19, "warp temps");

// ---- fine-level LK on (A, BW4): gradients and products per region, solve, divide (the window and the 12-bit
// normalisation are kernels.hpp's build_pyr_box / build_pyr_norm) ----
inline int emit_grad_region(uint32_t *o, int pc, int r, int fa) {
  // IT = (BW4 - 4A) >> 1: GS = A << 2 (10), T = BW4 zero-extended to 11 (in the IX planes), SUB, take planes 1..10
  o[pc++] = enc_movi(GS, 0, 2); o[pc++] = enc_mov(GS + 2, L3.a(r, fa), 8); o[pc++] = enc_movi(GS + 10, 0, 1);
  o[pc++] = enc_mov(IX, L3.a(r, F_BW4), 10); o[pc++] = enc_movi(IX + 10, 0, 1);
  o[pc++] = enc_sub(IX, GS, 11);
  o[pc++] = enc_mov(IT, IX + 1, 10);
  pc = vshift_one(o, pc, L3, 0, -1, fa, GS, 8, r); o[pc++] = enc_movi(GS + 8, 0, 2);
  pc = vshift_one(o, pc, L3, 0, +1, fa, IX, 8, r); o[pc++] = enc_movi(IX + 8, 0, 2);
  o[pc++] = enc_sub(IX, GS, WG);                       // IX = A(x+1) - A(x-1)
  pc = vshift_one(o, pc, L3, -1, 0, fa, GS, 8, r); o[pc++] = enc_movi(GS + 8, 0, 2);
  pc = vshift_one(o, pc, L3, +1, 0, fa, IY, 8, r); o[pc++] = enc_movi(IY + 8, 0, 2);
  o[pc++] = enc_sub(IY, GS, WG);                       // IY = A(y+1) - A(y-1)
  return pc;
}
// ring_edge: the base of four 1-plane flags N, S, W, E (= 1 on the PE grid's top row / bottom row / left column /
// right column); IX / IY are zeroed at the pixels of the frame's outer 1-px ring: region r covers pixel offset
// (r / 3, r % 3) of the PE's 3x3 block, so the ring is r < 3 on the top PE row, r >= 6 on the bottom row,
// r % 3 == 0 on the left column, r % 3 == 2 on the right column.
// Deployed fine products (replaced by lk_rewrite.hpp's build_products_v): per region, the gradients, the ring
// zeroing, then SUMP(k) += p_k for the five products by vp::mul_pe (20-plane signed products, sign-extended to 26).
inline int build_products_base(uint32_t *o, int fa, int ring_edge) {
  int pc = 0;
  o[pc++] = enc_setp();
  const int GA[5] = {IX, IY, IX, IX, IY}, GB[5] = {IX, IY, IY, IT, IT};
  for (int r = 0; r < NREG; ++r) {
    pc = emit_grad_region(o, pc, r, fa);
    const int ry = r / R, rx = r % R;
    const int fl[4] = {ry == 0 ? ring_edge + 0 : -1, ry == R - 1 ? ring_edge + 1 : -1, rx == 0 ? ring_edge + 2 : -1, rx == R - 1 ? ring_edge + 3 : -1};
    for (int i = 0; i < 4; ++i) {
      if (fl[i] < 0) { continue; }
      o[pc++] = enc_movp(fl[i]); o[pc++] = enc_movi(IX, 0, WG); o[pc++] = enc_movi(IY, 0, WG); o[pc++] = enc_setp();
    }
    for (int k = 0; k < 5; ++k) {
      pc = mul_pe(o, pc, PP, WPROD, GA[k], WG, GB[k], WG, TA, TB, TBR, TSG);
      o[pc++] = enc_sext(PP + WPROD, PP + WPROD - 1, WSUM - WPROD);
      o[pc++] = enc_add(SUMP(k), PP, WSUM);
    }
  }
  return pc;
}
inline int mul24(uint32_t *o, int pc, int P, int A_, int B_) { return mul_pe(o, pc, P, WD, A_, WS, B_, WS, TA2_, TB2_, TBR2_, TS2_); }
inline int sext12(uint32_t *o, int pc, int dst, int src) {
  o[pc++] = enc_mov(dst, src, WS); o[pc++] = enc_sext(dst + WS, src + WS - 1, WD - WS); return pc;
}
// Deployed solve (replaced by build_solve_v): DET = sxx syy - sxy^2, TR = sxx + syy, GATE = det > tr, NUMU = sxy syt
// - syy sxt, NUMV = sxy sxt - sxx syt, each product a 24-plane vp::mul_pe of the 12-plane normalised sums.
inline int build_solve_base(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_movi(TA2Z_, 0, 11); o[pc++] = enc_movi(TA2_ + WS, 0, 12);
  pc = mul24(o, pc, P2, SXX_, SYY_); o[pc++] = enc_mov(DET, P2, WD);
  pc = mul24(o, pc, P2, SXY_, SXY_); o[pc++] = enc_sub(DET, P2, WD);
  pc = sext12(o, pc, TRX, SXX_); pc = sext12(o, pc, GG, SYY_); o[pc++] = enc_add(TRX, GG, WD);
  o[pc++] = enc_mov(GG, DET, WD); o[pc++] = enc_sub(GG, TRX, WD); o[pc++] = enc_subi(GG, 1, WD);
  o[pc++] = enc_mov(GATE_, GG + WD - 1, 1); o[pc++] = enc_xori(GATE_, 1, 1);
  pc = mul24(o, pc, P2, SXY_, SYT_); o[pc++] = enc_mov(NUMU, P2, WD);
  pc = mul24(o, pc, P2, SYY_, SXT_); o[pc++] = enc_sub(NUMU, P2, WD);
  pc = mul24(o, pc, P2, SXY_, SXT_); o[pc++] = enc_mov(NUMV, P2, WD);
  pc = mul24(o, pc, P2, SXX_, SYT_); o[pc++] = enc_sub(NUMV, P2, WD);
  return pc;
}
// qout (9 planes, Q.7 in [-128, 128]) = clip(sign(num) (|num| << 7) / det, 128), 0 where not gated.
// Dividend |num| << 6 (< 2^30): seven restoring steps give q >> 1, the last bit from the remainder.
inline int build_div_base(uint32_t *o, int num, int qout) {
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_mov(DZ, DET, WD); o[pc++] = enc_movi(DZ + WD, 0, 32 - WD);
  o[pc++] = enc_movi(NN, 0, 32);
  o[pc++] = enc_abs(NN + QF - 1, num, WD);
  o[pc++] = enc_mov(REM, NN, 32);
  o[pc++] = enc_movi(QQ, 0, QB);
  for (int j = QF - 1; j >= 0; --j) {
    o[pc++] = enc_mov(TT, REM, 32);
    o[pc++] = enc_sub(TT + j, DZ, 32 - j);
    o[pc++] = enc_mov(TSD_, TT + 31, 1); o[pc++] = enc_xori(TSD_, 1, 1);
    o[pc++] = enc_movp(TSD_); o[pc++] = enc_mov(REM, TT, 32); o[pc++] = enc_movi(QQ + j + 1, 1, 1); o[pc++] = enc_setp();
  }
  o[pc++] = enc_movi(TT, 0, 1); o[pc++] = enc_mov(TT + 1, REM, 31);
  o[pc++] = enc_sub(TT, DZ, 32);
  o[pc++] = enc_mov(TSD_, TT + 31, 1); o[pc++] = enc_xori(TSD_, 1, 1);
  o[pc++] = enc_movp(TSD_); o[pc++] = enc_movi(QQ, 1, 1); o[pc++] = enc_setp();
  o[pc++] = enc_movp(QQ + QB - 1); o[pc++] = enc_movi(QQ, 0, QB - 1); o[pc++] = enc_setp();   // clip: 128
  o[pc++] = enc_mov(qout, QQ, QB); o[pc++] = enc_movi(qout + QB, 0, 1);
  o[pc++] = enc_movp(num + WD - 1); o[pc++] = enc_xori(qout, 511, 9); o[pc++] = enc_addi(qout, 1, 9); o[pc++] = enc_setp();
  o[pc++] = enc_mov(TSD_, GATE_, 1); o[pc++] = enc_xori(TSD_, 1, 1);
  o[pc++] = enc_movp(TSD_); o[pc++] = enc_movi(qout, 0, 9); o[pc++] = enc_setp();
  return pc;
}
// QQ / TSD_ live in CA(5) with the gate: QQ = CA(5)+0..7 and TSD_ = CA(5)+8 must not touch GATE_ (+25)
static_assert(QQ + QB <= TSD_ && TSD_ < GATE_, "division temps vs gate");

// the quarter-pixel warp from the per-region codes F_KY / F_KX / F_WY / F_WX (kernels.hpp's build_pyr_split):
// the y-stage gathers, the x-stage gathers and the blend
inline int emit_eq_flag(uint32_t *o, int pc, int code_f, int c) {   // FLG = (3-bit field code_f == c)
  o[pc++] = enc_mov(FLG, code_f, 3); o[pc++] = enc_xori(FLG, c, 3);
  o[pc++] = enc_or(FLG, FLG + 1, 1); o[pc++] = enc_or(FLG, FLG + 2, 1); o[pc++] = enc_xori(FLG, 1, 1);
  return pc;
}
// y stage of the fine warp (shared by both kernel sets): per region r, X0_r = B(y + ky), X1_r = B(y + ky + 1) of the
// block-shifted frame fb (F_BS), gathered under the flag (ky + 4 == c) for c = 2..6, zero outside the frame.
inline int build_warp_y(uint32_t *o, int fb) {
  int pc = 0;
  o[pc++] = enc_setp();
  // (c) y stage for all regions: X0_r = B(y + ky), X1_r = B(y + ky + 1)
  for (int r = 0; r < NREG; ++r) {
    o[pc++] = enc_movi(L3.a(r, F_X0), 0, 8); o[pc++] = enc_movi(L3.a(r, F_X1), 0, 8);
    for (int c = 2; c <= 6; ++c) {
      pc = emit_eq_flag(o, pc, L3.a(r, F_KY), c);
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, c - 4, 0, fb, L3.a(r, F_X0), 8, r); o[pc++] = enc_setp();
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, c - 3, 0, fb, L3.a(r, F_X1), 8, r); o[pc++] = enc_setp();
    }
  }
  return pc;
}
inline int build_warp_x_base(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  // (d) per region: x stage into the per-PE taps, then the bilinear blend -> BW4_r
  for (int r = 0; r < NREG; ++r) {
    for (int t : {YA, YB, YC, YD}) o[pc++] = enc_movi(t, 0, 8);
    for (int c = 2; c <= 6; ++c) {
      pc = emit_eq_flag(o, pc, L3.a(r, F_KX), c);
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 4, F_X0, YA, 8, r); o[pc++] = enc_setp();
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 3, F_X0, YB, 8, r); o[pc++] = enc_setp();
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 4, F_X1, YC, 8, r); o[pc++] = enc_setp();
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 3, F_X1, YD, 8, r); o[pc++] = enc_setp();
    }
    const int WX = L3.a(r, F_WX), WY = L3.a(r, F_WY);
    // R0 = 4 Ya + wx (Yb - Ya)   (11 planes), R1 likewise from Yc, Yd
    for (int half = 0; half < 2; ++half) {
      const int A_ = half ? YC : YA, B_ = half ? YD : YB, Rr = half ? R1 : R0;
      o[pc++] = enc_mov(DD, B_, 8); o[pc++] = enc_movi(DD + 8, 0, 2);
      o[pc++] = enc_mov(T1, A_, 8); o[pc++] = enc_movi(T1 + 8, 0, 2);
      o[pc++] = enc_sub(DD, T1, 10);                                                    // D, 10-bit signed
      o[pc++] = enc_movi(Rr, 0, 2); o[pc++] = enc_mov(Rr + 2, A_, 8); o[pc++] = enc_movi(Rr + 10, 0, 1);   // 4 Ya
      o[pc++] = enc_mov(T1, DD, 10); o[pc++] = enc_sext(T1 + 10, DD + 9, 1);              // D sign-extended to 11
      o[pc++] = enc_movp(WX); o[pc++] = enc_add(Rr, T1, 11); o[pc++] = enc_setp();       // + D      (wx bit 0)
      o[pc++] = enc_movp(WX + 1); o[pc++] = enc_add(Rr + 1, DD, 10); o[pc++] = enc_setp(); // + 2 D    (wx bit 1)
    }
    // S = 4 R0 + wy (R1 - R0)  (12 bits, <= 4080); BW4 = S >> 2
    o[pc++] = enc_mov(D2, R1, 11); o[pc++] = enc_movi(D2 + 11, 0, 1);
    o[pc++] = enc_mov(T1, R0, 11); o[pc++] = enc_movi(T1 + 11, 0, 1);
    o[pc++] = enc_sub(D2, T1, 12);                                                        // 12-bit signed
    o[pc++] = enc_movi(SS, 0, 2); o[pc++] = enc_mov(SS + 2, R0, 11); o[pc++] = enc_movi(SS + 13, 0, 1);   // 4 R0 (14 planes)
    o[pc++] = enc_mov(T1, D2, 12); o[pc++] = enc_sext(T1 + 12, D2 + 11, 2);              // D2 sign-extended to 14
    o[pc++] = enc_movp(WY); o[pc++] = enc_add(SS, T1, 14); o[pc++] = enc_setp();
    o[pc++] = enc_movp(WY + 1); o[pc++] = enc_add(SS + 1, T1, 13); o[pc++] = enc_setp();
    o[pc++] = enc_mov(L3.a(r, F_BW4), SS + 2, 10);
  }
  return pc;
}

}  // namespace lk
}  // namespace optical_flow
