// lk_rewrite.hpp — the measured lkpyr kernels: the bit-exact iob3 rewrite of nine of the deployed kernels (levers
// 1 + 2 + 3 of cereals-io-boost/build/profiling-iob3/REPORT.md, Table 8b), copied from cereals-io-boost
// tools/profiling/iob3_pyrlk_variants.cpp (explore/io-boost 9f1c43f2) without change to any emitted word.
//
// Relation to the deployed program.  kernels.hpp / lk_kernels.hpp are the deployed lkpyr program (Tables II / V on
// the 48 x 48 image); their versions of these kernels keep the names build_*_base.  The rewrite computes the same
// values in the same planes with fewer cycles, using two instructions of the iob3 / iob60 / cereals-v1 images
// (BUILD[6]): the XOP prefix (a narrower, zero- or sign-extended source operand, and a three-address write C = Rd op
// Rs) and DIVSTEP (one non-restoring division step).  The end of this file maps the builder names main.cpp calls
// (lk::build_products, lk::build_solve, lk::build_div, lk::build_warp_x, pyr::build_pyr_cprod, pyr::build_pyr_sblend,
// pyr::build_pyr_split) to the rewrite; -DLKPYR_BASELINE=1 maps them to the deployed *_base kernels instead (a
// comparison build; README.md gives both cycle counts).  Every other kernel is shared.
//
//   fprod  products by XOP offset adds at the contract widths (|ix|, |iy| <= 255, |it| <= 510), signs by a
//          predicated in-place NEG, sums by one XOP ADD (instead of vp::mul_pe)
//   cprod  the coarse products the same way, written straight into the sums
//   solve  six products by offset adds (sxx, syy >= 0 need no ABS), TR / GG / GATE without copies
//   div    clip test by one three-address SUB, then 7 DIVSTEPs on a 24-plane window (det < 2^22 where gated)
//   sblend / split / warpx   XOP three-address and zero- / sign-extended operands instead of copies
// Planes: every field named here is lk_kernels.hpp's / kernels.hpp's (absolute per-PE planes in chunk A, CA(r), and
// chunk B, CB(r) / PB(r), of region r); the temps below sit in chunks the deployed kernels use as temps at the same
// point of the schedule.
#pragma once
#include "kernels.hpp"

namespace optical_flow {
namespace rw {
using namespace cereals;
using namespace optical_flow::pyr;

inline uint32_t xop(int c, int n, bool sx, bool three) { return enc_xop(c, n, sx, three); }
inline uint32_t enc_invp() { return enc_raw(1, P_OP, 0x2, 0, 0); }   // INVP (P type, ALU 0010)

// p[0 .. wa+m) = a * b for unsigned a (wa planes read, XOP n = wa) and b (m planes): the first
// partial product is a three-address AND with b's plane 0 sign-extended (all ones or all zeros), the rest
// predicated XOP offset adds p[bit .. bit+wa] += a where b's plane `bit` is set (a zero-extended to wa + 1).
// p's planes [wa, wa+m+extra) are zeroed first, so p is a*b zero-extended to wa+m+extra planes; a*b < 2^(wa+m)
// makes it exact. Predicate all ones on entry and exit.
inline int umul(uint32_t *o, int pc, int p, int a, int wa, int b, int m, int extra = 0) {
  o[pc++] = xop(p, 1, true, true);
  o[pc++] = enc_and(a, b, wa);                                 // p[0..wa) = a & b0
  o[pc++] = enc_movi(p + wa, 0, m + extra);
  for (int bit = 1; bit < m; ++bit) {
    o[pc++] = enc_movp(b + bit);
    o[pc++] = xop(0, wa, false, false);
    o[pc++] = enc_add(p + bit, a, wa + 1);                     // p[bit .. bit+wa] += a (zero-extended)
  }
  o[pc++] = enc_setp();
  return pc;
}
// Predicated in-place negation of a w-plane value where the 1-plane flag s is set.
inline int neg_where(uint32_t *o, int pc, int p, int w, int s) {
  o[pc++] = enc_movp(s); o[pc++] = enc_neg(p, p, w); o[pc++] = enc_setp();
  return pc;
}

// ---- fine products (lk::build_products with mul_pe replaced) ----
// Per region r (one pixel of the PE's 3 x 3 block): the gradients of emit_grad_region (IX, IY = central differences
// of A, 10-plane signed, |.| <= 255; IT = (BW4 - 4A) >> 1, |it| <= 510), IX / IY zeroed on the frame's outer 1-px ring
// (ring_edge flags), then SUMP(k) += p_k for the five products p = (ix ix, iy iy, ix iy, it ix, it iy): magnitudes
// |ix| |ix| (8 x 8 planes, unsigned), ..., |it| |ix| (9 x 8); for ix iy, it ix, it iy the sign sign(a) ^ sign(b) is
// applied by a predicated NEG over wp = 17 or 18 planes (|p| <= 510 x 255 < 2^17); each product is added, zero- or
// sign-extended, into its 26-plane sum.  The 3 x 3 PE window
// and the normalisation follow (build_pyr_box, build_pyr_norm).  Writes SUMP(0..4); AX / AY / AT, PV, TSV scratch.
constexpr int AX = CA(5), AY = CA(5) + 10, AT = CA(5) + 20;     // |ix|, |iy|, |it| (10 planes each)
constexpr int PV = CA(6), TSV = CA(6) + 20;                      // product (18 planes), sign flag
inline int build_products_v(uint32_t *o, int fa, int ring_edge) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int r = 0; r < NREG; ++r) {
    pc = lk::emit_grad_region(o, pc, r, fa);
    const int ry = r / R, rx = r % R;
    const int fl[4] = {ry == 0 ? ring_edge + 0 : -1, ry == R - 1 ? ring_edge + 1 : -1, rx == 0 ? ring_edge + 2 : -1, rx == R - 1 ? ring_edge + 3 : -1};
    for (int i = 0; i < 4; ++i) {
      if (fl[i] < 0) continue;
      o[pc++] = enc_movp(fl[i]); o[pc++] = enc_movi(IX, 0, WG); o[pc++] = enc_movi(IY, 0, WG); o[pc++] = enc_setp();
    }
    o[pc++] = enc_abs(AX, IX, WG); o[pc++] = enc_abs(AY, IY, WG); o[pc++] = enc_abs(AT, IT, WG);
    // xx, yy: |ix|^2, |iy|^2 (16 planes, unsigned)
    const int A_[5] = {AX, AY, AX, AT, AT}, WA[5] = {8, 8, 8, 9, 9}, B_[5] = {AX, AY, AY, AX, AY};
    const int SA[5] = {-1, -1, IX + WG - 1, IT + WG - 1, IT + WG - 1}, SB[5] = {-1, -1, IY + WG - 1, IX + WG - 1, IY + WG - 1};
    for (int k = 0; k < 5; ++k) {
      const bool sgn = SA[k] >= 0;
      pc = umul(o, pc, PV, A_[k], WA[k], B_[k], 8, sgn ? 1 : 0);
      const int wp = WA[k] + 8 + (sgn ? 1 : 0);
      if (sgn) {
        o[pc++] = xop(TSV, 0, false, true); o[pc++] = enc_xor(SA[k], SB[k], 1);   // TSV = sign(a) ^ sign(b)
        pc = neg_where(o, pc, PV, wp, TSV);
      }
      o[pc++] = xop(0, wp, sgn, false);
      o[pc++] = enc_add(SUMP(k), PV, WSUM);
    }
  }
  return pc;
}

// ---- coarse products (build_pyr_cprod with mul_pe replaced; products written into the sums) ----
// On the per-PE level images (a_img = A2 or A1, 9-bit + zero plane; BWC = 2 x warped B): IT11 = BWC - 2A (11-plane
// signed, |.| <= 1022); IX = A(x+s) - A(x-s), IY = A(y+s) - A(y-s) over s PE hops (10-plane signed, |.| <= 511), zeroed
// where any +-s neighbour is outside the array (EDGE_ / EDGE3_ flags); then SUMP(k) := p_k, the magnitude product
// (9 or 10 x 9 planes) zero-extended to 26 planes and negated where the signs differ (|p| <= 511 x 1022 < 2^19).
// Writes SUMP(0..4), IX, IY, IT11; GS, CHT_, CAX / CAY / CAT, CTS scratch.
constexpr int CAX = CA(7), CAY = CA(7) + 10, CAT = CA(7) + 20, CTS = CA(8);
inline int build_cprod_v(uint32_t *o, int a_img, int s) {
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_mov(IT11_, BWC_, 10); o[pc++] = enc_movi(IT11_ + 10, 0, 1);
  o[pc++] = enc_movi(GS, 0, 1); o[pc++] = enc_mov(GS + 1, a_img, 9); o[pc++] = enc_movi(GS + 10, 0, 1);
  o[pc++] = enc_sub(IT11_, GS, 11);
  pc = pe_chain(o, pc, a_img, GS, CHT_, 10, 0, -s);
  pc = pe_chain(o, pc, a_img, IX, CHT_, 10, 0, +s);
  o[pc++] = enc_sub(IX, GS, 10);
  pc = pe_chain(o, pc, a_img, GS, CHT_, 10, -s, 0);
  pc = pe_chain(o, pc, a_img, IY, CHT_, 10, +s, 0);
  o[pc++] = enc_sub(IY, GS, 10);
  {
    const int E = s == 1 ? EDGE_ : EDGE3_;
    o[pc++] = enc_mov(CHT_, E, 1); for (int i = 1; i < 4; ++i) { o[pc++] = enc_or(CHT_, E + i, 1); }
    o[pc++] = enc_movp(CHT_); o[pc++] = enc_movi(IX, 0, 10); o[pc++] = enc_movi(IY, 0, 10); o[pc++] = enc_setp();
  }
  o[pc++] = enc_abs(CAX, IX, 10); o[pc++] = enc_abs(CAY, IY, 10); o[pc++] = enc_abs(CAT, IT11_, 11);
  const int A_[5] = {CAX, CAY, CAX, CAT, CAT}, WA[5] = {9, 9, 9, 10, 10}, B_[5] = {CAX, CAY, CAY, CAX, CAY};
  const int SA[5] = {-1, -1, IX + 9, IT11_ + 10, IT11_ + 10}, SB[5] = {-1, -1, IY + 9, IX + 9, IY + 9};
  for (int k = 0; k < 5; ++k) {
    const int wp = WA[k] + 9;
    pc = umul(o, pc, SUMP(k), A_[k], WA[k], B_[k], 9, WSUM - wp);        // |p| zero-extended to 26 planes
    if (SA[k] >= 0) {
      o[pc++] = xop(CTS, 0, false, true); o[pc++] = enc_xor(SA[k], SB[k], 1);
      pc = neg_where(o, pc, SUMP(k), WSUM, CTS);
    }
  }
  return pc;
}

// ---- solve (lk::build_solve with mul_pe replaced) ----
// From the five normalised sums (sxx, syy in [0, 2047]: 11 planes; sxy, sxt, syt 12-plane signed):
//   DET = sxx syy - sxy^2 (24-plane signed; each product < 2^22), TR = sxx + syy, GATE = (DET - TR - 1 >= 0) = det > tr,
//   NUMU = sxy syt - syy sxt, NUMV = sxy sxt - sxx syt (24-plane signed; |.| < 2^23).
// Products of magnitudes by umul, signs by predicated NEG.  Writes DET, NUMU, NUMV, GATE_; TRX, GG, ASXY / ASXT /
// ASYT, TPV, TSG2 scratch.  The same values as build_solve_base (C reference: solve()).
constexpr int ASXY = CA(3), ASXT = CA(3) + 12, ASYT = CA(3) + 24;   // magnitudes, 12 planes each
constexpr int TPV = CA(4), TSG2 = CA(4) + 30;
inline int build_solve_v(uint32_t *o) {
  using namespace lk;
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_abs(ASXY, SXY_, WS); o[pc++] = enc_abs(ASXT, SXT_, WS); o[pc++] = enc_abs(ASYT, SYT_, WS);
  // DET = sxx syy - sxy^2   (sxx, syy in [0, 2047]: 11-plane operands)
  pc = umul(o, pc, DET, SXX_, 11, SYY_, 11, WD - 22);
  pc = umul(o, pc, TPV, ASXY, 12, ASXY, 12);
  o[pc++] = enc_sub(DET, TPV, WD);
  // TR = sxx + syy; GG = DET - TR - 1; GATE = (GG >= 0)
  o[pc++] = xop(0, WS, false, false); o[pc++] = enc_mov(TRX, SXX_, WD);
  o[pc++] = xop(0, WS, false, false); o[pc++] = enc_add(TRX, SYY_, WD);
  o[pc++] = xop(GG, 0, false, true); o[pc++] = enc_sub(DET, TRX, WD);
  o[pc++] = enc_subi(GG, 1, WD);
  o[pc++] = enc_not(GATE_, GG + WD - 1, 1);
  // NUMU = sxy syt - syy sxt;  NUMV = sxy sxt - sxx syt
  struct Num { int dst, pa, pb, sa, sb, qa, qs; };
  const Num nums[2] = {{NUMU, ASXY, ASYT, SXY_ + WS - 1, SYT_ + WS - 1, SYY_, SXT_ + WS - 1},
                       {NUMV, ASXY, ASXT, SXY_ + WS - 1, SXT_ + WS - 1, SXX_, SYT_ + WS - 1}};
  for (const Num &n : nums) {
    pc = umul(o, pc, n.dst, n.pa, 12, n.pb, 12);                         // |sxy| |s.t| (24 planes)
    o[pc++] = xop(TSG2, 0, false, true); o[pc++] = enc_xor(n.sa, n.sb, 1);
    pc = neg_where(o, pc, n.dst, WD, TSG2);
    const int mag = n.dst == NUMU ? ASXT : ASYT;                         // |sxt| (U) or |syt| (V)
    pc = umul(o, pc, TPV, mag, 12, n.qa, 11, 1);                          // s.. |s.t| (24 planes)
    pc = neg_where(o, pc, TPV, WD, n.qs);
    o[pc++] = enc_sub(n.dst, TPV, WD);
  }
  return pc;
}

// ---- division with DIVSTEP ----
// qout (9-plane signed Q.7) = clip(sign(num) (|num| << 7) / det, +-128), 0 where !GATE (C reference: quot()).
// DR = |num| << 7 in a 32-plane window; DCMP = |num| - det by one three-address SUB (sign: |num| < det); then the
// non-restoring division: 7 DIVSTEPs (Rd += det where Rd < 0, else Rd -= det) on the 24-plane windows DR + 6 .. DR + 0,
// quotient bit k = NOT the sign of window k after its step.  Where gated det < 2^22 (sxx, syy <= 2047) and, when not
// clipped, |num| < det, so every partial remainder fits its window; |num| >= det gives the clip value 128.  Then the
// sign of num, then 0 where !GATE.  Reads num (NUMU / NUMV), DET, GATE_; writes qout (QU_ / QV_); DR, DCMP scratch.
constexpr int DR = CA(4), DCMP = CA(6);   // remainder window (32 planes), compare result (25)
inline int build_div_v(uint32_t *o, int num, int qout) {
  using namespace lk;
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_movi(DR, 0, QF);
  o[pc++] = enc_abs(DR + QF, num, WD);                                  // DR = |num| << 7 (planes 7..30)
  o[pc++] = enc_movi(DR + QF + WD, 0, 1);                               // plane 31
  o[pc++] = xop(DCMP, WD, false, true); o[pc++] = enc_sub(DR + QF, DET, WD + 1);   // |num| - det; sign: |num| < det
  constexpr int ND = 22;                                                // det < 2^22 where gated
  for (int k = QF - 1; k >= 0; --k) o[pc++] = enc_divstep(DR + k, DET, ND + 2);
  o[pc++] = enc_not(qout, DR + ND + 1, QF);                             // quotient bits 0..6
  o[pc++] = enc_movi(qout + QF, 0, 2);
  o[pc++] = enc_movp(DCMP + WD); o[pc++] = enc_invp();                  // |num| >= det: q = 128
  o[pc++] = enc_movi(qout, QCLIP_, 9); o[pc++] = enc_setp();
  o[pc++] = enc_movp(num + WD - 1); o[pc++] = enc_xori(qout, 511, 9); o[pc++] = enc_addi(qout, 1, 9); o[pc++] = enc_setp();
  o[pc++] = enc_movp(GATE_); o[pc++] = enc_invp(); o[pc++] = enc_movi(qout, 0, 9); o[pc++] = enc_setp();
  return pc;
}

// ---- sblend ----
// One binomial step of both fields after build_pyr_sshift: F = (lo + 2 F + hi + 2) >> 2 (lo, hi = the neighbours
// s PEs away in LO_ / HI_, the centre where outside), in a 14-plane accumulator (<= 4 x 4095 + 2 < 2^14: exact).
inline int build_sblend_v(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis = 0; axis < 2; ++axis) {
    const int F = axis ? FV_ : FU_, off = axis ? SOFF_V : 0;
    o[pc++] = xop(lk::ACC, 0, false, true); o[pc++] = enc_add(LO_ + off, HI_ + off, 14);   // ACC = lo + hi
    o[pc++] = xop(0, WF, false, false); o[pc++] = enc_add(lk::ACC + 1, F, 13);              // + 2F
    o[pc++] = enc_addi(lk::ACC + 1, 1, 13);                                                // + 2
    o[pc++] = enc_mov(F, lk::ACC + 2, WF);
  }
  return pc;
}

// ---- split (residual codes and upsample blends without copies) ----
// The fine level's warp codes from the per-PE total field F (FU_ / FV_, 12-bit Q.7, bias 2048) and the block shift
// K (KU_ / KV_ = K + 4 in 0..8):
//   CC = -384 (K + 4) (14-plane signed);
//   FQ = the PE's own residual code, planes 5..9 of DT = clamp(F + CC, 256, 768) + 16;
//   per region r: the 12-bit upsample T of F at the region's pixel (RV0 / RV2 = (3F + F(y -+ 1) + 2) >> 2 for the top
//   and bottom row of the block, then the same blend along x for the outer columns; the array edge replicates), and
//   DT = clamp(T + CC, 256, 768) + 16: the region codes F_KX / F_KY = DT >> 7 (k + 4 in 2..6, 3 planes) and F_WX /
//   F_WY = (DT >> 5) & 3 (the quarter-pixel weight).  C reference: upsample12, U / V, fq, kx / ky, wx / wy.
inline int emit_blend12_v(uint32_t *o, int pc, int dst, int P, int nb) {   // dst = (3P + nb + 2) >> 2
  using lk::ACC;
  o[pc++] = enc_movi(ACC, 0, 1); o[pc++] = enc_mov(ACC + 1, P, WF); o[pc++] = enc_movi(ACC + 13, 0, 1);
  o[pc++] = enc_addi(ACC, 2, 14);
  o[pc++] = xop(0, WF, false, false); o[pc++] = enc_add(ACC, P, 14);
  o[pc++] = xop(0, WF, false, false); o[pc++] = enc_add(ACC, nb, 14);
  o[pc++] = enc_mov(dst, ACC + 2, WF);
  return pc;
}
inline int emit_rows12_v(uint32_t *o, int pc, int P, int t2) {
  o[pc++] = enc_news(t2, P, news_dir(-1, 0), WF); o[pc++] = enc_movp(EDGE_N_); o[pc++] = enc_mov(t2, P, WF); o[pc++] = enc_setp();
  pc = emit_blend12_v(o, pc, RV0_, P, t2);
  o[pc++] = enc_news(t2, P, news_dir(+1, 0), WF); o[pc++] = enc_movp(EDGE_S_); o[pc++] = enc_mov(t2, P, WF); o[pc++] = enc_setp();
  pc = emit_blend12_v(o, pc, RV2_, P, t2);
  return pc;
}
inline int emit_region_value12_v(uint32_t *o, int pc, int P, int r, int ut, int t2) {
  const int ry = r / R, rx = r % R;
  const int src = ry == 0 ? RV0_ : ry == 1 ? P : RV2_;
  if (rx == 1) { o[pc++] = enc_mov(ut, src, WF); return pc; }
  o[pc++] = enc_news(t2, src, news_dir(0, rx - 1), WF); o[pc++] = enc_movp(rx == 0 ? EDGE_W_ : EDGE_E_); o[pc++] = enc_mov(t2, src, WF); o[pc++] = enc_setp();
  return emit_blend12_v(o, pc, ut, src, t2);
}
inline int emit_resid_codes_v(uint32_t *o, int pc, int T, int CC) {
  o[pc++] = xop(DT_, WF, false, true); o[pc++] = enc_add(CC, T, 14);        // DT = CC + T
  o[pc++] = xop(TN1, 0, false, true); o[pc++] = enc_subi(DT_, 256, 14);     // TN1 = DT - 256
  o[pc++] = enc_movp(TN1 + 13); o[pc++] = enc_movi(DT_, 256, 14); o[pc++] = enc_setp();
  o[pc++] = enc_movi(TN1, 768, 14); o[pc++] = enc_sub(TN1, DT_, 14);
  o[pc++] = enc_movp(TN1 + 13); o[pc++] = enc_movi(DT_, 768, 14); o[pc++] = enc_setp();
  o[pc++] = enc_addi(DT_, 16, 14);
  return pc;
}
inline int build_split_v(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis = 0; axis < 2; ++axis) {
    const int K = axis ? KV_ : KU_, CC = axis ? CCV_ : CCU_;
    o[pc++] = enc_movi(CC, 0, 14);
    o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_mov(TN2 + 7, K, 4); o[pc++] = enc_sub(CC, TN2, 14);
    o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_mov(TN2 + 8, K, 4); o[pc++] = enc_sub(CC, TN2, 14);
  }
  for (int axis = 0; axis < 2; ++axis) {
    const int P = axis ? FV_ : FU_, CC = axis ? CCV_ : CCU_, KCf = axis ? lk::F_KY : lk::F_KX, WCf = axis ? lk::F_WY : lk::F_WX, FQ = axis ? lk::FQ_V : lk::FQ_U;
    pc = emit_resid_codes_v(o, pc, P, CC); o[pc++] = enc_mov(FQ, DT_ + 5, 5);
    pc = emit_rows12_v(o, pc, P, TN2);
    for (int r = 0; r < NREG; ++r) {
      pc = emit_region_value12_v(o, pc, P, r, UT12_, TN2);
      pc = emit_resid_codes_v(o, pc, UT12_, CC);
      o[pc++] = enc_mov(L3.a(r, KCf), DT_ + 7, 3); o[pc++] = enc_mov(L3.a(r, WCf), DT_ + 5, 2);
    }
  }
  return pc;
}

// ---- warp x stage + blend ----
// Per region r, from the y stage (build_warp_y: X0 = B(y + ky), X1 = B(y + ky + 1) of the block-shifted frame):
// Ya = X0(x + kx), Yb = X0(x + kx + 1), Yc / Yd from X1 (gathered under the flag kx + 4 == c, c = 2..6); then the
// bilinear blend R0 = 4 Ya + wx (Yb - Ya), R1 likewise (11 planes, <= 1020), S = 4 R0 + wy (R1 - R0) (14 planes), and
// BW4_r = S >> 2 (10 planes), i.e. 4 x the warped image.  Writes F_BW4 of every region; YA..YD, DD, R0, R1, D2, SS, FLG
// scratch.  C reference: the bw4 loop.
inline int emit_eq_flag_v(uint32_t *o, int pc, int code_f, int c) {
  using lk::FLG;
  o[pc++] = xop(FLG, 0, false, true); o[pc++] = enc_xori(code_f, c, 3);
  o[pc++] = enc_or(FLG, FLG + 1, 1); o[pc++] = enc_or(FLG, FLG + 2, 1); o[pc++] = enc_xori(FLG, 1, 1);
  return pc;
}
inline int build_warp_x_v(uint32_t *o) {
  using namespace lk;
  int pc = 0;
  o[pc++] = enc_setp();
  for (int r = 0; r < NREG; ++r) {
    for (int t : {YA, YB, YC, YD}) o[pc++] = enc_movi(t, 0, 8);
    for (int c = 2; c <= 6; ++c) {
      pc = emit_eq_flag_v(o, pc, L3.a(r, F_KX), c);
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 4, F_X0, YA, 8, r); o[pc++] = enc_setp();
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 3, F_X0, YB, 8, r); o[pc++] = enc_setp();
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 4, F_X1, YC, 8, r); o[pc++] = enc_setp();
      o[pc++] = enc_movp(FLG); pc = vshift_one(o, pc, L3, 0, c - 3, F_X1, YD, 8, r); o[pc++] = enc_setp();
    }
    const int WX = L3.a(r, F_WX), WY = L3.a(r, F_WY);
    for (int half = 0; half < 2; ++half) {
      const int A_ = half ? YC : YA, B_ = half ? YD : YB, Rr = half ? R1 : R0;
      o[pc++] = xop(0, 8, false, false); o[pc++] = enc_mov(DD, B_, 10);
      o[pc++] = xop(0, 8, false, false); o[pc++] = enc_sub(DD, A_, 10);                  // D (10-bit signed)
      o[pc++] = enc_movi(Rr, 0, 2); o[pc++] = enc_mov(Rr + 2, A_, 8); o[pc++] = enc_movi(Rr + 10, 0, 1);
      o[pc++] = enc_movp(WX); o[pc++] = xop(0, 10, true, false); o[pc++] = enc_add(Rr, DD, 11); o[pc++] = enc_setp();
      o[pc++] = enc_movp(WX + 1); o[pc++] = enc_add(Rr + 1, DD, 10); o[pc++] = enc_setp();
    }
    o[pc++] = xop(0, 11, false, false); o[pc++] = enc_mov(D2, R1, 12);
    o[pc++] = xop(0, 11, false, false); o[pc++] = enc_sub(D2, R0, 12);                    // 12-bit signed
    o[pc++] = enc_movi(SS, 0, 2); o[pc++] = enc_mov(SS + 2, R0, 11); o[pc++] = enc_movi(SS + 13, 0, 1);
    o[pc++] = enc_movp(WY); o[pc++] = xop(0, 12, true, false); o[pc++] = enc_add(SS, D2, 14); o[pc++] = enc_setp();
    o[pc++] = enc_movp(WY + 1); o[pc++] = xop(0, 12, true, false); o[pc++] = enc_add(SS + 1, D2, 13); o[pc++] = enc_setp();
    o[pc++] = enc_mov(L3.a(r, F_BW4), SS + 2, 10);
  }
  return pc;
}

}  // namespace rw

// ---- the builder names main.cpp calls: the rewrite (default) or, with -DLKPYR_BASELINE, the deployed kernels ----
#ifdef LKPYR_BASELINE
namespace lk {
inline int build_products(uint32_t *o, int fa, int ring_edge) { return build_products_base(o, fa, ring_edge); }
inline int build_solve(uint32_t *o) { return build_solve_base(o); }
inline int build_div(uint32_t *o, int num, int qout) { return build_div_base(o, num, qout); }
inline int build_warp_x(uint32_t *o) { return build_warp_x_base(o); }
}  // namespace lk
namespace pyr {
inline int build_pyr_cprod(uint32_t *o, int a_img, int s) { return build_pyr_cprod_base(o, a_img, s); }
inline int build_pyr_sblend(uint32_t *o) { return build_pyr_sblend_base(o); }
inline int build_pyr_split(uint32_t *o) { return build_pyr_split_base(o); }
}  // namespace pyr
#else
namespace lk {
inline int build_products(uint32_t *o, int fa, int ring_edge) { return rw::build_products_v(o, fa, ring_edge); }
inline int build_solve(uint32_t *o) { return rw::build_solve_v(o); }
inline int build_div(uint32_t *o, int num, int qout) { return rw::build_div_v(o, num, qout); }
inline int build_warp_x(uint32_t *o) { return rw::build_warp_x_v(o); }
}  // namespace lk
namespace pyr {
inline int build_pyr_cprod(uint32_t *o, int a_img, int s) { return rw::build_cprod_v(o, a_img, s); }
inline int build_pyr_sblend(uint32_t *o) { return rw::build_sblend_v(o); }
inline int build_pyr_split(uint32_t *o) { return rw::build_split_v(o); }
}  // namespace pyr
#endif
}  // namespace optical_flow
