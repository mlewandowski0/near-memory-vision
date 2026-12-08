// kernels.hpp — `lkpyr`, pyramidal Lucas-Kanade optical flow, all on the array: the kernel generators of the
// program's stages (main.cpp builds and schedules them; read this header first, then main.cpp's run_unit).  The
// references the outputs are checked against are in ../reference/: reference.py (the independent NumPy
// specification) and lkpyr_reference.hpp (the bit-exact scalar C++ reference).
// Two coarse LK levels on the PEW x PEW PE grid initialise two block-LK iterations on the full 3PEW x 3PEW frames
// (48 x 48 PEs / 144 x 144 px, or 60 x 60 / 180 x 180 on the iob60 array; every kernel is geometry-independent):
//   c1. A1 = (sum of the 3x3 block) >> 3, B1 likewise (9-bit per-PE images)             build_pyr_blocksum
//   c2. A2 = (3x3 PE box of A1 + 4) >> 3, B2 likewise; one binomial round, taps 3 PEs     build_pyr_l2img / pre2_copy
//   c3. coarse LK: gradients over +-s PEs (zeroed where a +-s neighbour is outside the array), it = BWC - 2 A
//       (11 bits), five products per PE, a 5x5 window of taps s PEs apart, block floating point, solve and
//       Q.7 divide (|q| <= 128 = one unit)                        build_pyr_cprod / build_pyr_box / build_pyr_norm
//   c4. level 2 (s = 3): one solve from B2 unwarped, F2 = 512 + q (12 planes)         build_pyr_cfield
//       level 1 (s = 1): two solves, each after a warp of B1 around the per-PE integer shift K1 in [-6, 6]
//       (+-2 units of quarter-unit bilinear residual); F1 = 128 K1 + qbase(F1 - 128 K1) + q
//                                                                  build_pyr_cwarp_k1 / build_pyr_cfield_k1
//       after each solve: a separable median of 3 and binomial rounds of growing tap spacing (SCHED2 / SCHED1)
//                                                                  build_pyr_median / build_pyr_sshift / sblend
//   c5. hand-over L2 -> L1: F1 = 3 F2 + 512; L1 -> full: F = clip(3 F1 - 4096, 0, 4095)   build_pyr_handover
//   f1. K + 4 = number of j in 1..8 with F - 320 >= 384 j (block shift in [-4, 4]); B shifted per block by
//       (3 Kv, 3 Ku) px through an exact two-stage gather (computed once for both iterations)
//                                                                  build_pyr_kladder / build_pyr_kshift
//   f2. 12-bit upsample of the total field; per region Fres = clip(T - 384 (K+4) + 1024, 256..768), quarter
//       codes for the quarter-pixel warp; FQ = the PE's own residual code              build_pyr_split
//   f3. warp of the shifted B (y stage, x stage + blend), pixel gradients (zeroed on the frame's outer 1-px
//       ring), products, 3x3 PE window, solve, divide                lk_kernels.hpp / build_pyr_box / norm
//   f4. F = 384 (K+4) + (FQ << 5) + q, clipped to 12 bits; binomial rounds (SCHED0) build_pyr_ffield
// The output is the PEW x PEW field FU_ / FV_ (12-bit Q.7, bias 2048 = 16 px).
// Plane map: lk_kernels.hpp's with the field widened to 12 bits (FU_ / FV_ / EDGE_ in chunk B of region 3), the
// block-shifted frame at region-relative 71..78 and the coarse images in the free 10-plane chunks Q(r) = r*RS + 71.
#pragma once
#include "lk_kernels.hpp"
#include <cstdint>
#include <algorithm>
#include <cstdlib>

namespace optical_flow {
namespace pyr {
using namespace lk;

constexpr int WF = 12;                                   // width of the total field (Q.7, bias 2048 = 16 px)
constexpr int BIASP = 16 << QF;                          // 2048
constexpr int BIAS1 = 16 << QF;                          // level-1 field bias (16 units)
constexpr int KMAXB = 4;                                 // block shift in [-4, 4]
constexpr int KMAX1 = 2;                                 // level-1 warp residual clamped to +-2 units around K1
// binomial rounds after each solve, tap spacing per round (0-terminated): fine field, level 1, level 2
constexpr int SCHED0[] = {1, 2, 3, 0}, SCHED1[] = {1, 2, 3, 4, 6, 0}, SCHED2[] = {3, 6, 9, 12, 0};
constexpr int Q(int r) { return r * RS + 71; }           // 10 free planes per region (71..80)
constexpr int F_BS = 71;                                 // per region: B shifted per block (8 planes, 71..78)
constexpr int KU_ = CB(0) + 24, KV_ = CB(1) + 24;        // K + 4 (0..8), 4 planes each: spare planes of the solve chunks (never written)
constexpr int A1_ = Q(1), B1_ = Q(2), A2_ = Q(3), B2_ = Q(4);   // 9-bit images + one zero plane (10)
constexpr int BWC_ = Q(7);                               // 2 x warped coarse image (10)
constexpr int UT12_ = CA(5) + 10;                        // upsample temp of the split stage (codes at CA(r)+0..9)
constexpr int FU_ = PB(3), FV_ = PB(3) + WF, EDGE_ = PB(3) + 2 * WF;     // 12 + 12 + 4 = 28 of 30
constexpr int EDGE_N_ = EDGE_, EDGE_S_ = EDGE_ + 1, EDGE_W_ = EDGE_ + 2, EDGE_E_ = EDGE_ + 3;
constexpr int RV0_ = PB(5), RV2_ = PB(5) + WF, EDGE3_ = PB(5) + 2 * WF;  // 12 + 12 + 4 (3-hop border flags)
// field smoothing schedules and medians
constexpr int ONES_ = PB(5) + 28;                        // constant-1 plane (set by build_pyr_edges): chained s hops it flags 'neighbour exists'
// packed neighbour-fetch buffers, 29 planes: [u 12][0 0][v 12][0 0][ones 1]; chain scratch SA_, lo lands in LO_, hi in HI_
constexpr int SW = 29, SOFF_V = 14, SOFF_F = 28;
constexpr int SA_ = CA(3) + 10, LO_ = CA(4) + 10, HI_ = CA(5) + 10;
constexpr int MC_ = CA(6) + 10, MD_ = CA(6) + 23, MS_ = CA(7) + 10;   // median: centre (13), difference (13), flags s1 s2 s3 g (4)
// wide temps in chunk A planes 10..44 (free at every stage below: the LK sums are dead and the warp codes take 0..9)
constexpr int TN1 = CA(3) + 10, TN2 = CA(4) + 10, TCH = CA(5) + 10, TW15 = CA(6) + 10;   // 14, 14, 14, 15 planes
// coarse products: IX / IY in CB(7) (10 each, as the fine level), IT11 in CA(5) (11), gradient scratch GS, chain temp CA(6)
constexpr int IT11_ = CA(5), CHT_ = CA(6);
constexpr int TA11 = CA(7) + 10, TB11 = CB(8), TBR11 = CB(8) + 11, TSG11 = CB(8) + 22;
// coarse warp temps (chunk A of regions 0..4, dead between the solve and the next products)
constexpr int X0c = CA(0), X1c = CA(0) + 10, YAc = CA(1), YBc = CA(1) + 10, YCc = CA(1) + 20, YDc = CA(1) + 30;
constexpr int DDc = CA(2), R0c = CA(2) + 12, R1c = CA(2) + 26, FLGc = CA(2) + 39, D2c = CA(5), SSc = CA(5) + 14;   // FLGc: 4 planes; D2c / SSc clear of TN1
constexpr int KCU = CA(3) + 30, WCU = CA(3) + 34, KCV = CA(3) + 36, WCV = CA(3) + 40;     // 4 + 2 + 4 + 2
constexpr int CHW_ = CA(4), CHW2_ = CA(4) + 12;          // chain temps of the gathers (10 planes each)
// split-stage temps: chunk A planes 26..44 of regions 0..2 (the warp codes take 16..25, X0/X1 come later)
constexpr int CCU_ = CA(0) + 26, CCV_ = CA(1) + 26, DT_ = CA(2) + 26;    // 14, 14, 14
constexpr int OUTW = 2 * WF;                             // the read-back field FU_ + FV_ (24 planes)
static_assert(FU_ + WF <= FV_ && EDGE_ + 4 <= PB(3) + 30, "field planes");
static_assert(EDGE3_ + 4 <= PB(5) + 30 && TW15 + 15 <= CA(6) + 45, "temps");
static_assert(ONES_ + 1 <= PB(5) + 30 && SA_ + SW <= CA(3) + 45 && LO_ + SW <= CA(4) + 45 && HI_ + SW <= CA(5) + 45 && MD_ + 13 <= CA(6) + 45 && MS_ + 4 <= CA(7) + 45, "smoothing temps");
static_assert(ACC + 14 <= PB(6) + 30, "blend accumulator");
static_assert(KCV + 6 <= CA(3) + 45 && YDc + 10 <= CA(1) + 45 && FLGc + 4 <= CA(2) + 45 && DT_ + 14 <= CA(2) + 45 && SSc + 15 <= CA(5) + 45, "warp temps");
static_assert(KU_ + 4 <= CB(0) + 30 && KV_ + 4 <= CB(1) + 30 && UT12_ + 12 <= CA(5) + 45, "K and upsample temps");

// ---- helpers ------------------------------------------------------------------------------
// dst(y, x) = src(y + d) (dy) or src(x + d) (dx) over |d| PE hops on absolute per-PE planes, through
// tmp (ping-pong by parity counted from the end, as vp::vshift_hops); d == 0 copies.
inline int pe_chain(uint32_t *o, int pc, int src, int dst, int tmp, int bits, int dy, int dx) {
  const int n = dy ? (dy < 0 ? -dy : dy) : (dx < 0 ? -dx : dx);
  if (n == 0) { o[pc++] = enc_mov(dst, src, bits); return pc; }
  const int dir = dy ? news_dir(dy > 0 ? 1 : -1, 0) : news_dir(0, dx > 0 ? 1 : -1);
  int cur = src;
  for (int h = 0; h < n; ++h) { const int nxt = ((n - 1 - h) & 1) ? tmp : dst; o[pc++] = enc_news(nxt, cur, dir, bits); cur = nxt; }
  return pc;
}
inline int emit_eq(uint32_t *o, int pc, int flg, int code_f, int c, int bits) {   // flg = (code_f == c), bits <= 4
  o[pc++] = enc_mov(flg, code_f, bits); o[pc++] = enc_xori(flg, c, bits);
  for (int b = 1; b < bits; ++b) o[pc++] = enc_or(flg, flg + b, 1);
  o[pc++] = enc_xori(flg, 1, 1);
  return pc;
}
inline int movi_wide(uint32_t *o, int pc, int f, int v, int bits) {   // immediates are 10 bits: compose
  o[pc++] = enc_movi(f, v & 1023, bits < 10 ? bits : 10);
  if (bits > 10) o[pc++] = enc_movi(f + 10, v >> 10, bits - 10);
  return pc;
}

// ---- c1 / c2. block images ---------------------------------------------------------------
// c1: A1 = (sum of the PE's 3 x 3 pixels of A) >> 3, B1 likewise: the sum of 9 8-bit values (<= 2295) in 12 planes
// (T1), then planes 3..11 into the 10-plane image fields A1_ / B1_ (9 bits + a zero plane; <= 286).  Reads F_S0,
// F_S1 of every region.
inline int build_pyr_blocksum(uint32_t *o, int fa, int fb) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int which = 0; which < 2; ++which) {
    const int f = which ? fb : fa, dst = which ? B1_ : A1_;
    o[pc++] = enc_movi(T1, 0, 12);
    for (int r = 0; r < NREG; ++r) { o[pc++] = enc_mov(T2, L3.a(r, f), 8); o[pc++] = enc_movi(T2 + 8, 0, 4); o[pc++] = enc_add(T1, T2, 12); }
    o[pc++] = enc_mov(dst, T1 + 3, 9); o[pc++] = enc_movi(dst + 9, 0, 1);
  }
  return pc;
}
// c2: A2 = (3 x 3 PE box of A1 + 4) >> 3, B2 likewise (zero outside the array): <= 9 x 286 + 4 < 2^13 in 13 planes
// (TN1 / TN2 / TCH), then planes 3..11 into A2_ / B2_ (9 bits + a zero plane).
inline int build_pyr_l2img(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int which = 0; which < 2; ++which) {
    const int src = which ? B1_ : A1_, dst = which ? B2_ : A2_;
    // 3x3 PE box of the 10-plane image (13 bits), + 4, >> 3
    o[pc++] = enc_mov(TN1, src, 10); o[pc++] = enc_movi(TN1 + 10, 0, 3);
    o[pc++] = enc_news(TN2, src, news_dir(0, +1), 10); o[pc++] = enc_movi(TN2 + 10, 0, 3); o[pc++] = enc_add(TN1, TN2, 13);
    o[pc++] = enc_news(TN2, src, news_dir(0, -1), 10); o[pc++] = enc_add(TN1, TN2, 13);
    o[pc++] = enc_mov(TCH, TN1, 13);
    o[pc++] = enc_news(TN2, TN1, news_dir(+1, 0), 13); o[pc++] = enc_add(TCH, TN2, 13);
    o[pc++] = enc_news(TN2, TN1, news_dir(-1, 0), 13); o[pc++] = enc_add(TCH, TN2, 13);
    o[pc++] = enc_addi(TCH, 4, 13);
    o[pc++] = enc_mov(dst, TCH + 3, 9); o[pc++] = enc_movi(dst + 9, 0, 1);
  }
  return pc;
}

// ---- c3. coarse products on (A_l, BWC): gradients over +-s PEs, IT = BWC - 2 A -----------
// the first iteration of a level uses BWC = 2 B_l (no warp has run): a two-word kernel
inline int build_pyr_bwc_init(uint32_t *o, int b_img) {
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_movi(BWC_, 0, 1); o[pc++] = enc_mov(BWC_ + 1, b_img, 9);
  return pc;
}
// IX and IY are zeroed at PEs where ANY +-s neighbour is outside the array (C: grid_lk's `inside` test), i.e. where
// any of the four EDGE_ (s = 1) / EDGE3_ (s = 3) flags is set; the flag OR lives in CHT_ (dead once the gradient
// chains are done)
constexpr int WPRODC = 22;   // coarse products: 10 x 11-bit signed operands -> |p| < 2^20, 22 planes
static_assert(WPRODC < WSUM, "the products sign-extend into the sums");
inline int build_pyr_cprod_base(uint32_t *o, int a_img, int s) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int k = 0; k < 5; ++k) o[pc++] = enc_movi(SUMP(k), 0, WSUM);
  o[pc++] = enc_movi(CA(7), 0, 10); o[pc++] = enc_movi(CA(7) + 20, 0, 25);       // multiplier guards around TA11
  // IT11 = BWC - 2 A  (11-bit signed)
  o[pc++] = enc_mov(IT11_, BWC_, 10); o[pc++] = enc_movi(IT11_ + 10, 0, 1);
  o[pc++] = enc_movi(GS, 0, 1); o[pc++] = enc_mov(GS + 1, a_img, 9); o[pc++] = enc_movi(GS + 10, 0, 1);  // 2 A (11)
  o[pc++] = enc_sub(IT11_, GS, 11);
  // IX = A(x+s) - A(x-s), IY likewise (10-bit signed; |A| < 512)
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
  const int GA[5] = {IX, IY, IX, IX, IY}, GB[5] = {IX, IY, IY, IT11_, IT11_}, WB[5] = {10, 10, 10, 11, 11};
  for (int k = 0; k < 5; ++k) {
    pc = mul_pe(o, pc, PP, WPRODC, GA[k], 10, GB[k], WB[k], TA11, TB11, TBR11, TSG11);   // 22-plane product (< 2^20 in magnitude)
    o[pc++] = enc_mov(SUMP(k), PP, WPRODC); o[pc++] = enc_sext(SUMP(k) + WPRODC, PP + WPRODC - 1, WSUM - WPRODC);
  }
  return pc;
}
// ---- window sums ----
// (a) build_pyr_box: ONE separable box pass (taps x taps, taps in {3, 5}, taps `spacing` PEs apart, zero outside
//     the array; C: box_pass) on the five 26-plane sums SUMP(0..4). Every tap is chained from the previous one
//     (spacing hops), so a 5-tap axis costs 2 x spacing NEWS per direction. Chain temps: CA(7) (the multiplier
//     guards, re-zeroed by every products kernel) and CA(8) (PP / GS, dead once the products are summed).
//     Bound of the sums (26 planes = |S| < 2^25): coarse products |IX IT| <= 511 * 1022 = 522,242, so a 3x3
//     box <= 4.7M and a 5x5 box <= 13.1M in the adversarial worst case (a checkerboard at the gradient spacing
//     with the warp saturated the other way). The fine level's |ix it| <= 255 * 510 and 81 taps (9 px x 9 PEs)
//     give <= 10.5M.
constexpr int BXT_ = CA(7), BXT2_ = CA(8);
static_assert(BXT_ + WSUM <= CA(7) + 45 && BXT2_ + WSUM <= CA(8) + 45, "box chain temps");
inline int build_pyr_box(uint32_t *o, int spacing, int taps) {
  int pc = 0;
  o[pc++] = enc_setp();
  const int h = taps / 2;
  for (int k = 0; k < 5; ++k) {
    const int S = SUMP(k);
    o[pc++] = enc_mov(BT0, S, WSUM);                                       // rows: BT0 = S + S(x +- d spacing)
    for (int sgn = 0; sgn < 2; ++sgn) {
      int cur = S;
      for (int d = 1; d <= h; ++d) {
        const int nxt = (d & 1) ? BT1 : BXT2_;
        pc = pe_chain(o, pc, cur, nxt, BXT_, WSUM, 0, sgn ? -spacing : +spacing); o[pc++] = enc_add(BT0, nxt, WSUM); cur = nxt;
      }
    }
    o[pc++] = enc_mov(S, BT0, WSUM);                                       // columns: S = BT0 + BT0(y +- d spacing)
    for (int sgn = 0; sgn < 2; ++sgn) {
      int cur = BT0;
      for (int d = 1; d <= h; ++d) {
        const int nxt = (d & 1) ? BT1 : BXT2_;
        pc = pe_chain(o, pc, cur, nxt, BXT_, WSUM, sgn ? -spacing : +spacing, 0); o[pc++] = enc_add(S, nxt, WSUM); cur = nxt;
      }
    }
  }
  return pc;
}
// (b) build_pyr_norm: block-floating-point normalisation of the windowed sums to the 12-bit S'
inline int build_pyr_norm(uint32_t *o) {
  // Block floating point on the five 26-plane sums: k = clamp(L - (WS - 2), 0, KMAX) with L the leading bit of
  // max |S|; SP[i] = S_i >> k (12 planes). The shift is applied as four predicated IN-PLACE stages (8, 4, 2, 1
  // planes, dst below src, ascending plane sweep) on the sums and on the prefix-OR R, so each stage costs
  // (26 - st) planes per field instead of one 12-plane copy per possible k.
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_abs(BT0, SUMP(0), WSUM);
  for (int k = 1; k < 5; ++k) { o[pc++] = enc_abs(BT1, SUMP(k), WSUM); o[pc++] = enc_or(BT0, BT1, WSUM); }
  o[pc++] = enc_mov(BT1 + 25, BT0 + 25, 1);
  for (int j = 24; j >= 0; --j) { o[pc++] = enc_mov(BT1 + j, BT0 + j, 1); o[pc++] = enc_or(BT1 + j, BT1 + j + 1, 1); }   // R[j] = OR of bits j..25
  o[pc++] = enc_movi(BT1 + WSUM, 0, 8);                                                    // R[26..33] = 0: the staged shifts read them
  for (int st : {8, 4, 2, 1}) {                                                            // k >= st  <=>  R[WS - 1 + st] after the previous stages
    o[pc++] = enc_movp(BT1 + (WS - 2) + st);                                             // k = L - (WS - 2) >= st  <=>  R[WS - 2 + st]
    for (int i = 0; i < 5; ++i) o[pc++] = enc_mov(SUMP(i), SUMP(i) + st, WSUM - st);
    o[pc++] = enc_mov(BT1, BT1 + st, std::min(32, WSUM + 8 - st));                        // R follows (its zero tail covers every later read)
    o[pc++] = enc_setp();
  }
  const int SP[5] = {SXX_, SYY_, SXY_, SXT_, SYT_};
  for (int i = 0; i < 5; ++i) o[pc++] = enc_mov(SP[i], SUMP(i), WS);
  return pc;
}

// TN1 = clamp(F, lo, hi) (wf + 1 planes); temps TN2, ACC
inline int emit_clamp_w(uint32_t *o, int pc, int F, int wf, int lo, int hi) {
  o[pc++] = enc_mov(TN1, F, wf); o[pc++] = enc_movi(TN1 + wf, 0, 1);
  pc = movi_wide(o, pc, TN2, lo, wf + 1); o[pc++] = enc_mov(ACC, TN1, wf + 1); o[pc++] = enc_sub(ACC, TN2, wf + 1);   // F - lo < 0 ?
  o[pc++] = enc_movp(ACC + wf); o[pc++] = enc_mov(TN1, TN2, wf + 1); o[pc++] = enc_setp();
  pc = movi_wide(o, pc, TN2, hi, wf + 1); o[pc++] = enc_mov(ACC, TN2, wf + 1); o[pc++] = enc_sub(ACC, TN1, wf + 1);   // hi - F < 0 ?
  o[pc++] = enc_movp(ACC + wf); o[pc++] = enc_mov(TN1, TN2, wf + 1); o[pc++] = enc_setp();
  return pc;
}

// ---- c4. field after a solve from the unwarped image: F = bias + q ----
// F: `wf` planes, q at QU_/QV_ (9-bit signed Q.7)
inline int build_pyr_cfield(uint32_t *o, int fu, int fv, int wf, int bias) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis = 0; axis < 2; ++axis) {
    const int q = axis ? QV_ : QU_, F = axis ? fv : fu;
    o[pc++] = enc_mov(QUS_, q, 9); o[pc++] = enc_sext(QUS_ + 9, q + 8, wf + 1 - 9);            // q sign-extended to wf+1
    pc = movi_wide(o, pc, F, bias, wf);
    o[pc++] = enc_add(F, QUS_, wf);
  }
  return pc;
}
// L2 -> L1 (in place, the level-2 field is FU_/FV_ with bias 512): F = 2048 + 3 (F - 512) = 3 F + 512 (12 bits, no clip:
// 3 x 896 + 512 < 4096 for the largest level-2 value, as the C); L1 -> full: F = clip(3 F1 - 4096, 0, 4095)
inline int build_pyr_handover(uint32_t *o, bool from_l2) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis = 0; axis < 2; ++axis) {
    const int F1 = axis ? FV_ : FU_;
    if (from_l2) {
      o[pc++] = enc_mov(TN1, F1, 12); o[pc++] = enc_movi(TN1 + 12, 0, 1);                                       // F (13)
      o[pc++] = enc_movi(TN2, 0, 1); o[pc++] = enc_mov(TN2 + 1, F1, 12);                                        // 2 F (13)
      o[pc++] = enc_add(TN1, TN2, 13); o[pc++] = enc_addi(TN1, 512, 13);
      o[pc++] = enc_mov(F1, TN1, 12);
    } else {
      o[pc++] = enc_mov(TN1, F1, 12); o[pc++] = enc_movi(TN1 + 12, 0, 2);                                       // F1 (14)
      o[pc++] = enc_movi(TN2, 0, 1); o[pc++] = enc_mov(TN2 + 1, F1, 12); o[pc++] = enc_movi(TN2 + 13, 0, 1);   // 2 F1 (14)
      o[pc++] = enc_add(TN1, TN2, 14);
      o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_movi(TN2 + 12, 1, 1); o[pc++] = enc_sub(TN1, TN2, 14);     // - 4096 (signed 14)
      o[pc++] = enc_movp(TN1 + 13); o[pc++] = enc_movi(TN1, 0, 14); o[pc++] = enc_setp();                      // < 0 -> 0
      o[pc++] = enc_movp(TN1 + 12); o[pc++] = enc_movi(TN1, 1023, 10); o[pc++] = enc_movi(TN1 + 10, 3, 2); o[pc++] = enc_setp();   // >= 4096 -> 4095
      o[pc++] = enc_mov(F1, TN1, 12);
    }
  }
  return pc;
}

// ---- edge flags: 1-hop (EDGE_) and 3-hop (EDGE3_) border flags of the PE grid ----------------
inline int build_pyr_edges(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  o[pc++] = enc_movi(T1, 1, 1); o[pc++] = enc_movi(ONES_, 1, 1);
  const int dy[4] = {-1, +1, 0, 0}, dx[4] = {0, 0, -1, +1};
  for (int i = 0; i < 4; ++i) {
    o[pc++] = enc_news(EDGE_ + i, T1, dy[i] ? news_dir(dy[i], 0) : news_dir(0, dx[i]), 1); o[pc++] = enc_xori(EDGE_ + i, 1, 1);
    pc = pe_chain(o, pc, T1, EDGE3_ + i, TN1, 1, 3 * dy[i], 3 * dx[i]); o[pc++] = enc_xori(EDGE3_ + i, 1, 1);
  }
  return pc;
}

// ---- field smoothing schedules, medians, level-2 presmooth ----
// One sshift kernel per distinct (axis, s) + one blend serve every schedule entry of every level.
// Neighbour fetch s PEs away along `axis` (0 = y, 1 = x) for BOTH fields into the packed buffers LO_ (y - s / x - s) and
// HI_ (y + s / x + s): hop 1 reads FU_, FV_ and the ones plane, hops 2..s ping-pong 29-plane NEWS words (a 2-word REPEAT
// body {news(T, D), news(D, T)} for the pairs, so the word count does not grow with s). The chained ones plane (+28) is 1
// where the neighbour exists; where it is 0 the value is the zero-fill and `bias_bit` decides the outside rule:
//   bias_bit < 0 : replicate (copy the centre value, the binomial rounds);  bias_bit = b : set bit b (= the bias, the medians)
inline int emit_chain_s(uint32_t *o, int pc, int dir, int dst, int tmp, int s) {
  const int n = s - 1, m = n / 2, first = (n & 1) ? tmp : dst, other = (n & 1) ? dst : tmp;
  o[pc++] = enc_news(first, FU_, dir, WF); o[pc++] = enc_news(first + SOFF_V, FV_, dir, WF); o[pc++] = enc_news(first + SOFF_F, ONES_, dir, 1);
  o[pc++] = enc_movi(first + WF, 0, 2); o[pc++] = enc_movi(first + SOFF_V + WF, 0, 2);
  if (m >= 2) { o[pc++] = enc_repeat_hdr(m - 1, 1); o[pc++] = enc_repeat_strides(0, 0); }
  if (m >= 1) { o[pc++] = enc_news(other, first, dir, SW); o[pc++] = enc_news(first, other, dir, SW); }
  if (n & 1) o[pc++] = enc_news(dst, tmp, dir, SW);
  return pc;
}
inline int emit_sfetch(uint32_t *o, int pc, int axis, int s, int bias_bit) {
  for (int side = 0; side < 2; ++side) {
    const int d = side ? +1 : -1, dir = axis == 0 ? news_dir(d, 0) : news_dir(0, d), dst = side ? HI_ : LO_;
    pc = emit_chain_s(o, pc, dir, dst, SA_, s);
    o[pc++] = enc_xori(dst + SOFF_F, 1, 1); o[pc++] = enc_movp(dst + SOFF_F);                   // outside
    if (bias_bit < 0) { o[pc++] = enc_mov(dst, FU_, WF); o[pc++] = enc_mov(dst + SOFF_V, FV_, WF); }
    else { o[pc++] = enc_movi(dst + bias_bit, 1, 1); o[pc++] = enc_movi(dst + SOFF_V + bias_bit, 1, 1); }
    o[pc++] = enc_setp();
  }
  return pc;
}
inline int build_pyr_sshift(uint32_t *o, int axis, int s) {
  int pc = 0;
  o[pc++] = enc_setp();
  return emit_sfetch(o, pc, axis, s, -1);
}
// F = (lo + 2 F + hi + 2) >> 2 for both fields (14-bit accumulator)
inline int build_pyr_sblend_base(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis = 0; axis < 2; ++axis) {
    const int F = axis ? FV_ : FU_, off = axis ? SOFF_V : 0;
    o[pc++] = enc_movi(ACC, 0, 1); o[pc++] = enc_mov(ACC + 1, F, WF); o[pc++] = enc_movi(ACC + 13, 0, 1);   // 2 F
    o[pc++] = enc_addi(ACC, 2, 14);
    o[pc++] = enc_add(ACC, LO_ + off, 14); o[pc++] = enc_add(ACC, HI_ + off, 14);
    o[pc++] = enc_mov(F, ACC + 2, WF);
  }
  return pc;
}
// separable median of 3 (x then y), taps s apart, a neighbour outside = bias (bias a power of two = 1 << bias_bit).
// med3(lo, c, hi) = max(min(lo, c), min(max(lo, c), hi)) = c when (lo < c) == (c < hi), else lo when (lo < c) != (lo < hi), else hi
inline int emit_med3(uint32_t *o, int pc, int F, int off) {
  const int S1 = MS_, S2 = MS_ + 1, S3 = MS_ + 2, G = MS_ + 3, LO = LO_ + off, HI = HI_ + off;
  o[pc++] = enc_mov(MC_, F, WF); o[pc++] = enc_movi(MC_ + WF, 0, 1);                                              // c (13)
  o[pc++] = enc_mov(MD_, LO, 13); o[pc++] = enc_sub(MD_, MC_, 13); o[pc++] = enc_mov(S1, MD_ + 12, 1);          // lo < c
  o[pc++] = enc_mov(MD_, MC_, 13); o[pc++] = enc_sub(MD_, HI, 13); o[pc++] = enc_mov(S2, MD_ + 12, 1);          // c < hi
  o[pc++] = enc_mov(MD_, LO, 13); o[pc++] = enc_sub(MD_, HI, 13); o[pc++] = enc_mov(S3, MD_ + 12, 1);           // lo < hi
  o[pc++] = enc_mov(G, S1, 1); o[pc++] = enc_xor(G, S3, 1);                                                      // g = s1 ^ s3
  o[pc++] = enc_xor(S1, S2, 1);                                                                                   // e = s1 ^ s2
  o[pc++] = enc_and(G, S1, 1);
  o[pc++] = enc_movp(S1); o[pc++] = enc_mov(F, HI, WF); o[pc++] = enc_setp();                                    // e: hi
  o[pc++] = enc_movp(G); o[pc++] = enc_mov(F, LO, WF); o[pc++] = enc_setp();                                     // e & g: lo
  return pc;
}
inline int build_pyr_median(uint32_t *o, int s, int bias) {
  int bias_bit = 0; while ((1 << bias_bit) < bias) ++bias_bit;
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis : {1, 0}) {
    pc = emit_sfetch(o, pc, axis, s, bias_bit);
    pc = emit_med3(o, pc, FU_, 0); pc = emit_med3(o, pc, FV_, SOFF_V);
  }
  return pc;
}
// level-2 image presmooth: A2 -> FU_, B2 -> FV_ (12 planes, values < 512), the s = 3 rounds run on the fields, copy back
inline int build_pyr_pre2_copy(uint32_t *o, bool in) {
  int pc = 0;
  o[pc++] = enc_setp();
  if (in) { o[pc++] = enc_mov(FU_, A2_, 10); o[pc++] = enc_movi(FU_ + 10, 0, 2); o[pc++] = enc_mov(FV_, B2_, 10); o[pc++] = enc_movi(FV_ + 10, 0, 2); }
  else { o[pc++] = enc_mov(A2_, FU_, 10); o[pc++] = enc_mov(B2_, FV_, 10); }
  return pc;
}

// ---- c6. coarse warp on the block grid: BWC = 2 x bilinear(B_l at the field) -----------------
// codes: Fc = clamp(F, bias +- kmax units) + 16; KC = (Fc - (bias - kmax*128)) >> 7 (0..2 kmax), W = (Fc >> 5) & 3
inline int emit_ccodes(uint32_t *o, int pc, int F, int wf, int bias, int kmax, int KC, int WC) {
  const int lo = bias - (kmax << QF), hi = bias + (kmax << QF);
  pc = emit_clamp_w(o, pc, F, wf, lo, hi);
  o[pc++] = enc_addi(TN1, 16, wf + 1);
  pc = movi_wide(o, pc, TN2, lo, wf + 1); o[pc++] = enc_sub(TN1, TN2, wf + 1);        // Fc - lo in [16, 2 kmax 128 + 16]
  o[pc++] = enc_mov(KC, TN1 + 7, 4); o[pc++] = enc_mov(WC, TN1 + 5, 2);
  return pc;
}
// the gathers and the blend from the codes KCU / WCU / KCV / WCV
inline int emit_cwarp_gather(uint32_t *o, int pc, int b_img, int s, int kmax) {
  // y stage: X0 = B(y + s k), X1 = B(y + s (k + 1)) with k = KC - kmax
  o[pc++] = enc_movi(X0c, 0, 10); o[pc++] = enc_movi(X1c, 0, 10);
  for (int c = 0; c <= 2 * kmax; ++c) {
    const int k = c - kmax;
    pc = emit_eq(o, pc, FLGc, KCV, c, 4);
    pc = pe_chain(o, pc, b_img, CHW_, CHW2_, 10, s * k, 0);       o[pc++] = enc_movp(FLGc); o[pc++] = enc_mov(X0c, CHW_, 10); o[pc++] = enc_setp();
    pc = pe_chain(o, pc, b_img, CHW_, CHW2_, 10, s * (k + 1), 0); o[pc++] = enc_movp(FLGc); o[pc++] = enc_mov(X1c, CHW_, 10); o[pc++] = enc_setp();
  }
  // x stage: Ya = X0(x + s k), Yb = X0(x + s (k+1)), Yc / Yd from X1
  for (int t : {YAc, YBc, YCc, YDc}) o[pc++] = enc_movi(t, 0, 10);
  for (int c = 0; c <= 2 * kmax; ++c) {
    const int k = c - kmax;
    pc = emit_eq(o, pc, FLGc, KCU, c, 4);
    pc = pe_chain(o, pc, X0c, CHW_, CHW2_, 10, 0, s * k);       o[pc++] = enc_movp(FLGc); o[pc++] = enc_mov(YAc, CHW_, 10); o[pc++] = enc_setp();
    pc = pe_chain(o, pc, X0c, CHW_, CHW2_, 10, 0, s * (k + 1)); o[pc++] = enc_movp(FLGc); o[pc++] = enc_mov(YBc, CHW_, 10); o[pc++] = enc_setp();
    pc = pe_chain(o, pc, X1c, CHW_, CHW2_, 10, 0, s * k);       o[pc++] = enc_movp(FLGc); o[pc++] = enc_mov(YCc, CHW_, 10); o[pc++] = enc_setp();
    pc = pe_chain(o, pc, X1c, CHW_, CHW2_, 10, 0, s * (k + 1)); o[pc++] = enc_movp(FLGc); o[pc++] = enc_mov(YDc, CHW_, 10); o[pc++] = enc_setp();
  }
  // R0 = 4 Ya + wx (Yb - Ya) (13 bits), R1 likewise; S = 4 R0 + wy (R1 - R0) (15); BWC = S >> 3
  for (int half = 0; half < 2; ++half) {
    const int A_ = half ? YCc : YAc, B_ = half ? YDc : YBc, Rr = half ? R1c : R0c;
    o[pc++] = enc_mov(DDc, B_, 10); o[pc++] = enc_movi(DDc + 10, 0, 2);
    o[pc++] = enc_mov(TN1, A_, 10); o[pc++] = enc_movi(TN1 + 10, 0, 2);
    o[pc++] = enc_sub(DDc, TN1, 12);                                                        // D (12-bit signed)
    o[pc++] = enc_movi(Rr, 0, 2); o[pc++] = enc_mov(Rr + 2, A_, 10); o[pc++] = enc_movi(Rr + 12, 0, 1);   // 4 Ya (13)
    o[pc++] = enc_mov(TN1, DDc, 12); o[pc++] = enc_sext(TN1 + 12, DDc + 11, 1);            // D sign-extended to 13
    o[pc++] = enc_movp(WCU); o[pc++] = enc_add(Rr, TN1, 13); o[pc++] = enc_setp();
    o[pc++] = enc_movp(WCU + 1); o[pc++] = enc_add(Rr + 1, DDc, 12); o[pc++] = enc_setp();
  }
  o[pc++] = enc_mov(D2c, R1c, 13); o[pc++] = enc_movi(D2c + 13, 0, 1);
  o[pc++] = enc_mov(TN1, R0c, 13); o[pc++] = enc_movi(TN1 + 13, 0, 1);
  o[pc++] = enc_sub(D2c, TN1, 14);                                                          // 14-bit signed
  o[pc++] = enc_movi(SSc, 0, 2); o[pc++] = enc_mov(SSc + 2, R0c, 13);                        // 4 R0 (15 planes)
  o[pc++] = enc_mov(TW15, D2c, 14); o[pc++] = enc_sext(TW15 + 14, D2c + 13, 1);              // D2 sign-extended to 15
  o[pc++] = enc_movp(WCV); o[pc++] = enc_add(SSc, TW15, 15); o[pc++] = enc_setp();
  o[pc++] = enc_movp(WCV + 1); o[pc++] = enc_add(SSc + 1, TW15, 14); o[pc++] = enc_setp();
  o[pc++] = enc_mov(BWC_, SSc + 3, 10);
  return pc;
}

// ---- level-1 integer PE shift ----
// Per PE, K1 = clip((F - 2048 + 64) >> 7, -6, 6) from the 12-bit level-1 field; B1 is gathered EXACTLY in two stages
// (rows by K1v, then the columns of the row-gathered image by K1u: C xr / bs1, numpy gather_axis(gather_axis(b, Kv, 0),
// Ku, 1)) through a running unpredicated NEWS chain selected under the flag (K1 == +-h) after hop h; the warp then
// reads BS1 with the residual Fr = F - 128 K1 (codes / clamp of warp_grid with kmax1, bias 2048), and the field update
// after the solve uses base = 128 K1 + qbase(Fr) (C: the `shifted` branch). K1 is a pure function of the field, which
// is untouched until that update, so cfield recomputes it instead of keeping the codes alive across the solve.
constexpr int K1MAX_ = 6;
constexpr int K1U6_ = CB(0), K1V6_ = CB(0) + 4;     // K1 + 6 (0..12), 4 planes each: the solve chunk, dead between the divide and the next window
constexpr int FR_ = CB(1);                          // Fr = F - 128 K1 (12 planes; in [768, 3327])
constexpr int BS1_ = Q(0);                          // B1 shifted per PE by (K1v, K1u) (10 planes: 9 bits + zero); region 0's Q chunk is free until the fine block shift (F_BS)
constexpr int XR1_ = X0c;                           // the row-gathered image (dead once the warp's own y stage writes X0c)
static_assert(K1V6_ + 4 <= KU_ && FR_ + WF <= KV_, "K1 codes / Fr vs the fine block-shift codes");
static_assert(BS1_ + 10 <= CB(0) && BS1_ >= 0 * RS + F_BW4 + 10, "BS1 in region 0's Q chunk");
static_assert(FR_ != TN1 && FR_ != TN2 && FR_ != ACC && K1U6_ != FR_, "K1 temps distinct from the clamp temps");
// K6 = K1 + 6 (4 planes) and FR = F - 128 K1 (12 planes) from the 12-bit field F; temps TN1 (14), TN2 (12 of 14)
inline int emit_k1(uint32_t *o, int pc, int F, int K6, int FR) {
  o[pc++] = enc_mov(TN1, F, WF); o[pc++] = enc_movi(TN1 + WF, 0, 1);                      // TN1 = F - 1984 (13-bit signed)
  o[pc++] = enc_subi(TN1, 1023, 13); o[pc++] = enc_subi(TN1, 961, 13);
  o[pc++] = enc_mov(TN2, TN1 + 7, 6); o[pc++] = enc_addi(TN2, 6, 6);                       // TN2 = floor(. / 128) + 6 in [-10, 22] (6-bit signed)
  o[pc++] = enc_mov(TN2 + 6, TN2, 6); o[pc++] = enc_subi(TN2 + 6, 13, 6); o[pc++] = enc_xori(TN2 + 11, 1, 1);   // 1 where TN2 >= 13
  o[pc++] = enc_movp(TN2 + 11); o[pc++] = enc_movi(TN2, 12, 6); o[pc++] = enc_setp();      // clip high: 12
  o[pc++] = enc_movp(TN2 + 5); o[pc++] = enc_movi(TN2, 0, 6); o[pc++] = enc_setp();        // clip low: 0
  o[pc++] = enc_mov(K6, TN2, 4);
  o[pc++] = enc_mov(TN1, F, WF); o[pc++] = enc_movi(TN1 + WF, 0, 2); o[pc++] = enc_addi(TN1, 768, 14);   // FR = F + 768 - 128 K6 (14-bit)
  o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_mov(TN2 + 7, K6, 4); o[pc++] = enc_sub(TN1, TN2, 14);
  o[pc++] = enc_mov(FR, TN1, WF);
  return pc;
}
// dst = src gathered along one axis by the PE's own K1 (code field K6): dst = src where K1 == 0, then for each
// direction a running chain (hop h = src moved h PEs, zero-fill) selected into dst where K1 == +-h
inline int emit_k1_gather(uint32_t *o, int pc, int src, int dst, int K6, int axis) {
  o[pc++] = enc_mov(dst, src, 10);
  for (int sgn = 0; sgn < 2; ++sgn) {
    const int d = sgn ? -1 : +1, dir = axis ? news_dir(0, d) : news_dir(d, 0);
    int cur = src;
    for (int h = 1; h <= K1MAX_; ++h) {
      const int nxt = (h & 1) ? CHW_ : CHW2_;
      o[pc++] = enc_news(nxt, cur, dir, 10);
      pc = emit_eq(o, pc, FLGc, K6, K1MAX_ + d * h, 4);
      o[pc++] = enc_movp(FLGc); o[pc++] = enc_mov(dst, nxt, 10); o[pc++] = enc_setp();
      cur = nxt;
    }
  }
  return pc;
}
// the level-1 warp around the PE shift: codes from Fr, BS1 = B1 gathered by (K1v, K1u), then the plain gather + blend
inline int build_pyr_cwarp_k1(uint32_t *o, int kmax) {
  int pc = 0;
  o[pc++] = enc_setp();
  pc = emit_k1(o, pc, FU_, K1U6_, FR_); pc = emit_ccodes(o, pc, FR_, WF, BIAS1, kmax, KCU, WCU);
  pc = emit_k1(o, pc, FV_, K1V6_, FR_); pc = emit_ccodes(o, pc, FR_, WF, BIAS1, kmax, KCV, WCV);
  pc = emit_k1_gather(o, pc, B1_, XR1_, K1V6_, 0);
  pc = emit_k1_gather(o, pc, XR1_, BS1_, K1U6_, 1);
  return emit_cwarp_gather(o, pc, BS1_, 1, kmax);
}
// the level-1 field update after a shifted warp: F = 128 K1 + qbase(Fr) + q
inline int build_pyr_cfield_k1(uint32_t *o, int kmax) {
  int pc = 0;
  o[pc++] = enc_setp();
  const int lo = BIAS1 - (kmax << QF), hi = BIAS1 + (kmax << QF);
  for (int axis = 0; axis < 2; ++axis) {
    const int q = axis ? QV_ : QU_, F = axis ? FV_ : FU_, K6 = axis ? K1V6_ : K1U6_;
    o[pc++] = enc_mov(QUS_, q, 9); o[pc++] = enc_sext(QUS_ + 9, q + 8, WF + 1 - 9);      // q sign-extended to 13
    pc = emit_k1(o, pc, F, K6, FR_);
    pc = emit_clamp_w(o, pc, FR_, WF, lo, hi);                                            // TN1 = clamp(Fr) (13 planes)
    o[pc++] = enc_addi(TN1, 16, WF + 1); o[pc++] = enc_movi(TN1, 0, 5);                   // qbase(Fr)
    o[pc++] = enc_movi(TN2, 0, WF + 1); o[pc++] = enc_mov(TN2 + 7, K6, 4); o[pc++] = enc_add(TN1, TN2, WF + 1);
    o[pc++] = enc_subi(TN1, 768, WF + 1);                                                 // + 128 K1 (in [1024, 3072])
    o[pc++] = enc_mov(F, TN1, WF);
    o[pc++] = enc_add(F, QUS_, WF);
  }
  return pc;
}

// ---- f1. K + 4 per PE and the block shift of B into F_BS -----------------------------------
inline int build_pyr_kladder(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis = 0; axis < 2; ++axis) {
    const int F = axis ? FV_ : FU_, K = axis ? KV_ : KU_;
    o[pc++] = enc_mov(TN1, F, 12); o[pc++] = enc_movi(TN1 + 12, 0, 2);                    // E = F - 320 (14-bit signed)
    o[pc++] = enc_subi(TN1, 320, 14);
    o[pc++] = enc_movi(K, 0, 4);
    for (int j = 0; j < 8; ++j) {
      o[pc++] = enc_subi(TN1, 384, 14);
      o[pc++] = enc_mov(TN2, TN1 + 13, 1); o[pc++] = enc_xori(TN2, 1, 1);                  // E - 384 (j+1) >= 0
      o[pc++] = enc_movp(TN2); o[pc++] = enc_addi(K, 1, 4); o[pc++] = enc_setp();
    }
  }
  // per-PE flags (K == c) for c = -4..-1, 1..4 (codes 0..3, 5..8): u flags in T1 + 0..7, v flags in T2 + 0..7
  for (int axis = 0; axis < 2; ++axis) {
    const int K = axis ? KV_ : KU_, FL = axis ? T2 : T1;
    for (int c = 0; c <= 8; ++c) {
      if (c == 4) continue;
      pc = emit_eq(o, pc, T3, K, c, 4);
      o[pc++] = enc_mov(FL + (c < 4 ? c : c - 1), T3, 1);
    }
  }
  return pc;
}
// exact per-block shift of the frame B (two stages, y then x, as numpy gather_axis(gather_axis(b, 3 Kv, 0), 3 Ku, 1);
// a block is one PE, so K blocks = K PE hops = 3 K px): a running unpredicated NEWS chain of the source (all
// regions, one PE per hop, zero-fill at the edge) is selected into the destination at hops 1..4 where the PE's K
// equals +-1..+-4 (the x stage reads the neighbour's row-shifted value, exactly the semantics the spec models).
//   axis 0 (y): B (F_S1) -> BSY (region-relative 16..23);  axis 1 (x): BSY -> F_BS (71..78)
constexpr int F_BSY = 16;
inline int build_pyr_kshift(uint32_t *o, int axis) {
  int pc = 0;
  o[pc++] = enc_setp();
  const int src = axis ? F_BSY : F_S1, dst = axis ? F_BS : F_BSY, FL = axis ? T1 : T2;   // x uses Ku (T1), y uses Kv (T2)
  pc = repV(o, pc, L3, enc_mov(L3.a(0, dst), L3.a(0, src), 8));                            // K == 0: unshifted
  for (int sgn = 0; sgn < 2; ++sgn) {
    const int d = sgn ? -1 : +1, dir = axis ? news_dir(0, d) : news_dir(d, 0);
    int cur = src;
    for (int h = 1; h <= KMAXB; ++h) {
      const int nxt = (h & 1) ? 42 : 50;                                                   // ping-pong temps (region-relative)
      pc = repV(o, pc, L3, enc_news(L3.a(0, nxt), L3.a(0, cur), dir, 8));
      const int k = d * h, c = k + 4;                                                      // K == k  <=>  code c
      o[pc++] = enc_movp(FL + (c < 4 ? c : c - 1));
      pc = repV(o, pc, L3, enc_mov(L3.a(0, dst), L3.a(0, nxt), 8));
      o[pc++] = enc_setp();
      cur = nxt;
    }
  }
  return pc;
}

// ---- f2. 12-bit upsample of the total field, residual around the block shift, quarter codes ----
// temps t1 (14 planes) / t2 (12+) are stage-specific: the output stage fills CA(r)+20..43 of every region
inline int emit_blend12(uint32_t *o, int pc, int dst, int P, int nb, int t1) {   // dst = (3P + nb + 2) >> 2, 12-plane fields
  o[pc++] = enc_movi(ACC, 0, 1); o[pc++] = enc_mov(ACC + 1, P, WF); o[pc++] = enc_movi(ACC + 13, 0, 1);
  o[pc++] = enc_addi(ACC, 2, 14);
  o[pc++] = enc_mov(t1, P, WF); o[pc++] = enc_movi(t1 + WF, 0, 2); o[pc++] = enc_add(ACC, t1, 14);
  o[pc++] = enc_mov(t1, nb, WF); o[pc++] = enc_add(ACC, t1, 14);
  o[pc++] = enc_mov(dst, ACC + 2, WF);
  return pc;
}
inline int emit_rows12(uint32_t *o, int pc, int P, int t1, int t2) {
  o[pc++] = enc_news(t2, P, news_dir(-1, 0), WF); o[pc++] = enc_movp(EDGE_N_); o[pc++] = enc_mov(t2, P, WF); o[pc++] = enc_setp();
  pc = emit_blend12(o, pc, RV0_, P, t2, t1);
  o[pc++] = enc_news(t2, P, news_dir(+1, 0), WF); o[pc++] = enc_movp(EDGE_S_); o[pc++] = enc_mov(t2, P, WF); o[pc++] = enc_setp();
  pc = emit_blend12(o, pc, RV2_, P, t2, t1);
  return pc;
}
inline int emit_region_value12(uint32_t *o, int pc, int P, int r, int ut, int t1, int t2) {
  const int ry = r / R, rx = r % R;
  const int src = ry == 0 ? RV0_ : ry == 1 ? P : RV2_;
  if (rx == 1) { o[pc++] = enc_mov(ut, src, WF); return pc; }
  o[pc++] = enc_news(t2, src, news_dir(0, rx - 1), WF); o[pc++] = enc_movp(rx == 0 ? EDGE_W_ : EDGE_E_); o[pc++] = enc_mov(t2, src, WF); o[pc++] = enc_setp();
  return emit_blend12(o, pc, ut, src, t2, t1);
}
// DT = T + CC (14-bit signed) clamped to [256, 768], + 16: planes 7..9 = k + 4, 5..6 = w, 5..9 = FQ
inline int emit_resid_codes(uint32_t *o, int pc, int T, int CC) {
  o[pc++] = enc_mov(DT_, T, WF); o[pc++] = enc_movi(DT_ + WF, 0, 2);
  o[pc++] = enc_add(DT_, CC, 14);
  o[pc++] = enc_mov(TN1, DT_, 14); o[pc++] = enc_subi(TN1, 256, 14);
  o[pc++] = enc_movp(TN1 + 13); o[pc++] = enc_movi(DT_, 256, 14); o[pc++] = enc_setp();
  o[pc++] = enc_movi(TN1, 768, 14); o[pc++] = enc_sub(TN1, DT_, 14);
  o[pc++] = enc_movp(TN1 + 13); o[pc++] = enc_movi(DT_, 768, 14); o[pc++] = enc_setp();
  o[pc++] = enc_addi(DT_, 16, 14);
  return pc;
}
inline int build_pyr_split_base(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  // CC = -384 (K + 4) per axis (14-bit signed, the width the residual add reads): Fres = T - 384 Kc = T + CC
  for (int axis = 0; axis < 2; ++axis) {
    const int K = axis ? KV_ : KU_, CC = axis ? CCV_ : CCU_;
    o[pc++] = enc_movi(CC, 0, 14);
    o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_mov(TN2 + 7, K, 4); o[pc++] = enc_sub(CC, TN2, 14);
    o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_mov(TN2 + 8, K, 4); o[pc++] = enc_sub(CC, TN2, 14);
  }
  for (int axis = 0; axis < 2; ++axis) {
    const int P = axis ? FV_ : FU_, CC = axis ? CCV_ : CCU_, KCf = axis ? F_KY : F_KX, WCf = axis ? F_WY : F_WX, FQ = axis ? FQ_V : FQ_U;
    // the PE's own centre residual code
    pc = emit_resid_codes(o, pc, P, CC); o[pc++] = enc_mov(FQ, DT_ + 5, 5);
    pc = emit_rows12(o, pc, P, TN1, TN2);
    for (int r = 0; r < NREG; ++r) {
      pc = emit_region_value12(o, pc, P, r, UT12_, TN1, TN2);
      pc = emit_resid_codes(o, pc, UT12_, CC);
      o[pc++] = enc_mov(L3.a(r, KCf), DT_ + 7, 3); o[pc++] = enc_mov(L3.a(r, WCf), DT_ + 5, 2);
    }
  }
  return pc;
}

// ---- f4. F = 384 (K + 4) + (FQ << 5) + q, clipped to [0, 4095] ------------------------------
inline int build_pyr_ffield(uint32_t *o) {
  int pc = 0;
  o[pc++] = enc_setp();
  for (int axis = 0; axis < 2; ++axis) {
    const int q = axis ? QV_ : QU_, F = axis ? FV_ : FU_, FQ = axis ? FQ_V : FQ_U, K = axis ? KV_ : KU_;
    o[pc++] = enc_movi(TN1, 0, 14); o[pc++] = enc_mov(TN1 + 7, K, 4);
    o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_mov(TN2 + 8, K, 4); o[pc++] = enc_add(TN1, TN2, 14);   // 384 Kc
    o[pc++] = enc_movi(TN2, 0, 14); o[pc++] = enc_mov(TN2 + 5, FQ, 5); o[pc++] = enc_add(TN1, TN2, 14);  // + FQ << 5
    o[pc++] = enc_mov(QUS_, q, 9); o[pc++] = enc_sext(QUS_ + 9, q + 8, 5); o[pc++] = enc_add(TN1, QUS_, 14);   // + q
    o[pc++] = enc_movp(TN1 + 13); o[pc++] = enc_movi(TN1, 0, 14); o[pc++] = enc_setp();
    o[pc++] = enc_movp(TN1 + 12); o[pc++] = enc_movi(TN1, 1023, 10); o[pc++] = enc_movi(TN1 + 10, 3, 2); o[pc++] = enc_setp();
    o[pc++] = enc_mov(F, TN1, WF);
  }
  return pc;
}

}  // namespace pyr
}  // namespace optical_flow
