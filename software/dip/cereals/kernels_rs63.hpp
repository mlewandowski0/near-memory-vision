// software/dip/cereals/kernels_rs63.hpp -- the measured cereals-v1 DIP program: S10 in RS = 63 planes per
// region, for R = 4 (16 virtual pixels per PE: 240x240 on the 60 x 60 iob60 array, 192x192 on the 48 x 48 array),
// bit-exact with the S10 reference (../reference/reference.hpp, ../reference/reference.py).  kernels.hpp keeps the RS = 110 program (R = 1, 3; every setting) and the
// settings table, the geometry constants and the step order this file uses; this layout is S10 only, and main.cpp
// refuses R = 4 under any other setting (RS63_SUPPORTED).  16 x 63 = 1,008 planes: planes 1,008..1,022 are free and
// the build must put the driver's hazard-gap plane above them (-DCEREALS_GAP_PLANE=1023; the default 999 lies inside
// region 15's descriptor).
//
// Notation.  Region r of a PE holds virtual pixel (r / R, r % R) of the PE's R x R block; A(r, f) = r * RS + f.
// Every kernel works on all V = R*R regions at once (a REPEAT over the regions, stride RS), so a formula below is per
// virtual pixel p.  shift(X, dy, dx)(p) = X(p + (dy, dx)), ZERO outside the n x n frame (the reference's rule).
// Widths are two's complement unless noted; "exact" means the value range fits the planes, so the modular bit-serial
// arithmetic is the integer arithmetic.  The value ranges come from the 8-bit image: |I - shift(I)| <= 255.
//
// One frame, in the order of the io-boost command list (main.cpp, dip_iob::Path::build_frame_list):
//   layout    k_start, k_sdesc (uploaded per frame), 20 layout dilation steps, k_m2_init, 12 exclusion steps
//             (interleaved with the 16 input LDGs k_ldg, which write I)
//   response  k_blur, k_response                      MAP = descriptor response (12 bits + sign)
//   isolation k_isomax, k_gate                        ISO = MAP - max of MAP over the 16-point ring; CGATE
//   tracking  k_trk, k_lmt_flags, k_lmt, k_track      2 rounds of W,E,N,S hill climbing on TRK''; survival
//   detection k_mask_map, k_max, k_detect             births at isolated 5x5 maxima outside the exclusion
//   end       k_end                                   F = tracked | born
//   readback  k_stg_f x 2 (timed), k_stg_desc x 16 (checking only)
//
// Plane map per region.  Offsets 13..51 are one transient block, re-used stage by stage; the persistent state is X1,
// DESC, F, BM.  The study research/paper/cereals_v1_2026_10/studies/2026-10-24_dip_plane_lifetimes.md derives it
// (peak 63 live planes per pixel, in k_isomax).
//
//   planes   contents (live from -> to)
//   0..12    layout temps M 0, T0 1, T1 2, NF 3 (k_start -> the last dilation step); then MAP, the response (12 bits +
//            sign plane; k_response -> k_detect, masked by k_mask_map)
//   13..51   response   I 13..21 (image + zero ninth plane; LDG'd during the layout), Q 22..30, P 31..42
//            isolation  ANN 13..25 (k_isomax; ISO in place from k_gate to k_trk), MXI 26..38, SCI 39..51,
//                       GT 26..39 (compare temp of k_gate / k_trk), CGATE 50 (k_gate -> k_detect)
//            tracking   TRK 29..44 (k_trk -> k_lmt_flags), PARK 49 (k_trk -> k_track), SC16 13..28, G 45..48
//                       (k_lmt_flags -> k_lmt), TIN 13, TOUT 14, TNOT 15, CTRK 51 (k_lmt -> k_end)
//            detection  MX 13..25, SC 26..38, NEWP 39 (k_detect -> k_end)
//   52       X1: the birth exclusion M2 (k_m2_init -> k_detect)
//   53..60   DESC, the descriptor (persistent)
//   61       F, the feature plane (persistent)
//   62       BM, the border mask (persistent, loaded once per tracker start)
//
// Changes against kernels.hpp's RS = 110 program (S10 only; all bit-exact):
//   * exact widths: response/map 12 bits (+1 sign plane), isolation 13, tracking objective 15 (+1 sign);
//   * no full-width temp T: max(dst, sh) is done as  sh -= dst; dst += sh where sh >= 0  (D in place),
//     the response difference is formed in place in the shifted copy, the LMT sign in the shift scratch;
//   * no Z (2T is "RSP+1 -= P"), no X2 (MOVP BM + INVP), no IDESC (S10 keeps the search code), no PAD
//     field (the image carries a zero ninth plane that every 9-plane shift copies);
//   * tracking runs before the 5x5 maximum, so ISO dies before the map's window maximum needs scratch;
//   * the tracking objective is TRK'' = 2 (ISO + (hyst>>2) F - 1024 !BM) + [hyst & 3] F, order-equivalent
//     to the original TRK = 4 ISO + hyst F - 4096 !BM (strict compares only; see k_trk);
//   * the map sentinel outside BM is -2048 (was -4096): every in-border map value is >= -2040, so the
//     5x5 maximum and the equality test at border-mask cells are unchanged.
#pragma once
#include "kernels.hpp"

namespace descriptor_in_pixel {
namespace rs63 {
using namespace cereals;
// The layout is written for S10's build columns (operands stay free).  Other settings compile, but main.cpp refuses
// to run this generator for them.
constexpr bool RS63_SUPPORTED = !SET.resp_li && SET.ring16 && SET.blur == 4 && SET.newdesc && SET.lmt == 2 &&
                                !SET.lmt_rule && SET.trk_iso && !SET.nolabel && SET.surv == 1 && !SET.birth_mag;

// ---- region layout (63 planes; the transient block 13..51 is re-used stage by stage) ----
constexpr int MAP = 0;      // 13  response (12 bits) + sign plane; layout temps M/LT0/LT1/NF before the response
constexpr int L_M = 0, L_T0 = 1, L_T1 = 2, L_NF = 3;
constexpr int I = 13;       // 9   image + zero ninth plane (response)
constexpr int Q = 22;       // 9   vertical-shift intermediate for the diagonals (response)
constexpr int P = 31;       // 12  shifted image -> -(I - P) sign-extended (response); 9 in the blur
constexpr int ANN = 13;     // 13  isolation-support maximum (isomax), then ISO in place (gate)
constexpr int MXI = 26;     // 13  map copy / row-column maxima (isomax)
constexpr int SCI = 39;     // 13  shift scratch / difference (isomax)
constexpr int GT = 26;      // 14  compare temp (gate, kill park)
constexpr int TRK = 29;     // 16  tracking objective TRK'' (trk, lmtflags)
constexpr int SC16 = 13;    // 16  shift scratch / difference (lmtflags)
constexpr int G = 45;       // 4   LMT move flags
constexpr int TIN = 13, TOUT = 14, TNOT = 15;   // LMT 1-bit temps
constexpr int PARK = 49;    // 1   kill bit (trk -> track)
constexpr int CGATE = 50;   // 1   isolation gate (gate -> detect)
constexpr int CTRK = 51;    // 1   tracked feature plane (lmt -> end)
constexpr int MX = 13;      // 13  5x5 maximum (max), then the equality reduction (detect)
constexpr int SC = 26;      // 13  shift scratch / difference (max)
constexpr int NEWP = 39;    // 1   births (detect -> end)
constexpr int X1 = 52;      // 1   birth exclusion M2 (layout -> detect)
constexpr int DESC = 53;    // 8   descriptor (persistent)
constexpr int F = 61;       // 1   feature plane (persistent)
constexpr int BM = 62;      // 1   border mask (persistent)
constexpr int RS = 63;
static_assert(16 * RS <= GAP_PLANE, "R = 4 must leave the driver's hazard-gap plane free: build with -DCEREALS_GAP_PLANE=1023");
static_assert(I + 9 <= Q && Q + 9 <= P && P + 12 <= X1, "response block");
static_assert(SCI + 13 <= X1 && TRK + 16 <= G && G + 4 <= PARK, "detect/track block");

inline uint32_t enc_invp() { return enc_raw(1, P_OP, 0x2, 0, 0); }

struct Gen63 {
  int R, V;
  explicit Gen63(int r) : R(r), V(r * r) {}   // R >= 3: every shift is one NEWS step (|d| <= 3 <= R)
  int A(int region, int field) const { return region * RS + field; }

  // ---- emit helpers (each appends words at o[pc..] and returns the new pc) ----
  // rep: one op on all V regions, a REPEAT whose dest and src stride by RS; a carry op (ADD, SUB, NEG, ...) gets the
  // SETP filler a REPEAT body must not end in a carry op.  rep_imm: the same for an immediate op (src stride 0, the
  // immediate does not stride).
  int rep(uint32_t *o, int pc, uint32_t word, bool carry = false) const {
    if (V == 1) { o[pc++] = word; return pc; }
    o[pc++] = enc_repeat_hdr(V - 1, carry ? 1 : 0);
    o[pc++] = enc_repeat_strides(RS, RS);
    o[pc++] = word;
    if (carry) o[pc++] = enc_setp();
    return pc;
  }
  int rep_imm(uint32_t *o, int pc, uint32_t word, bool carry = false) const {
    if (V == 1) { o[pc++] = word; return pc; }
    o[pc++] = enc_repeat_hdr(V - 1, carry ? 1 : 0);
    o[pc++] = enc_repeat_strides(RS, 0);
    o[pc++] = word;
    if (carry) o[pc++] = enc_setp();
    return pc;
  }
  static int news_dir(int dpy, int dpx) {
    if (dpy == 1) return NEWS_NORTH;
    if (dpy == -1) return NEWS_SOUTH;
    if (dpx == -1) return NEWS_EAST;
    return NEWS_WEST;
  }
  // single-axis virtual shift, 1 <= |d| <= R: dst(p) = src(p + (dy, dx)), zero-filled at the frame edge.  For a
  // horizontal shift the body holds one word per sub-column bx of a region row (a MOV from region (by, tx mod R) of
  // the same PE, or a NEWS hop from the neighbouring PE when tx leaves the block) and the REPEAT walks the R region
  // rows (stride R * RS); a vertical shift is the transpose.  R words + SETP filler per shift.
  int vshift1(uint32_t *o, int pc, int dy, int dx, int src_f, int dst_f, int bits) const {
    o[pc++] = enc_repeat_hdr(R - 1, R);
    if (dy == 0) {
      o[pc++] = enc_repeat_strides(R * RS, R * RS);
      for (int bx = 0; bx < R; ++bx) {
        const int tx = bx + dx, dpx = tx >= R ? 1 : (tx < 0 ? -1 : 0), sr = ((tx % R) + R) % R;
        if (dpx == 0) o[pc++] = enc_mov(A(bx, dst_f), A(sr, src_f), bits);
        else          o[pc++] = enc_news(A(bx, dst_f), A(sr, src_f), news_dir(0, dpx), bits);
      }
    } else {
      o[pc++] = enc_repeat_strides(RS, RS);
      for (int by = 0; by < R; ++by) {
        const int ty = by + dy, dpy = ty >= R ? 1 : (ty < 0 ? -1 : 0), sr = (((ty % R) + R) % R) * R;
        if (dpy == 0) o[pc++] = enc_mov(A(by * R, dst_f), A(sr, src_f), bits);
        else          o[pc++] = enc_news(A(by * R, dst_f), A(sr, src_f), news_dir(dpy, 0), bits);
      }
    }
    o[pc++] = enc_setp();
    return pc;
  }
  // vshift1 under a per-region predicate: each body word is preceded by MOVP(pred of its destination region).
  int pred_vshift1(uint32_t *o, int pc, int pred_plane, int dy, int dx, int src_f, int dst_f, int bits) const {
    o[pc++] = enc_repeat_hdr(R - 1, 2 * R);
    if (dy == 0) {
      o[pc++] = enc_repeat_strides(R * RS, R * RS);
      for (int bx = 0; bx < R; ++bx) {
        const int tx = bx + dx, dpx = tx >= R ? 1 : (tx < 0 ? -1 : 0), sr = ((tx % R) + R) % R;
        o[pc++] = enc_movp(A(bx, pred_plane));
        if (dpx == 0) o[pc++] = enc_mov(A(bx, dst_f), A(sr, src_f), bits);
        else          o[pc++] = enc_news(A(bx, dst_f), A(sr, src_f), news_dir(0, dpx), bits);
      }
    } else {
      o[pc++] = enc_repeat_strides(RS, RS);
      for (int by = 0; by < R; ++by) {
        const int ty = by + dy, dpy = ty >= R ? 1 : (ty < 0 ? -1 : 0), sr = (((ty % R) + R) % R) * R;
        o[pc++] = enc_movp(A(by * R, pred_plane));
        if (dpy == 0) o[pc++] = enc_mov(A(by * R, dst_f), A(sr, src_f), bits);
        else          o[pc++] = enc_news(A(by * R, dst_f), A(sr, src_f), news_dir(dpy, 0), bits);
      }
    }
    o[pc++] = enc_setp();
    return pc;
  }
  // 1-plane Boolean ops on all regions
  int not1(uint32_t *o, int pc, int d, int s) const { return rep(o, pc, enc_not(A(0, d), A(0, s), 1)); }
  int and1(uint32_t *o, int pc, int d, int s) const { return rep(o, pc, enc_and(A(0, d), A(0, s), 1)); }
  int or1 (uint32_t *o, int pc, int d, int s) const { return rep(o, pc, enc_or (A(0, d), A(0, s), 1)); }
  int mov1(uint32_t *o, int pc, int d, int s) const { return rep(o, pc, enc_mov(A(0, d), A(0, s), 1)); }
  // predicated all-region op; inv: the predicate is the complement of the plane (MOVP + INVP)
  int pred_op(uint32_t *o, int pc, int pred_plane, uint32_t word, bool carry, bool inv = false) const {
    o[pc++] = enc_repeat_hdr(V - 1, (carry ? 2 : 1) + (inv ? 1 : 0));
    o[pc++] = enc_repeat_strides(RS, RS);
    o[pc++] = enc_movp(A(0, pred_plane));
    if (inv) o[pc++] = enc_invp();
    o[pc++] = word;
    if (carry) o[pc++] = enc_setp();
    o[pc++] = enc_setp();
    return pc;
  }
  // dst = max(dst, sh), sh destroyed: sh -= dst; dst += sh where sh >= 0 (exact if the difference fits `bits`)
  int max_inplace(uint32_t *o, int pc, int dst_f, int sh_f, int bits) const {
    pc = rep(o, pc, enc_sub(A(0, sh_f), A(0, dst_f), bits), true);
    return pred_op(o, pc, sh_f + bits - 1, enc_add(A(0, dst_f), A(0, sh_f), bits), true, true);
  }

  // ---- kernels ----
  // Once per tracker start (the init list): every one of the 63 planes of every region := 0.  BM is then loaded by
  // k_ldg(r, BM, 1).
  int k_init(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep_imm(o, pc, enc_movi(A(0, 0), 0, 32));
    pc = rep_imm(o, pc, enc_movi(A(0, 32), 0, RS - 32));
    return pc;
  }
  // Frame start.  Reads F; writes M (plane 0) = F, NF (plane 3) = !F, and I + 8 = 0 (the image's ninth plane, read
  // by the 9-plane shifts and adds of k_blur / k_response; the LDGs write only I + 0..7).
  int k_start(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = not1(o, pc, L_NF, F);
    pc = mov1(o, pc, L_M, F);
    pc = rep_imm(o, pc, enc_movi(A(0, I + 8), 0, 1));
    return pc;
  }
  // The frame's search code s (an 8-bit immediate, so this kernel is rebuilt and uploaded every frame into a fixed
  // IMEM slot): DESC := s where !F, DESC kept where F.  Per bit i: s_i ? DESC_i |= NF : DESC_i &= F.  Reads F, NF.
  int k_sdesc(uint32_t *o, int s) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int i = 0; i < 8; ++i) pc = ((s >> i) & 1) ? or1(o, pc, DESC + i, L_NF) : and1(o, pc, DESC + i, F);
    return pc;
  }
  // One dilation step from direction dir (0 W, 1 E, 2 N, 3 S, as kernels.hpp's step order): take = shift(mask) &
  // !mask; payload := shift(payload) where take; mask |= take.  An existing member keeps its own payload; T0 / T1
  // (planes 1, 2) are 1-plane temps.  The layout runs it 4 * LAYOUT_R = 20 times on (M, DESC 8 planes): every cell
  // within Chebyshev distance 5 of a feature takes that feature's descriptor (the laid-out DESC each cell's response
  // is read with); the birth exclusion runs it 4 * EXCL_R = 12 more times on X1 (no payload).
  int emit_dilate_step(uint32_t *o, int pc, int dir, int mask_f, int pay_f, int pay_bits) const {
    const int dy = dir == 2 ? -1 : (dir == 3 ? 1 : 0), dx = dir == 0 ? -1 : (dir == 1 ? 1 : 0);
    pc = vshift1(o, pc, dy, dx, mask_f, L_T0, 1);
    pc = not1(o, pc, L_T1, mask_f);
    pc = and1(o, pc, L_T0, L_T1);
    if (pay_bits > 0) pc = pred_vshift1(o, pc, L_T0, dy, dx, pay_f, pay_f, pay_bits);
    pc = or1(o, pc, mask_f, L_T0);
    return pc;
  }
  // All 4r steps of one dilation in one kernel (legacy path).
  int k_dilate_all(uint32_t *o, int mask_f, int pay_f, int pay_bits, int r) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int k = 0; k < nsteps(r); ++k) pc = emit_dilate_step(o, pc, step_diridx_r(k, r), mask_f, pay_f, pay_bits);
    return pc;
  }
  // one step as its own kernel (the io-boost list interleaves the steps with the input LDGs)
  int k_dilate_step(uint32_t *o, int dir, int mask_f, int pay_f, int pay_bits) const {
    int pc = 0; o[pc++] = enc_setp();
    return emit_dilate_step(o, pc, dir, mask_f, pay_f, pay_bits);
  }
  // X1 := M, the laid-out patch mask: the start of the birth exclusion (X1 is then dilated by EXCL_R = 3).
  int k_m2_init(uint32_t *o) const { int pc = 0; o[pc++] = enc_setp(); return mov1(o, pc, X1, L_M); }
  // Blur: BLUR_PASSES = 4 two-tap passes along x, then 4 along y; pass k averages with the E (x) / S (y) neighbour
  // when k is even and the W / N neighbour when k is odd: I := floor((I + shift(I)) / 2), zero outside the frame
  // (the [1,4,6,4,1]/16 binomial per axis as four two-tap passes, floored after each, as the reference).  Per pass: P(9) = shift(I(9)) (I's
  // ninth plane is zero, so P's is too); P += I over 9 planes (I + shift(I) <= 510: exact); I = P >> 1 (planes
  // P + 1..8).  Reads and writes I; P (31..39) is scratch.
  int k_blur(uint32_t *o, int passes) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int ax = 0; ax < 2; ++ax)
      for (int p = 0; p < passes; ++p) {
        const int d = (p & 1) ? -1 : 1;
        pc = vshift1(o, pc, ax ? d : 0, ax ? 0 : d, I, P, 9);
        pc = rep(o, pc, enc_add(A(0, P), A(0, I), 9), true);
        pc = rep(o, pc, enc_mov(A(0, I), A(0, P + 1), 8));
      }
    return pc;
  }
  // One response term from the shifted copy in P: P = P - I = -(I - shift_i(I)) over 9 planes (|.| <= 255: exact),
  // sign-extended to 12; MAP += P; where DESC bit i: MAP -= 2P, applied as MAP + 1 -= P over 11 planes (2P has a
  // zero LSB).  Net: MAP += +d_i where DESC_i, -d_i elsewhere, d_i = I - shift_i(I).
  int emit_term(uint32_t *o, int pc, int i) const {
    pc = rep(o, pc, enc_sub(A(0, P), A(0, I), 9), true);
    pc = rep(o, pc, enc_sext(A(0, P + 9), A(0, P + 8), 3));
    pc = rep(o, pc, enc_add(A(0, MAP), A(0, P), 12), true);
    pc = pred_op(o, pc, DESC + i, enc_sub(A(0, MAP + 1), A(0, P), 11), true);
    return pc;
  }
  // Response: MAP = sum over the 8 rays i of (DESC_i ? +d_i : -d_i), d_i = I - shift(I, OFF_DY[i], OFF_DX[i]), DESC
  // the laid-out descriptor at the pixel.  |MAP| <= 8 x 255 = 2040 < 2048: 12 planes are exact, plane 12 is the sign
  // copy for the 13-plane reads below.  The four axial rays shift I straight into P; the four diagonals shift I by
  // dy = +-2 into Q once per row offset, then Q by dx = +-2 into P (a separable 2-D shift, zero-filled).  Reads I, DESC;
  // writes MAP (0..12); Q, P scratch.
  int k_response(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep_imm(o, pc, enc_movi(A(0, MAP), 0, 12));
    for (int i = 0; i < 4; ++i) {                                   // the four axial offsets
      pc = vshift1(o, pc, OFF_DY[i], OFF_DX[i], I, P, 9);
      pc = emit_term(o, pc, i);
    }
    for (int dy = -2; dy <= 2; dy += 4) {                           // the diagonals through Q
      pc = vshift1(o, pc, dy, 0, I, Q, 9);
      for (int i = 4; i < NOFF; ++i) {
        if (OFF_DY[i] != dy) continue;
        pc = vshift1(o, pc, 0, OFF_DX[i], Q, P, 9);
        pc = emit_term(o, pc, i);
      }
    }
    pc = rep(o, pc, enc_sext(A(0, MAP + 12), A(0, MAP + 11), 1));   // the map's sign plane
    return pc;
  }
  // dst = max(dst, shift(src, dy, dx)) through the shift scratch sh (13 planes).  Exact: the operands lie in
  // [-2048, 2040] (the map, its -2048 sentinel, or 0 from the zero fill), so their difference fits 13 planes.
  int max_shift(uint32_t *o, int pc, int dy, int dx, int src_f, int dst_f, int sh_f) const {
    pc = vshift1(o, pc, dy, dx, src_f, sh_f, 13);
    return max_inplace(o, pc, dst_f, sh_f, 13);
  }
  // Isolation support maximum: ANN = max of MAP over the official 16-point radius-3 ring {(+-3, -1..1), (-1..1, +-3),
  // (+-2, +-2)}, on the UNMASKED map: a row maximum MXI over dx -1..1 shifted by dy +-3 (6 points), a column maximum
  // over dy -1..1 shifted by dx +-3 (6 points), and the four diagonals (MXI = shift(MAP, +-2, 0), then dx +-2).
  // Reads MAP; writes ANN (13..25); MXI (26..38) and SCI (39..51) scratch.  The peak of the layout: 63 live planes.
  int k_isomax(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, MXI), A(0, MAP), 13));
    for (int d = -1; d <= 1; d += 2) pc = max_shift(o, pc, 0, d, MXI, MXI, SCI);      // row max
    pc = vshift1(o, pc, 3, 0, MXI, ANN, 13);
    pc = max_shift(o, pc, -3, 0, MXI, ANN, SCI);
    pc = rep(o, pc, enc_mov(A(0, MXI), A(0, MAP), 13));
    for (int d = -1; d <= 1; d += 2) pc = max_shift(o, pc, d, 0, MXI, MXI, SCI);      // column max
    pc = max_shift(o, pc, 0, 3, MXI, ANN, SCI);
    pc = max_shift(o, pc, 0, -3, MXI, ANN, SCI);
    for (int dy = -2; dy <= 2; dy += 4) {                                                // diagonals
      pc = vshift1(o, pc, dy, 0, MAP, MXI, 13);
      for (int dx = -2; dx <= 2; dx += 4) pc = max_shift(o, pc, 0, dx, MXI, ANN, SCI);
    }
    return pc;
  }
  // ISO = MAP - ANN, formed in place in ANN (ANN := -ANN; ANN += MAP; |ISO| <= 4080: 13 planes exact); CGATE =
  // (ISO >= thr_iso) from the sign of GT = ISO - thr_iso over 14 planes (thr_iso <= 1023, so >= -5103: exact).
  // Reads MAP, ANN; writes ANN = ISO, CGATE (50); GT (26..39) scratch.
  int k_gate(uint32_t *o, int thr_iso) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_neg(A(0, ANN), A(0, ANN), 13), true);
    pc = rep(o, pc, enc_add(A(0, ANN), A(0, MAP), 13), true);
    pc = rep(o, pc, enc_mov(A(0, GT), A(0, ANN), 13));
    pc = rep(o, pc, enc_sext(A(0, GT + 13), A(0, GT + 12), 1));
    pc = rep_imm(o, pc, enc_subi(A(0, GT), thr_iso, 14), true);
    pc = rep(o, pc, enc_not(A(0, CGATE), A(0, GT + 13), 1));
    return pc;
  }
  // Per-region predicated immediate (an immediate cannot ride a REPEAT that strides its src field, and MOVP needs
  // the stride): [MOVP pred_r, (INVP), imm op on region r] x V + SETP.  inv: the predicate is the plane's complement.
  int pred_imm_inv(uint32_t *o, int pc, int pred_plane, uint32_t (*mk)(int, int, int), int dst_f, int imm, int bits,
                   bool inv) const {
    for (int r = 0; r < V; ++r) {
      o[pc++] = enc_movp(A(r, pred_plane));
      if (inv) o[pc++] = enc_invp();
      o[pc++] = mk(A(r, dst_f), imm, bits);
    }
    o[pc++] = enc_setp();
    return pc;
  }
  // Tracking objective and the survival bit, while ISO is intact.
  //   PARK = BM & (ISO >= kthr): the sign of GT = ISO - kthr over 14 planes (|kthr| <= 1023: exact).  A negative kthr
  //   is emitted as an ADD of |kthr| (the ALU immediate is the 10-bit src field, zero-extended).
  //   TRK'' = 2 (ISO + (hyst >> 2) F - 1024 !BM) + [hyst & 3 != 0] F over 16 planes: planes 1..13 = ISO, sign-extended
  //   to 15, plane 0 = F or 0, then -1 on planes 11..15 where !BM (= -2048) and + (hyst >> 2) on planes 1..15 where F.
  //   Range [-10208, 8671]: exact.  Order-equivalent to TRK = 4 ISO + hyst F - 4096 !BM = 4X + (hyst & 3) F with
  //   X = ISO + (hyst >> 2) F - 1024 !BM: for two cells with X_p != X_q both compare by X (|4 dX| >= 4 > 3 and
  //   |2 dX| >= 2 > 1); with X_p = X_q both compare by F when hyst & 3 != 0 and tie otherwise.  k_lmt_flags uses only
  //   strict compares, so every move is the same.
  // Reads ANN (= ISO), F, BM; writes PARK (49), TRK (29..44); GT scratch.
  int k_trk(uint32_t *o, int hyst, int k) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, GT), A(0, ANN), 13));
    pc = rep(o, pc, enc_sext(A(0, GT + 13), A(0, GT + 12), 1));
    if (k < 0) pc = rep_imm(o, pc, enc_addi(A(0, GT), -k, 14), true);
    else       pc = rep_imm(o, pc, enc_subi(A(0, GT), k, 14), true);
    pc = rep(o, pc, enc_not(A(0, PARK), A(0, GT + 13), 1));
    pc = and1(o, pc, PARK, BM);
    pc = rep(o, pc, enc_mov(A(0, TRK + 1), A(0, ANN), 13));             // 2 ISO
    pc = rep(o, pc, enc_sext(A(0, TRK + 14), A(0, TRK + 13), 2));
    if (hyst & 3) pc = mov1(o, pc, TRK, F);
    else          pc = rep_imm(o, pc, enc_movi(A(0, TRK), 0, 1));
    pc = pred_imm_inv(o, pc, BM, enc_subi, TRK + 11, 1, 5, true);       // -2048 outside BM
    if (hyst >> 2) pc = pred_imm_inv(o, pc, F, enc_addi, TRK + 1, hyst >> 2, 15, false);
    return pc;
  }
  // LMT move flags, computed once: for d = W, E, N, S (source offsets LMT_SRC_DY/DX), G_d = BM & (TRK(p) > TRK(p +
  // src_d)) (strict, so a tie never moves), from the sign of SC16 = shift(TRK, src_d) - TRK over 16 planes (|.| <=
  // 18879: exact).  Reads TRK, BM; writes G (45..48); SC16 (13..28) scratch.
  int k_lmt_flags(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int d = 0; d < 4; ++d) {
      pc = vshift1(o, pc, LMT_SRC_DY[d], LMT_SRC_DX[d], TRK, SC16, 16);
      pc = rep(o, pc, enc_sub(A(0, SC16), A(0, TRK), 16), true);
      pc = mov1(o, pc, G + d, SC16 + 15);
      pc = and1(o, pc, G + d, BM);
    }
    return pc;
  }
  // LMT hill climbing on the feature plane in CTRK: CTRK := F, then `iters` (= 2) rounds of the sub-steps d = W, E,
  // N, S: TIN = shift(CTRK, src_d) & G_d (the features that move INTO p), TOUT = shift(TIN, -src_d) (the cells they
  // left), CTRK = (CTRK & !TOUT) | TIN (the clean merge rule: a cell that keeps its own feature and receives another
  // absorbs it).  Reads F, G; writes CTRK (51); TIN / TOUT / TNOT (13..15) scratch.
  int k_lmt(uint32_t *o, int iters) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = mov1(o, pc, CTRK, F);
    for (int it = 0; it < iters; ++it)
      for (int d = 0; d < 4; ++d) {
        pc = vshift1(o, pc, LMT_SRC_DY[d], LMT_SRC_DX[d], CTRK, TIN, 1);
        pc = and1(o, pc, TIN, G + d);
        pc = vshift1(o, pc, -LMT_SRC_DY[d], -LMT_SRC_DX[d], TIN, TOUT, 1);
        pc = not1(o, pc, TNOT, TOUT);
        pc = and1(o, pc, CTRK, TNOT);
        pc = or1(o, pc, CTRK, TIN);
      }
    return pc;
  }
  // Survival at the post-move cell: CTRK &= PARK (BM & ISO >= kthr there).
  int k_track(uint32_t *o) const { int pc = 0; o[pc++] = enc_setp(); return and1(o, pc, CTRK, PARK); }
  // MAP := -2048 outside BM (planes 0..10 = 0, 11..12 = 1 in the 13-plane signed field), after the isolation measure
  // and the tracking, which read the unmasked map.  Reads BM; writes MAP.
  int k_mask_map(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int r = 0; r < V; ++r) {
      o[pc++] = enc_movp(A(r, BM)); o[pc++] = enc_invp();
      o[pc++] = enc_movi(A(r, MAP), 0, 11);
      o[pc++] = enc_movi(A(r, MAP + 11), 3, 2);
    }
    o[pc++] = enc_setp();
    return pc;
  }
  // MX = 5x5 maximum of the masked map: MX = MAP, then 4 * PATCH_R = 8 steps W, E, W, E, N, S, N, S of
  // MX = max(MX, shift(MX)).  Reads MAP; writes MX (13..25); SC (26..38) scratch.
  int k_max(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, MX), A(0, MAP), 13));
    for (int k = 0; k < nsteps(PATCH_R); ++k) {
      int dy, dx; step_dir_r(k, PATCH_R, &dy, &dx);
      pc = max_shift(o, pc, dy, dx, MX, MX, SC);
    }
    return pc;
  }
  // Births: NEWP = (MAP == MX) & BM & !X1 & CGATE, i.e. a 5x5 maximum inside the border mask, outside the exclusion
  // (at least LAYOUT_R + EXCL_R + 1 = 9 px, Chebyshev, from every feature of the frame start), with ISO >= thr_iso.
  // MAP == MX: MX ^= MAP, then the OR of its 13 planes into MX + 0.  Reads MAP, MX, BM, X1, CGATE; writes NEWP (39).
  int k_detect(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_xor(A(0, MX), A(0, MAP), 13));
    for (int b = 1; b < 13; ++b) pc = rep(o, pc, enc_or(A(0, MX), A(0, MX + b), 1));
    pc = not1(o, pc, NEWP, MX);
    pc = and1(o, pc, NEWP, BM);
    pc = not1(o, pc, MX + 1, X1);
    pc = and1(o, pc, NEWP, MX + 1);
    pc = and1(o, pc, NEWP, CGATE);
    return pc;
  }
  // F = CTRK | NEWP.  DESC needs no update: a newborn lies outside X1, which contains the layout mask, so its DESC is
  // this frame's search code, which S10 keeps as its descriptor.
  int k_end(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = mov1(o, pc, F, CTRK);
    pc = or1(o, pc, F, NEWP);
    return pc;
  }
  // I/O.  k_ldg: planes field..field + nplanes - 1 of region r := bits 0..nplanes-1 of the PE's byte in the input
  // frame slot (the image I with 8 planes, the border mask BM with 1).
  int k_ldg(uint32_t *o, int r, int field, int nplanes) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int b = 0; b < nplanes; ++b) o[pc++] = enc_ldg(A(r, field) + b, b);
    return pc;
  }
  // Feature readback frame: byte bit b := F of region first + b.  At R = 4 (V = 16) both frames are full; for regions
  // beyond V (R = 3 only) the bit is the non-zero X1 plane, which the legacy unpack ignores and the io-boost sparse
  // decode would reject (main.cpp refuses that combination).
  int k_stg_f(uint32_t *o, int first) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int b = 0; b < 8; ++b) { const int r = first + b; o[pc++] = enc_stg(r < V ? A(r, F) : A(0, X1), b); }
    return pc;
  }
  // Descriptor readback frame of region r (checking only, not timed): byte = DESC of region r.
  int k_stg_desc(uint32_t *o, int r) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int b = 0; b < 8; ++b) o[pc++] = enc_stg(A(r, DESC) + b, b);
    return pc;
  }
};
}  // namespace rs63
}  // namespace descriptor_in_pixel
