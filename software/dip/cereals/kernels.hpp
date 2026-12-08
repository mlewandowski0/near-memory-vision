// software/dip/cereals/kernels.hpp — Descriptor-In-Pixel (DIP) point-feature tracking (Bose, Chen, Dudek, CVPR
// 2025) on CEREALS: the settings table and the RS = 110 kernel generators.  ../reference/reference.py is the
// independent NumPy specification; ../reference/reference.hpp is the independent C++ form main.cpp checks every frame
// against.
//
// What the cereals-v1 measurement uses from this file: the settings table (S10's row), the geometry constants
// (PE_N, PATCH_R, LAYOUT_R, BORDER, the ray offsets OFF_DY / OFF_DX, the LMT source offsets) and the dilation step
// order (nsteps, step_diridx_r, step_dir_r).  Its kernels (struct Gen, RS = 110 planes per region) are the R = 1 and
// R = 3 program of every setting: the 48 x 48 regressions (n = 48, 144) and n = 60, 180 on the 60 x 60 array.  The
// measured S10 at n = 240 (R = 4) is kernels_rs63.hpp's program.
//
// Virtual patching with R = 1 (native) or R = 3 (n = 3 PE_N: 144x144 on the 48 x 48 array, 180x180 on 60 x 60): a
// region holds one virtual pixel's fields, V = R*R regions per PE, RS = 110 planes each.  R = 4 (n = 4 PE_N: 192 or
// 240) does not fit 110 planes per region; S10 runs it with the 63-plane layout of kernels_rs63.hpp.  One frame, in
// main.cpp's order:
//   layout    k_start; k_sdesc: DESC := s off the features; k_dilate_all(M, DESC, LAYOUT_R): the layout patches;
//             k_m2_init + k_dilate_all(X1, excl_r): the birth exclusion
//   response  [k_blur] [k_lap] k_response: RSP = sum_i +-(SRC - shift(SRC, ray i)), the sign from the laid-out
//             descriptor bit i, SRC = L(I) (map = RSP >> 2) or the image (map = RSP); IDESC unless newdesc
//   detect    k_isomax + k_gate: ISO = map - max of the map over the isolation support, C = ISO >= thr_iso;
//             k_mask_map (-4096 outside the border mask); k_max (5x5); k_detect: NEW
//   track     k_trk: TRK = [map] + hyst at the feature + 4 ISO (and the parked survival bit), then either
//             argmax: k_maxt (5x5 maximum over the own label), k_mxp0 + its spread, k_mn_save, k_track; or
//             LMT:    k_lmt_flags, k_lmt (W,E,N,S hill climbing), k_track_lmt
//   end       k_end: F = C | NEW, DESC = IDESC at NEW unless newdesc
//
// Fabric facts this file relies on (all RTL-checked): zero-filled NEWS shifts; a REPEAT body must not END with a
// carry op (SETP filler); immediates inside a REPEAT need src stride 0; the 9-bit SUB reads plane 8 of the
// subtrahend, so P is followed by a plane that reads as zero (F_PAD); T sits right after the permanent-zero plane
// Z, so the field starting at Z is exactly 2*T (used for RSP += DESC ? +T : -T).
#pragma once
#include "driver.h"
#include "encoding.h"
#include <cstdint>
#include <initializer_list>

namespace descriptor_in_pixel {
using namespace cereals;

// ---- settings: S10 (official-faithful) and the other settings of the official-diff campaign ----
// One row per setting; the build is selected with -DDIP_SETTING=<name> (S10 by default).  The build columns
// shape the program, the operand columns are main.cpp's run-time defaults.  reference.py's Config / PRESETS
// are the same table (its field name in brackets).
struct Setting {
  const char *name;
  int resp_li;    // 1: the response on L(I), map = RSP >> 2; 0: on the image, map = RSP               [resp]
  int ring16;     // isolation support: 1 the official 16-point ring, 0 the Chebyshev ring at 3        [iso_support]
  int blur;       // two-tap image passes per axis: 0, 4 or 5                                          [img_blur]
  int newdesc;    // 1: a newborn keeps the search code; 0: it takes the image descriptor              [new_desc]
  int lmt;        // 0: windowed argmax tracking; 2 or 3: rounds of W,E,N,S hill climbing (LMT)        [trk_op, lmt_iters]
  int lmt_rule;   // LMT merge: 0 clean, 1 the official post-copy clear                                [lmt_rule]
  int trk_iso;    // 1: no map term in the tracking objective                                          [trk_obj]
  int nolabel;    // 1: the argmax window maximum without the descriptor-label mask                    [label_mask]
  int surv;       // survival at the new cell: 0 map >= thr_track, 1 BM & ISO >= kthr, 2 both          [surv]
  int birth_mag;  // 1: a birth also needs map >= thr_init                                             [birth_mag]
  int excl_r;     // a birth must clear the layout patch by excl_r more                                [excl_r]
  int thr_init, thr_track, thr_iso, hyst;   // operand defaults            [thr_init, thr_track, iso_init, hyst]
  int sseq, start, kthr;                    // search code (0 XorShift, 1 counter from start); kill k  [s_seq, s_ctr_start, surv_iso_thr]
};
enum class SettingId { s10, ctrl, a10p, a3, best, s8, s9, t4 };
constexpr Setting SETTINGS[] = {
  //  name     L(I) ring16 blur newdesc lmt rule trkiso nolabel surv mag excl  init track iso hyst  sseq start kthr
  {"s10",     0,   1,     4,   1,      2,  0,   1,     0,      1,   0,  3,    31,  31,  31,   0,   1,   0,  -10},
  {"ctrl",    1,   0,     0,   0,      0,  0,   0,     0,      0,   1,  3,    60,  60,  60,  96,   0,   0,    0},  // dipmotion_h96
  {"a10p",    1,   0,     0,   0,      0,  0,   0,     0,      2,   1,  3,    60,  60,  60,  96,   0,   0,  -20},
  {"a3",      1,   0,     4,   0,      0,  0,   0,     0,      0,   1,  3,    27,  27,  23,  43,   0,   0,    0},
  {"best",    1,   0,     4,   0,      0,  0,   0,     0,      2,   1,  3,    27,  27,  23,  43,   0,   0,   -9},
  {"s8",      1,   0,     4,   1,      2,  0,   1,     0,      1,   0,  3,    20,  20,  42,   0,   1,   0,   -7},
  {"s9",      0,   0,     4,   1,      2,  0,   1,     0,      1,   0,  3,    31,  31,  30,   0,   1,   0,  -10},
  {"t4",      0,   1,     5,   1,      2,  0,   1,     0,      1,   0,  3,    30,  30,  27,   0,   1,   0,  -10},
};
#ifndef DIP_SETTING
#define DIP_SETTING s10
#endif
constexpr Setting SET = SETTINGS[static_cast<int>(SettingId::DIP_SETTING)];

constexpr bool RESP_LI = SET.resp_li != 0;
constexpr bool ISO_RING16 = SET.ring16 != 0;
constexpr int BLUR_PASSES = SET.blur;
constexpr bool NEWDESC = SET.newdesc != 0;
constexpr int LMT_ITERS = SET.lmt;
constexpr bool LMT_OFFICIAL = SET.lmt_rule != 0;
constexpr bool TRK_ISO = SET.trk_iso != 0;
constexpr bool NOLABEL = SET.nolabel != 0;
constexpr int SURV = SET.surv;
constexpr bool BIRTH_MAG = SET.birth_mag != 0;
constexpr int EXCL_R = SET.excl_r;
static_assert(BLUR_PASSES == 0 || BLUR_PASSES == 4 || BLUR_PASSES == 5, "blur is 0, 4 or 5 passes per axis");
static_assert(LMT_ITERS == 0 || LMT_ITERS == 2 || LMT_ITERS == 3, "lmt is 0 (argmax) or 2 / 3 rounds");
static_assert(!LMT_OFFICIAL || LMT_ITERS != 0, "lmt_rule without LMT is a silent no-op");
static_assert(!(NOLABEL && LMT_ITERS != 0), "LMT has no label mask: nolabel under LMT is a silent no-op");
static_assert(SURV >= 0 && SURV <= 2, "surv is 0 (map), 1 (iso) or 2 (map and iso)");
static_assert(EXCL_R >= 0, "excl_r out of range");

// ---- fixed geometry and widths ----
constexpr int PE_N = (int)PE_SIZE;        // array side: 48 (deployed), 60 (iob60, -DCEREALS_PPA=10)
constexpr int PATCH_R = 2;                 // 5x5: the NMS / tracking window and the per-frame step bound
constexpr int LAYOUT_R = 5;                // radius of the descriptor layout patch
constexpr int BORDER = 6;                  // valid area: BORDER <= y, x < n - BORDER
constexpr int NOFF = 8;
constexpr int OFF_DY[NOFF] = {-3, 3, 0, 0, -2, -2, 2, 2};
constexpr int OFF_DX[NOFF] = {0, 0, -3, 3, -2, 2, -2, 2};
static_assert(LMT_ITERS <= LAYOUT_R, "the LMT reach must stay inside the layout patch");
// The isolation steering adds 4 ISO to the tracking map, which then spans [-36736, 36816] = 17 planes; the
// window maximum subtracts two such values, a difference of +-73552 that needs 18.  The 18-plane field makes
// the 18-bit subtract read a correct top plane with no extra sign-extension pass.
constexpr int TRKW = 18;                   // tracking map / window maxima / spread payload
constexpr int TMPW = 18;                   // temp: must hold the widest compare
constexpr int RSP_PLANES = 15;             // 8 terms of +-2040 (L(I)) or +-255 (image)

// ---- region layout (planes) ----
// The image block (planes 0..17) is reused four times per frame:
//   response : I 0..7, P 8..15, P's ninth plane F_PAD = 16 (re-zeroed by k_start)
//   detection: the isolation-support maximum (15), then ISO (14), kept for the steering and the kill bit
//   tracking : argmax: MXP (TRKW); LMT: the four move flags and three 1-bit temps
constexpr int F_I    = 0;                  // 8   image
constexpr int F_P    = 8;                  // 8   shifted image
constexpr int F_PAD  = 16;                 // 1   P's ninth plane: must be zero during the response
constexpr int F_Z    = TRKW;               // 1   permanent zero; also 2*T's LSB
constexpr int F_T    = F_Z + 1;            //     temp (signed diff / compare)
constexpr int F_RSP  = F_T + TMPW;         // 15  response, signed
constexpr int F_TRK  = F_RSP + RSP_PLANES; // 18  tracking map; also the shift scratch before k_trk (F_SCR2)
constexpr int F_MX   = F_TRK + TRKW;       // 18  window maxima; L(I) during the response
constexpr int F_MXP  = F_I;                // 18  the spread window maximum lives in the image block
constexpr int F_DESC = F_MX + TRKW;        // 8   descriptor
constexpr int F_IDESC= F_DESC + 8;         // 8   image descriptor bits at this PE
constexpr int F_F    = F_IDESC + 8;        // 1   tracked feature here
constexpr int F_M    = F_F + 1;            // 1   patch membership (layout)
constexpr int F_C    = F_M + 1;            // 1   isolation gate (detection), then the spread mask / "tracked"
constexpr int F_BM   = F_C + 1;            // 1   static border mask (valid area)
constexpr int F_X1   = F_BM + 1;           // 1   !F, then M2 (dilated patches), then Mn (NMS membership)
constexpr int F_X2   = F_X1 + 1;           // 1   !BM, then NEW
constexpr int RS     = F_X2 + 1;           // 110
static_assert(9 * RS <= GAP_PLANE, "R = 3 must leave the driver's hazard-gap plane free");
static_assert(F_I + TRKW <= F_Z, "MXP must fit the image block");
// The shifted L(I), the isolation shift scratch and the detection-max scratch use F_TRK, which is not written
// until k_trk (MXP occupies the image block).
constexpr int F_SCR2 = F_TRK;
constexpr int F_ANN  = F_I;                // 15  maximum of the map over the isolation support (I and P are dead)
constexpr int F_ISO  = F_I;                // 14  the isolation measure, dead before MXP claims the block
static_assert(F_ANN + 15 <= F_Z, "the isolation accumulator must fit in the dead image planes");
// MAP13: the 13-bit map detection and tracking read.  L(I): the response >> 2, RSP's planes +2..+14.  Image: the
// response itself, unshifted (8 x +-255 fits 13 signed planes), RSP's planes +0..+12.
constexpr int MAP13  = RESP_LI ? F_RSP + 2 : F_RSP;
// surv: the post-move survival predicate BM & ISO >= k is computed in k_trk, while F_ISO is intact, and parked
// in a response plane that is dead from the end of k_response to the next k_start: RSP bit 0 under L(I), bit 14
// under the image response.
constexpr int PARK_KILL = RESP_LI ? F_RSP : F_RSP + 14;
static_assert(PARK_KILL < MAP13 || PARK_KILL >= MAP13 + 13, "the parked kill bit must not alias MAP13");
// LMT: the four move flags G_W, G_E, G_N, G_S and three 1-bit temps, in the image block (dead after k_trk)
constexpr int F_LMT_G = F_I;
constexpr int F_LMT_TIN = F_I + 4, F_LMT_TOUT = F_I + 5, F_LMT_TNOT = F_I + 6;
// W, E, N, S as SOURCE offsets: a feature entering p comes from p + src
constexpr int LMT_SRC_DY[4] = {0, 0, 1, -1};
constexpr int LMT_SRC_DX[4] = {1, -1, 0, 0};

// Every dilation and window maximum of radius r steps W,E r times, then N,S r times.
// dilation "from WEST" = take from the west neighbour = shift(.., 0, -1).
constexpr int nsteps(int r) { return 4 * r; }
inline void step_dir_r(int k, int r, int *dy, int *dx) {
  if (k < 2 * r) { *dy = 0; *dx = (k & 1) ? 1 : -1; }
  else           { *dx = 0; *dy = (k & 1) ? 1 : -1; }
}
inline int step_diridx_r(int k, int r) { return k < 2 * r ? (k & 1) : 2 + (k & 1); }   // 0=W 1=E 2=N 3=S

// ---- geometry-parametric emitter ----
struct Gen {
  int R, V;
  explicit Gen(int r) : R(r), V(r * r) {}
  int A(int region, int field) const { return region * RS + field; }

  // all-regions op (REPEAT over V regions, stride RS); carry ops get the SETP filler
  int rep(uint32_t *o, int pc, uint32_t word, bool carry = false) const {
    if (V == 1) { o[pc++] = word; return pc; }
    o[pc++] = enc_repeat_hdr(V - 1, carry ? 1 : 0);
    o[pc++] = enc_repeat_strides(RS, RS);
    o[pc++] = word;
    if (carry) o[pc++] = enc_setp();
    return pc;
  }
  int rep_imm(uint32_t *o, int pc, uint32_t word, bool carry = false) const {   // immediate: src stride 0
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
  // single-axis virtual shift, |d| <= R: dst[y,x] = src[y+dy, x+dx]
  int vshift1(uint32_t *o, int pc, int dy, int dx, int src_f, int dst_f, int bits) const {
    if (dy == 0 && dx == 0) return rep(o, pc, enc_mov(A(0, dst_f), A(0, src_f), bits));
    if (V == 1) {                                   // native: one NEWS hop per |d|
      const int dpy = dy > 0 ? 1 : (dy < 0 ? -1 : 0), dpx = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
      o[pc++] = enc_news(dst_f, src_f, news_dir(dpy, dpx), bits);
      return pc;
    }
    o[pc++] = enc_repeat_hdr(R - 1, R);             // R shift words + SETP filler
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
  // general shift by (dy,dx): axis by axis, |step| <= R, bouncing between dst and tmp.
  // Result always lands in dst_f. tmp_f must have >= bits planes and differ from src/dst.
  int vshift(uint32_t *o, int pc, int dy, int dx, int src_f, int dst_f, int bits, int tmp_f) const {
    int sdy[8], sdx[8], n = 0;
    for (int rem = dy; rem != 0;) { int s = rem > 0 ? (rem > R ? R : rem) : (rem < -R ? -R : rem); sdy[n] = s; sdx[n] = 0; ++n; rem -= s; }
    for (int rem = dx; rem != 0;) { int s = rem > 0 ? (rem > R ? R : rem) : (rem < -R ? -R : rem); sdy[n] = 0; sdx[n] = s; ++n; rem -= s; }
    if (n == 0) return vshift1(o, pc, 0, 0, src_f, dst_f, bits);
    int cur = src_f;                                // n steps: choose buffers so the last lands in dst
    for (int i = 0; i < n; ++i) {
      const bool last = (i == n - 1);
      int to = last ? dst_f : ((n - 1 - i) % 2 == 1 ? tmp_f : dst_f);
      if (!last && to == cur) to = (to == tmp_f) ? dst_f : tmp_f;
      pc = vshift1(o, pc, sdy[i], sdx[i], cur, to, bits);
      cur = to;
    }
    return pc;
  }

  // ---- 1-bit helpers on all regions ----
  int not1(uint32_t *o, int pc, int dst, int src) const { return rep(o, pc, enc_not(A(0, dst), A(0, src), 1)); }
  int and1(uint32_t *o, int pc, int dst, int src) const { return rep(o, pc, enc_and(A(0, dst), A(0, src), 1)); }
  int or1 (uint32_t *o, int pc, int dst, int src) const { return rep(o, pc, enc_or (A(0, dst), A(0, src), 1)); }
  int mov1(uint32_t *o, int pc, int dst, int src) const { return rep(o, pc, enc_mov(A(0, dst), A(0, src), 1)); }
  // A predicated all-region op is one REPEAT body [movp(plane_r), op_r] (+ filler for a carry op): movp reads
  // region 0's plane, so each region sees its own predicate only inside the same body.
  int pred_op(uint32_t *o, int pc, int pred_plane, uint32_t word, bool carry = false) const {
    if (V == 1) { o[pc++] = enc_movp(pred_plane); o[pc++] = word; o[pc++] = enc_setp(); return pc; }
    o[pc++] = enc_repeat_hdr(V - 1, carry ? 2 : 1);
    o[pc++] = enc_repeat_strides(RS, RS);
    o[pc++] = enc_movp(A(0, pred_plane));
    o[pc++] = word;
    if (carry) o[pc++] = enc_setp();
    o[pc++] = enc_setp();
    return pc;
  }
  // predicated IMMEDIATE write, explicit per region (an immediate cannot ride a REPEAT whose src stride is
  // nonzero, and movp needs the stride): 2V words + setp
  int pred_imm(uint32_t *o, int pc, int pred_plane, int dst_f, int imm, int bits) const {
    for (int r = 0; r < V; ++r) { o[pc++] = enc_movp(A(r, pred_plane)); o[pc++] = enc_movi(A(r, dst_f), imm, bits); }
    o[pc++] = enc_setp();
    return pc;
  }
  // predicated single-axis shift (the predicate is re-taken per region: a movp per body word)
  int pred_vshift1(uint32_t *o, int pc, int pred_plane, int dy, int dx, int src_f, int dst_f, int bits) const {
    if (V == 1) {
      o[pc++] = enc_movp(pred_plane);
      pc = vshift1(o, pc, dy, dx, src_f, dst_f, bits);
      o[pc++] = enc_setp();
      return pc;
    }
    o[pc++] = enc_repeat_hdr(R - 1, 2 * R);         // body: movp(pred_r); shift word_r -> 2R words + filler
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

  // ---- kernels ----
  // once per sequence: F = 0, DESC = 0, Z = 0, T/RSP/MX/MXP = 0, C = M = 0 (BM is LDG'd separately)
  int k_init(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep_imm(o, pc, enc_movi(A(0, F_F), 0, 1));
    pc = rep_imm(o, pc, enc_movi(A(0, F_DESC), 0, 8));
    pc = rep_imm(o, pc, enc_movi(A(0, F_Z), 0, 1));
    pc = rep_imm(o, pc, enc_movi(A(0, F_T), 0, TMPW));
    pc = rep_imm(o, pc, enc_movi(A(0, F_RSP), 0, RSP_PLANES));
    pc = rep_imm(o, pc, enc_movi(A(0, F_MX), 0, TRKW));
    pc = rep_imm(o, pc, enc_movi(A(0, F_MXP), 0, TRKW));
    pc = rep_imm(o, pc, enc_movi(A(0, F_C), 0, 1));
    pc = rep_imm(o, pc, enc_movi(A(0, F_M), 0, 1));
    return pc;
  }
  // frame start: X1 = !F, X2 = !BM, M = F, RSP = 0; P's ninth plane is the top of the block MXP claims later,
  // so it is re-zeroed every frame
  int k_start(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = not1(o, pc, F_X1, F_F);
    pc = not1(o, pc, F_X2, F_BM);
    pc = mov1(o, pc, F_M, F_F);
    pc = rep_imm(o, pc, enc_movi(A(0, F_RSP), 0, RSP_PLANES));
    pc = rep_imm(o, pc, enc_movi(A(0, F_PAD), 0, 1));
    return pc;
  }
  // per frame (uploaded, not cached): DESC := s where !F  ==  bit i: s_i ? (DESC_i |= X1) : (DESC_i &= F)
  int k_sdesc(uint32_t *o, int s) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int i = 0; i < 8; ++i)
      pc = ((s >> i) & 1) ? or1(o, pc, F_DESC + i, F_X1) : and1(o, pc, F_DESC + i, F_F);
    return pc;
  }
  // one dilation step of (mask, payload) from direction dir (0=W (0,-1), 1=E (0,+1), 2=N (-1,0), 3=S (+1,0)):
  // take = !mask & shift(mask); payload := shift(payload) where take; mask |= take.  T+0 / T+1 are 1-bit temps.
  int emit_dilate_step(uint32_t *o, int pc, int dir, int mask_f, int pay_f, int pay_bits) const {
    const int dy = dir == 2 ? -1 : (dir == 3 ? 1 : 0), dx = dir == 0 ? -1 : (dir == 1 ? 1 : 0);
    pc = vshift1(o, pc, dy, dx, mask_f, F_T, 1);            // T0 = shifted mask
    pc = not1(o, pc, F_T + 1, mask_f);                       // T1 = !mask
    pc = and1(o, pc, F_T, F_T + 1);                          // T0 = take
    if (pay_bits > 0) pc = pred_vshift1(o, pc, F_T, dy, dx, pay_f, pay_f, pay_bits);
    pc = or1(o, pc, mask_f, F_T);
    return pc;
  }
  // all 4r steps of one dilation in ONE kernel
  int k_dilate_all(uint32_t *o, int mask_f, int pay_f, int pay_bits, int r) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int k = 0; k < nsteps(r); ++k) pc = emit_dilate_step(o, pc, step_diridx_r(k, r), mask_f, pay_f, pay_bits);
    return pc;
  }
  // one step as its own kernel (the io-boost list interleaves the steps with the input LDGs); the steps of
  // k_dilate_all in order are the same computation (every step starts and ends with the full predicate)
  int k_dilate_step(uint32_t *o, int dir, int mask_f, int pay_f, int pay_bits) const {
    int pc = 0; o[pc++] = enc_setp();
    return emit_dilate_step(o, pc, dir, mask_f, pay_f, pay_bits);
  }

  // dst = max(dst, shift(src, dy, dx)); sh_f is the shift destination, F_T the difference temp; ties keep the
  // incumbent.
  int emit_max_shift(uint32_t *o, int pc, int dy, int dx, int src_f, int dst_f, int sh_f, int bits) const {
    pc = vshift(o, pc, dy, dx, src_f, sh_f, bits, F_T);
    pc = rep(o, pc, enc_mov(A(0, F_T), A(0, dst_f), bits));
    pc = rep(o, pc, enc_sub(A(0, F_T), A(0, sh_f), bits), true);
    pc = pred_op(o, pc, F_T + bits - 1, enc_mov(A(0, dst_f), A(0, sh_f), bits));
    return pc;
  }
  // blur: P two-tap passes per axis on the image, x first then y; pass k averages with the E (x) / S (y)
  // neighbour when k is even and the W / N neighbour when k is odd: I := (I + shift(I)) >> 1, floored, zero-filled
  // edges.  L(I), the response and IDESC all see the blurred image.  The 9-bit add reads F_PAD (zero since
  // k_start); the result's planes 1..8 are the floored mean.
  int k_blur(uint32_t *o, int passes) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int ax = 0; ax < 2; ++ax)
      for (int p = 0; p < passes; ++p) {
        const int d = (p & 1) ? -1 : 1;
        pc = vshift1(o, pc, ax ? d : 0, ax ? 0 : d, F_I, F_P, 8);          // P = shift(I)
        pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_I), 8));                  // T = I
        pc = rep_imm(o, pc, enc_movi(A(0, F_T + 8), 0, 1));                 // T[8] = 0
        pc = rep(o, pc, enc_add(A(0, F_T), A(0, F_P), 9), true);            // T = I + P (9b)
        pc = rep(o, pc, enc_mov(A(0, F_I), A(0, F_T + 1), 8));              // I = T >> 1
      }
    return pc;
  }
  // L(I) = 4 I - sum of I at the 4 ring offsets (+-3, 0), (0, +-3), exact, into F_MX (12 planes, signed).
  // The scratch must not be the image block: at R = 1 a +-3 shift chains through the scratch, which would
  // overwrite the image halfway through its own Laplacian.
  int k_lap(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep_imm(o, pc, enc_movi(A(0, F_MX), 0, 2));                 // 4*I = I << 2
    pc = rep(o, pc, enc_mov(A(0, F_MX + 2), A(0, F_I), 8));
    pc = rep_imm(o, pc, enc_movi(A(0, F_MX + 10), 0, 2));            // zero-extend (I >= 0)
    const int ndy[4] = {-3, 3, 0, 0}, ndx[4] = {0, 0, -3, 3};
    for (int j = 0; j < 4; ++j) {
      pc = vshift(o, pc, ndy[j], ndx[j], F_I, F_T, 8, F_SCR2);       // T = shifted I (8b)
      pc = rep_imm(o, pc, enc_movi(A(0, F_T + 8), 0, 4));            // zero-extend to 12
      pc = rep(o, pc, enc_sub(A(0, F_MX), A(0, F_T), 12), true);
    }
    return pc;
  }
  // response on L(I) (in F_MX): RSP (15 planes, 8 terms of +-2040) accumulates -(d) and +2d where DESC bit i;
  // the descriptor bits IDESC still come from the image.
  int k_response_li(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int i = 0; i < NOFF; ++i) {
      if (!NEWDESC) {                                    // newdesc: no image descriptor is latched
        pc = vshift(o, pc, OFF_DY[i], OFF_DX[i], F_I, F_P, 8, F_T);        // P = shift(I)
        pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_I), 8));
        pc = rep_imm(o, pc, enc_movi(A(0, F_T + 8), 0, 7));
        pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_P), 9), true);           // T = I - P (9b, P+8 = PAD)
        pc = rep(o, pc, enc_not(A(0, F_IDESC + i), A(0, F_T + 8), 1));     // IDESC[i] = (diff >= 0)
      }
      pc = vshift(o, pc, OFF_DY[i], OFF_DX[i], F_MX, F_SCR2, 12, F_T);   // SCR2 = shift(L(I))
      pc = rep(o, pc, enc_sext(A(0, F_SCR2 + 12), A(0, F_SCR2 + 11), 1));// to 13
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_MX), 12));
      pc = rep(o, pc, enc_sext(A(0, F_T + 12), A(0, F_T + 11), 1));      // T = L(I) to 13
      pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_SCR2), 13), true);       // T = L(I) - shift(L(I))
      pc = rep(o, pc, enc_sext(A(0, F_T + 13), A(0, F_T + 12), 2));      // to 15
      pc = rep(o, pc, enc_sub(A(0, F_RSP), A(0, F_T), 15), true);        // RSP -= T
      pc = pred_op(o, pc, F_DESC + i, enc_add(A(0, F_RSP), A(0, F_Z), 15), true);  // += 2T where DESC[i]
    }
    return pc;
  }
  // response on the image: the same accumulation of 9-bit differences sign-extended to the 15-plane RSP, so
  // MAP13 = RSP + 0 is the unshifted map.  The 9-bit I - P reads P's ninth plane F_PAD.
  int k_response_i(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int i = 0; i < NOFF; ++i) {
      pc = vshift(o, pc, OFF_DY[i], OFF_DX[i], F_I, F_P, 8, F_T);       // P = shift(I)
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_I), 8));                  // T = I
      pc = rep_imm(o, pc, enc_movi(A(0, F_T + 8), 0, 7));                 // T[8..14] = 0
      pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_P), 9), true);            // T = I - P (9b, P+8 = PAD)
      pc = rep(o, pc, enc_sext(A(0, F_T + 9), A(0, F_T + 8), 6));         // sign-extend to 15
      if (!NEWDESC) pc = rep(o, pc, enc_not(A(0, F_IDESC + i), A(0, F_T + 8), 1));   // IDESC[i]
      pc = rep(o, pc, enc_sub(A(0, F_RSP), A(0, F_T), 15), true);         // RSP -= T
      pc = pred_op(o, pc, F_DESC + i, enc_add(A(0, F_RSP), A(0, F_Z), 15), true);   // += 2T where DESC[i]
    }
    return pc;
  }
  int k_response(uint32_t *o) const { return RESP_LI ? k_response_li(o) : k_response_i(o); }
  // mask the 13-bit map outside BM: MAP13 := -4096 (planes 0..11 = 0, plane 12 = 1).  Runs after the isolation
  // measure, which is taken on the unmasked map.
  int k_mask_map(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = pred_imm(o, pc, F_X2, MAP13, 0, 12);
    pc = pred_imm(o, pc, F_X2, MAP13 + 12, 1, 1);
    return pc;
  }
  int load_map13(uint32_t *o, int pc) const {                       // F_MX = MAP13 sign-extended to 14
    pc = rep(o, pc, enc_mov(A(0, F_MX), A(0, MAP13), 13));
    return rep(o, pc, enc_sext(A(0, F_MX + 13), A(0, F_MX + 12), 1));
  }
  // ring16: max of MAP13 over the official 16-point ring (+-3,0),(0,+-3),(+-3,+-1),(+-1,+-3),(+-2,+-2) into F_ANN,
  // composed: a row max over dx -1..1 shifted by dy +-3 (6 points), a column max over dy -1..1 shifted by dx +-3
  // (6 points), and the four diagonals.  Every multi-hop shift (R = 1: one NEWS hop per pixel) chains through
  // F_SCR2 / F_T (or F_ANN for the shift that initialises it), never through its source F_MX.
  int k_ring16max(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = load_map13(o, pc);
    for (int d = -1; d <= 1; d += 2) pc = emit_max_shift(o, pc, 0, d, F_MX, F_MX, F_SCR2, 14);   // row max
    pc = vshift(o, pc, 3, 0, F_MX, F_ANN, 14, F_SCR2);                // (+3, -1..1)
    pc = emit_max_shift(o, pc, -3, 0, F_MX, F_ANN, F_SCR2, 14);       // (-3, -1..1)
    pc = load_map13(o, pc);
    for (int d = -1; d <= 1; d += 2) pc = emit_max_shift(o, pc, d, 0, F_MX, F_MX, F_SCR2, 14);   // column max
    pc = emit_max_shift(o, pc, 0, 3, F_MX, F_ANN, F_SCR2, 14);        // (-1..1, +3)
    pc = emit_max_shift(o, pc, 0, -3, F_MX, F_ANN, F_SCR2, 14);       // (-1..1, -3)
    pc = load_map13(o, pc);
    for (int dy = -2; dy <= 2; dy += 4)                               // the four diagonals
      for (int dx = -2; dx <= 2; dx += 4) pc = emit_max_shift(o, pc, dy, dx, F_MX, F_ANN, F_SCR2, 14);
    pc = rep(o, pc, enc_sext(A(0, F_ANN + 14), A(0, F_ANN + 13), 1));  // to 15 bits for the compare
    return pc;
  }
  // ann33: max of MAP13 over the Chebyshev ring at distance 3 into F_ANN, as two separable bands: a row max over
  // dx -2..2 shifted by dy +-3, then a column max over dy -3..3 shifted by dx +-3.  Each band offset is applied
  // twice: the program the settings were measured with emitted the annulus generator's {IN, OUT, -OUT, -IN}
  // offsets at IN = OUT = 3, and the maximum is idempotent.
  int k_ann33max(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = load_map13(o, pc);
    for (int i = 0; i < 2; ++i)                                        // row max over dx -2..2
      for (int d = -1; d <= 1; d += 2) pc = emit_max_shift(o, pc, 0, d, F_MX, F_MX, F_SCR2, 14);
    pc = vshift(o, pc, 3, 0, F_MX, F_ANN, 14, F_SCR2);
    for (int d : {3, -3, -3}) pc = emit_max_shift(o, pc, d, 0, F_MX, F_ANN, F_SCR2, 14);
    pc = load_map13(o, pc);
    for (int i = 0; i < 3; ++i)                                        // column max over dy -3..3
      for (int d = -1; d <= 1; d += 2) pc = emit_max_shift(o, pc, d, 0, F_MX, F_MX, F_SCR2, 14);
    for (int d : {3, 3, -3, -3}) pc = emit_max_shift(o, pc, 0, d, F_MX, F_ANN, F_SCR2, 14);
    pc = rep(o, pc, enc_sext(A(0, F_ANN + 14), A(0, F_ANN + 13), 1));  // to 15 bits for the compare
    return pc;
  }
  int k_isomax(uint32_t *o) const { return ISO_RING16 ? k_ring16max(o) : k_ann33max(o); }
  // C = (ISO >= thr_iso), ISO = MAP13 - the support maximum (14-bit), kept in F_ISO for the steering and the
  // kill bit: detection, steering and survival read the same quantity.
  int k_gate(uint32_t *o, int thr_iso) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, F_T), A(0, MAP13), 13));
    pc = rep(o, pc, enc_sext(A(0, F_T + 13), A(0, F_T + 12), 1));       // 14-bit MAP13
    pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_ANN), 14), true);         // T = ISO (14-bit)
    pc = rep(o, pc, enc_mov(A(0, F_ISO), A(0, F_T), 14));
    pc = rep(o, pc, enc_sext(A(0, F_T + 14), A(0, F_T + 13), 1));       // to 15 for the compare
    pc = rep_imm(o, pc, enc_subi(A(0, F_T), thr_iso, 15), true);
    pc = rep(o, pc, enc_not(A(0, F_C), A(0, F_T + 14), 1));            // GE
    return pc;
  }
  // MX = 5x5 max of the masked map (sequential W,E,W,E,N,S,N,S steps); F_SCR2 is the shift scratch
  int k_max(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = load_map13(o, pc);
    for (int k = 0; k < nsteps(PATCH_R); ++k) {
      int dy, dx; step_dir_r(k, PATCH_R, &dy, &dx);
      pc = vshift1(o, pc, dy, dx, F_MX, F_SCR2, 14);                      // SCR2 = shift(MX)
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_MX), 14));
      pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_SCR2), 14), true);        // T = MX - SCR2
      pc = pred_op(o, pc, F_T + 13, enc_mov(A(0, F_MX), A(0, F_SCR2), 14)); // MX = SCR2 where less
    }
    return pc;
  }
  // argmax tracking: MX = 5x5 maximum of TRK over the cells whose layout descriptor equals mine (my own patch),
  // sequential W,E,..,N,S; a foreign-descriptor neighbour contributes the -4096 sentinel.  The compare is TRKW
  // bits wide, because the difference of two steered values spans twice their range.  The descriptor comparison
  // runs a bit at a time into 1-bit scratch (MXP holds the image block).
  int k_maxt_label(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, F_MX), A(0, F_TRK), TRKW));
    for (int k = 0; k < nsteps(PATCH_R); ++k) {
      int dy, dx; step_dir_r(k, PATCH_R, &dy, &dx);
      pc = vshift1(o, pc, dy, dx, F_MX, F_MXP, TRKW);                    // MXP = shift(MX)
      pc = rep_imm(o, pc, enc_movi(A(0, F_M), 0, 1));                    // M = "descriptors differ"
      for (int b = 0; b < 8; ++b) {
        pc = vshift1(o, pc, dy, dx, F_DESC + b, F_X1, 1);
        pc = rep(o, pc, enc_xor(A(0, F_X1), A(0, F_DESC + b), 1));
        pc = or1(o, pc, F_M, F_X1);
      }
      pc = pred_imm(o, pc, F_M, F_MXP, 0, 12);                           // sentinel -4096 ...
      pc = pred_imm(o, pc, F_M, F_MXP + 12, (1 << (TRKW - 12)) - 1, TRKW - 12);
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_MX), TRKW));
      pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_MXP), TRKW), true);      // T = MX - MXP
      pc = pred_op(o, pc, F_T + TRKW - 1, enc_mov(A(0, F_MX), A(0, F_MXP), TRKW));
    }
    return pc;
  }
  // nolabel: the same window maximum without the label test (no shift/XOR/OR, no sentinel)
  int k_maxt_plain(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, F_MX), A(0, F_TRK), TRKW));
    for (int k = 0; k < nsteps(PATCH_R); ++k) {
      int dy, dx; step_dir_r(k, PATCH_R, &dy, &dx);
      pc = vshift1(o, pc, dy, dx, F_MX, F_MXP, TRKW);                    // MXP = shift(MX)
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_MX), TRKW));
      pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_MXP), TRKW), true);      // T = MX - MXP
      pc = pred_op(o, pc, F_T + TRKW - 1, enc_mov(A(0, F_MX), A(0, F_MXP), TRKW));
    }
    return pc;
  }
  int k_maxt(uint32_t *o) const { return NOLABEL ? k_maxt_plain(o) : k_maxt_label(o); }
  // MXP := MX where F else 0; C := F (the growing mask of the spread)
  int k_mxp0(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep_imm(o, pc, enc_movi(A(0, F_MXP), 0, TRKW));
    pc = pred_op(o, pc, F_F, enc_mov(A(0, F_MXP), A(0, F_MX), TRKW));
    pc = mov1(o, pc, F_C, F_F);
    return pc;
  }
  // surv: PARK_KILL := BM & (ISO - k >= 0), k the signed kill threshold.  ISO is 14 signed bits and |k| <= 1023,
  // so the 15-bit difference cannot wrap.  The ALU immediate is the 10-bit src field ZERO-extended (enc_raw masks
  // it with & 0x3FF), so a negative k is emitted as an ADD of |k|.
  int emit_kill_park(uint32_t *o, int pc, int k) const {
    pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_ISO), 14));
    pc = rep(o, pc, enc_sext(A(0, F_T + 14), A(0, F_T + 13), 1));       // ISO to 15 bits
    if (k < 0) pc = rep_imm(o, pc, enc_addi(A(0, F_T), -k, 15), true);
    else       pc = rep_imm(o, pc, enc_subi(A(0, F_T), k, 15), true);
    pc = rep(o, pc, enc_not(A(0, PARK_KILL), A(0, F_T + 14), 1));       // ISO >= k
    pc = and1(o, pc, PARK_KILL, F_BM);
    return pc;
  }
  // TRK = where(BM, MAP13, -4096) (trk_iso: where(BM, 0, -4096)) + hyst at the feature's own cell + 4 ISO; the
  // weight 4 is a two-plane field offset.  surv: the kill bit is parked first, while F_ISO is intact.
  int k_trk(uint32_t *o, int hyst, int kthr) const {
    int pc = 0; o[pc++] = enc_setp();
    if (SURV) pc = emit_kill_park(o, pc, kthr);
    if (TRK_ISO) {
      pc = rep_imm(o, pc, enc_movi(A(0, F_TRK), 0, TRKW));               // TRK = 0 ...
      pc = not1(o, pc, F_T, F_BM);
      pc = pred_imm(o, pc, F_T, F_TRK + 12, (1 << (TRKW - 12)) - 1, TRKW - 12);   // ... -4096 outside BM
    } else {
      pc = rep(o, pc, enc_mov(A(0, F_TRK), A(0, MAP13), 13));
      pc = rep(o, pc, enc_sext(A(0, F_TRK + 13), A(0, F_TRK + 12), TRKW - 13));
      pc = not1(o, pc, F_T, F_BM);                                         // T0 = !BM
      pc = pred_imm(o, pc, F_T, F_TRK, 0, 12);                             // -4096 outside BM
      pc = pred_imm(o, pc, F_T, F_TRK + 12, (1 << (TRKW - 12)) - 1, TRKW - 12);
    }
    for (int r = 0; r < V; ++r) {                                        // + hyst at the own cell
      o[pc++] = enc_movp(A(r, F_F));
      o[pc++] = enc_addi(A(r, F_TRK), hyst, TRKW);
    }
    o[pc++] = enc_setp();
    pc = rep_imm(o, pc, enc_movi(A(0, F_T), 0, 2));                      // 4 ISO = ISO << 2
    pc = rep(o, pc, enc_mov(A(0, F_T + 2), A(0, F_ISO), 14));
    pc = rep(o, pc, enc_sext(A(0, F_T + 16), A(0, F_T + 15), TRKW - 16));
    pc = rep(o, pc, enc_add(A(0, F_TRK), A(0, F_T), TRKW), true);
    return pc;
  }
  // argmax survival: C = Mn & (TRK == MXP) & alive, alive = MAP13 >= thr_track (surv 0, 2) and the parked
  // BM & ISO >= k (surv 1, 2).  A negative thr_track is an ADD of its magnitude (see emit_kill_park).  GE lands
  // in F_M, dead from k_m2_init onwards.
  int k_track(uint32_t *o, int thr_track) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_TRK), TRKW));
    pc = rep(o, pc, enc_xor(A(0, F_T), A(0, F_MXP), TRKW));
    for (int b = 1; b < TRKW; ++b) pc = rep(o, pc, enc_or(A(0, F_T), A(0, F_T + b), 1));
    pc = not1(o, pc, F_C, F_T);                                           // C = EQ
    if (SURV != 1) {
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, MAP13), 13));
      pc = rep(o, pc, enc_sext(A(0, F_T + 13), A(0, F_T + 12), 1));
      if (thr_track < 0) pc = rep_imm(o, pc, enc_addi(A(0, F_T), -thr_track, 14), true);
      else               pc = rep_imm(o, pc, enc_subi(A(0, F_T), thr_track, 14), true);
      pc = rep(o, pc, enc_not(A(0, F_M), A(0, F_T + 13), 1));            // GE
      pc = and1(o, pc, F_C, F_M);
    }
    if (SURV) pc = and1(o, pc, F_C, PARK_KILL);
    pc = and1(o, pc, F_C, F_X1);        // Mn: the radius-2 spread of F, saved by k_mn_save
    return pc;
  }
  // ---- LMT: local-maxima tracking, replacing k_maxt / k_mxp0 / the spread / k_mn_save.  G_d(p) = BM(p) &
  // (TRK(p) > TRK(p + src_d)) for d = W, E, N, S, computed once (strict: a tie never moves), then `iters` rounds
  // of the four 1-px sub-steps on the feature plane in F_C, then survival at the post-move cell.  The stored code
  // is the layout descriptor at the new cell.
  // k_lmt_flags (after k_trk): T = TRK(p + src) - TRK(p) in TRKW bits, its sign = TRK(p) strictly greater.
  int k_lmt_flags(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int d = 0; d < 4; ++d) {
      pc = vshift1(o, pc, LMT_SRC_DY[d], LMT_SRC_DX[d], F_TRK, F_MX, TRKW);   // F_MX = TRK(p + src)
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, F_MX), TRKW));
      pc = rep(o, pc, enc_sub(A(0, F_T), A(0, F_TRK), TRKW), true);           // T = TRK(p+src) - TRK(p)
      pc = mov1(o, pc, F_LMT_G + d, F_T + TRKW - 1);                          // G_d = sign
      pc = and1(o, pc, F_LMT_G + d, F_BM);                                    // moves stay inside BM
    }
    return pc;
  }
  // k_lmt: C := F; per sub-step d: TIN = G_d & shift(C, src_d) (the features that move INTO p);
  //   clean:    TOUT = shift(TIN, -src_d); C = (C & !TOUT) | TIN   (a cell that keeps its own feature and
  //             receives another absorbs it);
  //   official: C |= TIN; C &= !shift(C, -src_d)   (the post-copy clear).
  int k_lmt(uint32_t *o, int iters, bool official_rule) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = mov1(o, pc, F_C, F_F);
    for (int it = 0; it < iters; ++it)
      for (int d = 0; d < 4; ++d) {
        pc = vshift1(o, pc, LMT_SRC_DY[d], LMT_SRC_DX[d], F_C, F_LMT_TIN, 1);
        pc = and1(o, pc, F_LMT_TIN, F_LMT_G + d);
        if (!official_rule) {
          pc = vshift1(o, pc, -LMT_SRC_DY[d], -LMT_SRC_DX[d], F_LMT_TIN, F_LMT_TOUT, 1);
          pc = not1(o, pc, F_LMT_TNOT, F_LMT_TOUT);
          pc = and1(o, pc, F_C, F_LMT_TNOT);
          pc = or1(o, pc, F_C, F_LMT_TIN);
        } else {
          pc = or1(o, pc, F_C, F_LMT_TIN);
          pc = vshift1(o, pc, -LMT_SRC_DY[d], -LMT_SRC_DX[d], F_C, F_LMT_TOUT, 1);
          pc = not1(o, pc, F_LMT_TNOT, F_LMT_TOUT);
          pc = and1(o, pc, F_C, F_LMT_TNOT);
        }
      }
    return pc;
  }
  // k_track_lmt: C &= survival at the post-move cell: MAP13 >= thr_track (surv 0, 2), the parked kill bit
  // (surv 1, 2)
  int k_track_lmt(uint32_t *o, int thr_track) const {
    int pc = 0; o[pc++] = enc_setp();
    if (SURV != 1) {
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, MAP13), 13));
      pc = rep(o, pc, enc_sext(A(0, F_T + 13), A(0, F_T + 12), 1));
      if (thr_track < 0) pc = rep_imm(o, pc, enc_addi(A(0, F_T), -thr_track, 14), true);
      else               pc = rep_imm(o, pc, enc_subi(A(0, F_T), thr_track, 14), true);
      pc = rep(o, pc, enc_not(A(0, F_M), A(0, F_T + 13), 1));            // GE -> F_M (dead here)
      pc = and1(o, pc, F_C, F_M);
    }
    if (SURV) pc = and1(o, pc, F_C, PARK_KILL);
    return pc;
  }
  // X1 := C, the radius-2 spread of F: the candidate region must stay the 5x5 window, not the layout patch, or
  // a feature could be re-attached LAYOUT_R px away
  int k_mn_save(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    return mov1(o, pc, F_X1, F_C);
  }
  // X1 := M (start of the M2 dilation)
  int k_m2_init(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    return mov1(o, pc, F_X1, F_M);
  }
  // NEW (X2) = (MAP13 == MX) [& MAP13 >= thr_init] & BM & !M2 & C (the isolation gate)
  int k_detect(uint32_t *o, int thr_init) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = rep(o, pc, enc_mov(A(0, F_T), A(0, MAP13), 13));
    pc = rep(o, pc, enc_xor(A(0, F_T), A(0, F_MX), 13));
    for (int b = 1; b < 13; ++b) pc = rep(o, pc, enc_or(A(0, F_T), A(0, F_T + b), 1));
    pc = not1(o, pc, F_X2, F_T);                                          // X2 = EQ
    if (BIRTH_MAG) {
      pc = rep(o, pc, enc_mov(A(0, F_T), A(0, MAP13), 13));
      pc = rep(o, pc, enc_sext(A(0, F_T + 13), A(0, F_T + 12), 1));
      pc = rep_imm(o, pc, enc_subi(A(0, F_T), thr_init, 14), true);
      pc = rep(o, pc, enc_not(A(0, F_T + 14), A(0, F_T + 13), 1));         // GE
      pc = and1(o, pc, F_X2, F_T + 14);
    }
    pc = and1(o, pc, F_X2, F_BM);
    pc = not1(o, pc, F_T, F_X1);                                          // !M2
    pc = and1(o, pc, F_X2, F_T);
    pc = and1(o, pc, F_X2, F_C);                                          // peak-isolation gate
    return pc;
  }
  // F = C | NEW; DESC = IDESC where NEW.  newdesc: the newborn keeps the laid-out search code (NEW lies outside
  // M2, which contains the layout mask, so DESC there is this frame's s).
  int k_end(uint32_t *o) const {
    int pc = 0; o[pc++] = enc_setp();
    pc = mov1(o, pc, F_F, F_C);
    pc = or1(o, pc, F_F, F_X2);
    if (!NEWDESC) pc = pred_op(o, pc, F_X2, enc_mov(A(0, F_DESC), A(0, F_IDESC), 8));
    return pc;
  }
  // I/O
  int k_ldg(uint32_t *o, int r, int field, int nplanes) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int b = 0; b < nplanes; ++b) o[pc++] = enc_ldg(A(r, field) + b, b);
    return pc;
  }
  // F readback: byte bit b = F of region (first + b), zeros beyond V
  int k_stg_f(uint32_t *o, int first) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int b = 0; b < 8; ++b) {
      const int r = first + b;
      o[pc++] = (r < V) ? enc_stg(A(r, F_F), b) : enc_stg(A(0, F_Z), b);
    }
    return pc;
  }
  int k_stg_desc(uint32_t *o, int r) const {
    int pc = 0; o[pc++] = enc_setp();
    for (int b = 0; b < 8; ++b) o[pc++] = enc_stg(A(r, F_DESC) + b, b);
    return pc;
  }
};

}  // namespace descriptor_in_pixel
