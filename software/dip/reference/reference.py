#!/usr/bin/env python3
"""Independent NumPy reference of Descriptor-In-Pixel (DIP) point-feature tracking on CEREALS
(software/dip/reference), written separately from the kernel generator (software/dip/cereals) and the C++
reference (reference.hpp, next to this file); it is the specification every DIP implementation is checked against.

One frame (an n x n uint8 image; any n here, the array runs n = R x 48 or R x 60, R = 1, 3, 4):
  1. search code s: the XorShift32 byte, or (s_seq "counter") the official +1 counter's code;
     every non-feature cell takes DESC = s, then the features' (DESC) patches are laid out with
     radius LAYOUT_R = 5 (the descriptor each cell is read with: DESC_L).
  2. image: img_blur two-tap passes per axis (0 = none); response RSP = sum_i (+-) d_i over the 8
     descriptor rays, d_i = SRC - shift(SRC, ray i), the sign from DESC_L bit i; SRC = L(I) (resp
     "LI") or the image (resp "I").  IDESC bit i = (I - shift(I, ray i) >= 0).  MAP = RSP >> 2
     (L(I)) or RSP (I, unshifted).
  3. isolation ISO = MAP - max of MAP over the support (iso_support "ann33": the Chebyshev ring
     at 3; "ring16": the official 16-point radius-3 ring).
  4. birth NEW = !dilate(M, excl_r) & BM & (DET == 5x5 max of DET) [& DET >= thr_init] &
     ISO >= iso_init, DET = MAP inside the border mask BM (6 px), -4096 outside.
  5. tracking on TRK = BASE (or 0 with trk_obj "iso") + hyst at the feature's own cell + 4 ISO:
     "argmax": the 5x5 window maximum over cells with the same layout descriptor (label_mask) and
     its spread back to the feature; "lmt": lmt_iters rounds of W,E,N,S strict hill climbing.
     Survival at the new cell: BASE >= thr_track (surv "map"), BM & ISO >= surv_iso_thr ("iso"),
     or both ("map_and_iso").
  6. F = tracked | NEW; DESC = the laid-out descriptor, a newborn taking IDESC (new_desc "idesc")
     or keeping the search code (new_desc "search").

The default configuration is S10 (official-faithful); PRESETS holds the other settings tested in
the official-diff campaign.  The fields map one to one onto the C++ build flags and operands
(software/dip/cereals/README.md).

  python software/dip/reference/reference.py synth  <clip.u8> [--n 144 --frames 60]
  python software/dip/reference/reference.py expect <clip.u8> <n> <frames> <out_stem> [--setting s10]
  python software/dip/reference/reference.py check  <app_stem> <expected_stem> <n> <frames>

  from reference import Tracker, PRESETS
  tr = Tracker(144, PRESETS["s10"]); F, DESC = tr.step(frame)
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

OFF = [(-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (-2, 2), (2, -2), (2, 2)]   # descriptor rays (dy, dx)
RING4 = [(-3, 0), (3, 0), (0, -3), (0, 3)]
RING16 = [(0, 3), (0, -3), (3, 0), (-3, 0), (1, 3), (-1, 3), (1, -3), (-1, -3),
          (3, 1), (3, -1), (-3, 1), (-3, -1), (2, 2), (2, -2), (-2, 2), (-2, -2)]
LAYOUT_R = 5          # descriptor layout patch radius
NMS_R = 2             # detection maximum / tracking window radius (the per-frame step bound)
BORDER = 6            # valid area: BORDER <= y, x < n - BORDER
WEIGHT = 4            # isolation steering weight on the tracking map
MASK_VALUE = -4096
XS_SEED = 0x2545F491
# the official search code is a +1 counter c; our ray i samples official ray RAY_OF_OFF[i], whose value
# bit (7 - ray) means sample > centre, the complement of our bit (centre >= sample)
RAY_OF_OFF = [6, 2, 0, 4, 7, 5, 1, 3]
CTR_LUT = [sum((1 - ((c >> (7 - RAY_OF_OFF[i])) & 1)) << i for i in range(8)) for c in range(256)]
# LMT: W, E, N, S one-pixel moves; a feature entering p comes from p + src
LMT_SRC = [(0, 1), (0, -1), (1, 0), (-1, 0)]


@dataclass(frozen=True)
class Config:
    """S10 (official-faithful) by default.  Build flag / operand in brackets."""
    thr_init: int = 31             # birth magnitude threshold                       [thr_init]
    thr_track: int = 31            # survival threshold on the map                   [thr_track]
    iso_init: int = 31             # birth isolation threshold                       [thr_iso]
    hyst: int = 0                  # stay bonus at the feature's own cell            [hyst]
    excl_r: int = 3                # birth exclusion beyond the layout patch         [DIP_EXCL_R]
    resp: str = "I"                # "LI" | "I"                                       [DIP_RESP_LI / DIP_RESP_I_DIRECT]
    iso_support: str = "ring16"    # "ann33" | "ring16"                               [DIP_ISO_RING16]
    s_seq: str = "counter"         # "xorshift" | "counter"                           [sseq]
    s_ctr_start: int = 0           # the counter's start c0 (the first frame uses c0 + 1)  [start]
    new_desc: str = "search"       # "idesc" | "search"                               [DIP_NEWDESC]
    img_blur: int = 4              # two-tap passes per axis: 0, 4 or 5               [DIP_BLUR]
    trk_op: str = "lmt"            # "argmax" | "lmt"                                  [DIP_LMT]
    lmt_iters: int = 2             # LMT rounds (2 or 3)                              [DIP_LMT]
    lmt_rule: str = "clean"        # "clean" | "official" (post-copy clear)           [DIP_LMT_RULE]
    trk_obj: str = "iso"           # "map" | "iso" (no map term in TRK)               [DIP_TRK_ISO]
    label_mask: bool = True        # window maximum over the own label only           [DIP_NOLABEL]
    surv: str = "iso"              # "map" | "iso" | "map_and_iso"                    [DIP_SURV]
    surv_iso_thr: int = -10        # signed kill threshold k (ISO >= k survives)      [kthr]
    birth_mag: bool = False        # the DET >= thr_init term at birth                [DIP_BIRTH_MAG]

    def validate(self) -> "Config":
        assert self.resp in ("LI", "I") and self.iso_support in ("ann33", "ring16")
        assert self.s_seq in ("xorshift", "counter") and 0 <= self.s_ctr_start <= 255
        assert self.s_seq == "counter" or self.s_ctr_start == 0, "start is inert without the counter"
        assert self.new_desc in ("idesc", "search") and self.img_blur in (0, 4, 5)
        assert self.trk_op in ("argmax", "lmt") and self.lmt_rule in ("clean", "official")
        assert self.trk_op == "lmt" or (self.lmt_iters == 2 and self.lmt_rule == "clean"), "LMT fields are inert"
        assert self.trk_op == "argmax" or self.label_mask, "LMT has no label mask"
        assert self.trk_op == "argmax" or self.lmt_iters in (2, 3)
        assert self.trk_obj in ("map", "iso") and self.surv in ("map", "iso", "map_and_iso")
        assert self.surv != "map" or self.surv_iso_thr == 0, "kthr is inert under surv 'map'"
        return self

    @property
    def map_shift(self) -> int:
        return 2 if self.resp == "LI" else 0


H96 = Config(thr_init=60, thr_track=60, iso_init=60, hyst=96, resp="LI", iso_support="ann33",
             s_seq="xorshift", new_desc="idesc", img_blur=0, trk_op="argmax", trk_obj="map",
             surv="map", surv_iso_thr=0, birth_mag=True)          # the official-diff control
PRESETS = {
    "s10": Config(),                                                                       # official-faithful
    "s10_hyst": replace(Config(), img_blur=5, hyst=64, surv_iso_thr=-60, iso_init=45,      # S10 tuned for long-horizon stability
                        excl_r=7, lmt_iters=3),                                            # (non-overlapping layout patches, minimal reversals)
    "ctrl": H96,
    "a3": replace(H96, img_blur=4, thr_init=27, thr_track=27, hyst=43, iso_init=23),       # A3 image blur
    "a10p": replace(H96, surv="map_and_iso", surv_iso_thr=-20),                           # A10' kill on ISO
    "best": replace(H96, img_blur=4, thr_init=27, thr_track=27, hyst=43, iso_init=23,     # official-best
                    surv="map_and_iso", surv_iso_thr=-9),
    "s8": replace(Config(), resp="LI", iso_support="ann33", thr_init=20, thr_track=20, iso_init=42, surv_iso_thr=-7),
    "s9": replace(Config(), iso_support="ann33", iso_init=30),
    "t4": replace(Config(), img_blur=5, thr_init=30, thr_track=30, iso_init=27),
}


# ── integer building blocks (the fabric's NEWS moves: zero fill at the array edge) ──────────────
def shift(a, dy, dx):
    """out[y, x] = a[y + dy, x + dx], zero outside."""
    n = a.shape[0]
    out = np.zeros_like(a)
    ys0, ys1 = max(0, dy), min(n, n + dy)
    xs0, xs1 = max(0, dx), min(n, n + dx)
    out[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = a[ys0:ys1, xs0:xs1]
    return out


def dilate(m, payloads, r):
    """Grow mask m by r (W,E x r then N,S x r, first wins), carrying the payloads along."""
    m = m.copy()
    payloads = [p.copy() for p in payloads]
    for dy, dx in [(0, -1), (0, 1)] * r + [(-1, 0), (1, 0)] * r:
        take = (~m) & shift(m, dy, dx)
        payloads = [np.where(take, shift(p, dy, dx), p) for p in payloads]
        m = m | take
    return m, payloads


def window_max(b, r):
    h = b
    for dy, dx in [(0, -1), (0, 1)] * r + [(-1, 0), (1, 0)] * r:
        h = np.maximum(h, shift(h, dy, dx))
    return h


def masked_max(b, tag, r):
    """Window maximum over the cells whose tag equals the centre's; a foreign cell reads -4096."""
    h = b
    for dy, dx in [(0, -1), (0, 1)] * r + [(-1, 0), (1, 0)] * r:
        h = np.maximum(h, np.where(shift(tag, dy, dx) == tag, shift(h, dy, dx), MASK_VALUE))
    return h


def iso_map(m, support):
    """m minus the maximum of m over the isolation support."""
    if support == "ann33":                       # the ring at Chebyshev distance 3, row/column composed
        Y = m
        for _ in range(3):
            for d in (-1, 1):
                Y = np.maximum(Y, shift(Y, d, 0))
        X = m
        for _ in range(2):
            for d in (-1, 1):
                X = np.maximum(X, shift(X, 0, d))
        mx = None
        for d in (3, -3):
            for cand in (shift(Y, 0, d), shift(X, d, 0)):
                mx = cand if mx is None else np.maximum(mx, cand)
        return m - mx
    mx = None
    for dy, dx in RING16:
        s = shift(m, dy, dx)
        mx = s if mx is None else np.maximum(mx, s)
    return m - mx


def img_blur(I, passes):
    """Two-tap passes per axis, x first then y; even passes average with the E / S neighbour, odd ones
    with the W / N neighbour, floored (4 = [1,4,6,4,1]/16, 5 = [1,5,10,10,5,1]/32)."""
    for axis in (1, 0):
        for p in range(passes):
            d = 1 if p % 2 == 0 else -1
            I = (I + (shift(I, 0, d) if axis == 1 else shift(I, d, 0))) >> 1
    return I


def lmt(F, TRK, BM, iters, rule):
    """Local-maxima tracking: flags G_d(p) = BM(p) & (TRK(p) > TRK(p + src_d)) computed once, then
    `iters` rounds of the W, E, N, S one-pixel moves of the feature mask."""
    G = [BM & (TRK > shift(TRK, dy, dx)) for dy, dx in LMT_SRC]
    C = F.copy()
    for _ in range(iters):
        for d, (dy, dx) in enumerate(LMT_SRC):
            tin = G[d] & shift(C, dy, dx)
            if rule == "clean":
                C = (C & ~shift(tin, -dy, -dx)) | tin
            else:
                C = C | tin
                C = C & ~shift(C, -dy, -dx)
    return C


class Tracker:
    def __init__(self, n, cfg: Config | None = None):
        self.n = n
        self.cfg = (cfg or Config()).validate()
        self.F = np.zeros((n, n), dtype=bool)
        self.DESC = np.zeros((n, n), dtype=np.int64)
        self.BM = np.zeros((n, n), dtype=bool)
        self.BM[BORDER:n - BORDER, BORDER:n - BORDER] = True
        self.xs = XS_SEED
        self.ctr = self.cfg.s_ctr_start

    def search_code(self):
        x = self.xs                                   # the XorShift32 byte is drawn in both modes
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.xs = x & 0xFFFFFFFF
        if self.cfg.s_seq == "counter":
            self.ctr = (self.ctr + 1) & 0xFF
            return CTR_LUT[self.ctr]
        return self.xs & 0xFF

    def step(self, frame):
        """One frame -> (F, DESC): the feature mask and the descriptor plane (meaningful where F)."""
        c, BM = self.cfg, self.BM
        I = frame.astype(np.int64)
        if c.img_blur:
            I = img_blur(I, c.img_blur)
        s = self.search_code()
        # 1. layout
        M, (DESC_L,) = dilate(self.F, [np.where(self.F, self.DESC, s)], LAYOUT_R)
        # 2. response and the image descriptor
        SRC = (4 * I - sum(shift(I, dy, dx) for dy, dx in RING4)) if c.resp == "LI" else I
        RSP = np.zeros_like(I)
        IDESC = np.zeros_like(I)
        for i, (dy, dx) in enumerate(OFF):
            IDESC |= ((I - shift(I, dy, dx)) >= 0).astype(np.int64) << i
            d = SRC - shift(SRC, dy, dx)
            RSP += np.where((DESC_L >> i) & 1 == 1, d, -d)
        MAP = RSP >> c.map_shift
        ISO = iso_map(MAP, c.iso_support)
        BASE = np.where(BM, MAP, MASK_VALUE)
        # 3. birth
        NEW = (~dilate(M, [], c.excl_r)[0]) & BM & (BASE == window_max(BASE, NMS_R)) & (ISO >= c.iso_init)
        if c.birth_mag:
            NEW &= BASE >= c.thr_init
        # 4. tracking
        TBASE = BASE if c.trk_obj == "map" else np.where(BM, 0, MASK_VALUE)
        TRK = np.where(self.F, TBASE + c.hyst, TBASE) + WEIGHT * ISO
        map_ok = BASE >= c.thr_track
        iso_ok = BM & (ISO >= c.surv_iso_thr)
        alive = {"map": map_ok, "iso": iso_ok, "map_and_iso": map_ok & iso_ok}[c.surv]
        if c.trk_op == "lmt":
            C = lmt(self.F, TRK, BM, c.lmt_iters, c.lmt_rule) & alive
        else:
            MXT = masked_max(TRK, DESC_L, NMS_R) if c.label_mask else window_max(TRK, NMS_R)
            Mn, (MXP,) = dilate(self.F, [np.where(self.F, MXT, 0)], NMS_R)
            C = Mn & (TRK == MXP) & alive
        # 5. state
        self.F = C | NEW
        self.DESC = np.where(NEW, IDESC, DESC_L) if c.new_desc == "idesc" else DESC_L
        return self.F, self.DESC


def canonical_update(h, F, D):
    """The board's canonical hash, per frame: the n*n feature bytes, then the descriptors with inactive
    cells zeroed."""
    h.update(F.astype(np.uint8).tobytes())
    h.update(np.where(F, D, 0).astype(np.uint8).tobytes())


def read_clip(path, n, frames):
    raw = np.fromfile(path, np.uint8)
    if raw.size != n * n * frames:
        raise SystemExit(f"{path}: {raw.size} bytes, expected {frames} frames of {n}x{n}")
    return raw.reshape(frames, n, n)


def synth(out, n=144, frames=60, seed=2026):
    """A dataset-free test clip: a band-limited random texture under a slow smooth motion (translation of
    0.25 .. 1 px per frame plus a small rotation), bilinear, quantised to uint8."""
    rng = np.random.default_rng(seed)
    pad = 48
    m = n + 2 * pad
    fy = np.fft.fftfreq(m)[:, None]; fx = np.fft.fftfreq(m)[None, :]
    tex = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((m, m))) * np.exp(-(fy ** 2 + fx ** 2) / (2 * 0.05 ** 2))))
    tex = 128 + 60 * tex / tex.std()
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    vy, vx = rng.uniform(-1, 1, 2)
    rot = rng.uniform(-0.002, 0.002)
    out_frames = []
    for t in range(frames):
        cy = cx = (n - 1) / 2
        y = yy + pad + t * vy + t * rot * (xx - cx)
        x = xx + pad + t * vx - t * rot * (yy - cy)
        y0 = np.clip(np.floor(y).astype(int), 0, m - 2); x0 = np.clip(np.floor(x).astype(int), 0, m - 2)
        wy, wx = y - y0, x - x0
        v = ((1 - wy) * ((1 - wx) * tex[y0, x0] + wx * tex[y0, x0 + 1]) + wy * ((1 - wx) * tex[y0 + 1, x0] + wx * tex[y0 + 1, x0 + 1]))
        out_frames.append(np.clip(np.rint(v), 0, 255).astype(np.uint8))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.stack(out_frames).tofile(out)
    print(f"{frames} frames of {n}x{n} -> {out}")


def expect(clip, n, frames, stem, setting="s10"):
    """Run the reference on a clip; write <stem>.u8 (F per frame) and <stem>-descriptors.u8 (DESC per
    frame, zero where F = 0) and print the canonical hash."""
    tr = Tracker(n, PRESETS[setting])
    h = hashlib.sha256()
    with open(f"{stem}.u8", "wb") as fo, open(f"{stem}-descriptors.u8", "wb") as do:
        for I in read_clip(clip, n, frames):
            F, D = tr.step(I)
            canonical_update(h, F, D)
            fo.write(F.astype(np.uint8).tobytes())
            do.write(np.where(F, D, 0).astype(np.uint8).tobytes())
    print(f"{setting}: {frames} frames of {n}x{n}, canonical sha256 {h.hexdigest()}")


def check(app_stem, exp_stem, n, frames):
    """Compare the app's feature planes exactly and its descriptors at the active cells."""
    nn = n * n
    af = np.fromfile(f"{app_stem}.u8", np.uint8).reshape(frames, nn)
    ad = np.fromfile(f"{app_stem}-descriptors.u8", np.uint8).reshape(frames, nn)
    ef = np.fromfile(f"{exp_stem}.u8", np.uint8).reshape(frames, nn)
    ed = np.fromfile(f"{exp_stem}-descriptors.u8", np.uint8).reshape(frames, nn)
    flag_bad = int((af != ef).sum())
    desc_bad = int(((af == 1) & (ad != ed)).sum())
    h = hashlib.sha256()
    for t in range(frames):
        canonical_update(h, af[t] == 1, ad[t])
    print(f"{frames} frames: {flag_bad} feature-flag and {desc_bad} descriptor mismatches; app canonical sha256 {h.hexdigest()}")
    return 0 if flag_bad == 0 and desc_bad == 0 else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_s = sub.add_parser("synth"); a_s.add_argument("out"); a_s.add_argument("--n", type=int, default=144)
    a_s.add_argument("--frames", type=int, default=60); a_s.add_argument("--seed", type=int, default=2026)
    a_e = sub.add_parser("expect")
    for k in ("clip", "n", "frames", "stem"):
        a_e.add_argument(k)
    a_e.add_argument("--setting", default="s10", choices=sorted(PRESETS))
    a_c = sub.add_parser("check")
    for k in ("app_stem", "exp_stem", "n", "frames"):
        a_c.add_argument(k)
    a = ap.parse_args()
    if a.cmd == "synth":
        synth(a.out, a.n, a.frames, a.seed)
    elif a.cmd == "expect":
        expect(a.clip, int(a.n), int(a.frames), a.stem, a.setting)
    else:
        sys.exit(check(a.app_stem, a.exp_stem, int(a.n), int(a.frames)))
