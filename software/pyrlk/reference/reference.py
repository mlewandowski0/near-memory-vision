#!/usr/bin/env python3
"""Independent NumPy reference of `lkpyr`, pyramidal Lucas-Kanade optical flow (software/pyrlk).

The specification every PyrLK implementation is checked against: its `stream` output (expected_stream.bin) is the
expectation of the Cereals program (../cereals), the A53 baseline (../ARM_A53) and the Jetson port. Integer
arithmetic that mirrors the array program step for step, written separately from the C++ reference
(lkpyr_reference.hpp) and from the program's kernel generators. A 3M x 3M frame pair (f1, f2) in, the M x M
per-PE field out (M = 48: 144 x 144 frames; M = 60: 180 x 180 frames on the 60 x 60 array; the size is taken from
the frames, `--size` on the command line):

  Level 2 (one unit = 3 PEs = 9 px): A2 = (3x3 PE box of A1 + 4) >> 3, one binomial round with taps 3 PEs apart;
    one LK solve against B2 unwarped: gradients over +-3 PEs (zero where a +-3 neighbour is outside the array),
    it = 2 (B2 - A2), a 5x5 window of taps 3 PEs apart, block floating point to 12 bits, Q.7 quotients
    (|q| <= 128 = one unit, 0 where det <= trace). F2 = 512 + q, a separable median of 3 (taps 3 apart), then
    binomial rounds with tap spacings SCHED2.
  Level 1 (one unit = 1 PE = 3 px): A1 = (sum of the 3x3 block) >> 3. F1 = 2048 + 3 (F2 - 512); two solves, each
    against B1 shifted per PE by K1 = clip(round((F1 - 2048) / 128), +-6) and warped by the residual (clamped to
    +-2 units, quarter units, bilinear, 2 x value); F1 = 128 K1 + (the quarter-rounded residual) + q, a median of
    3, binomial rounds SCHED1.
  Fine level (pixels): F = clip(2048 + 3 (F1 - 2048), 0, 4095) (Q.7 px, bias 16 px). The block shift
    K = clip(floor((F - 2048 + 192) / 384), +-4) moves B per block once; two iterations of: upsample the field
    per region, residual 512 + clip(T - 2048 - 384 K, +-256), quarter-pixel warp (4 x grey), pixel gradients
    (zero on the frame's outer 1-px ring), products summed per block, 3x3 PE window, solve; F = 2048 + 384 K +
    (the quarter-rounded residual at the PE's centre) + q, clipped to 12 bits. Binomial rounds SCHED0 between the
    iterations and at the end.

The output (`lkpyr_field`) is that M x M field: pairs (Fu, Fv) of 12-bit Q.7 values, u = Fu / 128 - 16 px,
stored as two little-endian uint16 per PE, row-major -- the app's out_NNNNN.u8.

  python software/pyrlk/reference/reference.py synth  <pairs.bin> [--units N] [--size 144|180]
  python software/pyrlk/reference/reference.py expect <pairs.bin> <expected.bin> [--jobs N] [--size 144|180]
  python software/pyrlk/reference/reference.py stream <frames.u8> <expected_stream.bin> [--jobs N] [--size 144|180]
  python software/pyrlk/reference/reference.py check  <out_dir> <expected.bin> [--size 144|180]

  from reference import lkpyr_field
  F = lkpyr_field(f1, f2)                        # (M, M, 2) uint16, M = f1.shape[0] // 3
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

R = 3                      # pixels per PE along each axis (virtual patching)
SIZE = 144                 # default frame side (48 x 48 PEs); 180 on the 60 x 60 array
QF = 7                     # Q.7 fields and quotients
WS = 12                    # width of the normalised LK sums (block floating point)
QCLIP = 1 << QF            # |q| <= 128 = one unit
BIASF = 4 << QF            # level-2 field / fine residual bias (4 units)
BIAS1 = 16 << QF           # level-1 field bias (16 units)
OUT_BIAS = 16 << QF        # the output field: F = 2048 + 128 u, u in px, [-16, 16)
FMIN, FMAX = 2 << QF, 6 << QF   # the fine warp's residual clamp: +-2 px around the block shift
FRES_MAX = 2 << QF
KMAX1 = 2                  # level-1 warp residual clamp, +-2 units around K1
K1MAX = 6                  # level-1 integer PE shift, [-6, 6] PEs
KMAXB = 4                  # fine block shift, [-4, 4] blocks (+-12 px)
WB = 2                     # coarse warps in quarter units
SCHED0, SCHED1, SCHED2 = (1, 2, 3), (1, 2, 3, 4, 6), (3, 6, 9, 12)   # binomial rounds: tap spacing per round


# ── integer building blocks (the fabric's NEWS moves: zero fill at the array edge) ──────────────────
def shift_zero(a, dy, dx):
    """out[y, x] = a[y + dy, x + dx], zero outside."""
    n = a.shape[0]
    out = np.zeros_like(a)
    ys0, ys1 = max(0, dy), min(n, n + dy)
    xs0, xs1 = max(0, dx), min(n, n + dx)
    out[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = a[ys0:ys1, xs0:xs1]
    return out


def gather_axis(img, off, axis):
    """out[p] = img[p + off[p] along axis], zero outside -- the predicated multi-hop NEWS move."""
    out = np.zeros_like(img)
    for k in np.unique(off):
        k = int(k)
        out = np.where(off == k, shift_zero(img, k, 0) if axis == 0 else shift_zero(img, 0, k), out)
    return out


def box_spaced(p, spacing, win):
    """win x win box of taps `spacing` PEs apart, zero outside the array."""
    h = win // 2
    out = np.zeros_like(p)
    for dy in range(-h, h + 1):
        for dx in range(-h, h + 1):
            out += shift_zero(p, dy * spacing, dx * spacing)
    return out


def bitlen(x):
    return np.where(x > 0, np.floor(np.log2(np.maximum(x, 1))).astype(np.int64) + 1, 0)


def solve(s):
    """Block floating point + solve + Q.7 division on the five windowed sums; 0 where det <= trace."""
    Mx = np.abs(s["xx"]) | np.abs(s["yy"]) | np.abs(s["xy"]) | np.abs(s["xt"]) | np.abs(s["yt"])
    k = np.maximum(bitlen(Mx) - (WS - 1), 0)
    sp = {key: v >> k for key, v in s.items()}
    sxx, syy, sxy, sxt, syt = sp["xx"], sp["yy"], sp["xy"], sp["xt"], sp["yt"]
    det = sxx * syy - sxy * sxy
    ok = det > (sxx + syy)
    safe = np.where(ok, det, 1)

    def quot(num):
        q = np.minimum((np.abs(num) << QF) // safe, QCLIP)
        return np.where(ok, np.where(num < 0, -q, q), 0)
    return quot(sxy * syt - syy * sxt), quot(sxy * sxt - sxx * syt)


def products(ix, iy, it):
    return dict(xx=ix * ix, yy=iy * iy, xy=ix * iy, xt=ix * it, yt=iy * it)


def binom(F, sched):
    """One [1 2 1]/4 round per entry of `sched` (its tap spacing), y then x; a neighbour outside = the centre."""
    m = F.shape[0]
    idx = np.arange(m)
    for s in sched:
        for axis in (0, 1):
            lo = np.take(F, np.where(idx - s >= 0, idx - s, idx), axis=axis)
            hi = np.take(F, np.where(idx + s < m, idx + s, idx), axis=axis)
            F = (lo + 2 * F + hi + 2) >> 2
    return F


def median3(F, s):
    """Separable median of 3 (x then y), taps `s` PEs apart, zero outside the array."""
    for axis in (1, 0):
        lo = shift_zero(F, 0, -s) if axis == 1 else shift_zero(F, -s, 0)
        hi = shift_zero(F, 0, s) if axis == 1 else shift_zero(F, s, 0)
        F = np.maximum(np.minimum(lo, F), np.minimum(np.maximum(lo, F), hi))
    return F


# ── coarse levels (per-PE images) ─────────────────────────────────────────────────────────────────
def grid_lk(a, bw2, s):
    """LK of the per-PE image `a` against bw2 = 2 x the (warped) image: gradients over +-s PEs, zeroed where a
    +-s neighbour is outside the array; a 5x5 window of taps s PEs apart."""
    M = a.shape[0]
    inside = np.zeros((M, M), bool); inside[s:M - s, s:M - s] = True
    ix = np.where(inside, shift_zero(a, 0, s) - shift_zero(a, 0, -s), 0)
    iy = np.where(inside, shift_zero(a, s, 0) - shift_zero(a, -s, 0), 0)
    return solve({k: box_spaced(v, s, 5) for k, v in products(ix, iy, bw2 - 2 * a).items()})


def level1_warp(b1, F_u, F_v):
    """B1 shifted per PE by K1 (two-stage gather: rows by K1v, then the columns of that by K1u), then the
    bilinear gather at the residual F - 128 K1, clamped to +-KMAX1 units, quarter units. Returns
    (2 x the warped value, K1u, K1v, the quarter-rounded residual positions)."""
    Ku = np.clip((F_u - BIAS1 + 64) >> 7, -K1MAX, K1MAX); Kv = np.clip((F_v - BIAS1 + 64) >> 7, -K1MAX, K1MAX)
    bs = gather_axis(gather_axis(b1, Kv, 0), Ku, 1)
    lo, hi, sh, W = BIAS1 - (KMAX1 << QF), BIAS1 + (KMAX1 << QF), QF - WB, 1 << WB
    Fq_u = (np.clip(F_u - (Ku << 7), lo, hi) + (1 << (sh - 1))) >> sh
    Fq_v = (np.clip(F_v - (Kv << 7), lo, hi) + (1 << (sh - 1))) >> sh
    ku, wu = (Fq_u >> WB) - (BIAS1 >> QF), Fq_u & (W - 1)
    kv, wv = (Fq_v >> WB) - (BIAS1 >> QF), Fq_v & (W - 1)
    X0 = gather_axis(bs, kv, 0); X1 = gather_axis(bs, kv + 1, 0)
    Ya = gather_axis(X0, ku, 1); Yb = gather_axis(X0, ku + 1, 1)
    Yc = gather_axis(X1, ku, 1); Yd = gather_axis(X1, ku + 1, 1)
    R0 = W * Ya + wu * (Yb - Ya); R1 = W * Yc + wu * (Yd - Yc)
    bw2 = (W * R0 + wv * (R1 - R0)) >> (2 * WB - 1)
    return bw2, Ku, Kv, Fq_u << sh, Fq_v << sh


# ── fine level (pixels) ───────────────────────────────────────────────────────────────────────────
def _nb(A, axis, d):
    """Neighbour at +d along `axis` on the PE grid, replicate at the border."""
    B = np.roll(A, -d, axis)
    if axis == 1:
        if d > 0: B[:, -1] = A[:, -1]
        else: B[:, 0] = A[:, 0]
    else:
        if d > 0: B[-1] = A[-1]
        else: B[0] = A[0]
    return B


def upsample(P):
    """M x M per-PE field -> 3M x 3M: centre region = P, off-centre = (3 P + P_nb + 2) >> 2 (y, then x)."""
    N = R * P.shape[0]
    out = np.zeros((N, N), dtype=np.int64)
    for ry in range(R):
        rowv = P if ry == 1 else (3 * P + _nb(P, 0, ry - 1) + 2) >> 2
        for rx in range(R):
            out[ry::R, rx::R] = rowv if rx == 1 else (3 * rowv + _nb(rowv, 1, rx - 1) + 2) >> 2
    return out


def quarter(F):
    """Clamped quarter-pixel decomposition of a Q.7 residual field (bias 4 px): (k in [-2, 2], w in 0..3)."""
    Fq = (np.clip(F, FMIN, FMAX) + 16) >> 5
    return (Fq >> 2) - 4, Fq & 3


def warp4(b, U, V):
    """Bilinear warp of b at the per-pixel residual field (U, V): two-stage gather, quarter weights, 4 x grey."""
    ky, wy = quarter(V); kx, wx = quarter(U)
    X0 = gather_axis(b, ky, 0); X1 = gather_axis(b, ky + 1, 0)
    Ya = gather_axis(X0, kx, 1); Yb = gather_axis(X0, kx + 1, 1)
    Yc = gather_axis(X1, kx, 1); Yd = gather_axis(X1, kx + 1, 1)
    R0 = 4 * Ya + wx * (Yb - Ya); R1 = 4 * Yc + wx * (Yd - Yc)
    return (4 * R0 + wy * (R1 - R0)) >> 2


def fine_lk(a, bw4):
    """Block LK on (a, bw4 = 4 x warped): pixel gradients zeroed on the outer 1-px ring, it = (bw4 - 4 a) >> 1,
    products summed over each PE's 3x3 block, a 3x3 PE window."""
    N = a.shape[0]; M = N // R
    ring = np.zeros((N, N), bool); ring[1:N - 1, 1:N - 1] = True
    ix = np.where(ring, shift_zero(a, 0, 1) - shift_zero(a, 0, -1), 0)
    iy = np.where(ring, shift_zero(a, 1, 0) - shift_zero(a, -1, 0), 0)
    s = {k: box_spaced(v.reshape(M, R, M, R).sum(axis=(1, 3)), 1, 3) for k, v in products(ix, iy, (bw4 - 4 * a) >> 1).items()}
    return solve(s)


def per_block(K):
    return np.repeat(np.repeat(K, R, 0), R, 1)


# ── the program ───────────────────────────────────────────────────────────────────────────────────
def lkpyr(f1, f2, sched0=SCHED0):
    """The M x M field (Fu, Fv), int64, 12-bit Q.7 with bias 2048 (M = side / 3)."""
    a = f1.astype(np.int64); b = f2.astype(np.int64)
    N = a.shape[0]; M = N // R
    assert a.shape == (N, N) == b.shape and N % R == 0, "square frames, a multiple of 3 px"
    a1 = a.reshape(M, R, M, R).sum(axis=(1, 3)) >> 3; b1 = b.reshape(M, R, M, R).sum(axis=(1, 3)) >> 3
    # level 2
    a2 = binom((box_spaced(a1, 1, 3) + 4) >> 3, (3,)); b2 = binom((box_spaced(b1, 1, 3) + 4) >> 3, (3,))
    qu, qv = grid_lk(a2, 2 * b2, 3)
    F2u = binom(median3(qu, 3) + BIASF, SCHED2); F2v = binom(median3(qv, 3) + BIASF, SCHED2)
    # level 1
    F1u = BIAS1 + 3 * (F2u - BIASF); F1v = BIAS1 + 3 * (F2v - BIASF)
    for _ in range(2):
        bw2, Ku, Kv, base_u, base_v = level1_warp(b1, F1u, F1v)
        qu, qv = grid_lk(a1, bw2, 1)
        F1u = (Ku << 7) + base_u + qu; F1v = (Kv << 7) + base_v + qv
        F1u = binom(median3(F1u - BIAS1, 1) + BIAS1, SCHED1); F1v = binom(median3(F1v - BIAS1, 1) + BIAS1, SCHED1)
    # fine level
    Fu = np.clip(OUT_BIAS + 3 * (F1u - BIAS1), 0, 4095); Fv = np.clip(OUT_BIAS + 3 * (F1v - BIAS1), 0, 4095)
    Ku = np.clip((Fu - OUT_BIAS + 192) // 384, -KMAXB, KMAXB); Kv = np.clip((Fv - OUT_BIAS + 192) // 384, -KMAXB, KMAXB)
    bs = gather_axis(gather_axis(b, per_block(Kv) * 3, 0), per_block(Ku) * 3, 1)
    for it in range(2):
        if it:
            Fu = binom(Fu, sched0); Fv = binom(Fv, sched0)
        U = BIASF + np.clip(upsample(Fu) - OUT_BIAS - 384 * per_block(Ku), -FRES_MAX, FRES_MAX)
        V = BIASF + np.clip(upsample(Fv) - OUT_BIAS - 384 * per_block(Kv), -FRES_MAX, FRES_MAX)
        qu, qv = fine_lk(a, warp4(bs, U, V))
        Cu = OUT_BIAS + 384 * Ku - BIASF; Cv = OUT_BIAS + 384 * Kv - BIASF
        FqU = (np.clip(Fu - Cu, FMIN, FMAX) + 16) >> 5; FqV = (np.clip(Fv - Cv, FMIN, FMAX) + 16) >> 5
        Fu = np.clip(Cu + (FqU << 5) + qu, 0, 4095); Fv = np.clip(Cv + (FqV << 5) + qv, 0, 4095)
    return binom(Fu, sched0), binom(Fv, sched0)


def lkpyr_field(f1, f2, sched0=SCHED0):
    """The program's output: (M, M, 2) uint16, u = F / 128 - 16 px."""
    Fu, Fv = lkpyr(f1, f2, sched0=sched0)
    F = np.stack([Fu, Fv], -1)
    assert F.min() >= 0 and F.max() <= 4095, "the field is 12 bits"
    return F.astype(np.uint16)


class LkpyrStream:
    """Stateful streaming PyrLK keeping the 12-bit Q.7 flow field (Fu, Fv) resident in PE memory
    across frames with an integer bit-shift EMA: F <- ((2^s - 1)*F_prev + F + 2^(s-1)) >> s.
    With sched0=SCHED0 and iir_shift=0, bit-identical to stateless lkpyr_field."""

    def __init__(self, sched0=SCHED0, iir_shift: int = 2):
        self.sched0 = sched0
        self.iir_shift = iir_shift
        self._prev: tuple[np.ndarray, np.ndarray] | None = None

    def step(self, f1, f2):
        Fu, Fv = lkpyr(f1, f2, sched0=self.sched0)
        if self.iir_shift > 0 and self._prev is not None:
            w = (1 << self.iir_shift) - 1
            half = 1 << (self.iir_shift - 1)
            Fu = (w * self._prev[0] + Fu + half) >> self.iir_shift
            Fv = (w * self._prev[1] + Fv + half) >> self.iir_shift
        self._prev = (Fu, Fv)
        F = np.stack([Fu, Fv], -1)
        assert F.min() >= 0 and F.max() <= 4095, "the field is 12 bits"
        return F.astype(np.uint16)


lkpyr_field48 = lkpyr_field   # the 144 x 144 name


# ── workload boundary: frame pairs in, M x M fields out ─────────────────────────────────────────────
def unit_bytes(n):
    """Bytes of one out_NNNNN.u8 for frames of side n: (n / 3)^2 records of 4 bytes."""
    return (n // R) ** 2 * 4


def read_pairs(path, n=SIZE):
    raw = np.fromfile(path, np.uint8)
    if raw.size % (2 * n * n):
        raise SystemExit(f"{path}: not a whole number of {n}x{n} frame pairs")
    return raw.reshape(-1, 2, n, n)


def _field_bytes(pair):
    return lkpyr_field(pair[0], pair[1]).astype("<u2").tobytes()


def _stream_bytes(args):
    path, n, u = args
    f = np.memmap(path, np.uint8, "r", offset=u * n * n, shape=(2, n, n))
    return lkpyr_field(np.array(f[0]), np.array(f[1])).astype("<u2").tobytes()


def synth(out, units=8, seed=2026, N=SIZE):
    """Deterministic test pairs without a dataset: a band-limited random texture and the same texture
    moved by a smooth sub-pixel motion (translation of 0.3 .. 6 px plus a small rotation), bilinear."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    pad = 16
    fy = np.fft.fftfreq(N + 2 * pad)[:, None]; fx = np.fft.fftfreq(N + 2 * pad)[None, :]
    lowpass = np.exp(-(fy ** 2 + fx ** 2) / (2 * 0.06 ** 2))

    def sample(img, y, x):                       # bilinear, coordinates in canvas pixels
        y0 = np.floor(y).astype(int); x0 = np.floor(x).astype(int); wy = y - y0; wx = x - x0
        g = lambda dy, dx: img[y0 + dy, x0 + dx]
        return (1 - wy) * ((1 - wx) * g(0, 0) + wx * g(0, 1)) + wy * ((1 - wx) * g(1, 0) + wx * g(1, 1))

    frames = []
    for u in range(units):
        tex = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal(lowpass.shape)) * lowpass))
        tex = 128 + 70 * tex / tex.std()
        mag = 0.3 * 20 ** (u / max(units - 1, 1))            # 0.3 .. 6 px
        ang = rng.uniform(0, 2 * np.pi); rot = rng.uniform(-0.01, 0.01)
        cy = cx = (N - 1) / 2
        dy = mag * np.sin(ang) + rot * (xx - cx); dx = mag * np.cos(ang) - rot * (yy - cy)
        f1 = sample(tex, yy + pad, xx + pad)
        f2 = sample(tex, yy + pad - dy, xx + pad - dx)       # f2(p + d) = f1(p)
        frames += [np.clip(np.rint(f), 0, 255).astype(np.uint8) for f in (f1, f2)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.stack(frames).tofile(out)
    print(f"{units} synthetic pairs -> {out}")


def expect(pairs_path, out, jobs=8, n=SIZE):
    from concurrent.futures import ProcessPoolExecutor
    pairs = read_pairs(pairs_path, n)
    with ProcessPoolExecutor(jobs) as ex:
        blobs = list(ex.map(_field_bytes, pairs, chunksize=8))
    data = b"".join(blobs)
    Path(out).write_bytes(data)
    print(f"{len(blobs)} units -> {out}, sha256 {hashlib.sha256(data).hexdigest()}")


def expect_stream(frames_path, out, jobs=8, n=SIZE):
    """The expected field of every stream unit u = frames (u, u + 1) of a frames.u8 clip (the bench bundle's
    expected_stream.bin; the same bytes as `expect` on the pairs file of those units)."""
    from concurrent.futures import ProcessPoolExecutor
    size = Path(frames_path).stat().st_size
    if size % (n * n):
        raise SystemExit(f"{frames_path}: not a whole number of {n}x{n} frames")
    units = size // (n * n) - 1
    with ProcessPoolExecutor(jobs) as ex:
        blobs = list(ex.map(_stream_bytes, [(str(frames_path), n, u) for u in range(units)], chunksize=8))
    data = b"".join(blobs)
    Path(out).write_bytes(data)
    print(f"{len(blobs)} stream units -> {out}, sha256 {hashlib.sha256(data).hexdigest()}")


def check(out_dir, expected_path, n=SIZE):
    """Compare the app's out_NNNNN.u8 byte for byte with the expected fields; exit status 1 on any difference."""
    exp = Path(expected_path).read_bytes()
    UNIT_BYTES = unit_bytes(n)
    units = len(exp) // UNIT_BYTES
    got = b"".join(Path(out_dir, f"out_{u:05d}.u8").read_bytes() if Path(out_dir, f"out_{u:05d}.u8").exists() else b""
                   for u in range(units))
    bad = [u for u in range(units) if got[u * UNIT_BYTES:(u + 1) * UNIT_BYTES] != exp[u * UNIT_BYTES:(u + 1) * UNIT_BYTES]]
    extra = Path(out_dir, f"out_{units:05d}.u8").exists()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    print(f"{units - len(bad)}/{units} units byte-identical; sha256 app {sha(got)[:16]} reference {sha(exp)[:16]}"
          + (f"; differing units {bad[:8]}" if bad else "") + ("; more app outputs than expected units" if extra else ""))
    return 0 if not bad and not extra else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_s = sub.add_parser("synth", help="write deterministic synthetic frame pairs")
    a_s.add_argument("out"); a_s.add_argument("--units", type=int, default=8); a_s.add_argument("--seed", type=int, default=2026)
    a_e = sub.add_parser("expect", help="the expected field of every pair")
    a_e.add_argument("pairs"); a_e.add_argument("out"); a_e.add_argument("--jobs", type=int, default=8)
    a_t = sub.add_parser("stream", help="the expected field of every stream unit (u, u+1) of a frames.u8 clip")
    a_t.add_argument("frames"); a_t.add_argument("out"); a_t.add_argument("--jobs", type=int, default=8)
    a_c = sub.add_parser("check", help="compare an app output directory with the expected fields")
    a_c.add_argument("out_dir"); a_c.add_argument("expected")
    for p_ in (a_s, a_e, a_t, a_c):
        p_.add_argument("--size", type=int, default=SIZE, help="frame side in px: 144 (48 x 48 PEs) or 180 (60 x 60)")
    a = ap.parse_args()
    if a.size % R:
        raise SystemExit("--size must be a multiple of 3")
    if a.cmd == "synth":
        synth(a.out, a.units, a.seed, a.size)
    elif a.cmd == "expect":
        expect(a.pairs, a.out, a.jobs, a.size)
    elif a.cmd == "stream":
        expect_stream(a.frames, a.out, a.jobs, a.size)
    else:
        sys.exit(check(a.out_dir, a.expected, a.size))
