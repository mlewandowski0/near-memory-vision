"""Grid Gaussian-BP depth-inpainting models: first- and second-order robust smoothness, pyramid schedule.

Variables are continuous depths in label units, one per pixel. Factors:

* unary     ``lam_u (x_i - z_i)^2 / 2`` on observed pixels (precision per pixel);
* first     ``0.4 s1 rho_k1(x_i - x_j)`` on 4-neighbour edges;
* second    ``0.4 s2 rho_k2(x_a - 2 x_b + x_c)`` on horizontal and vertical triples;

``rho`` is a Huber kernel handled by iteratively reweighted precisions (IRLS),
recomputed from the current means every iteration. ``GridGBP2`` is synchronous
GBP with optional message damping. ``irls_map`` is a sparse direct solve of the
same model; a converged GBP has the same means (Gaussian fixed point).
Functional float study only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

LABELS = 32
PRIOR_PRECISION = 1e-6
PRIOR_MEAN = (LABELS - 1) / 2.0
DIRS = ("N", "S", "W", "E")
OFFSET = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}
OPPOSITE = {"N": "S", "S": "N", "W": "E", "E": "W"}


def nb(a: np.ndarray, d: str) -> np.ndarray:
    """Value held by the neighbour in direction ``d`` (zero outside)."""
    dy, dx = OFFSET[d]
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(-dy, 0): h - max(dy, 0), max(-dx, 0): w - max(dx, 0)] = a[max(dy, 0): h - max(-dy, 0), max(dx, 0): w - max(-dx, 0)]
    return out


def huber(r: np.ndarray, k: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))


@dataclass
class Model:
    s1: float = 0.03       # first-order scale (x 0.4 precision)
    s2: float = 0.0        # second-order scale (x 0.4 precision)
    k1: float = 1.0        # Huber threshold, labels
    k2: float = 1.0
    damping: float = 0.0


class GridGBP2:
    """Synchronous GBP with pairwise and triple factors on an n x n grid."""

    def __init__(self, eta_u: np.ndarray, lam_u: np.ndarray, model: Model):
        self.m = model
        self.eta_u = eta_u + PRIOR_PRECISION * PRIOR_MEAN
        self.lam_u = lam_u + PRIOR_PRECISION
        n = eta_u.shape[0]
        z = lambda: np.zeros((n, n))  # noqa: E731
        ones = np.ones((n, n))
        self.edge = {d: nb(ones, d) > 0 for d in DIRS}
        self.pe = {d: z() for d in DIRS}  # pairwise messages arriving at the pixel from direction d
        self.pl = {d: z() for d in DIRS}
        # triple factors indexed by their middle pixel; axis h uses W/E, axis v uses N/S
        self.tvalid = {"h": self.edge["W"] & self.edge["E"], "v": self.edge["N"] & self.edge["S"]}
        self.te = {(ax, r): z() for ax in "hv" for r in "abc"}
        self.tl = {(ax, r): z() for ax in "hv" for r in "abc"}
        self.update()

    # role a sits before the middle (W or N), role c after it (E or S)
    AXIS = {"h": ("W", "E"), "v": ("N", "S")}

    def update(self):
        e, l = self.eta_u.copy(), self.lam_u.copy()
        for d in DIRS:
            e += self.pe[d]; l += self.pl[d]
        if self.m.s2:
            for ax, (before, after) in self.AXIS.items():
                # pixel p is role b of the factor at p, role a of the factor at p+after, role c of the factor at p+before
                e += self.te[ax, "b"] + nb(self.te[ax, "a"], after) + nb(self.te[ax, "c"], before)
                l += self.tl[ax, "b"] + nb(self.tl[ax, "a"], after) + nb(self.tl[ax, "c"], before)
        self.be, self.bl = e, l
        self.mean = e / l

    def _pairwise(self):
        lam0 = 0.4 * self.m.s1
        new_e, new_l = {}, {}
        for d in DIRS:
            back = OPPOSITE[d]
            ce = nb(self.be, d) - nb(self.pe[back], d)
            cl = np.where(self.edge[d], nb(self.bl, d) - nb(self.pl[back], d), 1.0)
            f = lam0 * huber(nb(self.mean, d) - self.mean, self.m.k1)
            r = np.where(self.edge[d], f / (f + cl), 0.0)
            new_e[d], new_l[d] = r * ce, r * cl
        return new_e, new_l

    def _triples(self):
        lam0 = 0.4 * self.m.s2
        new_e, new_l = {}, {}
        for ax, (before, after) in self.AXIS.items():
            ok = self.tvalid[ax]
            # beliefs of the three variables, located at the middle index
            B = {"a": (nb(self.be, before), nb(self.bl, before)), "b": (self.be, self.bl), "c": (nb(self.be, after), nb(self.bl, after))}
            cav = {r: (B[r][0] - self.te[ax, r], np.where(ok, B[r][1] - self.tl[ax, r], 1.0)) for r in "abc"}
            mu = {r: B[r][0] / B[r][1] for r in "abc"}
            lam = lam0 * huber(mu["a"] - 2 * mu["b"] + mu["c"], self.m.k2)
            coef = {"a": 1.0, "b": -2.0, "c": 1.0}
            for r in "abc":
                o1, o2 = [s for s in "abc" if s != r]
                # factor precision block L = lam * j j^T with j = coef; add the other variables' cavities
                p = lam * coef[o1] ** 2 + cav[o1][1]
                q = lam * coef[o1] * coef[o2]
                s = lam * coef[o2] ** 2 + cav[o2][1]
                v1, v2 = lam * coef[r] * coef[o1], lam * coef[r] * coef[o2]
                g1, g2 = cav[o1][0], cav[o2][0]
                det = p * s - q * q
                ml = lam * coef[r] ** 2 - (v1 * v1 * s - 2 * v1 * v2 * q + v2 * v2 * p) / det
                me = -(v1 * (s * g1 - q * g2) + v2 * (-q * g1 + p * g2)) / det
                new_e[ax, r] = np.where(ok, me, 0.0)
                new_l[ax, r] = np.where(ok, np.maximum(ml, 0.0), 0.0)
        return new_e, new_l

    def iterate(self):
        d = self.m.damping
        mix = lambda new, old: (1 - d) * new + d * old  # noqa: E731
        pe, pl = self._pairwise() if self.m.s1 else ({k: v for k, v in self.pe.items()}, {k: v for k, v in self.pl.items()})
        if self.m.s2:
            te, tl = self._triples()
            for k in te:
                self.te[k] = mix(te[k], self.te[k]); self.tl[k] = mix(tl[k], self.tl[k])
        for k in DIRS:
            self.pe[k] = mix(pe[k], self.pe[k]); self.pl[k] = mix(pl[k], self.pl[k])
        self.update()


def down2(a):
    n = a.shape[0] // 2
    return a.reshape(n, 2, n, 2).sum((1, 3))


def up2(a):
    return np.repeat(np.repeat(a, 2, 0), 2, 1)


def pyramid_solve(eta_u, lam_u, model: Model, levels: int, coarse_iters: int, fine_iters, array_side: int = 48,
                  fine_model: Model | None = None):
    """Coarse-to-fine GBP. Coarse levels sum unary information over 2x2 blocks; the second-order scale
    shrinks 4x per level so the continuous energy is preserved; pairwise messages are warm-started.
    ``fine_model`` optionally replaces the finest level's model (e.g. first-order only).

    Returns (means after each requested fine iteration count, cost in fine-iteration equivalents).
    Cost assumes virtual patching on an ``array_side`` square array: a level with P pixels costs
    max(P, array_side^2) / P_fine of a fine iteration.
    """
    pyr = [(eta_u, lam_u)]
    for _ in range(levels):
        pyr.append((down2(pyr[-1][0]), down2(pyr[-1][1])))
    n_fine = eta_u.shape[0] ** 2
    prev, cost = None, 0.0
    for level in range(levels, -1, -1):
        m = Model(model.s1, model.s2 / 4**level, model.k1, model.k2, model.damping)
        if level == 0 and fine_model is not None:
            m = fine_model
        s = GridGBP2(*pyr[level], m)
        if prev is not None:
            mu = up2(prev.mean)
            for d in DIRS:
                lam = up2(prev.pl[d]) * s.edge[d]
                s.pl[d] = lam; s.pe[d] = lam * nb(mu, d)
            s.update()
        if level == 0:
            out, it = {}, 0
            for target in sorted(fine_iters):
                while it < target:
                    s.iterate(); it += 1
                out[target] = s.mean.copy()
            return out, cost
        for _ in range(coarse_iters):
            s.iterate()
        cost += coarse_iters * max(pyr[level][0].size, array_side**2) / n_fine
        prev = s


_OPS = {}


def _ops(n):
    if n not in _OPS:
        I = sp.identity(n, format="csr")
        d1 = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
        d2 = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
        _OPS[n] = [(sp.kron(I, d1).tocsr(), 1), (sp.kron(d1, I).tocsr(), 1), (sp.kron(I, d2).tocsr(), 2), (sp.kron(d2, I).tocsr(), 2)]
    return _OPS[n]


def irls_map(eta_u, lam_u, model: Model, iterations: int = 15):
    """Sparse IRLS solve of the same robust energy (the GBP fixed point)."""
    n = eta_u.shape[0]
    lu = (lam_u + PRIOR_PRECISION).ravel()
    b = (eta_u + PRIOR_PRECISION * PRIOR_MEAN).ravel()
    x = None
    for _ in range(iterations):
        A = sp.diags(lu)
        for D, order in _ops(n):
            s, k = (model.s1, model.k1) if order == 1 else (model.s2, model.k2)
            if s:
                w = np.ones(D.shape[0]) if x is None else huber(D @ x, k)
                A = A + D.T @ sp.diags(0.4 * s * w) @ D
        new = spl.spsolve(A.tocsc(), b)
        if x is not None and np.max(np.abs(new - x)) < 1e-4:
            x = new
            break
        x = new
    return x.reshape(n, n)


def to_labels(x):
    return np.clip(np.rint(x), 0, LABELS - 1)


def mae_against(pred, truth_hi):
    """Bilinear upsampling to the truth grid, round to labels, then MAE and RMSE."""
    from scipy.ndimage import zoom
    f = truth_hi.shape[0] / pred.shape[0]
    lab = to_labels(zoom(pred, f, order=1) if f != 1 else pred)
    e = lab - truth_hi
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e**2)))


def area_matrix(n_fine: int, n_coarse: int) -> np.ndarray:
    """R[c, f] = fraction of fine cell f lying inside coarse cell c (1D; apply separably).

    Coarse information is R @ fine @ R.T: an exact 2x2 or 3x3 block sum for integer ratios, and an
    area-weighted sum for fractional ratios such as 96 -> 144.
    """
    s = n_coarse / n_fine
    R = np.zeros((n_coarse, n_fine))
    for f in range(n_fine):
        lo, hi = f * s, (f + 1) * s
        for c in range(int(np.floor(lo)), min(int(np.ceil(hi)), n_coarse)):
            R[c, f] = (min(hi, c + 1) - max(lo, c)) / s
    return R


def multires_solve(eta_u, lam_u, model: Model, sides, level_iters, fine_iters, array_side: int = 48):
    """GBP solved on increasing grid sizes ``sides`` (ending at the full size), warm-starting each level.

    Every level's unary is the area-weighted information sum of the full-resolution unary; the
    first-order smoothness weight is the same at every level (scale-invariant in 2D). Each finer
    level takes pairwise message precisions from the nearest coarse cell and message means from the
    nearest coarse neighbour. Returns (means after each requested final-level iteration count,
    coarse cost in array sweeps). One array sweep = one iteration over array_side^2 pixels, so a
    level with P pixels costs P / array_side^2 sweeps per iteration.
    """
    n = eta_u.shape[0]
    assert sides[-1] == n and len(level_iters) == len(sides) - 1
    prev, cost = None, 0.0
    for k, side in enumerate(sides):
        if side == n:
            eta, lam = eta_u, lam_u
        else:
            R = area_matrix(n, side)
            eta, lam = R @ eta_u @ R.T, R @ lam_u @ R.T
        s = GridGBP2(eta, lam, Model(model.s1, 0.0, model.k1, model.k2, model.damping))
        if prev is not None:
            idx = np.minimum(((np.arange(side) + 0.5) * prev.mean.shape[0] / side).astype(int), prev.mean.shape[0] - 1)
            pick = lambda a: a[np.ix_(idx, idx)]  # noqa: E731
            mu = pick(prev.mean)
            for d in DIRS:
                lam_d = pick(prev.pl[d]) * s.edge[d]
                s.pl[d] = lam_d; s.pe[d] = lam_d * nb(mu, d)
            s.update()
        if side == n:
            out, it = {}, 0
            for target in sorted(fine_iters):
                while it < target:
                    s.iterate(); it += 1
                out[target] = s.mean.copy()
            return out, cost
        for _ in range(level_iters[k]):
            s.iterate()
        cost += level_iters[k] * side * side / array_side**2
        prev = s
