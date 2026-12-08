"""Fixed-point GBP depth inpainting: the integer contract the CEREALS kernel must match bit for bit.

One 4-connected grid level, first-order robust smoothness, synchronous schedule. All quantities are
unsigned integers:

* precisions in units of LF_UNITS**-1 * lambda_f (lambda_f = 0.4 * s1), so the smoothness factor is
  exactly LF_UNITS = 256;
* means in labels * 16 (Q4), 0..496;
* a message is (precision LM <= 256, mean MM <= 496); its information is LM * MM.

Per iteration, with value_from(x, d) the neighbour's value in direction d (zero off the grid):

    LB = LU + sum_d LM_d                  EB = EU + sum_d LM_d * MM_d
    MU = floor(EB / LB)                   (<= 496 because every term's mean is <= 496)
    for each direction d (messages arriving from the neighbour in direction d):
        CL = value_from(LB - LM_opp(d), d)            neighbour's cavity precision
        CE = value_from(EB - LM_opp(d)*MM_opp(d), d)  neighbour's cavity information
        MJ = value_from(MU, d)
        A  = 256 >> k, k = #{t in (16, 32, 64, 128, 256) : |MU - MJ| > t}   power-of-two Huber weight
        LM_d' = floor(A * CL / (A + CL))              factor and cavity precision in series
                                                      (A * CL is CL shifted by log2 A planes)
        MM_d' = floor((2 CE + CL) / (2 CL))           cavity mean, rounded to nearest
                                                      (restoring division: CL = 0 gives 511)

A two-step form, R = A / (A + CL) in Q10 then R * CL, loses messages whenever A << CL (R rounds
to 0), and flooring the message mean drifts depths downward hop by hop; both were measured and
rejected.

Off the grid CL = CE = 0, so LM' = 0: the border needs no masks. Unobserved pixels carry a prior of
one precision unit at label 15.5 (LU = 1, EU = 248).
"""

from __future__ import annotations

import numpy as np

LF_UNITS = 256          # smoothness precision lambda_f in fixed-point units
Q = 16                  # mean scale: labels * 16
LM_BITS = 9             # message precision register width
LM_QUOTIENT_BITS = 8    # A*CL/(A+CL) < A <= 256, so the quotient is at most 255
MEAN_BITS = 9           # 0..511 (means stay <= 496)
LU_MAX = (1 << 16) - 1  # unary precision saturates at 16 bits (keeps the mean when capping)
PRIOR = (1, 248)        # (LU, EU) where no measurement: one unit at label 15.5
HUBER_STEPS = (16, 32, 64, 128, 256)
DIRS = ("N", "S", "W", "E")
OPP = {"N": "S", "S": "N", "W": "E", "E": "W"}
OFFSET = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}


def value_from(a: np.ndarray, d: str) -> np.ndarray:
    dy, dx = OFFSET[d]
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(-dy, 0): h - max(dy, 0), max(-dx, 0): w - max(dx, 0)] = a[max(dy, 0): h - max(-dy, 0), max(dx, 0): w - max(-dx, 0)]
    return out


def restoring_div(n: np.ndarray, d: np.ndarray, q_bits: int) -> np.ndarray:
    """floor(n / d) as the kernel computes it: q_bits quotient bits; d == 0 yields all ones."""
    n, d = n.astype(np.int64), d.astype(np.int64)
    safe = np.where(d == 0, 1, d)
    q = np.where(d == 0, (1 << q_bits) - 1, n // safe)
    if np.any((d > 0) & (q >= (1 << q_bits))):
        raise OverflowError("quotient exceeds its bit width; the kernel would be wrong here")
    return q


def encode_unary(lam: np.ndarray, z_labels: np.ndarray, s1: float) -> tuple[np.ndarray, np.ndarray]:
    """Float unary (precision, mean in labels) -> integer (LU, EU). Saturation keeps the mean."""
    lam_f = 0.4 * s1
    lu = np.rint(lam / lam_f * LF_UNITS)
    scale = np.where(lu > LU_MAX, LU_MAX / np.maximum(lu, 1), 1.0)
    lu = np.rint(lu * scale).astype(np.int64)
    mean_q = np.clip(np.rint(z_labels * Q), 0, 31 * Q).astype(np.int64)
    eu = lu * mean_q
    empty = lu == 0
    return np.where(empty, PRIOR[0], lu), np.where(empty, PRIOR[1], eu)


class FixedGBP:
    """Integer reference. State: LU, EU, and LM_d, MM_d for d in N, S, W, E."""

    def __init__(self, lu: np.ndarray, eu: np.ndarray):
        self.lu, self.eu = lu.astype(np.int64), eu.astype(np.int64)
        self.lm = {d: np.zeros_like(self.lu) for d in DIRS}
        self.mm = {d: np.zeros_like(self.lu) for d in DIRS}

    def belief(self):
        lb = self.lu + sum(self.lm.values())
        hm = {d: self.lm[d] * self.mm[d] for d in DIRS}
        eb = self.eu + sum(hm.values())
        mu = restoring_div(eb, lb, MEAN_BITS)
        return lb, eb, hm, mu

    def iterate(self):
        lb, eb, hm, mu = self.belief()
        new_lm, new_mm = {}, {}
        for d in DIRS:
            o = OPP[d]
            cl = value_from(lb - self.lm[o], d)
            ce = value_from(eb - hm[o], d)
            mj = value_from(mu, d)
            diff = np.abs(mu - mj)
            a = np.full_like(mu, LF_UNITS)
            for k, t in enumerate(HUBER_STEPS, start=1):
                a = np.where(diff > t, LF_UNITS >> k, a)
            new_lm[d] = restoring_div(a * cl, a + cl, LM_QUOTIENT_BITS)
            new_mm[d] = restoring_div(2 * ce + cl, 2 * cl, MEAN_BITS)
        self.lm, self.mm = new_lm, new_mm

    def mean_labels(self) -> np.ndarray:
        return self.belief()[3] / Q

    def state(self) -> dict[str, np.ndarray]:
        out = {"LU": self.lu, "EU": self.eu}
        for d in DIRS:
            out[f"LM_{d}"], out[f"MM_{d}"] = self.lm[d], self.mm[d]
        return out


def main() -> int:
    """Accuracy of the integer contract against float GBP at 48x48 on the tune split (sparse unary)."""
    import argparse
    import glob
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="build/gbp-vs-discrete/nyuv2_v2_48/tune")
    parser.add_argument("--iterations", type=int, nargs="+", default=[20, 40, 80, 160])
    args = parser.parse_args()
    paths = sorted(glob.glob(f"{args.data}/*.npz"))
    with ProcessPoolExecutor(28) as pool:
        rows = list(pool.map(_compare_one, [(p, tuple(args.iterations)) for p in paths]))
    for it in args.iterations:
        f = np.mean([r[it][0] for r in rows]); x = np.mean([r[it][1] for r in rows]); agree = np.mean([r[it][2] for r in rows])
        print(f"{it:4d} iterations: float MAE {f:.3f}  fixed MAE {x:.3f}  |fixed - float| mean {agree:.3f} labels")
    return 0


def _compare_one(job):
    import gbp_grid_models as g
    path, iterations = job
    c = np.load(path)
    lam = c["focus_valid"].astype(float); z = c["focus_measurement"].astype(float); t = c["truth"].astype(float)
    fl = g.GridGBP2(lam * z, lam, g.Model(0.03, 0.0))
    fx = FixedGBP(*encode_unary(lam, z, 0.03))
    out, it = {}, 0
    for target in iterations:
        while it < target:
            fl.iterate(); fx.iterate(); it += 1
        m = fx.mean_labels()
        out[target] = (float(np.mean(np.abs(g.to_labels(fl.mean) - t))), float(np.mean(np.abs(g.to_labels(m) - t))),
                       float(np.mean(np.abs(m - fl.mean))))
    return out


# ---------------------------------------------------------------------------------------------
# Three-level pipeline 8 -> 48 -> 96 on the 48x48 array (integer contract for the CEREALS kernels)
# ---------------------------------------------------------------------------------------------
# Size-generic: run_pipeline uses levels N/12, N/2, N for an N x N input, so at N = 120 it is the
# 10 -> 60 -> 120 contract of the 60 x 60 port (software/gbp_dff/cereals). A level-N/12 node sums
# 12 x 12 pixels at every N, so the bounds below hold unchanged.
# Measurements arrive at 96x96 as (observed flag, depth label 0..31). Every node at every level has
# exactly one prior unit at label 15.5 plus the exact integer sum of the measurements below it, so
# nothing saturates:
#   96x96: LU <= 21334, EU < 2^24 | 48x48 (2x2 sum): LU < 2^17, EU < 2^26 | 8x8 (12x12 sum): LU < 2^22, EU < 2^31
# Summing the priors too was measured and rejected: an empty patch then carries 144 prior units,
# more than half the smoothness weight, and is pulled to mid-range instead of being filled
# (test MAE 1.895 against 1.379).
# Transfers warm-start the finer level. A fine pixel takes each incoming message precision from its
# coarse cell's message in the same direction, and the message mean from the coarse mean of the cell
# holding that neighbour. Off the grid both are zero, as at every level.
OBS_LU = int(round(LF_UNITS / (0.4 * 0.03)))       # 21333: a unit-precision measurement at s1 = 0.03


def unary_96(obs: np.ndarray, z: np.ndarray):
    lu = np.where(obs, OBS_LU, 0).astype(np.int64) + PRIOR[0]
    eu = np.where(obs, OBS_LU * Q * z.astype(np.int64), 0).astype(np.int64) + PRIOR[1]
    return lu, eu


def restrict(lu: np.ndarray, eu: np.ndarray, f: int):
    """Coarse unary: sum of the measurement parts over f x f blocks, plus one prior."""
    return block_sum(lu - PRIOR[0], f) + PRIOR[0], block_sum(eu - PRIOR[1], f) + PRIOR[1]


def block_sum(a: np.ndarray, f: int) -> np.ndarray:
    n = a.shape[0] // f
    return a.reshape(n, f, n, f).sum((1, 3))


def up(a: np.ndarray, f: int) -> np.ndarray:
    return np.kron(a, np.ones((f, f), dtype=a.dtype))


def warm_start(fine: "FixedGBP", coarse: "FixedGBP", f: int):
    mu_coarse = up(coarse.belief()[3], f)
    for d in DIRS:
        fine.lm[d] = up(coarse.lm[d], f)
        fine.mm[d] = value_from(mu_coarse, d)


def run_pipeline(obs, z, iters=(20, 40, 5)):
    """Integer reference for 8 -> 48 -> 96. Returns ((g8, g48, g96), final 96x96 mean in Q4)."""
    lu96, eu96 = unary_96(obs, z)
    lu48, eu48 = restrict(lu96, eu96, 2)
    lu8, eu8 = restrict(lu48, eu48, 6)
    g8, g48, g96 = FixedGBP(lu8, eu8), FixedGBP(lu48, eu48), FixedGBP(lu96, eu96)
    for _ in range(iters[0]):
        g8.iterate()
    warm_start(g48, g8, 6)
    for _ in range(iters[1]):
        g48.iterate()
    warm_start(g96, g48, 2)
    for _ in range(iters[2]):
        g96.iterate()
    return (g8, g48, g96), g96.belief()[3]


if __name__ == "__main__":
    raise SystemExit(main())
