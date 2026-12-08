#!/usr/bin/env python3
"""CF7 microbenchmark: the fViT attention softmax on the fabric, bit-exact.

The deployed fViT encoder computes attention logits on the fabric, reads them
to the A53, runs ``softmax_lut`` (hardware/fpga/sw/encoder_app/src/host_ops.cpp)
and DMAs the int8 probabilities back.  This program builds a fabric kernel that
produces the same probabilities for one head, in place in the deployed layout:

* patch ``(i // 8, i % 8)`` holds query token ``i`` (40 active patches);
* key ``j = slot * 36 + pe`` sits at row-major local PE ``pe`` of that patch;
  slot 0 holds keys 0..35, slot 1 keys 36..39 at local PEs 0..3;
* each slot is one signed int8 score byte (8 planes) per PE, and the result is
  one int8 probability byte per PE in the same layout.

Algorithm (all documented ISA operations, simulator-visible as a listing):

1. offset-binary scores (flip bit 7) so a 9-bit SUB borrow is an unsigned
   compare; slot-1 lanes outside local row 0, columns 0..3 are forced to the
   minimum;
2. elementwise max of the two slots, then an in-patch max with NEWS.E/NEWS.S
   doubling windows (1, 2, 2 hops) confined to the patch; BCAST.PATCH.SE
   returns the row max to all 36 PEs;
3. ``d = max - s`` (exact in 8-bit modular arithmetic), clamped to 31
   (``LUT[31] == LUT[32] == 1``);
4. exp LUT by monotone thresholds: ``e = 64``, then for each ``v`` where the
   table changes, predicate ``d >= v`` with an LSB-first EVALP/ANDP/ORP chain
   and rewrite only the bit planes that differ (variant ``threshold``), or one
   equality decode and a full MOVI per entry (variant ``decode``);
5. denominator: slot sum, then in-patch prefix-window sums with NEWS.E/NEWS.S
   (5 hops each), BCAST.PATCH.SE;
6. ``q = (64 e + floor(D/2)) // D`` by restoring division; every key has
   ``e >= 1``, so ``D >= 103`` and ``q <= 40``: six quotient steps;
7. inactive patches (tokens 40..63) are zeroed through a persistent one-plane
   token mask, matching the host's zero-filled probability frame.

Run::

    PYTHONPATH=simulation .venv/bin/python simulation/examples/fvit_softmax_cf7.py
    PYTHONPATH=simulation .venv/bin/python simulation/examples/fvit_softmax_cf7.py --seeds 200
    PYTHONPATH=simulation .venv/bin/python simulation/examples/fvit_softmax_cf7.py --listing
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cereals import (  # noqa: E402
    ALUOps,
    FabricConfig,
    FabricSimulator,
    KernelBuilder,
    NEWS_DIR,
    PatchCorner,
)
from cereals.timing import model_words  # noqa: E402

# ── encoder constants (hardware/fpga/sw/encoder_app/src/driver.h, main.cpp) ──
N_TOKENS = 40
HEADS = 8
SCALE_DEN = 64           # PROBS_SD in softmax_lut
LOGITS_SD = 8            # attn_scale_den (production)
CLAMP = 4 * LOGITS_SD    # 32
PATCH = 6                # N
PPA = 8
PES_PATCH = PATCH * PATCH
GRID = PATCH * PPA
N_KSLOTS = (N_TOKENS + PES_PATCH - 1) // PES_PATCH   # 2
VALID_SLOT1 = N_TOKENS - PES_PATCH                     # 4 keys in slot 1

# The evaluated configuration (30 Sep image at 200 MHz); identical to
# tools/profiling/profiler.EVALUATED, repeated here so the example is standalone.
EVALUATED = replace(FabricConfig.release_20260930(), issue_register=True,
                    driver_mov_gaps=False, clock_hz=200e6)


# ── independent NumPy/Python reference ─────────────────────────────────────
def exp_lut() -> list[int]:
    """softmax_lut's table, indexed by shifted + CLAMP (std::round = half away)."""
    out = []
    for idx in range(CLAMP + 1):
        v = math.floor(math.exp((idx - CLAMP) / LOGITS_SD) * SCALE_DEN + 0.5)
        out.append(int(min(v, 32767.0)))
    return out


def _c_div(a: int, b: int) -> int:
    """C++ integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def softmax_lut_ref(scores: np.ndarray) -> np.ndarray:
    """Line-by-line re-implementation of host_ops.cpp::softmax_lut.

    ``scores`` is int16 [heads, N_TOKENS, N_TOKENS]; returns int16 probs.
    """
    lut = exp_lut()
    scores = np.asarray(scores, dtype=np.int64)
    probs = np.zeros(scores.shape, dtype=np.int16)
    for h in range(scores.shape[0]):
        for i in range(scores.shape[1]):
            row = [int(x) for x in scores[h, i]]
            mx = row[0]
            for x in row[1:]:
                if x > mx:
                    mx = x
            exp_q = []
            for x in row:
                shifted = min(max(x - mx, -CLAMP), 0)
                exp_q.append(lut[shifted + CLAMP])
            denom = 0
            for e in exp_q:                       # saturating int16 sum
                denom = max(-32768, min(32767, denom + e))
            denom = max(denom, 1)
            for j, e in enumerate(exp_q):
                num = e * SCALE_DEN
                half = abs(denom) // 2
                sh = half if num >= 0 else -half
                q = _c_div(num + sh, denom)
                probs[h, i, j] = max(-128, min(127, q))
    return probs


# ── deployed layout ─────────────────────────────────────────────────────────
def pe_position(token: int, slot: int, pe: int) -> tuple[int, int]:
    py, px = divmod(token, PPA)
    return py * PATCH + pe // PATCH, px * PATCH + pe % PATCH


def scores_to_grids(scores_h: np.ndarray, rng: np.random.Generator | None = None):
    """[N_TOKENS, N_TOKENS] logits -> two 48x48 signed score planes.

    Unused positions (slot-1 PEs 4..35, inactive patches) are filled with
    random bytes when ``rng`` is given, so the kernel must mask them itself.
    """
    grids = []
    for slot in range(N_KSLOTS):
        g = (rng.integers(-128, 128, size=(GRID, GRID)) if rng is not None
             else np.zeros((GRID, GRID), dtype=np.int64))
        for i in range(N_TOKENS):
            for pe in range(PES_PATCH):
                j = slot * PES_PATCH + pe
                if j < N_TOKENS:
                    g[pe_position(i, slot, pe)] = scores_h[i, j]
        grids.append(g.astype(np.int64))
    return grids


def probs_to_grids(probs_h: np.ndarray):
    """The host's delivered frame (token_image): zeros outside valid keys/tokens."""
    grids = []
    for slot in range(N_KSLOTS):
        g = np.zeros((GRID, GRID), dtype=np.int64)
        for i in range(N_TOKENS):
            for pe in range(PES_PATCH):
                j = slot * PES_PATCH + pe
                if j < N_TOKENS:
                    g[pe_position(i, slot, pe)] = max(-128, min(127, int(probs_h[i, j])))
        grids.append(g)
    return grids


def active_mask() -> np.ndarray:
    g = np.zeros((GRID, GRID), dtype=np.int64)
    for i in range(N_TOKENS):
        py, px = divmod(i, PPA)
        g[py * PATCH:(py + 1) * PATCH, px * PATCH:(px + 1) * PATCH] = 1
    return g


# ── kernel ──────────────────────────────────────────────────────────────────
LUT_VARIANTS = ("threshold", "decode")


BANK_PLANES = HEADS * N_KSLOTS * 8                     # score bank: (h * 2 + slot) * 8

# Placement inside the deployed encoder address map (hardware/fpga/sw/encoder_app/src),
# used by the FVIT_FABRIC_SOFTMAX build through tools/fvit_fabric/gen_cf7_header.py.
# The scratch occupies planes 0..120 of the replicated Q bank (AM.in_base), which is dead
# between the score phase and APPLY; the token mask lives in the unused attention
# predicate plane AM.pred_2pe (845) and persists for the whole run.
ENCODER_LAYOUT = {"score_slot0": 0, "score_slot1": 8, "prob_slot0": 16, "prob_slot1": 24,
                  "work_a": 32, "work_x": 44, "row_max": 68, "dist": 76, "exp": 92,
                  "denom": 108, "active_token": 845}


def build_softmax_kernel(variant: str = "threshold", head: int | None = None,
                         layout: dict[str, int] | None = None):
    """One head: S0/S1 (int8 score planes) -> P0/P1 (int8 probabilities).

    With ``head`` set, the kernel is the per-launch program of an encoder
    integration: it also owns a 128-plane ``score_bank`` in the deployed
    ``(h * 2 + slot) * 8`` order, copies head ``head`` in (prologue MOVs) and
    writes the probabilities back over that head's scores (epilogue MOVs).
    ``layout`` pins named registers to fixed plane addresses (see
    ``ENCODER_LAYOUT``); unnamed registers are allocated as usual.
    """
    if variant not in LUT_VARIANTS:
        raise ValueError(f"variant must be one of {LUT_VARIANTS}")
    lut = exp_lut()
    # Clamping d to 31 keeps the LUT index in 5 bits; valid because the table is flat there.
    assert lut[CLAMP - 31] == lut[0] == 1 and max(lut) <= 127
    by_d = lut[::-1]                                   # by_d[d] = exp(-d/8) * 64, d = 0..32
    suffix = "" if head is None else f"_head{head}"
    b = KernelBuilder(f"fvit_softmax_cf7_{variant}{suffix}",
                      description="fViT softmax_lut for one head on the fabric (CF7)")
    reg = lambda name, bits, **kw: b.reg(name, bits, address=(layout or {}).get(name), **kw)
    bank = None if head is None else reg("score_bank", BANK_PLANES, signed=True)
    S0 = reg("score_slot0", 8, signed=True)
    S1 = reg("score_slot1", 8, signed=True)
    P0 = reg("prob_slot0", 8, signed=True)
    P1 = reg("prob_slot1", 8, signed=True)
    ACT = reg("active_token", 1)                       # persistent: 1 in patches 0..39
    A = reg("work_a", 12)                              # max m (9) / sum acc (12)
    X = reg("work_x", 24)                              # NEWS temps / dividend R (19)
    MS = reg("row_max", 8, signed=True)
    DD = reg("dist", 16)                               # d0 | d1, later H (13)
    E = reg("exp", 16)                                 # e0 | e1 (8 each, bit 7 = 0)
    D = reg("denom", 13)
    m, t1, t2 = A.view(0, 9, name="m"), X.view(0, 9, name="t1"), X.view(12, 9, name="t2")
    d = [DD.view(0, 8, name="d0"), DD.view(8, 8, name="d1")]
    e = [E.view(0, 8, name="e0"), E.view(8, 8, name="e1")]
    S, P = [S0, S1], [P0, P1]
    v1 = lambda reg, k: reg.view(k, 1)                 # one plane

    def valid_slot1_predicate():                       # local row 0, columns 0..3
        b.predicate_immediate(ALUOps.AND, 0b000001, (1 << VALID_SLOT1) - 1)

    def max_into(a, t):
        """a = max(a, t) for 9-bit unsigned a, t with plane 8 zero; t is consumed."""
        b.sub(t, a)                                    # t = t - a; t[8] = borrow (t < a)
        b.predicate_from(t, bit=8).invp()
        b.add(a.view(0, 8), t.view(0, 8))              # a + (t - a) = t where t >= a
        b.setp()

    b.setp(label="softmax: offset-binary scores" if head is None else "softmax: prologue")
    if head is not None:
        for k in range(2):
            b.mov(S[k], bank.view((head * N_KSLOTS + k) * 8, 8))
    b.mov(m.view(0, 7), S0.view(0, 7), label=None if head is None else "softmax: offset-binary scores")
    b.not_(v1(m, 7), v1(S0, 7)).movi(v1(m, 8), 0)
    b.mov(t1.view(0, 7), S1.view(0, 7)).not_(v1(t1, 7), v1(S1, 7)).movi(v1(t1, 8), 0)
    valid_slot1_predicate()
    b.invp().movi(t1.view(0, 8), 0).setp()             # unused slot-1 keys -> minimum
    max_into(m, t1)

    for direction, tag in ((NEWS_DIR.EAST, "row"), (NEWS_DIR.SOUTH, "column")):
        b.news(t1, m, direction, label=f"softmax: {tag} max")   # window 2
        max_into(m, t1)
        for _ in range(2):                                      # windows 4, 6
            b.news(t1, m, direction).news(t2, t1, direction)
            max_into(m, t2)
    b.broadcast_patch(MS, m.view(0, 8), corner=PatchCorner.SE, label="softmax: broadcast max")
    b.xori(v1(MS, 7), 1)                               # back to signed int8

    for k in range(2):
        b.mov(d[k], MS, label=f"softmax: distance slot {k}" if k == 0 else None).sub(d[k], S[k])
        b.evaluate_predicate(ALUOps.OR, d[k], d[k], left_bit=5, right_bit=6).or_predicate(d[k], bit=7)
        b.movi(d[k].view(0, 5), 31).setp()             # clamp to 31

    for k in range(2):
        b.movi(e[k], by_d[0], label=f"softmax: exp LUT slot {k} ({variant})")
        if variant == "threshold":
            for v in range(1, 32):
                if by_d[v] == by_d[v - 1]:
                    continue
                k0 = (v & -v).bit_length() - 1
                bits = list(range(k0, 5))
                op = lambda bit: ALUOps.AND if (v >> bit) & 1 else ALUOps.OR
                if len(bits) == 1:
                    b.predicate_from(d[k], bit=bits[0])
                else:
                    b.evaluate_predicate(op(bits[1]), d[k], d[k], left_bit=bits[1], right_bit=bits[0])
                    for bit in bits[2:]:
                        (b.and_predicate if op(bit) == ALUOps.AND else b.or_predicate)(d[k], bit=bit)
                diff = by_d[v] ^ by_d[v - 1]
                plane = 0
                while plane < 7:                       # one MOVI per run of differing planes
                    if not (diff >> plane) & 1:
                        plane += 1
                        continue
                    run = plane
                    while run < 7 and (diff >> run) & 1:
                        run += 1
                    b.movi(e[k].view(plane, run - plane), (by_d[v] >> plane) & ((1 << (run - plane)) - 1))
                    plane = run
        else:                                          # decode: d == v for v = 1..31
            nd = X.view(0, 5, name=f"not_d{k}")
            b.not_(nd, d[k].view(0, 5))
            for v in range(1, 32):
                src = lambda bit: (d[k] if (v >> bit) & 1 else nd)
                b.evaluate_predicate(ALUOps.AND, src(0), src(1), left_bit=0, right_bit=1)
                for bit in range(2, 5):
                    b.and_predicate(src(bit), bit=bit)
                b.movi(e[k], by_d[v])
        b.setp()
    valid_slot1_predicate()
    b.invp().movi(e[1], 0).setp()                      # unused slot-1 keys contribute 0

    acc = A
    ta, tb = X.view(0, 12, name="ta"), X.view(12, 12, name="tb")
    b.mov(acc.view(0, 8), e[0], label="softmax: denominator").movi(acc.view(8, 4), 0)
    b.add(acc.view(0, 8), e[1])                        # <= 128
    b.movi(ta.view(8, 4), 0).movi(tb.view(8, 4), 0)
    for direction, width, total in ((NEWS_DIR.EAST, 8, 10), (NEWS_DIR.SOUTH, 10, 12)):
        src = acc
        for hop in range(PATCH - 1):                   # window of 6 ending at local column/row 5
            dst = ta if hop % 2 == 0 else tb
            b.news(dst.view(0, width), src.view(0, width), direction)
            b.add(acc.view(0, total), dst.view(0, total))
            src = dst
    b.broadcast_patch(D.view(0, 12), acc, corner=PatchCorner.SE, label="softmax: broadcast denominator")
    b.movi(v1(D, 12), 0)
    H = DD.view(0, 13, name="half_denom")
    b.mov(H.view(0, 11), D.view(1, 11)).movi(H.view(11, 2), 0)

    # Every key has e >= 1, so D >= 64 + 39 and q <= 40 < 2**6: six quotient bits.
    d_min = by_d[0] + (N_TOKENS - 1) * min(by_d)
    q_bits = (((by_d[0] * SCALE_DEN + d_min // 2) // d_min)).bit_length()
    assert q_bits == 6 and by_d[0] * SCALE_DEN + (N_TOKENS * by_d[0]) // 2 < (1 << 13)
    R = X.view(0, 13 + q_bits - 1, name="dividend")
    for k in range(2):
        b.movi(R.view(0, 6), 0, label=f"softmax: divide slot {k}")
        b.mov(R.view(6, 7), e[k].view(0, 7)).movi(R.view(13, q_bits - 1), 0)
        b.add(R.view(0, 13), H)                        # 64 e + floor(D / 2)
        for bit in range(q_bits - 1, -1, -1):
            W = R.view(bit, 13)                        # R >> bit < 2 D <= 5120
            b.sub(W, D)
            b.not_(v1(P[k], bit), v1(W, 12))
            if bit:
                b.predicate_from(W, bit=12).add(W, D).setp()   # restore
        b.movi(P[k].view(q_bits, 8 - q_bits), 0)

    b.predicate_from(ACT, label="softmax: zero inactive tokens").invp()
    b.movi(P0, 0).movi(P1, 0).setp()
    if head is not None:
        for k in range(2):
            b.mov(bank.view((head * N_KSLOTS + k) * 8, 8), P[k], label="softmax: epilogue" if k == 0 else None)
    return b.build()


# ── execution helpers ───────────────────────────────────────────────────────
def run_head(kernel, scores_h: np.ndarray, *, rng: np.random.Generator | None = None,
             fabric: FabricSimulator | None = None):
    """Run one head; return (P0, P1) 48x48 int arrays."""
    fabric = fabric or FabricSimulator(FabricConfig.release_20260930(), trace=False)
    if fabric.kernel is not kernel:
        fabric.load(kernel)
    s0, s1 = scores_to_grids(scores_h, rng)
    fabric.write("score_slot0", s0)
    fabric.write("score_slot1", s1)
    fabric.write("active_token", active_mask())
    if rng is not None:                                # stale scratch must not matter
        for name in ("work_a", "work_x", "row_max", "dist", "exp", "denom", "prob_slot0", "prob_slot1"):
            reg = kernel.register(name)
            fabric.write(name, rng.integers(0, 1 << min(reg.bits, 30), size=(GRID, GRID)))
    fabric.run()
    return fabric.read("prob_slot0"), fabric.read("prob_slot1")


def check_head(kernel, scores_h: np.ndarray, **kw) -> int:
    """Return the number of mismatching PEs over both full 48x48 output frames."""
    expected = probs_to_grids(softmax_lut_ref(scores_h[None])[0])
    actual = run_head(kernel, scores_h, **kw)
    return int(sum(np.count_nonzero(a != x) for a, x in zip(actual, expected)))


def run_pass(scores: np.ndarray, variant: str = "threshold", *, rng: np.random.Generator | None = None,
             kernels=None) -> int:
    """One complete softmax_lut call (all heads) as HEADS per-head launches.

    The 128-plane score bank holds every head's logits in the deployed order;
    each launch overwrites one head's scores with its probabilities. Returns the
    number of mismatching PEs against the host frames over all heads and slots.
    """
    kernels = kernels or [build_softmax_kernel(variant, head=h) for h in range(HEADS)]
    fabric = FabricSimulator(FabricConfig.release_20260930(), trace=False)
    fabric.load(kernels[0])
    bank = kernels[0].register("score_bank")
    for h in range(HEADS):
        for k, g in enumerate(scores_to_grids(scores[h], rng)):
            fabric.write(bank.view((h * N_KSLOTS + k) * 8, 8), g)
    fabric.write("active_token", active_mask())
    for kernel in kernels:
        fabric.load(kernel)
        fabric.run()
    expected = softmax_lut_ref(scores)
    bad = 0
    for h in range(HEADS):
        for k, g in enumerate(probs_to_grids(expected[h])):
            bad += int(np.count_nonzero(fabric.read(bank.view((h * N_KSLOTS + k) * 8, 8)) != g))
    return bad


def edge_cases(rng: np.random.Generator) -> dict[str, np.ndarray]:
    n = N_TOKENS
    cases = {
        "all_equal_zero": np.zeros((n, n), dtype=np.int64),
        "all_equal_max": np.full((n, n), 127, dtype=np.int64),
        "all_equal_min": np.full((n, n), -128, dtype=np.int64),
        "extremes_alternate": np.where((np.arange(n)[None, :] + np.arange(n)[:, None]) % 2, 127, -128),
        "one_hot_slot1": np.full((n, n), -128, dtype=np.int64),
        "max_in_last_key": np.tile(np.arange(n) - 100, (n, 1)),
        "distance_sweep": np.tile(np.clip(127 - np.arange(n), -128, 127), (n, 1)),
        "very_negative": rng.integers(-128, -90, size=(n, n)),
    }
    cases["one_hot_slot1"][np.arange(n), PES_PATCH + np.arange(n) % VALID_SLOT1] = 127
    # every distance 0..40 appears in some row: row i has max 127 and key j = 127 - (i + j) % 41
    cases["all_distances"] = np.clip(127 - (np.arange(n)[:, None] + np.arange(n)[None, :]) % 41, -128, 127)
    cases["all_distances"][:, 0] = 127
    return cases


def random_scores(rng: np.random.Generator) -> np.ndarray:
    """Mixture: full-range int8, narrow logits (spread < 32) and clustered tails."""
    kind = rng.integers(3)
    n = N_TOKENS
    if kind == 0:
        return rng.integers(-128, 128, size=(n, n))
    if kind == 1:
        base = rng.integers(-100, 100, size=(n, 1))
        return np.clip(base + rng.integers(-20, 21, size=(n, n)), -128, 127)
    return np.clip(rng.normal(0, 12, size=(n, n)).round(), -128, 127).astype(np.int64)


def timing_cycles(kernel, config: FabricConfig = EVALUATED):
    return model_words(kernel.rtl_words(config), config, kernel=kernel.name, transform_driver=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=50, help="random heads to check per variant")
    ap.add_argument("--variant", choices=LUT_VARIANTS + ("all",), default="all")
    ap.add_argument("--listing", action="store_true", help="print the threshold kernel listing")
    args = ap.parse_args()
    variants = LUT_VARIANTS if args.variant == "all" else (args.variant,)
    for variant in variants:
        kernel = build_softmax_kernel(variant)
        fabric = FabricSimulator(FabricConfig.release_20260930(), trace=False)
        fabric.load(kernel)
        rng = np.random.default_rng(7)
        bad = {name: check_head(kernel, s, rng=rng, fabric=fabric) for name, s in edge_cases(rng).items()}
        for seed in range(args.seeds):
            r = np.random.default_rng(1000 + seed)
            bad[f"seed{seed}"] = check_head(kernel, random_scores(r), rng=r, fabric=fabric)
        kernels = [build_softmax_kernel(variant, head=h) for h in range(HEADS)]
        for seed in range(max(1, args.seeds // 10)):
            r = np.random.default_rng(5000 + seed)
            scores = np.stack([random_scores(r) for _ in range(HEADS)])
            bad[f"pass{seed}"] = run_pass(scores, variant, rng=r, kernels=kernels)
        failures = {k: v for k, v in bad.items() if v}
        t = timing_cycles(kernel)
        tl = timing_cycles(kernels[0])
        passes = max(1, args.seeds // 10)
        print(f"{variant}: {len(bad) - passes} single heads ({len(bad) - passes - args.seeds} edge cases + "
              f"{args.seeds} random) and {passes} full {HEADS}-head softmax_lut calls: "
              f"{'bit-exact' if not failures else f'MISMATCH {failures}'}")
        print(f"  body {len(kernel.program)} words, {t.command_cycles} command cycles ({t.issue_cycles} issue); "
              f"per-head launch with bank MOVs {len(kernels[0].program)} words, {tl.command_cycles} cycles "
              f"= {tl.command_cycles / 200e6 * 1e6:.2f} us at 200 MHz (timing model, evaluated image)")
        if failures:
            return 1
        if args.listing and variant == "threshold":
            print(kernel.listing())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
