"""CF7: the fabric softmax reproduces host_ops.cpp::softmax_lut bit-exactly.

Kernel and reference live in simulation/examples/fvit_softmax_cf7.py; the cost
study is tools/profiling/cf7_softmax.py (results/cf7_softmax.md).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simulation" / "examples"))

import fvit_softmax_cf7 as cf7  # noqa: E402


def vectorized_softmax_lut(scores):
    """Second, vectorised reading of softmax_lut (no saturation: D <= 40 * 64)."""
    lut = np.array([math.floor(math.exp((i - 32) / 8) * 64 + 0.5) for i in range(33)])
    s = np.asarray(scores, dtype=np.int64)
    e = lut[np.clip(s - s.max(axis=-1, keepdims=True), -32, 0) + 32]
    d = e.sum(axis=-1, keepdims=True)
    return np.clip((e * 64 + d // 2) // d, -128, 127)


@pytest.fixture(scope="module")
def kernel():
    return cf7.build_softmax_kernel("threshold")


def test_reference_matches_independent_reading():
    rng = np.random.default_rng(0)
    scores = np.stack([cf7.random_scores(rng) for _ in range(cf7.HEADS)])
    np.testing.assert_array_equal(cf7.softmax_lut_ref(scores), vectorized_softmax_lut(scores))
    assert cf7.exp_lut()[0] == 1 and cf7.exp_lut()[-1] == 64 and len(cf7.exp_lut()) == 33


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_heads_bit_exact(kernel, seed):
    rng = np.random.default_rng(seed)
    assert cf7.check_head(kernel, cf7.random_scores(rng), rng=rng) == 0


@pytest.mark.parametrize("case", ["all_equal_zero", "all_equal_min", "one_hot_slot1", "all_distances",
                                  "very_negative", "max_in_last_key"])
def test_edge_cases_bit_exact(kernel, case):
    rng = np.random.default_rng(7)
    assert cf7.check_head(kernel, cf7.edge_cases(rng)[case], rng=rng) == 0


def test_full_softmax_lut_call_in_score_bank():
    rng = np.random.default_rng(42)
    scores = np.stack([cf7.random_scores(rng) for _ in range(cf7.HEADS)])
    assert cf7.run_pass(scores, rng=rng) == 0


def test_decode_variant_bit_exact():
    rng = np.random.default_rng(5)
    assert cf7.check_head(cf7.build_softmax_kernel("decode"), cf7.random_scores(rng), rng=rng) == 0


def test_kernel_cost_matches_rtl_calibration(kernel):
    # 1,265 and 1,297 command cycles were also measured on the evaluated RTL with the
    # credit-based fetch queue (io-boost, 2026-10-22, tools/profiling/rtl_cycles.py; the
    # 2026-10-02 sequencer gave 1,482 and 1,522); a change here means results/cf7_softmax.*
    # needs regenerating.
    assert not kernel.compatibility_errors(cf7.EVALUATED)
    assert cf7.timing_cycles(kernel).command_cycles == 1265
    assert cf7.timing_cycles(cf7.build_softmax_kernel("threshold", head=3)).command_cycles == 1297


# ── encoder integration (FVIT_FABRIC_PLAN.md Stage 1, FVIT_FABRIC_SOFTMAX) ──
ENCODER_SCORE_BANK = 700            # AM.att_acc_base in hardware/fpga/sw/encoder_app/src/address_map.h


def test_encoder_placed_pass_bit_exact_with_garbage_elsewhere():
    """Eight launches at ENCODER_LAYOUT over the encoder's score bank; every other plane is garbage."""
    from cereals.program import Register

    layout = dict(cf7.ENCODER_LAYOUT, score_bank=ENCODER_SCORE_BANK)
    kernels = [cf7.build_softmax_kernel("threshold", head=h, layout=layout) for h in range(cf7.HEADS)]
    rng = np.random.default_rng(99)
    scores = np.stack([cf7.random_scores(rng) for _ in range(cf7.HEADS)])
    fabric = cf7.FabricSimulator(cf7.FabricConfig.release_20260930(), trace=False)
    fabric.load(kernels[0])
    for a in range(1024):
        fabric.write(Register(address=a, bits=1, name=f"p{a}"), rng.integers(0, 2, size=(cf7.GRID, cf7.GRID)))
    bank = kernels[0].register("score_bank")
    for h in range(cf7.HEADS):
        for k, g in enumerate(cf7.scores_to_grids(scores[h], rng)):
            fabric.write(bank.view((h * cf7.N_KSLOTS + k) * 8, 8), g)
    fabric.write("active_token", cf7.active_mask())
    for k in kernels:
        fabric.load(k)
        fabric.run()
    expected = cf7.softmax_lut_ref(scores)
    for h in range(cf7.HEADS):
        for k, g in enumerate(cf7.probs_to_grids(expected[h])):
            np.testing.assert_array_equal(fabric.read(bank.view((h * cf7.N_KSLOTS + k) * 8, 8)), g)
