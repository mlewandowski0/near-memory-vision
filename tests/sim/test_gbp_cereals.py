"""The CEREALS GBP iteration kernel must match the integer reference gbp_fixed.py bit for bit.

Runs on a 12x12 fabric (2x2 patches) with mixed observed/unobserved pixels, so the border handling
(NEWS zero-fill), the Huber thresholds and both divisions are all exercised.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "belief_propagation"))

import gbp_cereals as gc  # noqa: E402
import gbp_fixed as fx  # noqa: E402
from cereals import FabricConfig  # noqa: E402


def case(seed, n=12):
    rng = np.random.default_rng(seed)
    observed = rng.random((n, n)) < 0.3
    depth = np.clip(np.round(8 + 14 * (np.arange(n)[None, :] >= n // 2) + rng.normal(0, 1.5, (n, n))), 0, 31)
    return fx.encode_unary(observed.astype(float), depth, 0.03)


@pytest.mark.parametrize("seed", [0, 1])
def test_iteration_kernel_matches_integer_reference(seed):
    lu, eu = case(seed)
    _, mu, mu_ref, mismatches = gc.run_case(lu, eu, iterations=3, config=FabricConfig(patches_per_side=2), verbose=False)
    assert mismatches == 0
    assert np.array_equal(mu, mu_ref)


def test_restoring_division_contract():
    n = np.array([0, 5, 496 * 7, 1000, 0])
    d = np.array([1, 2, 7, 3, 0])
    assert fx.restoring_div(n, d, 9).tolist() == [0, 2, 496, 333, 511]
    with pytest.raises(OverflowError):
        fx.restoring_div(np.array([1024]), np.array([1]), 9)
