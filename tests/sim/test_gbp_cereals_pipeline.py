"""The resident 8 -> 48 -> 96 GBP program must match gbp_fixed.run_pipeline bit for bit.

Runs on a 12x12 fabric (2x2 patches): the full-resolution image is 24x24 and the patch grid 2x2.
Every stage is checked: patch-local masks, the measurement restriction, each level's messages
after its iterations, and the final 96x96 (here 24x24) read-out.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "belief_propagation"))

import gbp_cereals_pipeline as gp  # noqa: E402
from cereals import FabricConfig  # noqa: E402


def test_pipeline_matches_integer_reference():
    rng = np.random.default_rng(3)
    n = 24
    obs = rng.random((n, n)) < 0.25
    z = np.clip(np.round(6 + 16 * (np.arange(n)[None, :] >= n // 2) + rng.normal(0, 1.5, (n, n))), 0, 31).astype(np.int64)
    report, mu, mu_ref = gp.run(obs, z, iters=(2, 2, 2), config=FabricConfig(patches_per_side=2), verbose=False)
    assert report["mismatches"] == {k: 0 for k in report["mismatches"]}
    assert np.array_equal(mu, mu_ref)
