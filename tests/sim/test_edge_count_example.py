"""The edge program of simulation/examples/edge_count.py (the one the site steps through) against NumPy."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulation"))
sys.path.insert(0, str(ROOT / "simulation" / "examples"))

from cereals import FabricConfig, KernelBuilder  # noqa: E402
import edge_count  # noqa: E402


@pytest.mark.parametrize("patches", [8, 10])
def test_edges_and_count_match_numpy(patches):
    config = FabricConfig.cereals_v1(patches)
    rng = np.random.default_rng(patches)
    ramp = np.tile(np.arange(config.shape[1], dtype=np.uint8) * 4, (config.shape[0], 1))
    for image in (rng.integers(0, 256, config.shape, dtype=np.uint8), ramp, np.zeros(config.shape, dtype=np.uint8)):
        edges, count, _ = edge_count.run(image, config)
        expected_edges, expected_count = edge_count.reference(image)
        np.testing.assert_array_equal(edges, expected_edges)
        assert count == expected_count


def test_registers_can_be_declared_as_ranges():
    b = KernelBuilder("ranges")
    a = b.reg("a", 8, 18)
    assert (a.address, a.bits) == (8, 10)
    assert b.reg("next", 4).address == 18                 # automatic placement continues after it
    with pytest.raises(ValueError):
        b.reg("overlap", 16, 20)
    with pytest.raises(ValueError):
        b.reg("both", 20, 24, address=20)
