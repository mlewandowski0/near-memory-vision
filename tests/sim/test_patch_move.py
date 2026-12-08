"""PATCH.E / PATCH.HOPS in the Python stack: encoding, functional result, and modeled cost.

The RTL side (tests/rtl/patch_move_test.py) checks the same semantics against the golden model and
measures the cost bits * (k + 1) in cycles.
"""

import numpy as np
import pytest

from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator
from cereals.timing import decode_word, model_words
from sim.simulator_ir import Program

CFG = FabricConfig.release_20260930()


def reference(image: np.ndarray, hops: int) -> np.ndarray:
    out = np.zeros_like(image)
    pes = hops * CFG.patch_size
    if pes < image.shape[1]:
        out[:, pes:] = image[:, :-pes]
    return out


def test_encoding_fields():
    words = Program().patch_hops(3).patch_move(rd=64, rs1=5, bits=8).to_words()
    hops, move = (decode_word(w, CFG) for w in words)
    assert (hops.family, hops.op, hops.source) == (6, 15, 3)
    assert (move.family, move.op, move.destination, move.source, move.bits) == (6, 3, 64, 5, 8)


@pytest.mark.parametrize("hops", [1, 2, 7, 8])
def test_moves_whole_patches_east(hops):
    rng = np.random.default_rng(hops)
    image = rng.integers(0, 256, CFG.shape, dtype=np.uint8)
    b = KernelBuilder(f"patch_east_{hops}")
    src, dst = b.reg("src", 8), b.reg("dst", 8)
    b.setp().load_u8(src).patch_hops(hops).patch_move_east(dst, src).store_u8(dst)
    soc = SocSimulator(SocConfig(fabric=CFG))
    soc.send(image)
    soc.install(b.build())
    soc.run()
    np.testing.assert_array_equal(soc.receive(), reference(image, hops))


@pytest.mark.parametrize("hops,bits", [(1, 1), (1, 8), (2, 8), (3, 4)])
def test_modeled_cost_matches_rtl(hops, bits):
    base = Program().setp().patch_hops(hops)
    moved = Program(list(base) + list(Program().patch_move(rd=64, rs1=0, bits=bits)))
    cost = (model_words(moved.to_words(), CFG, transform_driver=False).command_cycles
            - model_words(base.to_words(), CFG, transform_driver=False).command_cycles)
    assert cost == bits * (hops + 1)


def test_hop_range_is_checked():
    with pytest.raises(ValueError):
        Program().patch_hops(0)
    with pytest.raises(ValueError):
        Program().patch_hops(16)
