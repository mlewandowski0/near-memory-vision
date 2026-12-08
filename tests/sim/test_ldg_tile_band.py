"""LDG.TILE band bit 3 (src[8], cereals-v1): bands 8 and 9 on arrays with more than 8 patch columns; smaller
arrays ignore the bit (RTL: hardware/rtl/sequencer.sv, tests/rtl/test_ldg_tile_band.py)."""
import numpy as np
import pytest

from cereals import FabricConfig, FabricSimulator, KernelBuilder
from sim.simulator_ir import Program


def _config(pps):
    return FabricConfig(patch_size=2, patches_per_side=pps, scratch_bits=128,
                        ldg_tile_burst=True, bcast_indexed=True, driver_mov_gaps=False)


@pytest.mark.parametrize("tile", [7, 8, 9])
def test_ldg_tile_reaches_bands_8_and_9_with_ten_columns(tile):
    builder = KernelBuilder("tile", scratch_bits=128, reserved_planes=())
    value = builder.reg("value", 8)
    builder.setp().load_tile(value, tile=tile, burst=True)
    fabric = FabricSimulator(_config(10))
    fabric.load(builder.build())
    tile_frame = np.arange(2 * 20, dtype=np.uint8).reshape(2, 20) * 3 + 1
    fabric.load_input(tile_frame)
    fabric.run()
    np.testing.assert_array_equal(fabric.read(value), np.tile(tile_frame[:, 2 * tile:2 * tile + 2], (10, 10)))


def test_ldg_tile_encoding_sets_src8_only_for_bands_8_to_15():
    for tile in range(16):
        word = Program().ldg_tile(rd=5, bit_index=3, tile=tile).to_words()[0]
        src = word & 0x3FF
        assert (src >> 3) & 7 == tile & 7 and (src >> 8) & 1 == tile >> 3 and src & 0x40


def test_band_8_is_rejected_on_eight_columns():
    builder = KernelBuilder("tile", scratch_bits=128, reserved_planes=())
    value = builder.reg("value", 8)
    builder.setp().load_tile(value, tile=8, burst=True)
    with pytest.raises(ValueError, match="outside the target"):
        FabricSimulator(_config(8)).load(builder.build())
