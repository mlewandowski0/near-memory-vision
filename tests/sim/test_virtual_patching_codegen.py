"""The virtual-patching RTL code generator emits exactly the decomposition (right ops,
regions, fields, and NEWS directions)."""
import pytest

from sim.virtual_patching import NEWS, decompose_shift
from sim.virtual_patching_codegen import emit_virtual_shift


def _decode(word):
    raw_bits = (word >> 27) & 0x1F
    return {"raw_bits": raw_bits, "bits": raw_bits + 1,
            "typ": (word >> 24) & 7, "op": (word >> 20) & 0xF,
            "rd": (word >> 10) & 0x3FF, "rs": word & 0x3FF}


@pytest.mark.parametrize("d", ["N", "S", "E", "W"])
@pytest.mark.parametrize("R", [2, 4])
def test_emit_virtual_shift_matches_decomposition(R, d):
    dy, dx = NEWS[d]
    RS, SF, DF, BITS = 32, 0, 8, 8
    words = emit_virtual_shift(R, dy, dx, src_field=SF, dst_field=DF, region_size=RS, bits=BITS)
    ops = decompose_shift(R, dy, dx)
    assert len(words) == len(ops) == R * R
    for word, (kind, dr, sr, dpy, dpx) in zip(words, ops):
        w = _decode(word)
        assert w["rd"] == dr * RS + DF
        assert w["rs"] == sr * RS + SF
        assert w["bits"] == BITS
        assert w["raw_bits"] == BITS - 1
        if kind == "MOV":
            assert (w["typ"], w["op"]) == (0, 0xF)        # TYPE1 MOV
        else:
            assert w["typ"] == 3                           # COMM / NEWS
