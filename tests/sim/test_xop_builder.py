"""io-boost XOP prefix through the public KernelBuilder API (simulator and timing)."""
import numpy as np

from cereals import FabricConfig, FabricSimulator, KernelBuilder
from sim.golden_module import ALUOps


def test_op_ext_sign_and_zero_extension_with_three_address_target():
    config = FabricConfig(patch_size=2, patches_per_side=2, scratch_bits=96)
    b = KernelBuilder("xop_ext", scratch_bits=96, reserved_planes=())
    pixels = b.reg("pixels", 8)
    acc = b.reg("acc", 12)
    out = b.reg("out", 12)
    b.setp().load_u8(pixels)
    b.movi(acc, 1000)
    b.op_ext(ALUOps.SUB, acc, pixels, signed=True, into=out)      # out = 1000 - sext8(p)
    b.op_ext(ALUOps.ADD, acc, pixels)                             # acc = 1000 + zext8(p)
    kernel = b.build()
    image = (np.arange(config.pe_count).reshape(config.shape) * 53 % 256).astype(np.uint8)
    fabric = FabricSimulator(config)
    fabric.load(kernel)
    fabric.load_input(image)
    fabric.run()
    p = image.astype(np.int64)
    sp = np.where(p >= 128, p - 256, p)
    debugger = fabric.debugger()
    debugger.assert_equal(out, (1000 - sp) & 0xFFF)
    debugger.assert_equal(acc, (1000 + p) & 0xFFF)
    words = kernel.rtl_words(config)
    assert sum(((w >> 24) & 7) == 4 and ((w >> 20) & 15) == 3 for w in words) == 2


def test_xop_costs_one_issue_cycle():
    b = KernelBuilder("t", reserved_planes=())
    a, s = b.reg("a", 16), b.reg("s", 8)
    kernel = b.setp().op_ext(ALUOps.ADD, a, s).build()
    timing = kernel.timing(FabricConfig.release_20260930(), transform_driver=False)
    assert timing.issue_cycles == 1 + 1 + 16          # SETP, XOP, 16-plane ADD
