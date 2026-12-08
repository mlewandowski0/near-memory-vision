"""Completeness checks for the public Python model of the deployed ISA."""

import numpy as np
import pytest

from cereals import (
    ALUOps,
    FabricConfig,
    FabricSimulator,
    Instruction,
    InstructionKind,
    KernelBuilder,
    NEWS_DIR,
    PatchCorner,
    PredicateIOOp,
    PredicateStateOp,
    ReductionOp,
    RepeatLevel,
    Type2Op,
)


def test_every_instruction_kind_has_an_explicit_rtl_encoding_sample():
    samples = {
        InstructionKind.TYPE1: Instruction(InstructionKind.TYPE1, op=ALUOps.ADD, rd=8, rs1=0, bits=4),
        InstructionKind.TYPE1_IMM: Instruction(InstructionKind.TYPE1_IMM, op=ALUOps.ADD, rd=8, imm=3, bits=4),
        InstructionKind.PREDICATE_STATE: Instruction(InstructionKind.PREDICATE_STATE, op=PredicateStateOp.SET),
        InstructionKind.PREDICATE_IO: Instruction(InstructionKind.PREDICATE_IO, op=PredicateIOOp.LOAD, rs1=8),
        InstructionKind.PREDICATE_UPDATE: Instruction(InstructionKind.PREDICATE_UPDATE, op=ALUOps.AND, rs1=8),
        InstructionKind.PREDICATE_EVAL: Instruction(InstructionKind.PREDICATE_EVAL, op=ALUOps.XOR, rs1=8, rs2=9),
        InstructionKind.PREDICATE_IMM: Instruction(InstructionKind.PREDICATE_IMM, op=ALUOps.AND, rd=0x15, rs1=0x2A),
        InstructionKind.NEWS: Instruction(InstructionKind.NEWS, op=NEWS_DIR.NORTH, rd=8, rs1=0, bits=4),
        InstructionKind.REDUCTION: Instruction(InstructionKind.REDUCTION, op=ReductionOp.SUM, rd=0, rs1=8, bits=4),
        InstructionKind.LDG: Instruction(InstructionKind.LDG, rd=8, imm=0),
        InstructionKind.STG: Instruction(InstructionKind.STG, rs1=8, imm=0),
        InstructionKind.STG_ASYNC: Instruction(InstructionKind.STG_ASYNC, rs1=8, imm=0),
        InstructionKind.LDG_TILE: Instruction(InstructionKind.LDG_TILE, rd=8, imm=0xC0, bits=8, metadata={"tile": 0, "first_bit": 0, "burst": True}),
        InstructionKind.ABS: Instruction(InstructionKind.ABS, rd=8, rs1=0, bits=4),
        InstructionKind.SEXT: Instruction(InstructionKind.SEXT, rd=8, rs1=3, bits=4),
        InstructionKind.BROADCAST: Instruction(InstructionKind.BROADCAST, rd=8, imm=0, bits=4),
        InstructionKind.BROADCAST_PATCH: Instruction(InstructionKind.BROADCAST_PATCH, op=PatchCorner.NW, rd=8, rs1=0, bits=4),
        InstructionKind.BROADCAST_SELECT: Instruction(InstructionKind.BROADCAST_SELECT, imm=3),
        InstructionKind.BROADCAST_LOCAL: Instruction(InstructionKind.BROADCAST_LOCAL, rd=8, rs1=0, bits=4),
        InstructionKind.PATCH_HOPS: Instruction(InstructionKind.PATCH_HOPS, imm=2),
        InstructionKind.PATCH_MOVE: Instruction(InstructionKind.PATCH_MOVE, rd=8, rs1=0, bits=4),
        InstructionKind.REPEAT: Instruction(InstructionKind.REPEAT, op=RepeatLevel.L0, bits=0, metadata={"iterations": 4, "body_length": 1}),
        InstructionKind.REPEAT_STRIDE: Instruction(InstructionKind.REPEAT_STRIDE, bits=0, metadata={"destination_stride": 4, "source_stride": -4}),
        InstructionKind.TYPE2: Instruction(InstructionKind.TYPE2, op=Type2Op.START),
        InstructionKind.NOP: Instruction(InstructionKind.NOP),
        InstructionKind.XOP: Instruction(InstructionKind.XOP, rd=8, imm=0x68, bits=1),
    }
    assert set(samples) == set(InstructionKind)
    for instruction in samples.values():
        instruction.validate(memory_size=1024, imm_width=10)
        word = instruction.encode_rtl()
        assert isinstance(word, int) and 0 <= word <= 0xFFFFFFFF


def test_type2_rtl_and_exploration_only_operations_are_a_complete_partition():
    rtl = {
        Type2Op.START,
        Type2Op.MAC,
        Type2Op.SCALE_CLIP,
        Type2Op.IMPORT_T1,
        Type2Op.EXPORT_T1,
        Type2Op.IMPORT_REPL,
        Type2Op.IMPORT_REPL_SEL,    # cereals-v1 RTL (rtl1b_iob), sub-op 8
        Type2Op.SYS_INIT,
        Type2Op.SYS_STEP,
    }
    exploration_only = set(Type2Op) - rtl
    for op in rtl:
        assert Instruction(InstructionKind.TYPE2, op=op, rd=8, rs1=16, rs2=24).encode_rtl() is not None
    for op in exploration_only:
        assert Instruction(InstructionKind.TYPE2, op=op, rd=8, rs1=16, rs2=24).encode_rtl() is None
    assert rtl | exploration_only == set(Type2Op)
    assert not (rtl & exploration_only)


def test_repeat_encodes_compactly_and_executes_signed_raw_field_strides():
    config = FabricConfig(
        patch_size=2, patches_per_side=1, scratch_bits=128,
        driver_mov_gaps=False,
    )
    builder = KernelBuilder("repeat-copy", scratch_bits=128, reserved_planes=())
    source = builder.reg("source", 12, address=0)
    destination = builder.reg("destination", 12, address=32)
    builder.setp()
    with builder.repeat(3, destination_stride=4, source_stride=4, label="copy-three"):
        builder.mov(destination.view(0, 4), source.view(0, 4), label="copy")
    kernel = builder.build()
    words = kernel.rtl_words(config)
    assert words[1] == (6 << 24) | (6 << 20) | (2 << 10)
    assert words[2] == (4 << 22) | (4 << 12)
    assert len(words) == 4

    fabric = FabricSimulator(config)
    fabric.load(kernel)
    for index, value in enumerate((1, 6, 11)):
        fabric.write(source.view(index * 4, 4), value)
    result = fabric.run()
    for index, value in enumerate((1, 6, 11)):
        np.testing.assert_array_equal(
            fabric.read(destination.view(index * 4, 4)),
            np.full(config.shape, value),
        )
    assert result.timing.deployment_words == 4
    assert len(result.timing.steps) == 6  # SETP + header + stride + 3 body issues


def test_nested_repeat_accumulates_l1_and_l0_offsets_and_keeps_si_immediate_literal():
    config = FabricConfig(
        patch_size=2, patches_per_side=1, scratch_bits=128,
        driver_mov_gaps=False,
    )
    builder = KernelBuilder("nested-repeat", scratch_bits=128, reserved_planes=())
    source = builder.reg("source", 16, address=0)
    destination = builder.reg("destination", 16, address=32)
    literal = builder.reg("literal", 12, address=64)
    builder.setp()
    with builder.repeat(2, destination_stride=8, source_stride=8, level=RepeatLevel.L1):
        with builder.repeat(2, destination_stride=4, source_stride=4, level=RepeatLevel.L0):
            builder.mov(destination.view(0, 4), source.view(0, 4))
    with builder.repeat(3, destination_stride=4, source_stride=127):
        builder.movi(literal.view(0, 4), 5)
    kernel = builder.build()

    fabric = FabricSimulator(config)
    fabric.load(kernel)
    for index, value in enumerate((2, 4, 8, 12)):
        fabric.write(source.view(index * 4, 4), value)
    fabric.run()
    for index, value in enumerate((2, 4, 8, 12)):
        np.testing.assert_array_equal(
            fabric.read(destination.view(index * 4, 4)), np.full(config.shape, value)
        )
    for index in range(3):
        np.testing.assert_array_equal(
            fabric.read(literal.view(index * 4, 4)), np.full(config.shape, 5)
        )


def test_ldg_tile_accepts_tile_frame_and_matches_rtl_band_replication():
    config = FabricConfig(
        patch_size=2, patches_per_side=2, scratch_bits=64,
        ldg_tile_burst=True, bcast_indexed=True, driver_mov_gaps=False,
    )
    builder = KernelBuilder("tile", scratch_bits=64, reserved_planes=())
    value = builder.reg("value", 8)
    builder.setp().load_tile(value, tile=1, burst=True)
    fabric = FabricSimulator(config)
    fabric.load(builder.build())
    tile_frame = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint8)
    fabric.load_input(tile_frame)
    fabric.run()
    expected = np.tile(tile_frame[:, 2:4], (2, 2))
    np.testing.assert_array_equal(fabric.read(value), expected)


def test_indexed_broadcast_selects_row_major_pe_in_each_patch():
    config = FabricConfig(
        patch_size=2, patches_per_side=2, scratch_bits=64,
        bcast_indexed=True, driver_mov_gaps=False,
    )
    builder = KernelBuilder("indexed-broadcast", scratch_bits=64, reserved_planes=())
    source = builder.reg("source", 4)
    destination = builder.reg("destination", 4)
    builder.setp().select_broadcast_pe(2).broadcast_local(destination, source)
    fabric = FabricSimulator(config)
    fabric.load(builder.build())
    values = np.arange(16, dtype=np.int64).reshape(4, 4)
    fabric.write(source, values)
    fabric.run()
    expected = np.empty((4, 4), dtype=np.int64)
    for patch_row in range(2):
        for patch_col in range(2):
            r0, c0 = patch_row * 2, patch_col * 2
            expected[r0:r0 + 2, c0:c0 + 2] = values[r0 + 1, c0]
    np.testing.assert_array_equal(fabric.read(destination), expected)


def test_optimized_instructions_are_rejected_when_target_features_are_disabled():
    config = FabricConfig(
        patch_size=2, patches_per_side=1, scratch_bits=64,
        ldg_tile_burst=False, bcast_indexed=False,
    )
    tile = KernelBuilder("tile", scratch_bits=64, reserved_planes=())
    value = tile.reg("value", 8)
    tile.setp().load_tile(value, tile=0, burst=True)
    with pytest.raises(ValueError, match=r"LDG\.TILE burst"):
        tile.build().validate(config)

    broadcast = KernelBuilder("broadcast", scratch_bits=64, reserved_planes=())
    src = broadcast.reg("src", 1)
    dst = broadcast.reg("dst", 1)
    broadcast.select_broadcast_pe(0).broadcast_local(dst, src)
    with pytest.raises(ValueError, match="indexed broadcast"):
        broadcast.build().validate(config)


def test_repeat_export_keeps_physical_program_compact(tmp_path):
    config = FabricConfig.release_20260930()
    builder = KernelBuilder("repeat-export")
    source = builder.reg("source", 1, address=0)
    destination = builder.reg("destination", 64, address=32)
    builder.setp()
    with builder.repeat(64, destination_stride=1):
        builder.mov(destination.view(0, 1), source)
    kernel = builder.build()
    bundle = kernel.export(tmp_path / "repeat", config=config)

    assert (bundle / "program.bin").stat().st_size == 4 * 4
    assert (bundle / "program.deployed.bin").stat().st_size == 4 * 4
    import json
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["instruction_count"] == 4
    assert manifest["deployed_instruction_count"] == 4
    assert manifest["executed_instruction_count"] == 67
    assert manifest["timing"]["deployment_words"] == 4
    assert len(manifest["timing"]["steps"]) == 67


def test_repeat_offsets_do_not_turn_exact_zero_nop_into_an_instruction():
    config = FabricConfig(
        patch_size=2, patches_per_side=1, scratch_bits=64,
        driver_mov_gaps=False,
    )
    builder = KernelBuilder("repeat-nop", scratch_bits=64, reserved_planes=())
    with builder.repeat(3, destination_stride=7, source_stride=-5):
        builder.nop(label="still a nop")
    timing = builder.build().timing(config)
    body = [step for step in timing.steps if step.source_pc == 2]
    assert len(body) == 3
    assert all(step.word == 0 and step.instruction == "NOP" for step in body)


def _read_systolic_tile(sim, address):
    from sim.systolic_gemm import PA, SUBTILE, TILE

    tile = np.zeros((TILE, TILE), dtype=np.int64)
    for patch_row in range(PA):
        for patch_col in range(PA):
            word = sim.read_patch_word(patch_row, patch_col, address)
            for lane in range(4):
                value = (word >> (8 * lane)) & 0xFF
                if value & 0x80:
                    value -= 0x100
                tile[
                    SUBTILE * patch_row + (lane >> 1),
                    SUBTILE * patch_col + (lane & 1),
                ] = value
    return tile


def test_sys_instructions_execute_complete_rtl_wavefront_and_packed_drain():
    """The generic backend executes the real SYS ISA, not just its encoder.

    This uses the same asymmetric edge staging as the full-grid RTL
    differential.  Two back-to-back tiles ensure SYS.INIT reseeds the DSPs and
    neutralizes operand-register state left by the preceding tile.
    """
    from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
    from sim.simulator_ir import Program
    from sim.systolic_gemm import (
        PA,
        TILE,
        edge_words,
        gemm_requantised,
        n_steps,
        stage_len,
    )

    sim = FunctionalCPUSimulatorGridNumpy(
        PPA_size=PA,
        N_number_in_grid=6,
        K_bits_at_clk_cycle=1,
        L=1024,
        RREG=1,
        WORD_SIZE_ISA=10,
        IMM_WIDTH=10,
        record_program=False,
    )
    a_base, b_base = 100, 400

    for run, k_depth in enumerate((1, 9)):
        rng = np.random.default_rng(700 + run)
        a = rng.integers(-8, 8, size=(TILE, k_depth))
        b = rng.integers(-8, 8, size=(k_depth, TILE))
        a_words, b_words = edge_words(a, b)
        for patch in range(PA):
            for offset in range(stage_len(k_depth)):
                sim.write_patch_word(
                    patch, 0, a_base + offset, a_words[patch][offset]
                )
                sim.write_patch_word(
                    0, patch, b_base + offset, b_words[patch][offset]
                )

        result = 800 + run
        step = Program().type2(
            Type2Op.SYS_STEP, rs1=a_base + 1, rs2=b_base + 1
        )
        program = Program().type2(
            Type2Op.SYS_INIT, rs1=a_base, rs2=b_base
        )
        program.repeat(
            n_steps(k_depth),
            step,
            destination_stride=1,
            source_stride=1,
        )
        program.type2(Type2Op.SCALE_CLIP, rd=result)
        sim.load_program(program)
        sim.execute()

        np.testing.assert_array_equal(
            _read_systolic_tile(sim, result), gemm_requantised(a, b)
        )
        assert sim.last_type2_details["mode"] == "systolic-drain"
        assert not sim._systolic_active


def test_raw_patch_word_debug_access_is_little_endian_and_live():
    from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy

    sim = FunctionalCPUSimulatorGridNumpy(
        PPA_size=2,
        N_number_in_grid=6,
        K_bits_at_clk_cycle=1,
        L=64,
        RREG=1,
        WORD_SIZE_ISA=10,
        IMM_WIDTH=10,
        record_program=False,
    )
    word = 0xA5C33C5A7
    sim.write_patch_word(1, 0, 7, word)
    assert sim.read_patch_word(1, 0, 7) == word
    assert sim.read_patch_word(0, 0, 7) == 0
