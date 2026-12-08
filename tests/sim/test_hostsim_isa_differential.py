from __future__ import annotations

import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
from sim.golden_module import ALUOps, NEWS_DIR
from sim.simulator_ir import (
    ALU_MOV,
    ALU_NOT,
    Instruction,
    InstructionKind,
    PatchCorner,
    Program,
    ReductionOp,
    RepeatLevel,
    Type2Op,
)


ROOT = Path(__file__).resolve().parents[2]
NPE = 48 * 48
PLANES = 1024
DATA_WORDS = 1024
MAGIC = 0x43455244


@dataclass
class InitialState:
    memory: np.ndarray
    predicate: np.ndarray
    capture: np.ndarray
    input_frame: np.ndarray
    data_buffer: np.ndarray


def _state(seed: int) -> InitialState:
    rng = np.random.default_rng(seed)
    return InitialState(
        memory=rng.integers(0, 2, size=(PLANES, 48, 48), dtype=np.uint8),
        predicate=rng.integers(0, 2, size=(48, 48), dtype=np.uint8),
        capture=rng.integers(0, 256, size=(48, 48), dtype=np.uint8),
        input_frame=rng.integers(0, 256, size=(48, 48), dtype=np.uint8),
        data_buffer=rng.integers(0, 2**32, size=DATA_WORDS, dtype=np.uint32),
    )


@pytest.fixture(scope="session")
def hostsim_differential_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the independent C++ host-simulator differential")
    output = tmp_path_factory.mktemp("hostsim-differential") / "hostsim_differential"
    cmd = [
        compiler,
        "-O1",
        "-std=c++17",
        "-DCEREALS_HOST_SIM",
        "-DCEREALS_IMEM_WORDS=8192",
        "-DCEREALS_KC_BASE=64",
        "-DCEREALS_LDG_TILE_BURST",
        "-DCEREALS_BCAST_INDEXED",
        "-I",
        str(ROOT / "hardware/fpga/hostsim/xinc"),
        "-I",
        str(ROOT / "hardware/fpga/hostsim/driver48"),
        str(ROOT / "tests/sim/hostsim_differential_main.cpp"),
        str(ROOT / "hardware/fpga/hostsim/sim_backend.cpp"),
        "-o",
        str(output),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    return output


def _reference(
    program: Program, initial: InitialState, *, stage_input: bool = True
) -> FunctionalCPUSimulatorGridNumpy:
    sim = FunctionalCPUSimulatorGridNumpy(
        PPA_size=8,
        N_number_in_grid=6,
        K_bits_at_clk_cycle=1,
        L=1024,
        RREG=1,
        WORD_SIZE_ISA=10,
        IMM_WIDTH=10,
        record_program=False,
        trace_enabled=False,
    )
    sim.mem[:] = initial.memory
    sim.pred[:] = initial.predicate
    sim.host_output_buffer[:] = initial.capture.astype(np.uint64)
    if stage_input:
        sim.load_input(initial.input_frame)
        # dma_send fills input_column_memory; it does not itself clock a bit into
        # patch_2b.data_register. The first LDG instruction does that.
        sim.data_register.fill(0)
        sim.load_buffer.fill(0)
    sim.data_buffer[:] = initial.data_buffer
    sim.load_program(program)
    sim.execute()
    return sim


def _run_differential(
    binary: Path,
    tmp_path: Path,
    program: Program,
    initial: InitialState,
    *,
    host_words: list[int] | None = None,
    stage_input: bool = True,
) -> FunctionalCPUSimulatorGridNumpy:
    program.validate(memory_size=PLANES, imm_width=10)
    words = program.to_words() if host_words is None else host_words
    assert words and all(word is not None for word in words)
    words_array = np.asarray(words, dtype="<u4")
    input_path = tmp_path / "hostsim-differential-input.bin"
    output_path = tmp_path / "hostsim-differential-output.bin"
    with input_path.open("wb") as stream:
        stream.write(struct.pack("<III", MAGIC, len(words_array), int(stage_input)))
        words_array.tofile(stream)
        np.ascontiguousarray(initial.memory, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.predicate, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.capture, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.input_frame, dtype=np.uint8).tofile(stream)
        np.ascontiguousarray(initial.data_buffer, dtype="<u4").tofile(stream)

    env = dict(os.environ)
    env.update(CEREALS_SIM_STRICT="1", CEREALS_SIM_CYCLES="0")
    subprocess.run(
        [str(binary), str(input_path), str(output_path)],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    raw = np.fromfile(output_path, dtype=np.uint8)
    memory_bytes = PLANES * NPE
    expected_bytes = memory_bytes + 2 * NPE + 4 * DATA_WORDS
    assert raw.size == expected_bytes
    actual_memory = raw[:memory_bytes].reshape(PLANES, 48, 48)
    cursor = memory_bytes
    actual_predicate = raw[cursor:cursor + NPE].reshape(48, 48)
    cursor += NPE
    actual_capture = raw[cursor:cursor + NPE].reshape(48, 48)
    cursor += NPE
    actual_data = raw[cursor:].view("<u4")

    reference = _reference(program, initial, stage_input=stage_input)
    np.testing.assert_array_equal(actual_memory, reference.mem)
    np.testing.assert_array_equal(actual_predicate, reference.pred)
    np.testing.assert_array_equal(actual_capture, reference.host_output_buffer.astype(np.uint8))
    np.testing.assert_array_equal(actual_data, reference.data_buffer)
    return reference


def test_predicate_state_eval_and_immediate_masks_are_bit_exact(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1101)
    for plane in range(80, 111):
        initial.memory[plane].fill(0)
    program = Program().setp().stp(80)
    program.movp(10).stp(81)
    program.andp(11).stp(82).orp(12).stp(83).xorp(13).stp(84)
    program.invp().stp(100)
    for offset, op in enumerate((ALUOps.OR, ALUOps.AND, ALUOps.XOR), start=1):
        program.evalp(op, 10, 11).stp(100 + offset)
    masks = (
        (ALUOps.OR, 0b000000, 0b111111),
        (ALUOps.AND, 0b101010, 0b010101),
        (ALUOps.XOR, 0b100001, 0b001100),
    )
    for offset, (op, rows, cols) in enumerate(masks, start=4):
        program.predicate_imm(op, rows, cols).stp(100 + offset)
    program.clrp().stp(110).nop()

    reference = _run_differential(hostsim_differential_binary, tmp_path, program, initial)
    rows, cols = np.indices((48, 48))
    expected = (((0b100001 >> (rows % 6)) & 1)
                ^ ((0b001100 >> (cols % 6)) & 1)).astype(np.uint8)
    np.testing.assert_array_equal(reference.mem[106], expected)
    assert not np.any(reference.pred)


def test_type1_all_ops_cover_one_and_thirty_two_bit_widths(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1202)
    program = Program()
    ops = (ALUOps.OR, ALUOps.AND, ALUOps.XOR, ALUOps.ADD, ALUOps.SUB, ALUOps.NEG, ALU_MOV, ALU_NOT)
    for index, op in enumerate(ops):
        bits = 1 if index % 2 == 0 else 32
        program.append(Instruction(InstructionKind.TYPE1, op=op, rd=index * 40,
                                   rs1=700 + index * 32, bits=bits))
        program.append(Instruction(InstructionKind.TYPE1_IMM, op=op, rd=320 + index * 40,
                                   imm=(0x155 ^ (index * 17)) & 0x3FF, bits=bits))
    _run_differential(hostsim_differential_binary, tmp_path, program, initial)


def test_alu_alias_encodings_match_their_canonical_operations(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1252)
    program = Program()
    aliases = ((ALUOps.OR, 0x8), (ALUOps.AND, 0x9), (ALUOps.XOR, 0xA), (ALU_MOV, 0x5))
    for index, (op, _) in enumerate(aliases):
        bits = 1 if index % 2 == 0 else 32
        program.append(Instruction(InstructionKind.TYPE1, op=op, rd=32 * index,
                                   rs1=700 + 32 * index, bits=bits))
        program.append(Instruction(InstructionKind.TYPE1_IMM, op=op, rd=160 + 32 * index,
                                   imm=(0x2A5 + index) & 0x3FF, bits=bits))
    alias_words = []
    for index, word in enumerate(program.to_words()):
        assert word is not None
        alias = aliases[index // 2][1]
        alias_words.append((word & ~(0xF << 20)) | (alias << 20))
    _run_differential(
        hostsim_differential_binary, tmp_path, program, initial, host_words=alias_words
    )


def test_strict_mode_rejects_an_undefined_alu_encoding(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1262)
    program = Program().type1(ALUOps.OR, rd=0, rs1=1, bits=1)
    # 0x6 became DIVSTEP in the io-boost image; 0xD is still unassigned.
    raw_undefined = [(program.to_words()[0] & ~(0xF << 20)) | (0xD << 20)]
    with pytest.raises(subprocess.CalledProcessError):
        _run_differential(
            hostsim_differential_binary,
            tmp_path,
            program,
            initial,
            host_words=raw_undefined,
        )


def test_xop_prefix_width_three_address_expiry_and_repeat(
    hostsim_differential_binary: Path, tmp_path: Path
):
    """io-boost XOP: zero/sign-extended sources, three-address writes under a
    predicate, SI three-address, expiry at the next macro and REPEAT bodies."""
    initial = _state(1265)
    body = Program().xop(c=700, n=8).type1(ALUOps.ADD, rd=400, rs1=200, bits=12)
    program = (Program().setp()
               .xop(n=8).mov(rd=400, rs1=100, bits=12)
               .movp(rs1=300)
               .xop(c=440, n=8, sign_extend=True).type1(ALUOps.ADD, rd=400, rs1=200, bits=12)
               .xop(c=480, n=5, sign_extend=True).type1(ALUOps.SUB, rd=400, rs1=200, bits=12)
               .xop(c=520).type1_imm(ALUOps.ADD, rd=400, imm=37, bits=12)
               .xop(n=6, sign_extend=True).neg_(rd=560, rs1=100, bits=10)
               .xop(c=600, n=3).setp()
               .type1(ALUOps.XOR, rd=440, rs1=480, bits=12)
               .repeat(3, body, destination_stride=12, source_stride=5)
               # three-address with the source window one plane below Rd
               .xop(c=900).type1(ALUOps.XOR, rd=801, rs1=800, bits=12)
               .xop(c=920, n=6, sign_extend=True).type1(ALUOps.ADD, rd=803, rs1=800, bits=12))
    _run_differential(hostsim_differential_binary, tmp_path, program, initial)


def test_ldg_without_an_input_frame_retains_the_patch_data_register(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1272)
    program = Program().stg(100, bit_index=0).ldg(200, bit_index=0)
    _run_differential(
        hostsim_differential_binary,
        tmp_path,
        program,
        initial,
        stage_input=False,
    )


def test_io_news_abs_sext_and_all_broadcast_forms_are_bit_exact(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1303)
    program = Program()
    program.ldg_tile(32, bit_index=0, tile=7, bits=8, burst=True)
    program.abs_(64, 96, 32).sext(128, 127, 32)
    program.broadcast(160, mem_src=1000, bits=32)
    program.broadcast_select(35).broadcast_local(192, 224, 32)
    for index, corner in enumerate(PatchCorner):
        program.broadcast_patch(256 + index * 32, 400 + index * 32, 32, corner)
    # In-place moves exercise the simultaneous NEWS plane semantics, including
    # west's physical direction and both loop-order-sensitive directions.
    for index, direction in enumerate((NEWS_DIR.NORTH, NEWS_DIR.SOUTH, NEWS_DIR.EAST, NEWS_DIR.WEST)):
        program.news(544 + index * 32, 544 + index * 32, direction, 32)
    program.ldg(680, bit_index=3).stg(681, bit_index=5).stg_async(682, bit_index=7)
    _run_differential(hostsim_differential_binary, tmp_path, program, initial)


def test_patch_move_east_with_hops_predicate_and_overlap_is_bit_exact(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1333)
    program = Program().setp().patch_move(100, 200, 32)          # reset hop count: one patch
    program.patch_hops(3).patch_move(300, 400, 8)
    program.movp(7).patch_hops(2).patch_move(500, 600, 16).setp()  # predicated write
    program.patch_hops(1).patch_move(700, 700, 4).patch_move(711, 710, 6)  # in place, forward overlap
    _run_differential(hostsim_differential_binary, tmp_path, program, initial)


@pytest.mark.parametrize("bits", [1, 32])
def test_global_and_row_reductions_feed_scalar_broadcast(
    hostsim_differential_binary: Path, tmp_path: Path, bits: int
):
    initial = _state(1400 + bits)
    program = Program()
    for index, op in enumerate(ReductionOp):
        slot = 64 + index * 16
        program.reduction(op, rs1=100, bits=bits, slot=slot)
        program.broadcast(700 + index * 32, mem_src=slot, bits=bits)
    # Eight row results starting at 1020 wrap into scalar slots 0..3.
    program.reduction(ReductionOp.SUM_ROW, rs1=100, bits=bits, slot=1020)
    program.broadcast(990, mem_src=0, bits=1)
    _run_differential(hostsim_differential_binary, tmp_path, program, initial)


def test_nested_repeat_uses_signed_combined_strides_but_not_for_si_immediates(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1505)
    inner = Program()
    inner.type1_imm(ALUOps.XOR, rd=100, imm=0x155, bits=10)
    inner.predicate_imm(ALUOps.XOR, imm1=0b100001, imm2=0b001100)
    inner.stp(300)
    inner.broadcast(400, mem_src=50, bits=1)
    outer_body = Program().repeat(
        3,
        inner,
        destination_stride=-3,
        source_stride=-1,
        level=RepeatLevel.L0,
    )
    outer_body.mov(500, 600, 1)
    program = Program().repeat(
        2,
        outer_body,
        destination_stride=40,
        source_stride=4,
        level=RepeatLevel.L1,
    )
    # Raw selectors 7, 9 and 11 must reach the deployed three-bit I/O port as
    # bit indices 7, 1 and 3 after the source stride is applied.
    io_body = Program().ldg(650, bit_index=7).stg(700, bit_index=7)
    program.repeat(
        3,
        io_body,
        destination_stride=1,
        source_stride=2,
        level=RepeatLevel.L0,
    )
    _run_differential(hostsim_differential_binary, tmp_path, program, initial)


def _write_patch_word(memory: np.ndarray, patch_y: int, patch_x: int, addr: int, word: int) -> None:
    for bit in range(36):
        y = patch_y * 6 + bit // 6
        x = patch_x * 6 + bit % 6
        memory[addr, y, x] = (word >> bit) & 1


def test_systolic_init_step_drain_and_signed_24_bit_wrap_are_bit_exact(
    hostsim_differential_binary: Path, tmp_path: Path
):
    initial = _state(1606)
    a_addr, b_addr, result = 100, 200, 900
    pair = 0x7F7F
    for patch in range(8):
        _write_patch_word(initial.memory, patch, 0, a_addr, pair)
        _write_patch_word(initial.memory, 0, patch, b_addr, pair)
    step = Program().type2(Type2Op.SYS_STEP, rs1=a_addr, rs2=b_addr)
    program = Program().type2(Type2Op.SYS_INIT, rs1=a_addr, rs2=b_addr)
    program.repeat(600, step, level=RepeatLevel.L0)
    program.type2(Type2Op.SCALE_CLIP, rd=result)
    _run_differential(hostsim_differential_binary, tmp_path, program, initial)
