from dataclasses import replace
import csv
import json

import numpy as np
import pytest

from cereals import (
    ALUOps,
    CpuConfig,
    DmaConfig,
    FabricConfig,
    FabricSimulator,
    KernelBuilder,
    LinkConfig,
    NEWS_DIR,
    PatchCorner,
    SocConfig,
    SocSimulator,
    ReductionOp,
    Type2Op,
    model_dma_transfer,
)


def threshold_kernel(scratch_bits=64):
    builder = KernelBuilder("threshold", scratch_bits=scratch_bits, reserved_planes=())
    source = builder.reg("source", 8)
    delta = builder.reg("delta", 8, signed=True)
    output = builder.reg("output", 8)
    builder.setp(label="all")
    builder.load_u8(source)
    builder.mov(delta, source).subi(delta, 128)
    builder.predicate_from(delta, 7, label="classify")
    builder.movi(output, 0).invp().movi(output, 255).setp()
    builder.store_u8(output)
    return builder.build()


@pytest.mark.parametrize("patches", [1, 3])
def test_named_kernel_runs_on_multiple_grid_sizes_and_packs_output(patches):
    config = FabricConfig(patch_size=2, patches_per_side=patches, scratch_bits=64)
    kernel = threshold_kernel()
    image = (np.arange(config.pe_count).reshape(config.shape) * 37 % 256).astype(np.uint8)
    fabric = FabricSimulator(config)
    fabric.load(kernel)
    fabric.load_input(image)
    result = fabric.run()
    np.testing.assert_array_equal(
        fabric.read_output().astype(np.uint8),
        np.where(image >= 128, 255, 0).astype(np.uint8),
    )
    assert result.cycles > 0
    assert result.seconds == pytest.approx(result.cycles / config.clock_hz)


def test_allocator_rejects_overlap_and_skips_reserved_plane():
    builder = KernelBuilder("layout", scratch_bits=16, reserved_planes=(4,))
    a = builder.reg("a", 4)
    b = builder.reg("b", 4)
    assert (a.address, b.address) == (0, 5)
    with pytest.raises(ValueError, match="overlaps"):
        builder.reg("bad", 2, address=3)


def test_debugger_breakpoint_watch_and_assertion():
    builder = KernelBuilder("debug", scratch_bits=32, reserved_planes=())
    value = builder.reg("value", 4)
    builder.setp(label="start").movi(value, 3, label="write").addi(value, 2, label="add")
    fabric = FabricSimulator(FabricConfig(patch_size=2, patches_per_side=1, scratch_bits=32))
    fabric.load(builder.build())
    debugger = fabric.debugger().watch(value).break_at("add")
    steps = debugger.run()
    assert [step.label for step in steps] == ["start", "write"]
    debugger.assert_equal(value, np.full(fabric.shape, 3))
    final = debugger.step()
    assert final.label == "add"
    assert final.changes[0].changed_pes == 4
    debugger.assert_equal(value, np.full(fabric.shape, 5))


def test_soc_report_separates_cpu_transfers_control_and_fabric():
    config = FabricConfig(patch_size=2, patches_per_side=1, scratch_bits=64)
    soc = SocSimulator(
        SocConfig(
            fabric=config,
            cpu=CpuConfig(clock_hz=1_000_000_000),
            link=LinkConfig(
                stream_bytes_per_second=1_000_000,
                stream_call_latency_s=1e-6,
                control_bytes_per_second=2_000_000,
            ),
            dma=DmaConfig.release_20260930(),  # 32-bit DMA: the 2 x 2 test frames are word-aligned
        )
    )
    image = np.array([[0, 127], [128, 255]], dtype=np.uint8)
    prepared = soc.cpu("prepare", lambda x: x.copy(), image, cycles=1_000)
    soc.send(prepared)
    soc.install(threshold_kernel())
    soc.run()
    output = soc.receive()
    np.testing.assert_array_equal(output, [[0, 0], [255, 255]])
    report = soc.report()
    assert report.complete_timing
    assert [event.kind for event in report.events] == [
        "cpu", "transfer_in", "control", "fabric", "transfer_out"
    ]
    assert report.transfer_bytes == 8
    assert report.fabric_cycles > 0
    assert report.axi_memory_handshakes == 5
    assert report.axi_lite_writes > 0
    assert report.axi_lite_reads_minimum == 4
    assert report.events[1].details["dma"]["read_data_beats"] == 1
    assert report.events[-1].details["dma"]["write_response_transactions"] == 1


def test_export_contains_exact_words_manifest_and_native_runner(tmp_path):
    kernel = threshold_kernel(1024)
    config = FabricConfig.release_20260930()
    image = np.zeros(config.shape, dtype=np.uint8)
    bundle = kernel.export(tmp_path / "bundle", config=config, input_frame=image)
    assert (bundle / "program.bin").stat().st_size == 4 * len(kernel.program)
    assert (bundle / "program.deployed.bin").stat().st_size >= 4 * len(kernel.program)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["instruction_count"] == len(kernel.program)
    assert manifest["deployed_instruction_count"] == len(manifest["timing"]["steps"])
    assert manifest["timing"]["command_cycles"] == 335
    assert manifest["fabric"]["grid_side"] == 48
    assert manifest["native_runner_emitted"] is True
    assert "upload(" in (bundle / "runner.cpp").read_text()
    assert "threshold_words" in (bundle / "kernel.hpp").read_text()


def test_export_rejects_simulator_only_operations(tmp_path):
    builder = KernelBuilder("sim_only", scratch_bits=64, reserved_planes=())
    value = builder.reg("value", 8)
    builder.type2(Type2Op.APPLY, rd=value, rs1=value, kernel="custom")
    kernel = builder.build()
    assert kernel.compatibility_errors(FabricConfig(scratch_bits=64))
    with pytest.raises(ValueError, match="no RTL encoding"):
        kernel.export(tmp_path / "bad", config=FabricConfig(scratch_bits=64))


def test_public_builder_covers_straight_line_rtl_families():
    builder = KernelBuilder("surface", scratch_bits=128, reserved_planes=())
    a = builder.reg("a", 8)
    b = builder.reg("b", 8)
    extension = builder.reg("extension", 4)
    builder.setp().store_predicate(a)
    builder.and_predicate(a).or_predicate(a).xor_predicate(a)
    builder.evaluate_predicate(ALUOps.XOR, a, b)
    builder.sext(extension, a)
    builder.broadcast_patch(a, b, corner=PatchCorner.SE)
    builder.news(a, b, NEWS_DIR.NORTH)
    builder.reduce(ReductionOp.SUM, a, slot=3)
    builder.type2(Type2Op.START)
    words = builder.build().rtl_words(FabricConfig(scratch_bits=128))
    assert len(words) == len(builder.program)
    assert all(0 <= word <= 0xFFFFFFFF for word in words)


def test_calibrated_command_cycles_match_exact_rtl_contracts():
    config = FabricConfig.release_20260930()

    setp = KernelBuilder("setp").setp().build()
    assert setp.timing(config, transform_driver=False).command_cycles == 2

    builder = KernelBuilder("mov8")
    source = builder.reg("source", 8)
    destination = builder.reg("destination", 8)
    mov8 = builder.setp().mov(destination, source).build()
    assert mov8.timing(config, transform_driver=False).command_cycles == 11

    builder = KernelBuilder("stg1")
    value = builder.reg("value", 1)
    stg1 = builder.setp().store_u8(value).build()
    stg_timing = stg1.timing(config, transform_driver=False)
    assert stg_timing.command_cycles == 30
    assert stg_timing.completion_fence_cycles == 18

    builder = KernelBuilder("reduce8")
    value = builder.reg("value", 8)
    reduce8 = builder.setp().reduce(ReductionOp.SUM, value).build()
    reduce_timing = reduce8.timing(config, transform_driver=False)
    assert reduce_timing.command_cycles == 92
    assert reduce_timing.completion_fence_cycles == 13

    # io-boost credit-based fetch queue: one launch stall and no straight-line
    # refill stalls remain (356 cycles and 22 waits with the 2026-10-02 sequencer).
    threshold = threshold_kernel(1024).timing(config)
    assert threshold.command_cycles == 335
    assert threshold.issue_cycles == 189
    assert threshold.prefetch_wait_cycles == 1
    assert threshold.resource_wait_cycles == 126
    assert threshold.completion_fence_cycles == 18

    issue_config = replace(config, issue_register=True)
    assert setp.timing(issue_config, transform_driver=False).command_cycles == 2
    assert mov8.timing(issue_config, transform_driver=False).command_cycles == 11

    issue_stg = stg1.timing(issue_config, transform_driver=False)
    assert issue_stg.command_cycles == 31
    assert issue_stg.completion_fence_cycles == 19

    issue_reduce = reduce8.timing(issue_config, transform_driver=False)
    assert issue_reduce.command_cycles == 93
    assert issue_reduce.completion_fence_cycles == 14

    issue_threshold = threshold_kernel(1024).timing(issue_config)
    assert issue_threshold.command_cycles == 343
    assert issue_threshold.issue_cycles == 189
    assert issue_threshold.prefetch_wait_cycles == 1
    assert issue_threshold.resource_wait_cycles == 133
    assert issue_threshold.completion_fence_cycles == 19


def test_timing_model_mirrors_production_mov_hazard_gap():
    builder = KernelBuilder("mov_reader")
    source = builder.reg("source", 8)
    destination = builder.reg("destination", 8)
    kernel = builder.setp().mov(destination, source).addi(destination, 1).build()
    release = FabricConfig.release_20260930()  # the 48 x 48 image's uploader inserts the gap
    raw = kernel.timing(release, transform_driver=False)
    deployed = kernel.timing(release)
    assert raw.command_cycles == 19
    assert deployed.command_cycles == 20
    assert deployed.inserted_words == 1
    assert any(step.inserted_reason == "production MOV hazard gap" for step in deployed.steps)
    # cereals-v1 (the deployed image) is built without driver MOV gaps.
    assert kernel.timing().inserted_words == 0


def test_deployed_config_is_cereals_v1(tmp_path):
    deployed = FabricConfig.deployed_kv260()
    assert deployed == FabricConfig.cereals_v1()
    assert deployed.shape == (60, 60) and deployed.patches == 100
    assert deployed.clock_hz == 200e6 and deployed.issue_register and not deployed.driver_mov_gaps
    assert deployed.is_deployed_kv260 and not deployed.is_release_20260930
    release = FabricConfig.release_20260930()
    assert release == FabricConfig() and release.shape == (48, 48) and release.is_release_20260930
    assert FabricConfig.cereals_v1(8).shape == (48, 48) and not FabricConfig.cereals_v1(8).is_deployed_kv260
    # The cereals software builds its cycle models with replace(); it must land on the deployed config.
    assert replace(release, patches_per_side=10, issue_register=True, driver_mov_gaps=False,
                   clock_hz=200e6) == deployed
    timing = threshold_kernel(1024).timing(deployed)
    assert timing.target.startswith("deployed KV260 (cereals-v1)")
    assert "two-slot prefetch is not modelled" in threshold_kernel(1024).timing(release).target
    # No generated native runner for the deployed image (it targets the 48 x 48 host path).
    manifest = json.loads((threshold_kernel(1024).export(tmp_path / "b", config=deployed) / "manifest.json").read_text())
    assert manifest["native_runner_emitted"] is False and manifest["fabric"]["grid_side"] == 60
    dma = DmaConfig.deployed_kv260()
    assert dma == DmaConfig.cereals_v1() and dma.stream_data_width_bits == 128
    assert SocConfig().dma == dma and SocConfig.release_20260930().dma == DmaConfig.release_20260930()


def test_soc_round_trip_on_deployed_geometry():
    soc = SocSimulator()
    image = (np.arange(3600) % 256).astype(np.uint8).reshape(60, 60)
    soc.send(image)
    soc.install(threshold_kernel())
    soc.run()
    np.testing.assert_array_equal(soc.receive(), np.where(image >= 128, 255, 0))
    report = soc.report()
    assert report.transfer_bytes == 7200
    transfer_in = report.events[0].details["dma"]
    assert transfer_in["read_data_beats"] == 225  # 3,600 bytes in 16-byte beats


def test_debugger_exposes_calibrated_timing_schedule():
    config = FabricConfig(patch_size=2, patches_per_side=1, scratch_bits=32,
                          pipelined_west=True, ldg_tile_burst=True,
                          bcast_indexed=True, driver_mov_gaps=False)
    builder = KernelBuilder("cycle_debug", scratch_bits=32, reserved_planes=())
    value = builder.reg("value", 8)
    kernel = builder.setp(label="start").movi(value, 3, label="write").build()
    fabric = FabricSimulator(config)
    fabric.load(kernel)
    debugger = fabric.debugger()
    first = debugger.step()
    second = debugger.step()
    assert first.cycles == 2
    assert first.prefetch_wait_cycles == 1
    assert second.cycles == 8
    assert second.scheduled_start_cycle == 2
    assert "READY notification" in debugger.timing_table()
    assert "TYPE1_IMM" in debugger.timing_table()


def test_kv260_dma_transactions_and_board_calibration_are_separate():
    config = DmaConfig.release_20260930()
    tx = model_dma_transfer(
        2304, "host_to_fabric", config, clock_hz=166_666_665.0
    )
    assert tx.stream_beats == 576
    assert tx.memory_bursts == 36
    assert tx.read_address_transactions == 36
    assert tx.read_data_beats == 576
    assert tx.axi_memory_handshakes == 612
    assert tx.host_bytes_touched == 4608
    assert tx.payload_cycle_floor == 576
    assert tx.board_api_median_s == pytest.approx(6.110e-6)
    assert tx.board_api_median_clock_equivalent_cycles == 1018
    assert tx.input_buffer_word_writes == 576

    rx = model_dma_transfer(
        2304, "fabric_to_host", config, clock_hz=166_666_665.0
    )
    assert rx.memory_bursts == 36
    assert rx.write_address_transactions == 36
    assert rx.write_data_beats == 576
    assert rx.write_response_transactions == 36
    assert rx.axi_memory_handshakes == 648
    assert rx.host_bytes_touched == 6912
    assert rx.board_api_median_s == pytest.approx(22.411e-6)
    assert rx.board_api_median_clock_equivalent_cycles == 3735
    assert rx.capture_buffer_word_reads == 576


def test_dma_bursts_respect_4k_boundary_and_width_changes_invalidate_calibration():
    config = DmaConfig.release_20260930()
    split = model_dma_transfer(
        128,
        "host_to_fabric",
        config,
        clock_hz=166_666_665.0,
        buffer_offset_bytes=4080,
    )
    assert [burst.beats for burst in split.bursts] == [4, 16, 12]

    wide = replace(
        config, memory_data_width_bits=64, stream_data_width_bits=64
    )
    estimate = model_dma_transfer(
        2304, "host_to_fabric", wide, clock_hz=166_666_665.0
    )
    assert estimate.stream_beats == 288
    assert estimate.memory_bursts == 18
    assert estimate.board_api_median_s is None


def test_threshold_memory_profile_attributes_ldg_and_stg_without_dma():
    timing = threshold_kernel(1024).timing(FabricConfig.release_20260930())
    memory = timing.memory
    assert memory.ldg_instructions == 8
    assert memory.ldg_input_buffer_requests == 64
    assert memory.ldg_pe_bit_writes == 18_432
    assert memory.stg_instructions == 8
    assert memory.capture_buffer_word_updates == 4_608
    assert memory.stg_pe_bit_captures == 18_432
    assert "LDG" in timing.memory_table()
    assert "STG" in timing.memory_table()


def test_soc_memory_csv_is_machine_readable(tmp_path):
    config = FabricConfig(patch_size=2, patches_per_side=1, scratch_bits=64)
    soc = SocSimulator(SocConfig(fabric=config, dma=DmaConfig.release_20260930()))
    frame = np.zeros(config.shape, dtype=np.uint8)
    soc.send(frame)
    soc.receive()
    destination = tmp_path / "memory.csv"
    report = soc.report()
    report.write_memory_csv(destination)
    rows = list(csv.DictReader(destination.open()))
    assert [row["direction"] for row in rows] == [
        "host_to_fabric", "fabric_to_host"
    ]
    assert "AXI handshakes" in report.memory_table()
