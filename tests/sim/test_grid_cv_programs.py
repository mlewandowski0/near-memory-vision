"""
Small computer-vision programs for the functional grid simulator.

These examples are intentionally written in the same direct style as
test_grid_simple_cpu.py, but avoid OpenCV so they can be used as simulator
regressions. When matplotlib is available, each example writes a PNG preview;
all examples also save the raw result as .npy.

Run directly:

    python3 -m tests.sim.test_grid_cv_programs
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import os 

from sim.functional_cpu_simulator_grid import FunctionalCPUSimulatorGridNumpy
from sim.golden_module import NEWS_DIR
from sim.simulator_ir import Program, Type2Op
import matplotlib.pyplot as plt


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "hardware/fpga/linux/build/functional_cv_examples"


def _make_sim_for_image(image: np.ndarray, register_bits: int = 12) -> FunctionalCPUSimulatorGridNumpy:
    if image.ndim != 2:
        raise ValueError("examples expect a single-channel 2D image")
    if image.shape[0] != image.shape[1] or image.shape[0] % 6 != 0:
        raise ValueError("image must be square and divisible into 6x6 patches")

    return FunctionalCPUSimulatorGridNumpy(
        PPA_size=image.shape[0] // 6,
        N_number_in_grid=6,
        K_bits_at_clk_cycle=1,
        L=128,
        RREG=8,
        WORD_SIZE_ISA=16,
        IMM_WIDTH=max(16, register_bits),
        INIT_FILE="",
        INIT_ZERO=True,
        record_program=True,
    )


def _save_visual(name: str, array: np.ndarray, output_dir: Path, cmap: str = "gray") -> Dict[str, str]:
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    #output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = os.path.join(output_dir, f"{name}.npy")
    png_path = os.path.join(output_dir, f"{name}.png")

    print("Saving visual to ", png_path)
    np.save(npy_path, array)

    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        plt.figure(figsize=(5, 5))
        plt.imshow(array, cmap=cmap)
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(png_path, dpi=160)
        plt.close()
    except ModuleNotFoundError:
        # The raw .npy is still useful in minimal environments.
        png_path = None

    paths = {"npy": str(npy_path)}
    if png_path is not None:
        paths["png"] = str(png_path)
    return paths


def _reference_laplacian_abs(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.int64)
    north = np.zeros_like(image)
    south = np.zeros_like(image)
    east = np.zeros_like(image)
    west = np.zeros_like(image)
    north[1:, :] = image[:-1, :]
    south[:-1, :] = image[1:, :]
    east[:, 1:] = image[:, :-1]
    west[:, :-1] = image[:, 1:]
    return np.abs((4 * image) - north - south - east - west)


def run_threshold_foreground_example(output_dir: Optional[Path] = None) -> Dict[str, object]:
    """Binarize MNIST and report foreground area.

    Program:
    1. copy image to temp
    2. subtract threshold
    3. predicate on sign bit
    4. write 0 below threshold, 255 otherwise
    5. reduce bit 0 to count foreground pixels
    """
    output_dir = output_dir or DEFAULT_OUTPUT_DIR
    image = np.load("tests/data/glyph_18x18.npy")
    sim = _make_sim_for_image(image, register_bits=10)

    image_addr = 0
    temp_addr = 10
    bits = 10
    threshold = 128

    sim.load_image("tests/data/glyph_18x18.npy", image_addr, bits)
    sim.SET_PRED_ALL()
    sim.MOV_Rd_Rs1(dest_addr=temp_addr, src1_addr=image_addr, bits_to_process=bits)
    sim.SUB_Rd_Imm(dest_addr=temp_addr, Imm=threshold, bits_to_process=bits)
    sim.SET_PRED_FROM_ADDR(temp_addr + bits - 1)
    sim.MOV_Rd_Imm(dest_addr=image_addr, Imm=0, bits_to_process=bits)
    sim.INV_PRED()
    sim.MOV_Rd_Imm(dest_addr=image_addr, Imm=255, bits_to_process=bits)
    sim.SET_PRED_ALL()

    foreground_pixels = sim.RED_SUM(image_addr, 1)
    result = sim.get_memory_state(image_addr, 8)
    visual_paths = {
        "input": _save_visual("threshold_input", image, output_dir),
        "binary": _save_visual("threshold_binary", result, output_dir),
    }

    expected_foreground = int(np.sum(image >= threshold))
    assert foreground_pixels == expected_foreground

    return {
        "name": "threshold_foreground",
        "foreground_pixels": int(foreground_pixels),
        "foreground_ratio": float(foreground_pixels / image.size),
        "cycles": int(sim.cycle_estimate),
        "visuals": visual_paths,
        "program": sim.get_recorded_program(),
    }


def run_laplacian_edge_example(output_dir: Optional[Path] = None) -> Dict[str, object]:
    """Compute abs(4*C - N - S - E - W) and report edge energy."""
    output_dir = output_dir or DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    image = np.load("tests/data/scene_60x60.npy")
    sim = _make_sim_for_image(image, register_bits=12)

    bits = 12
    image_addr = 0
    south_addr = 12
    north_addr = 24
    west_addr = 36
    east_addr = 48
    tmp_addr = 60
    edge_addr = 80

    sim.load_image("tests/data/scene_60x60.npy", image_addr, 8)
    
    sim.SET_PRED_ALL()
    sim.execute_the_NEWS(Rd=south_addr, Rs=image_addr, direction=NEWS_DIR.NORTH, bits=bits)
    sim.execute_the_NEWS(Rd=north_addr, Rs=image_addr, direction=NEWS_DIR.SOUTH, bits=bits)
    sim.execute_the_NEWS(Rd=west_addr, Rs=image_addr, direction=NEWS_DIR.EAST, bits=bits)
    sim.execute_the_NEWS(Rd=east_addr, Rs=image_addr, direction=NEWS_DIR.WEST, bits=bits)

    sim.MOV_Rd_Imm(dest_addr=edge_addr, Imm=0, bits_to_process=bits)
    for neighbour_addr in [south_addr, north_addr, west_addr, east_addr]:
        sim.MOV_Rd_Rs1(dest_addr=tmp_addr, src1_addr=image_addr, bits_to_process=bits)
        sim.SUB_Rd_Rs1(dest_addr=tmp_addr, src1_addr=neighbour_addr, bits_to_process=bits)
        sim.ADD_Rd_Rs1(dest_addr=edge_addr, src1_addr=tmp_addr, bits_to_process=bits)

    sim.SET_PRED_FROM_ADDR(edge_addr + bits - 1)
    sim.INV_Rd(dest_addr=edge_addr, bits_to_process=bits)
    sim.ADD_Rd_Imm(dest_addr=edge_addr, Imm=1, bits_to_process=bits)
    sim.SET_PRED_ALL()

    edge = sim.get_memory_state(edge_addr, bits)
    expected_edge = _reference_laplacian_abs(image)
    
    plt.imshow(edge, cmap="gray")
    print("ASDASD")
    
    save_path = os.path.join(output_dir , "laplacian_edge_debug.png")
    print("saving to ", save_path)
    print(os.getcwd())
    plt.imsave(save_path, edge, cmap="gray")
    plt.close()
    np.testing.assert_array_equal(edge, expected_edge)

    edge_energy = sim.RED_SUM(edge_addr, bits)
    visual = np.clip(edge, 0, 255).astype(np.uint8)
    visual_paths = {
        "input": _save_visual("laplacian_input", image, output_dir),
        "edge": _save_visual("laplacian_edge", visual, output_dir),
    }

    return {
        "name": "laplacian_edge_energy",
        "edge_energy": int(edge_energy),
        "max_edge": int(edge.max()),
        "cycles": int(sim.cycle_estimate),
        "visuals": visual_paths,
        "program": sim.get_recorded_program(),
    }


def run_type2_patch_intensity_example(output_dir: Optional[Path] = None) -> Dict[str, object]:
    """Use Type-2 patch reductions to visualize patch-level intensity sums."""
    output_dir = output_dir or DEFAULT_OUTPUT_DIR
    image = np.load("tests/data/scene_60x60.npy")
    sim = _make_sim_for_image(image, register_bits=16)

    image_addr = 0
    type2_image_addr = 20
    type2_sum_addr = 21
    exported_addr = 40
    bits = 16

    sim.load_image("tests/data/scene_60x60.npy", image_addr, 8)
    sim.SET_PRED_ALL()
    program = Program()
    program.type2(Type2Op.IMPORT_T1, rd=type2_image_addr, rs1=image_addr, bits=8, name="import_pixels")
    program.type2(Type2Op.PATCH_SUM, rd=type2_sum_addr, rs1=type2_image_addr, name="sum_each_patch")
    program.type2(Type2Op.EXPORT_T1, rd=exported_addr, rs1=type2_sum_addr, bits=bits, name="export_patch_sum_map")
    sim.load_program(program)
    sim.execute()

    patch_sum_map = sim.get_memory_state(exported_addr, bits)
    reference = np.zeros_like(patch_sum_map)
    for py in range(sim.PPA_size):
        for px in range(sim.PPA_size):
            y0, y1 = py * sim.N, (py + 1) * sim.N
            x0, x1 = px * sim.N, (px + 1) * sim.N
            reference[y0:y1, x0:x1] = np.sum(image[y0:y1, x0:x1], dtype=np.uint64)
    np.testing.assert_array_equal(patch_sum_map, reference)

    normalized = patch_sum_map.astype(np.float64)
    normalized = 255.0 * (normalized - normalized.min()) / max(1.0, normalized.max() - normalized.min())
    visual_paths = {
        "input": _save_visual("type2_patch_input", image, output_dir),
        "patch_sum": _save_visual("type2_patch_sum", normalized.astype(np.uint8), output_dir),
    }

    return {
        "name": "type2_patch_intensity_sum",
        "brightest_patch_sum": int(patch_sum_map.max()),
        "mean_patch_sum": float(np.mean(patch_sum_map)),
        "cycles": int(sim.cycle_estimate),
        "visuals": visual_paths,
        "program_words": program.to_words(),
    }

def test_threshold_foreground_example(tmp_path):
    metrics = run_threshold_foreground_example(tmp_path)
    assert metrics["foreground_pixels"] > 0
    assert metrics["cycles"] > 0
    assert Path(metrics["visuals"]["binary"]["npy"]).exists()
    
    print("Testcase Finished")
    print("Threshold foreground example metrics:", metrics)
    print("Cycle estimate:", metrics["cycles"])

def test_laplacian_edge_example(tmp_path):

    metrics = run_laplacian_edge_example(tmp_path)
    assert metrics["edge_energy"] > 0
    assert metrics["max_edge"] > 0
    assert Path(metrics["visuals"]["edge"]["npy"]).exists()
    print("Laplacian edge example metrics:", metrics)
    print("Cycle estimate:", metrics["cycles"])


def test_type2_patch_intensity_example(tmp_path):
    metrics = run_type2_patch_intensity_example(tmp_path)
    assert metrics["brightest_patch_sum"] > 0
    assert metrics["cycles"] > 0
    assert Path(metrics["visuals"]["patch_sum"]["npy"]).exists()
    print("Type-2 patch intensity example metrics:", metrics)
    print("Cycle estimate:", metrics["cycles"])

if __name__ == "__main__":
    test_threshold_foreground_example(Path("threshold_output"))
    test_laplacian_edge_example(Path("laplacian_output"))
    test_type2_patch_intensity_example(Path("type2_patch_output"))
