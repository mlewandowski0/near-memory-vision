"""Independent numerical checks for the measurement-boundary OpenMP baseline."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/belief_propagation"))
import gbp_fixed as fixed
import gbp_grid_models as floating


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is needed for the CPU baseline")
    executable = tmp_path_factory.mktemp("gbp_cpu") / "gbp_cpu"
    subprocess.run([compiler, "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off",
                    str(ROOT / "tools/belief_propagation/gbp_cpu.cpp"), "-o", str(executable)], check=True)
    return executable


def execute(binary, tmp_path, obs, z, mode, threads, sides, iters, extra=()):
    source, target, state = (tmp_path / name for name in ("input.bin", "output.bin", "state.bin"))
    source.write_bytes(obs.astype("u1").tobytes() + z.astype("u1").tobytes())
    result = subprocess.run([str(binary), "--input", str(source), "--output", str(target),
                             "--state", str(state), "--size", str(len(obs)), "--mode", mode,
                             "--threads", str(threads), "--runs", "2", "--sides", ",".join(map(str, sides)),
                             "--iters", ",".join(map(str, iters)), *extra], check=True, text=True, capture_output=True)
    timing = json.loads(result.stdout)
    assert timing["threads"] == threads and timing["runs"] == 2
    assert len(timing["level_ms"]) == len(sides)
    assert timing["total_ms"] >= 0
    actual = np.fromfile(target, dtype="<u2" if mode == "integer" else "<f8").reshape(obs.shape)
    return actual, np.fromfile(state, dtype="<u8" if mode == "integer" else "<f8")


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("case", ["empty", "dense", "random", "edges"])
def test_integer_pipeline_all_state(binary, tmp_path, threads, case):
    rng = np.random.default_rng(20260930)
    obs = rng.random((24, 24)) < .25
    z = rng.integers(0, 32, obs.shape)
    if case == "empty": obs[:] = False
    if case == "dense": obs[:] = True
    if case == "edges":
        obs[:] = False
        obs[0, 0] = obs[-1, -1] = True
        z[0, 0], z[-1, -1] = 0, 31
    stages, expected = fixed.run_pipeline(obs, z, (3, 4, 2))
    actual, state = execute(binary, tmp_path, obs, z, "integer", threads, (2, 12, 24), (3, 4, 2))
    np.testing.assert_array_equal(actual, expected)
    reference = np.concatenate([a.ravel() for g in stages for a in g.state().values()])
    np.testing.assert_array_equal(state, reference)


def test_deployed_integer_schedule(binary, tmp_path):
    rng = np.random.default_rng(20260928)
    obs = rng.random((96, 96)) < .25
    z = rng.integers(0, 32, obs.shape)
    stages, expected = fixed.run_pipeline(obs, z)
    actual, state = execute(binary, tmp_path, obs, z, "integer", 4, (8, 48, 96), (20, 40, 5))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(state, np.concatenate([a.ravel() for g in stages for a in g.state().values()]))


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("sides,iters", [((2, 12, 24), (3, 4, 2)), ((12, 24), (3, 2)), ((24,), (3,))])
def test_float_first_order_pyramid(binary, tmp_path, threads, sides, iters):
    rng = np.random.default_rng(41)
    obs = (rng.random((24, 24)) < .25).astype(float)
    z = rng.integers(0, 32, obs.shape)
    model = floating.Model(.03, 0, 1, 1, .15)
    expected, _ = floating.multires_solve(obs*z, obs, model, sides, iters[:-1], [iters[-1]])
    actual, _ = execute(binary, tmp_path, obs, z, "float", threads, sides, iters, ("--damping", ".15"))
    np.testing.assert_allclose(actual, expected[iters[-1]], rtol=2e-12, atol=2e-12)


def test_zero_iteration_warm_start_and_invalid_input(binary, tmp_path):
    obs = np.zeros((12, 12), dtype=bool)
    z = np.zeros_like(obs, dtype=np.uint8)
    stages, expected = fixed.run_pipeline(obs, z, (0, 0, 0))
    actual, state = execute(binary, tmp_path, obs, z, "integer", 1, (1, 6, 12), (0, 0, 0))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(state, np.concatenate([a.ravel() for g in stages for a in g.state().values()]))
    invalid = subprocess.run([str(binary), "--input", str(tmp_path / "input.bin"), "--output",
                              str(tmp_path / "bad.bin"), "--size", "12", "--sides", "1,6,12",
                              "--mode", "integer", "--s1", "0.1"], capture_output=True, text=True)
    assert invalid.returncode != 0
    assert "fixed parameters" in invalid.stderr


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("case", ["random", "zero", "ties", "endpoints"])
def test_focus_stack_exact_contract(binary, tmp_path, threads, case):
    rng = np.random.default_rng(17)
    stack = rng.integers(0, 256, (32, 12, 12), dtype=np.uint8)
    if case == "zero": stack[:] = 0
    if case == "ties": stack[:] = stack[0]
    if case == "endpoints":
        stack[:] = 0
        stack[0, 3, 3] = stack[31, 8, 8] = 255
    padded = np.pad(stack.astype(np.int64), ((0, 0), (1, 1), (1, 1)))
    fm = (np.abs(2*stack.astype(np.int64)-padded[:, :-2, 1:-1]-padded[:, 2:, 1:-1])
          + np.abs(2*stack.astype(np.int64)-padded[:, 1:-1, :-2]-padded[:, 1:-1, 2:]))
    z = fm.argmax(axis=0)
    peak = np.take_along_axis(fm, z[None], axis=0)[0]
    threshold = np.sort(peak.ravel())[::-1][(peak.size+3)//4-1]
    obs = (peak >= threshold) & (peak > 0)
    left = np.take_along_axis(fm, np.maximum(z-1, 0)[None], axis=0)[0]
    left[z == 0] = 0
    right = np.take_along_axis(fm, np.minimum(z+1, 31)[None], axis=0)[0]
    right[z == 31] = 0
    source, output, focus_state = (tmp_path / name for name in ("stack.bin", "depth.bin", "focus.bin"))
    source.write_bytes(stack.tobytes())
    result = subprocess.run([str(binary), "--input", str(source), "--output", str(output),
                             "--focus-stack", "--focus-state", str(focus_state), "--size", "12",
                             "--sides", "1,6,12", "--iters", "2,3,1", "--threads", str(threads),
                             "--runs", "1"], check=True, text=True, capture_output=True)
    report = json.loads(result.stdout)
    assert report["boundary"] == "stack-in-memory-to-mean-in-memory"
    assert report["focus_ms"] > 0
    encoded = focus_state.read_bytes()
    np.testing.assert_array_equal(np.frombuffer(encoded[:288], dtype="u1"), np.concatenate([obs.ravel(), z.ravel()]))
    np.testing.assert_array_equal(np.frombuffer(encoded[288:], dtype="<u2"), np.concatenate([left.ravel(), peak.ravel(), right.ravel()]))
    _, expected = fixed.run_pipeline(obs, z, (2, 3, 1))
    np.testing.assert_array_equal(np.fromfile(output, dtype="<u2").reshape(12, 12), expected)
