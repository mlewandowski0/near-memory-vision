"""The tutorial examples in examples/hello_cereals/python run and pass their own reference checks."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("example", ["events.py", "life.py"])
def test_example_passes(example):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "simulation"), MPLBACKEND="Agg")
    result = subprocess.run([sys.executable, str(ROOT / "examples/hello_cereals/python" / example)],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.rstrip().endswith("PASS")
