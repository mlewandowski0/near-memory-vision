#!/usr/bin/env python3
"""Keep the previous binary frame in PE memory and return changed pixels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator


def build_temporal_change_kernel():
    builder = KernelBuilder(
        "temporal_change_u8",
        description="Return current XOR previous and retain current for the next invocation.",
    )
    current = builder.reg("current", 8)
    previous = builder.reg("previous", 8)
    changed = builder.reg("changed", 8)

    builder.setp(label="enable all PEs")
    builder.load_u8(current, label="load current frame")
    builder.mov(changed, current, label="copy current")
    builder.xor(changed, previous, label="compare with persistent previous frame")
    builder.store_u8(changed, label="return changed pixels")
    builder.mov(previous, current, label="retain current frame")
    return builder.build()


def make_frames(shape: tuple[int, int]) -> list[np.ndarray]:
    frames = []
    for x in (4, 5, 7):
        frame = np.zeros(shape, dtype=np.uint8)
        frame[shape[0] // 2, x] = 255
        frames.append(frame)
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=int, default=10,
                        help="patches per grid side (10: the deployed cereals-v1 image, 60 x 60)")
    parser.add_argument(
        "--memory", action="store_true", help="show LDG/STG and AXI-DMA transaction reports"
    )
    args = parser.parse_args()

    config = FabricConfig.cereals_v1(args.patches)
    kernel = build_temporal_change_kernel()
    soc = SocSimulator(SocConfig(fabric=config))
    soc.install(kernel)

    previous = np.zeros(config.shape, dtype=np.uint8)
    for index, frame in enumerate(make_frames(config.shape)):
        soc.send(frame, name=f"frame {index} to fabric")
        run = soc.run(name=f"temporal update {index}")
        output = soc.receive(name=f"change mask {index} to host")
        np.testing.assert_array_equal(output, np.bitwise_xor(frame, previous))
        previous = frame.copy()
        print(
            f"frame {index}: {np.count_nonzero(output):2d} changed pixels, "
            f"{run.cycles:,} fabric cycles"
        )

    retained = soc.fabric.read("previous")
    np.testing.assert_array_equal(retained, previous)
    print()
    report = soc.report()
    print(report.format())
    if args.memory:
        print()
        print(kernel.timing(config).memory_table())
        print()
        print(report.memory_table())
    print("verified persistent state across all three updates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
