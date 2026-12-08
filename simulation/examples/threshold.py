#!/usr/bin/env python3
"""Threshold a synthetic frame in the functional SoC model and export it."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator


def build_threshold_kernel():
    builder = KernelBuilder(
        "threshold_u8",
        description="Output 255 where an unsigned input pixel is at least 128, else 0.",
    )
    source = builder.reg("source", 8)
    delta = builder.reg("delta", 8, signed=True)
    output = builder.reg("output", 8)

    builder.setp(label="enable all PEs")
    builder.load_u8(source, label="load input")
    builder.mov(delta, source)
    builder.subi(delta, 128)
    builder.predicate_from(delta, bit=7, label="select input below 128")
    builder.movi(output, 0)
    builder.invp()
    builder.movi(output, 255)
    builder.setp(label="enable output transfer")
    builder.store_u8(output, label="store output")
    return builder.build()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=int, default=10,
                        help="patches per grid side (10: the deployed cereals-v1 image, 60 x 60)")
    parser.add_argument("--export", type=Path, help="write an RTL/KV260 bundle")
    parser.add_argument("--debug", action="store_true", help="stop before classification and show watches")
    parser.add_argument(
        "--memory", action="store_true", help="show LDG/STG and AXI-DMA transaction reports"
    )
    args = parser.parse_args()

    fabric = FabricConfig.cereals_v1(args.patches)
    side = fabric.grid_side
    image = np.arange(side * side, dtype=np.uint32).reshape(side, side) % 256
    image = image.astype(np.uint8)
    kernel = build_threshold_kernel()

    if args.debug:
        from cereals import FabricSimulator

        debug_fabric = FabricSimulator(fabric)
        debug_fabric.load(kernel)
        debug_fabric.load_input(image)
        debugger = debug_fabric.debugger().watch("source", "delta", "output")
        debugger.break_at("select input below 128")
        debugger.run()
        print(debugger.trace_table(last=6))
        print(debugger.format("delta"))
        print()
        print(debugger.timing_table())
        print()
        print(debugger.memory_table())

    soc = SocSimulator(SocConfig(fabric=fabric))
    soc.send(image)
    soc.install(kernel)
    run = soc.run()
    output = soc.receive()
    expected = np.where(image >= 128, 255, 0).astype(np.uint8)
    np.testing.assert_array_equal(output, expected)

    print(kernel.listing())
    print()
    report = soc.report()
    print(report.format())
    if args.memory:
        print()
        print(kernel.timing(fabric).memory_table())
        print()
        print(report.memory_table())
    print(f"verified {output.size:,} pixels; RTL-calibrated command: {run.cycles:,} cycles")

    if args.export:
        kernel.export(args.export, config=fabric, input_frame=image)
        print(f"exported {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
