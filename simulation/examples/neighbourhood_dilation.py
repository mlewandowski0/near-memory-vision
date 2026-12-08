#!/usr/bin/env python3
"""Threshold an image and dilate the mask through the four NEWS links."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cereals import FabricConfig, KernelBuilder, NEWS_DIR, SocConfig, SocSimulator


def build_dilation_kernel():
    builder = KernelBuilder(
        "threshold_dilate_cross",
        description="Threshold bit 7, then form a five-pixel cross with NEWS.",
    )
    pixel = builder.reg("pixel", 8)
    mask = builder.reg("mask", 1)
    north = builder.reg("north", 1)
    east = builder.reg("east", 1)
    south = builder.reg("south", 1)
    west = builder.reg("west", 1)
    dilated = builder.reg("dilated", 1)
    output = builder.reg("output", 8)

    builder.setp(label="enable all PEs")
    builder.load_u8(pixel, label="load image")
    builder.predicate_from(pixel, bit=7, label="threshold at 128")
    builder.store_predicate(mask, label="materialize binary mask")

    builder.setp(label="move for all PEs")
    builder.news(north, mask, NEWS_DIR.NORTH, label="north neighbour")
    builder.news(east, mask, NEWS_DIR.EAST, label="east neighbour")
    builder.news(south, mask, NEWS_DIR.SOUTH, label="south neighbour")
    builder.news(west, mask, NEWS_DIR.WEST, label="west neighbour")
    builder.mov(dilated, mask, label="include centre")
    builder.or_(dilated, north).or_(dilated, east)
    builder.or_(dilated, south).or_(dilated, west)

    builder.movi(output, 0, label="black background")
    builder.predicate_from(dilated, label="select dilated mask")
    builder.movi(output, 255, label="white foreground")
    builder.setp().store_u8(output, label="return image")
    return builder.build()


def reference(image: np.ndarray) -> np.ndarray:
    mask = image >= 128
    result = mask.copy()
    result[:-1, :] |= mask[1:, :]
    result[1:, :] |= mask[:-1, :]
    result[:, 1:] |= mask[:, :-1]
    result[:, :-1] |= mask[:, 1:]
    return np.where(result, 255, 0).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=int, default=10,
                        help="patches per grid side (10: the deployed cereals-v1 image, 60 x 60)")
    parser.add_argument(
        "--memory", action="store_true", help="show LDG/STG and AXI-DMA transaction reports"
    )
    parser.add_argument("--export", type=Path, help="write an RTL/KV260 bundle")
    args = parser.parse_args()

    config = FabricConfig.cereals_v1(args.patches)
    image = np.zeros(config.shape, dtype=np.uint8)
    centre = config.grid_side // 2
    image[centre, centre] = 255

    kernel = build_dilation_kernel()
    soc = SocSimulator(SocConfig(fabric=config))
    soc.send(image)
    soc.install(kernel)
    run = soc.run()
    output = soc.receive()
    np.testing.assert_array_equal(output, reference(image))

    print(kernel.listing())
    print()
    report = soc.report()
    print(report.format())
    if args.memory:
        print()
        print(kernel.timing(config).memory_table())
        print()
        print(report.memory_table())
    print(f"verified four-neighbour dilation; RTL-calibrated command: {run.cycles:,} cycles")

    if args.export:
        kernel.export(args.export, config=config, input_frame=image)
        print(f"exported {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
