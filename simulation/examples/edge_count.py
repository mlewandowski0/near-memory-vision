#!/usr/bin/env python3
"""Mark and count edges: pixels that differ from their west neighbour by at least 24.

The program of the step-through on the project site, line for line: it returns an image that is
255 on edges and 0 elsewhere, and leaves the number of edge pixels in the result buffer. The
array's memory is assumed clear at the start (it is after reset). Compared with NumPy.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cereals import FabricConfig, KernelBuilder, NEWS_DIR, ReductionOp, SocConfig, SocSimulator

THRESHOLD = 24


def build_edge_kernel():
    b = KernelBuilder("edge_count", description="|I - west(I)| >= 24, and the number of such pixels.")
    I = b.reg("I", 0, 8)                          # the pixel                  bits 0-7
    P = b.reg("P", 8, 18)                         # its west neighbour         bits 8-17
    T = b.reg("T", 18, 28)                        # their difference, signed   bits 18-27
    E = b.reg("E", 28, 36)                        # the edge image             bits 28-35
    M = b.reg("M", 36, 37)                        # the edge mask              bit 36

    b.setp()                                      # every pixel takes part
    b.load_u8(I)                                  # the frame arrives
    b.news(P.view(0, 8), I, NEWS_DIR.EAST)        # data moves east: P = west neighbour
    b.mov(T.view(0, 8), I)
    b.sub(T, P)                                   # T = I - P
    b.abs(T, T)
    b.subi(T, THRESHOLD)                          # negative where |I - P| < 24
    b.predicate_from(T, bit=9)                    # p = sign of T
    b.invp()                                      # p = 1 on edges
    b.movi(E, 255)                                # written only where p = 1
    b.store_predicate(M)
    b.reduce(ReductionOp.SUM, M)                  # count the edge pixels
    b.setp().store_u8(E)                          # the edge image leaves, from every pixel
    return b.build()


def reference(image: np.ndarray) -> tuple[np.ndarray, int]:
    west = np.zeros_like(image, dtype=np.int16)
    west[:, 1:] = image[:, :-1]
    edges = np.abs(image.astype(np.int16) - west) >= THRESHOLD
    return np.where(edges, 255, 0).astype(np.uint8), int(edges.sum())


def run(image: np.ndarray, config: FabricConfig):
    soc = SocSimulator(SocConfig(fabric=config))
    soc.send(image)
    soc.install(build_edge_kernel())
    result = soc.run()
    return soc.receive(), int(soc.fabric.backend.data_buffer[0]), result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=int, default=10,
                        help="patches per grid side (10: the deployed cereals-v1 image, 60 x 60)")
    args = parser.parse_args()

    config = FabricConfig.cereals_v1(args.patches)
    image = np.random.default_rng(7).integers(0, 256, config.shape, dtype=np.uint8)
    edges, count, result = run(image, config)
    expected_edges, expected_count = reference(image)
    np.testing.assert_array_equal(edges, expected_edges)
    assert count == expected_count, (count, expected_count)

    print(build_edge_kernel().listing())
    print(f"verified against NumPy: {count} edge pixels; RTL-calibrated command: {result.cycles:,} cycles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
