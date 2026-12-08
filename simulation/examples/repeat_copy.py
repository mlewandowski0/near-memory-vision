"""Small structured-REPEAT example for the public CEREALS Python API."""

from __future__ import annotations

import numpy as np

from cereals import FabricConfig, FabricSimulator, KernelBuilder


def build_kernel():
    builder = KernelBuilder("repeat-copy", scratch_bits=128, reserved_planes=())
    source = builder.reg("source", 16, address=0)
    destination = builder.reg("destination", 16, address=32)
    builder.setp(label="all PEs")
    # One physical MOV is replayed four times. Both raw address fields advance
    # by four planes, so each iteration copies the next four-bit value.
    with builder.repeat(
        4, destination_stride=4, source_stride=4, label="copy four values"
    ):
        builder.mov(
            destination.view(0, 4), source.view(0, 4), label="replayed MOV4"
        )
    return builder.build(), source, destination


def main() -> None:
    config = FabricConfig(
        patch_size=2,
        patches_per_side=1,
        scratch_bits=128,
        driver_mov_gaps=False,
    )
    kernel, source, destination = build_kernel()
    fabric = FabricSimulator(config)
    fabric.load(kernel)
    for index, value in enumerate((1, 3, 7, 12)):
        fabric.write(source.view(index * 4, 4), value)
    result = fabric.run()

    print(kernel.listing())
    print(result.timing.format())
    print("dynamic source PCs:", [event["pc"] for event in result.trace])
    print("copied values:", [
        int(fabric.read(destination.view(index * 4, 4))[0, 0])
        for index in range(4)
    ])
    np.testing.assert_array_equal(
        fabric.read(destination), np.full(config.shape, 0xC731, dtype=np.int64)
    )


if __name__ == "__main__":
    main()
