"""Export functional kernels to the current native KV260 software path."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Any

import numpy as np

from sim.simulator_ir import InstructionKind

from .config import FabricConfig
from .program import Kernel
from .timing import apply_driver_transform


def _identifier(name: str) -> str:
    value = re.sub(r"\W+", "_", name).strip("_")
    if not value:
        value = "kernel"
    if value[0].isdigit():
        value = "kernel_" + value
    return value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_kernel(
    kernel: Kernel,
    directory: str | Path,
    *,
    config: FabricConfig | None = None,
    input_frame=None,
) -> Path:
    """Write encoded words, metadata, a C++ header, and a native runner.

    The generated runner targets the legacy 48x48 host path (the optical_flow_old
    driver, fixed at 48 x 48), so it is emitted only for the 30 September 2026
    release configuration (:meth:`FabricConfig.release_20260930`). It uses the
    production driver, including its RAW-hazard insertion pass. Other
    configurations, the deployed cereals-v1 image included, receive words and
    a manifest for analysis; no generated runner has been checked on that image.
    """
    config = config or FabricConfig.deployed_kv260()
    words = kernel.rtl_words(config)
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"export directory must be empty: {target}")

    identifier = _identifier(kernel.name)
    timing = kernel.timing(config)
    labels = tuple(instruction.name for instruction in kernel.program)
    deployed_words, _ = apply_driver_transform(words, config, labels=labels)
    binary = b"".join(struct.pack("<I", word) for word in words)
    deployed_binary = b"".join(
        struct.pack("<I", item.word) for item in deployed_words
    )
    (target / "program.bin").write_bytes(binary)
    (target / "program.deployed.bin").write_bytes(deployed_binary)
    (target / "program.json").write_text(
        json.dumps(kernel.program.to_dicts(), indent=2) + "\n"
    )
    (target / "listing.txt").write_text(kernel.listing() + "\n")

    word_rows = "\n".join(
        "    " + ", ".join(f"0x{word:08x}u" for word in words[i : i + 8]) + ","
        for i in range(0, len(words), 8)
    )
    constant_rows = ", ".join(f"0x{value:08x}u" for value in kernel.constants)
    header = f'''#pragma once
#include <array>
#include <cstdint>

namespace cereals_generated {{
inline constexpr std::array<std::uint32_t, {len(words)}> {identifier}_words = {{
{word_rows}
}};
inline constexpr std::array<std::uint32_t, {len(kernel.constants)}> {identifier}_constants = {{{constant_rows}}};
}}  // namespace cereals_generated
'''
    (target / "kernel.hpp").write_text(header)

    uses_input = any(
        instruction.kind in (InstructionKind.LDG, InstructionKind.LDG_TILE)
        for instruction in kernel.program
    )
    uses_tile_input = any(
        instruction.kind == InstructionKind.LDG_TILE for instruction in kernel.program
    )
    uses_output = any(
        instruction.kind in (InstructionKind.STG, InstructionKind.STG_ASYNC)
        for instruction in kernel.program
    )

    input_sha = None
    if input_frame is not None:
        array = np.asarray(input_frame)
        tile_shape = (config.patch_size, config.grid_side)
        allowed_shapes = (config.shape, tile_shape) if uses_tile_input else (config.shape,)
        if array.shape not in allowed_shapes:
            raise ValueError(f"input_frame must have one of the shapes {allowed_shapes}")
        if np.any(array < 0) or np.any(array > 255):
            raise ValueError("input_frame must be uint8-compatible")
        input_bytes = array.astype(np.uint8).tobytes(order="C")
        (target / "input.raw").write_bytes(input_bytes)
        input_sha = _sha256(input_bytes)

    runner_emitted = config.is_release_20260930
    if runner_emitted:
        runner = _runner_source(
            identifier, len(kernel.constants), uses_input, uses_output, uses_tile_input
        )
        (target / "runner.cpp").write_text(runner)

    manifest: dict[str, Any] = {
        "format": 1,
        "kernel": kernel.name,
        "description": kernel.description,
        "fabric": config.to_dict(),
        "instruction_count": len(words),
        "deployed_instruction_count": len(deployed_words),
        "executed_instruction_count": len(timing.steps),
        "program_sha256": _sha256(binary),
        "deployed_program_sha256": _sha256(deployed_binary),
        "registers": {
            name: {
                "address": register.address,
                "bits": register.bits,
                "signed": register.signed,
            }
            for name, register in kernel.registers.items()
        },
        "constants": list(kernel.constants),
        "uses_input_stream": uses_input,
        "uses_output_stream": uses_output,
        "input_sha256": input_sha,
        "native_runner_emitted": runner_emitted,
        "native_runner_target": "30 Sep 2026 48x48 KV260 release image" if runner_emitted else None,
        "timing": timing.to_dict(),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (target / "README.md").write_text(_bundle_readme(kernel, config, runner_emitted))
    return target


def _runner_source(
    identifier: str,
    constant_count: int,
    uses_input: bool,
    uses_output: bool,
    uses_tile_input: bool,
) -> str:
    return f'''// Generated by cereals.deploy. Build from the repository root; see README.md.
#include "linux_xilinx_compat.hpp"
#include "driver.h"
#include "activity_profiler.hpp"
#include "kernel.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace cereals;
using namespace cereals_generated;

static std::pair<std::array<std::uint8_t, FRAME_BYTES>, std::size_t>
read_frame(const std::string& path) {{
    std::array<std::uint8_t, FRAME_BYTES> frame{{}};
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::size_t>(stream.tellg());
    constexpr bool uses_tile_input = {str(uses_tile_input).lower()};
    if (size != FRAME_BYTES && !(uses_tile_input && size == TILE_BYTES))
        throw std::runtime_error("input size does not match the generated kernel");
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(frame.data()), size))
        throw std::runtime_error("failed to read input");
    return {{frame, size}};
}}

int main(int argc, char** argv) {{
    try {{
        if (driver_init() != 0) throw std::runtime_error("driver_init failed");
        constexpr bool uses_input = {str(uses_input).lower()};
        constexpr bool uses_output = {str(uses_output).lower()};
        if (uses_input) {{
            const std::string path = argc > 1 ? argv[1] : "input.raw";
            const auto [frame, bytes] = read_frame(path);
            std::memcpy(tx_buf, frame.data(), bytes);
            if (bytes == TILE_BYTES) dma_send_tile(); else dma_send();
        }}
        for (std::size_t i = 0; i < {identifier}_constants.size(); ++i)
            reg_wr(REG_INSTR + CEREALS_IMEM_WORDS + i, {identifier}_constants[i]);
        upload({identifier}_words.data(), static_cast<int>({identifier}_words.size()));
        auto profiler = cereals_activity::make_profiler(
            [](std::uint32_t word) {{ return reg_rd(word); }},
            [](std::uint32_t word, std::uint32_t value) {{ reg_wr(word, value); }});
        const bool activity_available = profiler.available();
        if (activity_available) profiler.start();
        execute();
        if (activity_available) {{
            profiler.stop();
            const auto snapshot = profiler.read_snapshot();
            std::cout << "activity_active_cycles=" << snapshot.active_cycles
                      << " captured_elapsed_cycles=" << snapshot.elapsed_cycles
                      << " capture_start=" << snapshot.start_cycle
                      << " capture_stop=" << snapshot.stop_cycle << "\\n";
        }} else {{
            std::cout << "activity_monitor=unavailable\\n";
        }}
        if (uses_output) {{
            dma_recv();
            const std::string path = argc > 2 ? argv[2] : "output.raw";
            std::ofstream stream(path, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(rx_buf), FRAME_BYTES);
            if (!stream) throw std::runtime_error("failed to write output frame");
            std::cout << "wrote " << path << "\\n";
        }}
        return 0;
    }} catch (const std::exception& error) {{
        std::cerr << "cereals runner: " << error.what() << "\\n";
        return 2;
    }}
}}
'''


def _bundle_readme(kernel: Kernel, config: FabricConfig, runner_emitted: bool) -> str:
    text = f'''# Exported CEREALS kernel: `{kernel.name}`

This directory contains the exact little-endian RTL instruction words used by
the Python functional run, a readable listing, register/geometry metadata, and
an optional input frame. `program.bin` does not contain driver-inserted hazard
gaps; the generated native runner calls the production `upload()` path, which
applies the same gap policy as the maintained applications.
`program.deployed.bin` freezes the resulting post-uploader stream used by the
cycle schedule and RTL timing oracle.

Target geometry: {config.grid_side}x{config.grid_side} PEs, {config.patches} patches,
{config.scratch_bits} bits/PE.
'''
    if runner_emitted:
        text += '''
From the repository root, build the runner on the KV260 with:

```bash
export CEREALS_ROOT="$PWD"
g++ -O2 -std=c++17 -Wall -Wextra -Werror \\
  -DCEREALS_LINUX -DCEREALS_IMEM_WORDS=8192 \\
  -I"$CEREALS_ROOT/hardware/fpga/linux" \\
  -I"$CEREALS_ROOT/hardware/fpga/common" \\
  -I"$CEREALS_ROOT/hardware/fpga/sw/optical_flow_old/src" \\
  PATH_TO_BUNDLE/runner.cpp \\
  "$CEREALS_ROOT/hardware/fpga/sw/optical_flow_old/src/driver.cpp" \\
  "$CEREALS_ROOT/hardware/fpga/linux/linux_xilinx_compat.cpp" \\
  -o PATH_TO_BUNDLE/runner
PATH_TO_BUNDLE/runner PATH_TO_BUNDLE/input.raw PATH_TO_BUNDLE/output.raw
```

The runner acquires the normal `/run/lock/cereals.lock` through the Linux
backend. The loaded firmware must match the manifest geometry and ISA.
'''
    else:
        text += '''
No native runner was emitted: the generated runner targets only the 48x48
image of the 30 September 2026 release (`FabricConfig.release_20260930()`).
For the deployed cereals-v1 image (60x60) and modeled geometries the words
and manifest remain useful for instruction and scaling analysis; running them
requires a matching bitstream and host interface (for cereals-v1, the
programs under `software/*/cereals`).
'''
    return text
