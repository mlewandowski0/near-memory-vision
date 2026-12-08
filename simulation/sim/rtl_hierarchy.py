"""Hierarchy lookups that differ between the FPGA and ASIC RTL flavours.

The cocotb backends preload and clear patch memory by reaching into the RTL
through the handle tree. Exactly where the backing array sits depends on which
source list was built:

- **FPGA** (``rtl/memory_block2.sv``) — mem_block2 declares the array itself,
  so the array is ``<mem_block2 instance>.mem``.
- **ASIC** (``hardware/asic/rtl/mem_block2_asic.v``) — mem_block2 instantiates an explicit
  SRAM macro instead of inferring an array, so it moved one level down to
  ``<mem_block2 instance>.u_sram.mem``.
- **Native ASIC** (``hardware/asic/native/rtl/sram_interfaces.sv``) — one 2R1W array
  at ``patch.scratchpad.ram.mem`` serves both read ports; there is no second copy.

Centralising the lookup means ``CEREALS_ASIC_RTL=1 make test-rtl`` runs the
identical test bodies against the ASIC overlay, which is what made "both
flavours are 273/273 green" a meaningful equivalence claim rather than two
different test suites -- for the 48 x 48 tree with ``patch_2b.sv`` (now
``hardware/legacy/rtl_48x48_20260930``). Cereals v1 (``hardware/rtl``) builds its
patches from ``patch_1b.sv`` and ``psmem_dp.sv`` and does not instantiate
``memory_block2``, so the overlay swaps dead code there and the claim does not
hold for the current tree.
"""

from __future__ import annotations


def mem_array(mem_block2_inst):
    """Return backing storage for FPGA, legacy ASIC, or native ASIC memory."""
    try:
        return mem_block2_inst.mem
    except AttributeError:
        try:
            return mem_block2_inst.u_sram.mem
        except AttributeError:
            return mem_block2_inst.ram.mem  # native ASIC single-copy 2R1W adapter


_SCRATCHPAD_CACHE: dict = {}


def scratchpad_mem(patch, which: int = 1):
    """Return patch scratchpad (``which=1``) or scratchpad2 (``which=2``) array.

    The resolved handle is cached per patch: a lookup of a name the hierarchy does not have is not cached by
    cocotb and leaks simulator memory under Verilator, so a per-cycle caller (tests/rtl/trace_recorder.py) on a
    flavour that needs the fallbacks would otherwise grow by gigabytes.
    """
    if which not in (1, 2):
        raise ValueError("scratchpad read copy must be 1 or 2")
    key = (getattr(patch, "_path", None) or id(patch), which)
    handle = _SCRATCHPAD_CACHE.get(key)
    if handle is None:
        handle = _SCRATCHPAD_CACHE[key] = _resolve_scratchpad(patch, which)
    return handle


def _resolve_scratchpad(patch, which: int):
    if which == 1:
        return mem_array(patch.scratchpad)
    try:
        second = patch.scratchpad2
    except AttributeError:
        # The native ASIC adapter has two read ports on one physical array.
        # Require that specific hierarchy rather than hiding a missing FPGA RAM.
        try:
            return patch.scratchpad.ram.mem
        except AttributeError:
            # Single-BRAM exploration fork (research/experiments/single_bram/rtl1b): one array, no mirror.
            return patch.scratchpad.mem
    return mem_array(second)
