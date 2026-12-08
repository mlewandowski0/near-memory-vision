#!/usr/bin/env python3
"""Export the numbers quoted on the documentation site to docs/data/numbers.json.

The site never types a measured or modelled number by hand: a page writes {{ num("dip.array_ms") }} and the
MkDocs hook (tools/docs/mkdocs_hooks.py) prints the value from docs/data/numbers.json with its provenance.
This script builds that file from results/paper_numbers.json with the explicit alias list below, so that a
superseded entry of the store (TableV.*, AUDIT.5_3.*, E1.*, *refrun*) can never reach the site by accident.

Three kinds of entry:
  S(...)  one store entry, optionally scaled;
  D(...)  derived from store entries (a ratio, a sum), with the formula stated in the context;
  F(...)  a fixed value: configuration arithmetic, or a value recorded only in a findings report (cited).

Reported numbers (25 Oct 2026): Cereals v1, the final board session final_board_v1_20261025, as the v1.* aliases,
read from that session's final.json. The older workload aliases (dip.array_ms, ...) are the 30 September 2026 release
(48 x 48, 200 MHz, bitstream 09055c58...): PE.T1.* (board session 5 Oct) and PYRLK.T5.* (7 Oct), against the
superseded A53 baselines; they remain only for pages that describe that image historically.

    python3 tools/docs/export_numbers.py           # rewrite docs/data/numbers.json
    python3 tools/docs/export_numbers.py --check   # exit 1 if the file is out of date
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "results" / "paper_numbers.json"
OUT = ROOT / "docs" / "data" / "numbers.json"

IMAGE = "30 Sep 2026 release (bitstream 09055c58), 200 MHz"
TABLE_V = "time per output: median of five 10 s windows, from the first upload to the result in host memory"
AREA = "component area at 45 nm: synthesized logic (NanGate45) plus CACTI SRAM macros, without routing"
PROFILE = "cycle-level model of the evaluated programs, attributed to the measured time per output"
ENERGY = "energy per output above the idle power of the board with the image loaded (INA260 on the SOM rail)"
IFACE = "interface model: 1 pJ/B stacked link, 100 pJ/B MIPI, 45.9 pJ/B LPDDR4 write"
R192 = "cycle-level model at 400 MHz, 192 × 192 input, 4-bit activations; throughput per mm² of component area"


@dataclass
class S:
    sid: str
    fmt: str
    kind: str
    context: str
    scale: float = 1.0


@dataclass
class D:
    fn: Callable[[Callable[[str], float]], float]
    sources: list[str]
    fmt: str
    kind: str
    context: str


@dataclass
class F:
    value: float | str
    fmt: str
    kind: str
    context: str
    source: str = ""


A: dict[str, S | D | F] = {}

# ------------------------------------------------------------------------------------- performance table
_W = {"dip": "DIP", "pixelrnn": "PixelRNN", "gbp": "GBPDFF", "fvit": "fViT"}
for a, w in _W.items():
    A[f"{a}.array_ms"] = S(f"PE.T1.{w}.array.ms", "{:.3f} ms", "measured", f"Cereals, {IMAGE}; {TABLE_V}")
    A[f"{a}.cpu1_ms"] = S(f"PE.T1.{w}.cpu1.ms", "{:.1f} ms", "measured",
                          f"one Cortex-A53 core, 1.333 GHz, -O3 NEON; {TABLE_V}")
    A[f"{a}.cpu4_ms"] = S(f"PE.T1.{w}.cpu4.ms", "{:.2f} ms", "measured",
                          f"four Cortex-A53 cores, OpenMP active waiting; {TABLE_V}")
    A[f"{a}.speedup"] = S(f"PE.T1.{w}.speedup_vs_cpu4", "{:.1f}×", "derived",
                          "time on four A53 cores divided by the time on Cereals")
    A[f"{a}.speedup1"] = S(f"PE.T1.{w}.speedup_vs_cpu1", "{:.1f}×", "derived",
                           "time on one A53 core divided by the time on Cereals")
A["fvit.speedup"] = S("PE.T1.fViT.speedup_vs_cpu4", "{:.2f}×", "derived",
                      "time on four A53 cores divided by the time on Cereals")
A["fvit.enc_ms"] = S("PE.T1.fViT_enc.array.ms", "{:.3f} ms", "measured",
                     f"Cereals, {IMAGE}; encoder interval only (tokens in, latent out)")
A.update({
    "pyrlk.array_ms": S("PYRLK.T5.array_stream.ms", "{:.3f} ms", "measured",
                        f"Cereals, {IMAGE}; one flow field per new frame, frames streaming; {TABLE_V}"),
    "pyrlk.pairs_ms": S("PYRLK.T5.array_pairs.ms", "{:.3f} ms", "measured",
                        f"Cereals, {IMAGE}; independent frame pairs (both frames uploaded)"),
    "pyrlk.kernel_ms": S("PYRLK.T5.kernel_ms", "{:.3f} ms", "measured",
                         f"Cereals, {IMAGE}; array kernels only, without transfers"),
    "pyrlk.cpu1_ms": S("PYRLK.T5.cpu1.ms", "{:.2f} ms", "measured",
                       f"one Cortex-A53 core, 1.333 GHz, -O3 NEON; {TABLE_V}"),
    "pyrlk.cpu4_ms": S("PYRLK.T5.cpu4.ms", "{:.2f} ms", "measured",
                       f"four Cortex-A53 cores, OpenMP active waiting; {TABLE_V}"),
    "pyrlk.speedup": S("PYRLK.T5.speedup_vs_cpu4", "{:.1f}×", "derived",
                       "time on four A53 cores divided by the time on Cereals"),
    "pyrlk.speedup1": S("PYRLK.T5.speedup_vs_cpu1", "{:.1f}×", "derived",
                        "time on one A53 core divided by the time on Cereals"),
    "dip.fps": D(lambda v: 1000 / v("PE.T1.DIP.array.ms"), ["PE.T1.DIP.array.ms"], "{:,.0f}", "derived",
                 "frames per second: 1 / time per frame"),
    "pyrlk.fields_per_s": D(lambda v: 1000 / v("PYRLK.T5.array_stream.ms"), ["PYRLK.T5.array_stream.ms"],
                            "{:,.0f}", "derived", "flow fields per second: 1 / time per field"),
    "pixelrnn.frame_us": D(lambda v: 1000 * v("PE.T1.PixelRNN.array.ms") / 16, ["PE.T1.PixelRNN.array.ms"],
                           "{:.0f} µs", "derived", "time per 16-frame sequence divided by 16"),
})

# ------------------------------------------------------------------------------------- prototype and models
A.update({
    "proto.clock": S("AUDIT.5_1.pl_clock", "{:.0f} MHz", "measured", f"array clock read on the board, {IMAGE}", 1e-6),
    "proto.a53_clock": S("AUDIT.5_1.a53_freq", "{:.3f} GHz", "measured", "Cortex-A53 clock read on the board", 1e-6),
    "model.counter_diff": D(lambda v: abs(v("IV_V.T3.fvit.board_counter_diff_pct")),
                            ["IV_V.T3.fvit.board_counter_diff_pct"], "{:.1f} %", "model",
                            "largest difference between the cycle-level model and the hardware activity counter"),
})

# ------------------------------------------------------------------------------------- workload properties
for a, w in _W.items():
    A[f"{a}.planes"] = S(f"PE.T5.{w}.allocated_planes", "{:,.0f}", "sim", "bit planes per PE reserved by the mapping, of 1,024")
    A[f"{a}.sensor_bytes"] = S(f"PE.T4.{w}.array.sensor_bytes", "{:,.0f} B", "sim", "sensor data per output, 8 bits per pixel and channel")
    A[f"{a}.result_bytes"] = S(f"PE.T4.{w}.array.result_min_bytes", "{:,.0f} B", "sim", "result per output in its minimal dense encoding")
A.update({
    "pyrlk.planes": S("PYRLK.T2.allocated_planes", "{:,.0f}", "sim", "bit planes per PE reserved by the mapping, of 1,024"),
    "pyrlk.sensor_bytes": S("PYRLK.T2.sensor_bytes.stream", "{:,.0f} B", "sim", "one new 144 × 144 frame per flow field"),
    "pyrlk.sensor_bytes_pairs": S("PYRLK.T2.sensor_bytes.pairs", "{:,.0f} B", "sim", "an independent pair of 144 × 144 frames"),
    "pyrlk.result_bytes": S("PYRLK.T2.result_bytes", "{:,.0f} B", "sim", "the 48 × 48 flow field"),
    "dip.sparse_bytes": S("AUDIT.D4.sparse_coord_bytes_mean", "{:.0f} B", "sim",
                          "mean bytes per frame if only feature positions (2 B each) were sent"),
    "dip.features_mean": S("AUDIT.D4.features_mean", "{:.0f}", "sim", "mean number of tracked features per frame"),
    "fvit.params": S("AUDIT.V5.fvit.encoder_parameters", "{:,.0f}", "sim", "int8 parameters of the six encoder blocks"),
    "fvit.bytes_in": S("PE.T5.fViT.input_bytes", "{:,.0f} B", "sim", "bytes moved into the array per encoder pass"),
    "fvit.bytes_out": S("PE.T5.fViT.output_bytes", "{:,.0f} B", "sim", "bytes moved out of the array per encoder pass"),
})

# ------------------------------------------------------------------------------------- area at 45 nm
for s, sid in (("6", "A3.S6"),):   # the earlier S = 6 study (memory vs parallelism); S = 8 removed 6 Nov 2026
    for p, m in ((1024, 64), (256, 256), (64, 1024)):
        A[f"area.s{s}.p{p}"] = S(f"AREA_V_A.{sid}P{p}M{m}.component_mm2", "{:.2f} mm²", "asic", AREA)
for s, sid in (("6", "A4.S6"),):
    for p, m in ((1024, 64), (256, 256), (64, 1024)):
        A[f"area.s{s}.sram.p{p}"] = S(f"AREA_V_A.{sid}P{p}M{m}.sram_share_pct", "{:.0f} %", "asic", "SRAM share of the component area")
A.update({
    "area.s6.growth": D(lambda v: v("AREA_V_A.A3.S6P1024M64.component_mm2") / v("AREA_V_A.A3.S6P64M1024.component_mm2"),
                        ["AREA_V_A.A3.S6P1024M64.component_mm2", "AREA_V_A.A3.S6P64M1024.component_mm2"],
                        "{:.2f}×", "asic", "area of 192 × 192 PEs × 64 bits over 48 × 48 PEs × 1,024 bits"),
    "mac.bitserial_cycles": S("AREA_V_A.A12.bitserial_signed_mac_cycles", "{:.0f}", "model", "cycles for one signed 8-bit multiply–accumulate on the bit-serial PEs"),
    "mac.bitserial_per_cycle": S("IV_V.T10.mac.bitserial_macs_per_cycle", "{:.1f}", "model", "int8 MACs per cycle of all 2,304 PEs, bit-serially"),
    "mac.gain": D(lambda v: 256 / v("IV_V.T10.mac.bitserial_macs_per_cycle"), ["IV_V.T10.mac.bitserial_macs_per_cycle"],
                  "{:.0f}×", "derived", "256 MAC lanes against bit-serial multiply–accumulate on all PEs"),
})

# ------------------------------------------------------------------------------------- SRAM macros (CACTI)
_CACTI = ("research/presentations/cereals_talk_25min/HANDOVER.md §4: CACTI through "
          "hardware/asic/mem/cereals_nangate45.cfg, NanGate45, 1,024 rows")
A.update({
    "cacti.bit8": F(0.60, "{:.2f} µm²", "asic", "area per stored bit, 1,024 × 8 macro", _CACTI),
    "cacti.bit16": F(0.49, "{:.2f} µm²", "asic", "area per stored bit, 1,024 × 16 macro", _CACTI),
    "cacti.bit36": F(0.50, "{:.2f} µm²", "asic", "area per stored bit, 1,024 × 36 macro", _CACTI),
    "cacti.bit72": F(0.46, "{:.2f} µm²", "asic", "area per stored bit, 1,024 × 72 macro", _CACTI),
    "cacti.macro36": F(18282, "{:,.0f} µm²", "asic", "one 1,024 × 36 macro: the memory of one 6 × 6 patch", _CACTI),
})

# ------------------------------------------------------------------------------------- peak rates (configuration arithmetic)
_PEAK = "peak rate: every PE or lane busy every cycle"
A.update({
    "peak.fpga.bit": F(2304 * 200e6 / 1e9, "{:.0f} G", "derived", f"2,304 PEs × 200 MHz; {_PEAK}"),
    "peak.fpga.add8": F(2304 * 200e6 / 8 / 1e9, "{:.0f} G", "derived", f"2,304 PEs × 200 MHz / 8 cycles; {_PEAK}"),
    "peak.fpga.mac": F(256 * 200e6 / 1e9, "{:.0f} G", "derived", f"256 int8 lanes × 200 MHz; {_PEAK}"),
    "peak.scamp5": F(65536 * 10e6 / 1e9, "{:.0f} G", "cited", "65,536 PEs × 10 MHz, one instruction per cycle (Carey et al., 2013)"),
})

# ------------------------------------------------------------------------------------- 192 × 192 study
_CFG = {"A": "64-bit", "B": "256-bit", "D": "1,024-bit"}
_NOT_FIT = {"k3_C6.A", "k5_C6.A", "C6.A", "C7.A"}  # no mapping fits; the page shows "n.f."
for row in ("k1_C2", "k3_C2", "k3_C4", "k3_C6", "k5_C2", "k5_C4", "k5_C6"):
    for c in "ABD":
        if f"{row}.{c}" in _NOT_FIT:
            continue
        A[f"r192.{row}.{c}"] = S(f"VC.r192.R1.{row}.{c}.layers_per_s_mm2", "{:,.0f}", "model", f"{R192}; {_CFG[c]} configuration")
for row in ("C4", "C5", "C6", "C7"):
    for c in "ABD":
        if f"{row}.{c}" in _NOT_FIT:
            continue
        A[f"r192.stack_{row}.{c}"] = S(f"VC.r192.R2.{row}.{c}.layers_per_s_mm2", "{:,.0f}", "model", f"{R192}; four layers; {_CFG[c]} configuration")
for row in ("E2", "E3", "E4"):
    for c in "ABD":
        A[f"r192.enc_{row}.{c}"] = S(f"VC.r192.R3.{row}.{c}.passes_per_s_mm2", "{:,.0f}", "model", f"{R192}; encoder passes; {_CFG[c]} configuration")
A.update({
    "r192.stack_C5.A.planes": S("VC.r192.R2.C5.A.planes_peak", "{:.0f}", "model", "peak bit planes per PE, 64-bit configuration"),
    "r192.k1_C2.D.planes": S("VC.r192.R1.k1_C2.D.planes_peak", "{:,.0f}", "model", "peak bit planes per PE, 1,024-bit configuration"),
    "r192.stack_C7.D.planes": S("VC.r192.R2.C7.D.planes_peak", "{:,.0f}", "model", "peak bit planes per PE, 1,024-bit configuration"),
    "r192.enc_E3.A.frames": S("VC.r192.R3.E3.A.frames", "{:.0f}", "model", "weight-pattern frames from the host"),
    "r192.enc_E4.A.frames": S("VC.r192.R3.E4.A.frames", "{:.0f}", "model", "weight-pattern frames from the host"),
    "r192.enc_E4.B.frames": S("VC.r192.R3.E4.B.frames", "{:.0f}", "model", "weight-pattern frames from the host"),
})

# ------------------------------------------------------------------------------------- where the time goes
_P = {"dip": "DIP", "pixelrnn": "PixelRNN", "gbp": "GBPDFF", "fvit": "fViT"}
for a, w in _P.items():
    A[f"{a}.active"] = S(f"PE.T2.{w}.active_fraction_of_measured", "{:.0f} %", "model", f"share of the measured time in which at least one PE is busy; {PROFILE}")
    A[f"{a}.arith"] = S(f"PE.T2.{w}.type1_arithmetic.share_of_fabric", "{:.0f} %", "model", f"Type-1 arithmetic share of the active time; {PROFILE}")
    A[f"{a}.movement"] = S(f"PE.T2.{w}.data_movement.share_of_fabric", "{:.0f} %", "model", f"NEWS shifts and copies, share of the active time; {PROFILE}")
    A[f"{a}.control"] = S(f"PE.T2.{w}.control.share_of_fabric", "{:.0f} %", "model",
                          f"loop words, fetch and resource stalls, launch and completion, share of the active time; {PROFILE}")
    A[f"{a}.type2"] = S(f"PE.T2.{w}.type2.share_of_fabric", "{:.0f} %", "model", f"Type-2 MAC-lane share of the active time; {PROFILE}")
    A[f"{a}.coverage"] = S(f"PE.T2.{w}.coverage_alu_logic", "{:.0f} %", "model", "share of possible Type-1 arithmetic and logic writes that the predicate enables")
    for k, label in (("dma_and_waiting", "transfers and waiting"), ("host_computation", "host computation"), ("launch_overhead", "kernel launches")):
        A[f"{a}.idle.{k.split('_')[0]}"] = S(f"PE.T2.{w}.idle.{k}_ms_traced", "{:.3f} ms", "measured", f"array idle, host doing {label} (traced runs)")
A.update({
    "pyrlk.active": S("PYRLK.T5.array_busy_share", "{:.0f} %", "model", f"share of the measured time in which at least one PE is busy; {PROFILE}"),
    "pyrlk.arith": S("PYRLK.T2.class.type1_arithmetic", "{:.0f} %", "model", f"Type-1 arithmetic share of the active time; {PROFILE}"),
    "pyrlk.movement": S("PYRLK.T2.class.data_movement", "{:.0f} %", "model", f"NEWS shifts and copies, share of the active time; {PROFILE}"),
    "pyrlk.control": S("PYRLK.T2.class.control", "{:.0f} %", "model", f"loop words, fetch and resource stalls, launch and completion; {PROFILE}"),
    "pyrlk.coverage": S("PYRLK.T2.predicate_coverage", "{:.0f} %", "model", "share of possible Type-1 writes that the predicate enables"),
    "fvit.arith_total": D(lambda v: v("PE.T2.fViT.type1_arithmetic.share_of_fabric") + v("PE.T2.fViT.type2.share_of_fabric"),
                          ["PE.T2.fViT.type1_arithmetic.share_of_fabric", "PE.T2.fViT.type2.share_of_fabric"],
                          "{:.0f} %", "model", f"Type-1 plus Type-2 arithmetic share of the active time; {PROFILE}"),
    "cf.dip.three_addr": S("PE.T3.DIP.three_address_isa_only.active_saving_pct", "{:.0f} %", "model",
                           "active time saved by a three-address instruction form (counterfactual)"),
    "cf.gbp.three_addr": S("PE.T3.GBPDFF.three_address_isa_only.active_saving_pct", "{:.0f} %", "model",
                           "active time saved by a three-address instruction form (counterfactual)"),
    "cf.fvit.mac": S("PE.T3.fViT.faster_mac_lanes_upper_bound.total_saving_pct_ub", "{:.0f} %", "model",
                     "upper bound on the time saved by infinitely fast MAC lanes (counterfactual)"),
    "cf.dip.vr": S("PE.T3.DIP.virtual_region_boundaries.active_saving_pct", "{:.0f} %", "model",
                   "active time saved if virtual-region seams cost nothing (counterfactual)"),
    "cf.gbp.vr": S("PE.T3.GBPDFF.virtual_region_boundaries.active_saving_pct", "{:.0f} %", "model",
                   "active time saved if virtual-region seams cost nothing (counterfactual)"),
    "cf.pixelrnn.vr": S("PE.T3.PixelRNN.virtual_region_boundaries.active_saving_pct", "{:.0f} %", "model",
                        "active time saved if virtual-region seams cost nothing (counterfactual)"),
    "cf.dip.sparse": S("PE.T3.DIP.sparse_readout.total_saving_pct_ub", "{:.1f} %", "model",
                       "upper bound on the time saved by reading out only the feature positions (counterfactual)"),
})

# ------------------------------------------------------------------------------------- energy
A.update({
    "e.stack": S("PE.T4.board.interface.e_stack.nominal", "{:.0f} pJ/B", "cited", f"{IFACE} (Feng et al., 2023)"),
    "e.mipi": S("PE.T4.board.interface.e_MIPI.nominal", "{:.0f} pJ/B", "cited", f"{IFACE} (Feng et al., 2023)"),
    "e.dramw": S("PE.T4.board.interface.e_DRAMw.nominal", "{:.0f} pJ/B", "cited", f"{IFACE}"),
})
_E = {"dip": "DIP", "pixelrnn": "PixelRNN", "gbp": "GBPDFF", "fvit": "fViT"}


def _ratio(w: str):
    def f(v):
        # all terms in mJ in the store
        e_s = v(f"PE.T4.{w}.array.sensor_over_stack") + v(f"PE.T4.{w}.array.energy_above_B1") \
            + v(f"PE.T4.{w}.array.result_over_MIPI_DRAMw.min")
        e_c = v(f"PE.T4.{w}.cpu.sensor_over_MIPI") + v(f"PE.T4.{w}.cpu.sensor_DRAM_write") \
            + v(f"PE.T4.{w}.cpu1.energy_above_B1")
        return e_c / e_s
    return f


for a, w in _E.items():
    A[f"{a}.e_array"] = S(f"PE.T4.{w}.array.energy_above_B1", "{:.3g} mJ", "measured", f"E_A, Cereals; {ENERGY}")
    A[f"{a}.e_cpu"] = S(f"PE.T4.{w}.cpu1.energy_above_B1", "{:.3g} mJ", "measured", f"E_CPU, one Cortex-A53 core; {ENERGY}")
    A[f"{a}.e_in3d"] = S(f"PE.T4.{w}.array.sensor_over_stack", "{:.2f} µJ", "derived", f"sensor bytes over the stacked link; {IFACE}", 1000)
    A[f"{a}.e_outL"] = S(f"PE.T4.{w}.array.result_over_MIPI_DRAMw.min", "{:.2f} µJ", "derived", f"result bytes over MIPI and into DRAM; {IFACE}", 1000)
    A[f"{a}.e_inL"] = D(lambda v, w=w: 1000 * (v(f"PE.T4.{w}.cpu.sensor_over_MIPI") + v(f"PE.T4.{w}.cpu.sensor_DRAM_write")),
                        [f"PE.T4.{w}.cpu.sensor_over_MIPI", f"PE.T4.{w}.cpu.sensor_DRAM_write"],
                        "{:.1f} µJ", "derived", f"sensor bytes over MIPI and into DRAM; {IFACE}")
    A[f"{a}.e_ratio"] = D(_ratio(w), [f"PE.T4.{w}.array.energy_above_B1", f"PE.T4.{w}.cpu1.energy_above_B1"],
                          "{:.3g}×", "derived", "E_C / E_S: energy of the CPU path over the sensor path per output")
for a, w in (("dip", "DIP"), ("pixelrnn", "PixelRNN"), ("gbp", "GBPDFF")):
    A[f"{a}.e_static_ratio"] = D(lambda v, w=w: v(f"PE.T4.{w}.cpu4.energy_above_B1") / v(f"PE.T4.{w}.array.energy_above_B0"),
                                 [f"PE.T4.{w}.cpu4.energy_above_B1", f"PE.T4.{w}.array.energy_above_B0"],
                                 "{:.1f}×", "derived", "four cores at their maximum rate over Cereals at its maximum rate, static power included")


def _pyrlk_iface(v, which):
    n_in, n_out = v("PYRLK.T2.sensor_bytes.stream"), v("PYRLK.T2.result_bytes")
    e3d, emipi, edram = (v("PE.T4.board.interface.e_stack.nominal"), v("PE.T4.board.interface.e_MIPI.nominal"),
                         v("PE.T4.board.interface.e_DRAMw.nominal"))
    return {"in3d": n_in * e3d, "outL": n_out * (emipi + edram), "inL": n_in * (emipi + edram)}[which] / 1e6


_PI = ["PYRLK.T2.sensor_bytes.stream", "PYRLK.T2.result_bytes", "PE.T4.board.interface.e_stack.nominal",
       "PE.T4.board.interface.e_MIPI.nominal", "PE.T4.board.interface.e_DRAMw.nominal"]
A.update({
    "pyrlk.e_array": S("PYRLK.T5.energy_above_B1.stream", "{:.3g} mJ", "measured", f"E_A, Cereals; {ENERGY}"),
    "pyrlk.e_cpu": S("PYRLK.T5.energy_above_B1.cpu1", "{:.3g} mJ", "measured", f"E_CPU, one Cortex-A53 core; {ENERGY}"),
    "pyrlk.e_in3d": D(lambda v: _pyrlk_iface(v, "in3d"), _PI, "{:.2f} µJ", "derived", f"sensor bytes over the stacked link; {IFACE}"),
    "pyrlk.e_outL": D(lambda v: _pyrlk_iface(v, "outL"), _PI, "{:.2f} µJ", "derived", f"result bytes over MIPI and into DRAM; {IFACE}"),
    "pyrlk.e_inL": D(lambda v: _pyrlk_iface(v, "inL"), _PI, "{:.1f} µJ", "derived", f"sensor bytes over MIPI and into DRAM; {IFACE}"),
    "pyrlk.e_ratio": D(lambda v: (_pyrlk_iface(v, "inL") / 1000 + v("PYRLK.T5.energy_above_B1.cpu1"))
                       / (_pyrlk_iface(v, "in3d") / 1000 + v("PYRLK.T5.energy_above_B1.stream") + _pyrlk_iface(v, "outL") / 1000),
                       _PI + ["PYRLK.T5.energy_above_B1.stream", "PYRLK.T5.energy_above_B1.cpu1"],
                       "{:.3g}×", "derived", "E_C / E_S: energy of the CPU path over the sensor path per output"),
})


# ------------------------------------------------------------------------------------- requested by workload pages
A.update({
    "gbp.three_addr_pct": S("PE.T3.GBPDFF.three_address_isa_only.active_saving_pct", "{:.0f} %", "model",
                            "active time saved by a three-address instruction form (counterfactual)"),
    "gbp.launches": S("PE.T2.GBPDFF.launches", "{:,.0f}", "model", "kernel launches per depth map"),
    "fvit.launches": S("AUDIT.S4.fViT.trace.kernel_launches", "{:,.0f}", "sim", "kernel launches per encoder pass, as pushed on the board"),
    "fvit.live_peak": S("PE.T5.fViT.live_peak", "{:,.0f}", "sim", "peak number of live bit planes per PE"),
    "fvit.mac_saving_pct": S("PE.T3.fViT.faster_mac_lanes_upper_bound.total_saving_pct_ub", "{:.0f} %", "model",
                             "upper bound on the time saved by infinitely fast MAC lanes (counterfactual)"),
    "fvit.softmax_saving_pct": F(100 * (1 - 10.849 / 19.050), "{:.0f} %", "measured",
                                 "time per pass saved by moving the softmax from the host into the array "
                                 "(19.050 ms to 10.849 ms, before the later stages)",
                                 "results/fvit_fabric/PROGRESS.md, Stage 1"),
    "pixelrnn.latent_bytes": F(4096 * 7 / 8, "{:,.0f} B", "sim",
                               "the encoder's output: 4,096 signed 7-bit values (the prototype currently ships one byte each)",
                               "examples/pixelrnn/MAPPING.md: 64 x 64 output, signed 7-bit"),
    "pixelrnn.reduction": D(lambda v: v("PE.T4.PixelRNN.array.sensor_bytes") / (4096 * 7 / 8), ["PE.T4.PixelRNN.array.sensor_bytes"],
                            "{:.0f}×", "derived", "sensor bytes per sequence over the size of the latent"),
    "pixelrnn.classifier_ms": S("AUDIT.P6.pixelrnn.classifier_ms", "{:.2f} ms", "measured",
                                "the classifier (decoder) on the host, per 16-frame sequence"),
    "pyrlk.planes_192": S("PYRLK.T2.planes_192", "{:,.0f}", "model", "planes per PE the same mapping would need at 192 × 192 (16 pixels per PE)"),
})


# ------------------------------------------------------------------------------------- time to decision (overview figure)
# The pipeline figure of the overview (docs/includes/widgets/pipeline.html, drawn by docs/js/cereals-widgets.js; both
# generated by tools/docs/build_explainer.py from research/presentations/cereals_explainer/explainer.src.html) compares
# two camera pipelines. A model built from measurements and counted cycles, not an end-to-end measurement:
#
#   conventional: the raw frames cross the off-chip link, the four Arm cores of the KV260 run the encoder (PixelRNN) or
#                 the whole tracker (DIP), then one Arm core runs the decoder;
#   in-sensor:    the sensor's array runs the encoder or the tracker, only its result crosses the link, then the same
#                 decoder on one Arm core.
#
# Pixel digitisation (the ADC) is common to both pipelines and left out of both. The in-sensor side also leaves out the
# FPGA prototype's input path, which a sensor that writes its pixels into the array would not have: the CPU pack, the
# input DMA and the array's input loads (LDG). Its array time is the counted array cycles of the measured program
# without the LDGs, at 375 MHz: a 45 nm projection (or at the prototype's 200 MHz, the figure's other setting).
#
# Two times per pipeline:
#   input:    the processor chip has what the decoder needs: the frames encoded (conventional) or the latent arrived
#             (in-sensor). For DIP, which has no decoder, this is the output: the feature positions on the processor;
#   decision: input + the decoder (PixelRNN only).
#
# DIP is shown only at 240 x 240, the size of its measured mapping (ttd_model can scale it, but no mapping exists
# at other sizes, so the figure does not). PixelRNN at larger images (16 frames of N x N): CPU times and bytes scale with the
# pixels, (N/N0)^2, from the measured size N0 (64 for PixelRNN, 240 for DIP); cache effects could only lengthen the
# CPU's times (research/paper/pixelrnn_scaling_20261015), so this is the CPU's best case. Two arrays in the sensor:
#   proto:   (the default) the prototype's 60 x 60 = 3,600 PEs, the parallelism that was measured; every instruction
#            repeats once per pixel held, so the counted cycles scale with the pixels per PE relative to the measured
#            program, max(1, (N / N0)^2): x 1 for DIP at 240 and PixelRNN at 64, x 64 for PixelRNN at 512;
#   grow:    the array grows with the sensor at the measured program's pixels per PE (60 N / N0 PEs per side, 480 x 480
#            at 512); the counted cycles are kept. An explicitly labelled option, not the default.
# (An earlier default, a 96 x 96 array, gave the sensor 2.56 times the prototype's PEs; it was dropped on 25 Oct 2026.)
# The model scales time only; it does not re-map the program or check that it fits the PE memory at more pixels per PE.
#
# Every measured or counted input is one entry of TTD with its provenance. The final Cereals v1 re-measurement may
# move them by a few per cent: change the value here, run this script and tools/docs/build_explainer.py, and every
# page, table and hover text follows. The decoder is one input too (TTD_DECODER_MS, below).


@dataclass
class Inp:
    value: float
    fmt: str
    kind: str
    context: str
    source: str


_LV1 = "Cereals v1 image (cereals_lv1_200mhz): 60 × 60 PEs at 200 MHz on the KV260"
# The final Cereals v1 board session. Not yet imported into this repository (it will become
# research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/); until then, the fork path.
_LV1_FINAL = "research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md"
_PRNN_SW = "software/pixelrnn/cereals/README.md §3 (fork cereals-single-bram-fork, 5874f933)"
_DIP_SW = "software/dip/cereals/README.md, 'Kernels of one frame' (fork cereals-single-bram-fork, 5874f933)"
_WIN = "median of 5 × 30 s windows of a continuous stream"
TTD: dict[str, Inp] = {
    # PixelRNN: 16 frames of 64 x 64 -> a 64 x 64 latent of signed 7-bit values
    "prnn.n0": Inp(64, "{:.0f}", "derived", "PixelRNN's measured image side", "software/pixelrnn/README.md"),
    "prnn.raw_bytes": Inp(16 * 64 * 64, "{:,.0f} B", "derived", "16 frames of 64 × 64 pixels, 8 bits each",
                          "configuration arithmetic"),
    "prnn.latent_bytes": Inp(4096 * 7 / 8, "{:,.0f} B", "derived",
                             "the encoder's output: 4,096 signed 7-bit values (the prototype ships one byte each)",
                             "examples/pixelrnn/MAPPING.md: 64 x 64 output, signed 7-bit"),
    "prnn.ll_meas_ms": Inp(0.3108, "{:.3f} ms", "measured",
                           f"PixelRNN encoder on Cereals, 16 frames in DRAM to the 64 × 64 output in DRAM, {_WIN}; "
                           f"includes the CPU sign-pack and the input DMA, which a sensor would not need; every output checked; {_LV1}",
                           f"{_LV1_FINAL}, Cereals table"),
    "prnn.cpu4_ms": Inp(0.4822, "{:.3f} ms", "measured",
                        f"PixelRNN encoder on four Cortex-A53 cores (pixelrnn-opt-q-encoder, 128-bit bit-sliced, "
                        f"OMP_WAIT_POLICY=ACTIVE, PL empty), 16 frames of 64 × 64 in RAM to the output in RAM, {_WIN}",
                        f"{_LV1_FINAL}, A53 table"),
    "prnn.cycles": Inp(46628, "{:,.0f}", "model",
                       "counted array cycles per PixelRNN output, 178 launches (timing.py, RTL-calibrated "
                       "per-instruction costs, execute to READY, without launch-to-launch seams)", _PRNN_SW),
    "prnn.cycles_ldg": Inp(792, "{:,.0f}", "model",
                           "of which the eight input loads (LDG), which a sensor writing its pixels into the array "
                           "would not run; the output STG stays in", _PRNN_SW),
    # DIP, setting S10: one 240 x 240 frame -> the feature positions
    "dip.n0": Inp(240, "{:.0f}", "derived", "DIP's measured image side (setting S10)", "software/dip/README.md"),
    "dip.ll_meas_ms": Inp(0.2341, "{:.4f} ms", "measured",
                          f"DIP S10 on Cereals, one 240 × 240 frame to the feature plane in host memory, {_WIN}; "
                          f"the interval carries the next frame's input DMA and the host decode of the records; {_LV1}",
                          f"{_LV1_FINAL}, Cereals table"),
    "dip.cpu4_ms": Inp(1.4816, "{:.3f} ms", "measured",
                       f"DIP S10 on four Cortex-A53 cores (dip-s10, OMP_WAIT_POLICY=ACTIVE, PL empty), one 240 × 240 "
                       f"frame in RAM to the feature plane in RAM, {_WIN}", f"{_LV1_FINAL}, A53 table"),
    "dip.cycles": Inp(38870, "{:,.0f}", "model",
                      "counted array cycles per DIP frame, 65 launches (host-simulator cost model, iob60 "
                      "configuration)", _DIP_SW),
    "dip.cycles_input": Inp(1584, "{:,.0f}", "model",
                            "of which the 16 input loads (k_ldg), which a sensor writing its pixels into the array "
                            "would not run; the feature readback (k_stg_f) stays in", _DIP_SW),
    "dip.out_bytes": Inp(1663, "{:,.0f} B", "sim",
                         "feature positions per frame as they leave the array: one 32-bit record per PE holding a "
                         "feature, a terminator and padding to 16 B; mean over the 834-frame drone_240 clip "
                         "(at most 28,832 B)", _DIP_SW + ", 'The sparse readback'"),
    # clocks and arrays
    "clock_45nm_mhz": Inp(375, "{:.0f} MHz", "asic",
                          "45 nm projection clock: the routed Cereals v1 chip (a2k, NanGate45, typical corner) "
                          "meets 375 MHz with +0.180 ns setup and +0.003 ns hold slack on extracted parasitics",
                          "hardware/asic/cereals_v1_lp45/REPORT.md"),
    "clock_fpga_mhz": Inp(200, "{:.0f} MHz", "measured", f"array clock of the prototype; {_LV1}", _LV1_FINAL),
    "proto_side": Inp(60, "{:.0f}", "derived", "PEs per side of the Cereals v1 array, and of the array assumed in "
                      "the sensor by default (the same 3,600 PEs)", _LV1_FINAL),
    "link_gbps": Inp(2.5, "{:.1f} Gb/s", "derived", "default link: one MIPI D-PHY lane at 2.5 Gb/s",
                     "model assumption"),
}
for _k, _i in TTD.items():
    A[f"ttd.in.{_k}"] = F(_i.value, _i.fmt, _i.kind, _i.context, _i.source)

# The decoder (PixelRNN's classifier) runs on one Arm core in both pipelines: the fast decoder, bit-identical to the
# reference classifier (check.txt: 109 bundle sequences and 7,400 random latents, 0 differences), measured on the
# KV260 at each size. One thread is its fastest configuration (four threads are slower), so the figure uses it.
# A new measurement goes here: TTD_DECODER_MS[n] in ms per image side n, with its provenance in TTD_DECODER_SOURCE.
import csv as _csv
_DEC_FAST = ROOT / "research" / "paper" / "pixelrnn_decoder_fast_20261025" / "results.csv"
_dfast = {(r["kernel"], int(r["n"]), int(r["threads"])): float(r["median_ms"]) for r in _csv.DictReader(_DEC_FAST.open())}
TTD_SIZES = (64, 128, 256, 512)
TTD_DECODER_MS: dict[int, float] = {n: _dfast[("fast", n, 1)] for n in TTD_SIZES}
TTD_DECODER_REF_MS: dict[int, tuple[float, float]] = {n: (_dfast[("reference", n, 1)], _dfast[("reference", n, 4)])
                                                      for n in TTD_SIZES}   # the reference decoder, 1 and 4 threads
TTD_DECODER_SOURCE = ("measured on the KV260: the fast decoder on one A53 core, bit-identical to the reference, median "
                      "(research/paper/pixelrnn_decoder_fast_20261025/results.csv)")
# the earlier four-thread speed-ups of the reference decoder (kept as data)
_DEC4 = ROOT / "research" / "paper" / "pixelrnn_scaling_20261015" / "decoder4" / "results.csv"
_d4 = {(int(r["n"]), int(r["threads"])): float(r["median_ms"]) for r in _csv.DictReader(_DEC4.open())}
DEC4_SPEEDUP = {n: _d4[(n, 1)] / _d4[(n, 4)] for n in TTD_SIZES}
TTD_SRC = ["AUDIT.P6.pixelrnn.classifier_ms"]


def ttd_decoder_ms(v, n: int) -> float:
    return TTD_DECODER_MS[n]


def ttd_model(v, work: str, n: int, gbps: float | None = None, array: str = "proto", clock: str = "45nm") -> dict:
    """Both pipelines of one workload at N x N: every segment in ms, the two metrics, the sustained rates.
    The page script (PIPE.model in explainer.src.html) implements the same formulas."""
    t = {k: i.value for k, i in TTD.items()}
    gbps = t["link_gbps"] if gbps is None else gbps
    w = "prnn" if work == "pixelrnn" else "dip"
    n0 = t[f"{w}.n0"]
    k = (n / n0) ** 2
    link = lambda b: b * 8 / (gbps * 1e9) * 1e3
    f_hz = (t["clock_45nm_mhz"] if clock == "45nm" else t["clock_fpga_mhz"]) * 1e6
    net = t["prnn.cycles"] - t["prnn.cycles_ldg"] if w == "prnn" else t["dip.cycles"] - t["dip.cycles_input"]
    if array not in ("proto", "grow"):
        raise ValueError(f"unknown array {array!r}")
    ppe = max(1.0, (n / n0) ** 2) if array == "proto" else 1.0
    arr = net / f_hz * 1e3 * ppe
    if w == "prnn":
        raw, out, cpu = t["prnn.raw_bytes"] * k, t["prnn.latent_bytes"] * k, t["prnn.cpu4_ms"] * k
        dec = ttd_decoder_ms(v, n)
    else:
        raw, out, cpu, dec = n * n, t["dip.out_bytes"] * k, t["dip.cpu4_ms"] * k, 0.0
    conv_in, ll_in = link(raw) + cpu, arr + link(out)
    conv_dec, ll_dec = conv_in + dec, ll_in + dec
    # sustained rate, stages overlapped (a pipeline bound, not a measurement): the slowest stage sets the period.
    # The conventional encoder uses all four cores, so the one-core decoder runs between encoder passes: the cores'
    # period is encoder + decoder. In the sensor pipeline the decoder alone occupies one core.
    conv_stages = {"link": link(raw), "cores": cpu + dec}
    ll_stages = {"array": arr, "link": link(out), **({"cores": dec} if dec else {})}
    conv_lim, ll_lim = max(conv_stages, key=conv_stages.get), max(ll_stages, key=ll_stages.get)
    return {"link_raw": link(raw), "cpu": cpu, "arr": arr, "link_out": link(out), "dec": dec,
            "conv_in": conv_in, "ll_in": ll_in, "in_x": conv_in / ll_in,
            "conv_ms": conv_dec, "ll_ms": ll_dec, "speedup": conv_dec / ll_dec,
            "dec_cap": conv_dec / (link(out) + dec) if dec else float("nan"),
            "conv_rate": 1000 / conv_stages[conv_lim], "ll_rate": 1000 / ll_stages[ll_lim],
            "conv_limit": conv_lim, "ll_limit": ll_lim, "ppe": ppe}


_TTD_NOTE = ("model: readout and ADC excluded from both pipelines; the in-sensor array has the prototype's 3,600 PEs "
             "(60 × 60) and its time is the counted cycles without the input loads at 375 MHz (45 nm projection), × the "
             "pixels per PE relative to the measured program, max(1, (N / N0)²); CPU times and bytes scaled with the "
             "pixels from the measured size; the same fast decoder on one Arm core in both; 2.5 Gb/s link")
_TTD_KEYS = (("conv_in", "{:,.3f} ms", "conventional pipeline: the processor has the encoded frames (raw frames over the "
              "link + encoder on four Arm cores)"),
             ("ll_in", "{:,.3f} ms", "in-sensor pipeline: the processor has the latent (encoder in the sensor's array + "
              "latent over the link)"),
             ("in_x", "{:.1f}×", "how much sooner the processor has what the decoder needs"),
             ("conv_ms", "{:,.3f} ms", "conventional pipeline: decision (input + decoder on one Arm core)"),
             ("ll_ms", "{:,.3f} ms", "in-sensor pipeline: decision (input + the same decoder)"),
             ("speedup", "{:.1f}×", "how much sooner the in-sensor pipeline decides"),
             ("dec_cap", "{:.1f}×", "upper limit of the decision ratio: an in-sensor encoder taking no time, the "
              "latent over the link and the same decoder"),
             ("arr", "{:,.3f} ms", "the encoder in the sensor's array of 60 × 60 PEs, the prototype's (counted "
              "cycles × pixels per PE relative to the measured program, 45 nm projection)"),
             ("dec", "{:,.3f} ms", "the decoder on one Arm core (fast, bit-identical to the reference), the same in both pipelines"),
             ("conv_rate", "{:,.0f}", "highest sustained rate of the conventional pipeline, 16-frame sequences per "
              "second, stages overlapped"),
             ("ll_rate", "{:,.0f}", "highest sustained rate of the in-sensor pipeline, 16-frame sequences per second, "
              "stages overlapped"))
for _n in TTD_SIZES:
    for key, fmt, ctx in _TTD_KEYS:
        A[f"pixelrnn.n{_n}.{key}"] = D(lambda v, n=_n, k=key: ttd_model(v, "pixelrnn", n)[k], TTD_SRC, fmt, "model",
                                       f"{ctx}, {_n} × {_n}; {_TTD_NOTE}")
    A[f"pixelrnn.n{_n}.speedup_fpga"] = D(lambda v, n=_n: ttd_model(v, "pixelrnn", n, clock="fpga")["speedup"], TTD_SRC,
                                          "{:.1f}×", "model", f"decision ratio with the array at the prototype's 200 MHz, "
                                          f"{_n} × {_n}")
    A[f"pixelrnn.n{_n}.in_x_fpga"] = D(lambda v, n=_n: ttd_model(v, "pixelrnn", n, clock="fpga")["in_x"], TTD_SRC,
                                       "{:.1f}×", "model", f"input ratio with the array at the prototype's 200 MHz, "
                                       f"{_n} × {_n}")
    A[f"pixelrnn.n{_n}.grow_speedup"] = D(lambda v, n=_n: ttd_model(v, "pixelrnn", n, array="grow")["speedup"], TTD_SRC,
                                          "{:.1f}×", "model", f"decision ratio with an array that grows with the sensor, "
                                          f"{_n} × {_n}")
for _n in (240,):  # DIP only at its measured mapping; no mapping exists at other sizes
    for key, fmt, ctx in (("conv_in", "{:,.3f} ms", "conventional pipeline: the processor has the feature positions "
                           "(raw frame over the link + the tracker on four Arm cores)"),
                          ("ll_in", "{:,.3f} ms", "in-sensor pipeline: the processor has the feature positions "
                           "(tracker in the sensor's array + positions over the link)"),
                          ("in_x", "{:.1f}×", "how much sooner the processor has the feature positions"),
                          ("arr", "{:,.3f} ms", "the tracker in the sensor's array of 60 × 60 PEs, the prototype's "
                           "(counted cycles, 45 nm projection)")):
        A[f"dip.n{_n}.{key}"] = D(lambda v, n=_n, k=key: ttd_model(v, "dip", n)[k], TTD_SRC, fmt, "model",
                                  f"DIP S10, {ctx}, {_n} × {_n}; {_TTD_NOTE}")
A["dip.n240.in_x_fpga"] = D(lambda v: ttd_model(v, "dip", 240, clock="fpga")["in_x"], TTD_SRC, "{:.1f}×", "model",
                            "DIP S10 at 240 × 240: input ratio with the array at the prototype's 200 MHz")
A["pixelrnn.ll_net_us"] = F((TTD["prnn.cycles"].value - TTD["prnn.cycles_ldg"].value) / TTD["clock_45nm_mhz"].value,
                            "{:.0f} µs", "asic", "PixelRNN's counted array cycles without the input loads at 375 MHz "
                            "(45 nm projection)", _PRNN_SW)
A["dip.ll_net_us"] = F((TTD["dip.cycles"].value - TTD["dip.cycles_input"].value) / TTD["clock_45nm_mhz"].value,
                       "{:.0f} µs", "asic", "DIP's counted array cycles without the input loads at 375 MHz "
                       "(45 nm projection)", _DIP_SW)
A["pixelrnn.lv1_speedup"] = F(TTD["prnn.cpu4_ms"].value / TTD["prnn.ll_meas_ms"].value, "{:.2f}×", "derived",
                              "PixelRNN encoder: four A53 cores over Cereals v1, both measured on the KV260",
                              f"{_LV1_FINAL}")
A["dip.lv1_speedup"] = F(TTD["dip.cpu4_ms"].value / TTD["dip.ll_meas_ms"].value, "{:.1f}×", "derived",
                         "DIP S10 at 240 × 240: four A53 cores over Cereals v1, both measured on the KV260", _LV1_FINAL)
for _n in TTD_SIZES:
    A[f"pixelrnn.n{_n}.dec4_speedup"] = F(DEC4_SPEEDUP[_n], "{:.2f}×", "measured", f"four-thread decoder speed-up, {_n} × {_n}",
                                          "research/paper/pixelrnn_scaling_20261015/decoder4/results.csv")
    A[f"pixelrnn.n{_n}.dec_ms"] = F(TTD_DECODER_MS[_n], "{:,.4f} ms", "measured",
                                    f"the decoder on one Arm core, {_n} × {_n} latent", TTD_DECODER_SOURCE)
    A[f"pixelrnn.n{_n}.dec_ref1_ms"] = F(TTD_DECODER_REF_MS[_n][0], "{:,.3f} ms", "measured",
                                         f"the reference decoder on one Arm core, {_n} × {_n} latent",
                                         "research/paper/pixelrnn_decoder_fast_20261025/results.csv")
    A[f"pixelrnn.n{_n}.dec_ref4_ms"] = F(TTD_DECODER_REF_MS[_n][1], "{:,.3f} ms", "measured",
                                         f"the reference decoder on four Arm cores, {_n} × {_n} latent",
                                         "research/paper/pixelrnn_decoder_fast_20261025/results.csv")
A["pixelrnn.dec4_speedup"] = F(DEC4_SPEEDUP[64], "{:.1f}×", "measured", "four-thread decoder speed-up, 64 × 64",
                               "research/paper/pixelrnn_scaling_20261015/decoder4/results.csv")
A["pixelrnn.a60.area"] = F(17.976 - 2.3936 - 4.1837, "{:.1f} mm²", "asic",
                           "placed cell and macro area at 45 nm of 60 × 60 PEs: the routed Cereals v1 chip a2k "
                           "(17.98 mm² die)", "hardware/asic/cereals_v1_lp45/REPORT.md")
A["pixelrnn.n512.area"] = F((480 * 480 / 3600) * (17.976 - 2.3936 - 4.1837), "{:.0f} mm²", "asic",
                            "cell and macro area at 45 nm of 480 × 480 PEs (the 60 × 60 prototype's pixels per PE at "
                            "512 × 512), scaled by PE count from the routed 60 × 60 chip a2k, io_store and buffers included",
                            "hardware/asic/cereals_v1_lp45/REPORT.md")
A["pixelrnn.state_bits"] = S("IV_V.T6.s.pixelrnn", "{:.1f} bits", "sim",
                             "PixelRNN state carried from one frame to the next, per pixel (hidden state and mosaic)")
A["pixelrnn.n512.state_bits_proto"] = D(lambda v: v("IV_V.T6.s.pixelrnn") * 512 * 512 / 3600, ["IV_V.T6.s.pixelrnn"],
                                        "{:.0f} bits", "derived",
                                        "state carried between frames per PE, 512 × 512 on the prototype's 60 × 60 PEs")
A["pixelrnn.n512.ppe_proto"] = F(512 * 512 / 3600, "{:.0f}", "derived",
                                 "pixels per PE at 512 × 512 on the prototype's 3,600 PEs", "configuration arithmetic")

# Board check of the CPU side (research/paper/pixelrnn_scaling_20261015): the superseded int16 encoder and the decoder
# measured at each size. Only the decoder enters the figure; the encoder rows record how that baseline grew.
PRNN_RUN = ROOT / "research" / "paper" / "pixelrnn_scaling_20261015" / "results.csv"
if PRNN_RUN.exists():
    _rows = {(r["kernel"], int(r["n"])): float(r["median_ms"]) for r in _csv.DictReader(PRNN_RUN.open())}
    for _n in TTD_SIZES:
        A[f"pixelrnn.n{_n}.cpu_enc_meas"] = F(_rows[("encoder", _n)], "{:,.1f} ms", "measured",
                                              f"superseded int16 PixelRNN encoder (examples/baselines) on four A53 "
                                              f"cores, 16 frames of {_n} × {_n}, median; not the figure's baseline",
                                              "research/paper/pixelrnn_scaling_20261015/results.csv")
        A[f"pixelrnn.n{_n}.cpu_dec_meas"] = F(_rows[("decoder", _n)], "{:,.1f} ms", "measured",
                                              f"PixelRNN decoder on one A53 core, {_n} × {_n} latent, median",
                                              "research/paper/pixelrnn_scaling_20261015/results.csv")
    A["pixelrnn.n512.cpu_enc_growth"] = F(_rows[("encoder", 512)] / _rows[("encoder", 64)], "{:.0f}×", "measured",
                                          "measured growth of the superseded int16 CPU encoder's time from 64 × 64 to "
                                          "512 × 512 (64 times the pixels)",
                                          "research/paper/pixelrnn_scaling_20261015/results.csv")

# ------------------------------------------------------------------------------------- Cereals v1: the reported numbers
# The final board session of the Cereals v1 evaluation (25 Oct 2026), the numbers the site reports. Every value is read
# from the session's final.json (research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/), and every ratio
# is recomputed here from those raw values; tests/docs checks nothing by hand. Cereals: image cereals_lv1_200mhz,
# 60 × 60 PEs, array at 200 MHz (memory 400 MHz), every timed output checked bit for bit. A53: the competent baselines
# of software/*/ARM_A53 with the PL empty, OMP_WAIT_POLICY=ACTIVE, 4 and 1 threads, a timing pass and a separate energy
# pass. GBP-DFF's baseline is gbp-dff-opt-neon, the faster of the two measured variants. The aliases are v1.<workload>.*;
# the older aliases above (dip.array_ms, ...) are the 30 September 2026 48 × 48 image and stay for its historical pages.
_V1_DIR = ROOT / "research" / "paper" / "cereals_v1_2026_10" / "results" / "final_board_v1_20261025"
_V1_SRC = "research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/final.json"
_V1 = json.loads((_V1_DIR / "final.json").read_text())
_V1_A53 = {r["config"]: r for r in _V1["a53"]}
_V1_IMG = ("Cereals v1 (image cereals_lv1_200mhz, 60 × 60 PEs, 200 MHz) on the KV260, final session of 25 Oct 2026; "
           "every timed output checked bit for bit")
_V1_A53_TXT = ("the competent A53 baseline ({cfg}) on {t} Cortex-A53 core{s} at 1.333 GHz, OMP_WAIT_POLICY=ACTIVE, PL "
               "empty, final session of 25 Oct 2026; verified before timing")
_V1_STAT = "median time per output in a continuous stream (median over 5 windows of 30 s of each window's median)"
_V1_SUS = "sustained time per output (window span / outputs, median over 5 windows of 30 s)"
_V1_E = "energy per output on VCC_SOM (INA260, hwmon), median over 5 windows of 30 s"
_V1_B1, _V1_B0 = _V1["idle"]["B1"]["W"], _V1["idle"]["B0"]["W"]
# workload key -> (Cereals entry in final.json, A53 config prefix, label with the size per output)
_V1_W = {
    "dip": ("dip", "dip240", "DIP S10, one 240 × 240 frame"),
    "pyrlk": ("pyrlk", "pyrlk180", "PyrLK, one 60 × 60 flow field from 180 × 180 frames"),
    "pixelrnn": ("pixelrnn", "pixelrnn-opt-q-encoder", "PixelRNN encoder, one sequence of 16 frames of 64 × 64"),
    "gbp": ("gbp", "gbp120-opt-neon-nyu0195", "GBP-DFF S11, one 120 × 120 depth map (case nyu0195)"),
    "fvit6": ("fvit6", "fvit6", "fViT encoder, 100 tokens, 6 passes (tokeniser excluded on every platform)"),
    "fvit3": ("fvit3", "fvit3", "fViT-small encoder, 100 tokens, 3 passes (tokeniser excluded on every platform)"),
}


def _v1(value: float, fmt: str, kind: str, context: str) -> F:
    return F(value, fmt, kind, context, _V1_SRC)


for _a, (_ll, _cfg, _lab) in _V1_W.items():
    L = _V1["cereals"][_ll]
    a4, a1 = _V1_A53[f"{_cfg}-4t-ACTIVE"], _V1_A53[f"{_cfg}-1t-ACTIVE"]
    t4, t1 = a4["timing"], a1["timing"]
    e4, e1 = a4["energy"], a1["energy"]
    c4 = _V1_A53_TXT.format(cfg=_cfg, t="four", s="s")
    c1 = _V1_A53_TXT.format(cfg=_cfg, t="one", s="")
    p = f"v1.{_a}"
    A[f"{p}.ll_ms"] = _v1(L["median_ms"], "{:.4g} ms", "measured", f"{_lab}: {_V1_IMG}; {_V1_STAT}")
    A[f"{p}.ll_sus_ms"] = _v1(L["sustained_ms"], "{:.4g} ms", "measured", f"{_lab}: {_V1_IMG}; {_V1_SUS}")
    A[f"{p}.a53_4t_ms"] = _v1(t4["median_ms"], "{:.4g} ms", "measured", f"{_lab}: {c4}; {_V1_STAT}")
    A[f"{p}.a53_4t_sus_ms"] = _v1(t4["sustained_ms"], "{:.4g} ms", "measured", f"{_lab}: {c4}; {_V1_SUS}")
    A[f"{p}.a53_1t_ms"] = _v1(t1["median_ms"], "{:.4g} ms", "measured", f"{_lab}: {c1}; {_V1_STAT}")
    A[f"{p}.a53_1t_sus_ms"] = _v1(t1["sustained_ms"], "{:.4g} ms", "measured", f"{_lab}: {c1}; {_V1_SUS}")
    A[f"{p}.speedup"] = _v1(t4["median_ms"] / L["median_ms"], "{:.2f}×", "derived",
                            f"{_lab}: median time on four A53 cores divided by the median time on Cereals v1")
    A[f"{p}.speedup_sus"] = _v1(t4["sustained_ms"] / L["sustained_ms"], "{:.2f}×", "derived",
                                f"{_lab}: sustained time on four A53 cores divided by the sustained time on Cereals v1")
    A[f"{p}.speedup1"] = _v1(t1["median_ms"] / L["median_ms"], "{:.1f}×", "derived",
                             f"{_lab}: median time on one A53 core divided by the median time on Cereals v1")
    A[f"{p}.ll_mj"] = _v1(L["mJ_total"], "{:.3f} mJ", "measured", f"{_lab}: Cereals v1, total {_V1_E}")
    A[f"{p}.ll_mj_b1"] = _v1(L["mJ_above_B1"], "{:.3f} mJ", "measured",
                             f"{_lab}: Cereals v1, {_V1_E}, above B1 (idle with the image loaded)")
    A[f"{p}.ll_mj_b0"] = _v1(L["mJ_above_B0"], "{:.3f} mJ", "measured",
                             f"{_lab}: Cereals v1, {_V1_E}, above B0 (idle with the PL empty): it carries the PL's "
                             f"own idle power")
    A[f"{p}.a53_4t_mj"] = _v1(e4["mJ_total"], "{:.3f} mJ", "measured", f"{_lab}: {c4}; total {_V1_E} (energy pass)")
    A[f"{p}.a53_4t_mj_b0"] = _v1(e4["mJ_above_B0"], "{:.3f} mJ", "measured",
                                 f"{_lab}: {c4}; {_V1_E} above B0 (energy pass)")
    A[f"{p}.a53_1t_mj"] = _v1(e1["mJ_total"], "{:.3f} mJ", "measured", f"{_lab}: {c1}; total {_V1_E} (energy pass)")
    A[f"{p}.a53_1t_mj_b0"] = _v1(e1["mJ_above_B0"], "{:.3f} mJ", "measured",
                                 f"{_lab}: {c1}; {_V1_E} above B0 (energy pass)")
    lo_tot = min((e4["mJ_total"], "four threads"), (e1["mJ_total"], "one thread"))
    lo_b0 = min((e4["mJ_above_B0"], "four threads"), (e1["mJ_above_B0"], "one thread"))
    A[f"{p}.e_ratio"] = _v1(lo_tot[0] / L["mJ_total"], "{:.2f}×", "derived",
                            f"{_lab}: total energy per output of the A53's lowest-total configuration ({lo_tot[1]}) "
                            f"divided by Cereals v1's (> 1: Cereals lower)")
    A[f"{p}.e_ratio_b0"] = _v1(lo_b0[0] / L["mJ_above_B0"], "{:.2f}×", "derived",
                               f"{_lab}: energy above B0 of the A53's lowest configuration above B0 ({lo_b0[1]}) "
                               f"divided by Cereals v1's, which carries the PL's idle power (< 1: the A53 lower)")
    A[f"{p}.e_ratio_b0_4t"] = _v1(e4["mJ_above_B0"] / L["mJ_above_B0"], "{:.2f}×", "derived",
                                  f"{_lab}: energy above B0, four A53 cores divided by Cereals v1")
    A[f"{p}.e_lowest_b0"] = _v1(lo_b0[1], "{}", "derived", f"{_lab}: the A53's lowest configuration above B0")
    A[f"{p}.outputs"] = _v1(L["outputs"], "{:,.0f}", "measured",
                            f"{_lab}: outputs timed on Cereals v1 in the 5 windows, every one checked bit for bit")

# idle references, with mean ± half the spread of the six 30 s readings
for _b, _txt in (("B1", "idle with the Cereals v1 image loaded"), ("B0", "idle with the PL empty (no overlay, no driver)")):
    _r = _V1["idle"][_b]
    A[f"v1.{_b.lower()}"] = _v1(f"{_r['W']:.4f} ± {_r['half_spread_W']:.4f} W", "{}", "measured",
                                f"{_b}: {_txt}; mean ± half the spread of six 30 s readings (start and end of the session)")
    A[f"v1.{_b.lower()}_w"] = _v1(_r["W"], "{:.3f} W", "measured", f"{_b}: {_txt}; mean of six 30 s readings")
A["v1.pl_idle_w"] = _v1(_V1_B1 - _V1_B0, "{:.3f} W", "derived",
                        "B1 − B0: the PL's own idle power with the Cereals v1 image loaded, which Cereals carries above B0")
A["v1.clock"] = F(199_999_998 / 1e6, "{:.0f} MHz", "measured",
                  "array clock of the Cereals v1 image read on the board (pl0 = 199,999,998 Hz); memory at 400 MHz",
                  "research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md, Identity (logs/load.txt)")
_SW = "software/README.md"
A.update({
    "v1.setup_slack": F(0.182, "+{:.3f} ns", "measured", "worst setup slack of the cereals-v1 image at 200 / 400 MHz "
                        "(Vivado post-route), below the project's 0.200 ns guard band; validated on one KV260 at ≤ 36 °C, "
                        "not characterised across process, voltage, temperature or boards", f"{_SW}, Timing margin"),
    "v1.hold_slack": F(0.015, "+{:.3f} ns", "measured", "worst hold slack of the cereals-v1 image (Vivado post-route)",
                       f"{_SW}, Timing margin"),
    "v1.max_temp": F(_V1["max_temperature_c"]["a53_manifests"], "{:.0f} °C", "measured",
                     "highest temperature on any sensor during the final session", _V1_SRC),
    "v1.fvit.tokeniser_ms": F(0.65, "{:.2f} ms", "measured", "fViT's tokeniser on one A53 core, excluded from the "
                              "encoder interval on every platform (cereals-benchmarks docs/protocol.md)",
                              f"{_SW}, End to end, fViT"),
    "v1.fvit.tokeniser_share": F(100 * 0.65 / _V1["cereals"]["fvit6"]["median_ms"], "{:.1f} %", "derived",
                                 "the tokeniser's 0.65 ms on one A53 as a share of Cereals v1's 6-pass encoder time",
                                 f"{_SW}, End to end, fViT"),
    "v1.dip.sus_checkfree_ms": F(0.2769, "{:.4f} ms", "measured",
                                 "DIP S10 240 on Cereals v1, sustained time per frame without the per-frame plane "
                                 "hash (first session, 24 Oct 2026); the final session's sustained time includes about "
                                 "91 µs of untimed checking per frame", "software/dip/README.md"),
    "v1.dip.mj_checkfree": F(1.565, "{:.3f} mJ", "measured",
                             "DIP S10 240 on Cereals v1, total energy per frame without the per-frame plane hash "
                             "(first session, 24 Oct 2026)", "software/dip/README.md"),
    "v1.dip.rate_sus": _v1(1000 / _V1["cereals"]["dip"]["sustained_ms"], "{:,.0f}", "derived",
                           "DIP S10 240 on Cereals v1: frames per second sustained (1 / sustained time), including "
                           "about 91 µs of untimed output checking per frame"),
    "v1.dip.rate_med": _v1(1000 / _V1["cereals"]["dip"]["median_ms"], "{:,.0f}", "derived",
                           "DIP S10 240 on Cereals v1: 1 / median time per frame"),
    "v1.pyrlk.rate_sus": _v1(1000 / _V1["cereals"]["pyrlk"]["sustained_ms"], "{:,.0f}", "derived",
                             "PyrLK 180 on Cereals v1: flow fields per second sustained (1 / sustained time)"),
    "v1.pixelrnn.frame_us": _v1(1000 * _V1["cereals"]["pixelrnn"]["median_ms"] / 16, "{:.1f} µs", "derived",
                                "PixelRNN on Cereals v1: median time per 16-frame sequence divided by 16"),
    "v1.gbp.a53_opt_4t_ms": _v1(_V1_A53["gbp120-opt-nyu0195-4t-ACTIVE"]["timing"]["median_ms"], "{:.4g} ms",
                                "measured", "GBP-DFF 120 nyu0195: the slower A53 variant gbp-dff-opt (uint32 + udiv) on "
                                "four cores, final session; not the baseline"),
})
A["v1.gbp.neon_gain"] = _v1(_V1_A53["gbp120-opt-nyu0195-4t-ACTIVE"]["timing"]["median_ms"]
                            / _V1_A53["gbp120-opt-neon-nyu0195-4t-ACTIVE"]["timing"]["median_ms"], "{:.2f}×", "derived",
                            "GBP-DFF 120 on four A53 cores: gbp-dff-opt over gbp-dff-opt-neon (the baseline)")
# workload properties of the v1 programs (overview table; configuration and program facts from the software READMEs)
_PROPS = {  # alias: (value, fmt, kind, context, source)
    "v1.dip.planes": (16 * 63, "{:,.0f}", "sim", "bit planes per PE of the DIP S10 program: 16 regions of 63 planes",
                      "software/dip/README.md, The array program: 63 planes per pixel"),
    "v1.pixelrnn.planes": (972, "{:,.0f}", "sim", "bit planes per PE used by the PixelRNN M1 program (planes 0–971)",
                           "software/pixelrnn/cereals/README.md, 2.4 Planes and instruction memory"),
    "v1.gbp.planes": (1024, "{:,.0f}", "sim", "high-water mark of the GBP-DFF S11 program's plane map",
                      "software/gbp_dff/cereals/README.md, plane map"),
    "v1.pyrlk.planes": (9 * 111, "{:,.0f}", "sim", "bit planes per PE of the PyrLK program: 9 regions of 111 planes",
                        "software/pyrlk/cereals/README.md, plane map"),
    "v1.fvit.planes": (992, "{:,.0f}", "sim", "bit planes per PE used by the fViT x2 program (planes 0–991)",
                       "software/fvit/cereals/README.md, Plane map"),
    "v1.dip.bytes_in": (240 * 240, "{:,.0f} B", "derived", "one 240 × 240 frame, 8 bits per pixel", "configuration arithmetic"),
    "v1.pixelrnn.bytes_in": (16 * 64 * 64, "{:,.0f} B", "derived", "16 frames of 64 × 64, 8 bits per pixel",
                             "configuration arithmetic"),
    "v1.gbp.bytes_in": (32 * 120 * 120, "{:,.0f} B", "derived", "a 32-frame focal sweep of 120 × 120, 8 bits per pixel",
                        "configuration arithmetic"),
    "v1.pyrlk.bytes_in": (180 * 180, "{:,.0f} B", "derived", "one new 180 × 180 frame per flow field (the previous "
                          "frame stays in the array)", "configuration arithmetic"),
    "v1.fvit.bytes_in": (60 * 60 * 3, "{:,.0f} B", "derived", "the token mosaic of one 120 × 120 crop: 100 tokens of "
                         "108 values (the tokeniser runs on the host, outside the timed interval)",
                         "software/fvit/README.md, Contract on each platform"),
    "v1.dip.bytes_out": (TTD["dip.out_bytes"].value, "{:,.0f} B", "sim", TTD["dip.out_bytes"].context,
                         TTD["dip.out_bytes"].source),
    "v1.gbp.bytes_out": (120 * 120, "{:,.0f} B", "derived", "the 120 × 120 depth map, one byte per pixel",
                         "software/gbp_dff/README.md, Contract on each platform"),
    "v1.pyrlk.bytes_out": (60 * 60 * 3, "{:,.0f} B", "derived", "the 60 × 60 flow field, two 12-bit components per PE "
                           "(3 bytes)", "software/pyrlk/cereals/README.md"),
    "v1.fvit.bytes_out": (100 * 16, "{:,.0f} B", "derived", "the latent: 100 tokens × 16 int8 values",
                          "software/fvit/README.md"),
}
for _k, (_v, _f, _kd, _c, _s) in _PROPS.items():
    A[_k] = F(_v, _f, _kd, _c, _s)
A["v1.mac.bitserial_per_cycle"] = D(lambda v: v("IV_V.T10.mac.bitserial_macs_per_cycle") * 3600 / 2304,
                                    ["IV_V.T10.mac.bitserial_macs_per_cycle"], "{:.0f}", "model",
                                    "int8 MACs per cycle of all 3,600 PEs of Cereals v1, bit-serially (the 2,304-PE "
                                    "figure scaled by PE count)")

A["v1.gbp.e_in_link"] = D(lambda v: 32 * 120 * 120 * (v("PE.T4.board.interface.e_MIPI.nominal")
                                                     + v("PE.T4.board.interface.e_DRAMw.nominal")) / 1e6,
                          ["PE.T4.board.interface.e_MIPI.nominal", "PE.T4.board.interface.e_DRAMw.nominal"],
                          "{:.0f} µJ", "derived", f"GBP-DFF's 32 × 120 × 120 focal sweep (460,800 B), the largest input "
                          f"of the five workloads, over MIPI and into DRAM; {IFACE}")

# ranges quoted in prose (min and max over the six rows; fViT counted once per pass count)
_sp = {a: _V1_A53[f"{c}-4t-ACTIVE"]["timing"]["median_ms"] / _V1["cereals"][l]["median_ms"] for a, (l, c, _) in _V1_W.items()}
_er = {a: min(_V1_A53[f"{c}-4t-ACTIVE"]["energy"]["mJ_total"], _V1_A53[f"{c}-1t-ACTIVE"]["energy"]["mJ_total"])
       / _V1["cereals"][l]["mJ_total"] for a, (l, c, _) in _V1_W.items()}
A["v1.speedup_min"] = _v1(min(_sp.values()), "{:.2f}×", "derived",
                          f"smallest Cereals v1 speed-up over four A53 cores of the five workloads ({min(_sp, key=_sp.get)})")
A["v1.speedup_max"] = _v1(max(_sp.values()), "{:.1f}×", "derived",
                          f"largest Cereals v1 speed-up over four A53 cores of the five workloads ({max(_sp, key=_sp.get)})")
A["v1.e_ratio_min"] = _v1(min(_er.values()), "{:.2f}×", "derived",
                          f"smallest total-energy ratio, A53 lowest total over Cereals v1 ({min(_er, key=_er.get)})")
A["v1.e_ratio_max"] = _v1(max(_er.values()), "{:.1f}×", "derived",
                          f"largest total-energy ratio, A53 lowest total over Cereals v1 ({max(_er, key=_er.get)})")

# Jetson GPUs: only where software/<workload>/README.md says the comparison is matched (PixelRNN, fViT). N. Fry's
# measurements (cereals-benchmarks 1318bf3), not re-measured here: time at fixed clocks (jetson_clocks), energy from
# separate runs at the default clock scaling, on the module's input power, another rail than the KV260's VCC_SOM.
_GPU_CAVEAT = ("N. Fry's measurement (cereals-benchmarks 1318bf3), not re-measured here; time at fixed clocks, energy "
               "from separate default-DVFS runs on the module's input power, another rail than the KV260's VCC_SOM, so "
               "energy ratios are indicative, not like-for-like")
_GPU = {  # workload: (README, extra caveat, {board: (ms, mJ total, mJ above idle)})
    "pixelrnn": ("software/pixelrnn/README.md, Results", "the GPU port computes the correlations with FP32 FMA, not "
                 "bit-level popcounts", {"nano": (0.531, 3.00, 1.72), "orin": (0.079, 1.71, 1.16)}),
    "fvit6": ("software/fvit/README.md, Results", "the tokeniser is excluded on every platform",
              {"nano": (1.740, 12.04, 7.83), "orin": (0.122, 3.17, 2.27)}),
    "fvit3": ("software/fvit/README.md, Results", "the tokeniser is excluded on every platform",
              {"nano": (0.918, 6.31, 4.09), "orin": (0.072, 1.80, 1.31)}),
}
_BOARD = {"nano": "Jetson Nano (MAXN)", "orin": "Jetson AGX Orin (MAXN)"}
for _a, (_src, _extra, _boards) in _GPU.items():
    _lab, _llms = _V1_W[_a][2], _V1["cereals"][_V1_W[_a][0]]["median_ms"]
    for _bd, (_ms, _mj, _mjb) in _boards.items():
        ctx = f"{_lab}: {_BOARD[_bd]}; {_GPU_CAVEAT}; {_extra}"
        A[f"v1.{_a}.{_bd}_ms"] = F(_ms, "{:.3f} ms", "gpu", f"{ctx}; median time per output", _src)
        A[f"v1.{_a}.{_bd}_mj"] = F(_mj, "{:.2f} mJ", "gpu", f"{ctx}; total energy per output", _src)
        A[f"v1.{_a}.{_bd}_mj_idle"] = F(_mjb, "{:.2f} mJ", "gpu", f"{ctx}; energy per output above the board's idle", _src)
        A[f"v1.{_a}.vs_{_bd}"] = F(_ms / _llms, "{:.2f}×" if _bd == "nano" else "{:.3f}×", "derived",
                                   f"{_lab}: {_BOARD[_bd]} median time divided by Cereals v1's (> 1: Cereals faster); "
                                   f"{_GPU_CAVEAT}", f"{_src}; {_V1_SRC}")
        if _bd == "orin":
            A[f"v1.{_a}.{_bd}_faster"] = F(_llms / _ms, "{:.1f}×", "derived",
                                           f"{_lab}: Cereals v1's median time divided by the {_BOARD[_bd]}'s (> 1: "
                                           f"the GPU faster); {_GPU_CAVEAT}", f"{_src}; {_V1_SRC}")


# ------------------------------------------------------------------------------------- page refresh: results pages
# (aliases added for docs/results/*.md in the Cereals v1 refresh; F(...) with the evidence file as source)
A["v1.a53_clock"] = F(1_333_333 / 1e6, "{:.3f} GHz", "measured",
                      "Cortex-A53 clock in the final session (governor performance, 1,333,333 kHz throughout)",
                      "research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md, Identity "
                      "(logs/time_in_state)")
_V1_REL = "hardware/fpga/release_cereals_v1_2026_10_25/README.md (60 × 60 PEs, 100 patches × 4 MAC lanes = 400 DSP)"
A.update({
    "v1.peak.bit": F(3600 * 200e6 / 1e9, "{:.0f} G", "derived", f"3,600 PEs × 200 MHz; {_PEAK}", _V1_REL),
    "v1.peak.add8": F(3600 * 200e6 / 8 / 1e9, "{:.0f} G", "derived", f"3,600 PEs × 200 MHz / 8 cycles; {_PEAK}", _V1_REL),
    "v1.peak.mac": F(400 * 200e6 / 1e9, "{:.0f} G", "derived", f"400 int8 lanes × 200 MHz; {_PEAK}", _V1_REL),
})
# distance of the A53 baselines from a simple throughput bound (software/README.md, "Optimisation effort": measured
# 4-thread median of 25 Oct over the bound, per workload)
_BOUND = {"dip": (1.484, 0.42), "pyrlk": (1.817, 0.74), "pixelrnn": (0.485, 0.26), "gbp": (5.941, 3.05),
          "fvit6": (2.942, 1.64)}
_bnd = {k: m / b for k, (m, b) in _BOUND.items()}
A["v1.a53_bound_min"] = F(min(_bnd.values()), "{:.1f}×", "derived",
                          f"smallest ratio of an A53 baseline's measured 4-thread time to its simple throughput bound "
                          f"({min(_bnd, key=_bnd.get)})", "software/README.md, Optimisation effort")
A["v1.a53_bound_max"] = F(max(_bnd.values()), "{:.1f}×", "derived",
                          f"largest ratio of an A53 baseline's measured 4-thread time to its simple throughput bound "
                          f"({max(_bnd, key=_bnd.get)})", "software/README.md, Optimisation effort")
# where the time goes on Cereals v1: cycle models (per workload README) and measured host phases; no activity profile
_V1_MS = {k: _V1["cereals"][k]["median_ms"] for k in ("dip", "pyrlk", "pixelrnn", "gbp", "fvit6", "fvit3")}
A.update({
    "v1.prof.dip.array_us": F(38_870 / 200, "{:,.0f} µs", "model",
                              "DIP S10 240: array time per frame, 38,870 cycles (65 launches) at 200 MHz, from the host "
                              "simulator's cost model at the iob60 configuration; issue costs calibrated on the 48 × 48 "
                              "RTL, no DIP kernel replayed on the 60 × 60 RTL",
                              "software/dip/cereals/README.md, Kernels of one frame"),
    "v1.prof.dip.list_us": F(214.0, "{:.1f} µs", "measured",
                             "DIP S10 240 on Cereals v1: command-list part of one frame (single-pass TIMED line, "
                             "mean, session lv1_board_20261024)", "software/dip/cereals/README.md, Evidence"),
    "v1.prof.dip.decode_us": F(25.4, "{:.1f} µs", "measured",
                               "DIP S10 240 on Cereals v1: host decode of the sparse records into the feature plane "
                               "(single-pass TIMED line, mean, session lv1_board_20261024)",
                               "software/dip/cereals/README.md, Evidence"),
    "v1.prof.pyrlk.array_us": F(97_245 / 200, "{:.1f} µs", "model",
                                "PyrLK 180: array time per field, 97,088 cycles in 157 launches plus one queue seam per "
                                "launch, at 200 MHz; the model equals Verilator on all 60 distinct programs",
                                "software/pyrlk/cereals/README.md, Kernels of one unit"),
    "v1.prof.pyrlk.list_us": F(509.7, "{:.1f} µs", "model",
                               "PyrLK 180: list-timeline estimate per field (cycles.py): the array plus its waits for "
                               "input and unloads (store DMA 3.0 GB/s and fetch-engine rate measured, unload rate assumed)",
                               "software/pyrlk/cereals/README.md, List timeline"),
    "v1.prof.pyrlk.residual_us": F(1000 * _V1_MS["pyrlk"] - 509.7, "{:.0f} µs", "derived",
                                   "PyrLK 180: board median (final session) minus the list-timeline estimate",
                                   f"{_V1_SRC}; software/pyrlk/cereals/README.md"),
    "v1.prof.pixelrnn.pack_us": F(122.7, "{:.1f} µs", "measured",
                                  "PixelRNN on Cereals v1: board median of the host's sign-quantise-and-pack phase "
                                  "(NEON); round 0's pack is on the critical path, round 1's overlaps the array",
                                  "software/pixelrnn/cereals/README.md, section 5 (iob.json of the cereals-v1 energy run)"),
    "v1.prof.pixelrnn.tail_us": F(175.1, "{:.1f} µs", "measured",
                                  "PixelRNN on Cereals v1: board median of the tail phase (the rest of the list, the "
                                  "output DMA, the last store DMA)",
                                  "software/pixelrnn/cereals/README.md, section 5 (iob.json of the cereals-v1 energy run)"),
    "v1.prof.pixelrnn.load_unpack_us": F(7.5 + 3.3, "{:.1f} µs", "measured",
                                         "PixelRNN on Cereals v1: board medians of the load (7.5 µs) and output unpack "
                                         "(3.3 µs) phases",
                                         "software/pixelrnn/cereals/README.md, section 5 (iob.json of the cereals-v1 "
                                         "energy run)"),
    "v1.prof.pixelrnn.array_us": F(46_468 / 200, "{:.0f} µs", "model",
                                   "PixelRNN: array alone, 46,468 cycles per output in the host simulator, at 200 MHz; "
                                   "the programs have not been replayed on the RTL",
                                   "software/pixelrnn/README.md, Results"),
    "v1.prof.gbp.list_us": F(302_174 / 200, "{:,.1f} µs", "model",
                             "GBP-DFF S11 120: list makespan per depth map (list_model.py), 237 launches; every launch "
                             "kind's cycles equal the 60 × 60 RTL",
                             "software/gbp_dff/cereals/README.md, section 3"),
    "v1.prof.gbp.busy_us": F(296_471 / 200, "{:,.1f} µs", "model",
                             "GBP-DFF S11 120: array busy per depth map (kernels and queue seams), 296,471 cycles at "
                             "200 MHz; idle 5,703 cycles waiting for input and output",
                             "software/gbp_dff/cereals/README.md, section 3"),
    "v1.prof.gbp.residual_us": F(1000 * _V1_MS["gbp"] - 302_174 / 200, "{:.0f} µs", "derived",
                                 "GBP-DFF S11 120: board median (final session) minus the list makespan: host and DMA "
                                 "set-up", f"{_V1_SRC}; software/gbp_dff/cereals/README.md"),
    "v1.prof.fvit6.list_ms": F(1.504, "{:.3f} ms", "model",
                               "fViT x2, 6 passes: list makespan per output (list_model.py, 300,047 array cycles)",
                               "software/fvit/cereals/README.md, Ablation"),
    "v1.prof.fvit3.list_ms": F(0.781, "{:.3f} ms", "model", "fViT x2, 3 passes: list makespan per output (list_model.py)",
                               "software/fvit/cereals/README.md, Ablation"),
    "v1.prof.fvit6.gap": F(100 * (_V1_MS["fvit6"] / 1.504 - 1), "{:.1f} %", "derived",
                           "fViT, 6 passes: board median (final session) above the list model's makespan; not explained",
                           f"{_V1_SRC}; software/fvit/cereals/README.md, Model against board"),
    "v1.prof.fvit3.gap": F(100 * (_V1_MS["fvit3"] / 0.781 - 1), "{:.1f} %", "derived",
                           "fViT, 3 passes: board median (final session) above the list model's makespan; not explained",
                           f"{_V1_SRC}; software/fvit/cereals/README.md, Model against board"),
})

# ------------------------------------------------------------------------------------- page refresh: workload pages
# (aliases added for docs/workloads/*.md in the Cereals v1 refresh; F(...) with the evidence file as source)
A["v1.drone.motion_px"] = F(0.1344, "{:.2f} px", "derived",
                            "ground-truth image motion per frame of the synthetic drone re-renders (180 × 180 at 625 fps "
                            "for PyrLK, 240 × 240 at 833⅓ fps for DIP): median over frame pairs of each pair's median",
                            "software/common/data/DRONE.md, Ground-truth motion")

# ------------------------------------------------------------------------------------- Cereals v1 as a 45 nm chip
# The current ASIC study, hardware/asic/cereals_v1_lp45 (REPORT.md, HANDOVER.md): Cereals v1 (6,100,1024,4) on
# NanGate45 with CACTI SRAM abstracts, the routed chip a2k signed off at 375 MHz. Energies are the energy model's rows
# of variant "a2k [routed chip]" (energy_breakdown.csv); areas are placed cell and macro areas of 6_final.odb
# (scripts/paper_tables.py); the geometry sweep is the model variant "lp4 aon [routed tile]" at pre-layout area.
# These replace the 48 × 48-era aliases (pnr.*, peak.45.*, e45.*, area.48.*, area.mac.*), removed 6 Nov 2026.
_C45 = "hardware/asic/cereals_v1_lp45/REPORT.md"
_C45_E = "hardware/asic/cereals_v1_lp45/energy_breakdown.csv, variant a2k [routed chip]"
_C45_A = "hardware/asic/cereals_v1_lp45/scripts/paper_tables.py (deployed_area.csv), from the routed 6_final.odb"
_C45_S = "hardware/asic/cereals_v1_lp45/scripts/paper_tables.py (sweep_geometries.csv), variant lp4 aon [routed tile]"
_CHIP = "Cereals v1 at 45 nm: routed chip a2k, NanGate45 typical corner, CACTI SRAM abstracts, 375 MHz"
_A2K = dict(patch_sram=5.7371, patch_logic=1.2561, patch_buf=0.0633, tile_free=2.3936, store=3.1701, imem=0.1855,
            dbuf=0.0259, top_logic=0.8532, top_buf=0.1076, channels=4.1837, die=17.976)
_A2K_CM = _A2K["die"] - _A2K["tile_free"] - _A2K["channels"]       # placed cells and macros
_A2K_SRAM = _A2K["patch_sram"] + _A2K["store"] + _A2K["imem"] + _A2K["dbuf"]
_T2_SHARE = 0.378                                                   # Type-2 unit share of the patch logic (synthesis)
A.update({
    "asic45.clock": F(375, "{:.0f} MHz", "asic", f"sign-off clock of the routed chip; {_CHIP}", _C45),
    "asic45.setup": F(0.180, "+{:.3f} ns", "asic", f"post-route setup slack on extracted parasitics at 375 MHz; {_CHIP}", _C45),
    "asic45.hold": F(0.003, "+{:.3f} ns", "asic", f"post-route hold slack; {_CHIP}", _C45),
    "asic45.setup400": F(0.013, "+{:.3f} ns", "asic", "post-route setup slack of the same layout at 400 MHz", _C45),
    "asic45.die": F(_A2K["die"], "{:.2f} mm²", "asic", f"die area, 5.60 × 3.21 mm; {_CHIP}", _C45_A),
    "asic45.cell_macro": F(_A2K_CM, "{:.1f} mm²", "asic", f"placed standard cells and SRAM macros (die less free space "
                           f"in the tiles and the channels); {_CHIP}", _C45_A),
    "asic45.sram_share": F(100 * _A2K_SRAM / _A2K_CM, "{:.0f} %", "asic",
                           f"SRAM macros (patch memories, io_store, instruction and data buffers) as a share of the placed "
                           f"cell and macro area; {_CHIP}", _C45_A),
    "asic45.patch_sram_share": F(100 * _A2K["patch_sram"] / (_A2K["patch_sram"] + _A2K["patch_logic"]), "{:.0f} %", "asic",
                                 f"patch SRAM as a share of the patch's placed SRAM and logic; {_CHIP}", _C45_A),
    "asic45.patch_sram": F(_A2K["patch_sram"], "{:.2f} mm²", "asic", f"patch SRAM, 200 banks of 512 × 40; {_CHIP}", _C45_A),
    "asic45.patch_logic": F(_A2K["patch_logic"], "{:.2f} mm²", "asic", f"patch logic of the 100 tiles; {_CHIP}", _C45_A),
    "asic45.store": F(_A2K["store"], "{:.2f} mm²", "asic", f"the 512 KiB io_store, 16 banks of 2048 × 128; {_CHIP}", _C45_A),
    "asic45.top_logic": F(_A2K["top_logic"], "{:.2f} mm²", "asic",
                          f"top-level logic: frame slots, capture buffer and control; {_CHIP}", _C45_A),
    "asic45.t2_share": F(100 * _T2_SHARE, "{:.0f} %", "asic",
                         "share of the patch logic taken by the Type-2 unit (four int8 MAC lanes, accumulators, "
                         "IMPORT / EXPORT, scale / clip), patch synthesis", _C45_A),
    "asic45.t2_share_cm": F(100 * _T2_SHARE * _A2K["patch_logic"] / _A2K_CM, "{:.1f} %", "asic",
                            f"the Type-2 units of all 100 patches as a share of the placed cell and macro area; {_CHIP}",
                            _C45_A),
    "asic45.idle": F(56.878, "{:.1f} mW", "asic", f"idle power with the core sleep gate closed: leakage and the "
                     f"always-on root clock; {_CHIP}", _C45_E),
    "asic45.peak.bit": F(3600 * 375e6 / 1e12, "{:.2f} T", "derived", f"3,600 PEs × 375 MHz; {_PEAK}"),
    "asic45.peak.add8": F(3600 * 375e6 / 8 / 1e9, "{:.0f} G", "derived", f"3,600 PEs × 375 MHz / 8 cycles; {_PEAK}"),
    "asic45.peak.mac": F(400 * 375e6 / 1e9, "{:.0f} G", "derived", f"400 int8 lanes × 375 MHz; {_PEAK}"),
    "asic45.model_bias": F("22–36 %", "{}", "asic", "how much lower the patch-logic energy is when real workload "
                           "stimulus is replayed through the routed tile, against the per-class model the estimates use",
                           "hardware/asic/cereals_v1_lp45/notes/PATCH_ENERGY.md"),
})
# a2k at 375 MHz, outputs back to back: (energy µJ, time µs, power mW, final.json key of the v1 board run)
_A2K_W = {"dip": (76.9079, 105.184, 731.18, "dip"), "pixelrnn": (89.615, 124.816, 717.98, "pixelrnn"),
          "gbp": (616.4936, 805.797, 765.07, "gbp"), "pyrlk": (190.4604, 271.843, 700.63, "pyrlk"),
          "fvit": (570.3276, 802.203, 710.95, "fvit6")}
for _a, (_e, _t, _p, _k) in _A2K_W.items():
    _lab = _V1_W[_k][2]
    A[f"asic45.{_a}.uj"] = F(_e, "{:,.1f} µJ", "asic", f"{_lab}: energy per output, back to back; {_CHIP}", _C45_E)
    A[f"asic45.{_a}.us"] = F(_t, "{:,.1f} µs", "asic", f"{_lab}: array time per output (counted cycles at 375 MHz); {_CHIP}",
                             _C45_E)
    A[f"asic45.{_a}.mw"] = F(_p, "{:,.0f} mW", "asic", f"{_lab}: power with outputs back to back; {_CHIP}", _C45_E)
    A[f"asic45.{_a}.vs_b1"] = F(_V1["cereals"][_k]["mJ_above_B1"] * 1e3 / _e, "{:.1f}×", "derived",
                                f"{_lab}: the v1 board's energy above B1 divided by the 45 nm chip's energy per output",
                                f"{_V1_SRC}; {_C45_E}")
# The same 450 KiB of patch memory divided three ways (pre-layout cell and macro area, 400 MHz model)
_SW = {"p100": (11.215, 5.7371, "60 × 60 PEs × 1,024 bits, (6,100,1024,4)"),
       "p400": (17.671, 6.2842, "120 × 120 PEs × 256 bits, (6,400,256,4)"),
       "p1600": (44.076, 8.6873, "240 × 240 PEs × 64 bits, (6,1600,64,4)")}
for _k, (_area, _ps, _lab) in _SW.items():
    A[f"asic45.sweep.{_k}.area"] = F(_area, "{:.1f} mm²", "asic", f"{_lab}: cell and macro area before layout", _C45_S)
    A[f"asic45.sweep.{_k}.sram"] = F(100 * (_ps + 3.1701 + 0.2114) / _area, "{:.0f} %", "asic",
                                     f"{_lab}: SRAM share of the cell and macro area", _C45_S)
A.update({
    "asic45.sweep.growth": F(44.076 / 11.215, "{:.1f}×", "asic", "cell and macro area of 240 × 240 PEs × 64 bits over "
                             "60 × 60 PEs × 1,024 bits: sixteen times the PEs for the same patch memory", _C45_S),
    "asic45.sweep.p100.idle": F(53.53, "{:.0f} mW", "asic", "60 × 60 × 1,024 bits: idle with a sleep gate (model)", _C45_S),
    "asic45.sweep.p400.idle": F(184.26, "{:.0f} mW", "asic", "120 × 120 × 256 bits: idle with a sleep gate (model)", _C45_S),
    "asic45.sweep.p1600.idle": F(698.28, "{:.0f} mW", "asic", "240 × 240 × 64 bits: idle with a sleep gate (model)", _C45_S),
    "asic45.sweep.p100.t2": F(87.4, "{:.0f} pJ", "asic", "60 × 60 × 1,024 bits: energy per int8 MAC, Type-2 kernel", _C45_S),
    "asic45.sweep.p400.t2": F(73.3, "{:.0f} pJ", "asic", "120 × 120 × 256 bits: energy per int8 MAC, Type-2 kernel", _C45_S),
})


# ------------------------------------------------------------------------------------- build
def build(store: list[dict]) -> dict:
    by_id = {e["id"]: e for e in store}
    missing: list[str] = []

    def value(sid: str) -> float:
        if sid not in by_id:
            missing.append(sid)
            return float("nan")
        return float(by_id[sid]["value"])

    numbers = {}
    for alias, spec in sorted(A.items()):
        if isinstance(spec, S):
            e = by_id.get(spec.sid)
            if e is None:
                missing.append(f"{alias} -> {spec.sid}")
                continue
            raw = e["value"]
            v = raw * spec.scale if isinstance(raw, (int, float)) else raw
            entry = {"display": spec.fmt.format(v) if isinstance(v, (int, float)) else str(v), "value": v,
                     "kind": spec.kind, "context": spec.context, "boundary": e.get("boundary", ""),
                     "date": e.get("date", ""), "image": (e.get("bitstream_hash") or "")[:10], "source": spec.sid}
        elif isinstance(spec, D):
            v = spec.fn(value)
            entry = {"display": spec.fmt.format(v), "value": v, "kind": spec.kind, "context": spec.context,
                     "boundary": "", "date": max((by_id[s].get("date", "") for s in spec.sources if s in by_id), default=""),
                     "image": "", "source": " + ".join(spec.sources)}
        else:
            entry = {"display": spec.fmt.format(spec.value) if not isinstance(spec.value, str) else spec.value,
                     "value": spec.value, "kind": spec.kind, "context": spec.context, "boundary": "",
                     "date": "", "image": "", "source": spec.source or "configuration arithmetic"}
        numbers[alias] = entry
    if missing:
        raise SystemExit("missing store entries:\n  " + "\n  ".join(sorted(set(missing))))
    return {"_comment": "Generated by tools/docs/export_numbers.py from results/paper_numbers.json. Do not edit.",
            "image": IMAGE, "numbers": numbers}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if docs/data/numbers.json is stale")
    args = ap.parse_args()
    data = build(json.loads(STORE.read_text()))
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is out of date; run {Path(__file__).relative_to(ROOT)}")
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {len(data['numbers'])} numbers to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
