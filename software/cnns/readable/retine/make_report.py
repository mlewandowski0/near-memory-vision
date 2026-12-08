"""Write ``build/readable/cnns/retine/REPORT.md`` and its figures: the measured RETINE CNN program, explained.

    PYTHONPATH=simulation:software/common .venv/bin/python software/cnns/readable/make_reports.py [--digits N]

Every number is computed here from the readable program, the cycle model, the weights and the reference, except the
board-measured times and the 45 nm bar, which are read from the cereals-benchmarks result files named beside them.
"""

from __future__ import annotations

from pathlib import Path

import cnn_common
import cnn_report
import numpy as np
from cnn_report import rel
from readable import cost, figures, paths, report

from . import layout, program, resident

LABEL = "RETINE CNN"
TITLE = "RETINE CNN (Lepecq et al. 2023, LeNet-5-like) on Cereals v1"

PURPOSES = {
    "load": "Four LDGs copy the input frame's four bit planes into `digit`: one 2 x 2 block of binary pixels per PE "
            "in the top-left 12 x 12 PEs.",
    "CONV1": "Replicate the block image into 16 regions of 12 x 12 PEs, gather each PE's 4 x 4 window from itself and "
             "three neighbours, add the region's resident weights where the pixels are set, requantise to 4 bits.",
    "CONV2": "Collect each quadrant's four channels, expand them so that every CONV2 patch holds its 5 x 5 x 4 window, "
             "compute 24 output channels per patch with broadcasts and bit-plane counters (100 inputs), and add the "
             "four quadrants' partial sums.",
    "FC1": "Rearrange the 4 x 4 x 24 map into five 2 x 8 blocks of patches, compute 30 outputs per patch over the 24 "
           "channels of its position (counters again), and add the 16 positions' partial sums.",
    "FC2": "In the 150 PEs that hold an FC1 output, ten products (offset by 128) with the resident weights; ten "
           "REDUCE.SUMs over those PEs.",
    "logits out": "BCAST.PE writes each sum into PE (k // 6, k % 6), one 8-bit SUBI removes the 150 x 128 offset, and "
                  "two launches of eight STGs capture the 16-bit logits, each followed by an UNLOAD.DRAM.",
}


def work_panels() -> tuple[list[tuple[str, np.ndarray]], list[list]]:
    r = resident
    loaded = (r.ROW < 12) & (r.COL < 12)
    windows = (r.PATCH_ROW < 8) & (r.PATCH_COL < 8) & (r.ROW % 6 <= 4) & (r.COL % 6 <= 4)
    logit_pes = np.zeros_like(loaded)
    for k in range(layout.FC2_OUTPUTS):
        logit_pes[k // 6, k % 6] = True
    n1, n2, n3, n4 = (int(m.sum()) for m in (r.CONV1_OUT, r.CONV2_PE, r.FC1_PE, r.FC1_OUT))
    panels = [
        (f"load: a 2 x 2 pixel block per PE\n({int(loaded.sum())} PEs)", loaded),
        (f"CONV1: 1 output per PE, region\n= channel ({n1:,} PEs)", r.CONV1_OUT),
        (f"CONV2 windows: 5 x 5 x 4 per\npatch ({int(windows.sum()):,} PEs)", windows),
        (f"CONV2: 24 channels per patch,\n100 inputs each ({n2:,} PEs)", r.CONV2_PE),
        (f"FC1: 30 outputs per patch,\n24 inputs each ({n3:,} PEs)", r.FC1_PE),
        (f"FC2: 10 products per FC1\noutput ({n4} PEs), REDUCE.SUM", r.FC1_OUT),
    ]
    table = [
        ["CONV1 16 x 4 x 4 /2, 4 bits", n1, "one output: its region's channel at one position", layout.CONV1_TAPS,
         n1 * layout.CONV1_TAPS],
        ["CONV2 24 x 5 x 5 x 16 /2, 4 bits", n2, "a partial sum of one output over one quadrant's 4 channels",
         layout.CONV2_INPUTS, n2 * layout.CONV2_INPUTS],
        ["FC1 384 -> 150, 4 bits", n3, "a partial sum of one output over the 24 channels of one position",
         layout.FC1_INPUTS, n3 * layout.FC1_INPUTS],
        ["FC2 150 -> 10", n4, "10 products of its FC1 output", layout.FC2_OUTPUTS, n4 * layout.FC2_OUTPUTS],
    ]
    return panels, table


def network_macs(p: dict) -> int:
    return int(np.asarray(p["w1"]).size * 11 * 11 + np.asarray(p["w2"]).size * 4 * 4 + np.asarray(p["w3"]).size
               + np.asarray(p["w4"]).size)


def main(digits: int = 1000) -> Path:
    out = paths.out_dir("cnns/retine")
    p = cnn_common.weights(program.NET)
    prog = program.build(p)
    lay = prog.layout
    board = cnn_report.board_numbers(program.NET, LABEL)
    accuracy = cnn_report.reference_accuracy(program.NET, fc2_4bit=True)
    published, published_src = cnn_report.published_accuracy(program.NET)
    check = cnn_common.functional_check(prog, program.NET, digits)
    widths = layout.accumulator_bits(p)
    doc = report.Report(TITLE)
    doc.para("A readable re-expression of the program measured on the KV260 for the paper's *RETINE CNN*, written "
             "with `cereals.KernelBuilder` (`software/cnns/readable/retine/`). Its words equal the measured "
             "program's on every launch (section 7). Modelled array cycles and measured board times are kept apart.")

    # 1 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("1. What the workload computes")
    w = {k: np.asarray(p[k]) for k in ("w1", "w2", "w3", "w4")}
    doc.para("One MNIST digit, its 24 x 24 centre binarised at 128 (by the host before the timed unit, as on every "
             "platform), is classified into ten logits by the LeNet-5-like CNN of the RETINE chip (Lepecq et al., "
             "Sensors 23(4):1909, 2023, Table 1), retrained as an integer network by cereals-benchmarks "
             "`chip_head_to_head` (the original weights are not released). Weights are 4-bit (-8 .. 7), activations "
             "4-bit (0 .. 15); each layer has one shared bias b and one shift n: `y = clip((acc + b) >> n, 0, 15)`.")
    doc.table(["Layer", "Operation", "Output", "Bias, shift", "MACs"], [
        ["CONV1", f"{w['w1'].shape[0]} filters 4 x 4, stride 2, binary input", "11 x 11 x 16",
         f"b1 = {int(p['b1'])}, n1 = {int(p['n1'])}", w["w1"].size * 121],
        ["CONV2", f"{w['w2'].shape[0]} filters 5 x 5 x 16, stride 2", "4 x 4 x 24",
         f"b2 = {int(p['b2'])}, n2 = {int(p['n2'])}", w["w2"].size * 16],
        ["FC1", f"{w['w3'].shape[1]} -> {w['w3'].shape[0]}", "150", f"b3 = {int(p['b3'])}, n3 = {int(p['n3'])}",
         w["w3"].size],
        ["FC2", f"{w['w4'].shape[1]} -> {w['w4'].shape[0]}; the class is the argmax of the sums", "10 logits", "",
         w["w4"].size],
    ], align="lllll")
    doc.para(f"Multiply-accumulates per digit: {network_macs(p):,}. Top-1 accuracy of the integer reference "
             f"(chip_head_to_head `nets.retine`) on the 10,000 MNIST test digits, computed here: "
             f"**{100 * accuracy['logits']:.2f}%** from the argmax of FC2's sums (what Cereals returns), "
             f"{100 * accuracy['out4']:.2f}% if FC2's output is also requantised to 4 bits as RETINE's Table 1 lists "
             f"it (published: {published}, {published_src}).")

    # 2 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("2. How it is mapped onto the array")
    doc.para("The digit is small (24 x 24 binary pixels), so the program spreads each layer's work over the array "
             "instead of one pixel per PE: every layer gives each busy PE one output (or one partial sum of an "
             "output), and the weights of that output are resident in that PE. Patches (6 x 6 PEs) matter here: "
             "BCAST.SELECT + BCAST.LOCAL copy one PE's value to the 36 PEs of its patch, in every patch at once.")
    doc.bullets([
        "**CONV1, binary input**: the 12 x 12 block image is copied to 16 regions of 12 x 12 PEs, one per channel; "
        "each pixel of the 4 x 4 window predicates one add of the 4-bit weight (sign-extended by XOP).",
        "**CONV2 and FC1, multiplication by counters**: a 4-bit weight is `-8 w3 + 4 w2 + 2 w1 + w0`; for every "
        "input, four predicated 8-bit adds into four counters (one per weight bit), and every 17 inputs the counters "
        "are added into the accumulator at plane offsets 0 .. 3 (the sign-bit counter subtracted).",
        "**Partial sums are folded by NEWS**: CONV2 adds its four quadrants (moves of 24 PEs), FC1 its 16 positions "
        "(moves of 6 to 24 PEs).",
        "**FC2** forms the 10 products in the 150 PEs that hold FC1's outputs (four predicated adds each), and "
        "REDUCE.SUM adds them, offset by 128 each to be unsigned, into the data buffer.",
        f"**Accumulator widths** are the worst case over all inputs, from the weights: CONV1 {widths['acc1']}, "
        f"CONV2 {widths['acc2']}, FC1 {widths['acc3']} bits.",
        f"**Resident data** (written once before the first digit, not timed): {lay.resident_planes} planes: the "
        "weights of all four layers placed in the PEs that use them, masks, and 8 zero planes. Nothing is carried "
        "from one digit to the next.",
    ])
    panels, table = work_panels()
    cnn_report.work_maps(panels, out / "work_map.png", title="RETINE CNN: the PEs each layer uses (blue)")
    doc.figure("work_map.png", "Which of the 60 x 60 PEs compute in each layer (faint lines: 6 x 6 patches)")
    doc.table(["Layer", "PEs computing", "Each PE computes", "MACs per PE", "MACs"],
              table + [["**total**", "", "", "", sum(r[4] for r in table)]], align="lrlrr")
    assert sum(r[4] for r in table) == network_macs(p)

    rows_cost = cost.cost_launches([(ln.stage, ln.name, ln.words) for ln in prog.launches])
    counts = cnn_report.type2_and_special(rows_cost)
    t2 = sum(v for k, v in counts.items() if k.startswith("T2."))
    doc.para("Instructions beyond plain bit-serial arithmetic, copies, NEWS and predicates (dynamic count per digit):")
    doc.table(["Instruction", "Count", "Used for"], [
        ["XOP", counts.get("XOP", 0), "narrow / sign-extended source of an ADD or SUB (weights, counter flushes)"],
        ["BCAST.SELECT + BCAST.LOCAL", f"{counts.get('BCAST.SELECT', 0)} + {counts.get('BCAST.LOCAL', 0)}",
         "one PE's input to its whole patch (CONV2: 100, FC1: 24); needs the image's indexed broadcast "
         "(`CEREALS_BCAST_INDEXED`)"],
        ["REDUCE.SUM", counts.get("REDUCE.SUM", 0), "FC2's sums over 150 PEs"],
        ["BCAST.PE", counts.get("BCAST.PE", 0), "write a reduced sum back into one PE"],
        ["PI.AND", counts.get("PI.AND", 0), "select the PE of one logit"],
        ["LDG / STG", f"{counts.get('LDG', 0)} / {counts.get('STG', 0)}", "the input frame / the two output frames"],
        ["Type-2 (MAC lanes: IMPORT, MAC, ...)", t2, "not used"],
    ], align="lrl")

    # 3 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("3. Memory map")
    fields = list(lay.fields.values())
    first_use = {}
    for launch_name, alive in layout.LIVE.items():
        for name in alive:
            first_use.setdefault(name, f"scratch from {launch_name}")
    figures.plane_map(cnn_report.plane_map_fields(fields, first_use), out / "plane_map.png",
                      title="RETINE CNN: PE memory map (same in every PE)", planes=cnn_common.V1.scratch_bits)
    doc.figure("plane_map.png", "Bit planes of every PE's memory; scratch rows are grouped by the launch that first "
                                "writes them (fields on different rows may share planes at different times)")
    used = max(f.stop for f in fields)
    doc.para(f"{used} of 1,024 planes are used; planes 0-{lay.resident_planes - 1} are resident, "
             f"{lay.resident_planes}-{used - 1} are scratch, re-used from launch to launch. `layout.LIVE` lists what "
             "holds a value during each launch; a test checks that those fields never share a plane.")
    cnn_report.field_table(doc, fields)
    doc.table(["Launch", "Fields holding a value"],
              [[f"`{k}`", ", ".join(f"`{n}`" for n in v)] for k, v in layout.LIVE.items()], align="ll")

    # 4 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("4. The program, stage by stage")
    stage_rows = []
    for stage in dict.fromkeys(ln.stage for ln in prog.launches):
        ls = [ln for ln in prog.launches if ln.stage == stage]
        stage_rows.append([stage, len(ls), ", ".join(f"`{ln.name}`" for ln in ls), PURPOSES[stage]])
    doc.table(["Stage", "Launches", "Kernels", "What it does"], stage_rows, align="lrll")
    figures.launch_timeline(rows_cost, out / "launch_timeline.png", title="RETINE CNN: the launches of one inference")
    doc.figure("launch_timeline.png", "Every launch of one inference on the cycle axis, one lane per stage")
    doc.para("The board's command list for one digit (`program.command_list()`; the host builds it once):")
    cnn_report.command_list_table(doc, prog.command_list())

    # 5, 6, 7 ───────────────────────────────────────────────────────────────────────────────────────────────────────
    rows = cnn_report.cycles_section(doc, out, prog.launches, LABEL)
    cnn_report.stage_detail(doc, prog.launches, PURPOSES,
                            also={"CONV1": ("CONV1: multiply-accumulate",), "CONV2": ("CONV2: counter flush",)})
    cnn_report.evidence_section(doc, program.NET, LABEL, prog, rows, check, board)

    # 8 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    by_part = cnn_report.cycles_by_part(prog.launches)
    by_layer = cnn_report.cycles_by_layer(by_part)
    command = sum(by_part.values())
    groups = {g: sum(r.cost.by_group()[g] for r in rows) for g in cost.GROUPS}
    news = groups["neighbour moves (NEWS)"]
    coll = groups["broadcasts and reductions"]
    conv2_mac = by_part["CONV2: multiply-accumulate"]
    fold = by_part["CONV2: add quadrants"] + by_part["FC1: add positions"]
    usage = max(int(m.sum()) for m in (resident.CONV1_OUT, resident.CONV2_PE, resident.FC1_PE))
    doc.section("8. Findings for the reviewer")
    doc.bullets([
        f"**The program is the measured one.** All {len(rows)} launches equal the board bundle word for word; the "
        "hardware repository's current code regenerates the bundle's `program.bin` hash exactly.",
        f"**'Only Type-1 instructions' holds in the sense of no MAC lane: the program has {t2} Type-2 "
        "instructions.** It relies, however, on the collective instructions of the paper's instruction table: "
        f"{counts.get('BCAST.SELECT', 0)} indexed patch broadcasts (BCAST.SELECT + BCAST.LOCAL, which the image has "
        f"only because it is built with `CEREALS_BCAST_INDEXED`), {counts.get('REDUCE.SUM', 0)} REDUCE.SUM and "
        f"{counts.get('BCAST.PE', 0)} BCAST.PE; broadcasts and reductions take {coll:,} cycles "
        f"({100 * coll / command:.1f}%). 'Uses no Type-2 (MAC-lane) instruction' would be exact.",
        f"**CONV2 is the largest layer** ({by_layer['CONV2']:,} cycles, {100 * by_layer['CONV2'] / command:.0f}%); "
        f"its counter loop costs {conv2_mac // layout.CONV2_INPUTS} cycles per input (SETP, BCAST.SELECT, a 4-bit "
        "BCAST.LOCAL, four MOVP + 8-bit ADD), for 24 output channels in each of 64 patches at once.",
        f"**A quarter of the time moves data**: NEWS moves take {news:,} cycles ({100 * news / command:.0f}%). "
        f"Folding the partial sums of CONV2 and FC1 alone takes {fold:,} cycles, mostly westward moves of 15-bit "
        "sums by 24 + 6 + 12 + 24 PEs (a westward NEWS costs b + 2 cycles, 17 here); replicating CONV1's input and "
        "building CONV2's windows take most of the rest.",
        f"**Array use peaks at {usage:,} of 3,600 PEs** ({100 * usage / cnn_common.SIDE ** 2:.0f}%, FC1); the input "
        f"occupies {(program.INPUT // 2) ** 2} PEs.",
        f"**Accuracy claim (98.73%)**: the integer reference gives {100 * accuracy['logits']:.2f}% on the 10,000 "
        "test digits from the argmax of FC2's sums, which is what the program returns (16-bit logits). RETINE's "
        f"Table 1 lists FC2's output as 4-bit; with that output the reference gives {100 * accuracy['out4']:.2f}%. "
        f"The board reproduced the reference on every checked logit of all 10,000 digits ({board.mismatches} "
        f"mismatches, `{rel(cnn_report.CNN_WORKLOADS / 'summary.csv')}`).",
        "**Input preprocessing is outside the timed unit** on every platform: the host receives the 24 x 24 centre "
        "already binarised; the timed unit packs it into 2 x 2 blocks (one byte per PE).",
        f"**Board time against array time**: the measured {board.unit_us:.2f} µs per digit is "
        f"{board.unit_us / (cnn_report.total_with_seams(rows) / cnn_report.CLOCK_HZ * 1e6):.2f} x the modelled "
        f"array time ({cnn_report.total_with_seams(rows) / cnn_report.CLOCK_HZ * 1e6:.2f} µs); the difference is the "
        "host's packing and DMA, the frame fetch, the two unloads and the command-list handling (section 7).",
    ] + ([f"**RETINE comparison**: published {board.published[1]:,.1f} µs ({board.published[0]}, "
          f"`{rel(cnn_report.FIGURE_VALUES)}`) against {board.figure_us:.2f} µs measured on the FPGA "
          f"({board.published[1] / board.figure_us:.1f} x) and {board.system_45nm_us:.2f} µs modelled at 45 nm. "
          "The paper's 'the RETINE CNN in 33 rather than 3,775 µs' is the 45 nm figure; '4.1 to 58 times faster' "
          f"for the soft logic matches the two CNNs ({board.published[1] / board.figure_us:.0f} x here)."]
         if board.published else []))
    doc.para("The paper's paragraph, for reference: " + cnn_report.paper_cnn_paragraph())

    cnn_report.provenance_section(doc, program.NET, [
        "CEREALS_HW=$PWD PYTHONPATH=simulation:software/common .venv/bin/python "
        "software/cnns/readable/deployed/export_deployed.py      # only to re-freeze the measured words",
        "PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/cnns/readable",
        f"PYTHONPATH=simulation:software/common .venv/bin/python software/cnns/readable/make_reports.py "
        f"--digits {digits}",
    ])
    return doc.write(out / "REPORT.md")
