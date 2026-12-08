"""Write ``build/readable/cnns/mnist/REPORT.md`` and its figures: the measured MNIST CNN program, explained.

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
from readable import figures, paths, report

from . import layout, program, resident

LABEL = "MNIST CNN"          # the paper's name (figure_values.csv group)
TITLE = "MNIST CNN (Bose et al., ECCV 2020, two-layer) on Cereals v1"

PURPOSES = {
    "load": "Eight LDGs copy the input frame's 8 bit planes into `tap11`: one grey pixel per PE in the top-left "
            "32 x 32 PEs.",
    "CONV + pool": "The whole first layer in one launch: the 16 window taps by NEWS, the shared partial sums and the "
                   "box sum, then for each of the 64 channels its convolution (Box - 2 x subset sum), ReLU to 3 bits, "
                   "4 x 4 max pooling by shift and compare, and the move of the 64 pooled values into their FC slot.",
    "FC": "Ten outputs, each: in every PE, 32 + its four inputs added or subtracted under the resident +1 / -1 "
          "masks; REDUCE.SUM over the 1,024 digit PEs into data-buffer slot o.",
    "logits out": "BCAST.PE writes each of the ten sums into PE (k // 6, k % 6), one bit flip removes the 2^15 "
                  "offset, and two launches of eight STGs capture the 16-bit logits, each followed by an UNLOAD.DRAM.",
}


def work_panels() -> tuple[list[tuple[str, np.ndarray]], list[list]]:
    """Which PEs compute in each layer, and the per-layer table (PEs, values and MACs per PE)."""
    digit = resident.IN_DIGIT
    corners = digit & (resident.ROW % layout.POOL == 0) & (resident.COL % layout.POOL == 0)
    logit_pes = np.zeros_like(digit)
    for k in range(layout.CLASSES):
        logit_pes[k // 6, k % 6] = True
    n = int(digit.sum())
    conv_macs = layout.CHANNELS * 16
    fc_macs = layout.CLASSES * layout.SLOTS
    panels = [
        (f"load: 1 grey pixel per PE\n({n:,} PEs)", digit),
        (f"CONV: 64 channels x 16 taps\nper PE ({n:,} PEs)", digit),
        (f"POOL: block maxima at block\ncorners ({int(corners.sum())} PEs x 64 ch.)", corners),
        (f"FC inputs: 4 pooled values\nper PE ({n:,} PEs)", digit),
        (f"FC: 10 outputs x 4 inputs per PE,\nthen REDUCE.SUM ({n:,} PEs)", digit),
        (f"logits: logit k at PE (k//6, k%6)\n({layout.CLASSES} PEs)", logit_pes),
    ]
    table = [
        ["CONV 64 x 4 x 4, +-1, ReLU, 3 bits", n, "1 pixel, all 64 channels in turn", conv_macs, n * conv_macs],
        ["max pool 4 x 4", int(corners.sum()), "64 maxima (one block, all channels)", 0, 0],
        ["FC 4,096 -> 10, ternary", n, "4 inputs, 10 partial sums", fc_macs, n * fc_macs],
    ]
    return panels, table


def network_macs(p: dict) -> int:
    w1, w2 = np.asarray(p["w1"]), np.asarray(p["w2"])
    return int(w1.size * layout.IMAGE * layout.IMAGE + w2.size)


def main(digits: int = 1000) -> Path:
    out = paths.out_dir("cnns/mnist")
    p = cnn_common.weights(program.NET)
    prog = program.build(p)
    lay, plan = prog.layout, prog.plan
    board = cnn_report.board_numbers(program.NET, LABEL)
    accuracy = cnn_report.reference_accuracy(program.NET)
    published, published_src = cnn_report.published_accuracy(program.NET)
    check = cnn_common.functional_check(prog, program.NET, digits)
    doc = report.Report(TITLE)
    doc.para("A readable re-expression of the program measured on the KV260 for the paper's *MNIST CNN*, written "
             "with `cereals.KernelBuilder` (`software/cnns/readable/mnist/`). Its words equal the measured program's "
             "on every launch (section 7). Modelled array cycles and measured board times are kept apart.")

    # 1 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("1. What the workload computes")
    w1, w2 = np.asarray(p["w1"]), np.asarray(p["w2"])
    doc.para(f"One MNIST digit, rescaled to {layout.IMAGE} x {layout.IMAGE} 8-bit grey (bilinear, by the host before "
             "the timed unit, as on every platform), is classified into ten logits. The network is the two-layer "
             "network of Bose et al. (ECCV 2020, section 6.2), retrained as an integer network by cereals-benchmarks "
             "`chip_head_to_head` (the original weights are not released):")
    doc.table(["Layer", "Operation", "Output", "Weights", "MACs"], [
        ["CONV", f"{w1.shape[0]} filters {w1.shape[2]} x {w1.shape[3]}, stride 1, padding 1 before / 2 after",
         f"{layout.IMAGE} x {layout.IMAGE} x {w1.shape[0]}", f"{sorted(np.unique(w1).tolist())}",
         w1.size * layout.IMAGE ** 2],
        ["ReLU, 3 bits", f"y = clip(conv >> {prog.shift}, 0, 7)", "", "", 0],
        ["max pool", "4 x 4, stride 4", f"8 x 8 x {w1.shape[0]}", "", 0],
        ["FC", f"{w2.shape[1]:,} -> {w2.shape[0]}; the class is the argmax", f"{w2.shape[0]} logits",
         f"{sorted(np.unique(w2).tolist())}", w2.size],
    ], align="lllll")
    doc.para(f"Multiply-accumulates per digit: {network_macs(p):,}. No biases. Top-1 accuracy of the integer "
             f"reference (chip_head_to_head `nets.bose2l`) on the 10,000 MNIST test digits, computed here: "
             f"**{100 * accuracy['logits']:.2f}%** (published for the original network: {published}, "
             f"{published_src}).")

    # 2 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("2. How it is mapped onto the array")
    doc.para("One pixel per PE: the digit occupies the top-left 32 x 32 PEs (1,024 of 3,600; no virtual patching). "
             "Every PE runs the same instruction stream, so a layer is computed for all pixels at once, one channel "
             "after another.")
    doc.bullets([
        "**CONV without multiplications.** With +-1 weights, `conv_c = Box - 2 * sum of the taps whose weight is -1` "
        "(or the +1 taps, negated, when they are fewer), where Box is the 4 x 4 box sum; `x2` is a plane offset. "
        f"Sums that several channels share are computed once: {len(plan.terms)} shared terms, after which a channel "
        f"adds {min(len(i) for i in plan.channel_items)} to {max(len(i) for i in plan.channel_items)} items "
        f"(mean {np.mean([len(i) for i in plan.channel_items]):.2f}) instead of up to 8 taps. The CONV weights are "
        "therefore not stored in the PEs: they are the program (which registers it adds).",
        "**The 16 taps** of the 4 x 4 window are 15 one-PE NEWS moves of the digit; the zeros moved in at the edge "
        "are the padding.",
        "**ReLU and 3 bits** are two predicated MOVIs (saturate where a high plane is set, zero where the sign is "
        "set); the shift is a plane offset.",
        "**Max pooling** compares the image with itself moved by 1 and 2 PEs (columns, then rows): the top-left PE of "
        "each 4 x 4 block ends with the block's maximum. The 64 maxima of a block are then spread over its 16 PEs, "
        "four 3-bit slots each: the 4,096 FC inputs live four per PE.",
        "**FC** uses 80 resident one-bit masks (weight +1, weight -1, per output and slot): each PE adds or subtracts "
        "its inputs, and REDUCE.SUM adds the 1,024 PEs through the reduction tree into the data buffer.",
        "**Resident data** (written once by the host before the first digit, not timed): "
        f"{lay.resident_planes} planes, the FC masks, the pooling masks and zero planes that must stay zero above the "
        "bits the program writes. Nothing is carried from one digit to the next.",
    ])
    panels, table = work_panels()
    cnn_report.work_maps(panels, out / "work_map.png", title="MNIST CNN: the PEs each layer uses (blue)")
    doc.figure("work_map.png", "Which of the 60 x 60 PEs compute in each layer (faint lines: 6 x 6 patches)")
    doc.table(["Layer", "PEs computing", "Each PE holds / computes", "MACs per PE", "MACs"],
              table + [["**total**", "", "", "", sum(r[4] for r in table)]], align="lrlrr")
    assert sum(r[4] for r in table) == network_macs(p)

    rows_cost = cnn_report.cost.cost_launches([(ln.stage, ln.name, ln.words) for ln in prog.launches])
    counts = cnn_report.type2_and_special(rows_cost)
    t2 = sum(v for k, v in counts.items() if k.startswith("T2."))
    doc.para("Instructions beyond plain bit-serial arithmetic, copies, NEWS and predicates (dynamic count per digit):")
    doc.table(["Instruction", "Count", "Used for"], [
        ["XOP", counts.get("XOP", 0), "narrow source / three-address prefix of an ADD, SUB or MOV"],
        ["REDUCE.SUM", counts.get("REDUCE.SUM", 0), "the FC layer's sum over the 1,024 PEs"],
        ["BCAST.PE", counts.get("BCAST.PE", 0), "write a reduced sum back into one PE"],
        ["PI.AND", counts.get("PI.AND", 0), "select the PE of one logit"],
        ["LDG / STG", f"{counts.get('LDG', 0)} / {counts.get('STG', 0)}", "the input frame / the two output frames"],
        ["NEG", counts.get("NEG", 0), "channels that subtract their +1 taps"],
        ["Type-2 (MAC lanes: IMPORT, MAC, ...)", t2, "not used"],
    ], align="lrl")

    # 3 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("3. Memory map")
    fields = list(lay.fields.values())
    scratch = {f.name: "scratch (one channel, FC, logits)" for f in fields if f.name not in lay.resident}
    figures.plane_map(cnn_report.plane_map_fields(fields, scratch), out / "plane_map.png",
                      title="MNIST CNN: PE memory map (same in every PE)", planes=cnn_common.V1.scratch_bits)
    doc.figure("plane_map.png", "Bit planes of every PE's memory (1,024 planes; plane 999 is reserved)")
    used = max(f.stop for f in fields)
    doc.para(f"{used} of 1,024 planes are used; planes 0-{lay.resident_planes - 1} are resident (written by the host "
             f"before the first digit), {used - lay.resident_planes} are scratch. Register widths of the convolution "
             "come from the plan: an 8-bit tap needs "
             f"{plan.need[0]} planes because three-address adds read it at the width of their result.")
    cnn_report.field_table(doc, fields)

    # 4 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    doc.section("4. The program, stage by stage")
    stage_rows = []
    for stage in dict.fromkeys(ln.stage for ln in prog.launches):
        ls = [ln for ln in prog.launches if ln.stage == stage]
        stage_rows.append([stage, len(ls), ", ".join(f"`{ln.name}`" for ln in ls), PURPOSES[stage]])
    doc.table(["Stage", "Launches", "Kernels", "What it does"], stage_rows, align="lrll")
    figures.launch_timeline(rows_cost, out / "launch_timeline.png", title="MNIST CNN: the launches of one inference")
    doc.figure("launch_timeline.png", "Every launch of one inference on the cycle axis, one lane per stage")
    doc.para("The board's command list for one digit (`program.command_list()`; the host builds it once):")
    cnn_report.command_list_table(doc, prog.command_list())

    # 5, 6, 7 ───────────────────────────────────────────────────────────────────────────────────────────────────────
    rows = cnn_report.cycles_section(doc, out, prog.launches, LABEL)
    cnn_report.stage_detail(doc, prog.launches, PURPOSES,
                            also={"CONV + pool": ("CONV: shared sums and box", "CONV: channel sums")})
    cnn_report.evidence_section(doc, program.NET, LABEL, prog, rows, check, board)

    # 8 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
    by_part = cnn_report.cycles_by_part(prog.launches)
    command = sum(by_part.values())
    pool = by_part["POOL: 4 x 4 maximum"]
    conv_sums = sum(c for k, c in by_part.items() if k.startswith("CONV: ") and "ReLU" not in k)
    collective = sum(c for k, c in counts.items() if k in ("REDUCE.SUM", "BCAST.PE"))
    coll_cycles = sum(c for r in rows for m, c in r.cost.by_mnemonic if m in ("REDUCE.SUM", "BCAST.PE"))
    conv_launch = next(ln for ln in prog.launches if ln.name == "conv")
    store_cycles = sum(c for r, ln in zip(rows, prog.launches) if ln.unload for c in [r.cost.command_cycles])
    doc.section("8. Findings for the reviewer")
    doc.bullets([
        f"**The program is the measured one.** All {len(rows)} launches equal the board bundle word for word; the "
        "hardware repository's current code regenerates the bundle's `program.bin` hash exactly.",
        f"**'Only Type-1 instructions' (paper, section CNNs) holds in the sense of no MAC lane: the program has "
        f"{t2} Type-2 instructions.** It is not only Type-1 in the sense of the paper's instruction table, whose "
        f"classes it also uses: {counts.get('REDUCE.SUM', 0)} REDUCE.SUM and {counts.get('BCAST.PE', 0)} BCAST.PE "
        f"(collective, {coll_cycles:,} cycles, {100 * coll_cycles / command:.1f}% of the array cycles, "
        f"{collective} instructions), {counts.get('LDG', 0)} LDG and {counts.get('STG', 0)} STG (I/O), and "
        f"{counts.get('XOP', 0):,} XOP prefixes (a Cereals v1 addition). 'Uses no Type-2 (MAC-lane) "
        "instruction' would be exact.",
        f"**The CONV weights are compiled into the instruction stream.** The {len(conv_launch.words):,}-word CONV "
        "kernel is specific "
        "to these filters (which registers are added); new weights need a new program, not new resident data. "
        "Only the FC weights are resident.",
        f"**Max pooling costs more than the convolution's additions**: {pool:,} cycles against {conv_sums:,} for "
        "taps, shared sums and channel sums. Pooling is done by shift-and-compare at every PE for every channel "
        f"(four 3-bit moves, a 4-bit subtraction and a predicated copy per step, {pool // layout.CHANNELS} cycles per "
        "channel), and only the 64 "
        "block corners keep a useful result.",
        f"**The array is {100 * int(resident.IN_DIGIT.sum()) / cnn_common.SIDE ** 2:.0f}% used**: "
        f"{int(resident.IN_DIGIT.sum()):,} of 3,600 PEs compute; a second 32 x 32 digit "
        "does not fit beside the first in a 60 x 60 array without virtual patching.",
        f"**Output costs**: the two output launches (10 BCAST.PE, the offset removal, and 16 STGs because a logit "
        f"is 16 bits and a frame carries 8) take {store_cycles:,} cycles ({100 * store_cycles / command:.1f}%); "
        "the 2^15 offset of the FC sums is removed by inverting one plane.",
        f"**Accuracy claim (98.35%)**: the integer reference gives {100 * accuracy['logits']:.2f}% on the 10,000 "
        f"test digits (computed here). The board reproduced the reference on every checked logit of all 10,000 "
        f"digits ({board.mismatches} mismatches, `{rel(cnn_report.CNN_WORKLOADS / 'summary.csv')}`), so this is "
        "also the accuracy of the measured program. As the paper says, it is a retrained network: the activations "
        "are 3-bit digital where Bose et al.'s are analogue, and the 32 x 32 rescaling is chip_head_to_head's "
        "choice.",
        f"**Board time against array time**: the measured {board.unit_us:.2f} µs per digit is "
        f"{board.unit_us / (cnn_report.total_with_seams(rows) / cnn_report.CLOCK_HZ * 1e6):.2f} x the modelled "
        f"array time ({cnn_report.total_with_seams(rows) / cnn_report.CLOCK_HZ * 1e6:.2f} µs); the difference is the "
        "host's packing and DMA, the frame fetch, the two unloads and the command-list handling (section 7).",
    ] + ([f"**SCAMP-5 comparison**: published {board.published[1]:.0f} µs ({board.published[0]}, "
          f"`{rel(cnn_report.FIGURE_VALUES)}`) against {board.figure_us:.2f} µs measured on the FPGA "
          f"({board.published[1] / board.figure_us:.2f} x) and {board.system_45nm_us:.2f} µs modelled at 45 nm "
          f"({board.published[1] / board.system_45nm_us:.2f} x). The paper's '8.1 times faster than SCAMP-5' is "
          "the 45 nm figure; its 'even the soft logic implementation is 4.1 to 58 times faster' matches this "
          "network (4.1 x) and the RETINE CNN (see its report), not DIP, after which the sentence stands."]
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
