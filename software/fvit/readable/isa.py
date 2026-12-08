"""Small instruction helpers on top of ``KernelBuilder``: the MAC lanes, tile loads, captures, and STG placement.

The MAC lanes (Type-2, ``docs/ISA.md`` section 4.6). Each patch has four int8 multiply-accumulate lanes with a 24-bit
accumulator each. Their operands are *packed words*: one plane of PEs 0..31 of the patch, four int8 lanes. Five
instructions are used here:

=================  ==========================================================================================  ======
instruction         what it does in every patch                                                                 cycles
=================  ==========================================================================================  ======
START              acc[l] = 32 (the rounding bias of the final shift by 6)                                       1
MAC a, b           acc[l] += a[l] * b[l]   (a, b: packed words)                                                  1
SCALE_CLIP d       d[l] = clip8(acc[l] >> 6)  (so d = clip8((32 + sum a b) >> 6), round half up)               1
IMPORT d, s        the slot s (8 planes, 36 int8 channels across the PEs) -> 9 packed words d .. d + 8         81
IMPORT.REPL.SEL    one packed word d = the selected PE's byte of slot s in all four lanes; the selection then   17
 d, s              advances by one PE (so a REPEAT makes 36 lane-replicated activation words from one slot)
EXPORT d, s        9 packed words s .. s + 8 -> the slot d                                                      80
=================  ==========================================================================================  ======

``KernelBuilder.type2`` emits all of them; the wrappers below only name the operands (``a``, ``b`` of a MAC are the
``rs1`` and ``rs2`` of the IR, encoded in the word's source and destination fields).

STG placement. An STG copies one plane of every PE into one bit of the capture memory, which a SPILL.CHIP later
drains into the on-chip store. After an STG the next STG has to wait for the capture fence (2 x 10 patches + 3 =
23 cycles). The deployed program hides these waits by *inserting* the STGs of a parked frame into the work of
another kernel, one every 23 cycles or more, at points where the predicate is all ones (an STG is predicated).
``place_stores`` is that pass (``fill_stg`` in ``fvit_iob.cpp``), reproduced exactly so that the words are
identical: it estimates each word's issue cycles with the C++ generator's own table (not ``cereals.timing``), and it
splits a one-word REPEAT where an STG falls due inside it.
"""

from __future__ import annotations

from dataclasses import replace

from cereals import KernelBuilder
from cereals.program import Register
from sim.simulator_ir import (Instruction, InstructionKind, PredicateStateOp, RepeatLevel, Type2Op,
                              apply_repeat_offsets)

from layout import PATCHES


# ── the MAC lanes ─────────────────────────────────────────────────────────────────────────────────────────────────
def start(b: KernelBuilder) -> None:
    b.type2(Type2Op.START)


def mac(b: KernelBuilder, a: Register, w: Register) -> None:
    """acc += a * w, lane by lane (a: the activation word, w: the weight / key / value word)."""
    b.type2(Type2Op.MAC, rs1=a, rs2=w)


def scale_clip(b: KernelBuilder, dst: Register) -> None:
    b.type2(Type2Op.SCALE_CLIP, rd=dst)


def import_words(b: KernelBuilder, dst: Register, src_slot: Register) -> None:
    """Corner turn: a slot of bit planes -> 9 packed words (dense IMPORT, 81 cycles)."""
    b.type2(Type2Op.IMPORT_T1, rd=dst, rs1=src_slot)


def import_replicated(b: KernelBuilder, dst: Register, src_slot: Register) -> None:
    """One lane-replicated word from the BCAST.SELECT PE's byte of a slot (IMPORT.REPL.SEL, 17 cycles)."""
    b.type2(Type2Op.IMPORT_REPL_SEL, rd=dst, rs1=src_slot)


def export_words(b: KernelBuilder, dst_slot: Register, src: Register) -> None:
    """Corner turn back: 9 packed words -> a slot of bit planes (EXPORT, 80 cycles)."""
    b.type2(Type2Op.EXPORT_T1, rd=dst_slot, rs1=src)


# ── tile loads ────────────────────────────────────────────────────────────────────────────────────────────────────
def load_tile_run(b: KernelBuilder, dst: Register, band: int, first_bit: int) -> None:
    """LDG.TILE: bits ``first_bit ..`` of tile band ``band`` -> the planes of ``dst`` (one per bit).

    A tile frame is 6 rows x 60 bytes; band t is the 6 x 6 bytes above patch column t, and every patch row receives
    the same band, so one LDG.TILE gives *every* patch the same plane (PE p gets bit i of byte p of the band). Word j
    of a frame of packed words lives at band j // 8, bit j % 8. A run of 2..8 consecutive bits is one burst (count + 2
    cycles); a single bit uses the original one-plane form (3 cycles), as the deployed generator does.
    """
    b.load_tile(dst, band, first_bit=first_bit, burst=dst.bits > 1)


def load_tile_words(b: KernelBuilder, dst_words: list[Register], first_word: int = 0) -> None:
    """Words ``first_word .. first_word + n - 1`` of a fetched tile frame -> the planes ``dst_words`` (one each).

    Consecutive words in one band that go to consecutive planes become one burst."""
    i, n = 0, len(dst_words)
    while i < n:
        j = first_word + i
        count = 1
        while (i + count < n and (j + count) // 8 == j // 8
               and dst_words[i + count].address == dst_words[i].address + count):
            count += 1
        run = Register(dst_words[i].address, count, f"{dst_words[i].name}+{count}")
        b.load_tile(_owned(b, run), j // 8, first_bit=j % 8, burst=count > 1)
        i += count


def _owned(b: KernelBuilder, run: Register) -> Register:
    """``run`` as a view of the builder's register that contains it (KernelBuilder accepts only its own)."""
    for reg in b.registers.values():
        if reg.address <= run.address and run.stop <= reg.stop:
            return reg.view(run.address - reg.address, run.bits)
    raise ValueError(f"planes {run.address}..{run.stop} are not in a register of {b.name}")


def capture(src: Register, bit: int) -> Instruction:
    """STG: plane ``src`` of every PE -> bit ``bit`` of the capture memory (returned, not emitted).

    ``KernelBuilder.store_u8`` captures a register's planes into bits 0, 1, ...; here a single plane goes to an
    arbitrary bit, and the instruction is returned so that ``place_stores`` can insert it later."""
    return Instruction(InstructionKind.STG, rs1=src.address, bits=1, imm=bit)


# ── STG placement (fill_stg) ──────────────────────────────────────────────────────────────────────────────────────
CAPTURE_FENCE = 2 * PATCHES + 3          # cycles an STG blocks the next STG at 10 x 10 patches


def generator_issue_cycles(word: int) -> int:
    """Issue cycles of a word as the C++ generator estimates them (``word_cost``; waits ignored, REPEAT 0)."""
    family, op, bits = (word >> 24) & 7, (word >> 20) & 15, ((word >> 27) & 31) + 1
    if word == 0:
        return 1
    if family in (0, 1):
        return bits
    if family == 3:
        return bits + 2 if op == 3 else bits          # NEWS west pays the pipelined-west latency
    if family in (4, 5):
        return 1
    if family == 6:
        if op == 0:
            if (word >> 6) & 1:
                return bits + 2 if (word >> 7) & 1 else 3
            return PATCHES + 2
        if op in (1, 2):
            return PATCHES + 1
        if op in (4, 8):
            return bits + 1
        if op == 13:
            return 1
        if op in (6, 7):
            return 0
        return bits
    if family == 7:
        return 17 if op in (4, 5, 7, 8) else 1
    return 1


def place_stores(b: KernelBuilder, start_index: int, stores: list[Instruction]) -> None:
    """Insert the STGs ``stores`` into ``b``'s program from instruction ``start_index`` on, in order.

    Rule: an STG is placed before the next instruction once (a) the predicate is all ones and (b) at least
    ``CAPTURE_FENCE`` estimated cycles have issued since the previous STG (the first one is due at once). A one-word
    REPEAT L0 loop is split into shorter loops so that an STG can sit between its iterations; other loops are kept
    whole. STGs left over go at the end (after a SETP if the predicate is not all ones). Only the positions change:
    the kernel computes the same values.
    """
    program = b.program.instructions
    words = [ins.encode_rtl() for ins in program]
    out = list(program[:start_index])
    pred_all = True
    for word in words[:start_index]:
        if (word >> 24) & 7 == 4:
            pred_all = (word >> 20) & 15 == 0                  # SETP; anything else sets a data predicate
    gap, queue = 1 << 20, list(stores)

    def due() -> bool:
        return bool(queue) and pred_all and gap >= CAPTURE_FENCE

    i = start_index
    while i < len(program):
        word, ins = words[i], program[i]
        if ins.kind == InstructionKind.REPEAT:
            iterations, body = ins.metadata["iterations"], ins.metadata["body_length"]
            stride = program[i + 1]
            if body == 1 and ins.op == RepeatLevel.L0:                # split a one-word loop where an STG falls due
                cost = generator_issue_cycles(words[i + 2])
                d_stride = stride.metadata.get("destination_stride", 0)
                s_stride = stride.metadata.get("source_stride", 0)
                done = 0
                while done < iterations:
                    if due():
                        out.append(queue.pop(0))
                        gap = 0
                        continue
                    n = iterations - done
                    if queue and pred_all:
                        n = min(n, max(1, (CAPTURE_FENCE - gap + cost - 1) // cost))
                    out.append(replace(ins, metadata={**ins.metadata, "iterations": n}))
                    out.append(stride)
                    out.append(apply_repeat_offsets(program[i + 2], done * d_stride, done * s_stride))
                    done += n
                    gap += n * cost
                i += 3
                continue
            if due():
                out.append(queue.pop(0))
                gap = 0
            out.extend(program[i:i + 2 + body])
            gap += iterations * sum(generator_issue_cycles(w) for w in words[i + 2:i + 2 + body])
            i += 2 + body
            continue
        if due():
            out.append(queue.pop(0))
            gap = 0
        out.append(ins)
        if (word >> 24) & 7 == 4:
            pred_all = (word >> 20) & 15 == 0
        gap += generator_issue_cycles(word)
        i += 1
    if queue and not pred_all:
        out.append(Instruction(InstructionKind.PREDICATE_STATE, op=PredicateStateOp.SET, bits=1))
    out.extend(queue)
    b.program.instructions[:] = out
