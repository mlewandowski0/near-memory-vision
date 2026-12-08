"""Calibrated command-cycle model for the deployed CEREALS sequencer.

The functional backend computes values.  This module separately models the
RTL command boundary from accepted CMD_EXECUTE through READY/DONE, including
production-driver instruction insertion and asynchronous resource fences.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .config import FabricConfig
from .memory import ArrayBufferProfile, profile_array_buffers


@dataclass(frozen=True)
class DecodedWord:
    word: int
    bits: int
    family: int
    op: int
    destination: int
    source: int
    nop: bool

    @property
    def name(self) -> str:
        if self.nop:
            return "NOP"
        families = {
            0: "TYPE1",
            1: "TYPE1_IMM",
            2: "REDUCE",
            3: "NEWS",
            4: "PREDICATE",
            5: "PREDICATE_IMM",
            6: "SPECIAL",
            7: "TYPE2",
        }
        return f"{families.get(self.family, 'UNKNOWN')}.{self.op}"


@dataclass(frozen=True)
class DeploymentWord:
    pc: int
    word: int
    decoded: DecodedWord
    source_pc: int | None
    label: str | None
    inserted_reason: str | None = None
    repeat_cached: bool = False
    fetch_pc: int | None = None          # physical word address (expanded streams)


@dataclass(frozen=True)
class CycleStep:
    pc: int
    source_pc: int | None
    label: str | None
    instruction: str
    word: int
    start_cycle: int
    wait_cycles: int
    prefetch_wait_cycles: int
    resource_wait_cycles: int
    issue_cycles: int
    end_cycle: int
    capture_ready_cycle: int
    reduction_ready_cycle: int
    inserted_reason: str | None = None
    memory_action: str | None = None
    buffer_operations: int = 0
    pe_bit_operations: int = 0
    repeat_cached: bool = False


@dataclass(frozen=True)
class TimingReport:
    kernel: str
    target: str
    clock_hz: float
    source_words: int
    deployment_words: int
    inserted_words: int
    launch_cycles: int
    issue_cycles: int
    wait_cycles: int
    prefetch_wait_cycles: int
    resource_wait_cycles: int
    completion_fence_cycles: int
    command_cycles: int
    steps: tuple[CycleStep, ...]
    memory: ArrayBufferProfile
    warnings: tuple[str, ...] = ()

    @property
    def seconds(self) -> float:
        return self.command_cycles / self.clock_hz

    def to_dict(self) -> dict:
        return asdict(self) | {"seconds": self.seconds}

    def write_json(self, path: str | Path) -> None:
        """Write the complete schedule and aggregate counters as JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    def write_csv(self, path: str | Path) -> None:
        """Write one reviewable timing row per deployed instruction."""
        rows = [asdict(step) for step in self.steps]
        with Path(path).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def format(self) -> str:
        rows = [
            f"kernel: {self.kernel}; target: {self.target}",
            (
                f"command: {self.command_cycles:,} cycles ({self.seconds * 1e6:.3f} us); "
                f"issue: {self.issue_cycles:,}; prefetch waits: {self.prefetch_wait_cycles:,}; "
                f"resource waits: {self.resource_wait_cycles:,}; completion fence: "
                f"{self.completion_fence_cycles:,}; READY notification: {self.launch_cycles:,}"
            ),
            (
                f"program: {self.source_words} source words -> {self.deployment_words} deployed "
                f"({self.inserted_words} inserted); {len(self.steps)} dynamic macro-word executions"
            ),
        ]
        if self.warnings:
            rows.extend(f"warning: {warning}" for warning in self.warnings)
        return "\n".join(rows)

    def table(self) -> str:
        rows = ["pc  src  start  fetch  resource  issue    end  cache  instruction / label"]
        for step in self.steps:
            src = "-" if step.source_pc is None else str(step.source_pc)
            name = step.instruction
            if step.label:
                name += f" ; {step.label}"
            if step.inserted_reason:
                name += f" [{step.inserted_reason}]"
            rows.append(
                f"{step.pc:>2}  {src:>3}  {step.start_cycle:>5}  "
                f"{step.prefetch_wait_cycles:>5}  {step.resource_wait_cycles:>8}  "
                f"{step.issue_cycles:>5}  {step.end_cycle:>5}  "
                f"{'loop' if step.repeat_cached else '-':>5}  {name}"
            )
        return "\n".join(rows)

    def memory_table(self) -> str:
        """Show internal LDG/STG buffer work and per-instruction attribution."""
        rows = [
            self.memory.format(),
            "",
            "pc  action  buffer operations  PE-bit operations  instruction / label",
        ]
        for step in self.steps:
            if step.memory_action is None:
                continue
            name = step.instruction + (f" ; {step.label}" if step.label else "")
            rows.append(
                f"{step.pc:>2}  {step.memory_action:<6}  {step.buffer_operations:>17,}  "
                f"{step.pe_bit_operations:>17,}  {name}"
            )
        return "\n".join(rows)


_GAP_PLANE = 999
_GAP_WORD = (1 << 24) | (0xF << 20) | (_GAP_PLANE << 10)
_GUARD_WORD = (1 << 27) | (4 << 24)


def _overlap(a: int, length_a: int, b: int, length_b: int) -> bool:
    return length_a > 0 and length_b > 0 and a < b + length_b and b < a + length_a


def decode_word(word: int, config: FabricConfig) -> DecodedWord:
    word &= 0xFFFFFFFF
    raw_bits = (word >> 27) & 0x1F
    family = (word >> 24) & 0x7
    op = (word >> 20) & 0xF
    destination = (word >> 10) & 0x3FF
    source = word & 0x3FF
    tile_ldg = (
        config.ldg_tile_burst
        and family == 6
        and op == 0
        and (source & 0xC0) == 0xC0
    )
    swept = (
        family in (0, 1, 2, 3)
        or tile_ldg
        or (family == 6 and (op in (3, 4, 5, 8, 9, 10, 11, 12, 14)))
    )
    bits = raw_bits + 1 if swept else 1
    return DecodedWord(word, bits, family, op, destination, source, word == 0)


def _reads(decoded: DecodedWord) -> tuple[tuple[int, int], ...]:
    if decoded.nop:
        return ()
    d = decoded
    if d.family == 0:
        return ((d.source, d.bits), (d.destination, d.bits))
    if d.family == 1:
        return ((d.destination, d.bits),)
    if d.family in (2, 3):
        return ((d.source, d.bits),)
    if d.family in (4, 5):
        return ((d.source, 1),)
    if d.family == 6:
        if d.op in (1, 2):
            return ((d.destination, 1),)
        if d.op in (3, 4, 5) or d.op in (9, 10, 11, 12, 14):
            return ((d.source, d.bits),)
        return ()
    if d.family == 7:
        return ((d.source, 9), (d.destination, 9))
    return ()


def _reads_overlap(decoded: DecodedWord, destination: int, bits: int) -> bool:
    return any(_overlap(destination, bits, start, width) for start, width in _reads(decoded))


def _is_mov_producer(decoded: DecodedWord) -> bool:
    return not decoded.nop and decoded.family == 0 and decoded.op == 0xF


def _is_ldg_stg(decoded: DecodedWord) -> bool:
    return not decoded.nop and decoded.family == 6 and decoded.op <= 2


def apply_driver_transform(
    words: Sequence[int],
    config: FabricConfig,
    *,
    labels: Sequence[str | None] | None = None,
) -> tuple[tuple[DeploymentWord, ...], tuple[str, ...]]:
    """Mirror the production driver's raw-word hazard transform.

    REPEAT headers and their stride words are copied as an indivisible pair.
    A required MOV hazard gap is placed outside a loop body; hazards wholly
    inside a body are reported because inserting a word would invalidate the
    encoded body length and loop addressing.
    """
    labels = tuple(labels or (None,) * len(words))
    if len(labels) != len(words):
        raise ValueError("labels must match the source word count")
    output: list[DeploymentWord] = []
    warning_count = 0

    def append(word: int, source_pc: int | None, label: str | None, reason: str | None = None):
        output.append(
            DeploymentWord(
                pc=len(output),
                word=int(word) & 0xFFFFFFFF,
                decoded=decode_word(word, config),
                source_pc=source_pc,
                label=label,
                inserted_reason=reason,
            )
        )

    decoded = [decode_word(word, config) for word in words]
    if decoded and _is_ldg_stg(decoded[0]):
        append(_GUARD_WORD, None, None, "leading IMEM guard")

    producer: tuple[int, int, int] | None = None
    body_ends: list[int] = []
    pc = 0
    while pc < len(words):
        while body_ends and pc >= body_ends[-1]:
            body_ends.pop()
        body_id = body_ends[-1] if body_ends else -1
        item = decoded[pc]

        if item.family == 6 and item.op in (6, 7):
            if pc + 1 >= len(words):
                raise ValueError(f"REPEAT header at source pc {pc} has no stride word")
            body_length = item.source + 1
            body_start = pc + 2
            body_end = body_start + body_length
            if body_end > len(words):
                raise ValueError(f"REPEAT body at source pc {pc} exceeds the program")
            if config.driver_mov_gaps and producer is not None:
                destination, bits, _ = producer
                if body_start < len(words) and _reads_overlap(decoded[body_start], destination, bits):
                    append(_GAP_WORD, None, None, "production MOV hazard gap")
            producer = None

            if config.driver_mov_gaps:
                unsafe = False
                for producer_pc in range(body_start, body_end):
                    candidate = decoded[producer_pc]
                    if not _is_mov_producer(candidate):
                        continue
                    if any(
                        reader_pc != producer_pc
                        and _reads_overlap(decoded[reader_pc], candidate.destination, candidate.bits)
                        for reader_pc in range(body_start, body_end)
                    ):
                        unsafe = True
                        break
                warning_count += int(unsafe)

            append(words[pc], pc, labels[pc])
            append(words[pc + 1], pc + 1, labels[pc + 1], "REPEAT stride word")
            body_ends.append(body_end)
            pc += 2
            continue

        issuing = not item.nop
        if config.driver_mov_gaps and producer is not None and issuing:
            destination, bits, producer_body = producer
            if _reads_overlap(item, destination, bits):
                if producer_body == body_id and body_id >= 0:
                    warning_count += 1
                else:
                    append(_GAP_WORD, None, None, "production MOV hazard gap")
            producer = None
        if _is_mov_producer(item):
            producer = (item.destination, item.bits, body_id)
        elif issuing:
            producer = None
        append(words[pc], pc, labels[pc])
        pc += 1

    warnings = ()
    if warning_count:
        warnings = (
            f"{warning_count} MOV-to-reader hazard(s) occur inside a REPEAT body; "
            "the production uploader reports these but cannot insert words without "
            "changing the encoded loop body",
        )
    return tuple(output), warnings


def _signed_10(value: int) -> int:
    value &= 0x3FF
    return value - 0x400 if value & 0x200 else value


def _offset_encoded_word(word: int, destination_offset: int, source_offset: int) -> int:
    """Apply the RTL's loop accumulators to ordinary raw instruction fields."""
    word &= 0xFFFFFFFF
    if word == 0:
        return 0
    family = (word >> 24) & 0x7
    destination = (word >> 10) & 0x3FF
    source = word & 0x3FF
    destination = (destination + destination_offset) & 0x3FF
    # SI immediates are literal values and bypass the repeat source offset.
    if family != 1:
        source = (source + source_offset) & 0x3FF
    return (word & ~0xFFFFF) | (destination << 10) | source


def expand_repeats(
    deployed: Sequence[DeploymentWord], config: FabricConfig
) -> tuple[DeploymentWord, ...]:
    """Expand physical REPEAT words into their dynamically executed schedule.

    Header and stride setup remain one cycle each. Body words are emitted once
    per iteration with the same signed, wrapping address offsets as the RTL.
    Nested L1→L0 loops are expanded recursively.
    """
    output: list[DeploymentWord] = []

    def emit(
        item: DeploymentWord, word: int, *, stride: bool = False, repeat_cached: bool = False
    ) -> None:
        if stride:
            decoded = DecodedWord(word & 0xFFFFFFFF, 1, 6, 15, 0, 0, False)
        else:
            decoded = decode_word(word, config)
        output.append(
            DeploymentWord(
                pc=len(output),
                word=word & 0xFFFFFFFF,
                decoded=decoded,
                source_pc=item.source_pc,
                label=item.label,
                inserted_reason=item.inserted_reason,
                repeat_cached=repeat_cached,
                fetch_pc=item.pc,
            )
        )

    def visit(
        start: int,
        end: int,
        destination_offset: int,
        source_offset: int,
        repeat_cached: bool = False,
    ) -> None:
        index = start
        while index < end:
            item = deployed[index]
            decoded = item.decoded
            if decoded.family == 6 and decoded.op in (6, 7):
                if index + 1 >= end:
                    raise ValueError(f"REPEAT header at deployed pc {index} has no stride word")
                stride_item = deployed[index + 1]
                body_start = index + 2
                body_end = body_start + decoded.source + 1
                if body_end > end:
                    raise ValueError(f"REPEAT body at deployed pc {index} exceeds its container")
                stride_word = stride_item.word
                destination_stride = _signed_10(stride_word >> 22)
                source_stride = _signed_10(stride_word >> 12)
                emit(item, item.word, repeat_cached=repeat_cached)
                emit(
                    stride_item, stride_word, stride=True,
                    repeat_cached=repeat_cached,
                )
                for iteration in range(decoded.destination + 1):
                    visit(
                        body_start,
                        body_end,
                        destination_offset + iteration * destination_stride,
                        source_offset + iteration * source_stride,
                        repeat_cached or iteration > 0,
                    )
                index = body_end
                continue
            if item.inserted_reason == "REPEAT stride word":
                raise ValueError(f"orphan REPEAT stride word at deployed pc {index}")
            emit(
                item,
                _offset_encoded_word(item.word, destination_offset, source_offset),
                repeat_cached=repeat_cached,
            )
            index += 1

    visit(0, len(deployed), 0, 0)
    return tuple(output)

def _issue_cycles(decoded: DecodedWord, config: FabricConfig, patch_hops: int = 1) -> int:
    if decoded.nop:
        return 1
    family, op, bits = decoded.family, decoded.op, decoded.bits
    patches = config.patches_per_side
    if family == 0 and op == 6:  # DIVSTEP: sign capture + one add/sub per plane
        return bits + 1
    if family in (0, 1):
        return bits
    if family == 2:
        return patches + 4 + patches * bits
    if family == 3:
        if op == 3:  # WEST: one registered-mode setup cycle plus the selected protocol
            forward_overlap = (
                decoded.destination > decoded.source
                and decoded.destination < decoded.source + bits
            )
            if config.pipelined_west and not forward_overlap:
                return bits + 2  # setup + one issue per plane + delayed-write retirement
            return 2 * bits + 1  # setup + legacy two-pass schedule
        return bits
    if family in (4, 5):
        return 1
    if family == 6:
        if op == 0:  # LDG / LDG.TILE
            tile_mode = bool(decoded.source & 0x40)
            tile_burst = (
                config.ldg_tile_burst
                and tile_mode
                and (decoded.source & 0x80) != 0
                and bits > 1
            )
            if tile_burst:
                return bits + 2
            if tile_mode:
                return 3
            return patches + 2
        if op in (1, 2):  # STG / STG_ASYNC issue
            return patches + 1
        if op == 3:  # PATCH.E: latch, k - 1 hops and a write per plane
            return bits * (patch_hops + 1)
        if op in (4, 8):  # ABS / BCAST.PE
            return bits + 1
        if config.bcast_indexed and op == 13:
            return 1
        return max(1, bits)
    if family == 7:
        return 17 if op in (4, 5, 7, 8) else 1   # 8: IMPORT.REPL.SEL (cereals-v1)
    return 1


@dataclass
class _PrefetchState:
    """Cycle-level mirror of the RTL credit-based instruction fetch queue.

    ``queue`` holds the addresses of the look-ahead words, head first (the
    RTL's s0, s1, ...). A read is issued only while the queue has room for its
    response (count + in-flight <= depth - 1), so no response is discarded.
    """

    queue: list[int] = field(default_factory=list)
    raw_valid: bool = True
    raw_addr: int = 1
    issue_addr: int = 2
    depth: int = 4

    @property
    def s0(self) -> int | None:
        return self.queue[0] if self.queue else None

    def advance(
        self,
        *,
        next_address: int,
        commit: bool,
        fetch_wait: bool,
        address_modulus: int,
        self_replay: bool = False,
        cache_install: bool = False,
    ) -> None:
        # Address-only transcription of sequencer.sv's fetch_queue,
        # instruction_response_valid and prefetch_issue_pointer blocks.
        # A fetch wait whose head is not the next address is a redirect: flush
        # and restart at that address. A loop-cache hit installs body word 1
        # and refetches from word 2; both drop the in-flight response.
        na = next_address % address_modulus
        redirect = fetch_wait and bool(self.queue) and self.queue[0] != na
        install = commit and cache_install
        issue = (len(self.queue) + int(self.raw_valid) <= self.depth - 1
                 and not redirect and not install)
        if redirect:
            self.queue = []
        elif install:
            self.queue = [(na + 1) % address_modulus]
        else:
            if commit and not self_replay and self.queue:
                self.queue.pop(0)
            if self.raw_valid:
                self.queue.append(self.raw_addr % address_modulus)
        self.raw_valid = issue
        self.raw_addr = self.issue_addr % address_modulus
        if redirect:
            self.issue_addr = na
        elif install:
            self.issue_addr = (na + 2) % address_modulus
        elif issue:
            self.issue_addr = (self.issue_addr + 1) % address_modulus


@dataclass
class _LoopHeadCache:
    """sequencer.sv repeat_head_cache: two cached words per REPEAT level.

    Words are recorded when the body's first two addresses commit while the
    level is active; a header of the same level and a launch invalidate them.
    ``frames[level]`` is (body_start, body_end, remaining iterations) or None.
    """

    frames: list = field(default_factory=lambda: [None, None])
    head0: list = field(default_factory=lambda: [False, False])
    head1: list = field(default_factory=lambda: [False, False])

    def hit(self, pc: int, next_address: int) -> bool:
        l0 = self.frames[0]
        frame = 0 if (l0 is not None and next_address == l0[0]) else 1
        return self.head0[frame] and (self.head1[frame] or pc == next_address + 1)

    def commit(self, pc: int, decoded: DecodedWord) -> None:
        for level, frame in enumerate(self.frames):
            if frame is None:
                continue
            if pc == frame[0]:
                self.head0[level] = True
            if pc == frame[0] + 1:
                self.head1[level] = True
        header = not decoded.nop and decoded.family == 6 and decoded.op in (6, 7)
        if header:
            level = decoded.op - 6
            self.head0[level] = self.head1[level] = False
            self.frames[level] = (pc + 2, pc + 2 + decoded.source + 1, decoded.destination)
            return
        # Retire loop ends innermost first: an exhausted L0 can end L1's body too.
        for level in (0, 1):
            frame = self.frames[level]
            if frame is None or pc != frame[1] - 1:
                continue
            if frame[2] > 0:
                self.frames[level] = (frame[0], frame[1], frame[2] - 1)
                break
            self.frames[level] = None


def model_words(
    words: Sequence[int],
    config: FabricConfig,
    *,
    kernel: str = "program",
    labels: Sequence[str | None] | None = None,
    transform_driver: bool = True,
) -> TimingReport:
    """Model CMD_EXECUTE through READY for one deployed program.

    The schedule mirrors the current sequencer's two-entry instruction
    prefetcher cycle by cycle. REPEAT bodies are expanded into the dynamic
    execution stream while the physical deployment count remains compact.
    Capture and reduction fences use the same resource ownership rules as RTL.
    """
    if transform_driver:
        physical, warnings = apply_driver_transform(words, config, labels=labels)
    else:
        labels = tuple(labels or (None,) * len(words))
        physical = tuple(
            DeploymentWord(i, int(word), decode_word(word, config), i, labels[i])
            for i, word in enumerate(words)
        )
        warnings = ()
    if not physical:
        raise ValueError("a timed kernel must contain at least one instruction")
    deployed = expand_repeats(physical, config)

    # The fetcher is clocked at the PHYSICAL word address of every dynamic
    # macro. A dynamic successor that is not pc + 1 is a REPEAT loop-back: a
    # one-word body replays cmi, a cached head installs body word 1 and
    # refetches from word 2, anything else redirects (sequencer.sv).
    fetch_pcs = [item.pc if item.fetch_pc is None else item.fetch_pc for item in deployed]

    # CMD_EXECUTE is accepted before the first counted edge. The first counted
    # edge enters EXECUTE with the launch word loaded. READY becomes visible one
    # edge after the terminal macro/fence, represented by launch_cycles below
    # for compatibility with older manifests.
    launch_cycles = 1
    cursor = 0
    capture_remaining = 0
    reduction_remaining = 0
    reduction_slot = 0
    reduction_slots = 1
    prefetch = _PrefetchState()
    total_issue = 0
    total_prefetch_wait = 0
    total_resource_wait = 0
    steps: list[CycleStep] = []

    issue_delay = int(config.issue_register)
    capture_fence = 2 * config.patches_per_side + 2 + issue_delay
    reduction_fence = config.patches_per_side + 5 + issue_delay
    loop_cache = _LoopHeadCache()
    patch_hops = 1                       # sequencer hop register (reset value) for PATCH.E
    modulus = config.instruction_words

    for dynamic_index, item in enumerate(deployed):
        fetch_pc = fetch_pcs[dynamic_index]
        terminal = dynamic_index == len(deployed) - 1
        next_address = (fetch_pc + 1) % modulus if terminal else fetch_pcs[dynamic_index + 1]
        loop_back = not terminal and next_address != (fetch_pc + 1) % modulus
        self_replay = loop_back and next_address == fetch_pc
        cache_hit = loop_back and not self_replay and loop_cache.hit(fetch_pc, next_address)
        decoded = item.decoded
        nominal = _issue_cycles(decoded, config, patch_hops)
        if decoded.family == 6 and decoded.op == 15 and not decoded.nop:
            patch_hops = (decoded.source & 0xF) or 1   # PATCH.HOPS: sticky, reset value 1
        progress = 0
        step_start = cursor
        step_prefetch_wait = 0
        step_resource_wait = 0
        is_store = decoded.family == 6 and decoded.op in (1, 2)
        is_ldg = decoded.family == 6 and decoded.op == 0
        is_reduce = decoded.family == 2
        is_scalar_broadcast = decoded.family == 6 and decoded.op == 8
        scalar_dependency = ((decoded.source - reduction_slot) & 1023) < reduction_slots

        while True:
            resource_stall = progress == 0 and (
                ((is_store or is_ldg or is_reduce) and capture_remaining > 0)
                or (is_reduce and reduction_remaining > 0)
                or (
                    is_scalar_broadcast
                    and scalar_dependency
                    and reduction_remaining > 0
                )
            )
            increment = not resource_stall and progress == nominal - 1
            fetch_hit = self_replay or cache_hit or prefetch.s0 == next_address
            commit = increment and (fetch_hit or terminal)
            fetch_wait = increment and not fetch_hit and not terminal

            if resource_stall:
                step_resource_wait += 1
            elif fetch_wait:
                step_prefetch_wait += 1
            elif not commit:
                progress += 1

            prefetch.advance(
                next_address=next_address,
                commit=commit,
                fetch_wait=fetch_wait,
                address_modulus=modulus,
                self_replay=self_replay,
                cache_install=cache_hit,
            )
            if commit:
                loop_cache.commit(fetch_pc, decoded)
            cursor += 1

            started_capture = commit and is_store
            started_reduction_tail = commit and is_reduce
            if started_capture:
                capture_remaining = capture_fence
            elif capture_remaining:
                capture_remaining -= 1
            if started_reduction_tail:
                reduction_remaining = reduction_fence
                reduction_slot = decoded.destination
                reduction_slots = config.patches_per_side if decoded.op & 4 else 1
            elif reduction_remaining:
                reduction_remaining -= 1

            if commit:
                break

        wait = step_prefetch_wait + step_resource_wait
        total_issue += nominal
        total_prefetch_wait += step_prefetch_wait
        total_resource_wait += step_resource_wait
        steps.append(
            CycleStep(
                pc=item.pc,
                source_pc=item.source_pc,
                label=item.label,
                instruction=decoded.name,
                word=item.word,
                start_cycle=step_start,
                wait_cycles=wait,
                prefetch_wait_cycles=step_prefetch_wait,
                resource_wait_cycles=step_resource_wait,
                issue_cycles=nominal,
                end_cycle=cursor,
                capture_ready_cycle=cursor + capture_remaining,
                reduction_ready_cycle=cursor + reduction_remaining,
                inserted_reason=item.inserted_reason,
                memory_action=("LDG" if is_ldg else "STG" if is_store else None),
                buffer_operations=(
                    decoded.bits
                    * (1 if bool(decoded.source & 0x40) else config.patches_per_side)
                    if is_ldg
                    else decoded.bits * ((config.pe_count + 3) // 4)
                    if is_store
                    else 0
                ),
                pe_bit_operations=(
                    decoded.bits * config.pe_count if (is_ldg or is_store) else 0
                ),
                repeat_cached=item.repeat_cached,
            )
        )

    completion = max(capture_remaining, reduction_remaining)
    command_cycles = cursor + completion + launch_cycles
    assert command_cycles == (
        total_issue + total_prefetch_wait + total_resource_wait
        + completion + launch_cycles
    )
    target = (
        "deployed KV260 (cereals-v1), RTL-calibrated command model"
        if config.is_deployed_kv260
        else "30 Sep 2026 48x48 release geometry under the cereals-v1 fetch-queue model "
        "(the release's two-slot prefetch is not modelled)"
        if config.is_release_20260930
        else "RTL-parameter extrapolation; no matching physical target established"
    )
    return TimingReport(
        kernel=kernel,
        target=target,
        clock_hz=config.clock_hz,
        source_words=len(words),
        deployment_words=len(physical),
        inserted_words=sum(item.source_pc is None for item in physical),
        launch_cycles=launch_cycles,
        issue_cycles=total_issue,
        wait_cycles=total_prefetch_wait + total_resource_wait,
        prefetch_wait_cycles=total_prefetch_wait,
        resource_wait_cycles=total_resource_wait,
        completion_fence_cycles=completion,
        command_cycles=command_cycles,
        steps=tuple(steps),
        memory=profile_array_buffers(deployed, config),
        warnings=warnings,
    )


def model_kernel(kernel, config: FabricConfig, *, transform_driver: bool = True) -> TimingReport:
    words = kernel.rtl_words(config)
    labels = tuple(instruction.name for instruction in kernel.program)
    return model_words(
        words,
        config,
        kernel=kernel.name,
        labels=labels,
        transform_driver=transform_driver,
    )
