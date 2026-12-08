#!/usr/bin/env python3
"""Depth-from-focus focus stage on the CEREALS fabric, feeding the resident GBP solve unchanged.

Integer contract: ``focus_fixed.streaming_focus(stack, response_bits=10)`` -- the exact 10-bit
numerator |2I-W-E| + |2I-N-S| (0..1020) on uint8 sensor-resolution frames, zero beyond the image
edge, streaming first-argmax with left/peak/right capture (zero for missing endpoints), and the
MSB-first count search for the largest threshold t with count(peak >= t) >= ceil(N/4); ties are
kept and zero responses are never observations. The 10-bit candidate was chosen by the G1
coordinator over the 8-bit (numerator / 4) one because its WP1 tune error is the smaller of the
two (1.917062 against 1.928792 MAE); neither passed the WP1 accuracy gate, and this module makes
no accuracy claim.

Mapping (V = 4, the GBP 96x96 lane layout): PE (py, px) holds pixel (2py + a, 2px + b) in lane
2a + b (``gbp_cereals_pipeline.LANES``). A Laplacian neighbour inside the PE is another lane read
in place; one outside arrives by one NEWS hop of that lane, and NEWS zero fill at the physical
array edge is exactly the contract's zero padding at the image edge.

Segments (host-driven, appended to the GBP program or built alone):

  focus.init     zero the focus scratch and IN, load the count constant
  focus.load{l}  LDG one 48x48 uint8 frame (lane l of the current focal slice); load3 is followed
                 contiguously by focus.slice, so the host runs them as one launch
  focus.slice    per lane: response, then the streaming max/argmax/left/right update; K += 1
  focus.threshold  ten MSB-first candidates: per-PE count of lanes below the candidate, REDUCE.SUM
                 into a data-buffer slot, BROADCAST.PE back, compare in every PE and set the bit;
                 then observed = (peak >= t) & (peak > 0) and the two patch-local masks (PI)
  focus.clear    zero the focus scratch again, so PE memory equals what the four GBP LOAD segments
                 leave for the same (observed, label) -- an exact-state check, ~1% of the stage

After focus.clear, IN holds exactly the LOAD layout: lane l label in planes 6l..6l+4, observed in
plane 6l+5, masks (column != 0, row != 5) in planes 24 and 25. Nothing is read back to the host:
the threshold search uses only on-array reductions and broadcasts.

Functional simulation and RTL-calibrated command-cycle model only; no board run is claimed here.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from cereals import ALUOps, FabricConfig, FabricSimulator, Kernel, ReductionOp
import focus_fixed as ff
import gbp_cereals_pipeline as gp
import gbp_fixed as fx
from gbp_cereals import FROM, Ops

ROOT = Path(__file__).resolve().parents[2]
SLICES = 32
RESPONSE_BITS = 10                 # exact numerator 0..1020 (coordinator decision, see docstring)
REDUCE_SLOT = 0                    # data-buffer slot for the per-candidate count (no kernel constants)
SEGMENTS = ("focus.init", "focus.load0", "focus.load1", "focus.load2", "focus.load3",
            "focus.slice", "focus.threshold", "focus.clear")
DEFAULT_CACHE = ROOT / "build/gbp-focus-cereals/optical_cache"


class TrackingCarver(gp.Carver):
    """Carver that remembers how much of each region it handed out, so it can all be zeroed."""

    def used(self):
        return [reg.view(0, n) for reg, n in self.free if n]


class FocusStage:
    """Emit the focus segments into a PipelineBuilder's KernelBuilder (its IN layout and regions)."""

    def __init__(self, pb: gp.PipelineBuilder, grid_side: int):
        self.pb, self.b, self.n = pb, pb.b, grid_side
        # The whole GBP state is dead before the solve, so the focus stage may use all of it.
        carve = TrackingCarver(pb.P8, pb.P48, pb.P96, pb.A, pb.B)
        self.carve = carve
        t = carve.take
        # Input lane l: plane 0 zero, planes 1..8 the uint8 sample, planes 9..11 zero. View (0, 11)
        # is 2I and view (1, 11) is I, both zero-extended to the 11-bit signed working width.
        self.x = [t(12) for _ in range(4)]
        self.th, self.tv = t(11), t(11)            # NEWS targets (planes 8..10 stay zero)
        self.h, self.ra, self.rb, self.d = t(11), t(11), t(11), t(11)
        self.peak = [t(11) for _ in range(4)]      # plane 10 stays zero
        self.prev = [t(11) for _ in range(4)]
        self.left = [t(RESPONSE_BITS) for _ in range(4)]
        self.right = [t(RESPONSE_BITS) for _ in range(4)]
        self.pend = [t(1) for _ in range(4)]
        self.k = t(5)                              # focal-slice counter
        self.thr, self.cand = t(11), t(11)         # threshold being built and the current candidate
        self.cnt = t(3)                            # per-PE count of lanes below the candidate (0..4)
        total = 4 * grid_side * grid_side          # N responses
        self.target = (total + 3) // 4             # ceil(N / 4)
        self.cbits = gp.nbits(total)               # the global count needs this many planes
        self.g, self.kc = t(self.cbits + 1), t(self.cbits + 1)
        self.kc_value = total - self.target + 1    # keep bit <=> count_below - kc_value < 0
        self.label = [pb.inputs[l][0] for l in range(4)]   # the argmax lives in IN directly
        self.obs = [pb.inputs[l][1] for l in range(4)]
        self.scratch = carve.used()

    # ------------------------------------------------------------------ helpers
    def _zero_scratch(self, ops):
        for reg in self.scratch:
            ops.zero(reg)

    def _neighbour(self, l, d, temp):
        """Operand (11 bits, zero-extended I) for lane l's neighbour in direction d, plus whether NEWS
        is needed (then it is fetched into temp first)."""
        (ra, rb), (dy, dx) = gp.LANES[l], fx.OFFSET[d]
        sa, sb = ra + dy, rb + dx
        s = gp.LANES.index((sa % 2, sb % 2))
        if 0 <= sa <= 1 and 0 <= sb <= 1:
            return self.x[s].view(1, 11), None
        return temp, (self.x[s].view(1, 8), d)

    # ------------------------------------------------------------------ segments
    def emit(self):
        b, pb = self.b, self.pb
        ops = Ops(b, zt=self.h)        # zero() never touches zt; only zext helpers do (unused here)

        def init():
            b.setp(label="focus init: zero scratch and IN")
            self._zero_scratch(ops)
            ops.zero(pb.IN)
            pb._const(self.kc, self.kc_value)

        def load(l):
            b.setp(label=f"focus: LDG lane {l} of the current focal slice")
            for bit in range(8):
                b.program.ldg(self.x[l].bit(1 + bit), bit_index=bit)

        def response(l):
            """self.ra <- |2I - W - E| + |2I - N - S| for lane l (0..1020, plane 10 zero)."""
            for pair, temp, out in ((("W", "E"), self.th, self.ra), (("N", "S"), self.tv, self.rb)):
                operands = []
                for d in pair:
                    op, fetch = self._neighbour(l, d, temp)
                    if fetch is not None:
                        b.news(temp.view(0, 8), fetch[0], FROM[fetch[1]])
                    operands.append(op)
                b.mov(self.h, self.x[l].view(0, 11))
                for op in operands:
                    b.sub(self.h, op)
                b.abs(out, self.h)
            b.add(self.ra, self.rb)

        def update(l):
            """focus_fixed.streaming_focus, one lane, response in self.ra."""
            r = self.ra
            b.predicate_from(self.pend[l])                     # capture the old peak's right neighbour
            b.mov(self.right[l], r.view(0, RESPONSE_BITS))
            b.setp().mov(self.d, self.peak[l]).sub(self.d, r)  # plane 10: response > peak
            b.predicate_from(self.d, bit=10)
            b.mov(self.left[l], self.prev[l].view(0, RESPONSE_BITS))
            b.movi(self.right[l], 0)
            b.mov(self.label[l], self.k)
            b.mov(self.peak[l], r)
            b.setp()
            b.mov(self.pend[l], self.d.view(10, 1))
            b.mov(self.prev[l], r)

        def slice_():
            for l in range(4):
                b.setp(label=f"focus slice: lane {l} response and streaming update")
                response(l)
                update(l)
            b.setp().addi(self.k, 1)

        def threshold():
            b.setp(label="focus threshold: MSB-first count search, REDUCE.SUM + BROADCAST.PE")
            for bit in reversed(range(RESPONSE_BITS)):
                b.setp()
                b.mov(self.cand, self.thr)
                b.movi(self.cand.view(bit, 1), 1)              # thr's bit is still zero
                b.movi(self.cnt, 0)
                for l in range(4):
                    b.mov(self.d, self.peak[l]).sub(self.d, self.cand)
                    b.predicate_from(self.d, bit=10)           # peak < candidate
                    b.addi(self.cnt, 1)
                    b.setp()
                b.reduce(ReductionOp.SUM, self.cnt, slot=REDUCE_SLOT)
                b.program.broadcast(self.g.address, REDUCE_SLOT, self.g.bits)
                b.sub(self.g, self.kc)                         # sign: count_below <= N - target
                b.predicate_from(self.g, bit=self.cbits)
                b.movi(self.thr.view(bit, 1), 1)
            for l in range(4):
                b.setp(label=f"focus observed flag, lane {l}")
                b.movi(self.obs[l], 1)
                b.mov(self.d, self.peak[l]).sub(self.d, self.thr)
                b.predicate_from(self.d, bit=10).movi(self.obs[l], 0)     # peak < threshold
                b.setp().mov(self.d, self.peak[l]).subi(self.d, 1)
                b.predicate_from(self.d, bit=10).movi(self.obs[l], 0)     # peak == 0
            m0, m1 = pb.masks
            b.setp(label="patch-local masks from predicate immediates")
            b.movi(m0, 0).movi(m1, 0)
            b.predicate_immediate(ALUOps.AND, 0b111111, 0b111110).movi(m0, 1)   # column != 0
            b.predicate_immediate(ALUOps.AND, 0b011111, 0b111111).movi(m1, 1)   # row != 5
            b.setp()

        def clear():
            b.setp(label="focus clear: scratch back to zero (exact LOAD-state equivalence)")
            self._zero_scratch(ops)

        pb._segment("focus.init", init)
        for l in range(4):
            pb._segment(f"focus.load{l}", lambda l=l: load(l))
        pb._segment("focus.slice", slice_)
        pb._segment("focus.threshold", threshold)
        pb._segment("focus.clear", clear)
        s = pb.segments
        assert s["focus.load3"][1] == s["focus.slice"][0], "load3 and slice must be contiguous"
        assert s["focus.threshold"][1] == s["focus.clear"][0], "threshold and clear must be contiguous"


def build_focus_kernel(config: FabricConfig | None = None):
    """The focus stage alone, on the GBP program's memory map. Returns (pb, stage, kernel)."""
    config = config or FabricConfig.release_20260930()
    pb = gp.PipelineBuilder()
    stage = FocusStage(pb, config.grid_side)
    stage.emit()
    return pb, stage, pb.b.build()


def build_combined(config: FabricConfig | None = None, builder=gp.PipelineBuilder):
    """The GBP program (deployed: words 0..6736) followed by the focus segments. ``builder`` makes the
    GBP program's PipelineBuilder (gbp_cereals_fast.builder(stage) for a faster, output-identical one)."""
    config = config or FabricConfig.release_20260930()
    pb = builder()
    gbp_kernel = pb.build()
    stage = FocusStage(pb, config.grid_side)
    stage.emit()
    kernel = pb.b.build()
    assert kernel.program.instructions[:len(gbp_kernel.program)] == gbp_kernel.program.instructions
    assert not kernel.constants, "REDUCE_SLOT would collide with kernel constants"
    return pb, stage, kernel


def lane_frames(frame: np.ndarray) -> list[np.ndarray]:
    """One full-resolution uint8 frame -> four array frames, lane 2a + b = pixels (2y + a, 2x + b)."""
    return [np.ascontiguousarray(frame[a::2, bb::2]) for a, bb in gp.LANES]


def run_focus(f: FabricSimulator, pb, stack: np.ndarray, *, stop_before_clear=False):
    """Execute the focus segments for one 32-slice stack on a loaded fabric."""
    seg = pb.segments
    go = lambda a, z: f.run(start=seg[a][0], end=seg[z][1])  # noqa: E731
    go("focus.init", "focus.init")
    for frame in stack:
        for l, lf in enumerate(lane_frames(frame)):
            f.load_input(lf)
            if l < 3:
                go(f"focus.load{l}", f"focus.load{l}")
            else:
                go("focus.load3", "focus.slice")
    go("focus.threshold", "focus.threshold")
    if not stop_before_clear:
        go("focus.clear", "focus.clear")


def check_stack(stack: np.ndarray, config: FabricConfig):
    if stack.shape != (SLICES, 2 * config.grid_side, 2 * config.grid_side) or stack.dtype != np.uint8:
        raise ValueError(f"expected a {SLICES} x {2 * config.grid_side} x {2 * config.grid_side} uint8 stack")


def interleave(lanes) -> np.ndarray:
    n = lanes[0].shape[0]
    out = np.zeros((2 * n, 2 * n), dtype=np.int64)
    for l, (a, bb) in enumerate(gp.LANES):
        out[a::2, bb::2] = lanes[l]
    return out


def focus_on_fabric(stack: np.ndarray, config: FabricConfig | None = None, garbage_seed=None):
    """Run the focus stage alone; return the fabric result as a focus_fixed.FocusResult plus the
    fabric (after focus.clear) and the builder. ``garbage_seed`` pre-fills PE memory with random
    planes (a previous frame's leftovers on the board) to show the stage initializes what it uses."""
    config = config or FabricConfig.release_20260930()
    check_stack(stack, config)
    pb, stage, kernel = build_focus_kernel(config)
    f = FabricSimulator(config, trace=False)
    f.load(kernel)
    if garbage_seed is not None:
        f.backend.mem[:] = np.random.default_rng(garbage_seed).integers(0, 2, f.backend.mem.shape, dtype=np.uint8)
    run_focus(f, pb, stack, stop_before_clear=True)
    rd = lambda regs: interleave([f.read(r) for r in regs])  # noqa: E731
    thr = np.unique(f.read(stage.thr))
    if thr.size != 1:
        raise AssertionError("threshold differs between PEs")
    result = ff.FocusResult(label=rd(stage.label).astype(np.uint8), peak=rd(stage.peak), left=rd(stage.left),
                            right=rd(stage.right), observed=rd(stage.obs).astype(bool), threshold=int(thr[0]))
    seg = pb.segments
    f.run(start=seg["focus.clear"][0], end=seg["focus.clear"][1])
    return result, f, pb, kernel


def load_reference_state(observed, label, config: FabricConfig | None = None):
    """PE memory and predicate after the existing four GBP LOAD segments on a zeroed fabric."""
    config = config or FabricConfig.release_20260930()
    pb = gp.PipelineBuilder()
    kernel = pb.build()
    f = FabricSimulator(config, trace=False)
    f.load(kernel)
    for l, frame in enumerate(gp.pack_frames(observed, label.astype(np.int64))):
        f.load_input(frame)
        f.run(start=pb.segments[f"load{l}"][0], end=pb.segments[f"load{l}"][1])
    return f.backend.mem.copy(), f.backend.pred.copy()


def compare_results(got: ff.FocusResult, want: ff.FocusResult) -> dict:
    out = {k: int(np.count_nonzero(getattr(got, k) != getattr(want, k)))
           for k in ("label", "peak", "left", "right", "observed")}
    out["threshold"] = int(got.threshold != want.threshold)
    return out


def focus_state(case: str | Path, config: FabricConfig | None = None, **stack_kwargs):
    """PE memory (planes x H x W) and predicate after the focus stage for one nyuv2_v2_96 case."""
    stack = sensor_stack(case, **stack_kwargs)
    _, f, _, _ = focus_on_fabric(stack, config)
    return f.backend.mem.copy(), f.backend.pred.copy()


# ---------------------------------------------------------------------- sensor stacks
def _digest(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def sensor_stack(case: str | Path, *, nyu: Path = ROOT / "build/external/nyuv2", cache_dir: Path = DEFAULT_CACHE,
                 data: Path | None = None) -> np.ndarray:
    """The 32 x 96 x 96 uint8 sensor frames of one nyuv2_v2_96 case, exactly as the WP1 audit
    (audit_focus_resolution.optical_case) makes them: the unchanged 192x192 RGB focal-stack render,
    luminance, BOX average to 96x96, round to nearest even, clip to 0..255. Generation re-creates the
    legacy measurements and refuses to continue unless they equal the frozen dataset's; it needs
    h5py and the NYUv2 .mat. Without h5py, a cache written by that function is used after the same
    key check (case hash, contract hash, generator hash)."""
    case = Path(case)
    data = data or case.parent.parent
    manifest = json.loads((data / "manifest.json").read_text())
    cache_dir = Path(cache_dir)
    try:
        import audit_focus_resolution as audit     # imports h5py
    except ModuleNotFoundError:
        audit = None
    if audit is not None and (nyu / "nyu_depth_v2_labeled.mat").exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        return audit.optical_case(str(case), str(nyu), manifest, str(cache_dir))[5]
    with np.load(case) as c:
        index = int(c["nyu_index"])
    cache = cache_dir / f"nyu{index:04d}.npz"
    if not cache.exists():
        raise FileNotFoundError(f"{cache} is missing and cannot be generated (needs h5py and {nyu})")
    contract_hash = hashlib.sha256(json.dumps(manifest["contract"], sort_keys=True).encode()).hexdigest()
    key = ":".join((_digest(case), contract_hash, _digest(ROOT / "tools/belief_propagation/run_fixed_point_poc.py"),
                    "sensor-optics-v1"))
    with np.load(cache) as c:
        if str(c["cache_key"]) != key:
            raise ValueError(f"stale optical cache: {cache}")
        return np.clip(np.rint(c["sensor_float"]), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------- full program
def stage_cycles(kernel: Kernel, segments, config: FabricConfig) -> dict:
    """Command cycles per launch (RTL-calibrated model) and per 32-slice focus stage."""
    t = lambda names: gp.segment_kernel(kernel, segments, names, "focus").timing(config).command_cycles  # noqa: E731
    per = {
        "init": t(["focus.init"]),
        "load0": t(["focus.load0"]), "load1": t(["focus.load1"]), "load2": t(["focus.load2"]),
        "load3+slice": t(["focus.load3", "focus.slice"]),
        "threshold+clear": t(["focus.threshold", "focus.clear"]),
        "threshold": t(["focus.threshold"]), "clear": t(["focus.clear"]),
    }
    per_slice = per["load0"] + per["load1"] + per["load2"] + per["load3+slice"]
    total = per["init"] + SLICES * per_slice + per["threshold+clear"]
    return {"per_launch": per, "per_slice": per_slice, "total": total,
            "total_microseconds": total / config.clock_hz * 1e6}


def host_transfers(config: FabricConfig) -> dict:
    frame = config.grid_side ** 2
    return {
        "input_dma_frames": 4 * SLICES, "input_bytes": 4 * SLICES * frame,
        "focus_launches": 1 + 4 * SLICES + 1, "host_readbacks_during_focus": 0,
        "replaced_load_path": {"input_dma_frames": 4, "input_bytes": 4 * frame, "launches": 4},
    }


def run_full(stack: np.ndarray, iters=(20, 40, 5), config: FabricConfig | None = None, verbose=False,
             builder=gp.PipelineBuilder):
    """Focus stage + GBP solve in the functional simulator, checked against focus_fixed and
    gbp_fixed (every GBP stage, every output byte) and against the LOAD state."""
    config = config or FabricConfig.release_20260930()
    check_stack(stack, config)
    want = ff.streaming_focus(stack, RESPONSE_BITS)
    ref_mem, ref_pred = load_reference_state(want.observed, want.label, config)
    built = {}

    def build():
        built["pb"], built["stage"], built["kernel"] = build_combined(config, builder)
        return built["pb"], built["kernel"]

    def input_stage(f, pb, report):
        run_focus(f, pb, stack)
        mem, pred = f.backend.mem, f.backend.pred
        report["mismatches"]["focus state vs LOAD state (planes x PEs)"] = int(np.count_nonzero(mem != ref_mem))
        report["mismatches"]["focus predicate vs LOAD"] = int(np.count_nonzero(pred != ref_pred))
        return stage_cycles(built["kernel"], pb.segments, config)["total"]

    report, mu, mu_ref = gp.run(want.observed, want.label.astype(np.int64), iters=tuple(iters), config=config,
                                verbose=verbose, build=build, input_stage=input_stage)
    return report, mu_ref, want, built


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", default=str(ROOT / "build/gbp-vs-discrete/nyuv2_v2_96/test/nyu0195.npz"))
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--full", action="store_true", help="also run the unchanged GBP solve after the focus stage")
    args = p.parse_args()
    cfg = FabricConfig.release_20260930()
    stack = sensor_stack(args.case)
    want = ff.streaming_focus(stack, RESPONSE_BITS)
    got, f, pb, kernel = focus_on_fabric(stack, cfg)
    ref_mem, ref_pred = load_reference_state(want.observed, want.label, cfg)
    case = Path(args.case).resolve()
    out = {
        "case": str(case.relative_to(ROOT)) if case.is_relative_to(ROOT) else str(case),
        "case_sha256": _digest(case), "stack_sha256": hashlib.sha256(stack.tobytes()).hexdigest(),
        "command": "PYTHONPATH=simulation:tools/belief_propagation python " + " ".join(
            ["tools/belief_propagation/focus_cereals.py"] + sys.argv[1:]),
        "contract": "focus_fixed.streaming_focus, response_bits=10 (exact numerator, zero border)",
        "focus_vs_reference_mismatches": compare_results(got, want), "threshold": got.threshold,
        "observed_count": int(want.observed.sum()),
        "state_vs_load_mismatches": int(np.count_nonzero(f.backend.mem != ref_mem)),
        "predicate_vs_load_mismatches": int(np.count_nonzero(f.backend.pred != ref_pred)),
        "focus_instructions": {k: v[1] - v[0] for k, v in pb.segments.items() if k.startswith("focus.")},
        "cycles_default_model": stage_cycles(kernel, pb.segments, cfg),
        "cycles_no_mov_gaps": stage_cycles(kernel, pb.segments, dataclasses.replace(cfg, driver_mov_gaps=False)),
        "host_transfers": host_transfers(cfg), "kind": "functional-sim + cycle-model",
    }
    if args.full:
        report, _, _, built = run_full(stack, config=cfg)
        out["full"] = {k: report[k] for k in ("mismatches", "instructions", "total_cycles", "total_milliseconds")}
    print(json.dumps(out, indent=1))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    bad = sum(out["focus_vs_reference_mismatches"].values()) + out["state_vs_load_mismatches"] + out["predicate_vs_load_mismatches"]
    if args.full:
        bad += sum(out["full"]["mismatches"].values())
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
