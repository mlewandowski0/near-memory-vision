"""Systolic GEMM golden model — the reference the RTL (`rtl/systolic_unit.sv`) is diffed against.

Models the 8x8 patch-cell array as a dense GEMM engine. Each patch owns a **2x2 output sub-tile**
(C00,C01,C10,C11), one per DSP lane, held in the four DSP P registers (C stationary). So the array
computes a **16x16 output tile**; larger M,N iterate over 16x16 tiles, larger K is temporal (no wrap).

Two dataflows, both checked bit-exact vs a plain integer GEMM:

  output-stationary (OS): the 2x2 C sub-tile stays resident in the DSP accumulators for all K steps;
                          A flows west->east, B flows north->south, the contraction K is temporal.
  weight-stationary (WS): a weight tile stays resident; A rows stream; partial sums flow and WRAP
                          (accumulate) across K-tiles. The OS/WS bake-off picked OS.

Operand delivery — the key micro-arch fact (corrected 2026-07-16 at implementation):
  operands move on a **dedicated packed register path, 1 cycle/hop** (the `a_reg`/`b_reg` registers in
  `systolic_unit.sv`), NOT on the bit-serial NEWS network (8 cyc/hop). With the packed path a 2x2 cell
  is MAC-bound (step = max(MAC 1, hop 1) = 1). `cost(..., bitserial=True)` models the rejected NEWS
  alternative (2 sequential 8-cyc shifts/step -> 16x slower) to show why the packed path earns its
  32 FF/patch.

SCOPE / KNOWN GAPS — this models the ARRAY, not the whole machine. Both gaps can only make the real
number WORSE, so treat the utilisation figures as an upper bound:

  1. OPERAND SUPPLY IS ASSUMED FREE. A full 16x16 tile consumes 16 A-bytes + 16 B-bytes PER CYCLE at
     the array edges (~6.4 GB/s at 200 MHz). Nothing here models LDG/BRAM reads or edge staging. This
     is the same class of optimism as the original "one NEWS shift per step" error that the 2026-07-14
     correction fixed, and it is the top open risk: if the edges cannot sustain one pair/cycle the
     array is supply-bound and 89% is unreachable.
  2. NO REQUANTISATION. `gemm_ref`/`gemm_output_stationary` return exact int64 GEMMs. The deployed path
     must SCALE_CLIP (round -> shift -> saturate) to int8, and `type2_scale_clip` expects the round
     bias to arrive via the accumulator seed (SYS.INIT), not from an adder. So the drain is NOT yet
     verified here, unlike Type-2's `test_linear_layer` which checked clip((32+sum X*W)>>6) end-to-end.

Cycle costs (`drain`, `fill`) are first-order estimates, not RTL-derived; the grid cocotb-differential
is what will pin them down.
"""
import numpy as np

PA        = 8                 # patches per axis
SUBTILE   = 2                 # output cells per patch axis = sqrt(DSP/patch); C lives in the 4 DSP accs
TILE      = PA * SUBTILE      # 16 -> the array computes a 16x16 output tile
DSP_PATCH = 4                 # DSP MACs per patch
BITS      = 8                 # INT8 operands / bit-planes per value


def gemm_ref(A, B):
    return A.astype(np.int64) @ B.astype(np.int64)


# ---- functional tiled dataflows (bit-exact vs gemm_ref; validate the 16x16 tiling + the WS wrap) ----
def gemm_output_stationary(A, B):
    """2x2-per-patch C sub-tiles resident in the DSP accumulators; K temporal. Tiles M,N over the
    16x16 array output tile; no wrap."""
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N), dtype=np.int64)
    for mi in range(0, M, TILE):
        for nj in range(0, N, TILE):
            C[mi:mi + TILE, nj:nj + TILE] = (A[mi:mi + TILE, :].astype(np.int64)
                                             @ B[:, nj:nj + TILE].astype(np.int64))
    return C


def gemm_weight_stationary(A, B):
    """A weight tile resident; A rows stream; partials WRAP (accumulate) across K-tiles."""
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N), dtype=np.int64)
    for kt in range(0, K, TILE):                     # each K-tile is one wave; the wrap sums them
        for nj in range(0, N, TILE):
            C[:, nj:nj + TILE] += (A[:, kt:kt + TILE].astype(np.int64)
                                   @ B[kt:kt + TILE, nj:nj + TILE].astype(np.int64))
    return C


# ---- the DEPLOYED path: requantise to int8 (must match rtl/type2_scale_clip.sv exactly) ----
SHIFT = 6                       # PoC scale (compile-time in the RTL; scale_den = 64)
OUTW = 8                        # int8 output
ACC_BITS = 48                   # DSP P register


def round_seed(shift=SHIFT):
    """The SYS.INIT accumulator seed that makes the drain ROUND instead of truncate.

    `type2_scale_clip` has NO adder — it documents its input as 'already round-biased upstream' —
    because Type-2 folds the bias into the DSP accumulator seed (a separate `P += round` op would
    infer a second DSP per lane). So the bias must be seeded, not added later.
    """
    return 1 << (shift - 1)


def requantise(acc, shift=SHIFT, outw=OUTW):
    """int8 = clip(acc >> shift), the LEAN SATURATE form of rtl/type2_scale_clip.sv.

    `acc` is expected to ALREADY include the round bias (see `round_seed`). The RTL takes the wire
    window acc[shift +: outw] when acc fits in a (shift+outw)-bit signed value, else clamps by sign;
    that is exactly an arithmetic shift followed by a clamp, which is what this computes.
    """
    acc = np.asarray(acc, dtype=object)          # exact ints: the accumulator is 48-bit
    lo, hi = -(1 << (outw - 1)), (1 << (outw - 1)) - 1
    shifted = np.vectorize(lambda v: v >> shift, otypes=[object])(acc)   # arithmetic (floor) shift
    return np.vectorize(lambda v: max(lo, min(hi, v)), otypes=[np.int64])(shifted)


def gemm_requantised(A, B, shift=SHIFT):
    """The deployed systolic path end-to-end: seed the round bias, accumulate, then SCALE_CLIP.

    This is the reference the RTL drain must match — the systolic equivalent of Type-2's
    `clip((32 + sum X*W) >> 6)`, which `tests/rtl/type2_grid_test.py::layer_with_corner_turn` proved
    bit-exact through the real grid.
    """
    return requantise(gemm_ref(A, B) + round_seed(shift), shift)


# ---- edge feeding: the staging layout that makes the skew free (spec 10c) ----
# RESOLVED 2026-07-25: the array's edge operands are TAPPED from the edge patches' own BRAM reads —
# sys_a_west[pi] <- patch(pi,0).read_data_src1[15:0], sys_b_north[pj] <- patch(0,pj).read_data_src2.
# The sequencer broadcasts ONE address to all patches, so every row reads the same address; the
# triangular wavefront skew is therefore written into the DATA (a per-row offset in the staging
# buffer) instead of into hardware. Everything below is the reference for that layout.

#
# THE GRID'S INSTRUCTION BUS IS COLUMN-SKEWED — this drives the whole layout, and it is why the
# staging is NOT the symmetric triangular skew rtl/systolic_array.sv's testbench applies.
# In rtl/small_unit_grid.sv, column 0 of EVERY row takes the sequencer's micro-instruction directly
# and column j>0 takes column j-1's registered outputs. So patch (pi,pj) executes tile-instruction m
# at global cycle m+pj: a per-COLUMN skew of one cycle, and NO row skew at all.
#
# Consequence: A flows east at exactly the rate the instruction does, so the two stay in phase and
# A needs no per-column skew — every patch in row pi MACs the same A value on the same instruction.
# B flows south across rows that are all in phase, so B's hop supplies the row skew by itself.
# Working it through (see research/archive/development_notes/systolic_os_rtl_spec.md 10c for the derivation), during
# tile-instruction m cell (pi,pj) holds
#       A_stage[pi][idx(m-1)]   and   B_stage[pj][idx(m-1-pi)]
# so with A skewed by pi and B not skewed at all, both land on contraction index k = m-NINIT-1-pi.
# The earlier draft skewed BOTH operands and cost K+15 steps; this costs K+8.

NINIT = 1                       # SYS.INIT instructions per tile — see `flush_len`


def flush_len():
    """SYS.INIT instructions prefixing a tile. ONE is provably enough — but for a subtle reason.

    A single init zeroes the WHOLE A chain, not just column 0: the prefill zero travels east one
    column per cycle, which is exactly the rate the instruction travels, so every column receives it
    while executing that same init. B is different — it crosses rows, which are all in phase, so after
    one init only row 0's B register is clean and rows 1..PA-1 still hold the previous kernel's junk.

    That junk is harmless anyway, and this is the load-bearing invariant:

        row pi's A turns non-zero at instruction m >= NINIT+1+pi
        row pi's B becomes tile-valid at instruction m >= 1+pi

    so A is still zero everywhere B is stale, and every junk B is multiplied by a zero A. The zero
    padding in `stage_edges` is therefore not just padding — it is what makes one init sufficient.
    Break it and you get silently wrong C, so `test_flush_neutralises_stale_operands` pins it.
    """
    return NINIT


def n_steps(K):
    """SYS.STEP instructions per tile. Cell (pi,pj) accumulates k = s-1-pi at step s, so row PA-1
    needs s = K+PA-1 to reach k = K-1."""
    return K + PA


def stage_len(K):
    """Words per edge patch for a K-deep tile.

    Index 0 is the prefill zero the flush reads. The address walk runs one offset PAST the last index
    the MAC consumes (a cell MACs the value staged by the PREVIOUS instruction), so the buffer must be
    one word longer than the step count or the final read runs off the end.
    """
    return n_steps(K) + 1


def _idx(m):
    """Address offset carried by tile-instruction m: the INIT flush reads the prefill zero, then the
    steps walk the staging buffer (REPEAT.L0 src_stride = dest_stride = 1)."""
    return 0 if m < NINIT else (m - NINIT + 1)


def stage_edges(A, B):
    """Build the per-edge-patch staging buffers for one TILE x TILE output tile.

        A_stage[pi][t] = A[2*pi : 2*pi+2, t-1-pi]   if 0 <= t-1-pi < K else 0     <- skewed by row
        B_stage[pj][t] = B[t-1, 2*pj : 2*pj+2]      if 0 <= t-1   < K else 0     <- NOT skewed

    The asymmetry is real, not a typo: the column-skewed instruction bus already supplies B's share of
    the wavefront (see the note above). Zeros outside [0,K) MAC to zero, which is what makes a single
    GLOBAL sys_step legal. Index 0 is the prefill zero read during the PA x SYS.INIT flush.
    """
    K = A.shape[1]
    if A.shape[0] != TILE or B.shape != (K, TILE):
        raise ValueError(f"expected A ({TILE},K) and B (K,{TILE}), got {A.shape} and {B.shape}")
    L = stage_len(K)
    a_stage = np.zeros((PA, L, SUBTILE), dtype=np.int64)
    b_stage = np.zeros((PA, L, SUBTILE), dtype=np.int64)
    for p in range(PA):
        for t in range(L):
            ka, kb = t - 1 - p, t - 1
            if 0 <= ka < K:
                a_stage[p, t] = A[SUBTILE * p: SUBTILE * p + SUBTILE, ka]
            if 0 <= kb < K:
                b_stage[p, t] = B[kb, SUBTILE * p: SUBTILE * p + SUBTILE]
    return a_stage, b_stage


def pack_pair(x0, x1):
    """{x1,x0} as the 16 bits the patch tap reads from read_data_src*[15:0]."""
    return (int(x0) & 0xFF) | ((int(x1) & 0xFF) << 8)


def edge_words(A, B):
    """`stage_edges` as the literal 16-bit BRAM words — what firmware writes and what the L3b grid
    differential pokes into patch (pi,0).scratchpad / patch (0,pj).scratchpad2."""
    a_stage, b_stage = stage_edges(A, B)
    a_words = [[pack_pair(*a_stage[p, t]) for t in range(a_stage.shape[1])] for p in range(PA)]
    b_words = [[pack_pair(*b_stage[p, t]) for t in range(b_stage.shape[1])] for p in range(PA)]
    return a_words, b_words


def simulate_tile(A, B, seed=None, junk=None, ninit=None):
    """CYCLE-ACCURATE model of the edge-fed array — the reference the RTL grid is diffed against.

    Models what the first-order `cost()` never did: the tap, the one-register-per-hop propagation, the
    COLUMN-SKEWED instruction pipeline, the SYS.INIT flush and the zero padding. It is deliberately a
    simulation of the hops on a global clock rather than an application of the closed-form index
    algebra, so that it can DISAGREE with that algebra if the algebra is wrong. Wavefront skew is the
    classic systolic bug and it produces plausible partial sums, not an obvious failure.

    `junk` pre-loads the operand registers with garbage from a notional previous kernel, which is how
    the necessity of the PA-instruction flush gets tested rather than asserted.

    Returns the raw TILE x TILE accumulators (seed included), i.e. pre-SCALE_CLIP.
    """
    K = A.shape[1]
    seed = round_seed() if seed is None else seed
    a_stage, b_stage = stage_edges(A, B)
    ninit = NINIT if ninit is None else int(ninit)
    if junk is None:
        a_reg = np.zeros((PA, PA, SUBTILE), dtype=np.int64)    # [pi][pj] — one register per hop
        b_reg = np.zeros((PA, PA, SUBTILE), dtype=np.int64)
    elif np.isscalar(junk):
        a_reg = np.full((PA, PA, SUBTILE), int(junk), dtype=np.int64)
        b_reg = np.full((PA, PA, SUBTILE), int(junk), dtype=np.int64)
    else:                                                       # (a_fill, b_fill) arrays
        a_reg, b_reg = (np.array(x, dtype=np.int64) for x in junk)
    acc = np.zeros((PA, PA, SUBTILE, SUBTILE), dtype=np.int64)
    n_total = ninit + n_steps(K)

    # Global clock. Patch (pi,pj) executes tile-instruction m = g - pj (column skew, no row skew);
    # `systolic_operand.en` is gated on that patch executing a SYS op, so the operand pipeline
    # advances in lock-step with the instruction and is immune to sequencer bubbles.
    for g in range(n_total + PA):
        new_a, new_b = a_reg.copy(), b_reg.copy()
        for pj in range(PA):
            m = g - pj
            if not (0 <= m < n_total):
                continue                                  # this column is not executing the tile yet
            idx = 0 if m < ninit else (m - ninit + 1)
            for pi in range(PA):
                if m < ninit:
                    acc[pi, pj] = seed                    # sys_init dominates sys_step
                else:
                    acc[pi, pj] += a_reg[pi, pj][:, None] * b_reg[pi, pj][None, :]
                # the hop reads the SAME pre-edge values the MAC just used — the lock-step contract:
                # what flows east IS what was MAC'd here. One register, never a double buffer.
                new_a[pi, pj] = a_stage[pi, idx] if pj == 0 else a_reg[pi, pj - 1]
                new_b[pi, pj] = b_stage[pj, idx] if pi == 0 else b_reg[pi - 1, pj]
        a_reg, b_reg = new_a, new_b

    C = np.zeros((TILE, TILE), dtype=np.int64)
    for pi in range(PA):
        for pj in range(PA):
            C[SUBTILE * pi:SUBTILE * pi + SUBTILE, SUBTILE * pj:SUBTILE * pj + SUBTILE] = acc[pi, pj]
    return C


# ---- codegen: a REAL multi-tile GEMM (staging + instruction stream) --------------------------
#
# `stage_edges` describes ONE 16x16 output tile. A real GEMM tiles M and N over it, and this is what
# turns that into something firmware can actually run.
#
# WHY THE TILE LOOP IS UNROLLED RATHER THAN A REPEAT. The machine has two REPEAT levels and L0 is
# already spent on the K steps. That leaves one level for tiles -- but SYS.STEP's B address and
# SYS.DRAIN's result address BOTH ride the instruction's dest field, so a single shared dest_stride
# cannot advance them independently (B advances by a whole staging buffer, C by one word). Unrolling
# the tile loop sidesteps it for 4 instruction words per tile: a whole QKV GEMM is 144 words against
# a 4096-word instruction memory, so the REPEAT would buy nothing.
#
# THE REAL LIMIT IS THE 1000-WORD SCRATCHPAD, NOT THE INSTRUCTION MEMORY. Patch (0,0) must hold every
# A buffer, every B buffer and every C result at once, so one kernel can only cover as many tiles as
# fit. QKV (40x192x64) needs 1131 words and therefore MUST be split across kernels -- `gemm_kernels`
# does that splitting and `gemm_kernel` refuses to emit something that would silently overflow.

SCRATCH_WORDS = 1000            # per-patch scratchpad depth (MEM_DEPTH in the RTL)
INSTR_MEM_WORDS = 4096


def _sys_words(op, rs1=0, rs2=0, rd=0):
    from sim.simulator_ir import Instruction, InstructionKind
    return Instruction(InstructionKind.TYPE2, op=op, rd=rd, rs1=rs1, rs2=rs2,
                       bits=1).encode_rtl() & 0xFFFFFFFF


def _repeat_words(level, iter_count, body_len, dest_stride, src_stride):
    """Raw REPEAT header + stride words (the IR has no REPEAT encoder)."""
    sub = 0b0110 if level == 0 else 0b0111
    hdr = (0b110 << 24) | (sub << 20) | (((iter_count - 1) & 0x3FF) << 10) | ((body_len - 1) & 0x3FF)
    stride = ((dest_stride & 0x3FF) << 22) | ((src_stride & 0x3FF) << 12)
    return hdr & 0xFFFFFFFF, stride & 0xFFFFFFFF


def _pad(X, rows, cols):
    """Zero-pad an operand block up to a full TILE edge. The padding MACs to zero, so a partial tile
    costs the same as a full one but stays correct -- that is where OS loses utilisation on M=40."""
    out = np.zeros((rows, cols), dtype=np.int64)
    out[:X.shape[0], :X.shape[1]] = X
    return out


def kernel_words(tm, tn, K):
    """Scratchpad words one kernel needs in patch (0,0): tm A buffers + tn B buffers + tm*tn results."""
    return tm * stage_len(K) + tn * stage_len(K) + tm * tn


def max_n_tiles(tm, K, budget=SCRATCH_WORDS):
    """How many N-tiles fit in one kernel alongside tm M-tiles. 0 means even one tile does not fit."""
    tn = 0
    while kernel_words(tm, tn + 1, K) <= budget:
        tn += 1
    return tn


def gemm_kernel(A, B, a_base=0, b_base=None, c_base=None):
    """One runnable kernel for the whole of A @ B (assumes it fits; see `gemm_kernels` to split).

    Returns a dict with everything a caller needs and nothing it has to re-derive:
      a_words[pi] -> the staging buffer for patch (pi,0)     (concatenated over M-tiles)
      b_words[pj] -> the staging buffer for patch (0,pj)     (concatenated over N-tiles)
      program     -> the instruction stream
      c_addr[(ti,tj)] -> the scratchpad address holding that tile's 2x2 word in every patch
    """
    M, K = A.shape
    N = B.shape[1]
    S = stage_len(K)
    tm, tn = _ceil(M, TILE), _ceil(N, TILE)
    b_base = a_base + tm * S if b_base is None else b_base
    c_base = b_base + tn * S if c_base is None else c_base

    need = c_base + tm * tn
    if need > SCRATCH_WORDS:
        raise ValueError(
            f"{tm}x{tn} tiles at K={K} need {need} scratchpad words > {SCRATCH_WORDS}. "
            f"Split into kernels of at most {max_n_tiles(tm, K)} N-tiles (see gemm_kernels).")

    a_words = [[] for _ in range(PA)]
    b_words = [[] for _ in range(PA)]
    for ti in range(tm):
        At = _pad(A[ti * TILE:(ti + 1) * TILE, :], TILE, K)
        aw, _ = edge_words(At, np.zeros((K, TILE), dtype=np.int64))
        for pi in range(PA):
            a_words[pi].extend(aw[pi])
    for tj in range(tn):
        Bt = _pad(B[:, tj * TILE:(tj + 1) * TILE], K, TILE)
        _, bw = edge_words(np.zeros((TILE, K), dtype=np.int64), Bt)
        for pj in range(PA):
            b_words[pj].extend(bw[pj])

    from sim.simulator_ir import Type2Op
    hdr, stride = _repeat_words(0, iter_count=n_steps(K), body_len=1, dest_stride=1, src_stride=1)
    program, c_addr = [], {}
    for ti in range(tm):
        for tj in range(tn):
            ab, bb = a_base + ti * S, b_base + tj * S
            c = c_base + ti * tn + tj
            c_addr[(ti, tj)] = c
            program += [_sys_words(Type2Op.SYS_INIT, rs1=ab, rs2=bb),
                        hdr, stride,
                        _sys_words(Type2Op.SYS_STEP, rs1=ab + 1, rs2=bb + 1),
                        _sys_words(Type2Op.SCALE_CLIP, rd=c)]

    if len(program) > INSTR_MEM_WORDS:
        raise ValueError(f"program is {len(program)} words > {INSTR_MEM_WORDS}")

    return {"a_words": a_words, "b_words": b_words, "program": program, "c_addr": c_addr,
            "a_base": a_base, "b_base": b_base, "c_base": c_base,
            "tiles": (tm, tn), "stage": S, "scratch_words": need,
            "cycles": tm * tn * (NINIT + n_steps(K) + BITS + 1)}


def gemm_kernels(A, B):
    """Split A @ B into kernels that each fit the 1000-word scratchpad, along N.

    N is the axis to split because B's staging dominates (one buffer per N-tile), and splitting N
    keeps every A buffer resident so the A staging is written once per kernel rather than per tile.
    """
    M, K = A.shape
    N = B.shape[1]
    tm = _ceil(M, TILE)
    per = max_n_tiles(tm, K)
    if per == 0:
        raise ValueError(f"K={K} with {tm} M-tiles cannot fit even one N-tile in {SCRATCH_WORDS} words")
    out = []
    for n0 in range(0, N, per * TILE):
        cols = slice(n0, min(n0 + per * TILE, N))
        k = gemm_kernel(A, B[:, cols])
        k["n_offset"] = n0
        out.append(k)
    return out


# ---- first-order cost model ----
def _ceil(a, b):
    return -(-a // b)


def cost(M, N, K, dataflow, D=4, overlap=True, bitserial=False):
    """Cycles / DSP utilisation / data movement for one dataflow.

    bitserial=False (default, the built design): operands ride packed paths, 1 cyc/hop, so B's south
      hop overlaps A's east hop and both overlap the MAC -> step = max(mac_step, 1).
    bitserial=True (rejected alt): operands ride the NEWS network; the two shifts are sequential
      (one NEWS direction per instruction), 8 cyc each -> step = max(mac_step, 16).
    """
    mac_step = _ceil(SUBTILE * SUBTILE, D)           # 1 @ D=4: a 2x2 rank-1 update = 4 MACs on 4 DSP
    hop      = BITS if bitserial else 1              # cyc to move one operand one patch-hop
    stream   = 2 * hop if bitserial else hop         # NEWS: A-east + B-south sequential; packed: overlap
    step     = max(mac_step, stream) if overlap else mac_step + stream
    # Wavefront skew. Only PA, not 2*(PA-1): the grid's column-skewed instruction bus carries A east
    # in phase with the instruction, so only the row (B) direction costs skew. See stage_edges.
    fill     = PA * step
    # SYS.INIT: seeds C *and* flushes the operand pipeline of the previous kernel's contents.
    # One is provably enough — see flush_len(). Required, not optional.
    flush    = NINIT * mac_step
    drain    = BITS + 1                              # per-patch SCALE_CLIP + EXPORT of its 2x2 (parallel)
    total_dsp = PA * PA * D
    macs      = M * N * K

    if dataflow == "OS":
        tm, tn = _ceil(M, TILE), _ceil(N, TILE)
        cyc  = tm * tn * (flush + K * step + fill + drain)
        util = macs / (cyc * total_dsp)              # < 1 on partial tiles (M or N < 16)
        move = M * K + K * N + M * N                 # stream A + B once, store C once
    elif dataflow == "WS":
        tk, tn = _ceil(K, TILE), _ceil(N, TILE)
        w_load = TILE * BITS                         # load the resident weight tile
        cyc  = tk * tn * (M * step + fill + w_load)
        cyc += (tk - 1) * tn * TILE * BITS           # wrap: accumulate partials across K-tiles
        util = macs / (cyc * total_dsp)
        move = M * K * tk + K * N + M * N * tk        # A per K-tile, W once, C partials per K-tile
    else:
        raise ValueError(dataflow)
    return {"cycles": cyc, "dsp_util": util, "move": move}


def gemm_schedule(M, N, K, D=4):
    """The SYS.* firmware schedule for a GEMM on the OS array — the RTL reference.
    A flows east and B south on the packed paths (1 cyc/hop), C stationary in the DSP accs; a step is
    MAC-bound (`ceil(4/D)` cyc). Returns (ops, cycles, util); `ops` is the sequencer's op sequence."""
    mac_step = _ceil(SUBTILE * SUBTILE, D)          # 1 @ D=4
    tm, tn   = _ceil(M, TILE), _ceil(N, TILE)       # 16x16 output tiles
    steps    = n_steps(K)                            # K + wavefront skew + the tap's pipeline stage
    drain    = BITS + 1                              # SCALE_CLIP + EXPORT the 2x2 sub-tile (per-patch parallel)
    ops, cycles = [], 0
    for ti in range(tm):
        for tj in range(tn):
            # seeds the accumulators AND flushes the operand pipeline with the prefill zero word
            # (spec 10d); one init suffices, see flush_len().
            ops.append(("SYS.INIT", ti, tj)); cycles += NINIT * mac_step
            # src_stride = dest_stride = 1: the broadcast address walks the staging buffer, and the
            # per-row offset baked into that buffer IS the wavefront skew.
            ops.append(("REPEAT", steps, ("SYS.STEP",)))
            cycles += steps * mac_step
            ops.append(("SYS.DRAIN", ti, tj)); cycles += drain           # SCALE_CLIP -> EXPORT
    util = M * N * K / (cycles * PA * PA * D)
    return ops, cycles, util


def operand_supply(freq_mhz=200.0):
    """What the array DEMANDS at its edges to stay MAC-bound — the cost model's hidden precondition.

    Every step, each of the PA rows needs a fresh packed A pair and each of the PA columns a fresh
    packed B pair. At one step per cycle that is a sustained edge bandwidth; nothing in `cost()` or
    `gemm_schedule()` models where it comes from (no LDG, no BRAM reads, no edge staging), so their
    utilisation figures are an UPPER BOUND conditional on this being met.

    Returns bytes/cycle and GB/s for A, B and the total.
    """
    per_pair = 2 * BITS // 8                       # a packed {x1,x0} pair = 2 bytes
    a_bytes = PA * per_pair                        # one pair per row, per step
    b_bytes = PA * per_pair                        # one pair per column, per step
    total = a_bytes + b_bytes
    return {
        "a_bytes_per_cycle": a_bytes,
        "b_bytes_per_cycle": b_bytes,
        "bytes_per_cycle": total,
        "gb_per_s": total * freq_mhz * 1e6 / 1e9,
        "operands_per_cycle": 2 * PA * SUBTILE,    # scalar int8 values entering the array per step
    }


# ---- L4: the STAGING cost -- the open half of claim C8 ---------------------------------------
#
# `cost()` and `gemm_kernel()` describe what happens once the operands are in the edge patches.
# Getting them THERE is the part nothing modelled, and it is the number that decides whether the
# systolic path is worth a bitstream. Assumptions, all stated so they can be argued with:
#
#  * LDG issues one bit-plane per cycle, so an int8 image costs BITS(=8) cycles. (Matches the
#    per-op cycle model in hardware/fpga/hostsim/driver48/qkv_type2_poc.cpp.)
#  * IMPORT is the staged corner-turn: 8 plane reads + 9 packed writes = 17 cycles, and it produces
#    9 CONSECUTIVE packed words per patch.
#  * All 9 of those words are usable staging entries. The tap reads bits[15:0] of whichever address
#    the program points at, i.e. lanes (4w, 4w+1) of word w -- so the host permutes the image so that
#    lanes 4w,4w+1 carry consecutive contraction indices. Lanes 4w+2,4w+3 go unused: HALF the
#    imported payload is wasted, which is DMA cost, not cycle cost.
#  * Every edge patch stages in PARALLEL -- LDG/IMPORT are broadcast SIMD ops, so one sequence loads
#    all PA buffers of one tile at once. This is why staging is not PA times worse.
#  * DMA: LDG fills all 64 patches from a full 48x48 frame, but only one patch ROW (B) or COLUMN (A)
#    is wanted, so ~8x of each frame is discarded on top of the 2x lane waste above.

PE_SIZE = 48                    # the fabric is 48x48 PEs; one LDG frame is PE_SIZE^2 int8
IMPORT_CYC = 17                 # staged corner-turn: BITS reads + NWORDS writes
WORDS_PER_IMPORT = 9            # NWORDS: packed words one corner-turn emits


def staging_cost(M, N, K):
    """Cycles and DMA bytes to load one kernel's A and B staging buffers into the edge patches."""
    tm, tn = _ceil(M, TILE), _ceil(N, TILE)
    S = stage_len(K)
    groups = _ceil(S, WORDS_PER_IMPORT)             # IMPORTs per staging buffer
    per_buffer = groups * (BITS + IMPORT_CYC)       # LDG the planes, then corner-turn them
    buffers = tm + tn                               # A once per M-tile, B once per N-tile (SIMD across PA)
    return {
        "cycles": buffers * per_buffer,
        "dma_bytes": buffers * groups * PE_SIZE * PE_SIZE,
        "buffers": buffers,
        "cycles_per_buffer": per_buffer,
    }


def gemm_total(M, N, K):
    """Compute + staging for one GEMM, the honest end-to-end systolic number."""
    comp = cost(M, N, K, "OS")
    stage = staging_cost(M, N, K)
    total = comp["cycles"] + stage["cycles"]
    return {
        "compute_cycles": comp["cycles"],
        "staging_cycles": stage["cycles"],
        "total_cycles": total,
        "dma_bytes": stage["dma_bytes"],
        "dsp_util_compute_only": comp["dsp_util"],
        "dsp_util_end_to_end": M * N * K / (total * PA * PA * DSP_PATCH),
    }


def type2_layer_cost(out_dim, in_dim, tokens=None, weights_on_chip=False):
    """The SAME layer on the Type-2 path, for a like-for-like comparison.

    Type-2 maps a patch to a TOKEN and its 36 PEs to 36 output channels, so a layer is
    ceil(out_dim/36) passes x 9 lane-groups x in_dim MACs, and every patch needs the SAME weights --
    the 64x replication this comparison exists to quantify. Mirrors
    hardware/fpga/hostsim/driver48/qkv_type2_poc.cpp and qkv_cornerturn_cost.cpp.
    """
    passes = _ceil(out_dim, 36)
    nw = WORDS_PER_IMPORT
    compute = passes * nw * in_dim + passes * nw * 2          # MAC + START + SCALE_CLIP
    # weight delivery: one tile per (pass, in_channel), DMA'd + LDG'd, optionally corner-turned
    loads = passes * in_dim
    deliver = loads * (BITS + (IMPORT_CYC if weights_on_chip else 0))
    return {
        "compute_cycles": compute,
        "weight_cycles": deliver,
        "total_cycles": compute + deliver,
        "dma_bytes": loads * PE_SIZE * PE_SIZE,
        "tokens_in_parallel": PA * PA,                        # 64 patches = 64 tokens at once
    }


def compare(M, N, K, D=4, overlap=True):
    os_ = cost(M, N, K, "OS", D, overlap)
    ws_ = cost(M, N, K, "WS", D, overlap)
    winner = "OS" if os_["cycles"] <= ws_["cycles"] else "WS"
    return os_, ws_, winner


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A = rng.integers(-8, 8, size=(100, 130)); B = rng.integers(-8, 8, size=(130, 96))
    assert np.array_equal(gemm_output_stationary(A, B), gemm_ref(A, B))
    assert np.array_equal(gemm_weight_stationary(A, B), gemm_ref(A, B))
    print("both dataflows bit-exact vs reference GEMM (arbitrary sizes)\n")

    def row(name, M, N, K, D=4):
        o, w, win = compare(M, N, K, D)
        print(f"  {name:22} {M:>5}x{N:<5}x{K:<5} | OS {o['cycles']:>9,} ({o['dsp_util']:4.0%}) "
              f"| WS {w['cycles']:>9,} ({w['dsp_util']:4.0%}) | -> {win}")

    print("Encoder linear layers (M=40 tokens, D=4 DSP/patch):  OS cyc (util) | WS cyc (util) | winner")
    for name, N, K in [("QKV", 192, 64), ("attn-out", 64, 64), ("MLP-up", 128, 64), ("MLP-down", 64, 128)]:
        row(name, 40, N, K)

    print("\nGeneral GEMM sweep (square, D=4):")
    for S in (48, 96, 192, 384, 768):
        row(f"{S}^3", S, S, S)

    print("\nPacked path vs the rejected bit-serial-NEWS alternative (192^3, OS):")
    p = cost(192, 192, 192, "OS"); b = cost(192, 192, 192, "OS", bitserial=True)
    print(f"  packed  : {p['cycles']:>10,} cyc ({p['dsp_util']:.0%} util)")
    print(f"  bitserial:{b['cycles']:>10,} cyc ({b['dsp_util']:.0%} util)  -> {b['cycles']/p['cycles']:.1f}x slower")
