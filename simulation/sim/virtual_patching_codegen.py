"""RTL code generator for virtual-patching kernels (blocked layout).

Lowers a virtual (logical) shift into the REAL instruction stream the sequencer runs: a
sequence of Type-1 MOV (self / intra-PE region copy) and NEWS (neighbour / physical grid
shift) words, with region + field offsets folded into the addresses. This is the whole
"RTL" of virtual patching — zero new fabric, just these emitted instructions on the
existing machine. The op logic is `sim.virtual_patching.decompose_shift`, already proven
bit-exact vs native in the golden model; this module turns each op into an instruction word.
"""
from sim.golden_module import ALUOps, NEWS_DIR
from sim.simulator_ir import ALU_MOV, Instruction, InstructionKind
from sim.virtual_patching import decompose_shift

# physical PE-read step (dpy, dpx) -> the NEWS direction that reads that neighbour PE
_STEP_TO_DIR = {(1, 0): NEWS_DIR.NORTH, (-1, 0): NEWS_DIR.SOUTH,
                (0, -1): NEWS_DIR.EAST, (0, 1): NEWS_DIR.WEST}


def _mov(rd, rs1, bits):
    return Instruction(InstructionKind.TYPE1, op=ALU_MOV, rd=rd, rs1=rs1, bits=bits).encode_rtl() & 0xFFFFFFFF


def _news(rd, rs1, direction, bits):
    return Instruction(InstructionKind.NEWS, op=direction, rd=rd, rs1=rs1, bits=bits).encode_rtl() & 0xFFFFFFFF


def region_addr(region, field, region_size):
    """Physical base address of `field` inside virtual `region`."""
    return region * region_size + field


def emit_virtual_shift(R, dy, dx, *, src_field, dst_field, region_size, bits):
    """Instruction words for a blocked virtual shift (dy, dx): dst_field receives src_field
    shifted by (dy, dx) in the logical image. Interior regions become intra-PE MOVs, block-
    edge regions become physical NEWSs — the compiler picks per region. Returns list[int]."""
    words = []
    for kind, dr, sr, dpy, dpx in decompose_shift(R, dy, dx):
        rd = region_addr(dr, dst_field, region_size)
        rs = region_addr(sr, src_field, region_size)
        if kind == "MOV":
            words.append(_mov(rd, rs, bits))
        else:
            words.append(_news(rd, rs, _STEP_TO_DIR[(dpy, dpx)], bits))
    return words


def emit_replicate(R, *, src_region, field, region_size, bits):
    """MOV a field from one region into every other region (populate all V regions)."""
    words = []
    for r in range(R * R):
        if r != src_region:
            words.append(_mov(region_addr(r, field, region_size),
                              region_addr(src_region, field, region_size), bits))
    return words


# ---- Program-builder variants (so the numpy reference can run the same kernel) ----
def append_replicate(prog, R, *, src_region, field, region_size, bits):
    """Append region-replication MOVs to a Program builder."""
    for r in range(R * R):
        if r != src_region:
            prog.mov(region_addr(r, field, region_size),
                     region_addr(src_region, field, region_size), bits)
    return prog


def append_virtual_shift(prog, R, dy, dx, *, src_field, dst_field, region_size, bits):
    """Append a blocked virtual shift (self MOV / neighbour NEWS per region) to a Program."""
    for kind, dr, sr, dpy, dpx in decompose_shift(R, dy, dx):
        rd = region_addr(dr, dst_field, region_size)
        rs = region_addr(sr, src_field, region_size)
        if kind == "MOV":
            prog.mov(rd, rs, bits)
        else:
            prog.news(rd, rs, _STEP_TO_DIR[(dpy, dpx)], bits)
    return prog


# ---- block-matching optical-flow ops (the cheap, memory-fitting flow) ----
def append_absdiff(prog, R, *, dst, a, b, region_size, bits):
    """Per region: dst = |a - b|  (MOV a -> SUB b -> ABS.PE), computed over bits+1 planes so
    the signed difference of two `bits`-wide unsigned values does not overflow."""
    w = bits + 1
    for r in range(R * R):
        d, aa, bb = (region_addr(r, f, region_size) for f in (dst, a, b))
        prog.mov(d, aa, w)                       # dst = a  (top plane 0)
        prog.type1(ALUOps.SUB, d, bb, w)         # dst = dst - b = a - b (signed)
        prog.abs_(d, d, w)                       # dst = |a - b|
    return prog


def append_argmin(prog, R, *, cost, best_cost, best_u, best_v, tmp, u_val, v_val,
                  region_size, bits):
    """Per region: where cost < best_cost, adopt (u_val, v_val) and the new best cost.
    Compare (cost-best_cost) -> predicate from the sign bit -> predicated MOV-immediates."""
    for r in range(R * R):
        c, bcst, bu, bv, tm = (region_addr(r, f, region_size)
                               for f in (cost, best_cost, best_u, best_v, tmp))
        prog.setp()                              # all PEs active for the unmasked compare
        prog.mov(tm, c, bits + 1)                # tmp = cost (sign plane 0)
        prog.type1(ALUOps.SUB, tm, bcst, bits + 1)   # tmp = cost - best_cost
        prog.movp(tm + bits)                     # pred = sign bit  (cost < best_cost)
        prog.movi(bu, u_val & 0xF, 4)            # predicated: best_u = u_val
        prog.movi(bv, v_val & 0xF, 4)            # predicated: best_v = v_val
        prog.mov(bcst, c, bits)                  # predicated: best_cost = cost
    return prog
