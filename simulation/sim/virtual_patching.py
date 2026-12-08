"""Virtual patching — M0 golden-sim model (the executable spec).

Reinterprets the 48x48 physical PE grid as a 48R x 48R LOGICAL grid by giving each
PE V = R^2 memory regions (one virtual pixel each) and running the kernel in V passes.
R is a runtime parameter (R in {1,2,4}); the same model serves 48/96/192.

Two layouts are modelled so the RTL bake-off can pick the cheaper:

  quadrant : the logical image is split into RxR quadrants of 48x48; PE (py,px) holds
             pixel (py,px) of each quadrant, one per region. Intra-quadrant NEWS is the
             ordinary physical neighbour shift; only quadrant edges (every 48 px) need
             the halo carried between passes.
  blocked  : PE (py,px) owns the RxR block of adjacent pixels [py*R:py*R+R, px*R:px*R+R].
             Most NEWS becomes intra-PE region arithmetic (no physical move); only block
             edges (every R px) cross to a neighbour PE.

This is a FUNCTIONAL model (one int value per virtual-pixel field, several fields per
region) — bit-planes are an RTL detail. It is the bit-exact reference the RTL differential
will check against, and it counts physical-NEWS vs intra-PE moves for the bake-off.
"""
from __future__ import annotations

import numpy as np

PPA = 8            # patches per axis
PATCH = 6          # PEs per patch axis
PE = PPA * PATCH   # 48 physical PEs per axis

# NEWS: (dy, dx) the offset of the neighbour a pixel READS from. WEST shift = pull the
# east neighbour (vx+1) toward the west, i.e. dst[vy,vx] = src[vy,vx+1] -> read offset +x.
NEWS = {
    "N": (1, 0),   # read south neighbour (vy+1) -> data moves north
    "S": (-1, 0),
    "E": (0, -1),
    "W": (0, 1),   # read east neighbour (vx+1) -> data moves west
}


def decompose_shift(R, dy, dx):
    """The firmware decomposition of a blocked virtual (logical) shift (dy, dx): a list of
    ops ``(kind, dst_region, src_region, dpy, dpx)`` where kind is 'MOV' (neighbour stays in
    this PE — intra-PE region copy) or 'NEWS' (neighbour is the adjacent PE — physical grid
    shift by (dpy, dpx)). The self/neighbour choice is fixed per region, so this is emitted at
    COMPILE time; the fabric only runs MOVs and NEWSs. Shared by the golden model
    (`VirtualGrid.shift_decomposed`) and the RTL code generator (`virtual_patching_codegen`)."""
    ops = []
    for r in range(R * R):
        bdy, bdx = divmod(r, R)
        ty, tx = bdy + dy, bdx + dx                       # neighbour within-block position
        dpy = 1 if ty >= R else (-1 if ty < 0 else 0)     # block-crossing PE step (0 = stays)
        dpx = 1 if tx >= R else (-1 if tx < 0 else 0)
        src_region = (ty % R) * R + (tx % R)
        kind = "MOV" if (dpy == 0 and dpx == 0) else "NEWS"
        ops.append((kind, r, src_region, dpy, dpx))
    return ops


class VirtualGrid:
    def __init__(self, R: int, layout: str = "quadrant", nfields: int = 8,
                 dtype=np.int64):
        assert R in (1, 2, 4), "supported R in {1,2,4} (power-of-two stride)"
        assert layout in ("quadrant", "blocked")
        self.R = R
        self.V = R * R
        self.layout = layout
        self.LOG = PE * R                       # logical resolution per axis
        self.nfields = nfields
        # physical memory: [region, py, px, field]
        self.mem = np.zeros((self.V, PE, PE, nfields), dtype=dtype)
        # bake-off counters
        self.phys_news = 0     # physical neighbour shifts (cross-PE moves)
        self.intra_moves = 0   # intra-PE region reads (free address arithmetic)
        self.halo_cols = 0     # boundary columns/rows carried between passes

    # ---- layout bijection: logical (vy,vx) <-> (region r, py, px) ----
    def to_phys(self, vy: int, vx: int):
        if self.layout == "quadrant":
            qy, py = divmod(vy, PE)
            qx, px = divmod(vx, PE)
            return qy * self.R + qx, py, px
        else:  # blocked
            py, dy = divmod(vy, self.R)
            px, dx = divmod(vx, self.R)
            return dy * self.R + dx, py, px

    def to_log(self, r: int, py: int, px: int):
        if self.layout == "quadrant":
            qy, qx = divmod(r, self.R)
            return qy * PE + py, qx * PE + px
        else:
            dy, dx = divmod(r, self.R)
            return py * self.R + dy, px * self.R + dx

    # ---- LDG / STG: host image <-> physical memory (field 0 by default) ----
    def load_image(self, img: np.ndarray, field: int = 0):
        assert img.shape == (self.LOG, self.LOG)
        for vy in range(self.LOG):
            for vx in range(self.LOG):
                r, py, px = self.to_phys(vy, vx)
                self.mem[r, py, px, field] = img[vy, vx]

    def read_image(self, field: int = 0) -> np.ndarray:
        out = np.zeros((self.LOG, self.LOG), dtype=self.mem.dtype)
        for r in range(self.V):
            for py in range(PE):
                for px in range(PE):
                    vy, vx = self.to_log(r, py, px)
                    out[vy, vx] = self.mem[r, py, px, field]
        return out

    # ---- Tiled host I/O (OPEN-V3): the frame is DMA'd as V tiles, one per region/pass ----
    # The host de-interleaves the 48R x 48R frame into V physical-grid-sized (48x48) tiles
    # per the layout; the loader then does V plain per-region loads, reusing the region_base
    # offset it already needs for compute — so NO extra scatter address-generator in fabric
    # (the resource-lean choice for the RTL loader). blocked tiles are strided in the frame,
    # quadrant tiles are contiguous 48x48 quadrants.
    def host_tiles(self, frame: np.ndarray) -> list:
        """Host-side de-interleave: frame (LOG x LOG) -> V tiles (PE x PE); tile r -> region r.
          blocked  : tile r = frame[dy::R, dx::R]        (strided sub-sample; r = dy*R+dx)
          quadrant : tile r = frame[qy*PE:.., qx*PE:..]  (contiguous quadrant; r = qy*R+qx)
        This is exactly the address pattern a strided DMA (or a host rearrange) must produce."""
        assert frame.shape == (self.LOG, self.LOG)
        tiles = []
        for r in range(self.V):
            if self.layout == "blocked":
                dy, dx = divmod(r, self.R)
                tiles.append(np.ascontiguousarray(frame[dy::self.R, dx::self.R]))
            else:
                qy, qx = divmod(r, self.R)
                tiles.append(np.ascontiguousarray(
                    frame[qy * PE:(qy + 1) * PE, qx * PE:(qx + 1) * PE]))
        return tiles

    def frame_from_tiles(self, tiles) -> np.ndarray:
        """Inverse of host_tiles — reassemble the frame from V region tiles (the STG path)."""
        frame = np.zeros((self.LOG, self.LOG), dtype=self.mem.dtype)
        for r in range(self.V):
            if self.layout == "blocked":
                dy, dx = divmod(r, self.R)
                frame[dy::self.R, dx::self.R] = tiles[r]
            else:
                qy, qx = divmod(r, self.R)
                frame[qy * PE:(qy + 1) * PE, qx * PE:(qx + 1) * PE] = tiles[r]
        return frame

    def load_tiled(self, frame: np.ndarray, field: int = 0):
        """LDG as the RTL performs it: V per-region tile loads (host pre-de-interleaved).
        Functionally identical to load_image, but models the V-transfer tiled DMA path."""
        for r, tile in enumerate(self.host_tiles(frame)):
            assert tile.shape == (PE, PE)
            self.mem[r, :, :, field] = tile

    def store_tiled(self, field: int = 0) -> np.ndarray:
        """STG: read each region as a PE x PE tile; host reassembles the frame."""
        return self.frame_from_tiles([self.mem[r, :, :, field] for r in range(self.V)])

    def dma_plan(self) -> dict:
        """Host I/O cost: V transfers of one 48x48 tile each (LOG^2 pixels total); blocked
        tiles strided in the frame buffer, quadrant tiles contiguous."""
        return {"transfers": self.V, "tile_shape": (PE, PE),
                "strided": self.layout == "blocked", "pixels": self.LOG * self.LOG}

    # ---- pointwise ALU (per region = one pass): dst = fn(src) ----
    def pointwise(self, dst: int, src: int, fn):
        for r in range(self.V):                          # V passes
            self.mem[r, :, :, dst] = fn(self.mem[r, :, :, src])

    def clear(self, field: int):
        self.mem[:, :, :, field] = 0

    def scale_add(self, dst: int, src: int, k):
        """dst += k * src, per region (one pass each) — the stencil accumulate."""
        for r in range(self.V):
            self.mem[r, :, :, dst] += k * self.mem[r, :, :, src]

    # binary/unary pointwise — per region, no cross-region dependency (trivially "free").
    def copy(self, dst: int, src: int):
        self.mem[:, :, :, dst] = self.mem[:, :, :, src]

    def add(self, dst: int, a: int, b: int):
        self.mem[:, :, :, dst] = self.mem[:, :, :, a] + self.mem[:, :, :, b]

    def sub(self, dst: int, a: int, b: int):
        self.mem[:, :, :, dst] = self.mem[:, :, :, a] - self.mem[:, :, :, b]

    def mul(self, dst: int, a: int, b: int):
        self.mem[:, :, :, dst] = self.mem[:, :, :, a] * self.mem[:, :, :, b]

    def fill(self, dst: int, value: int):
        self.mem[:, :, :, dst] = value

    def absdiff(self, dst: int, a: int, b: int):
        """|a - b| per region — SUB then ABS.PE (both existing ops)."""
        self.mem[:, :, :, dst] = np.abs(self.mem[:, :, :, a] - self.mem[:, :, :, b])

    def select_lt(self, cost, best_cost, best_u, best_v, u_val, v_val):
        """Block-matching arg-min update: where cost < best_cost, adopt (u_val, v_val) and the
        new best cost. On the fabric this is a compare (SUB -> sign) -> predicate -> predicated
        MOV-immediate — all existing ops, all narrow."""
        for r in range(self.V):
            m = self.mem[r, :, :, cost] < self.mem[r, :, :, best_cost]
            self.mem[r, :, :, best_u] = np.where(m, u_val, self.mem[r, :, :, best_u])
            self.mem[r, :, :, best_v] = np.where(m, v_val, self.mem[r, :, :, best_v])
            self.mem[r, :, :, best_cost] = np.where(m, self.mem[r, :, :, cost], self.mem[r, :, :, best_cost])

    # ---- virtual gather: dst[vy,vx] = src[vy+dy, vx+dx] on the logical grid (edges 0) ----
    def shift(self, dst: int, src: int, dy: int, dx: int):
        out = np.zeros((self.V, PE, PE), dtype=self.mem.dtype)
        for r in range(self.V):                          # one pass per region
            for py in range(PE):
                for px in range(PE):
                    vy, vx = self.to_log(r, py, px)
                    ny, nx = vy + dy, vx + dx            # the logical neighbour read
                    if 0 <= ny < self.LOG and 0 <= nx < self.LOG:
                        nr, npy, npx = self.to_phys(ny, nx)
                        out[r, py, px] = self.mem[nr, npy, npx, src]
                        if (nr, npy, npx) == (r, py, px):
                            pass                          # self (never, dir != 0)
                        elif nr == r:
                            self.phys_news += 1           # same region, neighbour PE
                        elif (npy, npx) == (py, px):
                            self.intra_moves += 1         # same PE, different region
                        else:
                            self.halo_cols += 1           # different PE AND region (tile edge)
        for r in range(self.V):
            self.mem[r, :, :, dst] = out[r]

    def news(self, dst: int, src: int, direction: str):
        dy, dx = NEWS[direction]
        self.shift(dst, src, dy, dx)

    # ---- op-level DECOMPOSITION: exactly what the firmware emits on real hardware ----
    # A virtual shift is NOT one magic op. Per region it is EITHER an intra-PE region-MOV
    # (the logical neighbour stays inside this PE's block — "self") OR a physical grid-NEWS
    # (the neighbour is across the block edge, in the adjacent PE — "neighbour"). The
    # self/neighbour split is fixed per region (same for every block), so the COMPILER picks
    # the op per region; the fabric only ever runs MOVs and NEWSs. These two primitives were
    # each proven on the real grid (tests/rtl/virtual_patching_grid_test.py).
    def _region_mov(self, dst_field, dst_region, src_field, src_region):
        """Intra-PE region copy (a MOV): every PE writes dst-region from its own src-region."""
        self.mem[dst_region, :, :, dst_field] = self.mem[src_region, :, :, src_field]

    def _physical_news(self, dst_field, dst_region, src_field, src_region, dpy, dpx):
        """Physical grid NEWS (the existing hardware shift): dst[py,px] = src[py+dpy,px+dpx],
        zero-filled at the grid edge; reads src-region field, writes dst-region field."""
        src = self.mem[src_region, :, :, src_field]
        out = np.zeros_like(src)
        y0, y1 = max(0, -dpy), PE - max(0, dpy)
        x0, x1 = max(0, -dpx), PE - max(0, dpx)
        out[y0:y1, x0:x1] = src[y0 + dpy:y1 + dpy, x0 + dpx:x1 + dpx]
        self.mem[dst_region, :, :, dst_field] = out

    def shift_decomposed(self, dst, src, dy, dx, trace=None):
        """A virtual (logical) shift performed as the firmware would emit it: per region,
        a self region-MOV or a neighbour physical-NEWS. Bit-exact with `shift`/native, but
        built ONLY from the two hardware-proven primitives. Returns (n_mov, n_news); if
        `trace` is a list, appends (kind, dst_region, src_region, dpy, dpx) per op."""
        assert self.layout == "blocked", "decomposition is defined for the blocked layout"
        n_mov = n_news = 0
        for kind, r, src_region, dpy, dpx in decompose_shift(self.R, dy, dx):
            if kind == "MOV":
                self._region_mov(dst, r, src, src_region)
                n_mov += 1
            else:
                self._physical_news(dst, r, src, src_region, dpy, dpx)
                n_news += 1
            if trace is not None:
                trace.append((kind, r, src_region, dpy, dpx))
        return n_mov, n_news

    def cost(self) -> dict:
        return {"passes": self.V, "phys_news": self.phys_news,
                "intra_moves": self.intra_moves, "halo": self.halo_cols}

    def news_op_count(self, direction: str) -> dict:
        """Cycle-relevant bake-off metric: per virtual NEWS, how many of the V passes
        need a real cross-PE physical shift (1 NEWS cycle each) vs a free intra-PE
        region read. A region moves uniformly (all its pixels share dy/dx), so one
        interior check per region classifies the pass."""
        dy, dx = NEWS[direction]
        phys = intra = 0
        for r in range(self.V):
            py, px = PE // 2, PE // 2                     # interior pixel, away from grid edge
            vy, vx = self.to_log(r, py, px)
            _, npy, npx = self.to_phys(vy + dy, vx + dx)
            if (npy, npx) == (py, px):
                intra += 1                               # same PE, other region (address arithmetic)
            else:
                phys += 1                                # cross-PE physical NEWS shift
        return {"passes": self.V, "phys_news_ops": phys, "intra_ops": intra}


# ---- logical reference (native 48R x 48R, no virtualisation) ----
def ref_shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(img)
    n = img.shape[0]
    for vy in range(n):
        for vx in range(n):
            ny, nx = vy + dy, vx + dx
            if 0 <= ny < n and 0 <= nx < n:
                out[vy, vx] = img[ny, nx]
    return out


def ref_news(img: np.ndarray, direction: str) -> np.ndarray:
    return ref_shift(img, *NEWS[direction])


def ref_stencil_3x3(img: np.ndarray, kernel) -> np.ndarray:
    """Native 3x3 convolution (zero-padded): out = Σ_{dy,dx in -1..1} k[dy+1][dx+1]·img[y+dy,x+dx]."""
    out = np.zeros_like(img)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            k = kernel[dy + 1][dx + 1]
            if k:
                out = out + k * ref_shift(img, dy, dx)
    return out
