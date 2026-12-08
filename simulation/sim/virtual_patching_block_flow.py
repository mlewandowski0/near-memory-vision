"""Block-matching optical flow at 192x192 via virtual patching — the CHEAP, memory-fitting method.

Lucas-Kanade's structure-tensor intermediates grow to ~48 bits and blow the per-PE memory at
R=4. Block matching doesn't: keep both frames resident and, assuming small motion, search a small
neighbourhood for the displacement that best matches (minimum sum-of-absolute-difference). Every
field stays ~8-bit, so the whole thing FITS at R=4 and 192x192 runs on the real 1000-word budget.

Ops used: virtual shift (self-MOV / neighbour-NEWS), SUB+ABS (absdiff), and a compare->predicate
->MOV arg-min update — all existing fabric. Run: PYTHONPATH=$PWD python sim/virtual_patching_block_flow.py
"""
import math
import sys

import numpy as np

from sim.virtual_patching import PE, VirtualGrid, ref_shift

R = 4
N = PE * R                                   # 192
SEARCH = 3                                   # search +/- SEARCH px (must be < R = 4)
I1, I2, I1b, I2b, bc, bu, bv, shf, cost, t0, t1 = range(11)


def box3(g, dst, src):                       # light 3x3 blur -> robust matching
    g.copy(t0, src)
    g.shift_decomposed(t1, src, 0, 1);  g.add(t0, t0, t1)
    g.shift_decomposed(t1, src, 0, -1); g.add(t0, t0, t1)
    g.copy(dst, t0)
    g.shift_decomposed(t1, t0, 1, 0);   g.add(dst, dst, t1)
    g.shift_decomposed(t1, t0, -1, 0);  g.add(dst, dst, t1)


def block_flow(g):
    """The kernel: blur both frames, then for every candidate displacement keep the best match."""
    box3(g, I1b, I1)
    box3(g, I2b, I2)
    g.fill(bc, 1 << 20); g.fill(bu, 0); g.fill(bv, 0)
    for cy in range(-SEARCH, SEARCH + 1):
        for cx in range(-SEARCH, SEARCH + 1):
            g.shift_decomposed(shf, I2b, cy, cx)     # frame 2 shifted by candidate (cy, cx)
            g.absdiff(cost, I1b, shf)                # matching cost at this displacement
            g.select_lt(cost, bc, bu, bv, cx, cy)    # adopt it where it beats the best so far


def native_block_flow(f1, f2):
    S = ref_shift
    box = lambda P: (lambda H: H + S(H, 1, 0) + S(H, -1, 0))(P + S(P, 0, 1) + S(P, 0, -1))
    a, b = box(f1), box(f2)
    bc_ = np.full_like(a, 1 << 20); bu_ = np.zeros_like(a); bv_ = np.zeros_like(a)
    for cy in range(-SEARCH, SEARCH + 1):
        for cx in range(-SEARCH, SEARCH + 1):
            c = np.abs(a - S(b, cy, cx)); m = c < bc_
            bu_ = np.where(m, cx, bu_); bv_ = np.where(m, cy, bv_); bc_ = np.where(m, c, bc_)
    return bu_, bv_


def texture(n, dx=0, dy=0):
    y, x = np.mgrid[0:n, 0:n]; x, y = x - dx, y - dy
    t = 128 + 60 * np.sin(0.25 * x) + 50 * np.sin(0.19 * y + 1) + 40 * np.sin(0.11 * (x + y))
    return np.clip(t, 0, 255).astype(np.int64)


def main():
    u0, v0 = 2, 1
    f1, f2 = texture(N), texture(N, dx=u0, dy=v0)
    g = VirtualGrid(R, layout="blocked", nfields=11)
    g.load_image(f1, field=I1); g.load_image(f2, field=I2)
    block_flow(g)
    u, v = g.read_image(bu), g.read_image(bv)
    nu, nv = native_block_flow(f1, f2)

    print(f"=== Block-matching optical flow @ {N}x{N}  (R={R}, V={g.V} regions/PE, search +/-{SEARCH}) ===\n")
    print("  bit-exact vs native reference:", bool(np.array_equal(u, nu) and np.array_equal(v, nv)))
    print(f"  true motion ({u0},{v0})px;  recovered median ({np.median(u):+.1f}, {np.median(v):+.1f})px")

    # memory: widest field ~8-bit; peak working set (during matching) per region:
    per_region = 8 + 8 + 8 + 3 + 3 + 8 + 8   # I1b,I2b,bc,bu,bv,shf,cost
    print(f"\n  memory: ~{per_region} addr/region x {g.V} regions = {per_region * g.V} of 1000 "
          f"per-PE words  ->  FITS at R={R} (LK needed ~3200).")

    try:
        import cv2
        u2, v2 = u.astype(float), v.astype(float)
        base = cv2.cvtColor(f1.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for y in range(6, N, 8):
            for x in range(6, N, 8):
                cv2.arrowedLine(base, (x, y), (int(x + 4 * u2[y, x]), int(y + 4 * v2[y, x])),
                                (60, 220, 90), 1, tipLength=0.4)
        mag = np.hypot(u2, v2); hsv = np.zeros((N, N, 3), np.uint8)
        hsv[..., 0] = ((np.arctan2(v2, u2) + math.pi) / (2 * math.pi) * 179).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(mag / (mag.max() + 1e-9) * 255, 0, 255).astype(np.uint8)
        out = sys.argv[1] if len(sys.argv) > 1 else "build/demos/block_flow_output.png"
        cv2.imwrite(out, np.hstack([base, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)]))
        print(f"  wrote {out}")
    except Exception as e:  # noqa: BLE001
        print(f"  (png skipped: {e})")


if __name__ == "__main__":
    main()
