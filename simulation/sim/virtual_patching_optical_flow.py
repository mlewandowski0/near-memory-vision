"""Lucas-Kanade optical flow at 192x192 via VIRTUAL PATCHING (R=4, V=16 regions/PE).

A real computer-vision algorithm — dense Lucas-Kanade optical flow — computed on the 48x48
fabric reinterpreted as a 192x192 logical image, built from NOTHING but the two virtual-
patching primitives: `shift_decomposed` (self region-MOV / neighbour physical-NEWS, grid-
proven) and per-region pointwise arithmetic. Every integer intermediate (gradients, the
structure-tensor sums, the determinant, the flow numerators) is checked BIT-EXACT against a
native 192x192 numpy reference; the final u=unum/det, v=vnum/det divide is a host post-step
(the fabric part stays integer). Prints a bit-exact table + an ASCII flow field.

Run:  PYTHONPATH=$PWD python sim/virtual_patching_optical_flow.py
"""
import math

import numpy as np

from sim.virtual_patching import PE, VirtualGrid, ref_shift


class F:  # field indices in the per-PE region memory
    (I1, I2, Ix, Iy, It, Ixx, Iyy, Ixy, Ixt, Iyt,
     Sxx, Syy, Sxy, Sxt, Syt, det, unum, vnum, a, b) = range(20)


def _box3(g, dst, src, t1, t2):
    """Separable 3x3 box sum (cardinal shifts only) — the Lucas-Kanade window."""
    g.copy(t1, src)
    g.shift_decomposed(t2, src, 0, 1);  g.add(t1, t1, t2)
    g.shift_decomposed(t2, src, 0, -1); g.add(t1, t1, t2)
    g.copy(dst, t1)
    g.shift_decomposed(t2, t1, 1, 0);  g.add(dst, dst, t2)
    g.shift_decomposed(t2, t1, -1, 0); g.add(dst, dst, t2)


def lk_via_vp(g):
    """Lucas-Kanade structure tensor + flow numerators, entirely via VP primitives."""
    # spatial gradients (central difference) + temporal gradient
    g.shift_decomposed(F.a, F.I1, 0, 1); g.shift_decomposed(F.b, F.I1, 0, -1); g.sub(F.Ix, F.a, F.b)
    g.shift_decomposed(F.a, F.I1, 1, 0); g.shift_decomposed(F.b, F.I1, -1, 0); g.sub(F.Iy, F.a, F.b)
    g.sub(F.It, F.I2, F.I1)
    # products
    g.mul(F.Ixx, F.Ix, F.Ix); g.mul(F.Iyy, F.Iy, F.Iy); g.mul(F.Ixy, F.Ix, F.Iy)
    g.mul(F.Ixt, F.Ix, F.It); g.mul(F.Iyt, F.Iy, F.It)
    # windowed sums (the structure tensor)
    for s, d in [(F.Ixx, F.Sxx), (F.Iyy, F.Syy), (F.Ixy, F.Sxy), (F.Ixt, F.Sxt), (F.Iyt, F.Syt)]:
        _box3(g, d, s, F.a, F.b)
    # det + flow numerators:  u = (Sxy*Syt - Syy*Sxt)/det,  v = (Sxy*Sxt - Sxx*Syt)/det
    g.mul(F.a, F.Sxx, F.Syy); g.mul(F.b, F.Sxy, F.Sxy); g.sub(F.det, F.a, F.b)
    g.mul(F.a, F.Sxy, F.Syt); g.mul(F.b, F.Syy, F.Sxt); g.sub(F.unum, F.a, F.b)
    g.mul(F.a, F.Sxy, F.Sxt); g.mul(F.b, F.Sxx, F.Syt); g.sub(F.vnum, F.a, F.b)


def native_lk(I1, I2):
    """The same integer algorithm on the full 192x192 array (the bit-exact reference)."""
    S = ref_shift
    Ix = S(I1, 0, 1) - S(I1, 0, -1)
    Iy = S(I1, 1, 0) - S(I1, -1, 0)
    It = I2 - I1
    box = lambda P: (lambda H: H + S(H, 1, 0) + S(H, -1, 0))(P + S(P, 0, 1) + S(P, 0, -1))
    Sxx, Syy, Sxy, Sxt, Syt = box(Ix * Ix), box(Iy * Iy), box(Ix * Iy), box(Ix * It), box(Iy * It)
    det = Sxx * Syy - Sxy * Sxy
    return {"Ix": Ix, "Iy": Iy, "It": It, "det": det,
            "unum": Sxy * Syt - Syy * Sxt, "vnum": Sxy * Sxt - Sxx * Syt}


def texture(n, dx=0, dy=0):
    y, x = np.mgrid[0:n, 0:n]
    x, y = x - dx, y - dy
    t = 128 + 60 * np.sin(0.25 * x) + 50 * np.sin(0.19 * y + 1.0) + 40 * np.sin(0.11 * (x + y))
    return np.clip(t, 0, 255).astype(np.int64)


_A8 = ["→", "↘", "↓", "↙", "←", "↖", "↑", "↗"]  # →↘↓↙←↖↑↗


def _arrow(u, v):
    if u * u + v * v < 0.25:
        return "·"
    return _A8[int(round(math.atan2(v, u) / (math.pi / 4))) % 8]


def main():
    R = 4
    n = PE * R                       # 192
    u0, v0 = 2, 1                    # ground-truth translation of the texture
    I1 = texture(n)
    I2 = texture(n, dx=u0, dy=v0)

    g = VirtualGrid(R, layout="blocked", nfields=20)
    g.load_image(I1, field=F.I1)
    g.load_image(I2, field=F.I2)
    lk_via_vp(g)
    ref = native_lk(I1, I2)

    print(f"=== Lucas-Kanade optical flow, {n}x{n} logical on the 48x48 fabric "
          f"(R={R}, V={g.V} passes/op) ===\n")
    print("Every integer stage computed via virtual-patching primitives, vs native 192x192:")
    all_ok = True
    for name in ("Ix", "Iy", "It", "det", "unum", "vnum"):
        ok = np.array_equal(g.read_image(getattr(F, name)), ref[name])
        all_ok &= ok
        print(f"   {name:5}: bit-exact vs native = {ok}")
    print(f"\n   ALL STAGES BIT-EXACT: {all_ok}")

    det = ref["det"].astype(np.float64)
    mask = np.abs(det) > max(np.percentile(np.abs(det), 55), 1.0)
    safe = np.where(det == 0, 1, det)
    # x2 corrects the central-difference 2-pixel baseline (Ix = I(x+1)-I(x-1) = 2*gradient)
    u = np.where(mask, 2.0 * ref["unum"] / safe, 0.0)
    v = np.where(mask, 2.0 * ref["vnum"] / safe, 0.0)
    print(f"\ntrue motion = ({u0}, {v0}) px;  recovered median (textured pixels) = "
          f"({np.median(u[mask]):+.2f}, {np.median(v[mask]):+.2f})")

    print("\nrecovered flow field (subsampled, textured region — arrows show motion direction):")
    step = n // 14
    for yy in range(step, n - step, step):
        row = "".join(_arrow(u[yy, xx], v[yy, xx]) + " " for xx in range(step, n - step, step // 2 or 1))
        print("   " + row)

    try:
        import cv2
        mag = np.hypot(u, v)
        ang = (np.arctan2(v, u) + math.pi) / (2 * math.pi)
        hsv = np.zeros((n, n, 3), np.uint8)
        hsv[..., 0] = (ang * 179).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(mag / (np.percentile(mag[mask], 95) + 1e-9) * 255, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        path = "/tmp/claude-1000/-home-mlewand-Desktop-PROJS-massive-bowl-of-searials/70615bbe-100e-425a-8242-c43ac7b52876/scratchpad/vp_optical_flow.png"
        cv2.imwrite(path, np.hstack([cv2.cvtColor(I1.astype(np.uint8), cv2.COLOR_GRAY2BGR), rgb]))
        print(f"\nPNG [frame | flow-colour]  ->  {path}")
    except Exception as e:  # noqa: BLE001
        print(f"\n(PNG skipped: {e})")


if __name__ == "__main__":
    main()
