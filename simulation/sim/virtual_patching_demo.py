"""Virtual-patching decomposition demo / dump.

Runs a virtual NEWS and a real 3x3 edge kernel on a 96x96 image, performed ONLY as the
firmware decomposition (self = intra-PE region-MOV, neighbour = physical grid-NEWS), and
shows it reproduces the native result BIT-EXACT — with a dump of the op sequence (which
region is 'self' vs 'neighbour') and an ASCII visual. The two primitives it uses were each
proven on the real grid+sequencer (tests/rtl/virtual_patching_grid_test.py).

Run:  PYTHONPATH=$PWD python sim/virtual_patching_demo.py
"""
import numpy as np

from sim.virtual_patching import NEWS, PE, VirtualGrid, ref_shift, ref_stencil_3x3

RAMP = " .:-=+*#%@"


def ascii_img(a):
    a = a.astype(float)
    lo, hi = a.min(), a.max()
    n = (a - lo) / (hi - lo + 1e-9)
    return "\n".join("".join(RAMP[min(len(RAMP) - 1, int(v * (len(RAMP) - 1)))] for v in row) for row in n)


def scene(R):
    n = PE * R
    yy, xx = np.mgrid[0:n, 0:n]
    img = (xx * 30 // n).astype(np.int64)                                  # faint gradient
    img[(yy - n // 3) ** 2 + (xx - 2 * n // 3) ** 2 < (n // 8) ** 2] = 200  # disk
    img[n // 2:n // 2 + n // 4, n // 4:n // 4 + n // 5] = 255               # square
    return img


def main():
    R = 2
    g = VirtualGrid(R, layout="blocked", nfields=6)
    img = scene(R)
    g.load_image(img, field=0)
    n = PE * R
    print(f"=== Virtual patching decomposition — {n}x{n} logical on the 48x48 fabric, "
          f"R={R}, V={g.V} regions/PE ===\n")

    # (1) each cardinal virtual NEWS, self/neighbour split + native match
    print("Per virtual NEWS: how many regions are 'self' (intra-PE MOV) vs 'neighbour' (physical NEWS),")
    print("and does the decomposition reproduce the native shift exactly?\n")
    for d in ("N", "S", "E", "W"):
        dy, dx = NEWS[d]
        tr = []
        g.shift_decomposed(1, 0, dy, dx, trace=tr)
        ok = np.array_equal(g.read_image(1), ref_shift(img, dy, dx))
        nmov = sum(1 for t in tr if t[0] == "MOV")
        nnews = sum(1 for t in tr if t[0] == "NEWS")
        print(f"   NEWS-{d}:  {nmov} self-MOV + {nnews} neighbour-NEWS   ->  bit-exact vs native: {ok}")

    # (2) dump the actual firmware op sequence for one NEWS
    tr = []
    g.shift_decomposed(1, 0, *NEWS["W"], trace=tr)
    print("\nfirmware op sequence emitted for ONE virtual NEWS-W (R=2, 4 regions):")
    for kind, dr, sr, dpy, dpx in tr:
        where = "self (same PE)" if kind == "MOV" else f"neighbour PE ({dpy:+d},{dpx:+d})"
        print(f"   region {dr} <- region {sr}   via {kind:4}  [{where}]")

    # (3) a REAL 3x3 edge kernel via the decomposition, bit-exact vs native
    lap = [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    g.clear(5)
    g.scale_add(5, 0, -4)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        g.shift_decomposed(4, 0, dy, dx)
        g.scale_add(5, 4, 1)
    edge = g.read_image(5)
    edge_native = ref_stencil_3x3(img, lap)
    print(f"\n3x3 Laplacian EDGE kernel via decomposition  vs  native convolution:")
    print(f"   max |difference| = {int(np.abs(edge - edge_native).max())}   (0 = bit-exact)")

    # (4) ASCII visual — the square, original vs its edge-detected outline
    y0, x0, h, w = n // 2 - 3, n // 4 - 4, 22, 30
    print("\noriginal (crop around the square):")
    print(ascii_img(img[y0:y0 + h, x0:x0 + w]))
    print("\nedge via virtual patching (same crop) — a hollow outline = the kernel worked:")
    print(ascii_img(np.abs(edge)[y0:y0 + h, x0:x0 + w]))

    # (5) optional PNG montage for a richer view
    try:
        import cv2
        def norm(a):
            a = a.astype(float); a -= a.min(); a /= (a.max() + 1e-9); return (a * 255).astype(np.uint8)
        montage = np.hstack([norm(img), norm(np.abs(edge)), norm(np.abs(edge_native)),
                             norm(np.abs(edge - edge_native))])
        path = "/tmp/claude-1000/-home-mlewand-Desktop-PROJS-massive-bowl-of-searials/70615bbe-100e-425a-8242-c43ac7b52876/scratchpad/vp_decomposition.png"
        cv2.imwrite(path, montage)
        print(f"\nPNG montage [original | edge-decomposed | edge-native | diff]  ->  {path}")
    except Exception as e:  # noqa: BLE001
        print(f"\n(PNG montage skipped: {e})")


if __name__ == "__main__":
    main()
