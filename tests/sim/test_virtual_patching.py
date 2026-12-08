"""M0 golden-sim model for virtual patching: bit-exact vs a native 48R x 48R reference,
for both layouts and R in {1,2,4}, plus a first-order NEWS bake-off."""
import numpy as np
import pytest

from sim.virtual_patching import PE, VirtualGrid, ref_news, ref_shift, ref_stencil_3x3


def run_stencil_3x3(g: VirtualGrid, kernel, src=0, acc=1, tmp=2):
    """A real 3x3 convolution built ONLY from virtual primitives: for each of the 9
    taps, gather the neighbour (shift) and multiply-accumulate (scale_add). Exercises
    NEWS (incl. diagonals) + ALU + the tile-edge halo together."""
    g.clear(acc)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            k = kernel[dy + 1][dx + 1]
            if k:
                g.shift(tmp, src, dy, dx)
                g.scale_add(acc, tmp, k)

LAYOUTS = ["quadrant", "blocked"]
RS = [1, 2, 4]
DIRS = ["N", "S", "E", "W"]


def _img(R, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(-128, 128, size=(PE * R, PE * R), dtype=np.int64)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("R", RS)
def test_layout_roundtrip(layout, R):
    """load_image -> read_image is identity (the layout bijection is correct)."""
    g = VirtualGrid(R, layout=layout)
    img = _img(R, seed=R)
    g.load_image(img)
    assert np.array_equal(g.read_image(), img)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("R", RS)
def test_pointwise(layout, R):
    """A per-region pointwise ALU op matches the native logical op."""
    g = VirtualGrid(R, layout=layout)
    img = _img(R, seed=R + 10)
    g.load_image(img, field=0)
    g.pointwise(dst=1, src=0, fn=lambda a: a * 2 + 3)
    assert np.array_equal(g.read_image(field=1), img * 2 + 3)


@pytest.mark.parametrize("direction", DIRS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("R", RS)
def test_news_matches_native(direction, layout, R):
    """The virtual NEWS shift produces the SAME result as a native 48R x 48R shift —
    the core correctness claim of virtual patching."""
    g = VirtualGrid(R, layout=layout)
    img = _img(R, seed=R * 7 + ord(direction))
    g.load_image(img, field=0)
    g.news(dst=1, src=0, direction=direction)
    assert np.array_equal(g.read_image(field=1), ref_news(img, direction))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("R", RS)
def test_stencil_3x3_matches_native(layout, R):
    """A real 3x3 convolution run as a virtual kernel (V passes on the 48x48 grid)
    produces exactly the native 48R x 48R convolution — virtual patching works on a
    genuine spatial kernel, not just a single shift."""
    g = VirtualGrid(R, layout=layout, nfields=4)
    img = _img(R, seed=R * 3 + 1)
    g.load_image(img, field=0)
    kernel = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]          # Gaussian-ish 3x3
    run_stencil_3x3(g, kernel)
    assert np.array_equal(g.read_image(field=1), ref_stencil_3x3(img, kernel))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_stencil_3x3_laplacian_edge(layout):
    """Edge-detect (Laplacian) at 96x96 — a kernel with a negative centre, R=2."""
    g = VirtualGrid(2, layout=layout, nfields=4)
    img = _img(2, seed=99)
    g.load_image(img, field=0)
    kernel = [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    run_stencil_3x3(g, kernel)
    assert np.array_equal(g.read_image(field=1), ref_stencil_3x3(img, kernel))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("R", RS)
def test_tiled_load_matches_pixelwise(layout, R):
    """The V-tile DMA loader lands data identically to per-pixel placement — the host
    de-interleave (host_tiles) is the correct inverse of the layout bijection."""
    img = _img(R, seed=R + 20)
    g_pix = VirtualGrid(R, layout=layout); g_pix.load_image(img)
    g_dma = VirtualGrid(R, layout=layout); g_dma.load_tiled(img)
    assert np.array_equal(g_pix.mem, g_dma.mem)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("R", RS)
def test_tiled_roundtrip(layout, R):
    """load_tiled -> store_tiled is identity (the full DMA-in / DMA-out data path)."""
    g = VirtualGrid(R, layout=layout)
    img = _img(R, seed=R * 5 + 2)
    g.load_tiled(img)
    assert np.array_equal(g.store_tiled(), img)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("R", [2, 4])
def test_tiled_load_stencil_store(layout, R):
    """The COMPLETE path the RTL must reproduce: tiled DMA in -> 3x3 stencil (virtual
    primitives, V passes) -> tiled DMA out, bit-exact vs the native 48R x 48R convolution."""
    g = VirtualGrid(R, layout=layout, nfields=4)
    img = _img(R, seed=R * 11 + 3)
    g.load_tiled(img, field=0)
    kernel = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    run_stencil_3x3(g, kernel)
    out = g.store_tiled(field=1)
    assert np.array_equal(out, ref_stencil_3x3(img, kernel))


def test_blocked_tiles_are_strided():
    """Blocked host tiles are the strided sub-sample frame[dy::R, dx::R] (the de-interleave
    the loader keeps out of fabric); quadrant tiles are contiguous 48x48 quadrants."""
    R = 2
    frame = _img(R, seed=7)
    gb = VirtualGrid(R, layout="blocked")
    tb = gb.host_tiles(frame)
    assert np.array_equal(tb[0], frame[0::R, 0::R])      # region 0 = (dy,dx)=(0,0)
    assert np.array_equal(tb[3], frame[1::R, 1::R])      # region 3 = (dy,dx)=(1,1)
    assert gb.dma_plan()["strided"] is True
    gq = VirtualGrid(R, layout="quadrant")
    tq = gq.host_tiles(frame)
    assert np.array_equal(tq[0], frame[0:PE, 0:PE])      # contiguous top-left quadrant
    assert gq.dma_plan()["strided"] is False


@pytest.mark.parametrize("dxy", [(1, 0), (-1, 0), (0, 1), (0, -1)])
@pytest.mark.parametrize("R", [2, 4])
def test_shift_decomposed_matches_native(R, dxy):
    """The firmware decomposition (self region-MOV + neighbour physical-NEWS) reproduces the
    native shift bit-exact, and splits into exactly R*(R-1) self-MOVs + R neighbour-NEWSs."""
    dy, dx = dxy
    g = VirtualGrid(R, layout="blocked", nfields=3)
    img = _img(R, seed=R * 13 + dy * 3 + dx)
    g.load_image(img, field=0)
    nmov, nnews = g.shift_decomposed(1, 0, dy, dx)
    assert np.array_equal(g.read_image(1), ref_shift(img, dy, dx))
    assert (nmov, nnews) == (R * (R - 1), R)


def test_laplacian_edge_via_decomposition():
    """A real 3x3 edge kernel (cardinal Laplacian) built ONLY from decomposed shifts +
    pointwise accumulate is bit-exact vs the native convolution — a genuine spatial kernel
    running on nothing but the two hardware-proven primitives."""
    R = 2
    g = VirtualGrid(R, layout="blocked", nfields=6)
    img = _img(R, seed=77)
    g.load_image(img, field=0)
    g.clear(5)
    g.scale_add(5, 0, -4)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        g.shift_decomposed(4, 0, dy, dx)
        g.scale_add(5, 4, 1)
    assert np.array_equal(g.read_image(5), ref_stencil_3x3(img, [[0, 1, 0], [1, -4, 1], [0, 1, 0]]))


def test_optical_flow_lucas_kanade_via_vp():
    """Dense Lucas-Kanade optical flow at 192x192 (R=4, V=16), computed entirely from VP
    primitives (shift_decomposed + pointwise), is bit-exact vs a native 192x192 reference at
    every integer stage — a real CV algorithm on virtual patching at max resolution."""
    from sim.virtual_patching_optical_flow import F, lk_via_vp, native_lk, texture
    R = 4
    n = PE * R
    g = VirtualGrid(R, layout="blocked", nfields=20)
    g.load_image(texture(n), field=F.I1)
    g.load_image(texture(n, dx=2, dy=1), field=F.I2)
    lk_via_vp(g)
    ref = native_lk(texture(n), texture(n, dx=2, dy=1))
    for name in ("Ix", "Iy", "It", "det", "unum", "vnum"):
        assert np.array_equal(g.read_image(getattr(F, name)), ref[name]), f"{name} mismatch"


def test_block_matching_flow_192(tmp_path):
    """The cheap, memory-fitting flow: block matching at 192x192 (R=4). Keeps both frames
    resident and searches a small neighbourhood for the best match — all ~8-bit fields, so it
    fits the per-PE budget where Lucas-Kanade did not. Bit-exact vs native + recovers the exact
    integer motion."""
    from sim.virtual_patching_block_flow import N, R, block_flow, bu, bv, native_block_flow, texture
    f1, f2 = texture(N), texture(N, dx=2, dy=1)
    g = VirtualGrid(R, layout="blocked", nfields=11)
    g.load_image(f1, field=0)          # I1
    g.load_image(f2, field=1)          # I2
    block_flow(g)
    u, v = g.read_image(bu), g.read_image(bv)
    nu, nv = native_block_flow(f1, f2)
    assert np.array_equal(u, nu) and np.array_equal(v, nv)
    assert (np.median(u), np.median(v)) == (2, 1)         # recovers the exact motion
    assert g.V * (8 + 8 + 8 + 3 + 3 + 8 + 8) < 1000       # working set fits the per-PE memory (736 < 1000)

    # save input + output PNGs so the flow can be verified by eye
    try:
        import os
        import cv2
        cv2.imwrite(str(tmp_path / "vp_flow_input.png"),
                    np.hstack([f1, f2]).astype(np.uint8))            # [frame 1 | frame 2]
        out = cv2.cvtColor(f1.astype(np.uint8), cv2.COLOR_GRAY2BGR)  # recovered flow over frame 1
        for y in range(6, N, 12):
            for x in range(6, N, 12):
                cv2.arrowedLine(out, (x, y), (int(x + 5 * u[y, x]), int(y + 5 * v[y, x])),
                                (60, 220, 90), 1, tipLength=0.4)
        cv2.putText(out, f"recovered flow = ({int(np.median(u))},{int(np.median(v))}) px",
                    (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 220, 90), 1)
        cv2.imwrite(str(tmp_path / "vp_flow_output.png"), out)
    except Exception:  # noqa: BLE001 — visualization is optional (needs cv2)
        pass


def test_news_bakeoff_report(capsys):
    """First-order bake-off: classify each NEWS read as easy-physical (same region,
    neighbour PE), cheap intra-PE (same PE, other region), or hard tile-edge crossing
    (other PE AND region). Prints the comparison for R=2 and R=4."""
    print("\nNEWS-W move classification (per virtual-pixel reads):")
    print(f"{'R':>2} {'layout':>9} {'phys_news':>10} {'intra_PE':>9} {'tile_edge':>10}")
    for R in (2, 4):
        for layout in LAYOUTS:
            g = VirtualGrid(R, layout=layout)
            g.load_image(_img(R), field=0)
            g.news(dst=1, src=0, direction="W")
            c = g.cost()
            print(f"{R:>2} {layout:>9} {c['phys_news']:>10} {c['intra_moves']:>9} {c['halo']:>10}")
    out = capsys.readouterr().out
    assert "phys_news" in out
