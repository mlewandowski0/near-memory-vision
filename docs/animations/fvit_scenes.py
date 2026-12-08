"""fViT tokenisation: from the Cereals array to one token per patch (manim community 0.19).

Part 1 of the fViT video (Figure 16; see tools/docs/media/README.md). Render it alone, flicker-free, from the
repository root:

    FVIT_MODEL=build/baselines/fvit-model \\
    python tools/docs/media/manim_render.py docs/animations/fvit_scenes.py FvitTokens --out build/x/FvitTokens.mp4

FVIT_MODEL is the unpacked fViT input archive
(hardware/fpga/release_200mhz_2026_09_30/workload-inputs.tar.gz); only input.ppm is read, and its hash is checked.
The motion follows 0:05-0:40 of the Segment This Thing video (the image is cut into foveated patches, the patches
are spread apart and downsampled to one size), but it starts from the array and ends with the placement of the
tokens on the 8 x 8 patch grid instead of a flat token array.

Facts each stage shows, and where they were checked
  * The array: 8 x 8 patches of 6 x 6 PEs, 48 x 48 PEs; the 36 PEs of a patch share one memory block (AGENTS.md).
  * The input: the 48 x 48 RGB reference input of the measured runs, one pixel per PE (fvit_pipeline_figure.py).
  * The tokens: hardware/fpga/linux/foveated_host.cpp make_token_map, 16 x 16 cells of 3 x 3 px around the image
    centre; tokens 0-15 are one cell (3 x 3 px), 16-27 are 2 x 2 cells (6 x 6 px), 28-39 are 4 x 4 cells (12 x 12 px).
  * One size: Model::tokenize applies a 3 x 3, stride-3 convolution with 64 outputs to every cell and averages the
    cells of each token. The convolution is linear, so averaging first gives the same token up to integer rounding;
    the shrunken tiles show that average of each token's 3 x 3-pixel cells, not a resampled thumbnail.
  * The placement: token t goes to patch (t // 8, t % 8) (hardware/fpga/sw/encoder_app/src/main.cpp
    place_tokens_per_patch_impl), and its 64 channels are spread over the 36 PEs, PE p holding channels p and
    36 + p (place_channels_across_pes); 24 patches stay idle. Colours and numbering follow fvit_pipeline.png (b).
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UL, UP, Create, FadeIn, FadeOut, FadeTransform,
                   LaggedStart, Line, Rectangle, Scene, Square, VGroup)
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/presentations/cereals_talk_25min"))
sys.path.insert(0, str(ROOT / "tools/docs/media"))
from manim_scenes import BG, INK, LIGHT_T1, MUTED, T1, T2  # noqa: E402  (palette and fonts of the talk)
import manim_scenes  # noqa: E402
from fvit_pipeline_figure import level, token_map  # noqa: E402  (the host's token map, ported)

MODEL = Path(os.environ.get("FVIT_MODEL", ROOT / "build/baselines/fvit-model"))
INPUT_SHA = "e26e73b9794a8f071d41f509fcb9562e2a984c87329b17d178ba82dbb6ccd74b"
CACHE = ROOT / "build/docs-animations/cache"

LEVEL_FILL = ("#d62728", "#ff9f1c", "#8c8c99")      # L0, L1, L2 as in fvit_pipeline.png (b)
LEVEL_GAP = ("#e8888a", "#ffcb85", "#bcbcc4")       # the same colours, lighter, between the PEs
IDLE_FILL, IDLE_EDGE = "#ededed", "#c9d1db"
SIDE = 4.8                    # the 48 x 48 array, in scene units
CENTRE = DOWN * 0.1
PX = SIDE / 48                # one pixel = one PE
EXPLODE = 1.28                # the spread of the cut tiles around the centre
CELL = 3 * PX                 # one 3 x 3-pixel cell: the common token size
SLOT = 6 * PX * 0.92          # a token on its patch


def txt(s, size=26, color=INK, weight="NORMAL"):
    """The talk's text, set four times larger and scaled down: Pango spaces Carlito badly at small sizes."""
    return manim_scenes.txt(s, size * 4, color, weight).scale(0.25)


def at(y, x):
    """Scene point of image coordinate (y, x), in pixels from the top-left corner."""
    return CENTRE + RIGHT * (x - 24) * PX + DOWN * (y - 24) * PX


def pixels(arr: np.ndarray, side: float) -> VGroup:
    """An RGB array as one vector square per pixel, `side` wide, centred at the origin.

    Not an ImageMobject: Manim's Cairo camera resizes and places images on whole pixels, so a moving or shrinking
    image steps by one pixel at a time. Vector squares move smoothly. Each square is 4 % larger than the pitch so
    that the antialiased edges of neighbours overlap and leave no seams."""
    h, w = arr.shape[:2]
    pitch = side / w
    return VGroup(*[Square(pitch * 1.04, fill_color="#%02x%02x%02x" % tuple(int(v) for v in arr[y, x]),
                           fill_opacity=1, stroke_width=0).move_to(RIGHT * (x - (w - 1) / 2) * pitch
                                                                    + DOWN * (y - (h - 1) / 2) * pitch)
                    for y in range(h) for x in range(w)])


def tokens():
    """(cell row, cell column, cells per side) of tokens 0..39."""
    tm = token_map()
    out = []
    for t in range(40):
        ys, xs = np.nonzero(tm == t)
        out.append((int(ys.min()), int(xs.min()), int(ys.max() - ys.min() + 1)))
    return out


def pe_array(colours):
    """48 x 48 PEs grouped by 8 x 8 patch frames; colours(patch) -> (PE fill, PE edge or None, gap colour or None)."""
    gaps, pes = VGroup(), VGroup()
    for p in range(64):
        gap = colours(p)[2]
        if gap:
            gaps.add(Square(6 * PX, fill_color=gap, fill_opacity=1, stroke_width=0).move_to(at(p // 8 * 6 + 3, p % 8 * 6 + 3)))
    for r in range(48):
        for c in range(48):
            fill, edge, _ = colours((r // 6) * 8 + c // 6)
            pes.add(Square(PX * 0.78, fill_color=fill, fill_opacity=1, stroke_color=edge or fill,
                           stroke_width=0.8 if edge else 0).move_to(at(r + 0.5, c + 0.5)))
    frames = VGroup(*[Square(6 * PX, stroke_color=T1, stroke_width=2.2).move_to(at(pr * 6 + 3, pc * 6 + 3))
                      for pr in range(8) for pc in range(8)])
    return VGroup(gaps, pes, frames)


def slot(t):
    return at((t // 8) * 6 + 3, (t % 8) * 6 + 3)


class FvitTokens(Scene):
    def construct(self):
        raw = (MODEL / "input.ppm").read_bytes()
        if hashlib.sha256(raw).hexdigest() != INPUT_SHA:
            raise SystemExit(f"unexpected {MODEL / 'input.ppm'}")
        rgb = np.asarray(Image.open(MODEL / "input.ppm").convert("RGB"))
        toks = tokens()

        def head(s):
            return txt(s, 32, INK, "BOLD").to_corner(UL, buff=0.42)

        def foot(s):
            m = txt(s, 22, MUTED)
            if m.width > 13.2:
                m.scale_to_fit_width(13.2)
            return m.to_edge(DOWN, buff=0.32)

        def swap(old, new):
            return [FadeOut(old, shift=UP * 0.08), FadeIn(new, shift=UP * 0.08)]

        # 1. The array: 8 x 8 patches of 6 x 6 PEs.
        array = pe_array(lambda p: (LIGHT_T1, T1, None))
        title = head("Cereals: 8 × 8 patches of 6 × 6 PEs")
        cap = foot("48 × 48 = 2,304 PEs; the 36 PEs of a patch share one memory block")
        self.add(array, title, cap)
        self.wait(1.0)
        hp = Square(6 * PX, stroke_color=T2, stroke_width=5).move_to(at(9, 45))
        hpe = Square(PX, stroke_color=T2, stroke_width=4).move_to(at(40.5, 43.5))
        lab_p = txt("one patch: 6 × 6 PEs", 22, T2, "BOLD").move_to(at(9, 0)).align_to(RIGHT * 3.5, LEFT)
        lab_e = txt("one PE", 22, T2, "BOLD").move_to(at(40.5, 0)).align_to(RIGHT * 3.5, LEFT)
        lead_p = Line(hp.get_right(), lab_p.get_left() + LEFT * 0.1, color=T2, stroke_width=2)
        lead_e = Line(hpe.get_right(), lab_e.get_left() + LEFT * 0.1, color=T2, stroke_width=2)
        self.play(Create(hp), Create(lead_p), FadeIn(lab_p), run_time=0.8)
        self.play(Create(hpe), Create(lead_e), FadeIn(lab_e), run_time=0.8)
        self.wait(1.6)
        notes = VGroup(hp, hpe, lab_p, lab_e, lead_p, lead_e)

        # 2. The array fades out and the image takes its place, one pixel per PE. The image is built from the
        #    40 token tiles, so the cut in stage 3 needs no swap.
        t2 = head("The input: a 48 × 48 RGB image, one pixel per PE")
        c2 = foot("fViT segments the object at a point of interest, here the image centre")
        tiles, home, cuts = [], [], VGroup()
        for t, (r, c, n) in enumerate(toks):
            y0, x0, w = r * 3, c * 3, n * 3
            tile = pixels(rgb[y0:y0 + w, x0:x0 + w], w * PX).move_to(at(y0 + w / 2, x0 + w / 2))
            tiles.append(tile)
            home.append(tile.get_center() - CENTRE)
            cuts.add(Rectangle(width=w * PX, height=w * PX, stroke_color="#FFFFFF", stroke_width=3).move_to(tile))
        self.play(FadeOut(array), FadeOut(notes), *[FadeIn(m) for m in tiles], *swap(title, t2), *swap(cap, c2),
                  run_time=2.0)
        title, cap = t2, c2
        self.wait(1.5)

        # 3. Cut into 40 foveated tokens (coarse ring first), then spread the tiles apart.
        order = list(range(28, 40)) + list(range(16, 28)) + list(range(16))
        t3 = head("Cut into 40 foveated tokens")
        c3 = foot("small at the centre, coarse at the edge: 16 of 3 × 3 px, 12 of 6 × 6 px, 12 of 12 × 12 px")
        self.play(LaggedStart(*[Create(cuts[t]) for t in order], lag_ratio=0.08), *swap(title, t3), *swap(cap, c3),
                  run_time=3.0)
        title, cap = t3, c3
        self.wait(0.6)
        self.play(*[tiles[t].animate.move_to(CENTRE + home[t] * EXPLODE) for t in range(40)], FadeOut(cuts),
                  run_time=1.8)
        self.wait(1.2)

        # 4. Every token is averaged down to one 3 x 3-pixel cell: the size of the smallest tokens.
        cells = rgb.reshape(16, 3, 16, 3, 3).astype(float)
        small = []
        for t, (r, c, n) in enumerate(toks):
            mean = cells[r:r + n, :, c:c + n].mean(axis=(0, 2))
            tile = pixels(np.round(mean).astype(np.uint8), CELL)
            small.append(tile.move_to(tiles[t]))
        t4 = head("Every token to the same size")
        c4 = foot("each token is averaged down to one 3 × 3-pixel cell; the host tokenizer turns it into 64 int8 values")
        self.play(*[FadeTransform(tiles[t], small[t]) for t in range(40)], *swap(title, t4), *swap(cap, c4),
                  run_time=2.2)
        title, cap = t4, c4
        self.wait(1.5)

        # 5. The texture gives way to the colour of the token's size and to its index.
        boxes = [VGroup(Square(CELL, fill_color=LEVEL_FILL[level(t)], fill_opacity=1, stroke_width=0),
                        txt(str(t), 14, "#FFFFFF", "BOLD").set_stroke(LEVEL_FILL[level(t)], 0, background=True)).move_to(small[t]) for t in range(40)]
        legend = VGroup()
        for lv, text in enumerate(("3 × 3 px · tokens 0–15", "6 × 6 px · tokens 16–27", "12 × 12 px · tokens 28–39")):
            sw = Square(0.3, fill_color=LEVEL_FILL[lv], fill_opacity=1, stroke_width=0)
            legend.add(VGroup(sw, txt(text, 22, INK)).arrange(RIGHT, buff=0.18))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        legend_head = txt("colour = original size", 22, MUTED)
        legend = VGroup(legend_head, legend).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to(RIGHT * 4.75 + UP * 1.2)
        t5 = head("Colour: the token's size · number: its index")
        c5 = foot("tokens are numbered from the centre outwards, row by row within each size")
        self.play(*swap(title, t5), *swap(cap, c5), FadeIn(legend_head), run_time=0.8)
        title, cap = t5, c5
        for lv, ids in enumerate((range(16), range(16, 28), range(28, 40))):
            self.play(*[FadeOut(small[t]) for t in ids], *[FadeIn(boxes[t]) for t in ids], FadeIn(legend[1][lv]),
                      run_time=1.1)
        self.wait(1.5)

        # 6. Token t moves to patch t, row by row. Tokens in flight are drawn above the placed and the waiting ones.
        start = [b.get_center().copy() for b in boxes]

        def lift(dt):
            for t, b in enumerate(boxes):
                c = b.get_center()
                b.set_z_index(0 if np.allclose(c, start[t]) else 1 if np.allclose(c, slot(t)) else 2)

        t6 = head("Token t goes to patch t")
        c6 = foot("row-major on the 8 × 8 patch grid: the 40 tokens fill the first five rows")
        self.play(*swap(title, t6), *swap(cap, c6), run_time=0.8)
        title, cap = t6, c6
        self.add_updater(lift)
        self.play(LaggedStart(*[boxes[t].animate.scale(SLOT / CELL).move_to(slot(t)) for t in range(40)],
                              lag_ratio=0.07), run_time=6.0)
        self.remove_updater(lift)
        self.wait(1.0)

        # 7. The idle patches complete the grid, and the grid becomes the PE array again.
        idle = [Square(SLOT, fill_color=IDLE_FILL, fill_opacity=1, stroke_width=0).move_to(slot(p)) for p in range(40, 64)]
        idle_lab = txt("24 idle patches", 24, MUTED).move_to(at(39, 24)).set_stroke(IDLE_FILL, 8, background=True)
        t7 = head("One token per patch, 24 patches idle")
        c7 = foot("the 8 × 8 patch grid of the array: 40 patches hold a token, the other 24 do no work")
        self.play(LaggedStart(*[FadeIn(s) for s in idle], lag_ratio=0.04), FadeIn(idle_lab), *swap(title, t7),
                  *swap(cap, c7), run_time=2.0)
        title, cap = t7, c7
        self.wait(1.0)
        final = pe_array(lambda p: ((LEVEL_FILL[level(p)], None, LEVEL_GAP[level(p)]) if p < 40
                                    else (IDLE_FILL, IDLE_EDGE, None)))
        labels = [b[1] for b in boxes]
        for m in (*labels, idle_lab):
            m.set_z_index(2)                  # stay above the array while it fades in
        t8 = head("Back on the array: one token per patch")
        c8 = foot("each token's 64 channels are spread over the 36 PEs of its patch; 24 patches stay idle")
        self.play(FadeIn(final), *[FadeOut(b[0]) for b in boxes], *[FadeOut(s) for s in idle],
                  *[m.animate.set_stroke(LEVEL_FILL[level(t)], 6, background=True) for t, m in enumerate(labels)],
                  idle_lab.animate.set_stroke(BG, 8, background=True), *swap(title, t8), *swap(cap, c8), run_time=2.0)
        self.wait(3.0)
