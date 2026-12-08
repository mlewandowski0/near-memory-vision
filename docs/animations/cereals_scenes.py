"""Cereals documentation animations, in the visual language of the 25-minute talk (manim community 0.20.1).

Render from the repository root, one scene at a time:

    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libfontconfig.so.1 \\
    DUCK_CROP=/path/to/duck_crop.png \\
    .venv/bin/manim -qh --fps 30 --media_dir build/docs-animations \\
        docs/animations/cereals_scenes.py SramMacro          # or Predication, PixelPipeline, TeaserCard0 ... 7

Use -ql for previews. The preload works around the Anaconda fontconfig that manimpango otherwise picks up.
Palette, fonts, the duck image and the patch helpers come from
research/presentations/cereals_talk_25min/manim_scenes.py. DUCK_CROP (the 6144 x 6144 duck_crop.png, which is not
tracked) defaults to simulation/models/foveated_attention/duck_crop.png, then to the sibling checkout
../massive-bowl-of-searials-copy. Generated PNGs go to build/docs-animations/cache, and each staged scene writes
its chapter start times to build/docs-animations/chapters/<Scene>.json.

`python docs/animations/cereals_scenes.py --verify` re-checks the Predication kernel in the public simulator.

The web clips in docs/assets/design/ (sram_macro, predication, pixel_pipeline) are these renders re-encoded with
`ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p -crf 26 -preset slow -movflags +faststart -an out.mp4`; each
<name>_poster.png is one late frame scaled to 1600 px (SramMacro 36.2 s, Predication 42.8 s, PixelPipeline 22.7 s).
The teaser (docs/assets/design/teaser.mp4, poster at 87.5 s) is cut from the six talk clips plus the TeaserCard0-7
renders by `python docs/animations/cereals_scenes.py --teaser` (TEASER_SEGMENTS lists every cut and speed-up).

Facts each scene shows, and where they were checked
---------------------------------------------------
SramMacro (sram_macro.mp4)
  * An SRAM macro is M rows x W bits; one access reads or writes a whole row; decoder, sense amplifiers / write
    drivers / column I/O and control are shared by all W columns (slide 4 of the talk, edit_slides.py).
  * CACTI through the project's NanGate45 FakeRAM setup, 1,024 rows, single-port (1RW) macro. The 36-bit
    point is hardware/asic/mem/results/sram45_1024x36_1rw (cacti.cfg.out 107.836 x 168.919 um; LEF 107.92 x
    169.4 = 18,281.648 um^2). The other widths were re-run with the same cacti.cfg and binary
    (hardware/asic/build/tools/cacti45/cacti), changing only size, block size = ceil(W/8) bytes and bus width,
    then snapped to the cfg's 0.19 x 1.4 um grid as the LEF writer does (CACTI_DIMS below). Width 1 stops with
    "ERROR: no valid data array organizations found". Per stored bit: 0.60, 0.49, 0.50, 0.46 um^2 at 8, 16,
    36, 72 bits, as in research/presentations/cereals_talk_25min/HANDOVER.md section 4.
  * The deployed patch memory is 1,024 x 36 bits, one bit per PE per row (AGENTS.md; patch_2b.sv). The ASIC
    flow itself uses two mirrored 1R1W macros per patch (cereals_nangate45.cfg); the comparison here is
    between single-port macros of different widths only.
Predication (predication.mp4)
  * Kernel, run on duck(48) with SocSimulator and compared with NumPy by --verify below:
    SETP; LDG x 8; MOV d[0:8] <- pixel (8); MOVI d[8] <- 0 (1); MOVI mask <- 0 (1); SUBI d -= 110 (9, 9-bit);
    MOVP p <- d[8] (1); STP mask <- p (1); MOVI pixel <- 255 (8, predicated); SETP (1); MOVP p <- mask (1).
    The issue cycles in brackets are the cereals timing model's (kernel.timing()); docs/ISA.md section 5
    gives b cycles for a b-bit ALU operation and 1 for P/PI. The scene animates the instructions from SUBI on
    and starts with d and mask already set up (the 10 setup cycles are not shown).
  * Writes are predicated: hardware/rtl/predicate_out.sv writes pred ? result : old destination;
    MOVP / STP opcodes and "STP is itself predicated, clear the plane first" are docs/ISA.md section 4.3.
  * 285 PEs have p = 1 (pixel < 110) on duck(48), the same count as the NewsReduceBroadcast clip.
  * One predicate per PE, so a PE that holds r x r pixels (virtual patching) keeps one saved mask plane per
    pixel and reloads it with MOVP (1 cycle) before working on that pixel. This follows from the ISA; the
    scene draws it schematically. SCAMP's FLAG register plays the same role (BitSerial clip, talk slide 7).
PixelPipeline (pixel_pipeline.mp4)
  * Conceptual. Link energies e_MIPI ~ 100 pJ/B and e_stack (uTSV) ~ 1 pJ/B are the cited values in
    results/EVALUATION_REPORT.md (Feng et al., ICCAD 2023, preprint/refs.bib feng_invited_2023). No
    Cereals measurement is shown; the last card points to Results > Energy.
TeaserCard0-7 (title cards of teaser.mp4)
  * 48 x 48 PEs, 1,024 bits each, 64 patches x 4 int8 MAC lanes = 256 MACs per cycle (AGENTS.md).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, UL, UR, DL, DR, Arrow, Create, DashedLine, DoubleArrow, FadeIn, FadeOut,
                   ImageMobject, LaggedStart, Line, MoveAlongPath, Polygon, Rectangle, RoundedRectangle, Scene, Square,
                   Succession, Transform, VGroup, VMobject, Wait, linear)
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/presentations/cereals_talk_25min"))
import manim_scenes as ms  # noqa: E402  (palette, fonts, duck image and patch helpers of the talk)
from manim_scenes import (INK, IO, LIGHT_T1, LIGHT_T2, MONO, MUTED, PANEL, PES, RED, REGION_RGB, T1, T2, INSTR,  # noqa: E402
                          cell, core_grid, grid_image, hexrgb, left_at, memory_columns, patch_frame, txt)

for candidate in (os.environ.get("DUCK_CROP"), ms.DUCK,
                  ROOT.parent / "massive-bowl-of-searials-copy/simulation/models/foveated_attention/duck_crop.png"):
    if candidate and Path(candidate).exists():
        ms.DUCK = Path(candidate)
        break

OUT = ROOT / "build/docs-animations"
CACHE = OUT / "cache"
WHITE = "#FFFFFF"
GRID = "#C9D1DB"


# ----------------------------------------------------------------------------- shared helpers
def save(im: Image.Image, name: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    im.save(path)
    return str(path)


def fit(m, width):
    if m.width > width:
        m.scale_to_fit_width(width)
    return m


def swap(old, new):
    """Cross-fade text instead of morphing glyphs (morphs garble the in-between frames)."""
    return [FadeOut(old, shift=UP * 0.08), FadeIn(new, shift=UP * 0.08)]


def lines_(*rows, buff=0.12, aligned=LEFT):
    """rows: (text, size, colour[, weight]) -> a left-aligned VGroup."""
    return VGroup(*[txt(r[0], r[1], r[2], r[3] if len(r) > 3 else "NORMAL") for r in rows]).arrange(
        DOWN, aligned_edge=aligned, buff=buff)


class Staged(Scene):
    """A scene that records the start time of each stage (for chapter links on the docs page)."""

    def setup(self):
        self.chapters = []

    def chapter(self, label):
        self.chapters.append({"t": round(float(self.renderer.time), 1), "label": label})

    def tear_down(self):
        (OUT / "chapters").mkdir(parents=True, exist_ok=True)
        info = {"scene": type(self).__name__, "duration": round(float(self.renderer.time), 2), "chapters": self.chapters}
        (OUT / "chapters" / f"{type(self).__name__}.json").write_text(json.dumps(info, indent=1))


# ----------------------------------------------------------------------------- 1. SRAM macro
# CACTI 45 nm, 1,024 rows, single-port: (width, raw macro width um, raw height um) from cacti.cfg.out;
# None = "ERROR: no valid data array organizations found". The LEF writer snaps to the cfg grid (0.19 x 1.4 um).
CACTI_DIMS = [(1, None, None), (8, 62.3481, 78.184), (16, 103.276, 78.1145), (36, 107.836, 168.919),
              (72, 198.393, 169.214)]
SNAP_W, SNAP_H = 0.19, 1.4


def cacti_area_per_bit():
    out = []
    for w, x, y in CACTI_DIMS:
        if x is None:
            out.append((w, None, None))
            continue
        area = math.ceil(round(x / SNAP_W, 6)) * SNAP_W * math.ceil(round(y / SNAP_H, 6)) * SNAP_H
        out.append((w, area, area / (1024 * w)))
    return out


class SramMacro(Staged):
    """Why one wide memory per patch: macro anatomy, 36 x (M x 1) vs one M x 36, CACTI area per bit, the patch."""

    def construct(self):
        def capt(s, color=INK, y=-3.0, size=32, weight="NORMAL"):
            return fit(txt(s, size, color, weight), 13.2).move_to(UP * y)

        # ---- 1. anatomy
        self.chapter("A standard SRAM macro")
        title = txt("A standard SRAM macro: M rows × W bits", 40, INK, "BOLD").to_edge(UP, buff=0.4)
        cols, rows, cw, ch = 16, 10, 0.38, 0.28
        arr = VGroup(*[VGroup(*[cell(cw, ch, WHITE, stroke=GRID, sw=1) for _ in range(cols)]).arrange(RIGHT, buff=0)
                       for _ in range(rows)]).arrange(DOWN, buff=0).move_to(LEFT * 0.1 + UP * 0.45)
        arr_box = Rectangle(width=arr.width, height=arr.height, color=INK, stroke_width=2.5).move_to(arr)
        dec = Rectangle(width=1.55, height=arr.height, fill_color=LIGHT_T1, fill_opacity=1, stroke_color=T1,
                        stroke_width=2.5).next_to(arr, LEFT, buff=0.1)
        dec_lab = VGroup(txt("row", 28, T1, "BOLD"), txt("decoder", 28, T1, "BOLD")).arrange(DOWN, buff=0.05).move_to(dec)
        sa = Rectangle(width=arr.width, height=0.8, fill_color=PANEL, fill_opacity=1, stroke_color=MUTED,
                       stroke_width=2).next_to(arr, DOWN, buff=0.1)
        sa_lab = VGroup(txt("sense amplifiers · write drivers", 27, INK), txt("column I/O", 27, INK)).arrange(
            DOWN, buff=0.04).move_to(sa)
        ctl = Rectangle(width=1.55, height=0.8, fill_color=PANEL, fill_opacity=1, stroke_color=MUTED,
                        stroke_width=2).next_to(sa, LEFT, buff=0.1)
        ctl_lab = txt("control", 27, INK).move_to(ctl)
        w_arrow = DoubleArrow(arr.get_corner(UL) + UP * 0.28, arr.get_corner(UR) + UP * 0.28, buff=0, color=MUTED,
                              stroke_width=3, tip_length=0.18)
        w_lab = txt("W bits per row", 30, MUTED).next_to(w_arrow, UP, buff=0.08)
        m_arrow = DoubleArrow(arr.get_corner(UR) + RIGHT * 0.28, arr.get_corner(DR) + RIGHT * 0.28, buff=0,
                              color=MUTED, stroke_width=3, tip_length=0.18)
        m_lab = txt("M rows", 30, MUTED).next_to(m_arrow, RIGHT, buff=0.12)
        periphery = VGroup(dec, sa, ctl)
        self.play(FadeIn(title), run_time=0.8)
        self.play(FadeIn(arr), Create(arr_box), FadeIn(periphery), FadeIn(dec_lab), FadeIn(sa_lab), FadeIn(ctl_lab),
                  run_time=1.4)
        self.play(Create(w_arrow), FadeIn(w_lab), Create(m_arrow), FadeIn(m_lab), run_time=1.0)
        self.wait(1.2)

        # one access = one whole row
        self.chapter("One access = one whole row")
        k = 3
        row_hl = Rectangle(width=arr.width + 0.08, height=ch + 0.08, color=T2, stroke_width=5).move_to(arr[k])
        word = Line(dec.get_right() + UP * (arr[k].get_y() - dec.get_y()), arr[k].get_left(), color=T2, stroke_width=6)
        bitlines = VGroup(*[Line(arr[k][i].get_bottom(), [arr[k][i].get_x(), sa.get_top()[1], 0], color=T2,
                                 stroke_width=2.5) for i in range(cols)])
        cap = capt("one access reads or writes a whole row")
        self.play(FadeIn(cap), Create(word), Create(row_hl), *[c.animate.set_fill(LIGHT_T2) for c in arr[k]],
                  run_time=1.2)
        self.play(Create(bitlines), sa.animate.set_stroke(T2, 4), run_time=1.0)
        self.wait(1.6)

        self.chapter("Periphery shared by all W columns")
        new_cap = VGroup(capt("decoder, sense amplifiers and control are paid once", y=-2.85),
                         capt("and shared by all W columns", y=-3.45))
        self.play(*swap(cap, new_cap), *[m.animate.set_stroke(T2, 5) for m in periphery], run_time=1.0)
        cap = new_cap
        self.wait(2.2)
        self.play(FadeOut(VGroup(arr, arr_box, periphery, dec_lab, sa_lab, ctl_lab, w_arrow, w_lab, m_arrow, m_lab,
                                 row_hl, word, bitlines, cap)), run_time=0.8)

        # ---- 2. option A: one memory per PE
        self.chapter("A: one memory per PE (M × 1)")
        new_title = txt("36 PEs need 36 bits per access", 40, INK, "BOLD").to_edge(UP, buff=0.4)
        self.play(*swap(title, new_title), run_time=0.8)
        title = new_title

        def mini_macro():
            d = Rectangle(width=0.27, height=0.36, fill_color=LIGHT_T1, fill_opacity=1, stroke_color=T1, stroke_width=1.2)
            c = Rectangle(width=0.07, height=0.36, fill_color=WHITE, fill_opacity=1, stroke_color=INK,
                          stroke_width=1.2).next_to(d, RIGHT, buff=0.02)
            s = Rectangle(width=0.07, height=0.1, fill_color=PANEL, fill_opacity=1, stroke_color=MUTED,
                          stroke_width=1).next_to(c, DOWN, buff=0.02)
            t = Rectangle(width=0.27, height=0.1, fill_color=PANEL, fill_opacity=1, stroke_color=MUTED,
                          stroke_width=1).next_to(d, DOWN, buff=0.02)
            return VGroup(d, c, s, t)

        minis = VGroup(*[mini_macro() for _ in range(36)]).arrange_in_grid(6, 6, buff=(0.2, 0.1))
        minis.move_to(LEFT * 3.65 + UP * 0.75)
        head_a = txt("A · one memory per PE: M × 1", 32, RED, "BOLD").move_to([-3.65, 2.75, 0])
        key = VGroup(Rectangle(width=0.22, height=0.22, fill_color=LIGHT_T1, fill_opacity=1, stroke_color=T1, stroke_width=1.5),
                     txt("decoder", 26, INK),
                     Rectangle(width=0.22, height=0.22, fill_color=WHITE, fill_opacity=1, stroke_color=INK, stroke_width=1.5),
                     txt("bit cells", 26, INK),
                     Rectangle(width=0.22, height=0.22, fill_color=PANEL, fill_opacity=1, stroke_color=MUTED, stroke_width=1.5),
                     txt("sense amps, control", 26, INK)).arrange(RIGHT, buff=0.1)
        for i, dx in ((2, 0.22), (3, 0.22), (4, 0.44), (5, 0.44)):
            key[i].shift(RIGHT * dx)
        fit(key, 6.2).next_to(minis, DOWN, buff=0.25).set_x(-3.65)
        a_lines = VGroup(txt("36 decoders, 36 × sense amps + control", 28, INK),
                         txt("the periphery dominates", 28, RED, "BOLD"),
                         txt("generators do not build 1-bit-wide macros", 26, RED)).arrange(DOWN, buff=0.1)
        a_lines.move_to([-3.65, -2.45, 0])
        self.play(FadeIn(head_a), LaggedStart(*[FadeIn(m) for m in minis], lag_ratio=0.03), run_time=2.0)
        self.play(FadeIn(key), FadeIn(a_lines[0]), run_time=0.8)
        self.wait(0.8)
        self.play(FadeIn(a_lines[1:]), *[m[0].animate.set_stroke(RED, 1.6) for m in minis], run_time=0.9)
        self.wait(2.2)

        # ---- 3. option B: one memory per patch
        self.chapter("B: one memory per patch (M × 36)")
        brows, bw, bh = 12, 0.075, 0.2
        b_arr = VGroup(*[VGroup(*[cell(bw, bh, WHITE, stroke=GRID, sw=0.5) for _ in range(36)]).arrange(RIGHT, buff=0)
                         for _ in range(brows)]).arrange(DOWN, buff=0).move_to(RIGHT * 2.35 + UP * 0.8)
        b_box = Rectangle(width=b_arr.width, height=b_arr.height, color=INK, stroke_width=2).move_to(b_arr)
        b_dec = Rectangle(width=0.5, height=b_arr.height, fill_color=LIGHT_T1, fill_opacity=1, stroke_color=T1,
                          stroke_width=2).next_to(b_arr, LEFT, buff=0.06)
        b_sa = Rectangle(width=b_arr.width, height=0.36, fill_color=PANEL, fill_opacity=1, stroke_color=MUTED,
                         stroke_width=1.5).next_to(b_arr, DOWN, buff=0.06)
        b_ctl = Rectangle(width=0.5, height=0.36, fill_color=PANEL, fill_opacity=1, stroke_color=MUTED,
                          stroke_width=1.5).next_to(b_sa, LEFT, buff=0.06)
        b_mac = VGroup(b_dec, b_arr, b_box, b_sa, b_ctl)
        head_b = txt("B · one memory per patch: M × 36", 32, IO, "BOLD").move_to([3.55, head_a.get_y(), 0])
        pes = core_grid(0.31, 0.05).move_to(RIGHT * 5.55 + UP * 0.8)
        pes_lab = txt("36 PEs", 26, T1, "BOLD").next_to(pes, UP, buff=0.12)
        b_lines = VGroup(txt("1 decoder + 1 control for 36 PEs", 28, INK),
                         txt("row k = bit k of all 36 PEs", 28, IO, "BOLD"),
                         txt("one read feeds every one of them", 26, IO)).arrange(DOWN, buff=0.1)
        b_lines.move_to([head_b.get_x(), a_lines.get_y(), 0])
        self.play(FadeIn(head_b), FadeIn(b_mac), FadeIn(pes), FadeIn(pes_lab), run_time=1.4)
        self.play(FadeIn(b_lines[0]), run_time=0.7)
        self.wait(0.8)
        g = ms.duck(PES)
        # the patch whose bit-7 plane is most mixed (as PatchStructure picks it), so the row shows both values
        pr, pc = max(((r, c) for r in range(8) for c in range(8)),
                     key=lambda rc: -abs(((g[rc[0] * 6:rc[0] * 6 + 6, rc[1] * 6:rc[1] * 6 + 6] >> 7) & 1).mean() - 0.5))
        bits = ((g[pr * 6:pr * 6 + 6, pc * 6:pc * 6 + 6] >> 7) & 1).ravel()
        kb = 5
        b_hl = Rectangle(width=b_arr.width + 0.06, height=bh + 0.06, color=T2, stroke_width=4).move_to(b_arr[kb])
        row_k = txt("row k", 24, T2, "BOLD").next_to(b_dec, LEFT, buff=0.1).set_y(b_arr[kb].get_y())
        self.play(*[b_arr[kb][i].animate.set_fill(INK if bits[i] else WHITE) for i in range(36)], Create(b_hl),
                  FadeIn(row_k), FadeIn(b_lines[1]), run_time=1.0)
        flying = b_arr[kb].copy()
        targets = VGroup(*[Square(side_length=0.31, fill_color=INK if bits[i] else WHITE, fill_opacity=1, stroke_color=T2,
                                  stroke_width=2).move_to(pes[i]) for i in range(36)])
        self.play(Transform(flying, targets), FadeIn(b_lines[2]), run_time=1.6)
        self.wait(2.2)

        # ---- 4. CACTI numbers
        self.chapter("CACTI: area per stored bit")
        self.play(FadeOut(VGroup(head_a, minis, key, a_lines, head_b, b_mac, pes, pes_lab, b_lines, b_hl, row_k, flying)),
                  run_time=0.8)
        new_title = txt("CACTI · 45 nm · 1,024 rows", 40, INK, "BOLD").to_edge(UP, buff=0.4)
        sub = txt("area per stored bit, single-port macro", 30, MUTED).next_to(new_title, DOWN, buff=0.12)
        self.play(*swap(title, new_title), FadeIn(sub), run_time=0.8)
        title = new_title
        x0, scale, gap = -3.0, 9.0, 0.82
        base = Line([x0, 1.75, 0], [x0, 1.75 - 5 * gap + 0.25, 0], color=MUTED, stroke_width=2)
        chart = VGroup(base)
        anims = []
        for i, (w, area, per_bit) in enumerate(cacti_area_per_bit()):
            y = 1.5 - i * gap
            lab = txt(f"{w} bit wide" if w == 1 else f"{w} bits wide", 30, INK, "BOLD" if w == 36 else "NORMAL")
            lab.move_to([x0 - 0.2 - lab.width / 2, y, 0])
            if per_bit is None:
                val = txt("no valid macro", 30, RED, "BOLD").move_to([x0 + 0.25, y, 0], aligned_edge=LEFT)
                val.shift(RIGHT * (x0 + 0.25 - val.get_left()[0]))
                anims.append(FadeIn(VGroup(lab, val)))
                chart.add(lab, val)
                continue
            bar = RoundedRectangle(corner_radius=0.06, width=per_bit * scale, height=0.48, fill_color=T1 if w == 36 else "#A9C1DE",
                                   fill_opacity=1, stroke_width=0)
            bar.move_to([x0 + 0.03 + bar.width / 2, y, 0])
            val = txt(f"{per_bit:.2f} µm²", 30, INK, "BOLD" if w == 36 else "NORMAL").next_to(bar, RIGHT, buff=0.15)
            grp = VGroup(lab, bar, val)
            if w == 36:
                grp.add(txt("our patch memory", 26, T1, "BOLD").next_to(val, RIGHT, buff=0.3))
            chart.add(grp)
            anims.append(FadeIn(grp, shift=RIGHT * 0.15))
        self.play(Create(base), run_time=0.4)
        self.play(LaggedStart(*anims, lag_ratio=0.35), run_time=2.6)
        self.wait(1.4)
        area36 = cacti_area_per_bit()[3][1]
        total = VGroup(txt(f"one 1,024 × 36 macro = {area36 / 1e6:.3f} mm² ({area36:,.0f} µm²) for 36 PEs", 32, INK, "BOLD"))
        fit(total, 13.0).move_to(DOWN * 3.05)
        self.play(FadeIn(total, shift=UP * 0.1), run_time=0.9)
        self.wait(2.4)

        # ---- 5. the patch
        self.chapter("→ the patch")
        self.play(FadeOut(VGroup(chart, total, sub)), run_time=0.7)
        new_title = txt("→ the patch", 44, T1, "BOLD").to_edge(UP, buff=0.4)
        self.play(*swap(title, new_title), run_time=0.7)
        frame, _ = patch_frame(DOWN * 0.15, 9.6, 4.6, "patch")
        flab = txt("one patch", 30, T1, "BOLD").next_to(frame, UP, buff=0.08).align_to(frame, LEFT).shift(RIGHT * 0.15)
        mem = memory_columns(3.6, 2.9).move_to(frame.get_center() + LEFT * 2.4 + DOWN * 0.15)
        prow = Rectangle(width=3.6, height=0.24, fill_color=T2, fill_opacity=0.35, stroke_color=T2, stroke_width=3)
        prow.move_to(mem).shift(UP * 0.5)
        mem_lab = txt("memory: M rows × 36 bits", 26, INK, "BOLD").next_to(mem, UP, buff=0.12)
        core = core_grid(0.36, 0.05).move_to(frame.get_center() + RIGHT * 2.95 + DOWN * 0.15)
        core_lab = txt("36 PEs", 26, INK, "BOLD").next_to(core, UP, buff=0.12)
        feed = Arrow(mem.get_right(), core.get_left(), buff=0.15, color=T1, stroke_width=5)
        feed_lab = txt("1 row / clock", 24, T1).next_to(feed, DOWN, buff=0.06)
        self.play(Create(frame), FadeIn(flab), FadeIn(mem), FadeIn(mem_lab), FadeIn(core), FadeIn(core_lab), run_time=1.3)
        self.play(FadeIn(prow), Create(feed), FadeIn(feed_lab), run_time=0.9)
        end = VGroup(capt("one wide memory shared by a group of PEs", y=-2.95, weight="BOLD"),
                     capt("one bit per PE in every row", T1, y=-3.5))
        self.play(FadeIn(end), run_time=0.9)
        self.wait(3.0)


# ----------------------------------------------------------------------------- 2. predication
PRED_LINES = [(1, (235, 238, 242), 1), (6, (27, 34, 48), 5)]
T2_RGB = (200, 100, 30)


def pred_image(values: np.ndarray, mask: np.ndarray | None, name: str, px: int = 1440) -> str:
    """The image with grid lines; PEs with p = 1 tinted orange and outlined."""
    im = grid_image(values, px=px, lines=PRED_LINES).convert("RGBA")
    if mask is not None:
        n = values.shape[0]
        s = px / n
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for r, c in zip(*np.nonzero(mask)):
            od.rectangle((c * s, r * s, (c + 1) * s, (r + 1) * s), fill=T2_RGB + (95,))
        im = Image.alpha_composite(im, ov)
        d = ImageDraw.Draw(im)
        w = 9
        for r, c in zip(*np.nonzero(mask)):
            x0, y0, x1, y1 = c * s, r * s, (c + 1) * s, (r + 1) * s
            if r == 0 or not mask[r - 1, c]:
                d.line([(x0, y0), (x1, y0)], fill=T2_RGB, width=w)
            if r == n - 1 or not mask[r + 1, c]:
                d.line([(x0, y1), (x1, y1)], fill=T2_RGB, width=w)
            if c == 0 or not mask[r, c - 1]:
                d.line([(x0, y0), (x0, y1)], fill=T2_RGB, width=w)
            if c == n - 1 or not mask[r, c + 1]:
                d.line([(x1, y0), (x1, y1)], fill=T2_RGB, width=w)
    return save(im.convert("RGB"), name)


class Predication(Staged):
    """Threshold the duck: compare, set p from the sign, predicated write, save / restore p."""

    A, B, THR = (22, 20), (22, 34), 110
    CH, CW, GAP = 0.19, 0.5, 0.12
    REGS = [("pixel", 8, "#DCE8F6", T1), ("d", 9, "#EEE6F5", INSTR), ("mask", 1, LIGHT_T2, T2)]

    def construct(self):
        g = ms.duck(PES)
        p = g < self.THR
        n_sel = int(p.sum())
        written = np.where(p, 255, g).astype(np.uint8)
        a_pix, b_pix = int(g[self.A]), int(g[self.B])
        assert p[self.A] and not p[self.B]

        # ---- layout: image (left), two PE columns (middle), instruction box and notes (right)
        title = txt("Predication: one instruction, a per-PE enable bit p", 38, INK, "BOLD").to_edge(UP, buff=0.3)
        size, ipos = 5.0, LEFT * 4.35 + DOWN * 0.45
        img = ImageMobject(pred_image(g, None, "pred_img.png")).set_height(size).move_to(ipos)
        pix = size / PES
        tl = img.get_corner(UL)

        def pe_at(rc):
            return tl + RIGHT * (rc[1] + 0.5) * pix + DOWN * (rc[0] + 0.5) * pix

        marks = VGroup()
        for name, rc in (("a", self.A), ("b", self.B)):
            sq = Square(side_length=pix * 1.6, color=INK, stroke_width=5).move_to(pe_at(rc))
            tag = txt(name, 30, INK, "BOLD")
            tag_bg = RoundedRectangle(corner_radius=0.06, width=0.36, height=0.4, fill_color=WHITE, fill_opacity=0.9,
                                      stroke_width=0)
            lab = VGroup(tag_bg, tag).next_to(sq, UP, buff=0.06)
            tag.move_to(tag_bg)
            marks.add(VGroup(sq, lab))

        instr_box = RoundedRectangle(corner_radius=0.1, width=8.7, height=0.8, fill_color=PANEL, fill_opacity=1,
                                     stroke_width=0).move_to(RIGHT * 2.55 + UP * 2.55)
        instr = txt(" ", 30, INK, font=MONO).move_to(instr_box)
        cost = txt(" ", 28, T2, "BOLD").move_to(instr_box)

        def set_instr(s, c):
            new_i = txt(s, 30, INK, font=MONO)
            new_i.move_to(instr_box.get_left() + RIGHT * (0.3 + new_i.width / 2))
            new_c = txt(c, 28, T2, "BOLD")
            new_c.move_to(instr_box.get_right() + LEFT * (0.3 + new_c.width / 2))
            return [Transform(instr, new_i), Transform(cost, new_c)]

        # PE columns: pixel (8 bits), d (9 bits), mask (1 bit); LSB at the top as in BitSerial.
        top = 1.5
        xs = {"a": -0.15, "b": 1.6}
        cols, segs = {}, {}
        for key, x in xs.items():
            y = top
            cols[key] = {}
            for name, n, light, _ in self.REGS:
                cells = []
                for _ in range(n):
                    cells.append(cell(self.CW, self.CH, light, stroke="#AEB8C5", sw=1).move_to([x, y - self.CH / 2, 0]))
                    y -= self.CH
                cols[key][name] = VGroup(*cells)
                y -= self.GAP
        reg_labels = VGroup()
        for name, n, _, colour in self.REGS:
            seg = cols["a"][name]
            lab = txt(name, 26, colour, "BOLD")
            lab.move_to([seg.get_left()[0] - 0.15 - lab.width / 2, seg.get_y(), 0])
            reg_labels.add(lab)
            segs[name] = seg
        heads = VGroup(*[txt(f"PE {k}", 28, INK, "BOLD").move_to([xs[k], top + 0.3, 0]) for k in xs])

        def bits_anims(key, name, value, nbits, colour, light, only=None):
            out = []
            for i in range(nbits):
                if only is not None and i != only:
                    continue
                out.append(cols[key][name][i].animate.set_fill(colour if (value >> i) & 1 else light))
            return out

        def vlabel(key, name, s, colour=INK):
            seg = cols[key][name]
            return txt(s, 26, colour, "BOLD").move_to([seg.get_right()[0] + 0.12, seg.get_y(), 0], aligned_edge=LEFT).shift(
                RIGHT * 0)

        def place(lbl, key, name):
            seg = cols[key][name]
            return lbl.move_to([seg.get_right()[0] + 0.12 + lbl.width / 2, seg.get_y(), 0])

        vals = {}
        for key, v in (("a", a_pix), ("b", b_pix)):
            vals[(key, "pixel")] = place(txt(str(v), 26, INK, "BOLD"), key, "pixel")
            vals[(key, "d")] = place(txt(str(v), 26, INK, "BOLD"), key, "d")
        pboxes, pvals = {}, {}
        for key, x in xs.items():
            pboxes[key] = Rectangle(width=self.CW, height=0.44, fill_color=WHITE, fill_opacity=1, stroke_color=T2,
                                    stroke_width=3).move_to([x, -2.86, 0])
            pvals[key] = txt("1", 28, T2, "BOLD", MONO).move_to(pboxes[key])
        p_lab = txt("p", 30, T2, "BOLD").next_to(pboxes["a"], LEFT, buff=0.2)

        def initial_fill():
            for key, v in (("a", a_pix), ("b", b_pix)):
                for name, n, light, colour in self.REGS:
                    value = 0 if name == "mask" else v
                    for i in range(n):
                        cols[key][name][i].set_fill(colour if (value >> i) & 1 else light)

        initial_fill()

        def note(*rows):
            return left_at(lines_(*rows, buff=0.1), 2.95, 1.35, 3.95).align_to(UP * 1.75, UP)

        def capt(s, colour=INK):
            return fit(txt(s, 30, colour), 13.4).move_to(DOWN * 3.6)

        # ---- 0. setup
        self.chapter("Every PE holds one pixel")
        self.add(title)
        cap = capt("every PE holds one pixel · 48 × 48 PEs, one instruction stream")
        self.play(FadeIn(img), FadeIn(cap), run_time=1.0)
        self.play(FadeIn(marks), FadeIn(heads), *[FadeIn(cols[k][n]) for k in xs for n in cols[k]], FadeIn(reg_labels),
                  *[FadeIn(v) for v in vals.values()], FadeIn(VGroup(*pboxes.values(), *pvals.values(), p_lab)),
                  FadeIn(instr_box), run_time=1.4)
        info = note(("d = a 9-bit copy of the pixel", 28, INK), ("mask = a cleared bit plane", 28, INK),
                    ("p = 1 everywhere (SETP)", 28, T2))
        self.play(FadeIn(info), run_time=0.8)
        self.wait(1.6)

        # ---- 1. compare: SUBI d -= 110 (9-bit, bit-serial)
        self.chapter("Compare: SUBI d −= 110 (9 cycles)")
        new_info = note(("d = pixel − 110", 30, INK, "BOLD"), ("sign bit d[8] = 1", 28, INK), ("when pixel < 110", 28, INK))
        new_cap = capt("all 2,304 PEs subtract together, one bit per cycle")
        self.play(*set_instr("SUBI  d −= 110", "9 cycles"), *swap(info, new_info), *swap(cap, new_cap), run_time=0.9)
        info, cap = new_info, new_cap
        da, db = (a_pix - self.THR) & 0x1FF, (b_pix - self.THR) & 0x1FF
        for i in range(9):
            hl = VGroup(*[Rectangle(width=self.CW + 0.06, height=self.CH + 0.04, color=T2, stroke_width=3).move_to(
                cols[k]["d"][i]) for k in xs])
            self.play(FadeIn(hl), *bits_anims("a", "d", da, 9, INSTR, "#EEE6F5", only=i),
                      *bits_anims("b", "d", db, 9, INSTR, "#EEE6F5", only=i), run_time=0.28)
            self.remove(hl)
        new_va = place(txt(str(a_pix - self.THR).replace("-", "−"), 26, INSTR, "BOLD"), "a", "d")
        new_vb = place(txt(str(b_pix - self.THR), 26, INSTR, "BOLD"), "b", "d")
        sign_hl = VGroup(*[Rectangle(width=self.CW + 0.08, height=self.CH + 0.06, color=T2, stroke_width=5).move_to(
            cols[k]["d"][8]) for k in xs])
        self.play(Transform(vals[("a", "d")], new_va), Transform(vals[("b", "d")], new_vb), Create(sign_hl), run_time=0.8)
        self.wait(2.0)

        # ---- 2. MOVP p <- d[8]
        self.chapter("MOVP p ← d[8] (1 cycle)")
        img_p = ImageMobject(pred_image(g, p, "pred_img_p.png")).match_height(img).move_to(img)
        legend = VGroup(Square(side_length=0.26, fill_color=T2, fill_opacity=0.45, stroke_color=T2, stroke_width=3),
                        txt("p = 1", 26, T2, "BOLD")).arrange(RIGHT, buff=0.12)
        legend.next_to(img, UP, buff=0.12).align_to(img, LEFT)
        new_info = note(("p ← sign bit", 30, INK, "BOLD"), ("a 1-bit move: 1 cycle", 28, INK))
        new_cap = capt(f"p = 1 in {n_sel} PEs (pixel < {self.THR}), 0 in the other {PES * PES - n_sel:,}", T2)
        arrows = VGroup(*[Arrow(cols[k]["d"][8].get_right(), pboxes[k].get_right(), buff=0.04, color=T2, stroke_width=5,
                                path_arc=-2.2, max_tip_length_to_length_ratio=0.3) for k in xs])
        self.play(*set_instr("MOVP  p ← d[8]", "1 cycle"), *swap(info, new_info), run_time=0.8)
        info = new_info
        self.add(img_p)
        self.bring_to_front(marks)
        self.play(Create(arrows), Transform(pvals["a"], txt("1", 28, T2, "BOLD", MONO).move_to(pboxes["a"])),
                  Transform(pvals["b"], txt("0", 28, T2, "BOLD", MONO).move_to(pboxes["b"])),
                  pboxes["a"].animate.set_fill(LIGHT_T2), FadeIn(img_p), FadeIn(legend), *swap(cap, new_cap), run_time=1.1)
        cap = new_cap
        self.remove(img)
        img = img_p
        self.bring_to_front(marks)
        self.wait(2.0)
        self.play(FadeOut(arrows), FadeOut(sign_hl), run_time=0.4)

        # ---- 3. masked write: MOVI pixel <- 255
        self.chapter("Masked write: MOVI pixel ← 255")
        new_info = note(("sent to every PE", 30, INK, "BOLD"), ("only PEs with p = 1 write", 28, INK),
                        ("the others keep their value", 28, INK))
        new_cap = capt(f"{n_sel} pixels set to 255, the other {PES * PES - n_sel:,} unchanged")
        self.play(*set_instr("MOVI  pixel ← 255", "8 cycles"), *swap(info, new_info), run_time=0.8)
        info = new_info
        seg_b = cols["b"]["pixel"]
        cross = VGroup(Line(seg_b.get_corner(UL), seg_b.get_corner(DR), color=RED, stroke_width=6),
                       Line(seg_b.get_corner(UR), seg_b.get_corner(DL), color=RED, stroke_width=6))
        for i in range(8):
            anims = bits_anims("a", "pixel", 255, 8, T1, "#DCE8F6", only=i)
            if i == 0:
                anims.append(Create(cross))
            self.play(*anims, run_time=0.24)
        img_w = ImageMobject(pred_image(written, p, "pred_img_w.png")).match_height(img).move_to(img)
        self.add(img_w)
        self.bring_to_front(marks)
        self.play(Transform(vals[("a", "pixel")], place(txt("255", 26, T1, "BOLD"), "a", "pixel")), FadeIn(img_w),
                  *swap(cap, new_cap), run_time=1.0)
        cap = new_cap
        self.remove(img)
        img = img_w
        self.bring_to_front(marks)
        self.wait(2.2)
        self.play(FadeOut(cross), run_time=0.4)

        # ---- 4. save, all on, restore
        self.chapter("Save p: STP mask ← p (1 cycle)")
        new_info = note(("save p as a bit plane", 30, INK, "BOLD"), ("STP is predicated too:", 28, INK),
                        ("mask was cleared first", 28, INK))
        new_cap = capt("the mask is now ordinary data: one bit plane in every PE")
        arrows = VGroup(Arrow(pboxes["a"].get_top(), cols["a"]["mask"].get_bottom(), buff=0.03, color=T2, stroke_width=6,
                              max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=30))
        self.play(*set_instr("STP   mask ← p", "1 cycle"), *swap(info, new_info), run_time=0.8)
        info = new_info
        self.play(Create(arrows), *bits_anims("a", "mask", 1, 1, T2, LIGHT_T2), *swap(cap, new_cap), run_time=1.0)
        cap = new_cap
        self.wait(1.6)
        self.play(FadeOut(arrows), run_time=0.4)

        self.chapter("SETP: all PEs on (1 cycle)")
        img_all = ImageMobject(pred_image(written, np.ones_like(p), "pred_img_all.png")).match_height(img).move_to(img)
        new_info = note(("all PEs on again", 30, INK, "BOLD"), ("other work runs unmasked", 28, INK))
        new_cap = capt("p = 1 in all 2,304 PEs")
        self.play(*set_instr("SETP", "1 cycle"), *swap(info, new_info), run_time=0.8)
        info = new_info
        self.add(img_all)
        self.bring_to_front(marks)
        self.play(Transform(pvals["b"], txt("1", 28, T2, "BOLD", MONO).move_to(pboxes["b"])),
                  pboxes["b"].animate.set_fill(LIGHT_T2), FadeIn(img_all), *swap(cap, new_cap), run_time=1.0)
        cap = new_cap
        self.remove(img)
        img = img_all
        self.bring_to_front(marks)
        self.wait(1.6)

        self.chapter("Restore: MOVP p ← mask (1 cycle)")
        img_r = ImageMobject(pred_image(written, p, "pred_img_w.png")).match_height(img).move_to(img)
        new_info = note(("later: restore the mask", 30, INK, "BOLD"), ("from its bit plane", 28, INK))
        new_cap = capt("the same 285 PEs are selected again", T2) if n_sel == 285 else capt("the mask is back", T2)
        arrows = VGroup(*[Arrow(cols[k]["mask"].get_bottom(), pboxes[k].get_top(), buff=0.03, color=T2, stroke_width=6,
                                max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=30) for k in xs])
        self.play(*set_instr("MOVP  p ← mask", "1 cycle"), *swap(info, new_info), run_time=0.8)
        info = new_info
        self.add(img_r)
        self.bring_to_front(marks)
        self.play(Create(arrows), Transform(pvals["b"], txt("0", 28, T2, "BOLD", MONO).move_to(pboxes["b"])),
                  pboxes["b"].animate.set_fill(WHITE), FadeIn(img_r), *swap(cap, new_cap), run_time=1.0)
        cap = new_cap
        self.remove(img)
        img = img_r
        self.bring_to_front(marks)
        self.wait(1.6)
        self.play(FadeOut(arrows), run_time=0.4)

        # ---- 5. virtual regions: one saved mask per pixel of a PE
        self.chapter("Virtual patching: one mask per region")
        self.play(FadeOut(info), *set_instr("MOVP  p ← mask k", "1 cycle each"), run_time=0.7)
        head = lines_(("2 × 2 pixels per PE:", 28, INK, "BOLD"), ("one mask plane per pixel", 28, INK), buff=0.08)
        left_at(head, 2.95, 1.45, 3.95).align_to(UP * 1.75, UP)
        regs = VGroup(*[Rectangle(width=0.62, height=0.66, fill_color=hexrgb(REGION_RGB[i]), fill_opacity=0.85,
                                  stroke_color=WHITE, stroke_width=2) for i in range(4)]).arrange(DOWN, buff=0)
        regs.move_to(RIGHT * 4.45 + DOWN * 1.0)
        masks_k = [1, 0, 1, 1]
        mcells = VGroup(*[Rectangle(width=0.62, height=0.16, fill_color=T2 if masks_k[i] else WHITE, fill_opacity=1,
                                    stroke_color=T2, stroke_width=2).move_to(regs[i].get_bottom() + UP * 0.1)
                          for i in range(4)])
        rlabs = VGroup(*[txt(f"pixel {i}", 26, INK).next_to(regs[i], LEFT, buff=0.12) for i in range(4)])
        col_lab = txt("one PE's memory", 26, MUTED).next_to(regs, UP, buff=0.1)
        vp_box = Rectangle(width=0.5, height=0.44, fill_color=WHITE, fill_opacity=1, stroke_color=T2,
                           stroke_width=3).move_to(RIGHT * 6.3 + DOWN * 1.0)
        vp_lab = txt("p", 30, T2, "BOLD").next_to(vp_box, UP, buff=0.1)
        vp_val = txt("·", 28, T2, "BOLD", MONO).move_to(vp_box)
        new_cap = capt("this is what gives each virtual region its own mask")
        self.play(FadeIn(head), FadeIn(regs), FadeIn(mcells), FadeIn(rlabs), FadeIn(col_lab), FadeIn(vp_box),
                  FadeIn(vp_lab), FadeIn(vp_val), *swap(cap, new_cap), run_time=1.0)
        cap = new_cap
        arrow = None
        for i in range(4):
            new_arrow = Arrow(mcells[i].get_right(), vp_box.get_left(), buff=0.08, color=T2, stroke_width=4,
                              max_tip_length_to_length_ratio=0.12)
            anims = [Transform(vp_val, txt(str(masks_k[i]), 28, T2, "BOLD", MONO).move_to(vp_box)),
                     vp_box.animate.set_fill(LIGHT_T2 if masks_k[i] else WHITE),
                     regs[i].animate.set_stroke(INK, 5)]
            if i:
                anims.append(regs[i - 1].animate.set_stroke(WHITE, 2))
            anims.append(Transform(arrow, new_arrow) if arrow is not None else Create(new_arrow))
            if arrow is None:
                arrow = new_arrow
            self.play(*anims, run_time=0.5)
            self.wait(0.35)
        self.wait(1.0)

        # ---- 6. summary
        self.chapter("Summary")
        self.play(FadeOut(VGroup(head, regs, mcells, rlabs, col_lab, vp_box, vp_lab, vp_val, arrow)), FadeOut(instr),
                  FadeOut(cost), FadeOut(instr_box), run_time=0.7)
        summary = lines_(("predicate update: 1 cycle", 30, INK, "BOLD"), ("b-bit compare: b cycles", 30, INK, "BOLD"),
                         ("SCAMP's FLAG register", 24, MUTED), ("plays the same role", 24, MUTED), buff=0.14)
        summary[2].shift(DOWN * 0.18)
        summary[3].shift(DOWN * 0.18)
        left_at(summary, 2.95, 0.6, 3.95)
        new_cap = capt("per-PE decisions without branching the instruction stream", INK)
        self.play(FadeIn(summary), *swap(cap, new_cap), run_time=0.9)
        self.wait(2.6)


# ----------------------------------------------------------------------------- 3. camera pipeline vs in-sensor
class PixelPipeline(Staged):
    """Conceptual: every frame over MIPI into DRAM, versus a stacked fabric that sends only a compact result."""

    def frame_token(self, h=0.42):
        g = ms.duck(PES)
        im = Image.fromarray(g).resize((96, 96), Image.LANCZOS).convert("RGB")
        ImageDraw.Draw(im).rectangle((0, 0, 95, 95), outline=(34, 102, 176), width=4)
        tok = ImageMobject(save(im, "pp_token.png")).set_height(h)
        tok.set_opacity(0)                       # appears with an explicit opacity animation
        return tok

    def construct(self):
        soc_x0, soc_x1 = -1.6, 4.4

        # ---- A: conventional pipeline
        self.chapter("Conventional camera pipeline")
        ya = 1.75
        head_a = txt("Conventional camera pipeline", 34, INK, "BOLD").move_to(UP * 3.45).to_edge(LEFT, buff=0.45)
        sensor = Square(side_length=1.3, fill_color=LIGHT_T1, fill_opacity=1, stroke_color=T1, stroke_width=3)
        sensor.move_to([-5.75, ya, 0])
        grid = VGroup(*[Line(sensor.get_corner(UL) + RIGHT * i * 1.3 / 6, sensor.get_corner(DL) + RIGHT * i * 1.3 / 6,
                             color=T1, stroke_width=1) for i in range(1, 6)],
                      *[Line(sensor.get_corner(UL) + DOWN * i * 1.3 / 6, sensor.get_corner(UR) + DOWN * i * 1.3 / 6,
                             color=T1, stroke_width=1) for i in range(1, 6)])
        sensor_lab = txt("image sensor", 26, INK).next_to(sensor, DOWN, buff=0.12)
        soc = RoundedRectangle(corner_radius=0.15, width=soc_x1 - soc_x0, height=2.0, stroke_color=INK, stroke_width=2.5,
                               fill_color=WHITE, fill_opacity=1).move_to([(soc_x0 + soc_x1) / 2, ya, 0])
        soc_lab = txt("SoC", 26, MUTED, "BOLD").move_to(soc.get_corner(UL) + RIGHT * 0.4 + DOWN * 0.27)
        dram = RoundedRectangle(corner_radius=0.08, width=1.8, height=1.0, fill_color=PANEL, fill_opacity=1,
                                stroke_color=MUTED, stroke_width=2).move_to([0.0, ya - 0.15, 0])
        dram_lab = txt("DRAM", 28, INK, "BOLD").move_to(dram)
        cpu = RoundedRectangle(corner_radius=0.08, width=2.1, height=1.0, fill_color=LIGHT_T2, fill_opacity=1,
                               stroke_color=T2, stroke_width=2).move_to([2.9, ya - 0.15, 0])
        cpu_lab = txt("CPU / GPU", 28, INK, "BOLD").move_to(cpu)
        link = Arrow(sensor.get_right(), soc.get_left(), buff=0.08, color=RED, stroke_width=9,
                     max_tip_length_to_length_ratio=0.12)
        link_top = txt("MIPI link", 26, INK).next_to(link, UP, buff=0.1)
        link_bot = txt("≈ 100 pJ / byte", 28, RED, "BOLD").next_to(link, DOWN, buff=0.1)
        d2c = Arrow(dram.get_right(), cpu.get_left(), buff=0.06, color=MUTED, stroke_width=4)
        out_a = Arrow(soc.get_right(), soc.get_right() + RIGHT * 1.35, buff=0.05, color=INK, stroke_width=5)
        out_a_lab = txt("result", 26, INK).next_to(out_a, UP, buff=0.08)
        cap_a = fit(txt("every pixel of every frame is read out, sent and written to DRAM", 28, MUTED), 12.5)
        cap_a.move_to(UP * 0.3)
        self.play(FadeIn(head_a), run_time=0.6)
        self.play(FadeIn(sensor), Create(grid), FadeIn(sensor_lab), FadeIn(soc), FadeIn(soc_lab), FadeIn(dram),
                  FadeIn(dram_lab), FadeIn(cpu), FadeIn(cpu_lab), run_time=1.2)
        self.play(Create(link), FadeIn(link_top), FadeIn(link_bot), Create(d2c), run_time=1.0)
        path = VMobject().set_points_as_corners([sensor.get_center(), [soc_x0 + 0.2, ya, 0], dram.get_center(),
                                                 cpu.get_center()])
        runs = []
        for _ in range(7):
            t = self.frame_token().move_to(sensor)
            runs.append(Succession(t.animate(run_time=0.15).set_opacity(1),
                                   MoveAlongPath(t, path, rate_func=linear, run_time=2.4),
                                   FadeOut(t, run_time=0.25)))
        self.play(LaggedStart(*runs, lag_ratio=0.22), FadeIn(cap_a), run_time=5.2)
        self.play(Create(out_a), FadeIn(out_a_lab), run_time=0.7)
        self.wait(1.6)

        # ---- B: in / near-sensor computing
        self.chapter("Computing in or near the sensor")
        head_b = txt("Computing in or near the sensor", 34, INK, "BOLD").move_to(UP * -0.45).to_edge(LEFT, buff=0.45)
        xs, w, d, sk = -5.1, 2.75, 0.62, 0.5

        def layer(cy, fill, stroke):
            c = np.array([xs, cy, 0])
            pts = [c + [-w / 2 - sk / 2, -d / 2, 0], c + [w / 2 - sk / 2, -d / 2, 0], c + [w / 2 + sk / 2, d / 2, 0],
                   c + [-w / 2 + sk / 2, d / 2, 0]]
            return Polygon(*pts, fill_color=fill, fill_opacity=1, stroke_color=stroke, stroke_width=2.5)

        yt, yb = -1.3, -2.45
        top_l = layer(yt, LIGHT_T1, T1)
        bot_l = layer(yb, LIGHT_T2, T2)
        top_lab = txt("pixel array", 25, T1, "BOLD").move_to(top_l).shift(LEFT * 0.3)
        bot_lab = txt("compute fabric", 23, T2, "BOLD").move_to(bot_l).shift(LEFT * 0.3)
        tsv = VGroup(*[Line([x, yt - d / 2, 0], [x, yb + d / 2, 0], color=IO, stroke_width=4)
                       for x in np.linspace(xs - 0.85, xs + 0.85, 6)])
        tsv_lab = VGroup(txt("µTSV", 26, IO, "BOLD"), txt("≈ 1 pJ / byte", 28, IO, "BOLD")).arrange(DOWN, buff=0.04,
                                                                                                    aligned_edge=LEFT)
        tsv_lab.move_to([xs + w / 2 + sk / 2 + 0.35 + tsv_lab.width / 2, (yt + yb) / 2 + 0.05, 0])
        soc_b = RoundedRectangle(corner_radius=0.15, width=soc_x1 - 0.4, height=1.4, stroke_color=INK, stroke_width=2.5,
                                 fill_color=WHITE, fill_opacity=1).move_to([(0.4 + soc_x1) / 2, yb, 0])
        soc_b_lab = txt("SoC", 26, MUTED, "BOLD").move_to(soc_b.get_corner(UL) + RIGHT * 0.4 + DOWN * 0.27)
        cpu_b = RoundedRectangle(corner_radius=0.08, width=2.1, height=0.9, fill_color=LIGHT_T2, fill_opacity=1,
                                 stroke_color=T2, stroke_width=2).move_to([2.9, yb, 0])
        cpu_b_lab = txt("CPU", 28, INK, "BOLD").move_to(cpu_b)
        link_start = np.array([xs + w / 2 + 0.05, yb, 0])
        link_b = Arrow(link_start, soc_b.get_left(), buff=0.06, color=IO, stroke_width=4,
                       max_tip_length_to_length_ratio=0.08)
        link_b_lab = fit(txt("features · depth · flow · latent", 26, INK), link_b.width - 0.2).next_to(link_b, DOWN, buff=0.1)
        out_b = Arrow(soc_b.get_right(), soc_b.get_right() + RIGHT * 1.35, buff=0.05, color=INK, stroke_width=5)
        out_b_lab = txt("result", 26, INK).next_to(out_b, UP, buff=0.08)
        self.play(FadeIn(head_b), run_time=0.6)
        self.play(FadeIn(bot_l), FadeIn(bot_lab), run_time=0.6)
        self.play(FadeIn(top_l), FadeIn(top_lab), Create(tsv), run_time=0.8)
        self.play(FadeIn(tsv_lab), FadeIn(soc_b), FadeIn(soc_b_lab), FadeIn(cpu_b), FadeIn(cpu_b_lab), run_time=0.9)
        self.wait(0.8)

        self.chapter("Only a compact result leaves the sensor")
        self.play(Create(link_b), FadeIn(link_b_lab), run_time=0.8)
        runs = []
        for _ in range(7):
            t = self.frame_token(0.5).move_to(top_l.get_center() + RIGHT * 1.02)
            down = Succession(t.animate(run_time=0.15).set_opacity(1),
                              t.animate(run_time=0.5, rate_func=linear).move_to(bot_l.get_center() + RIGHT * 1.02).scale(0.6)
                              .set_opacity(1),
                              FadeOut(t, run_time=0.2))
            chip = RoundedRectangle(corner_radius=0.04, width=0.26, height=0.17, fill_color=T2, fill_opacity=1,
                                    stroke_width=0).move_to(link_start)
            chip.set_opacity(0)
            path_b = VMobject().set_points_as_corners([link_start, cpu_b.get_center()])
            out = Succession(Wait(0.85), chip.animate(run_time=0.1).set_opacity(1),
                             MoveAlongPath(chip, path_b, rate_func=linear, run_time=1.5), FadeOut(chip, run_time=0.2))
            runs.append(LaggedStart(down, out, lag_ratio=0))
        cap_b = fit(txt("only a compact, task-specific result leaves the sensor", 28, MUTED), 9.0)
        cap_b.move_to(DOWN * 3.45).to_edge(LEFT, buff=0.45)
        cite = txt("link energies: Feng et al., ICCAD 2023", 22, MUTED).move_to(DOWN * 3.82).to_edge(RIGHT, buff=0.3)
        self.play(LaggedStart(*runs, lag_ratio=0.22), FadeIn(cap_b), FadeIn(cite), run_time=5.2)
        self.play(Create(out_b), FadeIn(out_b_lab), run_time=0.7)
        self.wait(2.4)

        # ---- C: the honest caveat
        self.chapter("Only if the fabric computes efficiently")
        everything = list(self.mobjects)
        card = VGroup(txt("Saving the link pays only if", 46, INK, "BOLD"),
                      txt("the fabric computes efficiently", 46, INK, "BOLD")).arrange(DOWN, buff=0.18)
        sub = txt("Cereals measures both  ·  Results › Energy", 34, T1, "BOLD").next_to(card, DOWN, buff=0.55)
        self.play(*[FadeOut(m) for m in everything], run_time=0.8)
        self.play(FadeIn(card, shift=UP * 0.1), run_time=1.0)
        self.play(FadeIn(sub, shift=UP * 0.1), run_time=0.8)
        self.wait(3.0)


# ----------------------------------------------------------------------------- 4. teaser title cards
TEASER_CARDS = [
    ("Cereals", "a hierarchical processor array for near-memory computer vision", 4.0, "open"),
    ("Patches share one wide memory", None, 2.4, "card"),
    ("The programmer sees one PE per pixel", None, 2.4, "card"),
    ("Bit-serial: one bit plane per clock", None, 2.4, "card"),
    ("Shared int8 MAC lanes", None, 2.4, "card"),
    ("Neighbours, reductions, broadcast", None, 2.4, "card"),
    ("More pixels than PEs: virtual patching", None, 2.4, "card"),
    ("Cereals", None, 5.0, "close"),
]
CLOSING_LINES = ["48 × 48 PEs  ·  1,024 bits each  ·  256 int8 MACs per cycle",
                 "AMD Kria KV260  ·  open RTL, simulators and runtime"]


def _teaser_card(index):
    head, sub, duration, kind = TEASER_CARDS[index]

    def construct(self):
        if kind == "open":
            grp = VGroup(txt(head, 104, INK, "BOLD"), fit(txt(sub, 38, MUTED), 11.8)).arrange(DOWN, buff=0.35)
        elif kind == "close":
            grp = VGroup(txt(head, 80, INK, "BOLD"), *[fit(txt(s, 38, INK), 13.0) for s in CLOSING_LINES])
            grp.arrange(DOWN, buff=0.32)
            grp[1].shift(DOWN * 0.25)
            grp[2].shift(DOWN * 0.25)
        else:
            grp = VGroup(txt(head, 60, INK, "BOLD"))
        rule = Line(LEFT * 1.2, RIGHT * 1.2, color=T1, stroke_width=6).next_to(grp, UP, buff=0.45)
        self.play(FadeIn(grp, shift=UP * 0.12), Create(rule), run_time=0.5)
        if kind == "close":
            self.wait(duration - 0.5)
        else:
            self.wait(duration - 0.9)
            self.play(FadeOut(grp), FadeOut(rule), run_time=0.4)

    return type(f"TeaserCard{index}", (Scene,), {"construct": construct, "__doc__": f"Teaser title card {index}: {head}"})


for _i in range(len(TEASER_CARDS)):
    globals()[f"TeaserCard{_i}"] = _teaser_card(_i)


# ----------------------------------------------------------------------------- teaser cut
# (source clip in docs/assets/design or "card<i>", start s, end s, speed-up); cards are the TeaserCard renders.
TEASER_SEGMENTS = [
    ("card0", None, None, 1.0),
    ("card1", None, None, 1.0),
    ("patch_structure", 0.0, 9.7, 2.0), ("patch_structure", 11.7, 15.5, 1.5), ("patch_structure", 19.3, 22.3, 1.0),
    ("card2", None, None, 1.0),
    ("equivalent_model", 14.9, 30.5, 2.0),
    ("card3", None, None, 1.0),
    ("bit_serial", 16.4, 26.6, 2.0), ("bit_serial", 26.6, 29.0, 1.0), ("bit_serial", 39.4, 42.4, 1.0),
    ("card4", None, None, 1.0),
    ("type2_patch", 3.0, 12.0, 2.0), ("type2_patch", 36.0, 42.0, 2.0), ("type2_patch", 53.0, 56.5, 1.0),
    ("card5", None, None, 1.0),
    ("news_reduce_broadcast", 1.0, 9.0, 2.0), ("news_reduce_broadcast", 11.5, 19.0, 2.0),
    ("news_reduce_broadcast", 36.0, 44.5, 2.0),
    ("card6", None, None, 1.0),
    ("virtual_patching", 6.0, 12.0, 2.0), ("virtual_patching", 12.5, 21.0, 2.0), ("virtual_patching", 31.5, 36.0, 2.0),
    ("virtual_patching", 40.6, 44.5, 1.0),
    ("card7", None, None, 1.0),
]


def build_teaser(out=ROOT / "docs/assets/design/teaser.mp4", crf=26):
    """Cut the teaser from the six talk clips and the TeaserCard renders (render those first at -qh --fps 30)."""
    import subprocess

    parts = OUT / "teaser_parts"
    parts.mkdir(parents=True, exist_ok=True)
    cards = OUT / "videos/cereals_scenes/1080p30"
    bg = "0xFAFBFC"
    listing, total = [], 0.0
    for n, (src, a, b, speed) in enumerate(TEASER_SEGMENTS):
        part = parts / f"{n:02d}.mp4"
        if src.startswith("card"):
            path = cards / f"TeaserCard{src[4:]}.mp4"
            dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                        str(path)], capture_output=True, text=True, check=True).stdout)
            seek, fades = [], ""
        else:
            path = ROOT / "docs/assets/design" / f"{src}.mp4"
            dur = (b - a) / speed
            seek = ["-ss", f"{a}", "-t", f"{b - a}"]
            fades = f",fade=t=in:st=0:d=0.15:color={bg},fade=t=out:st={dur - 0.15:.3f}:d=0.15:color={bg}"
        vf = (f"setpts=PTS/{speed},fps=30,scale=1920:1080:force_original_aspect_ratio=decrease,"
              f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color={bg},format=yuv420p{fades}")
        subprocess.run(["ffmpeg", "-v", "error", "-y", *seek, "-i", str(path), "-vf", vf, "-an", "-c:v", "libx264",
                        "-crf", "14", "-preset", "fast", "-r", "30", str(part)], check=True)
        listing.append(f"file '{part}'")
        print(f"{total:6.1f} s  {src} {a}-{b} x{speed}")
        total += dur
    (parts / "list.txt").write_text("\n".join(listing) + "\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(parts / "list.txt"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow", "-movflags",
                    "+faststart", "-an", str(out)], check=True)
    print(f"teaser: {total:.1f} s -> {out}")


# ----------------------------------------------------------------------------- verification
def verify_predication():
    """Run the Predication kernel on duck(48) in SocSimulator; check the output and per-instruction issue cycles."""
    sys.path.insert(0, str(ROOT / "simulation"))
    from cereals import FabricConfig, KernelBuilder, SocConfig, SocSimulator

    g = ms.duck(PES)
    thr = Predication.THR
    b = KernelBuilder("predication_scene")
    pixel, d, mask = b.reg("pixel", 8), b.reg("d", 9), b.reg("mask", 1)
    b.setp(label="SETP")
    b.load_u8(pixel, label="LDG pixel")
    b.mov(d.view(0, 8), pixel, label="MOV d[0:8] <- pixel")
    b.movi(d.view(8, 1), 0, label="MOVI d[8] <- 0")
    b.movi(mask, 0, label="MOVI mask <- 0")
    b.subi(d, thr, label="SUBI d -= 110")
    b.predicate_from(d, bit=8, label="MOVP p <- d[8]")
    b.store_predicate(mask, label="STP mask <- p")
    b.movi(pixel, 255, label="MOVI pixel <- 255")
    b.setp(label="SETP (all on)")
    b.predicate_from(mask, label="MOVP p <- mask")
    b.setp(label="SETP (store)")
    b.store_u8(pixel, label="STG pixel")
    kernel = b.build()
    cfg = FabricConfig.release_20260930()
    soc = SocSimulator(SocConfig(fabric=cfg))
    soc.send(g)
    soc.install(kernel)
    run = soc.run()
    out = soc.receive()
    np.testing.assert_array_equal(out, np.where(g < thr, 255, g).astype(np.uint8))
    issue = {s.label: s.issue_cycles for s in kernel.timing(cfg).steps if s.label}
    expected = {"MOV d[0:8] <- pixel": 8, "MOVI d[8] <- 0": 1, "MOVI mask <- 0": 1, "SUBI d -= 110": 9,
                "MOVP p <- d[8]": 1, "STP mask <- p": 1, "MOVI pixel <- 255": 8, "SETP (all on)": 1, "MOVP p <- mask": 1}
    for label, cycles in expected.items():
        assert issue[label] == cycles, (label, issue[label], cycles)
    print(f"Predication: output matches NumPy; {int((g < thr).sum())} pixels selected; issue cycles {expected}; "
          f"command {run.cycles} cycles")
    per_bit = [(w, None if a is None else round(a / (1024 * w), 2)) for w, a, _ in cacti_area_per_bit()]
    assert per_bit == [(1, None), (8, 0.6), (16, 0.49), (36, 0.5), (72, 0.46)], per_bit
    print(f"SramMacro: area per stored bit {per_bit}; 1024x36 macro {cacti_area_per_bit()[3][1]:,.1f} um^2")


if __name__ == "__main__" and "--verify" in sys.argv:
    verify_predication()
if __name__ == "__main__" and "--teaser" in sys.argv:
    build_teaser()
