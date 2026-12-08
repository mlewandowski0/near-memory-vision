"""Mapping-regime explainers for the Cereals (CEREALS) documentation, in the style of the talk scenes.

    R=$PWD
    DUCK_CROP=/path/to/duck_crop.png \
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libfontconfig.so.1 \
    PYTHONPATH=$R/simulation:$R/tools/belief_propagation \
        .venv/bin/manim -qh --fps 30 --media_dir build/docs-animations-mapping \
        docs/animations/mapping_scenes.py MappingRegimes        # or VirtualSeams

The preload works around the Anaconda fontconfig that manimpango otherwise picks up. DUCK_CROP (VirtualSeams
only) defaults to the talk's simulation/models/foveated_attention/duck_crop.png, then to the copy in the
sibling massive-bowl-of-searials-copy checkout. GBP_CASE (MappingRegimes) defaults to the NYUv2 case of the
frozen GBP-DFF board run, build/gbp-vs-discrete/nyuv2_v2_96/test/nyu0195.npz.

MappingRegimes: GBP-DFF's 8 -> 48 -> 96 pyramid, one resident program with three mappings of pixels to PEs.
Every number comes from the code at render time: the depth maps from the integer contract
(tools/belief_propagation/gbp_fixed.py run_pipeline, which the fabric matches bit for bit), the memory map,
scratch use and widths from the S8 program of tools/belief_propagation/gbp_cereals_fast.py (the stage that ran
3.08 ms per depth map on the KV260 with queue mode, research/paper/gbp_fast_20261003), and the per-iteration
cycles from the cereals timing model at the evaluated 200 MHz configuration. The gather is the restrict
segment's patch_sum (gbp_cereals_pipeline.py): masked NEWS shift-and-add east, then north, into each patch's NE
corner, then BCAST.PATCH.NE (patch_2b.sv: NE = PE(0, N-1)).

VirtualSeams: DIP at 144 x 144 (R = 3, V = 9, examples/descriptor_in_pixel/kernels.hpp). One step of its 5 x 5
maximum (k_max): the one-pixel virtual shift vshift1 (per region a MOV inside the PE or a NEWS from another
region of the neighbouring PE), then MOV and SUB repeated over the nine regions, then pred_op, which takes each
region's own mask plane with MOVP before that region's predicated MOV. Example values are the talk's duck.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn, FadeOut, FadeTransform, Group,
                   ImageMobject, Line, Polygon, Rectangle, RoundedRectangle, Scene, Square, Transform, VGroup)
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/presentations/cereals_talk_25min"))
import manim_scenes as ms  # noqa: E402  (palette, fonts, helpers and duck image of the talk)
from manim_scenes import INK, LIGHT_T1, LIGHT_T2, MUTED, PANEL, T1, T2, hexrgb, left_at, txt  # noqa: E402

for candidate in (os.environ.get("DUCK_CROP"), ms.DUCK,
                  ROOT.parent / "massive-bowl-of-searials-copy/simulation/models/foveated_attention/duck_crop.png"):
    if candidate and Path(candidate).exists():
        ms.DUCK = Path(candidate)
        break

CACHE = ROOT / "build/docs-animations-mapping/cache"
REGION = [hexrgb(c) for c in ms.REGION_RGB]
M = 1024
GREY_LINE = "#C9D1DB"
KEEP = object()             # caption(): leave that line as it is
QUAD = [REGION[0], REGION[9], REGION[14], REGION[6]]   # four well-separated region colours for V = 4


def save(im: Image.Image, name: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    im.save(path)
    return str(path)


def mix(hex_a: str, hex_b: str, t: float) -> str:
    a = [int(hex_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(hex_b[i:i + 2], 16) for i in (1, 3, 5)]
    return hexrgb([round(x + (y - x) * t) for x, y in zip(a, b)])


def grey(v: float) -> str:
    v = int(round(v))
    return hexrgb((v, v, v))


def swap(old, new, **kw):
    """Cross-fade text instead of morphing glyphs (morphs garble the in-between frames)."""
    return [FadeOut(old, shift=UP * 0.06), FadeIn(new, shift=UP * 0.06, **kw)]


class Staged(Scene):
    """A scene with a title line, a V tag and a two-line caption, and chapter marks printed for the docs."""

    def setup(self):
        self.title = self.tag = self.cap1 = self.cap2 = None
        self.chapters = []

    def chapter(self, label):
        self.chapters.append((round(self.renderer.time, 1), label))
        print(f"CHAPTER {self.renderer.time:6.1f} s  {label}", flush=True)

    def head(self, title, tag=None):
        anims = []
        new_t = left_at(txt(title, 36, INK, "BOLD"), -6.75, 3.42, 10.0)
        anims += swap(self.title, new_t) if self.title else [FadeIn(new_t)]
        self.title = new_t
        if tag is not None:
            new_g = txt(tag, 40, T2, "BOLD")
            new_g.move_to([6.75 - new_g.width / 2, 3.42, 0])
            anims += swap(self.tag, new_g) if self.tag else [FadeIn(new_g)]
            self.tag = new_g
        return anims

    def caption(self, line1=None, line2=None, c1=INK, c2=MUTED):
        anims = []
        for attr, s, size, y, c in (("cap1", line1, 30, -2.86, c1), ("cap2", line2, 24, -3.45, c2)):
            if s is KEEP:
                continue
            old = getattr(self, attr)
            new = None
            if s:
                new = txt(s, size, c, "BOLD" if attr == "cap1" else "NORMAL")
                if new.width > 13.4:
                    new.scale_to_fit_width(13.4)
                new.move_to([0, y, 0])
            if old is not None and new is not None:
                anims += swap(old, new)
            elif old is not None:
                anims.append(FadeOut(old))
            elif new is not None:
                anims.append(FadeIn(new))
            setattr(self, attr, new)
        return anims


# ============================================================================= scene 1: MappingRegimes
def gbp_facts():
    """Depth maps, measurement counts, memory map, scratch use, widths and cycles of the GBP-DFF S8 program."""
    sys.path.insert(0, str(ROOT / "simulation"))
    sys.path.insert(0, str(ROOT / "tools/belief_propagation"))
    import gbp_cereals_fast as gf
    import gbp_cereals_pipeline as gp
    import gbp_fixed as fx

    case = np.load(os.environ.get("GBP_CASE", ROOT / "build/gbp-vs-discrete/nyuv2_v2_96/test/nyu0195.npz"))
    obs, z = case["focus_valid"].astype(bool), case["focus_measurement"].astype(np.int64)
    iters = fx.run_pipeline.__defaults__[0]
    (g8, g48, g96), mu96 = fx.run_pipeline(obs, z, iters)
    pb = gf.FastPipelineBuilder("S8")
    kernel = pb.build()
    regs = {n: (kernel.registers[n].address, kernel.registers[n].stop) for n in ("IN", "P8", "P48", "P96", "ARENA", "ARENA_HIGH")}
    scratch = {}
    for level, used in pb.memory.items():
        spans = []
        for name, _bits, n in used:
            if n:
                spans.append((regs[name][0], regs[name][0] + n))
        scratch[level] = spans
    cfg = gf.evaluated_config()
    cycles = {lv: gp.segment_kernel(kernel, pb.segments, [f"{lv}.belief", f"{lv}.messages"], lv).timing(cfg).command_cycles
              for lv in ("level8", "level48", "level96")}
    facts = dict(obs=obs, z=z, iters=iters, m8=g8.belief()[3], m48=g48.belief()[3], m96=mu96,
                 count48=obs.reshape(48, 2, 48, 2).sum((1, 3)), regs=regs, scratch=scratch, cycles=cycles,
                 w8=gp.W8, w48=gp.W48, w96=gp.W96, lm_bits=fx.LM_BITS, mm_bits=fx.MEAN_BITS,
                 node_bits=kernel.registers["P8"].bits, pix48_bits=kernel.registers["P48"].bits,
                 p96_bits=kernel.registers["P96"].bits, instructions=len(kernel.program))
    in_use = {}
    for lv in cycles:
        live = {"level8": ["IN", "P8", "P48"], "level48": ["IN", "P48"], "level96": ["IN", "P96"]}[lv]
        in_use[lv] = sum(regs[n][1] - regs[n][0] for n in live) + sum(b - a for a, b in scratch[lv])
    facts["in_use"] = in_use
    print({k: v for k, v in facts.items() if k not in ("obs", "z", "m8", "m48", "m96", "count48")}, flush=True)
    return facts


def depth_grey(mu):
    """Belief mean (labels x 16, 0..496) -> grey 40..240."""
    return (40 + np.clip(mu, 0, 496) / 496 * 200).astype(np.uint8)


def array_image(values, name, px=1200, pe_lines=True):
    """A 48 x 48 PE array picture: values at any multiple of 48, white PE lines and blue patch lines."""
    im = Image.fromarray(values).resize((px, px), Image.NEAREST).convert("RGB")
    d = ImageDraw.Draw(im)
    step = px / 48
    if pe_lines:
        for i in range(49):
            d.line([(i * step, 0), (i * step, px)], fill=(235, 238, 242), width=1)
            d.line([(0, i * step), (px, i * step)], fill=(235, 238, 242), width=1)
    for i in range(9):
        w = 4
        d.line([(i * 6 * step, 0), (i * 6 * step, px)], fill=(34, 102, 176), width=w)
        d.line([(0, i * 6 * step), (px, i * 6 * step)], fill=(34, 102, 176), width=w)
    return save(im, name)


class MemoryColumn:
    """One PE's 1,024 planes drawn top (plane 0) to bottom (plane 1023), with the program's fixed map."""

    def __init__(self, x, top, bottom, width, regs):
        self.x, self.top, self.bottom, self.w = x, top, bottom, width
        self.regs = regs
        back = Rectangle(width=width, height=top - bottom, fill_color="#FFFFFF", fill_opacity=1, stroke_width=0)
        back.move_to([x, (top + bottom) / 2, 0])
        self.back = back
        self.outline = Rectangle(width=width, height=top - bottom, color=INK, stroke_width=2).move_to(back)
        self.cuts = VGroup(*[Line([x - width / 2, self.y(regs[n][0]), 0], [x + width / 2, self.y(regs[n][0]), 0],
                                  color=INK, stroke_width=1.5) for n in ("P8", "P48", "P96", "ARENA")])
        self.ticks = VGroup(left_at(txt("0", 18, MUTED), x - width / 2 - 0.22, self.y(0) - 0.08),
                            txt("1023", 18, MUTED).move_to([x, self.y(M) - 0.16, 0]))

    def y(self, plane):
        return self.top - plane / M * (self.top - self.bottom)

    def block(self, a, b, fill, opacity=1.0, inset=0.0):
        h = self.y(a) - self.y(b)
        r = Rectangle(width=self.w - 2 * inset, height=max(h, 0.004), fill_color=fill, fill_opacity=opacity, stroke_width=0)
        return r.move_to([self.x, (self.y(a) + self.y(b)) / 2, 0])

    def mid(self, name):
        a, b = self.regs[name]
        return (self.y(a) + self.y(b)) / 2


class MappingRegimes(Staged):
    PATCH = (4, 5)          # zoomed patch of the 8 x 8 grid: 44 measurements, a depth edge
    PE = (2, 2)             # highlighted PE inside it (local row, column)

    def construct(self):
        f = gbp_facts()
        pr, pc = self.PATCH
        lr, lc = self.PE
        it8, it48, it96 = f["iters"]

        # ------------------------------------------------------------------ intro: three resolutions
        self.chapter("One program, three resolutions")
        meas = np.where(f["obs"], depth_grey(f["z"] * 16), 250).astype(np.uint8)
        pics = [(meas, "measurements", "96 × 96, sparse"),
                (depth_grey(f["m8"]), "8 × 8", f"{it8} iterations"),
                (depth_grey(f["m48"]), "48 × 48", f"{it48} iterations"),
                (depth_grey(f["m96"]), "96 × 96", f"{it96} iterations")]
        row = Group()
        labs = VGroup()
        for i, (a, name, sub) in enumerate(pics):
            im = ImageMobject(save(Image.fromarray(a).resize((480, 480), Image.NEAREST), f"mr_intro{i}.png")).set_height(2.75)
            im.move_to([-5.1 + 3.4 * i, 0.35, 0])
            frame = Rectangle(width=2.79, height=2.79, color=INK, stroke_width=2).move_to(im)
            row.add(Group(im, frame))
            lab = VGroup(txt(name, 30, INK, "BOLD"), txt(sub, 24, MUTED)).arrange(DOWN, buff=0.08)
            lab.next_to(im, DOWN, buff=0.2)
            labs.add(lab)
        arrows = VGroup(*[Arrow([-5.1 + 3.4 * i + 1.45, 0.35, 0], [-5.1 + 3.4 * (i + 1) - 1.45, 0.35, 0], buff=0.02,
                                color=T2, stroke_width=6, max_tip_length_to_length_ratio=0.45) for i in range(3)])
        t0 = txt("One program, three resolutions", 40, INK, "BOLD").move_to([0, 3.25, 0])
        t1 = txt("GBP depth reconstruction runs coarse to fine on the 48 × 48 PE array", 26, MUTED).next_to(t0, DOWN, buff=0.15)
        self.play(FadeIn(t0), FadeIn(t1), FadeIn(row[0]), FadeIn(labs[0]), run_time=1.0)
        for i in range(3):
            self.play(Create(arrows[i]), FadeIn(row[i + 1]), FadeIn(labs[i + 1]), run_time=0.6)
        self.play(*self.caption("each level maps pixels to PEs in its own way", None, T2), run_time=0.6)
        self.wait(1.5)
        self.play(*[FadeOut(m) for m in (t0, t1, row, labs, arrows)], *self.caption(None, None), run_time=0.7)

        # ------------------------------------------------------------------ panels
        arr_c, arr_s = np.array([-4.5, -0.05, 0]), 4.3
        cnt_img = (250 - f["count48"] * 28).astype(np.uint8)
        arr = ImageMobject(array_image(cnt_img, "mr_arr_count.png")).set_height(arr_s).move_to(arr_c)
        arr_border = RoundedRectangle(corner_radius=0.06, width=arr_s + 0.1, height=arr_s + 0.1, color=INK, stroke_width=2).move_to(arr_c)
        arr_lab = txt("the 48 × 48 PE array", 22, MUTED).next_to(arr_border, UP, buff=0.1)
        pstep = arr_s / 8
        tl = arr.get_corner(LEFT + UP)
        hl = Square(side_length=pstep, color=T2, stroke_width=5).move_to(tl + RIGHT * (pc + 0.5) * pstep + DOWN * (pr + 0.5) * pstep)

        side, gap = 0.62, 0.05
        zc = np.array([0.4, -0.05, 0])
        pes = VGroup(*[Square(side_length=side, fill_color="#FFFFFF", fill_opacity=1, stroke_color=T1, stroke_width=1.6)
                       for _ in range(36)]).arrange_in_grid(6, 6, buff=gap).move_to(zc)
        zframe = RoundedRectangle(corner_radius=0.14, width=pes.width + 0.34, height=pes.height + 0.34, color=T1, stroke_width=3).move_to(zc)
        zlab = txt("one patch: 6 × 6 PEs", 22, T1, "BOLD").next_to(zframe, UP, buff=0.1).align_to(zframe, RIGHT)
        cone = Polygon(hl.get_corner(UP + RIGHT), zframe.get_corner(UP + LEFT), zframe.get_corner(DOWN + LEFT), hl.get_corner(DOWN + RIGHT),
                       stroke_width=0, fill_color=T2, fill_opacity=0.08)
        edges = VGroup(Line(hl.get_corner(UP + RIGHT), zframe.get_corner(UP + LEFT), color=T2, stroke_width=1.5, stroke_opacity=0.7),
                       Line(hl.get_corner(DOWN + RIGHT), zframe.get_corner(DOWN + LEFT), color=T2, stroke_width=1.5, stroke_opacity=0.7))
        pe_hl = Square(side_length=side + 0.05, color=T2, stroke_width=5).move_to(pes[lr * 6 + lc])

        col = MemoryColumn(3.45, 2.1, -2.2, 0.5, f["regs"])
        col_lab = txt("one PE: 1,024 bits", 22, T2, "BOLD").move_to([4.3, 2.47, 0])
        link_y = pe_hl.get_center()[1]
        link = VGroup(DashedLine([zframe.get_right()[0], link_y, 0], [col.x - col.w / 2 - 0.02, link_y, 0], color=T2,
                                 stroke_width=3, dash_length=0.08), Dot([zframe.get_right()[0], link_y, 0], radius=0.05, color=T2))

        regs = f["regs"]
        names = {"IN": "inputs · 26", "P8": f"8 × 8 node · {f['node_bits']}", "P48": f"48 × 48 pixel · {f['pix48_bits']}",
                 "P96": f"96 × 96 pixels · 4 × {f['p96_bits'] // 4}", "ARENA": "scratch"}
        want_y = {"IN": col.y(0) - 0.03, "P8": col.mid("P8") - 0.08, "P48": col.mid("P48") - 0.05, "P96": col.mid("P96"),
                  "ARENA": col.y(regs["ARENA"][0]) - 0.9}
        seg_labels, leaders = {}, VGroup()
        for n, s in names.items():
            lab = left_at(txt(s, 22, MUTED), col.x + 0.55, want_y[n])
            seg_labels[n] = lab
            a, b = regs[n] if n != "ARENA" else (regs["ARENA"][0], M)
            ymid = (col.y(a) + col.y(b)) / 2 if n != "IN" else col.y(13)
            leaders.add(Line([col.x + col.w / 2, ymid, 0], [col.x + 0.5, want_y[n], 0], color=GREY_LINE, stroke_width=1.5))

        def fills(level):
            """Column blocks for one level: live state, this level's state, scratch carved by this level."""
            g = VGroup()
            live_grey, done_grey = "#B7C0CC", "#E3E7EC"
            if level == "level96":
                for l in range(4):
                    g.add(col.block(6 * l, 6 * l + 6, QUAD[l]))
                g.add(col.block(24, 26, live_grey))
                for l in range(4):
                    g.add(col.block(regs["P96"][0] + 72 * l, regs["P96"][0] + 72 * (l + 1), QUAD[l]))
            else:
                g.add(col.block(*regs["IN"], live_grey))
                active = "P8" if level == "level8" else "P48"
                g.add(col.block(*regs["P8"], T2 if active == "P8" else done_grey))
                g.add(col.block(*regs["P48"], T2 if active == "P48" else live_grey))
            for a, b in f["scratch"][level]:
                g.add(col.block(a, b, LIGHT_T1))
            return g

        def label_style(level):
            act = {"level8": ["P8"], "level48": ["P48"], "level96": ["IN", "P96"]}[level]
            anims = []
            for n, lab in seg_labels.items():
                c = T2 if n in act else (T1 if n == "ARENA" else MUTED)
                anims.append(lab.animate.set_color(c))
            return anims

        # ------------------------------------------------------------------ 8 x 8: gather and patch broadcast
        self.chapter("8 × 8: one node per patch (V = 1/36)")
        col_fill = fills("level8")
        self.play(*self.head("8 × 8 level: one node per patch", "V = 1/36"),
                  FadeIn(arr), FadeIn(arr_border), FadeIn(arr_lab), run_time=0.9)
        self.play(Create(hl), FadeIn(cone), Create(edges), Create(zframe), FadeIn(zlab), FadeIn(pes),
                  *self.caption("start: the measurements in each PE of a patch", "pixel shade and number: measurements per PE (0–4)"),
                  run_time=1.0)
        patch = f["count48"][pr * 6:pr * 6 + 6, pc * 6:pc * 6 + 6].astype(int)
        nums = [None] * 36

        def number(i, v, color=INK):
            return txt(str(int(v)), 28, color, "BOLD").move_to(pes[i])

        for i in range(36):
            nums[i] = number(i, patch.flat[i])
        self.play(*[pes[i].animate.set_fill(grey(250 - 28 * patch.flat[i])) for i in range(36)], FadeIn(VGroup(*nums)),
                  FadeIn(col.back), FadeIn(col_fill), Create(col.outline), FadeIn(col.cuts), FadeIn(col.ticks), FadeIn(col_lab),
                  *[FadeIn(l) for l in seg_labels.values()], FadeIn(leaders), Create(pe_hl), Create(link), run_time=1.1)
        self.play(*label_style("level8"), run_time=0.3)
        self.wait(0.6)

        def renumber(vals, rt, label=None):
            nonlocal step_lab
            new = [number(i, vals.flat[i]) for i in range(36)]
            anims = [FadeOut(nums[i]) for i in range(36)] + [FadeIn(new[i]) for i in range(36)]
            if label is not None:
                lab = txt(label, 22, T1, "BOLD").next_to(zframe, DOWN, buff=0.06).align_to(zframe, RIGHT)
                anims += [FadeOut(step_lab), FadeIn(lab)] if step_lab is not None else [FadeIn(lab)]
                step_lab = lab
            self.play(*anims, run_time=rt)
            nums[:] = new

        step_lab = None
        east = VGroup(*[Arrow(pes[r * 6 + c].get_center(), pes[r * 6 + c + 1].get_center(), buff=0.2, color=T1, stroke_width=4,
                              max_tip_length_to_length_ratio=0.5).shift(DOWN * 0.21) for r in range(6) for c in range(5)])
        north = VGroup(*[Arrow(pes[(r + 1) * 6 + c].get_center(), pes[r * 6 + c].get_center(), buff=0.2, color=T1, stroke_width=4,
                               max_tip_length_to_length_ratio=0.5).shift(RIGHT * 0.21) for r in range(5) for c in range(6)])
        self.play(FadeIn(east), *[p_.animate.set_fill("#FFFFFF") for p_ in pes], *self.caption("gather: NEWS east, then ADD — 5 times",
                                              "every PE adds its west neighbour's running sum; a mask stops the add at the patch edge"),
                  run_time=0.7)
        self.wait(0.5)
        v = patch.copy()
        av = v.copy()
        for k in range(5):
            nxt = v.copy()
            nxt[:, 1:] += av[:, :-1]
            av = nxt
            renumber(av, 0.6 if k < 2 else 0.42, f"east {k + 1} / 5")
        self.wait(0.3)
        rv = av.copy()
        a2 = av.copy()
        self.play(FadeOut(east), FadeIn(north), *self.caption("then NEWS north, then ADD — 5 times", "the column sums run up to row 0"),
                  run_time=0.6)
        for k in range(5):
            nxt = rv.copy()
            nxt[:-1, :] += a2[1:, :]
            a2 = nxt
            renumber(a2, 0.55 if k < 1 else 0.42, f"north {k + 1} / 5")
        total = int(patch.sum())
        assert a2[0, 5] == total
        ne = Square(side_length=side + 0.05, color=T2, stroke_width=6).move_to(pes[5])
        self.play(FadeOut(north), FadeOut(step_lab), Create(ne), nums[5].animate.set_color(T2),
                  *self.caption(f"the NE corner PE now holds the patch sum: {total}", "the other PEs hold partial sums"),
                  run_time=0.7)
        self.wait(1.0)
        bits = f["w8"].lu
        copies = VGroup(*[nums[5].copy() for _ in range(36)])
        self.add(copies)
        others = [i for i in range(36) if i != 5]
        self.play(*self.caption("BCAST.PATCH.NE: the corner's value to all 36 PEs",
                                f"one instruction, one cycle per bit: {bits} cycles for the {bits}-bit precision sum", T2),
                  *[copies[i].animate.move_to(pes[i]) for i in range(36)], *[FadeOut(nums[i]) for i in others],
                  *[pes[i].animate.set_fill(LIGHT_T2) for i in range(36)], run_time=1.2)
        self.remove(copies, nums[5])
        nums = [number(i, total, T2) for i in range(36)]
        self.add(*nums)
        self.wait(1.2)

        node = depth_grey(f["m8"])
        arr8 = ImageMobject(array_image(np.kron(node, np.ones((6, 6), dtype=np.uint8)), "mr_arr8.png", pe_lines=False))
        arr8.set_height(arr_s).move_to(arr_c)
        nv = int(node[pr, pc])
        w8 = f["w8"]
        msg = 2 * f["lm_bits"]
        self.play(FadeTransform(arr, arr8), *[FadeOut(n) for n in nums], FadeOut(ne),
                  *[pes[i].animate.set_fill(grey(nv)) for i in range(36)],
                  *self.caption(f"{it8} iterations on the 8 × 8 grid: every PE of a patch holds its node",
                                f"node: precision {w8.lu} + information {w8.eu} + messages 4 × {msg} + mean {f['mm_bits']} = {f['node_bits']} bits"),
                  run_time=1.1)
        arr = arr8
        self.bring_to_front(hl, pe_hl)
        self.wait(1.6)

        # S8: the four corners compute the four incoming messages at once.
        corners = {"NW": 0, "NE": 5, "SW": 30, "SE": 35}
        ring = VGroup(*[Square(side_length=side + 0.05, color=T2, stroke_width=6).move_to(pes[i]) for i in corners.values()])
        L = 0.5
        into = VGroup(Arrow(pes[0].get_center() + UP * (side / 2 + L), pes[0].get_top(), buff=0.02, color=T2, stroke_width=8,
                            max_tip_length_to_length_ratio=0.45),
                      Arrow(pes[5].get_center() + RIGHT * (side / 2 + L), pes[5].get_right(), buff=0.02, color=T2, stroke_width=8,
                            max_tip_length_to_length_ratio=0.45),
                      Arrow(pes[30].get_center() + LEFT * (side / 2 + L), pes[30].get_left(), buff=0.02, color=T2, stroke_width=8,
                            max_tip_length_to_length_ratio=0.45),
                      Arrow(pes[35].get_center() + DOWN * (side / 2 + L), pes[35].get_bottom(), buff=0.02, color=T2, stroke_width=8,
                            max_tip_length_to_length_ratio=0.45))
        self.play(Create(ring), Create(into), *self.caption("messages: each corner takes one neighbour patch, all 4 at once",
                                                            "one NEWS hop across the patch edge, then BCAST.PATCH from each corner"),
                  run_time=0.9)
        self.wait(1.8)

        # ------------------------------------------------------------------ 48 x 48: one pixel per PE
        self.chapter("48 × 48: one pixel per PE (V = 1)")
        g48 = depth_grey(f["m48"])
        arr48 = ImageMobject(array_image(g48, "mr_arr48.png")).set_height(arr_s).move_to(arr_c)
        p48 = g48[pr * 6:pr * 6 + 6, pc * 6:pc * 6 + 6]
        w48 = f["w48"]
        k = lr * 6 + lc
        news = VGroup(*[Arrow(pes[j].get_center(), pes[k].get_center() + (pes[j].get_center() - pes[k].get_center()) * 0.5 * side
                              / (side + gap), buff=0.0, color=T1, stroke_width=8, max_tip_length_to_length_ratio=0.45)
                        for j in (k - 6, k + 6, k - 1, k + 1)])
        new_fill = fills("level48")
        self.play(*self.head("48 × 48 level: one pixel per PE", "V = 1"), FadeOut(ring), FadeOut(into),
                  FadeTransform(arr, arr48), *[pes[i].animate.set_fill(grey(p48.flat[i])) for i in range(36)],
                  Transform(col_fill, new_fill), *label_style("level48"),
                  *self.caption(f"each PE is one pixel; {it48} iterations", "messages to and from the 4 neighbours: one NEWS hop each"),
                  run_time=1.3)
        arr = arr48
        self.bring_to_front(hl, pe_hl)
        self.play(Create(news), run_time=0.7)
        self.wait(1.4)
        self.play(*self.caption(KEEP, f"pixel: precision {w48.lu} + information {w48.eu} + messages 4 × {msg} + mean "
                                      f"{f['mm_bits']} = {f['pix48_bits']} bits"), run_time=0.6)
        self.wait(1.9)

        # ------------------------------------------------------------------ 96 x 96: four pixels per PE
        self.chapter("96 × 96: 2 × 2 pixels per PE (V = 4)")
        g96 = depth_grey(f["m96"])
        arr96 = ImageMobject(array_image(g96, "mr_arr96.png")).set_height(arr_s).move_to(arr_c)
        p96 = g96[pr * 12:pr * 12 + 12, pc * 12:pc * 12 + 12]
        subs = VGroup()
        for i in range(36):
            r, c = divmod(i, 6)
            for a in range(2):
                for b in range(2):
                    sq = Square(side_length=side / 2, stroke_width=0.8, stroke_color="#FFFFFF", fill_opacity=1,
                                fill_color=grey(p96[2 * r + a, 2 * c + b]))
                    sq.move_to(pes[i].get_center() + (b - 0.5) * side / 2 * RIGHT + (0.5 - a) * side / 2 * UP)
                    subs.add(sq)
        tint = VGroup()
        for l in range(4):
            a, b = divmod(l, 2)
            sq = Square(side_length=side / 2, stroke_width=0, fill_color=QUAD[l], fill_opacity=0.85)
            sq.move_to(pes[k].get_center() + (b - 0.5) * side / 2 * RIGHT + (0.5 - a) * side / 2 * UP)
            tint.add(sq)
        w96 = f["w96"]
        new_fill = fills("level96")
        self.play(*self.head("96 × 96 level: 2 × 2 pixels per PE", "V = 4"), FadeOut(news), FadeTransform(arr, arr96),
                  FadeIn(subs), *[pes[i].animate.set_fill(opacity=0) for i in range(36)],
                  *self.caption("four pixels per PE, in four memory regions",
                                f"each pixel keeps its messages (4 × {msg} bits) and inputs (6 bits) in its own region"),
                  run_time=1.4)
        arr = arr96
        self.bring_to_front(pes, hl, pe_hl)
        self.play(FadeIn(tint), Transform(col_fill, new_fill), *label_style("level96"), run_time=1.0)
        self.bring_to_front(pe_hl)
        self.wait(2.0)
        old = seg_labels["P8"], seg_labels["P48"]
        new8 = left_at(txt("8 × 8 node → scratch", 22, T1), old[0].get_left()[0], old[0].get_center()[1])
        new48 = left_at(txt("48 × 48 pixel → scratch", 22, T1), old[1].get_left()[0], old[1].get_center()[1])
        self.play(*swap(old[0], new8), *swap(old[1], new48),
                  *self.caption(KEEP, f"precision {w96.lb} + information {w96.eb} bits per pixel are built in scratch: "
                                      f"{f['in_use']['level96']} of 1,024 bits in use"),
                  run_time=0.8)
        seg_labels["P8"], seg_labels["P48"] = new8, new48
        self.wait(2.4)
        c48, c96 = f["cycles"]["level48"], f["cycles"]["level96"]
        self.play(*self.caption("every operation runs once per region: about 4× the cycles",
                                f"per iteration (timing model, 200 MHz image): {c48:,} cycles at 48 × 48, {c96:,} at 96 × 96"),
                  run_time=0.8)
        self.wait(2.5)

        # ------------------------------------------------------------------ the budget
        self.chapter("The budget V · Σ bᵢ ≤ M")
        tab_x = -6.6
        head = left_at(txt("V · Σ bᵢ ≤ M = 1,024 bits per PE", 36, INK, "BOLD"), tab_x, 1.7)
        rows = [("8 × 8", "V = 1/36", f"{f['node_bits']} bits per node, kept in all 36 PEs"),
                ("48 × 48", "V = 1", f"{f['pix48_bits']} bits per pixel"),
                ("96 × 96", "V = 4", f"4 × {f['p96_bits'] // 4 + 6} bits: messages and inputs")]
        tab = VGroup()
        for i, (a, b, c) in enumerate(rows):
            y = 0.75 - 0.78 * i
            tab.add(VGroup(left_at(txt(a, 30, INK, "BOLD"), tab_x, y), left_at(txt(b, 30, T2, "BOLD"), tab_x + 1.75, y),
                           left_at(txt(c, 26, INK), tab_x + 3.6, y)))
        note = left_at(txt("each level carves its scratch from memory that is dead while it runs", 24, MUTED), tab_x, 0.75 - 0.78 * 3)
        self.play(*self.head("One program, three mappings"), FadeOut(self.tag), FadeOut(arr), FadeOut(arr_border), FadeOut(arr_lab), FadeOut(hl),
                  FadeOut(cone), FadeOut(edges), FadeOut(zframe), FadeOut(zlab), FadeOut(pes), FadeOut(subs), FadeOut(tint),
                  FadeOut(pe_hl), FadeOut(link), *self.caption(None, None), run_time=1.0)
        self.play(FadeIn(head), run_time=0.5)
        for r_ in tab:
            self.play(FadeIn(r_, shift=RIGHT * 0.1), run_time=0.45)
        self.play(FadeIn(note), *self.caption("resolution, state and precision share the same 1,024 bits", None, T2), run_time=0.7)
        self.wait(2.6)
        print("CHAPTERS", self.chapters, flush=True)


# ============================================================================= scene 2: VirtualSeams
class VirtualSeams(Staged):
    """DIP at 144 x 144 (R = 3): one step of k_max, MX = max(MX, west neighbour), as the kernel emits it."""

    PE_ROW, PE_COLS = 18, (15, 16, 17)       # three neighbouring PEs of the 48 x 48 array (example values: the duck)
    R, RS = 3, 110                           # examples/descriptor_in_pixel/kernels.hpp: R = 3, RS = F_X2 + 1 = 110
    CELL, PITCH = 0.62, 2.4

    def construct(self):
        R, c = self.R, self.CELL
        img = ms.duck(48 * R).astype(int)
        y0, x0 = self.PE_ROW * R, self.PE_COLS[0] * R
        blk = img[y0:y0 + R, x0 - 1:x0 + 3 * R]              # the west PE's last column, then the three PEs
        mx = blk[:, 1:]                                      # MX at the three PEs: [i, 3 p + j]
        west = blk[:, :-1]                                   # MX one pixel west = SCR2
        mask = mx < west                                     # sign plane of MX - SCR2: MOVP source per region
        result = np.maximum(mx, west)
        xs = [-4.25, -1.85, 0.55]
        y_top, y_bot = 1.3, -1.3
        tint = [mix(REGION[r], "#FFFFFF", 0.62) for r in range(9)]

        def cell_pos(p, i, j, y):
            """Centre of cell (i, j) of PE p (p = -1: the west PE further left), row centred at y."""
            return np.array([xs[0] + p * self.PITCH + (j - 1) * (c + 0.04), y + (1 - i) * (c + 0.04), 0])

        def box(p, y, color=T1):
            return RoundedRectangle(corner_radius=0.08, width=3 * c + 0.08 + 0.16, height=3 * c + 0.08 + 0.16, color=color,
                                    stroke_width=3).move_to([xs[0] + p * self.PITCH, y, 0])

        def cells(y, fill=True):
            g = VGroup()
            for p in range(3):
                for i in range(R):
                    for j in range(R):
                        g.add(Square(side_length=c, stroke_width=1, stroke_color="#FFFFFF", fill_opacity=1,
                                     fill_color=tint[R * i + j] if fill else "#FFFFFF").move_to(cell_pos(p, i, j, y)))
            return g

        def idx(p, i, j):
            return p * 9 + R * i + j

        def num(v, pos, color=INK, size=24):
            return txt(str(int(v)), size, color, "BOLD").move_to(pos)

        # ------------------------------------------------------------------ 1. the layout
        self.chapter("3 × 3 pixels per PE, one per region")
        boxes = VGroup(*[box(p, y_top) for p in range(3)])
        top = cells(y_top)
        pe_labs = VGroup(*[txt(f"PE ({self.PE_ROW}, {pc})", 22, MUTED).move_to([xs[p], 2.62, 0]) for p, pc in enumerate(self.PE_COLS)])
        rlabs = VGroup(*[txt(f"r{R * i + j}", 26, INK, "BOLD").move_to(cell_pos(p, i, j, y_top))
                         for p in range(3) for i in range(R) for j in range(R)])
        # The PE's 1,024 planes: nine regions of RS planes (planes 990..1023 unused here, 999 kept free).
        ctop, cbot, cx, cw = 2.3, -2.3, 6.5, 0.42
        cy = lambda plane: ctop - plane / M * (ctop - cbot)
        col_back = Rectangle(width=cw, height=ctop - cbot, fill_color="#FFFFFF", fill_opacity=1, stroke_width=0).move_to([cx, 0, 0])
        col_regs = VGroup(*[Rectangle(width=cw, height=cy(self.RS * r) - cy(self.RS * (r + 1)), fill_color=REGION[r], fill_opacity=1,
                                      stroke_color="#FFFFFF", stroke_width=1).move_to([cx, (cy(self.RS * r) + cy(self.RS * (r + 1))) / 2, 0])
                          for r in range(9)])
        col_out = Rectangle(width=cw, height=ctop - cbot, color=INK, stroke_width=2).move_to([cx, 0, 0])
        col_rl = VGroup(*[txt(f"r{r}", 20, MUTED).move_to([cx - 0.45, col_regs[r].get_center()[1], 0]) for r in range(9)])
        col_top = txt("1,024 bits", 20, MUTED).move_to([cx - 0.15, 2.55, 0])
        col_bot = txt(f"9 × {self.RS}", 20, MUTED).move_to([cx - 0.1, -2.53, 0])
        column = VGroup(col_back, col_regs, col_out, col_rl, col_top, col_bot)
        self.play(*self.head("Virtual patching: neighbours across regions", "V = 9"), FadeIn(boxes), FadeIn(top), FadeIn(rlabs),
                  FadeIn(pe_labs), FadeIn(column),
                  *self.caption("144 × 144 image on 48 × 48 PEs: each PE holds a 3 × 3 block",
                                "pixel (3y + i, 3x + j) lives in memory region r = 3i + j of PE (y, x); each region has 110 planes"),
                  run_time=1.1)
        self.wait(2.2)
        vals = [num(mx[i, R * p + j], cell_pos(p, i, j, y_top)) for p in range(3) for i in range(R) for j in range(R)]
        mx_lab = txt("MX", 26, INK, "BOLD", ms.MONO).move_to([-6.25, 2.62, 0])
        self.play(FadeOut(rlabs), FadeIn(VGroup(*vals)), FadeIn(mx_lab), run_time=0.8)
        self.wait(0.8)

        # ------------------------------------------------------------------ 2. NEWS moves a region by one PE
        self.chapter("NEWS moves a whole region by one PE")
        ghost_box = RoundedRectangle(corner_radius=0.08, width=c + 0.16, height=3 * c + 0.24, color=MUTED, stroke_width=2)
        ghost_box.move_to([cell_pos(-1, 1, 2, y_top)[0], y_top, 0])
        ghost = VGroup(*[Square(side_length=c, stroke_width=1, stroke_color="#FFFFFF", fill_opacity=1, fill_color=tint[R * i + 2])
                         .move_to(cell_pos(-1, i, 2, y_top)) for i in range(R)])
        ghost_vals = VGroup(*[num(west[i, 0], cell_pos(-1, i, 2, y_top)) for i in range(R)])
        ghost_lab = txt("west PE", 20, MUTED).next_to(ghost_box, DOWN, buff=0.08)
        movers = VGroup(*[Square(side_length=c, stroke_width=4, stroke_color=T2, fill_opacity=1, fill_color=tint[2])
                          .move_to(cell_pos(p, 0, 2, y_top)) for p in (-1, 0, 1, 2)])
        mover_vals = VGroup(*[num(blk[0, R * (p + 1)], cell_pos(p, 0, 2, y_top)) for p in (-1, 0, 1, 2)])
        self.play(FadeIn(ghost_box), FadeIn(ghost), FadeIn(ghost_vals), FadeIn(ghost_lab), FadeIn(movers), FadeIn(mover_vals),
                  *self.caption("NEWS moves one region plane of every PE by one PE",
                                "here NEWS.E on region 2: each PE takes its west neighbour's region 2"),
                  run_time=1.0)
        self.wait(0.6)
        self.play(*[m.animate.shift(RIGHT * self.PITCH) for m in list(movers[:3]) + list(mover_vals[:3])],
                  movers[3].animate.shift(RIGHT * self.PITCH).set_opacity(0),
                  mover_vals[3].animate.shift(RIGHT * self.PITCH).set_opacity(0), run_time=1.2)
        brace_y = y_top + 1.5 * c + 0.28
        p0, p1 = cell_pos(0, 0, 2, y_top), cell_pos(1, 0, 2, y_top)
        jump = VGroup(Line([p0[0], brace_y, 0], [p1[0], brace_y, 0], color=T2, stroke_width=4),
                      Line([p0[0], brace_y - 0.1, 0], [p0[0], brace_y + 0.1, 0], color=T2, stroke_width=4),
                      Line([p1[0], brace_y - 0.1, 0], [p1[0], brace_y + 0.1, 0], color=T2, stroke_width=4))
        jump_lab = txt("3 pixels", 24, T2, "BOLD").move_to([(p0[0] + p1[0]) / 2, brace_y + 0.22, 0])
        self.play(FadeOut(pe_labs), FadeIn(jump), FadeIn(jump_lab),
                  *self.caption("one PE = 3 pixels: a NEWS alone shifts the image by 3",
                                "a neighbour 1 pixel away sits in another region: of this PE, or of the next PE"),
                  run_time=0.8)
        self.wait(2.0)
        self.play(FadeOut(movers[:3]), FadeOut(mover_vals[:3]), FadeOut(jump), FadeOut(jump_lab), FadeIn(pe_labs), run_time=0.5)
        self.remove(movers[3], mover_vals[3])

        # ------------------------------------------------------------------ 3. the one-pixel shift, region by region
        self.chapter("A 1-pixel shift: MOV inside the PE, NEWS across the seam")
        bot_boxes = VGroup(*[box(p, y_bot) for p in range(3)])
        bot = cells(y_bot, fill=False)
        scr_lab = txt("SCR2", 26, INK, "BOLD", ms.MONO).move_to([-6.25, y_bot, 0])
        scr_sub = txt("MX, 1 px east", 20, MUTED).next_to(scr_lab, DOWN, buff=0.08)
        code_box = RoundedRectangle(corner_radius=0.12, width=3.95, height=3.35, fill_color=PANEL, fill_opacity=1, stroke_width=0)
        code_box.move_to([3.78, 0.62, 0])

        def code(head, lines, colors=None):
            """A listing: Carlito heading, mono lines; a line starting with '#' is a Carlito note."""
            g = VGroup(txt(head, 24, INK, "BOLD"))
            for k, s in enumerate(lines):
                if s.startswith("#"):
                    g.add(txt(s[1:], 22, MUTED))
                else:          # Text drops leading spaces: indent the loop body by hand
                    g.add(txt(s.lstrip(), 21, (colors or {}).get(k, INK), "BOLD" if (colors or {}).get(k) else "NORMAL", ms.MONO))
            g.arrange(DOWN, aligned_edge=LEFT, buff=0.17)
            for k, s in enumerate(lines):
                if s.startswith("  "):
                    g[k + 1].shift(RIGHT * 0.38)
            return left_at(g, code_box.get_left()[0] + 0.22, code_box.get_center()[1] + 0.05, 3.6)

        shift_code = code("the shift (vshift1)",
                          ["REPEAT 3 ×", "  NEWS.E r0 ← r2", "  MOV    r1 ← r0", "  MOV    r2 ← r1", "  SETP", "#r = 3i + j, i = row of the block"],
                          {1: T2})
        self.play(FadeIn(bot_boxes), FadeIn(bot), FadeIn(scr_lab), FadeIn(scr_sub), FadeIn(code_box), FadeIn(shift_code),
                  *self.caption("SCR2 = MX moved one pixel east, built region by region",
                                "the code knows where each region's west neighbour is: the same PE, or across the PE edge"),
                  run_time=0.9)
        self.wait(1.1)
        bot_vals = [None] * 27
        hl_line = None

        def word_anims(i, j, rt_color):
            """Copies of the source numbers flying to SCR2 cell (i, j) of every PE; returns (anims, new numbers)."""
            anims, new = [], []
            for p in range(3):
                src = cell_pos(p - 1 if j == 0 else p, i, 2 if j == 0 else j - 1, y_top)
                dst = cell_pos(p, i, j, y_bot)
                v = west[i, R * p + j]
                fly = num(v, src, rt_color)
                n_ = num(v, dst)
                gap_top, gap_bot = y_top - 1.5 * c - 0.16, y_bot + 1.5 * c + 0.16
                arrow = Arrow([src[0], gap_top, 0], [dst[0], gap_bot, 0], buff=0.0, color=rt_color, stroke_width=6,
                              max_tip_length_to_length_ratio=0.3)
                anims.append((fly, n_, arrow, bot[idx(p, i, j)]))
                new.append((p, n_))
            return anims

        def run_word(items, rt, color):
            arrows = VGroup(*[a for _, _, a, _ in items])
            flies = [f_ for f_, _, _, _ in items]
            srcs = VGroup(*[Square(side_length=c, color=color, stroke_width=5).move_to(f_) for f_ in flies])
            self.play(Create(arrows), Create(srcs), *[FadeIn(f_) for f_ in flies], run_time=rt * 0.4)
            self.play(*[f_.animate.move_to(n_.get_center()) for f_, n_, _, _ in items],
                      run_time=rt * 0.6)
            for f_, n_, _, sq in items:
                self.remove(f_)
                self.add(n_)
            self.play(FadeOut(arrows), FadeOut(srcs), run_time=rt * 0.2)

        line_ids = {0: 2, 1: 3, 2: 4}            # code line of each word (NEWS, MOV, MOV)
        for i in range(R):
            slow = i == 0
            for j in range(R):
                color = T2 if j == 0 else T1
                items = word_anims(i, j, color)
                lab = shift_code[line_ids[j]]
                new_hl = Rectangle(width=3.5, height=lab.height + 0.12, stroke_width=0, fill_color=color, fill_opacity=0.16)
                new_hl.move_to([code_box.get_center()[0], lab.get_center()[1], 0])
                fills = [bot[idx(p, i, j)].animate.set_fill(tint[R * i + j]) for p in range(3)]
                if slow:
                    cap = (("across the PE edge (the seam): NEWS.E reads region 2 of the west PE", T2) if j == 0 else
                           (f"inside the PE: MOV from region {j - 1} of the same PE", T1))
                    extra = self.caption(cap[0], KEEP, cap[1])
                else:
                    extra = []
                self.play(*(swap(hl_line, new_hl) if hl_line else [FadeIn(new_hl)]), *fills, *extra, run_time=0.35 if slow else 0.2)
                hl_line = new_hl
                run_word(items, 1.4 if slow else 0.45, color)
                for p in range(3):
                    bot_vals[idx(p, i, j)] = items[p][1]
                if slow and j == 0:
                    self.wait(0.4)
            if slow:
                self.play(*self.caption("then the same three words for rows 1 and 2 of the block", KEEP), run_time=0.4)
        self.play(FadeOut(hl_line), *self.caption("one pixel of shift = 9 words: 3 NEWS + 6 MOV",
                                                   "at 48 × 48 (one pixel per PE) it is a single NEWS"),
                  run_time=0.6)
        self.wait(1.6)

        # ------------------------------------------------------------------ 4. the compare, once per region
        self.chapter("The operation runs once per region")
        cmp_code = code("the compare", ["REPEAT 9 ×", "  MOV T ← MX", "REPEAT 9 ×", "  SUB T −= SCR2", "#mask: sign plane T[13]"])
        self.play(FadeOut(shift_code), FadeIn(cmp_code),
                  *self.caption("then every instruction runs once per region: 9 times", "same instruction, the address steps 110 planes per region"),
                  run_time=0.7)
        reg_hl = None
        for r in range(9):
            i, j = divmod(r, R)
            g = VGroup(*[Square(side_length=c + 0.06, color=INK, stroke_width=6).move_to(cell_pos(p, i, j, y))
                         for p in range(3) for y in (y_top, y_bot)],
                       Rectangle(width=cw + 0.1, height=col_regs[r].height + 0.04, color=INK, stroke_width=4).move_to(col_regs[r]))
            counter = txt(f"region {r} of 9", 26, INK, "BOLD").move_to([3.78, -1.45, 0])
            anims = [FadeIn(g), FadeIn(counter)]
            if reg_hl is not None:
                anims += [FadeOut(reg_hl[0]), FadeOut(reg_hl[1])]
            self.play(*anims, run_time=0.32 if r < 2 else 0.22)
            reg_hl = (g, counter)
        marks = VGroup(*[Square(side_length=c - 0.1, color=T2, stroke_width=4).move_to(cell_pos(p, i, j, y_top))
                         for p in range(3) for i in range(R) for j in range(R) if mask[i, R * p + j]])
        self.play(FadeOut(reg_hl[0]), FadeOut(reg_hl[1]), Create(marks),
                  *self.caption("each region's sign plane marks MX < SCR2", "the masks stay in memory, one plane per region"),
                  run_time=0.7)
        self.wait(1.6)

        # ------------------------------------------------------------------ 5. one predicate bit, nine masks
        self.chapter("Each region restores its own predicate")
        pred_code = code("the select (pred_op)", ["REPEAT 9 ×", "  MOVP p ← T[13]", "  MOV  MX ← SCR2", "SETP", "#MX ← SCR2 where MX < SCR2"],
                         {1: T2})
        pbox = [Square(side_length=0.4, color=INK, stroke_width=2, fill_color="#FFFFFF", fill_opacity=1)
                .move_to([xs[p] + 0.75, 2.62, 0]) for p in range(3)]
        pbits = [txt("–", 22, MUTED, "BOLD").move_to(pbox[p]) for p in range(3)]
        plabs = VGroup(*[txt("p", 22, MUTED, "BOLD", ms.MONO).next_to(pbox[p], LEFT, buff=0.08) for p in range(3)])
        new_pe_labs = VGroup(*[txt(f"PE ({self.PE_ROW}, {pc})", 22, MUTED).move_to([xs[p] - 0.45, 2.62, 0])
                               for p, pc in enumerate(self.PE_COLS)])
        self.play(FadeOut(cmp_code), FadeIn(pred_code), *swap(pe_labs, new_pe_labs), FadeIn(VGroup(*pbox)), FadeIn(VGroup(*pbits)),
                  FadeIn(plabs), *self.caption("a PE has one predicate bit p, but nine pixels",
                                               "MOVP loads region r's mask into p before region r's MOV"),
                  run_time=0.9)
        pe_labs = new_pe_labs
        self.wait(1.0)
        for r in range(9):
            i, j = divmod(r, R)
            slow = r < 2
            g = VGroup(*[Square(side_length=c + 0.06, color=INK, stroke_width=6).move_to(cell_pos(p, i, j, y))
                         for p in range(3) for y in (y_top, y_bot)],
                       Rectangle(width=cw + 0.1, height=col_regs[r].height + 0.04, color=INK, stroke_width=4).move_to(col_regs[r]))
            counter = txt(f"region {r} of 9", 26, INK, "BOLD").move_to([3.78, -1.45, 0])
            newbits = [txt(str(int(mask[i, R * p + j])), 22, T2 if mask[i, R * p + j] else INK, "BOLD").move_to(pbox[p]) for p in range(3)]
            anims = [FadeIn(g), FadeIn(counter)] + [a for p in range(3) for a in swap(pbits[p], newbits[p])]
            anims += [pbox[p].animate.set_fill(LIGHT_T2 if mask[i, R * p + j] else "#FFFFFF") for p in range(3)]
            if reg_hl is not None and r > 0:
                anims += [FadeOut(reg_hl[0]), FadeOut(reg_hl[1])]
            elif r == 0:
                self.remove(*reg_hl)
            self.play(*anims, run_time=0.6 if slow else 0.25)
            pbits = newbits
            reg_hl = (g, counter)
            ups, outs, ins = [], [], []
            for p in range(3):
                k_ = idx(p, i, j)
                if mask[i, R * p + j]:
                    fly = bot_vals[k_].copy()
                    self.add(fly)
                    ups.append(fly.animate.move_to(vals[k_].get_center()).set_color(T2))
                    outs.append(vals[k_])
                    ins.append((k_, fly))
            self.play(*ups, *[FadeOut(o) for o in outs], run_time=0.8 if slow else 0.3)
            for k_, fly in ins:
                vals[k_] = fly
            if slow:
                self.wait(0.5)
        self.play(FadeOut(reg_hl[0]), FadeOut(reg_hl[1]), FadeOut(marks),
                  *[a for p in range(3) for a in swap(pbits[p], txt("1", 22, INK, "BOLD").move_to(pbox[p]))],
                  *[pbox[p].animate.set_fill("#FFFFFF") for p in range(3)],
                  *self.caption("MX = max(MX, west neighbour) in all nine regions", "SETP: p = 1 again for the next instruction"),
                  run_time=0.7)
        assert all(int(vals[idx(p, i, j)].text) == result[i, R * p + j] for p in range(3) for i in range(R) for j in range(R))
        self.wait(1.4)

        # ------------------------------------------------------------------ 6. the bill
        self.chapter("What V = 9 costs")
        bill = VGroup(txt("one step, 144 × 144", 24, INK, "BOLD"),
                      txt("shift: 3 NEWS + 6 MOV", 24, INK), txt("compare: 9 MOV + 9 SUB", 24, INK),
                      txt("select: 9 × (MOVP, MOV)", 24, INK), txt("at 48 × 48: 1 of each", 24, T2, "BOLD"))
        bill.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        left_at(bill, code_box.get_left()[0] + 0.22, code_box.get_center()[1], 3.6)
        self.play(FadeOut(pred_code), FadeIn(bill),
                  *self.caption("V = 9: each instruction runs 9 times, plus seam NEWS and a MOVP per region", None, T2),
                  run_time=0.8)
        self.wait(2.6)
        print("CHAPTERS", self.chapters, flush=True)
