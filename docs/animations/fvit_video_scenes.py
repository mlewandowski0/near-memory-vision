"""The remaining scenes of the fViT video (Figure 16): part cards, the linear layer, and the whole pass (manim 0.19).

The full video is assembled by tools/docs/media/manim_sequence.py from, in order:
  PartCard1, fvit_scenes.FvitTokens, PartCard2, FvitLinear, FvitAttentionInVideo, PartCard3, FvitWholePass.

Facts each scene shows, and where they were checked
  * FvitLinear: the linear layers run on the 4 Type-2 MAC lanes of each patch; their weights do not fit beside the
    activations, so the host streams them, one 288-byte tile per group of four output channels, which a single
    LDG.TILE writes into every patch; the QKV layer gives each token its query, key and value
    (hardware/fpga/sw/encoder_app/src/main.cpp run_matmul_type2, t2_stream_pass; docs/workloads/fvit.md).
  * FvitWholePass: a block is LayerNorm, attention, residual addition, LayerNorm, MLP, residual addition; all of it is
    computed on the array; six blocks; the residual stream stays in the array (block_forward). The latent is the
    40 x 64 latent the KV260 returned on 5 October 2026 (setup-latent.i16, equal to REF_ENCODER_OUTPUT_T2); the mask
    is the reference decoder's logits > 0, which the board's decoder matches within 1e-4.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from manim import (DOWN, LEFT, RIGHT, UL, UP, Arrow, Circle, Create, FadeIn, FadeOut, FadeTransform, LaggedStart,
                   Line, RoundedRectangle, Scene, Square, Transform, VGroup)
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fvit_attention_concept import (ARR, BG, INK, MODEL, MUTED, PANEL, PX, QUERY, SIDE, START, T1, T2, LEVEL_GAP,  # noqa: E402
                                    FvitAttentionWithMatrix, array, at, chip, level, outline, patch_pos, tok_col, txt)

ROOT = HERE.parents[1]
LATENT = Path(os.environ.get("FVIT_LATENT", ROOT / "build/profile-energy/board/pe-20261005/campaign/fvit-fabric-01-1/setup-latent.i16"))
LATENT_SHA = "d742548430c750473d040d9ad5c100c90a50e3418fff48c73d78f50711472fec"
W_FILL = "#4A5263"                 # a weight tile
LANE_FILL, LANE_HOT = "#DCE6F2", "#F2B27A"
BOX_FILL, ATT_FILL = "#EEF1F5", "#FBE3CF"


def captions(scene):
    """show(title, cap) -> animations that replace the title and/or the caption, as in the other fViT scenes."""
    state = {}

    def head(s):
        return txt(s, 32, INK, "BOLD").to_corner(UL, buff=0.42)

    def foot(s):
        m = txt(s, 22, MUTED)
        if m.width > 13.2:
            m.scale_to_fit_width(13.2)
        return m.to_edge(DOWN, buff=0.32)

    def show(title=None, cap=None):
        out = []
        for key, new in (("title", title), ("cap", cap)):
            if new is None:
                continue
            m = head(new) if key == "title" else foot(new)
            if key in state:
                out.append(FadeOut(state[key], shift=UP * 0.08))
            out.append(FadeIn(m, shift=UP * 0.08))
            state[key] = m
        return out

    def put(title, cap):
        for a in show(title, cap):
            scene.add(a.mobject)
    return show, put


def pixels(arr, side):
    """An RGB array as vector squares (smooth motion; see fvit_scenes.pixels)."""
    h, w = arr.shape[:2]
    pitch = side / w
    return VGroup(*[Square(pitch * 1.04, fill_color="#%02x%02x%02x" % tuple(int(v) for v in arr[y, x]),
                           fill_opacity=1, stroke_width=0).move_to(RIGHT * (x - (w - 1) / 2) * pitch
                                                                    + DOWN * (y - (h - 1) / 2) * pitch)
                    for y in range(h) for x in range(w)])


# --------------------------------------------------------------------------------------------- part cards
class _PartCard(Scene):
    PART, NAME = 1, ""

    def construct(self):
        g = VGroup(txt(f"Part {self.PART} of 3", 26, MUTED), txt(self.NAME, 46, INK, "BOLD")).arrange(DOWN, buff=0.22)
        self.wait(0.2)
        self.play(FadeIn(g, shift=UP * 0.12), run_time=0.5)
        self.wait(1.0)
        self.play(FadeOut(g, shift=UP * 0.12), run_time=0.5)
        self.wait(0.2)


class PartCard1(_PartCard):
    PART, NAME = 1, "Tokens onto the array"


class PartCard2(_PartCard):
    PART, NAME = 2, "Inside a transformer block"


class PartCard3(_PartCard):
    PART, NAME = 3, "Six blocks, then the mask"


# --------------------------------------------------------------------------------------------- attention
class FvitAttentionInVideo(FvitAttentionWithMatrix):
    """The attention clip, starting where FvitLinear ends: the array already on the left."""
    START_POS = ARR


# --------------------------------------------------------------------------------------------- linear layer
class FvitLinear(Scene):
    def construct(self):
        show, put = captions(self)
        qgap = lambda p: LEVEL_GAP[level(p)]  # noqa: E731
        arr = array(lambda p, j: tok_col(p), qgap)
        labels = VGroup(*[txt(str(t), 14, "#FFFFFF", "BOLD").set_stroke(tok_col(t), 6, background=True)
                          .move_to(patch_pos(t)) for t in range(40)]).set_z_index(2)
        arr.shift(START - ARR)
        labels.shift(START - ARR)
        self.add(arr, labels)
        put("Linear layers: the same weights for every token",
            "a linear layer multiplies every token by the same weight matrix")
        self.wait(1.4)

        # The weights wait in the host.
        host = RoundedRectangle(corner_radius=0.18, width=5.0, height=5.0, stroke_color=MUTED, stroke_width=2,
                                fill_color="#F1F3F6", fill_opacity=1).move_to(PANEL)
        host_lab = txt("host", 28, INK, "BOLD").next_to(host.get_top(), DOWN, buff=0.2)
        stack = VGroup()
        for k in range(5):
            card = Square(1.5, fill_color=W_FILL, fill_opacity=1, stroke_color="#FFFFFF", stroke_width=2)
            stack.add(card.move_to(PANEL + (UP + LEFT) * 0.12 * (4 - k) + DOWN * 0.05))
        wlab = txt("W", 44, "#FFFFFF", "BOLD").move_to(stack[-1])
        slab = txt("the layer's weights, as tiles", 22, MUTED).next_to(stack, DOWN, buff=0.3)
        self.play(arr.animate.shift(ARR - START), labels.animate.shift(ARR - START), FadeIn(host), FadeIn(host_lab),
                  FadeIn(stack), FadeIn(wlab), FadeIn(slab),
                  *show(cap="the weights do not fit beside the tokens, so the host streams them in"), run_time=1.2)
        self.wait(1.2)

        # One write puts the same tile into every patch.
        top = stack[-1]
        copies = [Square(1.5 * 0.97, fill_color=W_FILL, fill_opacity=1, stroke_width=0).move_to(top).set_z_index(1)
                  for _ in range(40)]
        for m in (*stack, wlab):
            m.set_z_index(2)
        self.add(*copies)
        launch = host.get_left() + RIGHT * 0.5
        self.play(*[c.animate.scale(6 * PX * 0.9 / 1.5).move_to(launch) for c in copies],
                  *show(cap="one write puts the same weight tile into every patch"), run_time=0.8)
        self.play(*[c.animate.move_to(patch_pos(p)) for p, c in enumerate(copies)], run_time=1.2)
        self.play(*[c.animate.set_fill(opacity=0.35) for c in copies], run_time=0.4)
        self.play(*[FadeOut(m) for m in (stack, wlab, slab, host_lab, host)], run_time=0.6)

        # Inside patch 10: four MAC lanes, four outputs per tile.
        zcell = 0.5
        zc = PANEL + UP * 0.55
        grid = VGroup(*[Square(zcell * 0.9, fill_color=tok_col(QUERY), fill_opacity=1, stroke_width=0).move_to(
            zc + RIGHT * (j % 6 - 2.5) * zcell + DOWN * (j // 6 - 2.5) * zcell) for j in range(36)])
        wtile = Square(6 * zcell * 0.98, fill_color=W_FILL, fill_opacity=0.35, stroke_width=0).move_to(zc)
        lanes = VGroup(*[RoundedRectangle(corner_radius=0.06, width=0.62, height=0.36, fill_color=LANE_FILL,
                                          fill_opacity=1, stroke_color=T1, stroke_width=2) for _ in range(4)]
                       ).arrange(RIGHT, buff=0.12).next_to(grid, DOWN, buff=0.22)
        frame = RoundedRectangle(corner_radius=0.1, width=6 * zcell + 0.3, height=6 * zcell + 0.95,
                                 stroke_color=T1, stroke_width=3).move_to(VGroup(grid, lanes))
        lane_lab = txt("4 MAC lanes", 20, MUTED).next_to(frame, RIGHT, buff=0.15).set_y(lanes.get_y())
        ztitle = txt(f"patch {QUERY}: token {QUERY}", 24, INK, "BOLD").next_to(frame, UP, buff=0.18)
        hl = outline(6 * PX, patch_pos(QUERY))
        leads = VGroup(Line(hl.get_corner(UP + RIGHT), frame.get_corner(UP + LEFT), color=T2, stroke_width=1.5),
                       Line(hl.get_corner(DOWN + RIGHT), frame.get_corner(DOWN + LEFT), color=T2, stroke_width=1.5)
                       ).set_z_index(3)
        zoom = VGroup(frame, grid, wtile, lanes, lane_lab, ztitle)
        self.play(Create(hl), Create(leads), FadeIn(zoom),
                  *show(cap=f"in every patch, 4 MAC lanes multiply the token by the tile: 4 outputs per tile"),
                  run_time=1.0)
        self.wait(0.6)

        # the outputs: query, key and value, each built 4 values at a time (and many more tiles than shown)
        slot = 0.2
        segs, slots, outs_of = [], [], []
        for g, name in enumerate(("q", "k", "v")):
            boxes = VGroup(*[Square(slot, stroke_color=MUTED, stroke_width=1.2) for _ in range(4)]).arrange(RIGHT, buff=0.04)
            segs.append(VGroup(boxes, txt("···", 20, MUTED)).arrange(RIGHT, buff=0.08))
            slots.append(boxes)
        VGroup(*segs).arrange(RIGHT, buff=0.35).next_to(frame, DOWN, buff=0.22)
        self.play(*[FadeIn(sg) for sg in segs], run_time=0.4)
        for g, rt in enumerate((1.0, 0.7, 0.55)):
            hot = [lane.animate.set_fill(LANE_HOT) for lane in lanes]
            self.play(*hot, run_time=rt * 0.3)
            outs = [Square(slot * 0.86, fill_color=tok_col(QUERY), fill_opacity=1, stroke_width=0).move_to(lanes[i])
                    .set_z_index(2) for i in range(4)]
            self.play(*[FadeIn(o) for o in outs], *[lane.animate.set_fill(LANE_FILL) for lane in lanes],
                      run_time=rt * 0.25)
            self.play(*[o.animate.move_to(slots[g][i]) for i, o in enumerate(outs)], run_time=rt * 0.45)
            outs_of.append(outs)
        qkv = [chip(tok_col(QUERY), 0.42, n).move_to(sg) for n, sg in zip("qkv", segs)]
        self.play(*[FadeTransform(VGroup(segs[g], *outs_of[g]), qkv[g]) for g in range(3)],
                  *show(cap="tile after tile, every token gets its query, key and value"), run_time=0.8)
        self.wait(1.0)

        # all patches at once
        rings = VGroup(*[Square(6 * PX + 0.06, stroke_color=T2, stroke_width=4).move_to(patch_pos(p))
                         for p in range(40)]).set_z_index(3)
        self.play(LaggedStart(*[Create(r) for r in rings], lag_ratio=0.02),
                  *show(cap="all 40 patches do this at the same time, each with its own token"), run_time=1.0)
        self.wait(0.6)
        self.play(FadeOut(rings), FadeOut(zoom), FadeOut(leads), FadeOut(hl),
                  *[FadeOut(c) for c in copies], *[FadeOut(c) for c in qkv], run_time=0.8)
        self.wait(0.6)


# --------------------------------------------------------------------------------------------- the whole pass
class FvitWholePass(Scene):
    def construct(self):
        show, put = captions(self)
        rgb = np.asarray(Image.open(MODEL / "input.ppm").convert("RGB"))
        raw = LATENT.read_bytes()
        if hashlib.sha256(raw).hexdigest() != LATENT_SHA:
            raise SystemExit(f"unexpected latent {LATENT}")
        latent = np.frombuffer(raw, "<i2").reshape(40, 64).astype(float)
        logits = np.fromfile(MODEL / "reference_decoder_logits_f32.bin", "<f4").reshape(48, 48)

        # One block, drawn from left to right, with its two residual paths.
        y = 0.15

        def box(name, x, w, fill=BOX_FILL, stroke=T1, width=2.5):
            r = RoundedRectangle(corner_radius=0.12, width=w, height=0.85, fill_color=fill, fill_opacity=1,
                                 stroke_color=stroke, stroke_width=width).move_to(RIGHT * x + UP * y)
            return VGroup(r, txt(name, 24, INK, "BOLD").move_to(r))

        def plus(x):
            c = Circle(radius=0.26, fill_color="#FFFFFF", fill_opacity=1, stroke_color=T1, stroke_width=2.5
                       ).move_to(RIGHT * x + UP * y)
            return VGroup(c, txt("+", 30, INK, "BOLD").move_to(c))

        ln1, att, add1 = box("LayerNorm", -4.3, 1.9), box("Attention", -1.95, 2.0, ATT_FILL, T2, 4), plus(-0.35)
        ln2, mlp, add2 = box("LayerNorm", 1.35, 1.9), box("MLP", 3.4, 1.4), plus(4.85)

        def arrow(a, b):
            return Arrow(a, b, buff=0.04, color=INK, stroke_width=3, max_tip_length_to_length_ratio=0.25,
                         max_stroke_width_to_length_ratio=12)

        xs = RIGHT * -6.3 + UP * y
        flow = VGroup(arrow(xs, ln1.get_left()), arrow(ln1.get_right(), att.get_left()),
                      arrow(att.get_right(), add1.get_left()), arrow(add1.get_right(), ln2.get_left()),
                      arrow(ln2.get_right(), mlp.get_left()), arrow(mlp.get_right(), add2.get_left()),
                      arrow(add2.get_right(), RIGHT * 6.3 + UP * y))

        def skip(x0, xp):
            top = y + 1.0
            return VGroup(Line(RIGHT * x0 + UP * y, RIGHT * x0 + UP * top, color=MUTED, stroke_width=2.5),
                          Line(RIGHT * x0 + UP * top, RIGHT * xp + UP * top, color=MUTED, stroke_width=2.5),
                          Arrow(RIGHT * xp + UP * top, RIGHT * xp + UP * (y + 0.27), buff=0, color=MUTED,
                                stroke_width=2.5, max_tip_length_to_length_ratio=0.3))

        skips = VGroup(skip(-5.75, -0.35), skip(0.05, 4.85))
        tok_in = txt("40 tokens", 20, MUTED).next_to(xs, DOWN, buff=0.2).shift(RIGHT * 0.35)
        where = txt("all computed on the array; the linear layers use the MAC lanes", 21, MUTED).move_to(DOWN * 1.1)
        notes = VGroup(tok_in, where)
        rest = VGroup(ln1, add1, ln2, mlp, add2, flow, skips)
        block = VGroup(rest, att)

        # detail -> big picture: start on the attention box alone, large, then pull back to the whole block
        big = block.copy()
        big.scale(2.4, about_point=att.get_center()).shift(-att.get_center() + UP * 0.2)
        for m in big[0].family_members_with_points():
            m.set_opacity(0)
        put("A transformer block", "attention, as just seen, is one step of a transformer block")
        self.play(FadeIn(big[1]), run_time=0.5)
        self.add(big)
        self.wait(0.3)
        self.play(Transform(big, block),
                  *show(cap="around it: LayerNorm, an MLP and two residual additions"), run_time=1.4)
        self.play(FadeIn(notes), run_time=0.5)
        self.wait(1.9)

        # six blocks
        tiles = VGroup()
        for b in range(6):
            r = RoundedRectangle(corner_radius=0.12, width=1.55, height=0.85, fill_color=BOX_FILL, fill_opacity=1,
                                 stroke_color=T2 if b == 0 else T1, stroke_width=4 if b == 0 else 2.5)
            tiles.add(VGroup(r, txt(f"block {b + 1}", 22, INK, "BOLD").move_to(r)))
        tiles.arrange(RIGHT, buff=0.42).move_to(UP * y)
        links = VGroup(*[arrow(tiles[b].get_right(), tiles[b + 1].get_left()) for b in range(5)])
        ends = VGroup(arrow(RIGHT * -6.6 + UP * y, tiles[0].get_left()), arrow(tiles[5].get_right(), RIGHT * 6.6 + UP * y))
        self.play(FadeTransform(VGroup(big, notes), tiles[0]), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.3) for t in tiles[1:]], lag_ratio=0.15), FadeIn(links),
                  FadeIn(ends), *show("Six blocks",
                                      "the encoder runs six such blocks; the tokens stay in their patches throughout"),
                  run_time=1.3)
        self.wait(2.6)

        # out of the array: the latent, the host's decoder, the mask
        chain = VGroup(tiles, links, ends)
        self.play(chain.animate.scale(0.72).move_to(UP * 2.35), run_time=0.8)
        cell = 0.055
        v = np.abs(latent).max() or 1.0
        div = colormaps["RdBu_r"]
        heat = VGroup(*[Square(cell * 1.04, fill_color="#%02x%02x%02x" % tuple(int(255 * c) for c in div(0.5 + 0.5 * latent[i, j] / v)[:3]),
                               fill_opacity=1, stroke_width=0).move_to(RIGHT * (j - 31.5) * cell + DOWN * (i - 19.5) * cell)
                        for i in range(40) for j in range(64)]).move_to(LEFT * 4.2 + DOWN * 0.55)
        heat_lab = txt("latent: 40 tokens × 64 values", 20, MUTED).next_to(heat, DOWN, buff=0.15)
        out_end = chain[2][1].get_end()
        turn = 1.4                                  # between the chain (above) and the image (below)
        down = VGroup(Line(out_end, [out_end[0], turn, 0], color=INK, stroke_width=3),
                      Line([out_end[0], turn, 0], [heat.get_x(), turn, 0], color=INK, stroke_width=3),
                      arrow([heat.get_x(), turn, 0], heat.get_top()))
        self.play(Create(down), FadeIn(heat), FadeIn(heat_lab),
                  *show("Out of the array", "after the sixth block, the host reads the 40 × 64 latent off the array"),
                  run_time=1.0)
        self.wait(1.2)
        dec = RoundedRectangle(corner_radius=0.12, width=2.1, height=1.0, fill_color="#F1F3F6", fill_opacity=1,
                               stroke_color=MUTED, stroke_width=2).move_to(LEFT * 0.55 + DOWN * 0.55)
        dec_lab = VGroup(txt("decoder", 24, INK, "BOLD"), txt("on the host", 18, MUTED)).arrange(DOWN, buff=0.06).move_to(dec)
        a1 = arrow(heat.get_right(), dec.get_left())
        side = 3.0
        mask = logits > 0
        shade = rgb.astype(float).copy()
        shade[mask] = shade[mask] * 0.45 + np.array([0.13, 0.4, 0.75]) * 255 * 0.55
        image = pixels(rgb, side).move_to(RIGHT * 3.55 + DOWN * 0.55)
        masked = pixels(np.round(shade).astype(np.uint8), side).move_to(image)
        pitch = side / 48
        corner = image.get_center() + LEFT * side / 2 + UP * side / 2
        edges = VGroup()
        for yy in range(48):
            for xx in range(48):
                if not mask[yy, xx]:
                    continue
                p0 = corner + RIGHT * xx * pitch + DOWN * yy * pitch
                for dy, dx, a, b in ((-1, 0, (0, 0), (1, 0)), (1, 0, (0, 1), (1, 1)),
                                     (0, -1, (0, 0), (0, 1)), (0, 1, (1, 0), (1, 1))):
                    ny, nx = yy + dy, xx + dx
                    if 0 <= ny < 48 and 0 <= nx < 48 and mask[ny, nx]:
                        continue
                    edges.add(Line(p0 + RIGHT * a[0] * pitch + DOWN * a[1] * pitch,
                                   p0 + RIGHT * b[0] * pitch + DOWN * b[1] * pitch, color="#FFFFFF", stroke_width=2.2))
        edges.set_z_index(2)
        a2 = arrow(dec.get_right(), image.get_left())
        img_lab = txt("the mask: decoder output > 0", 20, MUTED).next_to(image, DOWN, buff=0.15)
        self.play(Create(a1), FadeIn(dec), FadeIn(dec_lab),
                  *show(cap="a small decoder on the host turns it into the mask of the object"), run_time=1.0)
        self.play(Create(a2), FadeIn(image), run_time=0.7)
        self.play(Transform(image, masked), Create(edges), FadeIn(img_lab), run_time=0.9)
        self.wait(2.6)


# --------------------------------------------------------------------------------------------- poster
class FvitPoster(Scene):
    """A still for the video's poster: the input and its tokens, one token per patch, the mask (not a video frame)."""

    def construct(self):
        from fvit_pipeline_figure import token_map
        rgb = np.asarray(Image.open(MODEL / "input.ppm").convert("RGB"))
        logits = np.fromfile(MODEL / "reference_decoder_logits_f32.bin", "<f4").reshape(48, 48)
        side, y = 3.6, 0.2              # no title: the figure caption below the video carries it
        xs = (-5.05, 0.0, 5.05)

        # 1. the input and its 40 foveated tokens
        img = pixels(rgb, side).move_to(RIGHT * xs[0] + UP * y)
        tm = token_map()
        pitch = side / 48
        cuts = VGroup()
        for t in range(40):
            ys_, xs_ = np.nonzero(tm == t)
            r0, c0, n = ys_.min(), xs_.min(), ys_.max() - ys_.min() + 1
            sq = Square(n * 3 * pitch, stroke_color=tok_col(t) if t < 28 else "#FFFFFF", stroke_width=2.2)
            cuts.add(sq.move_to(img.get_center() + RIGHT * ((c0 + n / 2) * 3 - 24) * pitch
                                + DOWN * ((r0 + n / 2) * 3 - 24) * pitch))

        # 2. one token per patch on the array
        arr = array(lambda p, j: tok_col(p), lambda p: LEVEL_GAP[level(p)]).scale(side / SIDE).move_to(
            RIGHT * xs[1] + UP * y)

        # 3. the mask
        mask = logits > 0
        shade = rgb.astype(float).copy()
        shade[mask] = shade[mask] * 0.45 + np.array([0.13, 0.4, 0.75]) * 255 * 0.55
        out = pixels(np.round(shade).astype(np.uint8), side).move_to(RIGHT * xs[2] + UP * y)
        corner = out.get_center() + LEFT * side / 2 + UP * side / 2
        edges = VGroup()
        for yy in range(48):
            for xx in range(48):
                if not mask[yy, xx]:
                    continue
                p0 = corner + RIGHT * xx * pitch + DOWN * yy * pitch
                for dy, dx, a, b in ((-1, 0, (0, 0), (1, 0)), (1, 0, (0, 1), (1, 1)),
                                     (0, -1, (0, 0), (0, 1)), (0, 1, (1, 0), (1, 1))):
                    ny, nx = yy + dy, xx + dx
                    if 0 <= ny < 48 and 0 <= nx < 48 and mask[ny, nx]:
                        continue
                    edges.add(Line(p0 + RIGHT * a[0] * pitch + DOWN * a[1] * pitch,
                                   p0 + RIGHT * b[0] * pitch + DOWN * b[1] * pitch, color="#FFFFFF", stroke_width=2.2))

        def arrow(a, b):
            return Arrow(a, b, buff=0.12, color=INK, stroke_width=4, max_tip_length_to_length_ratio=0.3,
                         max_stroke_width_to_length_ratio=10)

        a1 = arrow(img.get_right(), arr.get_left())
        a2 = arrow(arr.get_right(), out.get_left())
        l1 = txt("tokenize", 20, MUTED).next_to(a1, UP, buff=0.1)
        l2 = txt("6 blocks", 20, MUTED).next_to(a2, UP, buff=0.1)
        names = VGroup(txt("40 foveated tokens", 24, INK), txt("one token per patch", 24, INK),
                       txt("the mask", 24, INK))
        for nm, x in zip(names, xs):
            nm.move_to(RIGHT * x + UP * (y - side / 2 - 0.35))
        self.add(img, cuts, arr, out, edges, a1, a2, l1, l2, names)
        self.wait(0.1)
