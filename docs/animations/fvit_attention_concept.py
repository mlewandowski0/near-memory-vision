"""fViT attention as a concept, on the Cereals array (manim community 0.19).

Render flicker-free, with the pop audit, from the repository root:

    FVIT_MODEL=build/baselines/fvit-model FVIT_ATTN=build/stt-attention-video/dump/attn.bin \\
    python tools/docs/media/manim_render.py docs/animations/fvit_attention_concept.py FvitAttentionWithMatrix \\
        --out build/stt-attention-video/fvit_attention_concept_matrix.mp4

FvitAttentionNoMatrix is the same clip without the attention-matrix stage. FVIT_ATTN is written by
docs/animations/dump_attn.cpp (the CPU integer encoder on REF_TOKENS; its latent equals REF_ENCODER_OUTPUT_T2).

The clip stays at the level of the tokenisation clip (fvit_scenes.py): one idea per stage, the words patch, PE,
token and host, and two colour codes only (the token's size as in part 1; blue for attention weight).

Facts each stage shows, and where they were checked (hardware/fpga/sw/encoder_app/src/main.cpp, `fabric` variant)
  * After the QKV linear layer, token t's query, key and value sit in patch t (block_forward).
  * The array has no fast all-to-all path; the host reads the keys and values back, packs them into patch-shaped
    tiles and one tile write reaches every patch (gather_qkv_kv_frames, kv_tile_image, LDG.TILE in run_attention_impl).
  * PE j of every patch holds key j; keys 36-39 share PEs 0-3 (drawn as a second, smaller chip, not named).
  * Each PE compares the patch's query with its key; a softmax inside the patch turns the results into weights
    that add up to one (CF7 kernel; here integers that add up to about 64, i.e. 1.0 at the fixed scale 1/64).
  * Each PE scales its value by its weight and the patch adds them up: the new token stays in its patch (APPLY).
  * The weights are those of block 5, head 0 (one head of eight) on the reference input; token 10 is the query.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from manim import (DOWN, LEFT, RESAMPLING_ALGORITHMS, RIGHT, UL, UP, Create, FadeIn, FadeOut, ImageMobject,
                   LaggedStart, Line, Rectangle, RoundedRectangle, Scene, Square, Transform, VGroup)
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/presentations/cereals_talk_25min"))
sys.path.insert(0, str(ROOT / "tools/docs/media"))
from manim_scenes import BG, INK, MUTED, T1, T2  # noqa: E402
import manim_scenes  # noqa: E402
from fvit_pipeline_figure import level, token_map  # noqa: E402

MODEL = Path(os.environ.get("FVIT_MODEL", ROOT / "build/baselines/fvit-model"))
ATTN = Path(os.environ.get("FVIT_ATTN", ROOT / "build/stt-attention-video/dump/attn.bin"))
INPUT_SHA = "e26e73b9794a8f071d41f509fcb9562e2a984c87329b17d178ba82dbb6ccd74b"
CACHE = ROOT / "build/docs-animations/cache"
BLOCK, HEAD, QUERY = 5, 0, 10

LEVEL_FILL = ("#d62728", "#ff9f1c", "#8c8c99")      # token size, as in part 1
LEVEL_GAP = ("#e8888a", "#ffcb85", "#bcbcc4")
IDLE_FILL, IDLE_EDGE = "#ededed", "#c9d1db"
PE_FILL = "#E6EAF0"                                  # an empty PE in the magnified patch
SIDE = 4.8
PX = SIDE / 48
ARR = LEFT * 3.75 + DOWN * 0.25          # the array, left
START = DOWN * 0.1                       # where part 1 leaves the array
PANEL = RIGHT * 3.45 + DOWN * 0.25       # the right-hand panel
HCELL = 0.46                             # a PE of the tile in the host
ZCELL = 0.6                              # a PE of the magnified patch
MCELL = 0.108                            # an entry of the 40 x 40 matrix
UPSCALE = 16
SEQ = colormaps["Blues"]


def txt(s, size=26, color=INK, weight="NORMAL"):
    """The talk's text, set four times larger and scaled down: Pango spaces Carlito badly at small sizes."""
    return manim_scenes.txt(s, size * 4, color, weight).scale(0.25)


def hexc(rgba):
    r, g, b = (int(round(255 * v)) for v in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def at(y, x, centre=ARR):
    return centre + RIGHT * (x - 24) * PX + DOWN * (y - 24) * PX


def pe_pos(p, j):
    return at(p // 8 * 6 + j // 6 + 0.5, p % 8 * 6 + j % 6 + 0.5)


def patch_pos(p):
    return at(p // 8 * 6 + 3, p % 8 * 6 + 3)


def tok_col(t):
    return LEVEL_FILL[level(t)]


def array(fill, gap=lambda p: None):
    """The 48 x 48 PEs. Always the same structure, so a colour change is one Transform of the array on screen."""
    gaps, pes = VGroup(), VGroup()
    for p in range(64):
        if p < 40:
            gaps.add(Square(6 * PX, fill_color=gap(p) or BG, fill_opacity=1, stroke_width=0).move_to(patch_pos(p)))
        for j in range(36):
            if p < 40:
                pes.add(Square(PX * 0.78, fill_color=fill(p, j), fill_opacity=1, stroke_width=0).move_to(pe_pos(p, j)))
            else:
                pes.add(Square(PX * 0.78, fill_color=IDLE_FILL, fill_opacity=1, stroke_color=IDLE_EDGE,
                               stroke_width=0.8).move_to(pe_pos(p, j)))
    frames = VGroup(*[Square(6 * PX, stroke_color=T1, stroke_width=2.2).move_to(patch_pos(p)) for p in range(64)])
    return VGroup(gaps, pes, frames)


def chip(colour, size, letter=None):
    sq = Square(size, fill_color=colour, fill_opacity=1, stroke_width=0)
    if letter is None:
        return VGroup(sq)
    return VGroup(sq, txt(letter, 42 * size, "#FFFFFF", "BOLD").move_to(sq))


def outline(size, at_):
    """The highlight: orange over white, so it reads on red and orange patches too."""
    return VGroup(Square(size, stroke_color="#FFFFFF", stroke_width=10),
                  Square(size, stroke_color=T2, stroke_width=5)).move_to(at_).set_z_index(3)


def tile_pos(centre, cell, j):
    """Place of key j in a patch-shaped tile: PE j; keys 36-39 share PEs 0-3, in the lower-right corner."""
    k = j if j < 36 else j - 36
    p = centre + RIGHT * (k % 6 - 2.5) * cell + DOWN * (k // 6 - 2.5) * cell
    return p if j < 36 else p + (DOWN + RIGHT) * cell * 0.27


def tile_size(cell, j):
    return cell * (0.8 if j < 36 else 0.36)


class FvitAttentionWithMatrix(Scene):
    MATRIX = True
    START_POS = START             # the full video starts this scene with the array already on the left

    def construct(self):
        raw = (MODEL / "input.ppm").read_bytes()
        if hashlib.sha256(raw).hexdigest() != INPUT_SHA:
            raise SystemExit(f"unexpected {MODEL / 'input.ppm'}")
        rgb = np.asarray(Image.open(MODEL / "input.ppm").convert("RGB"))
        per = 40 * 192 + 2 * 8 * 40 * 40
        blk = np.fromfile(ATTN, dtype=np.int16)[BLOCK * per:(BLOCK + 1) * per]
        prob = blk[7680 + 12800:].reshape(8, 40, 40)[HEAD].astype(float)
        p_col = lambda v: hexc(SEQ(0.06 + 0.94 * (v / prob.max()) ** 0.6))  # noqa: E731
        qgap = lambda p: LEVEL_GAP[level(p)]  # noqa: E731

        def head(s):
            return txt(s, 32, INK, "BOLD").to_corner(UL, buff=0.42)

        def foot(s):
            m = txt(s, 22, MUTED)
            if m.width > 13.2:
                m.scale_to_fit_width(13.2)
            return m.to_edge(DOWN, buff=0.32)

        state = {}

        def show(title=None, cap=None):
            """Animations that replace the title and/or the caption."""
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

        def through_host(letter, title, cap_out, cap_back, fast=1.0):
            """Chips leave their patches, the host packs them as a patch-shaped tile, one write reaches every patch."""
            chips = [chip(tok_col(t), 0.48, letter).move_to(patch_pos(t)).set_z_index(2) for t in range(40)]
            host = RoundedRectangle(corner_radius=0.18, width=5.0, height=5.0, stroke_color=MUTED, stroke_width=2,
                                    fill_color="#F1F3F6", fill_opacity=1).move_to(PANEL)
            host_lab = txt("host", 28, INK, "BOLD").next_to(host.get_top(), DOWN, buff=0.2)
            hc = PANEL + DOWN * 0.15
            self.play(FadeIn(host), FadeIn(host_lab), *[FadeIn(c) for c in chips], *show(title, cap_out),
                      run_time=1.0)
            self.play(LaggedStart(*[chips[j].animate.scale(tile_size(HCELL, j) / 0.48).move_to(tile_pos(hc, HCELL, j))
                                    for j in range(40)], lag_ratio=0.04), run_time=3.2 * fast)
            self.wait(0.8 * fast)
            copies = [VGroup(*[Square(tile_size(HCELL, j) * 0.97, fill_color=tok_col(j), fill_opacity=1, stroke_width=0)
                               .move_to(tile_pos(hc, HCELL, j)) for j in range(40)]).set_z_index(1) for _ in range(40)]
            self.add(*copies)                                   # hidden under the chips until they move
            launch = host.get_left() + RIGHT * 0.45
            self.play(*[g.animate.scale(PX / HCELL).move_to(launch) for g in copies], *show(cap=cap_back),
                      run_time=1.0 * fast)
            self.play(*[g.animate.move_to(patch_pos(p)) for p, g in enumerate(copies)], run_time=1.3 * fast)
            return chips, host, host_lab, copies

        # 0. Where part 1 ended: token t in patch t.
        arr = array(lambda p, j: tok_col(p), qgap)
        labels = VGroup(*[txt(str(t), 14, "#FFFFFF", "BOLD").set_stroke(tok_col(t), 6, background=True)
                          .move_to(patch_pos(t)) for t in range(40)]).set_z_index(2)
        arr.shift(self.START_POS - ARR)
        labels.shift(self.START_POS - ARR)
        self.add(arr, labels)
        for a in show("Attention: every token looks at all the others",
                      "each token decides how much to take from every other token"):
            self.add(a.mobject)
        self.wait(2.2)

        # 1. Query, key and value, in every token's own patch.
        hl = outline(6 * PX, patch_pos(QUERY))
        zc = PANEL + UP * 0.3
        zback = Square(6 * ZCELL, fill_color="#FFFFFF", fill_opacity=1, stroke_color=T1, stroke_width=3).move_to(zc)
        rows = VGroup()
        for letter, name, role in (("q", "query", "what it is looking for"), ("k", "key", "what it can be found by"),
                                   ("v", "value", "what it passes on")):
            words = VGroup(txt(name, 24, INK, "BOLD"), txt(role, 20, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            rows.add(VGroup(chip(tok_col(QUERY), 0.62, letter), words).arrange(RIGHT, buff=0.25))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.42)
        if rows.width > 3.3:
            rows.scale_to_fit_width(3.3)
        rows.move_to(zc)
        ztitle = txt(f"patch {QUERY}: token {QUERY}", 24, INK, "BOLD").next_to(zback, UP, buff=0.22)
        zoom1 = VGroup(zback, rows, ztitle)
        leads = VGroup(Line(hl.get_corner(UP + RIGHT), zback.get_corner(UP + LEFT), color=T2, stroke_width=1.5),
                       Line(hl.get_corner(DOWN + RIGHT), zback.get_corner(DOWN + LEFT), color=T2, stroke_width=1.5)
                       ).set_z_index(3)
        if not np.allclose(self.START_POS, ARR):
            self.play(arr.animate.shift(ARR - self.START_POS), labels.animate.shift(ARR - self.START_POS), run_time=1.2)
        self.play(Create(hl), Create(leads), FadeIn(zoom1),
                  *show("Query, key and value",
                        "a linear layer gives every token a query, a key and a value, in its own patch"),
                  run_time=1.4)
        self.wait(2.6)

        # 2. The problem: patch 10 needs the key of every token, and the keys sit in 40 different patches.
        self.play(FadeOut(zoom1), FadeOut(leads), FadeOut(labels),
                  *show("Every patch needs every key",
                        f"to compare, patch {QUERY} needs the keys of all 40 tokens, held in 40 patches"),
                  run_time=1.0)
        need = [chip(tok_col(t), 0.48, "k").move_to(patch_pos(t)).set_z_index(2) for t in range(40)]
        lines = VGroup(*[Line(patch_pos(QUERY), patch_pos(t), color=INK, stroke_width=2.4, stroke_opacity=0.6)
                         for t in range(40) if t != QUERY]).set_z_index(3)
        self.play(*[FadeIn(c) for c in need], run_time=0.6)
        self.play(LaggedStart(*[Create(m) for m in lines], lag_ratio=0.03), run_time=1.6)
        self.play(*show(cap="the array has no fast path for such an all-to-all exchange"), run_time=0.8)
        self.wait(1.4)
        self.play(FadeOut(lines), *[FadeOut(c) for c in need], run_time=0.8)

        # 3. Through the host: the keys go out, and one tile write brings all 40 back to every patch.
        kchips, host, host_lab, copies = through_host(
            "k", "Through the host", "the host collects the 40 keys and packs them in the shape of a patch",
            "one write sends the same tile to every patch at once")
        self.play(Transform(arr, array(lambda p, j: tok_col(j), qgap)), *[FadeOut(g) for g in copies], run_time=0.8)
        self.play(*show(cap="now PE j of every patch holds the key of token j"), run_time=0.8)
        self.wait(1.4)
        self.play(*[FadeOut(m) for m in (*kchips, host_lab, host)], run_time=0.7)

        # 4. Compare, inside patch 10.
        zpes = VGroup(*[Square(ZCELL * 0.9, fill_color=PE_FILL, fill_opacity=1, stroke_width=0)
                        .move_to(tile_pos(zc, ZCELL, j)) for j in range(36)])
        kz = VGroup(*[chip(tok_col(j), tile_size(ZCELL, j)).move_to(tile_pos(zc, ZCELL, j)) for j in range(40)])
        for j in range(36, 40):
            kz[j][0].set_stroke("#FFFFFF", 1.5)
        zback2 = zback.copy()
        qz = chip(tok_col(QUERY), 0.5, "q")
        qlab = txt(f"query of token {QUERY}", 22, INK, "BOLD")
        qrow = VGroup(qz, qlab).arrange(RIGHT, buff=0.2).next_to(zback2, UP, buff=0.22)
        zoom2 = VGroup(zback2, zpes, kz, qrow)
        self.play(Create(leads), FadeIn(zoom2),
                  *show("Compare the query with every key",
                        f"each PE of patch {QUERY} compares token {QUERY}'s query with the key it holds"),
                  run_time=1.4)
        self.wait(1.6)
        wz = [Square(ZCELL * 0.9 if j < 36 else tile_size(ZCELL, j), fill_color=p_col(prob[QUERY, j]), fill_opacity=1,
                     stroke_color="#FFFFFF", stroke_width=0 if j < 36 else 1.5).move_to(tile_pos(zc, ZCELL, j))
              for j in range(40)]
        self.play(LaggedStart(*[Transform(kz[j], wz[j]) for j in range(40)], lag_ratio=0.03), run_time=2.0)
        self.play(*show(cap="the results become weights that add up to one; darker means more weight"), run_time=0.8)
        self.wait(2.0)

        # 5. Every patch at once.
        self.play(Transform(arr, array(lambda p, j: p_col(prob[p, j]))),
                  *show("All 40 patches at once", "every patch does the same for its own token, at the same time"),
                  run_time=1.4)
        self.wait(2.0)

        # 5b. The attention matrix: patch i is row i, and the same PE in every patch is one column.
        if self.MATRIX:
            mc = PANEL + DOWN * 0.1
            mpos = lambda i, j: mc + RIGHT * (j - 19.5) * MCELL + DOWN * (i - 19.5) * MCELL  # noqa: E731
            cells = VGroup(*[Square(MCELL * 0.92, fill_color=p_col(prob[i, j]), fill_opacity=1, stroke_width=0)
                             .move_to(mpos(i, j)) for i in range(40) for j in range(40)])
            mframe = Rectangle(width=40 * MCELL, height=40 * MCELL, stroke_color=MUTED, stroke_width=1.5).move_to(mc)
            xl = txt("key j", 22, MUTED).next_to(mframe, UP, buff=0.12)
            yl = txt("query i", 22, MUTED).rotate(np.pi / 2).next_to(mframe, LEFT, buff=0.12)
            matrix = VGroup(cells, mframe, xl, yl)
            self.play(FadeOut(zoom2), FadeOut(leads), run_time=0.8)
            self.play(FadeIn(matrix),
                      *show("The attention matrix", "the weights of patch i are row i of a 40 × 40 matrix"),
                      run_time=1.0)
            marks = VGroup().set_z_index(3)
            self.add(marks)
            for i in (QUERY, 27):
                box = Rectangle(width=40 * MCELL + 0.06, height=MCELL + 0.05, stroke_color=T2, stroke_width=4
                                ).move_to(mpos(i, 19.5)).set_z_index(3)
                ph = hl if i == QUERY else outline(6 * PX, patch_pos(i))
                link = Line(ph.get_right(), box.get_left(), color=T2, stroke_width=2).set_z_index(3)
                new = [Create(box), Create(link)] + ([] if i == QUERY else [Create(ph)])
                self.play(*new, run_time=0.8)
                self.wait(1.0)
                self.play(FadeOut(box), FadeOut(link), *([] if i == QUERY else [FadeOut(ph)]), run_time=0.5)
            col = 14
            cbox = Rectangle(width=MCELL + 0.05, height=40 * MCELL + 0.06, stroke_color=T2, stroke_width=4
                             ).move_to(mpos(19.5, col)).set_z_index(3)
            pes = VGroup(*[Square(PX * 1.05, stroke_color=T2, stroke_width=2.5).move_to(pe_pos(p, col))
                           for p in range(40)]).set_z_index(3)
            self.play(Create(cbox), LaggedStart(*[Create(m) for m in pes], lag_ratio=0.02),
                      *show(cap=f"PE {col} of every patch holds the key of token {col}: column {col}"), run_time=1.2)
            self.wait(2.0)
            self.play(FadeOut(cbox), FadeOut(pes), FadeOut(matrix), run_time=0.7)
        else:
            self.play(FadeOut(zoom2), FadeOut(leads), run_time=0.9)

        # 6. The values take the same path, and each patch adds them up by its weights.
        vchips, host, host_lab, copies = through_host(
            "v", "Mix the values", "the values take the same path: out to the host ...",
            "... and back to every patch in one write", fast=0.7)
        self.play(*[FadeOut(g) for g in copies], run_time=0.8)
        self.play(*[FadeOut(m) for m in (*vchips, host_lab, host)], run_time=0.6)
        zback3 = zback.copy()
        wz3 = VGroup(*[w.copy() for w in wz])
        vz = VGroup(*[Square(ZCELL * (0.36 if j < 36 else 0.16), fill_color=tok_col(j), fill_opacity=1,
                             stroke_color="#FFFFFF", stroke_width=1.2).move_to(tile_pos(zc, ZCELL, j))
                      for j in range(40)]).set_z_index(2)
        zoom3 = VGroup(zback3, wz3)
        self.play(Create(leads), FadeIn(zoom3), FadeIn(vz),
                  *show(cap=f"in patch {QUERY}, each PE holds a weight and a value"), run_time=1.2)
        self.wait(1.2)
        w = prob[QUERY] / prob[QUERY].max()
        self.play(*[vz[j].animate.scale(0.15 + 1.1 * w[j]) for j in range(40)],
                  *show(cap="each value is scaled by its weight ..."), run_time=1.2)
        self.wait(0.6)
        dest = zback3.get_bottom() + DOWN * 0.55
        newtok = VGroup(chip(tok_col(QUERY), 0.6, str(QUERY)),
                        Square(0.72, stroke_color=T2, stroke_width=4)).move_to(dest).set_z_index(3)
        newlab = txt(f"new token {QUERY}", 22, INK, "BOLD").next_to(newtok, RIGHT, buff=0.2)
        self.play(LaggedStart(*[vz[j].animate.move_to(dest) for j in range(40)], lag_ratio=0.02),
                  *show(cap="... and the patch adds them up: a new token 10, informed by all the others"),
                  run_time=1.6)
        self.play(FadeOut(vz), FadeIn(newtok), FadeIn(newlab), run_time=0.6)
        self.wait(1.6)

        # every patch has made its new token
        rings = VGroup(*[Square(6 * PX + 0.06, stroke_color=T2, stroke_width=4).move_to(patch_pos(p))
                         for p in range(40) if p != QUERY]).set_z_index(3)
        self.play(FadeOut(zoom3), FadeOut(leads), FadeOut(newlab),
                  newtok.animate.scale(6 * PX / 0.72).move_to(patch_pos(QUERY)), run_time=1.2)
        self.play(Transform(arr, array(lambda p, j: tok_col(p), qgap)), FadeOut(newtok),
                  LaggedStart(*[Create(r) for r in rings], lag_ratio=0.02),
                  *show("40 new tokens", "all 40 patches do this at once: every token now carries the others' context"),
                  run_time=1.6)
        self.play(FadeOut(rings), run_time=0.6)
        self.wait(1.4)

        # 7. What token 10 took from the others, on the image.
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / "fvit_attn_input_grey.png"
        grey = (rgb.astype(float) * 0.55 + 255 * 0.45).astype(np.uint8)
        Image.fromarray(grey).resize((48 * UPSCALE, 48 * UPSCALE), Image.NEAREST).save(path)
        img = ImageMobject(str(path)).set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        img.height = SIDE
        img.move_to(PANEL)
        tm = token_map()
        boxes = []
        for t in range(40):
            ys, xs = np.nonzero(tm == t)
            r0, c0, n = ys.min(), xs.min(), ys.max() - ys.min() + 1
            a = 0.12 + 0.8 * (prob[QUERY, t] / prob[QUERY].max()) ** 0.6
            boxes.append(Square(n * 3 * PX, fill_color=p_col(prob[QUERY, t]), fill_opacity=a, stroke_color="#FFFFFF",
                                stroke_width=1.5).move_to(at(r0 * 3 + n * 1.5, c0 * 3 + n * 1.5, PANEL)))
        qbox = boxes[QUERY].copy().set_fill(opacity=0).set_stroke(T2, 5).set_z_index(3)
        note = txt(f"weights of block {BLOCK}, head {HEAD} (one of eight), reference input", 18, MUTED).next_to(
            img, DOWN, buff=0.12)
        self.play(FadeIn(img), *show(f"What token {QUERY} took from the others",
                                     f"its weights on the image: token {QUERY} takes most from its neighbours"),
                  run_time=1.2)
        self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.03), FadeIn(note), run_time=2.0)
        link = Line(hl.get_right(), qbox.get_left(), color=T2, stroke_width=2).set_z_index(3)
        self.play(Create(qbox), Create(link), run_time=0.8)
        self.wait(3.5)


class FvitAttentionNoMatrix(FvitAttentionWithMatrix):
    MATRIX = False
