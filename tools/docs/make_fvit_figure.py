#!/usr/bin/env python3
"""The fViT picture of the landing page: how the model the board runs (tinySTT v4, layout A) sees a crop.

Top: a 120 x 120 crop with the model's 100 foveated token boxes (6, 12 and 24 pixels wide), read from the model
archive.  Bottom: the same crop as the array receives it, every box reduced to 6 x 6 values by the tokeniser's
block mean.  Nothing here is a model output.  No text in the picture.

    python tools/docs/make_fvit_figure.py <tinystt_v4_layoutA.bin> sheet <out.png>         the archive's 16 test crops
    python tools/docs/make_fvit_figure.py <tinystt_v4_layoutA.bin> <out.jpg> <image> ...   the figure, from square images

The site now shows the three-row figure of fvit_mask_figure.py; this script makes the two-row version without masks.
"""
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw


def archive(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"TSTT"
    (n,) = struct.unpack_from("<I", raw, 4)
    out = {}
    for k in range(n):
        name, dtype, ndim, d0, d1, d2, d3, off, size = struct.unpack_from("<48sII4IQQ", raw, 8 + k * 88)
        dims = (d0, d1, d2, d3)[:ndim]
        kind = {1: np.int8, 4: np.int32}.get(dtype, np.uint8)
        out[name.split(b"\0")[0].decode()] = np.frombuffer(raw, dtype=kind, count=size // np.dtype(kind).itemsize, offset=off).reshape(dims)
    return out


def panels(a, c, S):
    crop = a["tv.input_u8"][c].view(np.uint8).reshape(120, 120, 3)
    left = Image.fromarray(crop).resize((S, S), Image.LANCZOS)
    k = S / 120
    over = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for y0, x0, s in a["boxes"].reshape(-1, 3):
        d.rectangle([x0 * k, y0 * k, (x0 + s) * k - 1, (y0 + s) * k - 1], outline=(255, 255, 255, 215), width=1)
    left = Image.alpha_composite(left.convert("RGBA"), over).convert("RGB")
    pics = a["tv.pictures"][c].reshape(100, 3, 6, 6).astype(np.int32)
    lo, hi = pics.min(), pics.max()
    mosaic = np.zeros((60, 60, 3), dtype=np.uint8)
    for t, p in enumerate(a["patch_of_token"].reshape(-1)):
        mosaic[(p // 10) * 6:(p // 10) * 6 + 6, (p % 10) * 6:(p % 10) * 6 + 6] = ((pics[t] - lo) * 255 // max(1, hi - lo)).transpose(1, 2, 0)
    right = Image.fromarray(mosaic).resize((S, S), Image.NEAREST)
    d = ImageDraw.Draw(right)
    for g in range(1, 10):
        d.line([g * S / 10, 0, g * S / 10, S], fill=(255, 255, 255), width=1)
        d.line([0, g * S / 10, S, g * S / 10], fill=(255, 255, 255), width=1)
    return left, right


def foveated(a, path, S):
    crop = np.asarray(Image.open(path).convert("RGB").resize((120, 120), Image.LANCZOS))
    k = S // 120
    top = Image.fromarray(crop).resize((S, S), Image.LANCZOS).convert("RGBA")
    over = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    seen = np.zeros((120, 120, 3), dtype=np.uint8)
    for y0, x0, s in a["boxes"].reshape(-1, 3):
        f = s // 6                                             # the tokeniser: the mean of each f x f cell
        pic = crop[y0:y0 + s, x0:x0 + s].reshape(6, f, 6, f, 3).mean((1, 3))
        seen[y0:y0 + s, x0:x0 + s] = np.repeat(np.repeat(pic, f, 0), f, 1)
        d.rectangle([x0 * k, y0 * k, (x0 + s) * k - 1, (y0 + s) * k - 1], outline=(255, 255, 255, 200), width=1)
    return Image.alpha_composite(top, over).convert("RGB"), Image.fromarray(seen).resize((S, S), Image.NEAREST)


a = archive(sys.argv[1])
if sys.argv[2] == "sheet":
    S = 180
    sheet = Image.new("RGB", (8 * S, 4 * S), "white")
    for c in range(16):
        l, r = panels(a, c, S)
        sheet.paste(l, ((c % 8) * S, (c // 8) * 2 * S)); sheet.paste(r, ((c % 8) * S, (c // 8) * 2 * S + S))
    sheet.save(sys.argv[3])
    print({k: v.shape for k, v in a.items() if k in ("boxes", "patch_of_token", "tv.input_u8", "tv.pictures")}, a["boxes"].reshape(-1, 3)[:4].tolist(), sorted(set(a["boxes"].reshape(-1, 3)[:, 2].tolist())))
else:
    paths = sys.argv[3:]
    S, G = 360, 14
    fig = Image.new("RGB", (len(paths) * S + (len(paths) - 1) * G, 2 * S + G), "white")
    for n, path in enumerate(paths):
        top, bottom = foveated(a, path, S)
        fig.paste(top, (n * (S + G), 0)); fig.paste(bottom, (n * (S + G), S + G))
    fig.save(sys.argv[2], quality=90)
