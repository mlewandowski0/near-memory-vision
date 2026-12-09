"""The fViT figure of the landing page, on held-out COCO objects, three labelled rows:

  1. the 120 x 120 crop with the model's 100 foveated token boxes (from the model archive);
  2. the crop after tokenisation: every box reduced to 6 x 6 values by the tokeniser's block mean;
  3. the predicted mask, decoded from the board encoder's output (fvit_train_decoder.py).

    fvit_mask_figure.py <coco dir> <run> <out.jpg> <tinystt_v4_layoutA.bin> [ids]

Without ids, the objects are taken at fixed places in the ranking by IoU (35th to 92nd percentile), one per class.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
out = Path(sys.argv[1]); run = out / sys.argv[2]; S = 360; GAP = 14; LABEL = 54
picks = json.load(open(out / "picks.json")); v = np.load(out / "val120.npz"); m = np.load(run / "val_masks.npy"); y = v["y"]
raw = open(sys.argv[4], "rb").read(); boxes = None
for k in range(struct.unpack_from("<I", raw, 4)[0]):
    name, _, _, d0, d1, _, _, off, size = struct.unpack_from("<48sII4IQQ", raw, 8 + k * 88)
    if name.split(b"\0")[0] == b"boxes":
        boxes = np.frombuffer(raw, np.int32, size // 4, off).reshape(-1, 3)
iou = (m & y).sum((1, 2)) / np.maximum((m | y).sum((1, 2)), 1)
if len(sys.argv) > 5:
    ids = [int(s) for s in sys.argv[5].split(",")]
else:
    order = np.argsort(iou); ids, cats = [], set()
    for q in (0.35, 0.5, 0.65, 0.8, 0.92):
        k = int(q * len(order))
        while picks[order[k]]["cat"] in cats | {"person"}: k += 1        # no photographs of people on the site
        ids.append(int(order[k])); cats.add(picks[order[k]]["cat"])
def edge(mask):
    im = Image.fromarray((mask * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR).point(lambda p: 255 if p >= 128 else 0)
    return im, Image.fromarray(np.asarray(im.filter(ImageFilter.MaxFilter(7))) - np.asarray(im.filter(ImageFilter.MinFilter(3))))
def tokens(small):
    """The crop with the token boxes, and the crop after the tokeniser's block mean."""
    k = S // 120; top = Image.fromarray(small).resize((S, S), Image.LANCZOS).convert("RGBA")
    over = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(over); seen = np.zeros_like(small)
    for y0, x0, s in boxes:
        f = s // 6
        seen[y0:y0 + s, x0:x0 + s] = np.repeat(np.repeat(small[y0:y0 + s, x0:x0 + s].reshape(6, f, 6, f, 3).mean((1, 3)), f, 0), f, 1)
        d.rectangle([x0 * k, y0 * k, (x0 + s) * k - 1, (y0 + s) * k - 1], outline=(255, 255, 255, 210), width=1)
    return Image.alpha_composite(top, over).convert("RGB"), Image.fromarray(seen).resize((S, S), Image.NEAREST)
sheet = Image.new("RGB", (LABEL + len(ids) * S + (len(ids) - 1) * GAP, 3 * S + 2 * GAP), "white")
font = ImageFont.truetype("DejaVuSans.ttf", 26)
for r, text in enumerate(("Input and its 100 tokens", "After tokenisation", "Prediction")):
    w = int(font.getlength(text)) + 4; lab = Image.new("RGB", (w, 36), "white")
    ImageDraw.Draw(lab).text((2, 2), text, fill=(40, 48, 60), font=font)
    lab = lab.rotate(90, expand=True); sheet.paste(lab, ((LABEL - 36) // 2 - 4, r * (S + GAP) + (S - w) // 2))
for c, i in enumerate(ids):
    x = LABEL + c * (S + GAP)
    crop = Image.open(out / "crops" / f"{picks[i]['ann']}.png").convert("RGB").resize((S, S), Image.LANCZOS)
    top, mid = tokens(v["x"][i]); sheet.paste(top, (x, 0)); sheet.paste(mid, (x, S + GAP))
    fill, line = edge(m[i]); grey = Image.blend(crop.convert("L").convert("RGB"), Image.new("RGB", (S, S), "white"), 0.45)
    lit = Image.blend(crop, Image.new("RGB", (S, S), (255, 138, 0)), 0.30)
    o = Image.composite(lit, grey, fill); o.paste((255, 138, 0), mask=line)
    sheet.paste(o, (x, 2 * (S + GAP)))
    print(i, picks[i]["cat"], f"IoU {iou[i]:.2f}", picks[i]["flickr"])
sheet.save(sys.argv[3], quality=90)
print(f"mean {iou.mean():.3f} median {np.median(iou):.3f}")
