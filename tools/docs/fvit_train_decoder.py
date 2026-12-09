"""Can masks be decoded from the board encoder's 100 x 16 int8 latent?  Train a small float decoder (run on the host)
on COCO crops, on (a) the latent of the frozen, bit-exact board encoder and (b) the raw token pictures (no encoder),
and compare both with the best fixed mask.   decoder.py <coco dir> <archive> <latent|pictures> <epochs> <run>"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fvit_encoder_torch import Encoder
out = Path(sys.argv[1]); mode = sys.argv[3]; EPOCHS = int(sys.argv[4]); run = out / sys.argv[5]; run.mkdir(exist_ok=True)
dev = torch.device("cuda"); torch.manual_seed(0)
enc = Encoder(sys.argv[2], dev); boxes = enc.boxes

def features(x):                                   # uint8 B x 120 x 120 x 3 -> B x 100 x F float
    fs = []
    with torch.no_grad():
        for k in range(0, len(x), 256):
            pic = enc.pictures(torch.from_numpy(x[k:k + 256]).to(dev))
            fs.append((enc.encode(pic, 6) if mode == "latent" else pic).float().div(64).cpu())
    return torch.cat(fs)

class Decoder(nn.Module):
    def __init__(self, fin, d=int(sys.argv[6]) if len(sys.argv) > 6 else 128, layers=int(sys.argv[7]) if len(sys.argv) > 7 else 4):
        super().__init__()
        self.inp = nn.Linear(fin, d); self.pos = nn.Parameter(torch.randn(100, d) * 0.02)
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=0.0, batch_first=True, norm_first=True), layers)
        self.head = nn.Linear(d, 36)
    def forward(self, f):
        p = self.head(self.tr(self.inp(f) + self.pos)).reshape(-1, 100, 1, 6, 6)
        canvas = torch.zeros(f.shape[0], 1, 120, 120, device=f.device)
        for t, (y0, x0, s) in enumerate(boxes):
            canvas[:, :, y0:y0 + s, x0:x0 + s] = Fn.interpolate(p[:, t], size=(int(s), int(s)), mode="bilinear", align_corners=False) if s > 6 else p[:, t]
        return canvas

tr = np.load(out / "train120.npz"); va = np.load(out / "val120.npz")
t0 = time.time(); FX, FV = features(tr["x"]), features(va["x"]); print(f"features {tuple(FX.shape)} in {time.time()-t0:.0f}s", flush=True)
Y, YV = torch.from_numpy(tr["y"]), torch.from_numpy(va["y"]).to(dev)
mean = tr["y"].mean(0); iou_np = lambda a, b: ((a & b).sum((1, 2)) / np.maximum((a | b).sum((1, 2)), 1))
fixed = max((iou_np(np.broadcast_to(mean >= th, va["y"].shape), va["y"]).mean(), th) for th in np.arange(.2, .8, .05))
print(f"best fixed mask: held-out IoU {fixed[0]:.3f}", flush=True)
model = Decoder(FX.shape[-1]).to(dev); BS = 128; steps = len(FX) // BS
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=EPOCHS * steps, pct_start=0.05)
best = 0
for ep in range(1, EPOCHS + 1):
    model.train(); perm = torch.randperm(len(FX)); tot = 0
    for s in range(steps):
        i = perm[s * BS:(s + 1) * BS]; f = FX[i].to(dev); y = Y[i].to(dev).float().unsqueeze(1)
        lg = model(f); pr = torch.sigmoid(lg)
        dice = 1 - ((2 * (pr * y).sum((1, 2, 3)) + 1) / (pr.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()
        loss = 0.5 * Fn.binary_cross_entropy_with_logits(lg, y) + 0.5 * dice
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += float(loss)
    model.eval()
    with torch.no_grad():
        m = torch.cat([model(FV[k:k + 128].to(dev))[:, 0] > 0 for k in range(0, len(FV), 128)])
    iou = float(((m & YV).sum((1, 2)) / (m | YV).sum((1, 2)).clamp(min=1)).float().mean())
    if iou > best: best = iou; torch.save(model.state_dict(), run / "decoder.pt"); np.save(run / "val_masks.npy", m.cpu().numpy())
    print(f"ep {ep:2d} loss {tot/steps:.4f} held-out IoU {iou:.3f}  {time.time()-t0:.0f}s", flush=True)
json.dump(dict(mode=mode, best=best, fixed=float(fixed[0])), open(run / "result.json", "w"))
print(f"{mode}: best held-out IoU {best:.3f} (fixed mask {fixed[0]:.3f})")
