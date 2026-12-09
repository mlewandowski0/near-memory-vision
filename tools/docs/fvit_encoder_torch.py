"""The board's fViT encoder (tinySTT v4, layout A) in integer torch, after software/fvit/reference/README.md 'Stages'."""
import struct
import numpy as np, torch

def archive(path):
    raw = open(path, "rb").read(); (n,) = struct.unpack_from("<I", raw, 4); out = {}
    for k in range(n):
        name, dtype, ndim, d0, d1, d2, d3, off, size = struct.unpack_from("<48sII4IQQ", raw, 8 + k * 88)
        kind = {1: np.int8, 4: np.int32}[dtype]
        out[name.split(b"\0")[0].decode()] = np.frombuffer(raw, kind, size // np.dtype(kind).itemsize, off).reshape((d0, d1, d2, d3)[:ndim])
    return out

class Encoder:
    def __init__(self, path, dev):
        a = self.a = archive(path); self.dev = dev
        self.T = lambda n: torch.from_numpy(a[n].astype(np.int64)).to(dev)
        self.S = lambda n: int(a[n].reshape(-1)[0])
        self.boxes = a["boxes"].reshape(-1, 3)
    @staticmethod
    def sr(v, s):
        return (v + (1 << (s - 1))) >> s if s > 0 else v << (-s)
    def clip(self, v): return v.clamp(-128, 127)
    @staticmethod
    def mm(a, b): return (a.double() @ b.double()).round().long()        # exact: the sums stay far below 2^53
    def lane(self, n, x): return self.clip(self.sr(64 * self.T(n + ".bw") + self.mm(x, self.T(n + ".w").T), 6))
    def addrq(self, A, ea, B, eb, eo):
        m = min(ea, eb); return self.clip(self.sr((A << (ea - m)) + (B << (eb - m)), eo - m))
    def pictures(self, img):                       # img: B x 120 x 120 x 3 uint8 tensor -> B x 100 x 108
        img = img.to(torch.int64) - 128; out = []
        for y0, x0, s in self.boxes:
            f = s // 6; c = img[:, y0:y0 + s, x0:x0 + s]
            if f > 1:
                sm = c.reshape(-1, 6, f, 6, f, 3).sum((2, 4)); num = sm + f * f // 2; den = f * f
                c = torch.where(num >= 0, num // den, -((-num + den - 1) // den))
            out.append(c.permute(0, 3, 1, 2).reshape(-1, 108))
        return torch.stack(out, 1)
    def encode(self, pic, passes=6):
        S = self.S; es = S("e.stream")
        x0 = self.addrq(self.lane("embed", pic), S("e.embed_out"), self.T("extra"), S("e.extra"), es); x = x0
        for K in range(1, passes + 1):
            p = f"pass{K}."; blk = "B" if S(p + "block") else "A"
            if K > 1: x = self.clip(x + x0)
            z = self.clip(self.sr(x * self.T(p + "norm1.g") + self.T(p + "norm1.b"), S(p + "norm1.shift")))
            qkv = self.lane(blk + ".qkv", z)
            q, k, v = (self.clip(self.sr(qkv[..., i * 72:(i + 1) * 72], S(p + "e_" + n) - S(p + "e_qkv"))) for i, n in enumerate("qkv"))
            B = x.shape[0]; h = lambda t: t.reshape(B, 100, 6, 12).permute(0, 2, 1, 3)
            s = self.clip(self.sr(self.mm(h(q), h(k).transpose(-1, -2)), S(p + "e_s") - S(p + "e_q") - S(p + "e_k")))
            pr = self.clip(self.sr(s.clamp(min=0), S(p + "e_p") - (S(p + "e_s") - 6)))
            o = self.clip(self.sr(self.mm(pr, h(v)), S(p + "e_ao") - S(p + "e_p") - S(p + "e_v"))).permute(0, 2, 1, 3).reshape(B, 100, 72)
            x = self.addrq(x, es, self.lane(blk + ".proj", o), S(p + "e_attn_out"), es)
            z = self.clip(self.sr(x * self.T(p + "norm2.g") + self.T(p + "norm2.b"), S(p + "norm2.shift")))
            hid = self.clip(self.sr(self.lane(blk + ".ff1", z).clamp(min=0), S(p + "e_hid") - S(p + "e_ff1")))
            x = self.addrq(x, es, self.lane(blk + ".ff2", hid), S(p + "e_mlp_out"), es)
        return self.lane("latent", x)

if __name__ == "__main__":
    import sys
    e = Encoder(sys.argv[1], torch.device("cuda")); a = e.a
    print(sorted(k for k in a if k.startswith("pass1.") and not k.startswith("pass1.norm"))[:20], [k for k in a if k.startswith("e.")])
    img = torch.from_numpy(a["tv.input_u8"].view(np.uint8).reshape(16, 120, 120, 3).copy()).to(e.dev)
    pic = e.pictures(img)
    print("pictures match:", bool((pic.cpu().numpy() == a["tv.pictures"].reshape(16, 100, 108)).all()))
    for P in (1, 3, 6):
        lat = e.encode(pic, P).cpu().numpy()
        print(f"latent at {P} passes matches the archive:", bool((lat == a[f"tv.latent_p{P}"].reshape(16, 100, 16)).all()), float((lat == a[f"tv.latent_p{P}"].reshape(16, 100, 16)).mean()))
    print("parameters:", sum(v.size for k, v in a.items() if not k.startswith("tv.") and (k.endswith(".w") or k.endswith(".bw") or ".norm" in k or k == "extra")))
