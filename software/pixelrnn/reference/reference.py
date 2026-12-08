"""PixelRNN reference: the independent integer model every implementation is checked against.

Plain NumPy, no CEREALS layout or ISA dependencies; written from the upstream model (So et al., CVPR 2024,
computational-imaging/PixelRNN at de43ac02) and checked against its PyTorch classes value for value by export.py and
evaluate.py, which write the bundles' expected outputs from it (check.py re-derives them). Contract: README.md.

  frame(x, h, weights, threshold)  one frame: sign input x (64 x 64 floats), hidden state h (None at the start of a
                                   sequence: +1), the 20 x 5 x 5 +-1 weights, the CNN threshold -> every map
  classify(output, state)          the 4-class decoder after the encoder (not part of the reported interval)

All arithmetic is integer and exact: inputs are -1, 0, +1 and weights +-1, so every 5 x 5 sum lies in [-25, 25].
"""
import numpy as np


def correlate(x, weights):
    """PyTorch Conv2d cross-correlation, padding=2, signed exact accumulation."""
    p = np.pad(x.astype(np.int16), 2)
    windows = np.lib.stride_tricks.sliding_window_view(p, (5, 5))
    return np.einsum('yxij,cij->cyx', windows, weights.astype(np.int16))


def frame(x, h, weights, threshold):
    x = np.sign(x).astype(np.int8)
    conv = correlate(x, weights[:16])
    pool = np.maximum(conv, 0).reshape(16, 16, 4, 16, 4).max(axis=(2, 4))
    binary = np.sign(pool - threshold).astype(np.int8)
    mosaic = binary.reshape(4, 4, 16, 16).transpose(1, 2, 0, 3).reshape(64, 64)
    if h is None:
        h = np.ones((64, 64), np.int8)
    fi = correlate(mosaic, weights[16:17])[0]
    fh = correlate(h, weights[17:18])[0]
    oi = correlate(mosaic, weights[18:19])[0]
    oh = correlate(h, weights[19:20])[0]
    ft = fi + fh
    gate = np.where(ft >= 0, 1, -1).astype(np.int8)  # sign(integer + .001)
    next_h = gate * h
    return dict(conv=conv, pool=pool, mosaic=mosaic, fi=fi, fh=fh, ft=ft,
                oi=oi, oh=oh, output=oi+oh, gate=gate, hidden=next_h)


def classify(output, state):
    def a(k):
        return state[k].detach().cpu().numpy()
    z = output.astype(np.float32) * np.sign(a('fin_conv.weight')).item()
    z = (z-a('fin_convpost.0.running_mean')) / np.sqrt(a('fin_convpost.0.running_var')+1e-5)
    z = z*a('fin_convpost.0.weight') + a('fin_convpost.0.bias')
    z = np.tanh(z) - a('thresh3')
    return a('fc.weight') @ z.reshape(-1) + a('fc.bias')
