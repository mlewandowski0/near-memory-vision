#!/usr/bin/env python3
"""Write the diagnostic bundle (build/pixelrnn-packed): the published weights and the reference's expected maps.

Loads the pinned upstream checkpoint strictly, exports its +-1 weights (weights.i8) and decoder (decoder.f32), makes
three 16-frame test sequences (inputs.f32: seeded Gaussian A, the edge-case sequence B, A again), runs reference.py
on them and checks its conv, pool, mosaic, hidden state and output against the upstream PyTorch classes value for
value, then writes every frame's 23 maps (expected.i8) and reference_report.json. Needs the upstream checkout at
REVISION, PyTorch, torchvision, matplotlib and tqdm (the repository .venv). check.py re-derives expected.i8.

Usage (from the repository root):
    python software/pixelrnn/reference/export.py --upstream /tmp/PixelRNN-upstream --out build/pixelrnn
Generated artifacts live under build/, never in the source tree.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import torch
from reference import frame, classify

REVISION = 'de43ac024fd55f4d443c9635bb37efca60a3a120'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('build/pixelrnn'))
    args = p.parse_args()
    assert subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip() == REVISION
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/pixelrnn-matplotlib')
    sys.path.insert(0, str(args.upstream))
    from model_utils import cnn, rnn, model_archs
    from training_utils.quantization import tanh_mx
    cfg_path = args.upstream/'configs/Lips/1cnnPixelRNN/test_lips.json'
    checkpoint = args.upstream/'pretrained/lips_no_noise.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == '21d35cd5d691e22a02d839c2d363ae4e894959f7e064baf7c99a014ef4aaa5d1'
    cfg = json.loads(cfg_path.read_text())
    shutil.copyfile(checkpoint, args.out/'lips_no_noise.pt')
    shutil.copyfile(cfg_path, args.out/'upstream_config.json')
    cp = dict(cfg['model']['cnn_params'], cnn_method='tanh_mx', final_conv_method='tanh_mx')
    rp = dict(cfg['model']['rnn_params'], method='tanh_mx')
    cm = cnn.CNN_k5_single_layer_relu_mp_thresh_quantized(cp, tanh_mx, tanh_mx, 1)
    rm = rnn.rnn_1_qt(rp, tanh_mx, tanh_mx, tanh_mx, 1)
    model = model_archs.CNN_RNN_linear(cm, cp, rm, rp, tanh_mx, 4, max_pool=1)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    torch.set_num_threads(1)
    keys = ['cnn_model.conv1.weight'] + ['rnn_model.'+n+'.weight' for n in ('ConvGates_i','ConvGates_h','Conv_out_i','Conv_out_h')]
    weights = np.concatenate([np.sign(state[k].numpy()).reshape(-1,5,5) for k in keys]).astype(np.int8)
    assert weights.shape == (20,5,5) and np.all(np.abs(weights)==1)
    threshold = float(state['cnn_model.thresh1'].item())
    assert 0 < threshold < 1  # enables the documented exact pool optimization
    weights.tofile(args.out/'weights.i8')
    # Portable decoder bundle: seven scalars, 4x4096 weights, four biases.
    scalars = [state[k].item() for k in ('fin_conv.weight','fin_convpost.0.weight','fin_convpost.0.bias',
               'fin_convpost.0.running_mean','fin_convpost.0.running_var','thresh3','cnn_model.thresh1')]
    np.concatenate([np.array(scalars,np.float32),state['fc.weight'].numpy().ravel(),state['fc.bias'].numpy()]).astype('<f4').tofile(args.out/'decoder.f32')
    rng = np.random.default_rng(20260907)
    inputs = rng.standard_normal((3,16,64,64)).astype(np.float32)
    # Include signed-zero, both sign boundaries, virtual seams and external edges.
    inputs[1] = 0
    for t in range(16):
        inputs[1,t, t*4:(t+1)*4,:] = (-1)**t
        inputs[1,t,:, [0,15,16,31,32,47,48,63]] = (-1)**(t+1)
    inputs[1,0] = 0
    inputs[1,1] = np.nextafter(np.float32(0),np.float32(1))
    inputs[1,2] = -inputs[1,1]
    inputs[2] = inputs[0]  # A/B/A verifies reset and back-to-back sequences
    inputs.tofile(args.out/'inputs.f32')
    reports = []
    hashes = []
    checked = 0
    gate_zero = 0
    with torch.no_grad(), (args.out/'expected.i8').open('wb') as golden:
        for s, sequence in enumerate(inputs):
            h = None
            th = torch.ones((1,1,64,64))  # upstream hardcodes CUDA only for None initialization
            for t, x in enumerate(sequence):
                ref = frame(x,h,weights,threshold)
                tx = torch.from_numpy(x)[None,None]
                cx = cm(tx, store=0)  # disable upstream developer-only file writes
                th, output = rm(cx, th, store=0)
                upstream_conv = cm.conv1(torch.sign(tx))[0].numpy()
                upstream_pool = cm.conv1post(torch.from_numpy(upstream_conv)[None])[0].numpy()
                checks = {'conv':upstream_conv,'pool':upstream_pool,'mosaic':cx[0,0].numpy(),
                          'hidden':th[0,0].numpy(),'output':output[0,0].numpy()}
                for k,v in checks.items():
                    np.testing.assert_array_equal(ref[k],v,err_msg=f'{s}/{t}/{k}')
                    checked += v.size
                gate_zero += int(np.count_nonzero(ref['ft']==0))
                # Match C++ diagnostic stream: 16 convolutions, mosaic, fi, ft,
                # oi, output, gate negative bit, hidden. All in logical order.
                for k in ('conv','mosaic','fi','ft','oi','output','gate','hidden'):
                    ref[k].astype(np.int8).tofile(golden)
                h = ref['hidden']
            logits = model(output, linear_only=True)[0].numpy()
            np.testing.assert_allclose(classify(ref['output'],state), logits,atol=2e-5,rtol=2e-5)
            hashes.append(hashlib.sha256(ref['output'].astype(np.int8).tobytes()).hexdigest())
            reports.append(dict(sequence=s,logits=logits.tolist(),execution_proof_class=int(logits.argmax())))
    assert hashes[0] == hashes[2]
    report = dict(upstream_revision=REVISION,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  config_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),threshold=threshold,
                  strict_checkpoint_load=True,sequences=3,frames=48,upstream_exact_values=checked,
                  gate_zero_boundaries=gate_zero,output_sha256=hashes,outputs=reports,
                  evaluation='synthetic execution proof; no held-out task accuracy',
                  upstream_cpu_adaptation='explicit +1 initial hidden tensor; store=0 suppresses debug writes')
    (args.out/'reference_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
