#!/usr/bin/env python3
"""Prepare the TULIPS1 evaluation bundle (build/pixelrnn-evaluation) and audit a backend's latents and predictions.

prepare: the authors' ten released binary sequences and the 96 raw TULIPS1 videos (upstream test transform and
         sampling), inputs.f32; reference.py checked against the upstream PyTorch classes on every frame; the frame-15
         outputs (expected_final.i8, 106 x 64 x 64 int8) and evaluation_manifest.json. Needs the upstream checkout,
         the TULIPS1 archive and PyTorch (EVALUATION.md in examples/pixelrnn/ has the provenance).
report:  audits the latents and predictions a backend wrote (the 7 September 48 x 48 board run's format).

The released ten-sequence input replay and reconstructed 96-video corpus are
reported separately. Neither is silently presented as the original benchmark.
Usage (from the repository root): python software/pixelrnn/reference/evaluate.py prepare|report [options]
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image

from export import REVISION
from reference import frame, classify

ARCHIVE_SHA = 'bca7c2af1db64222bbb64a8818ee2eb85ab07b9f561b39141c16464e9fc976b8'
CHECKPOINT_SHA = '21d35cd5d691e22a02d839c2d363ae4e894959f7e064baf7c99a014ef4aaa5d1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bitmap(path):
    a = np.array(Image.open(path).convert('RGB'))
    assert np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])
    return a[..., 0]


def prepare(args):
    import torch
    import torchvision
    from matplotlib import colormaps, colors
    from torchvision import transforms
    assert subprocess.check_output(['git', '-C', str(args.upstream), 'rev-parse', 'HEAD'], text=True).strip() == REVISION
    assert sha(args.archive) == ARCHIVE_SHA
    assert sha(args.bundle / 'lips_no_noise.pt') == CHECKPOINT_SHA
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/pixelrnn-matplotlib')
    sys.path.insert(0, str(args.upstream))
    from model_utils import cnn, rnn, model_archs
    from training_utils.quantization import tanh_mx
    torch.set_num_threads(1)
    cfg = json.loads((args.bundle / 'upstream_config.json').read_text())
    cp = dict(cfg['model']['cnn_params'], cnn_method='tanh_mx', final_conv_method='tanh_mx')
    rp = dict(cfg['model']['rnn_params'], method='tanh_mx')
    cm = cnn.CNN_k5_single_layer_relu_mp_thresh_quantized(cp, tanh_mx, tanh_mx, 1)
    rm = rnn.rnn_1_qt(rp, tanh_mx, tanh_mx, tanh_mx, 1)
    model = model_archs.CNN_RNN_linear(cm, cp, rm, rp, tanh_mx, 4, max_pool=1)
    state = torch.load(args.bundle / 'lips_no_noise.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    weights = np.fromfile(args.bundle / 'weights.i8', np.int8).reshape(20, 5, 5)
    keys = ['cnn_model.conv1.weight'] + ['rnn_model.' + n + '.weight' for n in
             ('ConvGates_i', 'ConvGates_h', 'Conv_out_i', 'Conv_out_h')]
    np.testing.assert_array_equal(weights, np.concatenate([
        np.sign(state[k].numpy()).reshape(-1, 5, 5) for k in keys]))
    threshold = state['cnn_model.thresh1'].item()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ('weights.i8', 'decoder.f32', 'lips_no_noise.pt', 'upstream_config.json'):
        shutil.copyfile(args.bundle / name, args.out / name)

    # Exact binary inputs avoid any guess about the authors' JPEG conversion.
    sequences, records = [], []
    released = args.upstream / 'intermediates/lip10'
    for digit in range(1, 5):
        for video in sorted((released / str(digit)).iterdir()):
            images, sources = [], []
            for t in range(16):
                p = video / str(t) / '0_binarized_x.BMP'
                a = bitmap(p)
                assert a.shape == (64, 64) and set(np.unique(a)) <= {0, 255}
                images.append((a.astype(np.float32) / 255) * 2 - 1)
                sources.append(dict(path=str(p.relative_to(args.upstream)), sha256=sha(p)))
            sequences.append(np.stack(images))
            records.append(dict(group='released_inputs', video=f'{digit}/{video.name}',
                                label=digit-1, sources=sources))
    assert len(sequences) == 10

    # Freeze a direct lossless PGM->RGB conversion and the upstream test transform.
    # We do not invent the missing JPEG conversion, or select preprocessing by accuracy.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize([64, 64], interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    ])
    with zipfile.ZipFile(args.archive) as archive:
        videos = {}
        for name in archive.namelist():
            m = re.fullmatch(r'tulips1/RawData/tulips1.V/([A-Za-z]+)([1-4])([12])\.(\d+)', name)
            if m:
                subject, digit, take, _ = m.groups()
                videos.setdefault((int(digit), subject, take), []).append(name)
        assert len(videos) == 96
        for (digit, subject, take), names in sorted(videos.items()):
            names.sort()
            original_count = len(names)
            random.Random(2023).shuffle(names)
            if len(names) < 16:
                names += names[:16-len(names)]
            indices = np.linspace(0, len(names), 16, dtype=int, endpoint=False)
            indices += len(names) - 1 - indices[-1]
            names.sort()
            selected = [names[i] for i in indices]
            images = [transform(Image.open(io.BytesIO(archive.read(n))).convert('RGB'))[0].numpy()
                      for n in selected]
            sequences.append(np.stack(images))
            records.append(dict(group='raw_corpus', video=f'{digit}/{subject}{take}', label=digit-1,
                                original_frames=original_count, selected_archive_members=selected))
    np.stack(sequences).astype('<f4').tofile(args.out / 'inputs.f32')
    exact_values = 0
    archived_mosaic_values = archived_mosaic_mismatches = 0
    archived_recurrent_values = archived_recurrent_mismatches = 0
    with torch.no_grad(), (args.out / 'expected_final.i8').open('wb') as out:
        for s, (sequence, record) in enumerate(zip(sequences, records)):
            h, th = None, torch.ones((1, 1, 64, 64))
            for t, x in enumerate(sequence):
                ref = frame(x, h, weights, threshold)
                cx = cm(torch.from_numpy(x)[None, None], store=0)
                th, latent = rm(cx, th, store=0)
                for name, actual in [('mosaic', cx), ('hidden', th), ('output', latent)]:
                    np.testing.assert_array_equal(ref[name], actual[0, 0].numpy(),
                                                  err_msg=f'{s}/{t}/{name}')
                    exact_values += 4096
                if record['group'] == 'released_inputs':
                    p = released / record['video'] / str(t) / '3_thresholded_quantized.BMP'
                    archived = bitmap(p).astype(np.int16)
                    predicted = (ref['mosaic'].astype(np.int16) + 1) * 255 // 2
                    archived_mosaic_values += archived.size
                    archived_mosaic_mismatches += int(np.count_nonzero(archived != predicted))
                    # Reproduce the authors' BMP visualization, including its
                    # clipping. This does not replace the exact signed latent.
                    shown = np.vstack([(ref['hidden'].astype(np.int16)+1)*255//2,
                                       ref['output'].astype(np.int16)*10+127])
                    rendered = colormaps['gray'](colors.Normalize(0, 255)(shown), bytes=True)[..., 0]
                    archived_rnn = bitmap(released / record['video'] / str(t) / '6_ft_ot.BMP')
                    archived_recurrent_values += archived_rnn.size
                    archived_recurrent_mismatches += int(np.count_nonzero(archived_rnn != rendered))
                h = ref['hidden']
            output = ref['output'].astype(np.int8)
            output.tofile(out)
            logits = model(latent, linear_only=True)[0].numpy()
            np.testing.assert_allclose(classify(output, state), logits, atol=2e-5, rtol=2e-5)
            record.update(sequence=s, reference_logits=logits.tolist(),
                          reference_prediction=int(logits.argmax()),
                          latent_sha256=hashlib.sha256(output.tobytes()).hexdigest())
            print(f'{s+1}/{len(records)} {record["group"]} {record["video"]} '
                  f'label={record["label"]} prediction={record["reference_prediction"]}', flush=True)
    manifest = dict(upstream_revision=REVISION, checkpoint_sha256=CHECKPOINT_SHA,
                    archive_sha256=ARCHIVE_SHA, class_labels=['1', '2', '3', '4'],
                    class_mapping_evidence='upstream sorted category names; released lip10 directories 1..4',
                    preprocessing='Released: exact binary BMP decode. Raw: lossless PGM->RGB, upstream '
                    'Normalize/Grayscale/bilinear Resize64 with antialias=True; upstream validation '
                    'shuffle/duplicate/sort/linspace sampling with seed2023. No JPEG recompression.',
                    limitations='Raw corpus includes unknown training members. Released inputs come from '
                    'the test export path, but checkpoint-specific split provenance is not supplied.',
                    torch_version=torch.__version__, torchvision_version=torchvision.__version__,
                    upstream_exact_values=exact_values, archived_mosaic_values=archived_mosaic_values,
                    archived_mosaic_mismatches=archived_mosaic_mismatches, records=records)
    manifest.update(archived_recurrent_values=archived_recurrent_values,
                    archived_recurrent_mismatches=archived_recurrent_mismatches)
    manifest['files'] = {n: sha(args.out / n) for n in
                         ('inputs.f32', 'expected_final.i8', 'weights.i8', 'decoder.f32', 'lips_no_noise.pt')}
    (args.out / 'evaluation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('archived mosaic mismatches:', archived_mosaic_mismatches, '/', archived_mosaic_values)
    print('archived recurrent visualization mismatches:', archived_recurrent_mismatches,
          '/', archived_recurrent_values)


def report(args):
    manifest = json.loads((args.out / 'evaluation_manifest.json').read_text())
    for name, digest in manifest['files'].items():
        assert sha(args.out / name) == digest, name
    records = manifest['records']
    got = np.fromfile(args.results / 'outputs.i8', np.int8).reshape(len(records), 64, 64)
    expected = np.fromfile(args.out / 'expected_final.i8', np.int8).reshape(got.shape)
    np.testing.assert_array_equal(got, expected)
    with (args.results / 'sequences.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(records)
    logits = np.array([[float(r[f'logit{i}']) for i in range(4)] for r in rows])
    reference = np.array([r['reference_logits'] for r in records])
    np.testing.assert_allclose(logits, reference, atol=2e-5, rtol=2e-5)
    predictions = logits.argmax(axis=1)
    np.testing.assert_array_equal(predictions, [r['reference_prediction'] for r in records])
    groups = {}
    for group in ('released_inputs', 'raw_corpus'):
        selected = [i for i, r in enumerate(records) if r['group'] == group]
        confusion = np.zeros((4, 4), dtype=int)
        for i in selected:
            confusion[records[i]['label'], predictions[i]] += 1
        groups[group] = dict(sequences=len(selected), correct=int(np.trace(confusion)),
                             accuracy=float(np.trace(confusion)/len(selected)),
                             confusion_true_rows_predicted_columns=confusion.tolist())
    with (args.results / 'predictions.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['sequence', 'group', 'video', 'true_digit', 'predicted_digit', 'correct',
                         'latent_sha256', 'logit1', 'logit2', 'logit3', 'logit4'])
        for i, r in enumerate(records):
            assert int(rows[i]['sequence']) == i
            writer.writerow([i, r['group'], r['video'], r['label']+1, predictions[i]+1,
                             int(predictions[i] == r['label']), r['latent_sha256'], *logits[i]])
    metrics = json.loads((args.results / 'metrics.json').read_text())
    summary = dict(groups=groups, backend=metrics['backend'], exact_latent_values=int(got.size), latent_mismatches=0,
                   max_logit_absolute_error=float(np.max(np.abs(logits-reference))),
                   prediction_agreement=float(np.mean(predictions == reference.argmax(axis=1))),
                   classifier_location='host CPU (ARM on board); encoder runs on the stated backend',
                   limitations=manifest['limitations'],
                   archived_mosaic_mismatches=manifest['archived_mosaic_mismatches'],
                   archived_recurrent_mismatches=manifest['archived_recurrent_mismatches'],
                   artifacts={p.name: sha(p) for p in (args.results / 'outputs.i8',
                             args.results / 'sequences.csv', args.results / 'predictions.csv')})
    (args.results / 'accuracy.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'report'])
    p.add_argument('--upstream', type=Path, default=Path('/tmp/PixelRNN-upstream'))
    p.add_argument('--archive', type=Path, default=Path('/tmp/tulips1.zip'))
    p.add_argument('--bundle', type=Path, default=Path('build/pixelrnn-packed'))
    p.add_argument('--out', type=Path, default=Path('build/pixelrnn-evaluation'))
    p.add_argument('--results', type=Path, default=Path('build/pixelrnn-evaluation/board'))
    args = p.parse_args()
    (prepare if args.mode == 'prepare' else report)(args)


if __name__ == '__main__':
    main()
