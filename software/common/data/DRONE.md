# Simulated drone sequence at 144, 180 and 240 pixels (DIP S10 and PyrLK inputs)

Moved on 25 October 2026 from `build/data/README.md` (the data directory itself stays in `build/data/`, which is not
tracked). The simulator moved from `tools/dip/drone_sim.py` to `software/common/data/drone_sim.py` and `flow_stats.py`
from `build/data/` to `software/common/data/flow_stats.py` (unchanged, sha256 `b336d16b…`). The only change to the
simulator is its repository-root line (`parents[2]` → `parents[3]`, for the default texture path); with
`DRONE_SIM_TEXTURES` set, as in the commands below, it behaves exactly as the hashed version. Its sha256 after the
move is `2ab7f6cd…` (`2ab7f6cdb6a1a3aff3f4185bffcefe47b4f2d8720590699d0649f23f91a244d5`).

Rendered 24 October 2026. The scene, trajectory, vehicle and shake are the same in all three
directories. Frame rate scales with N, so the image motion in pixels per frame is the same
(N / fps = 0.288 px·s). Each set spans the first second of the flight.

Directories below are `build/data/<dir>`.

| dir | N | render (2N) | fps | frames | shake frames | use |
|---|---|---|---|---|---|---|
| `drone_144/` | 144 | 288 | 500 | 500 | 300–374 | reproduction of `drone144` |
| `drone_180/` | 180 | 360 | 625 | 625 | 375–468 | PyrLK input |
| `drone_240/` | 240 | 480 | 2500/3 (833.33) | 834 | 500–624 | DIP S10 input |

## Files per directory

- `frames.u8`: F × N × N `uint8`, raw and row-major, with no header. This is the packing of
  `build/optical_flow/drone144/frames.u8` and the DIP example's `frames.u8` contract.
- `drone_truth.npz`: the simulator's exact ground truth, with the same keys as the original:
  `views`, `proj`, `depth` and `seg` (at N × N), `car_pos`, `car_id`, `fps`, `near`, `far` and
  `n`. `RenderTruth` in `tools/dip/gen_dip_data.py` reads it.
- `drone_truth_flowstats.csv`: the ground-truth forward flow (t → t+1) for every frame pair,
  in pixels. Columns: `t_s`, then the median, p95 and max over the valid pixels (seg ≥ 0),
  then the vehicle's median and the valid fraction. `flow_stats.py` writes it.
- `drone_preview.gif`: every fourth frame at 2N (180 and 240 only).
- `render.log`: the simulator's console output.

## Commands

Simulator: `tools/dip/drone_sim.py` at fork commit `c9d6ad36` (branch `cereals-v1`), sha256
`b5e16abe24c28ab3bc7f0c7a26e6bb880e6141abbfebe315a2f10aaec8ee5780` (now `software/common/data/drone_sim.py`, see
above). With the default options
the script behaves exactly like the original `bc69673c` version.

```bash
export DRONE_SIM_TEXTURES=<scratch>/tex/other-data-gray
SIM=software/common/data/drone_sim.py   # the renders used tools/dip/drone_sim.py, b5e16abe…
nice -n 10 python $SIM --out r144 --frames 500 --fps 500                       # original command
nice -n 10 python $SIM --out r180 --size 180 --frames 625 --fps 625    --shake-s 0.6 0.75 --gif
nice -n 10 python $SIM --out r240 --size 240 --frames 834 --fps 2500/3 --shake-s 0.6 0.75 --gif
python -c "import numpy as np,sys; np.load(sys.argv[1]).tofile(sys.argv[2])" rN/drone_frames.npy drone_N/frames.u8
python software/common/data/flow_stats.py r144/drone_truth.npz r180/drone_truth.npz r240/drone_truth.npz
```

At 144 / 500 fps, `--shake-s 0.6 0.75` gives frames and truth arrays identical to the default
frame-based window. With the window given in time, it no longer depends on the frame count.
At 180 the frame-based default would end the shake at frame 468 (0.7488 s) rather than 469.

Tools: Python 3.13.9 in a separate venv. The venv has pybullet 3.2.7, built from the sdist on
24 Oct 2026 (TinyRenderer software renderer, `p.DIRECT`), NumPy 2.5.4 and Pillow 13.0.0, on
Linux 7.0.0-38-generic. The original run recorded no versions.

## Textures

These come from the official Middlebury optical-flow site:
`https://vision.middlebury.edu/flow/data/comp/zip/other-gray-twoframes.zip`
(sha256 `c22dae548b52971bf20775a31016af0a6181b03a5b9f0c8e5e84112908e65d75`, 3,461,543 bytes).
Only `frame10.png` of the six sequences the script loads was extracted. That includes Venus
and Urban2, which are needed beyond the four named sequences.

| file (other-data-gray/) | role | sha256 |
|---|---|---|
| Grove2/frame10.png | ground | a67ae49599e45aad1c3db2e420b0539d8e1a268448ed12f5c2d52b8704e0d0f6 |
| Hydrangea/frame10.png | facade | 230cf1c58e030014bb50091eea747f0d0bec771d46d04bb39e53ea2c0bb99b7b |
| Dimetrodon/frame10.png | facade | 815a1b247e1a4367eafa82a4c5b5c9e8910d186f3070cbe9d85e8f121386ff33 |
| RubberWhale/frame10.png | facade | 2c496f217ebc17ac685ecdcf240e0f6f1185a576102c40bca6833c764424cf15 |
| Venus/frame10.png | facade | 9edff21ada351d25c8c8984ad1267457dbb3e5ff321c6f756478250fc11fa31c |
| Urban2/frame10.png | vehicle | 2c1fed76855a370f7382ec9cdf0cc5de3d8a50d557a84863414479e45e246883 |

## Reproduction of drone144

`drone_144/frames.u8` is byte-identical to
`massive-bowl-of-searials/build/optical_flow/drone144/frames.u8`. Both have sha256
`b476b290314f3edd704dc074a2d1dc6e11f1c185a4cddcefa6cefe220954e9c5`: across 500 frames, the
maximum absolute difference is 0 and 0 pixels differ.

## Outputs (sha256)

| file | sha256 |
|---|---|
| drone_144/frames.u8 | b476b290314f3edd704dc074a2d1dc6e11f1c185a4cddcefa6cefe220954e9c5 |
| drone_180/frames.u8 | 920ee7b01827c47033211d39ebc04bd75feb652bcccc35762f513e421ace2006 |
| drone_240/frames.u8 | 3da5dff7081a952bd765df304125884e9c3db21760dd57485b68a928adb97184 |
| drone_144/drone_truth.npz | 03236d842676071dbc0f1f573f00477163923b30c331e2855b9e7ae47a13cd73 |
| drone_180/drone_truth.npz | a9ed048220807d6718be0e0f0f300b9b818ab2d200a481fdb8e571d619d9a82b |
| drone_240/drone_truth.npz | f4e8ad499e1d488aa76b2cdc2aa3bba065ed298cf7b22c6695b4647976a266c5 |
| drone_144/drone_truth_flowstats.csv | e1f7e81ccbfad7ca14dce0ae0cc379a74038995987cabfdeae9cbb813071630b |
| drone_180/drone_truth_flowstats.csv | 2dacd7a54eff4960caa9937807ba91986527e4d6337af2f0c9fecf89d267004f |
| drone_240/drone_truth_flowstats.csv | 0c428b7bc12a90cd9695db39096aca6cf1443918eb2536ac2de403b8379637ca |
| flow_stats.py | b336d16b1a0df55e6f03656d6068f2bbd0315a54ebbe9d6f5de4c7df0af197f0 |

The `.npz` hashes cover the zip container. The arrays inside are what matters for
reproduction.

## Ground-truth motion, pixels per frame pair

The table summarises the per-pair statistics over the valid pixels. "Median" is the median over
pairs of the per-pair median, and "p95" is the median over pairs of the per-pair p95.

| set | pairs | median | p95 | median, shake | p95, shake | max p95 * | max * | vehicle max * |
|---|---|---|---|---|---|---|---|---|
| 144 @ 500 | 499 | 0.1345 | 0.2145 | 0.480 | 0.697 | 1.110 | 1.332 | 0.910 |
| 180 @ 625 | 624 | 0.1344 | 0.2146 | 0.486 | 0.691 | 1.116 | 1.347 | 0.908 |
| 240 @ 833 | 833 | 0.1344 | 0.2145 | 0.486 | 0.700 | 1.116 | 1.349 | 0.911 |

\* These columns exclude the two pairs that cross the shake window's edges.

**Shake edges do not scale.** The shake in `camera_pose` is switched on and off as a step. At
its first and last frame the sinusoidal offset is not zero, so the camera jumps by a fixed angle
between two consecutive frames. Because the jump is a fixed angle, its size in pixels grows with
N. That breaks the "same pixels per frame" property for exactly those two pairs:

| set | pairs | p95 at the two edges | max at the two edges |
|---|---|---|---|
| 144 | 299→300, 374→375 | 1.59, 2.02 | 1.90, 2.27 |
| 180 | 374→375, 468→469 | 2.00, 2.52 | 2.39, 2.86 |
| 240 | 499→500, 624→625 | 2.68, 3.28 | 3.19, 3.78 |

The other pairs agree across sizes within resampling and sampling-time noise. Keeping the scene
and the motion identical in time means keeping these steps.
