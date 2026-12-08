# DIP references

What every DIP implementation is checked against. The arithmetic is integer throughout, so every check is bit for
bit: on every frame, the feature plane and the descriptor at every feature.

| File | What it is | Used by |
|---|---|---|
| [`reference.py`](reference.py) | **Read first.** The independent NumPy specification of the tracker. Its docstring states one frame step by step. `Config` / `PRESETS` hold setting S10 (the default) and the other settings of the official-diff study. `synth` writes a synthetic clip (seed 2026); `expect` writes a clip's feature and descriptor planes (`<stem>.u8`, `<stem>-descriptors.u8`) and its canonical SHA-256; `check` compares a run's planes with an expectation | the expectation of every platform: `make check` of the Cereals program, and the A53 bundles (their per-frame digests and full planes, made by `../../common/a53_harness/cereals_v1.py bundles`) |
| [`reference.hpp`](reference.hpp) | An independent C++ form (`descriptor_in_pixel::ref`), written from `reference.py` alone. It uses scalar loops over whole planes and shares no code with the Cereals kernels, the driver or the A53 tracker. It also holds the dependency-free SHA-256 used for the canonical hash | the Cereals program, which checks every frame of every run against it after the clip (`REFERENCE PASS`) and writes `--ref-hashes` for the board's timing windows; the A53 app, in lock step with `CEREALS_DIP_CPPREF=1`; the A53 harness's `sha256_hex` |

**Canonical hash.** For each frame, hash the n² feature bytes, then the n² descriptors with every feature-free cell
set to zero. The SHA-256 of a clip runs over all its frames. On the measured input (`build/data/drone_240`, 834
frames) it is `82073c005e91822e047e08f554e20f4a5bef1889ddc5f382e8864ac5dfa7f1f7`, and the Cereals host simulator,
the KV260 array and the A53 all produce it.

The two references were written separately. They agree on every frame of every clip checked against both:
the drone clips at 240, 180 and 144, and the synthetic clips at 240, 180 and 144.

```bash
P=.venv/bin/python; R=software/dip/reference
$P $R/reference.py synth build/descriptor_in_pixel/test/clip240.u8 --n 240 --frames 60
$P $R/reference.py expect build/data/drone_240/frames.u8 240 834 build/descriptor_in_pixel/test/exp_drone240 --setting s10
$P $R/reference.py check <app_stem> build/descriptor_in_pixel/test/exp_drone240 240 834
```

The drone clips come from `../../common/data/drone_sim.py` ([`DRONE.md`](../../common/data/DRONE.md)). Their hashes,
and those of the synthetic clips, are in [`../../common/data/README.md`](../../common/data/README.md).
