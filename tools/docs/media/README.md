# Documentation media generators

Scripts that render the workload videos and figures of the documentation site from board captures and
references. They read inputs from `build/` (board runs, references, datasets), which are not part of the
repository, and check hashes where the source run recorded them.

| Script | Produces |
|---|---|
| `pyrlk_flow_video.py` | `docs/assets/workloads/pyrlk_flow.mp4`: the board's flow fields of the 7 October 2026 run |
| `gbp_dff_video.py` | `docs/assets/workloads/gbp-dff_depth_from_focus.mp4`: the focus stage and the S8 queue-mode board output of 3 October 2026 |
| `fvit_pipeline_figure.py` | `docs/assets/workloads/fvit_pipeline.png`: tokens, placement, the board latent and the decoded mask |
| `manim_sequence.py` | `docs/assets/workloads/fvit_pass.mp4`: the fViT video of Figure 16, joined from the scenes in `docs/animations/fvit_scenes.py`, `fvit_attention_concept.py` and `fvit_video_scenes.py` (poster: `FvitPoster` in the last) |

The architecture animations are Manim scenes in `docs/animations/`.

Render Manim scenes with `manim_render.py` (one scene) or `manim_sequence.py` (several, joined), not with plain
`manim`. Manim encodes every `play()`/`wait()` as its own file and only joins them, so fine detail flashes at every
transition. Both scripts write PNG frames, encode once with key frames only on blank frames, and report one-frame
pops and the encoding error in `<out>.check.txt`. The fViT video, at the site's crf 24:

```bash
FVIT_MODEL=build/baselines/fvit-model FVIT_ATTN=build/stt-attention-video/dump/attn.bin \
FVIT_LATENT=<board run>/setup-latent.i16 \
python tools/docs/media/manim_sequence.py --out build/fvit-video/fvit_pass.mp4 --crf 24 \
  docs/animations/fvit_video_scenes.py:PartCard1 docs/animations/fvit_scenes.py:FvitTokens \
  docs/animations/fvit_video_scenes.py:PartCard2 docs/animations/fvit_video_scenes.py:FvitLinear \
  docs/animations/fvit_video_scenes.py:FvitAttentionInVideo docs/animations/fvit_video_scenes.py:PartCard3 \
  docs/animations/fvit_video_scenes.py:FvitWholePass
```

`FVIT_ATTN` is written by `docs/animations/dump_attn.cpp` (build command in its header); `FVIT_LATENT` is the
`setup-latent.i16` of the KV260 run of 5 October 2026 (sha256 `d7425484…`, checked by the scene).
