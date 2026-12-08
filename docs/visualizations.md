# Media gallery

Every animation and workload video on this site, with the facts it shows and the source that produces it. The architecture animations were checked against the RTL and the production kernels they depict.
{: .lead }

The animations are written with [Manim](https://www.manim.community/) in the visual language of the
September 2026 talk: a patch frame, a memory block drawn as rows × 36 columns, and a 6 × 6 SIMD core.
Their sources are `research/presentations/cereals_talk_25min/manim_scenes.py`,
`research/presentations/patch_news_note/news_patch_scenes.py` and `docs/animations/`. To re-render one,
for example:

```bash
.venv/bin/manim -qh --fps 30 --media_dir build/docs-animations \
    research/presentations/cereals_talk_25min/manim_scenes.py PatchStructure
```

then re-encode it for the web (`ffmpeg … -c:v libx264 -pix_fmt yuv420p -movflags +faststart`), write a
poster frame next to it, and register it in `docs/data/media*.json`
([writing the docs](https://github.com/mlewandowski0/near-memory-vision/blob/main/tools/docs/README.md)).
A clip is only added once the facts it shows have been checked against the source of truth: the RTL,
the production kernel, or the measured campaign.

{{ media_gallery() }}
