# Writing the Cereals documentation

The site is MkDocs Material (`mkdocs.yml`, sources in `docs/`). Build it with `make docs`, which
runs `mkdocs build --strict`: any warning, such as a broken link or an unknown number, fails the
build. Preview with `.venv/bin/python -m mkdocs serve`.

## Names

The architecture is **Cereals**; CEREALS is its code name. Prose, titles and captions say
Cereals. Code identifiers keep their names (`cereals` Python package, `CEREALS_*` defines,
`/dev/cereals`, RTL modules); when one appears, write it as code.

## Macros (tools/docs/mkdocs_hooks.py)

| Write | Renders |
|---|---|
| `{{ num("dip.array_ms") }}` | a number from `docs/data/numbers.json`, with its provenance as a tooltip |
| `[@Bose_2025_CVPR]`, `[@a; @b]` | an author–year citation linked to the references page |
| `{{ video("patch_structure") }}` | an inline video with poster, caption and chapter buttons (`docs/data/media*.json`) |
| `{{ widget("budget") }}` | an interactive widget from `docs/js/cereals.js` (`budget`, `bitplanes`) |
| `{{ badge("measured") }}` | an evidence badge: `measured`, `model`, `rtl`, `asic`, `derived`, `cited`, `concept`, `sim` |
| `[text](../../hardware/rtl/patch_2b.sv)` | a link to the file on GitHub, for any target outside `docs/` |

Static memory maps use raw HTML that the page script draws:

```html
<div class="ll-memmap" data-total="1024" data-repeat="9"
     data-segments='[["image", 8], ["descriptor", 8]]'></div>
```

## Numbers

Never type a measured or modelled result by hand. Add an alias to `tools/docs/export_numbers.py`
(it reads `results/paper_numbers.json`), run it, and use `{{ num(...) }}`. Published results of
other systems (for example SCAMP-7's 3,000 frames per second) are written in the text with a
citation and the `cited` badge. Keep the evidence kinds separate (see "How to read our numbers"):
a board measurement, a cycle-model count, an RTL simulation and a 45 nm estimate are different
things, and the page must say which one a number is.

The evaluated image is the 30 September 2026 release at 200 MHz. Do not quote numbers from the
September talk, `docs/current_results.md` or older reports; several programs have been rewritten
since then.

## Videos

Clips live in `docs/assets/design/` (architecture) or `docs/assets/workloads/` (workloads), H.264
with `+faststart`, ideally under 3 MB, each with a `_poster.png`. Register a clip in a
`docs/data/media*.json` file: `title`, `file`, `poster`, `duration` (seconds), `caption`,
`chapters` (`[{"t": seconds, "label": "..."}]`), `scene`/`source` and `facts` (what the clip shows
and where it was checked). Manim sources are in `docs/animations/` and
`research/presentations/cereals_talk_25min/manim_scenes.py`.

## Citations

Cite with `[@key]`, using keys from the paper's `preprint/refs.bib`, then run
`python3 tools/docs/export_references.py` to copy the cited entries into `docs/references.bib`.

## Page style

- Open each page with a two-sentence lead paragraph, marked `{: .lead }` on the line after it.
- Plain, direct sentences. Define a term the first time it appears, or link the glossary.
- Use `!!! success "What we found"`, `!!! warning "Limitation"` and `!!! example "Try it"` notes sparingly;
  they render as a ruled paragraph, not a box.
- End with a short "Next" line linking onwards.
- Every figure gets a caption that says what to look at.
- Do not overstate: say what was measured, on what, and where the comparison is only indicative.

## The overview page (docs/index.md)

The home page is written as a short paper: a title block, an abstract, numbered sections and figures, numbered
citations and a bibliography. It uses the `paper.html` template (`overrides/`) and `docs/paper.css`. To edit it:

- Change the Markdown text directly. Section and figure numbers update themselves; add `{ .unnumbered }` after
  a heading to leave it unnumbered.
- Refer to a figure with `{{ fig("fig-mini") }}`, which renders as "Figure N" with the right number. Give a
  figure an `id` to make it referable; videos already have `video-NAME`, and the charts are `fig-area` and `fig-192`.
- Citations on this page become [1], [2], ... in order of first use, listed by the bibliography macro at the
  end. Add a new key to `docs/references.bib` with `python3 tools/docs/export_references.py`.
- A video is one line with the video macro. An image with a caption is
  `<figure markdown> ![alt](path) <figcaption>...</figcaption> </figure>`.
- The interactive figures (camera pipeline, PPA toy, mini-Cereals, the two charts) are the `--8<--` lines.
  Their code lives in `research/presentations/cereals_explainer/explainer.src.html`; after changing it, run
  `python3 tools/docs/build_explainer.py`, which regenerates `docs/includes/widgets/`,
  `docs/js/cereals-widgets.js` and `docs/cereals-widgets.css`.

## Publishing with GitHub Pages

`.github/workflows/docs.yml` builds the site with `mkdocs build --strict` and deploys it. It runs only when
started by hand (Actions > Documentation > Run workflow). Before the first run, set Settings > Pages > Source to
"GitHub Actions". Everything the build needs is in the repository: the generated numbers, references and
widgets are committed files, so the evidence store under `results/` is not needed on GitHub.

## Sharing one page as a single file

`python3 tools/docs/single_page.py` (after `make docs`) writes `build/docs-single/cereals.html`: the overview
page with its styles, scripts, widgets, images and videos inlined, about 11 MB, which opens offline and fits in
an email. Videos are re-encoded with ffmpeg (`--ffmpeg PATH` if it is not on the PATH). Links to other pages
become plain text unless `--link-base URL` points them at a hosted copy of the site.
