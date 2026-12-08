#!/usr/bin/env python3
"""Build the Cereals explainer page: research/presentations/cereals_explainer/ -> build/explainer/.

The source page writes numbers as {{n:alias}} (the display string) or {{v:alias}} (the raw value), with
aliases from docs/data/numbers.json, so the explainer and the documentation site quote the same evidence.
{{json:edges}} embeds the edge-filter kernel, verified in the Python simulator (edges_reference.json), which the
page's mini-Cereals checks itself against; {{json:lips}} a 16 x 16 lip frame for the camera animation (lips16.json);
{{json:drone}} the DIP drone loop's frame numbers and feature positions (drone.json, written with the sprite
docs/assets/workloads/dip_drone_loop.webp by tools/docs/make_dip_drone_loop.py). Media referenced as media/<name> are
copied next to it; in the site's widgets, a data-media="media/<name>" attribute becomes "@<path under docs/>", which the
page script resolves against its own URL.

    python3 tools/docs/build_explainer.py

It also writes the explainer's interactive pieces for the documentation site, so both stay identical:
docs/includes/widgets/<name>.html (blocks marked <!-- widget:name --> in the source, included in pages with
--8<--), docs/js/cereals-widgets.js (the page script) and docs/cereals-widgets.css (the styles between the
"widgets" markers, scoped to .lw so that they do not touch the Material theme).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research/presentations/cereals_explainer"
OUT = ROOT / "build/explainer"
DESIGN = ROOT / "docs/assets/design"
WORK = ROOT / "docs/assets/workloads"

MEDIA = {
    "sram_macro.mp4": DESIGN / "sram_macro.mp4",
    "sram_macro_poster.png": DESIGN / "sram_macro_poster.png",
    "patch_structure.mp4": DESIGN / "patch_structure.mp4",
    "patch_structure_poster.png": DESIGN / "patch_structure_poster.png",
    "type2_patch.mp4": DESIGN / "type2_patch.mp4",
    "type2_patch_poster.png": DESIGN / "type2_patch_poster.png",
    "news_reduce_broadcast.mp4": DESIGN / "news_reduce_broadcast.mp4",
    "news_reduce_broadcast_poster.png": DESIGN / "news_reduce_broadcast_poster.png",
    "virtual_patching.mp4": DESIGN / "virtual_patching.mp4",
    "virtual_patching_poster.png": DESIGN / "virtual_patching_poster.png",
    "dip_flight.mp4": WORK / "dip_flight.mp4",
    "dip_flight_poster.png": WORK / "dip_flight_poster.png",
    "pixelrnn_latent.mp4": WORK / "pixelrnn_latent.mp4",
    "pixelrnn_latent_poster.png": WORK / "pixelrnn_latent_poster.png",
    "gbp_dff.mp4": WORK / "gbp-dff_depth_from_focus.mp4",
    "gbp_dff_poster.png": WORK / "gbp-dff_depth_from_focus_poster.png",
    "pyrlk_flow.mp4": WORK / "pyrlk_flow.mp4",
    "pyrlk_flow_poster.png": WORK / "pyrlk_flow_poster.png",
    "fvit_pipeline.png": WORK / "fvit_pipeline.png",
    "dip_drone_loop.webp": WORK / "dip_drone_loop.webp",
}


def main() -> int:
    numbers = json.loads((ROOT / "docs/data/numbers.json").read_text())["numbers"]
    edges = json.loads((SRC / "edges_reference.json").read_text())
    edges.pop("listing", None)
    text = (SRC / "explainer.src.html").read_text()

    missing: list[str] = []

    def number(m: re.Match) -> str:
        kind, alias = m.group(1), m.group(2)
        if kind == "json":
            path = SRC / f"{alias}16.json" if (SRC / f"{alias}16.json").exists() else SRC / f"{alias}.json"
            data = edges if alias == "edges" else json.loads(path.read_text())
            return json.dumps(data, separators=(",", ":"))
        entry = numbers.get(alias)
        if entry is None:
            missing.append(alias)
            return "??"
        return entry["display"] if kind == "n" else repr(entry["value"])

    html = re.sub(r"\{\{(n|v|json):([\w.]+)\}\}", number, text)
    if missing:
        print("unknown numbers: " + ", ".join(sorted(set(missing))))
        return 1
    used = set(re.findall(r'media/([\w.\-]+)', html))
    unknown = sorted(used - set(MEDIA))
    if unknown:
        print("media not in the build list: " + ", ".join(unknown))
        return 1

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "media").mkdir(parents=True)
    (OUT / "index.html").write_text(html)
    size = len(html.encode())
    for name in sorted(used):
        shutil.copy2(MEDIA[name], OUT / "media" / name)
        size += (OUT / "media" / name).stat().st_size
    print(f"wrote {OUT.relative_to(ROOT)}/index.html with {len(used)} media files, {size / 1e6:.1f} MB in all")
    write_docs_widgets(html)
    return 0


TOKENS = (":root { --blue: #2266B0; --orange: #C8641E; --teal: #14907A; --purple: #7A4FA0; --rule: #DCE1E8; "
          "--panel: #F3F5F8; --fg: #1D232D; --muted: #5B6576; --mono: 'IBM Plex Mono', Menlo, monospace; "
          "--sans: 'IBM Plex Sans', Arial, sans-serif; --measure: 44rem; }\n")


def scope_css(css: str) -> str:
    """Prefix every selector of a flat stylesheet (no @-rules) with .lw."""
    out = []
    for block in css.split("}"):
        if "{" not in block:
            continue
        selectors, body = block.split("{", 1)
        selectors = re.sub(r"/\*.*?\*/", "", selectors, flags=re.S).strip()
        if not selectors:
            continue
        scoped = ", ".join(f".lw {sel.strip()}" for sel in selectors.split(","))
        out.append(f"{scoped} {{{body}}}")
    return "\n".join(out) + "\n"


def write_docs_widgets(html: str) -> None:
    docs = ROOT / "docs"
    css = html.split("<style>", 1)[1].split("</style>", 1)[0]
    widget_css = css.split("/* widgets:", 1)[1].split("/* end widgets */", 1)[0]
    widget_css = widget_css.split("*/", 1)[1]
    extra = """
.lw .wide, .lw figure { max-width: none; margin: 1.4rem 0 1.8rem; text-align: left; }
.lw figcaption { color: var(--muted); font-size: 0.85em; line-height: 1.5; margin-top: 0.5rem; }
.lw .num { font-variant-numeric: tabular-nums; }
.lw h4 { margin: 0 0 0.4rem; font-size: 0.75rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
.lw .toy { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 1.4rem; align-items: start; }
@media (max-width: 62rem) { .lw .mini { grid-template-columns: 1fr; } }
@media (max-width: 40rem) { .lw .toy { grid-template-columns: 1fr; } }
"""
    (docs / "cereals-widgets.css").write_text(
        "/* Generated by tools/docs/build_explainer.py from the explainer source. Do not edit. */\n"
        + TOKENS + scope_css(widget_css) + extra)
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    (docs / "js" / "cereals-widgets.js").write_text(
        "// Generated by tools/docs/build_explainer.py from the explainer source. Do not edit.\n" + script)
    target = docs / "includes" / "widgets"
    target.mkdir(parents=True, exist_ok=True)
    for name, body in re.findall(r"<!-- widget:([\w-]+) -->\n(.*?)\n<!-- /widget -->", html, re.S):
        body = "\n".join(line for line in body.splitlines() if line.strip())
        body = re.sub(r'data-media="media/([\w.\-]+)"',
                      lambda m: f'data-media="@{MEDIA[m.group(1)].relative_to(docs).as_posix()}"', body)
        (target / f"{name}.html").write_text(f'<div class="lw">\n{body}\n</div>\n')
    print(f"wrote docs widgets: {', '.join(sorted(p.stem for p in target.glob('*.html')))}")


if __name__ == "__main__":
    sys.exit(main())
