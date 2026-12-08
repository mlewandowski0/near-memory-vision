#!/usr/bin/env python3
"""Turn one page of the built site into a single self-contained HTML file.

Run `make docs` first. The script reads the built page (default build/docs-site/index.html), inlines
its local stylesheets, scripts, images and videos as data URIs, and writes one file that can be sent by
email or opened offline. Videos are re-encoded smaller (needs ffmpeg) and posters become JPEG (needs
Pillow), so the overview page fits under a 25 MB attachment limit.

Links to other pages of the site cannot work in a single file. By default they become plain text with
a tooltip; pass --link-base URL to point them at a hosted copy of the site instead (for example the
GitHub Pages address once it exists).

    python3 tools/docs/single_page.py                       # build/docs-single/cereals.html
    python3 tools/docs/single_page.py --link-base https://example.github.io/cereals/
    python3 tools/docs/single_page.py --ffmpeg /path/to/ffmpeg --crf 32 --max-width 960
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import mimetypes
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Hidden in the single file: site navigation and search need the rest of the site.
SINGLE_FILE_CSS = """
.md-search, label[for="__search"], .md-tabs, .md-footer { display: none !important; }
a.ll-offsite { color: inherit; text-decoration: underline dotted; cursor: help; }
"""


def data_uri(payload: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def is_local(ref: str) -> bool:
    return not re.match(r"^([a-z][a-z0-9+.-]*:|//|#)", ref, re.I)


class Inliner:
    def __init__(self, site: Path, page: Path, args: argparse.Namespace):
        self.site = site
        self.page_dir = page.parent
        self.args = args
        self.cache = Path(args.cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.report: list[tuple[str, int, int]] = []

    def resolve(self, ref: str, base: Path | None = None) -> Path:
        path = ((base or self.page_dir) / ref.split("#")[0].split("?")[0]).resolve()
        if not path.is_file():
            raise SystemExit(f"missing local resource: {ref} ({path})")
        return path

    # Media ---------------------------------------------------------------------------------------

    def video(self, path: Path) -> str:
        raw = path.read_bytes()
        key = hashlib.sha256(raw + f"{self.args.crf}/{self.args.max_width}".encode()).hexdigest()[:16]
        out = self.cache / f"{path.stem}.{key}.mp4"
        if not out.exists():
            cmd = [self.args.ffmpeg, "-loglevel", "error", "-y", "-i", str(path),
                   "-vf", f"scale='min({self.args.max_width},iw)':-2",
                   "-c:v", "libx264", "-preset", "slow", "-crf", str(self.args.crf),
                   "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(out)]
            subprocess.run(cmd, check=True)
        small = out.read_bytes()
        if len(small) >= len(raw):
            small = raw
        self.report.append((path.name, len(raw), len(small)))
        return data_uri(small, "video/mp4")

    def image(self, path: Path) -> str:
        raw = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if mime == "image/png" and path.stem.endswith("_poster"):
            from PIL import Image
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if img.width > self.args.max_width:
                img = img.resize((self.args.max_width,
                                  round(img.height * self.args.max_width / img.width)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=82, optimize=True)
            if buf.tell() < len(raw):
                self.report.append((path.name, len(raw), buf.tell()))
                return data_uri(buf.getvalue(), "image/jpeg")
        self.report.append((path.name, len(raw), len(raw)))
        return data_uri(raw, mime)

    def media(self, ref: str) -> str:
        path = self.resolve(ref)
        return self.video(path) if path.suffix.lower() in {".mp4", ".webm"} else self.image(path)

    # Text resources ------------------------------------------------------------------------------

    def css(self, path: Path) -> str:
        text = path.read_text(encoding="utf-8")

        def url(m: re.Match) -> str:
            ref = m.group(2)
            if not is_local(ref):
                return m.group(0)
            return f"url({self.image(self.resolve(ref, path.parent))})"

        return re.sub(r"url\((['\"]?)([^'\")]+)\1\)", url, text)

    # Page ----------------------------------------------------------------------------------------

    def run(self, text: str) -> str:
        def stylesheet(m: re.Match) -> str:
            href = re.search(r'href="([^"]+)"', m.group(0)).group(1)
            if not is_local(href):
                return m.group(0)
            return f"<style>\n{self.css(self.resolve(href))}\n</style>"

        text = re.sub(r'<link rel="stylesheet" href="[^"]+"[^>]*>', stylesheet, text)

        def icon(m: re.Match) -> str:
            return f'<link rel="icon" href="{self.image(self.resolve(m.group(1)))}">'

        text = re.sub(r'<link rel="icon" href="([^"]+)">', icon, text)
        text = re.sub(r'<link rel="(next|prev)" href="[^"]+">\s*', "", text)

        def script(m: re.Match) -> str:
            src = m.group(1)
            if "mathjax" in src.lower() and not self.args.keep_mathjax:
                return ""
            if not is_local(src):
                return m.group(0)
            body = self.resolve(src).read_text(encoding="utf-8").replace("</script", "<\\/script")
            return f"<script>\n{body}\n</script>"

        text = re.sub(r'<script src="([^"]+)"></script>', script, text)

        def attr(m: re.Match) -> str:
            name, ref = m.group(1), m.group(2)
            if not is_local(ref):
                return m.group(0)
            return f'{name}="{self.media(html.unescape(ref))}"'

        text = re.sub(r'\b(src|poster)="([^"]+)"', attr, text)

        def link(m: re.Match) -> str:
            ref = html.unescape(m.group(2))
            if not is_local(ref):
                return m.group(0)
            target = ref.split("#")[0]
            if target in ("", "index.html"):
                return f'{m.group(1)}"#{ref.partition("#")[2]}"' if "#" in ref else f'{m.group(1)}"#"'
            if self.args.link_base:
                ref = re.sub(r"\.md(#|$)", r".html\1", ref)
                return f'{m.group(1)}"{self.args.link_base.rstrip("/")}/{ref}"'
            note = "Part of the full documentation site, not included in this file"
            return f'{m.group(1)}"#" class="ll-offsite" title="{note}" onclick="return false"'

        text = re.sub(r'(<a\b[^>]*?\bhref=)"([^"]*)"', link, text)
        text = text.replace("</head>", f"<style>{SINGLE_FILE_CSS}</style>\n</head>", 1)
        return text


def find_ffmpeg(explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in (shutil.which("ffmpeg"), REPO_ROOT / "build/presentation-tools/bin/ffmpeg"):
        if candidate and Path(candidate).exists():
            return str(candidate)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found: install it, or pass --ffmpeg PATH (or --no-video-recode)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default=str(REPO_ROOT / "build/docs-site"))
    ap.add_argument("--page", default="index.html", help="page inside the built site")
    ap.add_argument("--out", default=str(REPO_ROOT / "build/docs-single/cereals.html"))
    ap.add_argument("--link-base", default="", help="URL of a hosted site for links to other pages")
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--crf", type=int, default=30, help="x264 quality; higher is smaller")
    ap.add_argument("--max-width", type=int, default=1280, help="largest video and poster width")
    ap.add_argument("--no-video-recode", action="store_true", help="embed the original videos")
    ap.add_argument("--keep-mathjax", action="store_true", help="keep the MathJax CDN script")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "cereals-single-cache"))
    args = ap.parse_args()

    site = Path(args.site).resolve()
    page = site / args.page
    if not page.is_file():
        raise SystemExit(f"{page} not found; run `make docs` first")
    if not args.no_video_recode:
        args.ffmpeg = find_ffmpeg(args.ffmpeg)

    inliner = Inliner(site, page, args)
    if args.no_video_recode:
        inliner.video = lambda p: data_uri(p.read_bytes(), "video/mp4")  # type: ignore[method-assign]
    out_text = inliner.run(page.read_text(encoding="utf-8"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(out_text, encoding="utf-8")
    for name, before, after in inliner.report:
        if after != before:
            print(f"  {name:45s} {before / 1e6:6.2f} MB -> {after / 1e6:6.2f} MB")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
