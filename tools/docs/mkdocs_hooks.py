"""MkDocs hooks for the Cereals documentation site (registered under `hooks:` in mkdocs.yml).

Page Markdown may use these macros. Only these exact forms are expanded, and fenced code blocks are
left untouched:

    {{ num("dip.array_ms") }}     a number from docs/data/numbers.json; its provenance is the tooltip
    [@Bose_2025_CVPR]             author-year citation linked to the references page; [@a; @b] for several
    {{ video("patch_structure") }}  an inline video with poster, caption and chapters (docs/data/media*.json)
    {{ widget("budget") }}        a container that docs/js/cereals.js turns into an interactive widget
    {{ badge("measured") }}       an evidence badge (see BADGES)
    {{ references() }}            the bibliography, from docs/references.bib
    {{ media_gallery() }}         every registered clip with its facts and source
    {{ bibliography() }}          a numbered list of the works cited on this page; the page's citations then
                                  become numbers, [1], linked to it (used by the paper-style home page)

A Markdown link whose target lies outside docs/ (for example `../hardware/rtl/patch.sv`) is rewritten to
the file on GitHub under `extra.source_url`, so pages can point at source code. A missing target, unknown
number, citation key or video is logged as a warning, which fails `mkdocs build --strict`.
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
from pathlib import Path

log = logging.getLogger("mkdocs.hooks.cereals")


def _patch_pygments_filename() -> None:
    """pymdownx.highlight passes filename=None, which Pygments >= 2.20 rejects; superfences then drops the
    fence silently and the code block renders as a paragraph. Treat None as no filename."""
    try:
        from pygments.formatters.html import HtmlFormatter
    except ImportError:
        return
    original = HtmlFormatter.__init__
    if getattr(original, "_cereals_patched", False):
        return

    def __init__(self, **options):
        if options.get("filename") is None:
            options["filename"] = ""
        original(self, **options)

    __init__._cereals_patched = True
    HtmlFormatter.__init__ = __init__


_patch_pygments_filename()

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

BADGES = {
    "measured": ("Measured on the KV260", "measured"),
    "model": ("Cycle-level model", "model"),
    "rtl": ("RTL simulation", "rtl"),
    "asic": ("45 nm estimate", "asic"),
    "derived": ("Derived from measurements", "derived"),
    "cited": ("Published result", "cited"),
    "gpu": ("Measured on a Jetson by N. Fry, not re-measured here", "cited"),
    "concept": ("Conceptual", "concept"),
    "sim": ("Functional simulator", "sim"),
}

_FENCE = re.compile(r"^(```|~~~)")
_MACRO = re.compile(r"\{\{\s*(num|video|widget|badge|references|media_gallery|bibliography|fig)\(\s*(?:\"([^\"]*)\")?\s*\)\s*\}\}")
_CITE = re.compile(r"\[(@[\w:.\-]+(?:\s*;\s*@[\w:.\-]+)*)\](?!\()")
_LINK = re.compile(r"(?<!!)\[([^\]\n]+)\]\(([^)\s]+)(\s+\"[^\"]*\")?\)")

_numbers: dict | None = None
_media: dict | None = None
_bib: dict | None = None


# ----------------------------------------------------------------------------------------- data
def _load_numbers() -> dict:
    global _numbers
    if _numbers is None:
        _numbers = json.loads((DOCS / "data" / "numbers.json").read_text())
    return _numbers


def _load_media() -> dict:
    """Merge docs/data/media.json and any docs/data/media_*.json (one file per group of pages)."""
    global _media
    if _media is None:
        _media = {}
        for path in sorted((DOCS / "data").glob("media*.json")):
            for name, entry in json.loads(path.read_text()).items():
                if name in _media:
                    log.warning("video '%s' is defined twice (%s)", name, path.name)
                _media[name] = entry
    return _media


def _bib_clean(text: str) -> str:
    text = re.sub(r"\\[`'^\"~=.uvHc]\{?([A-Za-z])\}?", lambda m: _ACCENTS.get(m.group(0), m.group(1)), text)
    text = text.replace("\\&", "&").replace("~", " ").replace("---", "—").replace("--", "–")
    text = re.sub(r"\\(?:emph|textit|textbf|mathrm|text)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace("^2", "²").replace("\\mu", "µ"), text)
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    return re.sub(r"\s+", " ", text).strip()


_ACCENTS = {'\\"o': "ö", '\\"u': "ü", '\\"a': "ä", "\\'e": "é", "\\'a": "á", "\\'o": "ó", "\\`e": "è",
            "\\'i": "í", "\\c{c}": "ç", "\\~n": "ñ", '\\"{o}': "ö", '\\"{u}': "ü", '\\"{a}': "ä",
            "\\'{e}": "é", "\\'{a}": "á", "\\'{o}": "ó", "\\'{i}": "í", "\\v{c}": "č", "\\v{s}": "š"}


def parse_bib(text: str) -> dict[str, dict]:
    """Small BibTeX reader: enough for author, title, year, venue, URL and DOI."""
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        kind, key = m.group(1).lower(), m.group(2)
        if kind in ("comment", "string", "preamble"):
            continue
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[m.end():i - 1]
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*", body):
            j = f.end()
            if j < len(body) and body[j] == "{":
                d, k = 0, j
                while k < len(body):
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                    if d == 0:
                        break
                value = body[j + 1:k - 1]
            elif j < len(body) and body[j] == '"':
                k = body.index('"', j + 1)
                value = body[j + 1:k]
            else:
                value = re.match(r"[^,\s]*", body[j:]).group(0)
            fields.setdefault(f.group(1).lower(), value)
        entries[key] = {"type": kind, **fields}
    return entries


def _load_bib() -> dict:
    global _bib
    if _bib is None:
        path = DOCS / "references.bib"
        _bib = parse_bib(path.read_text()) if path.exists() else {}
    return _bib


def _surnames(entry: dict) -> list[str]:
    names = []
    for person in re.split(r"\s+and\s+", entry.get("author", entry.get("editor", ""))):
        person = person.strip()
        if not person:
            continue
        if person.lower() in ("others", "et al."):
            names.append("others")
            continue
        surname = person.split(",")[0] if "," in person else person.split()[-1]
        names.append(_bib_clean(surname))
    return names


def short_author(entry: dict) -> str:
    names = _surnames(entry)
    if not names:
        return _bib_clean(entry.get("organization", entry.get("title", "?")))[:40]
    if len(names) == 1:
        return names[0]
    if len(names) == 2 and names[1] != "others":
        return f"{names[0]} and {names[1]}"
    return f"{names[0]} et al."


def full_authors(entry: dict) -> str:
    people = []
    for person in re.split(r"\s+and\s+", entry.get("author", "")):
        person = _bib_clean(person)
        if not person:
            continue
        if person.lower() == "others":
            people.append("et al.")
        elif "," in person:
            last, first = [p.strip() for p in person.split(",", 1)]
            people.append(f"{first} {last}".strip())
        else:
            people.append(person)
    if len(people) > 6:
        people = people[:6] + ["et al."]
    return ", ".join(people)


def _year(entry: dict) -> str:
    return _bib_clean(entry.get("year", "n.d."))


# ----------------------------------------------------------------------------------------- render
def _rel_root(page) -> str:
    return "../" * page.url.count("/")


def render_num(alias: str, page) -> str:
    entry = _load_numbers()["numbers"].get(alias)
    if entry is None:
        log.warning("%s: unknown number '%s' (add it to tools/docs/export_numbers.py)", page.file.src_path, alias)
        return f'<span class="ll-num ll-num--missing">??{html.escape(alias)}??</span>'
    label = BADGES.get(entry.get("kind", ""), (entry.get("kind", ""), ""))[0]
    tip = " · ".join(x for x in (label, entry.get("context", ""), entry.get("boundary", ""),
                                 entry.get("date", "")) if x)
    kind = html.escape(entry.get("kind", ""))
    return (f'<span class="ll-num ll-num--{kind}" title="{html.escape(tip)}">'
            f"{html.escape(entry['display'])}</span>")


def render_badge(kind: str, page) -> str:
    if kind not in BADGES:
        log.warning("%s: unknown badge '%s'", page.file.src_path, kind)
    label, css = BADGES.get(kind, (kind, "concept"))
    return f'<span class="ll-badge ll-badge--{css}">{html.escape(label)}</span>'


def _fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def render_video(name: str, page) -> str:
    entry = _load_media().get(name)
    if entry is None:
        log.warning("%s: unknown video '%s' (add it to docs/data/media.json)", page.file.src_path, name)
        return ""
    base = _rel_root(page)
    for key in ("file", "poster"):
        if not (DOCS / entry[key]).exists():
            log.warning("%s: video '%s' %s not found: docs/%s", page.file.src_path, name, key, entry[key])
    vid = f"video-{name}"
    chapters = ""
    if entry.get("chapters"):
        items = "".join(
            f'<li><button type="button" data-t="{c["t"]}"><span class="ll-chapters__t">{_fmt_time(c["t"])}</span>'
            f'{html.escape(c["label"])}</button></li>' for c in entry["chapters"])
        chapters = f'<ol class="ll-chapters" aria-label="Chapters">{items}</ol>'
    portrait = " ll-video--portrait" if entry.get("portrait") else ""
    duration = f'<span class="ll-video__meta">{_fmt_time(entry["duration"])}</span>' if entry.get("duration") else ""
    return (
        f'<figure class="ll-video{portrait}" id="{vid}">'
        f'<video controls muted playsinline preload="none" poster="{base}{entry["poster"]}">'
        f'<source src="{base}{entry["file"]}" type="video/mp4"></video>'
        f'<figcaption><strong>{html.escape(entry["title"])}</strong> {duration}'
        f'<span class="ll-video__caption">{entry.get("caption", "")}</span></figcaption>'
        f"{chapters}</figure>"
    )


def render_widget(name: str, page) -> str:
    return f'<div class="ll-widget" data-widget="{html.escape(name)}" data-base="{_rel_root(page)}"></div>'


def _stop(text: str) -> str:
    """End a reference field with exactly one full stop."""
    text = text.strip()
    return text if not text or text[-1] in ".?!" else text + "."


def render_references(page) -> str:
    bib = _load_bib()
    rows = []
    for key, e in sorted(bib.items(), key=lambda kv: (_surnames(kv[1]) or ["~"])[0].lower() + _year(kv[1])):
        venue = e.get("booktitle") or e.get("journal") or e.get("publisher") or e.get("howpublished") or ""
        if e.get("eprint") and not venue:
            venue = f"arXiv:{e['eprint']}"
        link = e.get("url") or (f"https://doi.org/{e['doi']}" if e.get("doi") else "")
        link_html = f' <a href="{html.escape(_bib_clean(link))}">link</a>' if link else ""
        venue_html = f" <em>{html.escape(_stop(_bib_clean(venue)))}</em>" if venue else ""
        rows.append(
            f'<li id="ref-{html.escape(key)}"><strong>{html.escape(short_author(e))} ({_year(e)})</strong> '
            f"{html.escape(_stop(full_authors(e)))} {html.escape(_stop(_bib_clean(e.get('title', ''))))}"
            f"{venue_html}{link_html}</li>")
    return '<ol class="ll-references">' + "".join(rows) + "</ol>"


def render_media_gallery(page) -> str:
    """Every registered clip, grouped by the folder it lives in, with what it shows and its source."""
    groups = {"assets/design/": "Architecture", "assets/workloads/": "Workloads"}
    src_dir = os.path.dirname(page.file.src_path)
    out = []
    for prefix, heading in groups.items():
        out.append(f"## {heading}\n")
        for name, entry in _load_media().items():
            if not entry["file"].startswith(prefix):
                continue
            out.append(f"### {entry['title']}\n")
            out.append(render_video(name, page) + "\n")
            facts = entry.get("facts", "")
            source = entry.get("source", "")
            line = f"**Shows:** {facts}" if facts else ""
            if source:
                path, _, rest = source.partition(" ")
                scene = f"`{entry['scene']}` in " if entry.get("scene") else ""
                if (ROOT / path).exists() and not path.startswith("build/"):
                    rel = os.path.relpath(os.path.join("..", path), src_dir or ".")
                    where = f"[{path}]({rel})"
                else:
                    where = f"`{path}`"
                line += f"{'  ' if line else ''}\n**Source:** {scene}{where}{(' ' + html.escape(rest)) if rest else ''}"
            out.append(line + "\n")
    return "\n".join(out)


_local_order: dict[str, list[str]] = {}


def render_bibliography(page) -> str:
    bib = _load_bib()
    rows = []
    for n, key in enumerate(_local_order.get(page.file.src_path, []), 1):
        e = bib.get(key, {})
        venue = e.get("booktitle") or e.get("journal") or e.get("publisher") or ""
        if e.get("eprint") and not venue:
            venue = f"arXiv:{e['eprint']}"
        link = e.get("url") or (f"https://doi.org/{e['doi']}" if e.get("doi") else "")
        link_html = f' <a href="{html.escape(_bib_clean(link))}">link</a>' if link else ""
        venue_html = f" <em>{html.escape(_stop(_bib_clean(venue)))}</em>" if venue else ""
        rows.append(f'<li id="cite-{html.escape(key)}">{html.escape(_stop(full_authors(e)))} '
                    f"{html.escape(_stop(_bib_clean(e.get('title', ''))))}{venue_html} {_year(e).rstrip('.')}.{link_html}</li>")
    return '<ol class="ll-bibliography">' + "".join(rows) + "</ol>"


def render_citation(keys: list[str], page) -> str:
    bib = _load_bib()
    order = _local_order.get(page.file.src_path)
    if order is not None:                                  # numbered, linked to this page's bibliography
        nums = []
        for key in keys:
            if key not in bib:
                log.warning("%s: unknown citation key '%s'", page.file.src_path, key)
            nums.append(f'<a href="#cite-{key}">{order.index(key) + 1}</a>' if key in order else "??")
        return '<span class="ll-cite">[' + ", ".join(nums) + "]</span>"
    refs_page = os.path.relpath("reference/references.md", os.path.dirname(page.file.src_path) or ".")
    parts = []
    for key in keys:
        entry = bib.get(key)
        if entry is None:
            log.warning("%s: unknown citation key '%s' (run tools/docs/export_references.py)",
                        page.file.src_path, key)
            parts.append(f"??{key}??")
            continue
        parts.append(f"[{short_author(entry)}, {_year(entry)}]({refs_page}#ref-{key})")
    return "(" + "; ".join(parts) + ")"


def _rewrite_link(m: re.Match, page, config) -> str:
    text, target, title = m.group(1), m.group(2), m.group(3) or ""
    if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith(("#", "/")):
        return m.group(0)
    path, _, anchor = target.partition("#")
    src_dir = os.path.dirname(page.file.src_path)
    inside = os.path.normpath(os.path.join(src_dir, path))
    if not inside.startswith(".."):
        return m.group(0)
    repo_path = os.path.normpath(os.path.join("docs", src_dir, path))
    full = ROOT / repo_path
    if repo_path.startswith("..") or not full.exists():
        log.warning("%s: link to '%s' does not exist in the repository", page.file.src_path, target)
        return m.group(0)
    base = config["extra"].get("source_url", "").rstrip("/")
    kind = "tree" if full.is_dir() else "blob"
    url = f"{base}/{kind}/main/{repo_path}" + (f"#{anchor}" if anchor else "")
    return f"[{text}]({url}{title})"


def _expand(chunk: str, page, config) -> str:
    def macro(m: re.Match) -> str:
        name, arg = m.group(1), m.group(2) or ""
        if name == "num":
            return render_num(arg, page)
        if name == "video":
            return render_video(arg, page)
        if name == "widget":
            return render_widget(arg, page)
        if name == "badge":
            return render_badge(arg, page)
        if name == "media_gallery":
            return render_media_gallery(page)
        if name == "bibliography":
            return render_bibliography(page)
        if name == "fig":
            return f'<a class="ll-figref" href="#{html.escape(arg)}">Figure ?</a>'
        return render_references(page)

    chunk = _MACRO.sub(macro, chunk)
    chunk = _CITE.sub(lambda m: render_citation([k.strip()[1:] for k in m.group(1).split(";")], page), chunk)
    return _LINK.sub(lambda m: _rewrite_link(m, page, config), chunk)


# ----------------------------------------------------------------------------------------- hooks
def on_page_markdown(markdown: str, page, config, files):
    if "{{ bibliography() }}" in markdown:                  # number the citations in order of first use
        order: list[str] = []
        for m in _CITE.finditer(markdown):
            for key in m.group(1).split(";"):
                key = key.strip()[1:]
                if key not in order:
                    order.append(key)
        _local_order[page.file.src_path] = order
    out, buf, fence = [], [], None
    for line in markdown.split("\n"):
        stripped = line.lstrip()
        match = _FENCE.match(stripped)
        if fence is None and match:
            out.append(_expand("\n".join(buf), page, config))
            buf, fence = [], match.group(1)
            out.append(line)
        elif fence is not None:
            out.append(line)
            if stripped.startswith(fence) and stripped.strip() == fence:
                fence = None
        else:
            buf.append(line)
    out.append(_expand("\n".join(buf), page, config))
    return "\n".join(out)


_FIGTAG = re.compile(r"<figure\b[^>]*>|</figure>")
_FIGID = re.compile(r'\bid="([^"]+)"')
_FIGREF = re.compile(r'<a class="ll-figref" href="#([^"]+)">Figure \?</a>')


def on_page_content(html_text: str, page, config, files):
    """Number {{ fig("id") }} references the way paper.css numbers the figures: top-level figures, in order."""
    if "ll-figref" not in html_text:
        return html_text
    numbers, depth, n = {}, 0, 0
    for m in _FIGTAG.finditer(html_text):
        if m.group(0).startswith("</"):
            depth -= 1
            continue
        if depth == 0:
            n += 1
            ident = _FIGID.search(m.group(0))
            if ident:
                numbers[ident.group(1)] = n
        depth += 1

    def ref(m):
        if m.group(1) not in numbers:
            log.warning("%s: fig(\"%s\") names no figure on the page", page.file.src_path, m.group(1))
            return m.group(0)
        return f'<a class="ll-figref" href="#{m.group(1)}">Figure {numbers[m.group(1)]}</a>'
    return _FIGREF.sub(ref, html_text)
