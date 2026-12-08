"""Checks of the documentation site's data: numbers, media and citations.

The site prints every measured or modelled number from docs/data/numbers.json (tools/docs/export_numbers.py),
embeds videos registered in docs/data/media*.json and cites entries of docs/references.bib. `mkdocs build
--strict` already fails on an unknown number, video or citation; these tests also catch a numbers file that
no longer matches the evidence store, and media entries whose files are missing.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "tools" / "docs"))

import mkdocs_hooks  # noqa: E402


def _pages() -> list[Path]:
    return sorted(p for p in DOCS.rglob("*.md") if "includes" not in p.parts)


@pytest.mark.skipif(not (ROOT / "results" / "paper_numbers.json").exists(), reason="evidence store not present")
def test_numbers_file_matches_the_evidence_store():
    result = subprocess.run([sys.executable, str(ROOT / "tools/docs/export_numbers.py"), "--check"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_number_used_on_a_page_exists():
    numbers = json.loads((DOCS / "data/numbers.json").read_text())["numbers"]
    used = {m.group(1) for p in _pages() for m in re.finditer(r'\{\{\s*num\("([^"]+)"\)\s*\}\}', p.read_text())}
    assert not sorted(used - set(numbers))


def test_every_media_file_exists():
    media = mkdocs_hooks._load_media()
    missing = [f"{name}: {entry[key]}" for name, entry in media.items() for key in ("file", "poster")
               if not (DOCS / entry[key]).exists()]
    assert not missing


def test_every_video_used_on_a_page_is_registered():
    media = mkdocs_hooks._load_media()
    used = {m.group(1) for p in _pages() for m in re.finditer(r'\{\{\s*video\("([^"]+)"\)\s*\}\}', p.read_text())}
    assert not sorted(used - set(media))


def test_every_citation_is_in_the_bibliography():
    bib = mkdocs_hooks.parse_bib((DOCS / "references.bib").read_text())
    keys = set()
    for page in _pages():
        for m in mkdocs_hooks._CITE.finditer(page.read_text()):
            keys.update(k.strip()[1:] for k in m.group(1).split(";"))
    assert not sorted(keys - set(bib))
