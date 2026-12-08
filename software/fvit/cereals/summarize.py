"""Summary table of software/fvit/cereals/run_all.sh results (markdown): checks, list counts, model cycles per variant.

    python3 software/fvit/cereals/summarize.py build/fvit/results [VARIANT ...]
"""
import json
import re
import sys
from pathlib import Path

ATTN = ("qkv_post", "kv_park", "kv_readback", "attention", "attn.scores", "attn.relu_pack", "attn.relu", "attn.pv",
        "apply")
root = Path(sys.argv[1])
names = sys.argv[2:] or sorted({p.name.rsplit("_p", 1)[0] for p in root.iterdir() if p.is_dir()})
print("| variant | passes | checks | lists | launches / FETCH / SPILL | array cycles | list makespan | ms at 200 MHz "
      "| attention cycles a pass (qkv layer) | host x86 K/V us |")
print("|---|---:|---|---:|---|---:|---:|---:|---:|---:|")
for v in names:
    for p in (1, 3, 6):
        d = root / f"{v}_p{p}"
        try:
            log = (d / "log.txt").read_text()
            m = json.loads((d / "model.json").read_text())
        except (OSError, ValueError):
            print(f"| {v} | {p} | missing | | | | | | | |")
            continue
        ok = "PASS" if "FVIT IOB PASS" in log else "FAIL"
        zero = len(re.findall(r" 0 / +\d+ mismatches", log))
        bad = [ln for ln in log.splitlines() if re.search(r" [1-9]\d* / +\d+ mismatches", ln)]
        checks = f"{ok}, {zero} checks 0" + (f", {len(bad)} with mismatches" if bad else "")
        cnt = re.search(r"per output: (\d+) list\(s\), (\d+) launches, (\d+) FETCH.CHIP, \d+ UNLOAD.DRAM, (\d+) SPILL", log)
        lists, launches, fetches, spills = cnt.groups() if cnt else ("?",) * 4
        st = m["stages"]
        attn = sum(st[s]["cycles"] + st[s]["idle_before"] for s in ATTN if s in st) / p
        qkv = (st["qkv"]["cycles"] + st["qkv"]["idle_before"]) / p if "qkv" in st else 0
        h = re.search(r"K / V round trip .*?: ([\d.]+) us each", log)
        print(f"| {v} | {p} | {checks} | {lists} | {launches} / {fetches} / {spills} | {m['array_cycles']:.0f} | "
              f"{m['makespan_cycles']:.0f} | {m['makespan_ms']:.3f} | {attn:.0f} ({qkv:.0f}) | "
              f"{h.group(1) if h else ''} |")
