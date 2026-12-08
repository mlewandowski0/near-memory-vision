"""Cycle and time model of one fViT output on the cereals-v1 io-boost path (software/fvit/cereals/fvit_iob.cpp).

    build/fvit/fvit_sim_x2 build/fvit/tinystt_v4_layoutA.bin 6 DIR       # writes DIR/{programs,events}.txt
    PYTHONPATH=simulation python3 software/fvit/cereals/list_model.py DIR [--json OUT]

Evidence class: analytical model over the recorded list. Kernel cycles: simulation/cereals/timing.py (CMD_EXECUTE to
READY; 10 x 10 patches, issue register, pipelined WEST, LDG.TILE bursts, indexed broadcast, no driver MOV gaps,
200 MHz) for every LAUNCH of the recorded list, + SEAM cycles per launch (queue seam, as
software/gbp_dff/cereals/list_model.py).

List timeline (event model; the GBP-DFF iob60 model plus the list dispatcher's blocking rules):
  * the array runs kernels in list order; a kernel with an LDG waits for its frame (frames are consumed in order),
    a kernel with an STG waits until the previous capture has been drained (UNLOAD.DRAM / SPILL.CHIP);
  * fetch engine: one frame at a time, TILE_FETCH cycles for a 6-row strip (30 twelve-pixel beats + latency),
    FRAME_FETCH = 306 for a 60 x 60 frame (RTL replay of the iob60 smoke list); FRAME_SLOTS = 3, a slot freed when
    the kernel that read it ends; a fetch with a watermark waits for the input DMA (STORE_BPC bytes a cycle from the
    list start: the per-output mosaic LOAD.DRAM);
  * capture drain (UNLOAD.DRAM, SPILL.CHIP of a dense 60 x 60 frame): DRAIN cycles (16 B a cycle, cereals-v1 wide
    drain, + 8), one at a time, after the STG kernel that captured it;
  * dispatcher: commands in list order, DISPATCH cycles each; a FETCH.CHIP waits for room in the 4-deep fetch queue
    and for every earlier SPILL.CHIP to finish (io_subsystem.sv ordering rule); a LAUNCH for room in the 32-entry
    kernel FIFO; an UNLOAD / SPILL for room in the 4-deep unload queue;
  * a list ends when the array, the drains and the dispatcher are done; host steps between lists are added from
    --host-* (A53 estimates, not modelled here).
Not modelled: the list reader's store bandwidth, the S2MM tail after the last beat, host work inside a list. Not
RTL-checked at the list level for this workload. On the board the x2 list took 12-15 % longer than this model
(README.md "Model against board").
"""

from __future__ import annotations

import argparse
import collections
import json
from dataclasses import replace

from cereals.config import FabricConfig
from cereals.timing import model_words

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--ppa", type=int, default=10)
ap.add_argument("--seam", type=int, default=1)
ap.add_argument("--tile-fetch", type=int, default=36)
ap.add_argument("--frame-fetch", type=int, default=306)
ap.add_argument("--drain", type=int, default=233)
ap.add_argument("--dispatch", type=int, default=1)
ap.add_argument("--store-bpc", type=float, default=15.0, help="LOAD.DRAM bytes per cycle (3.0 GB/s at 200 MHz)")
ap.add_argument("--slots", type=int, default=3)
ap.add_argument("--clock", type=float, default=200e6)
ap.add_argument("--host-list-us", type=float, default=2.0, help="host per list: list_start, polls, rx_arm / rx_wait")
ap.add_argument("--host-output-us", type=float, default=6.0,
                help="host per output: mosaic copy + LOAD.DRAM set-up, latent read-back and unpack")
ap.add_argument("--host-sync-us", type=float, default=0.0,
                help="host per intermediate sync (v2 K / V round trip: read-back, frames, LOAD.DRAM)")
ap.add_argument("--json")
a = ap.parse_args()

cfg = replace(FabricConfig.deployed_kv260(), patches_per_side=a.ppa, issue_register=True, driver_mov_gaps=False,
              clock_hz=a.clock)
progs = {}
for line in open(f"{a.dir}/programs.txt"):
    f = line.split()
    progs[int(f[0])] = (f[1], [int(w, 16) for w in f[2:]])


def uses(words, ops):
    return any(((w >> 24) & 7) == 6 and ((w >> 20) & 15) in ops for w in words)


kcyc = {i: model_words(w, cfg, transform_driver=False).command_cycles for i, (_, w) in progs.items()}
kldg = {i: uses(w, (0,)) for i, (_, w) in progs.items()}
kstg = {i: uses(w, (1, 2)) for i, (_, w) in progs.items()}

# ---- events -> lists
lists, cur = [], []
for line in open(f"{a.dir}/events.txt"):
    f = line.split()
    if f[0] == "H":
        lists.append((cur, int(f[1])))
        cur = []
    else:
        cur.append(f)
assert not cur, "events end without a sync"


def run_list(cmds, first):
    """Schedule of one list from t = 0, as the least fixed point of the start-time equations (a fetch may wait for a
    slot that a kernel later in the list frees, so the times are iterated until they settle). Returns
    (makespan, stats, idle before each stage)."""
    kinds, fetch_of, kern, drain_spill = [], [], [], []
    for c in cmds:
        kinds.append(c[0])
        if c[0] in ("T", "F"):
            fetch_of.append((a.tile_fetch if c[0] == "T" else a.frame_fetch,
                             int(c[2]) / a.store_bpc if (int(c[2]) and first) else 0.0))
        elif c[0] == "L":
            kern.append((int(c[1]), c[2]))
        elif c[0] in ("U", "S"):
            drain_spill.append(c[0] == "S")
        else:
            raise RuntimeError(f"unknown event {c}")
    nf, nk, nd = len(fetch_of), len(kern), len(drain_spill)
    frame_of, consumer, stg_ord = [None] * nk, [None] * nf, [None] * nk
    fi = si = 0
    for m, (i, _) in enumerate(kern):
        if kldg[i]:
            if fi >= nf:
                raise RuntimeError("an LDG kernel without a fetched frame")
            frame_of[m] = fi; consumer[fi] = m; fi += 1
        if kstg[i]:
            stg_ord[m] = si; si += 1
    if si != nd:
        raise RuntimeError(f"{si} STG kernels but {nd} UNLOAD / SPILL commands")
    fs, fe, ks, ke, ds, de = [0.0] * nf, [0.0] * nf, [0.0] * nk, [0.0] * nk, [0.0] * nd, [0.0] * nd
    stg_kernel = [m for m in range(nk) if stg_ord[m] is not None]
    for _ in range(10000):
        changed = False
        t = 0.0
        k = m = u = 0
        spill_end = 0.0
        for kind in kinds:
            t += a.dispatch
            if kind in ("T", "F"):
                if k >= 4:
                    t = max(t, fs[k - 4])                   # 4-deep fetch queue
                t = max(t, spill_end)                       # FETCH after SPILL waits for it
                dur, ready = fetch_of[k]
                s0 = max(t, ready, fe[k - 1] if k else 0.0)
                if k >= a.slots:
                    c = consumer[k - a.slots]
                    if c is None:
                        raise RuntimeError("a fetch needs a slot that no later kernel frees (deadlock)")
                    s0 = max(s0, ke[c])
                if s0 != fs[k]:
                    fs[k], fe[k], changed = s0, s0 + dur, True
                k += 1
            elif kind == "L":
                if m >= 32:
                    t = max(t, ks[m - 32])                  # 32-entry kernel FIFO
                i = kern[m][0]
                s0 = max(t, ke[m - 1] if m else 0.0)
                if frame_of[m] is not None:
                    s0 = max(s0, fe[frame_of[m]])
                if stg_ord[m] is not None and stg_ord[m] > 0:
                    s0 = max(s0, de[stg_ord[m] - 1])          # the previous capture is drained
                if s0 != ks[m]:
                    ks[m], ke[m], changed = s0, s0 + kcyc[i] + a.seam, True
                m += 1
            else:
                if u >= 4:
                    t = max(t, ds[u - 4])
                s0 = max(t, ke[stg_kernel[u]], de[u - 1] if u else 0.0)
                if s0 != ds[u]:
                    ds[u], de[u], changed = s0, s0 + a.drain, True
                if drain_spill[u]:
                    spill_end = max(spill_end, de[u])
                u += 1
        if not changed:
            break
    else:
        raise RuntimeError("schedule did not settle")
    stats, waits = collections.Counter(), collections.Counter()
    prev = 0.0
    for m, (i, stage) in enumerate(kern):
        idle = ks[m] - prev
        waits[stage] += idle
        if frame_of[m] is not None and ks[m] == fe[frame_of[m]] and idle > 0:
            stats["wait_input"] += idle
        elif stg_ord[m] is not None and stg_ord[m] > 0 and ks[m] == de[stg_ord[m] - 1] and idle > 0:
            stats["wait_drain"] += idle
        stats["cycles:" + stage] += kcyc[i] + a.seam
        stats["array"] += kcyc[i] + a.seam
        stats["launches"] += 1
        prev = ke[m]
    stats["fetch_busy"] = sum(fe[k] - fs[k] for k in range(nf))
    stats["drain_busy"] = nd * a.drain
    makespan = max([prev] + fe + de)
    return makespan, stats, waits


tot = collections.Counter()
waits_tot = collections.Counter()
mk = []
for n, (cmds, rx) in enumerate(lists):
    m, st, wt = run_list(cmds, n == 0)
    mk.append(m)
    tot.update(st)
    waits_tot.update(wt)
n_lists = len(lists)
makespan = sum(mk)
array = tot["array"]
host_us = a.host_output_us + a.host_list_us * n_lists + a.host_sync_us * (n_lists - 1)
us = makespan / a.clock * 1e6
stages = sorted({k[7:] for k in tot if k.startswith("cycles:")}, key=lambda s: (-tot["cycles:" + s], s))
print(f"lists {n_lists}, launches {tot['launches']}, kernels timed {len(progs)}")
print(f"array cycles (kernels + seams)    {array:10.0f}   {array / a.clock * 1e3:.3f} ms")
print(f"array idle inside the lists       {makespan - array:10.0f}   (input waits {tot['wait_input']:.0f}, "
      f"drain waits {tot['wait_drain']:.0f})")
print(f"list makespan (sum of lists)      {makespan:10.0f}   {us / 1e3:.3f} ms")
print(f"fetch engine busy                 {tot['fetch_busy']:10.0f};  drain busy {tot['drain_busy']:.0f}")
print(f"host (estimate, A53)              {host_us / 1e3:10.3f} ms ({n_lists} lists)")
print(f"estimated time per output         {(us + host_us) / 1e3:10.3f} ms at {a.clock / 1e6:.0f} MHz")
print("by stage: cycles (incl. seams) / array idle before its kernels")
for s in stages:
    print(f"  {s:16s} {tot['cycles:' + s]:9.0f}  {waits_tot[s]:8.0f}")
if a.json:
    json.dump({"lists": n_lists, "launches": tot["launches"], "array_cycles": array, "makespan_cycles": makespan,
               "makespan_ms": us / 1e3, "host_ms": host_us / 1e3, "estimate_ms": (us + host_us) / 1e3,
               "wait_input": tot["wait_input"], "wait_drain": tot["wait_drain"], "fetch_busy": tot["fetch_busy"],
               "drain_busy": tot["drain_busy"],
               "stages": {s: {"cycles": tot["cycles:" + s], "idle_before": waits_tot[s]} for s in stages},
               "params": vars(a)}, open(a.json, "w"), indent=1)
