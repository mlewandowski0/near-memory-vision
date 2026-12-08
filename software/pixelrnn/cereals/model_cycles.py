"""Time the M1 PixelRNN programs with the RTL-calibrated sequencer model (simulation/cereals/timing.py).

    M1_EMIT=DIR build/pixelrnn-m1/pixelrnn-m1-sim-ppa10 BUNDLE OUT 1e-9 1      # writes DIR/{programs,launches}.txt
    PYTHONPATH=simulation python3 software/pixelrnn/cereals/model_cycles.py DIR [--ppa 10]

Prints command cycles (CMD_EXECUTE to READY) per program and the update's sum over its launches, by kernel name.
The model is the one the io-boost profiling calls "model = RTL" (pipelined WEST bits + 2, LDG patches + 2, STG
patches + 1 with the capture fence, XOP one cycle, REPEAT headers, the instruction prefetcher). Launch-to-launch
seams of the command list are not included (the host simulator counts 2 cycles per launch instead).
"""
import argparse
import collections
from dataclasses import replace

from cereals.config import FabricConfig
from cereals.timing import model_words

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--ppa", type=int, default=10)
ap.add_argument("--issue-register", type=int, default=1)
a = ap.parse_args()
cfg = replace(FabricConfig.deployed_kv260(), patches_per_side=a.ppa, issue_register=bool(a.issue_register),
              driver_mov_gaps=False, clock_hz=200e6)
progs = {}
for line in open(f"{a.dir}/programs.txt"):
    f = line.split()
    progs[int(f[0])] = (f[1], [int(w, 16) for w in f[2:]])
cyc = {i: model_words(w, cfg, transform_driver=False).command_cycles for i, (n, w) in progs.items()}
by = collections.Counter()
nl = collections.Counter()
for line in open(f"{a.dir}/launches.txt"):
    i = int(line)
    by[progs[i][0]] += cyc[i]
    nl[progs[i][0]] += 1
for n in sorted(by):
    print(f"{n:10s} {by[n]:8d} cycles {nl[n]:4d} launches")
print(f"{'total':10s} {sum(by.values()):8d} cycles {sum(nl.values()):4d} launches")
