#!/usr/bin/env python3
"""Summarise run.py results: per-window latency, sustained time and energy; never extrapolate uncovered power samples.

  summarize.py RUN [RUN ...] --out DIR

A RUN is a run.py output directory (its timing/ and energy/ passes are both read) or one pass directory (holding
manifest.json, correctness.json, timing.csv[, power.csv]); results from before the pass split (25 October 2026: one
combined directory) are read as pass `combined`. Per window: median_ms = median of the unit latencies, sustained_ms =
window span / units, and, for an energy pass, joules_update = window energy / units (trapezoidal over the samples,
only where samples bracket the whole window) and dynamic_joules_update above the pass's own sampled idle.

Outputs: summary.csv / summary.json (one row per run, pass, boundary and window); by_pass.csv (one row per run, pass
and boundary: the median over the windows of each quantity, with its min-max spread in %); median_ms.png and
joules_update.png. Report time from the timing pass and energy from the energy pass.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def energy(power, start, end):
    if len(power) < 2 or start < power[0, 0] or end > power[-1, 0] or end <= start:
        return None
    inside = power[(power[:, 0] > start) & (power[:, 0] < end)]
    t = np.r_[start, inside[:, 0], end]
    w = np.r_[np.interp(start, power[:, 0], power[:, 1]), inside[:, 1],
              np.interp(end, power[:, 0], power[:, 1])]
    return float(np.sum(np.diff(t)*1e-9*(w[1:]+w[:-1])*.5))

def pass_dirs(run):
    """The pass directories of a run.py output (timing/, energy/), or the directory itself if it is one pass."""
    found = [run/x for x in ('timing', 'energy') if (run/x/'manifest.json').exists()]
    return found or [run]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in [d for r in a.runs for d in pass_dirs(r)]:
        m = json.loads((run/'manifest.json').read_text())
        pass_name = m.get('pass', run.name if run.name in ('timing', 'energy') else 'combined')
        valid = json.loads((run/'correctness.json').read_text())
        if valid['mismatches']:
            raise ValueError('Correctness failed')
        timings = np.genfromtxt(run/'timing.csv', delimiter=',', names=True, dtype=None)
        timings = np.atleast_1d(timings)
        power = np.zeros((0, 2))
        if (run/'power.csv').exists():
            with (run/'power.csv').open() as f:
                power = np.array([[float(r['timestamp_ns']), float(r['watts'])] for r in csv.DictReader(f)]).reshape(-1, 2)
        if len(power) and (not np.isfinite(power).all() or np.any(np.diff(power[:,0])<=0)):
            raise ValueError('Invalid power timestamps/values')
        app = valid['application']
        pixelrnn = app=='pixelrnn' or app.startswith('pixelrnn-opt')   # the optimised apps keep their -encoder suffix
        boundaries = [('encoder_end_ns','16-frame encoder'), ('end_ns','encoder+classifier')] if pixelrnn else [('end_ns','unit: input in RAM to output in RAM')]
        if m.get('workload')=='pixelrnn-encoder' or (pixelrnn and app.endswith('-encoder')): boundaries=[('end_ns','16-frame encoder')]
        if app=='fvit': boundaries=[('encoder_end_ns','encoder'),('end_ns','RGB to binary mask')]
        if app in ('dip','dip-affine'): boundaries=[('end_ns','grayscale to feature positions')]
        for endpoint, boundary in boundaries:
            for window in np.unique(timings['window']):
                t = timings[timings['window']==window]
                start, end = int(t['start_ns'][0]), int(t[endpoint][-1])
                # Encoder-only energy cannot be separated from interleaved classifiers.
                joules = energy(power,start,end) if endpoint=='end_ns' and not m.get('power_errors') and 'idle_start_ns' in m else None
                duration = (end-start)*1e-9
                latency = (t[endpoint]-t['encoder_start_ns' if endpoint=='encoder_end_ns' else 'start_ns'])*1e-6
                idle = None
                if joules is not None:
                    ij = energy(power,m['idle_start_ns'],m['idle_end_ns'])
                    if ij is not None:
                        idle = ij/((m['idle_end_ns']-m['idle_start_ns'])*1e-9)
                rows.append(dict(run=str(run.parent if run.name==pass_name else run),
                    pass_=pass_name,workload=app,threads=valid['threads'],
                    omp_wait=m['environment'].get('OMP_WAIT_POLICY'),boundary=boundary,
                    platform=m['platform_label'],power_scope=m['scope'],window=int(window),
                    completed=len(t),median_ms=float(np.median(latency)),p95_ms=float(np.percentile(latency,95)),
                    sustained_ms=duration*1e3/len(t) if endpoint=='end_ns' else None,
                    # Encoder-only isolated sustainable throughput needs its own campaign.
                    updates_s=len(t)/duration if endpoint=='end_ns' else None,
                    frames_s=len(t)*(16 if pixelrnn else 1)/duration if endpoint=='end_ns' else None,
                    watts=joules/duration if joules is not None else None,idle_watts=idle,
                    joules_update=joules/len(t) if joules is not None else None,
                    dynamic_joules_update=(joules-idle*duration)/len(t) if idle is not None else None))
    rows = [{('pass' if k=='pass_' else k): v for k, v in r.items()} for r in rows]
    with (a.out/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    by_pass = []
    for key in dict.fromkeys((r['run'],r['pass'],r['boundary']) for r in rows):
        rs = [r for r in rows if (r['run'],r['pass'],r['boundary'])==key]
        row = {k: rs[0][k] for k in ('run','pass','workload','threads','omp_wait','boundary','platform','power_scope')}
        row.update(windows=len(rs), units=sum(r['completed'] for r in rs))
        for q in ('median_ms','sustained_ms','watts','joules_update','dynamic_joules_update','idle_watts'):
            v = np.array([r[q] for r in rs if r[q] is not None], dtype=float)
            row[q] = float(np.median(v)) if len(v) == len(rs) else None   # every window covered, or nothing
            row[q+'_spread_pct'] = float(100*(v.max()-v.min())/np.median(v)) if row[q] else None
        by_pass.append(row)
    with (a.out/'by_pass.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(by_pass[0]));w.writeheader();w.writerows(by_pass)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric,label in [('median_ms','Median latency (ms)'),('joules_update','Total measured J/update')]:
        fig,ax=plt.subplots(figsize=(10,4)); plotted=0
        for key in dict.fromkeys((r['run'],r['pass'],r['boundary']) for r in rows):
            rs=[r for r in rows if (r['run'],r['pass'],r['boundary'])==key and r[metric] is not None]
            if not rs: continue
            vals=np.array([r[metric] for r in rs]); mid=np.median(vals)
            ax.errorbar(plotted,mid,yerr=[[mid-vals.min()],[vals.max()-mid]],fmt='o',capsize=5)
            ax.text(plotted,0,f"{rs[0]['workload']} {rs[0]['threads']}T {key[1]}\n{key[2]}",transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8)
            plotted+=1
        if not plotted: ax.text(.5,.5,'No covered power measurements',transform=ax.transAxes,ha='center')
        local=any('local CPU' in r['platform'] for r in rows)
        ax.set_xticks([]);ax.set_ylabel(label);ax.set_title(('LOCAL DEVELOPMENT ONLY — ' if local else '')+'window median and min–max')
        fig.tight_layout();fig.savefig(a.out/(metric+'.png'),dpi=160);plt.close(fig)

if __name__=='__main__': main()
