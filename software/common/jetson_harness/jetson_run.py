#!/usr/bin/env python3
# Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/scripts/jetson_run.py).
# Copied unchanged as the record of how the published Jetson numbers were taken; only this note was added.
# Paths are those of the board folder ~/cereals-baselines-20261021, staged by cereals-benchmarks'
# jetson/stage.sh (software/common/jetson_harness/README.md).
#
"""Jetson GPU runner: one benchmark process under 20 ms module-power sampling.

Same protocol and files as examples/baselines/run.py: an idle window, then the benchmark (which does
its correctness checks before timing and writes timing.csv and correctness.json), with power.csv,
manifest.json, run.log and telemetry.jsonl beside them, so examples/baselines/summarize.py reads the
runs unchanged. power.csv is module input power:
  Jetson Nano      POM_5V_IN
  Jetson AGX Orin  VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0
Every rail is also written to rails.csv. The runner records the power mode and clocks; it changes
neither (campaign.sh does). Python 3.6: the Nano runs Ubuntu 18.04.

  jetson_run.py --out DIR --workload pixelrnn-encoder|dip|lkpyr|fvit-encoder|gbp|tinystt-encoder [--label TEXT] -- BINARY ARGS...
"""
import argparse
import csv
import glob
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import threading
import time

NANO_INA = '/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0'
ORIN_MODULE = ('VDD_GPU_SOC', 'VDD_CPU_CV', 'VIN_SYS_5V0')


def now_ns():
    # CLOCK_MONOTONIC, the clock of the benchmark's std::chrono::steady_clock (3.6 has no monotonic_ns).
    return int(time.clock_gettime(time.CLOCK_MONOTONIC) * 1e9)


def read(path):
    with open(path) as f:
        return f.read().strip()


def model():
    return read('/proc/device-tree/model').strip('\0')


def rails():
    """Return {rail: reader returning watts} and the rails summed into module power."""
    readers = {}
    if 'Nano' in model():
        # Standard Nano channel order; tegrastats shows the same three rails.
        for channel, name in enumerate(('POM_5V_IN', 'POM_5V_GPU', 'POM_5V_CPU')):
            path = '%s/in_power%d_input' % (NANO_INA, channel)
            if not os.access(path, os.R_OK):
                subprocess.check_call(['sudo', '-n', '/bin/chmod', '0444', path])
            readers[name] = lambda p=path: int(read(p)) / 1e3   # mW
        return readers, ('POM_5V_IN',)
    for hwmon in sorted(glob.glob('/sys/class/hwmon/hwmon*')):
        if read(hwmon + '/name') != 'ina3221':
            continue
        for label in sorted(glob.glob(hwmon + '/in*_label')):
            channel = label[len(hwmon) + 3:-len('_label')]
            name = read(label)
            # Rails only: skip unconnected channels and the 'sum of shunt voltages' channel, which has no current.
            if name.startswith('NC') or not os.path.exists('%s/curr%s_input' % (hwmon, channel)):
                continue
            readers[name] = (lambda v='%s/in%s_input' % (hwmon, channel), i='%s/curr%s_input' % (hwmon, channel):
                             int(read(v)) * int(read(i)) / 1e6)   # mV x mA
    missing = [r for r in ORIN_MODULE if r not in readers]
    if missing:
        raise RuntimeError('Missing module rails: %s' % missing)
    return readers, ORIN_MODULE


def snapshot():
    paths = (glob.glob('/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq') +
             glob.glob('/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor') +
             glob.glob('/sys/class/devfreq/*/cur_freq') + glob.glob('/sys/class/devfreq/*/governor') +
             glob.glob('/sys/class/thermal/thermal_zone*/temp') + glob.glob('/sys/class/thermal/thermal_zone*/type') +
             ['/sys/devices/system/cpu/online'])
    result = {}
    for p in paths:
        try:
            result[p] = read(p)
        except Exception:   # some Orin thermal zones fail inside the decoder rather than with OSError
            pass
    return result


def command_output(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, universal_newlines=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return 'unavailable: %s' % exc


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--workload', required=True, choices=['pixelrnn-encoder', 'dip', 'lkpyr', 'fvit-encoder', 'gbp', 'tinystt-encoder'])
    p.add_argument('--label', default='')
    p.add_argument('--cadence', type=float, default=.02)
    p.add_argument('--idle-seconds', type=float, default=5)
    p.add_argument('--hash', action='append', default=[], help='input file to record in the manifest')
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    cmd = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not cmd:
        p.error('no benchmark command')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cmd = [c.replace('{OUT}', str(out)) for c in cmd]
    readers, module = rails()

    samples, rail_rows, errors, telemetry = [], [], [], []
    stop, first = threading.Event(), threading.Event()

    def sample():
        while not stop.is_set():
            t0 = now_ns()
            try:
                values = {name: f() for name, f in readers.items()}
            except Exception as exc:   # record and stop; summarize.py then reports energy unavailable
                errors.append(str(exc))
                return
            t = (t0 + now_ns()) // 2
            samples.append((t, sum(values[r] for r in module)))
            rail_rows.append([t] + [values[r] for r in sorted(values)])
            first.set()
            stop.wait(args.cadence)

    def observe():
        while not stop.is_set():
            telemetry.append(dict(timestamp_ns=now_ns(), sensors=snapshot()))
            stop.wait(1)

    manifest = dict(command=cmd, workload=args.workload, label=args.label, model=model(),
                    uname=platform.uname()._asdict(), clock='CLOCK_MONOTONIC nanoseconds',
                    platform_label='%s GPU%s' % (model(), (', ' + args.label) if args.label else ''),
                    scope=' + '.join(module) + ' (module input)', module_rails=list(module), rails=sorted(readers),
                    requested_cadence_s=args.cadence,
                    nvpmodel=command_output(['sudo', '-n', 'nvpmodel', '-q']),
                    jetson_clocks=command_output(['sudo', '-n', 'jetson_clocks', '--show']),
                    nvcc=command_output(['/usr/local/cuda/bin/nvcc', '--version']),
                    hashes={c: sha256(c) for c in [cmd[0]] + args.hash if os.path.isfile(c)},
                    before=snapshot())
    sampler, observer = threading.Thread(target=sample), threading.Thread(target=observe)
    try:
        observer.start(); sampler.start()
        if not first.wait(timeout=5):
            raise RuntimeError('No initial power sample: %s' % errors)
        manifest['idle_start_ns'] = now_ns()
        time.sleep(args.idle_seconds)
        manifest['idle_end_ns'] = now_ns()
        with (out / 'run.log').open('w') as log:
            subprocess.check_call(cmd, stdout=log, stderr=subprocess.STDOUT)
        time.sleep(2 * args.cadence)   # bracket the final update
    finally:
        stop.set(); sampler.join(); observer.join()
        manifest['after'] = snapshot(); manifest['power_errors'] = errors
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        with (out / 'power.csv').open('w') as f:
            w = csv.writer(f); w.writerow(['timestamp_ns', 'watts']); w.writerows(samples)
        with (out / 'rails.csv').open('w') as f:
            w = csv.writer(f); w.writerow(['timestamp_ns'] + sorted(readers)); w.writerows(rail_rows)
        (out / 'telemetry.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in telemetry))
    if errors:
        raise RuntimeError('Power sampling failed: %s' % errors)


if __name__ == '__main__':
    main()
