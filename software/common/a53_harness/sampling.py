#!/usr/bin/env python3
"""VCC_SOM power sampler of the A53 energy pass: a separate, low-priority process (never a thread of run.py).

  sampling.py --input /sys/class/hwmon/hwmonX/power1_input --out power.csv [--cadence 0.05]

run.py starts it for the energy pass only (the timing pass runs with no sampler at all), at nice 19 and, when a core
is free of the benchmark, pinned to that core. It reads the INA260's hwmon power1_input (microwatts) every `cadence`
seconds on an absolute schedule (sleep-paced, no busy wait), keeps the samples in memory and writes them to OUT on
SIGTERM/SIGINT, so no file I/O falls between two samples. The INA260 updates every ~8.8 ms (oversampling 4); a
50-100 ms cadence gives 300-600 samples per 30 s window, ample for the window integral (trapezoidal, summarize.py),
which is all the energy pass reports (window energy / units in the window).

Each sample's timestamp is the CLOCK_MONOTONIC midpoint of the read (time.monotonic_ns(), the clock of the
benchmark's timing.csv). After the first good sample the process prints `ready` on stdout (run.py waits for it). A
read error ends sampling: the samples so far are written, the error goes to stderr and the exit status is 3.

CSV columns: timestamp_ns, watts.
"""
import argparse
import os
import signal
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', required=True, help='hwmon power*_input (microwatts)')
    p.add_argument('--out', required=True)
    p.add_argument('--cadence', type=float, default=.05, help='seconds between reads (default 0.05)')
    args = p.parse_args()
    if not args.cadence > 0:
        p.error('--cadence must be positive')
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))
    samples, error = [], None
    with open(args.input) as sensor:
        next_t = time.monotonic()
        while not stop:
            t0 = time.monotonic_ns()
            try:
                sensor.seek(0)
                watts = int(sensor.read()) / 1e6
            except (OSError, ValueError) as exc:
                error = f'{type(exc).__name__}: {exc}'
                break
            samples.append(((t0 + time.monotonic_ns()) // 2, watts))
            if len(samples) == 1:
                print('ready', flush=True)
            next_t += args.cadence
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)   # a SIGTERM runs the handler, then the loop ends
            else:
                next_t = time.monotonic()   # late (starved by the benchmark): resume the schedule from now
    with open(args.out, 'w') as f:
        f.write('timestamp_ns,watts\n')
        f.writelines(f'{t},{w}\n' for t, w in samples)
    print(f'{len(samples)} samples, cadence {args.cadence} s, pid {os.getpid()}', file=sys.stderr)
    if error:
        print('power read failed: ' + error, file=sys.stderr)
        sys.exit(3)


if __name__ == '__main__':
    main()
