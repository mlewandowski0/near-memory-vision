#!/usr/bin/env python3
"""A53 campaign runner (software/common/a53_harness): the native executable verifies its bundle, then times it.

  run.py APP --binary BIN --bundle DIR --out DIR --threads 1|4 [--board [--pl-empty]] [--power-input P [--cadence S]]
         [--passes timing,energy]

Without --binary the binary is built natively first: `make -C software/<workload>/ARM_A53 native` for the current
apps (build/software_a53/<arch>/a53-<workload>), `make -C examples/baselines` for the superseded ones
(build/baselines-legacy/<arch>/cpu; examples/baselines/kv260.py uses this).

For a board campaign, take the same driver lock even for CPU-only execution:
the programmed FPGA must stay idle for a same-platform measurement.

With --pl-empty (and --board) the CPU is measured with the programmable logic EMPTY instead (audit finding 4: no
loaded-but-idle PL power in the CPU's energy): /dev/cereals is then not required, but the run refuses to start unless
no device-tree overlay is applied (neither a CEREALS image, `Full`, nor the stock app) and the cereals_linux module is
not loaded. The PL state is recorded in each pass's manifest before and after it (`pl_state`, `pl_state_after`).

Two passes per configuration, each a separate run of the binary (each verifies its bundle first, then one warm-up
pass over the bundle and WINDOWS x SECONDS timing windows), in OUT/timing/ and OUT/energy/:

  timing  nothing else of ours runs while the benchmark runs: no power sampler, no telemetry thread. run.py is blocked
          in wait(); it reads the sensors (temperatures, CPU frequencies) before and after the pass only. The reported
          median and sustained time per unit come from this pass.
  energy  (with --power-input) the INA260 is read by sampling.py, a separate process at nice 19 (pinned to a core
          the benchmark does not use, when there is one), every --cadence s (default 50 ms; the sensor updates every
          ~8.8 ms), from --idle-seconds before the benchmark to 2 cadences after it. Energy per unit = window energy
          / units in the window (summarize.py); this pass's own median / sustained are kept for reference only.

Until 25 October 2026 the 20 ms sampler and a 1 Hz telemetry thread ran inside run.py during the single timed run;
at 4 threads they stole cycles from the OpenMP workers (units containing a sample 1.07-2.5x slower; evidence in the
fork's build/audit_fixes_20261025/sampler_contention/). A pass is refused at or above --temp-limit (default 80 C) on
any sensor and flagged as an error if it ends there. OUT/passes.json lists the passes completed.
"""
import argparse
import fcntl
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import select
import shutil
import signal
import subprocess
import sys
import time

HARNESS = Path(__file__).resolve().parent
ROOT = HARNESS.parents[2]   # meaningless inside a board package (no sources there): used only to build and hash

# Current apps -> software/<workload>/ARM_A53 (binary a53-<workload>); the others are the superseded baselines.
CURRENT = {'dip-s10': 'dip', 'pyrlk': 'pyrlk', 'gbp-dff-opt': 'gbp_dff', 'gbp-dff-opt-recip': 'gbp_dff',
           'gbp-dff-opt-neon': 'gbp_dff',
           'pixelrnn-opt': 'pixelrnn', 'pixelrnn-opt-encoder': 'pixelrnn', 'pixelrnn-opt-q': 'pixelrnn',
           'pixelrnn-opt-q-encoder': 'pixelrnn', 'fvit-stt': 'fvit'}
SUPERSEDED = ['pixelrnn', 'pixelrnn-encoder', 'flow', 'dip', 'dip-affine', 'fvit', 'gbp-dff']


def build_plan(app, board):
    """(make command, binary, source files to hash) for a native build of `app`."""
    machine = platform.machine()
    if app in CURRENT:
        folder = ROOT/'software'/CURRENT[app]/'ARM_A53'
        command = ['make', '-C', str(folder), 'native']
        binary = ROOT/'build/software_a53'/machine/f'a53-{CURRENT[app]}'
        sources = [*folder.glob('*.cpp'), *folder.glob('*.hpp'), folder/'Makefile', HARNESS/'a53.mk',
                   ROOT/'examples/baselines/cpu.hpp', ROOT/'examples/baselines/gbp_dff.hpp']
    else:
        folder = ROOT/'examples/baselines'
        command = ['make', '-C', str(folder)] + (['native-a53'] if board else [])
        binary = ROOT/'build/baselines-legacy'/machine/'cpu'
        sources = [*folder.glob('*.cpp'), *folder.glob('*.hpp'), folder/'Makefile',
                   ROOT/'hardware/fpga/sw/flow_app/src/flow_data.cpp', ROOT/'hardware/fpga/host/dip_data.cpp',
                   ROOT/'hardware/fpga/sw/encoder_app/src/reference_data.cpp', ROOT/'hardware/fpga/linux/foveated_host.cpp',
                   ROOT/'software/pixelrnn/ARM_A53/classifier.hpp']
    sources += [HARNESS/'main.cpp', HARNESS/'harness.cpp', HARNESS/'harness.hpp',
                ROOT/'software/dip/reference/reference.hpp']
    return command, binary, sources


def snapshot():
    paths = (glob.glob('/sys/devices/system/cpu/cpu*/cpufreq/scaling_*') +
             glob.glob('/sys/class/hwmon/hwmon*/temp*_input') +
             glob.glob('/sys/class/thermal/thermal_zone*/temp') +
             glob.glob('/sys/class/thermal/thermal_zone*/type'))
    result = {}
    for p in paths:
        try:
            result[p] = Path(p).read_text().strip()
        except OSError:
            pass
    return result

OVERLAYS = Path('/sys/kernel/config/device-tree/overlays')

def pl_state():
    """What occupies the PL: applied device-tree overlays (fpgautil's `Full`, or the stock app's), the driver module,
    /dev/cereals and the FPGA manager's state. `empty` is True only with no overlay and no driver."""
    try:
        overlays = sorted(p.name for p in OVERLAYS.iterdir())
    except OSError as exc:
        overlays = [f'unreadable: {exc}']
    driver = any(line.split()[0] == 'cereals_linux' for line in Path('/proc/modules').read_text().splitlines() if line)
    try:
        manager = Path('/sys/class/fpga_manager/fpga0/state').read_text().strip()
    except OSError:
        manager = None
    return dict(overlays=overlays, cereals_linux_loaded=driver, dev_cereals=Path('/dev/cereals').exists(),
                fpga_manager_state=manager, empty=not overlays and not driver)

def embedded_compiler(binary):
    """The GCC identification strings in the binary's .comment section (for a prebuilt binary)."""
    data = Path(binary).read_bytes()
    found = sorted({m.decode(errors='replace') for m in re.findall(rb'GCC: \([^\x00]{1,120}', data)})
    return '; '.join(found) or 'unknown'

def max_temperature_c(sensors):
    """The highest temperature (degrees C) among the hwmon temp*_input and thermal_zone*/temp readings of snapshot()."""
    values = []
    for path, value in sensors.items():
        if (path.endswith('_input') and '/temp' in path) or path.endswith('/temp'):
            try:
                values.append(int(value) / 1000)
            except ValueError:
                pass
    return max(values, default=None)

def wait_ready(proc, timeout):
    """Wait for the sampler's `ready` line (its first good sample); False on timeout or exit."""
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    return bool(ready) and proc.stdout.readline().strip() == 'ready'

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('workload', choices=[*CURRENT, *SUPERSEDED])
    p.add_argument('--bundle', default='build/pixelrnn-packed')
    p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, choices=[1, 4], required=True)
    p.add_argument('--seconds', type=float, default=30)
    p.add_argument('--windows', type=int, default=5)
    p.add_argument('--passes', help="comma-separated, in order, from 'timing' and 'energy' "
                                    "(default: timing, then energy if --power-input is given)")
    p.add_argument('--power-input', type=Path, help='Confirmed VCC_SOM hwmon power*_input (microW), energy pass')
    p.add_argument('--cadence', type=float, default=.05, help='energy pass: seconds between power reads (default 0.05)')
    p.add_argument('--idle-seconds', type=float, default=5, help='energy pass: sampled idle before the benchmark')
    p.add_argument('--temp-limit', type=float, default=80,
                   help='refuse to start a pass at or above this temperature (C, any sensor); flag it after a pass')
    p.add_argument('--board', action='store_true', help='Require AArch64 and acquire cereals.lock')
    p.add_argument('--pl-empty', action='store_true',
                   help='With --board: require an EMPTY PL (no overlay, no cereals_linux) instead of /dev/cereals')
    p.add_argument('--dip-sequence', help='Time this DIP144 sequence after validating the entire corpus')
    p.add_argument('--omp-wait', choices=['ACTIVE', 'PASSIVE'], default='PASSIVE',
                   help='OMP_WAIT_POLICY (Table V used PASSIVE; time both)')
    p.add_argument('--binary', type=Path,
                   help='Prebuilt executable (e.g. the cross-built static a53-<workload>); skips the native build')
    args = p.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.seconds,args.cadence,args.idle_seconds)) or args.windows < 1:
        p.error('Durations/cadence/windows must be positive')
    passes = (args.passes.split(',') if args.passes else ['timing'] + (['energy'] if args.power_input else []))
    if not passes or any(x not in ('timing', 'energy') for x in passes) or len(set(passes)) != len(passes):
        p.error("--passes: a comma-separated list of distinct 'timing' / 'energy'")
    if 'energy' in passes and not args.power_input:
        p.error('the energy pass needs --power-input')
    if args.board and platform.machine() != 'aarch64':
        p.error('--board requires the AArch64 board; no desktop substitution')
    if args.pl_empty and not args.board:
        p.error('--pl-empty requires --board')
    affinity = sorted(os.sched_getaffinity(0))
    pl = None
    if args.board:
        parts = [line.split(':',1)[1].strip().lower() for line in Path('/proc/cpuinfo').read_text().splitlines()
                 if line.startswith('CPU part')]
        if not parts or any(part != '0xd03' for part in parts):
            p.error('--board requires Cortex-A53 cores')
        pl = pl_state()
        if args.pl_empty:
            if not pl['empty']:
                p.error(f'--pl-empty: the PL is not empty: {pl}')
        elif not Path('/dev/cereals').exists():
            p.error('--board requires the existing /dev/cereals runtime (or --pl-empty)')
        if len(affinity) < args.threads:
            p.error('Not enough allowed CPU cores for the requested configuration')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    lock = None
    if args.board:
        lock = open('/run/lock/cereals.lock', 'a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Compilation also loads the A53s: serialize it with active board measurements.
    make_command, native_binary, sources = build_plan(args.workload, args.board)
    if args.binary:
        build_command = None
        binary = args.binary.resolve()
        (out/'build.log').write_text(f'prebuilt binary {binary}\n')
    else:
        build_command = make_command
        build = subprocess.run(build_command, check=True, capture_output=True, text=True)
        (out/'build.log').write_text(build.stdout+build.stderr)
        binary = native_binary
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC='FALSE',
               OMP_PROC_BIND='close', OMP_PLACES='cores', OMP_WAIT_POLICY=args.omp_wait)
    if args.dip_sequence:
        env['CEREALS_DIP_SEQUENCE']=args.dip_sequence
    selected_cpus = affinity[:args.threads] if args.board else affinity
    # The sampler's core: one the benchmark does not use, if any (1 thread); at 4 threads it shares, at nice 19.
    free_cpus = [c for c in affinity if c not in selected_cpus]
    sources += [binary]
    sources += [q for q in Path(args.bundle).glob('*')
                if q.suffix in ['.i8', '.f32', '.bin', '.ppm', '.u8', '.u16', '.sha256', '.txt']]
    sources = [q for q in sources if q.is_file()]   # a board package carries the binary and bundles, no sources
    identity = {}
    for filename in ('/proc/device-tree/model','/proc/device-tree/compatible','/sys/class/fpga_manager/fpga0/state',
                     '/sys/kernel/debug/clk/clk_summary'):
        try:
            identity[filename] = Path(filename).read_bytes().replace(b'\0',b' ').decode().strip()
        except OSError:
            identity[filename] = None
    common = dict(build_command=build_command, selected_cpus=selected_cpus, passes=passes,
        board_identity=identity, cpuinfo=Path('/proc/cpuinfo').read_text(),
        workload=args.workload, dip_sequence=args.dip_sequence, uname=platform.uname()._asdict(),
        compiler=embedded_compiler(binary) if args.binary else subprocess.check_output(['g++', '--version'], text=True),
        binary=str(binary), environment={k:v for k,v in env.items() if k.startswith('OMP_')},
        hashes={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in sources},
        platform_label=('KV260 Cortex-A53, CPU-only, PL empty' if args.pl_empty else
                        'KV260 Cortex-A53, same-platform CPU-only' if args.board else 'local CPU development only'),
        clock='CLOCK_MONOTONIC nanoseconds',
        bitstream_identity='none: PL empty (pl_state)' if args.pl_empty else 'not captured; required before paper use',
        pl_mode='empty' if args.pl_empty else 'image loaded' if args.board else None)
    failure = None
    try:
        for name in passes:
            d = out/name
            d.mkdir()
            cmd = [str(binary), args.workload, str(Path(args.bundle).resolve()),
                   str(d), str(args.threads), 'bench', str(args.seconds), str(args.windows)]
            if args.board:
                cmd = ['taskset', '--cpu-list', ','.join(map(str,selected_cpus))] + cmd
            before = snapshot()
            hottest = max_temperature_c(before)
            manifest = dict(common, command=cmd, before=before, **{'pass': name}, max_temperature_before_c=hottest,
                            pl_state=pl_state() if args.board else None, power_errors=[])
            if name == 'timing':
                manifest.update(scope='none: timing pass', power_input=None,
                    side_logging='none during the pass: run.py (blocked in wait) reads the sensors before and after')
            else:
                manifest.update(power_input=str(args.power_input), requested_cadence_s=args.cadence,
                    scope='KV260 VCC_SOM' if args.board else 'local test input (not a power measurement)',
                    side_logging='sampling.py, a separate process at nice 19'
                                 + (f' pinned to CPU {free_cpus[-1]}' if args.board and free_cpus else ''))
            if hottest is not None and hottest >= args.temp_limit:
                raise RuntimeError(f'{name} pass not started: {hottest:.1f} C >= {args.temp_limit} C')
            sampler = None
            try:
                if name == 'energy':
                    scmd = [sys.executable, str(HARNESS/'sampling.py'), '--input', str(args.power_input),
                            '--out', str(d/'power.csv'), '--cadence', str(args.cadence)]
                    if args.board and free_cpus:
                        scmd = ['taskset', '--cpu-list', str(free_cpus[-1])] + scmd
                    manifest['sampler_command'] = ['nice', '-n', '19'] + scmd
                    sampler = subprocess.Popen(manifest['sampler_command'], stdout=subprocess.PIPE,
                                               stderr=(d/'sampler.log').open('w'), text=True)
                    if not wait_ready(sampler, 10):
                        raise RuntimeError('No initial power sample (sampler.log)')
                    manifest['idle_start_ns'] = time.monotonic_ns()
                    time.sleep(args.idle_seconds)
                    manifest['idle_end_ns'] = time.monotonic_ns()
                with (d/'run.log').open('w') as log:
                    subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
                if sampler:
                    time.sleep(2*args.cadence)  # bracket the final complete unit
            finally:
                if sampler:
                    if sampler.poll() is None:
                        sampler.send_signal(signal.SIGTERM)
                    try:
                        sampler.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        sampler.kill(); sampler.wait()
                    if sampler.returncode:
                        manifest['power_errors'].append(f'sampler exit status {sampler.returncode} (sampler.log)')
                manifest['after'] = snapshot()
                manifest['max_temperature_after_c'] = max_temperature_c(manifest['after'])
                if args.board:
                    manifest['pl_state_after'] = pl_state()
                (d/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
                if args.workload in ('dip','dip-affine') and (d/'correctness.json').exists():
                    for timing in d.glob('*/timing.csv'):
                        for f in ('manifest.json','correctness.json','power.csv'):
                            if (d/f).exists():
                                shutil.copyfile(d/f, timing.parent/f)
            if manifest['power_errors']:
                raise RuntimeError('Power sampling failed: '+str(manifest['power_errors']))
            hot_after = manifest['max_temperature_after_c']
            if hot_after is not None and hot_after >= args.temp_limit:
                raise RuntimeError(f'{name} pass ended at {hot_after:.1f} C >= {args.temp_limit} C')
    except BaseException as exc:
        failure = exc
        raise
    finally:
        (out/'passes.json').write_text(json.dumps(dict(passes=passes, completed=[x for x in passes
            if (out/x/'manifest.json').exists() and (out/x/'correctness.json').exists()],
            error=None if failure is None else str(failure)), indent=2)+'\n')
        if lock:
            lock.close()

if __name__ == '__main__':
    main()
