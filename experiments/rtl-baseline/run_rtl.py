"""Run the hand-written RTL baselines: simulation, then VTR, outputs in experiments/rtl-baseline/runs/<model>/<arch>/.

    python experiments/rtl-baseline/run_rtl.py                        # all 3 models x 3 archs
    python experiments/rtl-baseline/run_rtl.py --models mlp --archs cmvu
    python experiments/rtl-baseline/run_rtl.py --no-vtr --jobs 9      # simulation only
    python experiments/rtl-baseline/run_rtl.py --dry-run

Each design is simulated by benchmarks/<model>/<arch>/tb/run_sim.py: random stalls, a long output
backpressure stretch and a stall-free performance run, every output beat compared bit-exact with the
model's golden (experiments/benchmarks/<model>/golden/). A passing design then goes through VTR on its
fabric, the same way as experiments/run_rf1.py: one full flow (vtr/) by impl/run_vtr.py, then VPR only on
its netlist for each placement seed (vtr_seed<N>/). Everything lands in runs/<model>/<arch>/results.json
("verification", "sim", "vtr", "vtr_seeds"). VTR needs VTR_ROOT (a VTR checkout); --no-vtr skips it.
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
RUNS = HERE / 'runs'
sys.path.insert(0, str(REPO_ROOT / 'vtr'))

MODELS = ['mlp', 'cnn', 'transformer']
ARCHS = ['sop4', 'cmvu', 'tensor_slice']     # each also names its VTR fabric
SEEDS = (2, 3, 4)


def vtr(model, arch, out, seeds, log):
    """Full VTR flow via the design's impl/run_vtr.py, then VPR only on its pre-VPR netlist per seed."""
    import run_vtr as rv
    spec = importlib.util.spec_from_file_location(f'{model}_{arch}_vtr', HERE / 'benchmarks' / model / arch /
                                                  'impl' / 'run_vtr.py')
    design = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(design)
    vtr_root, arch_xml = os.environ['VTR_ROOT'], rv.ARCH_BY_TARGET[arch]
    res_f = out / 'results.json'
    r = json.loads(res_f.read_text())

    print('    vtr', file=log, flush=True)
    r['vtr'] = design.run_manual(vtr_root, out / 'vtr')
    blif = out / 'vtr' / 'temp' / 'myproject.pre-vpr.blif'
    r['vtr_seeds'] = {}
    for s in seeds:
        if not blif.exists():  # the design does not fit the device: no netlist to re-place
            break
        d = out / f'vtr_seed{s}'
        shutil.rmtree(d, ignore_errors=True)
        (d / 'in').mkdir(parents=True)
        shutil.copy(blif, d / 'in' / blif.name)
        print(f'    vtr seed {s}', file=log, flush=True)
        try:
            rv.run_vtr(d / 'in' / blif.name, d, vtr_root, arch=arch_xml,
                       extra_args=['-starting_stage', 'vpr', '--seed', str(s)])
            res = {**rv.extract_results(d), 'fits': True}
        except RuntimeError:
            res = rv.device_too_small(d)
            if res is None:
                raise
        r['vtr_seeds'][str(s)] = res
    res_f.write_text(json.dumps(r, indent=2) + '\n')


def run(model, arch, a):
    out = RUNS / model / arch
    cmd = [sys.executable, str(HERE / 'benchmarks' / model / arch / 'tb' / 'run_sim.py'), '--out', str(out)]
    do_vtr = not a.no_vtr
    if a.dry_run:
        print(' '.join(cmd) + (f'   + VTR {arch}, seeds {a.seeds}' if do_vtr else ''))
        return model, arch, True
    out.mkdir(parents=True, exist_ok=True)
    log_f = out / 'run.log'
    t = time.time()
    print(f'[start] {model} {arch} -> {log_f.relative_to(REPO_ROOT)}', flush=True)
    with open(log_f, 'w') as log:
        ok = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode == 0
        if ok and do_vtr:
            try:
                vtr(model, arch, out, [int(s) for s in a.seeds.split(',')], log)
            except Exception as e:  # noqa: BLE001 - report and carry on with the other runs
                print(f'    VTR failed: {e}', file=log)
                ok = False
    print(f"[{'pass' if ok else 'FAIL'}] {model} {arch} ({(time.time() - t) / 60:.1f} min)", flush=True)
    return model, arch, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default=','.join(MODELS), help='comma-separated (default: all)')
    ap.add_argument('--archs', default=','.join(ARCHS), help='comma-separated (default: all)')
    ap.add_argument('--jobs', type=int, default=1, help='designs in parallel (default 1)')
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)), help='VPR placement seeds (default 2,3,4)')
    ap.add_argument('--no-vtr', action='store_true', help='simulation only')
    ap.add_argument('--dry-run', action='store_true', help='print the runs only')
    a = ap.parse_args()
    models, archs = a.models.split(','), a.archs.split(',')
    bad = [m for m in models if m not in MODELS] + [x for x in archs if x not in ARCHS]
    if bad:
        ap.error(f'unknown: {", ".join(bad)}')
    if not (a.no_vtr or a.dry_run) and not os.environ.get('VTR_ROOT'):
        ap.error('set VTR_ROOT to a VTR checkout, or pass --no-vtr')

    points = [(m, x) for m in models for x in archs]
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        results = list(ex.map(lambda p: run(*p, a), points))
    if a.dry_run:
        return
    failed = [f'{m} {x}' for m, x, ok in results if not ok]
    print(f'\n{len(results) - len(failed)}/{len(results)} passed')
    for p in failed:
        print(f'  FAIL {p}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
