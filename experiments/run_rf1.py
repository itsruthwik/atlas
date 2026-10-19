"""Run every RF 1 experiment: each benchmark through each flow, outputs in experiments/runs/<design>/.

    python experiments/run_rf1.py                       # all 7 designs x 8 flows
    python experiments/run_rf1.py --designs fc,mlp --flows catapult-cmvu,vitis-gemm
    python experiments/run_rf1.py --jobs 4 -- --no-cosim  # args after -- go to every HLS run
    python experiments/run_rf1.py --dry-run

Each run is `python -m experiments.benchmarks.<d>.<d>_<backend> --flow <flow>` (tools/atlas_example.py),
logged to runs/<design>/<flow>.log. A passing Catapult run then goes through VTR on its fabric: one full
flow (vtr_<fabric>/), then VPR only on its netlist for each placement seed (vtr_<fabric>_seed<N>/), all
recorded in the project's results.json. VTR needs VTR_ROOT (a VTR checkout); --no-vtr skips it.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(__file__).resolve().parent / 'runs'
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'vtr'))

DESIGNS = ['fc', 'conv1d', 'conv2d', 'mlp', 'cnn', 'attention', 'transformer']
# flow -> (backend script, project dir, VTR fabric); the baseline is placed on the sop4 (base) fabric
FLOWS = {
    'catapult':         ('catapult', 'prj_catapult',         'sop4'),
    'catapult-gemm':    ('catapult', 'prj_catapult_gemm',    'tensor_slice'),
    'catapult-cmvu':    ('catapult', 'prj_catapult_cmvu',    'cmvu'),
    'catapult-cmvu-v2': ('catapult', 'prj_catapult_cmvu_v2', 'cmvu_v2'),
    'catapult-cmvu-v3': ('catapult', 'prj_catapult_cmvu_v3', 'cmvu_v3'),
    'catapult-sop4':    ('catapult', 'prj_catapult_sop4',    'sop4'),
    'vitis':            ('vitis',    'prj_vitis',            None),
    'vitis-gemm':       ('vitis',    'prj_vitis_gemm',       None),
}
SEEDS = (2, 3, 4)
NO_RTL_ARGS = ('--csim-only', '--codegen-only', '--graph-only')


def vtr(prj, fabric, seeds, log):
    """Full VTR flow on prj's RTL, then VPR only on its pre-VPR netlist per seed; results.json gets
    vtr_by_arch[fabric] and vtr_by_arch_seeds[fabric][seed]."""
    import run_vtr
    from run_atlas_flow import _vtr_inputs
    vtr_root, arch = os.environ['VTR_ROOT'], run_vtr.ARCH_BY_TARGET[fabric]
    res_f = prj / 'results.json'
    r = json.loads(res_f.read_text())

    rtl, inc = _vtr_inputs(prj)
    if rtl is None:
        raise RuntimeError(f'no Catapult RTL under {prj}')
    print(f'    vtr {fabric}', file=log, flush=True)
    r.setdefault('vtr_by_arch', {})[fabric] = run_vtr.run_flow(rtl, prj / f'vtr_{fabric}', vtr_root,
                                                               arch=arch, inc_files=inc)
    blif = prj / f'vtr_{fabric}' / 'temp' / 'myproject.pre-vpr.blif'
    for s in seeds:
        if not blif.exists():  # the design does not fit the device: no netlist to re-place
            break
        d = prj / f'vtr_{fabric}_seed{s}'
        shutil.rmtree(d, ignore_errors=True)
        (d / 'in').mkdir(parents=True)
        shutil.copy(blif, d / 'in' / blif.name)
        print(f'    vtr {fabric} seed {s}', file=log, flush=True)
        try:
            run_vtr.run_vtr(d / 'in' / blif.name, d, vtr_root, arch=arch,
                            extra_args=['-starting_stage', 'vpr', '--seed', str(s)])
            res = {**run_vtr.extract_results(d), 'fits': True}
        except RuntimeError:
            res = run_vtr.device_too_small(d)
            if res is None:
                raise
        r.setdefault('vtr_by_arch_seeds', {}).setdefault(fabric, {})[str(s)] = res
    res_f.write_text(json.dumps(r, indent=1) + '\n')


def run(design, flow, extra, a):
    backend, prj_name, fabric = FLOWS[flow]
    cmd = [sys.executable, '-m', f'experiments.benchmarks.{design}.{design}_{backend}', '--flow', flow, *extra]
    log_f = RUNS / design / f'{flow}.log'
    # runs that stop before synthesis leave no RTL to place and route
    do_vtr = fabric and not a.no_vtr and not any(x in extra for x in NO_RTL_ARGS)
    if a.dry_run:
        print(' '.join(cmd) + (f'   + VTR {fabric}, seeds {a.seeds}' if do_vtr else ''))
        return design, flow, True
    log_f.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    print(f'[start] {design} {flow} -> {log_f.relative_to(REPO_ROOT)}', flush=True)
    with open(log_f, 'w') as log:
        ok = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode == 0
        if ok and do_vtr:
            try:
                vtr(RUNS / design / prj_name, fabric, [int(s) for s in a.seeds.split(',')], log)
            except Exception as e:  # noqa: BLE001 - report and carry on with the other runs
                print(f'    VTR failed: {e}', file=log)
                ok = False
    print(f"[{'pass' if ok else 'FAIL'}] {design} {flow} ({(time.time() - t) / 60:.1f} min)", flush=True)
    return design, flow, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--designs', default=','.join(DESIGNS), help='comma-separated (default: all)')
    ap.add_argument('--flows', default=','.join(FLOWS), help='comma-separated (default: all)')
    ap.add_argument('--jobs', type=int, default=1, help='runs in parallel (default 1)')
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)), help='VPR placement seeds (default 2,3,4)')
    ap.add_argument('--no-vtr', action='store_true', help='skip VTR')
    ap.add_argument('--dry-run', action='store_true', help='print the runs only')
    ap.add_argument('extra', nargs='*', help='after --: passed to every HLS run')
    a = ap.parse_args()
    designs, flows = a.designs.split(','), a.flows.split(',')
    bad = [d for d in designs if d not in DESIGNS] + [f for f in flows if f not in FLOWS]
    if bad:
        ap.error(f'unknown: {", ".join(bad)}')
    if not (a.no_vtr or a.dry_run) and any(FLOWS[f][2] for f in flows) and not os.environ.get('VTR_ROOT'):
        ap.error('set VTR_ROOT to a VTR checkout, or pass --no-vtr')

    points = [(d, f) for d in designs for f in flows]
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        results = list(ex.map(lambda p: run(*p, a.extra, a), points))
    if a.dry_run:
        return
    failed = [f'{d} {f}' for d, f, ok in results if not ok]
    print(f'\n{len(results) - len(failed)}/{len(results)} passed')
    for p in failed:
        print(f'  FAIL {p}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
