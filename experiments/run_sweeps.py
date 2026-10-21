"""Run the case-study sweeps: one benchmark design across shapes, folds or ReuseFactors.

    python experiments/run_sweeps.py mve_shape                 # 6 GEMM shapes x 3 MVE variants, with VTR
    python experiments/run_sweeps.py mve_fold --targets cmvu   # every KFold x NFold split at RF 1/2/4/8
    python experiments/run_sweeps.py dsp58_rf --jobs 5         # FC 48 -> 16 at RF 1-6, hls4ml and mvau, Vivado
    python experiments/run_sweeps.py mve_fold --dry-run
    python experiments/run_sweeps.py mve_shape --collect       # write runs/sweeps/mve_shape.csv only
    python experiments/run_sweeps.py dsp58_rf -- --no-impl     # args after -- go to every HLS run

Sweeps:
  mve_shape  GEMM M 16, K x N = 512 from 4 x 128 (wide) to 128 x 4 (tall), RF 1, on cmvu, cmvu_v2, cmvu_v3
             (MVE-4, MVE-8, MVE-16).
  mve_fold   GEMM M 16 x K 128 x N 64 at ReuseFactor 1, 2, 4 and 8, every split of the ReuseFactor into
             KFold x NFold, on the same three variants.
  dsp58_rf   Dense 48 -> 16 at ReuseFactor 1, 2, 3, 4 and 6 on Vitis: the hls4ml baseline (Latency at RF 1,
             Resource above) and mvau (PE 16, SIMD 48 / RF).

Each point is `python -m experiments.benchmarks.<d>.<d>_<backend> --flow <flow> ...` (tools/atlas_example.py),
in runs/sweeps/<sweep>/<target>/<point>/ with its log next to it. The MVE points then go through VTR on their
fabric with the extra placement seeds (tools/vtr_seeds.py), as in run_rf1.py; VTR needs VTR_ROOT, --no-vtr
skips it. After the runs, --collect (implied by a full run) writes runs/sweeps/<sweep>.csv.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(__file__).resolve().parent / 'runs' / 'sweeps'
sys.path.insert(0, str(REPO_ROOT))
from experiments.tools.vtr_seeds import SEEDS, vtr  # noqa: E402

MVE = {'cmvu': 'catapult-cmvu', 'cmvu_v2': 'catapult-cmvu-v2', 'cmvu_v3': 'catapult-cmvu-v3'}
GEMM = 'experiments.benchmarks.gemm.gemm_catapult'
FC48 = 'experiments.benchmarks.fc48.fc48_vitis'
MWTA_MM2 = 33864e-12        # VTR's minimum-width transistor area, in mm^2 on the 22nm fabrics


def gemm_args(m, k, n):
    return ['--set', f'M={m}', '--set', f'K={k}', '--set', f'N={n}']


def mve_shape():
    for t, flow in MVE.items():
        for k, n in [(4, 128), (8, 64), (16, 32), (32, 16), (64, 8), (128, 4)]:
            yield dict(target=t, point=f'K{k}-N{n}', module=GEMM, flow=flow, fabric=t,
                       macs=16 * k * n, args=gemm_args(16, k, n))


def mve_fold():
    for t, flow in MVE.items():
        for rf in (1, 2, 4, 8):
            for kf in (d for d in range(1, rf + 1) if rf % d == 0):
                nf = rf // kf
                yield dict(target=t, point=f'rf{rf}-k{kf}n{nf}', module=GEMM, flow=flow, fabric=t,
                           macs=16 * 128 * 64,
                           args=gemm_args(16, 128, 64) + ['--rf', str(rf),
                                                          '--fold', f'LayerName.gemm.KFold={kf}',
                                                          '--fold', f'LayerName.gemm.NFold={nf}'])


def dsp58_rf():
    for rf in (1, 2, 3, 4, 6):
        yield dict(target='hls4ml', point=f'rf{rf}', module=FC48, flow='vitis', fabric=None, macs=48 * 16,
                   args=['--rf', str(rf), '--hls', f"Model.Strategy={'Latency' if rf == 1 else 'Resource'}"])
        yield dict(target='mvau', point=f'rf{rf}', module=FC48, flow='vitis-gemm', fabric=None, macs=48 * 16,
                   args=['--rf', str(rf), '--fold', 'LayerName.fc.PE=16', '--fold', f'LayerName.fc.SIMD={48 // rf}'])


SWEEPS = {'mve_shape': mve_shape, 'mve_fold': mve_fold, 'dsp58_rf': dsp58_rf}
NO_RTL_ARGS = ('--csim-only', '--codegen-only', '--graph-only')


def prj_dir(sweep, p):
    return RUNS / sweep / p['target'] / p['point']


def run(sweep, p, a):
    prj = prj_dir(sweep, p)
    # one layer has no inter-layer FIFO to size
    cmd = [sys.executable, '-m', p['module'], '--flow', p['flow'], '--outdir', str(prj), '--no-fifo-auto',
           *p['args'], *a.extra]
    do_vtr = p['fabric'] and not a.no_vtr and not any(x in a.extra for x in NO_RTL_ARGS)
    name = f"{sweep} {p['target']} {p['point']}"
    if a.dry_run:
        print(' '.join(cmd[1:]) + (f"   + VTR {p['fabric']}, seeds {a.seeds}" if do_vtr else ''))
        return name, True
    prj.parent.mkdir(parents=True, exist_ok=True)
    log_f = prj.parent / f"{p['point']}.log"
    t = time.time()
    print(f'[start] {name} -> {log_f.relative_to(REPO_ROOT)}', flush=True)
    with open(log_f, 'w') as log:
        ok = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode == 0
        if ok and do_vtr:
            try:
                vtr(prj, p['fabric'], [int(s) for s in a.seeds.split(',')], log)
            except Exception as e:  # noqa: BLE001 - report and carry on with the other points
                print(f'    VTR failed: {e}', file=log)
                ok = False
    print(f"[{'pass' if ok else 'FAIL'}] {name} ({(time.time() - t) / 60:.1f} min)", flush=True)
    return name, ok


def vtr_row(prj, fabric, seeds):
    """Mean Fmax and used logic area over the placement seeds, block counts from the first seed."""
    by_seed = (json.loads((prj / 'results.json').read_text()).get('vtr_by_arch_seeds') or {}).get(fabric, {})
    per = []
    for s in seeds:
        v = by_seed.get(str(s))
        out = prj / f'vtr_{fabric}_seed{s}' / 'temp' / 'vpr.out'
        if not v or not v.get('fits', True) or not out.exists():
            return {}
        used = float(re.search(r'Total used logic block area: ([\d.e+]+)', out.read_text(errors='ignore')).group(1))
        per.append((v['Fmax'], used, v))
    fmax = sum(f for f, _, _ in per) / len(per)
    area = sum(u for _, u, _ in per) / len(per) * MWTA_MM2
    return dict(fmax_mhz=round(fmax, 2), area_mm2=round(area, 4), clb=per[0][2].get('CLB'),
                mem=per[0][2].get('MEM'), mve=per[0][2].get('CMVU'), vtr_seeds=' '.join(map(str, seeds)))


def vivado_row(prj, r):
    impl = r.get('impl') or {}
    row = dict(fmax_mhz=round(impl['fmax_mhz'], 1) if impl.get('fmax_mhz') else None,
               wns_ns=impl.get('wns_ns'), lut=impl.get('lut'), ff=impl.get('ff'), bram=impl.get('bram'),
               dsp58=impl.get('dsp'))
    cells = prj / 'impl' / 'dsp_cells.csv'
    if cells.exists():
        modes = [c['DSP_MODE'] for c in csv.DictReader(open(cells))]
        row['dsp58_dot'] = sum(m == 'INT8' for m in modes)
    return row


def collect(sweep, seeds):
    rows = []
    for p in SWEEPS[sweep]():
        prj = prj_dir(sweep, p)
        res = prj / 'results.json'
        if not res.exists():
            continue
        r = json.loads(res.read_text())
        c = r.get('cosim') or {}
        k = r.get('keras') or {}
        row = dict(target=p['target'], point=p['point'], macs=p['macs'],
                   verified=bool(k.get('csim') and k.get('cosim')),
                   latency_cyc=c.get('latency_cycles'), interval_cyc=c.get('interval_cycles_median'))
        row.update(vtr_row(prj, p['fabric'], seeds) if p['fabric'] else vivado_row(prj, r))
        if row.get('fmax_mhz') and row.get('interval_cyc'):
            gmacs = p['macs'] * row['fmax_mhz'] / row['interval_cyc'] / 1e3
            row['gmacs'] = round(gmacs, 3)
            if row.get('area_mm2'):
                row['eff_gmacs_mm2'] = round(gmacs / row['area_mm2'], 2)
        rows.append(row)
    if not rows:
        print(f'{sweep}: no finished points under {RUNS / sweep}')
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = RUNS / f'{sweep}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'{sweep}: {len(rows)} points -> {out.relative_to(REPO_ROOT)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sweep', choices=list(SWEEPS))
    ap.add_argument('--targets', help='comma-separated subset of the sweep targets (default: all)')
    ap.add_argument('--points', help='comma-separated subset of point names, e.g. K32-N16,rf4-k2n2')
    ap.add_argument('--jobs', type=int, default=1, help='points in parallel (default 1)')
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)), help='VPR placement seeds (default 2,3,4)')
    ap.add_argument('--no-vtr', action='store_true', help='skip VTR')
    ap.add_argument('--dry-run', action='store_true', help='print the runs only')
    ap.add_argument('--collect', action='store_true', help='only write the sweep CSV from finished points')
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    a.extra = argv[cut + 1:]      # after --: passed to every HLS run
    seeds = [int(s) for s in a.seeds.split(',')]
    if a.collect:
        collect(a.sweep, seeds)
        return

    points = list(SWEEPS[a.sweep]())
    for opt, key in ((a.targets, 'target'), (a.points, 'point')):
        if opt:
            want = set(opt.split(','))
            bad = want - {p[key] for p in points}
            if bad:
                ap.error(f'unknown {key}: {", ".join(sorted(bad))}')
            points = [p for p in points if p[key] in want]
    if not (a.no_vtr or a.dry_run) and any(p['fabric'] for p in points) and not os.environ.get('VTR_ROOT'):
        ap.error('set VTR_ROOT to a VTR checkout, or pass --no-vtr')

    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        results = list(ex.map(lambda p: run(a.sweep, p, a), points))
    if a.dry_run:
        return
    collect(a.sweep, seeds)
    failed = [n for n, ok in results if not ok]
    print(f'\n{len(results) - len(failed)}/{len(results)} passed')
    for n in failed:
        print(f'  FAIL {n}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
