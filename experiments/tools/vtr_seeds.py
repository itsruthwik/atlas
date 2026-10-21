"""VTR for one Catapult project: one full flow on its fabric, then VPR only on the same netlist for
each extra placement seed. Shared by run_rf1.py and run_sweeps.py; needs VTR_ROOT."""
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'vtr'))

SEEDS = (2, 3, 4)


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
