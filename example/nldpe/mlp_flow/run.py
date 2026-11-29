#!/usr/bin/env python3
"""The ATLAS flow with NL-DPE in one folder: input/ -> ATLAS (convert, write, gemm-ip-gen, Catapult) -> output/.

    ./run.sh                    the whole flow; or: ../../../.venv/bin/python run.py
    ./run.sh --new-inputs       make input/'s model and testbench data again, then run

The run gives input/config.yml to ATLAS's driver, as for tensor_slice: run_atlas_flow.py --config ... --no-vtr
(convert with the NL-DPE passes, write, gemm-ip-gen, then Catapult csim, synthesis and SCVerify cosim). The raw
project goes to out/project (not in git). Then this script writes output/ (in git):
  hls/       the HLS C++: myproject.cpp/.h, parameters.h, defines.h, the dispatch header, one header for each GEMM
  rtl/       myproject_sim.v and myproject_vtr.v, each the complete design in one file; weights/ for the first
  summary.txt
Without Catapult the driver stops after gemm-ip-gen: the run prints [ERROR], does not change output/ (it holds the
last Catapult run) and writes the summary to out/summary.txt. At the end the run lists each file it made, and where.
VTR is not run.
"""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[2]
RTL = ATLAS.parent / 'rtl'                                          # nl-dpe-fpl's rtl/: the verified IP
INPUT, OUTPUT, OUT = HERE / 'input', HERE / 'output', HERE / 'out'
PRJ = OUT / 'project'
PKG = PRJ / 'gemm_pkg'
MGC_DEFAULT = Path('/home/tools/siemens/catapult/Mgc_home')         # the Catapult install of en4230429l
ECHO = ('SCVerify:', 'Traceback', 'Error:')    # echoed besides the driver's '===' lines and a missing Catapult
TWINS = {'rtl_sim': ('gemm_top.v', 'dpe_nldpe.v'), 'rtl_vtr': ('gemm_top.v', 'dpe_blackbox.v')}


def environment():
    """The driver's environment: the run files under out/, and Catapult if this machine has it (else None)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.setdefault('TMPDIR', str(OUT / 'tmp'))
    env.setdefault('ATLAS_TF_LOG', str(OUT / 'tf_import.log'))
    Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
    home = Path(env['MGC_HOME']) if env.get('MGC_HOME') else MGC_DEFAULT
    if (home / 'bin' / 'catapult').is_file():
        env['MGC_HOME'] = str(home)
        env['PATH'] = f"{home / 'bin'}:{env.get('PATH', '')}"
        libs = sorted((home / 'pkgs' / 'dcs_gcc').glob('gcc-*/lib64'))
        if libs:
            env['LD_LIBRARY_PATH'] = f"{libs[-1]}:{env.get('LD_LIBRARY_PATH', '')}"
        return env, str(home / 'bin' / 'catapult')
    return env, shutil.which('catapult', path=env.get('PATH'))


def new_inputs(cfg):
    """input/: the seeded example model, the graph check's 8 model inputs and the oracle's outputs for them."""
    sys.path.insert(0, str(ATLAS))
    os.environ.setdefault('ATLAS_TF_LOG', str(OUT / 'tf_import.log'))
    from run_atlas_flow import run_atlas_flow
    from nldpe import graph_check as gc
    from nldpe.models import mlp
    R, C = cfg['ATLASConfig']['Model']['Rows'], cfg['ATLASConfig']['Model']['Cols']
    model = mlp([96, 160, 48, 10])
    model.save(INPUT / cfg['KerasModel'])
    graph = run_atlas_flow(model, str(OUT / 'inputs_convert'), hls_config=cfg['HLSConfig'],
                           atlas_config=cfg['ATLASConfig'], io_type=cfg['IOType'], backend=cfg['Backend'],
                           stop_after_convert=True)
    if not gc.run(graph):
        sys.exit('the graph check failed: no testbench data')
    nodes = gc.gemms(graph)
    M, K, _ = nodes[0].get_attr('nldpe_mkn')
    inputs = gc.model_inputs(M, K)
    W = {n.name: gc.weights(n) for n in nodes}
    last = list(graph.graph)[-1]
    Y = [gc.run_graph(graph, x, lambda node, X: gc.oracle_gemm(W[node.name], X, node.get_attr('nldpe_mode'), R, C))
         [last] for _, x in inputs]
    np.save(INPUT / cfg['InputData'], np.stack([x.reshape(-1) for _, x in inputs]).astype(np.float64))
    np.save(INPUT / cfg['OutputPredictions'], np.stack([y.reshape(-1) for y in Y]).astype(np.float64))
    print(f'=== new inputs in input/: the model, {len(inputs)} model inputs, the oracle outputs ({last}) ===')


def run_driver(cfg, env):
    """run_atlas_flow.py --config <a copy of the config with absolute paths>; the full output in out/atlas.log."""
    run_cfg = dict(cfg, OutputDir=str(PRJ))
    for key in ('KerasModel', 'InputData', 'OutputPredictions'):
        run_cfg[key] = str(INPUT / cfg[key])
    (OUT / 'run_config.yml').write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    cmd = [sys.executable, str(ATLAS / 'run_atlas_flow.py'), '--config', str(OUT / 'run_config.yml'), '--no-vtr']
    print('$', ' '.join(cmd), f'  (full output: {OUT / "atlas.log"})', flush=True)
    with open(OUT / 'atlas.log', 'w') as log:
        proc = subprocess.Popen(cmd, cwd=ATLAS, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            if line.startswith('===') or line.strip().startswith(ECHO) or 'installation not found' in line:
                print('   ', line.rstrip()[:160], flush=True)
    return proc.wait(), cmd


def latest_solution():
    found = sorted((PRJ / 'myproject_prj').glob('myproject.v*'), key=lambda p: int(p.name.rsplit('.v', 1)[1]))
    return found[-1] if found else None


def concat(pairs):
    """Catapult's concatenation: before each file, an empty line and '//------> <name> '."""
    return b''.join(f'\n//------> {name} \n'.encode() + f.read_bytes() for name, f in pairs)


def portable(text):
    """The text with this folder's absolute path made relative to it: output/ is in git and read on other machines."""
    return text.replace(HERE.as_posix() + '/', '')


def single_files(v1, manifest):
    """output/rtl/myproject_sim.v and myproject_vtr.v, each the complete design in one file.

    Both start from Catapult's concat_rtl.v (its RTL, its library modules and the simulation cores), rebuilt first
    from rtl.v_order.txt: a copy that is not byte for byte equal stops it. The simulation file adds rtl_sim's gemm_top
    and dpe_nldpe, and its cores read their preload files from weights/ next to it. The VTR file has each core's VTR
    version from rtl_vtr/ and adds rtl_vtr's gemm_top and dpe black box.
    """
    names = (v1 / 'rtl.v_order.txt').read_text().split()
    files = [(v1 / n).resolve() for n in names]
    if concat(zip(names, files)) != (v1 / 'concat_rtl.v').read_bytes():
        sys.exit('the rebuilt concat_rtl.v differs from Catapult\'s: no single RTL files')
    cores = sorted({c['entity'] for c in manifest['cores']})
    sim_core = {(PKG / 'rtl_sim' / f'{m}.v').resolve() for m in cores}
    missing = sim_core - set(files)
    if missing:
        sys.exit(f'Catapult\'s RTL does not hold the cores {sorted(str(m) for m in missing)}')
    wdir = f'localparam WDIR = "{(PKG / "weights").resolve().as_posix()}";'
    out = OUTPUT / 'rtl'
    (out / 'weights').mkdir(parents=True, exist_ok=True)
    written = []
    for kind, swap in (('sim', lambda f: f), ('vtr', lambda f: PKG.resolve() / 'rtl_vtr' / f.name if f in sim_core else f)):
        parts = [swap(f) for f in files] + [PKG / f'rtl_{kind}' / f for f in TWINS[f'rtl_{kind}']]
        text = concat((f'gemm_pkg/{f.parent.name}/{f.name}' if 'gemm_pkg' in f.parts else portable(str(f)), f)
                      for f in parts).decode()
        if kind == 'sim':
            if text.count(wdir) != len(cores):
                sys.exit(f'myproject_sim.v: {text.count(wdir)} preload folders for {len(cores)} cores')
            text = text.replace(wdir, 'localparam WDIR = "weights";')
        twins = TWINS[f'rtl_{kind}']
        head = (f'// myproject_{kind}.v -- the complete design in one file, written by run.py from the Catapult '
                f'project.\n'
                f'// Top module: myproject. The parts, in order:\n'
                f'//   Catapult: its library modules (ccs_*) and rtl.v (myproject and its stages)\n'
                f'//   the cores from the IP package, {kind} version: {", ".join(cores)}\n'
                f'//   rtl/{kind}/{twins[0]} and rtl/{kind}/{twins[1]} of nl-dpe-fpl, byte for byte\n'
                + ('// The cores read their preload files from weights/: run the simulator in this folder.\n'
                   if kind == 'sim' else '// No preload: dpe is a black box, the hard block of the VTR arch.\n'))
        (out / f'myproject_{kind}.v').write_text(head + text)
        written.append(f'rtl/myproject_{kind}.v')
    for f in sorted((PKG / 'weights').glob('*.hex')):
        shutil.copyfile(f, out / 'weights' / f.name)
        written.append(f'rtl/weights/{f.name}')
    return written


def write_output(v1, manifest):
    """output/hls/ and output/rtl/; returns the paths written, relative to output/."""
    hls = OUTPUT / 'hls'
    hls.mkdir(parents=True, exist_ok=True)
    picks = [(PRJ / 'firmware' / f, f) for f in ('myproject.cpp', 'myproject.h', 'parameters.h', 'defines.h')]
    picks += [(PKG / 'gemm_ip_combined.h', 'gemm_ip_combined.h')]
    picks += [(PKG / c['header'], Path(c['header']).name) for c in manifest['cores']]
    written = []
    for src, name in picks:
        (hls / name).write_text(portable(src.read_text()))        # the black box's core path: relative to this folder
        written.append(f'hls/{name}')
    return written + single_files(v1, manifest)


def instances(v1):
    """The core instances in Catapult's rtl.v: [(module, {parameter: value})]."""
    text = (v1 / 'rtl.v').read_text()
    found = re.findall(r'\b(gemm_\d+x\d+_\d+_\d+)\s*#\s*\((.*?)\)\s*\w+\s*\(', text, re.S)
    return [(mod, {k: int(v) for k, v in re.findall(r"\.(\w+)\s*\(\s*(?:32'sd)?(-?\d+)\s*\)", params)})
            for mod, params in found]


def summary(cfg, code, cmd, catapult, manifest, v1):
    m = cfg['ATLASConfig']['Model']
    oracle = np.load(INPUT / cfg['OutputPredictions'])
    lines = [f"ATLAS flow, NL-DPE {m['Rows']} x {m['Cols']}, example MLP 96 -> 160 -> 48 -> 10",
             f"run        {time.strftime('%Y-%m-%d %H:%M')} on {socket.gethostname()}; Catapult: {catapult or 'not found'}",
             f"command    {' '.join(Path(c).name if i < 2 else portable(c) for i, c in enumerate(cmd))}  (exit {code})"]
    if manifest:
        for c in manifest['cores']:
            p = c['parameters']
            lines.append(f"GEMM       {c['name']}: [M, K, N] = [{c['m']}, {c['k']}, {c['n']}], mode {c['mode']} -> "
                         f"{c['entity']} #(M {p['M']}, MODE {p['MODE']}, WSET {p['WSET']}), "
                         f"{c['row_tiles']} x {c['col_tiles']} crossbars")
        lines.append(f"crossbars  {sum(c['crossbars'] for c in manifest['cores'])}; core modules "
                     f"{len({c['entity'] for c in manifest['cores']})} (one for each shape)")
    else:
        lines.append('GEMM       no IP package: the run stopped before gemm-ip-gen')
    same = [f'{folder}/{f}' for folder, fs in TWINS.items() for f in fs
            if (PKG / folder / f).is_file() and (PKG / folder / f).read_bytes() == (RTL / folder[4:] / f).read_bytes()]
    lines.append(f"IP copies  {len(same)} of 4 equal to rtl/ byte for byte ({', '.join(same)})")
    csim = PRJ / 'tb_data' / 'csim_results.log'
    if csim.is_file():
        got = np.loadtxt(csim).reshape(oracle.shape)
        lines.append(f"csim       C = oracle: {int((got != oracle).sum())} of {got.size} outputs differ "
                     f"({got.shape[0]} inputs)")
    else:
        lines.append('csim       not run')
    log = (OUT / 'atlas.log').read_text(errors='replace') if (OUT / 'atlas.log').is_file() else ''
    scv = [' '.join(ln.lstrip('# ').split()) for ln in log.splitlines()
           if ln.lstrip('# ').startswith(('comparison count', 'error count')) or ln.strip().startswith('SCVerify:')]
    lines.append(f"SCVerify   RTL = C, frame by frame: {'; '.join(scv) if scv else 'not run'}")
    if v1:
        inst = instances(v1)
        lines.append(f"Catapult   {len(inst)} core instances in rtl.v: "
                     + '; '.join(f"{mod} #({', '.join(f'{k} {v}' for k, v in p.items())})" for mod, p in inst))
    res = json.loads((PRJ / 'results.json').read_text()) if (PRJ / 'results.json').is_file() else {}
    cos = res.get('cosim') or {}
    if cos.get('latency_cycles'):
        lines.append(f"timing     {cos['clock_ns']} ns clock: latency {cos['latency_cycles']:.0f} cycles, interval "
                     f"{cos['interval_cycles_median']:.0f} cycles, {cos['batch_frames']} inputs in "
                     f"{cos['batch_cycles_total']:.0f} cycles (SCVerify waveform)")
    if not catapult:
        lines.append('note       no Catapult here: the driver stops at its build step after gemm-ip-gen')
    return '\n'.join(lines) + '\n'


def show_files(paths, notes=()):
    """Print the files of the run, a line for each folder (relative to this folder), then the notes."""
    folders = {}
    for f in paths:
        folders.setdefault(f.parent, []).append(f.name)
    print(f'=== the files of this run, in {HERE} ===')
    for folder, names in folders.items():
        lines, line = [], ''
        for name in names:
            if line and len(line) + len(name) > 84:
                lines.append(line.rstrip())
                line = ''
            line += name + ', '
        lines.append(line.rstrip(', '))
        print(f'  {folder.relative_to(HERE).as_posix() + "/":<32}{lines[0]}')
        for rest in lines[1:]:
            print(f'  {"":<32}{rest}')
    for path, what in notes:
        print(f'  {path:<32}{what}')


def generated(manifest):
    """The files that convert, write and gemm-ip-gen made in out/project (the run without Catapult)."""
    files = [PRJ / 'firmware' / f for f in ('myproject.cpp', 'myproject.h', 'parameters.h', 'defines.h')]
    if manifest:
        files += [PKG / 'gemm_ip_combined.h'] + [PKG / c['header'] for c in manifest['cores']]
        mods = list(dict.fromkeys(c['entity'] for c in manifest['cores']))      # model order, each shape once
        for kind in ('sim', 'vtr'):
            files += [PKG / f'rtl_{kind}' / f'{m}.v' for m in mods]
            files += [PKG / f'rtl_{kind}' / f for f in TWINS[f'rtl_{kind}']]
        files += [PKG / 'rtl_sim' / f'{m}_tb.v' for m in mods] + sorted((PKG / 'weights').glob('*.hex'))
    return [f for f in files if f.is_file()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--new-inputs', action='store_true', help="make input/'s model and testbench data again")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cfg = yaml.safe_load((INPUT / 'config.yml').read_text())
    if args.new_inputs:
        new_inputs(cfg)
    env, catapult = environment()
    if not catapult:
        print(f'[ERROR] No Catapult backend found on this machine (MGC_HOME, {MGC_DEFAULT}, PATH). The flow runs up '
              'to gemm-ip-gen only: no C simulation, synthesis or SCVerify.', flush=True)
    code, cmd = run_driver(cfg, env)
    mpath = PKG / 'integration_manifest.json'
    manifest = json.loads(mpath.read_text()) if mpath.is_file() else None
    v1 = latest_solution() if catapult else None
    text = summary(cfg, code, cmd, catapult, manifest, v1)
    logs = [('out/atlas.log', 'the full output of the ATLAS driver')]
    if not catapult or code != 0 or not v1:
        (OUT / 'summary.txt').write_text(text)
        print('=== summary (out/summary.txt) ===\n' + text, end='')
        show_files(generated(manifest) + [OUT / 'summary.txt'],
                   logs + [('out/project/', 'the raw ATLAS project (hls4ml, gemm_pkg/)')])
        if not catapult:
            print('[ERROR] No Catapult backend found on this machine: output/ is not changed (it holds the last '
                  'complete Catapult run).')
        elif code != 0:
            print(f'[ERROR] The ATLAS flow failed (exit {code}); see out/atlas.log. output/ is not changed.')
        else:
            print(f'[ERROR] Catapult made no solution in {PRJ / "myproject_prj"}; see out/atlas.log. output/ is not '
                  'changed.')
        sys.exit(1)
    before = {p.relative_to(OUTPUT).as_posix() for p in OUTPUT.rglob('*') if p.is_file()}
    written = write_output(v1, manifest)
    (OUTPUT / 'summary.txt').write_text(text)
    written.append('summary.txt')
    stale = sorted(before - set(written))
    print('=== summary (output/summary.txt) ===\n' + text, end='')
    show_files([OUTPUT / w for w in written],
               logs + [('out/project/', f'the raw ATLAS project; the Catapult solution is out/project/myproject_prj/'
                                        f'{v1.name}')])
    local = [w for w in written if ATLAS.parent.as_posix() in (OUTPUT / w).read_text(errors='replace')]
    if local:
        print(f'[WARNING] these files of output/ hold a local path of this machine: {", ".join(local)}')
    if stale:
        print(f'[WARNING] output/ holds {len(stale)} older files that this run did not write (not removed): '
              f'{", ".join(stale)}')


if __name__ == '__main__':
    main()
