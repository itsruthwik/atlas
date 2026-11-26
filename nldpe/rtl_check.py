"""The RTL check (docs/atlas_support.md, stage 4): each GEMM's core RTL in Icarus, against the graph check's values.

For every GEMM of the annotated graph, the IP package holds its simulation core (<layer>_core.v around gemm_top, which
is copied from rtl/), the crossbars' preload files and a testbench. The rows that the model inputs give this GEMM on
the NL-DPE simulator go through the core, back to back. Every output row must equal the simulator's (which the graph
check holds equal to the oracle), come CORE_LAT calls after its input row and carry out_last on row M - 1; no crossbar
and no core may raise its error flag. The VTR core is checked for its structure: yosys counts its crossbars, and
rtl/tools/lint_rtl.py finds no runtime product.
"""
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from nldpe import graph_check as gc


def hex_rows(X):
    """Rows of int8 codes as hex words, one per line: byte k of a row at bits 8k+7 .. 8k."""
    return '\n'.join(''.join(f'{int(v) & 0xFF:02x}' for v in row[::-1]) for row in np.asarray(X)) + '\n'


def row_codes(word, n):
    """The n int8 codes of a hex word the testbench prints (byte j at bits 8j+7 .. 8j)."""
    value = int(word, 16)
    return np.array([(value >> (8 * j)) & 0xFF for j in range(n)], np.uint8).view(np.int8)


def simulate(pkg, name, X, work, run_dir=None, **plusargs):
    """Run the core <name> of the package on the rows X in Icarus; return the testbench's record.

    plusargs: GAP, STALL_AT, STALL_LEN, RESET_AT (see <name>_tb.v). The record: 'ins' [(row, call)], 'outs' [(call,
    last, word)], 'resets' (the count of outputs before each reset), 'err' (the error flags), 'done'.
    run_dir: the simulator's working folder (default: the core's folder; SCVerify's Questa runs elsewhere).
    """
    pkg, work = Path(pkg), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / 'x.hex').write_text(hex_rows(X))
    vvp = work / f'{name}.vvp'
    build = subprocess.run(
        ['iverilog', '-g2012', f'-P{name}_tb.NROWS={len(X)}', '-o', str(vvp), f'{name}_tb.v', f'{name}_core.v',
         '../rtl_sim/gemm_top.v', '../rtl_sim/dpe_nldpe.v'], cwd=pkg / name, capture_output=True, text=True)
    if build.returncode:
        raise RuntimeError(f'iverilog failed for {name}:\n{build.stdout}{build.stderr}')
    args = [f'+X={work / "x.hex"}'] + [f'+{k}={v}' for k, v in plusargs.items()]
    out = subprocess.run(['vvp', '-n', str(vvp), *args], cwd=run_dir or pkg / name, capture_output=True,
                         text=True).stdout
    (work / f'{name}.log').write_text(out)
    rec = {'ins': [], 'outs': [], 'resets': [], 'err': None, 'done': False}
    for line in out.splitlines():
        f = line.split()
        if f[:1] == ['IN']:
            rec['ins'].append((int(f[1]), int(f[2])))
        elif f[:1] == ['OUT']:
            rec['outs'].append((int(f[1]), int(f[2]), f[3]))
        elif f[:1] == ['RESET']:
            rec['resets'].append((len(rec['ins']), len(rec['outs'])))
        elif f[:1] == ['ERR']:
            rec['err'] = int(f[1])
        elif f[:1] == ['DONE']:
            rec['done'] = True
    return rec


def crossbars_in_vtr_core(pkg, name):
    """The `dpe` instances yosys finds in the VTR core of <name>."""
    script = (f'read_verilog {name}/{name}_core_vtr.v rtl_vtr/gemm_top.v rtl_vtr/dpe_blackbox.v; '
              f'hierarchy -top {name}_core; proc; flatten; stat')
    out = subprocess.run(['yosys', '-p', script], cwd=pkg, capture_output=True, text=True).stdout
    found = re.search(r'^\s+dpe\s+(\d+)\s*$', out, re.M)
    return int(found.group(1)) if found else 0


def runtime_products(files):
    """rtl/tools/lint_rtl.py on the given files: the list of runtime products (empty: clean)."""
    spec = importlib.util.spec_from_file_location('lint_rtl', gc.ROOT / 'rtl' / 'tools' / 'lint_rtl.py')
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)
    return [(f.name, name, *p) for f in files for name, block in lint.modules(f.read_text())
            for p in lint.runtime_products(block)]


def run(hls_model, inputs=None):
    """Check every GEMM's core RTL against the graph check's values; print it all; True if all equal."""
    prj = Path(hls_model.config.get_output_dir())
    pkg = prj / 'gemm_pkg'
    cores = {c['name']: c for c in json.loads((pkg / 'integration_manifest.json').read_text())['cores']}
    nodes = gc.gemms(hls_model)
    M, K, _ = nodes[0].get_attr('nldpe_mkn')
    inputs = inputs or gc.model_inputs(M, K)
    sims = [gc.simulate(hls_model, x) for _, x in inputs]
    R, C = gc.size(hls_model)

    print(f'=== RTL check: {len(nodes)} cores around gemm_top in Icarus ({R} x {C} crossbars), against the simulator ===')
    ok = True
    for node in nodes:
        name = node.name
        m, k, n = node.get_attr('nldpe_mkn')
        X = np.concatenate([s[node.inputs[0]] for s in sims])            # the rows this GEMM gets, input after input
        want = np.concatenate([s[name] for s in sims])
        rec = simulate(pkg, name, X, prj / 'rtl_check' / name)
        got = np.array([row_codes(word, n) for _, _, word in rec['outs']]).reshape(-1, n)
        lat = cores[name]['predicted_cycles']['latency']
        lats = sorted({o[0] - i[1] for i, o in zip(rec['ins'], rec['outs'])})
        lasts = [o[1] for o in rec['outs']]
        differ = int((got != want).sum()) if got.shape == want.shape else want.size
        cycles = rec['outs'][m - 1][0] - rec['ins'][0][1] if len(rec['outs']) >= m else None
        tiles = len(node.get_attr('nldpe_k_tiles')) * len(node.get_attr('nldpe_n_tiles'))
        vtr = crossbars_in_vtr_core(pkg, name)
        good = (rec['done'] and rec['err'] == 0 and len(rec['ins']) == len(rec['outs']) == len(X) and differ == 0
                and lats == [lat] and lasts == ([0] * (m - 1) + [1]) * len(inputs) and vtr == tiles)
        ok &= good
        print(f'  {name}: [M, K, N] = [{m}, {k}, {n}], mode {node.get_attr("nldpe_mode")}: {len(rec["outs"])} of '
              f'{len(X)} rows, {differ} of {want.size} codes differ; latency {lats} calls (the package: {lat}); '
              f'{m} row(s) in {cycles} cycles (the package: {cores[name]["predicted_cycles"]["total_cycles"]}); '
              f'out_last {"on row M - 1" if lasts == ([0] * (m - 1) + [1]) * len(inputs) else "WRONG"}; error '
              f'flags {rec["err"]}; VTR core: {vtr} crossbars (the graph: {tiles})')
        print(f'    row 0: RTL {gc._codes(got[0]) if len(got) else "-"} | simulator {gc._codes(want[0])}')
    lint = runtime_products([pkg / n.name / f'{n.name}_core_vtr.v' for n in nodes])
    ok &= not lint
    print(f'  lint_rtl.py on the VTR cores: {len(lint)} runtime products' + (f': {lint}' if lint else ''))
    print(f'  {"EQUAL" if ok else "NOT EQUAL"}: every core in RTL against the simulator, {len(inputs)} inputs')
    return ok
