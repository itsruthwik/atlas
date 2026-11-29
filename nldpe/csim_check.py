"""The C simulation check (docs/atlas_support.md, stage 4): the generated HLS code with our IP package, run in C.

hls4ml compiles the project with g++ and the package (GEMM_IP_CFLAGS = -DGEMM_IP_HEADER -I gemm_pkg), so every GEMM
call of the generated code runs the C++ model of NL-DPE in its ccore class (gemm_<R>x<C>_<K>_<N>_w<WSET>_ccore, the
manifest's 'ccore'). The model inputs of the graph
check go through hls4ml's trace(); each GEMM's output and the model output must equal the graph check's values (the
NL-DPE simulator's, which the graph check holds equal to the oracle). No Catapult.
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from nldpe import graph_check as gc


def trace_with_package(hls_model, X):
    """hls4ml's trace() of the inputs X, built with the IP package; returns (model output, traces, the library)."""
    pkg = Path(hls_model.config.get_output_dir()) / 'gemm_pkg'
    if not (pkg / 'gemm_ip_combined.h').is_file():
        raise ValueError(f'{pkg} has no IP package: run atlas through gemm-ip-gen first (stop_after_package)')
    for node in gc.gemms(hls_model):
        node.set_attr('trace', True)                    # trace() keeps the output of each layer marked so
    os.environ['GEMM_IP_CFLAGS'] = f'-DGEMM_IP_HEADER -I{pkg}'
    try:
        y, trace = hls_model.trace(X)                   # writes the project again (the writer keeps the mode), g++, runs
    finally:
        del os.environ['GEMM_IP_CFLAGS']
    return y, trace, Path(hls_model._top_function_lib._name)


def cores_in(lib):
    """The ccore classes whose state the library holds: the proof that the IP's C++ model is linked in."""
    out = subprocess.run(['nm', '-C', str(lib)], capture_output=True, text=True, check=True).stdout
    return {word.split('::')[1] for line in out.splitlines() for word in line.split()
            if word.startswith('nnet::') and '_ccore::' in word}


def run(hls_model, inputs=None):
    """Check the generated code in C against the graph check's values; print it all; True if equal."""
    nodes = gc.gemms(hls_model)
    M, K, _ = nodes[0].get_attr('nldpe_mkn')
    inputs = inputs or gc.model_inputs(M, K)
    last = list(hls_model.graph)[-1]

    X = np.stack([x for _, x in inputs]).astype(np.float64)             # the codes, as hls4ml's input values
    y, trace, lib = trace_with_package(hls_model, X.reshape(len(inputs), -1) if M == 1 else X)
    y = np.asarray(y).reshape(len(inputs), -1)
    linked = cores_in(lib)
    pkg = Path(hls_model.config.get_output_dir()) / 'gemm_pkg'
    ccore = {c['name']: c['ccore'] for c in json.loads((pkg / 'integration_manifest.json').read_text())['cores']}
    missing = [n.name for n in nodes if ccore.get(n.name) not in linked]
    print(f'=== C simulation: the generated HLS code with the NL-DPE IP package ({lib.name}) ===')
    print(f"  C++ models linked: {', '.join(sorted(linked)) or 'none'}")
    if missing:
        print(f"  NOT EQUAL: the library has no C++ model for {', '.join(missing)} (hls4ml's own GEMM model ran)")
        return False

    ok = True
    for i, (name, x) in enumerate(inputs):
        sim = gc.simulate(hls_model, x)
        c = {g.name: np.asarray(trace[g.name][i]).reshape(sim[g.name].shape) for g in nodes if g.name in trace}
        absent = [g.name for g in nodes if g.name not in c]
        differ = {n: int((c[n] != sim[n]).sum()) for n in c}
        out = y[i].reshape(sim[last].shape)
        differ[f'model output ({last})'] = int((out != sim[last]).sum())
        ok &= not absent and not any(differ.values())
        print(f'  input {name:<9} X [{x.shape[0]}, {x.shape[1]}] row 0: {gc._codes(x[0])}')
        print('    ' + ', '.join(f'{n}: {d} differ' for n, d in differ.items())
              + (f"; NO TRACE of {', '.join(absent)}" if absent else ''))
        print(f'    output {last} row 0: C {gc._codes(out[0].astype(int))} | simulator {gc._codes(sim[last][0])}')
    print(f'  {"EQUAL" if ok else "NOT EQUAL"}: every GEMM output in C against the simulator, {len(inputs)} inputs')
    return ok
