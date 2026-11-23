"""The graph check (docs/atlas_support.md, stage 2): the annotated graph on the NL-DPE simulator, against the oracle.

Every model input goes through the graph's nodes in order. A GEMM [M, K, N] is built from the simulator's objects
(sim/, only read): one Core per crossbar of its annotated tiles, programmed with its block of W in the GEMM's mode;
the M rows of the input run through them as M passes, and the row tiles' bytes add modulo 256. Its cycles are the
simulator's GEMM kernel, GEMM(core, K, N, mode).cycles(M). The oracle (rtl/oracle/, only read) computes the same graph
from the same input, and every GEMM's output must be equal. A soft-logic ReLU is max(x, 0) on both sides.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]       # nl-dpe-fpl, of which atlas is a submodule
for _p in (ROOT / 'sim', ROOT / 'rtl' / 'oracle'):
    sys.path.insert(0, str(_p))
import gemm_ref  # noqa: E402
import nldpe_ref  # noqa: E402
from core import Core  # noqa: E402
from kernel import GEMM  # noqa: E402

from nldpe.passes import is_relu  # noqa: E402


def wrap8(s):
    """The low byte of each integer, as a signed 8-bit code (the modulo-256 sum of gemm_top's tree)."""
    return (np.asarray(s, np.int64) & 0xFF).astype(np.uint8).view(np.int8)


def sim_gemm(W, X, mode, k_tiles, n_tiles, R, C):
    """Y [M, N] of a GEMM on the simulator: a Core per tile (i, j) holds W[k tile i, n tile j]; X's M rows are M passes."""
    Y = np.zeros((X.shape[0], W.shape[1]), np.int64)
    for k0, k1 in k_tiles:
        for n0, n1 in n_tiles:
            core = Core('nl_dpe', R, C)
            core.program(W[k0:k1, n0:n1], mode)
            for m, x in enumerate(X):
                out, _ = core.run(x[k0:k1])
                Y[m, n0:n1] += out[:n1 - n0]
    return wrap8(Y)


def oracle_gemm(W, X, mode, R, C):
    """Y [M, N] of the same GEMM by the oracle. A fused ReLU has one row tile: its ACAM sees the whole sum."""
    if mode == 'relu':
        assert W.shape[0] <= R, 'a fused ReLU needs K <= R'
        return nldpe_ref.acam_transform(nldpe_ref.compute_y(W, X), nldpe_ref.MODE_ACTIVATION)
    return gemm_ref.compute_gemm(W, X, R, C)[1]


def weights(node):
    """W [K, N] of a GEMM node as int8 codes (hls4ml keeps a Dense's weights as N x K)."""
    data = node.get_weights('weight').data
    W = data.T if node.get_attr('_weights_transposed_for_gemm') else data
    _, K, N = node.get_attr('nldpe_mkn')
    assert W.shape == (K, N), f'{node.name}: weights {W.shape}, expected [K, N] = [{K}, {N}]'
    assert np.array_equal(W, np.round(W)) and W.min() >= -128 and W.max() <= 127, f'{node.name}: not 8-bit codes'
    return W.astype(np.int8)


def run_graph(graph, x, gemm):
    """The value of every node for one model input x [M, K]; gemm(node, X) computes each GEMM."""
    values = {}
    for node in graph.graph.values():
        if node.class_name == 'Input':
            v = x
        elif node.get_attr('nldpe_mkn'):
            v = gemm(node, values[node.inputs[0]])
        elif is_relu(node):
            v = np.maximum(values[node.inputs[0]], 0)
        else:
            raise ValueError(f'{node.name}: the graph check runs Input, GEMM and ReLU nodes, not {node.class_name}')
        values[node.name] = values[node.outputs[0]] = v
    return values


def size(graph):
    """(R, C) of the graph's crossbars."""
    s = graph.config.config['HLSConfig']['Model']['NLDPE']
    return s['Rows'], s['Cols']


def gemms(graph):
    return [n for n in graph.graph.values() if n.get_attr('nldpe_mkn')]


def simulate(graph, x):
    """The value of every node on the NL-DPE simulator for one model input x [M, K]."""
    R, C = size(graph)
    return run_graph(graph, x, lambda node, X: sim_gemm(
        weights(node), X, node.get_attr('nldpe_mode'), node.get_attr('nldpe_k_tiles'), node.get_attr('nldpe_n_tiles'),
        R, C))


def model_inputs(M, K, seed=0, draws=5):
    """The model inputs, each M x K: all -128, all 0, all 127, then seeded draws over the whole 8-bit range."""
    rng = np.random.default_rng(seed)
    named = [('all -128', np.full((M, K), -128)), ('all 0', np.zeros((M, K))), ('all 127', np.full((M, K), 127))]
    named += [(f'seeded {i}', rng.integers(-128, 128, (M, K))) for i in range(draws)]
    return [(name, x.astype(np.int8)) for name, x in named]


def _codes(a, n=8):
    a = np.asarray(a).ravel()
    return ' '.join(f'{v:4d}' for v in a[:n]) + (' ...' if a.size > n else '')


def run(graph, inputs=None):
    """Check every GEMM of the annotated graph on the simulator against the oracle; print it all; True if equal."""
    R, C = size(graph)
    nodes = gemms(graph)
    W = {n.name: weights(n) for n in nodes}
    M, K, _ = nodes[0].get_attr('nldpe_mkn')
    inputs = inputs or model_inputs(M, K)

    print(f'=== Graph check: {len(nodes)} GEMMs on the NL-DPE simulator ({R} x {C}), against the oracle ===')
    for n in nodes:
        m, k, nn = n.get_attr('nldpe_mkn')
        kernel = GEMM(Core('nl_dpe', R, C), k, nn, n.get_attr('nldpe_mode'))
        print(f'  {n.name}: [M, K, N] = [{m}, {k}, {nn}], {len(n.get_attr("nldpe_k_tiles"))} x '
              f'{len(n.get_attr("nldpe_n_tiles"))} crossbars, mode {n.get_attr("nldpe_mode")}; cycles (simulator '
              f'estimate): latency {kernel.latency}, interval {kernel.interval}, {m} pass{"es" if m > 1 else ""} '
              f'= {kernel.cycles(m)}')
        print(f'    W [{k}, {nn}], codes {W[n.name].min()} .. {W[n.name].max()}; row 0: {_codes(W[n.name][0])}')

    def oracle(node, X):
        return oracle_gemm(W[node.name], X, node.get_attr('nldpe_mode'), R, C)

    last, ok = list(graph.graph)[-1], True
    for name, x in inputs:
        sim, ora = simulate(graph, x), run_graph(graph, x, oracle)
        differ = {n.name: int((sim[n.name] != ora[n.name]).sum()) for n in nodes}
        ok &= not any(differ.values())
        print(f'  input {name:<9} X [{x.shape[0]}, {x.shape[1]}] row 0: {_codes(x[0])}')
        print('    ' + ', '.join(f'{g}: {d} of {sim[g].size} differ' for g, d in differ.items()))
        print(f'    output {last} row 0: simulator {_codes(sim[last][0])} | oracle {_codes(ora[last][0])}')
    print(f'  {"EQUAL" if ok else "NOT EQUAL"}: every GEMM output, {len(inputs)} inputs')
    return ok
