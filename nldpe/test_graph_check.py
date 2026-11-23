"""Tests of the graph check (docs/atlas_support.md, stage 2). atlas/.venv has no pytest: run it as a module.

    cd atlas && .venv/bin/python -m nldpe.test_graph_check --out-dir <folder>
"""
import argparse
import contextlib
import io
import sys
import traceback

import numpy as np

import nldpe.test_passes as tp
from nldpe import graph_check as gc
from nldpe.models import mlp
from nldpe.passes import tiles


def sim_vs_oracle(M, K, N, mode, R, C, seed, low=-128, high=128):
    rng = np.random.default_rng(seed)
    W = rng.integers(low, high, (K, N)).astype(np.int8)
    X = rng.integers(low, high, (M, K)).astype(np.int8)
    sim = gc.sim_gemm(W, X, mode, tiles(K, R), tiles(N, C), R, C)
    assert sim.shape == (M, N) and sim.dtype == np.int8, (sim.shape, sim.dtype)
    assert np.array_equal(sim, gc.oracle_gemm(W, X, mode, R, C)), (M, K, N, mode, R, C, seed)


def test_gemm_shapes():
    R, C = 16, 8                                                     # a small crossbar: many tiles, fast
    for K in (1, R - 1, R, R + 1, 3 * R):
        for N in (1, C, C + 1, 2 * C + 3):
            for M in (1, 3):
                sim_vs_oracle(M, K, N, 'identity', R, C, seed=K * 100 + N * 10 + M)
                if K <= R:
                    sim_vs_oracle(M, K, N, 'relu', R, C, seed=K * 100 + N * 10 + M)


def test_gemm_extremes():
    R, C = 128, 64
    for value in (-128, 127):                                        # the largest sums of one sign
        W = np.full((R, C + 1), value, np.int8)
        X = np.full((2, R), -128, np.int8)
        for mode in ('identity', 'relu'):
            assert np.array_equal(gc.sim_gemm(W, X, mode, tiles(R, R), tiles(C + 1, C), R, C),
                                  gc.oracle_gemm(W, X, mode, R, C)), (value, mode)
    sim_vs_oracle(4, 300, 70, 'identity', R, C, seed=1)              # 3 x 2 tiles at 128 x 64


def test_fused_relu_is_the_acam_on_the_whole_sum():
    # s = 200: the fused GEMM drains trunc8(max(200, 0)) = -56; a ReLU after the byte would give max(-56, 0) = 0.
    W, X = np.array([[100], [100]], np.int8), np.array([[1, 1]], np.int8)
    for got in (gc.sim_gemm(W, X, 'relu', [(0, 2)], [(0, 1)], 128, 64), gc.oracle_gemm(W, X, 'relu', 128, 64)):
        assert got.tolist() == [[-56]], got
    assert np.maximum(gc.oracle_gemm(W, X, 'identity', 128, 64), 0).tolist() == [[0]]


def test_row_tiles_add_modulo_256():
    # K = 2 on R = 1: two row tiles of 100 each; the bytes add modulo 256: 200 -> -56, as trunc8(XW).
    W, X = np.array([[100], [100]], np.int8), np.array([[1, 1]], np.int8)
    assert gc.sim_gemm(W, X, 'identity', [(0, 1), (1, 2)], [(0, 1)], 1, 1).tolist() == [[-56]]
    assert gc.oracle_gemm(W, X, 'identity', 1, 1).tolist() == [[-56]]


def test_wrap8():
    assert gc.wrap8([0, 127, 128, 255, 256, -129, -128, 2 ** 20 + 3]).tolist() == [0, 127, -128, -1, 0, 127, -128, 3]


def test_model_inputs():
    xs = gc.model_inputs(4, 10)
    assert [n for n, _ in xs][:3] == ['all -128', 'all 0', 'all 127'] and len(xs) == 8
    assert all(x.shape == (4, 10) and x.dtype == np.int8 for _, x in xs)


def check_graph(model, name, R=128, C=64):
    g = tp.convert(model, name, R, C)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = gc.run(g)
    return g, ok, out.getvalue()


def test_example_equal():
    for rows, R, C in ((1, 128, 64), (4, 128, 64), (1, 64, 64)):
        _, ok, out = check_graph(mlp([96, 160, 48, 10], rows=rows), f'check_m{rows}_{R}x{C}', R, C)
        assert ok and 'EQUAL: every GEMM output, 8 inputs' in out and 'NOT EQUAL' not in out, out


def test_cycles_printed_from_the_kernel():
    _, ok, out = check_graph(mlp([96, 160, 48, 10], rows=64), 'check_m64')
    assert ok and 'gemm_fc1: [M, K, N] = [64, 96, 160]' in out, out
    assert 'latency 18, interval 10, 64 passes = 648' in out, out     # sim/kernel.py GEMM(core, 96, 160, relu)


def test_a_wrong_value_is_caught():
    g = tp.convert(mlp([96, 160, 48, 10]), 'check_wrong')
    real = gc.sim_gemm

    def off_by_one(W, X, *args):
        y = real(W, X, *args).copy()
        y[0, 0] = gc.wrap8(int(y[0, 0]) + 1)[()]
        return y
    gc.sim_gemm = off_by_one
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ok = gc.run(g)
    finally:
        gc.sim_gemm = real
    assert not ok and 'NOT EQUAL' in out.getvalue() and 'gemm_fc1: 1 of 160 differ' in out.getvalue(), out.getvalue()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=tp.OUT, help='the folder of the test projects (default: %(default)s)')
    tp.OUT = ap.parse_args().out_dir
    tests = [f for name, f in list(globals().items()) if name.startswith('test_')]
    failed = []
    for test in tests:
        try:
            test()
            print(f'PASS {test.__name__}')
        except Exception:
            failed.append(test.__name__)
            print(f'FAIL {test.__name__}')
            traceback.print_exc(file=sys.stdout)
    print(f"{len(tests) - len(failed)} of {len(tests)} passed" + (f"; failed: {', '.join(failed)}" if failed else ''))
    sys.exit(1 if failed else 0)
