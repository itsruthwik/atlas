"""Tests of the NL-DPE core RTL and of the RTL check (docs/atlas_nldpe_ip.md, sections 2.3, 5 and 7).

    cd atlas && .venv/bin/python -m nldpe.test_rtl --out-dir <folder>

Every run is Icarus at 128 x 64 crossbars. A core is generated for a GEMM with seeded weights, driven by its own
testbench and compared with the oracle; then the whole flow through nldpe.rtl_check.
"""
import argparse
import contextlib
import io
import sys
import traceback
from pathlib import Path

import numpy as np
from targets.nldpe import package as pkg
from targets.nldpe import rtl

import nldpe.test_passes as tp
from nldpe import graph_check as gc, rtl_check
from nldpe.models import mlp
from nldpe.test_csim import package

R, C = 128, 64


def core(name, W, M, mode):
    """A package folder with the core of the GEMM (W, M, mode) at 128 x 64; returns the folder."""
    K, N = W.shape
    d = Path(tp.OUT) / 'cores' / name
    (d / 'dut').mkdir(parents=True, exist_ok=True)
    (d / 'dut' / 'dut_core.v').write_text(rtl.gen_core('dut', M, K, N, R, C, mode, sim=True))
    (d / 'dut' / 'dut_core_vtr.v').write_text(rtl.gen_core('dut', M, K, N, R, C, mode, sim=False))
    (d / 'dut' / 'dut_tb.v').write_text(rtl.gen_tb('dut', K, N, R, C))
    v, h, _, _ = rtl.extents(K, N, R, C)
    for tv in range(v):
        for th in range(h):
            (d / 'dut' / f'dut_w_{tv}_{th}.hex').write_text(rtl.gen_hex(W, tv, th, R, C))
    rtl.copy_twins(d)
    return d


def rows_of(rec, n, first=0):
    return np.array([rtl_check.row_codes(word, n) for _, _, word in rec['outs'][first:]]).reshape(-1, n)


def rand(M, K, N, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-128, 128, (K, N)).astype(np.int8), rng.integers(-128, 128, (M, K)).astype(np.int8)


def case(name, W, X, mode, M=1, **plusargs):
    """Run X through the core; check the count, the order, the values, out_last and the error flags."""
    d = core(name, W, M, mode)
    rec = rtl_check.simulate(d, 'dut', X, d / 'run', **plusargs)
    want = gc.oracle_gemm(W, X, mode, R, C)
    assert rec['done'] and rec['err'] == 0, (name, rec['done'], rec['err'])
    assert len(rec['ins']) == len(rec['outs']) == len(X), (name, len(rec['ins']), len(rec['outs']))
    assert np.array_equal(rows_of(rec, W.shape[1]), want), name
    assert [o[1] for o in rec['outs']] == ([0] * (M - 1) + [1]) * (len(X) // M), (name, [o[1] for o in rec['outs']])
    return d, rec


def test_shapes_modes_and_latency():
    for M, K, N, mode in ((1, 1, 1, 'identity'), (1, 1, 1, 'relu'), (3, 128, 64, 'relu'), (3, 128, 65, 'relu'),
                          (2, 127, 129, 'identity'), (3, 129, 64, 'identity'), (2, 300, 70, 'identity')):
        W, X = rand(M, K, N, K * 1000 + N)
        _, rec = case(f'shape_{M}_{K}_{N}_{mode}', W, X, mode, M=M)
        lat = pkg.geometry(M, K, N, R, C)['core_lat']                # 20, 21 or 22: the package's value
        assert [o[0] - i[1] for i, o in zip(rec['ins'], rec['outs'])] == [lat] * M, (K, N, rec['ins'], rec['outs'])
        assert [i[1] for i in rec['ins']] == [10 * m for m in range(M)], rec['ins']     # a row every 10 calls


def test_extreme_sums():
    for value in (-128, 127):                                         # the largest sums of each sign: K = R
        for mode in ('identity', 'relu'):
            case(f'extreme_{value}_{mode}', np.full((R, C + 1), value, np.int8),
                 np.array([[-128] * R, [127] * R], np.int8), mode, M=2)


def test_fused_relu_byte():
    # s = 200 gives trunc8(max(200, 0)) = -56; s = -200 gives 0 fused and 56 not fused.
    W = np.array([[100], [100]], np.int8)
    for x, mode, want in ((1, 'relu', -56), (1, 'identity', -56), (-1, 'relu', 0), (-1, 'identity', 56)):
        d = core(f'byte_{mode}_{x}', W, 1, mode)
        rec = rtl_check.simulate(d, 'dut', np.array([[x, x]], np.int8), d / 'run')
        assert rec['err'] == 0 and rows_of(rec, 1).tolist() == [[want]], (x, mode, rec)


def test_out_last_with_several_inputs():
    W, X = rand(12, 96, 70, 5)                                        # 3 model inputs of M = 4 rows
    case('m4_three_inputs', W, X, 'relu', M=4)


def test_stalls_lose_no_row():
    W, X = rand(6, 160, 70, 9)                                        # V = 2: latency 21, 3 rows in flight
    for at, length in ((1, 1), (5, 3), (12, 25), (20, 60), (21, 7), (33, 200), (0, 40)):
        case(f'stall_{at}_{length}', W, X, 'identity', M=6, STALL_AT=at, STALL_LEN=length)
    Wr, Xr = rand(6, 128, 65, 10)                                     # the fused mode, two column tiles
    case('stall_relu', Wr, Xr, 'relu', M=6, STALL_AT=18, STALL_LEN=45)


def test_slower_rows():
    W, X = rand(4, 96, 64, 11)
    _, rec = case('gap_17', W, X, 'relu', M=4, GAP=17)
    assert [i[1] for i in rec['ins']] == [17 * m for m in range(4)], rec['ins']
    assert [o[0] - i[1] for i, o in zip(rec['ins'], rec['outs'])] == [20] * 4, rec['outs']


def test_reset_in_the_middle_of_a_row():
    W, X = rand(4, 128, 65, 12)
    for at in (2, 6, 14, 22, 27):                                     # in the burst, in the pass, in the drain, after
        d = core(f'reset_{at}', W, 4, 'relu')
        rec = rtl_check.simulate(d, 'dut', X, d / 'run', RESET_AT=at)
        (ins_before, outs_before), = rec['resets']
        assert rec['done'] and rec['err'] == 0, (at, rec['err'])
        assert len(rec['ins']) - ins_before == len(rec['outs']) - outs_before == 4, (at, rec['ins'], rec['outs'])
        # after the reset every row comes again, in the fused mode: the mode is set again when rst falls
        assert np.array_equal(rows_of(rec, 65, first=outs_before), gc.oracle_gemm(W, X, 'relu', R, C)), at
        assert [o[1] for o in rec['outs'][outs_before:]] == [0, 0, 0, 1], (at, rec['outs'])


def test_rows_too_close_raise_the_error_flag():
    W, X = rand(3, 96, 64, 13)
    d = core('too_close', W, 3, 'identity')
    rec = rtl_check.simulate(d, 'dut', X, d / 'run', GAP=9)           # I1: rows 9 calls apart
    assert rec['err'] != 0, rec


def test_preload_files_and_vtr_core():
    W, _ = rand(1, 160, 70, 14)
    d = core('files', W, 1, 'identity')
    tile = (d / 'dut' / 'dut_w_1_1.hex').read_text().split()          # crossbar (1, 1): rows 128.., columns 64..
    assert len(tile) == R * C
    got = np.array([int(b, 16) for b in tile], np.uint8).view(np.int8).reshape(R, C)
    assert np.array_equal(got[:32, :6], W[128:, 64:]) and not got[32:].any() and not got[:, 6:].any()
    for folder, files in (('rtl_sim', ('gemm_top.v', 'dpe_nldpe.v')), ('rtl_vtr', ('gemm_top.v', 'dpe_blackbox.v'))):
        for f in files:                                               # the twins: byte for byte from rtl/
            assert (d / folder / f).read_bytes() == (gc.ROOT / 'rtl' / folder[4:] / f).read_bytes(), (folder, f)
    assert rtl_check.crossbars_in_vtr_core(d, 'dut') == 4             # 2 x 2
    assert rtl_check.runtime_products([d / 'dut' / 'dut_core_vtr.v']) == []
    vtr = (d / 'dut' / 'dut_core_vtr.v').read_text()
    assert 'readmemh' not in vtr and 'mode_q' not in vtr and 'weight_en' not in vtr      # no preload, no sim ports
    raises = 0
    for bad in (lambda: rtl.gen_core('g', 1, 129, 4, R, C, 'relu'), lambda: rtl.gen_core('g', 1, 4, 4, R, C, 'tanh')):
        try:
            bad()
        except ValueError:
            raises += 1
    assert raises == 2


def test_core_finds_its_preload_from_another_folder():
    """SCVerify's Questa runs in the project folder: a package's core names its hex files by absolute path."""
    W, X = rand(1, 160, 70, 21)
    want = gc.oracle_gemm(W, X, 'identity', R, C)
    d = core('abs_hex', W, 1, 'identity')                             # core() writes the bare file names
    assert '$readmemh("dut_w_1_1.hex"' in (d / 'dut' / 'dut_core.v').read_text()
    rec = rtl_check.simulate(d, 'dut', X, d / 'run_rel', run_dir=d / 'run_rel')
    words = [word for _, _, word in rec['outs']]                      # the first cosim's failure: no weights
    assert any('x' in w.lower() for w in words) or not np.array_equal(rows_of(rec, 70), want)
    text = rtl.gen_core('dut', 1, 160, 70, R, C, 'identity', sim=True, hex_dir=d / 'dut')
    folder = (d / 'dut').resolve().as_posix()
    assert text.count(f'$readmemh("{folder}/dut_w_') == 4 and text.count('$readmemh(') == 4      # 2 x 2 crossbars
    (d / 'dut' / 'dut_core.v').write_text(text)
    rec = rtl_check.simulate(d, 'dut', X, d / 'run_abs', run_dir=d / 'run_abs')
    assert rec['done'] and rec['err'] == 0 and np.array_equal(rows_of(rec, 70), want)
    assert 'readmemh' not in rtl.gen_core('dut', 1, 160, 70, R, C, 'identity', sim=False, hex_dir=d / 'dut')


def test_hex_helpers():
    X = np.array([[1, -1, 127, -128], [0, 2, 3, 4]], np.int8)
    assert rtl_check.hex_rows(X) == '807fff01\n04030200\n'
    assert rtl_check.row_codes('807fff01', 4).tolist() == [1, -1, 127, -128]
    assert rtl_check.row_codes('1', 3).tolist() == [1, 0, 0]          # the testbench prints no leading zeros


def flow(model, name):
    g = package(model, name)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = rtl_check.run(g)
    return g, ok, out.getvalue()


def test_flow_equal():
    _, ok, out = flow(mlp([96, 160, 48, 10], rows=4), 'rtl_m4')
    assert ok and 'EQUAL: every core in RTL' in out and 'NOT EQUAL' not in out, out
    assert 'gemm_fc1: [M, K, N] = [4, 96, 160], mode relu: 32 of 32 rows, 0 of 5120 codes differ; latency [20]' in out, out
    assert '4 row(s) in 50 cycles (the package: 50)' in out and '4 row(s) in 51 cycles (the package: 51)' in out, out
    assert out.count('out_last on row M - 1') == 3 and 'VTR core: 3 crossbars (the graph: 3)' in out, out


def test_a_wrong_weight_is_caught():
    g, ok, _ = flow(mlp([96, 160, 48, 10]), 'rtl_wrong_weight')
    assert ok
    f = Path(g.config.get_output_dir()) / 'gemm_pkg' / 'gemm_fc3' / 'gemm_fc3_w_0_0.hex'
    lines = f.read_text().split('\n')
    lines[0] = f'{(int(lines[0], 16) + 1) & 0xFF:02x}'                # one weight of the last GEMM, off by one
    f.write_text('\n'.join(lines))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = rtl_check.run(g)
    assert not ok and 'NOT EQUAL' in out.getvalue(), out.getvalue()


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
