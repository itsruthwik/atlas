"""Tests of the NL-DPE core RTL and of the RTL check (docs/atlas_nldpe_ip.md, sections 2.3, 5 and 7).

    cd atlas && .venv/bin/python -m nldpe.test_rtl --out-dir <folder>

Every run is Icarus at 128 x 64 crossbars. A core is generated for a GEMM with seeded weights, driven by its own
testbench and compared with the oracle; then the whole flow through nldpe.rtl_check.
"""
import argparse
import json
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


def core(name, W, M, mode, wset=0):
    """A package folder with the core of W's shape at 128 x 64 and W as weight set `wset`; returns (folder, module,
    the instance's parameters)."""
    K, N = W.shape
    d = Path(tp.OUT) / 'cores' / name
    mod = rtl.module_name(K, N, R, C)
    for f in ('rtl_sim', 'rtl_vtr', 'weights'):
        (d / f).mkdir(parents=True, exist_ok=True)
    (d / 'rtl_sim' / f'{mod}.v').write_text(rtl.gen_core(K, N, R, C, sim=True, wdir=(d / 'weights').resolve()))
    (d / 'rtl_vtr' / f'{mod}.v').write_text(rtl.gen_core(K, N, R, C, sim=False))
    (d / 'rtl_sim' / f'{mod}_tb.v').write_text(rtl.gen_tb(K, N, R, C))
    weight_set(d, W, wset)
    rtl.copy_twins(d)
    return d, mod, {'M': M, 'MODE': rtl.MODE_CODE[mode], 'WSET': wset}


def weight_set(d, W, wset):
    """The preload files of W as weight set `wset` in d/weights."""
    v, h, _, _ = rtl.extents(*W.shape, R, C)
    for tv in range(v):
        for th in range(h):
            (d / 'weights' / rtl.hex_name(wset, tv, th)).write_text(rtl.gen_hex(W, tv, th, R, C))


def rows_of(rec, n, first=0):
    return np.array([rtl_check.row_codes(word, n) for _, _, word in rec['outs'][first:]]).reshape(-1, n)


def rand(M, K, N, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-128, 128, (K, N)).astype(np.int8), rng.integers(-128, 128, (M, K)).astype(np.int8)


def case(name, W, X, mode, M=1, **plusargs):
    """Run X through the core; check the count, the order, the values, out_last and the error flags."""
    d, mod, params = core(name, W, M, mode)
    rec = rtl_check.simulate(d, mod, X, d / 'run', params=params, **plusargs)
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
        d, mod, params = core(f'byte_{mode}_{x}', W, 1, mode)
        rec = rtl_check.simulate(d, mod, np.array([[x, x]], np.int8), d / 'run', params=params)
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
        d, mod, params = core(f'reset_{at}', W, 4, 'relu')
        rec = rtl_check.simulate(d, mod, X, d / 'run', params=params, RESET_AT=at)
        (ins_before, outs_before), = rec['resets']
        assert rec['done'] and rec['err'] == 0, (at, rec['err'])
        assert len(rec['ins']) - ins_before == len(rec['outs']) - outs_before == 4, (at, rec['ins'], rec['outs'])
        # after the reset every row comes again, in the fused mode: the mode is set again when rst falls
        assert np.array_equal(rows_of(rec, 65, first=outs_before), gc.oracle_gemm(W, X, 'relu', R, C)), at
        assert [o[1] for o in rec['outs'][outs_before:]] == [0, 0, 0, 1], (at, rec['outs'])


def test_rows_too_close_raise_the_error_flag():
    W, X = rand(3, 96, 64, 13)
    d, mod, params = core('too_close', W, 3, 'identity')
    rec = rtl_check.simulate(d, mod, X, d / 'run', params=params, GAP=9)   # I1: rows 9 calls apart
    assert rec['err'] != 0, rec


def test_preload_files_and_vtr_core():
    W, _ = rand(1, 160, 70, 14)
    d, mod, _ = core('files', W, 1, 'identity', wset=3)
    assert mod == 'gemm_128x64_160_70'
    tile = (d / 'weights' / 'w3_1_1.hex').read_text().split()          # crossbar (1, 1): rows 128.., columns 64..
    assert len(tile) == R * C
    got = np.array([int(b, 16) for b in tile], np.uint8).view(np.int8).reshape(R, C)
    assert np.array_equal(got[:32, :6], W[128:, 64:]) and not got[32:].any() and not got[:, 6:].any()
    for folder, files in (('rtl_sim', ('gemm_top.v', 'dpe_nldpe.v')), ('rtl_vtr', ('gemm_top.v', 'dpe_blackbox.v'))):
        for f in files:                                               # the twins: byte for byte from rtl/
            assert (d / folder / f).read_bytes() == (gc.ROOT / 'rtl' / folder[4:] / f).read_bytes(), (folder, f)
    assert rtl_check.crossbars_in_vtr_core(d, mod) == 4               # 2 x 2
    assert rtl_check.runtime_products([d / 'rtl_vtr' / f'{mod}.v']) == []
    vtr = (d / 'rtl_vtr' / f'{mod}.v').read_text()
    assert 'readmemh' not in vtr and 'mode_q' not in vtr and 'weight_en' not in vtr      # no preload, no sim ports
    assert f'module {mod} #(' in vtr and 'parameter integer WSET' in vtr                # the same parameters
    raises = 0
    W129, W4 = np.zeros((129, 4), np.int8), np.zeros((4, 4), np.int8)
    for bad in (lambda: pkg.gen_header('g', 1, 129, 4, R, C, 'relu', W129),             # a fused ReLU with K > R
                lambda: pkg.gen_header('g', 1, 4, 4, R, C, 'tanh', W4)):
        try:
            bad()
        except ValueError:
            raises += 1
    assert raises == 2


def test_core_finds_its_preload_from_another_folder():
    """SCVerify's Questa runs in the project folder: a package's core names its weights folder by absolute path."""
    W, X = rand(1, 160, 70, 21)
    want = gc.oracle_gemm(W, X, 'identity', R, C)
    d, mod, params = core('abs_hex', W, 1, 'identity')
    folder = (d / 'weights').resolve().as_posix()
    text = (d / 'rtl_sim' / f'{mod}.v').read_text()
    assert f'localparam WDIR = "{folder}";' in text and text.count('$readmemh(') == 4      # 2 x 2 crossbars
    rec = rtl_check.simulate(d, mod, X, d / 'run_abs', params=params, run_dir=d / 'run_abs')
    assert rec['done'] and rec['err'] == 0 and np.array_equal(rows_of(rec, 70), want)
    # a relative folder: the first cosim's failure, no weights from another folder
    (d / 'rtl_sim' / f'{mod}.v').write_text(rtl.gen_core(160, 70, R, C, sim=True, wdir='weights'))
    rec = rtl_check.simulate(d, mod, X, d / 'run_rel', params=params, run_dir=d / 'run_rel')
    words = [word for _, _, word in rec['outs']]
    assert any('x' in w.lower() for w in words) or not np.array_equal(rows_of(rec, 70), want)


def test_one_module_for_each_shape():
    """One module gemm_128x64_96_70 for two GEMMs: WSET selects the weights and MODE the mode of each instance."""
    (W0, X), (W1, _) = rand(2, 96, 70, 31), rand(2, 96, 70, 32)
    d, mod, _ = core('shared', W0, 2, 'relu', wset=0)
    weight_set(d, W1, 1)
    assert rtl.gen_core(96, 70, R, C, wdir='w') == rtl.gen_core(96, 70, R, C, wdir='w')   # nothing per GEMM
    for W, wset, mode in ((W0, 0, 'relu'), (W1, 1, 'identity'), (W1, 1, 'relu'), (W0, 0, 'identity')):
        params = {'M': 2, 'MODE': rtl.MODE_CODE[mode], 'WSET': wset}
        rec = rtl_check.simulate(d, mod, X, d / f'run_{wset}_{mode}', params=params)
        assert rec['done'] and rec['err'] == 0, (wset, mode, rec['err'])
        assert np.array_equal(rows_of(rec, 70), gc.oracle_gemm(W, X, mode, R, C)), (wset, mode)
        assert [o[1] for o in rec['outs']] == [0, 1], rec['outs']


def test_bad_parameters_stop_the_simulation():
    """MODE must be 0 or 1, and a fused ReLU (MODE 1) needs one row tile: the simulation core stops at time 0."""
    for K, mode_code in ((129, 1), (96, 2), (96, -1)):
        W, X = rand(1, K, 8, K)
        d, mod, params = core(f'bad_{K}_{mode_code}', W, 1, 'identity')
        rec = rtl_check.simulate(d, mod, X, d / 'run', params=dict(params, MODE=mode_code))
        assert not rec['done'] and not rec['outs'] and f'ERROR {mod}' in rec['log'], (K, mode_code, rec['log'])


def test_same_shape_gemms_share_a_core():
    """A model with two GEMMs [1, 96, 96]: one core file, two instances (WSET 0 and 1), each equal to the simulator."""
    g = package(mlp([96, 96, 96, 10]), 'rtl_same_shape')
    pkg_dir = Path(g.config.get_output_dir()) / 'gemm_pkg'
    cores = json.loads((pkg_dir / 'integration_manifest.json').read_text())['cores']
    shared = [c for c in cores if c['entity'] == 'gemm_128x64_96_96']
    assert [c['parameters']['WSET'] for c in shared] == [0, 1] and len({c['entity'] for c in cores}) == 2, cores
    assert sorted(f.name for f in (pkg_dir / 'rtl_sim').glob('gemm_128x64_*.v')) == [
        'gemm_128x64_96_10.v', 'gemm_128x64_96_10_tb.v', 'gemm_128x64_96_96.v', 'gemm_128x64_96_96_tb.v']
    tcl = (pkg_dir / 'catapult_gemm_blackboxes.tcl').read_text()
    assert tcl.count('gemm_128x64_96_96.v') == 1 and tcl.count('gemm_128x64_96_10.v') == 1, tcl
    for c in cores:
        assert c['header'] == f'{c["entity"]}_w{c["parameters"]["WSET"]}.h', c
        h = (pkg_dir / c['header']).read_text()
        assert f'class {c["ccore"]} ' in h and 'gemm_fc' not in h, c['name']        # no layer name in the header
        p = c['parameters']
        core_file = (pkg_dir / 'rtl_sim' / f'{c["entity"]}.v').resolve().as_posix()   # Catapult: from the header
        assert f'.verilog_files("{core_file}")' in h and Path(core_file).is_file(), c['name']
        assert (f'.entity("{c["entity"]}")' in h and f'.parameter("M", {p["M"]})' in h
                and f'.parameter("MODE", {p["MODE"]})' in h and f'.parameter("WSET", {p["WSET"]})' in h), c['name']
    inputs = gc.model_inputs(1, 96)
    sims = [gc.simulate(g, x) for _, x in inputs]
    for node in gc.gemms(g):
        c = next(c for c in cores if c['name'] == node.name)
        X = np.concatenate([s[node.inputs[0]] for s in sims])
        rec = rtl_check.simulate(pkg_dir, c['entity'], X, pkg_dir.parent / 'rtl_same' / node.name,
                                 params=c['parameters'])
        assert rec['done'] and rec['err'] == 0, node.name
        assert np.array_equal(rows_of(rec, c['n']), np.concatenate([s[node.name] for s in sims])), node.name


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
    assert ("gemm_fc1: [M, K, N] = [4, 96, 160], mode relu -> gemm_128x64_96_160 #{'M': 4, 'MODE': 1, 'WSET': 0}: "
            "32 of 32 rows, 0 of 5120 codes differ; latency [20]") in out, out
    assert '4 row(s) in 50 cycles (the package: 50)' in out and '4 row(s) in 51 cycles (the package: 51)' in out, out
    assert out.count('out_last on row M - 1') == 3 and 'VTR core: 3 crossbars (the graph: 3)' in out, out


def test_a_wrong_weight_is_caught():
    g, ok, _ = flow(mlp([96, 160, 48, 10]), 'rtl_wrong_weight')
    assert ok
    f = Path(g.config.get_output_dir()) / 'gemm_pkg' / 'weights' / 'w2_0_0.hex'     # gemm_fc3: the third GEMM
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
