"""Tests of the NL-DPE IP target's C++ side and of the C simulation check (docs/atlas_nldpe_ip.md, step 5).

    cd atlas && .venv/bin/python -m nldpe.test_csim --out-dir <folder>

The C++ model is tested alone first: a small harness (g++, ac_types) includes a generated header, drives the stream
entry and the ccore's run() directly, and the outputs are compared with the oracle and with the call protocol
(invariants I1 to I4 of the design doc). Then the whole flow, through hls4ml.
"""
import argparse
import contextlib
import io
import re
import subprocess
import sys
import traceback
from pathlib import Path

import hls4ml
import numpy as np
from gemm_ip.registry import TARGETS, load_target, supported_tools
from targets.nldpe import package as pkg

import nldpe.test_passes as tp
from nldpe import csim_check, graph_check as gc, passes
from nldpe.models import mlp
from nldpe.passes import tiles
from run_atlas_flow import run_atlas_flow

AC_TYPES = Path(hls4ml.__file__).parent / 'templates' / 'catapult' / 'ac_types' / 'include'

HARNESS = r"""// Test harness of one NL-DPE GEMM IP header (dut.h): the stream entry, and the ccore's run() directly.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "ac_int.h"
#include "ac_fixed.h"
#include "ac_channel.h"
namespace nnet {
template <class T, unsigned N> struct array {
    typedef T value_type;
    static const unsigned size = N;
    T data[N];
    T &operator[](unsigned i) { return data[i]; }
};
}
#include "dut.h"
struct config { static const unsigned gemm_m = M_, gemm_k = K_, gemm_n = N_; };
typedef nnet::array<ac_fixed<8, 8, true>, K_> a_t;
typedef nnet::array<ac_fixed<8, 8, true>, N_> r_t;
static int x[M_][K_];
int main(int argc, char **argv) {
    for (int m = 0; m < M_; m++)
        for (int k = 0; k < K_; k++)
            if (scanf("%d", &x[m][k]) != 1) return 2;
    if (!strcmp(argv[1], "entry")) {                 // M rows through the stream entry: prints M rows of N codes
        ac_channel<a_t> a;
        ac_channel<r_t> r;
        for (int m = 0; m < M_; m++) {
            a_t beat;
            for (int k = 0; k < K_; k++) beat[k] = x[m][k];
            a.write(beat);
        }
        nnet::dut_stream_const_weights<a_t, r_t, config>(a, r);
        while (r.available(1)) {
            r_t o = r.read();
            for (int n = 0; n < N_; n++) printf("%d ", o[n].to_int());
            printf("\n");
        }
    } else {                                         // "core <gap>": row m at call 3 + gap m; prints "t last y..."
        int gap = atoi(argv[2]);
        nnet::dut_ccore core;
        for (int t = 0, m = 0; t < 3 + gap * (M_ - 1) + LAT_ + 5; t++) {
            ac_int<8 * K_, false> a_row = 0;
            bool feed = m < M_ && t == 3 + gap * m;
            if (feed) {
                for (int k = 0; k < K_; k++) a_row.set_slc(8 * k, ac_int<8, true>(x[m][k]));
                m++;
            }
            ac_int<8 * N_, false> c;
            ac_int<1, false> v, l;
            core.run(a_row, feed, c, v, l);
            if (v) {
                printf("%d %d", t, (int)l);
                for (int n = 0; n < N_; n++) printf(" %d", ac_int<8, true>(c.slc<8>(8 * n)).to_int());
                printf("\n");
            }
        }
    }
    return 0;
}
"""


def raises(run, text, error=ValueError):
    try:
        run()
    except error as e:
        assert text in str(e), f'the error does not say {text!r}: {e}'
        return
    raise AssertionError(f'no {error.__name__} ({text!r})')


def build(name, W, M, mode, R, C):
    """Compile the harness for the GEMM (W, M, mode) on R x C crossbars; return the binary and the latency."""
    K, N = W.shape
    d = Path(tp.OUT) / 'cxx' / name
    d.mkdir(parents=True, exist_ok=True)
    (d / 'dut.h').write_text(pkg.gen_header('dut', M, K, N, R, C, mode, W))
    (d / 'harness.cpp').write_text(HARNESS)
    lat = pkg.geometry(M, K, N, R, C)['core_lat']
    subprocess.run(['g++', '-std=c++17', '-O1', '-w', f'-DM_={M}', f'-DK_={K}', f'-DN_={N}', f'-DLAT_={lat}',
                    f'-I{AC_TYPES}', f'-I{d}', str(d / 'harness.cpp'), '-o', str(d / 'harness')],
                   check=True, capture_output=True, text=True)
    return d / 'harness', lat


def harness(binary, X, *args):
    r = subprocess.run([str(binary), *map(str, args)], input=' '.join(map(str, X.ravel())), capture_output=True, text=True)
    return r.returncode, [[int(v) for v in line.split()] for line in r.stdout.splitlines()], r.stderr


def cxx_case(name, W, X, mode, R, C):
    """The C++ model of one GEMM against the oracle, through the entry and through run(), with the protocol."""
    (M, K), N = X.shape, W.shape[1]
    want = gc.oracle_gemm(W, X, mode, R, C)
    binary, lat = build(name, W, M, mode, R, C)
    rc, rows, err = harness(binary, X, 'entry')
    assert rc == 0 and np.array_equal(np.array(rows), want), (name, 'entry', rc, err, rows, want.tolist())
    for gap in (10, 13):                                   # back to back, and slower than the interval
        rc, lines, err = harness(binary, X, 'core', gap)
        assert rc == 0 and len(lines) == M, (name, gap, rc, err, lines)             # I2: one out_valid per in_valid
        assert [ln[0] for ln in lines] == [3 + gap * m + lat for m in range(M)], (name, gap, lines)   # I2: the latency
        assert [ln[1] for ln in lines] == [0] * (M - 1) + [1], (name, gap, lines)   # I3: out_last on row M - 1
        assert np.array_equal(np.array([ln[2:] for ln in lines]), want), (name, gap)  # I4: the oracle's bytes


def rand(M, K, N, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-128, 128, (K, N)).astype(np.int8), rng.integers(-128, 128, (M, K)).astype(np.int8)


def test_registry():
    assert 'nldpe' in TARGETS and 'tensor_slice' in TARGETS
    assert 'nldpe_128x64' not in TARGETS                   # the size is the knobs Rows and Cols, not the name
    t = load_target('nldpe')
    assert (t.name, t.tool) == ('nldpe', 'catapult') and load_target('nldpe', 'catapult') is t
    assert [(k['name'], k['key'], k['default']) for k in t.knobs] == \
        [('Rows', 'nldpe_rows', None), ('Cols', 'nldpe_cols', None), ('Mode', 'nldpe_mode', None),
         ('WSet', 'nldpe_wset', None)]
    assert supported_tools('nldpe') == ('catapult',)
    raises(lambda: load_target('nldpe', 'vitis'), 'does not support tool')
    raises(lambda: load_target('nldpe_128x64'), 'Unknown target')
    assert load_target('tensor_slice').name == 'tensor_slice' and load_target('generic', 'catapult').tool == 'catapult'


def test_geometry():
    assert pkg.geometry(1, 96, 160, 128, 64) == {'row_tiles': 1, 'col_tiles': 3, 'crossbars': 3, 'interval': 10,
                                                 'core_lat': 20, 'total_cycles': 20}
    assert pkg.geometry(64, 160, 48, 128, 64)['total_cycles'] == 10 * 63 + 21
    assert [pkg.geometry(1, v * 128, 1, 128, 64)['core_lat'] for v in (1, 2, 3, 4, 5, 8, 9)] == \
        [20, 21, 22, 22, 23, 23, 24]                       # 19 + ceil(log2 V) + 1
    assert pkg.geometry(1, 129, 65, 128, 64)['crossbars'] == 4
    raises(lambda: pkg.geometry(0, 1, 1, 128, 64), 'at least 1')
    raises(lambda: pkg.geometry(1, 1, 1, 0, 64), 'at least 1')


def test_gen_header_rejects():
    W = np.ones((4, 2), np.int8)
    raises(lambda: pkg.gen_header('g', 1, 4, 2, 128, 64, 'tanh', W), 'identity or relu')
    raises(lambda: pkg.gen_header('g', 1, 4, 2, 128, 64, None, W), 'identity or relu')
    raises(lambda: pkg.gen_header('g', 1, 4, 2, 3, 64, 'relu', W), 'K <= R')
    raises(lambda: pkg.gen_header('g', 1, 4, 3, 128, 64, 'identity', W), '[K][N]')
    raises(lambda: pkg.gen_header('g', 1, 4, 2, 128, 64, 'identity', W.astype(int) * 128), '8-bit codes')
    assert 'if (s < 0) s = 0;' in pkg.gen_header('g', 1, 4, 2, 128, 64, 'relu', W)
    assert 'if (s < 0) s = 0;' not in pkg.gen_header('g', 1, 4, 2, 128, 64, 'identity', W)


def test_normalize_config():
    t = load_target('nldpe')

    def item(**changes):
        return {'n_in': 160, 'n_out': 48, 'gemm_m': 4, 'weights_in_core': True, 'has_bias': False,
                'interface': 'stream', 'nldpe_mode': 'identity', 'nldpe_rows': 128, 'nldpe_cols': 64, **changes}
    it, = t.normalize_config({'g': item()})
    assert (it['m'], it['k'], it['n'], it['nldpe_mode'], it['nldpe_rows'], it['nldpe_cols']) == \
        (4, 160, 48, 'identity', 128, 64), it
    assert (it['row_tiles'], it['col_tiles'], it['core_lat']) == (2, 1, 21), it
    assert t.normalize_config({'g': item(n_in=128, nldpe_mode='relu')})[0]['nldpe_mode'] == 'relu'     # K = R fuses
    assert t.normalize_config({'g': item(nldpe_rows=40, nldpe_cols=7)})[0]['crossbars'] == 4 * 7      # any size
    for changes, text in (({'has_bias': True}, 'bias'), ({'weights_in_core': False}, 'two moving operands'),
                          ({'interface': 'array'}, 'io_stream'), ({'nldpe_mode': None}, 'no nldpe_mode'),
                          ({'n_in': 129, 'nldpe_mode': 'relu'}, 'K <= R'),
                          ({'nldpe_rows': None}, 'crossbar size is missing'),
                          ({'nldpe_cols': None}, 'crossbar size is missing'),
                          ({'nldpe_rows': 0}, 'Rows must be'), ({'nldpe_cols': 0}, 'Rows must be'),
                          ({'nldpe_rows': 65537}, 'Rows must be')):
        raises(lambda: t.normalize_config({'g': item(**changes)}), text, SystemExit)
    raises(lambda: t.normalize_config({'g': item(), 'h': item(nldpe_rows=64)}), 'one crossbar size', SystemExit)
    raises(lambda: t.normalize_config({'g': item(nldpe_mode='tanh')}), 'Mode')                        # the knobs' types
    raises(lambda: t.normalize_config({'g': item(nldpe_rows='128')}), 'Rows')
    # WSET: the GEMMs in model order (gemm_ip_index), whatever the order of the items; a WSet given is replaced
    its = t.normalize_config({'c': item(gemm_ip_index=12, nldpe_wset=7), 'a': item(gemm_ip_index=10),
                              'b': item(gemm_ip_index=11)})
    assert {i['name']: i['nldpe_wset'] for i in its} == {'a': 0, 'b': 1, 'c': 2}, its
    assert t.normalize_config({'g': item()})[0]['nldpe_wset'] == 0                       # no index: one GEMM


def test_cxx_shapes():
    R, C = 16, 8                                           # a small crossbar: many tiles
    for M, K, N, mode in ((1, 1, 1, 'identity'), (1, 1, 1, 'relu'), (3, 16, 8, 'relu'), (3, 16, 9, 'relu'),
                          (1, 15, 1, 'relu'), (1, 17, 8, 'identity'), (3, 17, 9, 'identity'), (4, 48, 17, 'identity'),
                          (2, 49, 25, 'identity')):
        cxx_case(f'r16c8_{M}_{K}_{N}_{mode}', *rand(M, K, N, K * 100 + N), mode, R, C)


def test_cxx_extremes():
    R, C = 128, 64
    for value in (-128, 127):                              # the largest sums of each sign, K = R, N > C
        for mode in ('identity', 'relu'):
            cxx_case(f'extreme_{value}_{mode}', np.full((R, C + 1), value, np.int8), np.full((2, R), -128, np.int8),
                     mode, R, C)
    cxx_case('three_row_tiles', *rand(2, 300, 70, 1), 'identity', R, C)


def test_cxx_fused_relu_byte():
    # s = 200: the fused GEMM gives trunc8(max(200, 0)) = -56; identity gives the same byte; s = -200 gives 0 and 56.
    W = np.array([[100], [100]], np.int8)
    for x, mode, want in ((1, 'relu', -56), (1, 'identity', -56), (-1, 'relu', 0), (-1, 'identity', 56)):
        binary, _ = build(f'byte_{mode}_{x}', W, 1, mode, 128, 64)
        rc, rows, err = harness(binary, np.array([[x, x]]), 'entry')
        assert rc == 0 and rows == [[want]], (x, mode, rows, err)


def test_cxx_rows_too_close_abort():
    W, X = rand(2, 4, 3, 7)
    binary, _ = build('too_close', W, 2, 'identity', 128, 64)
    rc, _, err = harness(binary, X, 'core', 9)             # I1: two rows 9 calls apart
    assert rc != 0 and 'INTERVAL' in err, (rc, err)


def package(model, name, R=128, C=64):
    """atlas's flow for the target nldpe on R x C crossbars, through gemm-ip-gen."""
    atlas = {'Model': {'Target': 'nldpe', 'Rows': R, 'Cols': C}}
    with contextlib.redirect_stdout(io.StringIO()):
        return run_atlas_flow(model, f'{tp.OUT}/{name}', atlas_config=atlas, hls_config={'Model': {'Strategy': 'GEMM'}},
                              io_type='io_stream', backend='Catapult', stop_after_package=True)


def csim(graph):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = csim_check.run(graph)
    return ok, out.getvalue()


def test_flow_equal():
    for rows, R, C in ((4, 128, 64), (1, 64, 64), (2, 100, 40)):        # M > 1; no fusion; a size of no power of 2
        ok, out = csim(package(mlp([96, 160, 48, 10], rows=rows), f'csim_m{rows}_{R}x{C}', R, C))
        assert ok and 'EQUAL: every GEMM output in C' in out and 'NOT EQUAL' not in out, out
        names = [f'gemm_{R}x{C}_{k}_{n}_w{i}_ccore' for i, (k, n) in enumerate(((96, 160), (160, 48), (48, 10)))]
        assert f"C++ models linked: {', '.join(sorted(names))}" in out, out
        assert out.count('gemm_fc1: 0 differ, gemm_fc2: 0 differ, gemm_fc3: 0 differ, model output') == 8, out


def test_manifest_keeps_the_mode():
    g = package(mlp([96, 160, 48, 10]), 'csim_manifest')
    prj = Path(g.config.get_output_dir())
    import json
    modes = {k: v['nldpe_mode'] for k, v in json.loads((prj / 'gemm_config.json').read_text()).items()}
    assert modes == {'gemm_fc1': 'relu', 'gemm_fc2': 'identity', 'gemm_fc3': 'identity'}, modes
    g.write()                                              # hls4ml's compile() writes again: the mode must stay
    assert {k: v['nldpe_mode'] for k, v in json.loads((prj / 'gemm_config.json').read_text()).items()} == modes
    cores = json.loads((prj / 'gemm_pkg' / 'integration_manifest.json').read_text())['cores']
    assert [(c['name'], c['mode'], c['row_tiles'], c['col_tiles'], c['rows'], c['cols']) for c in cores] == \
        [('gemm_fc1', 'relu', 1, 3, 128, 64), ('gemm_fc2', 'identity', 2, 1, 128, 64),
         ('gemm_fc3', 'identity', 1, 1, 128, 64)], cores
    atlas = json.loads((prj / 'gemm_config.atlas.json').read_text())            # the knobs, by atlas's own merge
    assert {(v['target'], v['nldpe_rows'], v['nldpe_cols']) for v in atlas.values()} == {('nldpe', 128, 64)}, atlas


def test_header_names():
    """One header for each GEMM, named by its core and weight set: no layer name in a file name or in the C++."""
    assert pkg.ip_name(96, 160, 128, 64, 0) == 'gemm_128x64_96_160_w0'
    assert pkg.ip_name(1, 1, 1, 1, 12) == 'gemm_1x1_1_1_w12'                         # the smallest; two-digit WSET
    g = package(mlp([96, 160, 48, 10]), 'csim_header_names')
    import json
    p = Path(g.config.get_output_dir()) / 'gemm_pkg'
    cores = json.loads((p / 'integration_manifest.json').read_text())['cores']
    want = ['gemm_128x64_96_160_w0', 'gemm_128x64_160_48_w1', 'gemm_128x64_48_10_w2']
    assert [(c['header'], c['ccore']) for c in cores] == [(f'{w}.h', f'{w}_ccore') for w in want], cores
    assert sorted(f.name for f in p.glob('*.h')) == sorted(['gemm_ip_combined.h'] + [f'{w}.h' for w in want])
    assert not [d.name for d in p.iterdir() if d.is_dir() and d.name.startswith('gemm_fc')], 'a layer folder'
    combined = (p / 'gemm_ip_combined.h').read_text()
    for w in want:
        h = (p / f'{w}.h').read_text()
        assert f'class {w}_ccore ' in h and f'void {w}_stream_const_weights(' in h and 'gemm_fc' not in h, w
        assert f'#include "{w}.h"' in combined, w
    # the dispatch: hls4ml's layer index of each GEMM -> the entry of its header, in model order
    arms = re.findall(r'gemm_ip_id == (\d+)\) \{\s*(\w+)_stream_const_weights<', combined)
    ids = {c['name']: json.loads((p.parent / 'gemm_config.json').read_text())[c['name']]['gemm_ip_index'] for c in cores}
    assert arms == [(str(ids[c['name']]), w) for c, w in zip(cores, want)], arms
    assert 'gemm_fc' not in combined
    load_target('nldpe').verify(p)                                           # the target finds its own headers
    (p / 'gemm_ip_combined.h').rename(p / 'combined.bak')
    try:
        raises(lambda: load_target('nldpe').verify(p), 'not an NL-DPE package')
    finally:
        (p / 'combined.bak').rename(p / 'gemm_ip_combined.h')


def test_wrong_mode_is_caught():
    real = passes.set_mode

    def identity_in_the_manifest(node, mode):              # the graph says relu, the package is built for identity
        real(node, mode)
        node.set_attr('gemm_ip_annotation', {'nldpe_mode': 'identity'})
    passes.set_mode = identity_in_the_manifest
    try:
        g = package(mlp([96, 160, 48, 10]), 'csim_wrong_mode')
    finally:
        passes.set_mode = real
    ok, out = csim(g)
    assert not ok and 'NOT EQUAL' in out and 'gemm_fc1: 0 differ' not in out.split('seeded 0')[1], out


def test_library_without_the_package_is_detected():
    g = package(mlp([96, 160, 48, 10]), 'csim_no_package')
    with contextlib.redirect_stdout(io.StringIO()):
        g.compile()                                        # no GEMM_IP_CFLAGS: hls4ml's own GEMM model
    assert csim_check.cores_in(Path(g._top_function_lib._name)) == set()


def test_tiles_match_the_package():
    for k, n in ((1, 1), (128, 64), (129, 65), (300, 70)):                  # the pass and the target agree on V, H
        g = pkg.geometry(1, k, n, 128, 64)
        assert (g['row_tiles'], g['col_tiles']) == (len(tiles(k, 128)), len(tiles(n, 64)))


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
