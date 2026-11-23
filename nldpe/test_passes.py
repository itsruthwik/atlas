"""Tests of the NL-DPE passes (docs/atlas_support.md, stage 1). atlas/.venv has no pytest: run it as a module.

    cd atlas && .venv/bin/python -m nldpe.test_passes --out-dir <folder>
"""
import argparse
import contextlib
import io
import sys
import traceback

from nldpe.models import mlp, second_reader
from nldpe.passes import _sizes, configure, tiles
from run_atlas_flow import run_atlas_flow

OUT = 'outputs/nldpe_tests'


def convert(model, name, R=128, C=64):
    """atlas's convert for the target nldpe on R x C crossbars: run_atlas_flow loads our passes itself."""
    atlas = {'Model': {'Target': 'nldpe', 'Rows': R, 'Cols': C}}
    with contextlib.redirect_stdout(io.StringIO()):
        return run_atlas_flow(model, f'{OUT}/{name}', atlas_config=atlas, hls_config={'Model': {'Strategy': 'GEMM'}},
                              io_type='io_stream', backend='Catapult', stop_after_convert=True)


def raises(run, text):
    try:
        run()
    except ValueError as e:
        assert text in str(e), f'the error does not say {text!r}: {e}'
        return
    raise AssertionError(f'no ValueError ({text!r})')


def is_int8(node):
    p = node.get_output_variable().type.precision
    return p.width == 8 and p.integer == 8 and p.signed


def check_gemm(graph, name, mkn, k_tiles, n_tiles, mode):
    node = graph.graph[name]
    got = [node.get_attr(a) for a in ('nldpe_mkn', 'nldpe_k_tiles', 'nldpe_n_tiles', 'nldpe_mode')]
    assert got == [mkn, k_tiles, n_tiles, mode], f'{name}: {got}'
    assert node.get_attr('gemm_ip_annotation') == {'nldpe_mode': mode}, f'{name}: the annotation for the IP target'
    assert is_int8(node), f'{name}: output {node.get_output_variable().type.precision}'
    return node


def test_tiles():
    assert tiles(1, 128) == [(0, 1)]
    assert tiles(128, 128) == [(0, 128)]
    assert tiles(129, 128) == [(0, 128), (128, 129)]
    assert tiles(256, 128) == [(0, 128), (128, 256)]
    for size in (1, 7, 64):
        for n in range(1, 300):
            t = tiles(n, size)
            assert len(t) == -(-n // size) and t[0][0] == 0 and t[-1][1] == n, (n, size, t)
            assert all(a[1] == b[0] for a, b in zip(t, t[1:])), (n, size, t)          # no gap, no overlap
            assert all(0 < hi - lo <= size for lo, hi in t), (n, size, t)
            assert all(hi - lo == size for lo, hi in t[:-1]), (n, size, t)             # only the last one partial
    raises(lambda: tiles(0, 128), 'at least 1')
    raises(lambda: tiles(5, 0), 'at least 1')
    raises(lambda: tiles(-1, 64), 'at least 1')


def test_configure():
    hls = {'Model': {'Strategy': 'GEMM'}}
    c = configure(hls, {'Model': {'Target': 'nldpe', 'Rows': 256, 'Cols': 128}})
    assert c['Model']['NLDPE'] == {'Rows': 256, 'Cols': 128} and c['Flows'] == ['catapult:nldpe', 'catapult:ip'], c
    assert hls == {'Model': {'Strategy': 'GEMM'}}, 'configure changed its input'
    assert configure(None, {'Target': 'nldpe', 'Model': {'Rows': 1, 'Cols': 1}})['Model']['NLDPE'] == \
        {'Rows': 1, 'Cols': 1}                                                       # the bare Target shorthand
    raises(lambda: configure(hls, {'Model': {'Target': 'tensor_slice'}}), 'must be nldpe')
    raises(lambda: configure(hls, {'Model': {'Target': 'nldpe_128x64'}}), 'must be nldpe')   # the old name form
    raises(lambda: configure(hls, None), 'must be nldpe')
    for size in ({}, {'Rows': 128}, {'Cols': 64}, {'Rows': 0, 'Cols': 64}, {'Rows': 128, 'Cols': -1},
                 {'Rows': '128', 'Cols': 64}, {'Rows': 128.0, 'Cols': 64}, {'Rows': True, 'Cols': 64}):
        raises(lambda: configure(hls, {'Model': {'Target': 'nldpe', **size}}), 'Rows and Cols')
    ok = {'Target': 'nldpe', 'Rows': 128, 'Cols': 64}
    for layer in ({'Target': 'tensor_slice'}, {'Rows': 64}, {'Cols': 32}):           # one target, one size per model
        raises(lambda: configure(hls, {'Model': ok, 'LayerName': {'gemm_fc1': layer}}), 'one model')
    for atlas in ({'Model': {**ok, 'Mode': 'relu'}},                                 # the mode is the pass's output
                  {'Model': ok, 'LayerName': {'gemm_fc1': {'Mode': 'identity'}}}):
        raises(lambda: configure(hls, atlas), 'must not set Mode')
    for own in ({'Flows': ['catapult:ip']}, {'Model': {'NLDPE': {'Rows': 1, 'Cols': 1}}}):   # the flow's own keys
        raises(lambda: configure(own, {'Model': ok}), 'set by the NL-DPE flow')
    assert configure(hls, {'Model': ok, 'LayerName': {'gemm_fc1': {'Target': 'nldpe'}}})['Model']['NLDPE']


def test_fuse_at_k_equal_r():
    g = convert(mlp([128, 32], relus=[True]), 'k_eq_r')
    node = check_gemm(g, 'gemm_fc1', [1, 128, 32], [(0, 128)], [(0, 32)], 'relu')
    assert node.get_attr('nldpe_fused') == 'relu1' and 'relu1' not in g.graph


def test_no_fuse_at_k_over_r():
    g = convert(mlp([129, 32], relus=[True]), 'k_over_r')
    check_gemm(g, 'gemm_fc1', [1, 129, 32], [(0, 128), (128, 129)], [(0, 32)], 'identity')
    assert 'relu1' in g.graph and is_int8(g.graph['relu1'])


def test_fuse_with_n_over_c():
    g = convert(mlp([64, 129], relus=[True]), 'n_over_c')
    check_gemm(g, 'gemm_fc1', [1, 64, 129], [(0, 64)], [(0, 64), (64, 128), (128, 129)], 'relu')


def test_smallest():
    g = convert(mlp([1, 1], relus=[True]), 'smallest')
    check_gemm(g, 'gemm_fc1', [1, 1, 1], [(0, 1)], [(0, 1)], 'relu')


def test_second_reader_does_not_fuse():
    g = convert(second_reader(), 'second_reader')
    check_gemm(g, 'gemm_fc1', [1, 64, 32], [(0, 64)], [(0, 32)], 'identity')
    assert 'relu1' in g.graph


def test_example_at_128x64():
    g = convert(mlp([96, 160, 48, 10]), 'example')
    check_gemm(g, 'gemm_fc1', [1, 96, 160], [(0, 96)], [(0, 64), (64, 128), (128, 160)], 'relu')
    check_gemm(g, 'gemm_fc2', [1, 160, 48], [(0, 128), (128, 160)], [(0, 48)], 'identity')
    check_gemm(g, 'gemm_fc3', [1, 48, 10], [(0, 48)], [(0, 10)], 'identity')
    assert 'relu1' not in g.graph and 'relu2' in g.graph


def test_example_at_64x64():
    g = convert(mlp([96, 160, 48, 10]), 'example_64x64', R=64, C=64)   # the same model, another size
    check_gemm(g, 'gemm_fc1', [1, 96, 160], [(0, 64), (64, 96)], [(0, 64), (64, 128), (128, 160)], 'identity')
    check_gemm(g, 'gemm_fc2', [1, 160, 48], [(0, 64), (64, 128), (128, 160)], [(0, 48)], 'identity')
    check_gemm(g, 'gemm_fc3', [1, 48, 10], [(0, 48)], [(0, 10)], 'identity')
    assert 'relu1' in g.graph and 'relu2' in g.graph


def test_multipass_two_rows():
    g = convert(mlp([128, 129], relus=[True], rows=2), 'm2')        # M = 2, K = R, N > 2C: fused, 1 x 3
    check_gemm(g, 'gemm_fc1', [2, 128, 129], [(0, 128)], [(0, 64), (64, 128), (128, 129)], 'relu')


def test_multipass_large_mlp():
    g = convert(mlp([256, 512, 10], rows=64), 'm64')                # M = 64 rows through a large MLP
    check_gemm(g, 'gemm_fc1', [64, 256, 512], [(0, 128), (128, 256)], tiles(512, 64), 'identity')
    check_gemm(g, 'gemm_fc2', [64, 512, 10], tiles(512, 128), [(0, 10)], 'identity')
    assert 'relu1' in g.graph and is_int8(g.graph['relu1'])


def test_sizes():
    assert _sizes([(0, 64), (64, 128), (128, 160)]) == '2 x 64, 32'
    assert _sizes(tiles(512, 64)) == '8 x 64' and _sizes([(0, 1)]) == '1'


def test_bias_rejected():
    raises(lambda: convert(mlp([64, 32], bias=True), 'bias'), 'bias')


def test_wide_input_rejected():
    raises(lambda: convert(mlp([64, 32], in_bits=16), 'in16'), 'signed 8-bit')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=OUT, help='the folder of the test projects (default: %(default)s)')
    OUT = ap.parse_args().out_dir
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
