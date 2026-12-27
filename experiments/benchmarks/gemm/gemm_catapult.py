#!/usr/bin/env python3
"""Weight-stationary GEMM: M rows of K inputs against a K x N weight matrix, plus bias. Catapult backend.

The shape is set per run with --set M=.. --set K=.. --set N=.. (default 16 x 128 x 64). Inputs, weights
and bias are all fixed<8,1>; weights, bias and test inputs are uniform over the full signed 8-bit range,
drawn in that order from one seeded generator. Each shape has its own golden, golden/<M>x<K>x<N>/.
Used by the case-study sweeps in experiments/run_sweeps.py.

Run: python -m experiments.benchmarks.gemm.gemm_catapult --set K=32 --set N=16 --help (tools/atlas_example.py)
"""
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "gemm"
LAYER = "gemm"
BIT_EXACT = True
CLOCK_NS = 2.0     # HLS clock, ns

M, K, N = 16, 128, 64
BITS = 8
SEED = 0
N_TEST = 64

# Every shape the sweeps run; tools/golden.py writes a golden for each.
GOLDEN_SHAPES = [
    # mve_shape: K x N = 512, wide to tall
    (16, 4, 128), (16, 8, 64), (16, 16, 32), (16, 32, 16), (16, 64, 8), (16, 128, 4),
    # mve_fold
    (16, 128, 64),
]


def golden_subdir():
    return f'{M}x{K}x{N}'


def _ints(rng, size):
    return rng.integers(-2 ** (BITS - 1), 2 ** (BITS - 1), size=size).astype(np.float32) / 2 ** (BITS - 1)


def _quantizers():
    from hgq.quantizer.config import QuantizerConfig
    fixed = dict(k0=True, b0=BITS - 1, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    return dict(iq_conf=QuantizerConfig('kbi', 'datalane', k0=True, b0=BITS - 1, i0=0, trainable=False),
                kq_conf=QuantizerConfig('kbi', 'weight', **fixed),
                bq_conf=QuantizerConfig('kbi', 'bias', **fixed))


def _shape():
    return (K,) if M == 1 else (M, K)


def build_model():
    import keras
    from hgq.layers import QDense
    inp = keras.layers.Input(_shape(), name=f'{NAME}_in')
    out = QDense(N, name=LAYER, enable_oq=False, **_quantizers())(inp)
    model = keras.Model(inp, out)
    model(np.zeros((1,) + _shape(), dtype=np.float32))
    rng = np.random.default_rng(SEED)
    layer = model.get_layer(LAYER)
    layer._kernel.assign(_ints(rng, (K, N)))
    layer.bias.assign(_ints(rng, (N,)))
    return model


def make_test_inputs():
    rng = np.random.default_rng(SEED)
    _ints(rng, (K, N)), _ints(rng, (N,))     # replay the weight and bias draws: inputs come after them
    return _ints(rng, (N_TEST,) + _shape())


_HLS = {
    'Model': {
        'ResetClearsAllRegs': False,  # GEMM flows: no reset on data registers (control registers keep theirs)
        'ReuseFactor': 1,
        'Strategy': 'Resource',
        'BramFactor': 1000000000,
    },
    'LayerName': {LAYER: {'Strategy': 'GEMM'}},
}


def _cmvu(target):
    # RF 1: K and N fully spatial. The fold sweep overrides KFold / NFold per run.
    return {'HLSConfig': __import__('copy').deepcopy(_HLS),
            'ATLASConfig': {'Model': {'Backend': 'catapult', 'Target': target},
                            'LayerName': {LAYER: {'KFold': 1, 'NFold': 1}}}}


CATAPULT_CMVU_CONFIG = _cmvu('cmvu')
CATAPULT_CMVU_V2_CONFIG = _cmvu('cmvu_v2')
CATAPULT_CMVU_V3_CONFIG = _cmvu('cmvu_v3')
CATAPULT_NLDPE_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(_HLS),
    'ATLASConfig': {'Model': {'Backend': 'catapult', 'Target': 'nldpe'}},
}

if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.tools.atlas_example import main
    main(sys.modules[__name__])
