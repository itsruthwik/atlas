#!/usr/bin/env python3
"""Dense 48 -> 16 (K=48, N=16), linear; input fixed<8,4>, weight/bias fixed<8,1>. Vitis backend.

K = 48 makes K / ReuseFactor a multiple of 3 at some ReuseFactors and not at others, for the DSP58
ReuseFactor sweep in experiments/run_sweeps.py (dsp58_rf). The sweep sets the ReuseFactor and, for the
baseline, the strategy per run; the configs below are the RF 1 points.

Run: python -m experiments.benchmarks.fc48.fc48_vitis --help (tools/atlas_example.py)
"""
import sys
from pathlib import Path

import numpy as np
import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import QDense

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "fc48"
LAYER = "fc"
PART = "xcve2802-vsvh1760-2MP-e-S"
BIT_EXACT = True
CLOCK_NS = 2.0     # HLS clock, ns
K, N = 48, 16


def _weights(seed=42):
    """Seeded int8 weights, uniform over the full range; every column holds both -128 and 127 so no
    weight ROM narrows below fixed<8,1>."""
    rng = np.random.default_rng(seed)
    w = rng.integers(-128, 128, size=(K, N))
    for col in range(N):
        lo, hi = rng.choice(K, size=2, replace=False)
        w[lo, col], w[hi, col] = -128, 127
    b = rng.integers(-128, 128, size=N)
    b[:2] = (-128, 127)
    return w.astype(np.int64), b.astype(np.int64)


W_INT, B_INT = _weights()


def build_model():
    iq_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3, trainable=False)
    kq_conf = QuantizerConfig('kbi', 'weight', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    bq_conf = QuantizerConfig('kbi', 'bias', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)

    inp = keras.layers.Input((K,), name=f'{NAME}_in')
    out = QDense(N, name=LAYER, iq_conf=iq_conf, kq_conf=kq_conf, bq_conf=bq_conf,
                 enable_oq=False)(inp)
    model = keras.Model(inp, out)
    model(np.zeros((1, K), dtype=np.float32))

    layer = model.get_layer(LAYER)
    layer._kernel.assign(W_INT.astype(np.float32) / 128.0)
    layer.bias.assign(B_INT.astype(np.float32) / 128.0)
    return model


def make_test_inputs(n=64, seed=1234):
    rng = np.random.default_rng(seed)
    ints = rng.integers(-128, 128, size=(n, K))
    return ints.astype(np.float32) / 16.0


VITIS_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ReuseFactor': 1,
            'Strategy': 'Latency',
            'BramFactor': 1000000000,
        },
    },
}

# Strategy GEMM routes the Dense layer to the GEMM IP (mvau target). The sweep sets PE = 16 and
# SIMD = 48 / ReuseFactor per run.
VITIS_MVAU_CONFIG = {
    'HLSConfig': {
        'Model': {
            # Keep GEMM IP edges packed: no separate pack/unpack process.
            'GemmPackedStreams': True,
            'ReuseFactor': 1,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
        },
        'LayerName': {
            'fc': {'Strategy': 'GEMM'},
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'vitis', 'Target': 'mvau', 'FoldAxis': 'k'},
        'LayerName': {'fc': {'PE': 16, 'SIMD': 48}},
    },
}


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.tools.atlas_example import main
    main(sys.modules[__name__])
