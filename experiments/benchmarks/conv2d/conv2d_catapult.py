#!/usr/bin/env python3
"""Conv2D 16 filters, 3x3, valid; input (10, 10, 8) fixed<8,4>, weights fixed<8,1>; GEMM M x K x N = 64 x 72 x 16. Catapult backend.

Run: python -m experiments.benchmarks.conv2d.conv2d_catapult --help (tools/atlas_example.py)
"""
import sys
from pathlib import Path

import numpy as np
import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import QConv2D

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "conv2d"
LAYER = "conv"
BIT_EXACT = True   # all precisions derived from the HGQ2 model (bit_exact flow)
CLOCK_NS = 2.0     # HLS clock, ns

# Seeded (42) int8 weights; every column holds -128 and 127 so no weight ROM narrows below fixed<8,1>.
def _weights(seed=42, shape=(3, 3, 8, 16)):
    rng = np.random.default_rng(seed)
    w = rng.integers(-128, 128, size=shape)
    flat = w.reshape(-1, shape[-1])
    for col in range(shape[-1]):
        lo, hi = rng.choice(flat.shape[0], size=2, replace=False)
        flat[lo, col], flat[hi, col] = -128, 127
    b = rng.integers(-128, 128, size=shape[-1])
    b[:2] = (-128, 127)
    return flat.reshape(shape).astype(np.int64), b.astype(np.int64)


W_INT, B_INT = _weights()


def build_model():
    # HGQ2 KBI counts bits excluding the sign: b0=7, i0=3 is fixed<8,4>.
    iq_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3, trainable=False)
    kq_conf = QuantizerConfig('kbi', 'weight', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    bq_conf = QuantizerConfig('kbi', 'bias', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)

    inp = keras.layers.Input((10, 10, 8), name=f'{NAME}_in')
    out = QConv2D(16, kernel_size=(3, 3), strides=(1, 1), padding='valid', name=LAYER,
                  iq_conf=iq_conf, kq_conf=kq_conf, bq_conf=bq_conf,
                  enable_oq=False)(inp)
    model = keras.Model(inp, out)

    zeros = np.zeros((1,) + (10, 10, 8), dtype=np.float32)
    model(zeros)

    layer = model.get_layer(LAYER)
    W = (W_INT.astype(np.float32) / 128.0)
    B = (B_INT.astype(np.float32) / 128.0)
    layer._kernel.assign(W)
    layer.bias.assign(B)
    return model


def make_test_inputs(n=64, seed=1234):
    """Samples on the fixed<8,4> grid: mantissas in [-128, 127] -> values k/16, |x|<=8."""
    rng = np.random.default_rng(seed)
    ints = rng.integers(-128, 128, size=(n,) + (10, 10, 8))
    return (ints.astype(np.float32) / 16.0)


CATAPULT_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ReuseFactor': 1,
            'Strategy': 'Latency',
            'BramFactor': 1000000000,
            'ResetClearsAllRegs': True,
        },
    },
}

CATAPULT_TS_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ReuseFactor': 8,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
            'ResetClearsAllRegs': False,  # GEMM flows: no reset on data registers
        },
        'LayerName': {
            'conv': {
                'Strategy': 'GEMM',
            },
            'im2col_conv': {'ReuseFactor': 1},
            },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'tensor_slice'},
        # RF 1 on K and N; M (8 tiles) fully folded, so the Model RF is 8.
        'LayerName': {
            'conv': {'MFold': 8, 'KFold': 1, 'NFold': 1},
        },
    },
}


CATAPULT_CMVU_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ReuseFactor': 1,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
            'ResetClearsAllRegs': False,
        },
        'LayerName': {
            # No accum pin: cmvu sums exactly in 32 bits.
            'conv': {'Strategy': 'GEMM'},
            'im2col_conv': {'ReuseFactor': 1},
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu'},
        'LayerName': {
            'conv': {'KFold': 1, 'NFold': 1},
        },
    },
}

# sop4 reuses the cmvu HLSConfig.
CATAPULT_SOP4_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'sop4'},
        'LayerName': {'conv': {'KFold': 1, 'NFold': 1}},
    },
}

# cmvu v2/v3: the cmvu config with the target switched.
CATAPULT_CMVU_V2_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {**__import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['ATLASConfig']),
                    'Model': {'Backend': 'catapult', 'Target': 'cmvu_v2'}},
}

CATAPULT_CMVU_V3_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {**__import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['ATLASConfig']),
                    'Model': {'Backend': 'catapult', 'Target': 'cmvu_v3'}},
}

CATAPULT_NLDPE_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {'Model': {'Backend': 'catapult', 'Target': 'nldpe'}},
}


if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.tools.atlas_example import main
    main(sys.modules[__name__])
