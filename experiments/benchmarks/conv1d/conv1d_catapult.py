#!/usr/bin/env python3
"""Conv1D 16 filters, kernel 2, valid; input (48, 16) fixed<8,4>, weights fixed<8,1> (K=32). Catapult backend.

Run: python -m experiments.benchmarks.conv1d.conv1d_catapult --help (tools/atlas_example.py)
"""
import sys
from pathlib import Path

import numpy as np
import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import QConv1D

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "conv1d"
LAYER = "conv" if True else "fc"
BIT_EXACT = True
CLOCK_NS = 2.0     # HLS clock, ns


# Seeded (42) int8 weights; every column holds -128 and 127 so no weight ROM narrows below fixed<8,1>.
W_INT = np.array([[[-106, 70, 39, -16, -18, 91, -106, 50, -77, 127, 6, 121, 60, 66, 55, 73], [3, -96, 86, -13, 0, -34, -82, 109, 72, 36, -25, -128, 11, -15, -13, -70], [-105, 13, 99, -112, 91, 83, -58, 33, -86, 66, 51, -38, -111, 120, -14, 100], [45, 127, 66, -79, -35, -9, -1, -117, 127, -89, 62, 46, 108, 62, -35, 119], [-23, -45, 103, -128, -109, -128, 75, -80, -10, -95, 47, -7, -44, -70, 16, 43], [112, -17, -87, 85, 33, 51, -128, -49, 68, 85, 127, 78, 87, -29, 101, -55], [-67, 46, 35, 127, 85, -77, 78, -127, 75, 73, -128, 42, -8, 52, -58, 71], [14, -11, 1, 17, -119, -93, -66, -99, -16, 43, 39, -8, 90, 16, -108, 67], [19, 34, 16, 13, -105, 15, 75, 127, 26, -121, -40, -17, 123, -74, -58, -24], [126, 90, -120, -69, -128, -114, 91, -56, 106, -53, -17, 41, -96, 14, 1, 72], [127, 42, -24, -24, -22, 80, -46, -86, -43, -123, -101, -105, 69, 56, 50, -10], [55, -87, 102, 0, 112, -90, -1, 50, -2, -14, -86, -31, -67, -51, 47, 33], [27, -36, 117, -106, -41, -98, -42, 118, -35, 104, -2, 51, -11, 127, 67, 120], [-61, 71, -62, 55, 73, -13, 60, -59, -108, -104, -14, 127, -96, -12, 52, -77], [56, -50, 127, 20, 12, -83, -10, 91, -128, 66, -2, 56, 41, -18, -49, 32], [-93, 21, -104, 38, 32, -107, 65, -22, 73, -118, -83, -2, -128, -44, 41, -92]], [[45, -102, -84, 22, 75, -85, -52, 108, 125, 20, -14, -40, 28, 23, 127, -123], [-90, 117, -21, -5, -9, 72, -112, -107, -58, -4, 43, -3, -16, 112, -87, 18], [10, -7, 78, -60, 116, -44, 127, -128, 89, -16, -56, -123, -35, 83, -126, 101], [10, -93, -128, 13, -48, -101, 42, 44, -98, -57, -66, 40, 58, 58, 112, 68], [-46, -101, 29, 106, 121, -70, -68, -119, -92, 14, 11, -34, -49, 84, -11, 78], [118, -47, -77, 115, 34, -54, 31, 3, 103, -63, 125, 111, 127, -86, 8, -117], [-52, -17, 120, 126, -90, 100, -105, 63, 88, -128, -71, 100, -99, 4, -8, -48], [-123, 69, -43, 41, -23, -33, 98, -104, 60, 63, -31, -61, -127, 111, 114, -67], [-120, -97, -111, 84, 100, -89, 63, -83, -34, 25, 56, 95, -117, -78, -57, -49], [127, 71, -46, 120, -1, 0, -17, -92, 111, -125, -84, -70, -57, -95, -124, 127], [-128, -97, -53, 1, 109, 49, 68, 20, -22, -77, 93, 77, -122, -128, -107, 61], [83, -95, -17, -97, 17, 109, -108, -27, 121, -51, -95, -3, 2, 41, -48, -128], [5, -128, 117, 108, -1, -122, 24, 14, -91, 34, 87, -101, 57, -93, 63, -21], [-127, 119, -86, 24, -82, 127, 61, 77, -18, -9, 34, 72, 88, -124, 41, -101], [-55, 84, -64, 75, -10, -69, -43, 7, 67, 27, 110, 94, 64, 26, -128, -23], [127, -33, 109, -19, 127, 38, 118, 94, -58, -12, 7, -65, -60, -68, 126, 62]]], dtype=np.int64)
B_INT = np.array([-128, 127, -2, -82, 99, -68, -70, -65, 36, 18, 114, -22, -56, -116, -127, -33], dtype=np.int64)


def build_model():
    # HGQ2 KBI counts bits excluding the sign: b0=7, i0=3 is fixed<8,4>.
    iq_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3, trainable=False)
    kq_conf = QuantizerConfig('kbi', 'weight', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    bq_conf = QuantizerConfig('kbi', 'bias', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)

    inp = keras.layers.Input((48, 16), name=f'{NAME}_in')
    out = QConv1D(16, kernel_size=2, strides=1, padding='valid', name=LAYER,
                  iq_conf=iq_conf, kq_conf=kq_conf, bq_conf=bq_conf,
                  enable_oq=False)(inp)
    model = keras.Model(inp, out)

    zeros = np.zeros((1,) + (48, 16), dtype=np.float32)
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
    ints = rng.integers(-128, 128, size=(n,) + (48, 16))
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
            'ReuseFactor': 3,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
            'ResetClearsAllRegs': False,  # GEMM flows: no reset on data registers
        },
        'LayerName': {
            LAYER: {
                'Strategy': 'GEMM',
            },
            'im2col_conv': {'ReuseFactor': 1},
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'tensor_slice'},
        # RF 1 on K and N; M=47 folds by 3, so the Model RF is 3.
        'LayerName': {
            LAYER: {'MFold': 3, 'KFold': 1, 'NFold': 1},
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
            LAYER: {'Strategy': 'GEMM'},
            'im2col_conv': {'ReuseFactor': 1},
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu'},
        'LayerName': {
            LAYER: {'KFold': 1, 'NFold': 1},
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
