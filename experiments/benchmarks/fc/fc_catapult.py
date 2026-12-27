#!/usr/bin/env python3
"""Dense 64 -> 16 (K=64, N=16), linear; input fixed<8,4>, weight/bias fixed<8,1>. Catapult backend.

Run: python -m experiments.benchmarks.fc.fc_catapult --help (tools/atlas_example.py)
"""
import sys
from pathlib import Path

import numpy as np
import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import QDense

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "fc"
LAYER = "fc"
BIT_EXACT = True
CLOCK_NS = 2.0     # HLS clock, ns

# Seeded (42) int8 weights; every column holds -128 and 127 so no weight ROM narrows below fixed<8,1>.
W_INT = np.array([[-106, 70, 39, -16, -128, 91, -106, 50, -77, -104, 6, 121, 60, 66, 55, 127], [3, -96, 86, -13, 0, -34, -82, 109, 72, 36, -25, 82, 11, -15, -13, -70], [-105, 13, 99, -112, 91, 83, -58, 33, -86, 66, 51, -38, -111, 120, -14, 100], [-128, 71, 66, -79, -35, -9, -1, -117, 11, -89, 62, 46, 108, 62, -35, 119], [-23, -45, 103, 127, -109, -8, 75, -80, -10, -95, 127, -7, -44, -70, 16, 43], [112, -17, -87, 85, 33, 51, -104, -49, 68, 85, -17, 78, 87, -29, 101, -55], [-67, 46, 35, -93, 85, -77, 78, -127, 75, 73, 71, 42, -8, 52, -58, 71], [14, -11, 1, 17, -119, -93, -66, -99, 127, 43, 39, -8, 90, 16, -108, 67], [19, 34, 16, 13, -105, 15, 75, -51, 26, -121, -40, -17, 123, -74, -58, -24], [126, 90, -120, -69, 82, -114, 91, -128, 106, -53, -17, 41, -96, 14, 1, 72], [127, 42, -24, -24, -22, 80, -46, -86, -43, -123, -101, -105, 69, 56, 50, -10], [55, -87, 127, 0, 112, -90, -1, 50, -2, -14, -86, -31, -67, -51, 47, 33], [27, -36, 117, -106, -41, -98, -42, 118, -35, 104, -2, 51, -11, -60, 67, 120], [-61, 71, -62, 55, 73, -13, 60, -59, -108, -104, -14, 103, -96, -12, 52, -77], [56, -50, 79, 20, 12, -83, -10, 91, -124, 66, -2, 56, 41, -18, -49, 32], [-93, 21, -104, 38, 32, -107, 65, 127, 73, -118, -83, -2, -80, -44, 41, -92], [45, -102, -84, 22, 75, -85, -52, 108, 125, 20, -14, -40, 28, 23, -53, -123], [-90, 127, -21, -5, -9, 72, -112, -107, -58, -4, 43, -3, -16, 112, -87, 18], [10, -7, 78, -60, 116, -44, 11, 5, 89, -16, -56, -123, -35, 83, -126, 101], [10, -93, -51, -128, -48, -101, 42, 44, -98, -57, -66, 40, 58, 58, 112, 68], [-46, -101, 29, 106, 121, -70, -68, -119, -92, 14, 11, -34, -49, 84, -11, 78], [118, -47, -77, 115, 34, -54, 31, 3, 103, -63, 125, 111, -82, -86, 8, -117], [-52, -17, 120, 126, -90, 100, -105, 63, 88, -128, -71, 100, -99, 4, -8, -48], [-123, 69, -43, 41, -23, -33, 127, -104, 60, 63, -31, -61, -127, 111, 114, -67], [-120, -97, -111, 84, 100, -89, 63, -83, -34, 25, 56, 95, -117, -78, -57, -49], [127, 71, -46, 120, -1, 0, -17, -92, 111, -125, -84, -70, -57, -95, -124, 45], [120, -97, -53, 1, 109, 49, -128, 20, -22, -77, 93, 77, -122, 55, -107, 61], [83, -95, -17, -97, 17, 109, -108, -27, 121, -51, -95, -128, 2, 41, -48, 116], [5, -55, 117, 108, -1, -122, 24, 14, -91, 34, 87, -101, 57, -93, 63, -21], [-127, 119, -86, 24, -82, 110, 61, 77, -18, -9, 34, 72, 88, -124, 41, -101], [-55, 84, -128, 75, -10, -69, -43, 7, 67, 27, 110, 94, 64, 26, -54, -23], [-98, -33, 109, -19, -99, 38, 118, 94, -58, -12, 7, -65, -60, -68, 126, 62], [87, 81, 117, -102, 97, -111, -7, 24, -37, 127, -79, 83, -47, -49, 108, -92], [106, 107, 25, -86, -89, -56, 19, -89, -12, -99, 10, -123, 53, -114, -79, -84], [84, -115, -19, 23, 4, 46, 77, -28, 84, -47, 124, 1, 60, 96, 74, 89], [9, -117, -2, -82, 99, -68, -70, -65, 36, 18, 114, -22, -56, -116, -127, -33], [109, -128, 100, -102, -105, 85, -101, -115, -25, 108, 48, -103, 86, 87, 76, 103], [-67, 122, -46, 77, 20, 71, 32, 36, 29, 71, 61, -94, 83, 9, -46, 3], [119, 91, 85, -10, 72, -30, 47, 35, -65, -60, -113, -93, -17, -6, -86, -22], [26, -69, -42, -34, 1, -35, 60, -45, -17, -31, -82, 47, -68, -52, 74, 114], [43, 106, 90, -5, 69, -44, -11, 9, 117, 89, -3, 39, -77, 77, 13, 8], [68, 34, -110, -55, -83, 60, -120, -77, 24, 49, 0, 92, 107, -95, -128, 29], [34, -104, 31, 57, 20, -107, 5, 111, -128, -93, 117, 117, -85, 77, -24, 23], [-15, 72, 127, 75, 110, 114, -105, -64, 56, 23, -116, -104, 5, 29, -86, -128], [-95, 16, -126, 18, -7, -9, 45, 5, 58, 67, 107, 76, -128, 127, -68, 25], [-93, 110, 88, -98, 73, 127, 56, -106, -4, 40, 58, -21, 107, 70, -75, 43], [59, -43, 60, 101, 81, 67, 34, -59, 75, -35, 8, -48, -48, -88, 118, -91], [-106, 111, 14, -16, 60, -30, -96, 58, -83, 13, 114, 111, -36, 71, 28, -6], [-93, -32, 38, 124, -127, 55, 88, 115, -20, -98, -59, 127, 127, -128, -97, -97], [-6, 22, -120, 47, 11, -125, -104, -12, 56, 83, -18, -53, 119, -11, -48, -15], [-125, -51, 3, 107, 60, 72, 11, -100, -28, 127, -117, 97, 47, -56, 71, 86], [127, -101, 42, 127, -122, 42, -94, 38, 31, -105, 46, 101, 93, -121, -66, -67], [-12, -92, 90, 70, 78, -128, -125, 105, -55, 40, 104, -119, -127, -127, -88, -115], [81, 27, 122, 77, 118, -67, -55, 89, -66, -114, 43, 77, 119, 109, -98, 69], [88, 50, 81, 86, -14, -118, -12, -77, -99, -97, 50, 1, 10, 62, 12, 33], [-106, 89, -14, -89, 80, 60, -115, -79, -124, -59, -103, 53, 5, 122, 63, 28], [2, -115, -111, 29, 127, -118, -72, 98, -11, 53, -23, -84, -33, -105, 69, -82], [-32, 122, 23, -11, 11, 72, -63, 34, 95, 18, -14, -91, -65, 114, 10, -51], [-21, 19, 9, 51, -63, 38, -15, 112, -88, -90, -10, 2, 48, -25, 127, -7], [-95, -98, 121, -94, 114, -57, -105, -50, 29, -19, 73, 28, -26, 34, 120, -23], [-89, -24, 87, -73, 114, 22, 26, -47, 107, -119, -52, -21, -6, -7, -91, -71], [-104, 18, -39, 16, 22, 51, 12, 37, 22, 39, 29, -48, -65, 73, -41, 12], [-78, -18, 7, 32, 6, -36, 118, 3, 78, 60, 14, 98, -96, 107, 89, 0], [59, 5, -60, 76, -66, -48, 4, 86, -30, -2, -128, -99, -114, -110, 94, 87]], dtype=np.int64)
B_INT = np.array([-128, 127, -9, -87, 54, -86, -22, 86, 107, 125, 117, 14, -77, 86, 77, 125], dtype=np.int64)


def build_model():
    iq_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3, trainable=False)
    kq_conf = QuantizerConfig('kbi', 'weight', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    bq_conf = QuantizerConfig('kbi', 'bias', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)

    inp = keras.layers.Input((64,), name=f'{NAME}_in')
    out = QDense(16, name=LAYER, iq_conf=iq_conf, kq_conf=kq_conf, bq_conf=bq_conf,
                 enable_oq=False)(inp)
    model = keras.Model(inp, out)

    zeros = np.zeros((1,) + (64,), dtype=np.float32)
    model(zeros)

    layer = model.get_layer(LAYER)
    W = (W_INT.astype(np.float32) / 128.0)
    B = (B_INT.astype(np.float32) / 128.0)
    layer._kernel.assign(W)
    layer.bias.assign(B)
    return model


def make_test_inputs(n=64, seed=1234):
    rng = np.random.default_rng(seed)
    ints = rng.integers(-128, 128, size=(n,) + (64,))
    return (ints.astype(np.float32) / 16.0)


CATAPULT_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ResetClearsAllRegs': True,
            'ReuseFactor': 1,
            'Strategy': 'Latency',
            'BramFactor': 1000000000,
        },
    },
}

CATAPULT_TS_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ResetClearsAllRegs': False,  # GEMM flows: no reset on data registers (control registers keep theirs)
            'ReuseFactor': 1,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
        },
        'LayerName': {
            'fc': {
                'Strategy': 'GEMM',
            },
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'tensor_slice'},
        # RF 1: M=1 (dense), K and N fully spatial.
        'LayerName': {
            'fc': {'MFold': 1, 'KFold': 1, 'NFold': 1},
        },
    },
}


CATAPULT_CMVU_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ResetClearsAllRegs': False,
            'ReuseFactor': 1,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
        },
        'LayerName': {
            # No accum pin: cmvu sums exactly in 32 bits.
            'fc': {'Strategy': 'GEMM'},
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu'},
        # RF 1: K and N fully spatial.
        'LayerName': {
            'fc': {'KFold': 1, 'NFold': 1},
        },
    },
}

CATAPULT_CMVU_V2_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu_v2'},
        'LayerName': {'fc': {'KFold': 1, 'NFold': 1}},
    },
}

CATAPULT_CMVU_V3_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu_v3'},
        'LayerName': {'fc': {'KFold': 1, 'NFold': 1}},
    },
}

CATAPULT_SOP4_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'sop4'},
        'LayerName': {'fc': {'KFold': 1, 'NFold': 1}},
    },
}

CATAPULT_NLDPE_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'nldpe'},
    },
}

if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.tools.atlas_example import main
    main(sys.modules[__name__])
