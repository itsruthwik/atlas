#!/usr/bin/env python3
"""HGQ2 CNN: conv1 (12,12,4)->(10,10,4), LeakyReLU, conv2 ->(8,8,8), global avg pool, dense 8->6; Catapult backend.

Weights are balanced so GEMM accumulators fit 16 bits, which tensor_slice needs to stay bit-exact.
The GAP accumulator is left wide so its /64 is exact; its own output quantizer matches Keras.
Run: python -m experiments.benchmarks.cnn.cnn_catapult --help (tools/atlas_example.py)
"""

import sys
from pathlib import Path

import numpy as np
import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import QConv2D, QGlobalAvgPool2D, QDense

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "cnn"
LAYERS = ["conv1", "conv2", "dense"]
BIT_EXACT = True
CLOCK_NS = 2.0     # HLS clock (ns)

WC1_INT = np.array([[[[-12, 29, -14, -10], [-24, 19, 7, -7], [8, -13, -10, 30], [19, -24, -26, -10]], [[-28, -31, 12, -20], [21, 20, -13, 13], [-27, 2, -4, -34], [17, 26, 15, 5]], [[32, 7, -6, -10], [3, 10, -1, -11], [7, -1, -32, -10], [10, -29, -34, -18]]], [[[-17, 22, 28, 23], [-2, 11, 12, 2], [6, -31, 3, -24], [7, 17, 26, -5]], [[-6, -30, 29, 20], [-19, -9, 24, 2], [-22, 1, 19, 29], [-28, 14, 21, -7]], [[-18, -3, -23, 29], [-17, 1, 10, -19], [-15, -26, 1, -29], [-12, 19, 36, 14]]], [[[-32, -21, 8, -5], [33, -7, -13, -33], [16, 3, -7, -20], [-31, -30, -34, -10]], [[5, -32, -9, -32], [28, 27, 18, -24], [-26, 11, -31, -34], [-12, -29, -21, -26]], [[26, 26, 24, -20], [28, 11, -31, 10], [-18, 13, 29, -2], [-29, 1, 1, -32]]]], dtype=np.int64)
BC1_INT = np.array([-9, -4, 4, -16], dtype=np.int64)
WC2_INT = np.array([[[[-6, -33, 4, 8, -25, 31, -21, -20], [-40, -18, 14, -4, -15, 38, 29, 6], [11, 48, -43, 25, 33, 38, -7, -15], [-33, 27, -47, 4, -4, 41, 19, 48]], [[-6, -41, -35, -33, 5, 9, 45, 22], [-22, 41, 16, -34, -17, 11, -32, -43], [-19, 24, 14, 7, -1, 36, 29, -37], [16, 2, -20, -1, -11, 4, -46, 46]], [[-20, 46, 22, -20, 41, -41, -23, -20], [0, 30, 9, 23, 48, -35, 34, 10], [-10, 19, 46, -32, 38, -43, 28, -33], [-25, -26, 26, 13, 31, 6, 44, 40]]], [[[6, -15, -32, 13, -17, 16, 37, -21], [28, 5, 19, 47, 35, 48, 2, -7], [12, 31, 45, -16, 9, 29, 38, -12], [36, 27, -13, -41, -14, -29, 35, 12]], [[-39, -27, -41, 20, 48, 17, -44, -20], [-26, -18, -12, 31, -4, -37, 43, -45], [-42, -32, 48, 39, 6, 17, -38, 12], [28, 38, 3, 3, -15, -37, 47, -12]], [[19, -6, -27, 34, 18, 11, -42, -42], [8, 15, 41, 33, 27, -40, -33, 41], [11, -42, 29, -19, -22, 13, -5, 0], [-26, -31, -13, -32, 8, -21, 15, 29]]], [[[-45, -33, -15, 28, -23, -16, -14, -15], [9, -5, 15, -33, -8, -11, -20, 5], [46, -20, -10, -32, -45, -40, -48, -4], [-27, 3, 28, -19, -18, -48, -30, -3]], [[-16, 44, 31, 8, -28, 2, -25, -4], [-39, -16, -47, 9, -26, 30, -15, -38], [-9, -4, 35, 16, -46, -42, 37, -13], [-4, -34, -30, -30, -5, 14, -9, 15]], [[3, 13, 31, -17, 21, 34, 42, 27], [48, 9, -21, 12, -47, -23, 29, -23], [25, 26, 36, -46, -23, 24, 11, 33], [-31, -16, 27, -2, 19, -2, -20, 29]]]], dtype=np.int64)
BC2_INT = np.array([-11, 15, -31, -32, 9, 24, 9, -24], dtype=np.int64)
WD_INT = np.array([[-6, -19, 24, -5, -2, 20], [-15, -15, 18, 21, 32, -26], [10, -4, 26, 22, -3, -20], [3, -13, -31, -10, 13, -19], [15, 27, -1, 4, 28, 22], [-15, 2, 25, -16, -30, -15], [18, 29, 14, -19, -15, -32], [-29, 8, -25, -10, 27, -2]], dtype=np.int64)
BD_INT = np.array([-16, -24, 12, -1, -22, -23], dtype=np.int64)


def build_model():
    iq_in = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3, trainable=False)
    kq = QuantizerConfig('kbi', 'weight', k0=True, b0=7, i0=0,
                         overflow_mode='WRAP', round_mode='RND', trainable=False)
    bq = QuantizerConfig('kbi', 'bias', k0=True, b0=7, i0=0,
                         overflow_mode='WRAP', round_mode='RND', trainable=False)
    hid_oq = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=5, trainable=False)
    out_oq = QuantizerConfig('kbi', 'datalane', k0=True, b0=15, i0=6, trainable=False)
    gap_iq = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=5, trainable=False)
    gap_oq = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3, trainable=False)

    inp = keras.layers.Input((12, 12, 4), name=f'{NAME}_in')
    x = QConv2D(4, kernel_size=(3, 3), strides=(1, 1), padding='valid', name='conv1',
                iq_conf=iq_in, kq_conf=kq, bq_conf=bq,
                enable_oq=True, oq_conf=hid_oq)(inp)
    x = keras.layers.LeakyReLU(negative_slope=0.0625, name='relu1')(x)
    x = QConv2D(8, kernel_size=(3, 3), strides=(1, 1), padding='valid', name='conv2',
                iq_conf=hid_oq, kq_conf=kq, bq_conf=bq,
                enable_oq=True, oq_conf=hid_oq)(x)
    x = QGlobalAvgPool2D(name='gap', iq_conf=gap_iq, oq_conf=gap_oq,
                         enable_oq=True)(x)
    out = QDense(6, name='dense', iq_conf=gap_oq, kq_conf=kq, bq_conf=bq,
                 enable_oq=True, oq_conf=out_oq)(x)
    model = keras.Model(inp, out)

    model(np.zeros((1, 12, 12, 4), dtype=np.float32))

    c1 = model.get_layer('conv1')
    c1._kernel.assign(WC1_INT.astype(np.float32) / 128.0)
    c1.bias.assign(BC1_INT.astype(np.float32) / 128.0)
    c2 = model.get_layer('conv2')
    c2._kernel.assign(WC2_INT.astype(np.float32) / 128.0)
    c2.bias.assign(BC2_INT.astype(np.float32) / 128.0)
    dn = model.get_layer('dense')
    dn._kernel.assign(WD_INT.astype(np.float32) / 128.0)
    dn.bias.assign(BD_INT.astype(np.float32) / 128.0)
    return model


def make_test_inputs(n=64, seed=1234):
    """Samples on the fixed<8,4> grid: mantissas in [-128, 127] -> values k/16, |x|<=8."""
    rng = np.random.default_rng(seed)
    ints = rng.integers(-128, 128, size=(n, 12, 12, 4))
    return (ints.astype(np.float32) / 16.0)


CATAPULT_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ReuseFactor': 1,
            'Strategy': 'Latency',
            'BramFactor': 1000000000,
            'ResetClearsAllRegs': True,  # Catapult stream-conv reset workaround
        },
    },
}

# tensor_slice GEMM target.
CATAPULT_TS_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ReuseFactor': 2,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
            'ResetClearsAllRegs': False,  # GEMM flows: no reset on data registers (control registers keep theirs)
        },
        'LayerName': {
            'conv1': {
                'Strategy': 'GEMM',
            },
            'conv2': {
                'Strategy': 'GEMM',
            },
            'dense': {
                'Strategy': 'GEMM',
            },
            'im2col_conv1': {'ReuseFactor': 1},
            'im2col_conv2': {'ReuseFactor': 1},
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'tensor_slice'},
        'LayerName': {
            'conv1': {'MFold': 13, 'KFold': 1, 'NFold': 1},
            'conv2': {'MFold': 8, 'KFold': 1, 'NFold': 1},
            'dense': {'MFold': 1, 'KFold': 1, 'NFold': 1},
        },
    },
}


CATAPULT_CMVU_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ReuseFactor': 2,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
            'ResetClearsAllRegs': False,  # GEMM flows: no reset on data registers (control registers keep theirs)
        },
        'LayerName': {
            'conv1': {'Strategy': 'GEMM'},
            'conv2': {'Strategy': 'GEMM'},
            'dense': {'Strategy': 'GEMM'},
            'im2col_conv1': {'ReuseFactor': 1},
            'im2col_conv2': {'ReuseFactor': 1},
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu'},
        'LayerName': {
            'conv1': {'KFold': 1, 'NFold': 1},
            'conv2': {'KFold': 1, 'NFold': 1},
            'dense': {'KFold': 1, 'NFold': 1},
        },
    },
}

# Larger cmvu blocks, same HLS side as cmvu.
CATAPULT_CMVU_V2_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu_v2'},
        'LayerName': {'conv1': {'KFold': 1, 'NFold': 1}, 'conv2': {'KFold': 1, 'NFold': 1},
                      'dense': {'KFold': 1, 'NFold': 1}},
    },
}

CATAPULT_CMVU_V3_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu_v3'},
        'LayerName': {'conv1': {'KFold': 1, 'NFold': 1}, 'conv2': {'KFold': 1, 'NFold': 1},
                      'dense': {'KFold': 1, 'NFold': 1}},
    },
}


# sop4 target, same HLS side as cmvu.
CATAPULT_SOP4_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'sop4'},
        'LayerName': {'conv1': {'KFold': 1, 'NFold': 1}, 'conv2': {'KFold': 1, 'NFold': 1},
                      'dense': {'KFold': 1, 'NFold': 1}},
    },
}

CATAPULT_NLDPE_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {'Model': {'Backend': 'catapult', 'Target': 'nldpe'}},
}
CATAPULT_NLDPE_CONFIG['HLSConfig']['Model']['ReuseFactor'] = 1

if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.tools.atlas_example import main
    main(sys.modules[__name__])
