#!/usr/bin/env python3
"""HGQ2 transformer encoder block (L=16, D=16, H=2, key_dim=8; FFN 16 -> 32 relu -> 16), Catapult backend.

The pre-FFN normalization is an inference BatchNorm fused into ffn1 (QBatchNormDense), so there is no
separate normalization stage. Operand types (all weights/bias fixed<8,1>, accumulators left to bit_exact):
  - Q/K/V and QK operands fixed<8,2>; softmax input fixed<16,7>; softmax output signed fixed<8,2>.
  - aV: fixed<8,2> x fixed<8,2>; output projection input fixed<8,2>; residual QAdd -> fixed<8,2>.
  - ffn1 input fixed<8,2>, hidden fixed<8,3>; model output fixed<16,7>.
Run: python -m experiments.benchmarks.transformer.transformer_catapult --help (tools/atlas_example.py)
"""
import sys
from pathlib import Path

import numpy as np
import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import Quantizer, QMultiHeadAttention, QAdd, QDense, QBatchNormDense

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "transformer"
LAYER = "mha"
IO_TYPE = "io_stream"
GEMM_IO_TYPE = "io_stream"
# Bit-exact vs HGQ2.
BIT_EXACT = True
CLOCK_NS = 2.0     # HLS clock (ns)
# Catapult directives set before every `go architect` (tools/atlas_example.py): the softmax
# process gets CLOCK_OVERHEAD 40 (default 20) so its schedule closes at 2 ns; others keep 20.
CATAPULT_DIRECTIVES = {'*softmax*/core/CLOCK_OVERHEAD': 40}
SOFTMAX_OUT_B0 = 8

L = 16
D = 16
H = 2
KD = 8          # per-head key/value dim
K = D
R = 0

I_QK = 7           # QK accum: 2**(I_QK-1) > 8*KD/2=32
FRAC_QK = 12
I_GAP = 7          # softmax gap: 2**I_GAP > 8*KD=64
I_INV = 5          # softmax exp-sum: i0 = ceil(log2(L+1))
I_AV = 7           # aV accum: 2**(I_AV-1) > 2*L=32
FRAC_AV = 12       # product frac bits (fixed<8,2> x fixed<8,2>)

W_Q0 = np.array([[-5, 8, -19, -6, 29, -28, 13, 19], [1, 24, -20, 5, 3, 16, -26, 22], [-15, 1, -23, -15, 9, 17, 1, 23], [-6, -20, -8, 26, 7, -26, -2, 7], [3, 0, -5, -1, -14, -27, -29, 5], [18, 8, -25, 7, 7,
 -20, -21, -26], [22, 15, 13, -4, 8, -12, -31, 24], [-28, 28, -26, 24, 17, -3, -3, 17], [-3, -18, -22, 28, 4, -12, -11, 2], [-26, 2, 13, 12, 17, -25, 7, -12], [-13, 12, 1, 21, -20, 23, -10,
 17], [-26, -28, -1, -30, -10, -23, -19, 0], [-21, 19, 23, 30, 1, 6, -8, -23], [18, 30, -11, -16, -20, 6, -20, -27], [9, 7, -22, 14, 7, 0, 9, 23], [21, 27, 12, -7, -25, 3, -4, 0]], dtype=np.int64)
B_Q0 = np.array([-15, -17, -19, -28, -13, -19, -22, -22], dtype=np.int64)
W_Q1 = np.array([[13, -15, -17, 19, 21, -17, 17, -11], [18, 24, -23, -29, 20, -22, 12, 14], [31, -9, 24, 0, -23, 23, 2, 15], [5, -19, 0, 16, 0, 3, -4, 27], [-4, 6, 28, -26, 5, 10, 28, 11], [-18, 15, 0, -1,
 15, -31, 7, 19], [-2, -19, -12, -12, -24, -5, 10, -11], [9, 30, -21, 25, 23, 14, 15, -1], [15, -9, -24, -8, -21, 22, 7, 23], [24, 15, 2, 14, -12, -22, 26, -27], [-30, 14, 25, -26, -29, 18,
 23, -17], [-2, 30, 11, -15, -6, 1, 21, -15], [-19, 17, 12, 16, 5, 12, -10, 5], [20, 2, 3, 25, 0, 7, 2, 15], [-9, 7, 26, 15, 26, -30, 31, -25], [29, 13, -21, 0, 18, 10, -11, 12]], dtype=np.int64)
B_Q1 = np.array([13, 6, -2, -24, -13, -22, 13, -14], dtype=np.int64)
W_K0 = np.array([[11, -21, -27, 28, 15, -13, 26, 26], [-30, 7, 17, -12, -24, 29, -13, 24], [6, -32, 23, -15, -8, 14, 0, -9], [-12, -2, 27, 18, 20, -16, 2, -32], [-14, -19, 0, 5, -18, 13, 15, -14], [-25, 14,
 5, -9, -2, 22, -10, 0], [6, -7, 8, 18, 19, 14, 17, 31], [9, 9, 5, 12, -9, 11, 16, 8], [-13, 18, 10, 28, 9, 23, 28, -19], [-14, 4, -11, 3, -8, 14, 6, 11], [7, 5, -26, -13, -5, 14, -17, -4],
 [-25, -16, 4, 4, 23, 10, 1, 19], [-2, 21, -20, -18, 8, 10, -27, -6], [17, 6, -21, 5, 9, -32, 24, 4], [-29, -27, 27, 13, 10, 4, -16, -15], [14, 12, 15, -20, 18, 7, 32, -4]], dtype=np.int64)
# (No B_K arrays anywhere below: the 2-head key dense is bias-free.)
W_K1 = np.array([[23, -13, 4, -3, 17, -13, 14, 4], [-20, -6, -26, -5, 28, -31, 21, -2], [8, -26, -7, -23, 32, -20, -3, 26], [-5, 23, -32, 4, -4, -31, -6, -4], [-27, -6, -13, -16, 25, -4, -6, -5], [-21, -9,
 -12, 15, 15, -4, -27, -13], [13, -11, -13, 29, -9, 16, -29, -30], [8, -12, -8, 30, -9, 19, 14, -19], [-20, 26, -7, 8, -2, -31, 18, -32], [-10, -6, -17, 15, 27, -4, 2, 7], [27, -20, -26, 8,
 -12, -24, -6, -10], [0, 13, 2, -4, 9, 9, -11, -24], [-25, 18, -22, -29, -26, -17, 30, -16], [28, 9, 25, 8, -20, -21, 10, -27], [0, -21, 21, -26, 5, 0, -27, 11], [-12, 27, 11, 25, -8, -2, 22,
  16]], dtype=np.int64)
W_V0 = np.array([[-5, 10, -10, -10, -10, 5, 3, 12], [1, 2, -3, -1, 0, -8, -7, 1], [-16, -11, -16, -16, 7, 1, 15, 12], [-1, 9, -6, -5, 9, -7, 0, 13], [3, -5, 13, -15, 0, -13, -8, 3], [7, -16, -12, -6, 7, 7,
 -2, 12], [5, 8, 11, -6, 10, 15, 15, 10], [-7, -4, 14, 1, -9, 7, -15, 0], [12, -13, 3, 0, 10, 4, 6, 11], [13, 14, -4, -2, 12, -1, -7, 0], [5, -3, 5, -8, 13, 11, 10, -2], [0, -8, -3, -8, -4, 5,
 -3, 1], [11, 13, -13, -14, 6, 10, 14, -14], [-3, -3, -1, -11, 13, -9, -8, 12], [-5, 3, -2, 11, 10, -8, -1, -12], [6, -1, 0, 9, 3, 12, 5, -7]], dtype=np.int64)
B_V0 = np.array([-9, -11, 13, 4, 2, -4, 8, 9], dtype=np.int64)
W_V1 = np.array([[7, -13, 8, -13, 0, 15, -4, -1], [-12, 15, -12, 4, 1, 16, 7, 13], [13, 4, 5, -3, 4, 1, -1, -9], [-12, 4, -8, -2, -15, 7, -7, -13], [0, 4, -2, -14, -2, 12, -2, -1], [-8, -3, -14, -14, 12, 0,
 7, 9], [9, -4, -11, -4, -15, 10, 11, 14], [12, -9, 6, 5, 14, -1, -3, 7], [12, -4, -10, 6, 13, 4, 5, -4], [6, 10, 15, 13, -1, 4, 13, 6], [-1, 6, -5, -2, -5, 4, -2, 1], [-6, -7, -2, -1, -16,
 -9, -9, 1], [0, -14, -12, -15, -5, -11, 5, -10], [8, 6, -4, 14, 0, 1, -13, -16], [-6, 13, 10, 3, -5, 6, -4, -12], [10, -5, 0, -13, -2, -14, -13, 0]], dtype=np.int64)
B_V1 = np.array([11, -11, -12, -2, -1, 1, -2, -12], dtype=np.int64)
W_O0 = np.array([[-5, -9, -7, 13, 5, 16, -13, 6, -16, 10, -3, -1, 0, 7, -13, 14], [-9, 4, 3, -5, 10, 0, -2, 0, 10, -11, 0, 7, 0, -13, 0, 6], [0, -13, -6, -14, 2, 2, 5, 0, 4, 3, 11, -5, 12, 0, 6, 0], [0, -1,
 -11, -14, 2, -3, -9, -16, 3, -4, 5, 10, -13, 0, 2, 0], [-11, 1, 4, -1, 2, 0, 0, 0, -1, 5, 0, -10, -4, 0, 9, -2], [9, 8, -6, -8, -8, 12, -4, 4, -7, -1, -5, 7, 0, -9, -9, -6], [-11, 0, -7, 6,
 10, -9, -10, -8, 0, 13, -10, 0, 11, 11, -3, -1], [10, -3, -12, 0, -8, 0, 11, 0, -10, 3, 8, -12, -2, 6, -5, 4]], dtype=np.int64)
W_O1 = np.array([[-1, 11, -4, -3, -9, -13, -3, -14, 4, 0, 6, 0, 10, 5, 10, -2], [-1, -5, 0, 1, 11, 3, 9, -7, -12, 14, 10, 2, 5, -10, -14, 16], [0, 4, -7, -1, 4, -5, 0, 12, 4, 9, 0, -5, 0, -6, -6, 10], [0, -2,
 0, 5, -3, -7, 12, -6, 1, 0, 0, 13, -11, 4, -11, -10], [0, 5, -9, -2, -1, -7, 0, 3, 4, 0, -9, -5, -11, 10, 5, 4], [15, 12, -9, -9, 0, 0, -3, 13, -1, 7, 11, -10, 4, -3, 2, 3], [14, -14, -2, 6,
 11, -13, 7, -3, -3, 8, 13, 5, 7, 0, 0, -14], [9, 3, 8, 7, 9, -4, 7, 4, -9, 6, 4, 3, 5, -11, 0, 3]], dtype=np.int64)
B_O = np.array([-1, 7, 3, 2, -8, -12, 1, 0, 3, 10, -5, 5, -1, 3, -5, -4], dtype=np.int64)
W_F1 = np.array([[-12, -6, 3, -5, 12, -16, 6, 12, 8, -10, 11, -15, 6, -5, 7, 16, 15, 2, -4, 15, -10, 7, 15, -1, -6, 10, -8, 2, -4, -1, 16, -1], [8, -7, 0, -9, -10, 9, 12, 0, -11, -9, 3, 6, -8, -10, -7, 8, 5,
 2, 6, -11, -9, 1, -14, 3, -5, -3, -13, -2, -7, 5, 11, -2], [-7, 12, -6, 7, -10, -16, 8, 14, 1, -5, 11, -12, -15, -8, 11, 1, 10, -9, -1, 13, -6, -3, 4, 14, -1, -4, -2, 5, 10, -16, -4, -10],
 [-15, 13, -14, -5, 6, -9, -13, -15, 5, 11, -8, -2, -10, -10, -15, 7, 3, 8, 11, -8, -16, -3, 12, 10, 16, -4, -8, -3, -1, 12, 3, 4], [11, 0, 11, -9, 8, -10, 13, 1, -16, -14, -13, 3, -13, -13,
 1, -2, -5, 2, -16, 10, -1, 12, 0, 12, -3, -10, -6, -10, -11, -8, 6, -15], [-10, -13, -2, -8, 0, -5, -3, 15, -10, -6, -8, -16, -5, -10, 4, -5, -14, -8, 7, -7, 3, -2, -7, 1, -2, 13, -9, -9, 11,
 12, 12, -5], [11, 14, 12, -9, 16, -10, 5, 2, -8, -3, 15, -3, -7, 13, 6, 9, 1, -4, -15, 8, 5, 11, -3, -5, -13, 5, 15, -6, 16, 7, 1, -2], [-12, 12, -12, -14, 16, -5, 12, 8, 8, -8, 11, 12, -2,
 -8, 1, -1, 13, -13, 1, 15, -13, 16, 16, 2, 13, 15, 13, -13, 12, -15, -2, -2], [6, 13, 11, 8, -14, 8, 15, -11, 13, 16, 6, 11, -14, 15, -8, 12, 11, 5, 3, 1, 9, -5, -1, 6, -6, -8, -14, 7, -13,
 4, 1, 0], [-3, -5, 10, 5, 5, 16, 13, 15, 16, -1, -3, -14, -10, 8, -13, 16, 4, -12, 6, -8, 3, -3, -9, -13, -11, 0, -4, 16, 1, 14, 2, -16], [-15, -3, -5, -7, 7, 10, 0, 6, 8, 11, 2, -13, -13, 1,
 -6, 3, 10, 11, -16, -5, 8, -1, 1, -7, -8, 9, -8, 14, -6, 0, -10, -9], [10, -13, 9, 8, -8, 6, -4, 2, 0, -4, 4, 14, -4, -5, -15, 4, 1, 15, -1, -9, -10, 16, 6, 1, -12, 9, -1, 5, -12, -8, -11,
 12], [-2, 10, 15, -7, -14, -7, 0, 2, -15, 16, -15, -11, 8, 14, 12, 11, 10, 13, 13, -9, -10, 2, -12, 14, 13, -10, -5, -10, -10, -16, 4, -2], [-6, -10, 15, -9, -16, -1, 14, -13, 4, -6, -7, -7,
 -10, -1, 14, 4, -4, 3, -9, 12, -4, 1, 1, -15, -1, 16, 7, -5, -2, -12, 5, -13], [-15, 10, 3, -11, -9, 4, 1, 3, -13, 15, -3, -11, 15, 0, -6, 3, 4, -5, 11, 5, -2, -16, 12, 1, 3, -5, -7, -9, 8,
 16, 10, -12], [-9, 12, 0, -5, -15, -2, -4, 4, -2, 15, -5, -2, -2, 9, -4, -8, 5, 11, -10, 15, 4, -7, -3, 15, 11, 10, 2, 5, 16, 14, 1, -4]], dtype=np.int64)
B_F1 = np.array([8, 16, 32, 0, 6, 25, -6, 12, -13, -2, 4, 6, 30, -20, 8, 2, 28, -19, -28, -2, 3, 23, 22, 10, -11, -12, -31, 15, -3, 15, 9, 17], dtype=np.int64)
W_F2 = np.array([[0, -1, 7, 6, 4, 6, 5, -1, 5, 0, 0, 4, 6, 5, 4, -1], [1, 3, 3, 2, 0, -2, -3, 4, 3, -6, 2, -6, -6, -7, 5, 0], [0, -5, 5, -4, 1, 6, 6, 2, 4, 4, 6, 7, 2, 0, 0, -2], [2, 8, -5, 6, -6, 1, 0, 2, 3,
 3, -7, 8, -4, 6, -1, -6], [1, -3, 7, 8, 3, 5, 5, 0, 6, 4, 2, 1, 3, -6, -6, -7], [-4, 0, 0, -4, 0, 0, -3, 6, 0, 0, -1, 5, -6, -1, 0, -2], [7, 0, -5, -3, 3, -3, -5, 4, -5, 4, 3, -6, -5, 0, -4,
 -3], [-4, -4, 0, 2, 4, 5, -7, 0, -7, -3, 8, 4, -5, 4, -4, -4], [7, 0, 7, 0, -7, 0, 4, 3, 1, 0, 4, -8, -6, 0, 3, 3], [-6, 2, 6, 6, -4, 0, 4, 0, 0, 1, 0, -4, -3, 4, 1, 4], [-4, -3, -6, -4, 3,
 0, 7, 7, -2, 8, -6, -6, 2, -6, 4, 3], [6, 6, -1, -3, 7, 7, -1, 2, 2, 5, 2, 0, 0, -4, -4, 4], [0, 5, -5, 4, 0, -6, -8, -1, 1, -2, 3, -7, -1, -4, 8, 0], [-1, 0, -2, -8, -4, 3, -6, 3, 0, 0, -7,
 6, 4, -1, -3, -6], [2, 2, 4, 2, 7, 7, -2, -3, 8, 6, 1, 2, 6, 0, 0, -4], [3, -6, -6, -4, 0, 0, -4, 3, 6, -6, -2, 0, -7, 7, -5, -8], [3, 1, 6, -3, 5, -4, 2, 4, 6, 8, -1, 6, -3, 5, 6, 2], [6, 3,
 4, -3, -1, 7, 3, 6, 0, -1, -7, 3, 6, -2, 0, 6], [-2, -3, 0, 1, -4, -2, 2, -5, 0, -3, -2, 0, 0, 1, -7, 4], [-7, -3, 0, 0, -5, -6, 6, -3, 1, 0, 4, -1, 4, 1, 7, -4], [2, -5, 2, -6, -1, -3, 0,
 -3, -3, -6, 4, -1, 4, -4, 1, -2], [4, -7, 0, 3, 1, 4, -3, 2, -5, 6, -4, 0, -2, 2, -4, 5], [0, 4, -1, 1, 4, -6, 2, -1, 1, -3, 0, -2, 0, 6, -6, 1], [-5, -6, 0, 6, 5, 2, 0, 0, -7, 0, 0, 7, 5,
 -4, 0, 3], [-6, 0, 0, 1, 7, 0, 0, -6, -4, 2, 7, 0, -4, 6, -3, 7], [-5, -5, 6, -6, 1, 6, -2, 4, -6, -4, -5, -3, 3, -6, 0, 0], [-1, -4, 0, 7, -1, -3, 0, 0, 2, 2, -7, 0, -4, 1, 4, -3], [-5, 2,
 6, 6, -4, 4, -4, 8, 5, 3, 4, -2, -3, -4, -6, 7], [-4, 2, -8, 0, -3, -6, -7, -6, -2, -4, -3, -2, 0, 0, 4, -7], [-1, 5, -3, 0, -3, -5, 7, -7, 7, -7, -5, -8, 4, 5, 4, 2], [-7, -7, -1, -2, 5, 0,
 0, -7, 0, 2, 1, -2, -1, -7, 0, 0], [5, 6, -4, 0, 5, 0, -2, -6, 6, -5, -2, 0, 2, 1, 5, 1]], dtype=np.int64)
B_F2 = np.array([4, -5, -12, 3, 27, -24, -9, 23, 25, -26, -12, -6, 8, -12, 23, -8], dtype=np.int64)


# Inference BatchNorm statistics fused into ffn1 (per input channel of ffn1):
# scale 1/sqrt(var+eps) in {0.5, 1}, mean k/128 with |k| <= 16.
BN_EPS = 1e-3
BN_SCALE = np.array([1, 0.5, 1, 1, 0.5, 1, 0.5, 1, 1, 1, 0.5, 1, 0.5, 1, 1, 0.5])
BN_MEAN = np.array([3, -9, 14, 0, -5, 11, -16, 7, -2, 8, 16, -12, 5, -7, 1, -4], dtype=np.int64)


def _kbi(kind, b0, i0, unsigned=False, table=False):
    return QuantizerConfig('kbi', 'table' if table else kind, k0=not unsigned,
                           b0=b0, i0=i0, overflow_mode='WRAP', round_mode='RND',
                           trainable=False)


def build_model():
    qkvo_iq = _kbi('datalane', 7, 0)
    qkvo_kq = _kbi('weight', 7, 0)
    qkvo_bq = _kbi('bias', 7, 0)
    qkvo_oq = _kbi('datalane', 7, 1)
    softmax_iq = _kbi('datalane', 15, I_QK - 1)
    # signed softmax output for cross-flow uniformity + tensor_slice (no unsigned zero-point path);
    # signed and <= 8 bits total -> fixed<8,2>: b0=SOFTMAX_OUT_B0-1 magnitude bits + sign, i0=1
    # -> 2 integer bits (range [-2,2)) so 1.0 fits, 6 fractional bits.
    softmax_oq = _kbi('datalane', SOFTMAX_OUT_B0 - 1, 1, unsigned=False)
    exp_iq = _kbi('datalane', I_GAP + 3, I_GAP, unsigned=True)
    inv_iq = _kbi('datalane', I_INV + 6, I_INV, unsigned=True)
    exp_oq = QuantizerConfig('kbi', 'table', k0=False, b0=10, i0=1, trainable=False)
    inv_oq = QuantizerConfig('kbi', 'table', k0=False, b0=10, i0=1, trainable=False)
    add_iq = _kbi('datalane', 7, 0)
    add_oq = _kbi('datalane', 7, 1)
    ffn_iq = _kbi('datalane', 7, 1)        # the residual, |x| < 2
    ffn_hid_oq = _kbi('datalane', 7, 2)    # |hidden| < 2.2
    out_oq = _kbi('datalane', 15, 6)

    inp = keras.layers.Input((L, D), name=f'{NAME}_in')
    q = Quantizer(qkvo_iq, name='q')(inp)
    v = Quantizer(qkvo_iq, name='v')(inp)
    mha = QMultiHeadAttention(
        num_heads=H, key_dim=KD, name=LAYER,
        qkvo_iq_conf=qkvo_iq, qkvo_kq_conf=qkvo_kq, qkvo_bq_conf=qkvo_bq,
        qkvo_oq_conf=_kbi('datalane', 7, 0),
        softmax_iq_conf=softmax_iq, softmax_oq_conf=softmax_oq,
        softmax_exp_iq_conf=exp_iq, softmax_inv_iq_conf=inv_iq,
        softmax_exp_oq_conf=exp_oq, softmax_inv_oq_conf=inv_oq,
        # Quantize the attention scores (the QK result) to softmax_iq_conf, 16 bits, in the model
        # itself: without it HGQ2 feeds the softmax the full-precision scores, and a flow that
        # holds QK at 16 bits no longer matches the golden bit for bit.
        softmax_enable_iq=True,
    )
    attn = mha(query=q, value=v)
    resid = QAdd(name='resid', iq_confs=[add_iq, add_iq],
                 oq_conf=add_oq, enable_oq=True)([attn, q])
    # BatchNorm over ffn1's input channels, fused into ffn1's kernel and bias.
    hid = QBatchNormDense(32, activation='relu', name='ffn1', iq_conf=ffn_iq,
                          kq_conf=qkvo_kq, bq_conf=qkvo_bq, epsilon=BN_EPS,
                          enable_oq=True, oq_conf=ffn_hid_oq)(resid)
    out = QDense(D, name='ffn2', iq_conf=ffn_hid_oq, kq_conf=qkvo_kq,
                 bq_conf=qkvo_bq, enable_oq=True, oq_conf=out_oq)(hid)
    model = keras.Model(inp, out)

    model(np.zeros((1, L, D), dtype=np.float32))

    def assign(w, b, dst_w, dst_b):
        dst_w.assign(w.astype(np.float32) / 128.0)
        if b is not None and dst_b is not None:
            dst_b.assign(b.astype(np.float32) / 128.0)

    assign(np.stack([W_Q0, W_Q1], axis=1), np.stack([B_Q0, B_Q1], axis=0),
           mha._query_dense._kernel, mha._query_dense.bias)
    assign(np.stack([W_K0, W_K1], axis=1), None,  # 2-head key dense is bias-free
           mha._key_dense._kernel, mha._key_dense.bias)
    assign(np.stack([W_V0, W_V1], axis=1), np.stack([B_V0, B_V1], axis=0),
           mha._value_dense._kernel, mha._value_dense.bias)
    assign(np.stack([W_O0, W_O1], axis=0), B_O,
           mha._output_dense._kernel, mha._output_dense.bias)
    model.get_layer('ffn1')._kernel.assign(W_F1.astype(np.float32) / 128.0)
    model.get_layer('ffn1').bias.assign(B_F1.astype(np.float32) / 128.0)
    model.get_layer('ffn2')._kernel.assign(W_F2.astype(np.float32) / 128.0)
    model.get_layer('ffn2').bias.assign(B_F2.astype(np.float32) / 128.0)
    ffn1 = model.get_layer('ffn1')
    ffn1.bn_gamma.assign(np.ones(D, dtype=np.float32))
    ffn1.moving_mean.assign(BN_MEAN.astype(np.float32) / 128.0)
    ffn1.moving_variance.assign((1.0 / BN_SCALE.astype(np.float32) ** 2) - BN_EPS)
    return model


def make_test_inputs(n=64, seed=1234):
    """Samples on the fixed<8,1> grid: mantissas in [-128, 127] -> k/128."""
    rng = np.random.default_rng(seed)
    ints = rng.integers(-128, 128, size=(n, L, D))
    return (ints.astype(np.float32) / 128.0)


CATAPULT_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ResetClearsAllRegs': False,
            'ReuseFactor': 1,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
        },
        # Softmax: stable table kernel at Latency, RF 1 (one row per cycle); the model-wide
        # Resource strategy would pick the folded kernel (II = RF per row).
        'LayerType': {'Softmax': {'Strategy': 'Latency', 'Implementation': 'stable', 'ReuseFactor': 1}},
        'LayerName': {
            'transformer_in': {'Precision': {'result': 'fixed<8,1,RND,WRAP,0>'}},
            'mha_QK': {
                'Precision': {
                    'result': 'fixed<16,7,RND,WRAP,0>',
                },
            },
            'mha_aV': {
                'Precision': {
                    'result': 'fixed<16,7,RND,WRAP,0>',
                },
            },
            # fifo-auto sizes the residual skip edge, which reconverges after the attention chain.
        },
    },
}

# tensor_slice variant: its two-operand stream glue (gemm_ip_stream_buffered_b) takes B as
# column-major K-width beats and buffers all N columns before the run, so QK / aV keep
# SecondOperandRowMajor False there (mvau needs True for aV: row-major K-row beats).
CATAPULT_TS_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ResetClearsAllRegs': False,
            'ReuseFactor': 1,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
            'SecondOperandRowMajor': False,
        },
        'LayerType': {'Softmax': {'Strategy': 'Latency', 'Implementation': 'stable', 'ReuseFactor': 1}},
        'LayerName': {
            'transformer_in': {'Precision': {'result': 'fixed<8,1,RND,WRAP,0>'}},
            'mha_query': {
                'Strategy': 'GEMM',
            },
            'mha_key': {
                'Strategy': 'GEMM',
            },
            'mha_value': {
                'Strategy': 'GEMM',
            },
            'mha_attention_output': {
                'Strategy': 'GEMM',
            },
            'mha_QK': {
                'Precision': {
                    'result': 'fixed<16,7,RND,WRAP,0>',
                },
                'Strategy': 'GEMM',
                'SecondOperandRowMajor': False,
            },
            'mha_aV': {
                'Precision': {
                    'result': 'fixed<16,7,RND,WRAP,0>',
                },
                'Strategy': 'GEMM',
                'SecondOperandRowMajor': False,
            },
            'ffn1': {
                'Strategy': 'GEMM',
            },
            'ffn2': {
                'Strategy': 'GEMM',
            },
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'tensor_slice'},
        # RF 1: every GEMM unfolded (M, K and N fully spatial).
        'LayerName': {n: {'MFold': 1, 'KFold': 1, 'NFold': 1} for n in (
            'mha_query', 'mha_key', 'mha_value', 'mha_attention_output', 'mha_QK_h0', 'mha_QK_h1',
            'mha_aV_h0', 'mha_aV_h1', 'ffn1', 'ffn2')},
    },
}


# cmvu at RF 1: every GEMM fully spatial (KFold 1, NFold 1).
CATAPULT_CMVU_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_TS_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu'},
        'LayerName': {
            'mha_query': {'KFold': 1, 'NFold': 1},              # 16x16x16 -> 4 blocks
            'mha_key': {'KFold': 1, 'NFold': 1},
            'mha_value': {'KFold': 1, 'NFold': 1},
            'mha_attention_output': {'KFold': 1, 'NFold': 1},
            'mha_QK_h0': {'KFold': 1, 'NFold': 1},              # 16x8x16, runtime B -> 2 blocks
            'mha_QK_h1': {'KFold': 1, 'NFold': 1},
            'mha_aV_h0': {'KFold': 1, 'NFold': 1},              # 16x16x8, runtime B -> 2 blocks
            'mha_aV_h1': {'KFold': 1, 'NFold': 1},
            'ffn1': {'KFold': 1, 'NFold': 1},                   # 16x16x32 (BN fused) -> 8 blocks
            'ffn2': {'KFold': 1, 'NFold': 1},                   # 16x32x16 -> 8 blocks
        },
    },
}
CATAPULT_CMVU_CONFIG['HLSConfig']['Model']['ReuseFactor'] = 1
# cmvu takes a row-major B, so aV reads V directly (tensor_slice needs column-major V^T).
CATAPULT_CMVU_CONFIG['HLSConfig']['LayerName']['mha_aV']['SecondOperandRowMajor'] = True

# sop4 at RF 1: every GEMM fully spatial, on the cmvu HLS side.
CATAPULT_SOP4_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'sop4'},
        'LayerName': {n: {'KFold': 1, 'NFold': 1} for n in (
            'mha_query', 'mha_key', 'mha_value', 'mha_attention_output', 'mha_QK_h0', 'mha_QK_h1',
            'mha_aV_h0', 'mha_aV_h1', 'ffn1', 'ffn2')},
    },
}
# Larger cmvu blocks (cmvu_v2, cmvu_v3) on the cmvu HLS side; every GEMM fully spatial.
_GEMMS = ('mha_query', 'mha_key', 'mha_value', 'mha_attention_output', 'mha_QK_h0', 'mha_QK_h1',
          'mha_aV_h0', 'mha_aV_h1', 'ffn1', 'ffn2')
CATAPULT_CMVU_V2_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {'Model': {'Backend': 'catapult', 'Target': 'cmvu_v2'},
                    'LayerName': {n: {'KFold': 1, 'NFold': 1} for n in _GEMMS}},
}
CATAPULT_CMVU_V3_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {'Model': {'Backend': 'catapult', 'Target': 'cmvu_v3'},
                    'LayerName': {n: {'KFold': 1, 'NFold': 1} for n in _GEMMS}},
}

# nldpe: offload the 5 full-K static-weight projections (Q/K/V/FFN1/FFN2);
# dynamic QK^T, aV, Softmax, and O (which consumes aV's 8-wide per-head soft-logic beat)
# stay on hls4ml soft logic.
_NLDPE_HLS = __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig'])
_NLDPE_HLS['Model']['ReuseFactor'] = 1
for _dyn in ('mha_QK', 'mha_aV', 'mha_attention_output'):
    _NLDPE_HLS['LayerName'][_dyn].pop('Strategy', None)
    _NLDPE_HLS['LayerName'][_dyn].pop('SecondOperandRowMajor', None)
CATAPULT_NLDPE_CONFIG = {
    'HLSConfig': _NLDPE_HLS,
    'ATLASConfig': {'Model': {'Backend': 'catapult', 'Target': 'nldpe'}},
}

# mixed nldpe + sop4: static projections (Q/K/V/O/FFN1/FFN2) on nldpe;
# dynamic QK^T and aV on sop4 DSP blocks (both exist in nldpe_512x128.xml).
CATAPULT_NLDPE_SOP4_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_SOP4_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'nldpe'},
        'LayerName': {
            'mha_QK_h0': {'Target': 'sop4', 'KFold': 1, 'NFold': 1},
            'mha_QK_h1': {'Target': 'sop4', 'KFold': 1, 'NFold': 1},
            'mha_aV_h0': {'Target': 'sop4', 'KFold': 1, 'NFold': 1},
            'mha_aV_h1': {'Target': 'sop4', 'KFold': 1, 'NFold': 1},
        },
    },
}

if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.tools.atlas_example import main
    main(sys.modules[__name__])
