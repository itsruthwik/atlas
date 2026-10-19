#!/usr/bin/env python3
"""Single-head attention, L=12, d=D=24, Catapult backend, with the softmax exp and inverse-table inputs set so they do not overflow.

GEMM inputs/weights and the softmax table inputs have set precisions; HGQ2 derives the rest. Each 8-bit GEMM
input type covers its worst case:
  - Model input: fixed<8,1>, |x| <= 1.
  - Projection weights/bias: fixed<8,1>, full signed 8-bit range.
  - Q, K, V (HGQ2's qkvo_oq): fixed<8,6>; |q| <= D*1*1 + 1 = 25.
  - Softmax output P (aV input): signed fixed<8,2>.
  - aV result (output projection input, HGQ2's qkvo_iq): fixed<8,6>.
Run: python -m experiments.benchmarks.attention.attention_catapult --help (tools/atlas_example.py)
"""
import sys
from pathlib import Path

import numpy as np
import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import Quantizer, QMultiHeadAttention

REPO_ROOT = Path(__file__).resolve().parents[3]

NAME = "attention"
LAYER = "mha"
IO_TYPE = "io_stream"  # baseline flows: Einsum/EinsumDense io_stream + Resource (native baseline)
GEMM_IO_TYPE = "io_stream"  # GEMM flows: the GEMM IP path is streaming
# Bit-exact vs HGQ2: every precision except the model input grid comes from the HGQ2 model.
BIT_EXACT = True
CLOCK_NS = 2.0     # HLS clock (ns) for every flow
# Catapult directives set before every `go architect` (tools/atlas_example.py): the softmax
# process gets CLOCK_OVERHEAD 40 (default 20) so its schedule closes at 2 ns; others keep 20.
CATAPULT_DIRECTIVES = {'*softmax*/core/CLOCK_OVERHEAD': 40}
SOFTMAX_OUT_B0 = 8 # softmax probability total width (<= 8 for the aV GEMM input; signed, so one bit is the sign)

L = 12
D = 24


# Projection weights: uniform over the full signed 8-bit range (seed 42), and every output column
# holds both -128 and 127, so no column can be narrowed below fixed<8,1>. Per matrix, in the order
# Q, K, V, O: W = rng.integers(-128, 128, size=(24, 24)); two distinct rows per column (rng.choice)
# set to -128 and 127; B = rng.integers(-128, 128, size=24) with B[:2] = (-128, 127).
W_Q = np.array([[-106, 70, 39, -16, -18, 91, -106, 50, -77, -104, 6, 121, 60, 66, 55, 73, 3, -96, 86, -13, 0, -34, -82, 109], [72, 36, -128, 82, 11, -15, -13, -70, -105, 13, 99, -112, 91, 83, 127, 33, -86, 66, 51, -38, -111, 120, -14, 100], [45, -128, 127, -79, -35, -9, -1, -117, 11, -89, 62, 46, 108, 62, -35, 119, -23, -45, 103, -34, -109, -8, 75, -80], [-10, -95, 47, -7, -44, -70, 16, 43, 112, -128, -87, 85, 33, 51, -128, -128, 68, 85, -17, 78, 87, -29, 101, -55], [-67, 46, 35, -93, 85, -77, 78, -127, 75, 73, 71, 42, -8, 52, -58, 71, 14, -11, 1, 127, -119, -93, -66, -99], [-16, 43, 39, -8, 90, 127, -108, 67, 19, 34, 16, 13, -105, -128, 75, -51, -128, -121, -40, -17, -128, -74, -58, -24], [126, 90, -120, -69, 82, -114, 91, -56, 106, -53, -17, 41, -96, 14, 1, 72, 127, 42, -24, -24, -22, 80, -46, -86], [-43, -123, -101, -105, 69, 56, -128, -10, 55, -87, -128, 0, 112, -90, -1, 50, -2, -14, -128, -31, 127, -51, 47, -128], [27, -36, 117, -106, -41, -98, -42, 118, -35, 104, -2, 51, -11, -60, 67, 120, -61, 127, -62, -128, 73, -13, 60, -59], [-108, -104, -14, 103, -96, -12, 52, -77, 56, -50, 79, 20, 127, -83, -10, 91, -124, 66, -2, 56, 41, -18, -49, 32], [-93, 21, -104, 38, 32, -107, 65, -22, 73, -118, -83, -2, -80, -44, 41, 127, 45, -102, -84, 22, 75, -85, -52, 108], [125, 20, -14, -40, 28, 23, -53, -123, -90, 117, -21, -5, -9, 72, -112, -107, -58, -4, 43, -3, -16, 112, 127, 127], [127, -7, 78, -60, 116, -44, 11, 5, 89, -16, 127, -123, -35, 83, -126, 101, 10, -128, -51, 13, -48, -101, 42, 44], [-98, -57, -66, 40, 58, 58, 112, 68, -46, -101, 29, 106, 121, -70, -68, -119, 127, 14, 11, -34, -49, 84, -11, 78], [118, -47, -77, 115, 34, -54, 31, 3, -128, -63, 125, 111, -82, 127, 8, -117, -52, -17, 120, 126, -90, 100, -105, 63], [88, 100, -71, 100, -99, 4, -8, 127, -123, 69, -43, 41, -23, -33, 98, -104, 60, 63, -31, -61, -127, 111, 114, -67], [-120, -97, -111, -128, 100, -89, 63, -83, -34, 25, 56, 95, -117, -78, -57, -49, 127, 71, 127, 120, -1, 127, -17, -92], [111, -125, -84, -70, -57, -95, -124, -128, 120, -97, -53, 1, 109, 49, 68, 20, -22, -77, 93, 77, -122, 55, -107, 61], [83, -95, -17, -97, 17, 109, -108, -27, 127, -51, -95, -3, -128, 41, -48, 116, 5, -55, 117, 108, -1, -122, 24, 14], [-91, 34, 87, -101, -128, -93, 127, -21, -127, 127, -86, 127, -82, 110, 61, 77, -18, -9, 34, 72, 88, -124, -128, -101], [-55, 84, -64, 75, 127, -128, -43, 7, 67, 27, 110, -128, 64, 26, -54, -23, -98, -33, 109, -19, -99, 38, 118, 94], [-128, -12, 7, 127, -60, -68, 126, 62, 87, 81, 117, -102, 97, -111, -7, 24, -37, -91, -79, 83, -47, -128, 108, -92], [106, 107, 25, -86, -89, -56, 19, -89, -12, -99, 10, -123, 53, -114, -79, -84, 84, -115, -19, 23, 4, 46, 77, -28], [84, 127, 124, 1, 60, 96, 74, 89, 9, -117, -2, -82, 99, -68, -70, -65, 36, 18, 114, -22, -56, -116, -127, -33]], dtype=np.int64)
B_Q = np.array([-128, 127, -3, 39, -77, 77, 13, 8, 68, 34, -110, -55, -83, 60, -120, -77, 24, 49, 0, 92, 107, -95, 115, 29], dtype=np.int64)
W_K = np.array([[34, -104, 31, 57, 20, -107, 5, 111, 57, -93, -128, 117, -85, 77, -24, -128, -15, 127, 127, 75, 110, 114, -105, -64], [56, 127, -116, -104, 5, 29, -128, 127, -95, 16, -126, 18, 127, -9, 45, 5, 58, 67, 107, 76, 4, -3, -68, 25], [-93, 110, -128, -98, 73, -99, 56, -106, -4, 40, 58, -21, 107, 127, -75, 43, 59, -43, 60, 101, 81, 67, 34, -59], [75, -35, 8, -48, -48, -88, 118, -91, -106, 111, 14, -16, 60, -30, -96, 58, -83, 13, 114, 111, -36, 71, 28, -6], [-93, -32, 38, 124, -127, 55, 88, 115, -20, -98, -59, 89, 96, 35, -97, -97, -6, 22, -120, 47, 11, -125, -104, -12], [56, 83, -18, -53, 119, -128, -48, -15, -125, -51, 3, 107, 60, -128, 127, -100, -28, 127, -117, 97, 47, -56, 71, 86], [-117, -101, 42, 127, 127, 42, -94, 38, 31, -105, 46, 101, 93, -121, -66, -67, -128, -92, 90, -128, 78, -78, -125, 105], [127, 40, 104, -119, -127, -127, -88, -115, 81, 27, 122, 77, 118, -67, -55, 89, -66, -114, 43, 77, 119, 109, 127, 69], [88, 50, 81, 86, -14, -118, 127, -128, -99, -97, 50, 1, -128, 62, 12, 33, -106, 89, -14, -89, 80, -128, -115, -79], [-124, -128, -103, 53, 5, 122, 63, 28, 2, -115, -111, 127, -127, -118, -72, 98, -11, 53, -23, -84, -128, -105, 69, -82], [-32, 122, 23, -11, 11, 72, -63, 34, 95, 18, -14, -91, -65, 114, 10, -51, -21, 19, 9, 51, -63, 38, -15, -128], [-88, -90, -10, 2, 48, -25, 105, -7, -95, -98, 121, -94, 114, -57, -105, -50, 29, -19, 73, 28, -26, 34, 120, -23], [-89, -24, 87, -128, 114, 22, 26, -47, 107, -119, -52, -21, -6, -7, -91, -71, -104, 18, -39, 16, 22, 51, 12, 37], [22, 39, 29, -48, -65, 73, -41, 12, -78, -18, 7, 32, 6, -36, 118, 3, 78, 60, 14, 98, -96, 107, 89, 127], [59, 5, 127, 76, -66, -48, 4, 86, -30, -2, -118, -99, -114, -110, 94, 87, 82, -114, -109, -57, 16, -43, -4, -84], [59, -48, -111, 62, 103, -125, -17, 83, 52, 127, -22, -33, 53, -89, -67, 25, 43, -98, 2, 127, 0, 117, -109, 126], [-13, 69, -20, -49, 69, 48, -92, 52, 127, -128, 108, 36, -43, -126, 44, -75, 127, 6, -128, -87, 54, -86, -22, 86], [107, 125, 117, 14, -77, 86, 77, 125, 38, -92, 0, -128, 87, -28, -44, -108, 85, 65, -118, -17, -6, -8, 107, -90], [-50, -82, -66, 104, 112, 127, 33, -69, -79, -54, -79, -3, 126, 22, 57, -2, -125, -128, -60, -66, 87, 127, 90, 35], [14, 38, -24, 43, 75, 67, 29, -114, 57, -35, 62, 10, 97, -42, 110, 88, -44, -5, 8, 68, 48, 90, -34, 1], [-18, 104, -50, 22, -98, 89, -30, -41, 21, -1, 127, 8, 4, -102, -128, -26, 127, 106, 33, 33, 127, -83, -128, -42], [-47, -79, -62, -122, 27, 109, 48, -14, -128, -50, -92, 25, 17, -127, -22, -57, -85, 51, 127, 34, 54, 123, 77, 30], [97, -6, 124, 66, -128, 103, 3, 56, -56, 118, 31, 72, -11, 93, -110, 127, 1, 59, 79, -16, 38, 13, 118, 39], [-128, 120, -101, 127, -89, -55, 82, 59, 120, 63, 35, -40, -127, -97, -52, -118, 2, 70, 118, -3, 96, 124, 92, -9]], dtype=np.int64)
B_K = np.array([-128, 127, 12, 98, 93, -80, 45, -107, 44, -41, -13, 55, -20, 78, 8, 127, 35, -53, 70, -24, 8, -93, -98, 19], dtype=np.int64)
W_V = np.array([[-81, 127, 91, 51, 60, 24, -113, -28, -2, -128, -72, -1, -40, -94, -102, -35, -107, -111, -39, -77, 14, -124, -51, -12], [118, 34, 97, -41, -13, -21, 99, 117, 118, 64, 0, 10, 123, -56, -40, 101, -30, -68, 127, 127, 100, 104, -50, 7], [123, 62, -73, -128, 30, 39, -122, -52, -128, -67, -52, -46, -83, -89, -40, 95, -128, -56, -113, 15, -64, 74, 21, 72], [34, -16, -128, -7, 115, -128, 22, 44, -63, 80, 43, 103, -60, 73, -128, -81, 127, 15, -47, -102, -19, 39, -47, 116], [71, 3, 111, -18, -93, -119, -128, 117, 61, -102, -53, -118, -115, -128, 18, -112, 124, -12, -61, 4, 74, -48, -116, -115], [90, -100, 34, -30, 71, -113, 101, 127, -13, -76, 122, -51, -3, -28, -69, -22, -90, -128, -54, -100, -22, 92, -128, -128], [-100, 2, -58, -3, -121, -43, -24, -18, 13, 71, -9, 87, 7, -62, -70, -46, 24, -66, 106, -6, 92, 46, -43, -70], [62, -44, -65, 110, -5, -116, -2, -11, 93, 54, -80, -90, 26, -116, -47, -93, -123, 107, -106, -128, 110, -80, 81, -120], [-89, -128, 127, 30, -7, 127, -106, 17, 127, 23, 47, 89, -2, -127, -57, -128, 8, 30, -11, -87, 101, 69, 126, 91], [-128, 127, -65, 107, 14, -12, 119, 26, 104, 124, -108, -36, 59, 80, -90, -47, 12, 76, -100, 25, -53, -73, 3, -23], [34, -47, 82, -109, 92, -121, 60, -40, -30, -124, 51, 127, 40, 57, 88, 53, -51, 61, 83, -47, -97, 99, -91, 24], [-68, -96, 70, -92, 43, 49, -113, -84, 75, 1, -97, 125, -61, -127, 108, -124, 13, 126, 19, 21, -29, -96, 18, 101], [127, 97, -22, 9, -86, 31, -82, -59, 56, -116, -14, 24, -128, -53, -41, 41, 122, 86, -128, -124, -115, 24, -88, -128], [88, 95, 86, -64, 30, 28, -81, 13, 6, -27, 64, 45, 8, 57, 67, 17, -60, 66, 55, 123, -90, -21, 108, 3], [113, -125, -119, 75, -37, 5, -19, -24, 112, -104, -128, 99, 40, -27, -88, 46, -8, -90, -36, 118, -128, -83, 46, -77], [107, 91, 123, 105, -66, -74, -41, -8, 97, 59, 36, 96, 37, -31, -23, 4, -106, 61, 39, 59, 127, 127, 115, 17], [-15, -102, 71, 103, 51, 93, 92, 76, 0, -103, -128, -76, -18, 62, -12, -123, -75, -128, 124, -32, 78, 56, 110, 99], [32, -27, 32, -47, -39, 27, 18, 20, -30, -24, -126, 26, 19, 111, 1, 127, -111, -78, -42, -32, -36, -128, 68, -95], [-43, -87, -50, 47, -117, -42, -122, 116, 58, -66, -78, -103, -7, 64, 21, 97, -40, -57, -6, -77, 121, -81, -6, 5], [-114, -9, -12, -62, 127, -117, -126, -5, -106, 117, -66, 39, 44, -2, 127, -100, -128, -64, -94, -53, -48, 67, 127, 96], [69, 102, -102, 124, 29, 123, -38, -128, 22, -110, -24, -93, 112, 127, -72, 13, -20, -104, 81, 88, 62, 29, -25, 10], [5, -86, -108, 127, -12, -87, -101, 90, -33, 127, 127, 60, 61, -53, 89, -33, 85, 127, -100, 66, -121, 69, -117, 127], [26, 113, -24, -98, -128, 101, 127, -103, -30, -61, -83, 88, 30, -83, 38, -23, -113, -13, -81, -66, 97, 53, -94, 89], [19, 95, 63, -42, 8, 7, 56, -65, -43, -66, -53, -128, 127, 112, -109, 99, -128, 71, -44, 4, -56, -3, -13, 7]], dtype=np.int64)
B_V = np.array([-128, 127, 65, -128, 13, 126, -57, -57, 96, -113, -27, -11, 76, -95, -17, -90, 73, 33, -1, -28, -89, 107, 37, -47], dtype=np.int64)
W_O = np.array([[-23, 57, 56, -10, -51, 40, 40, 25, -110, -7, 29, 115, 127, -41, -128, -83, -105, 45, 124, 88, 21, -118, 124, -13], [-54, 100, 63, 63, -57, 125, -13, 8, 127, 40, -84, -51, -36, 114, 127, -35, 60, 61, -28, -25, 100, -128, -90, 56], [-128, 2, 57, 104, -44, -21, -80, 127, -25, -41, -128, -24, -10, -16, -62, -96, 83, -105, -45, 42, -95, 39, 59, 41], [-50, -128, 99, -45, 78, -78, -87, 71, 112, 92, 64, -65, 105, 42, -84, 127, 95, -58, 68, -93, -57, -56, -128, -128], [106, 105, 61, -128, 117, 10, 11, 51, 68, 115, 21, 28, 62, -63, -50, 32, -112, -46, 55, 121, 4, -26, -16, 47], [11, -123, 10, -26, 51, -128, 118, 28, -36, -15, -83, 111, 88, 90, -45, -46, 127, 11, 52, -3, -15, 33, 80, -43], [79, -66, -25, 105, 116, 108, -48, 87, 111, 122, -123, 62, 127, 67, -69, 67, -102, -5, 32, -12, 51, -67, 27, 37], [34, -54, -50, -63, -10, 22, -36, -24, -55, -72, 40, 80, -54, 92, 18, -86, -35, -127, -118, -128, -12, 76, -94, 86], [-68, -93, 51, 70, 26, -99, -99, -29, -13, 127, -55, -79, 114, -89, -122, -20, -26, 30, 96, 110, 127, 123, 33, -111], [112, -93, 127, 74, -65, -59, -7, 98, -71, 41, -13, -100, 53, 85, 19, -83, -89, -20, 1, 13, -66, 0, -53, 47], [75, 39, -128, 125, -122, 127, -120, 4, -101, -104, 46, 58, -98, 122, -46, -47, -52, 127, -83, -20, -75, -115, -34, 44], [67, -38, -46, 73, 46, 85, 103, 82, 111, -22, -27, -46, -68, 63, 54, 77, -128, -3, -72, 100, -60, -92, 17, 97], [127, 127, -45, -89, -50, 127, -57, -111, 2, -115, -70, -128, -106, -17, 89, 70, -103, -120, -42, 38, 63, 127, -41, -85], [-122, -91, -112, 92, -60, 82, 13, -128, -12, 81, -117, 127, -20, -28, 11, 60, 22, -63, -128, 64, -77, 1, 9, 64], [54, -10, -49, -34, -23, -72, 32, -75, 38, 64, 118, -98, -128, -106, -42, -83, -87, -84, -117, 82, -113, -26, 50, 125], [90, -93, 124, 39, -83, -14, 106, -28, -81, 96, 115, 121, 116, -128, -12, -79, 29, -72, -7, 39, 114, -54, 127, 60], [-127, 17, 62, 13, -30, 84, -34, 53, -10, -122, 7, -116, 110, 25, -33, -4, 30, -62, -55, -21, -62, 66, -102, 83], [-39, 15, -88, -30, -128, -59, -95, 5, -87, -48, -13, 16, 35, 45, 88, -128, -36, -128, -126, -74, 25, 100, 70, 127], [71, -84, 86, 127, 127, -8, 84, -7, 87, 111, -7, -113, -41, -73, -7, 21, -10, -78, 127, 45, -122, -74, 100, -103], [-22, -76, -102, -20, 5, -83, -109, -94, 38, 92, -82, -46, -40, -36, -66, -114, 6, -37, -41, -61, 109, 28, -21, -76], [77, 99, -120, 109, 51, -103, 64, -101, -115, -128, -11, 30, -24, -97, -78, 90, 118, 65, -102, 81, 49, 6, -92, 127], [-15, -117, -75, -26, -113, -46, -9, 114, -106, 127, 106, 78, 108, 127, 77, 122, -45, -1, 7, 127, -54, 120, 116, -31], [78, -27, -128, 21, -8, -96, 127, -46, -128, -79, 127, -102, 76, 93, -121, 22, 19, -37, 42, -24, -128, -18, 76, 34], [-31, 109, 77, 110, 59, -28, -128, -44, -59, -13, 120, -128, -30, -10, -54, 40, -39, -128, -34, -46, 120, -40, -110, -32]], dtype=np.int64)
B_O = np.array([-128, 127, -67, 119, -109, 118, 74, 91, 89, -80, 110, 24, 118, 96, 20, -33, -98, -103, -29, 79, 1, -5, -66, 16], dtype=np.int64)




def build_model():
    # HGQ2's KBI quantizers count bits EXCLUDING the sign (k0=True, b0=7, i0=3 is sign + 3 int +
    # 4 frac = hls4ml fixed<8,4>). Signed quantizers here are written as b0 = W-1, i0 = I-1 for the
    # hls4ml type fixed<W,I> pinned in the flow config; unsigned ones (k0=False) use b0 = W, i0 = I.
    in_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    # qkvo_iq: the output projection's input (the aV result) only, as enable_iq=False below.
    qkvo_iq_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=5, overflow_mode='WRAP', round_mode='RND', trainable=False)
    qkvo_kq_conf = QuantizerConfig('kbi', 'weight', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    qkvo_bq_conf = QuantizerConfig('kbi', 'bias', k0=True, b0=7, i0=0, overflow_mode='WRAP', round_mode='RND', trainable=False)
    qkvo_oq_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=5, overflow_mode='WRAP', round_mode='RND', trainable=False)
    # Softmax probabilities are signed for uniformity across all four flows and to keep
    # tensor_slice off its unsigned zero-point path (which fails in SCVerify): fixed<8,2>.
    softmax_oq_conf = QuantizerConfig('kbi', 'datalane', k0=True, b0=SOFTMAX_OUT_B0 - 1, i0=1, overflow_mode='WRAP', round_mode='RND', trainable=False)
    # Softmax table inputs set explicitly: HGQ2's default ([-4, 4) WRAP) wraps both the raw QK
    # differences and the sum of exponentials. 9-bit unsigned SAT: exp input [0, 64), inverse-table input [0, 16).
    softmax_exp_iq_conf = QuantizerConfig('kif', 'datalane', k0=False, i0=6, f0=3, overflow_mode='SAT', round_mode='RND', trainable=False)
    softmax_inv_iq_conf = QuantizerConfig('kif', 'datalane', k0=False, i0=4, f0=5, overflow_mode='SAT', round_mode='RND', trainable=False)

    inp = keras.layers.Input((L, D), name=f'{NAME}_in')
    q = Quantizer(in_conf, name='q')(inp)
    v = Quantizer(in_conf, name='v')(inp)
    mha = QMultiHeadAttention(
        num_heads=1, key_dim=D, name=LAYER, enable_iq=False, enable_oq=False,
        qkvo_iq_conf=qkvo_iq_conf, qkvo_kq_conf=qkvo_kq_conf, qkvo_bq_conf=qkvo_bq_conf,
        qkvo_oq_conf=qkvo_oq_conf, softmax_oq_conf=softmax_oq_conf,
        softmax_exp_iq_conf=softmax_exp_iq_conf, softmax_inv_iq_conf=softmax_inv_iq_conf,
    )
    out = mha(query=q, value=v)
    model = keras.Model(inp, out)

    zeros = np.zeros((1, L, D), dtype=np.float32)
    model(zeros)

    def assign(sub, W, B):
        sub._kernel.assign(W.astype(np.float32) / 128.0)
        if B is not None and sub.bias is not None:
            sub.bias.assign(B.astype(np.float32) / 128.0)

    assign(mha._query_dense, W_Q.reshape(D, 1, D), B_Q.reshape(1, D))
    assign(mha._key_dense, W_K.reshape(D, 1, D), B_K.reshape(1, D))
    assign(mha._value_dense, W_V.reshape(D, 1, D), B_V.reshape(1, D))
    assign(mha._output_dense, W_O.reshape(1, D, D), B_O)

    return model


def make_test_inputs(n=64, seed=1234):
    """Samples on the fixed<8,1> grid: mantissas in [-128, 127] -> values
    k/128, |x|<=1."""
    rng = np.random.default_rng(seed)
    ints = rng.integers(-128, 128, size=(n, L, D))
    return (ints.astype(np.float32) / 128.0)


CATAPULT_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ResetClearsAllRegs': True,
            'ReuseFactor': 1,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
        },
        # Softmax: stable table kernel at Latency, RF 1 (one row per cycle); the model-wide
        # Resource strategy would pick the folded kernel (II = RF per row).
        'LayerType': {'Softmax': {'Strategy': 'Latency', 'Implementation': 'stable', 'ReuseFactor': 1}},
        'LayerName': {
            'attention_in': {'Precision': {'result': 'fixed<8,1,RND,WRAP,0>'}},
        },
    },
}

# tensor_slice variant: its two-operand stream glue (gemm_ip_stream_buffered_b) takes B as
# column-major K-width beats and buffers all N columns before the run, so QK / aV keep
# SecondOperandRowMajor False there (mvau needs True for aV: row-major K-row beats).
CATAPULT_TS_CONFIG = {
    'HLSConfig': {
        'Model': {
            'ResetClearsAllRegs': False,  # GEMM flows: no reset on data registers (control registers keep theirs)
            'ReuseFactor': 2,
            'Strategy': 'Resource',
            'BramFactor': 1000000000,
            'SecondOperandRowMajor': False,
        },
        'LayerType': {'Softmax': {'Strategy': 'Latency', 'Implementation': 'stable', 'ReuseFactor': 1}},
        'LayerName': {
            'attention_in': {'Precision': {'result': 'fixed<8,1,RND,WRAP,0>'}},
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
                'Strategy': 'GEMM',
                'SecondOperandRowMajor': False,
            },
            'mha_aV': {
                'Strategy': 'GEMM',
                'SecondOperandRowMajor': False,
            },
        },
    },
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'tensor_slice'},
        # RF 1 on K and N; M folded into 2 row-tile groups on every GEMM, so the Model RF is 2.
        'LayerName': {
            'mha_query': {'MFold': 2, 'KFold': 1, 'NFold': 1},
            'mha_key': {'MFold': 2, 'KFold': 1, 'NFold': 1},
            'mha_value': {'MFold': 2, 'KFold': 1, 'NFold': 1},
            'mha_attention_output': {'MFold': 2, 'KFold': 1, 'NFold': 1},
            'mha_QK_h0': {'MFold': 2, 'KFold': 1, 'NFold': 1},
            'mha_aV_h0': {'MFold': 2, 'KFold': 1, 'NFold': 1},
        },
    },
}


# cmvu at RF 1: every GEMM fully spatial (KFold 1, NFold 1).
CATAPULT_CMVU_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_TS_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'cmvu'},
        'LayerName': {
            'mha_query': {'KFold': 1, 'NFold': 1},
            'mha_key': {'KFold': 1, 'NFold': 1},
            'mha_value': {'KFold': 1, 'NFold': 1},
            'mha_attention_output': {'KFold': 1, 'NFold': 1},
            'mha_QK_h0': {'KFold': 1, 'NFold': 1},
            'mha_aV_h0': {'KFold': 1, 'NFold': 1},
        },
    },
}
# cmvu takes a row-major B, so aV reads V directly (tensor_slice needs column-major V^T).
CATAPULT_CMVU_CONFIG['HLSConfig']['LayerName']['mha_aV']['SecondOperandRowMajor'] = True
CATAPULT_CMVU_CONFIG['HLSConfig']['Model']['ReuseFactor'] = 1
# sop4 target (sum-of-4 dot-product blocks) on the cmvu HLS side; QK and aV take B at run time.
CATAPULT_SOP4_CONFIG = {
    'HLSConfig': __import__('copy').deepcopy(CATAPULT_CMVU_CONFIG['HLSConfig']),
    'ATLASConfig': {
        'Model': {'Backend': 'catapult', 'Target': 'sop4'},
        'LayerName': {l: {'KFold': 1, 'NFold': 1} for l in
                      ('mha_query', 'mha_key', 'mha_value', 'mha_attention_output', 'mha_QK_h0', 'mha_aV_h0')},
    },
}

# Larger cmvu blocks (cmvu_v2, cmvu_v3) on the cmvu HLS side; every GEMM fully spatial.
_GEMMS = ('mha_query', 'mha_key', 'mha_value', 'mha_attention_output', 'mha_QK_h0', 'mha_aV_h0')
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

if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.tools.atlas_example import main
    main(sys.modules[__name__])
