#!/usr/bin/env python3
"""Tiny BERT-style transformer encoder through the ATLAS GEMM flow.

A miniature encoder stack in the shape of BERT (post-LayerNorm), with deliberately tiny
shapes so it converts and simulates quickly:

    input(L=8, D=32)
      x NUM_LAYERS:
        h = MHA(x, x)                       # multi-head self-attention
        x = LayerNorm(x + h)                # residual + norm
        f = Dense(FFN) -> relu -> Dense(D)  # position-wise feed-forward
        x = LayerNorm(x + f)                # residual + norm
    -> (L, D)

Every matmul maps to the ATLAS GEMM IP: the attention Q/K/V/O projections and the two
FFN Dense layers are const-weight GEMMs, and the per-head QK / AV score/context matmuls
are two-operand GEMMs (both operands are per-frame activations). The two-operand ones
can't use the const-weight `generic` target, so the design targets `mvau` model-wide
(which serves both kinds). LayerNorm, the residual adds and the FFN ReLU stay soft logic.
BERT's GELU is not in the hls4ml activation set, so the FFN uses ReLU here.

Run with the Keras-3 / HGQ2 frontend (.venv):

    .venv/bin/python example/transformer.py           # graph only: dump the pre-codegen graph (no code, no EDA tool)
    .venv/bin/python example/transformer.py --flow    # full flow: Vitis csim + csynth + cosim
"""
import argparse
import sys
from pathlib import Path

import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import QMultiHeadAttention, QDense, QLayerNormalization, QAdd, Quantizer

# Find the ATLAS repo root (holds run_atlas_flow.py) by searching upward — no fixed depth.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if (p / 'run_atlas_flow.py').exists())))
from run_atlas_flow import run_atlas_flow  # noqa: E402

L, D, H, FFN = 8, 32, 2, 64  # tokens, hidden dim, heads, feed-forward dim
NUM_LAYERS = 2

HLS_CONFIG = {
    'Model': {'Precision': {'default': 'fixed<16,6>'}, 'Strategy': 'GEMM'},
}
# mvau serves both the const-weight projections / FFN and the two-operand QK / AV matmuls.
# ATLAS_CONFIG = {'Model': {'Backend': 'vitis', 'Target': 'mvau'}}


def encoder_block(x, i):
    # QAdd (not keras Add) so the residual sums are quantized — bit_exact needs a
    # quantizer on every branch, including the one that skips the sublayer.
    h = QMultiHeadAttention(num_heads=H, key_dim=D // H, name=f'mha{i}')(query=x, value=x)
    x = QAdd(name=f'attn_add{i}')([x, h])
    x = QLayerNormalization(name=f'attn_ln{i}')(x)
    f = QDense(FFN, name=f'ffn_in{i}')(x)
    f = keras.layers.Activation('relu', name=f'ffn_act{i}')(f)
    f = QDense(D, name=f'ffn_out{i}')(f)
    x = QAdd(name=f'ffn_add{i}')([x, f])
    x = QLayerNormalization(name=f'ffn_ln{i}')(x)
    return x


def build_model():
    inp = keras.layers.Input((L, D))
    # Quantize the input: it feeds both the MHA and the first residual add, so the
    # skip branch needs a quantizer of its own for the bit_exact pass.
    x = Quantizer(QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3), name='q_in')(inp)
    for i in range(NUM_LAYERS):
        x = encoder_block(x, i)
    return keras.Model(inp, x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--flow', action='store_true',
                    help='full flow: Vitis csim + csynth + cosim (default: graph only)')
    ap.add_argument('--out-dir', default=None,
                    help='output directory (default: outputs/<script name>, relative to cwd)')
    args = ap.parse_args()
    out_dir = args.out_dir or str(Path('outputs') / Path(__file__).stem)

    model = build_model()
    if args.flow:
        run_atlas_flow(model, out_dir, hls_config=HLS_CONFIG, io_type='io_stream',
                       backend='Vitis', atlas_config=ATLAS_CONFIG,
                       csim=True, synth=True, cosim=True, vtr=False)
    else:
        run_atlas_flow(model, out_dir, hls_config=HLS_CONFIG, io_type='io_stream',
                       backend='Vitis', atlas_config=ATLAS_CONFIG,
                       dump_graph=True, stop_after_convert=True)
