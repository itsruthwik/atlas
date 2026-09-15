#!/usr/bin/env python3
"""All-GEMM HGQ2 multi-head self-attention through the ATLAS GEMM flow.

    input(8,16) -> QMultiHeadAttention(num_heads=2, key_dim=16, self-attention) -> (8,16)

Every matmul in the block maps to the ATLAS GEMM IP: the Q/K/V/O projections are
const-weight GEMMs, and the QK and AV score/context matmuls are two-operand GEMMs (both
operands are per-frame activations). The two-operand GEMMs cannot use the const-weight
`generic` target, so this design targets `mvau` model-wide (which serves both kinds);
that is the one bit of config beyond the CNN/MLP examples. Run with the HGQ2 frontend
(.venv):

    .venv/bin/python example/mha.py           # graph only: dump the pre-codegen graph (no code, no EDA tool)
    .venv/bin/python example/mha.py --flow    # full flow: Vitis csim + csynth + cosim

EinsumDense has no io_parallel streaming baseline, so the GEMM path is io_stream.
"""
import argparse
import sys
from pathlib import Path

import keras
from hgq.layers import QMultiHeadAttention

# Find the ATLAS repo root (holds run_atlas_flow.py) by searching upward — no fixed depth.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if (p / 'run_atlas_flow.py').exists())))
from run_atlas_flow import run_atlas_flow  # noqa: E402

L, D = 8, 16  # sequence length, model / key dim

HLS_CONFIG = {
    'Model': {'Precision': {'default': 'fixed<16,6>'}, 'Strategy': 'GEMM'},
}
# mvau serves both the const-weight projections and the two-operand QK / AV matmuls.
ATLAS_CONFIG = {'Model': {'Backend': 'vitis', 'Target': 'mvau'}}


def build_model():
    inp = keras.layers.Input((L, D))
    out = QMultiHeadAttention(num_heads=2, key_dim=D, name='mha')(query=inp, value=inp)
    return keras.Model(inp, out)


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
