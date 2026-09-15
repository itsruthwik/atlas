#!/usr/bin/env python3
"""All-GEMM 5-layer HGQ2 CNN through the ATLAS GEMM flow.

    input(16,16,3) -> QConv2D(8,3x3) -relu-> QConv2D(16,3x3) -relu-> QGlobalAvgPool2D
                   -> QDense(32) -relu-> QDense(10)

Every compute layer maps to the ATLAS GEMM IP. The trick vs cnn.py is the
global average pool instead of MaxPool + Flatten: it collapses the (H,W,C) feature map
to a single (C,) beat, so each following Dense sees one beat carrying the full K-row
(beat width == gemm_k) — the condition the io_stream const_weights GEMM-IP requires.
A Flatten of a multi-beat conv/pool output would arrive C-wide over H*W beats and be
rejected, which is why cnn.py leaves its dense layers as soft logic.

Note: global average pooling divides by H*W, so in this minimal (non-bit_exact) config
the fixed<16,6> default may round the mean; widen the precision (or use the bit_exact
explicit variant) if you need csim == Keras exactly. Run with the HGQ2 frontend (.venv):

    .venv/bin/python example/cnn_allgemm.py           # graph only: dump the pre-codegen graph (no code, no EDA tool)
    .venv/bin/python example/cnn_allgemm.py --flow    # full flow: Vitis csim + csynth + cosim
"""
import argparse
import sys
from pathlib import Path

import keras
from hgq.layers import QConv2D, QDense, QGlobalAveragePooling2D

# Find the ATLAS repo root (holds run_atlas_flow.py) by searching upward — no fixed depth.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if (p / 'run_atlas_flow.py').exists())))
from run_atlas_flow import run_atlas_flow  # noqa: E402

# Every compute layer on GEMM; the global pool stays soft logic (Resource default).
HLS_CONFIG = {
    'Model': {'Precision': {'default': 'fixed<16,6>'}, 'Strategy': 'Resource'},
    'LayerName': {n: {'Strategy': 'GEMM'} for n in ('conv1', 'conv2', 'dense1', 'head')},
}

# Alternative: Can set GEMM as global strategy, every supported layer gets GEMM, 
# and leave the global pool as soft logic (Latency default).
# HLS_CONFIG = {
#     'Model': {'Precision': {'default': 'fixed<16,6>'}, 'Strategy': 'GEMM'},
# }


def build_model():
    inp = keras.layers.Input((16, 16, 3))
    x = QConv2D(8, 3, padding='valid', name='conv1')(inp)
    x = keras.layers.Activation('relu', name='relu1')(x)
    x = QConv2D(16, 3, padding='valid', name='conv2')(x)
    x = keras.layers.Activation('relu', name='relu2')(x)
    x = QGlobalAveragePooling2D(name='gap')(x)
    x = QDense(32, name='dense1')(x)
    x = keras.layers.Activation('relu', name='relu3')(x)
    out = QDense(10, name='head')(x)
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
                       csim=True, synth=True, cosim=True, vtr=False)
    else:
        run_atlas_flow(model, out_dir, hls_config=HLS_CONFIG, io_type='io_stream',
                       dump_graph=True, stop_after_convert=True)
