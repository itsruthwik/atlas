#!/usr/bin/env python3
"""Simple 5-layer HGQ2 CNN through the ATLAS GEMM flow.

    input(16,16,3) -> QConv2D(8,3x3) -relu-> QConv2D(16,3x3) -relu-> QMaxPool2D(2)
                   -> Flatten -> QDense(32) -relu-> QDense(10)

The two conv layers map to the ATLAS GEMM IP (Strategy GEMM). The dense layers stay
stock io_stream Dense: they are fed by the flattened pooled feature map, a multi-beat
activation the GEMM-IP io_stream path can't gather (it needs one beat == the full
K-row). Run with the Keras-3 / HGQ2 frontend (.venv):

    .venv/bin/python example/cnn.py           # graph only: dump the pre-codegen graph (no code, no EDA tool)
    .venv/bin/python example/cnn.py --flow    # full flow: Vitis csim + csynth + cosim
"""
import argparse
import sys
from pathlib import Path

# Find the ATLAS repo root (holds run_atlas_flow.py) by searching upward — no fixed depth.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if (p / 'run_atlas_flow.py').exists())))
from run_atlas_flow import run_atlas_flow  # noqa: E402

import keras
from hgq.layers import QConv2D, QDense, QMaxPooling2D

HLS_CONFIG = {
    'Model': {'Precision': {'default': 'fixed<16,6>'}, 'Strategy': 'Resource'},
    'LayerName': {'conv1': {'Strategy': 'GEMM'}, 'conv2': {'Strategy': 'GEMM'}},
}


def build_model():
    inp = keras.layers.Input((16, 16, 3))
    x = QConv2D(8, 3, padding='valid', name='conv1')(inp)
    x = keras.layers.Activation('relu', name='relu1')(x)
    x = QConv2D(16, 3, padding='valid', name='conv2')(x)
    x = keras.layers.Activation('relu', name='relu2')(x)
    x = QMaxPooling2D(2, name='pool')(x)
    x = keras.layers.Flatten()(x)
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
