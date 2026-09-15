#!/usr/bin/env python3
"""All-GEMM 3-layer HGQ2 MLP through the ATLAS GEMM flow.

    input(64) -> QDense(32) -relu-> QDense(16) -relu-> QDense(10)

Every Dense maps to the ATLAS GEMM IP. A Dense is GEMM-eligible under io_stream when its
input arrives as a single beat carrying the full K-row (beat width == gemm_k): the 1-D
model input is one beat of width 64, and each Dense output is a single beat of its width,
so fc1/fc2/fc3 all qualify (unlike a Dense fed by a flattened conv/pool feature map).
Run with the Keras-3 / HGQ2 frontend (.venv):

    .venv/bin/python example/mlp3.py           # graph only: dump the pre-codegen graph (no code, no EDA tool)
    .venv/bin/python example/mlp3.py --flow    # full flow: Vitis csim + csynth + cosim
"""
import argparse
import sys
from pathlib import Path

import keras
from hgq.layers import QDense

# Find the ATLAS repo root (holds run_atlas_flow.py) by searching upward — no fixed depth.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if (p / 'run_atlas_flow.py').exists())))
from run_atlas_flow import run_atlas_flow  # noqa: E402

HLS_CONFIG = {
    'Model': {'Precision': {'default': 'fixed<16,6>'}, 'Strategy': 'GEMM'},
}


def build_model():
    inp = keras.layers.Input((64,))
    x = QDense(32, name='fc1')(inp)
    x = keras.layers.Activation('relu', name='relu1')(x)
    x = QDense(16, name='fc2')(x)
    x = keras.layers.Activation('relu', name='relu2')(x)
    out = QDense(10, name='fc3')(x)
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
