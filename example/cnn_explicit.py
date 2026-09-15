#!/usr/bin/env python3
"""5-layer HGQ2 CNN through the ATLAS GEMM flow — explicit-pinning variant.

Same model as cnn.py, but every precision is pinned by hand instead of leaning
on HGQ2 / flow defaults: explicit KBI quantizer configs, per-layer accum pins,
bit_exact, clock and reuse factor, a named FPGA part, and an explicit ATLASConfig
(mvau target for the GEMM convs). Use this when you want the numerics fixed and
reproducible; cnn.py is the minimal version.

    input(16,16,3) -> QConv2D(8,3x3) -relu-> QConv2D(16,3x3) -relu-> QMaxPool2D(2)
                   -> Flatten -> QDense(32) -relu-> QDense(10)

Run with the Keras-3 / HGQ2 frontend (.venv):

    .venv/bin/python example/cnn_explicit.py                 # graph only: dump the pre-codegen graph (no code written, no EDA tool)
    .venv/bin/python example/cnn_explicit.py --flow          # full GEMM flow: csim + csynth + cosim, verified vs Keras
    .venv/bin/python example/cnn_explicit.py --out-dir DIR   # override the output directory
"""
import argparse
import sys
from pathlib import Path

import numpy as np

# Find the ATLAS repo root (holds run_atlas_flow.py) by searching upward — no fixed depth.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if (p / 'run_atlas_flow.py').exists())))
from run_atlas_flow import run_atlas_flow  # noqa: E402

import keras
from hgq.quantizer.config import QuantizerConfig
from hgq.layers import QConv2D, QDense, QMaxPooling2D

NAME = "cnn_explicit"
PART = "xcve2802-vsvh1760-2MP-e-S"
# The two GEMM conv layers and the two soft-logic dense layers.
CONVS = ("conv1", "conv2")
DENSES = ("dense1", "head")
ACCUM_INT = 8      # integer bits of each layer's fixed<16,ACCUM_INT> accumulator pin
BIT_EXACT = True   # derive every quantizer/weight/bias/result type from the HGQ2 model
CLOCK_NS = 5.0
REUSE_FACTOR = 1


def _qlayer_confs():
    # KBI quantizers count bits EXCLUDING the sign (k0=True): b0 = W-1, i0 = I-1 for an
    # hls4ml fixed<W,I>. Inputs on a fixed<8,4> grid; weights/bias 8-bit; wider outputs.
    return dict(
        iq_conf=QuantizerConfig('kbi', 'datalane', k0=True, b0=7, i0=3, trainable=False),
        kq_conf=QuantizerConfig('kbi', 'weight', k0=True, b0=7, i0=0,
                                overflow_mode='WRAP', round_mode='RND', trainable=False),
        bq_conf=QuantizerConfig('kbi', 'bias', k0=True, b0=7, i0=0,
                                overflow_mode='WRAP', round_mode='RND', trainable=False),
        enable_oq=True,
        oq_conf=QuantizerConfig('kbi', 'datalane', k0=True, b0=15, i0=6, trainable=False),
    )


def build_model(seed=0):
    """A small quantized CNN with HGQ2. Weights are initialised (not trained); the flow
    only needs a well-formed quantized graph, and csim/cosim are checked against this
    same Keras model's outputs, not against a task accuracy."""
    keras.utils.set_random_seed(seed)
    q = _qlayer_confs

    inp = keras.layers.Input((16, 16, 3), name=f'{NAME}_in')
    x = QConv2D(8, kernel_size=(3, 3), strides=(1, 1), padding='valid', name='conv1', **q())(inp)
    x = keras.layers.Activation('relu', name='relu1')(x)
    x = QConv2D(16, kernel_size=(3, 3), strides=(1, 1), padding='valid', name='conv2', **q())(x)
    x = keras.layers.Activation('relu', name='relu2')(x)
    x = QMaxPooling2D(2, name='pool')(x)
    x = keras.layers.Flatten(name='flatten')(x)
    x = QDense(32, name='dense1', **q())(x)
    x = keras.layers.Activation('relu', name='relu3')(x)
    out = QDense(10, name='head', **q())(x)
    model = keras.Model(inp, out)

    model(np.zeros((1, 16, 16, 3), dtype=np.float32))  # build the graph / quantizers
    return model


def make_test_inputs(n=64, seed=1234):
    """Samples on the fixed<8,4> input grid: mantissas in [-128, 127] -> values k/16, |x|<=8."""
    rng = np.random.default_rng(seed)
    ints = rng.integers(-128, 128, size=(n, 16, 16, 3))
    return (ints.astype(np.float32) / 16.0)


# GEMM config: Strategy GEMM routes the two convs (via im2col) to the ATLAS GEMM IP. The
# dense layers are fed by the flattened, pooled conv output — a multi-beat activation the
# io_stream GEMM-IP const_weights path cannot gather (it needs one beat == the full
# K-row), so they use the stock io_stream Resource Dense. Same precisions the HGQ2 model
# carries; bit_exact pins are honoured. accum is the one width the model cannot express,
# so it is pinned per compute layer.
HLS_CONFIG = {
    'Model': {
        'Precision': {'default': 'fixed<16,6,RND,WRAP,0>'},
        'ReuseFactor': REUSE_FACTOR,
        'Strategy': 'Resource',
        'BramFactor': 1000000000,
        # Catapult: reset the stream conv's static counters/window each frame (ignored by Vitis).
        'ResetClearsAllRegs': True,
    },
    'LayerName': {
        **{c: {'Strategy': 'GEMM',
               'Precision': {'accum': f'fixed<16,{ACCUM_INT},RND,WRAP,0>'}} for c in CONVS},
        **{d: {'Strategy': 'Resource',
               'Precision': {'accum': f'fixed<16,{ACCUM_INT},RND,WRAP,0>'}} for d in DENSES},
    },
}

# ATLASConfig: mvau target for the GEMM convs, folding the K side (SIMD) with ReuseFactor.
ATLAS_CONFIG = {
    'Model': {'Backend': 'vitis', 'Target': 'mvau'},
    'LayerName': {c: {'FoldAxis': 'k'} for c in CONVS},
}


def default_outdir(prj):
    return str(Path('outputs') / NAME / prj)  # relative to the current working directory


def write_tb_data(model, outdir):
    """Write flattened testbench input / expected-output .dat files and return their paths."""
    tb = Path(outdir) / 'tb'
    tb.mkdir(parents=True, exist_ok=True)
    x = make_test_inputs()
    y = np.asarray(model.predict(x, verbose=0))
    xin, yout = tb / f'{NAME}_input.dat', tb / f'{NAME}_output.dat'
    np.savetxt(xin, x.reshape(len(x), -1), fmt='%.8g')
    np.savetxt(yout, y.reshape(len(y), -1), fmt='%.8g')
    return str(xin), str(yout), y


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"HGQ2 example {NAME}")
    ap.add_argument('--flow', action='store_true',
                    help='full GEMM flow: hls4ml + gemm-ip-gen + Vitis csim/csynth/cosim')
    ap.add_argument('--out-dir', default=None,
                    help='output directory (default: outputs/<script name>/<prj>, relative to cwd)')
    args = ap.parse_args(argv)

    model = build_model()

    if not args.flow:
        # Default: convert only and dump the pre-codegen graph as JSON — nothing is written
        # to firmware and no EDA tool runs (stop_after_convert). See graph_dump.json.
        outdir = args.out_dir or default_outdir('prj')
        run_atlas_flow(model, outdir, hls_config=HLS_CONFIG, io_type='io_stream',
                       backend='Vitis', part=PART, bit_exact=BIT_EXACT,
                       atlas_config=ATLAS_CONFIG, clock_period=CLOCK_NS,
                       dump_graph=True, stop_after_convert=True)
        return

    outdir = args.out_dir or default_outdir('prj_gemm')
    xin, yout, y_keras = write_tb_data(model, outdir)
    run_atlas_flow(model, outdir, hls_config=HLS_CONFIG, io_type='io_stream',
                   backend='Vitis', part=PART, bit_exact=BIT_EXACT,
                   atlas_config=ATLAS_CONFIG, input_data_tb=xin, output_data_tb=yout,
                   csim=True, synth=True, cosim=True, vtr=False, clock_period=CLOCK_NS)

    # csim / cosim result logs share one whitespace format across backends; compare to Keras.
    for log_name, label in (('csim_results.log', 'csim'), ('rtl_cosim_results.log', 'cosim')):
        y_hls = np.loadtxt(Path(outdir) / 'tb_data' / log_name).reshape(y_keras.shape)
        err = np.abs(y_hls - y_keras)
        print(f"{label} vs Keras: max abs error {err.max():.6g}  mean {err.mean():.6g}")


if __name__ == "__main__":
    main()
