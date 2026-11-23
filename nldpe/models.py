"""Bias-free 8-bit MLPs built with HGQ2, for the NL-DPE flow's example and tests.

Every weight is a seeded 8-bit integer, so a weight is its own code (Keras's random initial weights would round to 0
on the integer grid).
"""
import keras
import numpy as np
from hgq.layers import QDense
from hgq.quantizer.config import QuantizerConfig


def quantizer(place, bits=8):
    """A fixed signed integer quantizer of `bits` bits that wraps (hls4ml: fixed<bits, bits>)."""
    return QuantizerConfig('kbi', place, k0=True, b0=bits - 1, i0=bits - 1,
                           overflow_mode='WRAP', round_mode='RND', trainable=False)


def _dense(units, name, in_bits=8, bias=False):
    return QDense(units, name=name, use_bias=bias, iq_conf=quantizer('datalane', in_bits),
                  kq_conf=quantizer('weight'), bq_conf=quantizer('bias') if bias else None, enable_oq=False)


def _set_weights(model, seed):
    rng = np.random.default_rng(seed)
    model(np.zeros((1,) + tuple(model.input_shape[1:]), np.float32))   # builds the layers
    for layer in model.layers:
        if isinstance(layer, QDense):
            for var, is_bias in [(layer._kernel, False)] + ([(layer.bias, True)] if layer.bias is not None else []):
                v = rng.integers(-128, 128, size=var.shape)
                v.flat[0], v.flat[-1] = -128, 127                       # both ends of the 8-bit range
                if is_bias:
                    v[v == 0] = 1                                       # a zero bias is no bias to hls4ml
                var.assign(v.astype(np.float32))


def mlp(widths, relus=None, bias=False, in_bits=8, seed=0, rows=1):
    """Dense widths[0] -> widths[1] -> ..., a ReLU after Dense i when relus[i] (default: after each but the last).

    The layers are fc1, fc2, ... and relu1, relu2, ... in order. bias and in_bits make models the flow must reject.
    rows: M, the rows of one model input. With M > 1 the input is M x widths[0] and every Dense is a multi-pass GEMM
    [M, K, N].
    """
    n = len(widths) - 1
    relus = [True] * (n - 1) + [False] if relus is None else list(relus)
    if n < 1 or min(widths) < 1 or len(relus) != n or rows < 1:
        raise ValueError(f'widths needs an input and an output width (each >= 1), relus one flag per Dense, rows >= 1: '
                         f'{widths}, {relus}, {rows}')
    inp = keras.layers.Input((widths[0],) if rows == 1 else (rows, widths[0]), name='x')
    x, r = inp, 0
    for i in range(n):
        x = _dense(widths[i + 1], f'fc{i + 1}', in_bits if i == 0 else 8, bias)(x)
        if relus[i]:
            r += 1
            x = keras.layers.Activation('relu', name=f'relu{r}')(x)
    model = keras.Model(inp, x)
    _set_weights(model, seed)
    return model


def second_reader(seed=0):
    """Dense 64 -> 32 read twice: by a ReLU and as a model output. The ReLU must not fuse."""
    inp = keras.layers.Input((64,), name='x')
    y = _dense(32, 'fc1')(inp)
    model = keras.Model(inp, [keras.layers.Activation('relu', name='relu1')(y), y])
    _set_weights(model, seed)
    return model
