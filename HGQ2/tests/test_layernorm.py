"""Focused correctness tests for QLayerNormalization and QEmbedding.

These are self-contained (no hls4ml / alkaid synthesis deps): they check the
reference limit (dummy quantizer == stock Keras), quantizer placement /
granularity, that quantization is actually applied, and serialization
round-trip. The bit-exact emulator trace lives in the LayerTestBase suite.
"""

import numpy as np
import pytest
from keras import ops

import keras

from hgq.config import LayerConfigScope, QuantizerConfigScope
from hgq.layers import QEmbedding, QLayerNormalization, QRMSNormalization


@pytest.fixture
def x3d():
    rng = np.random.default_rng(0)
    return (rng.standard_normal((32, 12, 16)) * 3.0).astype('float32')


class TestQLayerNormalization:
    def test_reference_limit(self, x3d):
        """Dummy quantizer must match stock Keras LayerNormalization."""
        with QuantizerConfigScope(default_q_type='dummy'), LayerConfigScope(enable_ebops=False):
            q = QLayerNormalization(axis=-1, epsilon=1e-3)
        ref = keras.layers.LayerNormalization(axis=-1, epsilon=1e-3)
        _ = ref(x3d)
        _ = q(x3d)

        g = np.random.randn(16).astype('float32')
        b = np.random.randn(16).astype('float32')
        q.ln_gamma.assign(g)
        q.ln_beta.assign(b)
        ref.gamma.assign(g)
        ref.beta.assign(b)

        yq = ops.convert_to_numpy(q(x3d, training=False))
        yr = ops.convert_to_numpy(ref(x3d))
        np.testing.assert_allclose(yq, yr, atol=1e-5)

    def test_quantizer_placement_and_granularity(self, x3d):
        with QuantizerConfigScope(default_q_type='kif'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            q = QLayerNormalization(axis=-1)
        _ = q(x3d, training=True)

        assert q.kq.config.place == 'weight'
        assert q.bq.config.place == 'bias'
        assert q.rsqrt_table.oq.config.place == 'table'
        # gamma bitwidth tensor broadcasts over the (single) normalized axis
        gbits = ops.convert_to_numpy(q.kq.bits_(ops.shape(q.ln_gamma)))
        assert np.all(gbits > 0)
        assert int(q.ebops) >= 0
        assert len(q.losses) > 0  # EBOP regularization is live

    def test_per_tensor_override(self, x3d):
        from hgq.quantizer import QuantizerConfig

        cfg = QuantizerConfig('kbi', 'weight', heterogeneous_axis=())
        with LayerConfigScope(enable_ebops=False):
            q = QLayerNormalization(axis=-1, kq_conf=cfg)
        _ = q(x3d)
        mapper = q.kq.quantizer.bw_mapper
        assert tuple(mapper.heterogeneous_axis) == ()  # per-tensor gamma

    def test_quantization_is_applied(self, x3d):
        with QuantizerConfigScope(default_q_type='kif'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            q = QLayerNormalization(axis=-1)
        _ = q(x3d, training=True)
        with QuantizerConfigScope(default_q_type='dummy'), LayerConfigScope(enable_ebops=False):
            f = QLayerNormalization(axis=-1)
        _ = f(x3d)
        yq = ops.convert_to_numpy(q(x3d, training=False))
        yf = ops.convert_to_numpy(f(x3d, training=False))
        assert np.max(np.abs(yq - yf)) > 0

    @pytest.mark.parametrize('fmt', ['keras'])
    def test_serialization(self, x3d, fmt, tmp_path):
        inp = keras.layers.Input(shape=(12, 16))
        with QuantizerConfigScope(default_q_type='kif'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            out = QLayerNormalization(axis=-1)(inp)
        model = keras.Model(inp, out)
        y0 = ops.convert_to_numpy(model(x3d))
        path = f'{tmp_path}/ln.{fmt}'
        model.save(path)
        loaded = keras.models.load_model(path)
        y1 = ops.convert_to_numpy(loaded(x3d))
        np.testing.assert_array_equal(y0, y1)


class TestQEmbedding:
    @pytest.fixture
    def idx(self):
        rng = np.random.default_rng(1)
        return rng.integers(0, 100, size=(32, 12)).astype('int32')

    def test_reference_limit(self, idx):
        with QuantizerConfigScope(default_q_type='dummy'), LayerConfigScope(enable_ebops=False):
            q = QEmbedding(100, 8)
        ref = keras.layers.Embedding(100, 8)
        _ = q(idx)
        _ = ref(idx)
        w = np.random.randn(100, 8).astype('float32')
        q.embeddings.assign(w)
        ref.embeddings.assign(w)
        yq = ops.convert_to_numpy(q(idx, training=False))
        yr = ops.convert_to_numpy(ref(idx))
        np.testing.assert_allclose(yq, yr, atol=1e-5)
        assert yq.shape == (32, 12, 8)

    def test_weight_quantized_no_input_quant(self, idx):
        with QuantizerConfigScope(default_q_type='kbi'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            q = QEmbedding(100, 8)
        _ = q(idx, training=True)
        assert q.kq.config.place == 'weight'
        assert not q.enable_iq  # no input quantizer for integer indices
        assert int(q.ebops) >= 0

    def test_quantization_is_applied(self, idx):
        with QuantizerConfigScope(default_q_type='kbi'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            q = QEmbedding(100, 8)
        _ = q(idx, training=True)
        with QuantizerConfigScope(default_q_type='dummy'), LayerConfigScope(enable_ebops=False):
            f = QEmbedding(100, 8)
        _ = f(idx)
        f.embeddings.assign(ops.convert_to_numpy(q.embeddings))
        yq = ops.convert_to_numpy(q(idx, training=False))
        yf = ops.convert_to_numpy(f(idx, training=False))
        assert np.max(np.abs(yq - yf)) > 0


class TestQRMSNormalization:
    def test_reference_limit(self, x3d):
        """Dummy quantizer must match stock Keras RMSNormalization (no mean, no beta)."""
        with QuantizerConfigScope(default_q_type='dummy'), LayerConfigScope(enable_ebops=False):
            q = QRMSNormalization(axis=-1, epsilon=1e-3)
        ref = keras.layers.RMSNormalization(axis=-1, epsilon=1e-3)
        _ = ref(x3d)
        _ = q(x3d)

        g = np.random.randn(16).astype('float32')
        q.ln_gamma.assign(g)
        ref.scale.assign(g)

        yq = ops.convert_to_numpy(q(x3d, training=False))
        yr = ops.convert_to_numpy(ref(x3d))
        np.testing.assert_allclose(yq, yr, atol=1e-5)

    def test_no_center_gamma_quantized(self, x3d):
        with QuantizerConfigScope(default_q_type='kif'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            q = QRMSNormalization(axis=-1)
        _ = q(x3d, training=True)

        assert q.center is False  # RMSNorm drops the beta offset
        assert q.kq.config.place == 'weight'
        assert q.rsqrt_table.oq.config.place == 'table'
        assert int(q.ebops) >= 0
        assert len(q.losses) > 0  # EBOP regularization is live

    def test_quantization_is_applied(self, x3d):
        with QuantizerConfigScope(default_q_type='kif'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            q = QRMSNormalization(axis=-1)
        _ = q(x3d, training=True)
        with QuantizerConfigScope(default_q_type='dummy'), LayerConfigScope(enable_ebops=False):
            f = QRMSNormalization(axis=-1)
        _ = f(x3d)
        yq = ops.convert_to_numpy(q(x3d, training=False))
        yf = ops.convert_to_numpy(f(x3d, training=False))
        assert np.max(np.abs(yq - yf)) > 0

    @pytest.mark.parametrize('fmt', ['keras'])
    def test_serialization(self, x3d, fmt, tmp_path):
        inp = keras.layers.Input(shape=(12, 16))
        with QuantizerConfigScope(default_q_type='kif'), LayerConfigScope(enable_ebops=True, beta0=1e-5):
            out = QRMSNormalization(axis=-1)(inp)
        model = keras.Model(inp, out)
        y0 = ops.convert_to_numpy(model(x3d))
        path = f'{tmp_path}/rmsn.{fmt}'
        model.save(path)
        loaded = keras.models.load_model(path)
        y1 = ops.convert_to_numpy(loaded(x3d))
        np.testing.assert_array_equal(y0, y1)
