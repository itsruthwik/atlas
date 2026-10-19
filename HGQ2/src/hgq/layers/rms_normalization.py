from keras import ops

from .layer_normalization import QLayerNormalization


class QRMSNormalization(QLayerNormalization):
    """Quantized RMS normalization (Zhang & Sennrich, 2019).

    ``x / sqrt(mean(x**2) + eps) * gamma`` -- like ``QLayerNormalization`` but
    without mean subtraction and without the ``beta`` offset. Reuses the parent's
    quantizer wiring: ``kq`` (place ``weight``) for gamma and the
    ``QUnaryFunctionLUT`` ``rsqrt_table`` (place ``table``) for the reciprocal
    root-mean-square. ``center`` is forced off.
    """

    def __init__(self, axis=-1, epsilon=1e-6, **kwargs):
        kwargs.pop('center', None)
        super().__init__(axis=axis, epsilon=epsilon, center=False, **kwargs)

    def call(self, inputs, training=None):
        if self.enable_iq:
            inputs = self.iq(inputs, training=training)

        ms = ops.mean(ops.square(inputs), axis=self.axis, keepdims=True)
        inv_rms = self.rsqrt_table(ms, training=training)
        outputs = inputs * inv_rms

        if self.scale:
            qgamma = self.kq(self.ln_gamma, training=training)
            outputs = outputs * ops.reshape(qgamma, self._param_broadcast_shape)
        return outputs
