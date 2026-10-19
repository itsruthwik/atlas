from keras import ops
from keras.layers import LayerNormalization
from keras.src import backend

from ..quantizer import Quantizer
from ..quantizer.config import QuantizerConfig
from ..utils.misc import gather_vars_to_kwargs
from .activation import QUnaryFunctionLUT
from .core.base import QLayerBaseSingleInput


class QLayerNormalization(QLayerBaseSingleInput, LayerNormalization):
    """Quantized layer normalization.

    Computes ``(x - mean) / sqrt(var + eps) * gamma + beta`` per sample over the
    ``axis`` dimensions, with every value routed through a quantizer:

    - input via ``iq`` (place ``datalane``),
    - ``gamma`` via ``kq`` (place ``weight``), ``beta`` via ``bq`` (place ``bias``),
    - the data-dependent ``1 / sqrt(var + eps)`` via a ``QUnaryFunctionLUT`` table
      (place ``table``) -- the same idiom ``QSoftmax`` uses for ``exp`` / ``1/x``,
    - the output via ``oq``, applied automatically by ``QLayerMeta``.

    Granularity of each quantizer follows its place default and can be overridden
    per layer via the ``*_conf`` kwargs, exactly like the other Q layers.

    Note: Keras ``LayerNormalization`` names its offset weight ``beta``, which
    collides with the EBOP-regularization ``beta`` of ``QLayerBase``. As in
    ``QBatchNormalization``, the norm weights are redirected to ``ln_gamma`` /
    ``ln_beta``.
    """

    @property
    def gamma(self):
        raise AttributeError('Use `ln_gamma` instead of `gamma`.')

    @gamma.setter
    def gamma(self, value):
        if self.built:
            raise AttributeError('Cannot set gamma after build.')
        self.ln_gamma = value

    @property
    def beta(self):
        # `beta` stays the EBOP-regularization strength from QLayerBase.
        if self._beta is None:
            return backend.convert_to_tensor(0)
        return ops.cast(self._beta, ops.dtype(self._beta))

    @beta.setter
    def beta(self, value):
        if self.built:
            raise AttributeError('Cannot set beta after build.')
        self.ln_beta = value

    def __init__(
        self,
        axis=-1,
        epsilon=1e-3,
        center=True,
        scale=True,
        beta_initializer='zeros',
        gamma_initializer='ones',
        beta_regularizer=None,
        gamma_regularizer=None,
        beta_constraint=None,
        gamma_constraint=None,
        kq_conf: None | QuantizerConfig = None,
        bq_conf: None | QuantizerConfig = None,
        rsqrt_iq_conf: None | QuantizerConfig = None,
        rsqrt_oq_conf: None | QuantizerConfig = None,
        mean_q_conf: None | QuantizerConfig = None,
        allow_heterogeneous_table: bool = False,
        **kwargs,
    ):
        kwargs = gather_vars_to_kwargs('self|kq_conf|bq_conf|rsqrt_.*|mean_q_conf|allow_heterogeneous_table')
        super().__init__(**kwargs)

        self._allow_heterogeneous_table = allow_heterogeneous_table

        if self.scale:
            kq_conf = kq_conf or QuantizerConfig('default', 'weight')
            self._kq = Quantizer(kq_conf, name=f'{self.name}_kq')
        else:
            self._kq = None
        if self.center:
            bq_conf = bq_conf or QuantizerConfig('default', 'bias')
            self._bq = Quantizer(bq_conf, name=f'{self.name}_bq')
        else:
            self._bq = None

        # Quantize the per-token mean. LayerNorm's shift is mean = sum(x)/dim, a float
        # divide with no defined precision; quantizing it (like QSoftmax quantizes the
        # sum via inv_iq) makes (x - mean) exact and gives an exact fixed-point target,
        # so hls4ml reproduces LayerNorm bit-exactly instead of approximating it. The
        # variance needs no separate quantizer: rsqrt_iq already quantizes it before the
        # rsqrt table (the direct analog of softmax's inv_iq on the sum).
        mean_q_conf = mean_q_conf or QuantizerConfig('default', 'datalane')
        # Homogeneous mean quantizer: one precision for every token, so hls4ml uses a single
        # mean_t type (mirrors how the rsqrt table / softmax's inv table are kept homogeneous).
        if not allow_heterogeneous_table:
            mean_q_conf.config['heterogeneous_axis'] = ()
            mean_q_conf.config['homogeneous_axis'] = None
        self._mean_q = Quantizer(mean_q_conf, name=f'{self.name}_mean_q')

        def _rsqrt(x):
            return 1.0 / ops.sqrt(x + self.epsilon)

        # The table input is the variance (>= 0). It MUST saturate rather than
        # wrap: a wrapped (negative) variance would give sqrt(neg) = NaN.
        rsqrt_iq_conf = rsqrt_iq_conf or QuantizerConfig('default', 'datalane', overflow_mode='SAT')
        rsqrt_oq_conf = rsqrt_oq_conf or QuantizerConfig('default', 'table')
        # `1/sqrt(var+eps)` is strictly positive -> unsigned table output.
        rsqrt_oq_conf.config['overflow_mode'] = 'SAT'
        rsqrt_oq_conf.config['round_mode'] = 'RND_CONV'
        self.rsqrt_table = QUnaryFunctionLUT(
            _rsqrt,
            rsqrt_iq_conf,
            rsqrt_oq_conf,
            enable_iq=True,
            enable_oq=True,
            override_oq_k0_to_0=True,
            allow_heterogeneous_input=allow_heterogeneous_table,
            allow_heterogeneous_table=allow_heterogeneous_table,
            name=f'{self.name}_rsqrt_table',
            enable_ebops=self.enable_ebops,
            beta0=self._beta0.clone(),
        )
        self.supports_masking = True

    @property
    def kq(self):
        return self._kq

    @property
    def bq(self):
        return self._bq

    @property
    def mean_q(self):
        return self._mean_q

    def build(self, input_shape):
        super().build(input_shape)  # creates ln_gamma / ln_beta via the setters

        # Rename the norm weights so they do not clash with QLayerBase's EBOP
        # regularization `beta` (Keras names them 'gamma'/'beta'). Mirrors the
        # bn_gamma/bn_beta rename in QBatchNormalization.
        for w, newname, old in ((getattr(self, 'ln_gamma', None), 'ln_gamma', '/gamma'),
                                (getattr(self, 'ln_beta', None), 'ln_beta', '/beta')):
            if w is None:
                continue
            if hasattr(w, '_name'):
                w._name = newname
                w._path = w._path.replace(old, '/' + newname)
            else:
                w.name = newname
                w.path = w.path.replace(old, '/' + newname)

        ndim = len(input_shape)
        axes = sorted(a % ndim for a in self.axis)
        self.axis = list(axes)

        # broadcast shape for gamma/beta against the full-rank tensor
        bshape = [1] * ndim
        for a in axes:
            bshape[a] = input_shape[a]
        self._param_broadcast_shape = tuple(bshape)

        # the reduced statistic (mean/sum-of-squares) keeps 1 on the normalized axes
        stat_shape = list(input_shape)
        for a in axes:
            stat_shape[a] = 1

        self.rsqrt_table.build(tuple(stat_shape))
        self.mean_q.build(tuple(stat_shape))

        if self.kq is not None:
            self.kq.build(ops.shape(self.ln_gamma))
        if self.bq is not None:
            self.bq.build(ops.shape(self.ln_beta))

    def call(self, inputs, training=None):
        if self.enable_iq:
            inputs = self.iq(inputs, training=training)

        # Mean and variance as plain reductions. dim is a compile-time constant, so the hls4ml
        # kernel divides Sum/dim as a fixed-point divide-by-constant (HLS lowers it to multiply +
        # shift, all fixed-point) which rounds the quotient to accum_t and tracks this float Sum/dim.
        # mean_q quantizes the mean so (x - mean) is exact; the variance flows through rsqrt_iq.
        mean = self.mean_q(ops.mean(inputs, axis=self.axis, keepdims=True), training=training)
        var = ops.mean(ops.square(inputs - mean), axis=self.axis, keepdims=True)

        inv_std = self.rsqrt_table(var, training=training)
        outputs = (inputs - mean) * inv_std

        if self.scale:
            qgamma = self.kq(self.ln_gamma, training=training)
            outputs = outputs * ops.reshape(qgamma, self._param_broadcast_shape)
        if self.center:
            qbeta = self.bq(self.ln_beta, training=training)
            outputs = outputs + ops.reshape(qbeta, self._param_broadcast_shape)

        return outputs

    def _compute_ebops(self, shape):
        bw_inp = self.iq.bits_(shape)
        size = ops.cast(ops.prod(shape[1:]), self.dtype)
        # normalization (subtract-mean, scale by inv_std) costs ~ input bits;
        # mean/gamma/beta add their own bits per normalized element.
        ebops = ops.sum(bw_inp)
        # The per-token mean is quantized (mean_q) and subtracted from every normalized element, so
        # its precision is a trained degree of freedom; count its bits like beta's so the EBOP loss
        # regularizes the mean bit-width too (otherwise mean_t never shrinks).
        stat_shape = tuple(1 if (i in self.axis or s is None) else s for i, s in enumerate(shape))
        ebops = ebops + ops.mean(self.mean_q.bits_(stat_shape)) * size
        if self.scale:
            ebops = ebops + ops.sum(self.kq.bits_(ops.shape(self.ln_gamma)))
        if self.center:
            ebops = ebops + ops.mean(self.bq.bits_(ops.shape(self.ln_beta))) * size
        return ebops

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                'kq_conf': self.kq.config if self.kq is not None else None,
                'bq_conf': self.bq.config if self.bq is not None else None,
                'rsqrt_iq_conf': self.rsqrt_table.iq.config,
                'rsqrt_oq_conf': self.rsqrt_table.oq.config,
                'mean_q_conf': self.mean_q.config,
                'allow_heterogeneous_table': self._allow_heterogeneous_table,
            }
        )
        return config
