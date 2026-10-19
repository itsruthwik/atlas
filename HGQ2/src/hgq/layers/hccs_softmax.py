import math

from keras import ops
from keras.initializers import Constant
from keras.src import backend

from ..quantizer import Quantizer, QuantizerConfig
from .core import QLayerBaseSingleInput

# softplus^-1(4.0): initial Dmax ~= 4.0
_RAW_DMAX_INIT = math.log(math.expm1(4.0))
# logit(0.2): initial floor (= B - S * Dmax) ~= 0.2
_RAW_FLOOR_INIT = math.log(0.2 / 0.8)


class QHCCSSoftmax(QLayerBaseSingleInput):
    """Quantized softmax using the HCCS (hardware-calibrated clamped score) approximation.

    For a length-n softmax row of logits x:
        delta_i = min(max(x) - x_i, Dmax)
        score_i = max(B - S * delta_i, 0)
        p_i = score_i / sum_j score_j

    `B` is fixed to 1 (this removes a scale degeneracy between `B` and `S`).
    `Dmax` and the score floor `B - S * Dmax` are trainable scalars, each
    reparametrized (softplus / sigmoid) to stay positive / in (0, 1). `S` is
    derived from them so the floor constraint holds by construction.

    Unlike `QSoftmax`, there is no exponential lookup table: the reciprocal
    `1 / sum` is realized in hardware as a calibrated table, chosen via
    `recip_impl` and `recip_table_size`, which are exported as-is to hls4ml.
    """

    def __init__(
        self,
        axis: int = -1,
        iq_conf: QuantizerConfig | None = None,
        enable_iq: bool = True,
        recip_impl: str = 'lut',
        recip_table_size: int = 64,
        score_oq_conf: QuantizerConfig | None = None,
        inv_iq_conf: QuantizerConfig | None = None,
        inv_oq_conf: QuantizerConfig | None = None,
        norm_oq_conf: QuantizerConfig | None = None,
        enable_ebops: bool = False,
        **kwargs,
    ):
        self.axes = (axis,)
        self.recip_impl = recip_impl
        self.recip_table_size = recip_table_size

        # Output precision is score_t (x) inv_table_t; no separate output quantizer.
        kwargs.pop('enable_oq', None)
        super().__init__(
            iq_conf=iq_conf,
            enable_iq=enable_iq,
            enable_ebops=enable_ebops,
            enable_oq=False,
            **kwargs,
        )

        norm_oq_conf = norm_oq_conf or QuantizerConfig('default', 'datalane')
        score_oq_conf = score_oq_conf or QuantizerConfig('default', 'table')
        inv_iq_conf = inv_iq_conf or QuantizerConfig('default', 'datalane')
        inv_oq_conf = inv_oq_conf or QuantizerConfig('default', 'table')

        # hls4ml only supports homogeneous table/norm quantizers here
        for conf in (norm_oq_conf, score_oq_conf, inv_iq_conf, inv_oq_conf):
            conf.config['heterogeneous_axis'] = ()
            conf.config['homogeneous_axis'] = None

        # score and 1/sum are always non-negative; tables must be SAT/RND_CONV
        for conf in (score_oq_conf, inv_oq_conf):
            if 'k0' in conf.config:
                conf.config['k0'] = 0
            conf.config['overflow_mode'] = 'SAT'
            conf.config['round_mode'] = 'RND_CONV'

        self.norm_q = Quantizer(norm_oq_conf, name=f'{self.name}_norm_q')
        self.score_q = Quantizer(score_oq_conf, name=f'{self.name}_score_q')
        self.inv_iq = Quantizer(inv_iq_conf, name=f'{self.name}_inv_iq')
        self.inv_oq = Quantizer(inv_oq_conf, name=f'{self.name}_inv_oq')

        self.supports_masking = True

    def build(self, input_shape):
        axis = self.axes[0]
        axis = axis if axis >= 0 else axis + len(input_shape)
        self.axes = (axis,)

        self.norm_q.build(input_shape)
        self.score_q.build(input_shape)

        inv_shape = list(input_shape)
        inv_shape[axis] = 1
        inv_shape = tuple(inv_shape)
        self.inv_iq.build(inv_shape)
        self.inv_oq.build(inv_shape)

        self.raw_dmax = self.add_weight(
            name='raw_dmax',
            shape=(),
            initializer=Constant(_RAW_DMAX_INIT),
            trainable=True,
        )
        self.raw_floor = self.add_weight(
            name='raw_floor',
            shape=(),
            initializer=Constant(_RAW_FLOOR_INIT),
            trainable=True,
        )

        super().build(input_shape)

    def call(self, inputs, training=None):
        if self.enable_iq:
            inputs = self.iq(inputs, training=training)

        Dmax = ops.softplus(self.raw_dmax)
        floor = ops.sigmoid(self.raw_floor)
        S = (1.0 - floor) / Dmax

        x_max = ops.max(inputs, axis=self.axes, keepdims=True)
        d = ops.minimum(x_max - inputs, Dmax)
        d = self.norm_q(d, training=training)

        score = ops.maximum(1.0 - S * d, 0.0)
        score = self.score_q(score, training=training)

        sums = ops.sum(score, axis=self.axes, keepdims=True)
        sums = self.inv_iq(sums, training=training)

        inv = 1.0 / (sums + backend.epsilon())
        inv = self.inv_oq(inv, training=training)

        return score * inv

    def _compute_ebops(self, shape):
        return ops.cast(0, 'float32')

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                'axis': self.axes[0],
                'recip_impl': self.recip_impl,
                'recip_table_size': self.recip_table_size,
                'norm_oq_conf': self.norm_q.config,
                'score_oq_conf': self.score_q.config,
                'inv_iq_conf': self.inv_iq.config,
                'inv_oq_conf': self.inv_oq.config,
            }
        )
        return config

    @property
    def B(self) -> float:
        return 1.0

    @property
    def Dmax(self) -> float:
        return float(ops.convert_to_numpy(ops.softplus(self.raw_dmax)))

    @property
    def floor(self) -> float:
        return float(ops.convert_to_numpy(ops.sigmoid(self.raw_floor)))

    @property
    def S(self) -> float:
        return (1.0 - self.floor) / self.Dmax
