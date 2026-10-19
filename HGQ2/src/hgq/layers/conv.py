from math import prod

from keras import initializers, ops, regularizers
from keras.src.layers.convolutional.base_conv import BaseConv

from ..quantizer import Quantizer
from ..quantizer.config import QuantizerConfig
from ..utils.misc import gather_vars_to_kwargs
from .core.base import QLayerBaseSingleInput


class QBaseConv(QLayerBaseSingleInput, BaseConv):
    def __init__(
        self,
        rank,
        filters,
        kernel_size,
        strides=1,
        padding='valid',
        data_format=None,
        dilation_rate=1,
        groups=1,
        activation=None,
        use_bias=True,
        kernel_initializer='glorot_uniform',
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        parallelization_factor=-1,
        kq_conf: None | QuantizerConfig = None,
        iq_conf: None | QuantizerConfig = None,
        bq_conf: None | QuantizerConfig = None,
        **kwargs,
    ):
        kwargs = gather_vars_to_kwargs('self|kq_conf|bq_conf|parallelization_factor')
        super().__init__(**kwargs)

        kq_conf = kq_conf or QuantizerConfig('default', 'weight')
        self._kq = Quantizer(kq_conf, name=f'{self.name}_kq')
        bq_conf = bq_conf or QuantizerConfig('default', 'bias')
        self._bq = Quantizer(bq_conf, name=f'{self.name}_bq') if use_bias else None
        self.parallelization_factor = parallelization_factor

    @property
    def kq(self):
        return self._kq

    @property
    def bq(self):
        return self._bq

    def build(self, input_shape):
        super().build(input_shape)
        self.kq.build(ops.shape(self.kernel))
        if self.use_bias:
            assert self.bq is not None
            self.bq.build(ops.shape(self.bias))

        outputs_shape = self.compute_output_shape(input_shape)
        if None in outputs_shape[1:]:
            self.n_parallel = None
        else:
            self.n_parallel = prod(outputs_shape[1:-1]) if self.data_format == 'channels_last' else prod(outputs_shape[2:])

        if self.parallelization_factor <= 0:
            assert self.n_parallel is not None
            self.parallelization_factor = self.n_parallel

    def call(self, inputs, training=None):
        if self.enable_iq:
            inputs = self.iq(inputs, training=training)
        outputs = self.convolution_op(
            inputs,
            self.qkernel,
        )
        if self.use_bias:
            if self.data_format == 'channels_last':
                bias_shape = (1,) * (self.rank + 1) + (self.filters,)
            else:
                bias_shape = (1, self.filters) + (1,) * self.rank
            qbias = ops.reshape(self.qbias, bias_shape)
            outputs += qbias  # type: ignore

        if self.activation is not None:
            return self.activation(outputs)
        return outputs

    def _compute_ebops(self, shape):
        bw_inp = self.iq.bits_(shape)
        bw_ker = self.kq.bits_(ops.shape(self.kernel))
        ebops = ops.sum(self.convolution_op(bw_inp, bw_ker))
        ebops *= self.parallelization_factor / self.n_parallel  # type: ignore

        if self.bq is not None:
            size = ops.cast(ops.prod(shape[:-1]) * self.filters, self.dtype)
            bw_bias = self.bq.bits_(ops.shape(self.bias))
            ebops = ebops + ops.mean(bw_bias) * size  # type: ignore

        return ebops

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                'kq_conf': self.kq.config,
                'bq_conf': self.bq.config if self.bq is not None else None,
                'parallelization_factor': self.parallelization_factor,
            }
        )
        return config

    @property
    def qkernel(self):
        return self.kq(self._kernel)

    @property
    def qbias(self):
        if self.bias is None:
            return None
        assert self.bq is not None
        return self.bq(self.bias)


class QConv1D(QBaseConv):
    def __init__(
        self,
        filters,
        kernel_size,
        strides=1,
        padding='valid',
        data_format=None,
        dilation_rate=1,
        groups=1,
        activation=None,
        use_bias=True,
        kernel_initializer='glorot_uniform',
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        kq_conf: None | QuantizerConfig = None,
        iq_conf: None | QuantizerConfig = None,
        bq_conf: None | QuantizerConfig = None,
        **kwargs,
    ):
        kwargs = gather_vars_to_kwargs('self')
        super().__init__(rank=1, **kwargs)

    def _compute_causal_padding(self):
        left_pad = self.dilation_rate[0] * (self.kernel_size[0] - 1)
        if self.data_format == 'channels_last':
            causal_padding = [[0, 0], [left_pad, 0], [0, 0]]
        else:
            causal_padding = [[0, 0], [0, 0], [left_pad, 0]]
        return causal_padding

    def call(self, inputs, training=None):
        is_causal = self.padding == 'causal'

        if is_causal:
            # Apply causal padding to inputs.
            inputs = ops.pad(inputs, self._compute_causal_padding())
            self.padding = 'valid'
        ret = super().call(inputs, training=training)
        if is_causal:
            self.padding = 'causal'
        return ret


class QConv2D(QBaseConv):
    def __init__(
        self,
        filters,
        kernel_size,
        strides=(1, 1),
        padding='valid',
        data_format=None,
        dilation_rate=(1, 1),
        groups=1,
        activation=None,
        use_bias=True,
        kernel_initializer='glorot_uniform',
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        kq_conf: None | QuantizerConfig = None,
        iq_conf: None | QuantizerConfig = None,
        bq_conf: None | QuantizerConfig = None,
        **kwargs,
    ):
        kwargs = gather_vars_to_kwargs('self')
        super().__init__(rank=2, **kwargs)


class QConv3D(QBaseConv):
    def __init__(
        self,
        filters,
        kernel_size,
        strides=(1, 1, 1),
        padding='valid',
        data_format=None,
        dilation_rate=(1, 1, 1),
        groups=1,
        activation=None,
        use_bias=True,
        kernel_initializer='glorot_uniform',
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        kq_conf: None | QuantizerConfig = None,
        iq_conf: None | QuantizerConfig = None,
        bq_conf: None | QuantizerConfig = None,
        **kwargs,
    ):
        kwargs = gather_vars_to_kwargs('self')
        super().__init__(rank=3, **kwargs)


class QConv2DBatchnorm(QConv2D):
    """QConv2D with a batch normalization on its output folded into the kernel and bias.

    The quantized kernel and bias are the folded ones, kq(kernel * gamma / sqrt(var + eps)) and
    bq((bias - mean) * gamma / sqrt(var + eps) + beta), so the layer trains against the exact
    weights a plain convolution uses at inference, and converts as one (the same scheme as
    QKeras's QConv2DBatchnorm). In training the statistics are the batch's, measured on an
    unquantized pass of the convolution, and update the moving averages; otherwise the moving
    averages are used.
    """

    def __init__(
        self,
        filters,
        kernel_size,
        momentum=0.99,
        epsilon=1e-3,
        center=True,
        scale=True,
        bn_beta_initializer='zeros',
        bn_gamma_initializer='ones',
        moving_mean_initializer='zeros',
        moving_variance_initializer='ones',
        bn_beta_regularizer=None,
        bn_gamma_regularizer=None,
        **kwargs,
    ):
        if not kwargs.get('use_bias', True):
            raise ValueError('QConv2DBatchnorm needs use_bias=True: the folded batch norm offset lives in the bias')
        if kwargs.get('data_format') not in (None, 'channels_last'):
            raise ValueError('QConv2DBatchnorm supports channels_last only')
        super().__init__(filters, kernel_size, **kwargs)
        self.momentum = float(momentum)
        self.epsilon = float(epsilon)
        self.center = center
        self.scale = scale
        self.bn_beta_initializer = initializers.get(bn_beta_initializer)
        self.bn_gamma_initializer = initializers.get(bn_gamma_initializer)
        self.moving_mean_initializer = initializers.get(moving_mean_initializer)
        self.moving_variance_initializer = initializers.get(moving_variance_initializer)
        self.bn_beta_regularizer = regularizers.get(bn_beta_regularizer)
        self.bn_gamma_regularizer = regularizers.get(bn_gamma_regularizer)

    def build(self, input_shape):
        super().build(input_shape)
        shape = (self.filters,)
        self.bn_gamma = self.add_weight(shape=shape, name='bn_gamma', initializer=self.bn_gamma_initializer,
                                        regularizer=self.bn_gamma_regularizer, trainable=True,
                                        autocast=False) if self.scale else None
        self.bn_beta = self.add_weight(shape=shape, name='bn_beta', initializer=self.bn_beta_initializer,
                                       regularizer=self.bn_beta_regularizer, trainable=True,
                                       autocast=False) if self.center else None
        self.moving_mean = self.add_weight(shape=shape, name='moving_mean', initializer=self.moving_mean_initializer,
                                           trainable=False, autocast=False)
        self.moving_variance = self.add_weight(shape=shape, name='moving_variance',
                                               initializer=self.moving_variance_initializer,
                                               trainable=False, autocast=False)

    def get_fused_qkernel_and_qbias(self, mean, var):
        gamma = self.bn_gamma if self.scale else 1.0
        beta = self.bn_beta if self.center else 0.0
        s = gamma / ops.sqrt(var + self.epsilon)  # type: ignore
        fused_qkernel = self.kq(self._kernel * s)  # s broadcasts over the output-channel (last) axis
        fused_qbias = self.bq((self.bias - mean) * s + beta)  # type: ignore
        return fused_qkernel, fused_qbias

    def call(self, inputs, training=None):
        if self.enable_iq:
            inputs = self.iq(inputs, training=training)
        if training and self.trainable:
            y = self.convolution_op(inputs, self._kernel) + ops.reshape(self.bias, (1, 1, 1, self.filters))
            mean, var = ops.moments(y, axes=(0, 1, 2), keepdims=False)
            self.moving_mean.assign(self.moving_mean * self.momentum + mean * (1.0 - self.momentum))
            self.moving_variance.assign(self.moving_variance * self.momentum + var * (1.0 - self.momentum))
        else:
            mean, var = self.moving_mean, self.moving_variance
        qkernel, qbias = self.get_fused_qkernel_and_qbias(mean, var)
        outputs = self.convolution_op(inputs, qkernel) + ops.reshape(qbias, (1, 1, 1, self.filters))
        if self.activation is not None:
            return self.activation(outputs)
        return outputs

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                'momentum': self.momentum,
                'epsilon': self.epsilon,
                'center': self.center,
                'scale': self.scale,
                'bn_beta_initializer': initializers.serialize(self.bn_beta_initializer),
                'bn_gamma_initializer': initializers.serialize(self.bn_gamma_initializer),
                'moving_mean_initializer': initializers.serialize(self.moving_mean_initializer),
                'moving_variance_initializer': initializers.serialize(self.moving_variance_initializer),
                'bn_beta_regularizer': regularizers.serialize(self.bn_beta_regularizer),
                'bn_gamma_regularizer': regularizers.serialize(self.bn_gamma_regularizer),
            }
        )
        return config

    @property
    def qkernel(self):
        return self.get_fused_qkernel_and_qbias(self.moving_mean, self.moving_variance)[0]

    @property
    def qbias(self):
        return self.get_fused_qkernel_and_qbias(self.moving_mean, self.moving_variance)[1]
