from keras import ops
from keras.layers import Embedding

from ..quantizer import Quantizer
from ..quantizer.config import QuantizerConfig
from ..utils.misc import gather_vars_to_kwargs
from .core.base import QLayerBaseSingleInput


class QEmbedding(QLayerBaseSingleInput, Embedding):
    """Quantized embedding lookup.

    The embedding matrix is quantized via ``kq`` (place ``weight``); the forward
    pass gathers rows of the quantized table and the result is quantized via
    ``oq`` (applied by ``QLayerMeta``). The input is integer indices, so there is
    no input quantizer -- ``enable_iq`` is forced off.

    Granularity follows the ``weight`` place default (per-entry). Pass
    ``kq_conf=QuantizerConfig(..., homogeneous_axis=(0,))`` for per-row (per-token)
    quantization, or ``heterogeneous_axis=()`` for per-tensor.
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        embeddings_initializer='uniform',
        embeddings_regularizer=None,
        embeddings_constraint=None,
        mask_zero=False,
        kq_conf: None | QuantizerConfig = None,
        **kwargs,
    ):
        kwargs.pop('enable_iq', None)  # indices are integer lookups; never quantize
        kwargs = gather_vars_to_kwargs('self|kq_conf')
        super().__init__(enable_iq=False, **kwargs)

        kq_conf = kq_conf or QuantizerConfig('default', 'weight')
        self._kq = Quantizer(kq_conf, name=f'{self.name}_kq')

    @property
    def kq(self):
        return self._kq

    def build(self, input_shape=None):
        super().build(input_shape)
        self.kq.build((self.input_dim, self.output_dim))

    def call(self, inputs, training=None):
        if inputs.dtype not in ('int32', 'int64'):
            inputs = ops.cast(inputs, 'int32')
        qembeddings = self.kq(self.embeddings, training=training)
        outputs = ops.take(qembeddings, inputs, axis=0)
        return ops.cast(outputs, self.compute_dtype)

    def _compute_ebops(self, shape):
        # A lookup has no arithmetic; report the table storage bits as a small
        # proxy so the resource signal is non-zero but does not dominate.
        # TODO: a more principled memory-vs-compute cost for embeddings.
        return ops.mean(self.kq.bits_((self.input_dim, self.output_dim)))

    def get_config(self):
        config = super().get_config()
        config['kq_conf'] = self.kq.config
        return config
