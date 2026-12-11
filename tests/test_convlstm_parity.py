"""Parity tests for ConvLSTM2D in zero_keras vs Keras."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

import keras
from ml_switcheroo_compiler.core.shape import OpValue
import numpy as np

from tests.utils import assert_allclose_keras_zero
from zero_keras import layers
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import ConfigValue, TensorLike


class _KerasParityLayerProtocol(Protocol):
    """Structural protocol for reference Keras layers used in parity checks."""

    def __call__(self, inputs: TensorLike | OpValue) -> TensorLike | OpValue:
        """Run the reference Keras layer forward pass.

        Args:
            inputs: Input array or tensor.

        Returns:
            TensorLike | OpValue: Reference layer output.
        """

    def get_weights(self) -> Sequence[TensorLike | OpValue]:
        """Return reference layer weight arrays.

        Returns:
            Sequence[TensorLike | OpValue]: Reference weight arrays.
        """


def check_layer_parity(
    layer_cls: Callable[..., layers.Layer],
    keras_cls: Callable[..., _KerasParityLayerProtocol],
    inputs: TensorLike | OpValue,
    atol: float = 0.5,
    rtol: float = 0.5,
    **kwargs: ConfigValue,
) -> None:
    """Compare output between Keras and zero_keras ConvLSTM layers.

    Args:
        layer_cls: zero_keras layer class.
        keras_cls: Keras layer class.
        inputs: Input 5D array.
        atol: Absolute tolerance.
        rtol: Relative tolerance.
        **kwargs: Layer constructor arguments.
    """
    keras_layer = keras_cls(**kwargs)
    keras_out = keras_layer(inputs)
    zero_layer = layer_cls(**kwargs)
    kw = keras_layer.get_weights()
    zero_in = as_eager_tensor(inputs)
    zero_layer(zero_in)
    zero_layer.set_weights(kw)
    zero_out = zero_layer(zero_in)
    assert_allclose_keras_zero(keras_out, zero_out, rtol=rtol, atol=atol)


def test_convlstm2d() -> None:
    """Verify ``layers.ConvLSTM2D`` parity with ``keras.layers.ConvLSTM2D``."""
    x = np.random.rand(2, 3, 5, 5, 4).astype(np.float32)
    check_layer_parity(layers.ConvLSTM2D, keras.layers.ConvLSTM2D, x, filters=6, kernel_size=(3, 3))
