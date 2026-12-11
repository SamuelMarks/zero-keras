"""Parity tests for Bidirectional RNN layers in zero_keras vs Keras."""

from __future__ import annotations
from collections.abc import Callable
from typing import Protocol

import keras
from ml_switcheroo_compiler.core.shape import OpValue
import numpy as np
import numpy.typing as npt

from zero_keras import layers, ops
from zero_keras.types import ConfigValue, TensorLike

from .utils import assert_allclose_keras_zero


class _KerasLayerProtocol(Protocol):
    """Protocol for native Keras layers used in bidirectional parity checks."""

    def __call__(self, inputs: npt.NDArray[np.generic]) -> TensorLike | OpValue:
        """Run forward pass on ``inputs``.

        Args:
            inputs: Input NumPy array.

        Returns:
            TensorLike | OpValue: Evaluated layer output tensor.
        """

    def get_weights(self) -> list[npt.NDArray[np.generic]]:
        """Retrieve layer weight arrays.

        Returns:
            list[npt.NDArray[np.generic]]: List of weight NumPy arrays.
        """


def check_layer_parity(
    layer_cls: Callable[..., layers.Layer],
    keras_cls: Callable[..., _KerasLayerProtocol],
    inputs: npt.NDArray[np.generic],
    atol: float = 1e-5,
    rtol: float = 1e-5,
    **kwargs: ConfigValue,
) -> None:
    """Compare output between a Keras layer and a zero_keras layer with synchronized weights.

    Args:
        layer_cls: zero_keras layer class.
        keras_cls: Keras layer class.
        inputs: Input tensor or array.
        atol: Absolute tolerance.
        rtol: Relative tolerance.
        **kwargs: Layer constructor arguments.
    """
    keras_layer = keras_cls(**kwargs)
    keras_out = keras_layer(inputs)
    zero_layer = layer_cls(**kwargs)
    kw = keras_layer.get_weights()
    zero_inputs = ops.convert_to_tensor(inputs.tolist(), dtype="float32")
    zero_layer(zero_inputs)
    zero_kw: list[TensorLike | OpValue] = [
        ops.convert_to_tensor(np.asarray(w).tolist(), dtype="float32") for w in kw
    ]
    zero_layer.set_weights(zero_kw)
    zero_out = zero_layer(zero_inputs)
    assert_allclose_keras_zero(keras_out, zero_out, rtol=rtol, atol=atol)


def test_bidirectional() -> None:
    """Verify ``layers.Bidirectional`` parity with ``keras.layers.Bidirectional``."""
    x = np.random.rand(3, 5, 4).astype(np.float32)
    xz = ops.convert_to_tensor(x.tolist(), dtype="float32")
    keras_layer = keras.layers.Bidirectional(keras.layers.SimpleRNN(10))
    keras_out = keras_layer(x)

    zero_layer = layers.Bidirectional(layers.SimpleRNN(10))
    zero_out = zero_layer(xz)

    kw: list[TensorLike | OpValue] = [
        ops.convert_to_tensor(np.asarray(w).tolist(), dtype="float32")
        for w in keras_layer.get_weights()
    ]
    zero_layer.set_weights(kw)
    zero_out = zero_layer(xz)
    assert_allclose_keras_zero(keras_out, zero_out, rtol=1e-5, atol=1e-5)
