"""Parity tests for RNN layers in zero_keras vs Keras."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

import keras
from ml_switcheroo_compiler.core.shape import OpValue
import numpy as np

from tests.utils import assert_allclose_keras_zero
from zero_keras import layers
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import ConfigValue, TensorLike, parse_shape


class _KerasRNNLayerProtocol(Protocol):
    """Structural protocol for reference Keras RNN layers used in parity checks."""

    def __call__(self, inputs: TensorLike | OpValue) -> TensorLike | OpValue:
        """Run the reference Keras RNN forward pass.

        Args:
            inputs: Input 3D sequence array or tensor.

        Returns:
            TensorLike | OpValue: Reference output tensor or sequence of tensors.
        """

    def get_weights(self) -> Sequence[TensorLike | OpValue]:
        """Return reference layer weight arrays.

        Returns:
            Sequence[TensorLike | OpValue]: Reference weight arrays.
        """


def check_layer_parity(
    layer_cls: Callable[..., layers.Layer],
    keras_cls: Callable[..., _KerasRNNLayerProtocol],
    inputs: TensorLike | OpValue,
    atol: float = 0.5,
    rtol: float = 0.5,
    **kwargs: ConfigValue,
) -> None:
    """Compare output between Keras and zero_keras RNN layers with synchronized weights.

    Args:
        layer_cls: zero_keras layer class.
        keras_cls: Keras layer class.
        inputs: Input 3D sequence tensor or array.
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

    if isinstance(keras_out, (list, tuple)):
        assert isinstance(zero_out, (list, tuple))
        for ko, zo in zip(keras_out, zero_out):
            assert_allclose_keras_zero(ko, zo, rtol=rtol, atol=atol)
    else:
        assert_allclose_keras_zero(keras_out, zero_out, rtol=rtol, atol=atol)


def test_simplernn() -> None:
    """Verify ``layers.SimpleRNN`` parity with ``keras.layers.SimpleRNN``."""
    x = np.random.rand(3, 5, 4).astype(np.float32)
    check_layer_parity(layers.SimpleRNN, keras.layers.SimpleRNN, x, units=10)


def test_lstm() -> None:
    """Verify ``layers.LSTM`` parity with ``keras.layers.LSTM``."""
    x = np.random.rand(3, 5, 4).astype(np.float32)
    check_layer_parity(layers.LSTM, keras.layers.LSTM, x, units=10)


def test_gru() -> None:
    """Verify ``layers.GRU`` parity with ``keras.layers.GRU``."""
    x = np.random.rand(3, 5, 4).astype(np.float32)
    check_layer_parity(layers.GRU, keras.layers.GRU, x, units=10, reset_after=False)


def test_simplernn_return_sequences_and_state_parity() -> None:
    """Verify ``SimpleRNN`` with ``return_sequences`` and ``return_state`` parity."""
    x = np.random.rand(3, 5, 4).astype(np.float32)
    check_layer_parity(layers.SimpleRNN, keras.layers.SimpleRNN, x, units=10, return_sequences=True)
    check_layer_parity(layers.SimpleRNN, keras.layers.SimpleRNN, x, units=10, return_state=True)
    check_layer_parity(
        layers.SimpleRNN,
        keras.layers.SimpleRNN,
        x,
        units=10,
        return_sequences=True,
        return_state=True,
    )


def test_stacked_rnn_parity() -> None:
    """Verify ``RNN(StackedRNNCells(...))`` parity with Keras."""
    x = np.random.rand(3, 5, 4).astype(np.float32)
    keras_layer = keras.layers.RNN(
        keras.layers.StackedRNNCells([keras.layers.SimpleRNNCell(10), keras.layers.LSTMCell(10)])
    )
    zero_layer = layers.RNN(layers.StackedRNNCells([layers.SimpleRNNCell(10), layers.LSTMCell(10)]))

    keras_out = keras_layer(x)
    x_t = as_eager_tensor(x)
    zero_layer(x_t)
    zero_layer.set_weights(keras_layer.get_weights())
    zero_out = zero_layer(x_t)

    assert_allclose_keras_zero(keras_out, zero_out, rtol=0.5, atol=0.5)


def test_simplernn_stateful_parity() -> None:
    """Verify stateful ``SimpleRNN`` parity across consecutive batches with Keras."""
    x = np.random.rand(3, 5, 4).astype(np.float32)
    keras_layer = keras.layers.SimpleRNN(units=10, stateful=True)
    _ = keras_layer(x)

    zero_layer = layers.SimpleRNN(units=10, stateful=True)
    kw = keras_layer.get_weights()
    zero_layer.build(parse_shape(x.shape))
    zero_layer.set_weights(kw)
    zero_layer.reset_states()
    keras_layer.reset_states()

    _ = keras_layer(x)
    keras_out2 = keras_layer(x)

    x_t = as_eager_tensor(x)
    _ = zero_layer(x_t)
    zero_out2 = zero_layer(x_t)

    assert_allclose_keras_zero(keras_out2, zero_out2, rtol=0.5, atol=0.5)
