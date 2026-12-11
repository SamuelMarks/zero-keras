"""Tests for zero_keras activations parity with Keras."""

from __future__ import annotations

import keras
import numpy as np
import numpy.typing as npt
import pytest

from zero_keras import activations, ops
from zero_keras.types import EvaluatedTensor

from .utils import assert_allclose_keras_zero, set_seed


@pytest.fixture(autouse=True)
def _set_seed() -> None:
    """Seed random number generators before each parity test."""
    set_seed(42)


def get_x() -> tuple[npt.NDArray[np.float32], EvaluatedTensor]:
    """Return paired NumPy and zero_keras 1D float32 inputs for activation parity tests.

    Returns:
        tuple[npt.NDArray[np.float32], EvaluatedTensor]: NumPy array and zero_keras tensor pair.
    """
    vals = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]
    return np.array(vals, dtype=np.float32), ops.convert_to_tensor(vals, dtype="float32")


def get_x_glu() -> tuple[npt.NDArray[np.float32], EvaluatedTensor]:
    """Return paired NumPy and zero_keras 2D float32 inputs for GLU and softmax parity tests.

    Returns:
        tuple[npt.NDArray[np.float32], EvaluatedTensor]: NumPy array and zero_keras tensor pair.
    """
    vals = [[-1.0, 1.0, 2.0, -2.0], [0.0, 2.0, -1.0, 3.0]]
    return np.array(vals, dtype=np.float32), ops.convert_to_tensor(vals, dtype="float32")


def test_activation_celu() -> None:
    """Verify ``celu`` parity with ``keras.activations.celu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.celu(xk), activations.celu(xz))
    assert_allclose_keras_zero(
        keras.activations.celu(xk, alpha=0.5), activations.celu(xz, alpha=0.5)
    )


def test_activation_elu() -> None:
    """Verify ``elu`` parity with ``keras.activations.elu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.elu(xk), activations.elu(xz))
    assert_allclose_keras_zero(keras.activations.elu(xk, alpha=0.5), activations.elu(xz, alpha=0.5))


def test_activation_exponential() -> None:
    """Verify ``exponential`` parity with ``keras.activations.exponential``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.exponential(xk), activations.exponential(xz))


def test_activation_gelu() -> None:
    """Verify ``gelu`` parity with ``keras.activations.gelu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.gelu(xk), activations.gelu(xz))
    assert_allclose_keras_zero(
        keras.activations.gelu(xk, approximate=True),
        activations.gelu(xz, approximate=True),
    )


def test_activation_glu() -> None:
    """Verify ``glu`` parity with ``keras.activations.glu``."""
    xk, xz = get_x_glu()
    assert_allclose_keras_zero(keras.activations.glu(xk), activations.glu(xz))
    assert_allclose_keras_zero(keras.activations.glu(xk, axis=1), activations.glu(xz, axis=1))


def test_activation_hard_shrink() -> None:
    """Verify ``hard_shrink`` parity with ``keras.activations.hard_shrink``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.hard_shrink(xk), activations.hard_shrink(xz))
    assert_allclose_keras_zero(
        keras.activations.hard_shrink(xk, threshold=0.7),
        activations.hard_shrink(xz, threshold=0.7),
    )


def test_activation_hard_sigmoid() -> None:
    """Verify ``hard_sigmoid`` parity with ``keras.activations.hard_sigmoid``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.hard_sigmoid(xk), activations.hard_sigmoid(xz))


def test_activation_hard_silu() -> None:
    """Verify ``hard_silu`` parity with ``keras.activations.hard_silu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.hard_silu(xk), activations.hard_silu(xz))


def test_activation_hard_swish() -> None:
    """Verify ``hard_swish`` parity with ``keras.activations.hard_swish``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.hard_swish(xk), activations.hard_swish(xz))


def test_activation_hard_tanh() -> None:
    """Verify ``hard_tanh`` parity with ``keras.activations.hard_tanh``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.hard_tanh(xk), activations.hard_tanh(xz))


def test_activation_leaky_relu() -> None:
    """Verify ``leaky_relu`` parity with ``keras.activations.leaky_relu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.leaky_relu(xk), activations.leaky_relu(xz))
    assert_allclose_keras_zero(
        keras.activations.leaky_relu(xk, negative_slope=0.3),
        activations.leaky_relu(xz, negative_slope=0.3),
    )


def test_activation_linear() -> None:
    """Verify ``linear`` parity with ``keras.activations.linear``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.linear(xk), activations.linear(xz))


def test_activation_log_sigmoid() -> None:
    """Verify ``log_sigmoid`` parity with ``keras.activations.log_sigmoid``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.log_sigmoid(xk), activations.log_sigmoid(xz))


def test_activation_log_softmax() -> None:
    """Verify ``log_softmax`` parity with ``keras.activations.log_softmax``."""
    xk, xz = get_x_glu()
    assert_allclose_keras_zero(keras.activations.log_softmax(xk), activations.log_softmax(xz))
    assert_allclose_keras_zero(
        keras.activations.log_softmax(xk, axis=0), activations.log_softmax(xz, axis=0)
    )


def test_activation_mish() -> None:
    """Verify ``mish`` parity with ``keras.activations.mish``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.mish(xk), activations.mish(xz))


def test_activation_relu() -> None:
    """Verify ``relu`` parity with ``keras.activations.relu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.relu(xk), activations.relu(xz))
    assert_allclose_keras_zero(
        keras.activations.relu(xk, negative_slope=0.1),
        activations.relu(xz, negative_slope=0.1),
    )
    assert_allclose_keras_zero(
        keras.activations.relu(xk, max_value=1.0), activations.relu(xz, max_value=1.0)
    )
    assert_allclose_keras_zero(
        keras.activations.relu(xk, threshold=0.5), activations.relu(xz, threshold=0.5)
    )


def test_activation_relu6() -> None:
    """Verify ``relu6`` parity with ``keras.activations.relu6``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.relu6(xk), activations.relu6(xz))


def test_activation_selu() -> None:
    """Verify ``selu`` parity with ``keras.activations.selu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.selu(xk), activations.selu(xz))


def test_activation_sigmoid() -> None:
    """Verify ``sigmoid`` parity with ``keras.activations.sigmoid``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.sigmoid(xk), activations.sigmoid(xz))


def test_activation_silu() -> None:
    """Verify ``silu`` parity with ``keras.activations.silu``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.silu(xk), activations.silu(xz))


def test_activation_soft_shrink() -> None:
    """Verify ``soft_shrink`` parity with ``keras.activations.soft_shrink``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.soft_shrink(xk), activations.soft_shrink(xz))
    assert_allclose_keras_zero(
        keras.activations.soft_shrink(xk, threshold=0.2),
        activations.soft_shrink(xz, threshold=0.2),
    )


def test_activation_softmax() -> None:
    """Verify ``softmax`` parity with ``keras.activations.softmax``."""
    xk, xz = get_x_glu()
    assert_allclose_keras_zero(keras.activations.softmax(xk), activations.softmax(xz))
    assert_allclose_keras_zero(
        keras.activations.softmax(xk, axis=0), activations.softmax(xz, axis=0)
    )


def test_activation_softplus() -> None:
    """Verify ``softplus`` parity with ``keras.activations.softplus``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.softplus(xk), activations.softplus(xz))


def test_activation_softsign() -> None:
    """Verify ``softsign`` parity with ``keras.activations.softsign``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.softsign(xk), activations.softsign(xz))


def test_activation_sparse_plus() -> None:
    """Verify ``sparse_plus`` parity with ``keras.activations.sparse_plus``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.sparse_plus(xk), activations.sparse_plus(xz))


def test_activation_sparse_sigmoid() -> None:
    """Verify ``sparse_sigmoid`` parity with ``keras.activations.sparse_sigmoid``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.sparse_sigmoid(xk), activations.sparse_sigmoid(xz))


def test_activation_sparsemax() -> None:
    """Verify ``sparsemax`` parity with ``keras.activations.sparsemax``."""
    xk, xz = get_x_glu()
    assert_allclose_keras_zero(keras.activations.sparsemax(xk), activations.sparsemax(xz))
    assert_allclose_keras_zero(
        keras.activations.sparsemax(xk, axis=0), activations.sparsemax(xz, axis=0)
    )


def test_activation_squareplus() -> None:
    """Verify ``squareplus`` parity with ``keras.activations.squareplus``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.squareplus(xk), activations.squareplus(xz))
    assert_allclose_keras_zero(
        keras.activations.squareplus(xk, b=3), activations.squareplus(xz, b=3)
    )


def test_activation_swish() -> None:
    """Verify ``swish`` parity with ``keras.activations.swish``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.swish(xk), activations.swish(xz))


def test_activation_tanh() -> None:
    """Verify ``tanh`` parity with ``keras.activations.tanh``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.tanh(xk), activations.tanh(xz))


def test_activation_tanh_shrink() -> None:
    """Verify ``tanh_shrink`` parity with ``keras.activations.tanh_shrink``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(keras.activations.tanh_shrink(xk), activations.tanh_shrink(xz))


def test_activation_threshold() -> None:
    """Verify ``threshold`` parity with ``keras.activations.threshold``."""
    xk, xz = get_x()
    assert_allclose_keras_zero(
        keras.activations.threshold(xk, threshold=0.5, default_value=-1.0),
        activations.threshold(xz, threshold=0.5, default_value=-1.0),
    )
