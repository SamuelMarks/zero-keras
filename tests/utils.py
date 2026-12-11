"""Parity assertion and random seed helpers for zero_keras test suites."""

from __future__ import annotations

import keras
from ml_switcheroo_compiler.core.shape import OpValue
import numpy as np

from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import TensorLike


def assert_allclose_keras_zero(
    keras_out: TensorLike | OpValue,
    zero_out: TensorLike | OpValue,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> None:
    """Assert that the output from native Keras and ``zero_keras`` are numerically close.

    Args:
        keras_out: Reference output produced by native ``keras``.
        zero_out: Output produced by ``zero_keras``.
        rtol: Relative numerical tolerance for parity assertions.
        atol: Absolute numerical tolerance for parity assertions.
    """
    keras_np = np.asarray(keras_out)
    zero_np = np.asarray(as_eager_tensor(zero_out).numpy())

    np.testing.assert_allclose(keras_np, zero_np, rtol=rtol, atol=atol)


def set_seed(seed: int = 42) -> None:
    """Set the random seed for reproducible tests across Keras backends and NumPy.

    Args:
        seed: Integer random seed.
    """
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
