"""Pytest configuration and backend fixtures for zero_keras tests."""

from __future__ import annotations

from collections.abc import Sequence
import importlib.util
import math
import os
from typing import Protocol, runtime_checkable

from ml_switcheroo_compiler.backends.eager_registry import numpy_eager_registry
from ml_switcheroo_compiler.core.shape import OpValue
import ml_switcheroo_compiler.ops as msc_ops
import pytest

from zero_keras import ops
from zero_keras.types import (
    ConfigValue,
    DataCarrierProtocol,
    ShapeLike,
    SupportsToNumpy,
    TensorLike,
)

os.environ["KERAS_BACKEND"] = "numpy"

if importlib.util.find_spec("keras") is None:
    collect_ignore_glob: list[str] = ["*_parity.py"]


@runtime_checkable
class SupportsToListProtocol(Protocol):
    """Structural protocol for array-like objects exposing ``tolist()``."""

    def tolist(self) -> TensorLike:
        """Convert array elements into nested Python lists or a scalar value.

        Returns:
            TensorLike: Nested Python list or scalar value.
        """


@runtime_checkable
class ParamsCarrierProtocol(Protocol):
    """Structural protocol for callback containers exposing ``params``."""

    params: dict[str, ConfigValue] | TensorLike


@runtime_checkable
class SupportsBuildProtocol(Protocol):
    """Structural protocol for layers exposing a ``build`` method."""

    def build(self, input_shape: ShapeLike | Sequence[ShapeLike] | None = None) -> None:
        """Create layer state variables for ``input_shape``.

        Args:
            input_shape: Single input shape tuple or sequence of input shape tuples.
        """


@runtime_checkable
class SupportsGetWeightsProtocol(Protocol):
    """Structural protocol for layers exposing ``get_weights()``."""

    def get_weights(self) -> TensorLike:
        """Return a sequence of weight arrays for the layer.

        Returns:
            TensorLike: Sequence of layer weight arrays.
        """


@runtime_checkable
class SupportsSetWeightsProtocol(Protocol):
    """Structural protocol for layers exposing ``set_weights()``."""

    def set_weights(self, weights: TensorLike) -> None:
        """Assign layer weights from ``weights``.

        Args:
            weights: Sequence of weight arrays matching layer variables.
        """


@runtime_checkable
class WeightAttrCarrierProtocol(Protocol):
    """Structural protocol for custom test layers exposing a ``w`` attribute."""

    w: TensorLike


@runtime_checkable
class GetGradientsCarrierProtocol(Protocol):
    """Structural protocol for compiler ops namespaces exposing ``get_gradients``."""

    def get_gradients(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Compute gradients with respect to target variables.

        Args:
            *args: Positional arguments forwarded to gradient computation.
            **kwargs: Keyword options forwarded to gradient computation.

        Returns:
            TensorLike: Computed gradient mapping or sequence.
        """


@runtime_checkable
class HeadDimCarrierProtocol(Protocol):
    """Structural protocol for attention layers exposing ``head_dim``."""

    head_dim: int


@runtime_checkable
class NumHeadsCarrierProtocol(Protocol):
    """Structural protocol for attention layers exposing ``num_heads``."""

    num_heads: int | None


@runtime_checkable
class PrivateNameCarrierProtocol(Protocol):
    """Structural protocol for Keras models or layers exposing ``_name``."""

    _name: str | None


def to_flat_floats(
    x: TensorLike | OpValue | SupportsToListProtocol | SupportsToNumpy | DataCarrierProtocol,
) -> list[float]:
    """Flatten any tensor, array, scalar, or nested sequence into a list of Python floats.

    Args:
        x: Input tensor, scalar, or nested sequence.

    Returns:
        list[float]: Flattened list of float values.
    """
    if isinstance(x, (int, float, bool)):
        return [float(x)]
    if isinstance(x, (list, tuple)):
        out: list[float] = []
        for item in x:
            out.extend(to_flat_floats(item))
        return out
    if isinstance(x, SupportsToListProtocol):
        return to_flat_floats(x.tolist())
    if isinstance(x, SupportsToNumpy):
        return to_flat_floats(x.numpy())
    if isinstance(x, DataCarrierProtocol):
        d_inner = x.data
        if id(d_inner) != id(x):
            return to_flat_floats(d_inner)
    from zero_keras.ops.core import as_eager_tensor

    t: OpValue | SupportsToListProtocol = ops.convert_to_numpy(as_eager_tensor(x))
    if isinstance(t, SupportsToListProtocol):
        return to_flat_floats(t.tolist())
    if isinstance(t, (int, float, bool)):
        return [float(t)]
    return [float(as_eager_tensor(t).item())]


def is_close_zero(
    actual: TensorLike | OpValue,
    expected: TensorLike | OpValue,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> bool:
    """Return whether ``actual`` and ``expected`` are element-wise close within tolerances.

    Args:
        actual: Actual tensor, scalar, or sequence.
        expected: Expected tensor, scalar, or sequence.
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Returns:
        bool: True if all elements are within tolerance.
    """
    flat_a = to_flat_floats(actual)
    flat_b = to_flat_floats(expected)
    if len(flat_a) != len(flat_b):
        if len(flat_a) == 1:
            flat_a = flat_a * len(flat_b)
        elif len(flat_b) == 1:
            flat_b = flat_b * len(flat_a)
        else:
            return False
    for a_val, b_val in zip(flat_a, flat_b):
        if math.isnan(a_val) and math.isnan(b_val):
            continue
        if not math.isclose(a_val, b_val, rel_tol=rtol, abs_tol=atol):
            return False
    return True


def assert_allclose_zero(
    actual: TensorLike | OpValue,
    expected: TensorLike | OpValue,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> None:
    """Assert that ``actual`` and ``expected`` are element-wise close within tolerances.

    Args:
        actual: Actual tensor, scalar, or sequence.
        expected: Expected tensor, scalar, or sequence.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
    """
    assert is_close_zero(actual, expected, rtol=rtol, atol=atol), (
        f"Arrays not close: actual={to_flat_floats(actual)} vs expected={to_flat_floats(expected)}"
    )


def assert_array_equal_zero(
    actual: TensorLike | OpValue,
    expected: TensorLike | OpValue,
) -> None:
    """Assert that ``actual`` and ``expected`` have identical element values.

    Args:
        actual: Actual tensor, scalar, or sequence.
        expected: Expected tensor, scalar, or sequence.
    """
    flat_a = to_flat_floats(actual)
    flat_b = to_flat_floats(expected)
    assert flat_a == flat_b, f"Arrays not equal: actual={flat_a} vs expected={flat_b}"


@runtime_checkable
class _RandomNormalNamespaceProtocol(Protocol):
    """Protocol for a random namespace exposing ``normal(size=...)``."""

    def normal(self, size: OpValue = None) -> OpValue:
        """Draw Gaussian samples of shape ``size``.

        Args:
            size: Target shape tuple or integer.

        Returns:
            OpValue: Sampled array.
        """


@runtime_checkable
class _NumpyBackendModProtocol(Protocol):
    """Protocol for NumPy-compatible backend module used by eager registry hooks."""

    random: _RandomNormalNamespaceProtocol

    def concatenate(self, arrays: OpValue, axis: int = 0) -> OpValue:
        """Concatenate ``arrays`` along ``axis``.

        Args:
            arrays: Sequence of arrays to concatenate.
            axis: Concatenation axis.

        Returns:
            OpValue: Concatenated array.
        """


@pytest.fixture(autouse=True)
def fallback_registry_more() -> None:
    """Ensure ``RandomNormal`` and ``StopGradient`` are registered in the eager registry."""

    def _fallback_normal(
        np_mod: OpValue | _NumpyBackendModProtocol,
        *args: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Fallback ``RandomNormal`` eager handler.

        Args:
            np_mod: Backend module reference.
            *args: Positional shape arguments.
            **kwargs: Keyword shape arguments.

        Returns:
            OpValue: Sampled array or ``0.0``.
        """
        if isinstance(np_mod, _NumpyBackendModProtocol):
            return np_mod.random.normal(size=kwargs.get("shape", args[0] if args else (1,)))
        return 0.0

    def _fallback_stop_grad(
        np_mod: OpValue,
        x: OpValue,
        *args: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Fallback ``StopGradient`` identity handler.

        Args:
            np_mod: Backend module reference.
            x: Input array.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            OpValue: Unchanged ``x``.
        """
        _ = np_mod, args, kwargs
        return x

    if "RandomNormal" not in numpy_eager_registry._registry:
        numpy_eager_registry.register("RandomNormal")(_fallback_normal)
    if "StopGradient" not in numpy_eager_registry._registry:
        numpy_eager_registry.register("StopGradient")(_fallback_stop_grad)


@pytest.fixture(autouse=True)
def fallback_registry_concat2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bridge ``dim`` and ``axis`` keyword arguments in ``ml_switcheroo_compiler.ops.concatenate``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """

    def mock_concat_eager(
        np_mod: OpValue | _NumpyBackendModProtocol,
        x: OpValue,
        dim: int | None = None,
        axis: int | None = None,
        *args: OpValue,
        **kwargs: OpValue,
    ) -> OpValue:
        """Concatenate ``x`` along ``dim`` or ``axis`` in the eager registry.

        Args:
            np_mod: Backend module reference.
            x: Sequence of arrays to concatenate.
            dim: Concatenation dimension.
            axis: Concatenation axis.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            OpValue: Concatenated array.
        """
        _ = args, kwargs
        ax = dim if dim is not None else (axis if axis is not None else 0)
        if isinstance(np_mod, _NumpyBackendModProtocol):
            return np_mod.concatenate(x, axis=ax)
        return x

    numpy_eager_registry.register("Concatenate")(mock_concat_eager)

    orig_concat = msc_ops.concatenate

    def mock_concat(
        arrays: Sequence[TensorLike],
        dim: int | None = None,
        axis: int | None = None,
        **kwargs: ConfigValue,
    ) -> OpValue:
        """Concatenate ``arrays`` along ``dim`` or ``axis``.

        Args:
            arrays: Sequence of tensors or arrays.
            dim: Optional dimension argument.
            axis: Optional axis argument.
            **kwargs: Extra keyword arguments.

        Returns:
            OpValue: Concatenated tensor.
        """
        from zero_keras.ops.core import as_eager_tensor

        _ = kwargs
        ax = dim if dim is not None else (axis if axis is not None else 0)
        tensors = [as_eager_tensor(a) for a in arrays]
        return orig_concat(tensors, axis=ax)

    monkeypatch.setattr(msc_ops, "concatenate", mock_concat, raising=False)


@pytest.fixture(autouse=True)
def mock_one_hot_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure ``ml_switcheroo_compiler.ops.one_hot`` supports ``axis`` and ``dtype``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """

    def mock_one_hot(
        indices: TensorLike,
        num_classes: int,
        axis: int = -1,
        dtype: str | None = "float32",
        **kwargs: TensorLike,
    ) -> TensorLike:
        """Compute one-hot encoding for ``indices`` with ``num_classes`` depth.

        Args:
            indices: Integer index tensor or array.
            num_classes: Number of classes (one-hot depth).
            axis: Axis along which one-hot representation is placed.
            dtype: Output data type string.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: One-hot encoded tensor.
        """
        _ = kwargs
        target_dtype = dtype if dtype is not None else "float32"
        idx_t = ops.cast(ops.convert_to_tensor(indices), "int32")
        eye_t = ops.eye(num_classes, dtype=target_dtype)
        res = ops.take(eye_t, idx_t, axis=0)
        if axis != -1:
            res = ops.swapaxes(res, axis, -1)
        return res

    monkeypatch.setattr(msc_ops, "one_hot", mock_one_hot, raising=False)
