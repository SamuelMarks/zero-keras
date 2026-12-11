"""Pure-Python and compiler-backed numerical array utilities (`to_categorical`, `normalize`)."""

from __future__ import annotations

from collections.abc import Sequence

from ml_switcheroo_compiler.core.tensor import Tensor

from zero_keras import ops
from zero_keras.ops.core import as_eager_tensor
from zero_keras.saving.registry import get_object_class_name
from zero_keras.types import (
    DTypeLike,
    SupportsShapeAndDType,
    SupportsToNumpy,
    SymbolicTensorProtocol,
    TensorLike,
    parse_int_shape,
)


def _flatten_int_indices(x: TensorLike) -> list[int]:
    """Recursively flatten a valid numeric or tensor input into integer class indices.

    Args:
        x: Input class vector, nested sequence, or tensor.

    Returns:
        list[int]: Flattened list of integer class indices.

    Raises:
        TypeError: If ``x`` cannot be interpreted as numeric class indices.
    """
    if isinstance(x, bool):
        return [int(x)]
    if isinstance(x, (int, float)):
        return [int(x)]
    if isinstance(x, Sequence) and not isinstance(x, (str, bytes)):
        out: list[int] = []
        for item in x:
            out.extend(_flatten_int_indices(item))
        return out
    if isinstance(
        x,
        (
            Tensor,
            SymbolicTensorProtocol,
            SupportsShapeAndDType,
            SupportsToNumpy,
        ),
    ):
        t = as_eager_tensor(x)
        flat = as_eager_tensor(ops.ravel(t))
        flat_shape = parse_int_shape(flat.shape, dynamic_fallback=0)
        count = flat_shape[0] if len(flat_shape) > 0 else 0
        return [int(float(as_eager_tensor(ops.get_item(flat, i)).item())) for i in range(count)]
    raise TypeError(f"Unsupported input type for to_categorical: {get_object_class_name(x)}")


def to_categorical(
    x: TensorLike,
    num_classes: int | None = None,
    dtype: DTypeLike = "float32",
) -> Tensor:
    """Convert a class vector (integers) to a binary class matrix (one-hot encoding).

    Args:
        x: Array-like or tensor with integer class values from ``0`` to ``num_classes - 1``.
        num_classes: Total number of classes. If ``None``, inferred as ``max(x) + 1``.
        dtype: Data type string or ``DType`` for the output matrix. Defaults to ``"float32"``.

    Returns:
        Tensor: A binary matrix representation of ``x`` with ``num_classes`` trailing columns.

    Raises:
        TypeError: If ``x`` is not a valid tensor, numeric scalar, or sequence of numbers.
        ValueError: If ``num_classes`` cannot be inferred as a positive integer.
    """
    indices = _flatten_int_indices(x)
    t_in = ops.cast(ops.convert_to_tensor(x), "int32")
    resolved_classes = (
        int(num_classes) if num_classes is not None else ((max(indices) + 1) if indices else 1)
    )
    if resolved_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {resolved_classes}.")
    encoded = ops.one_hot(t_in, resolved_classes, dtype=dtype)
    return as_eager_tensor(encoded, dtype=dtype)


def normalize(
    x: TensorLike,
    axis: int = -1,
    order: int = 2,
) -> Tensor:
    """Normalize a tensor or array along ``axis`` using the specified ``L_p`` norm ``order``.

    Args:
        x: Input tensor or array-like structure to normalize.
        axis: Axis along which to compute the norm. Defaults to ``-1``.
        order: Order of the ``L_p`` norm (e.g., ``2`` for Euclidean norm). Defaults to ``2``.

    Returns:
        Tensor: Normalized tensor of the same shape as ``x``.

    Raises:
        ValueError: If ``order <= 0``.
    """
    if order <= 0:
        raise ValueError(f"Norm order must be positive, got {order}.")
    t = ops.cast(ops.convert_to_tensor(x), "float32")
    ord_f = float(order)
    powered = ops.power(ops.abs(t), ord_f)
    summed = ops.sum(powered, axis=axis, keepdims=True)
    lp_norm = ops.power(summed, 1.0 / ord_f)
    safe_norm = ops.where(ops.equal(lp_norm, 0.0), ops.ones_like(lp_norm), lp_norm)
    return as_eager_tensor(ops.divide(t, safe_norm))


__all__ = ["normalize", "to_categorical"]
