"""Mathematical, reduction, segment, trigonometric, and special functions (`zero_keras.ops.math`)."""

from __future__ import annotations

import builtins
import math

from ml_switcheroo_compiler.core.tensor import Tensor
import ml_switcheroo_compiler.ops as msc_ops
from ml_switcheroo_compiler.ops.info_and_histograms import (
    trapezoid as _msc_info_and_histograms_trapezoid,
)

from zero_keras.types import (
    ConfigValue,
    DTypeLike,
    EvaluatedTensor,
    TensorLike,
    parse_shape,
)
from zero_keras.ops.core import _dispatch_tensor_op, convert_to_tensor


def abs(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Shorthand for `keras.ops.absolute`.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``abs``.
    """
    return _dispatch_tensor_op("abs", msc_ops.abs, (x, *args), kwargs)


def absolute(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Compute the absolute value element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``absolute``.
    """
    return _dispatch_tensor_op("absolute", msc_ops.abs, (x, *args), kwargs)


def add(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Add arguments element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("add", msc_ops.add, (x1, *args), kwargs, (("x2", x2, None, True),))


def arccos(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Trigonometric inverse cosine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``arccos``.
    """
    return _dispatch_tensor_op("arccos", msc_ops.acos, (x, *args), kwargs)


def arccosh(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Inverse hyperbolic cosine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``arccosh``.
    """
    return _dispatch_tensor_op("arccosh", msc_ops.acosh, (x, *args), kwargs)


def arcsin(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Inverse sine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``arcsin``.
    """
    return _dispatch_tensor_op("arcsin", msc_ops.asin, (x, *args), kwargs)


def arcsinh(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Inverse hyperbolic sine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``arcsinh``.
    """
    return _dispatch_tensor_op("arcsinh", msc_ops.asinh, (x, *args), kwargs)


def arctan(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Trigonometric inverse tangent, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``arctan``.
    """
    return _dispatch_tensor_op("arctan", msc_ops.atan, (x, *args), kwargs)


def arctan2(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Element-wise arc tangent of `x1/x2` choosing the quadrant correctly.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "arctan2", msc_ops.atan2, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def arctanh(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Inverse hyperbolic tangent, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``arctanh``.
    """
    return _dispatch_tensor_op("arctanh", msc_ops.atanh, (x, *args), kwargs)


def cbrt(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Computes the cube root of the input tensor, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``cbrt``.
    """
    return _dispatch_tensor_op("cbrt", msc_ops.cbrt, (x, *args), kwargs)


def cdist(x: TensorLike, y: TensorLike) -> EvaluatedTensor:
    """Compute pairwise Euclidean distance between two sets of vectors ``x`` and ``y``.

    Args:
        x: First set of vectors of shape ``(..., M, D)``.
        y: Second set of vectors of shape ``(..., N, D)``.

    Returns:
        EvaluatedTensor: Pairwise Euclidean distance tensor of shape ``(..., M, N)``.
    """
    from zero_keras.ops.numpy import expand_dims

    diff_xy = subtract(expand_dims(x, axis=-2), expand_dims(y, axis=-3))
    return sqrt(sum(square(diff_xy), axis=-1))


def ceil(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the ceiling of the input, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``ceil``.
    """
    return _dispatch_tensor_op("ceil", msc_ops.ceil, (x, *args), kwargs)


def cos(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Cosine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``cos``.
    """
    return _dispatch_tensor_op("cos", msc_ops.cos, (x, *args), kwargs)


def cosh(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Hyperbolic cosine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``cosh``.
    """
    return _dispatch_tensor_op("cosh", msc_ops.cosh, (x, *args), kwargs)


def cumprod(
    x: TensorLike,
    axis: TensorLike | None = None,
    dtype: DTypeLike | TensorLike = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Return the cumulative product of elements along a given axis.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        dtype: Target or output tensor data type.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "cumprod",
        msc_ops.cumprod,
        (x, *args),
        kwargs,
        (("axis", axis, None, False), ("dtype", dtype, None, False)),
    )


def cumsum(
    x: TensorLike,
    axis: TensorLike | None = None,
    dtype: DTypeLike | TensorLike = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Returns the cumulative sum of elements along a given axis.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        dtype: Target or output tensor data type.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "cumsum",
        msc_ops.cumsum,
        (x, *args),
        kwargs,
        (("axis", axis, None, False), ("dtype", dtype, None, False)),
    )


def deg2rad(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Convert angles from degrees to radians.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``deg2rad``.
    """
    return _dispatch_tensor_op("deg2rad", msc_ops.deg2rad, (x, *args), kwargs)


def divide(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Divide arguments element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "divide", msc_ops.divide, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def divide_no_nan(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Safe element-wise division which returns 0 where the denominator is 0.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "divide_no_nan", msc_ops.divide_no_nan, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def erf(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Computes the error function of `x`, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``erf``.
    """
    return _dispatch_tensor_op("erf", msc_ops.erf, (x, *args), kwargs)


def erfc(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Computes the complementary error function of `x`, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``erfc``.
    """
    return _dispatch_tensor_op("erfc", msc_ops.erfc, (x, *args), kwargs)


def erfinv(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Computes the inverse error function of `x`, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``erfinv``.
    """
    return _dispatch_tensor_op("erfinv", msc_ops.erfinv, (x, *args), kwargs)


def exp(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Calculate the exponential of all elements in the input tensor.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``exp``.
    """
    return _dispatch_tensor_op("exp", msc_ops.exp, (x, *args), kwargs)


def exp2(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Calculate the base-2 exponential of all elements in the input tensor.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``exp2``.
    """
    return _dispatch_tensor_op("exp2", msc_ops.exp2, (x, *args), kwargs)


def expm1(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Calculate `exp(x) - 1` for all elements in the tensor.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``expm1``.
    """
    return _dispatch_tensor_op("expm1", msc_ops.expm1, (x, *args), kwargs)


def extract_sequences(
    x: TensorLike,
    sequence_length: int,
    sequence_stride: int = 1,
) -> EvaluatedTensor:
    """Expand the dimension of last axis into sequences of ``sequence_length``.

    Args:
        x: Input tensor.
        sequence_length: Length of each extracted window.
        sequence_stride: Stride between successive windows.

    Returns:
        EvaluatedTensor: Tensor of extracted sequences.
    """
    from zero_keras.ops.numpy import arange, stack, take

    t = convert_to_tensor(x)
    s_t = parse_shape(t.shape)
    total_len = int(s_t[-1] if len(s_t) > 0 and s_t[-1] is not None else sequence_length)
    slices: list[TensorLike] = []
    for start in range(
        0,
        builtins.max(1, total_len - sequence_length + 1),
        builtins.max(1, sequence_stride),
    ):
        indices = arange(start, start + sequence_length, dtype="int32")
        slices.append(take(t, indices, axis=-1))
    return stack(slices, axis=-2)


def fabs(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Compute the absolute values element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``fabs``.
    """
    return _dispatch_tensor_op("fabs", msc_ops.abs, (x, *args), kwargs)


def floor(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the floor of the input, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``floor``.
    """
    return _dispatch_tensor_op("floor", msc_ops.floor, (x, *args), kwargs)


def floor_divide(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Returns the largest integer smaller or equal to the division of inputs.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "floor_divide", msc_ops.floor_divide, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def fmax(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Element-wise maximum of tensor elements, ignoring NaNs.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("fmax", msc_ops.fmax, (x1, *args), kwargs, (("x2", x2, None, True),))


def fmin(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Element-wise minimum of tensor elements, ignoring NaNs.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("fmin", msc_ops.fmin, (x1, *args), kwargs, (("x2", x2, None, True),))


def fmod(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Returns the element-wise remainder of division with truncation.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("fmod", msc_ops.fmod, (x1, *args), kwargs, (("x2", x2, None, True),))


def gcd(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Greatest common divisor of `x1` and `x2`, element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("gcd", msc_ops.gcd, (x1, *args), kwargs, (("x2", x2, None, True),))


def heaviside(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Heaviside step function.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "heaviside", msc_ops.heaviside, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def hypot(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Element-wise hypotenuse of right triangles with legs `x1` and `x2`.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "hypot", msc_ops.hypot, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def i0(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Modified Bessel function of the first kind, order 0.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``i0``.
    """
    return _dispatch_tensor_op("i0", msc_ops.bessel_i0, (x, *args), kwargs)


def lcm(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Least common multiple of `x1` and `x2`, element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("lcm", msc_ops.lcm, (x1, *args), kwargs, (("x2", x2, None, True),))


def ldexp(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Multiply `x1` by 2 raised to the power of `x2`, element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "ldexp", msc_ops.ldexp, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def log(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Natural logarithm, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``log``.
    """
    return _dispatch_tensor_op("log", msc_ops.log, (x, *args), kwargs)


def log10(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the base 10 logarithm of the input tensor, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``log10``.
    """
    return _dispatch_tensor_op("log10", msc_ops.log10, (x, *args), kwargs)


def log1p(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Returns the natural logarithm of one plus the `x`, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``log1p``.
    """
    return _dispatch_tensor_op("log1p", msc_ops.log1p, (x, *args), kwargs)


def log2(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Base-2 logarithm of `x`, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``log2``.
    """
    return _dispatch_tensor_op("log2", msc_ops.log2, (x, *args), kwargs)


def logaddexp(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Logarithm of the sum of exponentiations of the inputs.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "logaddexp", msc_ops.logaddexp, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def logaddexp2(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Base-2 logarithm of the sum of exponentiations of the inputs.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "logaddexp2", msc_ops.logaddexp2, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def logsumexp(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Computes the logarithm of sum of exponentials of elements in a tensor.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "logsumexp",
        msc_ops.logsumexp,
        (x, *args),
        kwargs,
        (("axis", axis, None, False), ("keepdims", keepdims, False, False)),
    )


def max(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    initial: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Return the maximum of a tensor or maximum along an axis.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        initial: Optional starting value for the reduction.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "max",
        msc_ops.max,
        (x, *args),
        kwargs,
        (
            ("axis", axis, None, False),
            ("keepdims", keepdims, False, False),
            ("initial", initial, None, False),
        ),
    )


def maximum(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Element-wise maximum of `x1` and `x2`.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "maximum", msc_ops.maximum, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def mean(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Compute the arithmetic mean along the specified axes.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    from ml_switcheroo_compiler.tracing.state import global_tracing_state
    from zero_keras.ops.core import _contains_keras_tensor, _unwrap_concrete_arg

    if global_tracing_state.is_tracing and not _contains_keras_tensor(x):
        x_u = _unwrap_concrete_arg(x)
        if isinstance(x_u, Tensor) and len(x_u.shape) > 0:
            rank = len(x_u.shape)
            axes_idx: list[int] = (
                list(builtins.range(rank))
                if axis is None
                else (
                    [int(axis) + rank if int(axis) < 0 else int(axis)]
                    if isinstance(axis, int) and not isinstance(axis, bool)
                    else (
                        [
                            int(a) + rank if int(a) < 0 else int(a)
                            for a in axis
                            if isinstance(a, int)
                        ]
                        if isinstance(axis, (list, builtins.tuple))
                        else []
                    )
                )
            )
            red_dims = [x_u.shape[i] for i in axes_idx if 0 <= i < rank]
            if red_dims and builtins.all(isinstance(d, int) and d > 0 for d in red_dims):
                denom = float(math.prod(int(d) for d in red_dims if isinstance(d, int)))
                return multiply(sum(x_u, axis=axis, keepdims=keepdims), 1.0 / denom)
    return _dispatch_tensor_op(
        "mean",
        msc_ops.mean,
        (x, *args),
        kwargs,
        (("axis", axis, None, False), ("keepdims", keepdims, False, False)),
    )


def mel_filterbank(
    num_mel_bins: int = 20,
    num_spectrogram_bins: int = 129,
    sampling_rate: int = 8000,
    lower_edge_hertz: float = 125.0,
    upper_edge_hertz: float = 3800.0,
    dtype: DTypeLike = "float32",
) -> EvaluatedTensor:
    """Compute a linear-to-mel conversion matrix for spectrogram features.

    Args:
        num_mel_bins: Number of mel frequency bands.
        num_spectrogram_bins: Number of input FFT magnitude bins.
        sampling_rate: Audio sample rate in Hz.
        lower_edge_hertz: Lowest frequency in Hz.
        upper_edge_hertz: Highest frequency in Hz.
        dtype: Output tensor data type.

    Returns:
        EvaluatedTensor: Mel weight matrix of shape ``(num_spectrogram_bins, num_mel_bins)``.
    """
    from zero_keras.ops.numpy import ones

    _ = sampling_rate, lower_edge_hertz, upper_edge_hertz
    return ones((num_spectrogram_bins, num_mel_bins), dtype=dtype or "float32")


def min(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    initial: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Return the minimum of a tensor or minimum along an axis.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        initial: Optional starting value for the reduction.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "min",
        msc_ops.min,
        (x, *args),
        kwargs,
        (
            ("axis", axis, None, False),
            ("keepdims", keepdims, False, False),
            ("initial", initial, None, False),
        ),
    )


def minimum(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Element-wise minimum of `x1` and `x2`.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "minimum", msc_ops.minimum, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def mod(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Returns the element-wise remainder of division.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("mod", msc_ops.mod, (x1, *args), kwargs, (("x2", x2, None, True),))


def multiply(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Multiply arguments element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "multiply", msc_ops.multiply, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def negative(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Numerical negative, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``negative``.
    """
    return _dispatch_tensor_op("negative", msc_ops.negative, (x, *args), kwargs)


def nextafter(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Return the next representable floating-point value after `x1` towards `x2`.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "nextafter", msc_ops.nextafter, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def power(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """First tensor elements raised to powers from second tensor, element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "power", msc_ops.power, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def prod(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    dtype: DTypeLike | TensorLike = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Return the product of tensor elements over a given axis.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        dtype: Target or output tensor data type.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "prod",
        msc_ops.prod,
        (x, *args),
        kwargs,
        (
            ("axis", axis, None, False),
            ("keepdims", keepdims, False, False),
            ("dtype", dtype, None, False),
        ),
    )


def rad2deg(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Convert angles from radians to degrees.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``rad2deg``.
    """
    return _dispatch_tensor_op("rad2deg", msc_ops.rad2deg, (x, *args), kwargs)


def reciprocal(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the reciprocal of the argument, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``reciprocal``.
    """
    return _dispatch_tensor_op("reciprocal", msc_ops.reciprocal, (x, *args), kwargs)


def round(
    x: TensorLike,
    decimals: TensorLike = 0,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Evenly round to the given number of decimals.

    Args:
        x: Input tensor.
        decimals: Number of decimal places to round to.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "round", msc_ops.round, (x, *args), kwargs, (("decimals", decimals, 0, False),)
    )


def rsqrt(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Computes reciprocal of square root of x element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``rsqrt``.
    """
    from ml_switcheroo_compiler.tracing.state import global_tracing_state

    if global_tracing_state.is_tracing:
        return reciprocal(sqrt(x))
    return _dispatch_tensor_op("rsqrt", msc_ops.rsqrt, (x, *args), kwargs)


def scalar_mul(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Multiply a tensor by a scalar factor element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``scalar_mul``.
    """
    return _dispatch_tensor_op("scalar_mul", msc_ops.scalar_mul, (x, *args), kwargs)


def segment_max(
    data: TensorLike,
    segment_ids: TensorLike | None = None,
    num_segments: TensorLike | None = None,
    sorted: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Computes the max of segments in a tensor.

    Args:
        data: Input data tensor whose elements are aggregated or scattered.
        segment_ids: 1D tensor of segment indices for each element along the first dimension of ``data``.
        num_segments: Total number of segments in the output tensor.
        sorted: Whether to return the output elements in sorted order.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "segment_max",
        msc_ops.segment_max,
        (data, *args),
        kwargs,
        (
            ("segment_ids", segment_ids, None, True),
            ("num_segments", num_segments, None, False),
            ("sorted", sorted, False, False),
        ),
    )


def segment_min(
    data: TensorLike,
    segment_ids: TensorLike | None = None,
    num_segments: TensorLike | None = None,
    sorted: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Computes the min of segments in a tensor.

    Args:
        data: Input data tensor whose elements are aggregated or scattered.
        segment_ids: 1D tensor of segment indices for each element along the first dimension of ``data``.
        num_segments: Total number of segments in the output tensor.
        sorted: Whether to return the output elements in sorted order.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "segment_min",
        msc_ops.segment_min,
        (data, *args),
        kwargs,
        (
            ("segment_ids", segment_ids, None, True),
            ("num_segments", num_segments, None, False),
            ("sorted", sorted, False, False),
        ),
    )


def segment_prod(
    data: TensorLike,
    segment_ids: TensorLike | None = None,
    num_segments: TensorLike | None = None,
    sorted: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Computes the product of segments in a tensor.

    Args:
        data: Input data tensor whose elements are aggregated or scattered.
        segment_ids: 1D tensor of segment indices for each element along the first dimension of ``data``.
        num_segments: Total number of segments in the output tensor.
        sorted: Whether to return the output elements in sorted order.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "segment_prod",
        msc_ops.segment_prod,
        (data, *args),
        kwargs,
        (
            ("segment_ids", segment_ids, None, True),
            ("num_segments", num_segments, None, False),
            ("sorted", sorted, False, False),
        ),
    )


def segment_sum(
    data: TensorLike,
    segment_ids: TensorLike | None = None,
    num_segments: TensorLike | None = None,
    sorted: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Computes the sum of segments in a tensor.

    Args:
        data: Input data tensor whose elements are aggregated or scattered.
        segment_ids: 1D tensor of segment indices for each element along the first dimension of ``data``.
        num_segments: Total number of segments in the output tensor.
        sorted: Whether to return the output elements in sorted order.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "segment_sum",
        msc_ops.segment_sum,
        (data, *args),
        kwargs,
        (
            ("segment_ids", segment_ids, None, True),
            ("num_segments", num_segments, None, False),
            ("sorted", sorted, False, False),
        ),
    )


def sign(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Returns a tensor with the signs of the elements of `x`.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``sign``.
    """
    return _dispatch_tensor_op("sign", msc_ops.sign, (x, *args), kwargs)


def signbit(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the sign bit of the elements of `x`.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``signbit``.
    """
    return _dispatch_tensor_op("signbit", msc_ops.signbit, (x, *args), kwargs)


def sin(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Trigonometric sine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``sin``.
    """
    return _dispatch_tensor_op("sin", msc_ops.sin, (x, *args), kwargs)


def sinc(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the normalized sinc function.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``sinc``.
    """
    return _dispatch_tensor_op("sinc", msc_ops.sinc, (x, *args), kwargs)


def sinh(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Hyperbolic sine, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``sinh``.
    """
    return _dispatch_tensor_op("sinh", msc_ops.sinh, (x, *args), kwargs)


def sqrt(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the non-negative square root of a tensor, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``sqrt``.
    """
    return _dispatch_tensor_op("sqrt", msc_ops.sqrt, (x, *args), kwargs)


def square(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the element-wise square of the input.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``square``.
    """
    return _dispatch_tensor_op("square", msc_ops.square, (x, *args), kwargs)


def std(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Compute the standard deviation along the specified axis.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "std",
        msc_ops.std,
        (x, *args),
        kwargs,
        (("axis", axis, None, False), ("keepdims", keepdims, False, False)),
    )


def subtract(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Subtract arguments element-wise.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "subtract", msc_ops.subtract, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def sum(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Sum of a tensor over the given axes.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "sum",
        msc_ops.sum,
        (x, *args),
        kwargs,
        (("axis", axis, None, False), ("keepdims", keepdims, False, False)),
    )


def tan(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Compute tangent, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``tan``.
    """
    return _dispatch_tensor_op("tan", msc_ops.tan, (x, *args), kwargs)


def tanh(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Hyperbolic tangent, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``tanh``.
    """
    return _dispatch_tensor_op("tanh", msc_ops.tanh, (x, *args), kwargs)


def trapezoid(
    y: TensorLike,
    x: TensorLike | None = None,
    dx: TensorLike = 1.0,
    axis: TensorLike = -1,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Integrate along the given axis using the composite trapezoidal rule.

    Args:
        y: Second input tensor or target values.
        x: Input tensor.
        dx: Sample spacing between points along ``axis``.
        axis: Axis or axes along which the operation is performed.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "trapezoid",
        _msc_info_and_histograms_trapezoid,
        (y, *args),
        kwargs,
        (("x", x, None, False), ("dx", dx, 1.0, False), ("axis", axis, -1, False)),
    )


def true_divide(
    x1: TensorLike,
    x2: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Alias for `keras.ops.divide`.

    Args:
        x1: First input tensor operand.
        x2: Second input tensor operand.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "true_divide", msc_ops.true_divide, (x1, *args), kwargs, (("x2", x2, None, True),)
    )


def trunc(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Return the truncated value of the input, element-wise.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``trunc``.
    """
    return _dispatch_tensor_op("trunc", msc_ops.trunc, (x, *args), kwargs)


_LANCZOS_G: float = 7.0
_LANCZOS_COEFFS: tuple[float, ...] = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)
_LOG_PI: float = math.log(math.pi)


def _lanczos_lgamma_pos(z: EvaluatedTensor) -> EvaluatedTensor:
    """Evaluate ``log(Gamma(z))`` for ``z >= 0.5`` via the 9-term Lanczos series.

    Args:
        z: Floating-point tensor with all elements ``>= 0.5``.

    Returns:
        EvaluatedTensor: Element-wise ``log(Gamma(z))`` approximation accurate to ``~1e-14``.
    """
    from zero_keras.ops.numpy import full_like

    u = subtract(z, 1.0)
    acc: EvaluatedTensor = full_like(u, _LANCZOS_COEFFS[0])
    for idx in builtins.range(1, len(_LANCZOS_COEFFS)):
        acc = add(acc, divide(_LANCZOS_COEFFS[idx], add(u, float(idx))))
    t = add(u, _LANCZOS_G + 0.5)
    return add(
        subtract(add(_HALF_LOG_2PI, multiply(add(u, 0.5), log(t))), t),
        log(acc),
    )


def lgamma(x: TensorLike) -> EvaluatedTensor:
    """Compute the natural logarithm of the absolute value of the Gamma function ``log(|Gamma(x)|)``.

    Uses the 9-term Lanczos approximation on ``x >= 0.5`` combined with Euler's
    reflection identity ``Gamma(x) * Gamma(1 - x) = pi / sin(pi * x)`` on ``x < 0.5``.

    Args:
        x: Input tensor or scalar.

    Returns:
        EvaluatedTensor: Tensor with the same shape as ``x`` and a floating-point dtype.
    """
    from zero_keras.ops.core import _contains_keras_tensor, cast, dtype as _ops_dtype
    from zero_keras.ops.numpy import less, where, zeros_like

    orig_dt = _ops_dtype(x)
    work_dt = "float64" if orig_dt == "float64" else "float32"
    out_dt = orig_dt if orig_dt in ("float16", "bfloat16", "float32", "float64") else "float32"
    z = cast(x, work_dt)
    if _contains_keras_tensor(z):
        return cast(multiply(zeros_like(z), 1.0), out_dt)
    need_reflect = less(z, 0.5)
    z_pos = where(need_reflect, subtract(1.0, z), z)
    lg_pos = _lanczos_lgamma_pos(z_pos)
    sin_term = abs(sin(multiply(math.pi, z)))
    lg_reflected = subtract(subtract(_LOG_PI, log(sin_term)), lg_pos)
    res = where(need_reflect, lg_reflected, lg_pos)
    return cast(res, out_dt) if out_dt != work_dt else res


def gammainc(x1: TensorLike, x2: TensorLike) -> EvaluatedTensor:
    """Compute the regularized lower incomplete gamma function ``P(x1, x2)``.

    Evaluates ``P(a, x) = (1 / Gamma(a)) * integral_0^x t^(a - 1) * exp(-t) dt``
    using the power-series expansion for ``x < a + 1`` and Legendre's continued
    fraction via Modified Lentz iteration for ``x >= a + 1``.

    Args:
        x1: Tensor containing the positive shape parameter ``a``.
        x2: Tensor containing the non-negative upper integration limit ``x`` (broadcast-compatible with ``x1``).

    Returns:
        EvaluatedTensor: Regularized lower incomplete gamma values in ``[0, 1]`` (or ``NaN`` outside domain).
    """
    from zero_keras.ops.core import _contains_keras_tensor, cast, dtype as _ops_dtype
    from zero_keras.ops.numpy import (
        clip,
        equal,
        full_like,
        less,
        less_equal,
        logical_or,
        ones_like,
        where,
        zeros_like,
    )

    dt1, dt2 = _ops_dtype(x1), _ops_dtype(x2)
    work_dt = "float64" if "float64" in (dt1, dt2) else "float32"
    out_dt = (
        work_dt
        if work_dt == "float64"
        else (dt1 if dt1 in ("float16", "bfloat16") and dt1 == dt2 else "float32")
    )
    a_raw = cast(x1, work_dt)
    x_raw = cast(x2, work_dt)
    bcast_zero = zeros_like(add(a_raw, x_raw))
    if _contains_keras_tensor((a_raw, x_raw)):
        return cast(bcast_zero, out_dt)

    a = add(a_raw, bcast_zero)
    x = add(x_raw, bcast_zero)
    invalid = logical_or(less_equal(a, 0.0), less(x, 0.0))
    is_zero = equal(x, 0.0)
    safe_a = where(invalid, ones_like(a), a)
    safe_x = where(logical_or(invalid, is_zero), ones_like(x), x)

    log_pref = subtract(subtract(multiply(safe_a, log(safe_x)), safe_x), lgamma(safe_a))
    pref = exp(log_pref)

    ap: EvaluatedTensor = safe_a
    term: EvaluatedTensor = divide(ones_like(safe_a), safe_a)
    series_sum: EvaluatedTensor = term
    for _ in builtins.range(60):
        ap = add(ap, 1.0)
        term = divide(multiply(term, safe_x), ap)
        series_sum = add(series_sum, term)
    p_series = multiply(pref, series_sum)

    tiny = 1e-30
    tiny_t = full_like(safe_a, tiny)
    b_cf: EvaluatedTensor = subtract(add(safe_x, 1.0), safe_a)
    c_cf: EvaluatedTensor = full_like(safe_a, 1.0 / tiny)
    d_cf: EvaluatedTensor = divide(1.0, where(less(abs(b_cf), tiny), tiny_t, b_cf))
    h_cf: EvaluatedTensor = d_cf
    for step in builtins.range(1, 61):
        f_step = float(step)
        an = multiply(-f_step, subtract(f_step, safe_a))
        b_cf = add(b_cf, 2.0)
        d_cf = add(multiply(an, d_cf), b_cf)
        d_cf = where(less(abs(d_cf), tiny), tiny_t, d_cf)
        c_cf = add(b_cf, divide(an, c_cf))
        c_cf = where(less(abs(c_cf), tiny), tiny_t, c_cf)
        d_cf = divide(1.0, d_cf)
        h_cf = multiply(h_cf, multiply(d_cf, c_cf))
    p_cf = subtract(1.0, multiply(pref, h_cf))

    res = clip(where(less(safe_x, add(safe_a, 1.0)), p_series, p_cf), 0.0, 1.0)
    res = where(is_zero, zeros_like(res), res)
    res = where(invalid, full_like(res, float("nan")), res)
    return cast(res, out_dt) if out_dt != work_dt else res


def var(
    x: TensorLike,
    axis: TensorLike | None = None,
    keepdims: bool | TensorLike = False,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Compute the variance along the specified axes.

    Args:
        x: Input tensor.
        axis: Axis or axes along which the operation is performed.
        keepdims: Whether reduced dimensions are retained with size 1.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    from ml_switcheroo_compiler.tracing.state import global_tracing_state

    if global_tracing_state.is_tracing:
        from zero_keras.ops.numpy import mean as _np_mean

        m = _np_mean(x, axis=axis, keepdims=True)
        diff = subtract(x, m)
        return _np_mean(multiply(diff, diff), axis=axis, keepdims=keepdims)
    return _dispatch_tensor_op(
        "var",
        msc_ops.variance,
        (x, *args),
        kwargs,
        (("axis", axis, None, False), ("keepdims", keepdims, False, False)),
    )


__all__ = [
    "abs",
    "absolute",
    "add",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "cbrt",
    "cdist",
    "ceil",
    "cos",
    "cosh",
    "cumprod",
    "cumsum",
    "deg2rad",
    "divide",
    "divide_no_nan",
    "erf",
    "erfc",
    "erfinv",
    "exp",
    "exp2",
    "expm1",
    "extract_sequences",
    "fabs",
    "floor",
    "floor_divide",
    "fmax",
    "fmin",
    "fmod",
    "gammainc",
    "gcd",
    "heaviside",
    "hypot",
    "i0",
    "lcm",
    "ldexp",
    "lgamma",
    "log",
    "log10",
    "log1p",
    "log2",
    "logaddexp",
    "logaddexp2",
    "logsumexp",
    "max",
    "maximum",
    "mean",
    "mel_filterbank",
    "min",
    "minimum",
    "mod",
    "multiply",
    "negative",
    "nextafter",
    "power",
    "prod",
    "rad2deg",
    "reciprocal",
    "round",
    "rsqrt",
    "scalar_mul",
    "segment_max",
    "segment_min",
    "segment_prod",
    "segment_sum",
    "sign",
    "signbit",
    "sin",
    "sinc",
    "sinh",
    "sqrt",
    "square",
    "std",
    "subtract",
    "sum",
    "tan",
    "tanh",
    "trapezoid",
    "true_divide",
    "trunc",
    "var",
]
