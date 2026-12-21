"""Loss functions, ``Loss`` base/subclass hierarchy, and serialization utilities for zero_keras."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar, Union, overload

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_types import Err, parse_non_negative_float, parse_unit_interval_float

from zero_keras import ops
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ConfigDict,
    ConfigValue,
    DTypeLike,
    EvaluatedTensor,
    LossProtocol,
    TensorLike,
    parse_int_shape,
    parse_shape,
)

from .activations import _to_tensor

_LossSelfT = TypeVar("_LossSelfT", bound="Loss")
_LossIdT = TypeVar("_LossIdT")
_LossKwarg = Union[ConfigValue, TensorLike]


def _reduce(
    loss: TensorLike, reduction: str | None, sample_weight: TensorLike | None = None
) -> Tensor:
    """Apply loss reduction and optional sample weighting across batch elements.

    Args:
        loss: Unreduced per-sample loss tensor.
        reduction: Reduction mode (``"none"``, ``None``, ``"sum"``, or ``"sum_over_batch_size"``/``"mean"``).
        sample_weight: Optional per-sample weight tensor.

    Returns:
        Tensor: Reduced scalar or unreduced per-sample loss tensor.
    """
    loss_t = _to_tensor(loss)
    if sample_weight is not None:
        sw_t = _to_tensor(sample_weight)
        loss_t = ops.multiply(loss_t, sw_t)

    if reduction == "none":
        return as_eager_tensor(loss_t)
    if reduction == "sum":
        return as_eager_tensor(ops.sum(loss_t))
    return as_eager_tensor(ops.mean(loss_t))


def mean_squared_error(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the mean squared error between labels and predictions.

    Formula:

    ```python
    loss = mean(square(y_true - y_pred), axis=-1)
    ```

    Example:
    >>> y_true = np.random.randint(0, 2, size=(2, 3))
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.mean_squared_error(y_true, y_pred)

    Args:
        y_true: Ground truth values with shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Mean squared error values with shape = `[batch_size, d0, .. dN-1]`.

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    return ops.mean(ops.square(y_true - y_pred), axis=-1)


def mean_absolute_error(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the mean absolute error between labels and predictions.

    ```python
    loss = mean(abs(y_true - y_pred), axis=-1)
    ```

    Args:
        y_true: Ground truth values with shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Mean absolute error values with shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = np.random.randint(0, 2, size=(2, 3))
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.mean_absolute_error(y_true, y_pred)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    return ops.mean(ops.abs(y_true - y_pred), axis=-1)


def mean_absolute_percentage_error(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the mean absolute percentage error between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = 100 * mean(abs((y_true - y_pred) / y_true), axis=-1)
    ```

    Division by zero is prevented by dividing by `maximum(y_true, epsilon)`
    where `epsilon = keras.backend.epsilon()`
    (default to `1e-7`).

    Args:
        y_true: Ground truth values with shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Mean absolute percentage error values with shape = `[batch_size, d0, ..
        dN-1]`.

    Example:
    >>> y_true = np.random.random(size=(2, 3))
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.mean_absolute_percentage_error(y_true, y_pred)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    diff = ops.abs((y_true - y_pred) / ops.maximum(ops.abs(y_true), 1e-7))
    return 100.0 * ops.mean(diff, axis=-1)


def mean_squared_logarithmic_error(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the mean squared logarithmic error between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = mean(square(log(y_true + 1) - log(y_pred + 1)), axis=-1)
    ```

    Note that `y_pred` and `y_true` cannot be less or equal to 0. Negative
    values and 0 values will be replaced with `keras.backend.epsilon()`
    (default to `1e-7`).

    Args:
        y_true: Ground truth values with shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Mean squared logarithmic error values with shape = `[batch_size, d0, ..
        dN-1]`.

    Example:
    >>> y_true = np.random.randint(0, 2, size=(2, 3))
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.mean_squared_logarithmic_error(y_true, y_pred)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    first_log = ops.log(ops.maximum(y_pred, 0.0) + 1.0)
    second_log = ops.log(ops.maximum(y_true, 0.0) + 1.0)
    return ops.mean(ops.square(first_log - second_log), axis=-1)


def huber(y_true: TensorLike, y_pred: TensorLike, delta: float = 1.0) -> EvaluatedTensor:
    """Computes Huber loss value.

    Formula:
    ```python
    for x in error:
        if abs(x) <= delta:
            loss.append(0.5 * x^2)
        elif abs(x) > delta:
            loss.append(delta * abs(x) - 0.5 * delta^2)

    loss = mean(loss, axis=-1)
    ```
    See: [Huber loss](https://en.wikipedia.org/wiki/Huber_loss).

    Example:
    >>> y_true = [[0, 1], [0, 0]]
    >>> y_pred = [[0.6, 0.4], [0.4, 0.6]]
    >>> loss = keras.losses.huber(y_true, y_pred)
    0.155


    Args:
        y_true: tensor of true targets.
        y_pred: tensor of predicted targets.
        delta: A float, the point where the Huber loss function changes from a
            quadratic to linear. Defaults to `1.0`.

    Returns:
        Tensor with one scalar loss entry per sample.

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    error = y_true - y_pred
    abs_error = ops.abs(error)
    quadratic = ops.minimum(abs_error, delta)
    linear = abs_error - quadratic
    return ops.mean(0.5 * ops.square(quadratic) + delta * linear, axis=-1)


def log_cosh(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Logarithm of the hyperbolic cosine of the prediction error.

    Formula:
    ```python
    loss = mean(log(cosh(y_pred - y_true)), axis=-1)
    ```

    Note that `log(cosh(x))` is approximately equal to `(x ** 2) / 2` for small
    `x` and to `abs(x) - log(2)` for large `x`. This means that 'logcosh' works
    mostly like the mean squared error, but will not be so strongly affected by
    the occasional wildly incorrect prediction.

    Example:
    >>> y_true = [[0., 1.], [0., 0.]]
    >>> y_pred = [[1., 1.], [0., 0.]]
    >>> loss = keras.losses.log_cosh(y_true, y_pred)
    0.108

    Args:
        y_true: Ground truth values with shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Logcosh error values with shape = `[batch_size, d0, .. dN-1]`.

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    x = y_pred - y_true
    return ops.mean(
        x + ops.logaddexp(ops.zeros_like(x), -2.0 * x) - ops.log(ops.full_like(x, 2.0)),
        axis=-1,
    )


def hinge(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the hinge loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = mean(maximum(1 - y_true * y_pred, 0), axis=-1)
    ```

    Args:
        y_true: The ground truth values. `y_true` values are expected to be -1
            or 1. If binary (0 or 1) labels are provided they will be converted
            to -1 or 1 with shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Hinge loss values with shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = np.random.choice([-1, 1], size=(2, 3))
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.hinge(y_true, y_pred)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    return ops.mean(ops.maximum(1.0 - y_true * y_pred, 0.0), axis=-1)


def squared_hinge(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the squared hinge loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = mean(square(maximum(1 - y_true * y_pred, 0)), axis=-1)
    ```

    Args:
        y_true: The ground truth values. `y_true` values are expected to be -1
            or 1. If binary (0 or 1) labels are provided we will convert them
            to -1 or 1 with shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Squared hinge loss values with shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = np.random.choice([-1, 1], size=(2, 3))
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.squared_hinge(y_true, y_pred)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    return ops.mean(ops.square(ops.maximum(1.0 - y_true * y_pred, 0.0)), axis=-1)


def categorical_hinge(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the categorical hinge loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = maximum(neg - pos + 1, 0)
    ```

    where `neg=maximum((1-y_true)*y_pred)` and `pos=sum(y_true*y_pred)`

    Args:
        y_true: The ground truth values. `y_true` values are expected to be
            either `{-1, +1}` or `{0, 1}` (i.e. a one-hot-encoded tensor) with
            shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values with shape = `[batch_size, d0, .. dN]`.

    Returns:
        Categorical hinge loss values with shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = np.random.randint(0, 3, size=(2,))
    >>> y_true = np.eye(np.max(y_true) + 1)[y_true]
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.categorical_hinge(y_true, y_pred)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    pos = ops.sum(y_true * y_pred, axis=-1)
    neg = ops.max((1.0 - y_true) * y_pred, axis=-1)
    return ops.maximum(neg - pos + 1.0, 0.0)


def poisson(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes the Poisson loss between y_true and y_pred.

    Formula:

    ```python
    loss = y_pred - y_true * log(y_pred)
    ```

    Args:
        y_true: Ground truth values. shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values. shape = `[batch_size, d0, .. dN]`.

    Returns:
        Poisson loss values with shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = np.random.randint(0, 2, size=(2, 3))
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.poisson(y_true, y_pred)
    >>> assert loss.shape == (2,)
    >>> y_pred = y_pred + 1e-7
    >>> assert np.allclose(
    ...     loss, np.mean(y_pred - y_true * np.log(y_pred), axis=-1),
    ...     atol=1e-5)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    return ops.mean(y_pred - y_true * ops.log(y_pred + 1e-7), axis=-1)


def kl_divergence(y_true: TensorLike, y_pred: TensorLike) -> EvaluatedTensor:
    """Computes Kullback-Leibler divergence loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = y_true * log(y_true / y_pred)
    ```

    `y_true` and `y_pred` are expected to be probability
    distributions, with values between 0 and 1. They will get
    clipped to the `[0, 1]` range.

    Args:
        y_true: Tensor of true targets.
        y_pred: Tensor of predicted targets.

    Returns:
        KL Divergence loss values with shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = np.random.randint(0, 2, size=(2, 3)).astype(np.float32)
    >>> y_pred = np.random.random(size=(2, 3))
    >>> loss = keras.losses.kl_divergence(y_true, y_pred)
    >>> assert loss.shape == (2,)
    >>> y_true = ops.clip(y_true, 1e-7, 1)
    >>> y_pred = ops.clip(y_pred, 1e-7, 1)
    >>> assert np.array_equal(
    ...     loss, np.sum(y_true * np.log(y_true / y_pred), axis=-1))

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    y_true = ops.maximum(y_true, 1e-7)
    y_pred = ops.maximum(y_pred, 1e-7)
    return ops.sum(y_true * ops.log(y_true / y_pred), axis=-1)


def cosine_similarity(y_true: TensorLike, y_pred: TensorLike, axis: int = -1) -> EvaluatedTensor:
    """Computes the cosine similarity between labels and predictions.

    Formula:
    ```python
    loss = -sum(l2_norm(y_true) * l2_norm(y_pred))
    ```

    Note that it is a number between -1 and 1. When it is a negative number
    between -1 and 0, 0 indicates orthogonality and values closer to -1
    indicate greater similarity. This makes it usable as a loss function in a
    setting where you try to maximize the proximity between predictions and
    targets. If either `y_true` or `y_pred` is a zero vector, cosine
    similarity will be 0 regardless of the proximity between predictions
    and targets.

    Args:
        y_true: Tensor of true targets.
        y_pred: Tensor of predicted targets.
        axis: Axis along which to determine similarity. Defaults to `-1`.

    Returns:
        Cosine similarity tensor.

    Example:
    >>> y_true = [[0., 1.], [1., 1.], [1., 1.]]
    >>> y_pred = [[1., 0.], [1., 1.], [-1., -1.]]
    >>> loss = keras.losses.cosine_similarity(y_true, y_pred, axis=-1)
    [-0., -0.99999994, 0.99999994]

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    y_true_norm = ops.sqrt(ops.maximum(ops.sum(ops.square(y_true), axis=axis), 1e-7))
    y_pred_norm = ops.sqrt(ops.maximum(ops.sum(ops.square(y_pred), axis=axis), 1e-7))
    return -ops.sum(y_true * y_pred, axis=axis) / (y_true_norm * y_pred_norm)


def binary_crossentropy(
    y_true: TensorLike,
    y_pred: TensorLike,
    from_logits: bool = False,
    label_smoothing: float = 0.0,
) -> EvaluatedTensor:
    """Computes the binary crossentropy loss.

    Args:
        y_true: Ground truth values. shape = `[batch_size, d0, .. dN]`.
        y_pred: The predicted values. shape = `[batch_size, d0, .. dN]`.
        from_logits: Whether `y_pred` is expected to be a logits tensor. By
            default, we assume that `y_pred` encodes a probability distribution.
        label_smoothing: Float in `[0, 1]`. If > `0` then smooth the labels by
            squeezing them towards 0.5, that is,
            using `1. - 0.5 * label_smoothing` for the target class
            and `0.5 * label_smoothing` for the non-target class.
        axis: The axis along which the mean is computed. Defaults to `-1`.

    Returns:
        Binary crossentropy loss value. shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = [[0, 1], [0, 0]]
    >>> y_pred = [[0.6, 0.4], [0.4, 0.6]]
    >>> loss = keras.losses.binary_crossentropy(y_true, y_pred)
    >>> assert loss.shape == (2,)
    >>> loss
    array([0.916 , 0.714], dtype=float32)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    if label_smoothing > 0.0:
        y_true = y_true * (1.0 - label_smoothing) + 0.5 * label_smoothing

    if from_logits:
        return ops.mean(
            ops.maximum(y_pred, 0.0)
            - y_pred * y_true
            + ops.logaddexp(ops.zeros_like(y_pred), -ops.abs(y_pred)),
            axis=-1,
        )

    y_pred = ops.clip(y_pred, 1e-7, 1.0 - 1e-7)
    bce = y_true * ops.log(y_pred) + (1.0 - y_true) * ops.log(1.0 - y_pred)
    return -ops.mean(bce, axis=-1)


def categorical_crossentropy(
    y_true: TensorLike,
    y_pred: TensorLike,
    from_logits: bool = False,
    label_smoothing: float = 0.0,
) -> EvaluatedTensor:
    """Computes the categorical crossentropy loss.

    Args:
        y_true: Tensor of one-hot true targets.
        y_pred: Tensor of predicted targets.
        from_logits: Whether `y_pred` is expected to be a logits tensor. By
            default, we assume that `y_pred` encodes a probability distribution.
        label_smoothing: Float in [0, 1]. If > `0` then smooth the labels. For
            example, if `0.1`, use `0.1 / num_classes` for non-target labels
            and `0.9 + 0.1 / num_classes` for target labels.
        axis: Defaults to `-1`. The dimension along which the entropy is
            computed.

    Returns:
        Categorical crossentropy loss value.

    Example:
    >>> y_true = [[0, 1, 0], [0, 0, 1]]
    >>> y_pred = [[0.05, 0.95, 0], [0.1, 0.8, 0.1]]
    >>> loss = keras.losses.categorical_crossentropy(y_true, y_pred)
    >>> assert loss.shape == (2,)
    >>> loss
    array([0.0513, 2.303], dtype=float32)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    if label_smoothing > 0.0:
        num_classes = ops.cast(
            ops.full_like(y_pred, parse_int_shape(y_pred.shape)[-1]), dtype=y_pred.dtype
        )
        y_true = y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)

    if from_logits:
        m = ops.max(y_pred, axis=-1, keepdims=True)
        e = ops.exp(y_pred - m)
        s = ops.sum(e, axis=-1, keepdims=True)
        log_softmax = y_pred - m - ops.log(s)
        return ops.squeeze(-ops.sum(y_true * log_softmax, axis=-1, keepdims=True), axis=-1)

    y_pred = ops.clip(y_pred, 1e-7, 1.0 - 1e-7)
    return ops.squeeze(-ops.sum(y_true * ops.log(y_pred), axis=-1, keepdims=True), axis=-1)


def sparse_categorical_crossentropy(
    y_true: TensorLike,
    y_pred: TensorLike,
    from_logits: bool = False,
    ignore_class: int | None = None,
    axis: int = -1,
    label_smoothing: float = 0.0,
) -> EvaluatedTensor:
    """Computes the sparse categorical crossentropy loss.

    Args:
        y_true: Ground truth integer class values.
        y_pred: Predicted class probabilities or logits.
        from_logits: Whether ``y_pred`` is expected to be a logits tensor.
        ignore_class: Optional integer class ID to be ignored during loss computation.
        axis: Feature dimension along which crossentropy is computed. Defaults to ``-1``.
        label_smoothing: Float in ``[0, 1]`` relaxing target label confidence toward uniform.

    Returns:
        EvaluatedTensor: Sparse categorical crossentropy loss tensor.

    Raises:
        ValueError: If ``label_smoothing`` is outside ``[0.0, 1.0]``.
    """
    smooth_res = parse_unit_interval_float(label_smoothing)
    if isinstance(smooth_res, Err):
        raise ValueError(f"label_smoothing must be between 0 and 1. Got: {label_smoothing}")
    smooth = float(smooth_res.value)

    y_true_t, y_pred_t = _to_tensor(y_true), _to_tensor(y_pred)
    yp_shape = parse_shape(y_pred_t.shape)
    if axis != -1 and len(yp_shape) > 1 and (axis % len(yp_shape)) != (len(yp_shape) - 1):
        y_pred_t = ops.moveaxis(y_pred_t, axis, -1)
        yp_shape = parse_shape(y_pred_t.shape)
    yt_shape = parse_shape(y_true_t.shape)
    if len(yt_shape) == len(yp_shape) and yt_shape[-1] == 1:
        y_true_t = ops.squeeze(y_true_t, axis=-1)
    y_true_raw = ops.cast(y_true_t, dtype="int32")
    if ignore_class is not None:
        valid_mask = ops.not_equal(y_true_raw, _to_tensor(int(ignore_class)))
        safe_y_true = ops.where(valid_mask, y_true_raw, ops.zeros_like(y_true_raw))
    else:
        valid_mask = None
        safe_y_true = y_true_raw
    y_true_int = ops.cast(ops.expand_dims(safe_y_true, -1), dtype="int32")
    if from_logits:
        m = ops.max(y_pred_t, axis=-1, keepdims=True)
        e = ops.exp(y_pred_t - m)
        s = ops.sum(e, axis=-1, keepdims=True)
        log_probs = y_pred_t - m - ops.log(s)
    else:
        clipped = ops.clip(y_pred_t, 1e-7, 1.0 - 1e-7)
        log_probs = ops.log(clipped)

    target_nll = -ops.mean(ops.take_along_axis(log_probs, y_true_int, -1), axis=-1)
    if smooth > 0.0:
        uniform_nll = -ops.mean(log_probs, axis=-1)
        res = (1.0 - smooth) * target_nll + smooth * uniform_nll
    else:
        res = target_nll
    if valid_mask is not None:
        res = ops.multiply(res, ops.cast(valid_mask, dtype=res.dtype))
    return res


def sparse_categorical_focal_crossentropy(
    y_true: TensorLike,
    y_pred: TensorLike,
    alpha: float | Sequence[float] | TensorLike = 0.25,
    gamma: float = 2.0,
    from_logits: bool = False,
    ignore_class: int | None = None,
    axis: int = -1,
) -> EvaluatedTensor:
    """Compute the alpha-balanced sparse categorical focal crossentropy loss.

    Applies focal modulation ``alpha_t * (1 - p_t) ** gamma * (-log(p_t))`` directly
    to integer class targets ``y_true`` without requiring manual one-hot expansion.

    Args:
        y_true: Ground-truth integer class indices of shape ``(...,)`` or ``(..., 1)``.
        y_pred: Predicted class probabilities or logits.
        alpha: Scalar float or per-class float sequence/tensor balancing class weights.
        gamma: Non-negative focusing parameter down-weighting easy examples.
        from_logits: Whether ``y_pred`` contains unnormalized logits.
        ignore_class: Optional integer class ID to exclude from loss calculation.
        axis: Feature axis along which class probabilities/logits lie.

    Returns:
        EvaluatedTensor: Unreduced per-sample sparse categorical focal loss tensor.

    Raises:
        ValueError: If ``gamma`` is negative.
    """
    gamma_res = parse_non_negative_float(gamma)
    if isinstance(gamma_res, Err):
        raise ValueError(f"`gamma` must be a non-negative float, got {gamma!r}.")
    gamma_val = float(gamma_res.value)

    y_true_t, y_pred_t = _to_tensor(y_true), _to_tensor(y_pred)
    yp_shape = parse_shape(y_pred_t.shape)
    if axis != -1 and len(yp_shape) > 1 and (axis % len(yp_shape)) != (len(yp_shape) - 1):
        y_pred_t = ops.moveaxis(y_pred_t, axis, -1)
        yp_shape = parse_shape(y_pred_t.shape)
    yt_shape = parse_shape(y_true_t.shape)
    if len(yt_shape) == len(yp_shape) and yt_shape[-1] == 1:
        y_true_t = ops.squeeze(y_true_t, axis=-1)

    y_true_raw = ops.cast(y_true_t, dtype="int32")
    if ignore_class is not None:
        valid_mask = ops.not_equal(y_true_raw, _to_tensor(int(ignore_class)))
        safe_y_true = ops.where(valid_mask, y_true_raw, ops.zeros_like(y_true_raw))
    else:
        valid_mask = None
        safe_y_true = y_true_raw
    y_true_int = ops.cast(ops.expand_dims(safe_y_true, -1), dtype="int32")

    if from_logits:
        m = ops.max(y_pred_t, axis=-1, keepdims=True)
        e = ops.exp(y_pred_t - m)
        s = ops.sum(e, axis=-1, keepdims=True)
        log_probs = y_pred_t - m - ops.log(s)
        probs = ops.exp(log_probs)
    else:
        probs = ops.clip(y_pred_t, 1e-7, 1.0 - 1e-7)
        log_probs = ops.log(probs)

    p_t = ops.mean(ops.take_along_axis(probs, y_true_int, -1), axis=-1)
    ce = -ops.mean(ops.take_along_axis(log_probs, y_true_int, -1), axis=-1)
    modulating = ops.power(ops.maximum(1.0 - p_t, 0.0), gamma_val)

    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        focal = float(alpha) * modulating * ce
    else:
        alpha_tensor = ops.cast(_to_tensor(alpha), dtype=ce.dtype)
        alpha_t = ops.take(alpha_tensor, safe_y_true, axis=0)
        focal = alpha_t * modulating * ce

    if valid_mask is not None:
        focal = ops.multiply(focal, ops.cast(valid_mask, dtype=focal.dtype))
    return focal


def binary_focal_crossentropy(
    y_true: TensorLike,
    y_pred: TensorLike,
    alpha: float | None = 0.25,
    gamma: float = 2.0,
    from_logits: bool = False,
    label_smoothing: float = 0.0,
) -> EvaluatedTensor:
    """Computes the binary focal crossentropy loss.

    According to [Lin et al., 2018](https://arxiv.org/pdf/1708.02002.pdf), it
    helps to apply a focal factor to down-weight easy examples and focus more on
    hard examples. By default, the focal tensor is computed as follows:

    `focal_factor = (1 - output) ** gamma` for class 1
    `focal_factor = output ** gamma` for class 0
    where `gamma` is a focusing parameter. When `gamma` = 0, there is no focal
    effect on the binary crossentropy loss.

    If `apply_class_balancing == True`, this function also takes into account a
    weight balancing factor for the binary classes 0 and 1 as follows:

    `weight = alpha` for class 1 (`target == 1`)
    `weight = 1 - alpha` for class 0
    where `alpha` is a float in the range of `[0, 1]`.

    Args:
        y_true: Ground truth values, of shape `(batch_size, d0, .. dN)`.
        y_pred: The predicted values, of shape `(batch_size, d0, .. dN)`.
        apply_class_balancing: A bool, whether to apply weight balancing on the
            binary classes 0 and 1.
        alpha: A weight balancing factor for class 1, default is `0.25` as
            mentioned in the reference. The weight for class 0 is `1.0 - alpha`.
        gamma: A focusing parameter, default is `2.0` as mentioned in the
            reference.
        from_logits: Whether `y_pred` is expected to be a logits tensor. By
            default, we assume that `y_pred` encodes a probability distribution.
        label_smoothing: Float in `[0, 1]`. If > `0` then smooth the labels by
            squeezing them towards 0.5, that is,
            using `1. - 0.5 * label_smoothing` for the target class
            and `0.5 * label_smoothing` for the non-target class.
        axis: The axis along which the mean is computed. Defaults to `-1`.

    Returns:
        Binary focal crossentropy loss value
        with shape = `[batch_size, d0, .. dN-1]`.

    Example:
    >>> y_true = [[0, 1], [0, 0]]
    >>> y_pred = [[0.6, 0.4], [0.4, 0.6]]
    >>> # In this instance, the first sample in the second batch is the
    >>> # 'easier' example.
    >>> focal_loss = keras.losses.binary_focal_crossentropy(
    ...        y_true, y_pred, gamma=2)
    >>> assert loss.shape == (2,)
    >>> focal_loss
    array([0.330, 0.206], dtype=float32)
    >>> # Compare with binary_crossentropy
    >>> bce_loss = keras.losses.binary_focal_crossentropy(
    ...        y_true, y_pred)
    >>> bce_loss
    array([0.916, 0.714], dtype=float32)
    >>> # Binary focal crossentropy loss attributes more importance to the
    >>> # harder example which results in a higher loss for the first batch
    >>> # when normalized by binary cross entropy loss
    >>> focal_loss/bce_loss
    array([0.360, 0.289]

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    if label_smoothing > 0.0:
        y_true = y_true * (1.0 - label_smoothing) + 0.5 * label_smoothing

    if from_logits:
        y_pred_prob = 1.0 / (1.0 + ops.exp(-y_pred))
        bce = (
            ops.maximum(y_pred, 0.0)
            - y_pred * y_true
            + ops.logaddexp(ops.zeros_like(y_pred), -ops.abs(y_pred))
        )
    else:
        y_pred_prob = ops.clip(y_pred, 1e-7, 1.0 - 1e-7)
        bce = -(y_true * ops.log(y_pred_prob) + (1.0 - y_true) * ops.log(1.0 - y_pred_prob))

    p_t = y_true * y_pred_prob + (1.0 - y_true) * (1.0 - y_pred_prob)
    modulating_factor = ops.power(1.0 - p_t, gamma)

    if alpha is not None:
        alpha_factor = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)
        focal_loss = modulating_factor * alpha_factor * bce
    else:
        focal_loss = modulating_factor * bce

    return ops.mean(focal_loss, axis=-1)


def categorical_focal_crossentropy(
    y_true: TensorLike,
    y_pred: TensorLike,
    alpha: float | TensorLike = 0.25,
    gamma: float = 2.0,
    from_logits: bool = False,
    label_smoothing: float = 0.0,
) -> EvaluatedTensor:
    """Computes the categorical focal crossentropy loss.

    Args:
        y_true: Tensor of one-hot true targets.
        y_pred: Tensor of predicted targets.
        alpha: A weight balancing factor for all classes, default is `0.25` as
            mentioned in the reference. It can be a list of floats or a scalar.
            In the multi-class case, alpha may be set by inverse class
            frequency by using `compute_class_weight` from `sklearn.utils`.
        gamma: A focusing parameter, default is `2.0` as mentioned in the
            reference. It helps to gradually reduce the importance given to
            simple examples in a smooth manner. When `gamma` = 0, there is
            no focal effect on the categorical crossentropy.
        from_logits: Whether `y_pred` is expected to be a logits tensor. By
            default, we assume that `y_pred` encodes a probability
            distribution.
        label_smoothing: Float in [0, 1]. If > `0` then smooth the labels. For
            example, if `0.1`, use `0.1 / num_classes` for non-target labels
            and `0.9 + 0.1 / num_classes` for target labels.
        axis: Defaults to `-1`. The dimension along which the entropy is
            computed.

    Returns:
        Categorical focal crossentropy loss value.

    Example:
    >>> y_true = [[0, 1, 0], [0, 0, 1]]
    >>> y_pred = [[0.05, 0.9, 0.05], [0.1, 0.85, 0.05]]
    >>> loss = keras.losses.categorical_focal_crossentropy(y_true, y_pred)
    >>> assert loss.shape == (2,)
    >>> loss
    array([2.63401289e-04, 6.75912094e-01], dtype=float32)

    """
    y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
    if label_smoothing > 0.0:
        num_classes = ops.cast(
            ops.full_like(y_pred, parse_int_shape(y_pred.shape)[-1]), dtype=y_pred.dtype
        )
        y_true = y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)

    if from_logits:
        m = ops.max(y_pred, axis=-1, keepdims=True)
        e = ops.exp(y_pred - m)
        s = ops.sum(e, axis=-1, keepdims=True)
        log_softmax = y_pred - m - ops.log(s)
        cce = -y_true * log_softmax
        y_pred_prob = ops.exp(log_softmax)
    else:
        y_pred_prob = ops.clip(y_pred, 1e-7, 1.0 - 1e-7)
        cce = -y_true * ops.log(y_pred_prob)

    focal_loss = _to_tensor(alpha) * ops.power(1.0 - y_pred_prob, gamma) * cce
    return ops.sum(focal_loss, axis=-1)


class Reduction:
    """Types of loss reduction."""

    AUTO: str = "auto"
    NONE: str | None = None
    SUM: str = "sum"
    SUM_OVER_BATCH_SIZE: str = "sum_over_batch_size"


class Loss:
    """Loss base class.

    This is the class to subclass in order to create new custom losses.

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    To be implemented by subclasses:

    * `call()`: Contains the logic for loss calculation using `y_true`,
        `y_pred`.

    Example subclass implementation:

    ```python
    class MeanSquaredError(Loss):
        def call(self, y_true, y_pred):
            return ops.mean(ops.square(y_pred - y_true), axis=-1)
    ```

    """

    dtype: str | None = None

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute the unreduced per-sample loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground truth target tensor.
            y_pred: Predicted output tensor.

        Returns:
            TensorLike: Unreduced loss tensor.
        """
        return y_pred

    @classmethod
    def from_config(cls: type[_LossSelfT], config: ConfigDict) -> _LossSelfT:
        """Instantiate a ``Loss`` from its configuration dictionary.

        Args:
            config: Configuration dictionary.

        Returns:
            _LossSelfT: Reconstructed ``Loss`` instance.
        """
        return cls(**config)

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration of the ``Loss``.

        Returns:
            ConfigDict: Configuration dictionary containing ``name`` and ``reduction``.
        """
        return {"name": self.name, "reduction": self.reduction}

    def __init__(
        self,
        reduction: str | ConfigValue | None = "sum_over_batch_size",
        name: str | ConfigValue | None = None,
        dtype: DTypeLike | ConfigValue = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the base ``Loss`` instance.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: Optional name for the loss instance.
            dtype: Computation dtype string; defaults to ``None``.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        self.reduction: str | None = str(reduction) if reduction is not None else None
        self.name: str = str(name) if name is not None else type(self).__name__
        self.dtype: str | None = str(dtype) if dtype is not None else None

    def __call__(
        self, y_true: TensorLike, y_pred: TensorLike, sample_weight: TensorLike | None = None
    ) -> Tensor:
        """Compute reduced loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth target values.
            y_pred: Predicted values.
            sample_weight: Optional per-sample weight tensor.

        Returns:
            Tensor: Reduced loss value.
        """
        unreduced = self.call(y_true, y_pred)
        return _reduce(_to_tensor(unreduced), self.reduction, sample_weight)


class BinaryCrossentropy(Loss):
    """Computes the cross-entropy loss between true labels and predicted labels.

    Use this cross-entropy loss for binary (0 or 1) classification applications.
    The loss function requires the following inputs:

    - `y_true` (true label): This is either 0 or 1.
    - `y_pred` (predicted value): This is the model's prediction, i.e, a single
        floating-point value which either represents a
        [logit](https://en.wikipedia.org/wiki/Logit), (i.e, value in [-inf, inf]
        when `from_logits=True`) or a probability (i.e, value in [0., 1.] when
        `from_logits=False`).

    Args:
        from_logits: Whether to interpret `y_pred` as a tensor of
            [logit](https://en.wikipedia.org/wiki/Logit) values. By default, we
            assume that `y_pred` is probabilities (i.e., values in [0, 1]).
        label_smoothing: Float in range [0, 1]. When 0, no smoothing occurs.
            When > 0, we compute the loss between the predicted labels
            and a smoothed version of the true labels, where the smoothing
            squeezes the labels towards 0.5. Larger values of
            `label_smoothing` correspond to heavier smoothing.
        axis: The axis along which to compute crossentropy (the features axis).
            Defaults to `-1`.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Examples:
    **Recommended Usage:** (set `from_logits=True`)

    With `compile()` API:

    ```python
    model.compile(
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        ...
    )
    ```

    As a standalone function:

    >>> # Example 1: (batch_size = 1, number of samples = 4)
    >>> y_true = np.array([0, 1, 0, 0])
    >>> y_pred = np.array([-18.6, 0.51, 2.94, -12.8])
    >>> bce = keras.losses.BinaryCrossentropy(from_logits=True)
    >>> bce(y_true, y_pred)
    0.8654

    >>> # Example 2: (batch_size = 2, number of samples = 4)
    >>> y_true = np.array([[0, 1], [0, 0]])
    >>> y_pred = np.array([[-18.6, 0.51], [2.94, -12.8]])
    >>> # Using default 'auto'/'sum_over_batch_size' reduction type.
    >>> bce = keras.losses.BinaryCrossentropy(from_logits=True)
    >>> bce(y_true, y_pred)
    0.8654
    >>> # Using 'sample_weight' attribute
    >>> bce(y_true, y_pred, sample_weight=[0.8, 0.2])
    0.243
    >>> # Using 'sum' reduction` type.
    >>> bce = keras.losses.BinaryCrossentropy(from_logits=True,
    ...     reduction="sum")
    >>> bce(y_true, y_pred)
    1.730
    >>> # Using 'none' reduction type.
    >>> bce = keras.losses.BinaryCrossentropy(from_logits=True,
    ...     reduction=None)
    >>> bce(y_true, y_pred)
    array([0.235, 1.496], dtype=float32)

    **Default Usage:** (set `from_logits=False`)

    >>> # Make the following updates to the above "Recommended Usage" section
    >>> # 1. Set `from_logits=False`
    >>> keras.losses.BinaryCrossentropy() # OR ...('from_logits=False')
    >>> # 2. Update `y_pred` to use probabilities instead of logits
    >>> y_pred = [0.6, 0.3, 0.2, 0.8] # OR [[0.6, 0.3], [0.2, 0.8]]

    """

    def __init__(
        self,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        axis: int = -1,
        reduction: str | None = "sum_over_batch_size",
        name: str = "binary_crossentropy",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the BinaryCrossentropy loss.

        Args:
            from_logits: Whether ``y_pred`` contains unnormalized logits.
            label_smoothing: Label smoothing factor in ``[0, 1]``.
            axis: Feature axis along which crossentropy is computed.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        if not 0 <= label_smoothing <= 1:
            raise ValueError(f"label_smoothing must be between 0 and 1. Got: {label_smoothing}")
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        self.axis = axis

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced binary crossentropy loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth binary targets.
            y_pred: Predicted probabilities or logits.

        Returns:
            TensorLike: Unreduced binary crossentropy loss tensor.
        """
        return binary_crossentropy(
            y_true,
            y_pred,
            from_logits=self.from_logits,
            label_smoothing=self.label_smoothing,
        )

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``BinaryCrossentropy``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update(
            {
                "from_logits": self.from_logits,
                "label_smoothing": self.label_smoothing,
                "axis": self.axis,
            }
        )
        return cfg


class MeanSquaredError(Loss):
    """Computes the mean of squares of errors between labels and predictions.

    Formula:

    ```python
    loss = mean(square(y_true - y_pred))
    ```

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "mean_squared_error",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the MeanSquaredError loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced mean squared error loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth target values.
            y_pred: Predicted values.

        Returns:
            TensorLike: Unreduced mean squared error loss tensor.
        """
        return mean_squared_error(y_true, y_pred)


class BinaryFocalCrossentropy(Loss):
    """Computes focal cross-entropy loss between true labels and predictions.

    Binary cross-entropy loss is often used for binary (0 or 1) classification
    tasks. The loss function requires the following inputs:

    - `y_true` (true label): This is either 0 or 1.
    - `y_pred` (predicted value): This is the model's prediction, i.e, a single
        floating-point value which either represents a
        [logit](https://en.wikipedia.org/wiki/Logit), (i.e, value in [-inf, inf]
        when `from_logits=True`) or a probability (i.e, value in `[0., 1.]` when
        `from_logits=False`).

    According to [Lin et al., 2018](https://arxiv.org/pdf/1708.02002.pdf), it
    helps to apply a "focal factor" to down-weight easy examples and focus more
    on hard examples. By default, the focal tensor is computed as follows:

    `focal_factor = (1 - output) ** gamma` for class 1
    `focal_factor = output ** gamma` for class 0
    where `gamma` is a focusing parameter. When `gamma=0`, this function is
    equivalent to the binary crossentropy loss.

    Args:
        apply_class_balancing: A bool, whether to apply weight balancing on the
            binary classes 0 and 1.
        alpha: A weight balancing factor for class 1, default is `0.25` as
            mentioned in reference [Lin et al., 2018](
            https://arxiv.org/pdf/1708.02002.pdf).  The weight for class 0 is
            `1.0 - alpha`.
        gamma: A focusing parameter used to compute the focal factor, default is
            `2.0` as mentioned in the reference
            [Lin et al., 2018](https://arxiv.org/pdf/1708.02002.pdf).
        from_logits: Whether to interpret `y_pred` as a tensor of
            [logit](https://en.wikipedia.org/wiki/Logit) values. By default, we
            assume that `y_pred` are probabilities (i.e., values in `[0, 1]`).
        label_smoothing: Float in `[0, 1]`. When `0`, no smoothing occurs.
            When > `0`, we compute the loss between the predicted labels
            and a smoothed version of the true labels, where the smoothing
            squeezes the labels towards `0.5`.
            Larger values of `label_smoothing` correspond to heavier smoothing.
        axis: The axis along which to compute crossentropy (the features axis).
            Defaults to `-1`.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Examples:
    With the `compile()` API:

    ```python
    model.compile(
        loss=keras.losses.BinaryFocalCrossentropy(
            gamma=2.0, from_logits=True),
        ...
    )
    ```

    As a standalone function:

    >>> # Example 1: (batch_size = 1, number of samples = 4)
    >>> y_true = np.array([0, 1, 0, 0])
    >>> y_pred = np.array([-18.6, 0.51, 2.94, -12.8])
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...    gamma=2, from_logits=True)
    >>> loss(y_true, y_pred)
    0.691

    >>> # Apply class weight
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...     apply_class_balancing=True, gamma=2, from_logits=True)
    >>> loss(y_true, y_pred)
    0.51

    >>> # Example 2: (batch_size = 2, number of samples = 4)
    >>> y_true = np.array([[0, 1], [0, 0]])
    >>> y_pred = np.array([[-18.6, 0.51], [2.94, -12.8]])
    >>> # Using default 'auto'/'sum_over_batch_size' reduction type.
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...     gamma=3, from_logits=True)
    >>> loss(y_true, y_pred)
    0.647

    >>> # Apply class weight
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...      apply_class_balancing=True, gamma=3, from_logits=True)
    >>> loss(y_true, y_pred)
    0.482

    >>> # Using 'sample_weight' attribute with focal effect
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...     gamma=3, from_logits=True)
    >>> loss(y_true, y_pred, sample_weight=[0.8, 0.2])
    0.133

    >>> # Apply class weight
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...      apply_class_balancing=True, gamma=3, from_logits=True)
    >>> loss(y_true, y_pred, sample_weight=[0.8, 0.2])
    0.097

    >>> # Using 'sum' reduction` type.
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...     gamma=4, from_logits=True,
    ...     reduction="sum")
    >>> loss(y_true, y_pred)
    1.222

    >>> # Apply class weight
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...     apply_class_balancing=True, gamma=4, from_logits=True,
    ...     reduction="sum")
    >>> loss(y_true, y_pred)
    0.914

    >>> # Using 'none' reduction type.
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...     gamma=5, from_logits=True,
    ...     reduction=None)
    >>> loss(y_true, y_pred)
    array([0.0017 1.1561], dtype=float32)

    >>> # Apply class weight
    >>> loss = keras.losses.BinaryFocalCrossentropy(
    ...     apply_class_balancing=True, gamma=5, from_logits=True,
    ...     reduction=None)
    >>> loss(y_true, y_pred)
    array([0.0004 0.8670], dtype=float32)

    """

    def __init__(
        self,
        apply_class_balancing: bool = False,
        alpha: float = 0.25,
        gamma: float = 2.0,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        axis: int = -1,
        reduction: str | None = "sum_over_batch_size",
        name: str = "binary_focal_crossentropy",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the BinaryFocalCrossentropy loss.

        Args:
            apply_class_balancing: Whether to apply alpha class balancing.
            alpha: Weighting factor for the positive class in ``[0, 1]``.
            gamma: Focusing parameter for hard-example weighting.
            from_logits: Whether ``y_pred`` contains unnormalized logits.
            label_smoothing: Label smoothing factor in ``[0, 1]``.
            axis: Feature axis along which crossentropy is computed.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        if not 0 <= label_smoothing <= 1:
            raise ValueError(f"label_smoothing must be between 0 and 1. Got: {label_smoothing}")
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.apply_class_balancing = apply_class_balancing
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        self.axis = axis

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced binary focal crossentropy loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth binary targets.
            y_pred: Predicted probabilities or logits.

        Returns:
            TensorLike: Unreduced binary focal crossentropy loss tensor.
        """
        return binary_focal_crossentropy(
            y_true,
            y_pred,
            alpha=self.alpha if self.apply_class_balancing else None,
            gamma=self.gamma,
            from_logits=self.from_logits,
            label_smoothing=self.label_smoothing,
        )

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``BinaryFocalCrossentropy``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update(
            {
                "apply_class_balancing": self.apply_class_balancing,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "from_logits": self.from_logits,
                "label_smoothing": self.label_smoothing,
                "axis": self.axis,
            }
        )
        return cfg


class CTC(Loss):
    """CTC (Connectionist Temporal Classification) loss.

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "ctc",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the CTC loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced Connectionist Temporal Classification loss.

        Args:
            y_true: Ground-truth sequence labels.
            y_pred: Predicted sequence log-probabilities or logits.

        Returns:
            TensorLike: Unreduced CTC loss tensor.
        """
        return as_eager_tensor(ctc(y_true, y_pred))


class CategoricalCrossentropy(Loss):
    """Computes the crossentropy loss between the labels and predictions.

    Use this crossentropy loss function when there are two or more label
    classes. We expect labels to be provided in a `one_hot` representation. If
    you want to provide labels as integers, please use
    `SparseCategoricalCrossentropy` loss. There should be `num_classes` floating
    point values per feature, i.e., the shape of both `y_pred` and `y_true` are
    `[batch_size, num_classes]`.

    Args:
        from_logits: Whether `y_pred` is expected to be a logits tensor. By
            default, we assume that `y_pred` encodes a probability distribution.
        label_smoothing: Float in [0, 1]. When > 0, label values are smoothed,
            meaning the confidence on label values are relaxed. For example, if
            `0.1`, use `0.1 / num_classes` for non-target labels and
            `0.9 + 0.1 / num_classes` for target labels.
        axis: The axis along which to compute crossentropy (the features
            axis). Defaults to `-1`.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Examples:
    Standalone usage:

    >>> y_true = np.array([[0, 1, 0], [0, 0, 1]])
    >>> y_pred = np.array([[0.05, 0.95, 0], [0.1, 0.8, 0.1]])
    >>> # Using 'auto'/'sum_over_batch_size' reduction type.
    >>> cce = keras.losses.CategoricalCrossentropy()
    >>> cce(y_true, y_pred)
    1.177

    >>> # Calling with 'sample_weight'.
    >>> cce(y_true, y_pred, sample_weight=np.array([0.3, 0.7]))
    0.814

    >>> # Using 'sum' reduction type.
    >>> cce = keras.losses.CategoricalCrossentropy(
    ...     reduction="sum")
    >>> cce(y_true, y_pred)
    2.354

    >>> # Using 'none' reduction type.
    >>> cce = keras.losses.CategoricalCrossentropy(
    ...     reduction=None)
    >>> cce(y_true, y_pred)
    array([0.0513, 2.303], dtype=float32)

    Usage with the `compile()` API:

    ```python
    model.compile(optimizer='sgd',
                  loss=keras.losses.CategoricalCrossentropy())
    ```

    """

    def __init__(
        self,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        axis: int = -1,
        reduction: str | None = "sum_over_batch_size",
        name: str = "categorical_crossentropy",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the CategoricalCrossentropy loss.

        Args:
            from_logits: Whether ``y_pred`` contains unnormalized logits.
            label_smoothing: Label smoothing factor in ``[0, 1]``.
            axis: Feature axis along which crossentropy is computed.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        if not 0 <= label_smoothing <= 1:
            raise ValueError(f"label_smoothing must be between 0 and 1. Got: {label_smoothing}")
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        self.axis = axis

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced categorical crossentropy loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: One-hot ground-truth targets.
            y_pred: Predicted class probabilities or logits.

        Returns:
            TensorLike: Unreduced categorical crossentropy loss tensor.
        """
        return categorical_crossentropy(
            y_true,
            y_pred,
            from_logits=self.from_logits,
            label_smoothing=self.label_smoothing,
        )

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``CategoricalCrossentropy``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update(
            {
                "from_logits": self.from_logits,
                "label_smoothing": self.label_smoothing,
                "axis": self.axis,
            }
        )
        return cfg


class CategoricalFocalCrossentropy(Loss):
    """Computes the alpha balanced focal crossentropy loss.

    Use this crossentropy loss function when there are two or more label
    classes and if you want to handle class imbalance without using
    `class_weights`. We expect labels to be provided in a `one_hot`
    representation.

    According to [Lin et al., 2018](https://arxiv.org/pdf/1708.02002.pdf), it
    helps to apply a focal factor to down-weight easy examples and focus more on
    hard examples. The general formula for the focal loss (FL)
    is as follows:

    `FL(p_t) = (1 - p_t) ** gamma * log(p_t)`

    where `p_t` is defined as follows:
    `p_t = output if y_true == 1, else 1 - output`

    `(1 - p_t) ** gamma` is the `modulating_factor`, where `gamma` is a focusing
    parameter. When `gamma` = 0, there is no focal effect on the cross entropy.
    `gamma` reduces the importance given to simple examples in a smooth manner.

    The authors use alpha-balanced variant of focal loss (FL) in the paper:
    `FL(p_t) = -alpha * (1 - p_t) ** gamma * log(p_t)`

    where `alpha` is the weight factor for the classes. If `alpha` = 1, the
    loss won't be able to handle class imbalance properly as all
    classes will have the same weight. This can be a constant or a list of
    constants. If alpha is a list, it must have the same length as the number
    of classes.

    The formula above can be generalized to:
    `FL(p_t) = alpha * (1 - p_t) ** gamma * CrossEntropy(y_true, y_pred)`

    where minus comes from `CrossEntropy(y_true, y_pred)` (CE).

    Extending this to multi-class case is straightforward:
    `FL(p_t) = alpha * (1 - p_t) ** gamma * CategoricalCE(y_true, y_pred)`

    In the snippet below, there is `num_classes` floating pointing values per
    example. The shape of both `y_pred` and `y_true` are
    `(batch_size, num_classes)`.

    Args:
        alpha: A weight balancing factor for all classes, default is `0.25` as
            mentioned in the reference. It can be a list of floats or a scalar.
            In the multi-class case, alpha may be set by inverse class
            frequency by using `compute_class_weight` from `sklearn.utils`.
        gamma: A focusing parameter, default is `2.0` as mentioned in the
            reference. It helps to gradually reduce the importance given to
            simple (easy) examples in a smooth manner.
        from_logits: Whether `output` is expected to be a logits tensor. By
            default, we consider that `output` encodes a probability
            distribution.
        label_smoothing: Float in [0, 1]. When > 0, label values are smoothed,
            meaning the confidence on label values are relaxed. For example, if
            `0.1`, use `0.1 / num_classes` for non-target labels and
            `0.9 + 0.1 / num_classes` for target labels.
        axis: The axis along which to compute crossentropy (the features
            axis). Defaults to `-1`.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Examples:
    Standalone usage:

    >>> y_true = [[0., 1., 0.], [0., 0., 1.]]
    >>> y_pred = [[0.05, 0.95, 0], [0.1, 0.8, 0.1]]
    >>> # Using 'auto'/'sum_over_batch_size' reduction type.
    >>> cce = keras.losses.CategoricalFocalCrossentropy()
    >>> cce(y_true, y_pred)
    0.23315276

    >>> # Calling with 'sample_weight'.
    >>> cce(y_true, y_pred, sample_weight=np.array([0.3, 0.7]))
    0.1632

    >>> # Using 'sum' reduction type.
    >>> cce = keras.losses.CategoricalFocalCrossentropy(
    ...     reduction="sum")
    >>> cce(y_true, y_pred)
    0.46631

    >>> # Using 'none' reduction type.
    >>> cce = keras.losses.CategoricalFocalCrossentropy(
    ...     reduction=None)
    >>> cce(y_true, y_pred)
    array([3.2058331e-05, 4.6627346e-01], dtype=float32)

    Usage with the `compile()` API:

    ```python
    model.compile(optimizer='adam',
                  loss=keras.losses.CategoricalFocalCrossentropy())
    ```

    """

    def __init__(
        self,
        alpha: float | TensorLike = 0.25,
        gamma: float = 2.0,
        from_logits: bool = False,
        label_smoothing: float = 0.0,
        axis: int = -1,
        reduction: str | None = "sum_over_batch_size",
        name: str = "categorical_focal_crossentropy",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the CategoricalFocalCrossentropy loss.

        Args:
            alpha: Class balancing weight scalar or sequence.
            gamma: Focusing parameter for hard-example weighting.
            from_logits: Whether ``y_pred`` contains unnormalized logits.
            label_smoothing: Label smoothing factor in ``[0, 1]``.
            axis: Feature axis along which crossentropy is computed.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        if not 0 <= label_smoothing <= 1:
            raise ValueError(f"label_smoothing must be between 0 and 1. Got: {label_smoothing}")
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.label_smoothing = label_smoothing
        self.axis = axis

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced categorical focal crossentropy loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: One-hot ground-truth targets.
            y_pred: Predicted class probabilities or logits.

        Returns:
            TensorLike: Unreduced categorical focal crossentropy loss tensor.
        """
        return categorical_focal_crossentropy(
            y_true,
            y_pred,
            alpha=self.alpha,
            gamma=self.gamma,
            from_logits=self.from_logits,
            label_smoothing=self.label_smoothing,
        )

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``CategoricalFocalCrossentropy``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        alpha_cfg: ConfigValue = (
            float(self.alpha) if isinstance(self.alpha, (int, float)) else str(self.alpha)
        )
        cfg.update(
            {
                "alpha": alpha_cfg,
                "gamma": self.gamma,
                "from_logits": self.from_logits,
                "label_smoothing": self.label_smoothing,
                "axis": self.axis,
            }
        )
        return cfg


class CategoricalGeneralizedCrossEntropy(Loss):
    """Computes the Generalized Cross Entropy loss between `y_true` & `y_pred`.

    Generalized Cross Entropy (GCE) is a noise-robust loss function
    that provides better robustness against noisy labels than
    standard cross entropy.
    It generalizes both cross entropy and mean absolute error through
    the parameter q, where values closer to 1 make the loss more robust
    to noisy labels.

    Formula:
    ```python
    loss = (1 - p**q) / q
    ```
    where `p` is the predicted probability for the true class and `q`
    is the noise parameter.

    Args:
        q: Float in range `(0, 1)`. It is the noise parameter.
           Controls the behavior of the loss:
            - As `q` approaches 0: Behaves more like cross entropy
            - As `q` approaches 1: Behaves more like mean absolute error
           Defaults to `0.5`
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Example:
    ```python
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4], [0.4, 0.6]])
    keras.losses.CategoricalGeneralizedCrossEntropy()(y_true, y_pred)
    ```

    References:
        - [Zhang, Sabuncu, 2018](https://arxiv.org/abs/1805.07836)
          ("Generalized Cross Entropy Loss for Training
            Deep Neural Networks with Noisy Labels")

    """

    def __init__(
        self,
        q: float = 0.5,
        reduction: str | None = "sum_over_batch_size",
        name: str = "categorical_generalized_cross_entropy",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the CategoricalGeneralizedCrossEntropy loss.

        Args:
            q: Noise robustness exponent in ``(0, 1)``.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.q = q

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced generalized cross-entropy loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: One-hot ground-truth targets.
            y_pred: Predicted class probabilities.

        Returns:
            TensorLike: Unreduced generalized cross-entropy loss tensor.
        """
        y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
        y_true_one_hot = ops.cast(y_true, y_pred.dtype)
        p = ops.sum(ops.multiply(y_pred, y_true_one_hot), axis=-1)
        q_tensor = _to_tensor(self.q)
        return ops.divide(ops.subtract(_to_tensor(1.0), ops.power(p, q_tensor)), q_tensor)

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``CategoricalGeneralizedCrossEntropy``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update({"q": self.q})
        return cfg


class CategoricalHinge(Loss):
    """Computes the categorical hinge loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = maximum(neg - pos + 1, 0)
    ```

    where `neg=maximum((1-y_true)*y_pred)` and `pos=sum(y_true*y_pred)`

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "categorical_hinge",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the CategoricalHinge loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced categorical hinge loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: One-hot ground-truth targets.
            y_pred: Predicted class scores.

        Returns:
            TensorLike: Unreduced categorical hinge loss tensor.
        """
        return categorical_hinge(y_true, y_pred)


class Circle(Loss):
    """Computes Circle Loss between integer labels and L2-normalized embeddings.

    This is a metric learning loss designed to minimize within-class distance
    and maximize between-class distance in a flexible manner by dynamically
    adjusting the penalty strength based on optimization status of each
    similarity score.

    To use Circle Loss effectively, the model should output embeddings without
    an activation function (such as a `Dense` layer with `activation=None`)
    followed by UnitNormalization layer to ensure unit-norm embeddings.

    Args:
        gamma: Scaling factor that determines the largest scale of each
            similarity score. Defaults to `80`.
        margin: The relaxation factor, below this distance, negatives are
        up weighted and positives are down weighted. Similarly, above this
        distance negatives are down weighted and positive are up weighted.
            Defaults to `0.4`.
        remove_diagonal: Boolean, whether to remove self-similarities from the
            positive mask. Defaults to `True`.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Examples:
    Usage with the `compile()` API:

    ```python
    model = models.Sequential([
        keras.layers.Input(shape=(224, 224, 3)),
        keras.layers.Conv2D(16, (3, 3), activation='relu'),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation=None),  # No activation
        keras.layers.UnitNormalization()  # L2 normalization
    ])

    model.compile(optimizer="adam", loss=keras.losses.Circle())
    ```

    Reference:
    - [Yifan Sun et al., 2020](https://arxiv.org/abs/2002.10857)

    """

    def __init__(
        self,
        gamma: float = 80.0,
        margin: float = 0.4,
        remove_diagonal: bool = True,
        reduction: str | None = "sum_over_batch_size",
        name: str = "circle",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the Circle loss.

        Args:
            gamma: Scale factor for similarity scores.
            margin: Relaxation margin around decision boundary.
            remove_diagonal: Whether to exclude self-similarity entries.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.gamma = gamma
        self.margin = margin
        self.remove_diagonal = remove_diagonal

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced Circle loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth integer class labels.
            y_pred: L2-normalized embedding predictions.

        Returns:
            TensorLike: Unreduced Circle loss tensor.
        """
        return circle(y_true, y_pred, margin=self.margin, gamma=self.gamma)

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``Circle``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update(
            {
                "gamma": self.gamma,
                "margin": self.margin,
                "remove_diagonal": self.remove_diagonal,
            }
        )
        return cfg


class CosineSimilarity(Loss):
    """Computes the cosine similarity between `y_true` & `y_pred`.

    Note that it is a number between -1 and 1. When it is a negative number
    between -1 and 0, 0 indicates orthogonality and values closer to -1
    indicate greater similarity. This makes it usable as a loss function in a
    setting where you try to maximize the proximity between predictions and
    targets. If either `y_true` or `y_pred` is a zero vector, cosine similarity
    will be 0 regardless of the proximity between predictions and targets.

    Formula:

    ```python
    loss = -sum(l2_norm(y_true) * l2_norm(y_pred))
    ```

    Args:
        axis: The axis along which the cosine similarity is computed
            (the features axis). Defaults to `-1`.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        axis: int = -1,
        reduction: str | None = "sum_over_batch_size",
        name: str = "cosine_similarity",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the CosineSimilarity loss.

        Args:
            axis: Feature axis along which cosine similarity is computed.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.axis = axis

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced cosine similarity loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth target values.
            y_pred: Predicted values.

        Returns:
            TensorLike: Unreduced cosine similarity loss tensor.
        """
        return cosine_similarity(y_true, y_pred, axis=self.axis)

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``CosineSimilarity``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update({"axis": self.axis})
        return cfg


class Dice(Loss):
    """Computes the Dice loss value between `y_true` and `y_pred`.

    Formula:
    ```python
    loss = 1 - (2 * sum(y_true * y_pred)) / (sum(y_true) + sum(y_pred))
    ```

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        axis: Tuple for which dimensions the loss is calculated. Defaults to
            `None`.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Returns:
        Dice loss value.

    Example:
    >>> y_true = [[[[1.0], [1.0]], [[0.0], [0.0]]],
    ...           [[[1.0], [1.0]], [[0.0], [0.0]]]]
    >>> y_pred = [[[[0.0], [1.0]], [[0.0], [1.0]]],
    ...           [[[0.4], [0.0]], [[0.0], [0.9]]]]
    >>> axis = (1, 2, 3)
    >>> loss = keras.losses.Dice(axis=axis, reduction=None)(y_true, y_pred)
    >>> assert loss.shape == (2,)
    >>> loss
    array([0.5, 0.75757575], shape=(2,), dtype=float32)

    >>> loss = keras.losses.Dice()(y_true, y_pred)
    >>> assert loss.shape == ()
    >>> loss
    array(0.6164384, shape=(), dtype=float32)

    >>> y_true = np.array(y_true)
    >>> y_pred = np.array(y_pred)
    >>> loss = keras.losses.Dice(axis=axis, reduction=None)(y_true, y_pred)
    >>> assert loss.shape == (2,)
    >>> loss
    array([0.5, 0.75757575], shape=(2,), dtype=float32)

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "dice",
        axis: int | tuple[int, ...] | None = None,
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the Dice loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            axis: Axis or axes along which Dice overlap is computed.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.axis = axis if axis is not None else -1

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced Dice overlap loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth segmentation mask or binary targets.
            y_pred: Predicted probabilities or segmentation mask.

        Returns:
            TensorLike: Unreduced Dice loss tensor.
        """
        y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
        intersection = ops.sum(ops.multiply(y_true, y_pred), axis=self.axis)
        sum_y = ops.sum(ops.add(y_true, y_pred), axis=self.axis)
        eps = _to_tensor(1e-7)
        dice_val = ops.divide(
            ops.add(ops.multiply(_to_tensor(2.0), intersection), eps),
            ops.add(sum_y, eps),
        )
        return ops.subtract(_to_tensor(1.0), dice_val)

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``Dice``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update({"axis": self.axis})
        return cfg


class Hinge(Loss):
    """Computes the hinge loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = maximum(1 - y_true * y_pred, 0)
    ```

    `y_true` values are expected to be -1 or 1. If binary (0 or 1) labels are
    provided we will convert them to -1 or 1.

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "hinge",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the Hinge loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced hinge loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth targets in ``{-1, 1}`` or ``{0, 1}``.
            y_pred: Predicted decision scores.

        Returns:
            TensorLike: Unreduced hinge loss tensor.
        """
        return hinge(y_true, y_pred)


class Huber(Loss):
    """Computes the Huber loss between `y_true` & `y_pred`.

    Formula:

    ```python
    for x in error:
        if abs(x) <= delta:
            loss.append(0.5 * x^2)
        elif abs(x) > delta:
            loss.append(delta * abs(x) - 0.5 * delta^2)

    loss = mean(loss, axis=-1)
    ```
    See: [Huber loss](https://en.wikipedia.org/wiki/Huber_loss).

    Args:
        delta: A float, the point where the Huber loss function changes from a
            quadratic to linear.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        delta: float = 1.0,
        reduction: str | None = "sum_over_batch_size",
        name: str = "huber_loss",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the Huber loss.

        Args:
            delta: Threshold at which loss transitions from quadratic to linear.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.delta = delta

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced Huber loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth regression targets.
            y_pred: Predicted regression values.

        Returns:
            TensorLike: Unreduced Huber loss tensor.
        """
        return huber(y_true, y_pred, delta=self.delta)

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``Huber``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update({"delta": self.delta})
        return cfg


class KLDivergence(Loss):
    """Computes Kullback-Leibler divergence loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = y_true * log(y_true / y_pred)
    ```

    `y_true` and `y_pred` are expected to be probability
    distributions, with values between 0 and 1. They will get
    clipped to the `[0, 1]` range.

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "kl_divergence",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the KLDivergence loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced Kullback-Leibler divergence loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth probability distribution targets.
            y_pred: Predicted probability distributions.

        Returns:
            TensorLike: Unreduced KL divergence loss tensor.
        """
        return kl_divergence(y_true, y_pred)


class LogCosh(Loss):
    """Computes the logarithm of the hyperbolic cosine of the prediction error.

    Formula:

    ```python
    error = y_pred - y_true
    logcosh = mean(log((exp(error) + exp(-error))/2), axis=-1)`
    ```
    where x is the error `y_pred - y_true`.

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "log_cosh",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the LogCosh loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced log-cosh loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth regression targets.
            y_pred: Predicted regression values.

        Returns:
            TensorLike: Unreduced log-cosh loss tensor.
        """
        return log_cosh(y_true, y_pred)


class MeanAbsoluteError(Loss):
    """Computes the mean of absolute difference between labels and predictions.

    Formula:

    ```python
    loss = mean(abs(y_true - y_pred))
    ```

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "mean_absolute_error",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the MeanAbsoluteError loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced mean absolute error loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth regression targets.
            y_pred: Predicted regression values.

        Returns:
            TensorLike: Unreduced mean absolute error loss tensor.
        """
        return mean_absolute_error(y_true, y_pred)


class MeanAbsolutePercentageError(Loss):
    """Computes the mean absolute percentage error between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = 100 * mean(abs((y_true - y_pred) / y_true))
    ```

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "mean_absolute_percentage_error",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the MeanAbsolutePercentageError loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced mean absolute percentage error loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth regression targets.
            y_pred: Predicted regression values.

        Returns:
            TensorLike: Unreduced mean absolute percentage error loss tensor.
        """
        return mean_absolute_percentage_error(y_true, y_pred)


class MeanSquaredLogarithmicError(Loss):
    """Computes the mean squared logarithmic error between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = mean(square(log(y_true + 1) - log(y_pred + 1)))
    ```

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "mean_squared_logarithmic_error",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the MeanSquaredLogarithmicError loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced mean squared logarithmic error loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth regression targets.
            y_pred: Predicted regression values.

        Returns:
            TensorLike: Unreduced mean squared logarithmic error loss tensor.
        """
        return mean_squared_logarithmic_error(y_true, y_pred)


class Poisson(Loss):
    """Computes the Poisson loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = y_pred - y_true * log(y_pred)
    ```

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "poisson",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the Poisson loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced Poisson loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth count targets.
            y_pred: Predicted rate values.

        Returns:
            TensorLike: Unreduced Poisson loss tensor.
        """
        return poisson(y_true, y_pred)


class SparseCategoricalCrossentropy(Loss):
    """Computes the crossentropy loss between the labels and predictions.

    Use this crossentropy loss function when there are two or more label
    classes.  We expect labels to be provided as integers. If you want to
    provide labels using `one-hot` representation, please use
    `CategoricalCrossentropy` loss.  There should be `# classes` floating point
    values per feature for `y_pred` and a single floating point value per
    feature for `y_true`.

    In the snippet below, there is a single floating point value per example for
    `y_true` and `num_classes` floating pointing values per example for
    `y_pred`. The shape of `y_true` is `[batch_size]` and the shape of `y_pred`
    is `[batch_size, num_classes]`.

    Args:
        from_logits: Whether `y_pred` is expected to be a logits tensor. By
            default, we assume that `y_pred` encodes a probability distribution.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        axis: The axis along which to compute crossentropy (the features
            axis). Defaults to `-1`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Examples:
    >>> y_true = [1, 2]
    >>> y_pred = [[0.05, 0.95, 0], [0.1, 0.8, 0.1]]
    >>> # Using 'auto'/'sum_over_batch_size' reduction type.
    >>> scce = keras.losses.SparseCategoricalCrossentropy()
    >>> scce(y_true, y_pred)
    1.177

    >>> # Calling with 'sample_weight'.
    >>> scce(y_true, y_pred, sample_weight=np.array([0.3, 0.7]))
    0.814

    >>> # Using 'sum' reduction type.
    >>> scce = keras.losses.SparseCategoricalCrossentropy(
    ...     reduction="sum")
    >>> scce(y_true, y_pred)
    2.354

    >>> # Using 'none' reduction type.
    >>> scce = keras.losses.SparseCategoricalCrossentropy(
    ...     reduction=None)
    >>> scce(y_true, y_pred)
    array([0.0513, 2.303], dtype=float32)

    Usage with the `compile()` API:

    ```python
    model.compile(optimizer='sgd',
                  loss=keras.losses.SparseCategoricalCrossentropy())
    ```

    """

    def __init__(
        self,
        from_logits: bool = False,
        ignore_class: int | None = None,
        reduction: str | None = "sum_over_batch_size",
        axis: int = -1,
        label_smoothing: float = 0.0,
        name: str = "sparse_categorical_crossentropy",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the SparseCategoricalCrossentropy loss.

        Args:
            from_logits: Whether ``y_pred`` contains unnormalized logits.
            ignore_class: Optional class index to ignore during loss calculation.
            reduction: Reduction mode applied across batch samples.
            axis: Feature axis along which crossentropy is computed.
            label_smoothing: Float in ``[0, 1]`` relaxing target label confidence.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.

        Raises:
            ValueError: If ``label_smoothing`` is outside ``[0.0, 1.0]``.
        """
        _ = kwargs
        smooth_res = parse_unit_interval_float(label_smoothing)
        if isinstance(smooth_res, Err):
            raise ValueError(f"label_smoothing must be between 0 and 1. Got: {label_smoothing}")
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.from_logits = from_logits
        self.ignore_class = ignore_class
        self.axis = axis
        self.label_smoothing: float = float(smooth_res.value)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced sparse categorical crossentropy loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth integer class indices.
            y_pred: Predicted class probabilities or logits.

        Returns:
            TensorLike: Unreduced sparse categorical crossentropy loss tensor.
        """
        return sparse_categorical_crossentropy(
            y_true,
            y_pred,
            from_logits=self.from_logits,
            ignore_class=self.ignore_class,
            axis=self.axis,
            label_smoothing=self.label_smoothing,
        )

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``SparseCategoricalCrossentropy``.

        Returns:
            ConfigDict: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update(
            {
                "from_logits": self.from_logits,
                "ignore_class": self.ignore_class,
                "axis": self.axis,
                "label_smoothing": self.label_smoothing,
            }
        )
        return cfg


class SparseCategoricalFocalCrossentropy(Loss):
    """Compute the sparse categorical focal crossentropy loss for integer labels.

    Applies alpha-balanced focal modulation ``alpha_t * (1 - p_t) ** gamma * CE``
    to down-weight well-classified examples when labels are provided as sparse
    integer class indices.
    """

    def __init__(
        self,
        alpha: float | Sequence[float] | TensorLike = 0.25,
        gamma: float = 2.0,
        from_logits: bool = False,
        ignore_class: int | None = None,
        axis: int = -1,
        reduction: str | None = "sum_over_batch_size",
        name: str = "sparse_categorical_focal_crossentropy",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the SparseCategoricalFocalCrossentropy loss.

        Args:
            alpha: Scalar float or per-class float sequence weighting classes.
            gamma: Non-negative focusing parameter reducing easy-example weight.
            from_logits: Whether ``y_pred`` contains unnormalized logits.
            ignore_class: Optional integer class ID excluded from loss computation.
            axis: Feature axis along which class probabilities/logits are located.
            reduction: Reduction mode applied across batch samples.
            name: Optional string name for the loss instance.
            dtype: Optional computation dtype string or policy.
            **kwargs: Additional keyword arguments.

        Raises:
            ValueError: If ``gamma`` is negative.
        """
        _ = kwargs
        gamma_res = parse_non_negative_float(gamma)
        if isinstance(gamma_res, Err):
            raise ValueError(f"`gamma` must be a non-negative float, got {gamma!r}.")
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.alpha: float | Sequence[float] | TensorLike = alpha
        self.gamma: float = float(gamma_res.value)
        self.from_logits: bool = bool(from_logits)
        self.ignore_class: int | None = ignore_class
        self.axis: int = int(axis)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced sparse categorical focal crossentropy loss.

        Args:
            y_true: Ground-truth integer class indices.
            y_pred: Predicted class probabilities or logits.

        Returns:
            TensorLike: Unreduced sparse categorical focal loss tensor.
        """
        return sparse_categorical_focal_crossentropy(
            y_true,
            y_pred,
            alpha=self.alpha,
            gamma=self.gamma,
            from_logits=self.from_logits,
            ignore_class=self.ignore_class,
            axis=self.axis,
        )

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``SparseCategoricalFocalCrossentropy``.

        Returns:
            ConfigDict: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        if isinstance(self.alpha, (int, float)) and not isinstance(self.alpha, bool):
            alpha_cfg: ConfigValue = float(self.alpha)
        elif isinstance(self.alpha, (list, tuple)):
            alpha_cfg = [
                float(v)
                for v in self.alpha
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
        else:
            alpha_cfg = str(self.alpha)
        cfg.update(
            {
                "alpha": alpha_cfg,
                "gamma": self.gamma,
                "from_logits": self.from_logits,
                "ignore_class": self.ignore_class,
                "axis": self.axis,
            }
        )
        return cfg


class SquaredHinge(Loss):
    """Computes the squared hinge loss between `y_true` & `y_pred`.

    Formula:

    ```python
    loss = square(maximum(1 - y_true * y_pred, 0))
    ```

    `y_true` values are expected to be -1 or 1. If binary (0 or 1) labels are
    provided we will convert them to -1 or 1.

    Args:
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    """

    def __init__(
        self,
        reduction: str | None = "sum_over_batch_size",
        name: str = "squared_hinge",
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the SquaredHinge loss.

        Args:
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced squared hinge loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth targets in ``{-1, 1}`` or ``{0, 1}``.
            y_pred: Predicted decision scores.

        Returns:
            TensorLike: Unreduced squared hinge loss tensor.
        """
        return squared_hinge(y_true, y_pred)


class Tversky(Loss):
    """Computes the Tversky loss value between `y_true` and `y_pred`.

    This loss function is weighted by the alpha and beta coefficients
    that penalize false positives and false negatives.

    With `alpha=0.5` and `beta=0.5`, the loss value becomes equivalent to
    Dice Loss.

    Args:
        alpha: The coefficient controlling incidence of false positives.
            Defaults to `0.5`.
        beta: The coefficient controlling incidence of false negatives.
            Defaults to `0.5`.
        reduction: Type of reduction to apply to the loss. In almost all cases
            this should be `"sum_over_batch_size"`. Supported options are
            `"sum"`, `"sum_over_batch_size"`, `"mean"`,
            `"mean_with_sample_weight"` or `None`. `"sum"` sums the loss,
            `"sum_over_batch_size"` and `"mean"` sum the loss and divide by the
            sample size, and `"mean_with_sample_weight"` sums the loss and
            divides by the sum of the sample weights. `"none"` and `None`
            perform no aggregation. Defaults to `"sum_over_batch_size"`.
        name: Optional name for the loss instance.
        dtype: The dtype of the loss's computations. Defaults to `None`, which
            means using `keras.backend.floatx()`. `keras.backend.floatx()` is a
            `"float32"` unless set to different value
            (via `keras.backend.set_floatx()`). If a `keras.DTypePolicy` is
            provided, then the `compute_dtype` will be utilized.

    Returns:
        Tversky loss value.

    Reference:

    - [Salehi et al., 2017](https://arxiv.org/abs/1706.05721)

    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        reduction: str | None = "sum_over_batch_size",
        name: str = "tversky",
        axis: int | tuple[int, ...] | None = None,
        dtype: str | None = None,
        **kwargs: _LossKwarg,
    ) -> None:
        """Initialize the Tversky loss.

        Args:
            alpha: False negative penalty weight.
            beta: False positive penalty weight.
            reduction: Reduction mode applied across batch samples.
            name: String name for the loss instance.
            axis: Axis or axes along which Tversky index is computed.
            dtype: Optional computation dtype string.
            **kwargs: Additional keyword arguments.
        """
        _ = kwargs
        super().__init__(reduction=reduction, name=name, dtype=dtype)
        self.alpha = alpha
        self.beta = beta
        self.axis = axis if axis is not None else -1

    def call(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute unreduced Tversky overlap loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth segmentation mask or binary targets.
            y_pred: Predicted probabilities or segmentation mask.

        Returns:
            TensorLike: Unreduced Tversky loss tensor.
        """
        y_true, y_pred = _to_tensor(y_true), _to_tensor(y_pred)
        true_pos = ops.sum(ops.multiply(y_true, y_pred), axis=self.axis)
        false_neg = ops.sum(
            ops.multiply(y_true, ops.subtract(_to_tensor(1.0), y_pred)), axis=self.axis
        )
        false_pos = ops.sum(
            ops.multiply(ops.subtract(_to_tensor(1.0), y_true), y_pred), axis=self.axis
        )

        eps = _to_tensor(1e-7)
        denom = ops.add(
            true_pos,
            ops.add(
                ops.multiply(_to_tensor(self.alpha), false_neg),
                ops.multiply(_to_tensor(self.beta), false_pos),
            ),
        )
        tversky_val = ops.divide(ops.add(true_pos, eps), ops.add(denom, eps))
        return ops.subtract(_to_tensor(1.0), tversky_val)

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``Tversky``.

        Returns:
            TensorLike: Configuration dictionary.
        """
        cfg = dict(super().get_config())
        cfg.update({"alpha": self.alpha, "beta": self.beta, "axis": self.axis})
        return cfg


_LOSS_REGISTRY: dict[str, type[Loss]] = {
    "BinaryCrossentropy": BinaryCrossentropy,
    "BinaryFocalCrossentropy": BinaryFocalCrossentropy,
    "CTC": CTC,
    "CategoricalCrossentropy": CategoricalCrossentropy,
    "CategoricalFocalCrossentropy": CategoricalFocalCrossentropy,
    "CategoricalGeneralizedCrossEntropy": CategoricalGeneralizedCrossEntropy,
    "CategoricalHinge": CategoricalHinge,
    "Circle": Circle,
    "CosineSimilarity": CosineSimilarity,
    "Dice": Dice,
    "Hinge": Hinge,
    "Huber": Huber,
    "KLDivergence": KLDivergence,
    "LogCosh": LogCosh,
    "Loss": Loss,
    "MeanAbsoluteError": MeanAbsoluteError,
    "MeanAbsolutePercentageError": MeanAbsolutePercentageError,
    "MeanSquaredError": MeanSquaredError,
    "MeanSquaredLogarithmicError": MeanSquaredLogarithmicError,
    "Poisson": Poisson,
    "SparseCategoricalCrossentropy": SparseCategoricalCrossentropy,
    "SparseCategoricalFocalCrossentropy": SparseCategoricalFocalCrossentropy,
    "SquaredHinge": SquaredHinge,
    "Tversky": Tversky,
}


LossCallable = Callable[..., TensorLike]
LossIdentifier = Union[
    Loss,
    LossProtocol,
    LossCallable,
    ConfigDict,
    ConfigValue,
    TensorLike,
    str,
    None,
]
CustomLossEntry = Union[
    type[Loss],
    Callable[..., Union[Loss, ConfigValue, TensorLike]],
    str,
    int,
    float,
    bool,
    None,
]


def serialize(loss: LossIdentifier) -> ConfigDict | str | None:
    """Serialize a loss instance or identifier into a configuration dictionary.

    Args:
        loss: Loss instance, callable, or string identifier.

    Returns:
        ConfigDict | str | None: Serialized loss dictionary, string, or ``None``.
    """
    if loss is None:
        return None
    if isinstance(loss, str):
        return loss
    return {
        "class_name": type(loss).__name__,
        "config": loss.get_config() if isinstance(loss, Loss) else {},
    }


@overload
def deserialize(
    config: LossIdentifier,
    custom_objects: Mapping[str, CustomLossEntry] | ConfigValue | TensorLike | None = None,
) -> LossIdentifier:
    """Deserialize a known loss identifier or configuration dictionary.

    Args:
        config: Serialized loss configuration dictionary, loss instance, or string name.
        custom_objects: Optional mapping of custom loss classes or callables.

    Returns:
        LossIdentifier: Reconstructed loss instance or original configuration.
    """
    ...


@overload
def deserialize(
    config: _LossIdT,
    custom_objects: Mapping[str, CustomLossEntry] | ConfigValue | TensorLike | None = None,
) -> LossIdentifier | _LossIdT:
    """Deserialize an arbitrary pass-through loss configuration object.

    Args:
        config: Arbitrary pass-through configuration value.
        custom_objects: Optional mapping of custom loss classes or callables.

    Returns:
        LossIdentifier | _LossIdT: Reconstructed loss instance or unmodified ``config``.
    """
    ...


def deserialize(
    config: LossIdentifier | _LossIdT,
    custom_objects: Mapping[str, CustomLossEntry] | ConfigValue | TensorLike | None = None,
) -> LossIdentifier | _LossIdT:
    """Deserialize a loss from its configuration dictionary or string identifier.

    Args:
        config: Serialized loss configuration dictionary or string name.
        custom_objects: Optional mapping of custom loss classes.

    Returns:
        LossIdentifier | _LossIdT: Reconstructed loss instance or original config.
    """
    if config is None:
        return None
    if isinstance(config, str):
        if isinstance(custom_objects, Mapping) and config in custom_objects:
            custom_cls = custom_objects[config]
            return custom_cls() if callable(custom_cls) else custom_cls
        return get(config)
    if isinstance(config, dict):
        class_name = config.get("class_name")
        conf = config.get("config", {})
        if isinstance(class_name, str) and isinstance(conf, dict):
            if isinstance(custom_objects, Mapping) and class_name in custom_objects:
                custom_cls = custom_objects[class_name]
                if callable(custom_cls):
                    return custom_cls(**conf)
            cls = _LOSS_REGISTRY.get(class_name)
            if cls is not None:
                return cls(**conf)
    return config


@overload
def get(identifier: LossIdentifier) -> LossIdentifier:
    """Retrieve a Keras loss object from a standard loss identifier.

    Args:
        identifier: Loss instance, callable, configuration, or string identifier.

    Returns:
        LossIdentifier: Resolved loss instance, callable, or ``None``.
    """
    ...


@overload
def get(identifier: _LossIdT) -> LossIdentifier | _LossIdT:
    """Retrieve a Keras loss object or pass through an unrecognized identifier.

    Args:
        identifier: Arbitrary pass-through identifier value.

    Returns:
        LossIdentifier | _LossIdT: Resolved loss instance or unmodified ``identifier``.
    """
    ...


def get(identifier: LossIdentifier | _LossIdT) -> LossIdentifier | _LossIdT:
    """Retrieve a Keras loss object via an identifier.

    Args:
        identifier: Loss instance, callable, or string identifier.

    Returns:
        LossIdentifier | _LossIdT: Resolved loss instance, callable, or ``None``.
    """
    if identifier is None:
        return None
    if isinstance(identifier, str):
        low = identifier.lower()
        mapping: dict[str, type[Loss]] = {
            "mse": MeanSquaredError,
            "mean_squared_error": MeanSquaredError,
            "mae": MeanAbsoluteError,
            "mean_absolute_error": MeanAbsoluteError,
            "mape": MeanAbsolutePercentageError,
            "mean_absolute_percentage_error": MeanAbsolutePercentageError,
            "msle": MeanSquaredLogarithmicError,
            "mean_squared_logarithmic_error": MeanSquaredLogarithmicError,
            "categorical_crossentropy": CategoricalCrossentropy,
            "sparse_categorical_crossentropy": SparseCategoricalCrossentropy,
            "sparse_categorical_focal_crossentropy": SparseCategoricalFocalCrossentropy,
            "binary_crossentropy": BinaryCrossentropy,
            "binary_focal_crossentropy": BinaryFocalCrossentropy,
            "categorical_focal_crossentropy": CategoricalFocalCrossentropy,
            "hinge": Hinge,
            "squared_hinge": SquaredHinge,
            "categorical_hinge": CategoricalHinge,
            "huber": Huber,
            "kl_divergence": KLDivergence,
            "kullback_leibler_divergence": KLDivergence,
            "poisson": Poisson,
            "log_cosh": LogCosh,
            "logcosh": LogCosh,
            "cosine_similarity": CosineSimilarity,
            "dice": Dice,
            "tversky": Tversky,
            "ctc": CTC,
            "circle": Circle,
            "categorical_generalized_cross_entropy": CategoricalGeneralizedCrossEntropy,
        }
        if low in mapping:
            return mapping[low]()
        return identifier
    return identifier


def dice(y_true: TensorLike, y_pred: TensorLike, axis: int | tuple[int, ...] = -1) -> Tensor:
    """Compute functional Dice loss between ``y_true`` and ``y_pred``.

    Args:
        y_true: Ground-truth segmentation mask or binary targets.
        y_pred: Predicted probabilities or segmentation mask.
        axis: Axis or axes along which Dice overlap is computed.

    Returns:
        Tensor: Dice loss tensor.
    """
    yt, yp = as_eager_tensor(y_true), as_eager_tensor(y_pred)
    from ml_switcheroo_compiler.ops.nn.loss import dice_loss

    return as_eager_tensor(dice_loss(yt, yp, axis=axis))


def tversky(
    y_true: TensorLike, y_pred: TensorLike, alpha: float = 0.5, beta: float = 0.5
) -> Tensor:
    """Compute functional Tversky loss between ``y_true`` and ``y_pred``.

    Args:
        y_true: Ground-truth segmentation mask or binary targets.
        y_pred: Predicted probabilities or segmentation mask.
        alpha: False negative penalty weight.
        beta: False positive penalty weight.

    Returns:
        Tensor: Tversky loss tensor.
    """
    yt, yp = as_eager_tensor(y_true), as_eager_tensor(y_pred)
    from ml_switcheroo_compiler.ops.nn.loss import tversky_loss

    return as_eager_tensor(tversky_loss(yt, yp, alpha=alpha, beta=beta))


def ctc(y_true: TensorLike, y_pred: TensorLike) -> TensorLike | OpValue:
    """Compute functional Connectionist Temporal Classification (CTC) loss.

    Args:
        y_true: Ground-truth sequence labels.
        y_pred: Predicted sequence log-probabilities or logits.

    Returns:
        TensorLike | OpValue: CTC loss tensor.
    """
    yt, yp = as_eager_tensor(y_true), as_eager_tensor(y_pred)
    from ml_switcheroo_compiler.ops.creation import ones
    from ml_switcheroo_compiler.ops.nn.nlp import ctc_loss

    yt_b = parse_int_shape(yt.shape)[0] if yt.shape else 1
    yp_b = parse_int_shape(yp.shape)[0] if yp.shape else 1
    y_true_len = ones((yt_b,))
    y_pred_len = ones((yp_b,))
    return ctc_loss(yt, yp, y_true_len, y_pred_len)


def circle(
    y_true: TensorLike, y_pred: TensorLike, margin: float = 0.25, gamma: float = 256.0
) -> Tensor:
    """Compute functional Circle loss for metric learning embeddings.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: L2-normalized embedding predictions.
        margin: Relaxation margin around decision boundary.
        gamma: Scale factor for similarity scores.

    Returns:
        Tensor: Circle loss tensor.
    """
    yt, yp = as_eager_tensor(y_true), as_eager_tensor(y_pred)
    from ml_switcheroo_compiler.ops.nn.loss import circle_loss

    return as_eager_tensor(circle_loss(yt, yp, margin=margin, gamma=gamma))


def categorical_generalized_cross_entropy(y_true: TensorLike, y_pred: TensorLike) -> Tensor:
    """Compute functional Generalized Cross Entropy (GCE) loss.

    Args:
        y_true: One-hot ground-truth targets.
        y_pred: Predicted class probabilities.

    Returns:
        Tensor: Generalized Cross Entropy loss tensor.
    """
    yt, yp = as_eager_tensor(y_true), as_eager_tensor(y_pred)
    from ml_switcheroo_compiler.ops.nn.loss import (
        categorical_generalized_cross_entropy as gce,
    )

    return as_eager_tensor(gce(yt, yp))


__all__ = [
    "BinaryCrossentropy",
    "BinaryFocalCrossentropy",
    "CTC",
    "CategoricalCrossentropy",
    "CategoricalFocalCrossentropy",
    "CategoricalGeneralizedCrossEntropy",
    "CategoricalHinge",
    "Circle",
    "CosineSimilarity",
    "Dice",
    "Hinge",
    "Huber",
    "KLDivergence",
    "LogCosh",
    "Loss",
    "MeanAbsoluteError",
    "MeanAbsolutePercentageError",
    "MeanSquaredError",
    "MeanSquaredLogarithmicError",
    "Poisson",
    "Reduction",
    "SparseCategoricalCrossentropy",
    "SparseCategoricalFocalCrossentropy",
    "SquaredHinge",
    "Tversky",
    "binary_crossentropy",
    "binary_focal_crossentropy",
    "categorical_crossentropy",
    "categorical_focal_crossentropy",
    "categorical_generalized_cross_entropy",
    "categorical_hinge",
    "circle",
    "cosine_similarity",
    "ctc",
    "deserialize",
    "dice",
    "get",
    "hinge",
    "huber",
    "kl_divergence",
    "log_cosh",
    "mean_absolute_error",
    "mean_absolute_percentage_error",
    "mean_squared_error",
    "mean_squared_logarithmic_error",
    "poisson",
    "serialize",
    "sparse_categorical_crossentropy",
    "sparse_categorical_focal_crossentropy",
    "squared_hinge",
    "tversky",
]
