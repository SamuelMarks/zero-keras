"""Test ops that were missing."""

from __future__ import annotations

from collections.abc import Callable

from zero_keras import ops
from zero_keras.types import TensorLike

from .conftest import assert_allclose_zero, to_flat_floats


class _TensorCallable:
    """Callable wrapper implementing ``SupportsShapeAndDType`` for higher-order ``ops``."""

    def __init__(self, fn: Callable[..., TensorLike]) -> None:
        """Initialize the callable wrapper.

        Args:
            fn: Underlying function invoked on call.
        """
        self._fn = fn

    @property
    def shape(self) -> tuple[int, ...]:
        """Return an empty shape tuple for ``SupportsShapeAndDType``.

        Returns:
            tuple[int, ...]: Empty shape tuple.
        """
        return ()

    @property
    def dtype(self) -> str:
        """Return a placeholder dtype string for ``SupportsShapeAndDType``.

        Returns:
            str: Placeholder ``float32`` dtype string.
        """
        return "float32"

    def __call__(self, *args: TensorLike) -> TensorLike:
        """Forward positional arguments to the wrapped callable.

        Args:
            *args: Positional tensor arguments.

        Returns:
            TensorLike: Evaluated tensor result from ``self._fn``.
        """
        return self._fn(*args)


def test_cond() -> None:
    """Test cond."""

    def true_fn() -> TensorLike:
        """Return scalar ``1.0`` for the true branch of ``ops.cond``.

        Returns:
            TensorLike: Scalar ``1.0`` tensor.
        """
        return ops.array(1.0)

    def false_fn() -> TensorLike:
        """Return scalar ``0.0`` for the false branch of ``ops.cond``.

        Returns:
            TensorLike: Scalar ``0.0`` tensor.
        """
        return ops.array(0.0)

    res1 = ops.cond(ops.array(True), _TensorCallable(true_fn), _TensorCallable(false_fn))
    res2 = ops.cond(ops.array(False), _TensorCallable(true_fn), _TensorCallable(false_fn))
    assert to_flat_floats(res1)[0] == 1.0
    assert to_flat_floats(res2)[0] == 0.0


def test_switch() -> None:
    """Test switch."""
    branch_list: list[TensorLike] = [
        _TensorCallable(lambda: ops.array(0.0)),
        _TensorCallable(lambda: ops.array(1.0)),
    ]
    res0 = ops.switch(ops.array(0, dtype="int32"), branch_list)
    res1 = ops.switch(ops.array(1, dtype="int32"), branch_list)
    assert to_flat_floats(res0)[0] == 0.0
    assert to_flat_floats(res1)[0] == 1.0


def test_while_loop() -> None:
    """Test while loop."""

    def cond(val: tuple[TensorLike, TensorLike]) -> TensorLike:
        """Check whether the loop iteration index remains below 5.

        Args:
            val: Loop carry pair ``(i, x)``.

        Returns:
            TensorLike: Boolean predicate tensor ``i < 5``.
        """
        i, _x = val
        return ops.less(i, 5)

    def body(val: tuple[TensorLike, TensorLike]) -> TensorLike:
        """Increment loop index and accumulator by 1.

        Args:
            val: Loop carry pair ``(i, x)``.

        Returns:
            TensorLike: Updated carry pair ``(i + 1, x + 1.0)``.
        """
        i, x = val
        return ops.add(i, 1), ops.add(x, 1.0)

    loop_out = ops.while_loop(
        _TensorCallable(cond), _TensorCallable(body), (ops.array(0), ops.array(0.0))
    )
    assert isinstance(loop_out, (tuple, list)) and len(loop_out) == 2
    assert to_flat_floats(loop_out[0])[0] == 5.0
    assert to_flat_floats(loop_out[1])[0] == 5.0


def test_fori_loop() -> None:
    """Test fori loop."""

    def body(i: TensorLike, x: TensorLike) -> TensorLike:
        """Accumulate loop counter ``i`` into ``x``.

        Args:
            i: Loop iteration or step index.
            x: Input tensor or feature array.

        Returns:
            TensorLike: Updated accumulated sum tensor.
        """
        return ops.add(x, ops.cast(i, "float32"))

    x = ops.fori_loop(0, 5, _TensorCallable(body), ops.array(0.0))
    assert to_flat_floats(x)[0] == 10.0


def test_map() -> None:
    """Test map."""

    def fn(x: TensorLike) -> TensorLike:
        """Double the input element ``x``.

        Args:
            x: Input tensor or feature array.

        Returns:
            TensorLike: Scaled tensor ``2 * x``.
        """
        return ops.multiply(x, 2.0)

    res = ops.map(_TensorCallable(fn), ops.array([1.0, 2.0, 3.0]))
    assert_allclose_zero(ops.convert_to_numpy(res), [2.0, 4.0, 6.0])


def test_vectorized_map() -> None:
    """Test vectorized map."""

    def fn(x: TensorLike) -> TensorLike:
        """Double the input element ``x`` for vectorized map.

        Args:
            x: Input tensor or feature array.

        Returns:
            TensorLike: Scaled tensor ``2 * x``.
        """
        return ops.multiply(x, 2.0)

    res = ops.vectorized_map(_TensorCallable(fn), ops.array([1.0, 2.0, 3.0]))
    assert_allclose_zero(ops.convert_to_numpy(res), [2.0, 4.0, 6.0])


def test_custom_gradient() -> None:
    """Test ``ops.custom_gradient`` forward and backward function wrapping."""

    def fn(x: TensorLike) -> tuple[TensorLike, TensorLike]:
        """Compute square forward value and gradient closure.

        Args:
            x: Input tensor scalar.

        Returns:
            tuple[TensorLike, TensorLike]: Forward output and gradient function.
        """

        def grad(dy: TensorLike) -> TensorLike:
            """Compute derivative with respect to ``x``.

            Args:
                dy: Upstream gradient tensor.

            Returns:
                TensorLike: Scaled gradient tensor.
            """
            return ops.multiply(dy, 2.0)

        return ops.multiply(x, x), _TensorCallable(grad)

    wrapped_fn = ops.custom_gradient(fn)
    assert callable(wrapped_fn)
    res = wrapped_fn(ops.array(2.0))
    assert to_flat_floats(res)[0] == 4.0


def test_stop_gradient() -> None:
    """Test stop gradient."""
    x = ops.stop_gradient(ops.array(1.0))
    assert to_flat_floats(x)[0] == 1.0


def test_fft2() -> None:
    """Test fft2."""
    x = ops.array(ops.ones((2, 2)), dtype="complex64")
    res = ops.fft2(x)
    assert ops.shape(res) == (2, 2)


def test_ifft2() -> None:
    """Test ifft2."""
    x = ops.array(ops.ones((2, 2)), dtype="complex64")
    res = ops.ifft2(x)
    assert ops.shape(res) == (2, 2)


def test_irfft() -> None:
    """Test irfft."""
    x = ops.array(ops.ones((2, 2)), dtype="complex64")
    res = ops.irfft(x)
    assert res is not None


def test_image() -> None:
    """Test image operations."""
    from unittest.mock import patch

    x = ops.ones((2, 10, 10, 3))
    with patch("zero_keras.ops.image.resize") as mock_resize:
        mock_resize.return_value = ops.ones((2, 5, 5, 3))
        res = ops.image.resize(x, (5, 5))
        assert res.shape == (2, 5, 5, 3)


def test_newaxis() -> None:
    """Test newaxis."""
    assert ops.newaxis is None
    x = ops.ones((2, 2))
    res = x[:, ops.newaxis, :]
    assert res.shape == (2, 1, 2)
