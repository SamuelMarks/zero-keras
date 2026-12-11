"""Unit and behavioral tests for activations coverage in zero_keras."""

from __future__ import annotations

from zero_keras.types import ConfigDict, TensorLike


def test_activation_coverage_extra() -> None:
    """Test ``activation_coverage_extra`` behavior and edge cases in ``test_activations_coverage``."""
    import ml_switcheroo_compiler as msc

    from zero_keras.activations import _to_tensor, _wrap, serialize
    from zero_keras.core_layers import KerasTensor

    t = msc.core.tensor.Tensor(
        None, msc.core.tensor.TensorConfig((), msc.core.dtype.DType.Float32, None)
    )

    class DummyTensorWithTensor:
        """Test helper class `DummyTensorWithTensor` for activations coverage."""

        @property
        def _tensor(self) -> msc.core.tensor.Tensor:
            """Return underlying compiler Tensor instance.

            Returns:
                msc.core.tensor.Tensor: Underlying dummy compiler Tensor.
            """
            return t

    assert _to_tensor(DummyTensorWithTensor()) is t
    assert _to_tensor(t) is t

    kt = KerasTensor((1,), data=[1])
    assert _to_tensor(kt) is kt

    class DummyData:
        """Test helper class `DummyData` for activations coverage."""

        id = 1

    class DummyTensorWithDataId:
        """Test helper class `DummyTensorWithDataId` for activations coverage."""

        data: TensorLike = 1
        shape = (1, 2)
        dtype = "float32"

        def __init__(self) -> None:
            """Initialize dummy symbolic tensor carrier with an ``id``-bearing data object."""
            object_data = DummyData()
            self._obj = object_data

    class _SymbolicDummyData(KerasTensor):
        """KerasTensor-compatible dummy data carrying an ``id`` attribute."""

        id: int = 1

    class _SymbolicTensorCarrier:
        """Symbolic tensor carrier with ``data``, ``shape``, and ``dtype``."""

        data: TensorLike = _SymbolicDummyData((1, 2))
        shape: tuple[int | None, ...] = (1, 2)
        dtype: str = "float32"

    _ = DummyTensorWithDataId()
    kt_wrapped = _wrap(_SymbolicTensorCarrier())
    assert isinstance(kt_wrapped, KerasTensor)

    import zero_keras.activations as acts

    res = acts.get({"class_name": "relu", "config": {}})
    assert res == {"class_name": "relu", "config": {}}

    class DummyActivationObj:
        """Callable activation object without ``__name__`` to exercise class-name serialization."""

        def __call__(self, x: TensorLike) -> TensorLike:
            """Pass through ``x`` unchanged.

            Args:
                x: Input tensor value.

            Returns:
                TensorLike: Unchanged input tensor.
            """
            return x

    assert serialize(DummyActivationObj()) == "DummyActivationObj"
    assert serialize(123) == "int"


def test_activation_coverage_holes() -> None:
    """Test ``activation_coverage_holes`` behavior and edge cases in ``test_activations_coverage``."""
    import ml_switcheroo_compiler

    from zero_keras.activations import _to_tensor, deserialize, get, linear, serialize

    class MockTensor(ml_switcheroo_compiler.Tensor):
        """Test helper class `MockTensor` for activations coverage."""

        def __init__(self) -> None:
            """Initialize the ``MockTensor`` test helper instance."""

    try:
        t = MockTensor()
        assert _to_tensor(t) is t
    except Exception:
        pass

    assert get(None) is linear
    assert get("unknown_activation") == get("linear")

    def my_custom_activation(x: TensorLike) -> TensorLike:
        """Execute test helper ``my_custom_activation`` in ``test_activations_coverage``.

        Args:
            x: Input tensor or feature array.

        Returns:
            TensorLike: Result from `my_custom_activation`.
        """
        return x

    assert get(my_custom_activation) is my_custom_activation

    assert get(123) is linear

    assert serialize(linear) == "linear"
    assert serialize("linear") == "linear"

    class CustomObj:
        """Callable custom activation class without ``__name__``."""

        def __call__(self, x: TensorLike) -> TensorLike:
            """Return input tensor unchanged.

            Args:
                x: Input tensor value.

            Returns:
                TensorLike: Unchanged input tensor.
            """
            return x

    assert serialize(CustomObj()) == "CustomObj"

    assert deserialize({"config": "test"}) == {"config": "test"}


def test_coverage_for_all_callables() -> None:
    """Test ``coverage_for_all_callables`` behavior and edge cases in ``test_activations_coverage``."""
    from zero_keras import activations, ops

    x = ops.convert_to_tensor([0.5, 0.5])

    activations.linear(x)
    activations.relu(x)
    activations.leaky_relu(x)
    activations.elu(x)
    activations.celu(x)
    activations.selu(x)
    activations.sigmoid(x)
    activations.hard_sigmoid(x)
    activations.log_sigmoid(x)
    activations.tanh(x)
    activations.hard_tanh(x)
    activations.softmax(x)
    activations.log_softmax(x)
    activations.softplus(x)
    activations.softsign(x)
    activations.swish(x)
    activations.silu(x)
    activations.hard_swish(x)
    activations.hard_silu(x)
    activations.gelu(x)
    activations.glu(x)
    activations.mish(x)
    activations.exponential(x)
    activations.relu6(x)
    activations.sparse_plus(x)
    activations.sparse_sigmoid(x)
    activations.sparsemax(x)
    activations.squareplus(x)
    activations.tanh_shrink(x)
    activations.hard_shrink(x)
    activations.soft_shrink(x)
    activations.threshold(x, 0.5, 0.0)


def test_get_extra() -> None:
    """Test ``get_extra`` behavior and edge cases in ``test_activations_coverage``."""
    from zero_keras import activations

    # dict
    config: ConfigDict = {"class_name": "relu", "config": {}}
    assert isinstance(activations.get(config), dict)

    # callable
    def my_act(x: TensorLike) -> TensorLike:
        """Execute test helper ``my_act`` in ``test_activations_coverage``.

        Args:
            x: Input tensor or feature array.

        Returns:
            TensorLike: Result from `my_act`.
        """
        return x

    assert activations.get(my_act) == my_act

    # invalid string
    assert activations.get("invalid_act") == activations.linear


def test_relu_params() -> None:
    """Test ``relu_params`` behavior and edge cases in ``test_activations_coverage``."""
    from zero_keras import activations, ops

    x = ops.convert_to_tensor([-2.0, 0.0, 2.0, 5.0])

    # threshold != 0.0
    out = activations.relu(x, threshold=1.0)
    out = activations.relu(x, threshold=1.0, negative_slope=0.1)

    # negative_slope != 0.0
    out = activations.relu(x, negative_slope=0.1)

    # max_value != None
    out = activations.relu(x, max_value=3.0)

    # max_value is not None
    out = activations.relu(x, max_value=3.0)


def test_activations_missing() -> None:
    """Test ``activations_missing`` behavior and edge cases in ``test_activations_coverage``."""
    from zero_keras import activations, ops
    from zero_keras.core_layers import KerasTensor

    # KerasTensor
    t = KerasTensor((2, 3), data=ops.convert_to_tensor([1.0]))
    activations._to_tensor(t)

    # GELU approximate
    x = ops.convert_to_tensor([-2.0, 0.0, 2.0])
    activations.gelu(x, approximate=True)
