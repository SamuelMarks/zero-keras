"""Unit and behavioral tests for initializers coverage in zero_keras."""

from __future__ import annotations


def test_initializers_coverage() -> None:
    """Test ``initializers_coverage`` behavior and edge cases in ``test_initializers_coverage``."""
    from ml_switcheroo_compiler.core.dtype import DType

    from zero_keras import ops
    from zero_keras.core_layers import FloatDTypePolicy, KerasTensor
    from zero_keras.initializers import (
        Orthogonal,
        VarianceScaling,
        _get_dtype,
        _wrap,
        get,
    )
    from zero_keras.types import ConfigValue, TensorLike

    # 54, 61
    assert _get_dtype(DType.Float32) == DType.Float32
    assert _get_dtype("doesnotexist") == DType.Float32
    assert _get_dtype(FloatDTypePolicy("float32")) == DType.Float32

    # 69
    class DummyData:
        """Test helper class `DummyData` for initializers coverage."""

        id = 1

    class DummyTensorWithDataId:
        """Test helper class `DummyTensorWithDataId` for initializers coverage."""

        data = DummyData()
        shape = (1, 2)
        dtype = "float32"

    kt = _wrap(DummyTensorWithDataId())
    assert isinstance(kt, KerasTensor)

    # 165
    ortho = Orthogonal()
    res = ortho(shape=(2, 4))
    assert ops.shape(res) == (2, 4)

    # 255
    vs = VarianceScaling()
    res = vs(shape=(2, 2, 3, 4))
    assert ops.shape(res) == (2, 2, 3, 4)

    # 258
    res = vs(shape=(5,))
    assert ops.shape(res) == (5,)
    res = vs(shape=())
    assert ops.shape(res) == ()

    # 277-279
    vs_untrunc = VarianceScaling(distribution="untruncated_normal")
    res = vs_untrunc(shape=(2, 2))
    assert ops.shape(res) == (2, 2)

    # 477, 497
    assert type(get(None)).__name__ == "GlorotUniform"

    class DummyObj:
        """Callable initializer stub for `get()` passthrough testing."""

        def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
            """Return zero scalar for callable initializer protocol compliance.

            Args:
                *args: Positional tensor arguments.
                **kwargs: Keyword configuration arguments.

            Returns:
                TensorLike: Zero scalar.
            """
            _ = args, kwargs
            return 0

    obj = DummyObj()
    assert get(obj) is obj
    assert type(get("zeros")).__name__ == "Zeros"
    assert type(get("unknown")).__name__ == "GlorotUniform"
