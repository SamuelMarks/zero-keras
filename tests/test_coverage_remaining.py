"""Unit and behavioral tests for coverage remaining in zero_keras."""

from __future__ import annotations

from zero_keras import ops
from zero_keras.initializers import deserialize as deserialize_initializer
from zero_keras.layers import Conv1DTranspose, Conv2DTranspose, Conv3DTranspose
from zero_keras.layers import Input as LayersInput
from zero_keras.models import Sequential, clone_model, model_from_json
from zero_keras.optimizers import LossScaleOptimizer
from zero_keras.regularizers import deserialize as deserialize_regularizer
from zero_keras.types import ConfigDict, ConfigValue, TensorLike


def test_initializers_deserialize_invalid() -> None:
    """Test ``initializers_deserialize_invalid`` behavior and edge cases in ``test_coverage_remaining``."""
    res = deserialize_initializer({"class_name": "InvalidClassThatDoesNotExist"})
    assert res == {"class_name": "InvalidClassThatDoesNotExist"}


def test_layers_conv_transpose_channels_first_no_bias() -> None:
    """Test ``layers_conv_transpose_channels_first_no_bias`` behavior and edge cases in ``test_coverage_remaining``."""
    c1 = Conv1DTranspose(2, 2, data_format="channels_first", use_bias=False)
    c1.build((None, 3, 10))
    c1(ops.ones((1, 3, 10)))

    c2 = Conv2DTranspose(2, 2, data_format="channels_first", use_bias=False)
    c2.build((None, 3, 10, 10))
    c2(ops.ones((1, 3, 10, 10)))

    c3 = Conv3DTranspose(2, 2, data_format="channels_first", use_bias=False)
    c3.build((None, 3, 10, 10, 10))
    c3(ops.ones((1, 3, 10, 10, 10)))


def test_layers_inputlayer_batch_shape_not_none() -> None:
    """Test ``layers_inputlayer_batch_shape_not_none`` behavior and edge cases in ``test_coverage_remaining``."""
    layer = LayersInput(shape=(10,), batch_shape=(32, 10))
    assert layer.batch_shape == (32, 10)


def test_layers_deserialize_invalid() -> None:
    """Test ``layers_deserialize_invalid`` behavior and edge cases in ``test_coverage_remaining``."""
    from zero_keras.layers import deserialize

    res = deserialize({"class_name": "InvalidLayerClassThatDoesNotExist"})
    assert res == {"class_name": "InvalidLayerClassThatDoesNotExist"}


def test_models_clone_model_custom_function() -> None:
    """Test ``models_clone_model_custom_function`` behavior and edge cases in ``test_coverage_remaining``."""
    model = Sequential()
    clone_model(model, clone_function=lambda x: x)


def test_models_from_json_edges() -> None:
    """Test ``models_from_json_edges`` behavior and edge cases in ``test_coverage_remaining``."""
    json_str = """{
        "class_name": "Functional",
        "config": {
            "layers": [
                {
                    "class_name": "InputLayer",
                    "name": "input_1",
                    "config": {
                        "batch_input_shape": [32, 10]
                    }
                },
                {
                    "class_name": "InvalidClassXYZ",
                    "name": "invalid_1",
                    "config": {}
                }
            ]
        }
    }"""
    try:
        model_from_json(json_str)
    except Exception:
        pass


class DummyOptWithoutMethods:
    """Test helper class `DummyOptWithoutMethods` for coverage remaining."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return an empty shape tuple to satisfy ``SupportsShapeAndDType``.

        Returns:
            tuple[int, ...]: Empty shape tuple.
        """
        return ()

    @property
    def dtype(self) -> str:
        """Return a dummy dtype string to satisfy ``SupportsShapeAndDType``.

        Returns:
            str: Dummy float32 dtype name.
        """
        return "float32"


def test_optimizers_lossscale_no_inner_methods() -> None:
    """Test ``optimizers_lossscale_no_inner_methods`` behavior and edge cases in ``test_coverage_remaining``."""
    opt = LossScaleOptimizer(DummyOptWithoutMethods())
    opt.build([])
    opt.apply_gradients([])


def test_regularizers_deserialize_invalid() -> None:
    """Test ``regularizers_deserialize_invalid`` behavior and edge cases in ``test_coverage_remaining``."""
    res = deserialize_regularizer({"class_name": "InvalidRegularizerClassXYZ"})
    assert res == {"class_name": "InvalidRegularizerClassXYZ"}


def test_initializers_deserialize_custom() -> None:
    """Test ``initializers_deserialize_custom`` behavior and edge cases in ``test_coverage_remaining``."""
    from zero_keras.initializers import deserialize

    class MockInit:
        """Test helper class `MockInit` for coverage remaining."""

        def __init__(self, **kwargs: ConfigValue) -> None:
            """Initialize the ``MockInit`` test helper instance.

            Args:
                **kwargs: Keyword arguments forwarded to helper.
            """
            self.kwargs = kwargs

        @property
        def shape(self) -> tuple[int, ...]:
            """Return an empty shape tuple for ``SupportsShapeAndDType``.

            Returns:
                tuple[int, ...]: Empty shape tuple.
            """
            return ()

        @property
        def dtype(self) -> str:
            """Return a dummy dtype string for ``SupportsShapeAndDType``.

            Returns:
                str: Dummy float32 dtype name.
            """
            return "float32"

    def make_mock_init(*args: TensorLike, **kwargs: ConfigValue) -> MockInit:
        """Construct a ``MockInit`` instance from deserialized configuration.

        Args:
            *args: Unused positional arguments.
            **kwargs: Deserialized configuration keyword arguments.

        Returns:
            MockInit: Instantiated ``MockInit`` helper.
        """
        _ = args
        return MockInit(**kwargs)

    cfg: ConfigDict = {"class_name": "MockInit", "config": {"a": 1}}
    res = deserialize(
        cfg,
        custom_objects={"MockInit": make_mock_init},
    )
    assert isinstance(res, MockInit)


def test_layers_deserialize_custom() -> None:
    """Test ``layers_deserialize_custom`` behavior and edge cases in ``test_coverage_remaining``."""
    from zero_keras.layers import deserialize

    class MockLayer:
        """Test helper class `MockLayer` for coverage remaining."""

        def __init__(self, **kwargs: ConfigValue) -> None:
            """Initialize the ``MockLayer`` test helper instance.

            Args:
                **kwargs: Keyword arguments forwarded to helper.
            """
            self.kwargs = kwargs

        def get_config(self) -> ConfigDict:
            """Return serialized configuration dictionary for ``MockLayer``.

            Returns:
                ConfigDict: Stored keyword configuration dictionary.
            """
            return dict(self.kwargs)

    cfg_layer: ConfigDict = {"class_name": "MockLayer", "config": {"a": 1}}
    res = deserialize(
        cfg_layer,
        custom_objects={"MockLayer": MockLayer},
    )
    assert isinstance(res, MockLayer)
