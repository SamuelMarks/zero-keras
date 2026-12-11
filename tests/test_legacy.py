"""Comprehensive tests for ``zero_keras.legacy`` and ``zero_keras.optimizers.legacy``."""

from __future__ import annotations

from zero_keras import legacy, optimizers
from zero_keras.optimizers import legacy as opt_legacy
from zero_keras.types import ConfigDict, ConfigValue, TensorLike


def test_legacy() -> None:
    """Verify legacy saving and legacy optimizer aliases."""
    assert legacy.saving.deserialize_keras_object("test") == "test"

    class Dummy:
        """Dummy callable class without ``get_config`` for legacy serialization testing."""

        def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
            """Return zero scalar so ``Dummy`` satisfies ``SupportsCall``.

            Args:
                *args: Ignored positional arguments.
                **kwargs: Ignored keyword arguments.

            Returns:
                TensorLike: Zero scalar.
            """
            _ = args, kwargs
            return 0.0

    assert legacy.saving.serialize_keras_object(Dummy()) == {"class_name": "Dummy"}

    from zero_keras import layers
    from zero_keras.saving import registry

    dense = layers.Dense(units=4)
    serialized = legacy.saving.serialize_keras_object(dense)
    assert serialized["class_name"] == "Dense"
    assert "config" in serialized
    reconstructed = legacy.saving.deserialize_keras_object(serialized)
    assert isinstance(reconstructed, layers.Dense)
    assert reconstructed.units == 4

    nested_wrapped = legacy.saving.deserialize_keras_object(
        {
            "class_name": "TimeDistributed",
            "config": {
                "layer": {"class_name": "Dense", "config": {"units": 2}},
            },
        }
    )
    assert isinstance(nested_wrapped, layers.TimeDistributed)

    def _make_identity(*args: TensorLike, **kwargs: ConfigValue) -> layers.Identity:
        """Construct an ``Identity`` layer for custom registry tests.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Layer configuration keyword arguments.

        Returns:
            layers.Identity: Constructed identity layer.
        """
        _ = args
        return layers.Identity(**kwargs)

    registry.register_class("custom_cat", "CustomRegistered", _make_identity)
    assert registry.lookup_class("custom_cat", "CustomRegistered") is _make_identity
    assert registry.lookup_class("other_cat", "CustomRegistered") is _make_identity
    assert registry.lookup_class("other_cat", "NonExistentClass") is None

    def _custom_str_fn(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Return sentinel bytes for string custom_objects lookup.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            TensorLike: Byte-string sentinel result.
        """
        _ = args, kwargs
        return b"str_res"

    def _custom_dict_fn(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Return sentinel bytes for dict custom_objects lookup.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Configuration keyword arguments.

        Returns:
            TensorLike: Byte-string sentinel result.
        """
        _ = args, kwargs
        return b"fn_result"

    assert isinstance(legacy.saving.deserialize_keras_object("Identity"), layers.Identity)
    assert legacy.saving.deserialize_keras_object(None) is None
    assert legacy.saving.deserialize_keras_object({"no_class_name": 1}) == {"no_class_name": 1}
    assert (
        legacy.saving.deserialize_keras_object(
            "CustomStr", custom_objects={"CustomStr": _custom_str_fn}
        )
        == b"str_res"
    )
    assert (
        legacy.saving.deserialize_keras_object(
            "CustomNonCall", custom_objects={"CustomNonCall": 123}
        )
        == "CustomNonCall"
    )
    assert (
        legacy.saving.deserialize_keras_object(
            {"class_name": "CustomFn", "config": {}},
            custom_objects={"CustomFn": _custom_dict_fn},
        )
        == b"fn_result"
    )
    assert legacy.saving.deserialize_keras_object(
        {"class_name": "CustomNonCall", "config": {}},
        custom_objects={"CustomNonCall": 123},
    ) == {"class_name": "CustomNonCall", "config": {}}

    class CustomCallableOnly:
        """Callable constructor without ``from_config``."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return empty shape tuple.

            Returns:
                tuple[int, ...]: Empty shape tuple.
            """
            return ()

        @property
        def dtype(self) -> str:
            """Return default float32 dtype string.

            Returns:
                str: Dtype string.
            """
            return "float32"

        def __init__(self, *args: TensorLike, **kwargs: ConfigValue) -> None:
            """Initialize CustomCallableOnly.

            Args:
                *args: Ignored positional arguments.
                **kwargs: Keyword arguments.
            """
            _ = args
            self.kwargs = kwargs

    class CustomSerializableClass(CustomCallableOnly):
        """Custom serializable class exposing ``get_config`` and ``from_config``."""

        def get_config(self) -> ConfigDict:
            """Return serializable configuration dictionary.

            Returns:
                ConfigDict: Stored keyword configuration.
            """
            return dict(self.kwargs)

        @classmethod
        def from_config(cls, config: ConfigDict) -> CustomSerializableClass:
            """Reconstruct ``CustomSerializableClass`` from ``config``.

            Args:
                config: Configuration dictionary.

            Returns:
                CustomSerializableClass: Reconstructed instance.
            """
            return cls(**config)

    registry.register_class("layers", "CustomCallableOnly", CustomCallableOnly)
    assert isinstance(
        legacy.saving.deserialize_keras_object({"class_name": "CustomCallableOnly", "config": {}}),
        CustomCallableOnly,
    )
    assert isinstance(
        legacy.saving.deserialize_keras_object(
            {"class_name": "CustomSerializableClass", "config": {}},
            custom_objects={"CustomSerializableClass": CustomSerializableClass},
        ),
        CustomSerializableClass,
    )

    assert opt_legacy.SGD is optimizers.SGD
    assert opt_legacy.Adagrad is optimizers.Adagrad
    assert opt_legacy.Adam is optimizers.Adam
    assert opt_legacy.Ftrl is optimizers.Ftrl
    assert opt_legacy.Optimizer is optimizers.Optimizer
    assert opt_legacy.RMSprop is optimizers.RMSprop
