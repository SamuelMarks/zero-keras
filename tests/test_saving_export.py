"""Unit and behavioral tests for saving export in zero_keras."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

from zero_keras.core_layers import Model
from zero_keras.export import export_api
from zero_keras.ops.core import as_eager_tensor
from zero_keras.saving import saving_api
from zero_keras.tensors import Variable
from zero_keras.types import ConfigDict, ConfigValue, TensorLike


def test_saving_model() -> None:
    """Test ``saving_model`` behavior and edge cases in ``test_saving_export``."""
    model = Model()
    with mock.patch("ml_switcheroo_compiler.serialization.save_model") as mock_save:
        saving_api.save_model(model, "test.keras", overwrite=False, zipped=True)
        mock_save.assert_called_once_with(model, "test.keras", overwrite=False, zipped=True)


def test_loading_model() -> None:
    """Test ``loading_model`` behavior and edge cases in ``test_saving_export``."""
    dummy_loaded = saving_api.LoadedModel({})
    with mock.patch(
        "ml_switcheroo_compiler.serialization.load_model", return_value=dummy_loaded
    ) as mock_load:
        res = saving_api.load_model(
            "test.keras", custom_objects={"A": 1}, compile=False, safe_mode=False
        )
        assert res is dummy_loaded
        mock_load.assert_called_once_with(
            "test.keras", custom_objects={"A": 1}, compile=False, safe_mode=False
        )


def test_decorators_and_scopes() -> None:
    """Test ``decorators_and_scopes`` behavior and edge cases in ``test_saving_export``."""

    @saving_api.register_keras_serializable(package="P", name="N")
    class A:
        """Test helper class `A` for saving export."""

    assert A.__name__ == "A"

    with saving_api.custom_object_scope():
        pass


def test_export_archive(tmp_path: Path) -> None:
    """Test ``export_archive`` behavior and edge cases in ``test_saving_export``.

    Args:
        tmp_path: Temporary directory fixture.
    """
    archive = export_api.ExportArchive()

    class Res:
        """Test helper class `Res` for saving export."""

        def get_config(self) -> ConfigDict:
            """Return empty configuration dictionary for ``SupportsGetConfig``.

            Returns:
                ConfigDict: Empty configuration dictionary.
            """
            return {}

    res = Res()
    archive.track(res)
    assert id(res) in archive.trackables

    def _identity_endpoint(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike | None:
        """Return the first positional tensor argument passed to the endpoint.

        Args:
            *args: Positional tensor arguments forwarded to the endpoint.
            **kwargs: Keyword configuration options forwarded to the endpoint.

        Returns:
            TensorLike | None: First positional tensor or ``None``.
        """
        _ = kwargs
        return args[0] if args else None

    archive.add_endpoint("ep", _identity_endpoint)
    assert "ep" in archive.endpoints

    archive.write_out(str(tmp_path / "path"))
    archive.add_variable_collection("vars", [])


def test_layer_weights() -> None:
    """Test ``layer_weights`` behavior and edge cases in ``test_saving_export``."""
    model = Model()

    w1 = Variable(0.0, shape=())
    model._weights = [w1]

    with mock.patch("ml_switcheroo_compiler.serialization.save_weights") as mock_save:
        model.save_weights("test.weights.h5", overwrite=False, save_format="h5")
        mock_save.assert_called_once()

    with mock.patch(
        "ml_switcheroo_compiler.serialization.load_weights",
        return_value={"weight_0": 42},
    ) as mock_load:
        model.load_weights("test.weights.h5")
        mock_load.assert_called_once()
        assert w1.value is not None
        assert int(as_eager_tensor(w1.value).item()) == 42

    model._weights = []
    with mock.patch(
        "ml_switcheroo_compiler.serialization.load_weights",
        return_value={"weight_0": 42},
    ) as mock_load:
        model.load_weights("test.weights.h5")
        mock_load.assert_called_once()


def test_export_archive_methods() -> None:
    """Test ``export_archive_methods`` behavior and edge cases in ``test_saving_export``."""
    from zero_keras.export.export_api import ExportArchive

    def _noop_endpoint(*args: TensorLike, **kwargs: ConfigValue) -> None:
        """No-op endpoint callable used to verify ``track_and_add_endpoint``.

        Args:
            *args: Positional tensor arguments forwarded to the endpoint.
            **kwargs: Keyword configuration options forwarded to the endpoint.
        """
        _ = args, kwargs

    archive = ExportArchive()
    assert archive.non_trainable_variables == []
    archive.track_and_add_endpoint("test", _noop_endpoint)
    assert archive.trainable_variables == []
    assert archive.variables == []
