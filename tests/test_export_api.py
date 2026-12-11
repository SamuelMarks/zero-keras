"""Module `test_export_api` for zero_keras."""

from __future__ import annotations

from zero_keras.export import export_api
from zero_keras.types import ConfigValue, TensorLike


def test_export_archive() -> None:
    """Test export_archive."""
    archive = export_api.ExportArchive()
    assert archive.non_trainable_variables == []
    assert archive.trainable_variables == []
    assert archive.variables == []

    def dummy_fn(*args: TensorLike, **kwargs: ConfigValue) -> None:
        """No-op export archive endpoint callable used to verify endpoint registration.

        Args:
            *args: Positional tensor arguments passed to the endpoint.
            **kwargs: Keyword configuration options passed to the endpoint.
        """
        _ = args, kwargs

    archive.track_and_add_endpoint("dummy", dummy_fn)
    assert archive.endpoints["dummy"] == dummy_fn
    assert id(dummy_fn) in archive.trackables
