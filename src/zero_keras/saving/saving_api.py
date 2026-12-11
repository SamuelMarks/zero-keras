"""Saving and serialization APIs for zero_keras.

Provides ``save_model``, ``load_model``, ``save_weights``, ``load_weights``,
``KerasFileEditor``, and custom object registration utilities backed by
``ml_switcheroo_compiler.serialization``.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import zipfile

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
import ml_switcheroo_compiler.serialization as msc_serialization
from ml_switcheroo_compiler.serialization import (
    ArchiveFileEditor,
    ArchiveSerializationContext,
    CustomObjectScope,
    LoadedModel,
    _read_h5_from_zip,
    _write_archive_zip,
    custom_object_scope,
    deserialize_object as deserialize_keras_object,
    get_custom_objects,
    get_registered_name,
    get_registered_object,
    load_weights,
    register_serializable as register_keras_serializable,
    save_weights,
    serialize_object as serialize_keras_object,
)

from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ConfigDict,
    ConfigValue,
    TensorLike,
    VariablesCarrierProtocol,
)

_ArchiveEntryValue = str | int | float | bool | list[OpValue] | dict[str, OpValue]


def _to_op_value(val: ConfigValue) -> OpValue:
    """Convert a ``ConfigValue`` recursively into a compiler ``OpValue``.

    Args:
        val: Configuration value to normalize.

    Returns:
        OpValue: Normalized compiler ``OpValue``.
    """
    return (
        val
        if isinstance(val, (int, float, bool, str)) or val is None
        else (
            [_to_op_value(item) for item in val]
            if isinstance(val, (list, tuple))
            else (
                {str(k): _to_op_value(v) for k, v in val.items()}
                if isinstance(val, dict)
                else str(val)
            )
        )
    )


def _to_archive_dict(cfg: Mapping[str, ConfigValue]) -> dict[str, _ArchiveEntryValue]:
    """Convert a ``ConfigDict`` into an ``ArchiveSerializationContext`` compatible mapping.

    Args:
        cfg: Source configuration mapping.

    Returns:
        dict[str, _ArchiveEntryValue]: Archive-serializable dictionary.
    """
    out: dict[str, _ArchiveEntryValue] = {}
    for k, v in cfg.items():
        out[str(k)] = (
            v
            if isinstance(v, (str, int, float, bool))
            else (
                [_to_op_value(item) for item in v]
                if isinstance(v, (list, tuple))
                else (
                    {str(sk): _to_op_value(sv) for sk, sv in v.items()}
                    if isinstance(v, dict)
                    else ("" if v is None else str(v))
                )
            )
        )
    return out


class KerasFileEditor(ArchiveFileEditor):
    """Interactive editor for inspecting and mutating ``.keras`` and ``.weights.h5`` archives."""

    def __init__(self, filepath: str | Path) -> None:
        """Initialize ``KerasFileEditor`` and load any existing weight hierarchy from ``filepath``.

        Args:
            filepath: Path to a ``.keras`` zip archive or ``.weights.h5`` weights file.
        """
        path_str = str(filepath)
        super().__init__(path_str)
        self.config_dict: ConfigDict = {}
        self.metadata_dict: ConfigDict = {}
        self.weights_dict: dict[str, dict[str, Tensor]] = {}
        target = Path(path_str)
        if target.is_file() and zipfile.is_zipfile(path_str):
            with zipfile.ZipFile(path_str, "r") as zf:
                names = set(zf.namelist())
                if "config.json" in names:
                    raw_cfg = json.loads(zf.read("config.json").decode("utf-8"))
                    if isinstance(raw_cfg, dict):
                        self.config_dict = dict(raw_cfg)
                if "metadata.json" in names:
                    raw_meta = json.loads(zf.read("metadata.json").decode("utf-8"))
                    if isinstance(raw_meta, dict):
                        self.metadata_dict = dict(raw_meta)
                if "model.weights.h5" in names:
                    flat_weights = _read_h5_from_zip(zf, "model.weights.h5")
                    for full_key, val in flat_weights.items():
                        obj_name, _, w_name = full_key.rpartition("/")
                        group = obj_name if obj_name else "root"
                        leaf = w_name if w_name else full_key
                        self.weights_dict.setdefault(group, {})[leaf] = as_eager_tensor(val)
        elif target.is_file():
            loaded = load_weights(path_str)
            if isinstance(loaded, dict):
                for full_key, val in loaded.items():
                    obj_name, _, w_name = str(full_key).rpartition("/")
                    group = obj_name if obj_name else "root"
                    leaf = w_name if w_name else str(full_key)
                    self.weights_dict.setdefault(group, {})[leaf] = as_eager_tensor(val)

    def summary(self) -> str:
        """Format a human-readable summary of objects and weight shapes in the archive.

        Returns:
            str: Multi-line summary of stored objects and their weight tensors.
        """
        lines: list[str] = [f"KerasFileEditor({self.filepath})"]
        for obj_name in sorted(self.weights_dict.keys()):
            lines.append(f"  {obj_name}:")
            for w_name, tensor in sorted(self.weights_dict[obj_name].items()):
                lines.append(f"    {w_name}: shape={tensor.shape}, dtype={tensor.dtype}")
        return "\n".join(lines)

    def compare(self, reference_model: TensorLike | VariablesCarrierProtocol) -> dict[str, str]:
        """Compare archive weights against a reference model's variables.

        Args:
            reference_model: Reference model or object carrying ``variables``.

        Returns:
            dict[str, str]: Mapping containing status (``"match"`` or ``"mismatch"``) and count details.
        """
        archive_count = sum(len(group) for group in self.weights_dict.values())
        ref_count = (
            len(reference_model.variables)
            if isinstance(reference_model, VariablesCarrierProtocol)
            else 0
        )
        status = "match" if archive_count == ref_count else "mismatch"
        return {
            "status": status,
            "archive_weights": str(archive_count),
            "reference_weights": str(ref_count),
        }

    def rename_object(self, object_name: str, new_name: str) -> None:
        """Rename a stored object entry in the archive weight tree.

        Args:
            object_name: Existing object path or key in ``weights_dict``.
            new_name: Replacement object path or key.

        Raises:
            KeyError: If ``object_name`` does not exist in the archive.
        """
        if object_name not in self.weights_dict:
            raise KeyError(f"Object '{object_name}' not found in archive.")
        self.weights_dict[new_name] = self.weights_dict.pop(object_name)

    def delete_object(self, object_name: str) -> None:
        """Delete an entire object and all its weights from the archive.

        Args:
            object_name: Object path or key to remove.

        Raises:
            KeyError: If ``object_name`` does not exist in the archive.
        """
        if object_name not in self.weights_dict:
            raise KeyError(f"Object '{object_name}' not found in archive.")
        del self.weights_dict[object_name]

    def add_object(self, object_path: str, weights: Mapping[str, TensorLike]) -> None:
        """Insert a new object entry with the supplied named weights.

        Args:
            object_path: Destination object path or key.
            weights: Mapping of weight names to tensor values.

        Raises:
            ValueError: If ``object_path`` already exists in the archive.
        """
        if object_path in self.weights_dict:
            raise ValueError(f"Object '{object_path}' already exists in archive.")
        self.weights_dict[object_path] = {k: as_eager_tensor(v) for k, v in weights.items()}

    def delete_weight(self, object_name: str, weight_name: str) -> None:
        """Remove a single named weight from an existing object in the archive.

        Args:
            object_name: Target object path or key.
            weight_name: Weight identifier inside ``object_name``.

        Raises:
            KeyError: If ``object_name`` or ``weight_name`` is absent.
        """
        if (
            object_name not in self.weights_dict
            or weight_name not in self.weights_dict[object_name]
        ):
            raise KeyError(f"Weight '{object_name}/{weight_name}' not found in archive.")
        del self.weights_dict[object_name][weight_name]

    def add_weights(self, object_name: str, weights: Mapping[str, TensorLike]) -> None:
        """Add or update weights under ``object_name``.

        Args:
            object_name: Target object path or key.
            weights: Mapping of weight names to tensor values.
        """
        bucket = self.weights_dict.setdefault(object_name, {})
        for k, v in weights.items():
            bucket[k] = as_eager_tensor(v)

    def _flattened_weights(self) -> dict[str, Tensor]:
        """Flatten nested ``{object_name: {weight_name: tensor}}`` into ``"obj/weight"`` keys.

        Returns:
            dict[str, Tensor]: Flattened weight dictionary suitable for HDF5/archive serialization.
        """
        flat: dict[str, Tensor] = {}
        for obj_name, group in self.weights_dict.items():
            for w_name, tensor in group.items():
                key = w_name if obj_name == "root" else f"{obj_name}/{w_name}"
                flat[key] = tensor
        return flat

    def resave_weights(self, filepath: str | Path) -> None:
        """Write only the edited weights store to an HDF5 ``.weights.h5`` file.

        Args:
            filepath: Destination ``.weights.h5`` file path.
        """
        save_weights(self._flattened_weights(), str(filepath))

    def save(self, filepath: str | Path) -> None:
        """Write the edited model configuration, metadata, and weights to a ``.keras`` archive.

        Args:
            filepath: Destination ``.keras`` archive file path.
        """
        ctx = ArchiveSerializationContext(
            filepath=str(filepath),
            config_dict=_to_archive_dict(self.config_dict),
            metadata=_to_archive_dict(self.metadata_dict),
            weights_store=self._flattened_weights(),
            state_store={},
        )
        _write_archive_zip(ctx)

    def get_config(self) -> ConfigDict:
        """Return serializable configuration for ``KerasFileEditor``.

        Returns:
            ConfigDict: Dictionary containing ``filepath``.
        """
        return {"filepath": self.filepath}

    @classmethod
    def from_config(cls, config: ConfigDict) -> KerasFileEditor:
        """Reconstruct a ``KerasFileEditor`` from its configuration dictionary.

        Args:
            config: Configuration dictionary containing ``filepath``.

        Returns:
            KerasFileEditor: Reconstructed editor instance.
        """
        raw_path = config.get("filepath", "")
        return cls(str(raw_path) if raw_path is not None else "")


def save_model(
    model: TensorLike | OpValue,
    filepath: str | Path,
    overwrite: bool = True,
    zipped: bool | None = None,
    **kwargs: ConfigValue,
) -> None:
    """Save a model to a ``.keras`` archive file.

    Args:
        model: The Keras model instance to save.
        filepath: String or ``Path`` object where the model will be saved.
        overwrite: Whether to silently overwrite any existing file at the target location.
        zipped: Whether to save the model as a zipped ``.keras`` archive.
        **kwargs: Additional keyword options forwarded to the serializer.
    """
    op_kwargs: dict[str, OpValue] = {k: _to_op_value(v) for k, v in kwargs.items()}
    msc_serialization.save_model(
        model,
        str(filepath),
        overwrite=overwrite,
        zipped=zipped,
        **op_kwargs,
    )


def load_model(
    filepath: str | Path,
    custom_objects: dict[str, ConfigValue] | None = None,
    compile: bool = True,
    safe_mode: bool = True,
    **kwargs: ConfigValue,
) -> LoadedModel:
    """Load a model saved via ``model.save()`` or ``save_model()``.

    Args:
        filepath: String or ``Path`` object to the saved ``.keras`` model file.
        custom_objects: Optional dictionary mapping names to custom classes or functions.
        compile: Boolean, whether to compile the model after loading.
        safe_mode: Boolean, whether to disallow unsafe lambda deserialization.
        **kwargs: Additional keyword options for loading.

    Returns:
        LoadedModel: Reconstructed model instance.
    """
    op_custom: dict[str, OpValue] | None = (
        {k: _to_op_value(v) for k, v in custom_objects.items()}
        if custom_objects is not None
        else None
    )
    op_kwargs: dict[str, OpValue] = {k: _to_op_value(v) for k, v in kwargs.items()}
    return msc_serialization.load_model(
        str(filepath),
        custom_objects=op_custom,
        compile=compile,
        safe_mode=safe_mode,
        **op_kwargs,
    )


__all__ = [
    "CustomObjectScope",
    "KerasFileEditor",
    "LoadedModel",
    "custom_object_scope",
    "deserialize_keras_object",
    "get_custom_objects",
    "get_registered_name",
    "get_registered_object",
    "load_model",
    "load_weights",
    "register_keras_serializable",
    "save_model",
    "save_weights",
    "serialize_keras_object",
]
