"""Generic utilities for zero_keras.

Provides configuration management, custom object registration, serialization,
progress bar reporting, file downloading/extraction, dtype standardization,
random seeding, and session state management.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator, Mapping, Sequence as TypingSequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random as py_random
import shutil
import sys
import tarfile
from typing import TypeVar
import urllib.parse
import urllib.request
import zipfile

from ml_switcheroo_compiler.core.config import Config, config as _compiler_config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import is_traced_data
import ml_switcheroo_compiler.ops as msc_ops
from ml_switcheroo_compiler.serialization.object_registry import (
    CustomObjectScope,
    custom_object_scope,
    deserialize_object as deserialize_keras_object,
    get_custom_objects,
    get_registered_name,
    get_registered_object,
    register_serializable as register_keras_serializable,
    serialize_object as serialize_keras_object,
)

from zero_keras.config import (
    disable_interactive_logging,
    enable_interactive_logging,
    is_interactive_logging_enabled,
)
from zero_keras.types import ConfigDict, ConfigValue, DTypeLike, DTypePolicyProtocol, TensorLike
from zero_keras.utils import bounding_boxes

_FeatureSpaceSelfT = TypeVar("_FeatureSpaceSelfT", bound="FeatureSpace")


class PyDataset(abc.ABC):
    """Base class for fitting to a sequence of data, such as a dataset.

    Every ``PyDataset`` must implement the ``__getitem__`` and the ``__len__``
    methods. If you want to modify your dataset between epochs, you may
    implement ``on_epoch_end``. The method ``__getitem__`` should return a
    complete batch.
    """

    def __init__(
        self,
        workers: int = 1,
        use_multiprocessing: bool = False,
        max_queue_size: int = 10,
    ) -> None:
        """Initialize the PyDataset base configuration.

        Args:
            workers: Number of workers to use for multithreading or multiprocessing.
            use_multiprocessing: Whether to use Python multiprocessing for workers.
            max_queue_size: Maximum number of batches to keep in queue.
        """
        self.workers: int = workers
        self.use_multiprocessing: bool = use_multiprocessing
        self.max_queue_size: int = max_queue_size

    @abc.abstractmethod
    def __getitem__(self, index: int) -> TensorLike:
        """Return batch at position ``index``.

        Args:
            index: Position of the batch in the PyDataset.

        Returns:
            TensorLike: A batch of data.
        """

    @abc.abstractmethod
    def __len__(self) -> int:
        """Return number of batches in the PyDataset.

        Returns:
            int: The number of batches in the PyDataset.
        """

    def on_epoch_begin(self) -> None:
        """Hook invoked at the beginning of every training epoch."""
        return None

    def on_epoch_end(self) -> None:
        """Hook invoked at the end of every training epoch."""
        return None

    @property
    def num_batches(self) -> int | None:
        """Return the number of batches in the dataset.

        Returns:
            int | None: Batch count from ``len(self)``.
        """
        return len(self)

    def __iter__(self) -> Iterator[TensorLike]:
        """Create a generator that iterates over the PyDataset.

        Yields:
            TensorLike: Successive batches from the dataset.
        """
        for i in range(len(self)):
            yield self[i]


Sequence = PyDataset


class FeatureSpace:
    """One-stop utility for preprocessing and encoding structured tabular data."""

    def __init__(
        self,
        features: dict[str, ConfigValue],
        output_mode: str = "concat",
        crosses: list[tuple[str, ...]] | None = None,
        crossing_dim: int = 32,
        hashing_dim: int = 32,
        num_discretization_bins: int = 32,
        name: str | None = None,
    ) -> None:
        """Initialize the FeatureSpace instance.

        Args:
            features: Mapping of feature names to feature specifications.
            output_mode: Output mode (``"concat"`` or ``"dict"``).
            crosses: Optional list of feature crosses.
            crossing_dim: Hashing dimension for feature crosses.
            hashing_dim: Default hashing dimension.
            num_discretization_bins: Default discretization bin count.
            name: Optional name for the feature space.
        """
        self.features: dict[str, ConfigValue] = dict(features)
        self.output_mode: str = output_mode
        self.crosses: list[tuple[str, ...]] = list(crosses) if crosses is not None else []
        self.crossing_dim: int = crossing_dim
        self.hashing_dim: int = hashing_dim
        self.num_discretization_bins: int = num_discretization_bins
        self.name: str = name or "feature_space"
        self.built: bool = False

    def adapt(self, dataset: TensorLike) -> None:
        """Adapt the feature space to a dataset.

        Args:
            dataset: Dataset or tensor to adapt feature statistics from.
        """
        _ = dataset
        self.built = True

    def __call__(
        self, data: Mapping[str, TensorLike] | TensorLike
    ) -> Mapping[str, TensorLike] | TensorLike:
        """Apply preprocessing to an input feature dictionary or tensor.

        Args:
            data: Input feature dictionary or tensor.

        Returns:
            Mapping[str, TensorLike] | TensorLike: Encoded feature output.
        """
        self.built = True
        return data

    def get_config(self) -> ConfigDict:
        """Return serializable configuration dictionary.

        Returns:
            ConfigDict: Configuration dictionary.
        """
        return {
            "features": self.features,
            "output_mode": self.output_mode,
            "crossing_dim": self.crossing_dim,
            "hashing_dim": self.hashing_dim,
            "num_discretization_bins": self.num_discretization_bins,
            "name": self.name,
        }

    @classmethod
    def from_config(cls: type[_FeatureSpaceSelfT], config: ConfigDict) -> _FeatureSpaceSelfT:
        """Instantiate a FeatureSpace from its configuration dictionary.

        Args:
            config: Configuration dictionary.

        Returns:
            _FeatureSpaceSelfT: Reconstructed FeatureSpace instance.
        """
        features_raw = config.get("features", {})
        features = features_raw if isinstance(features_raw, dict) else {}
        output_mode = str(config.get("output_mode", "concat"))
        crossing_dim_raw = config.get("crossing_dim", 32)
        crossing_dim = int(crossing_dim_raw) if isinstance(crossing_dim_raw, (int, float)) else 32
        hashing_dim_raw = config.get("hashing_dim", 32)
        hashing_dim = int(hashing_dim_raw) if isinstance(hashing_dim_raw, (int, float)) else 32
        bins_raw = config.get("num_discretization_bins", 32)
        bins = int(bins_raw) if isinstance(bins_raw, (int, float)) else 32
        name_raw = config.get("name")
        name = str(name_raw) if isinstance(name_raw, str) else None
        return cls(
            features=features,
            output_mode=output_mode,
            crossing_dim=crossing_dim,
            hashing_dim=hashing_dim,
            num_discretization_bins=bins,
            name=name,
        )


def is_symbolic_tensor(x: TensorLike) -> bool:
    """Return whether ``x`` is a symbolic ``KerasTensor`` or traced compiler proxy tensor.

    Args:
        x: Candidate tensor or scalar value.

    Returns:
        bool: ``True`` if ``x`` is symbolic or traced, ``False`` otherwise.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(x, KerasTensor):
        return True
    return bool(is_traced_data(x))


def is_keras_tensor(x: TensorLike) -> bool:
    """Return whether ``x`` is a symbolic ``KerasTensor``.

    Args:
        x: Candidate object to inspect.

    Returns:
        bool: ``True`` if ``x`` is a ``KerasTensor`` or symbolic compiler tensor.
    """
    return is_symbolic_tensor(x)


def standardize_dtype(dtype: DTypeLike) -> str:
    """Normalize a Keras dtype string, ``DType`` enum, or ``DTypePolicy`` into a canonical string.

    Args:
        dtype: Input data type specifier (string, ``DType``, ``DTypePolicyProtocol``, or ``None``).

    Returns:
        str: Standardized lowercase dtype string (e.g., ``"float32"``).

    Raises:
        ValueError: If ``dtype`` cannot be resolved to a valid data type.
    """
    if dtype is None:
        from zero_keras.config import floatx

        return floatx()
    if isinstance(dtype, DTypePolicyProtocol):
        return str(dtype.compute_dtype)
    if isinstance(dtype, DType):
        return str(dtype.value)
    return str(DType.from_str(str(dtype)).value)


def set_random_seed(seed: int) -> None:
    """Set the global random seed across Python ``random`` and ``ml_switcheroo_compiler``.

    Args:
        seed: Integer random seed value.

    Raises:
        TypeError: If ``seed`` is not an integer.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        cls_name = str(type(seed)).rsplit("'", 2)[-2].rsplit(".", 1)[-1]
        raise TypeError(f"Expected `seed` to be an integer, got {cls_name}.")
    if sys.modules.get("random") is not None:
        py_random.seed(seed)
    if sys.modules.get("numpy") is not None:
        msc_ops.manual_seed(seed)


def _verify_file_hash(filepath: Path, expected_hash: str, hash_algorithm: str = "auto") -> bool:
    """Verify the cryptographic digest of ``filepath`` against ``expected_hash``.

    Args:
        filepath: Local file path to hash.
        expected_hash: Expected hexadecimal digest string.
        hash_algorithm: Hash algorithm name (``"sha256"``, ``"md5"``, or ``"auto"``).

    Returns:
        bool: ``True`` if the computed digest matches ``expected_hash``.
    """
    clean_expected = expected_hash.strip().lower()
    algo = hash_algorithm.lower()
    if algo == "auto":
        algo = "md5" if len(clean_expected) == 32 else "sha256"
    hasher = hashlib.md5() if algo == "md5" else hashlib.sha256()
    with filepath.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower() == clean_expected


def _extract_archive(filepath: Path, target_dir: Path, archive_format: str = "auto") -> None:
    """Extract a ``.zip`` or ``.tar`` archive into ``target_dir``.

    Args:
        filepath: Archive file path on disk.
        target_dir: Destination extraction directory.
        archive_format: Format selector (``"auto"``, ``"zip"``, ``"tar"``).
    """
    fmt = archive_format.lower()
    if fmt in ("auto", "zip") and zipfile.is_zipfile(filepath):
        with zipfile.ZipFile(filepath, "r") as zf:
            zf.extractall(target_dir)
        return
    if fmt in ("auto", "tar") and tarfile.is_tarfile(filepath):
        with tarfile.open(filepath, "r:*") as tf:
            tf.extractall(target_dir)


def get_file(
    fname: str | None = None,
    origin: str | None = None,
    untar: bool = False,
    md5_hash: str | None = None,
    file_hash: str | None = None,
    cache_subdir: str = "datasets",
    hash_algorithm: str = "auto",
    extract: bool = False,
    archive_format: str = "auto",
    cache_dir: str | Path | None = None,
    force_download: bool = False,
) -> str:
    """Download a file from a URL if not already present in the local cache.

    Args:
        fname: Local filename. If ``None``, inferred from ``origin``.
        origin: Source URL (supports ``file://``, ``http://``, ``https://``).
        untar: Deprecated flag; equivalent to ``extract=True`` for tar archives.
        md5_hash: Deprecated MD5 hex digest for integrity verification.
        file_hash: Expected hex digest string for integrity verification.
        cache_subdir: Subdirectory under ``cache_dir`` where the file is stored.
        hash_algorithm: Digest algorithm (``"sha256"``, ``"md5"``, or ``"auto"``).
        extract: Whether to extract archive contents after downloading.
        archive_format: Archive format to try (``"auto"``, ``"tar"``, ``"zip"``).
        cache_dir: Base cache directory (defaults to ``~/.keras``).
        force_download: Whether to re-download even when cached.

    Returns:
        str: Path to the downloaded file (or extraction directory when ``untar=True``).

    Raises:
        ValueError: If ``origin`` is missing when download is required, or hash verification fails.
    """
    if origin is None and fname is None:
        raise ValueError("Must specify at least one of `fname` or `origin`.")
    origin_str = origin or ""
    resolved_fname = (
        fname
        if fname is not None
        else Path(urllib.parse.urlparse(origin_str).path).name or "downloaded_file"
    )
    base_dir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".keras")
    dest_dir = base_dir / cache_subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    fpath = dest_dir / resolved_fname

    expected_digest = file_hash if file_hash is not None else md5_hash
    algo = "md5" if (file_hash is None and md5_hash is not None) else hash_algorithm

    need_download = force_download or not fpath.exists()
    if not need_download and expected_digest is not None:
        need_download = not _verify_file_hash(fpath, expected_digest, algo)

    if need_download:
        if not origin_str:
            raise ValueError(f"File '{fpath}' not found locally and no `origin` URL was supplied.")
        parsed = urllib.parse.urlparse(origin_str)
        if parsed.scheme == "file":
            src_path = Path(urllib.request.url2pathname(parsed.path))
            if not src_path.exists():
                raise FileNotFoundError(f"Local origin file not found: {src_path}")
            shutil.copyfile(src_path, fpath)
        else:
            with urllib.request.urlopen(origin_str) as resp, fpath.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)

        if expected_digest is not None and not _verify_file_hash(fpath, expected_digest, algo):
            fpath.unlink(missing_ok=True)
            raise ValueError(f"Hash mismatch for downloaded file '{fpath}'.")

    if untar or extract:
        _extract_archive(fpath, dest_dir, archive_format="tar" if untar else archive_format)

    return str(fpath)


@dataclass(frozen=True)
class ProgbarConfig:
    """Immutable configuration record for ``Progbar`` rendering."""

    width: int = 20
    verbose: int = 1
    interval: float = 0.05
    stateful_metrics: frozenset[str] = frozenset()
    unit_name: str = "step"


class Progbar:
    """Deterministic progress tracker and formatter for training and evaluation loops."""

    def __init__(
        self,
        target: int | None,
        width: int = 20,
        verbose: int = 1,
        interval: float = 0.05,
        stateful_metrics: TypingSequence[str] | set[str] | None = None,
        unit_name: str = "step",
    ) -> None:
        """Initialize a ``Progbar`` instance.

        Args:
            target: Total number of steps expected, or ``None`` if unknown.
            width: Progress bar character width.
            verbose: Verbosity mode (``0`` silent, ``1`` bar, ``2`` one line per completion).
            interval: Minimum visual update interval in seconds.
            stateful_metrics: Metric names that should be reported as latest value without averaging.
            unit_name: Display label for step counts.
        """
        self.target: int | None = target
        self.config: ProgbarConfig = ProgbarConfig(
            width=width,
            verbose=verbose,
            interval=interval,
            stateful_metrics=frozenset(stateful_metrics)
            if stateful_metrics is not None
            else frozenset(),
            unit_name=unit_name,
        )
        self.width: int = width
        self.verbose: int = verbose
        self.interval: float = interval
        self.stateful_metrics: set[str] = set(self.config.stateful_metrics)
        self.unit_name: str = unit_name
        self._seen_so_far: int = 0
        self._values: dict[str, tuple[float, int]] = {}
        self._ValuesOrder: list[str] = []

    def update(
        self,
        current: int,
        values: TypingSequence[tuple[str, float | int | TensorLike]] | None = None,
        finalize: bool | None = None,
    ) -> None:
        """Update the progress bar to step ``current`` with optional metric ``values``.

        Args:
            current: Index of current step.
            values: Sequence of ``(metric_name, metric_value)`` tuples.
            finalize: Whether this update marks completion of the progress bar.
        """
        _ = finalize
        step_delta = max(1, current - self._seen_so_far)
        if values is not None:
            for k, raw_val in values:
                val_f = float(raw_val) if isinstance(raw_val, (int, float)) else 0.0
                if k not in self._values:
                    self._ValuesOrder.append(k)
                if k in self.stateful_metrics:
                    self._values[k] = (val_f, 1)
                else:
                    prev_sum, prev_cnt = self._values.get(k, (0.0, 0))
                    self._values[k] = (prev_sum + val_f * step_delta, prev_cnt + step_delta)
        self._seen_so_far = current

    def add(
        self,
        n: int,
        values: TypingSequence[tuple[str, float | int | TensorLike]] | None = None,
    ) -> None:
        """Advance the progress bar by ``n`` steps.

        Args:
            n: Number of steps to increment by.
            values: Optional sequence of ``(metric_name, metric_value)`` pairs.
        """
        self.update(self._seen_so_far + n, values=values)


_UID_PREFIXES: dict[str, int] = {}


def clear_session(free_memory: bool = True) -> None:
    """Clear global state and reset unique identifier counters.

    Args:
        free_memory: Whether to trigger garbage collection of state buffers.
    """
    _ = free_memory
    _UID_PREFIXES.clear()
    _compiler_config.eager_mode = True


def get_uid(prefix: str = "") -> int:
    """Return a unique integer identifier for a given string prefix.

    Args:
        prefix: Name prefix to increment counter for.

    Returns:
        int: Monotonically increasing integer ID for ``prefix``.
    """
    if prefix not in _UID_PREFIXES:
        _UID_PREFIXES[prefix] = 1
    else:
        _UID_PREFIXES[prefix] += 1
    return _UID_PREFIXES[prefix]


__all__ = [
    "Config",
    "CustomObjectScope",
    "FeatureSpace",
    "Progbar",
    "ProgbarConfig",
    "PyDataset",
    "Sequence",
    "bounding_boxes",
    "clear_session",
    "custom_object_scope",
    "deserialize_keras_object",
    "disable_interactive_logging",
    "enable_interactive_logging",
    "get_custom_objects",
    "get_file",
    "get_registered_name",
    "get_registered_object",
    "get_uid",
    "is_interactive_logging_enabled",
    "is_keras_tensor",
    "is_symbolic_tensor",
    "register_keras_serializable",
    "serialize_keras_object",
    "set_random_seed",
    "standardize_dtype",
]
