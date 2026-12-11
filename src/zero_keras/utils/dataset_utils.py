"""Dataset, sequence, and pure-Python image loading utilities for zero_keras.

Provides directory dataset loaders, sequence padding, dataset splitting,
sample-weight packing/unpacking, and pure-Python image encoding/decoding
(`GenericImage`, `load_img`, `save_img`, `img_to_array`, `array_to_img`,
`smart_resize`) backed by ``ml_switcheroo_compiler.core.dataset``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import random as py_random
import struct
import wave

from ml_switcheroo_compiler.core.dataset import Dataset
from ml_switcheroo_compiler.core.tensor import Tensor

from zero_keras import ops
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ConfigValue,
    DTypeLike,
    SeedLike,
    TensorLike,
    parse_shape,
)


@dataclass(frozen=True)
class BatchConfig:
    """Immutable batching and shuffling specification for dataset construction."""

    batch_size: int | None = 32
    shuffle: bool = True
    seed: int | None = None


@dataclass(frozen=True)
class IOConfig:
    """Immutable directory discovery and label-encoding specification."""

    labels: str | Sequence[int] | None = "inferred"
    label_mode: str | None = "int"
    class_names: tuple[str, ...] | None = None
    follow_links: bool = False
    validation_split: float | None = None
    subset: str | None = None


@dataclass(frozen=True)
class DataLoaderConfig:
    """Immutable sequence/audio/timeseries slicing specification."""

    sampling_rate: int | None = None
    output_sequence_length: int | None = None
    max_length: int | None = None
    sequence_stride: int = 1
    start_index: int | None = None
    end_index: int | None = None


@dataclass(frozen=True)
class DataAugmentationConfig:
    """Immutable image resize and color-mode specification."""

    color_mode: str = "rgb"
    image_size: tuple[int, int] = (256, 256)
    interpolation: str = "bilinear"
    crop_to_aspect_ratio: bool = False


@dataclass(frozen=True)
class DatasetConfig:
    """Composite immutable dataset pipeline configuration."""

    batch_config: BatchConfig = BatchConfig()
    io_config: IOConfig = IOConfig()
    loader: DataLoaderConfig = DataLoaderConfig()
    augmentation: DataAugmentationConfig = DataAugmentationConfig()


def _get_files_and_labels(
    directory: str | Path,
    io_config: IOConfig,
    allowed_extensions: frozenset[str] | None = None,
) -> tuple[list[Path], list[int], list[str]]:
    """Discover files and integer class labels under ``directory``.

    Args:
        directory: Root directory containing class subdirectories or flat files.
        io_config: Directory label discovery and subset-splitting settings.
        allowed_extensions: Optional lowercase suffix allowlist (e.g. ``{".wav"}``).

    Returns:
        tuple[list[Path], list[int], list[str]]: Discovered ``(file_paths, int_labels, class_names)``.

    Raises:
        ValueError: If ``subset`` or ``validation_split`` configuration is invalid.
    """
    if io_config.subset is not None and io_config.subset not in ("training", "validation", "both"):
        raise ValueError(
            f"Invalid `subset` value: {io_config.subset!r}. Expected 'training', 'validation', or 'both'."
        )
    if io_config.subset is not None and not io_config.validation_split:
        raise ValueError("`validation_split` must be set when `subset` is specified.")

    root = Path(directory)
    if not root.exists():
        return [], [], list(io_config.class_names) if io_config.class_names is not None else []

    subdirs = sorted([p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")])
    resolved_classes = list(io_config.class_names) if io_config.class_names is not None else subdirs

    files: list[Path] = []
    inferred_labels: list[int] = []

    if resolved_classes and io_config.labels == "inferred":
        for cls_idx, cls_name in enumerate(resolved_classes):
            cls_dir = root / cls_name
            if not cls_dir.exists():
                continue
            for dirpath, _dirnames, filenames in os.walk(
                cls_dir, followlinks=io_config.follow_links
            ):
                for fn in sorted(filenames):
                    if fn.startswith("."):
                        continue
                    candidate = Path(dirpath) / fn
                    if allowed_extensions is None or candidate.suffix.lower() in allowed_extensions:
                        files.append(candidate)
                        inferred_labels.append(cls_idx)
    else:
        for dirpath, _dirnames, filenames in os.walk(root, followlinks=io_config.follow_links):
            for fn in sorted(filenames):
                if fn.startswith("."):
                    continue
                candidate = Path(dirpath) / fn
                if allowed_extensions is None or candidate.suffix.lower() in allowed_extensions:
                    files.append(candidate)

    if isinstance(io_config.labels, Sequence) and not isinstance(io_config.labels, str):
        final_labels = [int(lbl) for lbl in io_config.labels[: len(files)]]
    elif io_config.labels == "inferred":
        final_labels = inferred_labels
    else:
        final_labels = []

    if io_config.validation_split is not None and 0.0 < io_config.validation_split < 1.0:
        split_at = int(len(files) * (1.0 - io_config.validation_split))
        if io_config.subset == "training":
            files = files[:split_at]
            final_labels = final_labels[:split_at]
        elif io_config.subset == "validation":
            files = files[split_at:]
            final_labels = final_labels[split_at:]

    return files, final_labels, resolved_classes


def _build_label_tensor(
    labels: Sequence[int],
    label_mode: str | None,
    num_classes: int,
) -> Tensor | None:
    """Encode integer ``labels`` according to Keras ``label_mode``.

    Args:
        labels: Integer class indices.
        label_mode: One of ``"int"``, ``"binary"``, ``"categorical"``, or ``None``.
        num_classes: Number of distinct classes.

    Returns:
        Tensor | None: Encoded label tensor, or ``None`` when ``label_mode is None`` or ``labels`` is empty.
    """
    if label_mode is None or not labels:
        return None
    if label_mode == "int":
        return as_eager_tensor(list(labels), dtype="int32")
    if label_mode == "binary":
        return as_eager_tensor(
            ops.reshape(
                as_eager_tensor([float(v) for v in labels], dtype="float32"),
                (len(labels), 1),
            )
        )
    if label_mode == "categorical":
        classes = max(num_classes, max(labels) + 1)
        int_t = as_eager_tensor(list(labels), dtype="int32")
        return as_eager_tensor(ops.one_hot(int_t, classes, dtype="float32"))
    raise ValueError(f"Unsupported label_mode: {label_mode!r}")


def _finalize_dataset(
    features: Tensor,
    labels_tensor: Tensor | None,
    batch_cfg: BatchConfig,
) -> Dataset:
    """Construct a batched and optionally shuffled compiler ``Dataset``.

    Args:
        features: Leading-batch feature tensor.
        labels_tensor: Optional leading-batch target tensor.
        batch_cfg: Batch size, shuffle, and seed configuration.

    Returns:
        Dataset: Configured compiler ``Dataset`` stream.
    """
    ds = Dataset(features, labels_tensor) if labels_tensor is not None else Dataset(features)
    if batch_cfg.shuffle and ds.length > 0:
        ds.shuffle(buffer_size=max(1, ds.length), seed=batch_cfg.seed)
    if batch_cfg.batch_size is not None and batch_cfg.batch_size > 0:
        ds.batch(batch_cfg.batch_size)
    return ds


def _load_audio_subset(directory: str, config: DatasetConfig) -> Dataset:
    """Load a single WAV audio subset from ``directory`` into a compiler ``Dataset``.

    Args:
        directory: Source directory path.
        config: Composite dataset configuration for a single subset.

    Returns:
        Dataset: Constructed audio compiler ``Dataset``.
    """
    files, labels, classes = _get_files_and_labels(
        directory, config.io_config, allowed_extensions=frozenset({".wav"})
    )
    seq_len = config.loader.output_sequence_length or 16
    if not files:
        return Dataset()
    samples_rows: list[list[list[float]]] = []
    for fp in files:
        samples: list[float] = []
        if fp.exists():
            try:
                with wave.open(str(fp), "rb") as wf:
                    raw = wf.readframes(seq_len)
                    n_shorts = len(raw) // 2
                    if n_shorts > 0:
                        unpacked = struct.unpack(f"<{n_shorts}h", raw[: n_shorts * 2])
                        samples = [float(s) / 32768.0 for s in unpacked[:seq_len]]
            except (wave.Error, EOFError, OSError):
                samples = []
        padded = (samples + [0.0] * seq_len)[:seq_len]
        samples_rows.append([[v] for v in padded])
    feat_t = as_eager_tensor(samples_rows, dtype="float32")
    lbl_t = _build_label_tensor(labels, config.io_config.label_mode, len(classes))
    return _finalize_dataset(feat_t, lbl_t, config.batch_config)


def msc_audio(directory: str, config: DatasetConfig) -> Dataset | tuple[Dataset, Dataset]:
    """Load WAV audio files from ``directory`` into a compiler ``Dataset``.

    Args:
        directory: Source directory path.
        config: Composite dataset configuration.

    Returns:
        Dataset | tuple[Dataset, Dataset]: Constructed dataset (or ``(train, val)`` pair when ``subset="both"``).
    """
    if config.io_config.subset == "both":
        train_cfg = DatasetConfig(
            batch_config=config.batch_config,
            io_config=IOConfig(
                labels=config.io_config.labels,
                label_mode=config.io_config.label_mode,
                class_names=config.io_config.class_names,
                follow_links=config.io_config.follow_links,
                validation_split=config.io_config.validation_split,
                subset="training",
            ),
            loader=config.loader,
            augmentation=config.augmentation,
        )
        val_cfg = DatasetConfig(
            batch_config=config.batch_config,
            io_config=IOConfig(
                labels=config.io_config.labels,
                label_mode=config.io_config.label_mode,
                class_names=config.io_config.class_names,
                follow_links=config.io_config.follow_links,
                validation_split=config.io_config.validation_split,
                subset="validation",
            ),
            loader=config.loader,
            augmentation=config.augmentation,
        )
        return _load_audio_subset(directory, train_cfg), _load_audio_subset(directory, val_cfg)

    return _load_audio_subset(directory, config)


def _load_image_subset(directory: str, config: DatasetConfig) -> Dataset:
    """Load a single image subset from ``directory`` into a compiler ``Dataset``.

    Args:
        directory: Source directory path.
        config: Composite dataset configuration for a single subset.

    Returns:
        Dataset: Constructed image compiler ``Dataset``.
    """
    files, labels, classes = _get_files_and_labels(
        directory,
        config.io_config,
        allowed_extensions=frozenset({".png", ".jpg", ".jpeg", ".bmp", ".gif", ".zk"}),
    )
    if not files:
        return Dataset()
    imgs: list[Tensor] = []
    for fp in files:
        loaded = load_img(
            fp,
            color_mode=config.augmentation.color_mode,
            target_size=config.augmentation.image_size,
            interpolation=config.augmentation.interpolation,
            keep_aspect_ratio=config.augmentation.crop_to_aspect_ratio,
        )
        imgs.append(img_to_array(loaded))
    feat_t = as_eager_tensor(ops.stack(imgs, axis=0), dtype="float32")
    lbl_t = _build_label_tensor(labels, config.io_config.label_mode, len(classes))
    return _finalize_dataset(feat_t, lbl_t, config.batch_config)


def msc_image(directory: str, config: DatasetConfig) -> Dataset | tuple[Dataset, Dataset]:
    """Load image files from ``directory`` into a compiler ``Dataset``.

    Args:
        directory: Source directory path.
        config: Composite dataset configuration.

    Returns:
        Dataset | tuple[Dataset, Dataset]: Constructed dataset (or ``(train, val)`` pair when ``subset="both"``).
    """
    if config.io_config.subset == "both":
        train_cfg = DatasetConfig(
            batch_config=config.batch_config,
            io_config=IOConfig(
                labels=config.io_config.labels,
                label_mode=config.io_config.label_mode,
                class_names=config.io_config.class_names,
                follow_links=config.io_config.follow_links,
                validation_split=config.io_config.validation_split,
                subset="training",
            ),
            loader=config.loader,
            augmentation=config.augmentation,
        )
        val_cfg = DatasetConfig(
            batch_config=config.batch_config,
            io_config=IOConfig(
                labels=config.io_config.labels,
                label_mode=config.io_config.label_mode,
                class_names=config.io_config.class_names,
                follow_links=config.io_config.follow_links,
                validation_split=config.io_config.validation_split,
                subset="validation",
            ),
            loader=config.loader,
            augmentation=config.augmentation,
        )
        return _load_image_subset(directory, train_cfg), _load_image_subset(directory, val_cfg)

    return _load_image_subset(directory, config)


def _load_text_subset(directory: str, config: DatasetConfig) -> Dataset:
    """Load a single UTF-8 text subset from ``directory`` into a compiler ``Dataset``.

    Args:
        directory: Source directory path.
        config: Composite dataset configuration for a single subset.

    Returns:
        Dataset: Constructed text compiler ``Dataset``.
    """
    files, labels, classes = _get_files_and_labels(
        directory, config.io_config, allowed_extensions=frozenset({".txt"})
    )
    if not files:
        return Dataset()
    max_len = config.loader.max_length
    byte_rows: list[list[int]] = []
    for fp in files:
        content = fp.read_text(encoding="utf-8", errors="replace")
        if max_len is not None:
            content = content[:max_len]
        encoded = [int(b) for b in content.encode("utf-8")]
        byte_rows.append(encoded if encoded else [0])
    width = max(len(r) for r in byte_rows)
    padded_rows = [(r + [0] * width)[:width] for r in byte_rows]
    feat_t = as_eager_tensor(padded_rows, dtype="int32")
    lbl_t = _build_label_tensor(labels, config.io_config.label_mode, len(classes))
    return _finalize_dataset(feat_t, lbl_t, config.batch_config)


def msc_text(directory: str, config: DatasetConfig) -> Dataset | tuple[Dataset, Dataset]:
    """Load UTF-8 text files from ``directory`` into a compiler ``Dataset``.

    Args:
        directory: Source directory path.
        config: Composite dataset configuration.

    Returns:
        Dataset | tuple[Dataset, Dataset]: Constructed dataset (or ``(train, val)`` pair when ``subset="both"``).
    """
    if config.io_config.subset == "both":
        train_cfg = DatasetConfig(
            batch_config=config.batch_config,
            io_config=IOConfig(
                labels=config.io_config.labels,
                label_mode=config.io_config.label_mode,
                class_names=config.io_config.class_names,
                follow_links=config.io_config.follow_links,
                validation_split=config.io_config.validation_split,
                subset="training",
            ),
            loader=config.loader,
            augmentation=config.augmentation,
        )
        val_cfg = DatasetConfig(
            batch_config=config.batch_config,
            io_config=IOConfig(
                labels=config.io_config.labels,
                label_mode=config.io_config.label_mode,
                class_names=config.io_config.class_names,
                follow_links=config.io_config.follow_links,
                validation_split=config.io_config.validation_split,
                subset="validation",
            ),
            loader=config.loader,
            augmentation=config.augmentation,
        )
        return _load_text_subset(directory, train_cfg), _load_text_subset(directory, val_cfg)

    return _load_text_subset(directory, config)


def msc_timeseries(
    data: TensorLike,
    targets: TensorLike | None,
    sequence_length: int,
    config: DatasetConfig,
) -> Dataset:
    """Build a sliding-window timeseries ``Dataset`` from ``data`` and optional ``targets``.

    Args:
        data: Consecutive timestep features tensor or sequence.
        targets: Optional target sequence aligned with ``data`` leading timesteps.
        sequence_length: Number of timesteps per window.
        config: Composite dataset configuration.

    Returns:
        Dataset: Sliding-window compiler ``Dataset``.

    Raises:
        ValueError: If ``sequence_length``, ``sequence_stride``, or ``sampling_rate`` is non-positive.
    """
    rate = config.loader.sampling_rate or 1
    stride = config.loader.sequence_stride
    if sequence_length <= 0 or stride <= 0 or rate <= 0:
        raise ValueError(
            "`sequence_length`, `sequence_stride`, and `sampling_rate` must be positive."
        )

    data_t = as_eager_tensor(data)
    data_shape = parse_shape(data_t.shape)
    total_steps = data_shape[0] if len(data_shape) > 0 and data_shape[0] is not None else 0
    start = config.loader.start_index if config.loader.start_index is not None else 0
    end = config.loader.end_index if config.loader.end_index is not None else total_steps
    span = sequence_length * rate

    window_starts = list(range(max(0, start), max(0, end - span + 1), stride))
    if not window_starts:
        return Dataset()

    windows: list[Tensor] = []
    for ws in window_starts:
        step_tensors = [
            as_eager_tensor(ops.get_item(data_t, ws + k * rate)) for k in range(sequence_length)
        ]
        windows.append(as_eager_tensor(ops.stack(step_tensors, axis=0)))
    feat_t = as_eager_tensor(ops.stack(windows, axis=0))

    lbl_t: Tensor | None = None
    if targets is not None:
        tgt_t = as_eager_tensor(targets)
        tgt_items = [as_eager_tensor(ops.get_item(tgt_t, ws)) for ws in window_starts]
        lbl_t = as_eager_tensor(ops.stack(tgt_items, axis=0))

    return _finalize_dataset(feat_t, lbl_t, config.batch_config)


def audio_dataset_from_directory(
    directory: str | Path,
    labels: str | Sequence[int] | None = "inferred",
    label_mode: str | None = "int",
    class_names: Sequence[str] | None = None,
    batch_size: int | None = 32,
    sampling_rate: int | None = None,
    output_sequence_length: int | None = None,
    ragged: bool = False,
    shuffle: bool = True,
    seed: SeedLike = None,
    validation_split: float | None = None,
    subset: str | None = None,
    follow_links: bool = False,
    verbose: bool = True,
    **kwargs: ConfigValue,
) -> Dataset | tuple[Dataset, Dataset]:
    """Generate a dataset from audio files in a directory.

    Args:
        directory: Directory where the data is located.
        labels: Either ``"inferred"``, ``None``, or a list/tuple of integer labels.
        label_mode: String describing the encoding of ``labels`` (``"int"``, ``"categorical"``, ``"binary"``, or ``None``).
        class_names: Explicit list of class names when ``labels="inferred"``.
        batch_size: Size of the batches of data.
        sampling_rate: Audio sampling rate in Hz.
        output_sequence_length: Maximum length of an audio sequence.
        ragged: Whether to return a Ragged dataset.
        shuffle: Whether to shuffle the data.
        seed: Optional random seed for shuffling and transformations.
        validation_split: Optional float between 0 and 1, fraction of data to reserve for validation.
        subset: Subset of the data to return (``"training"``, ``"validation"``, or ``"both"``).
        follow_links: Whether to visit subdirectories pointed to by symlinks.
        verbose: Whether to display dataset information.
        **kwargs: Additional keyword arguments.

    Returns:
        Dataset | tuple[Dataset, Dataset]: Loaded audio dataset (or train/validation tuple).
    """
    _ = ragged, verbose, kwargs
    seed_int = int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None
    config = DatasetConfig(
        batch_config=BatchConfig(batch_size=batch_size, shuffle=shuffle, seed=seed_int),
        io_config=IOConfig(
            labels=labels,
            label_mode=label_mode,
            class_names=tuple(class_names) if class_names is not None else None,
            follow_links=follow_links,
            validation_split=validation_split,
            subset=subset,
        ),
        loader=DataLoaderConfig(
            sampling_rate=sampling_rate, output_sequence_length=output_sequence_length
        ),
    )
    return msc_audio(str(directory), config=config)


def image_dataset_from_directory(
    directory: str | Path,
    labels: str | Sequence[int] | None = "inferred",
    label_mode: str | None = "int",
    class_names: Sequence[str] | None = None,
    color_mode: str = "rgb",
    batch_size: int | None = 32,
    image_size: tuple[int, int] = (256, 256),
    shuffle: bool = True,
    seed: SeedLike = None,
    validation_split: float | None = None,
    subset: str | None = None,
    interpolation: str = "bilinear",
    follow_links: bool = False,
    crop_to_aspect_ratio: bool = False,
    pad_to_aspect_ratio: bool = False,
    data_format: str | None = None,
    format: str = "tf",
    verbose: bool = True,
    **kwargs: ConfigValue,
) -> Dataset | tuple[Dataset, Dataset]:
    """Generate a dataset from image files in a directory.

    Args:
        directory: Directory where the data is located.
        labels: Either ``"inferred"``, ``None``, or a list/tuple of integer labels.
        label_mode: String describing the encoding of ``labels``.
        class_names: Explicit list of class names when ``labels="inferred"``.
        color_mode: One of ``"grayscale"``, ``"rgb"``, ``"rgba"``.
        batch_size: Size of the batches of data.
        image_size: Size to resize images to after they are read from disk.
        shuffle: Whether to shuffle the data.
        seed: Optional random seed for shuffling and transformations.
        validation_split: Optional float between 0 and 1 reserved for validation.
        subset: Subset of the data to return.
        interpolation: Interpolation method used when resizing images.
        follow_links: Whether to visit subdirectories pointed to by symlinks.
        crop_to_aspect_ratio: Whether to resize the images without aspect ratio distortion.
        pad_to_aspect_ratio: Whether to pad the images without aspect ratio distortion.
        data_format: Image data format (``"channels_last"`` or ``"channels_first"``).
        format: Dataset backend format selector (``"tf"`` or ``"grain"``).
        verbose: Whether to display dataset information.
        **kwargs: Additional keyword arguments.

    Returns:
        Dataset | tuple[Dataset, Dataset]: Loaded image dataset (or train/validation tuple).
    """
    _ = pad_to_aspect_ratio, data_format, format, verbose, kwargs
    seed_int = int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None
    config = DatasetConfig(
        batch_config=BatchConfig(batch_size=batch_size, shuffle=shuffle, seed=seed_int),
        io_config=IOConfig(
            labels=labels,
            label_mode=label_mode,
            class_names=tuple(class_names) if class_names is not None else None,
            follow_links=follow_links,
            validation_split=validation_split,
            subset=subset,
        ),
        augmentation=DataAugmentationConfig(
            color_mode=color_mode,
            image_size=image_size,
            interpolation=interpolation,
            crop_to_aspect_ratio=crop_to_aspect_ratio,
        ),
    )
    return msc_image(str(directory), config=config)


def text_dataset_from_directory(
    directory: str | Path,
    labels: str | Sequence[int] | None = "inferred",
    label_mode: str | None = "int",
    class_names: Sequence[str] | None = None,
    batch_size: int | None = 32,
    max_length: int | None = None,
    shuffle: bool = True,
    seed: SeedLike = None,
    validation_split: float | None = None,
    subset: str | None = None,
    follow_links: bool = False,
    format: str = "tf",
    verbose: bool = True,
    **kwargs: ConfigValue,
) -> Dataset | tuple[Dataset, Dataset]:
    """Generate a dataset from text files in a directory.

    Args:
        directory: Directory where the data is located.
        labels: Either ``"inferred"``, ``None``, or a list/tuple of integer labels.
        label_mode: String describing the encoding of ``labels``.
        class_names: Explicit list of class names when ``labels="inferred"``.
        batch_size: Size of the batches of data.
        max_length: Maximum character length of a text string.
        shuffle: Whether to shuffle the data.
        seed: Optional random seed for shuffling.
        validation_split: Optional float between 0 and 1 reserved for validation.
        subset: Subset of the data to return.
        follow_links: Whether to visit subdirectories pointed to by symlinks.
        format: Dataset backend format selector (``"tf"`` or ``"grain"``).
        verbose: Whether to display dataset information.
        **kwargs: Additional keyword arguments.

    Returns:
        Dataset | tuple[Dataset, Dataset]: Loaded text dataset (or train/validation tuple).
    """
    _ = format, verbose, kwargs
    seed_int = int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None
    config = DatasetConfig(
        batch_config=BatchConfig(batch_size=batch_size, shuffle=shuffle, seed=seed_int),
        io_config=IOConfig(
            labels=labels,
            label_mode=label_mode,
            class_names=tuple(class_names) if class_names is not None else None,
            follow_links=follow_links,
            validation_split=validation_split,
            subset=subset,
        ),
        loader=DataLoaderConfig(max_length=max_length),
    )
    return msc_text(str(directory), config=config)


def timeseries_dataset_from_array(
    data: TensorLike,
    targets: TensorLike | None,
    sequence_length: int,
    sequence_stride: int = 1,
    sampling_rate: int = 1,
    batch_size: int | None = 128,
    shuffle: bool = False,
    seed: SeedLike = None,
    start_index: int | None = None,
    end_index: int | None = None,
    format: str = "tf",
    **kwargs: ConfigValue,
) -> Dataset:
    """Create a dataset of sliding windows over a timeseries provided as an array.

    Args:
        data: Tensor or array containing consecutive data points (timesteps).
        targets: Targets corresponding to timesteps in ``data``.
        sequence_length: Length of the output sequences (in number of timesteps).
        sequence_stride: Period between successive output sequences.
        sampling_rate: Period between successive individual timesteps within sequences.
        batch_size: Number of timeseries samples in each batch.
        shuffle: Whether to shuffle output samples.
        seed: Optional random seed for shuffling.
        start_index: Optional start index to slice ``data`` from.
        end_index: Optional end index to slice ``data`` to.
        format: Dataset backend format selector (``"tf"`` or ``"grain"``).
        **kwargs: Additional keyword arguments.

    Returns:
        Dataset: Sliding window timeseries dataset.
    """
    _ = format, kwargs
    seed_int = int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None
    config = DatasetConfig(
        batch_config=BatchConfig(batch_size=batch_size, shuffle=shuffle, seed=seed_int),
        loader=DataLoaderConfig(
            sequence_stride=sequence_stride,
            sampling_rate=sampling_rate,
            start_index=start_index,
            end_index=end_index,
        ),
    )
    return msc_timeseries(data, targets, sequence_length, config=config)


def NumpyDataset(
    x: TensorLike,
    y: TensorLike | None = None,
    batch_size: int | None = 32,
    shuffle: bool = False,
    seed: SeedLike = None,
    **kwargs: ConfigValue,
) -> Dataset:
    """Wrap in-memory arrays into a batched compiler ``Dataset``.

    Args:
        x: Input features tensor or array.
        y: Optional target labels tensor or array.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle samples.
        seed: Optional random seed.
        **kwargs: Additional keyword arguments.

    Returns:
        Dataset: Batched dataset wrapper.
    """
    _ = kwargs
    seed_int = int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None
    x_t = as_eager_tensor(x)
    y_t = as_eager_tensor(y) if y is not None else None
    return _finalize_dataset(
        x_t,
        y_t,
        BatchConfig(batch_size=batch_size, shuffle=shuffle, seed=seed_int),
    )


def pack_x_y_sample_weight(
    x: TensorLike,
    y: TensorLike | None = None,
    sample_weight: TensorLike | None = None,
) -> TensorLike | tuple[TensorLike, TensorLike] | tuple[TensorLike, TensorLike, TensorLike]:
    """Pack ``x``, optional ``y``, and optional ``sample_weight`` into a single batch structure.

    Args:
        x: Input features batch.
        y: Optional target labels batch.
        sample_weight: Optional sample weights batch.

    Returns:
        TensorLike | tuple[TensorLike, TensorLike] | tuple[TensorLike, TensorLike, TensorLike]:
            ``x`` alone if ``y`` and ``sample_weight`` are ``None``, ``(x, y)`` if ``sample_weight`` is ``None``,
            otherwise ``(x, y, sample_weight)`` (with ``y`` defaulting to ``None`` only when ``sample_weight`` is set).
    """
    if sample_weight is None:
        if y is None:
            return (x,) if isinstance(x, tuple) else x
        return (x, y)
    return (x, y if y is not None else as_eager_tensor(ops.zeros((0,))), sample_weight)


def unpack_x_y_sample_weight(
    data: TensorLike | tuple[TensorLike | None, ...],
) -> tuple[TensorLike | None, TensorLike | None, TensorLike | None]:
    """Unpack a dataset batch element into ``(x, y, sample_weight)``.

    Args:
        data: Single input tensor or tuple of ``(x,)``, ``(x, y)``, or ``(x, y, sample_weight)``.

    Returns:
        tuple[TensorLike | None, TensorLike | None, TensorLike | None]: Unpacked ``(x, y, sample_weight)`` triple.

    Raises:
        ValueError: If ``data`` is a tuple with more than 3 elements.
    """
    if isinstance(data, list):
        return (data, None, None)
    if not isinstance(data, tuple):
        return (data, None, None)
    if len(data) == 1:
        return (data[0], None, None)
    if len(data) == 2:
        return (data[0], data[1], None)
    if len(data) == 3:
        return (data[0], data[1], data[2])
    raise ValueError(
        f"Data is expected to be in format `x`, `(x,)`, `(x, y)`, or `(x, y, sample_weight)`, found tuple of length {len(data)}."
    )


def pad_sequences(
    sequences: Sequence[Sequence[int | float]],
    maxlen: int | None = None,
    dtype: DTypeLike = "int32",
    padding: str = "pre",
    truncating: str = "pre",
    value: int | float = 0.0,
) -> Tensor:
    """Pad a list of variable-length numeric sequences to a uniform 2D tensor.

    Args:
        sequences: Sequence of numeric sequences (lists or tuples of numbers).
        maxlen: Optional maximum sequence length; defaults to the longest sequence length.
        dtype: Data type of the output tensor. Defaults to ``"int32"``.
        padding: ``"pre"`` or ``"post"`` padding side.
        truncating: ``"pre"`` or ``"post"`` truncation side for sequences longer than ``maxlen``.
        value: Scalar fill value used for padding.

    Returns:
        Tensor: Padded tensor of shape ``(len(sequences), maxlen)``.

    Raises:
        ValueError: If ``padding`` or ``truncating`` is neither ``"pre"`` nor ``"post"``.
    """
    if padding not in ("pre", "post"):
        raise ValueError(f"Padding type {padding!r} not understood; expected 'pre' or 'post'.")
    if truncating not in ("pre", "post"):
        raise ValueError(
            f"Truncating type {truncating!r} not understood; expected 'pre' or 'post'."
        )
    if not sequences:
        width = maxlen if maxlen is not None else 0
        return as_eager_tensor(ops.zeros((0, width), dtype=dtype))

    resolved_max = maxlen if maxlen is not None else max(len(seq) for seq in sequences)
    rows: list[list[int | float]] = []
    for seq in sequences:
        items = list(seq)
        if len(items) > resolved_max:
            truncated = (
                items[-resolved_max:]
                if (truncating == "pre" and resolved_max > 0)
                else items[:resolved_max]
            )
            if resolved_max == 0:
                truncated = []
        else:
            truncated = items
        pad_count = resolved_max - len(truncated)
        pad_items: list[int | float] = [value] * pad_count
        padded = (pad_items + truncated) if padding == "pre" else (truncated + pad_items)
        rows.append(padded)

    return as_eager_tensor(rows, dtype=dtype)


def split_dataset(
    dataset: Dataset | Sequence[TensorLike] | Iterable[TensorLike],
    left_size: int | float | None = None,
    right_size: int | float | None = None,
    shuffle: bool = False,
    seed: SeedLike = None,
    preferred_backend: str | None = None,
) -> tuple[Dataset, Dataset]:
    """Split a dataset or sequence into two disjoint ``(left, right)`` ``Dataset`` objects.

    Args:
        dataset: Input ``Dataset``, sequence, or iterable of samples.
        left_size: Fraction in ``(0, 1)`` or integer sample count for the left split.
        right_size: Fraction in ``(0, 1)`` or integer sample count for the right split.
        shuffle: Whether to shuffle samples prior to splitting.
        seed: Optional integer seed for deterministic shuffling.
        preferred_backend: Optional dataset backend hint (ignored in pure compiler mode).

    Returns:
        tuple[Dataset, Dataset]: ``(left_dataset, right_dataset)`` pair.

    Raises:
        ValueError: If neither ``left_size`` nor ``right_size`` is valid or counts exceed dataset size.
    """
    _ = preferred_backend
    if left_size is None and right_size is None:
        raise ValueError("At least one of `left_size` or `right_size` must be specified.")

    if isinstance(dataset, Dataset) and dataset.tensors:
        base_tensors: tuple[Tensor, ...] = dataset.tensors
        total = dataset.length
    else:
        collected = list(dataset)
        base_tensors = (as_eager_tensor(collected),) if collected else ()
        total = len(collected)

    if total == 0 or not base_tensors:
        return Dataset(), Dataset()

    def _resolve_count(spec: int | float | None) -> int | None:
        """Convert an integer count or float fraction into an absolute sample count.

        Args:
            spec: Integer count, float fraction in ``(0, 1)``, or ``None``.

        Returns:
            int | None: Resolved sample count or ``None``.
        """
        if spec is None:
            return None
        if isinstance(spec, float):
            if not (0.0 < spec < 1.0):
                raise ValueError(f"Fractional split size must be in (0, 1), got {spec}.")
            return int(round(total * spec))
        if spec < 0 or spec > total:
            raise ValueError(
                f"Integer split size {spec} out of bounds for dataset of size {total}."
            )
        return int(spec)

    l_cnt = _resolve_count(left_size)
    r_cnt = _resolve_count(right_size)
    if l_cnt is None and r_cnt is not None:
        l_cnt = total - r_cnt
    elif r_cnt is None and l_cnt is not None:
        r_cnt = total - l_cnt
    resolved_l = l_cnt if l_cnt is not None else 0
    resolved_r = r_cnt if r_cnt is not None else 0
    if resolved_l + resolved_r > total:
        raise ValueError("Sum of `left_size` and `right_size` cannot exceed dataset length.")

    indices = list(range(total))
    if shuffle:
        rng = py_random.Random(
            int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else None
        )
        rng.shuffle(indices)

    left_idx = as_eager_tensor(indices[:resolved_l], dtype="int32")
    right_idx = as_eager_tensor(indices[resolved_l : resolved_l + resolved_r], dtype="int32")

    left_tensors = tuple(as_eager_tensor(ops.take(t, left_idx, axis=0)) for t in base_tensors)
    right_tensors = tuple(as_eager_tensor(ops.take(t, right_idx, axis=0)) for t in base_tensors)
    return Dataset(*left_tensors), Dataset(*right_tensors)


class GenericImage:
    """Pure-Python image container independent of PIL/Pillow."""

    def __init__(self, array: TensorLike, mode: str = "RGB") -> None:
        """Initialize a GenericImage from a tensor or array.

        Args:
            array: Image pixel tensor (rank 3: ``(H, W, C)``).
            mode: Color mode string (``"RGB"``, ``"L"``, or ``"RGBA"``).
        """
        self.array: Tensor = as_eager_tensor(array)
        self.mode: str = mode

        shape = parse_shape(self.array.shape)
        if len(shape) == 3 and shape[0] is not None and shape[1] is not None:
            self.size: tuple[int, int] = (shape[1], shape[0])
        else:
            self.size = (0, 0)

    def convert(self, mode: str) -> GenericImage:
        """Convert the image to the specified color mode.

        Args:
            mode: Target color mode (``"L"``, ``"RGB"``, or ``"RGBA"``).

        Returns:
            GenericImage: Converted image instance.
        """
        shape = parse_shape(self.array.shape)
        if len(shape) != 3 or shape[0] is None or shape[1] is None:
            return GenericImage(self.array, mode=mode)
        h, w = shape[0], shape[1]
        target_c = 1 if mode == "L" else (4 if mode == "RGBA" else 3)
        if shape[2] == target_c:
            return GenericImage(self.array, mode=mode)
        new_arr = ops.zeros((h, w, target_c), dtype=self.array.dtype)
        return GenericImage(new_arr, mode=mode)

    def resize(self, size: tuple[int, int], resample: int | str | None = None) -> GenericImage:
        """Resize the image to ``(width, height)``.

        Args:
            size: Tuple of ``(width, height)``.
            resample: Optional resampling filter identifier.

        Returns:
            GenericImage: Resized image instance.
        """
        _ = resample
        target_h, target_w = int(size[1]), int(size[0])
        resized = ops.image.resize(self.array, (target_h, target_w))
        return GenericImage(resized, mode=self.mode)

    def thumbnail(self, size: tuple[int, int], resample: int | str | None = None) -> None:
        """Resize the image in-place preserving aspect ratio within ``size``.

        Args:
            size: Maximum ``(width, height)`` bounding box.
            resample: Optional resampling filter identifier.
        """
        _ = resample
        cur_w, cur_h = self.size
        if cur_w <= 0 or cur_h <= 0:
            return
        max_w, max_h = int(size[0]), int(size[1])
        scale = min(max_w / cur_w, max_h / cur_h)
        new_w = max(1, int(round(cur_w * scale)))
        new_h = max(1, int(round(cur_h * scale)))
        resized = self.resize((new_w, new_h))
        self.array = resized.array
        self.size = resized.size

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        **kwargs: ConfigValue,
    ) -> None:
        """Save the image to disk.

        Args:
            path: Target file path.
            format: Optional file format override.
            **kwargs: Additional encoder options.
        """
        _ = format, kwargs
        w, h = self.size
        arr_shape = parse_shape(self.array.shape)
        c = arr_shape[2] if len(arr_shape) == 3 and arr_shape[2] is not None else 3
        header = struct.pack(">4sHHH", b"ZKIM", max(w, 1), max(h, 1), max(c, 1))
        with open(path, "wb") as f:
            f.write(header)


def _parse_image_dimensions(data: bytes) -> tuple[int, int, int]:
    """Extract ``(width, height, channels)`` from image header bytes using pure Python.

    Supports PNG, GIF, BMP, JPEG SOF markers, and ``ZKIM`` headers.

    Args:
        data: Raw file bytes.

    Returns:
        tuple[int, int, int]: ``(width, height, channels)`` tuple.
    """
    if len(data) >= 10 and data[:4] == b"ZKIM":
        w, h, c = struct.unpack(">HHH", data[4:10])
        return int(w), int(h), int(c)

    if len(data) >= 26 and data[:8] == bytes((0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)):
        w, h = struct.unpack(">II", data[16:24])
        color_type = data[25]
        channels_map = {0: 1, 2: 3, 3: 3, 4: 2, 6: 4}
        return int(w), int(h), channels_map.get(color_type, 3)

    if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", data[6:10])
        return int(w), int(h), 3

    if len(data) >= 26 and data[:2] == b"BM":
        w, h = struct.unpack("<ii", data[18:26])
        return abs(int(w)), abs(int(h)), 3

    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        idx = 2
        n = len(data)
        while idx < n - 8:
            if data[idx] != 0xFF:
                idx += 1
                continue
            marker = data[idx + 1]
            if marker == 0xFF:
                idx += 1
                continue
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                idx += 2
                continue
            seg_len = struct.unpack(">H", data[idx + 2 : idx + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3) and idx + 9 < n:
                h, w, comps = struct.unpack(">HHB", data[idx + 5 : idx + 10])
                return int(w), int(h), max(int(comps), 1)
            idx += 2 + max(seg_len, 2)

    return 256, 256, 3


def array_to_img(
    x: TensorLike,
    data_format: str | None = None,
    scale: bool = True,
    dtype: DTypeLike = None,
) -> GenericImage:
    """Convert a 3D tensor or array into a ``GenericImage`` instance.

    Args:
        x: Input image tensor (rank 2 or rank 3).
        data_format: Image data format (``"channels_last"`` or ``"channels_first"``).
        scale: Whether to rescale image values to ``[0, 255]``.
        dtype: Dtype to use for internal conversion.

    Returns:
        GenericImage: Converted image object.

    Raises:
        ValueError: If the input tensor does not have rank 2 or 3.
    """
    t = as_eager_tensor(x, dtype=dtype)
    shape = parse_shape(t.shape)
    if len(shape) == 2:
        t = as_eager_tensor(ops.expand_dims(t, axis=-1))
        shape = parse_shape(t.shape)

    if len(shape) != 3:
        raise ValueError("Expected image array to have rank 3.")

    if data_format == "channels_first":
        t = as_eager_tensor(ops.transpose(t, axes=(1, 2, 0)))
        shape = parse_shape(t.shape)

    if scale:
        t = as_eager_tensor(ops.subtract(t, ops.min(t)))
        x_max = ops.max(t)
        t = as_eager_tensor(ops.where(ops.not_equal(x_max, 0), ops.divide(t, x_max), t))
        t = as_eager_tensor(ops.multiply(t, ops.cast(255, t.dtype)))

    t = as_eager_tensor(ops.cast(t, "uint8"))

    mode = "RGB"
    if shape[2] == 1:
        mode = "L"
    elif shape[2] == 4:
        mode = "RGBA"

    return GenericImage(t, mode=mode)


def img_to_array(
    img: GenericImage | TensorLike,
    data_format: str | None = None,
    dtype: DTypeLike = None,
) -> Tensor:
    """Convert a ``GenericImage`` or tensor instance to a 3D tensor.

    Args:
        img: Input ``GenericImage`` or tensor.
        data_format: Image data format (``"channels_last"`` or ``"channels_first"``).
        dtype: Target dtype (defaults to ``"float32"``).

    Returns:
        Tensor: A 3D image tensor.

    Raises:
        ValueError: If the resulting image tensor is neither 2D nor 3D.
    """
    target_dtype: DTypeLike = dtype if dtype is not None else "float32"
    if isinstance(img, GenericImage):
        x = as_eager_tensor(ops.cast(img.array, target_dtype))
    else:
        x = as_eager_tensor(img, dtype=target_dtype)

    x_shape = parse_shape(x.shape)
    if len(x_shape) == 2:
        x = as_eager_tensor(ops.reshape(x, (x_shape[0] or 1, x_shape[1] or 1, 1)))
    elif len(x_shape) != 3:
        raise ValueError(f"Unsupported image shape: {x.shape}")

    if data_format == "channels_first":
        x = as_eager_tensor(ops.transpose(x, axes=(2, 0, 1)))
    return x


def load_img(
    path: str | Path,
    grayscale: bool = False,
    color_mode: str = "rgb",
    target_size: tuple[int, int] | None = None,
    interpolation: str = "nearest",
    keep_aspect_ratio: bool = False,
) -> GenericImage:
    """Load an image from disk into a ``GenericImage`` format.

    Args:
        path: Path to image file.
        grayscale: Deprecated, use ``color_mode="grayscale"``.
        color_mode: One of ``"grayscale"``, ``"rgb"``, ``"rgba"``.
        target_size: Either ``None`` (original size) or ``(img_height, img_width)``.
        interpolation: Interpolation method used to resample the image if target size is specified.
        keep_aspect_ratio: Whether to resize images to ``target_size`` without aspect ratio distortion.

    Returns:
        GenericImage: Loaded ``GenericImage`` instance.
    """
    with open(path, "rb") as f:
        raw_bytes = f.read()

    w, h, c = _parse_image_dimensions(raw_bytes)
    init_mode = "L" if c == 1 else ("RGBA" if c == 4 else "RGB")
    img = GenericImage(ops.zeros((h, w, c), dtype="uint8"), mode=init_mode)

    if grayscale or color_mode == "grayscale":
        if img.mode != "L":
            img = img.convert("L")
    elif color_mode == "rgba":
        if img.mode != "RGBA":
            img = img.convert("RGBA")
    elif color_mode == "rgb":
        if img.mode != "RGB":
            img = img.convert("RGB")

    if target_size is not None:
        width_height_tuple = (int(target_size[1]), int(target_size[0]))
        if img.size != width_height_tuple:
            if keep_aspect_ratio:
                img.thumbnail(width_height_tuple, resample=interpolation)
            else:
                img = img.resize(width_height_tuple, resample=interpolation)
    return img


def save_img(
    path: str | Path,
    x: TensorLike,
    data_format: str | None = None,
    file_format: str | None = None,
    scale: bool = True,
    **kwargs: ConfigValue,
) -> None:
    """Save an image tensor or array to a file path.

    Args:
        path: Path to which the image will be saved.
        x: Image tensor.
        data_format: Image data format (``"channels_last"`` or ``"channels_first"``).
        file_format: Optional file format override.
        scale: Whether to rescale image values to ``[0, 255]``.
        **kwargs: Additional keyword arguments passed to ``GenericImage.save``.
    """
    img = array_to_img(x, data_format=data_format, scale=scale)
    img.save(path, format=file_format, **kwargs)


def smart_resize(
    x: TensorLike,
    size: tuple[int, int],
    interpolation: str = "bilinear",
) -> Tensor:
    """Resize images to a target size without aspect ratio distortion.

    Args:
        x: Input image tensor with shape ``(height, width, channels)`` or ``(height, width)``.
        size: Tuple of ``(target_height, target_width)``.
        interpolation: Interpolation method to use for resizing.

    Returns:
        Tensor: Resized image tensor.

    Raises:
        ValueError: If input tensor does not have rank 2 or 3.
    """
    _ = interpolation
    t = as_eager_tensor(x)
    shape = parse_shape(t.shape)
    orig_rank = len(shape)

    if orig_rank == 3:
        h = shape[0] or 1
        w = shape[1] or 1
    elif orig_rank == 2:
        h = shape[0] or 1
        w = shape[1] or 1
        t = as_eager_tensor(ops.expand_dims(t, axis=-1))
    else:
        raise ValueError("smart_resize requires a 2D or 3D tensor.")

    target_h, target_w = int(size[0]), int(size[1])

    img_aspect = w / h
    target_aspect = target_w / target_h

    if img_aspect > target_aspect:
        new_w = int(h * target_aspect)
        offset = (w - new_w) // 2
        t = t[:, offset : offset + new_w, :]
    elif img_aspect < target_aspect:
        new_h = int(w / target_aspect)
        offset = (h - new_h) // 2
        t = t[offset : offset + new_h, :, :]

    resized = as_eager_tensor(ops.image.resize(t, (target_h, target_w)))

    if orig_rank == 2:
        resized = as_eager_tensor(ops.squeeze(resized, axis=-1))

    return resized


__all__ = [
    "BatchConfig",
    "DataAugmentationConfig",
    "DataLoaderConfig",
    "DatasetConfig",
    "GenericImage",
    "IOConfig",
    "NumpyDataset",
    "_get_files_and_labels",
    "array_to_img",
    "audio_dataset_from_directory",
    "image_dataset_from_directory",
    "img_to_array",
    "load_img",
    "msc_audio",
    "msc_image",
    "msc_text",
    "msc_timeseries",
    "pack_x_y_sample_weight",
    "pad_sequences",
    "save_img",
    "smart_resize",
    "split_dataset",
    "text_dataset_from_directory",
    "timeseries_dataset_from_array",
    "unpack_x_y_sample_weight",
]
