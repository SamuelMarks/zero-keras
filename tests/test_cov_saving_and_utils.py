"""Complete line, branch, and function coverage tests for saving_api and utils modules."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import struct
from unittest import mock
import wave
import zipfile

from ml_switcheroo_compiler.core.dataset import Dataset
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue
import pytest

from zero_keras import ops
from zero_keras.operations import Node
from zero_keras.ops.core import as_eager_tensor
from zero_keras.saving import saving_api
from zero_keras.tensors import KerasTensor, Variable
from zero_keras.types import ConfigValue, TensorLike
from zero_keras.utils import dataset_utils, generic_utils, np_utils, operation_utils


class _CallableConfigStub:
    """Callable stub satisfying ``SupportsCall`` for config serialization fallbacks."""

    def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Evaluate the stub callable and return scalar zero.

        Args:
            *args: Positional tensor inputs.
            **kwargs: Keyword configuration options.

        Returns:
            TensorLike: Constant scalar ``0``.
        """
        _ = args, kwargs
        return 0

    def __str__(self) -> str:
        """Format deterministic string representation of the callable stub.

        Returns:
            str: Fixed label ``"callable_stub"``.
        """
        return "callable_stub"


class _VariablesCarrierStub:
    """Stub implementing ``VariablesCarrierProtocol`` for ``KerasFileEditor.compare``."""

    def __init__(self, count: int) -> None:
        """Initialize the carrier with ``count`` dummy ``Variable`` instances.

        Args:
            count: Number of variables to expose.
        """
        self._vars: list[Variable] = [Variable(1.0, name=f"v_{i}") for i in range(count)]

    @property
    def variables(self) -> Sequence[Variable]:
        """Return the sequence of tracked variables.

        Returns:
            Sequence[Variable]: List of ``Variable`` objects.
        """
        return self._vars


class _DTypePolicyStub:
    """Stub implementing ``DTypePolicyProtocol`` with non-optional string dtypes."""

    @property
    def name(self) -> str | None:
        """Return the policy identifier name.

        Returns:
            str | None: Policy name ``"float16"``.
        """
        return "float16"

    @property
    def compute_dtype(self) -> str:
        """Return the compute dtype string.

        Returns:
            str: Compute dtype ``"float16"``.
        """
        return "float16"

    @property
    def variable_dtype(self) -> str:
        """Return the variable storage dtype string.

        Returns:
            str: Variable dtype ``"float16"``.
        """
        return "float16"


def _write_pcm16_wav(filepath: Path, samples: Sequence[int]) -> None:
    """Write a mono 16-bit PCM WAV file using Python's ``wave`` module.

    Args:
        filepath: Destination ``.wav`` file path.
        samples: Signed 16-bit integer PCM samples to write.
    """
    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        payload = struct.pack(f"<{len(samples)}h", *samples) if samples else b""
        wf.writeframes(payload)


def test_saving_api_archive_helpers_and_editor_init(tmp_path: Path) -> None:
    """Cover ``_to_op_value``, ``_to_archive_dict``, and all ``KerasFileEditor.__init__`` branches.

    Args:
        tmp_path: Temporary directory fixture for test archives.
    """
    stub_fn = _CallableConfigStub()
    assert saving_api._to_op_value(stub_fn) == "callable_stub"
    assert saving_api._to_op_value([1, ("a", stub_fn), {"k": True, "n": None}]) == [
        1,
        ["a", "callable_stub"],
        {"k": True, "n": None},
    ]

    assert saving_api._to_archive_dict({}) == {}
    archived = saving_api._to_archive_dict(
        {
            "s": "text",
            "i": 3,
            "f": 1.5,
            "b": False,
            "lst": [1, "x"],
            "tup": (2, None),
            "dct": {"nested": 7},
            "nil": None,
            "fn": stub_fn,
        }
    )
    assert archived["s"] == "text"
    assert archived["lst"] == [1, "x"]
    assert archived["tup"] == [2, None]
    assert archived["dct"] == {"nested": 7}
    assert archived["nil"] == ""
    assert archived["fn"] == "callable_stub"

    # Non-existent path branch
    missing_editor = saving_api.KerasFileEditor(tmp_path / "does_not_exist.keras")
    assert missing_editor.weights_dict == {}
    assert missing_editor.summary() == f"KerasFileEditor({tmp_path / 'does_not_exist.keras'})"

    # Zip archive with dict config.json, dict metadata.json, and model.weights.h5
    full_zip = tmp_path / "full.keras"
    with zipfile.ZipFile(full_zip, "w") as zf:
        zf.writestr("config.json", json.dumps({"class_name": "Sequential"}))
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
        zf.writestr("model.weights.h5", b"placeholder_h5")

    fake_h5_weights: dict[str, OpValue] = {
        "dense/kernel": [[1.0, 2.0], [3.0, 4.0]],
        "bias": [0.5, -0.5],
        "trailing/": [9.0],
    }
    with mock.patch("zero_keras.saving.saving_api._read_h5_from_zip", return_value=fake_h5_weights):
        ed_full = saving_api.KerasFileEditor(full_zip)
    assert ed_full.config_dict == {"class_name": "Sequential"}
    assert ed_full.metadata_dict == {"keras_version": "3.8.0"}
    assert "dense" in ed_full.weights_dict
    assert "kernel" in ed_full.weights_dict["dense"]
    assert "root" in ed_full.weights_dict
    assert "bias" in ed_full.weights_dict["root"]
    assert "trailing/" in ed_full.weights_dict["trailing"]

    # Zip archive with empty weights dict from _read_h5_from_zip
    with mock.patch("zero_keras.saving.saving_api._read_h5_from_zip", return_value={}):
        ed_empty_h5 = saving_api.KerasFileEditor(full_zip)
    assert ed_empty_h5.weights_dict == {}

    # Zip archive with non-dict config.json/metadata.json and no model.weights.h5
    nondict_zip = tmp_path / "nondict.keras"
    with zipfile.ZipFile(nondict_zip, "w") as zf:
        zf.writestr("config.json", json.dumps([1, 2, 3]))
        zf.writestr("metadata.json", json.dumps("not_a_mapping"))
    ed_nondict = saving_api.KerasFileEditor(nondict_zip)
    assert ed_nondict.config_dict == {}
    assert ed_nondict.metadata_dict == {}
    assert ed_nondict.weights_dict == {}

    # Zip archive without config.json, metadata.json, or model.weights.h5
    bare_zip = tmp_path / "bare.keras"
    with zipfile.ZipFile(bare_zip, "w") as zf:
        zf.writestr("other.txt", "hello")
    ed_bare = saving_api.KerasFileEditor(bare_zip)
    assert ed_bare.config_dict == {}
    assert ed_bare.metadata_dict == {}
    assert ed_bare.weights_dict == {}

    # Non-zip weights file (real pickle format + mocked non-dict return)
    pkl_weights_path = tmp_path / "model.weights.pkl"
    with pkl_weights_path.open("wb") as pf:
        pickle.dump({"block/w": [1.0, 2.0], "root_w": [3.0], " group/": [4.0]}, pf)
    ed_pkl = saving_api.KerasFileEditor(pkl_weights_path)
    assert "w" in ed_pkl.weights_dict["block"]
    assert "root_w" in ed_pkl.weights_dict["root"]
    assert " group/" in ed_pkl.weights_dict[" group"]

    with mock.patch("zero_keras.saving.saving_api.load_weights", return_value=[1.0, 2.0]):
        ed_non_dict_loaded = saving_api.KerasFileEditor(pkl_weights_path)
    assert ed_non_dict_loaded.weights_dict == {}


def test_saving_api_editor_mutations_and_persistence(tmp_path: Path) -> None:
    """Cover all mutation, comparison, serialization, and config methods on ``KerasFileEditor``.

    Args:
        tmp_path: Temporary directory fixture for saved outputs.
    """
    archive_path = tmp_path / "editable.keras"
    ed = saving_api.KerasFileEditor(archive_path)
    ed.config_dict = {"name": "demo", "layers": [{"units": 2}]}
    ed.metadata_dict = {"version": 1}

    ed.add_object("dense_1", {"kernel": [[1.0, 0.0], [0.0, 1.0]], "bias": [0.0, 0.0]})
    ed.add_object("empty_group", {})
    with pytest.raises(ValueError, match="already exists"):
        ed.add_object("dense_1", {"kernel": [1.0]})

    ed.add_weights("root", {"global_step": [5.0]})
    ed.add_weights("dense_1", {})

    summary_text = ed.summary()
    assert "dense_1:" in summary_text
    assert "kernel: shape=(2, 2)" in summary_text
    assert "empty_group:" in summary_text

    # compare: match, mismatch, and non-VariablesCarrierProtocol input
    assert ed.compare(_VariablesCarrierStub(3)) == {
        "status": "match",
        "archive_weights": "3",
        "reference_weights": "3",
    }
    assert ed.compare(_VariablesCarrierStub(1)) == {
        "status": "mismatch",
        "archive_weights": "3",
        "reference_weights": "1",
    }
    assert ed.compare(as_eager_tensor([1.0])) == {
        "status": "mismatch",
        "archive_weights": "3",
        "reference_weights": "0",
    }

    # rename_object
    ed.rename_object("dense_1", "dense_renamed")
    assert "dense_renamed" in ed.weights_dict
    assert "dense_1" not in ed.weights_dict
    with pytest.raises(KeyError, match="not found"):
        ed.rename_object("missing_obj", "other")

    # delete_weight
    ed.delete_weight("dense_renamed", "bias")
    assert "bias" not in ed.weights_dict["dense_renamed"]
    with pytest.raises(KeyError, match="not found"):
        ed.delete_weight("missing_obj", "bias")
    with pytest.raises(KeyError, match="not found"):
        ed.delete_weight("dense_renamed", "missing_weight")

    # _flattened_weights
    flat = ed._flattened_weights()
    assert set(flat.keys()) == {"dense_renamed/kernel", "global_step"}

    # resave_weights
    resaved_pkl = tmp_path / "resaved_weights.pkl"
    ed.resave_weights(resaved_pkl)
    assert resaved_pkl.is_file()

    # delete_object
    ed.delete_object("empty_group")
    ed.delete_object("dense_renamed")
    ed.delete_object("root")
    with pytest.raises(KeyError, match="not found"):
        ed.delete_object("already_gone")

    # save (real zip write and roundtrip reload)
    saved_keras = tmp_path / "saved_out.keras"
    ed.save(saved_keras)
    assert zipfile.is_zipfile(saved_keras)

    reloaded = saving_api.KerasFileEditor(saved_keras)
    assert reloaded.config_dict == {"name": "demo", "layers": [{"units": 2}]}
    assert reloaded.metadata_dict == {"version": 1}

    # get_config and from_config
    cfg = reloaded.get_config()
    assert cfg == {"filepath": str(saved_keras)}
    from_cfg = saving_api.KerasFileEditor.from_config(cfg)
    assert from_cfg.filepath == str(saved_keras)
    from_nil_cfg = saving_api.KerasFileEditor.from_config({"filepath": None})
    assert from_nil_cfg.filepath == ""


def test_dataset_utils_discovery_and_labels(tmp_path: Path) -> None:
    """Cover ``_get_files_and_labels``, ``_build_label_tensor``, and ``_finalize_dataset``.

    Args:
        tmp_path: Temporary directory fixture for synthetic directory trees.
    """
    with pytest.raises(ValueError, match="Invalid `subset`"):
        dataset_utils._get_files_and_labels(
            tmp_path,
            dataset_utils.IOConfig(subset="invalid", validation_split=0.2),
        )
    with pytest.raises(ValueError, match="`validation_split` must be set"):
        dataset_utils._get_files_and_labels(
            tmp_path,
            dataset_utils.IOConfig(subset="training", validation_split=None),
        )

    # Non-existent root with and without explicit class_names
    missing_dir = tmp_path / "no_such_dir"
    assert dataset_utils._get_files_and_labels(
        missing_dir,
        dataset_utils.IOConfig(class_names=("c0", "c1")),
    ) == ([], [], ["c0", "c1"])
    assert dataset_utils._get_files_and_labels(
        missing_dir,
        dataset_utils.IOConfig(class_names=None),
    ) == ([], [], [])

    # Subdirectory discovery with hidden files, non-matching suffixes, and missing class dir
    cls_root = tmp_path / "classified"
    (cls_root / "cat").mkdir(parents=True)
    (cls_root / "dog").mkdir(parents=True)
    (cls_root / ".hidden_dir").mkdir(parents=True)
    (cls_root / "cat" / ".DS_Store").write_text("ignore", encoding="utf-8")
    (cls_root / "cat" / "notes.md").write_text("ignore", encoding="utf-8")
    (cls_root / "cat" / "a.txt").write_text("meow", encoding="utf-8")
    (cls_root / "cat" / "b.txt").write_text("purr", encoding="utf-8")
    (cls_root / "dog" / "c.txt").write_text("woof", encoding="utf-8")
    (cls_root / "dog" / "d.txt").write_text("bark", encoding="utf-8")

    files_all, labels_all, classes_all = dataset_utils._get_files_and_labels(
        cls_root,
        dataset_utils.IOConfig(
            labels="inferred",
            class_names=("cat", "missing_cls", "dog"),
            validation_split=0.5,
            subset=None,
        ),
        allowed_extensions=frozenset({".txt"}),
    )
    assert len(files_all) == 4
    assert labels_all == [0, 0, 2, 2]
    assert classes_all == ["cat", "missing_cls", "dog"]

    # Unfiltered allowed_extensions=None branch on inferred class dirs
    files_unfiltered, _, _ = dataset_utils._get_files_and_labels(
        cls_root,
        dataset_utils.IOConfig(labels="inferred"),
        allowed_extensions=None,
    )
    assert len(files_unfiltered) == 5

    # Training and validation split slices
    train_files, train_labels, _ = dataset_utils._get_files_and_labels(
        cls_root,
        dataset_utils.IOConfig(labels="inferred", validation_split=0.5, subset="training"),
        allowed_extensions=frozenset({".txt"}),
    )
    val_files, val_labels, _ = dataset_utils._get_files_and_labels(
        cls_root,
        dataset_utils.IOConfig(labels="inferred", validation_split=0.5, subset="validation"),
        allowed_extensions=frozenset({".txt"}),
    )
    assert len(train_files) == 2
    assert train_labels == [0, 0]
    assert len(val_files) == 2
    assert val_labels == [1, 1]

    # Flat directory walk with explicit sequence labels and labels=None
    flat_root = tmp_path / "flat"
    flat_root.mkdir()
    (flat_root / ".dotfile").write_text("skip", encoding="utf-8")
    (flat_root / "skip.bin").write_bytes(b"\x00\x01")
    (flat_root / "s1.txt").write_text("one", encoding="utf-8")
    (flat_root / "s2.txt").write_text("two", encoding="utf-8")

    flat_files, explicit_lbls, _ = dataset_utils._get_files_and_labels(
        flat_root,
        dataset_utils.IOConfig(labels=[1, 0]),
        allowed_extensions=frozenset({".txt"}),
    )
    assert len(flat_files) == 2
    assert explicit_lbls == [1, 0]

    flat_all_ext, no_lbls, _ = dataset_utils._get_files_and_labels(
        flat_root,
        dataset_utils.IOConfig(labels=None),
        allowed_extensions=None,
    )
    assert len(flat_all_ext) == 3
    assert no_lbls == []

    # _build_label_tensor modes
    assert dataset_utils._build_label_tensor([0, 1], None, 2) is None
    assert dataset_utils._build_label_tensor([], "int", 2) is None
    int_t = dataset_utils._build_label_tensor([0, 1], "int", 2)
    assert int_t is not None and int_t.shape == (2,)
    bin_t = dataset_utils._build_label_tensor([0, 1], "binary", 2)
    assert bin_t is not None and bin_t.shape == (2, 1)
    cat_t = dataset_utils._build_label_tensor([0, 2], "categorical", 2)
    assert cat_t is not None and cat_t.shape == (2, 3)
    with pytest.raises(ValueError, match="Unsupported label_mode"):
        dataset_utils._build_label_tensor([0, 1], "invalid_mode", 2)

    # _finalize_dataset with shuffle=True and batch_size=None
    unbatched = dataset_utils._finalize_dataset(
        as_eager_tensor([[1.0], [2.0], [3.0]]),
        None,
        dataset_utils.BatchConfig(batch_size=None, shuffle=True, seed=11),
    )
    assert unbatched.length == 3


def test_dataset_utils_audio_image_text_timeseries_loaders(tmp_path: Path) -> None:
    """Cover real directory loaders for audio, image, text, and sliding-window timeseries.

    Args:
        tmp_path: Temporary directory fixture for media and text datasets.
    """
    # 1. Audio dataset: empty dir, valid PCM wavs, 0-frame wav, corrupt wav, broken symlink, subset="both"
    empty_audio_dir = tmp_path / "empty_audio"
    empty_audio_dir.mkdir()
    empty_audio_ds = dataset_utils.audio_dataset_from_directory(empty_audio_dir)
    assert isinstance(empty_audio_ds, Dataset) and empty_audio_ds.length == 0

    audio_dir = tmp_path / "audio_data"
    (audio_dir / "yes").mkdir(parents=True)
    (audio_dir / "no").mkdir(parents=True)
    _write_pcm16_wav(audio_dir / "yes" / "a1.wav", [1000, -1000, 2000, -2000, 500, -500])
    _write_pcm16_wav(audio_dir / "yes" / "a2_empty.wav", [])
    (audio_dir / "no" / "b1_corrupt.wav").write_bytes(b"NOT_A_VALID_RIFF_WAVE")
    os.symlink(str(tmp_path / "missing_target.wav"), str(audio_dir / "no" / "b2_broken.wav"))

    audio_both = dataset_utils.audio_dataset_from_directory(
        audio_dir,
        label_mode="categorical",
        batch_size=2,
        output_sequence_length=4,
        shuffle=True,
        seed=7,
        validation_split=0.5,
        subset="both",
    )
    assert isinstance(audio_both, tuple)
    assert audio_both[0].length == 2
    assert audio_both[1].length == 2

    audio_single = dataset_utils.audio_dataset_from_directory(
        audio_dir,
        label_mode="binary",
        batch_size=2,
        output_sequence_length=8,
        shuffle=False,
    )
    assert isinstance(audio_single, Dataset) and audio_single.length == 4

    # 2. Image dataset: empty dir, grayscale/rgb/rgba, crop_to_aspect_ratio, subset="both"
    empty_img_dir = tmp_path / "empty_img"
    empty_img_dir.mkdir()
    empty_img_ds = dataset_utils.image_dataset_from_directory(empty_img_dir)
    assert isinstance(empty_img_ds, Dataset) and empty_img_ds.length == 0

    img_dir = tmp_path / "img_data"
    (img_dir / "cls0").mkdir(parents=True)
    (img_dir / "cls1").mkdir(parents=True)
    dataset_utils.save_img(img_dir / "cls0" / "i1.png", ops.zeros((8, 8, 3)))
    dataset_utils.save_img(img_dir / "cls0" / "i2.png", ops.zeros((6, 6, 1)))
    dataset_utils.save_img(img_dir / "cls1" / "i3.png", ops.zeros((8, 8, 4)))
    dataset_utils.save_img(img_dir / "cls1" / "i4.png", ops.zeros((4, 4, 3)))

    img_both = dataset_utils.image_dataset_from_directory(
        img_dir,
        color_mode="grayscale",
        image_size=(4, 4),
        batch_size=2,
        shuffle=True,
        seed=3,
        validation_split=0.5,
        subset="both",
        crop_to_aspect_ratio=True,
    )
    assert isinstance(img_both, tuple)
    assert img_both[0].length == 2
    assert img_both[1].length == 2

    img_rgba = dataset_utils.image_dataset_from_directory(
        img_dir,
        color_mode="rgba",
        image_size=(4, 4),
        batch_size=4,
        shuffle=False,
    )
    assert isinstance(img_rgba, Dataset) and img_rgba.length == 4

    # 3. Text dataset: empty dir, empty text file, max_length truncation, subset="both"
    empty_txt_dir = tmp_path / "empty_txt"
    empty_txt_dir.mkdir()
    empty_txt_ds = dataset_utils.text_dataset_from_directory(empty_txt_dir)
    assert isinstance(empty_txt_ds, Dataset) and empty_txt_ds.length == 0

    txt_dir = tmp_path / "txt_data"
    (txt_dir / "neg").mkdir(parents=True)
    (txt_dir / "pos").mkdir(parents=True)
    (txt_dir / "neg" / "t1.txt").write_text("bad movie", encoding="utf-8")
    (txt_dir / "neg" / "t2_empty.txt").write_text("", encoding="utf-8")
    (txt_dir / "pos" / "t3.txt").write_text("great film", encoding="utf-8")
    (txt_dir / "pos" / "t4.txt").write_text("superb", encoding="utf-8")

    txt_both = dataset_utils.text_dataset_from_directory(
        txt_dir,
        max_length=5,
        batch_size=2,
        shuffle=True,
        seed=9,
        validation_split=0.5,
        subset="both",
    )
    assert isinstance(txt_both, tuple)
    assert txt_both[0].length == 2
    assert txt_both[1].length == 2

    txt_full = dataset_utils.text_dataset_from_directory(
        txt_dir,
        max_length=None,
        label_mode=None,
        batch_size=2,
        shuffle=False,
    )
    assert isinstance(txt_full, Dataset) and txt_full.length == 4

    # 4. Timeseries dataset: validation errors, empty windows, targets=None and targets=[...]
    with pytest.raises(ValueError, match="must be positive"):
        dataset_utils.timeseries_dataset_from_array([1.0, 2.0, 3.0], None, sequence_length=0)

    ts_empty = dataset_utils.timeseries_dataset_from_array(
        [1.0, 2.0, 3.0],
        None,
        sequence_length=5,
    )
    assert ts_empty.length == 0

    series = [[float(i), float(i * 2)] for i in range(8)]
    targets = [float(i * 10) for i in range(8)]
    ts_with_targets = dataset_utils.timeseries_dataset_from_array(
        series,
        targets,
        sequence_length=2,
        sequence_stride=2,
        sampling_rate=2,
        batch_size=2,
        shuffle=True,
        seed=13,
        start_index=1,
        end_index=7,
    )
    assert ts_with_targets.length == 2

    ts_no_targets = dataset_utils.timeseries_dataset_from_array(
        series,
        None,
        sequence_length=3,
        batch_size=4,
        shuffle=False,
    )
    assert ts_no_targets.length == 6


def test_dataset_utils_pack_unpack_pad_and_split() -> None:
    """Cover ``pack_x_y_sample_weight``, ``unpack_x_y_sample_weight``, ``pad_sequences``, and ``split_dataset``."""
    x_t = as_eager_tensor([1.0, 2.0])
    y_t = as_eager_tensor([0, 1])
    sw_t = as_eager_tensor([0.5, 1.5])

    assert dataset_utils.pack_x_y_sample_weight(x_t) is x_t
    tup_x: tuple[TensorLike, TensorLike] = (x_t, x_t)
    assert dataset_utils.pack_x_y_sample_weight(tup_x) == (tup_x,)
    assert dataset_utils.pack_x_y_sample_weight(x_t, y_t) == (x_t, y_t)
    assert dataset_utils.pack_x_y_sample_weight(x_t, y_t, sw_t) == (x_t, y_t, sw_t)
    packed_no_y = dataset_utils.pack_x_y_sample_weight(x_t, None, sw_t)
    assert isinstance(packed_no_y, tuple) and len(packed_no_y) == 3

    assert dataset_utils.unpack_x_y_sample_weight([1, 2]) == ([1, 2], None, None)
    assert dataset_utils.unpack_x_y_sample_weight(x_t) == (x_t, None, None)
    assert dataset_utils.unpack_x_y_sample_weight((x_t,)) == (x_t, None, None)
    assert dataset_utils.unpack_x_y_sample_weight((x_t, y_t)) == (x_t, y_t, None)
    assert dataset_utils.unpack_x_y_sample_weight((x_t, y_t, sw_t)) == (x_t, y_t, sw_t)
    with pytest.raises(ValueError, match="found tuple of length 4"):
        dataset_utils.unpack_x_y_sample_weight((x_t, y_t, sw_t, x_t))

    # pad_sequences
    with pytest.raises(ValueError, match="Padding type"):
        dataset_utils.pad_sequences([[1, 2]], padding="middle")
    with pytest.raises(ValueError, match="Truncating type"):
        dataset_utils.pad_sequences([[1, 2]], truncating="middle")

    empty_padded = dataset_utils.pad_sequences([], maxlen=None)
    assert empty_padded.shape == (0, 0)
    empty_padded_w = dataset_utils.pad_sequences([], maxlen=3)
    assert empty_padded_w.shape == (0, 3)

    pre_padded = dataset_utils.pad_sequences(
        [[1, 2, 3], [4]], maxlen=2, padding="pre", truncating="pre"
    )
    assert pre_padded.shape == (2, 2)
    post_padded = dataset_utils.pad_sequences(
        [[1, 2, 3], [4]],
        maxlen=None,
        padding="post",
        truncating="post",
        value=-1,
    )
    assert post_padded.shape == (2, 3)
    post_trunc = dataset_utils.pad_sequences(
        [[1, 2, 3]], maxlen=2, padding="post", truncating="post"
    )
    assert post_trunc.shape == (1, 2)
    zero_max = dataset_utils.pad_sequences([[1, 2]], maxlen=0)
    assert zero_max.shape == (1, 0)

    # split_dataset
    with pytest.raises(ValueError, match="At least one of `left_size` or `right_size`"):
        dataset_utils.split_dataset([[1.0], [2.0]])

    empty_l, empty_r = dataset_utils.split_dataset([], left_size=0.5)
    assert empty_l.length == 0 and empty_r.length == 0

    base_ds = dataset_utils.NumpyDataset(
        [[1.0], [2.0], [3.0], [4.0]], [10, 20, 30, 40], batch_size=2
    )
    ds_left, ds_right = dataset_utils.split_dataset(base_ds, left_size=0.5, shuffle=True, seed=21)
    assert ds_left.length == 2 and ds_right.length == 2

    seq_left, seq_right = dataset_utils.split_dataset(
        [[1.0], [2.0], [3.0], [4.0]],
        left_size=None,
        right_size=0.25,
        shuffle=False,
    )
    assert seq_left.length == 3 and seq_right.length == 1

    both_left, both_right = dataset_utils.split_dataset(
        [[1.0], [2.0], [3.0], [4.0]],
        left_size=1,
        right_size=2,
    )
    assert both_left.length == 1 and both_right.length == 2

    with pytest.raises(ValueError, match="Fractional split size"):
        dataset_utils.split_dataset([[1.0], [2.0]], left_size=1.5)
    with pytest.raises(ValueError, match="Integer split size"):
        dataset_utils.split_dataset([[1.0], [2.0]], right_size=5)
    with pytest.raises(ValueError, match="cannot exceed dataset length"):
        dataset_utils.split_dataset([[1.0], [2.0], [3.0], [4.0]], left_size=3, right_size=2)


def test_generic_utils_remaining_lines_and_branches(tmp_path: Path) -> None:
    """Cover ``PyDataset``, ``standardize_dtype``, ``set_random_seed``, ``get_file``, and ``Progbar``.

    Args:
        tmp_path: Temporary directory fixture for ``get_file`` caching and hash tests.
    """

    class _MiniPyDataset(generic_utils.PyDataset):
        """Concrete ``PyDataset`` subclass verifying epoch hooks and ``num_batches``."""

        def __getitem__(self, index: int) -> TensorLike:
            """Return batch tensor at ``index``.

            Args:
                index: Zero-based batch index.

            Returns:
                TensorLike: Integer batch scalar.
            """
            return index

        def __len__(self) -> int:
            """Return fixed batch count.

            Returns:
                int: Total batch count ``3``.
            """
            return 3

    mini_ds = _MiniPyDataset()
    mini_ds.on_epoch_begin()
    assert mini_ds.num_batches == 3

    # standardize_dtype
    assert generic_utils.standardize_dtype(None) == "float32"
    assert generic_utils.standardize_dtype(_DTypePolicyStub()) == "float16"
    assert generic_utils.standardize_dtype(DType.Float32) == "float32"
    assert generic_utils.standardize_dtype("int32") == "int32"

    # set_random_seed invalid type branch (bool is rejected even though bool subclasses int)
    with pytest.raises(TypeError, match="Expected `seed` to be an integer"):
        generic_utils.set_random_seed(True)

    # get_file error branches
    with pytest.raises(ValueError, match="Must specify at least one"):
        generic_utils.get_file(fname=None, origin=None)

    with pytest.raises(ValueError, match="no `origin` URL was supplied"):
        generic_utils.get_file(fname="absent.bin", origin=None, cache_dir=tmp_path)

    with pytest.raises(FileNotFoundError, match="Local origin file not found"):
        generic_utils.get_file(
            fname="missing_local.bin",
            origin=f"file://{tmp_path / 'nonexistent_source.bin'}",
            cache_dir=tmp_path,
        )

    # HTTP download branch via mocked urlopen + SHA-256 verification + plain extract=True fallthrough
    payload = b"verified remote payload"
    sha256_hex = hashlib.sha256(payload).hexdigest()
    md5_hex = hashlib.md5(payload).hexdigest()

    def _fake_urlopen(url: str) -> io.BytesIO:
        """Return an in-memory ``BytesIO`` response stream for ``url``.

        Args:
            url: Requested HTTP(S) URL string.

        Returns:
            io.BytesIO: In-memory byte stream containing ``payload``.
        """
        _ = url
        return io.BytesIO(payload)

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        downloaded = generic_utils.get_file(
            fname=None,
            origin="https://example.com/archive_plain.txt",
            file_hash=sha256_hex,
            hash_algorithm="auto",
            extract=True,
            cache_dir=tmp_path,
        )
    assert Path(downloaded).read_bytes() == payload

    # Cached file hit with matching md5_hash (explicit algo="md5") and 32-char auto md5
    cached_md5 = generic_utils.get_file(
        fname="archive_plain.txt",
        origin=None,
        md5_hash=md5_hex,
        cache_dir=tmp_path,
    )
    assert cached_md5 == downloaded

    cached_auto_md5 = generic_utils.get_file(
        fname="archive_plain.txt",
        origin=None,
        file_hash=md5_hex,
        hash_algorithm="auto",
        cache_dir=tmp_path,
    )
    assert cached_auto_md5 == downloaded

    # Stale cached file hash mismatch triggers re-download; bad origin hash raises ValueError
    src_file = tmp_path / "fresh_origin.bin"
    src_file.write_bytes(b"new_bytes")
    stale_target = tmp_path / "datasets" / "stale.bin"
    stale_target.write_bytes(b"old_bytes")
    refreshed = generic_utils.get_file(
        fname="stale.bin",
        origin=f"file://{src_file}",
        file_hash=hashlib.sha256(b"new_bytes").hexdigest(),
        hash_algorithm="sha256",
        cache_dir=tmp_path,
    )
    assert Path(refreshed).read_bytes() == b"new_bytes"

    with pytest.raises(ValueError, match="Hash mismatch"):
        generic_utils.get_file(
            fname="bad_digest.bin",
            origin=f"file://{src_file}",
            file_hash="0" * 64,
            cache_dir=tmp_path,
            force_download=True,
        )
    assert not (tmp_path / "datasets" / "bad_digest.bin").exists()

    # Progbar.update(values=None) and Progbar.add(...)
    pb = generic_utils.Progbar(target=10)
    pb.update(2, values=None)
    pb.add(3, values=[("loss", 0.25)])
    assert pb._seen_so_far == 5


def test_np_utils_and_operation_utils_full_coverage() -> None:
    """Cover remaining branches in ``np_utils`` and full DAG traversal in ``operation_utils``."""
    # np_utils: boolean indices, non-positive num_classes, non-positive norm order
    bool_cat = np_utils.to_categorical([False, True], num_classes=2)
    assert bool_cat.shape == (2, 2)

    with pytest.raises(ValueError, match="num_classes must be positive"):
        np_utils.to_categorical([0, 1], num_classes=0)

    with pytest.raises(ValueError, match="Norm order must be positive"):
        np_utils.normalize([3.0, 4.0], order=0)

    # operation_utils: empty input + diamond symbolic DAG with None history, self-parent, and empty-parent roots
    assert operation_utils.get_source_inputs([]) == []

    root_plain = KerasTensor((4, 2), name="root_plain")
    root_self = KerasTensor((4, 2), name="root_self")
    Node(operation=None, call_args=[root_self], outputs=root_self)

    root_empty = KerasTensor((4, 2), name="root_empty")
    Node(operation=None, call_args=[], outputs=root_empty)

    branch_left = KerasTensor((4, 2), name="branch_left")
    Node(operation=None, call_args=[(root_plain, root_self)], outputs=branch_left)

    branch_right = KerasTensor((4, 2), name="branch_right")
    Node(operation=None, call_args=[root_plain, root_empty], outputs=branch_right)

    merged_out = KerasTensor((4, 2), name="merged_out")
    Node(operation=None, call_args=[branch_left, branch_right], outputs=merged_out)

    sources = operation_utils.get_source_inputs([(merged_out, branch_left)])
    assert sources == [root_plain, root_self, root_empty]
