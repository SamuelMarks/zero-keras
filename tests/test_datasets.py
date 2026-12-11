"""Unit and behavioral tests for datasets in zero_keras."""

from __future__ import annotations

import io
from types import TracebackType
from unittest import mock

import pytest

from zero_keras import datasets, ops, random
from zero_keras.types import TensorLike


class _FakeArchiveContext:
    """Typed context manager stub returning a preconfigured array mapping for ``ops.load``."""

    def __init__(self, payload: dict[str, TensorLike]) -> None:
        """Initialize the archive context stub.

        Args:
            payload: Mapping of archive keys to tensor or sequence data.
        """
        self._payload = payload

    def __enter__(self) -> dict[str, TensorLike]:
        """Enter the archive context and return the stored payload.

        Returns:
            dict[str, TensorLike]: Stored archive mapping.
        """
        return self._payload

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the archive context cleanly.

        Args:
            exc_type: Raised exception class, if any.
            exc_val: Raised exception instance, if any.
            exc_tb: Exception traceback, if any.
        """
        _ = exc_type, exc_val, exc_tb


def test_boston_housing() -> None:
    """Test ``boston_housing`` behavior and edge cases in ``test_datasets``."""
    x_dummy = random.uniform((100, 13))
    y_dummy = random.uniform((100,))

    with mock.patch("zero_keras.datasets.boston_housing.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.npz"
        with mock.patch(
            "zero_keras.ops.load",
            return_value=_FakeArchiveContext({"x": x_dummy, "y": y_dummy}),
        ):
            (x_train, y_train), (x_test, y_test) = datasets.boston_housing.load_data()

            assert ops.shape(x_train) == (80, 13)
            assert ops.shape(y_train) == (80,)
            assert ops.shape(x_test) == (20, 13)
            assert ops.shape(y_test) == (20,)


def test_cifar10() -> None:
    """Test ``cifar10`` behavior and edge cases in ``test_datasets``."""
    x_dummy = random.uniform((10000, 3, 32, 32))
    y_dummy = random.uniform((10000,))

    with mock.patch("zero_keras.datasets.cifar10.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy_dir"
        with (
            mock.patch("os.path.exists", return_value=False),
            mock.patch(
                "zero_keras.datasets.cifar10.load_batch",
                return_value=(x_dummy, y_dummy),
            ),
        ):
            (x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

            assert ops.shape(x_train) == (50000, 32, 32, 3)
            assert ops.shape(y_train) == (50000, 1)
            assert ops.shape(x_test) == (10000, 32, 32, 3)
            assert ops.shape(y_test) == (10000, 1)


def test_cifar100() -> None:
    """Test ``cifar100`` behavior and edge cases in ``test_datasets``."""
    x_dummy = random.uniform((10000, 3, 32, 32))
    y_dummy = random.uniform((10000,))

    with mock.patch("zero_keras.datasets.cifar100.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy_dir"
        with (
            mock.patch("os.path.exists", return_value=False),
            mock.patch(
                "zero_keras.datasets.cifar100.load_batch",
                return_value=(x_dummy, y_dummy),
            ),
        ):
            (x_train, y_train), (_x_test, _y_test) = datasets.cifar100.load_data()

            assert ops.shape(x_train) == (10000, 32, 32, 3)
            assert ops.shape(y_train) == (10000, 1)


def test_cifar100_coarse() -> None:
    """Test ``cifar100_coarse`` behavior and edge cases in ``test_datasets``."""
    x_dummy = random.uniform((10000, 3, 32, 32))
    y_dummy = random.uniform((10000,))

    with mock.patch("zero_keras.datasets.cifar100.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy_dir"
        with (
            mock.patch("os.path.exists", return_value=False),
            mock.patch(
                "zero_keras.datasets.cifar100.load_batch",
                return_value=(x_dummy, y_dummy),
            ),
        ):
            (x_train, y_train), (_x_test, _y_test) = datasets.cifar100.load_data(
                label_mode="coarse"
            )

            assert ops.shape(x_train) == (10000, 32, 32, 3)
            assert ops.shape(y_train) == (10000, 1)

    with pytest.raises(ValueError):
        datasets.cifar100.load_data(label_mode="invalid")


def test_mnist() -> None:
    """Test ``mnist`` behavior and edge cases in ``test_datasets``."""
    x_train_d, y_train_d = ops.zeros((60000, 28, 28)), ops.zeros((60000,))
    x_test_d, y_test_d = ops.zeros((10000, 28, 28)), ops.zeros((10000,))

    with mock.patch("zero_keras.datasets.mnist.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.npz"
        with mock.patch(
            "zero_keras.ops.load",
            return_value=_FakeArchiveContext(
                {
                    "x_train": x_train_d,
                    "y_train": y_train_d,
                    "x_test": x_test_d,
                    "y_test": y_test_d,
                }
            ),
        ):
            (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

            assert ops.shape(x_train) == (60000, 28, 28)
            assert ops.shape(y_train) == (60000,)
            assert ops.shape(x_test) == (10000, 28, 28)
            assert ops.shape(y_test) == (10000,)


def test_cifar_load_batch() -> None:
    """Test ``cifar_load_batch`` behavior and edge cases in ``test_datasets``."""
    import os
    import pickle

    dummy_data = ops.zeros((10, 3072), dtype="uint8")
    dummy_labels = [0] * 10
    dummy_dict = {b"data": dummy_data, b"labels": dummy_labels}

    with open("dummy_batch.bin", "wb") as f:
        pickle.dump(dummy_dict, f)

    try:
        data, labels = datasets.cifar10.load_batch("dummy_batch.bin")
        assert ops.shape(data) == (10, 3, 32, 32)
        assert isinstance(labels, list) and len(labels) == 10
    finally:
        if os.path.exists("dummy_batch.bin"):
            os.remove("dummy_batch.bin")


def test_cifar100_load_batch() -> None:
    """Test ``cifar100_load_batch`` behavior and edge cases in ``test_datasets``."""
    import os
    import pickle

    dummy_data = ops.zeros((10, 3072), dtype="uint8")
    dummy_labels = [0] * 10
    dummy_dict = {b"data": dummy_data, b"fine_labels": dummy_labels}

    with open("dummy_batch100.bin", "wb") as f:
        pickle.dump(dummy_dict, f)

    try:
        data, labels = datasets.cifar100.load_batch("dummy_batch100.bin")
        assert ops.shape(data) == (10, 3, 32, 32)
        assert isinstance(labels, list) and len(labels) == 10
    finally:
        if os.path.exists("dummy_batch100.bin"):
            os.remove("dummy_batch100.bin")


def test_fashion_mnist() -> None:
    """Test ``fashion_mnist`` behavior and edge cases in ``test_datasets``."""
    x_train_d = b"\x00" * (60000 * 28 * 28 + 16)
    y_train_d = b"\x00" * (60000 + 8)
    x_test_d = b"\x00" * (10000 * 28 * 28 + 16)
    y_test_d = b"\x00" * (10000 + 8)

    with mock.patch("zero_keras.datasets.fashion_mnist.get_file") as mock_get_file:
        mock_get_file.side_effect = ["p0", "p1", "p2", "p3"]
        with mock.patch(
            "gzip.open",
            side_effect=[
                io.BytesIO(y_train_d),
                io.BytesIO(x_train_d),
                io.BytesIO(y_test_d),
                io.BytesIO(x_test_d),
            ],
        ):
            (x_train, y_train), (x_test, y_test) = datasets.fashion_mnist.load_data()

            assert ops.shape(x_train) == (60000, 28, 28)
            assert ops.shape(y_train) == (60000,)
            assert ops.shape(x_test) == (10000, 28, 28)
            assert ops.shape(y_test) == (10000,)


def test_imdb() -> None:
    """Test ``imdb`` behavior and edge cases in ``test_datasets``."""
    x_train_d = [[1, 2, 3], [4, 5, 6], [1] * 50]
    y_train_d = [0, 1, 1]
    x_test_d = [[1, 2], [3, 4], [2] * 50]
    y_test_d = [0, 1, 0]

    with mock.patch("zero_keras.datasets.imdb.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.npz"
        with mock.patch(
            "zero_keras.ops.load",
            return_value=_FakeArchiveContext(
                {
                    "x_train": x_train_d,
                    "y_train": y_train_d,
                    "x_test": x_test_d,
                    "y_test": y_test_d,
                }
            ),
        ):
            (x_train, _y_train), (x_test, _y_test) = datasets.imdb.load_data()
            assert len(x_train) == 3
            assert len(x_test) == 3

            (x_train, _y_train), (x_test, _y_test) = datasets.imdb.load_data(
                maxlen=10, num_words=10, skip_top=1
            )
            assert len(x_train) == 2
            assert len(x_test) == 2

            (x_train, _y_train), (x_test, _y_test) = datasets.imdb.load_data(
                start_char=None, index_from=None, maxlen=10, oov_char=None
            )
            assert len(x_train) == 2

    with mock.patch("zero_keras.datasets.imdb.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.json"
        with mock.patch("builtins.open", mock.mock_open(read_data='{"test": 1}')):
            res = datasets.imdb.get_word_index()
            assert res == {"test": 1}


def test_reuters() -> None:
    """Test ``reuters`` behavior and edge cases in ``test_datasets``."""
    x_d = [[1, 2, 3], [4, 5, 6], [1] * 50, [2] * 3]
    y_d = [0, 1, 1, 0]

    with mock.patch("zero_keras.datasets.reuters.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.npz"
        with mock.patch(
            "zero_keras.ops.load",
            return_value=_FakeArchiveContext({"x": x_d, "y": y_d}),
        ):
            (x_train, _y_train), (x_test, _y_test) = datasets.reuters.load_data()
            assert len(x_train) == 3
            assert len(x_test) == 1

            (x_train, _y_train), (x_test, _y_test) = datasets.reuters.load_data(
                maxlen=10, num_words=10, skip_top=1
            )
            assert len(x_train) == 2
            assert len(x_test) == 1

            (x_train, _y_train), (x_test, _y_test) = datasets.reuters.load_data(
                start_char=None, index_from=None, maxlen=10, oov_char=None
            )
            assert len(x_train) == 2

    with mock.patch("zero_keras.datasets.reuters.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.json"
        with mock.patch("builtins.open", mock.mock_open(read_data='{"test": 1}')):
            res = datasets.reuters.get_word_index()
            assert res == {"test": 1}

    assert len(datasets.reuters.get_label_names()) == 46


def test_imdb_edge_cases() -> None:
    """Test ``imdb_edge_cases`` behavior and edge cases in ``test_datasets``."""
    x_train_d = [[1, 2, 3]]
    y_train_d = [0]
    x_test_d = [[1, 2]]
    y_test_d = [0]

    with mock.patch("zero_keras.datasets.imdb.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.npz"
        with mock.patch(
            "zero_keras.ops.load",
            return_value=_FakeArchiveContext(
                {
                    "x_train": x_train_d,
                    "y_train": y_train_d,
                    "x_test": x_test_d,
                    "y_test": y_test_d,
                }
            ),
        ):
            (x_train, _y_train), (_x_test, _y_test) = datasets.imdb.load_data(
                start_char=None, index_from=3
            )
            assert list(x_train[0]) == [4, 5, 2]

            with pytest.raises(ValueError):
                datasets.imdb.load_data(maxlen=1)


def test_reuters_edge_cases() -> None:
    """Test ``reuters_edge_cases`` behavior and edge cases in ``test_datasets``."""
    x_d = [[1, 2, 3]]
    y_d = [0]

    with mock.patch("zero_keras.datasets.reuters.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.npz"
        with mock.patch(
            "zero_keras.ops.load",
            return_value=_FakeArchiveContext({"x": x_d, "y": y_d}),
        ):
            (_x_train, _y_train), (x_test, _y_test) = datasets.reuters.load_data(
                start_char=None, index_from=3
            )
            assert list(x_test[0]) == [4, 5, 2]


def test_california_housing() -> None:
    """Test ``california_housing`` behavior and edge cases in ``test_datasets``."""
    x_dummy = random.uniform((100, 8))
    y_dummy = random.uniform((100,))

    with mock.patch("zero_keras.datasets.california_housing.get_file") as mock_get_file:
        mock_get_file.return_value = "dummy.npz"
        with mock.patch(
            "zero_keras.ops.load",
            return_value=_FakeArchiveContext({"x": x_dummy, "y": y_dummy}),
        ):
            (x_train, y_train), (x_test, y_test) = datasets.california_housing.load_data()

            assert ops.shape(x_train) == (80, 8)
            assert ops.shape(y_train) == (80,)
            assert ops.shape(x_test) == (20, 8)
            assert ops.shape(y_test) == (20,)

            datasets.california_housing.load_data(version="small")
