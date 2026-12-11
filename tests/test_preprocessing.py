"""Module `test_preprocessing` for zero_keras."""

from __future__ import annotations
from zero_keras import preprocessing


def test_preprocessing() -> None:
    """Test preprocessing module."""
    # The functions are just imported, checking their existence is enough to cover the __init__.py files
    assert preprocessing.image is not None
    assert preprocessing.sequence is not None
    assert preprocessing.image.array_to_img is not None
    assert preprocessing.image.img_to_array is not None
    assert preprocessing.image.load_img is not None
    assert preprocessing.image.save_img is not None
    assert preprocessing.image.smart_resize is not None

    assert preprocessing.sequence.pad_sequences is not None
    assert preprocessing.image_dataset_from_directory is not None
    assert preprocessing.text_dataset_from_directory is not None
    assert preprocessing.timeseries_dataset_from_array is not None
