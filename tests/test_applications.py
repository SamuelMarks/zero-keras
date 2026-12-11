"""Unit and behavioral tests for applications in zero_keras."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pytest

from zero_keras import applications, layers, random
from zero_keras.models import Functional
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor
from zero_keras.types import ConfigValue


class _ApplicationFactoryProtocol(Protocol):
    """Protocol for Keras application model constructor functions."""

    def __call__(self, *, weights: str | None = "imagenet") -> Functional:
        """Instantiate an application ``Functional`` model.

        Args:
            weights: Pretrained weight mode or ``None`` for random initialization.

        Returns:
            Functional: Constructed Functional model.
        """


def test_applications() -> None:
    """Test ``applications`` behavior and edge cases in ``test_applications``."""
    funcs: list[_ApplicationFactoryProtocol] = [
        applications.convnext.ConvNeXtTiny,
        applications.convnext.ConvNeXtSmall,
        applications.convnext.ConvNeXtBase,
        applications.convnext.ConvNeXtLarge,
        applications.convnext.ConvNeXtXLarge,
        applications.densenet.DenseNet121,
        applications.densenet.DenseNet169,
        applications.densenet.DenseNet201,
        applications.efficientnet.EfficientNetB0,
        applications.efficientnet.EfficientNetB1,
        applications.efficientnet.EfficientNetB2,
        applications.efficientnet.EfficientNetB3,
        applications.efficientnet.EfficientNetB4,
        applications.efficientnet.EfficientNetB5,
        applications.efficientnet.EfficientNetB6,
        applications.efficientnet.EfficientNetB7,
        applications.efficientnet_v2.EfficientNetV2B0,
        applications.efficientnet_v2.EfficientNetV2B1,
        applications.efficientnet_v2.EfficientNetV2B2,
        applications.efficientnet_v2.EfficientNetV2B3,
        applications.efficientnet_v2.EfficientNetV2S,
        applications.efficientnet_v2.EfficientNetV2M,
        applications.efficientnet_v2.EfficientNetV2L,
        applications.inception_resnet_v2.InceptionResNetV2,
        applications.inception_v3.InceptionV3,
        applications.mobilenet.MobileNet,
        applications.mobilenet_v2.MobileNetV2,
        applications.mobilenet_v3.MobileNetV3Small,
        applications.mobilenet_v3.MobileNetV3Large,
        applications.nasnet.NASNetMobile,
        applications.nasnet.NASNetLarge,
        applications.resnet.ResNet50,
        applications.resnet.ResNet101,
        applications.resnet.ResNet152,
        applications.resnet_v2.ResNet50V2,
        applications.resnet_v2.ResNet101V2,
        applications.resnet_v2.ResNet152V2,
        applications.vgg16.VGG16,
        applications.vgg19.VGG19,
        applications.xception.Xception,
    ]
    for fn in funcs:
        model = fn(weights=None)
        assert isinstance(model.outputs, KerasTensor)
        assert model.outputs.shape == (None, 1000)
        if fn is applications.vgg16.VGG16:
            fc1 = model.get_layer("fc1")
            assert isinstance(fc1, layers.Dense) and fc1.kernel is not None
            assert as_eager_tensor(fc1.kernel).shape == (25088, 4096)


def test_resnet50_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify resnet50.ResNet50, preprocess_input, and decode_predictions.

    Args:
        tmp_path: Pytest temporary directory path fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    import json

    from zero_keras import utils
    from zero_keras.applications import resnet50

    idx_file = tmp_path / "imagenet_class_index.json"
    idx_file.write_text(
        json.dumps({str(i): [f"n{i:08d}", f"class_{i}"] for i in range(1000)}),
        encoding="utf-8",
    )

    def _fake_get_file(*args: ConfigValue, **kwargs: ConfigValue) -> str:
        """Return local class-index file path instead of downloading over the network.

        Args:
            *args: Positional ``get_file`` arguments.
            **kwargs: Keyword ``get_file`` arguments.

        Returns:
            str: Local temporary file path to ``imagenet_class_index.json``.
        """
        _ = args, kwargs
        return str(idx_file)

    monkeypatch.setattr(utils, "get_file", _fake_get_file)

    assert resnet50.ResNet50(weights=None) is not None
    decoded = resnet50.decode_predictions(random.uniform((1, 1000)), top=3)
    assert len(decoded) == 1 and len(decoded[0]) == 3
    pre = resnet50.preprocess_input(random.uniform((1, 224, 224, 3)))
    assert as_eager_tensor(pre).shape == (1, 224, 224, 3)
