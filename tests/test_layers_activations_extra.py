"""Module `test_layers_activations_extra` for zero_keras."""

from __future__ import annotations
import pytest

from zero_keras import activations, ops

from .conftest import to_flat_floats


def test_activations_layer() -> None:
    """Test ``activations_layer`` behavior and edge cases in ``test_layers_activations_extra``."""
    from zero_keras.layers.activations import (
        ELU,
        Activation,
        LeakyReLU,
        PReLU,
        ReLU,
        Softmax,
    )

    act_layer = Activation("relu")
    res = act_layer(ops.convert_to_tensor([-1.0, 1.0]))
    assert to_flat_floats(res)[1] == 1.0

    layer_get_config = act_layer.get_config()
    assert (
        layer_get_config.get(
            "activation",
            activations.serialize(act_layer.activation),
        )
        == "relu"
    )

    prelu_layer = PReLU(
        alpha_initializer="zeros",
        alpha_regularizer="l2",
        alpha_constraint="max_norm",
        shared_axes=[1, 2],
    )
    prelu_layer.build((2, 3, 3, 4))
    _ = prelu_layer(ops.ones((2, 3, 3, 4)))

    layer_get_config = prelu_layer.get_config()
    assert layer_get_config.get("shared_axes", prelu_layer.shared_axes) == [1, 2]

    elu_layer = ELU(alpha=2.0)
    _ = elu_layer(ops.convert_to_tensor([-1.0, 1.0]))

    layer_get_config = elu_layer.get_config()
    assert layer_get_config.get("alpha", elu_layer.alpha) == 2.0

    relu_layer = ReLU(max_value=1.0, negative_slope=0.1, threshold=0.0)
    _ = relu_layer(ops.convert_to_tensor([-1.0, 2.0]))

    layer_get_config = relu_layer.get_config()
    assert layer_get_config.get("max_value", relu_layer.max_value) == 1.0

    lrelu_layer = LeakyReLU(negative_slope=0.2)
    _ = lrelu_layer(ops.convert_to_tensor([-1.0, 1.0]))

    layer_get_config = lrelu_layer.get_config()
    assert layer_get_config.get("negative_slope", lrelu_layer.negative_slope) == 0.2

    softmax_layer = Softmax(axis=-1)
    _ = softmax_layer(ops.convert_to_tensor([[1.0, 1.0]]))

    layer_get_config = softmax_layer.get_config()
    assert layer_get_config.get("axis", softmax_layer.axis) == -1


if __name__ == "__main__":
    pytest.main(["-v", "test_layers_activations_extra.py"])
