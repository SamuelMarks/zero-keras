"""Tests for zero_keras layers parity with Keras."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import keras
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
import numpy as np
import pytest

from zero_keras import layers
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import ConfigDict, ConfigValue, ShapeLike, ShapeTuple, TensorLike, parse_shape

from .utils import assert_allclose_keras_zero, set_seed


@runtime_checkable
class _KerasLayerProtocol(Protocol):
    """Protocol representing a reference Keras layer used in parity assertions."""

    def build(self, input_shape: ShapeLike | Sequence[ShapeLike] | None = None) -> None:
        """Build reference Keras layer weights for ``input_shape``.

        Args:
            input_shape: Single input shape tuple or sequence of input shape tuples.
        """

    def get_weights(self) -> list[OpValue]:
        """Return reference Keras layer weight arrays.

        Returns:
            list[OpValue]: List of NumPy weight arrays.
        """

    def __call__(
        self,
        inputs: OpValue | Sequence[OpValue],
        **kwargs: ConfigValue | TensorLike,
    ) -> OpValue:
        """Evaluate reference Keras layer on ``inputs``.

        Args:
            inputs: Single input array or sequence of input arrays.
            **kwargs: Optional call keyword arguments.

        Returns:
            OpValue: Reference Keras layer output array or tensor.
        """


@pytest.fixture(autouse=True)
def _set_seed() -> None:
    """Reset the deterministic random seed before every test."""
    set_seed(42)


def check_layer_parity(
    layer_cls: Callable[..., layers.Layer],
    keras_cls: Callable[..., _KerasLayerProtocol],
    inputs: TensorLike | OpValue | Sequence[TensorLike | OpValue],
    atol: float = 1e-5,
    rtol: float = 1e-5,
    call_kwargs: dict[str, ConfigValue | TensorLike] | None = None,
    **kwargs: ConfigValue | TensorLike | Callable[[Tensor], Tensor],
) -> None:
    """Compare output of a zero_keras layer against its Keras counterpart.

    Args:
        layer_cls: zero_keras layer class or factory.
        keras_cls: Reference Keras layer class or factory.
        inputs: Input tensor or list of tensors.
        atol: Absolute tolerance for numerical comparison.
        rtol: Relative tolerance for numerical comparison.
        call_kwargs: Optional keyword arguments for calling the layer.
        **kwargs: Constructor keyword arguments passed to both layers.
    """
    if call_kwargs is None:
        call_kwargs = {}
    in_shape: list[ShapeTuple] | ShapeTuple = (
        [parse_shape(as_eager_tensor(x).shape) for x in inputs]
        if isinstance(inputs, list)
        else parse_shape(as_eager_tensor(inputs).shape)
    )
    zero_inputs: list[Tensor] | Tensor = (
        [as_eager_tensor(x) for x in inputs]
        if isinstance(inputs, list)
        else as_eager_tensor(inputs)
    )
    set_seed(42)
    keras_layer = keras_cls(**kwargs)
    keras_layer.build(in_shape)
    keras_out = keras_layer(inputs, **call_kwargs)

    set_seed(42)
    zero_layer = layer_cls(**kwargs)
    zero_layer.build(in_shape)

    kw = keras_layer.get_weights()
    if len(kw) > 0:
        zero_layer.set_weights(kw)

    zero_out = zero_layer(zero_inputs, **call_kwargs)

    assert_allclose_keras_zero(keras_out, zero_out, atol=atol, rtol=rtol)


def test_layer_Dense() -> None:
    """Test Dense layer build, weight accessors, and numerical parity."""
    dense = layers.Dense(10)
    dense.build((None, 10))
    dense.build((None, 10))  # already built
    dense.get_weights()
    assert dense.kernel is not None and dense.bias is not None
    dense.set_weights([as_eager_tensor(dense.kernel).data, as_eager_tensor(dense.bias).data])

    dense2 = layers.Dense(10, use_bias=False)
    dense2.build((None, 10))
    dense2.get_weights()

    x = np.random.rand(3, 4).astype(np.float32)
    check_layer_parity(layers.Dense, keras.layers.Dense, x, units=5)
    check_layer_parity(
        layers.Dense, keras.layers.Dense, x, units=5, activation="relu", use_bias=False
    )


def test_layer_Dropout() -> None:
    """Test Dropout layer inference pass-through and training stochastic drop rate."""
    x = np.ones((10, 10), dtype=np.float32)
    zx = as_eager_tensor(x)
    zero_layer = layers.Dropout(rate=0.5)
    infer_out = as_eager_tensor(zero_layer(zx))
    np.testing.assert_allclose(np.asarray(infer_out.numpy()), x)
    train_out = as_eager_tensor(zero_layer(zx, training=True))
    zero_np = np.asarray(train_out.numpy())
    assert zero_np.shape == x.shape
    assert 0.2 < float(np.mean(zero_np == 0.0)) < 0.8


def test_layer_Flatten() -> None:
    """Test Flatten layer parity against Keras."""
    x = np.random.rand(2, 3, 4).astype(np.float32)
    check_layer_parity(layers.Flatten, keras.layers.Flatten, x)


def test_layer_Reshape() -> None:
    """Test Reshape layer parity against Keras."""
    x = np.random.rand(2, 3, 4).astype(np.float32)
    check_layer_parity(layers.Reshape, keras.layers.Reshape, x, target_shape=(12,))


def test_layer_Permute() -> None:
    """Test Permute layer parity against Keras."""
    x = np.random.rand(2, 3, 4).astype(np.float32)
    check_layer_parity(layers.Permute, keras.layers.Permute, x, dims=(2, 1))


def test_layer_RepeatVector() -> None:
    """Test RepeatVector layer parity against Keras."""
    x = np.random.rand(2, 3).astype(np.float32)
    check_layer_parity(layers.RepeatVector, keras.layers.RepeatVector, x, n=4)


def test_layer_Masking() -> None:
    """Test Masking layer parity against Keras."""
    x = np.array([[[1.0], [0.0], [2.0]]], dtype=np.float32)
    check_layer_parity(layers.Masking, keras.layers.Masking, x, mask_value=0.0)


def test_layer_Lambda() -> None:
    """Test Lambda layer parity against Keras."""

    def _square_fn(t: Tensor) -> Tensor:
        """Compute element-wise square of ``t``.

        Args:
            t: Input tensor.

        Returns:
            Tensor: Element-wise squared tensor.
        """
        return t**2

    x = np.random.rand(2, 3).astype(np.float32)
    check_layer_parity(layers.Lambda, keras.layers.Lambda, x, function=_square_fn)


def test_layer_LayerNormalization() -> None:
    """Test LayerNormalization layer parity against Keras."""
    x = np.random.rand(2, 3, 4).astype(np.float32)
    check_layer_parity(layers.LayerNormalization, keras.layers.LayerNormalization, x)


def test_layer_BatchNormalization() -> None:
    """Test BatchNormalization layer parity against Keras."""
    x = np.random.rand(2, 3, 4).astype(np.float32)
    check_layer_parity(layers.BatchNormalization, keras.layers.BatchNormalization, x)


def check_layer_multi_parity(
    layer_cls: Callable[..., layers.Layer],
    keras_cls: Callable[..., _KerasLayerProtocol],
    inputs: Sequence[TensorLike | OpValue],
    atol: float = 1e-5,
    rtol: float = 1e-5,
    **kwargs: ConfigValue,
) -> None:
    """Compare output of a multi-input zero_keras layer against its Keras counterpart.

    Args:
        layer_cls: zero_keras merging layer class.
        keras_cls: Reference Keras merging layer class.
        inputs: Sequence of input tensors.
        atol: Absolute tolerance for numerical comparison.
        rtol: Relative tolerance for numerical comparison.
        **kwargs: Constructor keyword arguments passed to both layers.
    """
    set_seed(42)
    keras_layer = keras_cls(**kwargs)
    keras_out = keras_layer(inputs)

    set_seed(42)
    zero_layer = layer_cls(**kwargs)
    zero_inputs: list[Tensor] = [as_eager_tensor(item) for item in inputs]
    zero_out = zero_layer(zero_inputs)

    assert_allclose_keras_zero(keras_out, zero_out, atol=atol, rtol=rtol)


def test_layer_Add() -> None:
    """Test Add merging layer parity against Keras."""
    x1 = np.ones((2, 2), dtype=np.float32)
    x2 = np.ones((2, 2), dtype=np.float32) * 2
    check_layer_multi_parity(layers.Add, keras.layers.Add, [x1, x2])


def test_layer_Subtract() -> None:
    """Test Subtract merging layer parity against Keras."""
    x1 = np.ones((2, 2), dtype=np.float32) * 3
    x2 = np.ones((2, 2), dtype=np.float32) * 2
    check_layer_multi_parity(layers.Subtract, keras.layers.Subtract, [x1, x2])


def test_layer_Multiply() -> None:
    """Test Multiply merging layer parity against Keras."""
    x1 = np.ones((2, 2), dtype=np.float32) * 3
    x2 = np.ones((2, 2), dtype=np.float32) * 2
    check_layer_multi_parity(layers.Multiply, keras.layers.Multiply, [x1, x2])


def test_layer_Average() -> None:
    """Test Average merging layer parity against Keras."""
    x1 = np.ones((2, 2), dtype=np.float32) * 3
    x2 = np.ones((2, 2), dtype=np.float32) * 1
    check_layer_multi_parity(layers.Average, keras.layers.Average, [x1, x2])


def test_layer_Maximum() -> None:
    """Test Maximum merging layer parity against Keras."""
    x1 = np.array([[1.0, 3.0]], dtype=np.float32)
    x2 = np.array([[2.0, 2.0]], dtype=np.float32)
    check_layer_multi_parity(layers.Maximum, keras.layers.Maximum, [x1, x2])


def test_layer_Minimum() -> None:
    """Test Minimum merging layer parity against Keras."""
    x1 = np.array([[1.0, 3.0]], dtype=np.float32)
    x2 = np.array([[2.0, 2.0]], dtype=np.float32)
    check_layer_multi_parity(layers.Minimum, keras.layers.Minimum, [x1, x2])


def test_layer_Concatenate() -> None:
    """Test Concatenate merging layer parity against Keras."""
    x1 = np.ones((2, 2), dtype=np.float32)
    x2 = np.ones((2, 3), dtype=np.float32)
    check_layer_multi_parity(layers.Concatenate, keras.layers.Concatenate, [x1, x2], axis=-1)


def test_layer_Dot() -> None:
    """Test Dot merging layer parity against Keras."""
    x1 = np.random.rand(2, 3).astype(np.float32)
    x2 = np.random.rand(2, 3).astype(np.float32)
    check_layer_multi_parity(layers.Dot, keras.layers.Dot, [x1, x2], axes=1)


def test_unsupported_layers_instantiate(tmp_path: Path) -> None:
    """Test forward-pass execution of specialized, preprocessing, and wrapper layers.

    Args:
        tmp_path: Pytest temporary directory fixture for TFSMLayer artifact testing.
    """
    img = np.random.uniform(0.0, 255.0, size=(2, 4, 4, 3)).astype(np.float32)
    img_t = as_eager_tensor(img)
    x_2d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    x_2d_t = as_eager_tensor(x_2d)

    # Discretization & Embedding & InputLayer & InputSpec
    disc = layers.Discretization(bin_boundaries=[1.5, 3.5, 5.5])
    assert as_eager_tensor(disc(x_2d_t)).shape == (2, 3)

    emb = layers.Embedding(input_dim=8, output_dim=4)
    idx_t = as_eager_tensor(np.array([[0, 1], [2, 3]], dtype=np.int32))
    assert as_eager_tensor(emb(idx_t)).shape == (2, 2, 4)

    inp_layer = layers.InputLayer(shape=(3,))
    assert as_eager_tensor(inp_layer(x_2d_t)).shape == (2, 3)

    spec = layers.InputSpec(dtype="float32", shape=(None, 3))
    assert spec.dtype == "float32" and spec.shape == (None, 3)

    # MaxNumBoundingBoxes & Pipeline & Wrapper
    bboxes_t = as_eager_tensor(np.ones((2, 3, 4), dtype=np.float32))
    assert as_eager_tensor(layers.MaxNumBoundingBoxes(max_number=5)(bboxes_t)).shape == (2, 5, 4)
    assert as_eager_tensor(layers.MaxNumBoundingBoxes(max_number=3)(bboxes_t)).shape == (2, 3, 4)
    ones_3_4_t = as_eager_tensor(np.ones((3, 4), dtype=np.float32))
    assert as_eager_tensor(layers.MaxNumBoundingBoxes(max_number=3)(ones_3_4_t)).shape == (
        3,
        4,
    )

    from zero_keras.core_layers import Variable

    v_custom = Variable("ones", shape=(2,))
    assert v_custom._tensor.shape == (2,)
    v_scalar = Variable("zeros", shape=None)
    assert v_scalar._tensor.shape == ()

    pipe = layers.Pipeline([layers.Identity(), layers.ReLU()])
    assert as_eager_tensor(pipe(x_2d_t)).shape == (2, 3)

    wrap = layers.Wrapper(layers.Dense(4))
    wrap.build((2, 3))
    assert as_eager_tensor(wrap(x_2d_t)).shape == (2, 3)

    def _flax_fn(t: OpValue) -> OpValue:
        """Scale ``t`` by 2.0 to simulate a Flax forward function.

        Args:
            t: Input array buffer.

        Returns:
            OpValue: Scaled array buffer.
        """
        return np.asarray(np.asarray(t, dtype=np.float32) * 2.0, dtype=np.float32)

    def _jax_fn(params: ConfigDict | None, t: OpValue) -> OpValue:
        """Add 1.0 to ``t`` to simulate a stateless JAX forward function.

        Args:
            params: Parameter dictionary passed by JaxLayer.
            t: Input array buffer.

        Returns:
            OpValue: Shifted array buffer.
        """
        _ = params
        return np.asarray(np.asarray(t, dtype=np.float32) + 1.0, dtype=np.float32)

    def _torch_fn(t: OpValue) -> OpValue:
        """Subtract 1.0 from ``t`` to simulate a PyTorch module forward call.

        Args:
            t: Input array buffer.

        Returns:
            OpValue: Shifted array buffer.
        """
        return np.asarray(np.asarray(t, dtype=np.float32) - 1.0, dtype=np.float32)

    # Foreign framework wrappers with real callables
    flax_l = layers.FlaxLayer(module=_flax_fn, variables=None)
    assert np.allclose(np.asarray(as_eager_tensor(flax_l(x_2d_t)).numpy()), x_2d * 2.0)

    jax_l = layers.JaxLayer(call_fn=_jax_fn, params={})
    assert np.allclose(np.asarray(as_eager_tensor(jax_l(x_2d_t)).numpy()), x_2d + 1.0)

    torch_l = layers.TorchModuleWrapper(module=_torch_fn)
    assert np.allclose(np.asarray(as_eager_tensor(torch_l(x_2d_t)).numpy()), x_2d - 1.0)

    from zero_keras import models

    saved_model_path = str(tmp_path / "saved_dense.keras")
    m = models.Sequential([layers.InputLayer(shape=(3,)), layers.Dense(2)])
    m(x_2d_t)
    m.save(saved_model_path)
    tfsm = layers.TFSMLayer(filepath=saved_model_path)
    assert as_eager_tensor(tfsm(x_2d_t)).shape == (2, 2)

    # Verify all image augmentation layers run forward passes on real tensors
    aug_classes: list[Callable[[], layers.Layer]] = [
        layers.AugMix,
        layers.AutoContrast,
        layers.CutMix,
        layers.Equalization,
        layers.MixUp,
        layers.RandAugment,
        layers.RandomBrightness,
        layers.RandomColorDegeneration,
        layers.RandomColorJitter,
        layers.RandomContrast,
        layers.RandomElasticTransform,
        layers.RandomErasing,
        layers.RandomGaussianBlur,
        layers.RandomGrayscale,
        layers.RandomHue,
        layers.RandomInvert,
        layers.RandomPerspective,
        layers.RandomPosterization,
        layers.RandomSaturation,
        layers.RandomSharpness,
        layers.RandomShear,
        layers.Solarization,
    ]
    for aug_cls in aug_classes:
        layer_inst = aug_cls()
        out = layer_inst(img_t, training=True)
        assert as_eager_tensor(out).shape == (2, 4, 4, 3)


def test_layer_Conv1D() -> None:
    """Test 1D convolution layer parity against Keras."""
    x = np.random.rand(2, 5, 3).astype(np.float32)
    check_layer_parity(
        layers.Conv1D, keras.layers.Conv1D, x, filters=4, kernel_size=3, padding="same"
    )


def test_layer_Conv2D() -> None:
    """Test 2D convolution layer parity against Keras."""
    x = np.random.rand(2, 5, 5, 3).astype(np.float32)
    check_layer_parity(
        layers.Conv2D, keras.layers.Conv2D, x, filters=4, kernel_size=3, padding="same"
    )


def test_layer_Conv3D() -> None:
    """Test 3D convolution layer parity against Keras."""
    x = np.random.rand(2, 5, 5, 5, 3).astype(np.float32)
    check_layer_parity(
        layers.Conv3D, keras.layers.Conv3D, x, filters=4, kernel_size=3, padding="same"
    )


def test_layer_Conv1DTranspose() -> None:
    """Test 1D transposed convolution layer parity against Keras."""
    x = np.random.rand(2, 5, 3).astype(np.float32)
    check_layer_parity(
        layers.Conv1DTranspose,
        keras.layers.Conv1DTranspose,
        x,
        filters=4,
        kernel_size=3,
        padding="same",
    )


def test_layer_Conv2DTranspose() -> None:
    """Test 2D transposed convolution layer parity against Keras."""
    x = np.random.rand(2, 5, 5, 3).astype(np.float32)
    check_layer_parity(
        layers.Conv2DTranspose,
        keras.layers.Conv2DTranspose,
        x,
        filters=4,
        kernel_size=3,
        padding="same",
    )


def test_layer_Conv3DTranspose() -> None:
    """Test 3D transposed convolution layer parity against Keras."""
    x = np.random.rand(2, 5, 5, 5, 3).astype(np.float32)
    check_layer_parity(
        layers.Conv3DTranspose,
        keras.layers.Conv3DTranspose,
        x,
        filters=4,
        kernel_size=3,
        padding="same",
    )


def test_pooling() -> None:
    """Test 1D, 2D, and 3D MaxPooling and AveragePooling parity against Keras."""
    for rank, zero_max, keras_max, zero_avg, keras_avg in [
        (
            1,
            layers.MaxPooling1D,
            keras.layers.MaxPooling1D,
            layers.AveragePooling1D,
            keras.layers.AveragePooling1D,
        ),
        (
            2,
            layers.MaxPooling2D,
            keras.layers.MaxPooling2D,
            layers.AveragePooling2D,
            keras.layers.AveragePooling2D,
        ),
        (
            3,
            layers.MaxPooling3D,
            keras.layers.MaxPooling3D,
            layers.AveragePooling3D,
            keras.layers.AveragePooling3D,
        ),
    ]:
        shape = [2] + [6] * rank + [3]
        x = np.random.rand(*shape).astype(np.float32)
        check_layer_parity(zero_max, keras_max, x, pool_size=2, strides=2, padding="valid")
        check_layer_parity(zero_avg, keras_avg, x, pool_size=2, strides=2, padding="valid")


def test_global_pooling() -> None:
    """Test 1D, 2D, and 3D GlobalMaxPooling and GlobalAveragePooling parity against Keras."""
    for rank, zero_max, keras_max, zero_avg, keras_avg in [
        (
            1,
            layers.GlobalMaxPooling1D,
            keras.layers.GlobalMaxPooling1D,
            layers.GlobalAveragePooling1D,
            keras.layers.GlobalAveragePooling1D,
        ),
        (
            2,
            layers.GlobalMaxPooling2D,
            keras.layers.GlobalMaxPooling2D,
            layers.GlobalAveragePooling2D,
            keras.layers.GlobalAveragePooling2D,
        ),
        (
            3,
            layers.GlobalMaxPooling3D,
            keras.layers.GlobalMaxPooling3D,
            layers.GlobalAveragePooling3D,
            keras.layers.GlobalAveragePooling3D,
        ),
    ]:
        shape = [2] + [6] * rank + [3]
        x = np.random.rand(*shape).astype(np.float32)
        check_layer_parity(zero_max, keras_max, x)
        check_layer_parity(zero_avg, keras_avg, x)


def test_spatial_layers() -> None:
    """Test 1D, 2D, and 3D ZeroPadding, Cropping, and UpSampling parity against Keras."""
    for rank, zp_z, zp_k, cr_z, cr_k, up_z, up_k in [
        (
            1,
            layers.ZeroPadding1D,
            keras.layers.ZeroPadding1D,
            layers.Cropping1D,
            keras.layers.Cropping1D,
            layers.UpSampling1D,
            keras.layers.UpSampling1D,
        ),
        (
            2,
            layers.ZeroPadding2D,
            keras.layers.ZeroPadding2D,
            layers.Cropping2D,
            keras.layers.Cropping2D,
            layers.UpSampling2D,
            keras.layers.UpSampling2D,
        ),
        (
            3,
            layers.ZeroPadding3D,
            keras.layers.ZeroPadding3D,
            layers.Cropping3D,
            keras.layers.Cropping3D,
            layers.UpSampling3D,
            keras.layers.UpSampling3D,
        ),
    ]:
        shape = [2] + [6] * rank + [3]
        x = np.random.rand(*shape).astype(np.float32)
        check_layer_parity(zp_z, zp_k, x, padding=1)
        check_layer_parity(cr_z, cr_k, x, cropping=1)
        check_layer_parity(up_z, up_k, x, size=2)


def test_attention_layers() -> None:
    """Test Attention and AdditiveAttention layers with scale enabled."""
    q = as_eager_tensor(np.random.rand(2, 5, 4).astype(np.float32))
    v = as_eager_tensor(np.random.rand(2, 5, 4).astype(np.float32))

    layer = layers.Attention(use_scale=True)
    out = layer([q, v])
    assert as_eager_tensor(out).shape == (2, 5, 4)

    layer2 = layers.AdditiveAttention(use_scale=True)
    out2 = layer2([q, v])
    assert as_eager_tensor(out2).shape == (2, 5, 4)


def test_embedding_layer() -> None:
    """Test Embedding layer parity against Keras."""
    idx = np.random.randint(0, 10, size=(2, 5)).astype(np.int32)
    check_layer_parity(layers.Embedding, keras.layers.Embedding, idx, input_dim=10, output_dim=4)


def test_timedistributed_layer() -> None:
    """Test TimeDistributed wrapper over Dense layer."""
    x = np.random.rand(2, 3, 4).astype(np.float32)
    layer = layers.TimeDistributed(layers.Dense(5))
    layer.build(parse_shape(x.shape))
    out = layer(as_eager_tensor(x))
    assert as_eager_tensor(out).shape == (2, 3, 5)


def test_norm_layers() -> None:
    """Test normalization and regularization layers against Keras."""
    x = np.random.rand(2, 5, 4).astype(np.float32)
    xt = as_eager_tensor(x)
    x_shape = parse_shape(x.shape)
    check_layer_parity(
        layers.ActivityRegularization, keras.layers.ActivityRegularization, x, l1=0.1
    )

    check_layer_parity(layers.AlphaDropout, keras.layers.AlphaDropout, x, rate=0.2)
    check_layer_parity(layers.GaussianDropout, keras.layers.GaussianDropout, x, rate=0.2)
    check_layer_parity(layers.GaussianNoise, keras.layers.GaussianNoise, x, stddev=0.2)

    layer = layers.GroupNormalization(groups=2)
    layer.build(x_shape)
    out = layer(xt)
    assert as_eager_tensor(out).shape == (2, 5, 4)

    layer2 = layers.RMSNormalization()
    layer2.build(x_shape)
    assert as_eager_tensor(layer2(xt)).shape == (2, 5, 4)

    check_layer_parity(layers.UnitNormalization, keras.layers.UnitNormalization, x)

    layer3 = layers.SpectralNormalization(layers.Dense(4))
    layer3.build(x_shape)
    assert as_eager_tensor(layer3(xt)).shape == (2, 5, 4)


def test_augmentation_layers() -> None:
    """Test all 22 image augmentation layers with real tensor execution and shape/value checks."""
    aug_layer_classes: list[Callable[[], layers.Layer]] = [
        layers.AugMix,
        layers.AutoContrast,
        layers.CutMix,
        layers.Equalization,
        layers.MixUp,
        layers.RandAugment,
        layers.RandomBrightness,
        layers.RandomColorDegeneration,
        layers.RandomColorJitter,
        layers.RandomContrast,
        layers.RandomElasticTransform,
        layers.RandomErasing,
        layers.RandomGaussianBlur,
        layers.RandomGrayscale,
        layers.RandomHue,
        layers.RandomInvert,
        layers.RandomPerspective,
        layers.RandomPosterization,
        layers.RandomSaturation,
        layers.RandomSharpness,
        layers.RandomShear,
        layers.Solarization,
    ]
    x = np.random.uniform(10.0, 240.0, size=(2, 5, 4, 3)).astype(np.float32)
    xt = as_eager_tensor(x)
    x_shape = parse_shape(x.shape)
    for zero_cls in aug_layer_classes:
        layer = zero_cls()
        layer.build(x_shape)
        out_train = as_eager_tensor(layer(xt, training=True))
        assert out_train.shape == (2, 5, 4, 3)
        assert np.all(np.isfinite(np.asarray(out_train.numpy())))

        out_eval = as_eager_tensor(layer(xt, training=False))
        assert out_eval.shape == (2, 5, 4, 3)
        if zero_cls not in (layers.AutoContrast, layers.Equalization):
            np.testing.assert_allclose(np.asarray(out_eval.numpy()), x, atol=1e-5)


def test_misc_layers() -> None:
    """Test Identity, Normalization, SpatialDropout, MaxNumBoundingBoxes, and Discretization."""
    x = np.random.rand(2, 5, 4, 3).astype(np.float32)

    check_layer_parity(layers.Identity, keras.layers.Identity, x)
    check_layer_parity(layers.Normalization, keras.layers.Normalization, x)

    spatial_pairs: list[
        tuple[int, Callable[..., layers.Layer], Callable[..., _KerasLayerProtocol]]
    ] = [
        (1, layers.SpatialDropout1D, keras.layers.SpatialDropout1D),
        (2, layers.SpatialDropout2D, keras.layers.SpatialDropout2D),
        (3, layers.SpatialDropout3D, keras.layers.SpatialDropout3D),
    ]
    for rank, zero_cls, keras_cls in spatial_pairs:
        shape = [2] + [5] * rank + [3]
        x_rank = np.random.rand(*shape).astype(np.float32)
        check_layer_parity(zero_cls, keras_cls, x_rank, rate=0.2)

    bbox_layer = layers.MaxNumBoundingBoxes(max_number=2)
    bbox_layer.build((2, 5, 4))
    res_bbox = as_eager_tensor(bbox_layer(as_eager_tensor(np.ones((2, 5, 4), dtype=np.float32))))
    assert res_bbox.shape == (2, 2, 4)

    layer = layers.Discretization(bin_boundaries=[0.3, 0.7])
    layer.build(parse_shape(x.shape))
    res = as_eager_tensor(layer(as_eager_tensor(x)))
    assert res.shape == (2, 5, 4, 3)
    res_data = np.asarray(res.numpy())
    assert np.all((res_data >= 0) & (res_data <= 2))


def test_reshaping_layers() -> None:
    """Test Cropping, UpSampling, and ZeroPadding across 1D, 2D, and 3D inputs."""
    test_spatial_layers()


def test_norm_layers_more() -> None:
    """Test UnitNormalization, GroupNormalization, RMSNormalization, and SpectralNormalization parity."""
    x = np.random.rand(2, 5, 4).astype(np.float32)
    check_layer_parity(layers.UnitNormalization, keras.layers.UnitNormalization, x)
    check_layer_parity(layers.GroupNormalization, keras.layers.GroupNormalization, x, groups=2)
    check_layer_parity(layers.RMSNormalization, keras.layers.RMSNormalization, x, rtol=1e-2)

    def layer_cls() -> layers.Layer:
        """Construct a zero_keras SpectralNormalization wrapping Dense(5).

        Returns:
            layers.Layer: SpectralNormalization instance.
        """
        return layers.SpectralNormalization(layer=layers.Dense(5))

    def k_layer_cls() -> _KerasLayerProtocol:
        """Construct a Keras SpectralNormalization wrapping Dense(5).

        Returns:
            _KerasLayerProtocol: Keras SpectralNormalization instance.
        """
        res: _KerasLayerProtocol = keras.layers.SpectralNormalization(layer=keras.layers.Dense(5))
        return res

    check_layer_parity(layer_cls, k_layer_cls, x)


def test_attention_layers_more() -> None:
    """Test AdditiveAttention and Attention parity without scale factor."""
    query = np.random.rand(2, 4, 3).astype(np.float32)
    value = np.random.rand(2, 4, 3).astype(np.float32)
    x = [query, value]

    check_layer_parity(layers.AdditiveAttention, keras.layers.AdditiveAttention, x, use_scale=False)
    check_layer_parity(layers.Attention, keras.layers.Attention, x, use_scale=False)
