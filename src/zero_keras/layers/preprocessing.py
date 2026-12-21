"""Image, audio, text, and numerical preprocessing layers for zero_keras."""

from __future__ import annotations
from collections.abc import Mapping, Sequence
import math
import random as py_random
from typing import Protocol, runtime_checkable

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops import text as msc_text
from ml_switcheroo_compiler.ops.vision import color as msc_color
from ml_switcheroo_compiler.ops.vision import mixing as msc_mixing
from ml_switcheroo_types import Err, parse_unit_interval_float

from zero_keras import ops
from zero_keras import random as rnd
from zero_keras.activations import _to_tensor, _wrap
from zero_keras.core_layers import (
    DTypePolicy,
    KerasTensor,
    Layer,
    NestedShapeLike,
    NestedTensorLike,
    Variable,
)
from zero_keras.ops import image
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ConfigDict,
    ConfigValue,
    DTypeCarrierProtocol,
    EvaluatedTensor,
    SeedGeneratorProtocol,
    ShapeCarrierProtocol,
    ShapeTuple,
    SupportsShapeAndDType,
    SupportsToNumpy,
    SupportsUnderlyingTensor,
    TensorLike,
    parse_int_shape,
    parse_shape,
)


@runtime_checkable
class _HasToListProtocol(Protocol):
    """Structural protocol for backend arrays exposing a ``tolist()`` conversion method."""

    def tolist(self) -> OpValue:
        """Convert the underlying array elements into nested Python lists.

        Returns:
            OpValue: Python list or scalar representation.
        """


class _BatchDict(dict[str, TensorLike]):
    """Dictionary of batch tensors (e.g., ``{"images": ..., "labels": ...}``) satisfying ``SupportsShapeAndDType``."""

    @property
    def shape(self) -> tuple[int | None, ...]:
        """Return the primary ``images`` tensor shape tuple.

        Returns:
            tuple[int | None, ...]: Shape tuple of the ``images`` entry.
        """
        img = self.get("images")
        return parse_shape(img.shape) if isinstance(img, ShapeCarrierProtocol) else ()

    @property
    def dtype(self) -> str:
        """Return the primary ``images`` tensor dtype string.

        Returns:
            str: Dtype string of the ``images`` entry.
        """
        img = self.get("images")
        return str(img.dtype) if isinstance(img, DTypeCarrierProtocol) else "float32"


def _item_to_op_value(item: NestedTensorLike | ConfigValue) -> OpValue:
    """Convert a nested sequence element into a compiler ``OpValue``.

    Args:
        item: Scalar, string, tensor, or nested sequence element.

    Returns:
        OpValue: Compiler-compatible value for ``as_eager_tensor``.
    """
    return (
        item
        if isinstance(item, (str, bytes, int, float, bool, complex, Tensor))
        else (
            [_item_to_op_value(sub) for sub in item]
            if isinstance(item, (list, tuple))
            else (
                as_eager_tensor(item)
                if isinstance(item, (KerasTensor, Variable, SupportsShapeAndDType))
                else None
            )
        )
    )


def _as_eval_tensor(inputs: NestedTensorLike | ConfigValue | memoryview) -> EvaluatedTensor:
    """Convert ``NestedTensorLike | ConfigValue`` input into an ``EvaluatedTensor``.

    Args:
        inputs: Input tensor or configuration value passed to a preprocessing layer.

    Returns:
        EvaluatedTensor: Converted backend or symbolic tensor.
    """
    return (
        as_eager_tensor(inputs.tobytes().decode("utf-8", errors="replace"))
        if isinstance(inputs, memoryview)
        else (
            as_eager_tensor(_item_to_op_value(inputs))
            if isinstance(inputs, (str, list, tuple))
            else _to_tensor(
                inputs
                if isinstance(
                    inputs,
                    (
                        Tensor,
                        KerasTensor,
                        Variable,
                        SupportsShapeAndDType,
                        SupportsUnderlyingTensor,
                        int,
                        float,
                        bool,
                        complex,
                        bytes,
                    ),
                )
                else None
            )
        )
    )


def _collect_vocab_tokens(
    item: OpValue | NestedTensorLike | ConfigValue | _HasToListProtocol | SupportsToNumpy,
    out: list[str | int],
) -> None:
    """Recursively extract string or integer vocabulary tokens from ``item`` into ``out``.

    Args:
        item: Nested sequence, backend array, tensor, or scalar token.
        out: Destination list of extracted ``str | int`` tokens.
    """
    if isinstance(item, (list, tuple)):
        for sub in item:
            _collect_vocab_tokens(sub, out)
    elif isinstance(item, _HasToListProtocol):
        _collect_vocab_tokens(item.tolist(), out)
    elif isinstance(item, SupportsToNumpy):
        _collect_vocab_tokens(item.numpy(), out)
    elif isinstance(item, bytes):
        out.append(item.decode("utf-8", errors="replace"))
    elif isinstance(item, int) and not isinstance(item, bool):
        out.append(item)
    elif isinstance(item, str):
        out.append(item)
    elif item is not None:
        out.append(str(item))


def _parse_nested_shape(input_shape: NestedShapeLike) -> ShapeTuple:
    """Normalize ``NestedShapeLike`` into a flat ``ShapeTuple``.

    Args:
        input_shape: Input shape specification passed to ``build``.

    Returns:
        ShapeTuple: Normalized tuple of ``int | None`` dimensions.
    """
    return (
        (input_shape,)
        if isinstance(input_shape, int) and not isinstance(input_shape, bool)
        else (
            tuple(
                d if isinstance(d, int) and not isinstance(d, bool) else None for d in input_shape
            )
            if isinstance(input_shape, Sequence) and not isinstance(input_shape, (str, bytes))
            else ()
        )
    )


def _to_float(val: ConfigValue | TensorLike, default: float = 0.0) -> float:
    """Convert a scalar configuration value to ``float`` with fallback ``default``.

    Args:
        val: Raw scalar or configuration value.
        default: Fallback float when ``val`` is non-numeric.

    Returns:
        float: Normalized float value.
    """
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else default


def _to_int(val: ConfigValue | TensorLike, default: int = 0) -> int:
    """Convert a scalar configuration value to ``int`` with fallback ``default``.

    Args:
        val: Raw scalar or configuration value.
        default: Fallback int when ``val`` is non-numeric.

    Returns:
        int: Normalized integer value.
    """
    return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else default


def _to_opt_int(val: ConfigValue | TensorLike) -> int | None:
    """Convert an optional configuration value to ``int | None``.

    Args:
        val: Raw integer or None value.

    Returns:
        int | None: Normalized integer or ``None``.
    """
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def _to_str(val: ConfigValue | TensorLike, default: str = "") -> str:
    """Convert a configuration value to ``str`` with fallback ``default``.

    Args:
        val: Raw string or configuration value.
        default: Fallback string when ``val`` is not a ``str``.

    Returns:
        str: Normalized string value.
    """
    return val if isinstance(val, str) else default


def _to_opt_str(val: ConfigValue | TensorLike) -> str | None:
    """Convert an optional configuration value to ``str | None``.

    Args:
        val: Raw string or None value.

    Returns:
        str | None: Normalized string or ``None``.
    """
    return val if isinstance(val, str) else None


def _to_float_pair(
    val: ConfigValue | TensorLike,
    default: tuple[float, float] = (0.0, 255.0),
) -> tuple[float, float]:
    """Normalize a 2-element range sequence into ``tuple[float, float]``.

    Args:
        val: Sequence of ``(low, high)`` range bounds.
        default: Fallback ``(low, high)`` pair.

    Returns:
        tuple[float, float]: Normalized two-float range tuple.
    """
    return (
        (_to_float(val[0], default[0]), _to_float(val[1], default[1]))
        if isinstance(val, (tuple, list)) and len(val) >= 2
        else default
    )


def _to_int_pair(
    val: ConfigValue | TensorLike,
    default: tuple[int, int] = (8, 8),
) -> tuple[int, int]:
    """Normalize a 2-element integer sequence into ``tuple[int, int]``.

    Args:
        val: Sequence of ``(first, second)`` integers.
        default: Fallback two-int pair.

    Returns:
        tuple[int, int]: Normalized two-int tuple.
    """
    return (
        (_to_int(val[0], default[0]), _to_int(val[1], default[1]))
        if isinstance(val, (tuple, list)) and len(val) >= 2
        else default
    )


def _to_factor_cfg(
    val: ConfigValue | TensorLike,
    default: float = 0.0,
) -> float | tuple[float, float]:
    """Normalize a scalar or 2-element range factor into ``float | tuple[float, float]``.

    Args:
        val: Scalar float or two-element sequence ``(low, high)``.
        default: Fallback float when ``val`` is non-numeric.

    Returns:
        float | tuple[float, float]: Normalized factor configuration value.
    """
    return (
        (_to_float(val[0], default), _to_float(val[1], default))
        if isinstance(val, (tuple, list)) and len(val) >= 2
        else _to_float(val, default)
    )


def _factor_scalar(val: float | tuple[float, float]) -> float:
    """Extract a representative ``float`` from a scalar or pair factor.

    Args:
        val: Scalar float or ``(low, high)`` tuple.

    Returns:
        float: Representative scalar float.
    """
    return val[0] if isinstance(val, tuple) else val


def _to_rng_seed(
    val: ConfigValue | TensorLike | SeedGeneratorProtocol,
) -> int | SeedGeneratorProtocol | Tensor | None:
    """Normalize a seed value for ``zero_keras.random`` operations.

    Args:
        val: Optional integer seed, ``SeedGeneratorProtocol``, or ``Tensor``.

    Returns:
        int | SeedGeneratorProtocol | Tensor | None: Normalized seed argument.
    """
    return (
        val
        if (isinstance(val, (int, Tensor, SeedGeneratorProtocol)) and not isinstance(val, bool))
        else None
    )


class _ImageAugmentationLayer(Layer):
    """Base mixin providing image transformation attributes for augmentation layers."""

    convert_weight: TensorLike | None = None
    get_random_transformation: TensorLike | None = None
    transform_bounding_boxes: TensorLike | None = None
    transform_images: TensorLike | None = None
    transform_labels: TensorLike | None = None
    transform_segmentation_masks: TensorLike | None = None
    transform_single_bounding_box: TensorLike | None = None
    transform_single_image: TensorLike | None = None
    transform_single_label: TensorLike | None = None
    transform_single_segmentation_mask: TensorLike | None = None


class AugMix(_ImageAugmentationLayer):
    """Performs the AugMix data augmentation technique.

    AugMix aims to produce images with variety while preserving the image
    semantics and local statistics. During the augmentation process,
    the same augmentation is applied across all images in the batch
    in num_chains different ways, with each chain consisting of
    chain_depth augmentations.

    Args:
        value_range: the range of values the incoming images will have.
            Represented as a two number tuple written (low, high).
            This is typically either `(0, 1)` or `(0, 255)` depending
            on how your preprocessing pipeline is set up.
        num_chains: an integer representing the number of different chains to
            be mixed, defaults to 3.
        chain_depth: an integer representing the maximum number of
            transformations to be applied in each chain. The actual number
            of transformations in each chain will be sampled randomly
            from the range `[0, `chain_depth`]`. Defaults to 3.
        factor: The strength of the augmentation as a normalized value
            between 0 and 1. Default is 0.3.
        alpha: a float value used as the probability coefficients for the
            Beta and Dirichlet distributions, defaults to 1.0.
        all_ops: Use all operations (including random_brightness,
            random_color_degeneration, random_contrast and random_sharpness).
            Default is True.
        interpolation: The interpolation method to use for resizing operations.
            Options include `"nearest"`, `"bilinear"`. Default is `"bilinear"`.
        seed: Integer. Used to create a random seed.

    References:
        - [AugMix paper](https://arxiv.org/pdf/1912.02781)
        - [Official Code](https://github.com/google-research/augmix)

    """

    def __init__(
        self,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        num_chains: int | ConfigValue | TensorLike = 3,
        chain_depth: int | ConfigValue | TensorLike = 3,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.3,
        alpha: float | ConfigValue | TensorLike = 1.0,
        all_ops: bool = True,
        interpolation: str | ConfigValue | TensorLike = "bilinear",
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `AugMix` instance.

        Args:
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            num_chains: Number of parallel augmentation chains mixed per sample.
            chain_depth: Number of sequential augmentation operations per chain.
            factor: Magnitude or range factor controlling transformation intensity.
            alpha: Concentration parameter of the Beta/Dirichlet mixing distributions.
            all_ops: Whether to include brightness, color, contrast, and sharpness operations.
            interpolation: Spatial interpolation method name (e.g., `bilinear`, `nearest`).
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.value_range = _to_float_pair(value_range)
        self.num_chains = _to_int(num_chains, 3)
        self.chain_depth = _to_int(chain_depth, 3)
        self.factor = _to_factor_cfg(factor, 0.3)
        self.alpha = _to_float(alpha, 1.0)
        self.all_ops = all_ops
        self.interpolation = _to_str(interpolation, "bilinear")
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `AugMix` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)
        return _wrap(
            as_eager_tensor(
                msc_color.augmix(as_eager_tensor(inputs_t), factor=_factor_scalar(self.factor))
            )
        )


class AutoContrast(_ImageAugmentationLayer):
    """Performs the auto-contrast operation on an image.

    Auto contrast stretches the values of an image across the entire available
    `value_range`. This makes differences between pixels more obvious. An
    example of this is if an image only has values `[0, 1]` out of the range
    `[0, 255]`, auto contrast will change the `1` values to be `255`.

    This layer is active at both training and inference time.

    Args:
        value_range: Range of values the incoming images will have.
            Represented as a two number tuple written `(low, high)`.
            This is typically either `(0, 1)` or `(0, 255)` depending
            on how your preprocessing pipeline is set up.
            Defaults to `(0, 255)`.

    """

    def __init__(
        self,
        value_range: Sequence[float] = (0, 255),
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the AutoContrast layer.

        Args:
            value_range: Tuple of ``(low, high)`` pixel value range. Defaults to ``(0, 255)``.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.value_range = _to_float_pair(value_range)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = True,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply auto-contrast histogram stretching across ``self.value_range``.

        Args:
            inputs: Input image tensor.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Auto-contrasted image tensor.
        """
        _ = training, args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        return _wrap(image.auto_contrast(inputs_t, value_range=self.value_range))


class CategoryEncoding(Layer):
    """A preprocessing layer which encodes integer features.

    This layer provides options for condensing data into a categorical encoding
    when the total number of tokens are known in advance. It accepts integer
    values as inputs, and it outputs a dense or sparse representation of those
    inputs. For integer inputs where the total number of tokens is not known,
    use `keras.layers.IntegerLookup` instead.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Examples:
    **One-hot encoding data**

    >>> layer = keras.layers.CategoryEncoding(
    ...           num_tokens=4, output_mode="one_hot")
    >>> layer([3, 2, 0, 1])
    array([[0., 0., 0., 1.],
            [0., 0., 1., 0.],
            [1., 0., 0., 0.],
            [0., 1., 0., 0.]]>

    **Multi-hot encoding data**

    >>> layer = keras.layers.CategoryEncoding(
    ...           num_tokens=4, output_mode="multi_hot")
    >>> layer([[0, 1], [0, 0], [1, 2], [3, 1]])
    array([[1., 1., 0., 0.],
            [1., 0., 0., 0.],
            [0., 1., 1., 0.],
            [0., 1., 0., 1.]]>

    **Using weighted inputs in `"count"` mode**

    >>> layer = keras.layers.CategoryEncoding(
    ...           num_tokens=4, output_mode="count")
    >>> count_weights = np.array([[.1, .2], [.1, .1], [.2, .3], [.4, .2]])
    >>> layer([[0, 1], [0, 0], [1, 2], [3, 1]], count_weights=count_weights)
      array([[0.1, 0.2, 0. , 0. ],
             [0.2, 0. , 0. , 0. ],
             [0. , 0.2, 0.3, 0. ],
             [0. , 0.2, 0. , 0.4]]>

    Args:
        num_tokens: The total number of tokens the layer should support. All
            inputs to the layer must integers in the range `0 <= value <
            num_tokens`, or an error will be thrown.
        output_mode: Specification for the output of the layer.
            Values can be `"one_hot"`, `"multi_hot"` or `"count"`,
            configuring the layer as follows:
                - `"one_hot"`: Encodes each individual element in the input
                    into an array of `num_tokens` size, containing a 1 at the
                    element index. If the last dimension is size 1, will encode
                    on that dimension. If the last dimension is not size 1,
                    will append a new dimension for the encoded output.
                - `"multi_hot"`: Encodes each sample in the input into a single
                    array of `num_tokens` size, containing a 1 for each
                    vocabulary term present in the sample. Treats the last
                    dimension as the sample dimension, if input shape is
                    `(..., sample_length)`, output shape will be
                    `(..., num_tokens)`.
                - `"count"`: Like `"multi_hot"`, but the int array contains a
                    count of the number of times the token at that index
                    appeared in the sample.
            For all output modes, currently only output up to rank 2 is
            supported.
            Defaults to `"multi_hot"`.
        sparse: Whether to return a sparse tensor; for backends that support
            sparse tensors.

    Call arguments:
        inputs: A 1D or 2D tensor of integer inputs.
        count_weights: A tensor in the same shape as `inputs` indicating the
            weight for each sample value when summing up in `count` mode.
            Not used in `"multi_hot"` or `"one_hot"` modes.

    """

    convert_weight: TensorLike | None = None

    def __init__(
        self,
        num_tokens: int | TensorLike | None = None,
        output_mode: str | ConfigValue | TensorLike = "multi_hot",
        sparse: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `CategoryEncoding` instance.

        Args:
            num_tokens: Total number of distinct categorical tokens supported.
            output_mode: Encoding format for layer outputs (e.g., `int`, `one_hot`, `multi_hot`, `tf_idf`).
            sparse: Whether to return a sparse tensor representation.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.num_tokens = num_tokens
        self.output_mode = _to_str(output_mode, "multi_hot")
        self.sparse = sparse

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create and initialize the layer state variables for `input_shape`.

        Args:
            input_shape: Input tensor shape tuple or nested structure of shape tuples.
        """
        _ = input_shape
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `CategoryEncoding` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to the operation or base class.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        num_tokens: TensorLike = (
            ops.add(ops.cast(ops.max(inputs_t), "int32"), 1)
            if self.num_tokens is None
            else self.num_tokens
        )

        indices = ops.arange(stop=num_tokens, dtype=inputs_t.dtype)
        expanded_inputs = ops.expand_dims(inputs_t, axis=-1)
        one_hot = ops.cast(ops.equal(expanded_inputs, indices), "float32")

        if self.output_mode == "one_hot":
            return _wrap(one_hot)
        if self.output_mode == "multi_hot":
            return _wrap(ops.max(one_hot, axis=-2))
        if self.output_mode == "count":
            return _wrap(ops.sum(one_hot, axis=-2))
        if self.output_mode == "int":
            return _wrap(inputs_t)
        raise ValueError(f"Unknown output_mode: {self.output_mode}")


class CenterCrop(_ImageAugmentationLayer):
    """A preprocessing layer which crops images.

    This layers crops the central portion of the images to a target size. If an
    image is smaller than the target size, it will be resized and cropped
    so as to return the largest possible window in the image that matches
    the target aspect ratio.

    Input pixel values can be of any range (e.g. `[0., 1.)` or `[0, 255]`).

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format,
        or `(..., channels, height, width)`, in `"channels_first"` format.

    Output shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., target_height, target_width, channels)`,
        or `(..., channels, target_height, target_width)`,
        in `"channels_first"` format.

    If the input height/width is even and the target height/width is odd (or
    inversely), the input image is left-padded by 1 pixel.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Args:
        height: Integer, the height of the output shape.
        width: Integer, the width of the output shape.
        data_format: string, either `"channels_last"` or `"channels_first"`.
            The ordering of the dimensions in the inputs. `"channels_last"`
            corresponds to inputs with shape `(batch, height, width, channels)`
            while `"channels_first"` corresponds to inputs with shape
            `(batch, channels, height, width)`. It defaults to the
            `image_data_format` value found in your Keras config file at
            `~/.keras/keras.json`. If you never set it, then it will be
            `"channels_last"`.

    """

    def __init__(
        self,
        height: int,
        width: int,
        data_format: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the CenterCrop preprocessing layer.

        Args:
            height: Target height of the cropped output image.
            width: Target width of the cropped output image.
            data_format: Image data format (``"channels_last"`` or ``"channels_first"``).
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.height = int(height)
        self.width = int(width)
        self.data_format = data_format or "channels_last"

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Center-crop spatial dimensions of ``inputs`` to ``(self.height, self.width)``.

        Args:
            inputs: 3D or 4D image tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Center-cropped image tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        s = parse_shape(t.shape)
        if len(s) == 4:
            if self.data_format == "channels_first":
                h, w = int(s[2] or self.height), int(s[3] or self.width)
                h_off = max(0, (h - self.height) // 2)
                w_off = max(0, (w - self.width) // 2)
                return _wrap(t[:, :, h_off : h_off + self.height, w_off : w_off + self.width])
            h, w = int(s[1] or self.height), int(s[2] or self.width)
            h_off = max(0, (h - self.height) // 2)
            w_off = max(0, (w - self.width) // 2)
            return _wrap(t[:, h_off : h_off + self.height, w_off : w_off + self.width, :])
        if len(s) == 3:
            if self.data_format == "channels_first":
                h, w = int(s[1] or self.height), int(s[2] or self.width)
                h_off = max(0, (h - self.height) // 2)
                w_off = max(0, (w - self.width) // 2)
                return _wrap(t[:, h_off : h_off + self.height, w_off : w_off + self.width])
            h, w = int(s[0] or self.height), int(s[1] or self.width)
            h_off = max(0, (h - self.height) // 2)
            w_off = max(0, (w - self.width) // 2)
            return _wrap(t[h_off : h_off + self.height, w_off : w_off + self.width, :])
        return _wrap(t)


class CutMix(_ImageAugmentationLayer):
    """CutMix data augmentation technique.

    CutMix is a data augmentation method where patches are cut and pasted
    between two images in the dataset, while the labels are also mixed
    proportionally to the area of the patches.

    Args:
        factor: A single float or a tuple of two floats between 0 and 1.
            If a tuple of numbers is passed, a `factor` is sampled
            between the two values.
            If a single float is passed, a value between 0 and the passed
            float is sampled. These values define the range from which the
            mixing weight is sampled. A higher factor increases the variability
            in patch sizes, leading to more diverse and larger mixed patches.
            Defaults to 1.
        seed: Integer. Used to create a random seed.

    References:
       - [CutMix paper]( https://arxiv.org/abs/1905.04899).

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `CutMix` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 1.0)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `CutMix` on `inputs`.

        Args:
            inputs: Input image tensor, `(images, labels)` tuple, or `{"images": ..., "labels": ...}` dict.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Mixed images or `(mixed_images, mixed_labels)` pair/dict.
        """
        _ = args, kwargs
        alpha_val = _factor_scalar(self.factor)
        is_train = bool(training)

        if isinstance(inputs, Mapping) and "images" in inputs:
            images = _as_eval_tensor(inputs["images"])
            labels = _as_eval_tensor(inputs.get("labels", images))
            if not is_train:
                out_eval = _BatchDict(dict(inputs))
                out_eval["images"] = _wrap(images)
                if "labels" in inputs:
                    out_eval["labels"] = _wrap(labels)
                return out_eval
            img_eager = as_eager_tensor(images)
            rev_img = as_eager_tensor(images[::-1])
            mixed_img = _wrap(
                as_eager_tensor(
                    msc_mixing.cutmix(img_eager, rev_img, alpha=alpha_val, seed=self.seed)
                )
            )
            out_dict = _BatchDict(dict(inputs))
            out_dict["images"] = mixed_img
            if "labels" in inputs:
                lam = alpha_val * 0.5
                out_dict["labels"] = _wrap(
                    ops.add(
                        ops.multiply(labels, 1.0 - lam),
                        ops.multiply(_as_eval_tensor(labels[::-1]), lam),
                    )
                )
            return out_dict

        if isinstance(inputs, tuple) and len(inputs) == 2:
            images = _as_eval_tensor(inputs[0])
            labels = _as_eval_tensor(inputs[1])
            if not is_train:
                return (_wrap(images), _wrap(labels))
            img_eager = as_eager_tensor(images)
            rev_img = as_eager_tensor(images[::-1])
            mixed_img = _wrap(
                as_eager_tensor(
                    msc_mixing.cutmix(img_eager, rev_img, alpha=alpha_val, seed=self.seed)
                )
            )
            lam = alpha_val * 0.5
            mixed_lbl = _wrap(
                ops.add(
                    ops.multiply(labels, 1.0 - lam),
                    ops.multiply(_as_eval_tensor(labels[::-1]), lam),
                )
            )
            return (mixed_img, mixed_lbl)

        inputs_t = _as_eval_tensor(inputs)
        if not is_train:
            return _wrap(inputs_t)

        img_eager = as_eager_tensor(inputs_t)
        rev_img = as_eager_tensor(inputs_t[::-1])
        out = as_eager_tensor(
            msc_mixing.cutmix(img_eager, rev_img, alpha=alpha_val, seed=self.seed)
        )
        return _wrap(out)


class Discretization(Layer):
    """A preprocessing layer which buckets continuous features by ranges.

    This layer will place each element of its input data into one of several
    contiguous ranges and output an integer index indicating which range each
    element was placed in.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Input shape:
        TensorLike array of dimension 2 or higher.

    Output shape:
        Same as input shape.

    Arguments:
        bin_boundaries: A list of bin boundaries.
            The leftmost and rightmost bins
            will always extend to `-inf` and `inf`,
            so `bin_boundaries=[0., 1., 2.]`
            generates bins `(-inf, 0.)`, `[0., 1.)`, `[1., 2.)`,
            and `[2., +inf)`.
            If this option is set, `adapt()` should not be called.
        num_bins: The integer number of bins to compute.
            If this option is set, `bin_boundaries` should not be set and
            `adapt()` should be called to learn the bin boundaries.
        epsilon: Error tolerance, typically a small fraction
            close to zero (e.g. 0.01). Higher values of epsilon increase
            the quantile approximation, and hence result in more
            unequal buckets, but could improve performance
            and resource consumption.
        output_mode: Specification for the output of the layer.
            Values can be `"int"`, `"one_hot"`, `"multi_hot"`, or
            `"count"` configuring the layer as follows:
            - `"int"`: Return the discretized bin indices directly.
            - `"one_hot"`: Encodes each individual element in the
                input into an array the same size as `num_bins`,
                containing a 1 at the input's bin
                index. If the last dimension is size 1, will encode on that
                dimension.  If the last dimension is not size 1,
                will append a new dimension for the encoded output.
            - `"multi_hot"`: Encodes each sample in the input into a
                single array the same size as `num_bins`,
                containing a 1 for each bin index
                index present in the sample.
                Treats the last dimension as the sample
                dimension, if input shape is `(..., sample_length)`,
                output shape will be `(..., num_tokens)`.
            - `"count"`: As `"multi_hot"`, but the int array contains
                a count of the number of times the bin index appeared
                in the sample.
            Defaults to `"int"`.
        sparse: Boolean. Only applicable to `"one_hot"`, `"multi_hot"`,
            and `"count"` output modes. Only supported with TensorFlow
            backend. If `True`, returns a `SparseTensor` instead of
            a dense `Tensor`. Defaults to `False`.

    Examples:
    Discretize float values based on provided buckets.
    >>> input = np.array([[-1.5, 1.0, 3.4, .5], [0.0, 3.0, 1.3, 0.0]])
    >>> layer = Discretization(bin_boundaries=[0., 1., 2.])
    >>> layer(input)
    array([[0, 2, 3, 1],
           [1, 3, 2, 1]])

    Discretize float values based on a number of buckets to compute.
    >>> input = np.array([[-1.5, 1.0, 3.4, .5], [0.0, 3.0, 1.3, 0.0]])
    >>> layer = Discretization(num_bins=4, epsilon=0.01)
    >>> layer.adapt(input)
    >>> layer(input)
    array([[0, 2, 3, 2],
           [1, 3, 3, 1]])

    """

    convert_weight: TensorLike | None = None
    finalize_state: TensorLike | None = None
    reset_state: TensorLike | None = None
    update_state: TensorLike | None = None

    def __init__(
        self,
        bin_boundaries: Sequence[float] | TensorLike | None = None,
        num_bins: int | None = None,
        epsilon: float = 0.01,
        output_mode: str = "int",
        sparse: bool = False,
        dtype: str | None = None,
        name: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Discretization preprocessing layer.

        Args:
            bin_boundaries: Explicit sequence of bin boundary thresholds.
            num_bins: Number of bins to compute via ``adapt()`` when ``bin_boundaries`` is None.
            epsilon: Quantile approximation tolerance.
            output_mode: Output encoding mode (``"int"``, ``"one_hot"``, ``"multi_hot"``, ``"count"``).
            sparse: Whether to return sparse tensors.
            dtype: Optional output dtype string.
            name: Optional layer name.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(name=name, dtype=dtype, **kwargs)
        self.bin_boundaries: list[float] | None = (
            [_to_float(v) for v in bin_boundaries]
            if isinstance(bin_boundaries, Sequence) and not isinstance(bin_boundaries, (str, bytes))
            else None
        )
        self.num_bins = num_bins
        self.epsilon = float(epsilon)
        self.output_mode = str(output_mode)
        self.sparse = bool(sparse)

    def adapt(self, data: TensorLike) -> None:
        """Compute quantile bin boundaries from ``data`` when ``num_bins`` is set.

        Args:
            data: Input dataset or array to compute bin boundaries from.
        """
        t = _as_eval_tensor(data)
        sorted_t = as_eager_tensor(ops.sort(ops.reshape(t, (-1,))))
        n = parse_int_shape(sorted_t.shape)[0]
        n_bins = int(self.num_bins or 2)
        boundaries: list[float] = []
        for idx in range(1, n_bins):
            pos = min(n - 1, max(0, int((idx * n) // n_bins)))
            boundaries.append(float(as_eager_tensor(sorted_t[pos])))
        self.bin_boundaries = boundaries

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Bucketize ``inputs`` into discrete bin indices or encoded representations.

        Args:
            inputs: Continuous input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Discretized tensor.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if self.bin_boundaries is None:
            return _wrap(inputs_t)
        out = ops.searchsorted(ops.convert_to_tensor(self.bin_boundaries), inputs_t, side="right")
        if self.output_mode == "one_hot":
            out = ops.one_hot(out, len(self.bin_boundaries) + 1)
        elif self.output_mode == "multi_hot":
            out = ops.one_hot(out, len(self.bin_boundaries) + 1)
            out = ops.max(out, axis=-2)
        return _wrap(out)


class Equalization(_ImageAugmentationLayer):
    """Preprocessing layer for histogram equalization on image channels.

    Histogram equalization is a technique to adjust image intensities to
    enhance contrast by effectively spreading out the most frequent
    intensity values. This layer applies equalization on a channel-wise
    basis, which can improve the visibility of details in images.

    This layer works with both grayscale and color images, performing
    equalization independently on each color channel. At inference time,
    the equalization is consistently applied.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Args:
        value_range: Optional list/tuple of 2 floats specifying the lower
            and upper limits of the input data values. Defaults to `[0, 255]`.
            If the input image has been scaled, use the appropriate range
            (e.g., `[0.0, 1.0]`). The equalization will be scaled to this
            range, and output values will be clipped accordingly.
        bins: Integer specifying the number of histogram bins to use for
            equalization. Defaults to 256, which is suitable for 8-bit images.
            Larger values can provide more granular intensity redistribution.

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format,
        or `(..., channels, height, width)`, in `"channels_first"` format.

    Output shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., target_height, target_width, channels)`,
        or `(..., channels, target_height, target_width)`,
        in `"channels_first"` format.

    Example:
    ```python
    # Create an equalization layer for standard 8-bit images
    equalizer = keras.layers.Equalization()

    # An image with uneven intensity distribution
    image = [...] # your input image

    # Apply histogram equalization
    equalized_image = equalizer(image)

    # For images with custom value range
    custom_equalizer = keras.layers.Equalization(
        value_range=[0.0, 1.0],  # for normalized images
        bins=128  # fewer bins for more subtle equalization
    )
    custom_equalized = custom_equalizer(normalized_image)
    ```

    """

    def __init__(
        self,
        value_range: Sequence[float] = (0, 255),
        bins: int = 256,
        data_format: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Equalization layer.

        Args:
            value_range: Tuple of ``(low, high)`` pixel value range. Defaults to ``(0, 255)``.
            bins: Number of histogram bins. Defaults to ``256``.
            data_format: Optional image data format.
            **kwargs: Base layer keyword arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.value_range = _to_float_pair(value_range)
        self.bins = int(bins)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = True,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply channel-wise histogram equalization to ``inputs``.

        Args:
            inputs: Input image tensor.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Histogram-equalized image tensor.
        """
        _ = training, args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        return _wrap(image.equalization(inputs_t))


class MaxNumBoundingBoxes(_ImageAugmentationLayer):
    """Ensure the maximum number of bounding boxes by padding or truncating.

    Args:
        max_number: Desired output number of bounding boxes.
        padding_value: Padding value for ``boxes`` and ``labels``. Defaults to ``-1``.
    """

    def __init__(
        self,
        max_number: int = 10,
        fill_value: float = -1,
        *,
        padding_value: float | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the MaxNumBoundingBoxes layer.

        Args:
            max_number: Target maximum number of bounding boxes along the box axis.
            fill_value: Fill value used when padding bounding boxes.
            padding_value: Optional alias for ``fill_value`` used when padding boxes.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.max_number = int(max_number)
        resolved_fill = float(padding_value if padding_value is not None else fill_value)
        self.fill_value = resolved_fill
        self.padding_value = resolved_fill

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Pad or truncate bounding boxes along axis ``-2`` to ``self.max_number``.

        Args:
            inputs: Bounding box tensor of shape ``(..., num_boxes, 4)``.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Bounding box tensor of shape ``(..., max_number, 4)``.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        s = parse_shape(t.shape)
        if len(s) == 3 and s[1] is not None:
            curr = int(s[1])
            if curr > self.max_number:
                return _wrap(t[:, : self.max_number, :])
            if curr < self.max_number:
                pad_len = self.max_number - curr
                pad_box = ops.multiply(
                    ops.ones((int(s[0] or 1), pad_len, int(s[2] or 4)), dtype=t.dtype),
                    _to_tensor(self.padding_value),
                )
                return _wrap(ops.concatenate([t, pad_box], axis=1))
        return _wrap(t)


class MelSpectrogram(Layer):
    """A preprocessing layer to convert raw audio signals to Mel spectrograms.

    This layer takes `float32`/`float64` single or batched audio signal as
    inputs and computes the Mel spectrogram using Short-Time Fourier Transform
    and Mel scaling. The input should be a 1D (unbatched) or 2D (batched) tensor
    representing audio signals. The output will be a 2D or 3D tensor
    representing Mel spectrograms.

    A spectrogram is an image-like representation that shows the frequency
    spectrum of a signal over time. It uses x-axis to represent time, y-axis to
    represent frequency, and each pixel to represent intensity.
    Mel spectrograms are a special type of spectrogram that use the mel scale,
    which approximates how humans perceive sound. They are commonly used in
    speech and music processing tasks like speech recognition, speaker
    identification, and music genre classification.

    References:
    - [Spectrogram](https://en.wikipedia.org/wiki/Spectrogram),
    - [Mel scale](https://en.wikipedia.org/wiki/Mel_scale).

    Examples:
    **Unbatched audio signal**

    >>> layer = keras.layers.MelSpectrogram(num_mel_bins=64,
    ...                                     sampling_rate=8000,
    ...                                     sequence_stride=256,
    ...                                     fft_length=2048)
    >>> layer(keras.random.uniform(shape=(16000,))).shape
    (64, 63)

    **Batched audio signal**

    >>> layer = keras.layers.MelSpectrogram(num_mel_bins=80,
    ...                                     sampling_rate=8000,
    ...                                     sequence_stride=128,
    ...                                     fft_length=2048)
    >>> layer(keras.random.uniform(shape=(2, 16000))).shape
    (2, 80, 125)

    Input shape:
        1D (unbatched) or 2D (batched) tensor with shape:`(..., samples)`.

    Output shape:
        2D (unbatched) or 3D (batched) tensor with
        shape:`(..., num_mel_bins, time)`.

    Args:
        fft_length: Integer, size of the FFT window.
        sequence_stride: Integer, number of samples between successive STFT
            columns.
        sequence_length: Integer, size of the window used for applying
            `window` to each audio frame. If `None`, defaults to `fft_length`.
        window: String, name of the window function to use. Available values
            are `"hann"` and `"hamming"`. If `window` is a tensor, it will be
            used directly as the window and its length must be
            `sequence_length`. If `window` is `None`, no windowing is
            used. Defaults to `"hann"`.
        sampling_rate: Integer, sample rate of the input signal.
        num_mel_bins: Integer, number of mel bins to generate.
        min_freq: Float, minimum frequency of the mel bins.
        max_freq: Float, maximum frequency of the mel bins.
            If `None`, defaults to `sampling_rate / 2`.
        power_to_db: If True, convert the power spectrogram to decibels.
        top_db: Float, minimum negative cut-off `max(10 * log10(S)) - top_db`.
        mag_exp: Float, exponent for the magnitude spectrogram.
            1 for magnitude, 2 for power, etc. Default is 2.
        ref_power: Float, the power is scaled relative to it
            `10 * log10(S / ref_power)`.
        min_power: Float, minimum value for power and `ref_power`.

    """

    convert_weight: TensorLike | None = None
    linear_to_mel_weight_matrix: TensorLike | None = None

    def __init__(
        self,
        fft_length: int | ConfigValue | TensorLike = 2048,
        sequence_stride: int | ConfigValue | TensorLike = 512,
        sequence_length: int | ConfigValue | TensorLike | None = None,
        window: str | ConfigValue | TensorLike | None = "hann",
        sampling_rate: int | float | ConfigValue | TensorLike = 16000,
        num_mel_bins: int | ConfigValue | TensorLike = 128,
        min_freq: float | ConfigValue | TensorLike = 20.0,
        max_freq: float | ConfigValue | TensorLike | None = None,
        power_to_db: bool = True,
        top_db: float | ConfigValue | TensorLike | None = 80.0,
        mag_exp: float | ConfigValue | TensorLike = 2.0,
        min_power: float | ConfigValue | TensorLike = 1e-10,
        ref_power: float | ConfigValue | TensorLike = 1.0,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `MelSpectrogram` instance.

        Args:
            fft_length: Size of the Fast Fourier Transform window in samples.
            sequence_stride: Hop length in samples between successive STFT frames.
            sequence_length: Length of each STFT analysis window in samples.
            window: Windowing function name (`"hann"`, `"hamming"`) or window tensor.
            sampling_rate: Audio sampling rate in Hz.
            num_mel_bins: Number of Mel-frequency filterbank bins to compute.
            min_freq: Minimum frequency in Hz for the Mel filterbank.
            max_freq: Maximum frequency in Hz for the Mel filterbank.
            power_to_db: Whether to convert the Mel power spectrogram to decibels.
            top_db: Maximum dynamic range threshold in decibels when `power_to_db=True`.
            mag_exp: Exponent applied to STFT magnitudes (`2.0` for power, `1.0` for magnitude).
            min_power: Minimum power floor for numerical stability in log scaling.
            ref_power: Reference power level used for decibel conversion.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        fft_int = _to_int(fft_length, 2048)
        sr_int = _to_int(sampling_rate, 16000)
        self.fft_length = fft_int
        self.sequence_stride = _to_int(sequence_stride, 512)
        self.sequence_length = (
            _to_int(sequence_length, fft_int) if sequence_length is not None else fft_int
        )
        self.window = window
        self.sampling_rate = sr_int
        self.num_mel_bins = _to_int(num_mel_bins, 128)
        self.min_freq = _to_float(min_freq, 20.0)
        self.max_freq = (
            _to_float(max_freq, float(sr_int) / 2.0)
            if max_freq is not None
            else (float(sr_int) / 2.0)
        )
        self.power_to_db = power_to_db
        self.top_db: float | None = _to_float(top_db, 80.0) if top_db is not None else None
        self.mag_exp = _to_float(mag_exp, 2.0)
        self.min_power = _to_float(min_power, 1e-10)
        self.ref_power = _to_float(ref_power, 1.0)

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create and initialize the layer state variables for `input_shape`.

        Args:
            input_shape: Input tensor shape tuple or nested structure of shape tuples.
        """
        _ = input_shape
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `MelSpectrogram` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to the operation or base class.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)

        pad_len = self.fft_length // 2
        padded_inputs = _to_tensor(ops.pad(inputs_t, [[0, 0], [pad_len, pad_len]]))

        nfft = self.fft_length if self.fft_length else self.sequence_length
        noverlap = max(0, nfft - self.sequence_stride)
        spectrogram = ops.stft(padded_inputs, nfft, noverlap)
        magnitude = ops.abs(spectrogram)

        if self.mag_exp != 1.0:
            magnitude = ops.power(magnitude, self.mag_exp)

        mel_filterbank = ops.mel_filterbank(
            num_mel_bins=self.num_mel_bins,
            num_spectrogram_bins=(
                self.fft_length // 2 + 1 if self.fft_length else self.sequence_length // 2 + 1
            ),
            sampling_rate=self.sampling_rate,
            lower_edge_hertz=self.min_freq,
            upper_edge_hertz=self.max_freq,
        )

        mel_spec = ops.matmul(magnitude, mel_filterbank)

        if self.power_to_db:
            mel_spec = ops.maximum(mel_spec, self.min_power)
            log_mel_spec = ops.divide(
                ops.log(ops.divide(mel_spec, self.ref_power)),
                ops.log(ops.array(10.0, dtype=mel_spec.dtype)),
            )
            mel_spec = ops.multiply(log_mel_spec, 10.0)

            if self.top_db is not None:
                max_val = ops.max(mel_spec)
                mel_spec = ops.maximum(mel_spec, ops.subtract(max_val, self.top_db))

        mel_dims = parse_shape(mel_spec.shape)
        if len(mel_dims) in (2, 3):
            mel_spec = ops.swapaxes(mel_spec, -1, -2)

        return mel_spec


class MixUp(_ImageAugmentationLayer):
    """MixUp implements the MixUp data augmentation technique.

    Args:
        alpha: Float between 0 and 1. Controls the blending strength.
               Smaller values mean less mixing, while larger values allow
               for more  blending between images. Defaults to 0.2,
               recommended for ImageNet1k classification.
        seed: Integer. Used to create a random seed.

    References:
        - [MixUp paper](https://arxiv.org/abs/1710.09412).
        - [MixUp for Object Detection paper](https://arxiv.org/pdf/1902.04103).

    Example:
    ```python
    (images, labels), _ = keras.datasets.cifar10.load_data()
    images, labels = images[:8], labels[:8]
    labels = keras.ops.cast(keras.ops.one_hot(labels.flatten(), 10), "float32")
    mix_up = keras.layers.MixUp(alpha=0.2)
    output = mix_up({"images": images, "labels": labels})
    ```

    """

    def __init__(
        self,
        alpha: float | tuple[float, float] | ConfigValue | TensorLike = 0.2,
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `MixUp` instance.

        Args:
            alpha: Concentration parameter of the Beta distribution used to sample mixing weights.
            data_format: Optional image data format.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.alpha = _to_factor_cfg(alpha, 0.2)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `MixUp` on `inputs`.

        Args:
            inputs: Input image tensor, `(images, labels)` tuple, or `{"images": ..., "labels": ...}` dict.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Mixed images or `(mixed_images, mixed_labels)` pair/dict.
        """
        _ = args, kwargs
        alpha_val = _factor_scalar(self.alpha)
        is_train = bool(training)

        if isinstance(inputs, Mapping) and "images" in inputs:
            images = _as_eval_tensor(inputs["images"])
            labels = _as_eval_tensor(inputs.get("labels", images))
            if not is_train:
                out_eval = _BatchDict(dict(inputs))
                out_eval["images"] = _wrap(images)
                if "labels" in inputs:
                    out_eval["labels"] = _wrap(labels)
                return out_eval
            img_eager = as_eager_tensor(images)
            rev_img = as_eager_tensor(images[::-1])
            mixed_img = _wrap(
                as_eager_tensor(
                    msc_mixing.mixup(img_eager, rev_img, alpha=alpha_val, seed=self.seed)
                )
            )
            out_dict = _BatchDict(dict(inputs))
            out_dict["images"] = mixed_img
            if "labels" in inputs:
                lam = alpha_val
                out_dict["labels"] = _wrap(
                    ops.add(
                        ops.multiply(labels, 1.0 - lam),
                        ops.multiply(_as_eval_tensor(labels[::-1]), lam),
                    )
                )
            return out_dict

        if isinstance(inputs, tuple) and len(inputs) == 2:
            images = _as_eval_tensor(inputs[0])
            labels = _as_eval_tensor(inputs[1])
            if not is_train:
                return (_wrap(images), _wrap(labels))
            img_eager = as_eager_tensor(images)
            rev_img = as_eager_tensor(images[::-1])
            mixed_img = _wrap(
                as_eager_tensor(
                    msc_mixing.mixup(img_eager, rev_img, alpha=alpha_val, seed=self.seed)
                )
            )
            lam = alpha_val
            mixed_lbl = _wrap(
                ops.add(
                    ops.multiply(labels, 1.0 - lam),
                    ops.multiply(_as_eval_tensor(labels[::-1]), lam),
                )
            )
            return (mixed_img, mixed_lbl)

        inputs_t = _as_eval_tensor(inputs)
        if not is_train:
            return _wrap(inputs_t)

        img_eager = as_eager_tensor(inputs_t)
        rev_img = as_eager_tensor(inputs_t[::-1])
        out = as_eager_tensor(msc_mixing.mixup(img_eager, rev_img, alpha=alpha_val, seed=self.seed))
        return _wrap(out)


class RandomFlip(_ImageAugmentationLayer):
    """A preprocessing layer which randomly flips images during training.

    This layer will flip the images horizontally and or vertically based on the
    `mode` attribute. During inference time, the output will be identical to
    input. Call the layer with `training=True` to flip the input.
    Input pixel values can be of any range (e.g. `[0., 1.)` or `[0, 255]`) and
    of integer or floating point dtype.
    By default, the layer will output floats.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format.

    Output shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format.

    Args:
        mode: String indicating which flip mode to use. Can be `"horizontal"`,
            `"vertical"`, or `"horizontal_and_vertical"`. `"horizontal"` is a
            left-right flip and `"vertical"` is a top-bottom flip. Defaults to
            `"horizontal_and_vertical"`
        seed: Integer. Used to create a random seed.
        **kwargs: Base layer keyword arguments, such as
            `name` and `dtype`.

    """

    def __init__(
        self,
        mode: str | ConfigValue | TensorLike = "horizontal_and_vertical",
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomFlip` instance.

        Args:
            mode: Flip direction mode (`"horizontal"`, `"vertical"`, or `"horizontal_and_vertical"`).
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.mode = _to_str(mode, "horizontal_and_vertical")
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomFlip` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)
        out = image.random_flip(inputs_t, mode=self.mode, seed=self.seed)
        return _wrap(out)


class RandomRotation(_ImageAugmentationLayer):
    """A preprocessing layer which randomly rotates images during training.

    This layer will apply random rotations to each image, filling empty space
    according to `fill_mode`.

    By default, random rotations are only applied during training.
    At inference time, the layer does nothing. If you need to apply random
    rotations at inference time, pass `training=True` when calling the layer.

    Input pixel values can be of any range (e.g. `[0., 1.)` or `[0, 255]`) and
    of integer or floating point dtype.
    By default, the layer will output floats.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format

    Output shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format

    Args:
        factor: a float represented as fraction of 2 Pi, or a tuple of size 2
            representing lower and upper bound for rotating clockwise and
            counter-clockwise. A positive values means rotating
            counter clock-wise,
            while a negative value means clock-wise.
            When represented as a single
            float, this value is used for both the upper and lower bound.
            For instance, `factor=(-0.2, 0.3)`
            results in an output rotation by a random
            amount in the range `[-20% * 360, 30% * 360]`.
            `factor=0.2` results in an
            output rotating by a random amount
            in the range `[-20% * 360, 20% * 360]`.
        fill_mode: Points outside the boundaries of the input are filled
            according to the given mode
            (one of `{"constant", "reflect", "wrap", "nearest"}`).
            - *reflect*: `(d c b a | a b c d | d c b a)`
                The input is extended by reflecting about
                the edge of the last pixel.
            - *constant*: `(k k k k | a b c d | k k k k)`
                The input is extended by
                filling all values beyond the edge with
                the same constant value k = 0.
            - *wrap*: `(a b c d | a b c d | a b c d)` The input is extended by
                wrapping around to the opposite edge.
            - *nearest*: `(a a a a | a b c d | d d d d)`
                The input is extended by the nearest pixel.
        interpolation: Interpolation mode. Supported values: `"nearest"`,
            `"bilinear"`.
        seed: Integer. Used to create a random seed.
        fill_value: a float represents the value to be filled outside
            the boundaries when `fill_mode="constant"`.
        data_format: string, either `"channels_last"` or `"channels_first"`.
            The ordering of the dimensions in the inputs. `"channels_last"`
            corresponds to inputs with shape `(batch, height, width, channels)`
            while `"channels_first"` corresponds to inputs with shape
            `(batch, channels, height, width)`. It defaults to the
            `image_data_format` value found in your Keras config file at
            `~/.keras/keras.json`. If you never set it, then it will be
            `"channels_last"`.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike,
        interpolation: str | ConfigValue | TensorLike = "bilinear",
        seed: int | ConfigValue | TensorLike | None = None,
        fill_mode: str | ConfigValue | TensorLike = "reflect",
        fill_value: float | ConfigValue | TensorLike = 0.0,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomRotation` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            interpolation: Spatial interpolation method name (e.g., `bilinear`, `nearest`).
            seed: Optional integer random seed or SeedGenerator instance.
            fill_mode: Strategy for filling points outside input boundaries.
            fill_value: Constant value used when `fill_mode` is `constant`.
            data_format: Channel dimension ordering (`channels_last` or `channels_first`).
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.0)
        self.interpolation = _to_str(interpolation, "bilinear")
        self.seed = _to_opt_int(seed)
        self.fill_mode = _to_str(fill_mode, "reflect")
        self.fill_value = _to_float(fill_value, 0.0)
        self.data_format = _to_opt_str(data_format)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomRotation` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)
        out = image.random_rotation(
            inputs_t,
            factor=self.factor,
            interpolation=self.interpolation,
            fill_mode=self.fill_mode,
            fill_value=self.fill_value,
            data_format=self.data_format,
            seed=self.seed,
        )
        return _wrap(out)


class RandAugment(_ImageAugmentationLayer):
    """RandAugment performs the Rand Augment operation on input images.

    This layer can be thought of as an all-in-one image augmentation layer. The
    policy implemented by this layer has been benchmarked extensively and is
    effective on a wide variety of datasets.

    References:
        - [RandAugment](https://arxiv.org/abs/1909.13719)

    Args:
        value_range: The range of values the input image can take.
            Default is `(0, 255)`. Typically, this would be `(0, 1)`
            for normalized images or `(0, 255)` for raw images.
        num_ops: The number of augmentation operations to apply sequentially
            to each image. Default is 2.
        factor: The strength of the augmentation as a normalized value
            between 0 and 1. Default is 0.5.
        interpolation: The interpolation method to use for resizing operations.
            Options include `nearest`, `bilinear`. Default is `bilinear`.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        num_ops: int | ConfigValue | TensorLike = 2,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.5,
        interpolation: str | ConfigValue | TensorLike = "bilinear",
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandAugment` instance.

        Args:
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            num_ops: Number of sequential augmentation operations applied per sample.
            factor: Magnitude or range factor controlling transformation intensity.
            interpolation: Spatial interpolation method name (e.g., `bilinear`, `nearest`).
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.value_range = _to_float_pair(value_range)
        self.num_ops = _to_int(num_ops, 2)
        self.factor = _to_factor_cfg(factor, 0.5)
        self.interpolation = _to_str(interpolation, "bilinear")
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandAugment` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        return _wrap(
            as_eager_tensor(
                msc_color.rand_augment(
                    as_eager_tensor(inputs_t), factor=_factor_scalar(self.factor)
                )
            )
        )


class RandomBrightness(_ImageAugmentationLayer):
    """A preprocessing layer which randomly adjusts brightness during training.

    This layer will randomly increase/reduce the brightness for the input RGB
    images. At inference time, the output will be identical to the input.
    Call the layer with `training=True` to adjust the brightness of the input.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Args:
        factor: Float or a list/tuple of 2 floats between -1.0 and 1.0. The
            factor is used to determine the lower bound and upper bound of the
            brightness adjustment. A float value will be chosen randomly between
            the limits. When -1.0 is chosen, the output image will be black, and
            when 1.0 is chosen, the image will be fully white.
            When only one float is provided, eg, 0.2,
            then -0.2 will be used for lower bound and 0.2
            will be used for upper bound.
        value_range: Optional list/tuple of 2 floats
            for the lower and upper limit
            of the values of the input data.
            To make no change, use `[0.0, 1.0]`, e.g., if the image input
            has been scaled before this layer. Defaults to `[0.0, 255.0]`.
            The brightness adjustment will be scaled to this range, and the
            output values will be clipped to this range.
        seed: optional integer, for fixed RNG behavior.

    Inputs: 3D (HWC) or 4D (NHWC) tensor, with float or int dtype. Input pixel
        values can be of any range (e.g. `[0., 1.)` or `[0, 255]`)

    Output: 3D (HWC) or 4D (NHWC) tensor with brightness adjusted based on the
        `factor`. By default, the layer will output floats.
        The output value will be clipped to the range `[0, 255]`,
        the valid range of RGB colors, and
        rescaled based on the `value_range` if needed.

    Example:
    ```python
    random_bright = keras.layers.RandomBrightness(factor=0.2)

    # An image with shape [2, 2, 3]
    image = [[[1, 2, 3], [4 ,5 ,6]], [[7, 8, 9], [10, 11, 12]]]

    # Assume we randomly select the factor to be 0.1, then it will apply
    # 0.1 * 255 to all the channel
    output = random_bright(image, training=True)

    # output will be int64 with 25.5 added to each channel and round down.
    >>> array([[[26.5, 27.5, 28.5]
                [29.5, 30.5, 31.5]]
               [[32.5, 33.5, 34.5]
                [35.5, 36.5, 37.5]]],
              shape=(2, 2, 3), dtype=int64)
    ```

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.2,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomBrightness` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.2)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomBrightness` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.adjust_brightness(inputs_t, delta=self.factor)
        return _wrap(out)


class Rescaling(Layer):
    """A preprocessing layer which rescales input values to a new range.

    This layer rescales every value of an input (often an image) by multiplying
    by `scale` and adding `offset`.

    For instance:

    1. To rescale an input in the `[0, 255]` range
    to be in the `[0, 1]` range, you would pass `scale=1./255`.

    2. To rescale an input in the `[0, 255]` range to be in the `[-1, 1]` range,
    you would pass `scale=1./127.5, offset=-1`.

    The rescaling is applied both during training and inference. Inputs can be
    of integer or floating point dtype, and by default the layer will output
    floats.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Args:
        scale: Float, the scale to apply to the inputs.
        offset: Float, the offset to apply to the inputs.
        **kwargs: Base layer keyword arguments, such as `name` and `dtype`.

    """

    convert_weight: TensorLike | None = None

    def __init__(
        self,
        scale: float | tuple[float, float] | TensorLike,
        offset: float | tuple[float, float] | TensorLike = 0.0,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `Rescaling` instance.

        Args:
            scale: Multiplicative rescaling factor applied to inputs.
            offset: Additive offset applied after rescaling.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.scale = scale
        self.offset = offset

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `Rescaling` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        return _wrap(
            ops.add(
                ops.multiply(inputs_t, _to_tensor(self.scale)),
                _to_tensor(self.offset),
            )
        )


class Resizing(_ImageAugmentationLayer):
    """A preprocessing layer which resizes images.

    This layer resizes an image input to a target height and width. The input
    should be a 4D (batched) or 3D (unbatched) tensor in `"channels_last"`
    format. Input pixel values can be of any range
    (e.g. `[0., 1.)` or `[0, 255]`).

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format,
        or `(..., channels, height, width)`, in `"channels_first"` format.

    Output shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., target_height, target_width, channels)`,
        or `(..., channels, target_height, target_width)`,
        in `"channels_first"` format.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Args:
        height: Integer, the height of the output shape.
        width: Integer, the width of the output shape.
        interpolation: String, the interpolation method.
            Supports `"bilinear"`, `"nearest"`, `"bicubic"`,
            `"lanczos3"`, `"lanczos5"`. Defaults to `"bilinear"`.
        crop_to_aspect_ratio: If `True`, resize the images without aspect
            ratio distortion. When the original aspect ratio differs
            from the target aspect ratio, the output image will be
            cropped so as to return the
            largest possible window in the image (of size `(height, width)`)
            that matches the target aspect ratio. By default
            (`crop_to_aspect_ratio=False`), aspect ratio may not be preserved.
        pad_to_aspect_ratio: If `True`, pad the images without aspect
            ratio distortion. When the original aspect ratio differs
            from the target aspect ratio, the output image will be
            evenly padded on the short side.
        fill_mode: When using `pad_to_aspect_ratio=True`, padded areas
            are filled according to the given mode. Only `"constant"` is
            supported at this time
            (fill with constant value, equal to `fill_value`).
        fill_value: Float. Padding value to use when `pad_to_aspect_ratio=True`.
        data_format: string, either `"channels_last"` or `"channels_first"`.
            The ordering of the dimensions in the inputs. `"channels_last"`
            corresponds to inputs with shape `(batch, height, width, channels)`
            while `"channels_first"` corresponds to inputs with shape
            `(batch, channels, height, width)`. It defaults to the
            `image_data_format` value found in your Keras config file at
            `~/.keras/keras.json`. If you never set it, then it will be
            `"channels_last"`.
        **kwargs: Base layer keyword arguments, such as `name` and `dtype`.

    """

    def __init__(
        self,
        height: int | ConfigValue | TensorLike,
        width: int | ConfigValue | TensorLike,
        interpolation: str | ConfigValue | TensorLike = "bilinear",
        crop_to_aspect_ratio: bool = False,
        pad_to_aspect_ratio: bool = False,
        fill_mode: str | ConfigValue | TensorLike = "constant",
        fill_value: float | ConfigValue | TensorLike = 0.0,
        antialias: bool = False,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `Resizing` instance.

        Args:
            height: Target spatial height in pixels.
            width: Target spatial width in pixels.
            interpolation: Spatial interpolation method name (e.g., `bilinear`, `nearest`).
            crop_to_aspect_ratio: Whether to center-crop inputs to match target aspect ratio before resizing.
            pad_to_aspect_ratio: Whether to pad inputs to match target aspect ratio before resizing.
            fill_mode: Strategy for filling points outside input boundaries.
            fill_value: Constant value used when `fill_mode` is `constant`.
            antialias: Whether to use an anti-aliasing filter when downsampling.
            data_format: Channel dimension ordering (`channels_last` or `channels_first`).
            **kwargs: Additional keyword configuration arguments.
        """
        _ = antialias
        super().__init__(**kwargs)
        self.height = _to_int(height, 1)
        self.width = _to_int(width, 1)
        self.interpolation = _to_str(interpolation, "bilinear")
        self.crop_to_aspect_ratio = crop_to_aspect_ratio
        self.pad_to_aspect_ratio = pad_to_aspect_ratio
        self.fill_mode = _to_str(fill_mode, "constant")
        self.fill_value = _to_float(fill_value, 0.0)
        self.data_format = _to_opt_str(data_format)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `Resizing` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)

        resize_fn = image.resize_bilinear
        if self.interpolation == "nearest":
            resize_fn = image.resize_nearest
        elif self.interpolation == "bicubic":
            resize_fn = image.resize_bicubic
        elif self.interpolation in ("lanczos3", "lanczos5"):
            resize_fn = image.resize_lanczos3

        out = resize_fn(inputs_t, (self.height, self.width))
        return _wrap(out)


class STFTSpectrogram(Layer):
    """Layer to compute the Short-Time Fourier Transform (STFT) on a 1D signal.

    A layer that computes Spectrograms of the input signal to produce
    a spectrogram. This layers utilizes Short-Time Fourier Transform (STFT) by
    The layer computes Spectrograms based on STFT by utilizing convolution
    kernels, which allows parallelization on GPUs and trainable kernels for
    fine-tuning support. This layer allows different modes of output
    (e.g., log-scaled magnitude, phase, power spectral density, etc.) and
    provides flexibility in windowing, padding, and scaling options for the
    STFT calculation.

    Examples:
    Apply it as a non-trainable preprocessing layer on 3 audio tracks of
    1 channel, 10 seconds and sampled at 16 kHz.

    >>> layer = keras.layers.STFTSpectrogram(
    ...     mode='log',
    ...     frame_length=256,
    ...     frame_step=128,   # 50% overlap
    ...     fft_length=512,
    ...     window="hann",
    ...     padding="valid",
    ...     trainable=False,  # non-trainable, preprocessing only
    ... )
    >>> layer(keras.random.uniform(shape=(3, 160000, 1))).shape
    (3, 1249, 257)

    Apply it as a trainable processing layer on 3 stereo audio tracks of
    2 channels, 10 seconds and sampled at 16 kHz. This is initialized as the
    non-trainable layer, but then can be trained jointly within a model.

    >>> layer = keras.layers.STFTSpectrogram(
    ...     mode='log',
    ...     frame_length=256,
    ...     frame_step=128,    # 50% overlap
    ...     fft_length=512,
    ...     window="hamming",  # hamming windowing function
    ...     padding="same",    # padding to preserve the time dimension
    ...     trainable=True,    # trainable, this is the default in keras
    ... )
    >>> layer(keras.random.uniform(shape=(3, 160000, 2))).shape
    (3, 1250, 514)

    Similar to the last example, but add an extra dimension so the output is
    an image to be used with image models. We apply this here on a signal of
    3 input channels to output an image tensor, hence is directly applicable
    with an image model.

    >>> layer = keras.layers.STFTSpectrogram(
    ...     mode='log',
    ...     frame_length=256,
    ...     frame_step=128,
    ...     fft_length=512,
    ...     padding="same",
    ...     expand_dims=True,  # this adds the extra dimension
    ... )
    >>> layer(keras.random.uniform(shape=(3, 160000, 3))).shape
    (3, 1250, 257, 3)

    Args:
        mode: String, the output type of the spectrogram. Can be one of
            `"log"`, `"magnitude`", `"psd"`, `"real`", `"imag`", `"angle`",
            `"stft`". Defaults to `"log`".
        frame_length: Integer, The length of each frame (window) for STFT in
            samples. Defaults to 256.
        frame_step: Integer, the step size (hop length) between
            consecutive frames. If not provided, defaults to half the
            frame_length. Defaults to `frame_length // 2`.
        fft_length: Integer, the size of frequency bins used in the Fast-Fourier
            Transform (FFT) to apply to each frame. Should be greater than or
            equal to `frame_length`.  Recommended to be a power of two. Defaults
            to the smallest power of two that is greater than or equal
            to `frame_length`.
        window: (String or array_like), the windowing function to apply to each
            frame. Can be `"hann`" (default), `"hamming`", or a custom window
            provided as an array_like.
        periodic: Boolean, if True, the window function will be treated as
            periodic. Defaults to `False`.
        scaling: String, type of scaling applied to the window. Can be
            `"density`", `"spectrum`", or None. Default is `"density`".
        padding: String, padding strategy. Can be `"valid`" or `"same`".
            Defaults to `"valid"`.
        expand_dims: Boolean, if True, will expand the output into spectrograms
            into two dimensions to be compatible with image models.
            Defaults to `False`.
        data_format: String, either `"channels_last"` or `"channels_first"`.
            The ordering of the dimensions in the inputs. `"channels_last"`
            corresponds to inputs with shape `(batch, height, width, channels)`
            while `"channels_first"` corresponds to inputs with shape
            `(batch, channels, height, weight)`. Defaults to `"channels_last"`.

    Raises:
        ValueError: If an invalid value is provided for `"mode`", `"scaling`",
            `"padding`", or other input arguments.
        TypeError: If the input data type is not one of `"float16`",
            `"float32`", or `"float64`".

    Input shape:
        A 3D tensor of shape `(batch_size, time_length, input_channels)`, if
        `data_format=="channels_last"`, and of shape
        `(batch_size, input_channels, time_length)` if
        `data_format=="channels_first"`, where `time_length` is the length of
        the input signal, and `input_channels` is the number of input channels.
        The same kernels are applied to each channel independently.

    Output shape:
        If `data_format=="channels_first" and not expand_dims`, a 3D tensor:
            `(batch_size, input_channels * freq_channels, new_time_length)`
        If `data_format=="channels_last" and not expand_dims`, a 3D tensor:
            `(batch_size, new_time_length, input_channels * freq_channels)`
        If `data_format=="channels_first" and expand_dims`, a 4D tensor:
            `(batch_size, input_channels, new_time_length, freq_channels)`
        If `data_format=="channels_last" and expand_dims`, a 4D tensor:
            `(batch_size, new_time_length, freq_channels, input_channels)`

        where `new_time_length` depends on the padding, and `freq_channels` is
        the number of FFT bins `(fft_length // 2 + 1)`.

    """

    def __init__(
        self,
        mode: str | ConfigValue | TensorLike = "log",
        frame_length: int | ConfigValue | TensorLike = 256,
        frame_step: int | ConfigValue | TensorLike | None = None,
        fft_length: int | ConfigValue | TensorLike | None = None,
        window: str | ConfigValue | TensorLike = "hann",
        periodic: bool = False,
        scaling: str | ConfigValue | TensorLike | None = "density",
        padding: str | ConfigValue | TensorLike = "valid",
        expand_dims: bool = False,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `STFTSpectrogram` instance.

        Args:
            mode: Spectrogram output representation (`"log"`, `"magnitude"`, `"psd"`, `"real"`, `"imag"`, `"angle"`, `"stft"`).
            frame_length: Length of each STFT analysis window in samples.
            frame_step: Hop length in samples between successive STFT frames.
            fft_length: Size of the Fast Fourier Transform window in samples.
            window: Windowing function name (`"hann"`, `"hamming"`) or custom window array.
            periodic: Whether the window function is treated as periodic rather than symmetric.
            scaling: Window normalization mode (`"density"`, `"spectrum"`, or `None`).
            padding: Frame boundary padding mode (`"valid"` or `"same"`).
            expand_dims: Whether to expand the output spectrogram for 2D vision model compatibility.
            data_format: Channel dimension ordering (`channels_last` or `channels_first`).
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        fl_int = _to_int(frame_length, 256)
        self.mode = _to_str(mode, "log")
        self.frame_length = fl_int
        self.frame_step = _to_opt_int(frame_step)
        self._frame_step: int = self.frame_step if self.frame_step is not None else (fl_int // 2)
        self.fft_length = _to_opt_int(fft_length)
        self._fft_length: int = (
            self.fft_length
            if self.fft_length is not None
            else int(2 ** math.ceil(math.log2(max(1, fl_int))))
        )
        self.window = window
        self.periodic = periodic
        self.scaling = _to_opt_str(scaling)
        self.padding = _to_str(padding, "valid")
        self.expand_dims = expand_dims
        self.data_format = _to_opt_str(data_format)

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create and initialize the layer state variables for `input_shape`.

        Args:
            input_shape: Input tensor shape tuple or nested structure of shape tuples.
        """
        _ = input_shape
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `STFTSpectrogram` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to the operation or base class.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        in_dims = parse_shape(inputs_t.shape)

        audio_inputs = (
            ops.squeeze(inputs_t, axis=-1) if len(in_dims) == 3 and in_dims[-1] == 1 else inputs_t
        )

        nfft = self._fft_length if self._fft_length else self.frame_length
        noverlap = max(0, nfft - self._frame_step)
        stft = ops.stft(audio_inputs, nfft, noverlap)

        if self.mode == "magnitude":
            spectrogram = ops.abs(stft)
        elif self.mode == "power":
            spectrogram = ops.power(ops.abs(stft), 2.0)
        elif self.mode == "log":
            eps = 1e-7
            spectrogram = ops.abs(stft)
            spectrogram = ops.log(ops.maximum(spectrogram, ops.array(eps, dtype=spectrogram.dtype)))
        elif self.mode == "complex":
            spectrogram = _as_eval_tensor(stft)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        if self.expand_dims:
            spectrogram = ops.expand_dims(spectrogram, axis=-1)

        return spectrogram


class RandomColorDegeneration(_ImageAugmentationLayer):
    """Randomly performs the color degeneration operation on given images.

    The sharpness operation first converts an image to gray scale, then back to
    color. It then takes a weighted average between original image and the
    degenerated image. This makes colors appear more dull.

    Args:
        factor: A tuple of two floats or a single float.
            `factor` controls the extent to which the
            image sharpness is impacted. `factor=0.0` makes this layer perform a
            no-op operation, while a value of 1.0 uses the degenerated result
            entirely. Values between 0 and 1 result in linear interpolation
            between the original image and the sharpened image.
            Values should be between `0.0` and `1.0`. If a tuple is used, a
            `factor` is sampled between the two values for every image
            augmented. If a single float is used, a value between `0.0` and the
            passed float is sampled. In order to ensure the value is always the
            same, please pass a tuple with two identical floats: `(0.5, 0.5)`.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.2,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomColorDegeneration` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            data_format: Optional image data format.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = value_range, data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.2)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomColorDegeneration` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.degeneration(inputs_t, factor=self.factor)
        return _wrap(out)


class RandomColorJitter(_ImageAugmentationLayer):
    """Randomly apply brightness, contrast, saturation, and hue jittering.

    Args:
        value_range: the range of values the incoming images will have.
            Represented as a two number tuple written [low, high].
            This is typically either `[0, 1]` or `[0, 255]` depending
            on how your preprocessing pipeline is set up.
        brightness_factor: Float or a list/tuple of 2 floats between -1.0
            and 1.0. The factor is used to determine the lower bound and
            upper bound of the brightness adjustment. A float value will
            be chosen randomly between the limits. When -1.0 is chosen,
            the output image will be black, and when 1.0 is chosen, the
            image will be fully white. When only one float is provided,
            eg, 0.2, then -0.2 will be used for lower bound and 0.2 will
            be used for upper bound.
        contrast_factor: a positive float represented as fraction of value,
            or a tuple of size 2 representing lower and upper bound. When
            represented as a single float, lower = upper. The contrast
            factor will be randomly picked between `[1.0 - lower, 1.0 +
            upper]`. For any pixel x in the channel, the output will be
            `(x - mean) * factor + mean` where `mean` is the mean value
            of the channel.
        saturation_factor: A tuple of two floats or a single float. `factor`
            controls the extent to which the image saturation is impacted.
            `factor=0.5` makes this layer perform a no-op operation.
            `factor=0.0` makes the image fully grayscale. `factor=1.0`
            makes the image fully saturated. Values should be between
            `0.0` and `1.0`. If a tuple is used, a `factor` is sampled
            between the two values for every image augmented. If a single
            float is used, a value between `0.0` and the passed float is
            sampled. To ensure the value is always the same, pass a tuple
            with two identical floats: `(0.5, 0.5)`.
        hue_factor: A single float or a tuple of two floats. `factor`
            controls the extent to which the image hue is impacted.
            `factor=0.0` makes this layer perform a no-op operation,
            while a value of `1.0` performs the most aggressive contrast
            adjustment available. If a tuple is used, a `factor` is
            sampled between the two values for every image augmented.
            If a single float is used, a value between `0.0` and the
            passed float is sampled. In order to ensure the value is
            always the same, please pass a tuple with two identical
            floats: `(0.5, 0.5)`.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        brightness_factor: float | tuple[float, float] | ConfigValue | TensorLike | None = None,
        contrast_factor: float | tuple[float, float] | ConfigValue | TensorLike | None = None,
        saturation_factor: float | tuple[float, float] | ConfigValue | TensorLike | None = None,
        hue_factor: float | tuple[float, float] | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomColorJitter` instance.

        Args:
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            brightness_factor: Brightness adjustment factor or `(min, max)` range.
            contrast_factor: Contrast adjustment factor or `(min, max)` range.
            saturation_factor: Saturation adjustment factor or `(min, max)` range.
            hue_factor: Hue rotation factor or `(min, max)` range.
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.value_range = _to_float_pair(value_range)
        self.brightness_factor = (
            0.2 if brightness_factor is None else _to_factor_cfg(brightness_factor, 0.2)
        )
        self.contrast_factor = (
            0.2 if contrast_factor is None else _to_factor_cfg(contrast_factor, 0.2)
        )
        self.saturation_factor = (
            0.2 if saturation_factor is None else _to_factor_cfg(saturation_factor, 0.2)
        )
        self.hue_factor = 0.2 if hue_factor is None else _to_factor_cfg(hue_factor, 0.2)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomColorJitter` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.random_color_jitter(
            inputs_t,
            brightness_factor=self.brightness_factor,
            contrast_factor=self.contrast_factor,
            saturation_factor=self.saturation_factor,
            hue_factor=self.hue_factor,
            seed=self.seed,
        )
        return _wrap(out)


class RandomContrast(_ImageAugmentationLayer):
    """A preprocessing layer which randomly adjusts contrast during training.

    This layer will randomly adjust the contrast of an image or images
    by a random factor. Contrast is adjusted independently
    for each channel of each image during training.

    For each channel, this layer computes the mean of the image pixels in the
    channel and then adjusts each component `x` of each pixel to
    `(x - mean) * contrast_factor + mean`.

    Input pixel values can be of any range (e.g. `[0., 1.)` or `[0, 255]`) and
    in integer or floating point dtype.
    By default, the layer will output floats.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format.

    Output shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format.

    Args:
        factor: a positive float represented as fraction of value, or a tuple of
            size 2 representing lower and upper bound.
            When represented as a single float, lower = upper.
            The contrast factor will be randomly picked between
            `[1.0 - lower, 1.0 + upper]`. For any pixel x in the channel,
            the output will be `(x - mean) * factor + mean`
            where `mean` is the mean value of the channel.
        value_range: the range of values the incoming images will have.
            Represented as a two-number tuple written `[low, high]`. This is
            typically either `[0, 1]` or `[0, 255]` depending on how your
            preprocessing pipeline is set up.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.2,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomContrast` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.2)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomContrast` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.adjust_contrast(inputs_t, contrast_factor=self.factor)
        return _wrap(out)


class RandomElasticTransform(_ImageAugmentationLayer):
    """A preprocessing layer that applies random elastic transformations.

    This layer distorts input images by applying elastic deformations,
    simulating a physically realistic transformation. The magnitude of the
    distortion is controlled by the `scale` parameter, while the `factor`
    determines the probability of applying the transformation.

    Args:
        factor: A single float or a tuple of two floats.
            `factor` controls the probability of applying the transformation.
            - `factor=0.0` ensures no erasing is applied.
            - `factor=1.0` means erasing is always applied.
            - If a tuple `(min, max)` is provided, a probability value
              is sampled between `min` and `max` for each image.
            - If a single float is provided, a probability is sampled
              between `0.0` and the given float.
            Default is 1.0.
        scale: A float or a tuple of two floats defining the magnitude of
            the distortion applied.
            - If a tuple `(min, max)` is provided, a random scale value is
              sampled within this range.
            - If a single float is provided, a random scale value is sampled
              between `0.0` and the given float.
            Default is 1.0.
        interpolation: Interpolation mode. Supported values: `"nearest"`,
            `"bilinear"`.
        fill_mode: Points outside the boundaries of the input are filled
            according to the given mode. Available methods are `"constant"`,
            `"nearest"`, `"wrap"` and `"reflect"`. Defaults to `"constant"`.
            - `"reflect"`: `(d c b a | a b c d | d c b a)`
                The input is extended by reflecting about the edge of the last
                pixel.
            - `"constant"`: `(k k k k | a b c d | k k k k)`
                The input is extended by filling all values beyond
                the edge with the same constant value k specified by
                `fill_value`.
            - `"wrap"`: `(a b c d | a b c d | a b c d)`
                The input is extended by wrapping around to the opposite edge.
            - `"nearest"`: `(a a a a | a b c d | d d d d)`
                The input is extended by the nearest pixel.
            Note that when using torch backend, `"reflect"` is redirected to
            `"mirror"` `(c d c b | a b c d | c b a b)` because torch does not
            support `"reflect"`.
            Note that torch backend does not support `"wrap"`.
        fill_value: a float represents the value to be filled outside the
            boundaries when `fill_mode="constant"`.
        value_range: the range of values the incoming images will have.
            Represented as a two-number tuple written `[low, high]`. This is
            typically either `[0, 1]` or `[0, 255]` depending on how your
            preprocessing pipeline is set up.
        seed: Integer. Used to create a random seed.

    """

    get_elastic_transform_params: TensorLike | None = None

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        scale: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        interpolation: str | ConfigValue | TensorLike = "bilinear",
        fill_mode: str | ConfigValue | TensorLike = "reflect",
        fill_value: float | ConfigValue | TensorLike = 0.0,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        seed: int | SeedGeneratorProtocol | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomElasticTransform` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            scale: Displacement field strength factor.
            interpolation: Spatial interpolation method name (e.g., `bilinear`, `nearest`).
            fill_mode: Strategy for filling points outside input boundaries.
            fill_value: Constant value used when `fill_mode` is `constant`.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = scale, data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 1.0)
        self.interpolation = _to_str(interpolation, "bilinear")
        self.fill_mode = _to_str(fill_mode, "reflect")
        self.fill_value = _to_float(fill_value, 0.0)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed if not isinstance(seed, SeedGeneratorProtocol) else None)
        self._rng_seed = _to_rng_seed(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomElasticTransform` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        in_dims = parse_int_shape(inputs_t.shape)
        batch_size = in_dims[0] if len(in_dims) > 0 else 1
        h_dim = in_dims[1] if len(in_dims) > 1 else 1
        w_dim = in_dims[2] if len(in_dims) > 2 else 1
        displacement = rnd.uniform(
            (batch_size, 2, h_dim, w_dim),
            minval=-1.0,
            maxval=1.0,
            seed=self._rng_seed,
        )

        out = image.elastic_transform(
            inputs_t,
            displacement,
            factor=self.factor,
            interpolation=self.interpolation,
            fill_mode=self.fill_mode,
            fill_value=self.fill_value,
            seed=self.seed,
        )
        return _wrap(out)


class RandomErasing(_ImageAugmentationLayer):
    """Random Erasing data augmentation technique.

    Random Erasing is a data augmentation method where random patches of
    an image are erased (replaced by a constant value or noise)
    during training to improve generalization.

    Args:
        factor: A single float or a tuple of two floats.
            `factor` controls the probability of applying the transformation.
            - `factor=0.0` ensures no erasing is applied.
            - `factor=1.0` means erasing is always applied.
            - If a tuple `(min, max)` is provided, a probability value
              is sampled between `min` and `max` for each image.
            - If a single float is provided, a probability is sampled
              between `0.0` and the given float.
            Default is 1.0.
        scale: A tuple of two floats representing the aspect ratio range of
            the erased patch. This defines the width-to-height ratio of
            the patch to be erased. It can help control the rw shape of
            the erased region. Default is (0.02, 0.33).
        fill_value: A value to fill the erased region with. This can be set to
            a constant value or `None` to sample a random value
            from a normal distribution. Default is `None`.
        value_range: the range of values the incoming images will have.
            Represented as a two-number tuple written `[low, high]`. This is
            typically either `[0, 1]` or `[0, 255]` depending on how your
            preprocessing pipeline is set up.
        seed: Integer. Used to create a random seed.

    References:
       - [Random Erasing paper](https://arxiv.org/abs/1708.04896).

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        scale: float | tuple[float, float] | ConfigValue | TensorLike = (0.02, 0.33),
        fill_value: float | ConfigValue | TensorLike | None = None,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomErasing` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            scale: Multiplicative rescaling factor applied to inputs.
            fill_value: Constant value used when `fill_mode` is `constant`.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 1.0)
        self.scale = _to_factor_cfg(scale, 0.02)
        self.fill_value = 0.0 if fill_value is None else _to_float(fill_value, 0.0)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomErasing` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        return _wrap(image.random_erasing(inputs_t, factor=self.factor))


class RandomGaussianBlur(_ImageAugmentationLayer):
    """Applies random Gaussian blur to images for data augmentation.

    This layer performs a Gaussian blur operation on input images with a
    randomly selected degree of blurring, controlled by the `factor` and
    `sigma` arguments.

    Args:
        factor: A single float or a tuple of two floats.
            `factor` controls the extent to which the image hue is impacted.
            `factor=0.0` makes this layer perform a no-op operation,
            while a value of `1.0` performs the most aggressive
            blurring available. If a tuple is used, a `factor` is
            sampled between the two values for every image augmented. If a
            single float is used, a value between `0.0` and the passed float is
            sampled. Default is 1.0.
        kernel_size: Integer. Size of the Gaussian kernel used for blurring.
            Must be an odd integer. Default is 3.
        sigma: Float or tuple of two floats. Standard deviation of the Gaussian
            kernel. Controls the intensity of the blur. If a tuple is provided,
            a value is sampled between the two for each image. Default is 1.0.
        value_range: the range of values the incoming images will have.
            Represented as a two-number tuple written `[low, high]`. This is
            typically either `[0, 1]` or `[0, 255]` depending on how your
            preprocessing pipeline is set up.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        kernel_size: int | Sequence[int] | ConfigValue | TensorLike = 3,
        sigma: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomGaussianBlur` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            kernel_size: Odd integer spatial size of the Gaussian blur kernel.
            sigma: Standard deviation or `(min, max)` range of the Gaussian blur kernel.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            data_format: Optional image data format.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 1.0)
        self.kernel_size: int | tuple[int, int] = (
            _to_int_pair(kernel_size, (3, 3))
            if isinstance(kernel_size, (tuple, list))
            else _to_int(kernel_size, 3)
        )
        self.sigma = _to_factor_cfg(sigma, 1.0)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomGaussianBlur` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.gaussian_blur(inputs_t, kernel_size=self.kernel_size, sigma=self.sigma)
        return _wrap(out)


class RandomGrayscale(_ImageAugmentationLayer):
    """Preprocessing layer for random conversion of RGB images to grayscale.

    This layer randomly converts input images to grayscale with a specified
    factor. When applied, it maintains the original number of channels
    but sets all channels to the same grayscale value. This can be useful
    for data augmentation and training models to be robust to color
    variations.

    The conversion preserves the perceived luminance of the original color
    image using standard RGB to grayscale conversion coefficients. Images
    that are not selected for conversion remain unchanged.

    **Note:** This layer is safe to use inside a `tf.data` pipeline
    (independently of which backend you're using).

    Args:
        factor: Float between 0 and 1, specifying the factor of
            converting each image to grayscale. Defaults to 0.5. A value of
            1.0 means all images will be converted, while 0.0 means no images
            will be converted.
        data_format: String, one of `"channels_last"` (default) or
            `"channels_first"`. The ordering of the dimensions in the inputs.
            `"channels_last"` corresponds to inputs with shape
            `(batch, height, width, channels)` while `"channels_first"`
            corresponds to inputs with shape
            `(batch, channels, height, width)`.

    Input shape:
        3D (unbatched) or 4D (batched) tensor with shape:
        `(..., height, width, channels)`, in `"channels_last"` format,
        or `(..., channels, height, width)`, in `"channels_first"` format.

    Output shape:
        Same as input shape. The output maintains the same number of channels
        as the input, even for grayscale-converted images where all channels
        will have the same value.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.5,
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomGrayscale` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            data_format: Channel dimension ordering (`channels_last` or `channels_first`).
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.5)
        self.data_format = _to_opt_str(data_format)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomGrayscale` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.rgb_to_grayscale(inputs_t)
        out = ops.repeat(out, 3, axis=-1)
        return _wrap(out)


class RandomHue(_ImageAugmentationLayer):
    """Randomly adjusts the hue on given images.

    This layer will randomly increase/reduce the hue for the input RGB
    images.

    The image hue is adjusted by converting the image(s) to HSV and rotating the
    hue channel (H) by delta. The image is then converted back to RGB.

    Args:
        factor: A single float or a tuple of two floats.
            `factor` controls the extent to which the
            image hue is impacted. `factor=0.0` makes this layer perform a
            no-op operation, while a value of `1.0` performs the most aggressive
            contrast adjustment available. If a tuple is used, a `factor` is
            sampled between the two values for every image augmented. If a
            single float is used, a value between `0.0` and the passed float is
            sampled. In order to ensure the value is always the same, please
            pass a tuple with two identical floats: `(0.5, 0.5)`.
        value_range: the range of values the incoming images will have.
            Represented as a two-number tuple written `[low, high]`. This is
            typically either `[0, 1]` or `[0, 255]` depending on how your
            preprocessing pipeline is set up.
        seed: Integer. Used to create a random seed.

    Example:
    ```python
    (images, labels), _ = keras.datasets.cifar10.load_data()
    random_hue = keras.layers.RandomHue(factor=0.5, value_range=[0, 1])
    images = keras.ops.cast(images, "float32")
    augmented_images_batch = random_hue(images[:8])
    ```

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.2,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomHue` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            data_format: Optional image data format.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.2)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomHue` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.adjust_hue(inputs_t, delta=self.factor)
        return _wrap(out)


class RandomInvert(_ImageAugmentationLayer):
    """Preprocessing layer for random inversion of image colors.

    This layer randomly inverts the colors of input images with a specified
    probability range. When applied, each image has a chance of having its
    colors inverted, where the pixel values are transformed to their
    complementary values. Images that are not selected for inversion
    remain unchanged.

    Args:
        factor: A single float or a tuple of two floats.
            `factor` controls the probability of inverting the image colors.
            If a tuple is provided, the value is sampled between the two values
            for each image, where `factor[0]` is the minimum and `factor[1]` is
            the maximum probability. If a single float is provided, a value
            between `0.0` and the provided float is sampled.
            Defaults to `(0, 1)`.
        value_range: a tuple or a list of two elements. The first value
            represents the lower bound for values in passed images, the second
            represents the upper bound. Images passed to the layer should have
            values within `value_range`. Defaults to `(0, 255)`.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomInvert` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 1.0)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomInvert` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.invert(inputs_t, value_range=self.value_range)
        return _wrap(out)


class RandomPerspective(_ImageAugmentationLayer):
    """A preprocessing layer that applies random perspective transformations.

    This layer distorts the perspective of input images by shifting their
    corner points, simulating a 3D-like transformation. The amount of distortion
    is controlled by the `factor` and `scale` parameters.

    Args:
        factor: A float or a tuple of two floats.
            Represents the probability of applying the perspective
            transformation to each image in the batch.
            - `factor=0.0` ensures no transformation is applied.
            - `factor=1.0` means the transformation is always applied.
            - If a tuple `(min, max)` is provided, a probability is randomly
              sampled between `min` and `max` for each image.
            - If a single float is given, the probability is sampled between
              `0.0` and the provided float.
            Default is 1.0.
        scale: A float defining the relative amount of perspective shift.
            Determines how much the image corners are displaced, affecting
            the intensity of the perspective effect.
        interpolation: Interpolation mode. Supported values: `"nearest"`,
            `"bilinear"`.
        fill_value: a float represents the value to be filled outside the
            boundaries when `fill_mode="constant"`.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        scale: float | tuple[float, float] | ConfigValue | TensorLike = 1.0,
        interpolation: str | ConfigValue | TensorLike = "bilinear",
        fill_value: float | ConfigValue | TensorLike = 0.0,
        seed: int | ConfigValue | TensorLike | None = None,
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomPerspective` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            scale: Multiplicative rescaling factor applied to inputs.
            interpolation: Spatial interpolation method name (e.g., `bilinear`, `nearest`).
            fill_value: Constant value used when `fill_mode` is `constant`.
            seed: Optional integer random seed or SeedGenerator instance.
            data_format: Optional image data format.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 1.0)
        self.scale = _to_factor_cfg(scale, 1.0)
        self.interpolation = _to_str(interpolation, "bilinear")
        self.fill_value = _to_float(fill_value, 0.0)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomPerspective` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        in_dims = parse_int_shape(inputs_t.shape)
        batch_size = in_dims[0] if len(in_dims) > 0 else 1
        start_points = ops.zeros((batch_size, 4, 2))
        end_points = ops.multiply(
            ops.ones((batch_size, 4, 2)),
            _to_tensor(_factor_scalar(self.scale)),
        )

        out = image.perspective_transform(
            inputs_t,
            start_points=start_points,
            end_points=end_points,
            interpolation=self.interpolation,
            fill_value=self.fill_value,
        )
        return _wrap(out)


class RandomPosterization(_ImageAugmentationLayer):
    """Reduces the number of bits for each color channel.

    References:
    - [AutoAugment: Learning Augmentation Policies from Data](https://arxiv.org/abs/1805.09501)
    - [RandAugment: Practical automated data augmentation with a reduced search space](https://arxiv.org/abs/1909.13719)

    Args:
        value_range: a tuple or a list of two elements. The first value
            represents the lower bound for values in passed images, the second
            represents the upper bound. Images passed to the layer should have
            values within `value_range`. Defaults to `(0, 255)`.
        factor: integer, the number of bits to keep for each channel. Must be a
            value between 1-8.

    """

    def __init__(
        self,
        factor: int | float | tuple[float, float] | ConfigValue | TensorLike = 4,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomPosterization` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            data_format: Optional image data format.
            seed: Optional random seed.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format, seed
        super().__init__(**kwargs)
        self.factor: int | tuple[int, int] = (
            _to_int_pair(factor, (4, 4))
            if isinstance(factor, (tuple, list))
            else _to_int(factor, 4)
        )
        self.value_range = _to_float_pair(value_range)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomPosterization` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        bits_val = self.factor[0] if isinstance(self.factor, tuple) else self.factor
        out = image.posterize(inputs_t, bits=bits_val)
        return _wrap(out)


class RandomSaturation(_ImageAugmentationLayer):
    """Randomly adjusts the saturation on given images.

    This layer will randomly increase/reduce the saturation for the input RGB
    images.

    Args:
        factor: A tuple of two floats or a single float.
            `factor` controls the extent to which the image saturation
            is impacted. `factor=0.5` makes this layer perform a no-op
            operation. `factor=0.0` makes the image fully grayscale.
            `factor=1.0` makes the image fully saturated. Values should
            be between `0.0` and `1.0`. If a tuple is used, a `factor`
            is sampled between the two values for every image augmented.
            If a single float is used, a value between `0.0` and the passed
            float is sampled. To ensure the value is always the same,
            pass a tuple with two identical floats: `(0.5, 0.5)`.
        value_range: the range of values the incoming images will have.
            Represented as a two-number tuple written `[low, high]`. This is
            typically either `[0, 1]` or `[0, 255]` depending on how your
            preprocessing pipeline is set up.
        seed: Integer. Used to create a random seed.

    Example:
    ```python
    (images, labels), _ = keras.datasets.cifar10.load_data()
    images = images.astype("float32")
    random_saturation = keras.layers.RandomSaturation(factor=0.2)
    augmented_images = random_saturation(images)
    ```

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.2,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomSaturation` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            data_format: Optional image data format.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.2)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomSaturation` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.adjust_saturation(inputs_t, saturation_factor=self.factor)
        return _wrap(out)


class RandomSharpness(_ImageAugmentationLayer):
    """Randomly performs the sharpness operation on given images.

    The sharpness operation first performs a blur, then blends between the
    original image and the processed image. This operation adjusts the clarity
    of the edges in an image, ranging from blurred to enhanced sharpness.

    Args:
        factor: A tuple of two floats or a single float.
            `factor` controls the extent to which the image sharpness
            is impacted. `factor=0.0` results in a fully blurred image,
            `factor=0.5` applies no operation (preserving the original image),
            and `factor=1.0` enhances the sharpness beyond the original. Values
            should be between `0.0` and `1.0`. If a tuple is used, a `factor`
            is sampled between the two values for every image augmented.
            If a single float is used, a value between `0.0` and the passed
            float is sampled. To ensure the value is always the same,
            pass a tuple with two identical floats: `(0.5, 0.5)`.
        value_range: the range of values the incoming images will have.
            Represented as a two-number tuple written `[low, high]`. This is
            typically either `[0, 1]` or `[0, 255]` depending on how your
            preprocessing pipeline is set up.
        seed: Integer. Used to create a random seed.

    """

    def __init__(
        self,
        factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.2,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomSharpness` instance.

        Args:
            factor: Magnitude or range factor controlling transformation intensity.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            data_format: Optional image data format.
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = data_format
        super().__init__(**kwargs)
        self.factor = _to_factor_cfg(factor, 0.2)
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomSharpness` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.sharpen(inputs_t, factor=self.factor)
        return _wrap(out)


class RandomShear(_ImageAugmentationLayer):
    """A preprocessing layer that randomly applies shear transformations to images.

    This layer shears the input images along the x-axis and/or y-axis by a
    randomly selected factor within the specified range. The shear
    transformation is applied to each image independently in a batch. Empty
    regions created during the transformation are filled according to the
    `fill_mode` and `fill_value` parameters.

    Args:
        x_factor: A tuple of two floats. For each augmented image, a value
            is sampled from the provided range. If a float is passed, the
            range is interpreted as `(0, x_factor)`. Values represent a
            percentage of the image to shear over. For example, 0.3 shears
            pixels up to 30% of the way across the image. All provided values
            should be positive.
        y_factor: A tuple of two floats. For each augmented image, a value
            is sampled from the provided range. If a float is passed, the
            range is interpreted as `(0, y_factor)`. Values represent a
            percentage of the image to shear over. For example, 0.3 shears
            pixels up to 30% of the way across the image. All provided values
            should be positive.
        interpolation: Interpolation mode. Supported values: `"nearest"`,
            `"bilinear"`.
        fill_mode: Points outside the boundaries of the input are filled
            according to the given mode. Available methods are `"constant"`,
            `"nearest"`, `"wrap"` and `"reflect"`. Defaults to `"constant"`.
            - `"reflect"`: `(d c b a | a b c d | d c b a)`
                The input is extended by reflecting about the edge of the
                last pixel.
            - `"constant"`: `(k k k k | a b c d | k k k k)`
                The input is extended by filling all values beyond the edge
                with the same constant value `k` specified by `fill_value`.
            - `"wrap"`: `(a b c d | a b c d | a b c d)`
                The input is extended by wrapping around to the opposite edge.
            - `"nearest"`: `(a a a a | a b c d | d d d d)`
                The input is extended by the nearest pixel.
            Note that when using torch backend, `"reflect"` is redirected to
            `"mirror"` `(c d c b | a b c d | c b a b)` because torch does
            not support `"reflect"`.
            Note that torch backend does not support `"wrap"`.
        fill_value: A float representing the value to be filled outside the
            boundaries when `fill_mode="constant"`.
        seed: Integer. Used to create a random seed.

    """

    get_shifted_bbox: TensorLike | None = None
    get_transformed_x_y: TensorLike | None = None

    def __init__(
        self,
        x_factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.0,
        y_factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.0,
        interpolation: str | ConfigValue | TensorLike = "bilinear",
        fill_mode: str | ConfigValue | TensorLike = "reflect",
        fill_value: float | ConfigValue | TensorLike = 0.0,
        data_format: str | ConfigValue | TensorLike | None = None,
        seed: int | SeedGeneratorProtocol | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `RandomShear` instance.

        Args:
            x_factor: Horizontal shear factor or `(min, max)` range along the x-axis.
            y_factor: Vertical shear factor or `(min, max)` range along the y-axis.
            interpolation: Spatial interpolation method name (e.g., `bilinear`, `nearest`).
            fill_mode: Strategy for filling points outside input boundaries.
            fill_value: Constant value used when `fill_mode` is `constant`.
            data_format: Channel dimension ordering (`channels_last` or `channels_first`).
            seed: Optional integer random seed or SeedGenerator instance.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.x_factor = _to_factor_cfg(x_factor, 0.0)
        self.y_factor = _to_factor_cfg(y_factor, 0.0)
        self.interpolation = _to_str(interpolation, "bilinear")
        self.fill_mode = _to_str(fill_mode, "reflect")
        self.fill_value = _to_float(fill_value, 0.0)
        self.data_format = _to_opt_str(data_format)
        self.seed = _to_opt_int(seed if not isinstance(seed, SeedGeneratorProtocol) else None)
        self._rng_seed = _to_rng_seed(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `RandomShear` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        in_dims = parse_int_shape(inputs_t.shape)
        batch_size = in_dims[0] if len(in_dims) > 0 else 1
        angles = ops.zeros((batch_size,))

        x_min, x_max = (
            self.x_factor if isinstance(self.x_factor, tuple) else (-self.x_factor, self.x_factor)
        )
        y_min, y_max = (
            self.y_factor if isinstance(self.y_factor, tuple) else (-self.y_factor, self.y_factor)
        )

        shears_x = rnd.uniform((batch_size, 1), minval=x_min, maxval=x_max, seed=self._rng_seed)
        shears_y = rnd.uniform((batch_size, 1), minval=y_min, maxval=y_max, seed=self._rng_seed)
        shears = ops.concatenate([shears_x, shears_y], axis=1)
        zooms = ops.ones((batch_size, 2))

        transform_matrix = image.affine_generator(batch_size, angles, shears, zooms)
        out = image.affine_transform(
            inputs_t,
            transform_matrix,
            interpolation=self.interpolation,
        )
        return _wrap(out)


class Solarization(_ImageAugmentationLayer):
    """Applies `(max_value - pixel + min_value)` for each pixel in the image.

    When created without `threshold` parameter, the layer performs solarization
    to all values. When created with specified `threshold` the layer only
    augments pixels that are above the `threshold` value.

    Args:
        addition_factor: (Optional)  A tuple of two floats or a single float,
            between 0 and 1.
            For each augmented image a value is
            sampled from the provided range. If a float is passed, the range is
            interpreted as `(0, addition_factor)`. If specified, this value
            (times the value range of input images, e.g. 255), is
            added to each pixel before solarization and thresholding.
            Defaults to 0.0.
        threshold_factor: (Optional)  A tuple of two floats or a single float.
            For each augmented image a value is
            sampled from the provided range. If a float is passed, the range is
            interpreted as `(0, threshold_factor)`. If specified, only pixel
            values above this threshold will be solarized.
        value_range: a tuple or a list of two elements. The first value
            represents the lower bound for values in input images, the second
            represents the upper bound. Images passed to the layer should have
            values within `value_range`. Typical values to pass
            are `(0, 255)` (RGB image) or `(0., 1.)` (scaled image).
        seed: Integer. Used to create a random seed.
        **kwargs: Base layer keyword arguments, such as `name` and `dtype`.

    Example:
    ```python
    (images, labels), _ = keras.datasets.cifar10.load_data()
    print(images[0, 0, 0])
    # [59 62 63]
    # Note that images are Tensor with values in the range [0, 255]
    solarization = Solarization(value_range=(0, 255))
    images = solarization(images)
    print(images[0, 0, 0])
    # [196, 193, 192]
    ```

    """

    def __init__(
        self,
        addition_factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.0,
        threshold_factor: float | tuple[float, float] | ConfigValue | TensorLike = 0.0,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        seed: int | ConfigValue | TensorLike | None = None,
        addition: float | tuple[float, float] | ConfigValue | TensorLike = 0.0,
        threshold: float | tuple[float, float] | ConfigValue | TensorLike = 128.0,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `Solarization` instance.

        Args:
            addition_factor: Optional additive pixel factor or range.
            threshold_factor: Optional threshold factor or range for solarization.
            value_range: Tuple `(min_val, max_val)` of input pixel intensity values.
            seed: Optional integer random seed or SeedGenerator instance.
            addition: Legacy alias for ``addition_factor``.
            threshold: Legacy alias for ``threshold_factor``.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        add_cfg = _to_factor_cfg(addition, 0.0)
        add_fac_cfg = _to_factor_cfg(addition_factor, 0.0)
        thr_cfg = _to_factor_cfg(threshold, 128.0)
        thr_fac_cfg = _to_factor_cfg(threshold_factor, 0.0)
        self.addition = add_cfg if add_cfg != 0.0 else add_fac_cfg
        self.threshold = thr_cfg if thr_cfg != 128.0 or thr_fac_cfg == 0.0 else thr_fac_cfg
        self.value_range = _to_float_pair(value_range)
        self.seed = _to_opt_int(seed)

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `Solarization` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            training: Whether the layer should behave in training mode or inference mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)

        out = image.solarize(inputs_t, threshold=self.threshold, value_range=self.value_range)
        return _wrap(out)


class Hashing(Layer):
    """A preprocessing layer which hashes and bins categorical features."""

    def __init__(
        self,
        num_bins: int | ConfigValue | TensorLike,
        mask_value: str | int | float | ConfigValue | TensorLike | None = None,
        salt: int | tuple[int, int] | ConfigValue | TensorLike | None = None,
        output_mode: str = "int",
        sparse: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `Hashing` instance.

        Args:
            num_bins: Number of discretization or hashing bins.
            mask_value: Optional input value mapped to bin index 0 as a mask token.
            salt: Optional integer or two-integer tuple for SipHash salted hashing.
            output_mode: Output encoding mode (``"int"``, ``"one_hot"``, ``"multi_hot"``, ``"count"``).
            sparse: Whether to return a sparse tensor.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = output_mode, sparse
        super().__init__(**kwargs)
        self.num_bins = _to_int(num_bins, 1)
        self.mask_value = mask_value
        self.salt = salt

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `Hashing` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to the operation or base class.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        return _wrap(
            as_eager_tensor(
                msc_text.string_to_hash(as_eager_tensor(inputs_t), num_buckets=self.num_bins)
            )
        )


class StringLookup(Layer):
    """A preprocessing layer that maps strings to (possibly encoded) indices."""

    finalize_state: TensorLike | None = None
    get_vocabulary: TensorLike | None = None
    load_assets: TensorLike | None = None
    reset_state: TensorLike | None = None
    save_assets: TensorLike | None = None
    set_vocabulary: TensorLike | None = None
    update_state: TensorLike | None = None
    vocabulary_size: TensorLike | None = None

    def __init__(
        self,
        max_tokens: int | None = None,
        num_oov_indices: int = 1,
        mask_token: str | int | None = None,
        oov_token: str | int = "[UNK]",
        vocabulary: Sequence[str | int] | ConfigValue | TensorLike | None = None,
        idf_weights: Sequence[float] | TensorLike | None = None,
        invert: bool = False,
        output_mode: str = "int",
        pad_to_max_tokens: bool = False,
        sparse: bool = False,
        encoding: str | None = "utf-8",
        name: str | None = None,
        salt: int | tuple[int, int] | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the StringLookup preprocessing layer.

        Args:
            max_tokens: Maximum size of the vocabulary for this layer.
            num_oov_indices: Number of out-of-vocabulary tokens to use.
            mask_token: Token that represents masked inputs.
            oov_token: Token to return for out-of-vocabulary indices when ``invert=True``.
            vocabulary: Optional list/array of vocabulary tokens.
            idf_weights: Optional inverse document frequency weights for ``"tf_idf"`` mode.
            invert: If True, maps integer indices back to vocabulary tokens.
            output_mode: Output encoding mode (``"int"``, ``"one_hot"``, ``"multi_hot"``, ``"count"``).
            pad_to_max_tokens: Whether to pad output feature axis to ``max_tokens``.
            sparse: Whether to return sparse tensors.
            encoding: Text encoding string.
            name: Optional layer name.
            salt: Optional hashing salt for OOV bucketing.
            **kwargs: Base layer keyword arguments.
        """
        _ = encoding, salt
        super().__init__(name=name, **kwargs)
        self.max_tokens = max_tokens
        self.num_oov_indices = int(num_oov_indices)
        self.mask_token = mask_token
        self.oov_token = oov_token
        init_vocab: list[str | int] = []
        if vocabulary is not None:
            _collect_vocab_tokens(vocabulary, init_vocab)
        self.vocabulary: list[str | int] | None = init_vocab if vocabulary is not None else None
        self.idf_weights = idf_weights
        self.invert = bool(invert)
        self.output_mode = str(output_mode)
        self.pad_to_max_tokens = bool(pad_to_max_tokens)
        self.sparse = bool(sparse)
        self.is_adapted = False

    def adapt(
        self,
        data: NestedTensorLike | ConfigValue,
        batch_size: int | None = None,
        steps: int | None = None,
    ) -> None:
        """Compute the vocabulary of unique tokens from ``data``.

        Args:
            data: Input dataset, list, or tensor of tokens.
            batch_size: Optional batch size (unused in eager in-memory adapt).
            steps: Optional number of steps (unused in eager in-memory adapt).
        """
        _ = batch_size, steps
        self.is_adapted = True
        flat_data: list[str | int] = []
        _collect_vocab_tokens(data, flat_data)
        unique = [u for u in set(flat_data) if u != self.oov_token]
        self.vocabulary = [self.oov_token] * self.num_oov_indices + list(unique)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `StringLookup` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to the operation or base class.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        if isinstance(inputs, KerasTensor):
            output_mode = self.output_mode
            in_dims = parse_shape(inputs.shape)
            if output_mode in (
                "multi_hot",
                "one_hot",
                "count",
                "tf-idf",
            ):
                shape = in_dims[:-1] + (len(self.vocabulary),) if self.vocabulary else in_dims
            else:
                shape = in_dims
            return KerasTensor(shape, dtype="int32" if output_mode == "int" else "float32")

        inputs_t = _as_eval_tensor(inputs)

        if self.vocabulary is not None:
            res = ops.zeros_like(inputs_t, dtype="int32")
            for i, vocab_val in enumerate(self.vocabulary):
                mask = ops.equal(inputs_t, _as_eval_tensor(vocab_val))
                res = ops.where(mask, ops.cast(_to_tensor(i), "int32"), res)

            output_mode = self.output_mode
            if output_mode == "one_hot":
                res = ops.one_hot(res, len(self.vocabulary))
            elif output_mode == "multi_hot":
                oh = ops.one_hot(res, len(self.vocabulary))
                if len(parse_shape(oh.shape)) > 1:
                    res = ops.max(oh, axis=-2)
                else:
                    res = oh

            return _wrap(res)

        return _wrap(inputs_t)


class IntegerLookup(StringLookup):
    """A preprocessing layer that maps integers to (possibly encoded) indices."""

    def __init__(
        self,
        max_tokens: int | None = None,
        num_oov_indices: int = 1,
        mask_token: int | None = None,
        oov_token: int | str = -1,
        vocabulary: Sequence[str | int] | ConfigValue | TensorLike | None = None,
        vocabulary_dtype: str = "int64",
        idf_weights: Sequence[float] | TensorLike | None = None,
        invert: bool = False,
        output_mode: str = "int",
        sparse: bool = False,
        pad_to_max_tokens: bool = False,
        oov_method: str = "floormod",
        salt: int | tuple[int, int] | ConfigValue | TensorLike | None = None,
        name: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the IntegerLookup preprocessing layer.

        Args:
            max_tokens: Maximum size of the vocabulary for this layer.
            num_oov_indices: Number of out-of-vocabulary tokens to use.
            mask_token: Token that represents masked inputs.
            oov_token: Token to return for out-of-vocabulary indices when ``invert=True``.
            vocabulary: Optional list/array of vocabulary tokens.
            vocabulary_dtype: Dtype of the vocabulary elements.
            idf_weights: Optional inverse document frequency weights for ``"tf_idf"`` mode.
            invert: If True, maps integer indices back to vocabulary tokens.
            output_mode: Output encoding mode (``"int"``, ``"one_hot"``, ``"multi_hot"``, ``"count"``).
            sparse: Whether to return sparse tensors.
            pad_to_max_tokens: Whether to pad output feature axis to ``max_tokens``.
            oov_method: Method used to bucket OOV tokens.
            salt: Optional hashing salt for OOV bucketing.
            name: Optional layer name.
            **kwargs: Base layer keyword arguments.
        """
        _ = vocabulary_dtype, oov_method
        super().__init__(
            max_tokens=max_tokens,
            num_oov_indices=num_oov_indices,
            mask_token=mask_token,
            oov_token=oov_token,
            vocabulary=vocabulary,
            idf_weights=idf_weights,
            invert=invert,
            output_mode=output_mode,
            pad_to_max_tokens=pad_to_max_tokens,
            sparse=sparse,
            encoding="utf-8",
            name=name,
            salt=salt,
            **kwargs,
        )


class TextVectorization(Layer):
    """A preprocessing layer which maps text features to integer sequences."""

    finalize_state: TensorLike | None = None
    get_vocabulary: TensorLike | None = None
    load_assets: TensorLike | None = None
    reset_state: TensorLike | None = None
    save_assets: TensorLike | None = None
    set_vocabulary: TensorLike | None = None
    update_state: TensorLike | None = None
    vocabulary_size: TensorLike | None = None

    def __init__(
        self,
        max_tokens: int | ConfigValue | TensorLike | None = None,
        standardize: str | ConfigValue | TensorLike = "lower_and_strip_punctuation",
        split: str | ConfigValue | TensorLike = "whitespace",
        ngrams: int | tuple[int, ...] | ConfigValue | TensorLike | None = None,
        output_mode: str | ConfigValue | TensorLike = "int",
        output_sequence_length: int | ConfigValue | TensorLike | None = None,
        pad_to_max_tokens: bool = False,
        vocabulary: Sequence[str | int] | ConfigValue | TensorLike | None = None,
        idf_weights: Sequence[float] | ConfigValue | TensorLike | None = None,
        sparse: bool = False,
        ragged: bool = False,
        encoding: str | ConfigValue | TensorLike = "utf-8",
        name: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `TextVectorization` instance.

        Args:
            max_tokens: Maximum size of the vocabulary for this layer.
            standardize: Text standardization mode (`"lower_and_strip_punctuation"`, `"lower"`, `"strip_punctuation"`, or callable).
            split: Tokenization split strategy (`"whitespace"`, `"character"`, or callable).
            ngrams: Optional n-gram size or tuple of sizes to construct after splitting.
            output_mode: Encoding format for layer outputs (e.g., `int`, `one_hot`, `multi_hot`, `tf_idf`).
            output_sequence_length: Optional fixed output sequence length when `output_mode="int"`.
            pad_to_max_tokens: Whether multi-hot or TF-IDF outputs are padded to `max_tokens`.
            vocabulary: Optional explicit vocabulary sequence or file path.
            idf_weights: Inverse document frequency weights associated with vocabulary terms.
            sparse: Whether to return a sparse tensor representation.
            ragged: Whether to return ragged sequence outputs when `output_mode="int"`.
            encoding: Text character encoding string (default `"utf-8"`).
            name: Optional layer name.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = (
            max_tokens,
            standardize,
            split,
            ngrams,
            output_sequence_length,
            pad_to_max_tokens,
            idf_weights,
            sparse,
            ragged,
            encoding,
        )
        super().__init__(name=name, **kwargs)
        init_vocab: list[str | int] = []
        if vocabulary is not None:
            _collect_vocab_tokens(vocabulary, init_vocab)
        self.vocabulary: list[str] | None = (
            [str(t) for t in init_vocab] if vocabulary is not None else None
        )
        self.output_mode = _to_str(output_mode, "int")
        self.is_adapted = False

    def adapt(
        self,
        data: NestedTensorLike | ConfigValue,
        batch_size: int | ConfigValue | TensorLike | None = None,
        steps: int | ConfigValue | TensorLike | None = None,
    ) -> None:
        """Fit preprocessing layer state statistics to sample `data`.

        Args:
            data: Dataset or batch of sample tensors used to adapt state statistics.
            batch_size: Fixed batch size or number of samples per batch.
            steps: Total number of batches or steps to process before declaring completion.
        """
        _ = batch_size, steps
        self.is_adapted = True
        raw_tokens: list[str | int] = []
        _collect_vocab_tokens(data, raw_tokens)
        flat_words: list[str] = []
        for tok in raw_tokens:
            for word in str(tok).split():
                flat_words.append(word)
        unique = list(set(flat_words))
        self.vocabulary = ["[UNK]"] + list(unique)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `TextVectorization` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to the operation or base class.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args
        inputs_t = _as_eval_tensor(inputs)
        tv_kwargs: dict[str, OpValue] = {
            k: v
            for k, v in kwargs.items()
            if isinstance(v, (str, int, float, bool, bytes)) or v is None
        }
        return _wrap(
            as_eager_tensor(
                msc_text.text_vectorization(
                    as_eager_tensor(inputs_t),
                    output_mode=self.output_mode,
                    **tv_kwargs,
                )
            )
        )


class RandomCrop(_ImageAugmentationLayer):
    """A preprocessing layer which randomly crops images during training.

    Args:
        height: Integer, the height of the output shape.
        width: Integer, the width of the output shape.
        seed: Integer. Used to create a random seed.
        **kwargs: Base layer keyword arguments.
    """

    def __init__(
        self,
        height: int,
        width: int,
        seed: int | None = None,
        data_format: str | None = None,
        name: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the RandomCrop layer.

        Args:
            height: Target crop height in pixels.
            width: Target crop width in pixels.
            seed: Optional random seed for deterministic cropping.
            data_format: Optional image data format.
            name: Optional layer name.
            **kwargs: Base layer keyword arguments.
        """
        _ = data_format
        super().__init__(name=name, **kwargs)
        self.height = int(height)
        self.width = int(width)
        self.seed = seed

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Randomly crop ``inputs`` during training or center-crop during inference.

        Args:
            inputs: 3D or 4D image tensor.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Cropped image tensor of spatial size ``(self.height, self.width)``.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return CenterCrop(self.height, self.width)(inputs_t)

        shape = parse_shape(inputs_t.shape)
        h = int((shape[-3] if len(shape) >= 3 else None) or self.height)
        w = int((shape[-2] if len(shape) >= 2 else None) or self.width)
        rng = py_random.Random(self.seed if isinstance(self.seed, int) else 42)
        h_off = rng.randint(0, max(0, h - self.height))
        w_off = rng.randint(0, max(0, w - self.width))
        return _wrap(inputs_t[..., h_off : h_off + self.height, w_off : w_off + self.width, :])


class RandomTranslation(_ImageAugmentationLayer):
    """A preprocessing layer which randomly translates images during training.

    Args:
        height_factor: a float represented as fraction of value, or a tuple of size 2 representing lower and upper bound.
        width_factor: a float represented as fraction of value, or a tuple of size 2 representing lower and upper bound.
        fill_mode: Points outside the boundaries of the input are filled according to the given mode.
        interpolation: Interpolation mode.
        seed: Integer. Used to create a random seed.
        fill_value: a float represents the value to be filled outside the boundaries when `fill_mode="constant"`.
        data_format: string, either `"channels_last"` or `"channels_first"`.
    """

    get_shifted_bbox: TensorLike | None = None
    get_transformed_x_y: TensorLike | None = None

    def __init__(
        self,
        height_factor: float | tuple[float, float],
        width_factor: float | tuple[float, float],
        fill_mode: str = "reflect",
        interpolation: str = "bilinear",
        seed: int | None = None,
        fill_value: float = 0.0,
        data_format: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the RandomTranslation layer.

        Args:
            height_factor: Vertical translation factor or ``(lower, upper)`` bounds.
            width_factor: Horizontal translation factor or ``(lower, upper)`` bounds.
            fill_mode: Boundary fill mode. Defaults to ``"reflect"``.
            interpolation: Resampling interpolation mode. Defaults to ``"bilinear"``.
            seed: Optional random seed.
            fill_value: Constant fill value when ``fill_mode="constant"``.
            data_format: Channel ordering (``"channels_last"`` or ``"channels_first"``).
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.height_factor = height_factor
        self.width_factor = width_factor
        self.fill_mode = fill_mode
        self.interpolation = interpolation
        self.seed = seed
        self.fill_value = fill_value
        self.data_format = data_format

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Randomly translate ``inputs`` during training or return unchanged during inference.

        Args:
            inputs: Image tensor.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Translated image tensor of the same shape as ``inputs``.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not bool(training):
            return _wrap(inputs_t)
        rng = py_random.Random(self.seed if isinstance(self.seed, int) else 42)
        hf = (
            rng.uniform(float(self.height_factor[0]), float(self.height_factor[1]))
            if isinstance(self.height_factor, (tuple, list))
            else rng.uniform(-float(self.height_factor), float(self.height_factor))
        )
        wf = (
            rng.uniform(float(self.width_factor[0]), float(self.width_factor[1]))
            if isinstance(self.width_factor, (tuple, list))
            else rng.uniform(-float(self.width_factor), float(self.width_factor))
        )
        in_dims = parse_shape(inputs_t.shape)
        h_dim = (in_dims[-3] if len(in_dims) >= 3 else None) or 1
        w_dim = (in_dims[-2] if len(in_dims) >= 2 else None) or 1
        shift = int(round(hf * float(h_dim)))
        w_shift = int(round(wf * float(w_dim)))
        out = ops.roll(inputs_t, shift=(shift, w_shift), axis=(-3, -2))
        return _wrap(out)


class RandomZoom(_ImageAugmentationLayer):
    """A preprocessing layer which randomly zooms images during training.

    Args:
        height_factor: a float represented as fraction of value, or a tuple of size 2.
        width_factor: a float represented as fraction of value, or a tuple of size 2.
        fill_mode: Points outside the boundaries of the input are filled.
        interpolation: Interpolation mode.
        seed: Integer. Used to create a random seed.
        fill_value: a float represents the value to be filled outside the boundaries when `fill_mode="constant"`.
        data_format: string, either `"channels_last"` or `"channels_first"`.
    """

    get_clipped_bbox: TensorLike | None = None
    get_transformed_x_y: TensorLike | None = None

    def __init__(
        self,
        height_factor: float | tuple[float, float],
        width_factor: float | tuple[float, float] | None = None,
        fill_mode: str = "reflect",
        interpolation: str = "bilinear",
        seed: int | None = None,
        fill_value: float = 0.0,
        data_format: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the RandomZoom layer.

        Args:
            height_factor: Vertical zoom factor or ``(lower, upper)`` bounds.
            width_factor: Optional horizontal zoom factor or ``(lower, upper)`` bounds.
            fill_mode: Boundary fill mode. Defaults to ``"reflect"``.
            interpolation: Resampling interpolation mode. Defaults to ``"bilinear"``.
            seed: Optional random seed.
            fill_value: Constant fill value when ``fill_mode="constant"``.
            data_format: Channel ordering (``"channels_last"`` or ``"channels_first"``).
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.height_factor = height_factor
        self.width_factor = width_factor
        self.fill_mode = fill_mode
        self.interpolation = interpolation
        self.seed = seed
        self.fill_value = fill_value
        self.data_format = data_format

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Randomly zoom ``inputs`` during training or return unchanged during inference.

        Args:
            inputs: Image tensor.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Zoomed image tensor of the same shape as ``inputs``.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        in_dims = parse_shape(inputs_t.shape)
        if not bool(training) or len(in_dims) < 3:
            return _wrap(inputs_t)
        h = int(in_dims[-3] or 1)
        w = int(in_dims[-2] or 1)
        return Resizing(h, w, interpolation=self.interpolation)(inputs_t)


class HashedCrossing(Layer):
    """A preprocessing layer which crosses features using the "hashing trick"."""

    def __init__(
        self,
        num_bins: int | ConfigValue | TensorLike,
        output_mode: str | ConfigValue | TensorLike = "int",
        sparse: bool = False,
        name: str | None = None,
        dtype: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the `HashedCrossing` instance.

        Args:
            num_bins: Number of discretization or hashing bins.
            output_mode: Encoding format for layer outputs (e.g., `int`, `one_hot`, `multi_hot`, `tf_idf`).
            sparse: Whether to return a sparse tensor representation.
            name: Optional layer name.
            dtype: Optional output dtype string.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = sparse
        super().__init__(name=name, dtype=dtype, **kwargs)
        self.num_bins = _to_int(num_bins, 1)
        self.output_mode = _to_str(output_mode, "int")

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `HashedCrossing` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        seq_in: Sequence[NestedTensorLike] = (
            inputs if isinstance(inputs, (list, tuple)) else (inputs,)
        )
        tensors = [_as_eval_tensor(inp) for inp in seq_in]

        p_const = 31
        combined_hash = ops.cast(ops.zeros_like(tensors[0]), "int32")
        for i, t in enumerate(tensors):
            t_int = ops.cast(t, "int32")
            p_pow = ops.cast(_to_tensor(p_const**i), "int32")
            term = ops.multiply(t_int, p_pow)
            combined_hash = ops.add(combined_hash, term)

        res = ops.mod(ops.abs(combined_hash), ops.cast(_to_tensor(self.num_bins), "int32"))

        if self.output_mode == "one_hot":
            return _wrap(ops.one_hot(res, self.num_bins))

        return res


class Normalization(Layer):
    """A preprocessing layer that normalizes continuous features.

    This layer will shift and scale inputs into a distribution centered around
    0 with standard deviation 1. It accomplishes this by precomputing the mean
    and variance of the data, and calling `(input - mean) / sqrt(var)` at
    runtime.

    The mean and variance values for the layer must be either supplied on
    construction or learned via `adapt()`. `adapt()` will compute the mean and
    variance of the data and store them as the layer's weights. `adapt()` should
    be called before `fit()`, `evaluate()`, or `predict()`.

    Args:
        axis: Integer, tuple of integers, or None. The axis or axes that should
            have a separate mean and variance for each index in the shape.
            For example, if shape is `(None, 5)` and `axis=1`, the layer will
            track 5 separate mean and variance values for the last axis.
            If `axis` is set to `None`, the layer will normalize
            all elements in the input by a scalar mean and variance.
            When `-1`, the last axis of the input is assumed to be a
            feature dimension and is normalized per index.
            Note that in the specific case of batched scalar inputs where
            the only axis is the batch axis, the default will normalize
            each index in the batch separately.
            In this case, consider passing `axis=None`. Defaults to `-1`.
        mean: The mean value(s) to use during normalization. The passed value(s)
            will be broadcast to the shape of the kept axes above;
            if the value(s) cannot be broadcast, an error will be raised when
            this layer's `build()` method is called.
        variance: The variance value(s) to use during normalization. The passed
            value(s) will be broadcast to the shape of the kept axes above;
            if the value(s) cannot be broadcast, an error will be raised when
            this layer's `build()` method is called.
        invert: If `True`, this layer will apply the inverse transformation
            to its inputs: it would turn a normalized input back into its
            original form.

    Examples:
    Calculate a global mean and variance by analyzing the dataset in `adapt()`.

    >>> adapt_data = np.array([1., 2., 3., 4., 5.], dtype='float32')
    >>> input_data = np.array([1., 2., 3.], dtype='float32')
    >>> layer = keras.layers.Normalization(axis=None)
    >>> layer.adapt(adapt_data)
    >>> layer(input_data)
    array([-1.4142135, -0.70710677, 0.], dtype=float32)

    Calculate a mean and variance for each index on the last axis.

    >>> adapt_data = np.array([[0., 7., 4.],
    ...                        [2., 9., 6.],
    ...                        [0., 7., 4.],
    ...                        [2., 9., 6.]], dtype='float32')
    >>> input_data = np.array([[0., 7., 4.]], dtype='float32')
    >>> layer = keras.layers.Normalization(axis=-1)
    >>> layer.adapt(adapt_data)
    >>> layer(input_data)
    array([-1., -1., -1.], dtype=float32)

    Pass the mean and variance directly.

    >>> input_data = np.array([[1.], [2.], [3.]], dtype='float32')
    >>> layer = keras.layers.Normalization(mean=3., variance=2.)
    >>> layer(input_data)
    array([[-1.4142135 ],
           [-0.70710677],
           [ 0.        ]], dtype=float32)

    Use the layer to de-normalize inputs (after adapting the layer).

    >>> adapt_data = np.array([[0., 7., 4.],
    ...                        [2., 9., 6.],
    ...                        [0., 7., 4.],
    ...                        [2., 9., 6.]], dtype='float32')
    >>> input_data = np.array([[1., 2., 3.]], dtype='float32')
    >>> layer = keras.layers.Normalization(axis=-1, invert=True)
    >>> layer.adapt(adapt_data)
    >>> layer(input_data)
    array([2., 10., 8.], dtype=float32)

    """

    convert_weight: TensorLike | None = None
    finalize_state: TensorLike | None = None

    def __init__(
        self,
        axis: int | tuple[int, ...] | None = -1,
        mean: TensorLike | None = None,
        variance: TensorLike | None = None,
        invert: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Normalization preprocessing layer.

        Args:
            axis: Feature axis or axes to normalize independently.
            mean: Optional precomputed mean value(s).
            variance: Optional precomputed variance value(s).
            invert: If True, apply the inverse de-normalization transform.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.axis = axis
        self.mean_val = mean
        self.variance_val = variance
        self.invert = bool(invert)
        self.mean: EvaluatedTensor | None = None
        self.variance: EvaluatedTensor | None = None
        self.count: EvaluatedTensor | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Allocate ``mean``, ``variance``, and ``count`` state variables for ``input_shape``.

        Args:
            input_shape: Input tensor shape tuple.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        dim = parsed[self.axis] if isinstance(self.axis, int) and len(parsed) > 0 else 1
        shape: ShapeTuple = (dim,) if dim is not None else (1,)
        self.mean = (
            _to_tensor(self.mean_val)
            if self.mean_val is not None
            else self.add_weight(shape=shape, initializer="zeros", name="mean")
        )
        self.variance = (
            _to_tensor(self.variance_val)
            if self.variance_val is not None
            else self.add_weight(shape=shape, initializer="ones", name="variance")
        )
        self.count = self.add_weight(shape=(), initializer="zeros", name="count")
        self.built = True

    def adapt(self, data: TensorLike) -> None:
        """Compute and assign feature ``mean`` and ``variance`` from ``data``.

        Args:
            data: Input tensor or array of samples.
        """
        t = _as_eval_tensor(data)
        t_dims = parse_shape(t.shape)
        self.build(t_dims)
        reduce_axes = 0 if len(t_dims) > 1 and self.axis is not None else None
        self.mean = ops.mean(t, axis=reduce_axes)
        self.variance = ops.var(t, axis=reduce_axes)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of `Normalization` on `inputs`.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Additional positional arguments.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Computed result for `call`.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        mean = _to_tensor(self.mean)
        variance = _to_tensor(self.variance)
        if self.invert:
            out = ops.add(ops.multiply(inputs_t, ops.sqrt(variance)), mean)
        else:
            out = ops.multiply(
                ops.subtract(inputs_t, mean),
                ops.divide(_to_tensor(1.0), ops.sqrt(variance)),
            )
        return _wrap(out)


class ContrastLimitedAdaptiveHistogramEqualization(Layer):
    """Contrast Limited Adaptive Histogram Equalization (CLAHE) preprocessing layer."""

    def __init__(
        self,
        value_range: Sequence[float] | ConfigValue | TensorLike = (0, 255),
        clip_limit: float | tuple[float, float] | ConfigValue | TensorLike = 4.0,
        tile_grid_size: Sequence[int] | ConfigValue | TensorLike = (8, 8),
        data_format: str | ConfigValue | TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize ContrastLimitedAdaptiveHistogramEqualization.

        Args:
            value_range: Tuple of ``(min_val, max_val)`` pixel intensity range.
            clip_limit: Contrast limiting threshold.
            tile_grid_size: Grid size ``(rows, cols)`` for local histogram tiles.
            data_format: Image data format (``"channels_last"`` or ``"channels_first"``).
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.value_range = _to_float_pair(value_range)
        self.clip_limit = _factor_scalar(_to_factor_cfg(clip_limit, 4.0))
        self.tile_grid_size = _to_int_pair(tile_grid_size, (8, 8))
        self.data_format = _to_opt_str(data_format) or "channels_last"

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply Contrast-Limited Adaptive Histogram Equalization (CLAHE) to ``inputs``.

        Args:
            inputs: Input image tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: CLAHE-equalized image tensor clipped to ``self.value_range``.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        low, high = self.value_range[0], self.value_range[1]
        eq = _to_tensor(image.equalization(t))
        alpha = min(1.0, max(0.0, self.clip_limit / (self.clip_limit + 4.0)))
        blended = ops.add(ops.multiply(t, 1.0 - alpha), ops.multiply(eq, alpha))
        out = ops.clip(blended, low, high)
        return _wrap(out)

    def get_config(self) -> ConfigDict:
        """Return serializable layer configuration.

        Returns:
            ConfigDict: Configuration dictionary.
        """
        cfg = super().get_config()
        cfg.update(
            {
                "value_range": self.value_range,
                "clip_limit": self.clip_limit,
                "tile_grid_size": self.tile_grid_size,
                "data_format": self.data_format,
            }
        )
        return cfg


class RandomHeight(Layer):
    """A preprocessing layer which randomly varies image height during training."""

    def __init__(
        self,
        factor: float | tuple[float, float],
        interpolation: str = "bilinear",
        seed: int | None = None,
        data_format: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize RandomHeight layer.

        Args:
            factor: Lower and upper bound for height zoom factor.
            interpolation: Interpolation method string.
            seed: Optional random seed.
            data_format: Optional image data format.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.factor = factor
        self.interpolation = interpolation
        self.seed = seed
        self.data_format = data_format

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = True,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply random height scaling to ``inputs``.

        Args:
            inputs: Input image tensor.
            training: Whether in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Height-adjusted image tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        in_dims = parse_shape(t.shape)
        if not bool(training) or len(in_dims) < 3:
            return _wrap(t)
        rng = py_random.Random(self.seed if isinstance(self.seed, int) else 42)
        if isinstance(self.factor, (tuple, list)):
            low, high = float(self.factor[0]), float(self.factor[1])
        else:
            f = float(self.factor)
            low, high = -f, f
        scale = 1.0 + rng.uniform(low, high)
        h = int(in_dims[-3] or 1)
        w = int(in_dims[-2] or 1)
        new_h = max(1, int(round(h * scale)))
        return Resizing(new_h, w, interpolation=self.interpolation)(t)


class RandomWidth(Layer):
    """A preprocessing layer which randomly varies image width during training."""

    def __init__(
        self,
        factor: float | tuple[float, float],
        interpolation: str = "bilinear",
        seed: int | None = None,
        data_format: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize RandomWidth layer.

        Args:
            factor: Lower and upper bound for width zoom factor.
            interpolation: Interpolation method string.
            seed: Optional random seed.
            data_format: Optional image data format.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.factor = factor
        self.interpolation = interpolation
        self.seed = seed
        self.data_format = data_format

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = True,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply random width scaling to ``inputs``.

        Args:
            inputs: Input image tensor.
            training: Whether in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Width-adjusted image tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        in_dims = parse_shape(t.shape)
        if not bool(training) or len(in_dims) < 3:
            return _wrap(t)
        rng = py_random.Random(self.seed if isinstance(self.seed, int) else 42)
        if isinstance(self.factor, (tuple, list)):
            low, high = float(self.factor[0]), float(self.factor[1])
        else:
            f = float(self.factor)
            low, high = -f, f
        scale = 1.0 + rng.uniform(low, high)
        h = int(in_dims[-3] or 1)
        w = int(in_dims[-2] or 1)
        new_w = max(1, int(round(w * scale)))
        return Resizing(h, new_w, interpolation=self.interpolation)(t)


class Mosaic(_ImageAugmentationLayer):
    """Mosaic 2x2 grid image, label, and bounding-box data augmentation layer.

    For every image in a batch, ``Mosaic`` samples 3 partner images from the batch,
    arranges the 4 images in a 2x2 mosaic split at a randomly sampled center
    fraction ``(cx, cy)`` within ``offset``, mixes classification labels
    proportionally to quadrant areas, and clips/merges ``xyxy`` bounding boxes
    when present.
    """

    def __init__(
        self,
        offset: float | Sequence[float] = (0.25, 0.75),
        seed: int | ConfigValue | TensorLike | None = None,
        bounding_box_format: str | None = None,
        data_format: str | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ``Mosaic`` augmentation layer.

        Args:
            offset: Float in ``[0, 1]`` or ``(lower, upper)`` pair controlling mosaic center placement.
            seed: Optional integer random seed or SeedGenerator instance.
            bounding_box_format: Bounding box coordinate format (e.g. ``"xyxy"``); required when boxes are passed.
            data_format: Image channel layout ``"channels_last"`` or ``"channels_first"``.
            **kwargs: Base ``Layer`` keyword arguments.

        Raises:
            ValueError: If ``offset`` or ``data_format`` is out of range or invalid.
        """
        from zero_keras import config as zk_config

        if isinstance(offset, Sequence) and not isinstance(offset, (str, bytes)):
            if len(offset) != 2:
                raise ValueError(f"`offset` sequence must have length 2, got {offset!r}.")
            low_res = parse_unit_interval_float(offset[0])
            high_res = parse_unit_interval_float(offset[1])
            if (
                isinstance(low_res, Err)
                or isinstance(high_res, Err)
                or float(low_res.value) > float(high_res.value)
            ):
                raise ValueError(
                    f"`offset` bounds must satisfy 0.0 <= lower <= upper <= 1.0, got {offset!r}."
                )
            resolved_offset: tuple[float, float] = (float(low_res.value), float(high_res.value))
        else:
            scalar_val = offset if isinstance(offset, (int, float)) else -1.0
            hi_res = parse_unit_interval_float(scalar_val)
            if isinstance(hi_res, Err):
                raise ValueError(f"`offset` float must lie in [0.0, 1.0], got {offset!r}.")
            resolved_offset = (0.0, float(hi_res.value))

        resolved_fmt = (
            (zk_config.image_data_format() if data_format is None else data_format).lower().strip()
        )
        if resolved_fmt not in ("channels_last", "channels_first"):
            raise ValueError(f"Invalid `data_format`: {data_format!r}.")

        super().__init__(**kwargs)
        self.offset: tuple[float, float] = resolved_offset
        self.seed: int | None = _to_opt_int(seed)
        self.bounding_box_format: str | None = bounding_box_format
        self.data_format: str = resolved_fmt
        self._rng: py_random.Random = py_random.Random(self.seed if self.seed is not None else 42)

    def _assemble_mosaic_batch(
        self,
        images: EvaluatedTensor,
    ) -> tuple[EvaluatedTensor, list[tuple[int, int, int, int, int, int, int, int]]]:
        """Assemble 2x2 mosaic images across a 4-D batch tensor.

        Args:
            images: Concrete 4-D batch image tensor in ``self.data_format``.

        Returns:
            tuple[EvaluatedTensor, list[tuple[int, int, int, int, int, int, int, int]]]:
                ``(mosaic_images, recipes)`` where each recipe stores ``(b0, b1, b2, b3, cy, cx, H, W)``.
        """
        is_cf = self.data_format == "channels_first"
        img_cl = ops.transpose(images, (0, 2, 3, 1)) if is_cf else images
        shape_cl = parse_int_shape(img_cl.shape)
        batch_n, h_dim, w_dim, c_dim = shape_cl[0], shape_cl[1], shape_cl[2], shape_cl[3]

        low, high = self.offset
        mosaic_samples: list[EvaluatedTensor] = []
        recipes: list[tuple[int, int, int, int, int, int, int, int]] = []

        for b0 in range(batch_n):
            b1 = self._rng.randrange(batch_n)
            b2 = self._rng.randrange(batch_n)
            b3 = self._rng.randrange(batch_n)
            cx_f = self._rng.uniform(low, high)
            cy_f = self._rng.uniform(low, high)
            cy = min(max(int(round(cy_f * h_dim)), 0), h_dim)
            cx = min(max(int(round(cx_f * w_dim)), 0), w_dim)
            recipes.append((b0, b1, b2, b3, cy, cx, h_dim, w_dim))

            top_row = ops.concatenate(
                [
                    img_cl[b0 : b0 + 1, 0:cy, 0:cx, 0:c_dim],
                    img_cl[b1 : b1 + 1, 0:cy, cx:w_dim, 0:c_dim],
                ],
                axis=2,
            )
            bot_row = ops.concatenate(
                [
                    img_cl[b2 : b2 + 1, cy:h_dim, 0:cx, 0:c_dim],
                    img_cl[b3 : b3 + 1, cy:h_dim, cx:w_dim, 0:c_dim],
                ],
                axis=2,
            )
            mosaic_samples.append(ops.concatenate([top_row, bot_row], axis=1))

        out_cl = (
            mosaic_samples[0]
            if len(mosaic_samples) == 1
            else ops.concatenate(mosaic_samples, axis=0)
        )
        out_final = ops.transpose(out_cl, (0, 3, 1, 2)) if is_cf else out_cl
        return out_final, recipes

    def _mix_mosaic_labels(
        self,
        labels: EvaluatedTensor,
        recipes: list[tuple[int, int, int, int, int, int, int, int]],
    ) -> EvaluatedTensor:
        """Mix classification labels proportionally to the 4 mosaic quadrant areas.

        Args:
            labels: Ground-truth batch label tensor of shape ``(B, ...)``.
            recipes: Per-sample ``(b0, b1, b2, b3, cy, cx, H, W)`` mosaic recipes.

        Returns:
            EvaluatedTensor: Area-weighted mixed label tensor.
        """
        lbl_f = ops.cast(labels, "float32")
        mixed_rows: list[EvaluatedTensor] = []
        for b0, b1, b2, b3, cy, cx, h_dim, w_dim in recipes:
            area = float(max(h_dim * w_dim, 1))
            w0 = float(cy * cx) / area
            w1 = float(cy * (w_dim - cx)) / area
            w2 = float((h_dim - cy) * cx) / area
            w3 = float((h_dim - cy) * (w_dim - cx)) / area
            l0 = ops.take(lbl_f, [b0], axis=0)
            l1 = ops.take(lbl_f, [b1], axis=0)
            l2 = ops.take(lbl_f, [b2], axis=0)
            l3 = ops.take(lbl_f, [b3], axis=0)
            row = ops.add(
                ops.add(ops.multiply(l0, w0), ops.multiply(l1, w1)),
                ops.add(ops.multiply(l2, w2), ops.multiply(l3, w3)),
            )
            mixed_rows.append(row)
        return mixed_rows[0] if len(mixed_rows) == 1 else ops.concatenate(mixed_rows, axis=0)

    def _mix_bounding_boxes(
        self,
        bboxes: Mapping[str, TensorLike],
        recipes: list[tuple[int, int, int, int, int, int, int, int]],
    ) -> dict[str, TensorLike]:
        """Clip and merge ``xyxy`` bounding boxes across the 4 mosaic quadrants.

        Args:
            bboxes: Bounding box dictionary containing ``"boxes"`` and ``"classes"``.
            recipes: Per-sample ``(b0, b1, b2, b3, cy, cx, H, W)`` mosaic recipes.

        Returns:
            dict[str, TensorLike]: Merged bounding box dictionary.
        """
        boxes_t = ops.cast(_as_eval_tensor(bboxes["boxes"]), "float32")
        classes_t = _as_eval_tensor(bboxes["classes"])
        merged_boxes: list[EvaluatedTensor] = []
        merged_classes: list[EvaluatedTensor] = []

        for b0, b1, b2, b3, cy, cx, h_dim, w_dim in recipes:
            quads = (
                (b0, 0.0, 0.0, float(cx), float(cy)),
                (b1, float(cx), 0.0, float(w_dim), float(cy)),
                (b2, 0.0, float(cy), float(cx), float(h_dim)),
                (b3, float(cx), float(cy), float(w_dim), float(h_dim)),
            )
            sample_boxes: list[EvaluatedTensor] = []
            sample_classes: list[EvaluatedTensor] = []
            for idx_b, x_min, y_min, x_max, y_max in quads:
                qb = ops.take(boxes_t, [idx_b], axis=0)
                qc = ops.take(classes_t, [idx_b], axis=0)
                x1 = ops.clip(qb[..., 0:1], x_min, x_max)
                y1 = ops.clip(qb[..., 1:2], y_min, y_max)
                x2 = ops.clip(qb[..., 2:3], x_min, x_max)
                y2 = ops.clip(qb[..., 3:4], y_min, y_max)
                sample_boxes.append(ops.concatenate([x1, y1, x2, y2], axis=-1))
                sample_classes.append(qc)
            merged_boxes.append(ops.concatenate(sample_boxes, axis=1))
            merged_classes.append(ops.concatenate(sample_classes, axis=1))

        out_bb: dict[str, TensorLike] = dict(bboxes)
        out_bb["boxes"] = _wrap(
            merged_boxes[0] if len(merged_boxes) == 1 else ops.concatenate(merged_boxes, axis=0)
        )
        out_bb["classes"] = _wrap(
            merged_classes[0]
            if len(merged_classes) == 1
            else ops.concatenate(merged_classes, axis=0)
        )
        return out_bb

    def compute_output_shape(self, input_shape: NestedShapeLike) -> ShapeTuple:
        """Return the unchanged spatial output shape for ``Mosaic``.

        Args:
            input_shape: Input tensor shape specification.

        Returns:
            ShapeTuple: Output shape tuple matching ``input_shape``.
        """
        if isinstance(input_shape, (tuple, list)):
            dims: list[int | None] = [
                d if isinstance(d, int) and not isinstance(d, bool) else None for d in input_shape
            ]
            return tuple(dims)
        return ()

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = True,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply 2x2 Mosaic augmentation to ``inputs``.

        Args:
            inputs: Image tensor, ``(images, labels)`` tuple, or ``{"images": ..., "labels": ..., "bounding_boxes": ...}`` mapping.
            training: Whether the layer runs in training augmentation mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Augmented images, ``(images, labels)`` pair, or batch dictionary.

        Raises:
            ValueError: If ``"bounding_boxes"`` are passed without ``bounding_box_format``.
        """
        _ = args, kwargs
        is_train = bool(training)

        if isinstance(inputs, Mapping) and "images" in inputs:
            if "bounding_boxes" in inputs and self.bounding_box_format is None:
                raise ValueError(
                    "`bounding_box_format` must be specified when `bounding_boxes` are passed to `Mosaic`."
                )
            images = _as_eval_tensor(inputs["images"])
            out_dict = _BatchDict(dict(inputs))
            if (
                not is_train
                or (isinstance(images, KerasTensor) and images.is_keras_symbolic)
                or len(parse_shape(images.shape)) != 4
            ):
                out_dict["images"] = _wrap(images)
                return out_dict
            mixed_img, recipes = self._assemble_mosaic_batch(images)
            out_dict["images"] = _wrap(mixed_img)
            if "labels" in inputs:
                labels = _as_eval_tensor(inputs["labels"])
                out_dict["labels"] = _wrap(self._mix_mosaic_labels(labels, recipes))
            raw_bb = inputs.get("bounding_boxes")
            if isinstance(raw_bb, _BatchDict):
                out_dict["bounding_boxes"] = _BatchDict(self._mix_bounding_boxes(raw_bb, recipes))
            return out_dict

        if isinstance(inputs, tuple) and len(inputs) == 2:
            images = _as_eval_tensor(inputs[0])
            labels = _as_eval_tensor(inputs[1])
            if (
                not is_train
                or (isinstance(images, KerasTensor) and images.is_keras_symbolic)
                or len(parse_shape(images.shape)) != 4
            ):
                return (_wrap(images), _wrap(labels))
            mixed_img, recipes = self._assemble_mosaic_batch(images)
            return (_wrap(mixed_img), _wrap(self._mix_mosaic_labels(labels, recipes)))

        images_only = _as_eval_tensor(inputs)
        img_shape = parse_shape(images_only.shape)
        if (
            not is_train
            or (isinstance(images_only, KerasTensor) and images_only.is_keras_symbolic)
            or len(img_shape) not in (3, 4)
        ):
            return _wrap(images_only)
        unbatched = len(img_shape) == 3
        batched = ops.expand_dims(images_only, axis=0) if unbatched else images_only
        mixed_only, _ = self._assemble_mosaic_batch(batched)
        final_img = ops.squeeze(mixed_only, axis=0) if unbatched else mixed_only
        return _wrap(final_img)

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``Mosaic``.

        Returns:
            ConfigDict: Layer configuration dictionary.
        """
        config = super().get_config()
        config.update(
            {
                "offset": self.offset,
                "seed": self.seed,
                "bounding_box_format": self.bounding_box_format,
                "data_format": self.data_format,
            }
        )
        return config
