"""ImageNet preprocessing, prediction decoding, and input shape utilities."""

from __future__ import annotations

from collections.abc import Sequence
import json
import warnings

from zero_keras import activations, backend, ops
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ActivationSpec,
    EvaluatedTensor,
    ShapeCarrierProtocol,
    ShapeTuple,
    TensorLike,
    parse_int_shape,
    parse_shape,
)
from zero_keras.utils import generic_utils

CLASS_INDEX: dict[str, list[str]] | None = None
CLASS_INDEX_PATH = (
    "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
)


PREPROCESS_INPUT_DOC = """
  Preprocesses a tensor encoding a batch of images.

  Usage example with `applications.MobileNet`:

  ```python
  i = keras.layers.Input([None, None, 3], dtype="uint8")
  x = ops.cast(i, "float32")
  x = keras.applications.mobilenet.preprocess_input(x)
  core = keras.applications.MobileNet()
  x = core(x)
  model = keras.Model(inputs=[i], outputs=[x])
  result = model(image)
  ```

  Args:
        x: A backend-native tensor,
            3D or 4D with 3 color
            channels, with values in the range [0, 255].
        data_format: Optional data format of the image tensor. None, means
        the global setting `keras.backend.image_data_format()` is used
        (unless you changed it, it uses "channels_last").{mode}
        Defaults to `None`.

  Returns:
      Preprocessed tensor with type `float32`.
      {ret}

  Raises:
      {error}
  """

PREPROCESS_INPUT_MODE_DOC = """
    mode: One of "caffe", "tf" or "torch".
      - caffe: will convert the images from RGB to BGR,
          then will zero-center each color channel with
          respect to the ImageNet dataset,
          without scaling.
      - tf: will scale pixels between -1 and 1,
          sample-wise.
      - torch: will scale pixels between 0 and 1 and then
          will normalize each channel with respect to the
          ImageNet dataset.
      Defaults to `"caffe"`.
  """

PREPROCESS_INPUT_DEFAULT_ERROR_DOC = """
    ValueError: In case of unknown `mode` or `data_format` argument."""

PREPROCESS_INPUT_ERROR_DOC = """
    ValueError: In case of unknown `data_format` argument."""

PREPROCESS_INPUT_RET_DOC_TF = """
      The inputs pixel values are scaled between -1 and 1, sample-wise."""

PREPROCESS_INPUT_RET_DOC_TORCH = """
      The input pixels values are scaled between 0 and 1 and each channel is
      normalized with respect to the ImageNet dataset."""

PREPROCESS_INPUT_RET_DOC_CAFFE = """
      The images are converted from RGB to BGR, then each color channel is
      zero-centered with respect to the ImageNet dataset, without scaling."""


def preprocess_input(
    x: TensorLike, data_format: str | None = None, mode: str = "caffe"
) -> EvaluatedTensor:
    """Preprocesses a tensor encoding a batch of images.

    Args:
        x: Input 3D or 4D image tensor with values in ``[0, 255]``.
        data_format: Optional image data format (``"channels_first"`` or ``"channels_last"``).
        mode: Normalization mode (``"caffe"``, ``"tf"``, or ``"torch"``).

    Returns:
        EvaluatedTensor: Preprocessed float32 image tensor.

    Raises:
        ValueError: If ``mode`` or ``data_format`` is unsupported.
    """
    if mode not in {"caffe", "tf", "torch"}:
        raise ValueError(
            f"Expected mode to be one of `caffe`, `tf` or `torch`. Received: mode={mode}"
        )

    if data_format is None:
        resolved_format = backend.image_data_format()
    elif data_format not in {"channels_first", "channels_last"}:
        raise ValueError(
            "Expected data_format to be one of `channels_first` or "
            f"`channels_last`. Received: data_format={data_format}"
        )
    else:
        resolved_format = data_format

    return _preprocess_tensor_input(x, data_format=resolved_format, mode=mode)


def decode_predictions(preds: TensorLike, top: int = 5) -> list[list[tuple[str, str, float]]]:
    """Decodes the prediction of an ImageNet model.

    Args:
        preds: Array or tensor encoding a 2D batch of 1000-class predictions.
        top: Integer, how many top-guesses to return. Defaults to ``5``.

    Returns:
        list[list[tuple[str, str, float]]]: A list of lists of top class prediction
            tuples ``(class_name, class_description, score)``, one list per sample.

    Raises:
        ValueError: In case of invalid shape of the ``preds`` array (must be 2D ``(N, 1000)``).
    """
    global CLASS_INDEX

    preds_t = as_eager_tensor(preds)
    preds_shape = parse_int_shape(preds_t.shape)
    if len(preds_shape) != 2 or preds_shape[1] != 1000:
        raise ValueError(
            "`decode_predictions` expects "
            "a batch of predictions "
            "(i.e. a 2D array of shape (samples, 1000)). "
            f"Received array with shape: {preds_t.shape}"
        )
    if CLASS_INDEX is None:
        fpath = generic_utils.get_file(
            "imagenet_class_index.json",
            CLASS_INDEX_PATH,
            cache_subdir="models",
            file_hash="c2c37ea517e94d9795004a39431a14cb",
        )
        with open(fpath, encoding="utf-8") as f:
            raw_idx = json.load(f)
            CLASS_INDEX = {str(k): [str(item) for item in v] for k, v in raw_idx.items()}
    k = max(0, min(int(top), preds_shape[1]))
    sorted_idx = as_eager_tensor(ops.argsort(ops.negative(preds_t), axis=-1))
    results: list[list[tuple[str, str, float]]] = []
    for row_idx in range(preds_shape[0]):
        row_t = as_eager_tensor(preds_t[row_idx])
        idx_row = as_eager_tensor(sorted_idx[row_idx])
        result: list[tuple[str, str, float]] = []
        for rank_idx in range(k):
            cls_i = int(float(as_eager_tensor(idx_row[rank_idx])))
            score = float(as_eager_tensor(row_t[cls_i]))
            entry = CLASS_INDEX[str(cls_i)]
            result.append((entry[0], entry[1], score))
        results.append(result)
    return results


def _preprocess_tensor_input(x: TensorLike, data_format: str, mode: str) -> EvaluatedTensor:
    """Preprocesses a tensor encoding a batch of images.

    Args:
        x: Input tensor, 3D or 4D.
        data_format: Data format of the image tensor.
        mode: One of ``"caffe"``, ``"tf"``, or ``"torch"``.

    Returns:
        EvaluatedTensor: Preprocessed tensor.
    """
    xt: EvaluatedTensor = ops.cast(x, backend.floatx())
    x_shape = parse_shape(xt.shape)
    ndim = len(x_shape)

    std: list[float] | None
    if mode == "tf":
        xt = ops.divide(xt, 127.5)
        xt = ops.subtract(xt, 1.0)
        return xt
    if mode == "torch":
        xt = ops.divide(xt, 255.0)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        if data_format == "channels_first":
            if len(x_shape) == 3:
                xt = ops.stack([xt[i, ...] for i in (2, 1, 0)], axis=0)
            else:
                xt = ops.stack([xt[:, i, :] for i in (2, 1, 0)], axis=1)
        else:
            xt = ops.stack([xt[..., i] for i in (2, 1, 0)], axis=-1)
        mean = [103.939, 116.779, 123.68]
        std = None

    mean_tensor: EvaluatedTensor = ops.convert_to_tensor([-m for m in mean], dtype=xt.dtype)

    if data_format == "channels_first":
        if len(parse_shape(xt.shape)) == 3:
            mean_tensor = ops.reshape(mean_tensor, (3, 1, 1))
        else:
            mean_tensor = ops.reshape(mean_tensor, (1, 3) + (1,) * (ndim - 2))
    else:
        mean_tensor = ops.reshape(mean_tensor, (1,) * (ndim - 1) + (3,))
    xt = ops.add(xt, mean_tensor)
    if std is not None:
        std_tensor: EvaluatedTensor = ops.convert_to_tensor(std, dtype=xt.dtype)
        if data_format == "channels_first":
            std_tensor = ops.reshape(std_tensor, (-1, 1, 1))
        xt = ops.divide(xt, std_tensor)
    return xt


def obtain_input_shape(
    input_shape: Sequence[int | None] | None,
    default_size: int,
    min_size: int,
    data_format: str,
    require_flatten: bool,
    weights: str | None = None,
) -> ShapeTuple:
    """Internal utility to compute/validate a model's input shape.

    Args:
        input_shape: Either ``None`` (returns default network input shape) or a
            user-provided shape sequence to be validated.
        default_size: Default input width/height for the model.
        min_size: Minimum input width/height accepted by the model.
        data_format: Image data format to use.
        require_flatten: Whether the model is linked to a classifier via ``Flatten``.
        weights: One of ``None`` (random initialization) or ``"imagenet"`` (or file path).

    Returns:
        ShapeTuple: Validated 3-tuple shape (may include ``None`` entries).

    Raises:
        ValueError: In case of invalid argument values.
    """
    norm_in: ShapeTuple | None = tuple(input_shape) if input_shape is not None else None
    default_shape: ShapeTuple
    if weights != "imagenet" and norm_in is not None and len(norm_in) == 3:
        if data_format == "channels_first":
            if norm_in[0] not in {1, 3}:
                warnings.warn(
                    "This model usually expects 1 or 3 input channels. "
                    "However, it was passed an input_shape "
                    f"with {norm_in[0]} input channels.",
                    stacklevel=2,
                )
            default_shape = (
                norm_in[0],
                default_size,
                default_size,
            )
        else:
            if norm_in[-1] not in {1, 3}:
                warnings.warn(
                    "This model usually expects 1 or 3 input channels. "
                    "However, it was passed an input_shape "
                    f"with {norm_in[-1]} input channels.",
                    stacklevel=2,
                )
            default_shape = (
                default_size,
                default_size,
                norm_in[-1],
            )
    else:
        if data_format == "channels_first":
            default_shape = (3, default_size, default_size)
        else:
            default_shape = (default_size, default_size, 3)
    if weights == "imagenet" and require_flatten:
        if norm_in is not None:
            if norm_in != default_shape:
                raise ValueError(
                    "When setting `include_top=True` "
                    "and loading `imagenet` weights, "
                    f"`input_shape` should be {default_shape}.  "
                    f"Received: input_shape={input_shape}"
                )
        return default_shape
    resolved_shape: ShapeTuple
    if norm_in is not None and len(norm_in) > 0:
        if data_format == "channels_first":
            if len(norm_in) != 3:
                raise ValueError("`input_shape` must be a tuple of three integers.")
            if norm_in[0] != 3 and weights == "imagenet":
                raise ValueError(
                    f"The input must have 3 channels; Received `input_shape={input_shape}`"
                )
            if (norm_in[1] is not None and norm_in[1] < min_size) or (
                norm_in[2] is not None and norm_in[2] < min_size
            ):
                raise ValueError(
                    f"Input size must be at least {min_size}"
                    f"x{min_size}; Received: "
                    f"input_shape={input_shape}"
                )
        else:
            if len(norm_in) != 3:
                raise ValueError("`input_shape` must be a tuple of three integers.")
            if norm_in[-1] != 3 and weights == "imagenet":
                raise ValueError(
                    f"The input must have 3 channels; Received `input_shape={input_shape}`"
                )
            if (norm_in[0] is not None and norm_in[0] < min_size) or (
                norm_in[1] is not None and norm_in[1] < min_size
            ):
                raise ValueError(
                    "Input size must be at least "
                    f"{min_size}x{min_size}; Received: "
                    f"input_shape={input_shape}"
                )
        resolved_shape = norm_in
    else:
        if require_flatten:
            resolved_shape = default_shape
        else:
            if data_format == "channels_first":
                resolved_shape = (3, None, None)
            else:
                resolved_shape = (None, None, 3)
    if require_flatten and None in resolved_shape:
        raise ValueError(
            "If `include_top` is True, "
            "you should specify a static `input_shape`. "
            f"Received: input_shape={resolved_shape}"
        )
    return resolved_shape


def correct_pad(
    inputs: TensorLike, kernel_size: int | Sequence[int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Returns a tuple for zero-padding for 2D convolution with downsampling.

    Args:
        inputs: Input tensor.
        kernel_size: An integer or tuple/list of 2 integers.

    Returns:
        tuple[tuple[int, int], tuple[int, int]]: Asymmetric 2D zero-padding specification.
    """
    img_dim = 2 if backend.image_data_format() == "channels_first" else 1
    in_shape = (
        parse_shape(inputs.shape)
        if isinstance(inputs, ShapeCarrierProtocol)
        else (None, None, None, None)
    )
    input_size = in_shape[img_dim : (img_dim + 2)]
    k_pair: tuple[int, int] = (
        (kernel_size, kernel_size)
        if isinstance(kernel_size, int)
        else (int(kernel_size[0]), int(kernel_size[1]))
    )
    s0 = input_size[0] if len(input_size) > 0 else None
    s1 = input_size[1] if len(input_size) > 1 else None
    if s0 is None or s1 is None:
        adjust = (1, 1)
    else:
        adjust = (1 - s0 % 2, 1 - s1 % 2)
    correct = (k_pair[0] // 2, k_pair[1] // 2)
    return (
        (correct[0] - adjust[0], correct[0]),
        (correct[1] - adjust[1], correct[1]),
    )


def validate_activation(classifier_activation: ActivationSpec, weights: str | None) -> None:
    """Validates that the ``classifier_activation`` is compatible with ``weights``.

    Args:
        classifier_activation: String name or callable activation function.
        weights: Pretrained weights identifier or ``None``.

    Raises:
        ValueError: If an activation other than ``None`` or ``"softmax"`` is used with
            pretrained weights.
    """
    if weights is None:
        return

    resolved_act = activations.get(classifier_activation)
    if resolved_act not in {
        activations.get("softmax"),
        activations.get(None),
    }:
        raise ValueError(
            "Only `None` and `softmax` activations are allowed "
            "for the `classifier_activation` argument when using "
            "pretrained weights, with `include_top=True`; Received: "
            f"classifier_activation={resolved_act}"
        )
