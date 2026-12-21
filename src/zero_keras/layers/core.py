"""Core layers (`Dense`, `Activation`, `Dropout`, `Flatten`, `Reshape`, `Permute`, `RepeatVector`, `Lambda`, `Masking`) for zero_keras."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math

from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_types import Err, parse_non_negative_float

from zero_keras import ops
from zero_keras.activations import ActivationCallable, _to_tensor, _wrap, linear
from zero_keras.activations import get as get_activation
from zero_keras.core_layers import (
    DTypePolicy,
    KerasTensor,
    Layer as BaseLayer,
    NestedShapeLike,
    NestedTensorLike,
)
from zero_keras.types import (
    ActivationSpec,
    ConfigDict,
    ConfigValue,
    ConstraintSpec,
    DataFormatSpec,
    EvaluatedTensor,
    InitializerSpec,
    RegularizerSpec,
    ShapeCarrierProtocol,
    ShapeTuple,
    SupportsCall,
    SupportsGetConfig,
    TensorLike,
    parse_int_shape,
    parse_shape,
)


def _as_eval_tensor(inputs: NestedTensorLike) -> EvaluatedTensor:
    """Convert ``NestedTensorLike`` input into an ``EvaluatedTensor``.

    Args:
        inputs: Input tensor passed to a core layer.

    Returns:
        EvaluatedTensor: Converted backend or symbolic tensor.
    """
    return _to_tensor(None if isinstance(inputs, Mapping) else inputs)


def _narrow_tensor_input(inputs: NestedTensorLike) -> TensorLike:
    """Narrow ``NestedTensorLike`` input to a ``TensorLike`` value.

    Args:
        inputs: Input tensor or nested structure.

    Returns:
        TensorLike: Narrowed tensor value.
    """
    return 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs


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


def _resolve_activation(spec: ActivationSpec) -> ActivationCallable | None:
    """Resolve an ``ActivationSpec`` into a callable activation function.

    Args:
        spec: Activation identifier string, callable, or ``None``.

    Returns:
        ActivationCallable | None: Resolved callable activation.
    """
    resolved = get_activation(spec)
    return resolved if callable(resolved) else linear


class Layer(BaseLayer):
    """This is the class from which all layers inherit.

    A layer is a callable object that takes as input one or more tensors and
    that outputs one or more tensors. It involves *computation*, defined
    in the `call()` method, and a *state* (weight variables). State can be
    created:

    * in `__init__()`, for instance via `self.add_weight()`;
    * in the optional `build()` method, which is invoked by the first
      `__call__()` to the layer, and supplies the shape(s) of the input(s),
      which may not have been known at initialization time.

    Layers are recursively composable: If you assign a Layer instance as an
    attribute of another Layer, the outer layer will start tracking the weights
    created by the inner layer. Nested layers should be instantiated in the
    `__init__()` method or `build()` method.

    Users will just instantiate a layer and then treat it as a callable.

    Args:
        trainable: Boolean, whether the layer's variables should be trainable.
        name: String name of the layer.
        dtype: The dtype of the layer's computations and weights. Can also be a
            `keras.DTypePolicy`, which allows the computation and weight dtype
            to differ. Defaults to `None`. `None` means to use
            `keras.config.dtype_policy()`, which is a `float32` policy unless
            set to different value (via `keras.config.set_dtype_policy()`).

    Attributes:
        name: The name of the layer (string).
        dtype: Dtype of the layer's weights. Alias of `layer.variable_dtype`.
        variable_dtype: Dtype of the layer's weights.
        compute_dtype: The dtype of the layer's computations.
            Layers automatically cast inputs to this dtype, which causes
            the computations and output to also be in this dtype.
            When mixed precision is used with a
            `keras.DTypePolicy`, this will be different
            than `variable_dtype`.
        trainable_weights: List of variables to be included in backprop.
        non_trainable_weights: List of variables that should not be
            included in backprop.
        weights: The concatenation of the lists trainable_weights and
            non_trainable_weights (in this order).
        trainable: Whether the layer should be trained (boolean), i.e.
            whether its potentially-trainable weights should be returned
            as part of `layer.trainable_weights`.
        input_spec: Optional (list of) `InputSpec` object(s) specifying the
            constraints on inputs that can be accepted by the layer.

    We recommend that descendants of `Layer` implement the following methods:

    * `__init__()`: Defines custom layer attributes, and creates layer weights
        that do not depend on input shapes, using `add_weight()`,
        or other state.
    * `build(self, input_shape)`: This method can be used to create weights that
        depend on the shape(s) of the input(s), using `add_weight()`, or other
        state. `__call__()` will automatically build the layer
        (if it has not been built yet) by calling `build()`.
    * `call(self, *args, **kwargs)`: Called in `__call__` after making
        sure `build()` has been called. `call()` performs the logic of applying
        the layer to the input arguments.
        Two reserved keyword arguments you can optionally use in `call()` are:
            1. `training` (boolean, whether the call is in inference mode or
                training mode).
            2. `mask` (boolean tensor encoding masked timesteps in the input,
                used e.g. in RNN layers).
        A typical signature for this method is `call(self, inputs)`, and user
        could optionally add `training` and `mask` if the layer need them.
    * `get_config(self)`: Returns a dictionary containing the configuration
        used to initialize this layer. If the keys differ from the arguments
        in `__init__()`, then override `from_config(self)` as well.
        This method is used when saving
        the layer or a model that contains this layer.

    Examples:
    Here's a basic example: a layer with two variables, `w` and `b`,
    that returns `y = w . x + b`.
    It shows how to implement `build()` and `call()`.
    Variables set as attributes of a layer are tracked as weights
    of the layers (in `layer.weights`).

    ```python
    class SimpleDense(Layer):
        def __init__(self, units=32):
            super().__init__()
            self.units = units

        # Create the state of the layer (weights)

    def build(self, input_shape):
            self.kernel = self.add_weight(
                shape=(input_shape[-1], self.units),
                initializer="glorot_uniform",
                trainable=True,
                name="kernel",
            )
            self.bias = self.add_weight(
                shape=(self.units,),
                initializer="zeros",
                trainable=True,
                name="bias",
            )

        # Defines the computation

    def call(self, inputs):
            return ops.matmul(inputs, self.kernel) + self.bias

    # Instantiates the layer.
    linear_layer = SimpleDense(4)

    # This will also call `build(input_shape)` and create the weights.
    y = linear_layer(ops.ones((2, 2)))
    assert len(linear_layer.weights) == 2

    # These weights are trainable, so they're listed in `trainable_weights`:
    assert len(linear_layer.trainable_weights) == 2
    ```

    Besides trainable weights, updated via backpropagation during training,
    layers can also have non-trainable weights. These weights are meant to
    be updated manually during `call()`. Here's a example layer that computes
    the running sum of its inputs:

    ```python
    class ComputeSum(Layer):

      def __init__(self, input_dim):
          super().__init__()
          # Create a non-trainable weight.
          self.total = self.add_weight(
            shape=(),
            initializer="zeros",
            trainable=False,
            name="total",
          )


    def call(self, inputs):
          self.total.assign(self.total + ops.sum(inputs))
          return self.total

    my_sum = ComputeSum(2)
    x = ops.ones((2, 2))
    y = my_sum(x)

    assert my_sum.weights == [my_sum.total]
    assert my_sum.non_trainable_weights == [my_sum.total]
    assert my_sum.trainable_weights == []
    ```

    """

    def __init__(self, **kwargs: ConfigValue | TensorLike | DTypePolicy) -> None:
        """Initialize the base Layer wrapper.

        Args:
            **kwargs: Base layer configuration keyword arguments.
        """
        super().__init__(**kwargs)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Return the first positional input tensor unchanged.

        Args:
            inputs: Primary input tensor or nested structure.
            *args: Positional input tensors.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: First positional argument or zero fallback tensor.
        """
        return super().call(inputs, *args, **kwargs)


class Dense(Layer):
    """Just your regular densely-connected NN layer.

    `Dense` implements the operation:
    `output = activation(dot(input, kernel) + bias)`
    where `activation` is the element-wise activation function
    passed as the `activation` argument, `kernel` is a weights matrix
    created by the layer, and `bias` is a bias vector created by the layer
    (only applicable if `use_bias` is `True`).

    Note: If the input to the layer has a rank greater than 2, `Dense`
    computes the dot product between the `inputs` and the `kernel` along the
    last axis of the `inputs` and axis 0 of the `kernel` (using `tf.tensordot`).
    For example, if input has dimensions `(batch_size, d0, d1)`, then we create
    a `kernel` with shape `(d1, units)`, and the `kernel` operates along axis 2
    of the `input`, on every sub-tensor of shape `(1, 1, d1)` (there are
    `batch_size * d0` such sub-tensors). The output in this case will have
    shape `(batch_size, d0, units)`.

    Args:
        units: Positive integer, dimensionality of the output space.
        activation: Activation function to use.
            If you don't specify anything, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        use_bias: Boolean, whether the layer uses a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix.
        bias_initializer: Initializer for the bias vector.
        kernel_regularizer: Regularizer function applied to
            the `kernel` weights matrix.
        bias_regularizer: Regularizer function applied to the bias vector.
        activity_regularizer: Regularizer function applied to
            the output of the layer (its "activation").
        kernel_constraint: Constraint function applied to
            the `kernel` weights matrix.
        bias_constraint: Constraint function applied to the bias vector.
        lora_rank: Optional integer. If set, the layer's forward pass
            will implement LoRA (Low-Rank Adaptation)
            with the provided rank. LoRA sets the layer's kernel
            to non-trainable and replaces it with a delta over the
            original kernel, obtained via multiplying two lower-rank
            trainable matrices. This can be useful to reduce the
            computation cost of fine-tuning large dense layers.
            You can also enable LoRA on an existing
            `Dense` layer by calling `layer.enable_lora(rank)`.
        lora_alpha: Optional integer. If set, this parameter scales the
            low-rank adaptation delta (computed as the product of two lower-rank
            trainable matrices) during the forward pass. The delta is scaled by
            `lora_alpha / lora_rank`, allowing you to fine-tune the strength of
            the LoRA adjustment independently of `lora_rank`.

    Input shape:
        N-D tensor with shape: `(batch_size, ..., input_dim)`.
        The most common situation would be
        a 2D input with shape `(batch_size, input_dim)`.

    Output shape:
        N-D tensor with shape: `(batch_size, ..., units)`.
        For instance, for a 2D input with shape `(batch_size, input_dim)`,
        the output would have shape `(batch_size, units)`.

    """

    kernel: TensorLike | None = None
    bias: TensorLike | None = None

    def __init__(
        self,
        units: int,
        activation: ActivationSpec = None,
        use_bias: bool = True,
        kernel_initializer: InitializerSpec | TensorLike = "glorot_uniform",
        bias_initializer: InitializerSpec | TensorLike = "zeros",
        kernel_regularizer: TensorLike | None = None,
        bias_regularizer: TensorLike | None = None,
        activity_regularizer: TensorLike | None = None,
        kernel_constraint: TensorLike | None = None,
        bias_constraint: TensorLike | None = None,
        lora_rank: int | None = None,
        lora_alpha: float | None = None,
        quantization_config: TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Dense layer.

        Args:
            units: Dimensionality of the output space.
            activation: Activation function or identifier string.
            use_bias: Whether the layer uses an additive bias vector.
            kernel_initializer: Initializer for the ``kernel`` weight matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            kernel_regularizer: Optional regularizer for ``kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            activity_regularizer: Optional regularizer for output activity.
            kernel_constraint: Optional constraint for ``kernel``.
            bias_constraint: Optional constraint for ``bias``.
            lora_rank: Optional Low-Rank Adaptation rank.
            lora_alpha: Optional Low-Rank Adaptation scaling factor.
            quantization_config: Optional quantization configuration.
            **kwargs: Additional base layer keyword arguments.
        """
        _ = (
            kernel_regularizer,
            bias_regularizer,
            activity_regularizer,
            kernel_constraint,
            bias_constraint,
            quantization_config,
        )
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation: ActivationCallable | None = _resolve_activation(activation)
        self.use_bias = bool(use_bias)
        self.kernel_initializer: InitializerSpec | TensorLike = kernel_initializer
        self.bias_initializer: InitializerSpec | TensorLike = bias_initializer
        self.kernel: TensorLike | None = None
        self.bias: TensorLike | None = None
        self.lora_rank: int | None = int(lora_rank) if lora_rank is not None else None
        self.lora_alpha: float | None = float(lora_alpha) if lora_alpha is not None else None
        self.lora_enabled: bool = self.lora_rank is not None
        self.lora_kernel_a: TensorLike | None = None
        self.lora_kernel_b: TensorLike | None = None

    def enable_lora(self, rank: int, lora_alpha: float | None = None) -> None:
        """Enable Low-Rank Adaptation (LoRA) on the Dense kernel.

        Args:
            rank: LoRA rank dimension.
            lora_alpha: Optional scaling factor; defaults to ``rank``.
        """
        self.lora_rank = int(rank)
        self.lora_alpha = float(lora_alpha) if lora_alpha is not None else float(rank)
        self.lora_enabled = True
        if self.built:
            k_shape = (
                parse_shape(self.kernel.shape)
                if isinstance(self.kernel, ShapeCarrierProtocol)
                else ()
            )
            in_dim = k_shape[0] if k_shape else None
            self.lora_kernel_a = self.add_weight(
                name="lora_kernel_a",
                shape=(in_dim, self.lora_rank),
                initializer="he_uniform",
                trainable=True,
            )
            self.lora_kernel_b = self.add_weight(
                name="lora_kernel_b",
                shape=(self.lora_rank, self.units),
                initializer="zeros",
                trainable=True,
            )

    def compute_output_shape(self, input_shape: NestedShapeLike) -> ShapeTuple:
        """Compute the output shape given ``input_shape``.

        Args:
            input_shape: Input shape tuple.

        Returns:
            ShapeTuple: Output shape tuple with trailing dimension ``units``.
        """
        parsed = _parse_nested_shape(input_shape)
        return parsed[:-1] + (self.units,)

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration of the Dense layer.

        Returns:
            ConfigDict: Configuration dictionary.
        """
        from zero_keras.activations import serialize as serialize_activation

        config = super().get_config()
        config.update(
            {
                "units": self.units,
                "activation": serialize_activation(self.activation),
                "use_bias": self.use_bias,
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
            }
        )
        return config

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create the kernel, optional bias, and optional LoRA weights.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        in_dim = parsed[-1] if parsed else None
        if self.kernel is None:
            self.kernel = self.add_weight(
                name="kernel",
                shape=(in_dim, self.units),
                initializer=self.kernel_initializer,
                trainable=True,
            )
        if self.use_bias and self.bias is None:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.units,),
                initializer=self.bias_initializer,
                trainable=True,
            )
        self.built = True
        if self.lora_rank is not None:
            self.enable_lora(self.lora_rank, self.lora_alpha)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply the dense linear transformation and activation to ``inputs``.

        Args:
            inputs: Input tensor of shape ``(..., input_dim)``.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Transformed output tensor of shape ``(..., units)``.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not self.built:
            self.build(parse_shape(inputs_t.shape))

        kernel = _to_tensor(self.kernel)
        if self.lora_enabled and self.lora_kernel_a is not None and self.lora_kernel_b is not None:
            rank = float(self.lora_rank or 1)
            alpha = self.lora_alpha if self.lora_alpha is not None else rank
            delta = ops.matmul(_to_tensor(self.lora_kernel_a), _to_tensor(self.lora_kernel_b)) * (
                alpha / rank
            )
            kernel = ops.add(kernel, delta)

        out = ops.matmul(inputs_t, kernel)
        if self.use_bias:
            out = ops.add(out, _to_tensor(self.bias))

        if self.activation is not None:
            out = _to_tensor(self.activation(out))
        return _wrap(out)


class Dropout(Layer):
    """Applies dropout to the input.

    The `Dropout` layer randomly sets input units to 0 with a frequency of
    `rate` at each step during training time, which helps prevent overfitting.
    Inputs not set to 0 are scaled up by `1 / (1 - rate)` such that the sum over
    all inputs is unchanged.

    Note that the `Dropout` layer only applies when `training` is set to `True`
    in `call()`, such that no values are dropped during inference.
    When using `model.fit`, `training` will be appropriately set to `True`
    automatically. In other contexts, you can set the argument explicitly
    to `True` when calling the layer.

    (This is in contrast to setting `trainable=False` for a `Dropout` layer.
    `trainable` does not affect the layer's behavior, as `Dropout` does
    not have any variables/weights that can be frozen during training.)

    Args:
        rate: Float between 0 and 1. Fraction of the input units to drop.
        noise_shape: 1D integer tensor representing the shape of the
            binary dropout mask that will be multiplied with the input.
            For instance, if your inputs have shape
            `(batch_size, timesteps, features)` and
            you want the dropout mask to be the same for all timesteps,
            you can use `noise_shape=(batch_size, 1, features)`.
        seed: A Python integer to use as random seed.

    Call arguments:
        inputs: Input tensor (of any rank).
        training: Python boolean indicating whether the layer should behave in
            training mode (adding dropout) or in inference mode (doing nothing).

    """

    def __init__(
        self,
        rate: float,
        noise_shape: ShapeTuple | None = None,
        seed: int | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Dropout layer.

        Args:
            rate: Fraction of the input units to drop in ``[0, 1]``.
            noise_shape: Optional shape tuple for broadcasting the dropout mask.
            seed: Optional random seed.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.rate = float(rate)
        self.noise_shape = noise_shape
        self.seed = seed

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration of the Dropout layer.

        Returns:
            ConfigDict: Configuration dictionary including ``rate``.
        """
        cfg = super().get_config()
        cfg["rate"] = self.rate
        return cfg

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply random dropout masking during training.

        Args:
            inputs: Input tensor of any rank.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Masked and rescaled tensor during training, or unchanged input during inference.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if training is not None and bool(training) and self.rate > 0.0:
            if isinstance(inputs_t, KerasTensor) and inputs_t.is_keras_symbolic:
                return _wrap(inputs_t)
            if self.rate >= 1.0:
                return _wrap(ops.zeros_like(inputs_t))
            from ml_switcheroo_compiler import random

            key = str(self.seed if self.seed is not None else 42)
            mask_shape = (
                parse_int_shape(self.noise_shape)
                if self.noise_shape is not None
                else parse_int_shape(inputs_t.shape)
            )
            mask_t = ops.cast(
                random.bernoulli(key, 1.0 - self.rate, mask_shape),
                dtype=inputs_t.dtype,
            ) / (1.0 - self.rate)
            return _wrap(ops.multiply(inputs_t, mask_t))
        return _wrap(inputs_t)


class Flatten(Layer):
    """Flattens the input. Does not affect the batch size.

    Note: If inputs are shaped `(batch,)` without a feature axis, then
    flattening adds an extra channel dimension and output shape is `(batch, 1)`.

    Args:
        data_format: A string, one of `"channels_last"` (default) or
            `"channels_first"`. The ordering of the dimensions in the inputs.
            `"channels_last"` corresponds to inputs with shape
            `(batch, ..., channels)` while `"channels_first"` corresponds to
            inputs with shape `(batch, channels, ...)`.
            When unspecified, uses `image_data_format` value found in your Keras
            config file at `~/.keras/keras.json` (if exists). Defaults to
            `"channels_last"`.

    Example:
    >>> x = keras.Input(shape=(10, 64))
    >>> y = keras.layers.Flatten()(x)
    >>> y.shape
    (None, 640)

    """

    def __init__(
        self,
        data_format: DataFormatSpec = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Flatten layer.

        Args:
            data_format: Channel ordering (``"channels_last"`` or ``"channels_first"``).
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.data_format = data_format

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Flatten all non-batch dimensions of ``inputs`` into a single feature axis.

        Args:
            inputs: Input tensor of rank >= 1.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: 2D flattened tensor of shape ``(batch_size, prod(dims))``.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        from ml_switcheroo_compiler.tracing.state import global_tracing_state
        from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

        if (
            global_tracing_state.is_tracing
            and isinstance(inputs_t, Tensor)
            and isinstance(inputs_t.data, ProxyTensor)
            and len(inputs_t.shape) > 1
        ):
            raw_b = inputs_t.shape[0]
            traced_b: int | str = raw_b if isinstance(raw_b, (int, str)) and raw_b != -1 else "B"
            flat_d = math.prod(d for d in inputs_t.shape[1:] if isinstance(d, int) and d > 0)
            return ops.reshape(inputs_t, (traced_b, flat_d))

        shape = parse_shape(inputs_t.shape)
        if len(shape) <= 1:
            return _wrap(inputs_t)

        new_dim = 1
        for d in shape[1:]:
            new_dim *= d if d is not None else 1
        batch_dim = shape[0] if shape[0] is not None else -1
        return _wrap(ops.reshape(inputs_t, (batch_dim, int(new_dim))))


class Reshape(Layer):
    """Layer that reshapes inputs into the given shape.

    Args:
        target_shape: Target shape. Tuple of integers, does not include the
            samples dimension (batch size).

    Input shape:
        Arbitrary, although all dimensions in the input shape must be
        known/fixed. Use the keyword argument `input_shape` (tuple of integers,
        does not include the samples/batch size axis) when using this layer as
        the first layer in a model.

    Output shape:
        `(batch_size, *target_shape)`

    Example:
    >>> x = keras.Input(shape=(12,))
    >>> y = keras.layers.Reshape((3, 4))(x)
    >>> y.shape
    (None, 3, 4)

    >>> # also supports shape inference using `-1` as dimension
    >>> y = keras.layers.Reshape((-1, 2, 2))(x)
    >>> y.shape
    (None, 3, 2, 2)

    """

    def __init__(
        self,
        target_shape: Sequence[int],
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Reshape layer.

        Args:
            target_shape: Target non-batch shape tuple of integers.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.target_shape: tuple[int, ...] = tuple(int(d) for d in target_shape)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Reshape ``inputs`` to ``(batch_size, *target_shape)``.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Reshaped tensor.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        in_shape = parse_shape(inputs_t.shape)
        batch_dim = in_shape[0] if in_shape and in_shape[0] is not None else -1
        shape: tuple[int, ...] = (batch_dim,) + self.target_shape
        return _wrap(ops.reshape(inputs_t, shape))


class Permute(Layer):
    """Permutes the dimensions of the input according to a given pattern.

    Useful e.g. connecting RNNs and convnets.

    Args:
        dims: Tuple of integers. Permutation pattern does not include the
            batch dimension. Indexing starts at 1.
            For instance, `(1, 3, 2)` permutes the second and third dimensions
            of the input.

    Input shape:
        Arbitrary.

    Output shape:
        Same as the input shape, but with the dimensions re-ordered according
        to the specified pattern.

    Example:
    >>> x = keras.Input(shape=(10, 64))
    >>> y = keras.layers.Permute((2, 1))(x)
    >>> y.shape
    (None, 64, 10)

    """

    def __init__(
        self,
        dims: Sequence[int],
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Permute layer.

        Args:
            dims: 1-based permutation pattern excluding the batch dimension.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.dims: tuple[int, ...] = tuple(int(d) for d in dims)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Permute dimensions of ``inputs`` according to ``self.dims``.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Permuted tensor.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        perm = [0] + [d for d in self.dims]
        return _wrap(ops.permute(inputs_t, perm))


class RepeatVector(Layer):
    """Repeats the input n times.

    Example:
    >>> x = keras.Input(shape=(32,))
    >>> y = keras.layers.RepeatVector(3)(x)
    >>> y.shape
    (None, 3, 32)

    Args:
        n: Integer, repetition factor.

    Input shape:
        2D tensor with shape `(batch_size, features)`.

    Output shape:
        3D tensor with shape `(batch_size, n, features)`.

    """

    def __init__(
        self,
        n: int,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the RepeatVector layer.

        Args:
            n: Integer repetition factor along axis 1.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.n = int(n)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Repeat 2D ``inputs`` ``n`` times along a new time axis.

        Args:
            inputs: 2D input tensor of shape ``(batch_size, features)``.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: 3D tensor of shape ``(batch_size, n, features)``.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        expanded = ops.expand_dims(inputs_t, 1)
        repeats = [1, self.n, 1]
        return _wrap(ops.tile(expanded, repeats))


class Masking(Layer):
    """Masks a sequence by using a mask value to skip timesteps.

    For each timestep in the input tensor (dimension #1 in the tensor),
    if all values in the input tensor at that timestep
    are equal to `mask_value`, then the timestep will be masked (skipped)
    in all downstream layers (as long as they support masking).

    If any downstream layer does not support masking yet receives such
    an input mask, an exception will be raised.

    Example:
    Consider a NumPy data array `x` of shape `(samples, timesteps, features)`,
    to be fed to an LSTM layer. You want to mask timestep #3 and #5 because you
    lack data for these timesteps. You can:

    - Set `x[:, 3, :] = 0.` and `x[:, 5, :] = 0.`
    - Insert a `Masking` layer with `mask_value=0.` before the LSTM layer:

    ```python
    samples, timesteps, features = 32, 10, 8
    inputs = np.random.random([samples, timesteps, features]).astype(np.float32)
    inputs[:, 3, :] = 0.
    inputs[:, 5, :] = 0.

    model = keras.models.Sequential()
    model.add(keras.layers.Masking(mask_value=0.0))
    model.add(keras.layers.LSTM(32))
    output = model(inputs)
    # The time step 3 and 5 will be skipped from LSTM calculation.
    ```

    Note: in the Keras masking convention, a masked timestep is denoted by
    a mask value of `False`, while a non-masked (i.e. usable) timestep
    is denoted by a mask value of `True`.

    """

    def __init__(
        self,
        mask_value: float = 0.0,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Masking layer.

        Args:
            mask_value: Value indicating masked timesteps. Defaults to ``0.0``.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.mask_value = mask_value

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Pass ``inputs`` through while propagating the mask configuration.

        Args:
            inputs: Sequence tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Wrapped input tensor.
        """
        _ = args, kwargs
        return _wrap(_as_eval_tensor(inputs))


class Lambda(Layer):
    """Wraps arbitrary expressions as a `Layer` object.

    The `Lambda` layer exists so that arbitrary expressions can be used
    as a `Layer` when constructing Sequential
    and Functional API models. `Lambda` layers are best suited for simple
    operations or quick experimentation. For more advanced use cases,
    prefer writing new subclasses of `Layer`.

    WARNING: `Lambda` layers have (de)serialization limitations!

    The main reason to subclass `Layer` instead of using a
    `Lambda` layer is saving and inspecting a model. `Lambda` layers
    are saved by serializing the Python bytecode, which is fundamentally
    non-portable and potentially unsafe.
    They should only be loaded in the same environment where
    they were saved. Subclassed layers can be saved in a more portable way
    by overriding their `get_config()` method. Models that rely on
    subclassed Layers are also often easier to visualize and reason about.

    Example:
    ```python
    # add a x -> x^2 layer
    model.add(Lambda(lambda x: x ** 2))
    ```

    Args:
        function: The function to be evaluated. Takes input tensor as first
            argument.
        output_shape: Expected output shape from function. This argument
            can usually be inferred if not explicitly provided.
            Can be a tuple or function. If a tuple, it only specifies
            the first dimension onward; sample dimension is assumed
            either the same as the input:
            `output_shape = (input_shape[0], ) + output_shape` or,
            the input is `None` and the sample dimension is also `None`:
            `output_shape = (None, ) + output_shape`.
            If a function, it specifies the
            entire shape as a function of the input shape:
            `output_shape = f(input_shape)`.
        mask: Either None (indicating no masking) or a callable with the same
            signature as the `compute_mask` layer method, or a tensor
            that will be returned as output mask regardless
            of what the input is.
        arguments: Optional dictionary of keyword arguments to be passed to the
            function.

    """

    def __init__(
        self,
        function: SupportsCall | Callable[..., TensorLike],
        output_shape: ShapeTuple | None = None,
        mask: TensorLike | None = None,
        arguments: dict[str, TensorLike] | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Lambda layer.

        Args:
            function: Callable applied to the input tensor.
            output_shape: Optional expected output shape tuple.
            mask: Optional mask callable or tensor.
            arguments: Optional dictionary of keyword arguments for ``function``.
            **kwargs: Base layer keyword arguments.
        """
        _ = output_shape, mask, arguments
        super().__init__(**kwargs)
        self.function: Callable[..., TensorLike] = function

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Invoke ``self.function`` on ``inputs``.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments forwarded to ``self.function``.
            **kwargs: Additional keyword arguments forwarded to ``self.function``.

        Returns:
            TensorLike: Output of ``self.function``.
        """
        return self.function(inputs, *args, **kwargs)


class Identity(Layer):
    """Identity layer.

    This layer should be used as a placeholder when no operation is to be
    performed. The layer just returns its `inputs` argument as output.
    """

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Return ``inputs`` unchanged.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Wrapped input tensor.
        """
        _ = args, kwargs
        return _wrap(_as_eval_tensor(inputs))


class InputLayer(Layer):
    """This is the class from which all layers inherit.

    A layer is a callable object that takes as input one or more tensors and
    that outputs one or more tensors. It involves *computation*, defined
    in the `call()` method, and a *state* (weight variables). State can be
    created:

    * in `__init__()`, for instance via `self.add_weight()`;
    * in the optional `build()` method, which is invoked by the first
      `__call__()` to the layer, and supplies the shape(s) of the input(s),
      which may not have been known at initialization time.

    Layers are recursively composable: If you assign a Layer instance as an
    attribute of another Layer, the outer layer will start tracking the weights
    created by the inner layer. Nested layers should be instantiated in the
    `__init__()` method or `build()` method.

    Users will just instantiate a layer and then treat it as a callable.

    Args:
        trainable: Boolean, whether the layer's variables should be trainable.
        name: String name of the layer.
        dtype: The dtype of the layer's computations and weights. Can also be a
            `keras.DTypePolicy`, which allows the computation and weight dtype
            to differ. Defaults to `None`. `None` means to use
            `keras.config.dtype_policy()`, which is a `float32` policy unless
            set to different value (via `keras.config.set_dtype_policy()`).

    Attributes:
        name: The name of the layer (string).
        dtype: Dtype of the layer's weights. Alias of `layer.variable_dtype`.
        variable_dtype: Dtype of the layer's weights.
        compute_dtype: The dtype of the layer's computations.
            Layers automatically cast inputs to this dtype, which causes
            the computations and output to also be in this dtype.
            When mixed precision is used with a
            `keras.DTypePolicy`, this will be different
            than `variable_dtype`.
        trainable_weights: List of variables to be included in backprop.
        non_trainable_weights: List of variables that should not be
            included in backprop.
        weights: The concatenation of the lists trainable_weights and
            non_trainable_weights (in this order).
        trainable: Whether the layer should be trained (boolean), i.e.
            whether its potentially-trainable weights should be returned
            as part of `layer.trainable_weights`.
        input_spec: Optional (list of) `InputSpec` object(s) specifying the
            constraints on inputs that can be accepted by the layer.

    We recommend that descendants of `Layer` implement the following methods:

    * `__init__()`: Defines custom layer attributes, and creates layer weights
        that do not depend on input shapes, using `add_weight()`,
        or other state.
    * `build(self, input_shape)`: This method can be used to create weights that
        depend on the shape(s) of the input(s), using `add_weight()`, or other
        state. `__call__()` will automatically build the layer
        (if it has not been built yet) by calling `build()`.
    * `call(self, *args, **kwargs)`: Called in `__call__` after making
        sure `build()` has been called. `call()` performs the logic of applying
        the layer to the input arguments.
        Two reserved keyword arguments you can optionally use in `call()` are:
            1. `training` (boolean, whether the call is in inference mode or
                training mode).
            2. `mask` (boolean tensor encoding masked timesteps in the input,
                used e.g. in RNN layers).
        A typical signature for this method is `call(self, inputs)`, and user
        could optionally add `training` and `mask` if the layer need them.
    * `get_config(self)`: Returns a dictionary containing the configuration
        used to initialize this layer. If the keys differ from the arguments
        in `__init__()`, then override `from_config(self)` as well.
        This method is used when saving
        the layer or a model that contains this layer.

    Examples:
    Here's a basic example: a layer with two variables, `w` and `b`,
    that returns `y = w . x + b`.
    It shows how to implement `build()` and `call()`.
    Variables set as attributes of a layer are tracked as weights
    of the layers (in `layer.weights`).

    ```python
    class SimpleDense(Layer):
        def __init__(self, units=32):
            super().__init__()
            self.units = units

        # Create the state of the layer (weights)

    def build(self, input_shape):
            self.kernel = self.add_weight(
                shape=(input_shape[-1], self.units),
                initializer="glorot_uniform",
                trainable=True,
                name="kernel",
            )
            self.bias = self.add_weight(
                shape=(self.units,),
                initializer="zeros",
                trainable=True,
                name="bias",
            )

        # Defines the computation

    def call(self, inputs):
            return ops.matmul(inputs, self.kernel) + self.bias

    # Instantiates the layer.
    linear_layer = SimpleDense(4)

    # This will also call `build(input_shape)` and create the weights.
    y = linear_layer(ops.ones((2, 2)))
    assert len(linear_layer.weights) == 2

    # These weights are trainable, so they're listed in `trainable_weights`:
    assert len(linear_layer.trainable_weights) == 2
    ```

    Besides trainable weights, updated via backpropagation during training,
    layers can also have non-trainable weights. These weights are meant to
    be updated manually during `call()`. Here's a example layer that computes
    the running sum of its inputs:

    ```python
    class ComputeSum(Layer):

      def __init__(self, input_dim):
          super().__init__()
          # Create a non-trainable weight.
          self.total = self.add_weight(
            shape=(),
            initializer="zeros",
            trainable=False,
            name="total",
          )


    def call(self, inputs):
          self.total.assign(self.total + ops.sum(inputs))
          return self.total

    my_sum = ComputeSum(2)
    x = ops.ones((2, 2))
    y = my_sum(x)

    assert my_sum.weights == [my_sum.total]
    assert my_sum.non_trainable_weights == [my_sum.total]
    assert my_sum.trainable_weights == []
    ```

    """

    batch_shape: ShapeTuple | None = None

    def __init__(
        self,
        shape: ShapeTuple | None = None,
        batch_size: int | None = None,
        dtype: str | None = None,
        sparse: bool | None = None,
        ragged: bool | None = None,
        batch_shape: ShapeTuple | None = None,
        input_tensor: TensorLike | None = None,
        optional: bool = False,
        name: str | None = None,
        input_shape: ShapeTuple | None = None,
        batch_input_shape: ShapeTuple | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the InputLayer entry point.

        Args:
            shape: Shape tuple excluding the batch dimension.
            batch_size: Optional fixed batch size.
            dtype: Data type of the input tensor.
            sparse: Whether the input tensor is sparse.
            ragged: Whether the input tensor is ragged.
            batch_shape: Full shape tuple including the batch dimension.
            input_tensor: Optional existing symbolic tensor to wrap.
            optional: Whether the input is optional.
            name: Optional name for the input layer.
            input_shape: Legacy alias for ``shape``.
            batch_input_shape: Legacy alias for ``batch_shape``.
            **kwargs: Base layer keyword arguments.
        """
        _ = ragged, optional
        super().__init__(name=name, **kwargs)
        resolved_shape = shape if shape is not None else input_shape
        resolved_batch_shape = batch_shape if batch_shape is not None else batch_input_shape

        self.batch_input_shape: ShapeTuple | None
        if resolved_shape is not None and batch_size is not None:
            self.batch_input_shape = (batch_size,) + tuple(resolved_shape)

        elif resolved_shape is not None:
            self.batch_input_shape = (None,) + tuple(resolved_shape)

        else:
            self.batch_input_shape = resolved_batch_shape
        self.batch_shape = self.batch_input_shape

        self._dtype = dtype or "float32"

        self.sparse = sparse or False

        self.input_tensor: TensorLike | None
        if input_tensor is None and self.batch_input_shape is not None:
            self.input_tensor = KerasTensor(
                self.batch_input_shape,
                self.dtype,
                name=name,
            )

        else:
            self.input_tensor = input_tensor

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Return ``inputs`` unchanged.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Input tensor unchanged.
        """
        _ = args, kwargs
        return _narrow_tensor_input(inputs)


class InputSpec:
    """Specifies the rank, dtype and shape of every input to a layer.

    Layers can expose (if appropriate) an `input_spec` attribute:
    an instance of `InputSpec`, or a nested structure of `InputSpec` instances
    (one per input tensor). These objects enable the layer to run input
    compatibility checks for input structure, input rank, input shape, and
    input dtype for the first argument of `Layer.__call__`.

    A `None` entry in a shape is compatible with any dimension.

    Args:
        dtype: Expected dtype of the input.
        shape: Shape tuple, expected shape of the input
            (may include `None` for dynamic axes).
            Includes the batch size.
        ndim: Integer, expected rank of the input.
        max_ndim: Integer, maximum rank of the input.
        min_ndim: Integer, minimum rank of the input.
        axes: Dictionary mapping integer axes to
            a specific dimension value.
        allow_last_axis_squeeze: If `True`, allow inputs of rank N+1 as long
            as the last axis of the input is 1, as well as inputs of rank N-1
            as long as the last axis of the spec is 1.
        name: Expected key corresponding to this input when passing data as
            a dictionary.
        optional: Boolean, whether the input is optional or not.
            An optional input can accept `None` values.

    Example:
    ```python
    class MyLayer(Layer):
        def __init__(self):
            super().__init__()
            # The layer will accept inputs with
            # shape (*, 28, 28) & (*, 28, 28, 1)
            # and raise an appropriate error message otherwise.
            self.input_spec = InputSpec(
                shape=(None, 28, 28, 1),
                allow_last_axis_squeeze=True)
    ```

    """

    def __init__(
        self,
        dtype: str | None = None,
        shape: ShapeTuple | None = None,
        ndim: int | None = None,
        max_ndim: int | None = None,
        min_ndim: int | None = None,
        axes: dict[int, int] | None = None,
        allow_last_axis_squeeze: bool = False,
        name: str | None = None,
        optional: bool = False,
    ) -> None:
        """Initialize the InputSpec constraint descriptor.

        Args:
            dtype: Expected input dtype string.
            shape: Expected input shape tuple.
            ndim: Expected input rank.
            max_ndim: Maximum allowed input rank.
            min_ndim: Minimum allowed input rank.
            axes: Mapping from axis index to expected dimension size.
            allow_last_axis_squeeze: Whether trailing singleton axes may be squeezed.
            name: Optional input key name.
            optional: Whether the input is optional and may accept ``None``.
        """
        self.dtype = dtype

        self.shape = shape

        self.ndim = ndim

        self.max_ndim = max_ndim

        self.min_ndim = min_ndim

        self.axes = axes or {}

        self.allow_last_axis_squeeze = allow_last_axis_squeeze

        self.name = name

        self.optional = optional

    def get_config(self) -> dict[str, ConfigValue | dict[int, int]]:
        """Return the configuration dictionary for this ``InputSpec``.

        Returns:
            dict[str, ConfigValue | dict[int, int]]: Dictionary of ``InputSpec`` attributes.
        """
        return {
            "dtype": self.dtype,
            "shape": self.shape,
            "ndim": self.ndim,
            "max_ndim": self.max_ndim,
            "min_ndim": self.min_ndim,
            "axes": self.axes,
            "allow_last_axis_squeeze": self.allow_last_axis_squeeze,
            "name": self.name,
            "optional": self.optional,
        }

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, ConfigValue | dict[int, int]],
    ) -> InputSpec:
        """Instantiate an ``InputSpec`` from its configuration dictionary.

        Args:
            config: Configuration dictionary produced by ``get_config``.

        Returns:
            InputSpec: Reconstructed ``InputSpec`` instance.
        """
        raw_dtype = config.get("dtype")
        raw_shape = config.get("shape")
        raw_ndim = config.get("ndim")
        raw_max_ndim = config.get("max_ndim")
        raw_min_ndim = config.get("min_ndim")
        raw_axes = config.get("axes")
        raw_name = config.get("name")
        parsed_shape: ShapeTuple | None = (
            tuple(d if isinstance(d, int) and not isinstance(d, bool) else None for d in raw_shape)
            if isinstance(raw_shape, (list, tuple))
            else (
                (raw_shape,)
                if isinstance(raw_shape, int) and not isinstance(raw_shape, bool)
                else None
            )
        )
        return cls(
            dtype=raw_dtype if isinstance(raw_dtype, str) else None,
            shape=parsed_shape,
            ndim=(
                int(raw_ndim)
                if isinstance(raw_ndim, int) and not isinstance(raw_ndim, bool)
                else None
            ),
            max_ndim=(
                int(raw_max_ndim)
                if isinstance(raw_max_ndim, int) and not isinstance(raw_max_ndim, bool)
                else None
            ),
            min_ndim=(
                int(raw_min_ndim)
                if isinstance(raw_min_ndim, int) and not isinstance(raw_min_ndim, bool)
                else None
            ),
            axes=(
                {
                    int(k): int(v)
                    for k, v in raw_axes.items()
                    if isinstance(k, (int, str)) and isinstance(v, int)
                }
                if isinstance(raw_axes, dict)
                else None
            ),
            allow_last_axis_squeeze=bool(config.get("allow_last_axis_squeeze", False)),
            name=raw_name if isinstance(raw_name, str) else None,
            optional=bool(config.get("optional", False)),
        )


class Wrapper(Layer):
    """Abstract wrapper base class.

    Wrappers take another layer and augment it in various ways.
    Do not use this class as a layer, it is only an abstract base class.
    Two usable wrappers are the `TimeDistributed` and `Bidirectional` layers.

    Args:
        layer: The layer to be wrapped.

    """

    def __init__(
        self,
        layer: BaseLayer,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Wrapper with a child ``layer``.

        Args:
            layer: Child layer to wrap.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)

        self.layer: BaseLayer = layer

    def build(self, input_shape: NestedShapeLike = None) -> None:
        """Build the wrapped child layer if not yet built.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        if self.built:
            return

        if not self.layer.built:
            self.layer.build(input_shape)

        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Forward ``inputs`` through the wrapped child layer.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Output of ``self.layer``.
        """
        return self.layer(inputs, *args, **kwargs)


def _serialize_component(
    val: ConfigValue
    | TensorLike
    | InitializerSpec
    | RegularizerSpec
    | ConstraintSpec
    | SupportsGetConfig
    | None,
) -> ConfigValue:
    """Serialize a regularizer, constraint, or initializer value into a ``ConfigValue``.

    Args:
        val: String identifier, ``SupportsGetConfig`` instance, or ``None``.

    Returns:
        ConfigValue: JSON-compatible configuration value.
    """
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, SupportsGetConfig):
        return {"class_name": type(val).__name__, "config": val.get_config()}
    return str(val)


class TernaryDense(Layer):
    """Densely-connected layer with Straight-Through Estimator (STE) ternary training.

    Trains a dense layer whose forward kernel weights are ternarized to ``{-1, 0, +1}``
    using either an adaptive BitNet b1.58 boundary ``0.5 * mean(|kernel|)`` (when
    ``threshold=None``) or an explicit non-negative ``threshold``, while passing
    gradients straight through to the full-precision trainable ``kernel``.
    """

    kernel: TensorLike | None = None
    bias: TensorLike | None = None

    def __init__(
        self,
        units: int,
        threshold: float | None = None,
        activation: ActivationSpec = None,
        use_bias: bool = True,
        kernel_initializer: InitializerSpec | TensorLike = "glorot_uniform",
        bias_initializer: InitializerSpec | TensorLike = "zeros",
        kernel_regularizer: RegularizerSpec = None,
        bias_regularizer: RegularizerSpec = None,
        activity_regularizer: RegularizerSpec = None,
        kernel_constraint: ConstraintSpec = None,
        bias_constraint: ConstraintSpec = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the TernaryDense layer.

        Args:
            units: Positive integer dimensionality of the output space.
            threshold: Non-negative quantization boundary for ``|kernel|``, or ``None`` for ``0.5 * mean(|kernel|)``.
            activation: Optional activation function or string identifier.
            use_bias: Whether the layer includes an additive bias vector.
            kernel_initializer: Initializer for the full-precision ``kernel`` matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            kernel_regularizer: Optional regularizer applied to ``kernel``.
            bias_regularizer: Optional regularizer applied to ``bias``.
            activity_regularizer: Optional regularizer applied to the layer output.
            kernel_constraint: Optional constraint applied to ``kernel``.
            bias_constraint: Optional constraint applied to ``bias``.
            **kwargs: Additional base ``Layer`` keyword arguments.

        Raises:
            ValueError: If ``units <= 0`` or ``threshold`` is negative or invalid.
        """
        if isinstance(units, bool) or int(units) <= 0:
            raise ValueError(f"`units` must be a positive integer, got {units!r}.")
        if threshold is not None:
            parsed_thr = parse_non_negative_float(threshold)
            if isinstance(parsed_thr, Err):
                raise ValueError(
                    f"`threshold` must be a non-negative float or None, got {threshold!r}."
                )
            resolved_thr: float | None = float(parsed_thr.value)
        else:
            resolved_thr = None

        super().__init__(**kwargs)
        self.units: int = int(units)
        self.threshold: float | None = resolved_thr
        self.activation: ActivationCallable | None = _resolve_activation(activation)
        self.use_bias: bool = bool(use_bias)
        self.kernel_initializer: InitializerSpec | TensorLike = kernel_initializer
        self.bias_initializer: InitializerSpec | TensorLike = bias_initializer
        self.kernel_regularizer: RegularizerSpec = kernel_regularizer
        self.bias_regularizer: RegularizerSpec = bias_regularizer
        self.activity_regularizer_spec: RegularizerSpec = activity_regularizer
        self.kernel_constraint: ConstraintSpec = kernel_constraint
        self.bias_constraint: ConstraintSpec = bias_constraint
        self.kernel = None
        self.bias = None

    def quantize_kernel(self, kernel: EvaluatedTensor) -> EvaluatedTensor:
        """Ternarize ``kernel`` to ``{-1, 0, +1}`` with a Straight-Through Estimator.

        Args:
            kernel: Full-precision ``(input_dim, units)`` weight tensor.

        Returns:
            EvaluatedTensor: STE-wrapped ternary kernel tensor.
        """
        if self.threshold == 0.0:
            ones_k = ops.ones_like(kernel)
            w_ternary = ops.where(ops.greater_equal(kernel, 0.0), ones_k, ops.negative(ones_k))
        else:
            abs_k = ops.abs(kernel)
            tau: TensorLike = (
                ops.multiply(0.5, ops.mean(abs_k)) if self.threshold is None else self.threshold
            )
            w_ternary = ops.where(ops.greater(abs_k, tau), ops.sign(kernel), ops.zeros_like(kernel))
        return ops.add(kernel, ops.stop_gradient(ops.subtract(w_ternary, kernel)))

    def compute_output_shape(self, input_shape: NestedShapeLike) -> ShapeTuple:
        """Compute the output shape given ``input_shape``.

        Args:
            input_shape: Input tensor shape specification.

        Returns:
            ShapeTuple: Output shape tuple with trailing dimension ``units``.
        """
        parsed = _parse_nested_shape(input_shape)
        return parsed[:-1] + (self.units,)

    def build(self, input_shape: NestedShapeLike) -> None:
        """Allocate full-precision trainable ``kernel`` and optional ``bias`` weights.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        in_dim = parsed[-1] if parsed else None
        self.kernel = self.add_weight(
            name="kernel",
            shape=(in_dim, self.units),
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint,
            trainable=True,
        )
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.units,),
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                constraint=self.bias_constraint,
                trainable=True,
            )
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply STE-ternarized dense projection and activation to ``inputs``.

        Args:
            inputs: Input tensor of shape ``(..., input_dim)``.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Projected output tensor of shape ``(..., units)``.
        """
        _ = args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not self.built:
            self.build(parse_shape(inputs_t.shape))

        eff_kernel = self.quantize_kernel(_to_tensor(self.kernel))
        out = ops.matmul(inputs_t, eff_kernel)
        if self.use_bias:
            out = ops.add(out, _to_tensor(self.bias))
        if self.activation is not None:
            out = _to_tensor(self.activation(out))
        return _wrap(out)

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``TernaryDense``.

        Returns:
            ConfigDict: Layer configuration dictionary.
        """
        from zero_keras.activations import serialize as serialize_activation

        config = super().get_config()
        config.update(
            {
                "units": self.units,
                "threshold": self.threshold,
                "activation": serialize_activation(self.activation),
                "use_bias": self.use_bias,
                "kernel_initializer": _serialize_component(self.kernel_initializer),
                "bias_initializer": _serialize_component(self.bias_initializer),
                "kernel_regularizer": _serialize_component(self.kernel_regularizer),
                "bias_regularizer": _serialize_component(self.bias_regularizer),
                "activity_regularizer": _serialize_component(self.activity_regularizer_spec),
                "kernel_constraint": _serialize_component(self.kernel_constraint),
                "bias_constraint": _serialize_component(self.bias_constraint),
            }
        )
        return config
