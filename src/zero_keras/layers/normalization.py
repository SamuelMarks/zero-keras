"""Normalization layers (`BatchNormalization`, `LayerNormalization`, `UnitNormalization`, `GroupNormalization`, `RMSNormalization`, `SpectralNormalization`) for zero_keras."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from ml_switcheroo_compiler.core.config import config as msc_config
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.tracing.state import global_tracing_state

from zero_keras import ops
from zero_keras.activations import _to_tensor, _wrap
from zero_keras.core_layers import (
    DTypePolicy,
    KerasTensor,
    Layer,
    NestedShapeLike,
    NestedTensorLike,
    Variable,
    WeightEntry,
    Wrapper,
)
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ConfigDict,
    ConfigValue,
    ConstraintSpec,
    EvaluatedTensor,
    InitializerSpec,
    RegularizerSpec,
    ShapeCarrierProtocol,
    ShapeTuple,
    SupportsAssign,
    TensorLike,
    parse_int_shape,
    parse_shape,
)


def _as_eval_tensor(inputs: NestedTensorLike) -> EvaluatedTensor:
    """Convert ``NestedTensorLike`` input into an ``EvaluatedTensor``.

    Args:
        inputs: Input tensor passed to a normalization layer.

    Returns:
        EvaluatedTensor: Converted backend or symbolic tensor.
    """
    return _to_tensor(None if isinstance(inputs, Mapping) else inputs)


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


class LayerNormalization(Layer):
    """Layer normalization layer (Ba et al., 2016).

    Normalize the activations of the previous layer for each given example in a
    batch independently, rather than across a batch like Batch Normalization.
    i.e. applies a transformation that maintains the mean activation within each
    example close to 0 and the activation standard deviation close to 1.

    If `scale` or `center` are enabled, the layer will scale the normalized
    outputs by broadcasting them with a trainable variable `gamma`, and center
    the outputs by broadcasting with a trainable variable `beta`. `gamma` will
    default to a ones tensor and `beta` will default to a zeros tensor, so that
    centering and scaling are no-ops before training has begun.

    So, with scaling and centering enabled the normalization equations
    are as follows:

    Let the intermediate activations for a mini-batch to be the `inputs`.

    For each sample `x_i` in `inputs` with `k` features, we compute the mean and
    variance of the sample:

    ```python
    mean_i = sum(x_i[j] for j in range(k)) / k
    var_i = sum((x_i[j] - mean_i) ** 2 for j in range(k)) / k
    ```

    and then compute a normalized `x_i_normalized`, including a small factor
    `epsilon` for numerical stability.

    ```python
    x_i_normalized = (x_i - mean_i) / sqrt(var_i + epsilon)
    ```

    And finally `x_i_normalized ` is linearly transformed by `gamma` and `beta`,
    which are learned parameters:

    ```python
    output_i = x_i_normalized * gamma + beta
    ```

    `gamma` and `beta` will span the axes of `inputs` specified in `axis`, and
    this part of the inputs' shape must be fully defined.

    For example:

    >>> layer = keras.layers.LayerNormalization(axis=[1, 2, 3])
    >>> layer.build([5, 20, 30, 40])
    >>> print(layer.beta.shape)
    (20, 30, 40)
    >>> print(layer.gamma.shape)
    (20, 30, 40)

    Note that other implementations of layer normalization may choose to define
    `gamma` and `beta` over a separate set of axes from the axes being
    normalized across. For example, Group Normalization
    ([Wu et al. 2018](https://arxiv.org/abs/1803.08494)) with group size of 1
    corresponds to a Layer Normalization that normalizes across height, width,
    and channel and has `gamma` and `beta` span only the channel dimension.
    So, this Layer Normalization implementation will not match a Group
    Normalization layer with group size set to 1.

    Args:
        axis: Integer or List/Tuple. The axis or axes to normalize across.
            Typically, this is the features axis/axes. The left-out axes are
            typically the batch axis/axes. `-1` is the last dimension in the
            input. Defaults to `-1`.
        epsilon: Small float added to variance to avoid dividing by zero.
            Defaults to 1e-3.
        center: If True, add offset of `beta` to normalized tensor. If False,
            `beta` is ignored. Defaults to `True`.
        scale: If True, multiply by `gamma`. If False, `gamma` is not used.
            When the next layer is linear (also e.g. `nn.relu`), this can be
            disabled since the scaling will be done by the next layer.
            Defaults to `True`.
        rms_scaling: If True, `center` and `scale` are ignored, and the
            inputs are scaled by `gamma` and the inverse square root
            of the square of all inputs. This is an approximate and faster
            approach that avoids ever computing the mean of the input. Note that
            this *isn't* equivalent to the computation that the
            `keras.layers.RMSNormalization` layer performs.
        beta_initializer: Initializer for the beta weight. Defaults to zeros.
        gamma_initializer: Initializer for the gamma weight. Defaults to ones.
        beta_regularizer: Optional regularizer for the beta weight.
            None by default.
        gamma_regularizer: Optional regularizer for the gamma weight.
            None by default.
        beta_constraint: Optional constraint for the beta weight.
            None by default.
        gamma_constraint: Optional constraint for the gamma weight.
            None by default.
        **kwargs: Base layer keyword arguments (e.g. `name` and `dtype`).


    Reference:

    - [Lei Ba et al., 2016](https://arxiv.org/abs/1607.06450).

    """

    def __init__(
        self,
        axis: int | Sequence[int] = -1,
        epsilon: float = 1e-3,
        center: bool = True,
        scale: bool = True,
        beta_initializer: InitializerSpec = "zeros",
        gamma_initializer: InitializerSpec = "ones",
        beta_regularizer: RegularizerSpec = None,
        gamma_regularizer: RegularizerSpec = None,
        beta_constraint: ConstraintSpec = None,
        gamma_constraint: ConstraintSpec = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the LayerNormalization layer.

        Args:
            axis: Axis or axes to normalize across. Defaults to ``-1``.
            epsilon: Small float added to variance to avoid division by zero.
            center: Whether to add a learnable ``beta`` offset.
            scale: Whether to multiply by a learnable ``gamma`` scale.
            beta_initializer: Initializer for ``beta`` weight.
            gamma_initializer: Initializer for ``gamma`` weight.
            beta_regularizer: Optional regularizer for ``beta`` weight.
            gamma_regularizer: Optional regularizer for ``gamma`` weight.
            beta_constraint: Optional constraint for ``beta`` weight.
            gamma_constraint: Optional constraint for ``gamma`` weight.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.axis: int | Sequence[int] = axis
        self.epsilon: float = float(epsilon)
        self.center: bool = bool(center)
        self.scale: bool = bool(scale)
        self.beta_initializer: InitializerSpec = beta_initializer
        self.gamma_initializer: InitializerSpec = gamma_initializer
        self.beta_regularizer: RegularizerSpec = beta_regularizer
        self.gamma_regularizer: RegularizerSpec = gamma_regularizer
        self.beta_constraint: ConstraintSpec = beta_constraint
        self.gamma_constraint: ConstraintSpec = gamma_constraint
        self.gamma: TensorLike | None = None
        self.beta: TensorLike | None = None

    def _normalized_axes(self, rank: int) -> tuple[int, ...]:
        """Resolve ``self.axis`` against input ``rank`` into non-negative axis indices.

        Args:
            rank: Rank of the input tensor.

        Returns:
            tuple[int, ...]: Normalized non-negative axis tuple.
        """
        raw = (self.axis,) if isinstance(self.axis, int) else tuple(int(a) for a in self.axis)
        if rank <= 0:
            return (0,)
        return tuple((a + rank if a < 0 else a) for a in raw)

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create optional ``gamma`` and ``beta`` normalization weights.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        if self.built:
            return
        parsed_shape = _parse_nested_shape(input_shape)
        rank = len(parsed_shape)
        norm_axes = self._normalized_axes(rank)
        param_shape: ShapeTuple = (
            tuple(parsed_shape[a] for a in norm_axes if 0 <= a < rank) if rank > 0 else (None,)
        )
        if self.scale:
            self.gamma = self.add_weight(
                shape=param_shape,
                initializer=self.gamma_initializer,
                regularizer=self.gamma_regularizer,
                constraint=self.gamma_constraint,
                trainable=True,
                name="gamma",
            )
        else:
            self.gamma = None
        if self.center:
            self.beta = self.add_weight(
                shape=param_shape,
                initializer=self.beta_initializer,
                regularizer=self.beta_regularizer,
                constraint=self.beta_constraint,
                trainable=True,
                name="beta",
            )
        else:
            self.beta = None
        self.built = True

    def _broadcast_affine_param(
        self,
        param: EvaluatedTensor,
        t_shape: ShapeTuple,
    ) -> EvaluatedTensor:
        """Reshape ``param`` for broadcasting across ``t_shape`` along ``self.axis`` when needed.

        Args:
            param: ``gamma`` or ``beta`` weight tensor.
            t_shape: Parsed shape of the normalized tensor.

        Returns:
            EvaluatedTensor: Broadcast-ready parameter tensor.
        """
        rank = len(t_shape)
        norm_axes = self._normalized_axes(rank)
        trailing = tuple(range(rank - len(norm_axes), rank))
        if rank <= 1 or norm_axes == trailing:
            return param
        p_shape = parse_shape(param.shape)
        ax_to_dim: dict[int, int] = {}
        for idx, ax in enumerate(norm_axes):
            d_val = p_shape[idx] if idx < len(p_shape) else None
            ax_to_dim[ax] = d_val if d_val is not None else -1
        bcast_dims = tuple(ax_to_dim.get(i, 1) for i in range(rank))
        return ops.reshape(param, bcast_dims)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Normalize ``inputs`` across ``self.axis`` and apply affine ``gamma`` / ``beta``.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Layer-normalized tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        t_shape = parse_shape(t.shape)
        mean = ops.mean(t, axis=self.axis, keepdims=True)
        var = ops.var(t, axis=self.axis, keepdims=True)
        out = ops.divide(ops.subtract(t, mean), ops.sqrt(ops.add(var, self.epsilon)))
        if self.scale and self.gamma is not None:
            out = ops.multiply(out, self._broadcast_affine_param(_to_tensor(self.gamma), t_shape))
        if self.center and self.beta is not None:
            out = ops.add(out, self._broadcast_affine_param(_to_tensor(self.beta), t_shape))
        return _wrap(out)


class BatchNormalization(Layer):
    """Layer that normalizes its inputs.

    Batch normalization applies a transformation that maintains the mean output
    close to 0 and the output standard deviation close to 1.

    Importantly, batch normalization works differently during training and
    during inference.

    **During training** (i.e. when using `fit()` or when calling the layer/model
    with the argument `training=True`), the layer normalizes its output using
    the mean and standard deviation of the current batch of inputs. That is to
    say, for each channel being normalized, the layer returns
    `gamma * (batch - mean(batch)) / sqrt(var(batch) + epsilon) + beta`, where:

    - `epsilon` is small constant (configurable as part of the constructor
    arguments)
    - `gamma` is a learned scaling factor (initialized as 1), which
    can be disabled by passing `scale=False` to the constructor.
    - `beta` is a learned offset factor (initialized as 0), which
    can be disabled by passing `center=False` to the constructor.

    **During inference** (i.e. when using `evaluate()` or `predict()` or when
    calling the layer/model with the argument `training=False` (which is the
    default), the layer normalizes its output using a moving average of the
    mean and standard deviation of the batches it has seen during training. That
    is to say, it returns
    `gamma * (batch - self.moving_mean) / sqrt(self.moving_var+epsilon) + beta`.

    `self.moving_mean` and `self.moving_var` are non-trainable variables that
    are updated each time the layer in called in training mode, as such:

    - `moving_mean = moving_mean * momentum + mean(batch) * (1 - momentum)`
    - `moving_var = moving_var * momentum + var(batch) * (1 - momentum)`

    As such, the layer will only normalize its inputs during inference
    *after having been trained on data that has similar statistics as the
    inference data*.

    Args:
        axis: Integer, the axis that should be normalized
            (typically the features axis). For instance, after a `Conv2D` layer
            with `data_format="channels_first"`, use `axis=1`.
        momentum: Momentum for the moving average.
        epsilon: Small float added to variance to avoid dividing by zero.
        center: If `True`, add offset of `beta` to normalized tensor.
            If `False`, `beta` is ignored.
        scale: If `True`, multiply by `gamma`. If `False`, `gamma` is not used.
            When the next layer is linear this can be disabled
            since the scaling will be done by the next layer.
        beta_initializer: Initializer for the beta weight.
        gamma_initializer: Initializer for the gamma weight.
        moving_mean_initializer: Initializer for the moving mean.
        moving_variance_initializer: Initializer for the moving variance.
        beta_regularizer: Optional regularizer for the beta weight.
        gamma_regularizer: Optional regularizer for the gamma weight.
        beta_constraint: Optional constraint for the beta weight.
        gamma_constraint: Optional constraint for the gamma weight.
        synchronized: Only applicable with the TensorFlow backend.
            If `True`, synchronizes the global batch statistics (mean and
            variance) for the layer across all devices at each training step
            in a distributed training strategy.
            If `False`, each replica uses its own local batch statistics.
        **kwargs: Base layer keyword arguments (e.g. `name` and `dtype`).

    Call arguments:
        inputs: Input tensor (of any rank).
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode.
            - `training=True`: The layer will normalize its inputs using
            the mean and variance of the current batch of inputs.
            - `training=False`: The layer will normalize its inputs using
            the mean and variance of its moving statistics, learned during
            training.
        mask: Binary tensor of shape broadcastable to `inputs` tensor, with
            `True` values indicating the positions for which mean and variance
            should be computed. Masked elements of the current inputs are not
            taken into account for mean and variance computation during
            training. TensorLike prior unmasked element values will be taken into
            account until their momentum expires.

    Reference:

    - [Ioffe and Szegedy, 2015](https://arxiv.org/abs/1502.03167).

    **About setting `layer.trainable = False` on a `BatchNormalization` layer:**

    The meaning of setting `layer.trainable = False` is to freeze the layer,
    i.e. its internal state will not change during training:
    its trainable weights will not be updated
    during `fit()` or `train_on_batch()`, and its state updates will not be run.

    Usually, this does not necessarily mean that the layer is run in inference
    mode (which is normally controlled by the `training` argument that can
    be passed when calling a layer). "Frozen state" and "inference mode"
    are two separate concepts.

    However, in the case of the `BatchNormalization` layer, **setting
    `trainable = False` on the layer means that the layer will be
    subsequently run in inference mode** (meaning that it will use
    the moving mean and the moving variance to normalize the current batch,
    rather than using the mean and variance of the current batch).

    Note that:

    - Setting `trainable` on an model containing other layers will recursively
        set the `trainable` value of all inner layers.
    - If the value of the `trainable` attribute is changed after calling
        `compile()` on a model, the new value doesn't take effect for this model
        until `compile()` is called again.

    """

    def __init__(
        self,
        axis: int = -1,
        momentum: float = 0.99,
        epsilon: float = 1e-3,
        center: bool = True,
        scale: bool = True,
        beta_initializer: InitializerSpec | TensorLike = "zeros",
        gamma_initializer: InitializerSpec | TensorLike = "ones",
        moving_mean_initializer: InitializerSpec | TensorLike = "zeros",
        moving_variance_initializer: InitializerSpec | TensorLike = "ones",
        beta_regularizer: RegularizerSpec = None,
        gamma_regularizer: RegularizerSpec = None,
        beta_constraint: ConstraintSpec = None,
        gamma_constraint: ConstraintSpec = None,
        renorm: bool = False,
        renorm_clipping: TensorLike | None = None,
        renorm_momentum: float = 0.99,
        synchronized: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the BatchNormalization layer.

        Args:
            axis: Feature axis to normalize. Defaults to ``-1``.
            momentum: Momentum for moving average statistics. Defaults to ``0.99``.
            epsilon: Small float added to variance to avoid division by zero.
            center: Whether to add a learnable ``beta`` offset.
            scale: Whether to multiply by a learnable ``gamma`` scale.
            beta_initializer: Initializer for ``beta`` weight.
            gamma_initializer: Initializer for ``gamma`` weight.
            moving_mean_initializer: Initializer for ``moving_mean`` weight.
            moving_variance_initializer: Initializer for ``moving_variance`` weight.
            beta_regularizer: Optional regularizer for ``beta`` weight.
            gamma_regularizer: Optional regularizer for ``gamma`` weight.
            beta_constraint: Optional constraint for ``beta`` weight.
            gamma_constraint: Optional constraint for ``gamma`` weight.
            renorm: Whether to use Batch Renormalization.
            renorm_clipping: Optional clipping dictionary for Batch Renormalization.
            renorm_momentum: Momentum for Batch Renormalization moving averages.
            synchronized: Whether to synchronize batch statistics across replicas.
            **kwargs: Base layer keyword arguments.
        """
        _ = renorm, renorm_clipping, renorm_momentum
        super().__init__(**kwargs)
        self.axis: int = int(axis)
        self.momentum: float = float(momentum)
        self.epsilon: float = float(epsilon)
        self.center: bool = bool(center)
        self.scale: bool = bool(scale)
        self.beta_initializer: InitializerSpec | TensorLike = beta_initializer
        self.gamma_initializer: InitializerSpec | TensorLike = gamma_initializer
        self.moving_mean_initializer: InitializerSpec | TensorLike = moving_mean_initializer
        self.moving_variance_initializer: InitializerSpec | TensorLike = moving_variance_initializer
        self.beta_regularizer: RegularizerSpec = beta_regularizer
        self.gamma_regularizer: RegularizerSpec = gamma_regularizer
        self.beta_constraint: ConstraintSpec = beta_constraint
        self.gamma_constraint: ConstraintSpec = gamma_constraint
        self.synchronized: bool = bool(synchronized)
        self.gamma: TensorLike | None = None
        self.beta: TensorLike | None = None
        self.moving_mean: TensorLike | None = None
        self.moving_variance: TensorLike | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create ``gamma``, ``beta``, ``moving_mean``, and ``moving_variance`` weights.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        if self.built:
            return
        parsed_shape = _parse_nested_shape(input_shape)
        input_dim = parsed_shape[self.axis] if parsed_shape else None
        if self.scale:
            self.gamma = self.add_weight(
                shape=(input_dim,),
                initializer=self.gamma_initializer,
                regularizer=self.gamma_regularizer,
                constraint=self.gamma_constraint,
                trainable=True,
                name="gamma",
            )
        else:
            self.gamma = None
        if self.center:
            self.beta = self.add_weight(
                shape=(input_dim,),
                initializer=self.beta_initializer,
                regularizer=self.beta_regularizer,
                constraint=self.beta_constraint,
                trainable=True,
                name="beta",
            )
        else:
            self.beta = None
        self.moving_mean = self.add_weight(
            shape=(input_dim,),
            initializer=self.moving_mean_initializer,
            trainable=False,
            name="moving_mean",
        )
        self.moving_variance = self.add_weight(
            shape=(input_dim,),
            initializer=self.moving_variance_initializer,
            trainable=False,
            name="moving_variance",
        )
        self.built = True

    def _broadcast_channel_param(
        self,
        param: EvaluatedTensor,
        rank: int,
        norm_axis: int,
    ) -> EvaluatedTensor:
        """Reshape 1D channel vector ``param`` to broadcast along ``norm_axis`` of a ``rank``-D tensor.

        Args:
            param: 1D channel weight or buffer tensor.
            rank: Rank of the activation tensor.
            norm_axis: Normalized non-negative channel axis.

        Returns:
            EvaluatedTensor: Broadcast-compatible channel tensor.
        """
        if rank <= 1 or norm_axis == rank - 1:
            return param
        p_shape = parse_shape(param.shape)
        c_dim = p_shape[0] if (len(p_shape) > 0 and p_shape[0] is not None) else -1
        bcast = tuple(c_dim if i == norm_axis else 1 for i in range(rank))
        return ops.reshape(param, bcast)

    def _commit_moving_stat(
        self,
        slot_name: str,
        cur_buf: TensorLike,
        updated: EvaluatedTensor,
    ) -> None:
        """Update a moving-statistic buffer in-place in eager mode or functionally during tracing.

        Args:
            slot_name: Attribute name (``"moving_mean"`` or ``"moving_variance"``).
            cur_buf: Current buffer tensor or variable.
            updated: Newly computed moving average tensor.
        """
        if global_tracing_state.is_tracing or not msc_config.eager_mode:
            cur_w: WeightEntry = (
                cur_buf
                if isinstance(cur_buf, (Tensor, KerasTensor, Variable))
                else as_eager_tensor(cur_buf)
            )
            self._replace_own_weight(cur_w, updated)
            self._rebind_tracked_attr(slot_name, updated)
            return
        if isinstance(cur_buf, SupportsAssign):
            cur_buf.assign(updated)
        else:
            as_eager_tensor(cur_buf)[...] = as_eager_tensor(updated).data

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply batch normalization using batch statistics in training or moving statistics in inference.

        Args:
            inputs: Input tensor.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Batch-normalized tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        t_shape = parse_shape(t.shape)
        rank = len(t_shape)
        norm_axis = (self.axis if self.axis >= 0 else self.axis + rank) if rank > 0 else 0
        is_training = training is not None and bool(training) and self.trainable
        is_sym = isinstance(t, KerasTensor) and t.is_keras_symbolic

        if is_training:
            axes = tuple(i for i in range(rank) if i != norm_axis)
            mean = ops.mean(t, axis=axes, keepdims=True)
            var = ops.var(t, axis=axes, keepdims=True)
            out = ops.divide(ops.subtract(t, mean), ops.sqrt(ops.add(var, self.epsilon)))
            if not is_sym and self.moving_mean is not None and self.moving_variance is not None:
                mean_1d = ops.reshape(mean, (-1,))
                var_1d = ops.reshape(var, (-1,))
                new_mm = ops.add(
                    ops.multiply(_to_tensor(self.moving_mean), self.momentum),
                    ops.multiply(mean_1d, 1.0 - self.momentum),
                )
                new_mv = ops.add(
                    ops.multiply(_to_tensor(self.moving_variance), self.momentum),
                    ops.multiply(var_1d, 1.0 - self.momentum),
                )
                self._commit_moving_stat("moving_mean", self.moving_mean, new_mm)
                self._commit_moving_stat("moving_variance", self.moving_variance, new_mv)
        else:
            mm = self._broadcast_channel_param(_to_tensor(self.moving_mean), rank, norm_axis)
            mv = self._broadcast_channel_param(_to_tensor(self.moving_variance), rank, norm_axis)
            out = ops.divide(ops.subtract(t, mm), ops.sqrt(ops.add(mv, self.epsilon)))

        if self.scale and self.gamma is not None:
            g_bcast = self._broadcast_channel_param(_to_tensor(self.gamma), rank, norm_axis)
            out = ops.multiply(out, g_bcast)
        if self.center and self.beta is not None:
            b_bcast = self._broadcast_channel_param(_to_tensor(self.beta), rank, norm_axis)
            out = ops.add(out, b_bcast)
        return _wrap(out)


class GroupNormalization(Layer):
    """Group normalization layer.

    Group Normalization divides the channels into groups and computes
    within each group the mean and variance for normalization.
    Empirically, its accuracy is more stable than batch norm in a wide
    range of small batch sizes, if learning rate is adjusted linearly
    with batch sizes.

    Relation to Layer Normalization:
    If the number of groups is set to 1, then this operation becomes nearly
    identical to Layer Normalization (see Layer Normalization docs for details).

    Relation to Instance Normalization:
    If the number of groups is set to the input dimension (number of groups is
    equal to number of channels), then this operation becomes identical to
    Instance Normalization. You can achieve this via `groups=-1`.

    Args:
        groups: Integer, the number of groups for Group Normalization. Can be in
            the range `[1, N]` where N is the input dimension. The input
            dimension must be divisible by the number of groups.
            Defaults to 32.
        axis: Integer or List/Tuple. The axis or axes to normalize across.
            Typically, this is the features axis/axes. The left-out axes are
            typically the batch axis/axes. -1 is the last dimension in the
            input. Defaults to `-1`.
        epsilon: Small float added to variance to avoid dividing by zero.
            Defaults to 1e-3.
        center: If `True`, add offset of `beta` to normalized tensor.
            If `False`, `beta` is ignored. Defaults to `True`.
        scale: If `True`, multiply by `gamma`. If `False`, `gamma` is not used.
            When the next layer is linear (also e.g. `relu`), this can be
            disabled since the scaling will be done by the next layer.
            Defaults to `True`.
        beta_initializer: Initializer for the beta weight. Defaults to zeros.
        gamma_initializer: Initializer for the gamma weight. Defaults to ones.
        beta_regularizer: Optional regularizer for the beta weight. None by
            default.
        gamma_regularizer: Optional regularizer for the gamma weight. None by
            default.
        beta_constraint: Optional constraint for the beta weight.
            None by default.
        gamma_constraint: Optional constraint for the gamma weight. None by
            default.  Input shape: Arbitrary. Use the keyword argument
            `input_shape` (tuple of integers, does not include the samples
            axis) when using this layer as the first layer in a model.
            Output shape: Same shape as input.
        **kwargs: Base layer keyword arguments (e.g. `name` and `dtype`).

    Reference:

    - [Yuxin Wu & Kaiming He, 2018](https://arxiv.org/abs/1803.08494)

    """

    def __init__(
        self,
        groups: int = 32,
        axis: int = -1,
        epsilon: float = 1e-3,
        center: bool = True,
        scale: bool = True,
        beta_initializer: str = "zeros",
        gamma_initializer: str = "ones",
        beta_regularizer: TensorLike | None = None,
        gamma_regularizer: TensorLike | None = None,
        beta_constraint: TensorLike | None = None,
        gamma_constraint: TensorLike | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the GroupNormalization layer.

        Args:
            groups: Number of channel groups. Defaults to ``32``.
            axis: Channel axis. Defaults to ``-1``.
            epsilon: Small float added to variance to avoid division by zero.
            center: Whether to add a learnable ``beta`` offset.
            scale: Whether to multiply by a learnable ``gamma`` scale.
            beta_initializer: Initializer for ``beta`` weight.
            gamma_initializer: Initializer for ``gamma`` weight.
            beta_regularizer: Optional regularizer for ``beta`` weight.
            gamma_regularizer: Optional regularizer for ``gamma`` weight.
            beta_constraint: Optional constraint for ``beta`` weight.
            gamma_constraint: Optional constraint for ``gamma`` weight.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            beta_initializer,
            gamma_initializer,
            beta_regularizer,
            gamma_regularizer,
            beta_constraint,
            gamma_constraint,
        )
        super().__init__(**kwargs)
        self.groups = int(groups)
        self.axis = int(axis)
        self.epsilon = float(epsilon)
        self.center = bool(center)
        self.scale = bool(scale)
        self.gamma: TensorLike | None = None
        self.beta: TensorLike | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create optional ``gamma`` and ``beta`` weights for group normalization.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        if self.built:
            return
        parsed_shape = _parse_nested_shape(input_shape)
        dim = parsed_shape[self.axis]
        if self.scale:
            self.gamma = self.add_weight(shape=(dim,), initializer="ones", name="gamma")
        else:
            self.gamma = None
        if self.center:
            self.beta = self.add_weight(shape=(dim,), initializer="zeros", name="beta")
        else:
            self.beta = None
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply group normalization across ``self.groups`` channel groups.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Group-normalized tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)

        # permute channel to last
        rank = len(parse_shape(t.shape))
        if self.axis != -1 and self.axis != rank - 1:
            perm = list(range(rank))
            perm.append(perm.pop(self.axis))
            t = ops.permute(t, tuple(perm))

        shape = parse_shape(t.shape)
        channels = shape[-1] or 1
        prefix_shape = tuple(d if d is not None else -1 for d in shape[:-1])

        new_shape = prefix_shape + (self.groups, channels // self.groups)
        inputs_reshaped = ops.reshape(t, new_shape)

        axes_to_reduce = tuple(range(1, rank)) + (rank,)
        axes_to_reduce = tuple(i for i in axes_to_reduce if i != rank - 1)  # exclude groups

        mean = ops.mean(inputs_reshaped, axis=axes_to_reduce, keepdims=True)
        var = ops.var(inputs_reshaped, axis=axes_to_reduce, keepdims=True)

        out = ops.multiply(
            ops.subtract(inputs_reshaped, mean),
            ops.divide(_to_tensor(1.0), ops.sqrt(ops.add(var, _to_tensor(self.epsilon)))),
        )
        restore_shape = tuple(d if d is not None else -1 for d in shape)
        out = ops.reshape(out, restore_shape)

        if self.scale:
            out = ops.multiply(out, _to_tensor(self.gamma))
        if self.center:
            out = ops.add(out, _to_tensor(self.beta))

        if self.axis != -1 and self.axis != rank - 1:
            inv_perm = list(range(rank))
            inv_perm.insert(self.axis, inv_perm.pop(-1))
            out = ops.permute(out, tuple(inv_perm))

        return _wrap(out)


def _traced_last_axis_mean(sq: EvaluatedTensor, last_dim: int) -> EvaluatedTensor:
    """Compute ``mean(sq, axis=-1, keepdims=True)`` via balanced ``Slice`` + ``Add`` halving for WASM-SIMD multi-norm safety.

    Args:
        sq: Squared activation tensor whose trailing dimension has concrete size ``last_dim >= 1``.
        last_dim: Positive concrete integer size of the trailing dimension.

    Returns:
        EvaluatedTensor: Mean-square tensor with trailing dimension reduced to ``1``.
    """
    cur: EvaluatedTensor = sq
    width: int = last_dim
    acc_odd: EvaluatedTensor | None = None
    while width > 1:
        half_w = width // 2
        if width % 2 == 1:
            tail = cur[..., width - 1 : width]
            acc_odd = tail if acc_odd is None else ops.add(acc_odd, tail)
        cur = ops.add(cur[..., :half_w], cur[..., half_w : 2 * half_w])
        width = half_w
    total = cur if acc_odd is None else ops.add(cur, acc_odd)
    return ops.multiply(total, _to_tensor(1.0 / float(last_dim)))


class RMSNormalization(Layer):
    """Root Mean Square (RMS) Normalization layer.

    This layer normalizes the input tensor based on its RMS value.

    The Keras layer performs the operation as described in
    [Root Mean Square Layer Normalization](https://arxiv.org/pdf/1910.07467)
    by Biao Zhang et al.


    If `scale` is enabled, the layer will scale the normalized outputs via
    a learnable scaling factor.

    So, with scaling enabled, the normalization equations
    are as follows:

    Let the intermediate activations for a mini-batch to be the `inputs`.

    ```python
    rms_normalization(x) = x * rsqrt(mean(square(x))) * scale
    ```

    For example:

    >>> layer = keras.layers.RMSNormalization()
    >>> layer.build([5, 20, 30, 10])
    >>> print(layer.scale.shape)
    (10,)
    >>> layer(np.random.rand(1, 10)).numpy()
    array([[0.35098287, 1.0495652 , 1.4645109 , 1.2944688 , 0.31124955,
            1.2768592 , 1.184331  , 0.17474432, 0.49955517, 1.2428929 ]],
        dtype=float32)

    Args:
        axis: int. The axis on which to perform the normalization.
        epsilon: float. A small number to add to avoid division by zero.

    """

    def __init__(
        self,
        axis: int = -1,
        epsilon: float = 1e-6,
        center: bool = False,
        scale: bool = True,
        zero_centered: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the RMSNormalization layer.

        Args:
            axis: Axis along which RMS normalization is computed. Defaults to ``-1``.
            epsilon: Small float added to mean square for numerical stability.
            center: Whether to add a learnable ``beta`` offset.
            scale: Whether to multiply by a learnable ``gamma`` scale.
            zero_centered: Whether to scale by ``(1.0 + gamma)`` (Gemma style) instead of ``gamma``.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.axis = int(axis)
        self.epsilon = float(epsilon)
        self.center = bool(center)
        self.scale = bool(scale)
        self.zero_centered: bool = bool(zero_centered)
        self.gamma: TensorLike | None = None
        self.beta: TensorLike | None = None

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``RMSNormalization``.

        Returns:
            ConfigDict: Layer configuration dictionary.
        """
        config = super().get_config()
        config.update(
            {
                "axis": self.axis,
                "epsilon": self.epsilon,
                "center": self.center,
                "scale": self.scale,
                "zero_centered": self.zero_centered,
            }
        )
        return config

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create optional ``gamma`` and ``beta`` weights for RMS normalization.

        Args:
            input_shape: Shape tuple of the input tensor.
        """
        if self.built:
            return
        parsed_shape = _parse_nested_shape(input_shape)
        dim = parsed_shape[self.axis]
        if self.scale:
            gamma_init = "zeros" if self.zero_centered else "ones"
            self.gamma = self.add_weight(shape=(dim,), initializer=gamma_init, name="gamma")
        else:
            self.gamma = None
        if self.center:
            self.beta = self.add_weight(shape=(dim,), initializer="zeros", name="beta")
        else:
            self.beta = None
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply RMS normalization to ``inputs``.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: RMS-normalized tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        sq = ops.multiply(t, t)
        t_raw_shape = t.shape or ()
        rank = len(t_raw_shape)
        norm_ax = (
            (self.axis if self.axis >= 0 else self.axis + rank)
            if isinstance(self.axis, int)
            else -1
        )
        last_d = t_raw_shape[-1] if rank > 0 else None
        if (
            global_tracing_state.is_tracing
            and rank > 0
            and norm_ax == rank - 1
            and isinstance(last_d, int)
            and not isinstance(last_d, bool)
            and last_d > 0
        ):
            variance = _traced_last_axis_mean(sq, last_d)
        else:
            variance = ops.mean(sq, axis=self.axis, keepdims=True)
        out = ops.multiply(
            t,
            ops.divide(_to_tensor(1.0), ops.sqrt(ops.add(variance, _to_tensor(self.epsilon)))),
        )

        is_sym_rms = isinstance(t, KerasTensor) and t.is_keras_symbolic
        ax_d = t_raw_shape[norm_ax] if 0 <= norm_ax < rank else None
        bcast_shape: tuple[int, ...] | None = (
            tuple(ax_d if i == norm_ax else 1 for i in range(rank))
            if not is_sym_rms
            and rank > 1
            and isinstance(ax_d, int)
            and not isinstance(ax_d, bool)
            and ax_d > 0
            else None
        )
        if self.scale:
            gamma_t = _to_tensor(self.gamma)
            eff_scale = ops.add(_to_tensor(1.0), gamma_t) if self.zero_centered else gamma_t
            if bcast_shape is not None:
                eff_scale = ops.reshape(eff_scale, bcast_shape)
            out = ops.multiply(out, eff_scale)
        if self.center:
            beta_t = _to_tensor(self.beta)
            if bcast_shape is not None:
                beta_t = ops.reshape(beta_t, bcast_shape)
            out = ops.add(out, beta_t)

        return _wrap(out)


class UnitNormalization(Layer):
    """Unit normalization layer.

    Normalize a batch of inputs so that each input in the batch has a L2 norm
    equal to 1 (across the axes specified in `axis`).

    Example:
    >>> data = np.arange(6).reshape(2, 3)
    >>> normalized_data = keras.layers.UnitNormalization()(data)
    >>> np.sum(normalized_data[0, :] ** 2)
    1.0

    Args:
        axis: Integer or list/tuple. The axis or axes to normalize across.
            Typically, this is the features axis or axes. The left-out axes are
            typically the batch axis or axes. `-1` is the last dimension
            in the input. Defaults to `-1`.

    """

    def __init__(
        self,
        axis: int | Sequence[int] = -1,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the UnitNormalization layer.

        Args:
            axis: Axis or axes to L2-normalize across. Defaults to ``-1``.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.axis = axis

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Normalize ``inputs`` to unit L2 norm along ``self.axis``.

        Args:
            inputs: Input tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Unit-normalized tensor.
        """
        _ = args, kwargs
        t = _as_eval_tensor(inputs)
        norm = ops.sqrt(ops.sum(ops.square(t), axis=self.axis, keepdims=True))
        out = ops.divide(t, ops.maximum(norm, _to_tensor(1e-7)))
        return _wrap(out)


@runtime_checkable
class _HasKernelProtocol(Protocol):
    """Protocol for layers carrying a ``kernel`` weight attribute."""

    kernel: TensorLike | None


class SpectralNormalization(Wrapper):
    """Performs spectral normalization on the weights of a target layer.

    This wrapper controls the Lipschitz constant of the weights of a layer by
    constraining their spectral norm, which can stabilize the training of GANs.

    Args:
        layer: A `keras.layers.Layer` instance that
            has either a `kernel` (e.g. `Conv2D`, `Dense`...)
            or an `embeddings` attribute (`Embedding` layer).
        power_iterations: int, the number of iterations during normalization.
        **kwargs: Base wrapper keyword arguments.

    Examples:
    Wrap `keras.layers.Conv2D`:
    >>> x = np.random.rand(1, 10, 10, 1)
    >>> conv2d = SpectralNormalization(keras.layers.Conv2D(2, 2))
    >>> y = conv2d(x)
    >>> y.shape
    (1, 9, 9, 2)

    Wrap `keras.layers.Dense`:
    >>> x = np.random.rand(1, 10, 10, 1)
    >>> dense = SpectralNormalization(keras.layers.Dense(10))
    >>> y = dense(x)
    >>> y.shape
    (1, 10, 10, 10)

    Reference:

    - [Spectral Normalization for GAN](https://arxiv.org/abs/1802.05957).

    """

    normalized_weights: TensorLike | None = None

    def __init__(
        self,
        layer: Layer,
        power_iterations: int = 1,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the SpectralNormalization wrapper layer.

        Args:
            layer: Wrapped ``Layer`` instance containing a ``kernel`` weight.
            power_iterations: Number of power iterations to approximate the spectral norm.
            **kwargs: Base wrapper layer keyword arguments.
        """
        super().__init__(layer=layer, **kwargs)
        self.power_iterations = int(power_iterations)
        self.u: TensorLike | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Build the wrapped layer and allocate the ``vector_u`` singular vector weight.

        Args:
            input_shape: Input tensor shape tuple.
        """
        if self.built:
            return
        self.layer.build(input_shape)

        if isinstance(self.layer, _HasKernelProtocol) and self.layer.kernel is not None:
            k_shape = (
                parse_shape(self.layer.kernel.shape)
                if isinstance(self.layer.kernel, ShapeCarrierProtocol)
                else ()
            )
            last_dim = k_shape[-1] if k_shape else None
            shape: ShapeTuple = (1, last_dim)
            self.u = self.add_weight(
                shape=shape,
                initializer="random_normal",
                trainable=False,
                name="vector_u",
            )

            if self.u in self._weights:
                self._weights.remove(self.u)
                self.layer._weights.insert(1, self.u)

        self.built = True

    def normalize_weights(self) -> None:
        """Normalize the wrapped layer's ``kernel`` in-place using power iteration."""
        if (
            not isinstance(self.layer, _HasKernelProtocol)
            or self.layer.kernel is None
            or self.u is None
        ):
            return
        w = _to_tensor(self.layer.kernel)
        w_shape = parse_int_shape(w.shape)
        out_dim = w_shape[-1]
        in_dim = 1
        for d in w_shape[:-1]:
            in_dim *= d
        w_mat = ops.reshape(w, (in_dim, out_dim))
        u_vec = _to_tensor(self.u)
        v_raw = ops.matmul(u_vec, ops.transpose(w_mat))
        v_norm = ops.sqrt(ops.sum(ops.square(v_raw)))
        v_vec = ops.divide(v_raw, ops.maximum(v_norm, _to_tensor(1e-12)))
        u_raw = ops.matmul(v_vec, w_mat)
        u_norm = ops.sqrt(ops.sum(ops.square(u_raw)))
        u_vec = ops.divide(u_raw, ops.maximum(u_norm, _to_tensor(1e-12)))
        sigma = ops.matmul(ops.matmul(v_vec, w_mat), ops.transpose(u_vec))
        w_norm = ops.reshape(ops.divide(w_mat, ops.maximum(sigma, _to_tensor(1e-12))), w_shape)
        self.u = u_vec
        self.layer.kernel = w_norm

    def call(
        self,
        inputs: NestedTensorLike,
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the wrapped layer on ``inputs``, applying power iteration when ``training=True``.

        Args:
            inputs: Input tensor.
            training: Optional boolean indicating whether the layer is in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments forwarded to the wrapped layer.

        Returns:
            TensorLike: Output tensor from the wrapped layer.
        """
        _ = args
        t = _as_eval_tensor(inputs)
        if training:
            self.normalize_weights()
        return _wrap(self.layer(t, training=training, **kwargs))
