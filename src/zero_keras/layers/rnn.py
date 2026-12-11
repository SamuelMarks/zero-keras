"""Recurrent neural network layers (`RNN`, `SimpleRNN`, `LSTM`, `GRU`, `ConvLSTM1D/2D/3D`, `Bidirectional`, `TimeDistributed`) for zero_keras."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, runtime_checkable

import ml_switcheroo_compiler.ops as msc_ops
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.configs import ConvConfig

from zero_keras import ops
from zero_keras.activations import ActivationCallable, _to_tensor, _wrap, linear
from zero_keras.activations import get as get_activation
from zero_keras.core_layers import (
    DTypePolicy,
    KerasTensor,
    Layer,
    NestedShapeLike,
    NestedTensorLike,
    Variable,
)
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ActivationSpec,
    ConfigValue,
    ConstraintSpec,
    DataFormatSpec,
    DTypeLike,
    EvaluatedTensor,
    InitializerSpec,
    RegularizerSpec,
    ShapeLike,
    ShapeTuple,
    SupportsShapeAndDType,
    SupportsUnderlyingTensor,
    TensorLike,
    parse_dtype_str,
    parse_int_shape,
    parse_shape,
)


def _as_eval_tensor(inputs: NestedTensorLike | ConfigValue) -> EvaluatedTensor:
    """Convert ``NestedTensorLike | ConfigValue`` input into an ``EvaluatedTensor``.

    Args:
        inputs: Input tensor or configuration value passed to an RNN layer.

    Returns:
        EvaluatedTensor: Converted backend or symbolic tensor.
    """
    return _to_tensor(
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
        else ([_as_eval_tensor(x) for x in inputs] if isinstance(inputs, (list, tuple)) else None)
    )


def _wrap_optional(x: TensorLike | ConfigValue) -> EvaluatedTensor:
    """Wrap an optional tensor or backend operation result into an ``EvaluatedTensor``.

    Args:
        x: Output value from a recurrent operation.

    Returns:
        EvaluatedTensor: Wrapped ``KerasTensor`` or eager ``Tensor``.
    """
    return _wrap(
        x
        if isinstance(
            x,
            (
                Tensor,
                KerasTensor,
                Variable,
                SupportsShapeAndDType,
                int,
                float,
                bool,
                complex,
                bytes,
            ),
        )
        else 0.0
    )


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


def _run_conv_general_dilated(
    lhs: EvaluatedTensor,
    rhs: EvaluatedTensor,
    config: ConvConfig,
) -> EvaluatedTensor:
    """Execute general dilated convolution eagerly with ``ConvConfig`` or symbolically.

    Args:
        lhs: Input activation tensor.
        rhs: Filter kernel tensor.
        config: Convolution dimension numbers, stride, dilation, and padding configuration.

    Returns:
        EvaluatedTensor: Convolved eager ``Tensor`` or symbolic ``KerasTensor``.
    """
    return (
        ops.conv_general_dilated(lhs, rhs)
        if isinstance(lhs, KerasTensor) or isinstance(rhs, KerasTensor)
        else as_eager_tensor(
            msc_ops.conv_general_dilated(as_eager_tensor(lhs), as_eager_tensor(rhs), config)
        )
    )


def _invoke_cell_factory(
    ctor: Callable[..., Layer],
    args: Sequence[Layer | TensorLike | ConfigValue],
    kwargs: Mapping[str, ConfigValue | TensorLike | DTypePolicy],
) -> Layer:
    """Instantiate an RNN cell class dynamically with ``args`` and ``kwargs``.

    Args:
        ctor: Cell class constructor callable.
        args: Positional constructor arguments.
        kwargs: Keyword constructor arguments.

    Returns:
        Layer: Instantiated RNN cell layer.
    """
    return ctor(*args, **kwargs)


def _invoke_rnn_factory(
    ctor: Callable[..., Layer],
    args: Sequence[Layer | TensorLike | ConfigValue],
    kwargs: Mapping[str, ConfigValue | TensorLike | DTypePolicy],
) -> Layer:
    """Instantiate an ``RNN`` or sequence ``Layer`` subclass dynamically with ``args`` and ``kwargs``.

    Args:
        ctor: RNN or sequence layer class constructor callable.
        args: Positional constructor arguments.
        kwargs: Keyword constructor arguments.

    Returns:
        Layer: Instantiated backward sequence layer.
    """
    return ctor(*args, **kwargs)


@runtime_checkable
class _HasReturnFlagsProtocol(Protocol):
    """Protocol for sequence layers exposing ``return_sequences`` and ``return_state``."""

    return_sequences: bool
    return_state: bool


@runtime_checkable
class _HasGoBackwardsProtocol(Protocol):
    """Protocol for sequence layers exposing a mutable ``go_backwards`` flag."""

    go_backwards: bool


@runtime_checkable
class _HasStateSizeProtocol(Protocol):
    """Protocol for RNN cells exposing a ``state_size`` attribute."""

    state_size: int | Sequence[int | ShapeTuple] | TensorLike


@runtime_checkable
class _HasUnitsProtocol(Protocol):
    """Protocol for RNN layers or cells exposing a ``units`` attribute."""

    units: int


@runtime_checkable
class _HasCellProtocol(Protocol):
    """Protocol for RNN layers exposing a ``cell`` attribute."""

    cell: Layer


@runtime_checkable
class _HasArgsProtocol(Protocol):
    """Protocol for layers storing constructor ``args``."""

    args: tuple[TensorLike, ...]


class RNN(Layer):
    """Base class for recurrent layers.

    Args:
        cell: A RNN cell instance or a list of RNN cell instances.
            A RNN cell is a class that has:
            - A `call(input_at_t, states_at_t)` method, returning
            `(output_at_t, states_at_t_plus_1)`. The call method of the
            cell can also take the optional argument `constants`, see
            section "Note on passing external constants" below.
            - A `state_size` attribute. This can be a single integer
            (single state) in which case it is the size of the recurrent
            state. This can also be a list/tuple of integers
            (one size per state).
            - A `output_size` attribute, a single integer.
            - A `get_initial_state(batch_size=None)`
            method that creates a tensor meant to be fed to `call()` as the
            initial state, if the user didn't specify any initial state
            via other means. The returned initial state should have
            shape `(batch_size, cell.state_size)`.
            The cell might choose to create a tensor full of zeros,
            or other values based on the cell's implementation.
            `inputs` is the input tensor to the RNN layer, with shape
            `(batch_size, timesteps, features)`.
            If this method is not implemented
            by the cell, the RNN layer will create a zero filled tensor
            with shape `(batch_size, cell.state_size)`.
            In the case that `cell` is a list of RNN cell instances, the cells
            will be stacked on top of each other in the RNN, resulting in an
            efficient stacked RNN.
        return_sequences: Boolean (default `False`). Whether to return the last
            output in the output sequence, or the full sequence.
        return_state: Boolean (default `False`).
            Whether to return the last state in addition to the output.
        go_backwards: Boolean (default `False`).
            If `True`, process the input sequence backwards and return the
            reversed sequence.
        stateful: Boolean (default `False`). If True, the last state
            for each sample at index `i` in a batch will be used as initial
            state for the sample of index `i` in the following batch.
        unroll: Boolean (default `False`).
            If True, the network will be unrolled, else a symbolic loop will be
            used. Unrolling can speed-up a RNN, although it tends to be more
            memory-intensive. Unrolling is only suitable for short sequences.
        zero_output_for_mask: Boolean (default `False`).
            Whether the output should use zeros for the masked timesteps.
            Note that this field is only used when `return_sequences`
            is `True` and `mask` is provided.
            It can useful if you want to reuse the raw output sequence of
            the RNN without interference from the masked timesteps, e.g.,
            merging bidirectional RNNs.

    Call arguments:
        sequences: A 3-D tensor with shape `(batch_size, timesteps, features)`.
        initial_state: List of initial state tensors to be passed to the first
            call of the cell.
        mask: Binary tensor of shape `[batch_size, timesteps]`
            indicating whether a given timestep should be masked.
            An individual `True` entry indicates that the corresponding
            timestep should be utilized, while a `False` entry indicates
            that the corresponding timestep should be ignored.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode. This argument is passed
            to the cell when calling it.
            This is for use with cells that use dropout.

    Output shape:

    - If `return_state`: a list of tensors. The first tensor is
    the output. The remaining tensors are the last states,
    each with shape `(batch_size, state_size)`, where `state_size` could
    be a high dimension tensor shape.
    - If `return_sequences`: 3D tensor with shape
    `(batch_size, timesteps, output_size)`.

    Masking:

    This layer supports masking for input data with a variable number
    of timesteps. To introduce masks to your data,
    use a `keras.layers.Embedding` layer with the `mask_zero` parameter
    set to `True`.

    Note on using statefulness in RNNs:

    You can set RNN layers to be 'stateful', which means that the states
    computed for the samples in one batch will be reused as initial states
    for the samples in the next batch. This assumes a one-to-one mapping
    between samples in different successive batches.

    To enable statefulness:

    - Specify `stateful=True` in the layer constructor.
    - Specify a fixed batch size for your model, by passing
        `batch_size=...` to the `Input` layer(s) of your model.
        Remember to also specify the same `batch_size=...` when
        calling `fit()`, or otherwise use a generator-like
        data source like a `keras.utils.PyDataset` or a
        `tf.data.Dataset`.
    - Specify `shuffle=False` when calling `fit()`, since your
        batches are expected to be temporally ordered.

    To reset the states of your model, call `.reset_state()` on either
    a specific layer, or on your entire model.

    Note on specifying the initial state of RNNs:

    You can specify the initial state of RNN layers symbolically by
    calling them with the keyword argument `initial_state`. The value of
    `initial_state` should be a tensor or list of tensors representing
    the initial state of the RNN layer.

    You can specify the initial state of RNN layers numerically by
    calling `reset_state()` with the keyword argument `states`. The value of
    `states` should be a numpy array or list of numpy arrays representing
    the initial state of the RNN layer.

    Examples:
    ```python
    from zero_keras.layers import RNN
    from zero_keras import ops

    # First, let's define a RNN Cell, as a layer subclass.
    class MinimalRNNCell(keras.Layer):

        def __init__(self, units, **kwargs):
            super().__init__(**kwargs)
            self.units = units
            self.state_size = units

        def build(self, input_shape):
            self.kernel = self.add_weight(shape=(input_shape[-1], self.units),
                                          initializer='uniform',
                                          name='kernel')
            self.recurrent_kernel = self.add_weight(
                shape=(self.units, self.units),
                initializer='uniform',
                name='recurrent_kernel')

        def call(self, inputs, states):
            prev_output = states[0]
            h = ops.matmul(inputs, self.kernel)
            output = h + ops.matmul(prev_output, self.recurrent_kernel)
            return output, [output]

    # Let's use this cell in a RNN layer:

    cell = MinimalRNNCell(32)
    x = keras.Input((None, 5))
    layer = RNN(cell)
    y = layer(x)

    # Here's how to use the cell to build a stacked RNN:

    cells = [MinimalRNNCell(32), MinimalRNNCell(64)]
    x = keras.Input((None, 5))
    layer = RNN(cells)
    y = layer(x)
    ```

    """

    get_initial_state: TensorLike | None = None
    inner_loop: TensorLike | None = None
    reset_state: TensorLike | None = None

    def __init__(
        self,
        cell: Layer,
        return_sequences: bool = False,
        return_state: bool = False,
        go_backwards: bool = False,
        stateful: bool = False,
        unroll: bool = False,
        zero_output_for_mask: bool = False,
        time_major: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the base RNN layer.

        Args:
            cell: Recurrent cell instance processing a single timestep.
            return_sequences: Whether to return the full output sequence or only the last step.
            return_state: Whether to return the final cell state(s) alongside the output.
            go_backwards: Whether to process the input sequence in reverse order.
            stateful: Whether the final state of each batch is reused as the next initial state.
            unroll: Whether to unroll the recurrent loop symbolically.
            zero_output_for_mask: Whether masked timesteps output zeros.
            time_major: Whether the time dimension is the first dimension (``(time, batch, ...)``).
            **kwargs: Base layer keyword arguments.
        """
        _ = zero_output_for_mask
        super().__init__(**kwargs)
        self.cell = cell
        self.return_sequences = bool(return_sequences)
        self.return_state = bool(return_state)
        self.go_backwards = bool(go_backwards)
        self.stateful = bool(stateful)
        self.unroll = bool(unroll)
        self.time_major = bool(time_major)
        self.states: tuple[EvaluatedTensor, ...] | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Build the underlying RNN cell for ``input_shape``.

        Args:
            input_shape: Shape tuple of the input sequence tensor.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        step_input_shape: ShapeTuple = (
            (parsed[0],) + tuple(parsed[2:]) if len(parsed) >= 2 else parsed
        )
        self.cell.build(step_input_shape)
        self.built = True

    def reset_states(self, states: TensorLike | None = None) -> None:
        """Reset the stateful hidden state(s) of the RNN layer.

        Args:
            states: Optional replacement state tensor or tuple of state tensors.
        """
        if self.states is not None:
            if states is None:
                self.states = tuple(
                    ops.zeros(parse_int_shape(s.shape), dtype=s.dtype) for s in self.states
                )
            else:
                self.states = (
                    tuple(_as_eval_tensor(s) for s in states)
                    if isinstance(states, (tuple, list))
                    else (_as_eval_tensor(states),)
                )
        else:
            self.states = None

    def call(
        self,
        inputs: NestedTensorLike,
        initial_state: TensorLike | ConfigValue = None,
        mask: TensorLike | ConfigValue = None,
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the recurrent cell across all timesteps of ``inputs``.

        Args:
            inputs: Sequence tensor of shape ``(batch, timesteps, ...)`` or ``(timesteps, batch, ...)``.
            initial_state: Optional initial state tensor(s).
            mask: Optional boolean timestep mask.
            training: Whether the layer is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments forwarded to the cell.

        Returns:
            TensorLike: Final output or full sequence, optionally accompanied by final state(s).
        """
        _ = mask, args
        inputs_t = _as_eval_tensor(inputs)

        if initial_state is None:
            if self.stateful and self.states is not None:
                init_states = self.states
            else:
                in_dims = parse_shape(inputs_t.shape)
                raw_bs = (
                    (in_dims[1] if len(in_dims) > 1 else None)
                    if self.time_major
                    else (in_dims[0] if len(in_dims) > 0 else None)
                )
                batch_size: int = raw_bs if raw_bs is not None else 1
                if isinstance(self.cell, _HasStateSizeProtocol):
                    state_size = self.cell.state_size
                    if isinstance(state_size, int) and not isinstance(state_size, bool):
                        init_states = (ops.zeros((batch_size, state_size), dtype=inputs_t.dtype),)
                    else:

                        def _get_shape(
                            s: int | ShapeTuple | TensorLike,
                        ) -> tuple[int, ...]:
                            """Compute the concrete state shape for a state size descriptor.

                            Args:
                                s: Integer state size or spatial shape tuple.

                            Returns:
                                tuple[int, ...]: Full batch + state shape tuple.
                            """
                            return (
                                (batch_size,)
                                + tuple(int(d) if isinstance(d, int) else 1 for d in s)
                                if isinstance(s, (tuple, list))
                                else (batch_size, int(s) if isinstance(s, int) else 1)
                            )

                        seq_ss: Sequence[int | ShapeTuple | TensorLike] = (
                            state_size if isinstance(state_size, (tuple, list)) else (state_size,)
                        )
                        init_states = tuple(
                            ops.zeros(_get_shape(s), dtype=inputs_t.dtype) for s in seq_ss
                        )
                else:
                    cell_units = self.cell.units if isinstance(self.cell, _HasUnitsProtocol) else 1
                    init_states = (ops.zeros((batch_size, cell_units), dtype=inputs_t.dtype),)
                if self.stateful:
                    self.states = init_states
        else:
            init_states = (
                tuple(_as_eval_tensor(s) for s in initial_state)
                if isinstance(initial_state, (tuple, list))
                else (_as_eval_tensor(initial_state),)
            )

        def cell_fn(step_inputs: TensorLike, state: TensorLike) -> TensorLike:
            """Invoke ``self.cell`` on a single timestep slice.

            Args:
                step_inputs: Single-timestep input tensor.
                state: Current cell state tensor(s).

            Returns:
                TensorLike: Tuple of ``(step_output, next_state)``.
            """
            cell_res = self.cell(step_inputs, state, training=training, **kwargs)
            res_seq: Sequence[TensorLike] = (
                cell_res if isinstance(cell_res, (tuple, list)) else (cell_res, ())
            )
            out_step: TensorLike = res_seq[0] if len(res_seq) > 0 else as_eager_tensor(0.0)
            raw_ns: TensorLike = res_seq[1] if len(res_seq) > 1 else ()
            new_state_tuple: tuple[TensorLike, ...] = (
                tuple(raw_ns) if isinstance(raw_ns, (tuple, list)) else (raw_ns,)
            )
            return out_step, new_state_tuple

        rnn_res = ops.rnn(
            inputs_t,
            init_states,
            cell_fn,
            time_major=self.time_major,
            go_backwards=self.go_backwards,
        )
        rnn_seq: Sequence[TensorLike] = (
            rnn_res if isinstance(rnn_res, (tuple, list)) else (rnn_res, ())
        )
        outputs = _as_eval_tensor(rnn_seq[0] if len(rnn_seq) > 0 else 0.0)
        raw_final: TensorLike = rnn_seq[1] if len(rnn_seq) > 1 else ()
        final_state: tuple[EvaluatedTensor, ...] = (
            tuple(_as_eval_tensor(s) for s in raw_final)
            if isinstance(raw_final, (tuple, list))
            else (_as_eval_tensor(raw_final),)
        )

        if not self.return_sequences:
            outputs = _as_eval_tensor(outputs[-1] if self.time_major else outputs[:, -1, :])

        if self.return_state:
            if len(final_state) == 1:
                return _wrap(outputs), _wrap(final_state[0])
            return _wrap(outputs), *[_wrap(s) for s in final_state]

        return _wrap(outputs)


class SimpleRNNCell(Layer):
    """Cell class for SimpleRNN.

    This class processes one step within the whole time sequence input, whereas
    `keras.layer.SimpleRNN` processes the whole sequence.

    Args:
        units: Positive integer, dimensionality of the output space.
        activation: Activation function to use.
            Default: hyperbolic tangent (`tanh`).
            If you pass `None`, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        use_bias: Boolean, (default `True`), whether the layer
            should use a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs. Default:
            `"glorot_uniform"`.
        recurrent_initializer: Initializer for the `recurrent_kernel`
            weights matrix, used for the linear transformation
            of the recurrent state. Default: `"orthogonal"`.
        bias_initializer: Initializer for the bias vector. Default: `"zeros"`.
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_regularizer: Regularizer function applied to the bias vector.
            Default: `None`.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_constraint: Constraint function applied to the bias vector.
            Default: `None`.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs. Default: 0.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state. Default: 0.
        seed: Random seed for dropout.

    Call arguments:
        sequence: A 2D tensor, with shape `(batch, features)`.
        states: A 2D tensor with shape `(batch, units)`, which is the state
            from the previous time step.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode. Only relevant when `dropout` or
            `recurrent_dropout` is used.

    Example:
    ```python
    inputs = np.random.random([32, 10, 8]).astype(np.float32)
    rnn = keras.layers.RNN(keras.layers.SimpleRNNCell(4))
    output = rnn(inputs)  # The output has shape `(32, 4)`.
    rnn = keras.layers.RNN(
        keras.layers.SimpleRNNCell(4),
        return_sequences=True,
        return_state=True
    )
    # whole_sequence_output has shape `(32, 10, 4)`.
    # final_state has shape `(32, 4)`.
    whole_sequence_output, final_state = rnn(inputs)
    ```

    """

    get_dropout_mask: TensorLike | None = None
    get_initial_state: TensorLike | None = None
    get_recurrent_dropout_mask: TensorLike | None = None
    reset_dropout_mask: TensorLike | None = None
    reset_recurrent_dropout_mask: TensorLike | None = None

    def __init__(
        self,
        units: int,
        activation: ActivationSpec = "tanh",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        seed: int | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the SimpleRNNCell.

        Args:
            units: Dimensionality of the hidden state space.
            activation: Activation function applied to the recurrent update.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` matrix.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            seed: Optional random seed.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            dropout,
            recurrent_dropout,
            seed,
        )
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = _resolve_activation(activation)
        self.use_bias = bool(use_bias)
        self.state_size = self.units
        self.kernel_initializer = kernel_initializer
        self.recurrent_initializer = recurrent_initializer
        self.bias_initializer = bias_initializer
        self.kernel: EvaluatedTensor | None = None
        self.recurrent_kernel: EvaluatedTensor | None = None
        self.bias: EvaluatedTensor | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create ``kernel``, ``recurrent_kernel``, and optional ``bias`` weights.

        Args:
            input_shape: Shape tuple ``(batch, features)`` of a single timestep input.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        input_dim = parsed[-1] if len(parsed) > 0 else None
        if self.kernel is None:
            self.kernel = self.add_weight(
                shape=(input_dim, self.units),
                initializer=self.kernel_initializer,
                name="kernel",
            )
        if self.recurrent_kernel is None:
            self.recurrent_kernel = self.add_weight(
                shape=(self.units, self.units),
                initializer=self.recurrent_initializer,
                name="recurrent_kernel",
            )
        if self.use_bias and self.bias is None:
            self.bias = self.add_weight(
                shape=(self.units,), initializer=self.bias_initializer, name="bias"
            )
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        states: Sequence[TensorLike] | TensorLike | ConfigValue = (),
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> tuple[TensorLike, TensorLike]:
        """Compute one timestep of SimpleRNN: ``h_t = activation(x_t W + h_{t-1} U + b)``.

        Args:
            inputs: Single-timestep input tensor of shape ``(batch, features)``.
            states: Previous hidden state tensor or sequence ``[h_{t-1}]``.
            training: Whether the cell is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            tuple[TensorLike, TensorLike]: Output tensor and new hidden state tensor.
        """
        _ = training, args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not self.built:
            self.build(parse_shape(inputs_t.shape))

        prev_output = (
            _as_eval_tensor(states[0] if len(states) > 0 else 0.0)
            if isinstance(states, (tuple, list))
            else _as_eval_tensor(states)
        )

        h = ops.dot(inputs_t, _to_tensor(self.kernel))
        h = ops.add(h, ops.dot(prev_output, _to_tensor(self.recurrent_kernel)))
        if self.use_bias:
            h = ops.add(h, _to_tensor(self.bias))

        h_out: TensorLike = self.activation(h) if self.activation is not None else h

        return _wrap(h_out), _wrap(h_out)


class SimpleRNN(RNN):
    """Fully-connected RNN where the output is to be fed back as the new input.

    Args:
        units: Positive integer, dimensionality of the output space.
        activation: Activation function to use.
            Default: hyperbolic tangent (`tanh`).
            If you pass None, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        use_bias: Boolean, (default `True`), whether the layer uses
            a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs. Default:
            `"glorot_uniform"`.
        recurrent_initializer: Initializer for the `recurrent_kernel`
            weights matrix, used for the linear transformation of the recurrent
            state.  Default: `"orthogonal"`.
        bias_initializer: Initializer for the bias vector. Default: `"zeros"`.
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_regularizer: Regularizer function applied to the bias vector.
            Default: `None`.
        activity_regularizer: Regularizer function applied to the output of the
            layer (its "activation"). Default: `None`.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix.  Default: `None`.
        bias_constraint: Constraint function applied to the bias vector.
            Default: `None`.
        dropout: Float between 0 and 1.
            Fraction of the units to drop for the linear transformation
            of the inputs. Default: 0.
        recurrent_dropout: Float between 0 and 1.
            Fraction of the units to drop for the linear transformation of the
            recurrent state. Default: 0.
        return_sequences: Boolean. Whether to return the last output
            in the output sequence, or the full sequence. Default: `False`.
        return_state: Boolean. Whether to return the last state
            in addition to the output. Default: `False`.
        go_backwards: Boolean (default: `False`).
            If `True`, process the input sequence backwards and return the
            reversed sequence.
        stateful: Boolean (default: `False`). If `True`, the last state
            for each sample at index i in a batch will be used as the
            initial state for the sample of index i in the following batch.
        unroll: Boolean (default: `False`).
            If `True`, the network will be unrolled,
            else a symbolic loop will be used.
            Unrolling can speed-up an RNN,
            although it tends to be more memory-intensive.
            Unrolling is only suitable for short sequences.

    Call arguments:
        sequence: A 3D tensor, with shape `[batch, timesteps, feature]`.
        mask: Binary tensor of shape `[batch, timesteps]` indicating whether
            a given timestep should be masked. An individual `True` entry
            indicates that the corresponding timestep should be utilized,
            while a `False` entry indicates that the corresponding timestep
            should be ignored.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode.
            This argument is passed to the cell when calling it.
            This is only relevant if `dropout` or `recurrent_dropout` is used.
        initial_state: List of initial state tensors to be passed to the first
            call of the cell.

    Example:
    ```python
    inputs = np.random.random((32, 10, 8))
    simple_rnn = keras.layers.SimpleRNN(4)
    output = simple_rnn(inputs)  # The output has shape `(32, 4)`.
    simple_rnn = keras.layers.SimpleRNN(
        4, return_sequences=True, return_state=True
    )
    # whole_sequence_output has shape `(32, 10, 4)`.
    # final_state has shape `(32, 4)`.
    whole_sequence_output, final_state = simple_rnn(inputs)
    ```

    """

    activation: ActivationSpec = "tanh"
    bias_constraint: TensorLike | None = None
    bias_initializer: InitializerSpec = "zeros"
    bias_regularizer: TensorLike | None = None
    dropout: float = 0.0
    kernel_constraint: TensorLike | None = None
    kernel_initializer: InitializerSpec = "glorot_uniform"
    kernel_regularizer: TensorLike | None = None
    recurrent_constraint: TensorLike | None = None
    recurrent_dropout: float = 0.0
    recurrent_initializer: InitializerSpec = "orthogonal"
    recurrent_regularizer: TensorLike | None = None
    units: int = 0
    use_bias: bool = True

    def __init__(
        self,
        units: int,
        activation: ActivationSpec = "tanh",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        activity_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        return_sequences: bool = False,
        return_state: bool = False,
        go_backwards: bool = False,
        stateful: bool = False,
        unroll: bool = False,
        seed: int | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the SimpleRNN layer.

        Args:
            units: Dimensionality of the output space.
            activation: Activation function to use. Defaults to ``"tanh"``.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` matrix.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            activity_regularizer: Optional regularizer for layer output activity.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            return_sequences: Whether to return the full output sequence or only the last step.
            return_state: Whether to return the final hidden state alongside the output.
            go_backwards: Whether to process the input sequence backwards.
            stateful: Whether the final state of each batch is reused as the next initial state.
            unroll: Whether to unroll the recurrent loop symbolically.
            seed: Optional random seed.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            kernel_initializer,
            recurrent_initializer,
            bias_initializer,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            activity_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            dropout,
            recurrent_dropout,
            seed,
        )
        kw_copy = dict(kwargs)
        z_mask = bool(kw_copy.pop("zero_output_for_mask", False))
        t_major = bool(kw_copy.pop("time_major", False))
        cell = SimpleRNNCell(units, activation=activation, use_bias=use_bias)
        super().__init__(
            cell,
            return_sequences=return_sequences,
            return_state=return_state,
            go_backwards=go_backwards,
            stateful=stateful,
            unroll=unroll,
            zero_output_for_mask=z_mask,
            time_major=t_major,
            **kw_copy,
        )
        self.units = int(units)


class GRUCell(Layer):
    """Cell class for the GRU layer.

    This class processes one step within the whole time sequence input, whereas
    `keras.layer.GRU` processes the whole sequence.

    Args:
        units: Positive integer, dimensionality of the output space.
        activation: Activation function to use. Default: hyperbolic tangent
            (`tanh`). If you pass None, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        recurrent_activation: Activation function to use for the recurrent step.
            Default: sigmoid (`sigmoid`). If you pass `None`, no activation is
            applied (ie. "linear" activation: `a(x) = x`).
        use_bias: Boolean, (default `True`), whether the layer
            should use a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs. Default:
            `"glorot_uniform"`.
        recurrent_initializer: Initializer for the `recurrent_kernel`
            weights matrix, used for the linear transformation
            of the recurrent state. Default: `"orthogonal"`.
        bias_initializer: Initializer for the bias vector. Default: `"zeros"`.
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_regularizer: Regularizer function applied to the bias vector.
            Default: `None`.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_constraint: Constraint function applied to the bias vector.
            Default: `None`.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs. Default: 0.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state. Default: 0.
        reset_after: GRU convention (whether to apply reset gate after or
            before matrix multiplication). False = "before",
            True = "after" (default and cuDNN compatible).
        seed: Random seed for dropout.

    Call arguments:
        inputs: A 2D tensor, with shape `(batch, features)`.
        states: A 2D tensor with shape `(batch, units)`, which is the state
            from the previous time step.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode. Only relevant when `dropout` or
            `recurrent_dropout` is used.

    Example:
    >>> inputs = np.random.random((32, 10, 8))
    >>> rnn = keras.layers.RNN(keras.layers.GRUCell(4))
    >>> output = rnn(inputs)
    >>> output.shape
    (32, 4)
    >>> rnn = keras.layers.RNN(
    ...    keras.layers.GRUCell(4),
    ...    return_sequences=True,
    ...    return_state=True)
    >>> whole_sequence_output, final_state = rnn(inputs)
    >>> whole_sequence_output.shape
    (32, 10, 4)
    >>> final_state.shape
    (32, 4)

    """

    get_dropout_mask: TensorLike | None = None
    get_initial_state: TensorLike | None = None
    get_recurrent_dropout_mask: TensorLike | None = None
    reset_dropout_mask: TensorLike | None = None
    reset_recurrent_dropout_mask: TensorLike | None = None

    def __init__(
        self,
        units: int,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        reset_after: bool = True,
        seed: int | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the GRUCell.

        Args:
            units: Dimensionality of the hidden state space.
            activation: Candidate state activation function. Defaults to ``"tanh"``.
            recurrent_activation: Update/reset gate activation function. Defaults to ``"sigmoid"``.
            use_bias: Whether the cell uses an additive bias tensor.
            kernel_initializer: Initializer for the input ``kernel`` matrix.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            reset_after: Whether to apply the reset gate after matrix multiplication.
            seed: Optional random seed.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            kernel_initializer,
            recurrent_initializer,
            bias_initializer,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            dropout,
            recurrent_dropout,
            seed,
        )
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = _resolve_activation(activation)
        self.recurrent_activation = _resolve_activation(recurrent_activation)
        self.use_bias = bool(use_bias)
        self.reset_after = bool(reset_after)
        self.state_size = self.units
        self.kernel: EvaluatedTensor | None = None
        self.recurrent_kernel: EvaluatedTensor | None = None
        self.bias: EvaluatedTensor | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create ``kernel``, ``recurrent_kernel``, and optional ``bias`` weights for GRUCell.

        Args:
            input_shape: Shape tuple ``(batch, features)`` of a single timestep input.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        input_dim = parsed[-1] if len(parsed) > 0 else None
        if self.kernel is None:
            self.kernel = self.add_weight(
                shape=(input_dim, self.units * 3),
                initializer="glorot_uniform",
                name="kernel",
            )
        if self.recurrent_kernel is None:
            self.recurrent_kernel = self.add_weight(
                shape=(self.units, self.units * 3),
                initializer="orthogonal",
                name="recurrent_kernel",
            )
        if self.use_bias and self.bias is None:
            if self.reset_after:
                self.bias = self.add_weight(
                    shape=(2, self.units * 3), initializer="zeros", name="bias"
                )
            else:
                self.bias = self.add_weight(
                    shape=(self.units * 3,), initializer="zeros", name="bias"
                )
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        states: Sequence[TensorLike] | TensorLike | ConfigValue = (),
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> tuple[TensorLike, TensorLike]:
        """Compute one timestep of Gated Recurrent Unit (GRU).

        Args:
            inputs: Single-timestep input tensor of shape ``(batch, features)``.
            states: Previous hidden state tensor or sequence ``[h_{t-1}]``.
            training: Whether the cell is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            tuple[TensorLike, TensorLike]: Output tensor and new hidden state tensor.
        """
        _ = training, args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        in_dims = parse_shape(inputs_t.shape)
        if not self.built:
            self.build(in_dims)
        raw_state = (
            (states[0] if len(states) > 0 else None)
            if isinstance(states, (tuple, list))
            else states
        )
        batch_dim = (in_dims[0] if len(in_dims) > 0 else None) or 1
        state_t = (
            _as_eval_tensor(raw_state)
            if raw_state is not None
            else ops.zeros((batch_dim, self.units), dtype=self.dtype)
        )

        gru_bias_args: tuple[EvaluatedTensor, ...] = (
            (_to_tensor(self.bias),) if self.bias is not None else ()
        )
        gru_res = ops.gru_cell(
            inputs_t,
            state_t,
            _to_tensor(self.kernel),
            _to_tensor(self.recurrent_kernel),
            *gru_bias_args,
        )
        res_seq: Sequence[TensorLike] = (
            gru_res if isinstance(gru_res, (tuple, list)) else (gru_res, gru_res)
        )
        out = res_seq[0] if len(res_seq) > 0 else 0.0
        new_state = res_seq[1] if len(res_seq) > 1 else out
        return _wrap_optional(out), _wrap_optional(new_state)


class GRU(RNN):
    """Gated Recurrent Unit - Cho et al. 2014.

    Based on available runtime hardware and constraints, this layer
    will choose different implementations (cuDNN-based or backend-native)
    to maximize the performance. If a GPU is available and all
    the arguments to the layer meet the requirement of the cuDNN kernel
    (see below for details), the layer will use a fast cuDNN implementation
    when using the TensorFlow backend.

    The requirements to use the cuDNN implementation are:

    1. `activation` == `tanh`
    2. `recurrent_activation` == `sigmoid`
    3. `recurrent_dropout` == 0
    4. `unroll` is `False`
    5. `use_bias` is `True`
    6. `reset_after` is `True`
    7. Inputs, if use masking, are strictly right-padded.
    8. Eager execution is enabled in the outermost context.

    There are two variants of the GRU implementation. The default one is based
    on [v3](https://arxiv.org/abs/1406.1078v3) and has reset gate applied to
    hidden state before matrix multiplication. The other one is based on
    [original](https://arxiv.org/abs/1406.1078v1) and has the order reversed.

    The second variant is compatible with CuDNNGRU (GPU-only) and allows
    inference on CPU. Thus it has separate biases for `kernel` and
    `recurrent_kernel`. To use this variant, set `reset_after=True` and
    `recurrent_activation='sigmoid'`.

    For example:

    >>> inputs = np.random.random((32, 10, 8))
    >>> gru = keras.layers.GRU(4)
    >>> output = gru(inputs)
    >>> output.shape
    (32, 4)
    >>> gru = keras.layers.GRU(4, return_sequences=True, return_state=True)
    >>> whole_sequence_output, final_state = gru(inputs)
    >>> whole_sequence_output.shape
    (32, 10, 4)
    >>> final_state.shape
    (32, 4)

    Args:
        units: Positive integer, dimensionality of the output space.
        activation: Activation function to use.
            Default: hyperbolic tangent (`tanh`).
            If you pass `None`, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        recurrent_activation: Activation function to use
            for the recurrent step.
            Default: sigmoid (`sigmoid`).
            If you pass `None`, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        use_bias: Boolean, (default `True`), whether the layer
            should use a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs. Default:
            `"glorot_uniform"`.
        recurrent_initializer: Initializer for the `recurrent_kernel`
            weights matrix, used for the linear transformation of the recurrent
            state. Default: `"orthogonal"`.
        bias_initializer: Initializer for the bias vector. Default: `"zeros"`.
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_regularizer: Regularizer function applied to the bias vector.
            Default: `None`.
        activity_regularizer: Regularizer function applied to the output of the
            layer (its "activation"). Default: `None`.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_constraint: Constraint function applied to the bias vector.
            Default: `None`.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs. Default: 0.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state. Default: 0.
        seed: Random seed for dropout.
        return_sequences: Boolean. Whether to return the last output
            in the output sequence, or the full sequence. Default: `False`.
        return_state: Boolean. Whether to return the last state in addition
            to the output. Default: `False`.
        go_backwards: Boolean (default `False`).
            If `True`, process the input sequence backwards and return the
            reversed sequence.
        stateful: Boolean (default: `False`). If `True`, the last state
            for each sample at index i in a batch will be used as initial
            state for the sample of index i in the following batch.
        unroll: Boolean (default: `False`).
            If `True`, the network will be unrolled,
            else a symbolic loop will be used.
            Unrolling can speed-up a RNN,
            although it tends to be more memory-intensive.
            Unrolling is only suitable for short sequences.
        reset_after: GRU convention (whether to apply reset gate after or
            before matrix multiplication). `False` is `"before"`,
            `True` is `"after"` (default and cuDNN compatible).
        use_cudnn: Whether to use a cuDNN-backed implementation. `"auto"` will
            attempt to use cuDNN when feasible, and will fallback to the
            default implementation if not.

    Call arguments:
        inputs: A 3D tensor, with shape `(batch, timesteps, feature)`.
        mask: Binary tensor of shape `(samples, timesteps)` indicating whether
            a given timestep should be masked  (optional).
            An individual `True` entry indicates that the corresponding timestep
            should be utilized, while a `False` entry indicates that the
            corresponding timestep should be ignored. Defaults to `None`.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode. This argument is passed to the
            cell when calling it. This is only relevant if `dropout` or
            `recurrent_dropout` is used  (optional). Defaults to `None`.
        initial_state: List of initial state tensors to be passed to the first
            call of the cell (optional, `None` causes creation
            of zero-filled initial state tensors). Defaults to `None`.

    """

    activation: ActivationSpec = "tanh"
    bias_constraint: TensorLike | None = None
    bias_initializer: InitializerSpec = "zeros"
    bias_regularizer: TensorLike | None = None
    dropout: float = 0.0
    kernel_constraint: TensorLike | None = None
    kernel_initializer: InitializerSpec = "glorot_uniform"
    kernel_regularizer: TensorLike | None = None
    recurrent_activation: ActivationSpec = "sigmoid"
    recurrent_constraint: TensorLike | None = None
    recurrent_dropout: float = 0.0
    recurrent_initializer: InitializerSpec = "orthogonal"
    recurrent_regularizer: TensorLike | None = None
    reset_after: bool = True
    units: int = 0
    use_bias: bool = True

    def __init__(
        self,
        units: int,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        activity_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        seed: int | None = None,
        return_sequences: bool = False,
        return_state: bool = False,
        go_backwards: bool = False,
        stateful: bool = False,
        unroll: bool = False,
        reset_after: bool = True,
        use_cudnn: str | bool = "auto",
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the GRU layer.

        Args:
            units: Dimensionality of the output space.
            activation: Candidate state activation function. Defaults to ``"tanh"``.
            recurrent_activation: Update/reset gate activation function. Defaults to ``"sigmoid"``.
            use_bias: Whether the cell uses an additive bias tensor.
            kernel_initializer: Initializer for the input ``kernel`` matrix.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            activity_regularizer: Optional regularizer for layer output activity.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            seed: Optional random seed.
            return_sequences: Whether to return the full output sequence or only the last step.
            return_state: Whether to return the final hidden state alongside the output.
            go_backwards: Whether to process the input sequence backwards.
            stateful: Whether the final state of each batch is reused as the next initial state.
            unroll: Whether to unroll the recurrent loop symbolically.
            reset_after: Whether to apply the reset gate after matrix multiplication.
            use_cudnn: Whether to use cuDNN kernel when available.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            kernel_initializer,
            recurrent_initializer,
            bias_initializer,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            activity_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            dropout,
            recurrent_dropout,
            seed,
            use_cudnn,
        )
        kw_copy = dict(kwargs)
        z_mask = bool(kw_copy.pop("zero_output_for_mask", False))
        t_major = bool(kw_copy.pop("time_major", False))
        cell = GRUCell(
            units,
            activation=activation,
            recurrent_activation=recurrent_activation,
            use_bias=use_bias,
            reset_after=reset_after,
        )
        super().__init__(
            cell,
            return_sequences=return_sequences,
            return_state=return_state,
            go_backwards=go_backwards,
            stateful=stateful,
            unroll=unroll,
            zero_output_for_mask=z_mask,
            time_major=t_major,
            **kw_copy,
        )
        self.units = int(units)


class LSTMCell(Layer):
    """Cell class for the LSTM layer.

    This class processes one step within the whole time sequence input, whereas
    `keras.layer.LSTM` processes the whole sequence.

    Args:
        units: Positive integer, dimensionality of the output space.
        activation: Activation function to use. Default: hyperbolic tangent
            (`tanh`). If you pass None, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        recurrent_activation: Activation function to use for the recurrent step.
            Default: sigmoid (`sigmoid`). If you pass `None`, no activation is
            applied (ie. "linear" activation: `a(x) = x`).
        use_bias: Boolean, (default `True`), whether the layer
            should use a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs. Default:
            `"glorot_uniform"`.
        recurrent_initializer: Initializer for the `recurrent_kernel`
            weights matrix, used for the linear transformation
            of the recurrent state. Default: `"orthogonal"`.
        bias_initializer: Initializer for the bias vector. Default: `"zeros"`.
        unit_forget_bias: Boolean (default `True`). If `True`,
            add 1 to the bias of the forget gate at initialization.
            Setting it to `True` will also force `bias_initializer="zeros"`.
            This is recommended in [Jozefowicz et al.](
            https://github.com/mlresearch/v37/blob/gh-pages/jozefowicz15.pdf)
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_regularizer: Regularizer function applied to the bias vector.
            Default: `None`.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_constraint: Constraint function applied to the bias vector.
            Default: `None`.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs. Default: 0.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state. Default: 0.
        seed: Random seed for dropout.

    Call arguments:
        inputs: A 2D tensor, with shape `(batch, features)`.
        states: A 2D tensor with shape `(batch, units)`, which is the state
            from the previous time step.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode. Only relevant when `dropout` or
            `recurrent_dropout` is used.

    Example:
    >>> inputs = np.random.random((32, 10, 8))
    >>> rnn = keras.layers.RNN(keras.layers.LSTMCell(4))
    >>> output = rnn(inputs)
    >>> output.shape
    (32, 4)
    >>> rnn = keras.layers.RNN(
    ...    keras.layers.LSTMCell(4),
    ...    return_sequences=True,
    ...    return_state=True)
    >>> whole_sequence_output, final_state = rnn(inputs)
    >>> whole_sequence_output.shape
    (32, 10, 4)
    >>> final_state.shape
    (32, 4)

    """

    get_dropout_mask: TensorLike | None = None
    get_initial_state: TensorLike | None = None
    get_recurrent_dropout_mask: TensorLike | None = None
    reset_dropout_mask: TensorLike | None = None
    reset_recurrent_dropout_mask: TensorLike | None = None

    def __init__(
        self,
        units: int,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        unit_forget_bias: bool = True,
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        seed: int | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the LSTMCell.

        Args:
            units: Dimensionality of the hidden and carry state spaces.
            activation: Candidate/output state activation function. Defaults to ``"tanh"``.
            recurrent_activation: Input/forget/output gate activation function. Defaults to ``"sigmoid"``.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` matrix.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            unit_forget_bias: Whether to initialize the forget-gate bias slice to ones.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            seed: Optional random seed.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            kernel_initializer,
            recurrent_initializer,
            bias_initializer,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            dropout,
            recurrent_dropout,
            seed,
        )
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = _resolve_activation(activation)
        self.recurrent_activation = _resolve_activation(recurrent_activation)
        self.use_bias = bool(use_bias)
        self.unit_forget_bias = bool(unit_forget_bias)
        self.state_size = (self.units, self.units)
        self.kernel: EvaluatedTensor | None = None
        self.recurrent_kernel: EvaluatedTensor | None = None
        self.bias: EvaluatedTensor | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create ``kernel``, ``recurrent_kernel``, and optional ``bias`` weights for LSTMCell.

        Args:
            input_shape: Shape tuple ``(batch, features)`` of a single timestep input.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        input_dim = parsed[-1] if len(parsed) > 0 else None
        if self.kernel is None:
            self.kernel = self.add_weight(
                shape=(input_dim, self.units * 4),
                initializer="glorot_uniform",
                name="kernel",
            )
        if self.recurrent_kernel is None:
            self.recurrent_kernel = self.add_weight(
                shape=(self.units, self.units * 4),
                initializer="orthogonal",
                name="recurrent_kernel",
            )
        if self.use_bias and self.bias is None:

            def bias_init(shape: ShapeLike, dtype: DTypeLike = None) -> Tensor:
                """Initialize the LSTM bias with ones on the forget-gate slice when ``unit_forget_bias=True``.

                Args:
                    shape: Shape tuple of the bias vector.
                    dtype: Optional data type string.

                Returns:
                    Tensor: Initialized bias tensor.
                """
                dtype_str = parse_dtype_str(dtype)
                b = ops.zeros(parse_int_shape(parse_shape(shape)), dtype=dtype_str)
                if self.unit_forget_bias:
                    b = ops.dynamic_update_slice(
                        b, ops.ones((self.units,), dtype=dtype_str), (self.units,)
                    )
                return as_eager_tensor(b)

            self.bias = self.add_weight(shape=(self.units * 4,), initializer=bias_init, name="bias")
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        states: Sequence[TensorLike] | TensorLike | ConfigValue = (),
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> tuple[TensorLike, list[TensorLike]]:
        """Compute one timestep of Long Short-Term Memory (LSTM).

        Args:
            inputs: Single-timestep input tensor of shape ``(batch, features)``.
            states: Pair of previous hidden and carry state tensors ``[h_{t-1}, c_{t-1}]``.
            training: Whether the cell is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            tuple[TensorLike, list[TensorLike]]: Output tensor and new ``[h_t, c_t]`` state list.
        """
        _ = training, args, kwargs
        inputs_t = _as_eval_tensor(inputs)
        if not self.built:
            self.build(parse_shape(inputs_t.shape))

        state_seq: Sequence[TensorLike | ConfigValue] = (
            states if isinstance(states, (tuple, list)) else (states, states)
        )
        h = _as_eval_tensor(state_seq[0] if len(state_seq) > 0 else 0.0)
        c = _as_eval_tensor(state_seq[1] if len(state_seq) > 1 else h)

        lstm_bias_args: tuple[EvaluatedTensor, ...] = (
            (_to_tensor(self.bias),) if self.bias is not None else ()
        )
        lstm_res = ops.lstm_cell(
            inputs_t,
            (h, c),
            _to_tensor(self.kernel),
            _to_tensor(self.recurrent_kernel),
            *lstm_bias_args,
        )
        res_seq: Sequence[TensorLike] = (
            lstm_res if isinstance(lstm_res, (tuple, list)) else (lstm_res, (h, c))
        )
        out = res_seq[0] if len(res_seq) > 0 else 0.0
        raw_ns = res_seq[1] if len(res_seq) > 1 else ()
        if isinstance(raw_ns, (tuple, list)):
            new_state_list: list[TensorLike] = [_wrap_optional(s) for s in raw_ns]
        else:
            ns_t = _as_eval_tensor(raw_ns)
            new_state_list = [_wrap(ns_t[0]), _wrap(ns_t[1])]
        return _wrap_optional(out), new_state_list


class LSTM(RNN):
    """Long Short-Term Memory layer - Hochreiter 1997.

    Based on available runtime hardware and constraints, this layer
    will choose different implementations (cuDNN-based or backend-native)
    to maximize the performance. If a GPU is available and all
    the arguments to the layer meet the requirement of the cuDNN kernel
    (see below for details), the layer will use a fast cuDNN implementation
    when using the TensorFlow backend.
    The requirements to use the cuDNN implementation are:

    1. `activation` == `tanh`
    2. `recurrent_activation` == `sigmoid`
    3. `recurrent_dropout` == 0
    4. `unroll` is `False`
    5. `use_bias` is `True`
    6. Inputs, if use masking, are strictly right-padded.
    7. Eager execution is enabled in the outermost context.

    For example:

    >>> inputs = np.random.random((32, 10, 8))
    >>> lstm = keras.layers.LSTM(4)
    >>> output = lstm(inputs)
    >>> output.shape
    (32, 4)
    >>> lstm = keras.layers.LSTM(
    ...     4, return_sequences=True, return_state=True)
    >>> whole_seq_output, final_memory_state, final_carry_state = lstm(inputs)
    >>> whole_seq_output.shape
    (32, 10, 4)
    >>> final_memory_state.shape
    (32, 4)
    >>> final_carry_state.shape
    (32, 4)

    Args:
        units: Positive integer, dimensionality of the output space.
        activation: Activation function to use.
            Default: hyperbolic tangent (`tanh`).
            If you pass `None`, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        recurrent_activation: Activation function to use
            for the recurrent step.
            Default: sigmoid (`sigmoid`).
            If you pass `None`, no activation is applied
            (ie. "linear" activation: `a(x) = x`).
        use_bias: Boolean, (default `True`), whether the layer
            should use a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs. Default:
            `"glorot_uniform"`.
        recurrent_initializer: Initializer for the `recurrent_kernel`
            weights matrix, used for the linear transformation of the recurrent
            state. Default: `"orthogonal"`.
        bias_initializer: Initializer for the bias vector. Default: `"zeros"`.
        unit_forget_bias: Boolean (default `True`). If `True`,
            add 1 to the bias of the forget gate at initialization.
            Setting it to `True` will also force `bias_initializer="zeros"`.
            This is recommended in [Jozefowicz et al.](
            https://github.com/mlresearch/v37/blob/gh-pages/jozefowicz15.pdf)
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_regularizer: Regularizer function applied to the bias vector.
            Default: `None`.
        activity_regularizer: Regularizer function applied to the output of the
            layer (its "activation"). Default: `None`.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix. Default: `None`.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix. Default: `None`.
        bias_constraint: Constraint function applied to the bias vector.
            Default: `None`.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs. Default: 0.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state. Default: 0.
        seed: Random seed for dropout.
        return_sequences: Boolean. Whether to return the last output
            in the output sequence, or the full sequence. Default: `False`.
        return_state: Boolean. Whether to return the last state in addition
            to the output. Default: `False`.
        go_backwards: Boolean (default: `False`).
            If `True`, process the input sequence backwards and return the
            reversed sequence.
        stateful: Boolean (default: `False`). If `True`, the last state
            for each sample at index i in a batch will be used as initial
            state for the sample of index i in the following batch.
        unroll: Boolean (default False).
            If `True`, the network will be unrolled,
            else a symbolic loop will be used.
            Unrolling can speed-up a RNN,
            although it tends to be more memory-intensive.
            Unrolling is only suitable for short sequences.
        use_cudnn: Whether to use a cuDNN-backed implementation. `"auto"` will
            attempt to use cuDNN when feasible, and will fallback to the
            default implementation if not.

    Call arguments:
        inputs: A 3D tensor, with shape `(batch, timesteps, feature)`.
        mask: Binary tensor of shape `(samples, timesteps)` indicating whether
            a given timestep should be masked  (optional).
            An individual `True` entry indicates that the corresponding timestep
            should be utilized, while a `False` entry indicates that the
            corresponding timestep should be ignored. Defaults to `None`.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode. This argument is passed to the
            cell when calling it. This is only relevant if `dropout` or
            `recurrent_dropout` is used  (optional). Defaults to `None`.
        initial_state: List of initial state tensors to be passed to the first
            call of the cell (optional, `None` causes creation
            of zero-filled initial state tensors). Defaults to `None`.

    """

    activation: ActivationSpec = "tanh"
    bias_constraint: TensorLike | None = None
    bias_initializer: InitializerSpec = "zeros"
    bias_regularizer: TensorLike | None = None
    dropout: float = 0.0
    kernel_constraint: TensorLike | None = None
    kernel_initializer: InitializerSpec = "glorot_uniform"
    kernel_regularizer: TensorLike | None = None
    recurrent_activation: ActivationSpec = "sigmoid"
    recurrent_constraint: TensorLike | None = None
    recurrent_dropout: float = 0.0
    recurrent_initializer: InitializerSpec = "orthogonal"
    recurrent_regularizer: TensorLike | None = None
    unit_forget_bias: bool = True
    units: int = 0
    use_bias: bool = True

    def __init__(
        self,
        units: int,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        unit_forget_bias: bool = True,
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        activity_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        seed: int | None = None,
        return_sequences: bool = False,
        return_state: bool = False,
        go_backwards: bool = False,
        stateful: bool = False,
        unroll: bool = False,
        use_cudnn: str | bool = "auto",
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the LSTM layer.

        Args:
            units: Dimensionality of the output space.
            activation: Candidate/output state activation function. Defaults to ``"tanh"``.
            recurrent_activation: Input/forget/output gate activation function. Defaults to ``"sigmoid"``.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` matrix.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` matrix.
            bias_initializer: Initializer for the ``bias`` vector.
            unit_forget_bias: Whether to initialize the forget-gate bias slice to ones.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            activity_regularizer: Optional regularizer for layer output activity.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            seed: Optional random seed.
            return_sequences: Whether to return the full output sequence or only the last step.
            return_state: Whether to return the final hidden and carry states alongside the output.
            go_backwards: Whether to process the input sequence backwards.
            stateful: Whether the final state of each batch is reused as the next initial state.
            unroll: Whether to unroll the recurrent loop symbolically.
            use_cudnn: Whether to use cuDNN kernel when available.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            kernel_initializer,
            recurrent_initializer,
            bias_initializer,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            activity_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            dropout,
            recurrent_dropout,
            seed,
            use_cudnn,
        )
        kw_copy = dict(kwargs)
        z_mask = bool(kw_copy.pop("zero_output_for_mask", False))
        t_major = bool(kw_copy.pop("time_major", False))
        cell = LSTMCell(
            units,
            activation=activation,
            recurrent_activation=recurrent_activation,
            use_bias=use_bias,
            unit_forget_bias=unit_forget_bias,
        )
        super().__init__(
            cell,
            return_sequences=return_sequences,
            return_state=return_state,
            go_backwards=go_backwards,
            stateful=stateful,
            unroll=unroll,
            zero_output_for_mask=z_mask,
            time_major=t_major,
            **kw_copy,
        )
        self.units = int(units)


class Bidirectional(Layer):
    """Bidirectional wrapper for RNNs.

    Args:
        layer: `keras.layers.RNN` instance, such as
            `keras.layers.LSTM` or `keras.layers.GRU`.
            It could also be a `keras.layers.Layer` instance
            that meets the following criteria:
            1. Be a sequence-processing layer (accepts 3D+ inputs).
            2. Have a `go_backwards`, `return_sequences` and `return_state`
            attribute (with the same semantics as for the `RNN` class).
            3. Have an `input_spec` attribute.
            4. Implement serialization via `get_config()` and `from_config()`.
            Note that the recommended way to create new RNN layers is to write a
            custom RNN cell and use it with `keras.layers.RNN`, instead of
            subclassing `keras.layers.Layer` directly.
            When `return_sequences` is `True`, the output of the masked
            timestep will be zero regardless of the layer's original
            `zero_output_for_mask` value.
        merge_mode: Mode by which outputs of the forward and backward RNNs
            will be combined. One of `{"sum", "mul", "concat", "ave", None}`.
            If `None`, the outputs will not be combined,
            they will be returned as a list. Defaults to `"concat"`.
        backward_layer: Optional `keras.layers.RNN`,
            or `keras.layers.Layer` instance to be used to handle
            backwards input processing.
            If `backward_layer` is not provided, the layer instance passed
            as the `layer` argument will be used to generate the backward layer
            automatically.
            Note that the provided `backward_layer` layer should have properties
            matching those of the `layer` argument, in particular
            it should have the same values for `stateful`, `return_states`,
            `return_sequences`, etc. In addition, `backward_layer`
            and `layer` should have different `go_backwards` argument values.
            A `ValueError` will be raised if these requirements are not met.

    Call arguments:
        The call arguments for this layer are the same as those of the
        wrapped RNN layer. Beware that when passing the `initial_state`
        argument during the call of this layer, the first half in the
        list of elements in the `initial_state` list will be passed to
        the forward RNN call and the last half in the list of elements
        will be passed to the backward RNN call.

    Note: instantiating a `Bidirectional` layer from an existing RNN layer
    instance will not reuse the weights state of the RNN layer instance -- the
    `Bidirectional` layer will have freshly initialized weights.

    Examples:
    ```python
    model = Sequential([
        Input(shape=(5, 10)),
        Bidirectional(LSTM(10, return_sequences=True),
        Bidirectional(LSTM(10)),
        Dense(5, activation="softmax"),
    ])
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')

    # With custom backward layer
    forward_layer = LSTM(10, return_sequences=True)
    backward_layer = LSTM(10, activation='relu', return_sequences=True,
                          go_backwards=True)
    model = Sequential([
        Input(shape=(5, 10)),
        Bidirectional(forward_layer, backward_layer=backward_layer),
        Dense(5, activation="softmax"),
    ])
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    ```

    """

    reset_state: TensorLike | None = None
    reset_states: TensorLike | None = None
    states: TensorLike | None = None

    def __init__(
        self,
        layer: Layer,
        merge_mode: str | None = "concat",
        weights: Sequence[TensorLike] | TensorLike | None = None,
        backward_layer: Layer | None = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Bidirectional RNN wrapper.

        Args:
            layer: Forward ``RNN`` or sequence ``Layer`` instance.
            merge_mode: Mode for combining forward and backward outputs (``"concat"``, ``"sum"``, ``"mul"``, ``"ave"``, or ``None``).
            weights: Optional initial weights.
            backward_layer: Optional explicit backward ``RNN`` or sequence ``Layer`` instance.
            **kwargs: Base layer keyword arguments.
        """
        _ = weights
        super().__init__(**kwargs)
        self.forward_layer = layer
        if backward_layer is None:
            config = dict(layer._kwargs)
            if isinstance(layer, RNN):
                config.setdefault("return_sequences", layer.return_sequences)
                config.setdefault("return_state", layer.return_state)
                config.setdefault("stateful", layer.stateful)
                config.setdefault("unroll", layer.unroll)
                config.setdefault("time_major", layer.time_major)
            ctor_args: list[Layer | TensorLike | ConfigValue] = (
                list(layer.args) if isinstance(layer, _HasArgsProtocol) else []
            )
            if isinstance(layer, RNN) and type(layer) is RNN:
                if isinstance(layer.cell, Layer) and isinstance(layer.cell, _HasUnitsProtocol):
                    cell_cfg = dict(layer.cell._kwargs)
                    cloned_cell = _invoke_cell_factory(
                        type(layer.cell), (layer.cell.units,), cell_cfg
                    )
                    ctor_args = [cloned_cell]
            elif isinstance(layer, _HasCellProtocol) and isinstance(layer.cell, _HasUnitsProtocol):
                ctor_args = [layer.cell.units]
            if isinstance(layer, _HasUnitsProtocol):
                ctor_args = [layer.units]
            self.backward_layer = _invoke_rnn_factory(type(layer), ctor_args, config)
        else:
            self.backward_layer = backward_layer
        if isinstance(self.backward_layer, _HasGoBackwardsProtocol):
            self.backward_layer.go_backwards = True
        self.merge_mode = merge_mode
        if not isinstance(layer, _HasReturnFlagsProtocol):
            raise AttributeError(
                f"Layer {type(layer).__name__} passed to Bidirectional must define "
                "'return_sequences' and 'return_state'."
            )
        self.return_sequences = layer.return_sequences
        self.return_state = layer.return_state

    def build(self, input_shape: NestedShapeLike) -> None:
        """Build both forward and backward RNN layers.

        Args:
            input_shape: Shape tuple of the input sequence tensor.
        """
        if self.built:
            return
        self.forward_layer.build(input_shape)
        self.backward_layer.build(input_shape)
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        initial_state: TensorLike | ConfigValue = None,
        training: bool | ConfigValue | TensorLike | None = None,
        mask: TensorLike | ConfigValue = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run forward and backward RNN layers on ``inputs`` and merge their outputs.

        Args:
            inputs: Sequence tensor of shape ``(batch, timesteps, ...)``.
            initial_state: Optional combined list of forward and backward initial state tensors.
            training: Whether the layer is executing in training mode.
            mask: Optional boolean timestep mask.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments forwarded to the RNN layers.

        Returns:
            TensorLike: Merged bidirectional output tensor, optionally with final forward and backward states.
        """
        _ = args
        if isinstance(initial_state, (list, tuple)):
            half = len(initial_state) // 2
            forward_state: TensorLike | ConfigValue = list(initial_state[:half])
            backward_state: TensorLike | ConfigValue = list(initial_state[half:])
        else:
            forward_state = None
            backward_state = None

        y_forward = self.forward_layer(
            inputs, initial_state=forward_state, training=training, mask=mask, **kwargs
        )
        y_backward = self.backward_layer(
            inputs, initial_state=backward_state, training=training, mask=mask, **kwargs
        )

        state_f: list[TensorLike] = []
        state_b: list[TensorLike] = []
        if self.return_state:
            f_seq: Sequence[TensorLike] = (
                y_forward if isinstance(y_forward, (list, tuple)) else (y_forward,)
            )
            b_seq: Sequence[TensorLike] = (
                y_backward if isinstance(y_backward, (list, tuple)) else (y_backward,)
            )
            out_f = _as_eval_tensor(f_seq[0] if len(f_seq) > 0 else 0.0)
            state_f = list(f_seq[1:])
            out_b = _as_eval_tensor(b_seq[0] if len(b_seq) > 0 else 0.0)
            state_b = list(b_seq[1:])
        else:
            out_f = _as_eval_tensor(y_forward)
            out_b = _as_eval_tensor(y_backward)

        if self.return_sequences:
            out_b = ops.reverse(out_b, dims=(1,))

        if self.merge_mode == "concat":
            outputs: TensorLike = ops.concatenate([out_f, out_b], axis=-1)
        elif self.merge_mode == "sum":
            outputs = ops.add(out_f, out_b)
        elif self.merge_mode == "ave":
            outputs = ops.average(ops.stack([out_f, out_b]), axis=0)
        elif self.merge_mode == "mul":
            outputs = ops.multiply(out_f, out_b)
        elif self.merge_mode is None:
            outputs = [_wrap(out_f), _wrap(out_b)]
        else:
            outputs = out_f

        if self.return_state:
            if isinstance(outputs, list):
                return (
                    *outputs,
                    *[_wrap(s) for s in state_f],
                    *[_wrap(s) for s in state_b],
                )
            return (
                _wrap(outputs),
                *[_wrap(s) for s in state_f],
                *[_wrap(s) for s in state_b],
            )
        if isinstance(outputs, list):
            return outputs
        return _wrap(outputs)


class StackedRNNCells(Layer):
    """Wrapper allowing a stack of RNN cells to behave as a single cell.

    Used to implement efficient stacked RNNs.

    Args:
      cells: List of RNN cell instances.

    Example:
    ```python
    batch_size = 3
    sentence_length = 5
    num_features = 2
    new_shape = (batch_size, sentence_length, num_features)
    x = np.reshape(np.arange(30), new_shape)

    rnn_cells = [keras.layers.LSTMCell(128) for _ in range(2)]
    stacked_lstm = keras.layers.StackedRNNCells(rnn_cells)
    lstm_layer = keras.layers.RNN(stacked_lstm)

    result = lstm_layer(x)
    ```

    """

    get_initial_state: TensorLike | None = None
    output_size: int = 0

    def __init__(
        self,
        cells: Sequence[Layer],
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the StackedRNNCells wrapper.

        Args:
            cells: Sequence of RNN cell instances to stack sequentially.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.cells = list(cells)

    @property
    def state_size(self) -> tuple[int | ShapeTuple, ...]:
        """Return the flattened tuple of state sizes across all stacked cells.

        Returns:
            tuple[int | ShapeTuple, ...]: Flattened state size tuple.
        """
        sizes: list[int | ShapeTuple] = []
        for c in self.cells:
            c_ss = (
                c.state_size
                if isinstance(c, _HasStateSizeProtocol)
                else (c.units if isinstance(c, _HasUnitsProtocol) else 1)
            )
            if isinstance(c_ss, (list, tuple)):
                for item in c_ss:
                    sizes.append(
                        _parse_nested_shape(item)
                        if isinstance(item, (list, tuple))
                        else (int(item) if isinstance(item, int) else 1)
                    )
            else:
                sizes.append(int(c_ss) if isinstance(c_ss, int) else 1)
        return tuple(sizes)

    def call(
        self,
        inputs: NestedTensorLike,
        states: Sequence[TensorLike] | TensorLike | ConfigValue = (),
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> tuple[TensorLike, tuple[TensorLike, ...]]:
        """Execute each stacked cell in sequence for a single timestep.

        Args:
            inputs: Single-timestep input tensor.
            states: Flattened sequence of previous cell states.
            training: Whether the cells are executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments forwarded to each cell.

        Returns:
            tuple[TensorLike, tuple[TensorLike, ...]]: Final cell output and flattened next-state tuple.
        """
        _ = args
        states_seq: Sequence[TensorLike] = [
            _as_eval_tensor(s) for s in (states if isinstance(states, (list, tuple)) else (states,))
        ]
        cur_in: NestedTensorLike = inputs
        new_states: list[TensorLike] = []
        state_idx = 0
        for cell in self.cells:
            c_ss = (
                cell.state_size
                if isinstance(cell, _HasStateSizeProtocol)
                else (cell.units if isinstance(cell, _HasUnitsProtocol) else 1)
            )
            if isinstance(c_ss, (list, tuple)):
                state_slice = list(states_seq[state_idx : state_idx + len(c_ss)])
                state_idx += len(c_ss)
            else:
                state_slice = list(states_seq[state_idx : state_idx + 1])
                state_idx += 1
            cell_res = cell(cur_in, state_slice, training=training, **kwargs)
            res_seq: Sequence[TensorLike] = (
                cell_res if isinstance(cell_res, (list, tuple)) else (cell_res, ())
            )
            cur_in = res_seq[0] if len(res_seq) > 0 else cur_in
            new_state: TensorLike = res_seq[1] if len(res_seq) > 1 else ()
            if isinstance(new_state, (list, tuple)):
                new_states.extend(new_state)
            else:
                new_states.append(new_state)
        return _wrap(_as_eval_tensor(cur_in)), tuple(_wrap(s) for s in new_states)


class ConvLSTM1D(RNN):
    """1D Convolutional LSTM.

    Similar to an LSTM layer, but the input transformations
    and recurrent transformations are both convolutional.

    Args:
        filters: int, the dimension of the output space (the number of filters
            in the convolution).
        kernel_size: int or tuple/list of 1 integer, specifying the size of
            the convolution window.
        strides: int or tuple/list of 1 integer, specifying the stride length
            of the convolution. `strides > 1` is incompatible with
            `dilation_rate > 1`.
        padding: string, `"valid"` or `"same"` (case-insensitive).
            `"valid"` means no padding. `"same"` results in padding evenly to
            the left/right or up/down of the input such that output has the
            same height/width dimension as the input.
        data_format: string, either `"channels_last"` or `"channels_first"`.
            The ordering of the dimensions in the inputs. `"channels_last"`
            corresponds to inputs with shape `(batch, steps, features)`
            while `"channels_first"` corresponds to inputs with shape
            `(batch, features, steps)`. It defaults to the `image_data_format`
            value found in your Keras config file at `~/.keras/keras.json`.
            If you never set it, then it will be `"channels_last"`.
        dilation_rate: int or tuple/list of 1 integers, specifying the dilation
            rate to use for dilated convolution.
        activation: Activation function to use. By default hyperbolic tangent
            activation function is applied (`tanh(x)`).
        recurrent_activation: Activation function to use for the recurrent step.
        use_bias: Boolean, whether the layer uses a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs.
        recurrent_initializer: Initializer for the `recurrent_kernel` weights
            matrix, used for the linear transformation of the recurrent state.
        bias_initializer: Initializer for the bias vector.
        unit_forget_bias: Boolean. If `True`, add 1 to the bias of
            the forget gate at initialization.
            Use in combination with `bias_initializer="zeros"`.
            This is recommended in [Jozefowicz et al., 2015](
            http://www.jmlr.org/proceedings/papers/v37/jozefowicz15.pdf)
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix.
        bias_regularizer: Regularizer function applied to the bias vector.
        activity_regularizer: Regularizer function applied to.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix.
        bias_constraint: Constraint function applied to the bias vector.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state.
        seed: Random seed for dropout.
        return_sequences: Boolean. Whether to return the last output
            in the output sequence, or the full sequence. Default: `False`.
        return_state: Boolean. Whether to return the last state in addition
            to the output. Default: `False`.
        go_backwards: Boolean (default: `False`).
            If `True`, process the input sequence backwards and return the
            reversed sequence.
        stateful: Boolean (default False). If `True`, the last state
            for each sample at index i in a batch will be used as initial
            state for the sample of index i in the following batch.
        unroll: Boolean (default: `False`).
            If `True`, the network will be unrolled,
            else a symbolic loop will be used.
            Unrolling can speed-up a RNN,
            although it tends to be more memory-intensive.
            Unrolling is only suitable for short sequences.


    Call arguments:
        inputs: A 4D tensor.
        initial_state: List of initial state tensors to be passed to the first
            call of the cell.
        mask: Binary tensor of shape `(samples, timesteps)` indicating whether a
            given timestep should be masked.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode.
            This is only relevant if `dropout` or `recurrent_dropout` are set.

    Input shape:

    - If `data_format="channels_first"`:
        4D tensor with shape: `(samples, time, channels, rows)`
    - If `data_format="channels_last"`:
        4D tensor with shape: `(samples, time, rows, channels)`

    Output shape:

    - If `return_state`: a list of tensors. The first tensor is the output.
        The remaining tensors are the last states,
        each 3D tensor with shape: `(samples, filters, new_rows)` if
        `data_format='channels_first'`
        or shape: `(samples, new_rows, filters)` if
        `data_format='channels_last'`.
        `rows` values might have changed due to padding.
    - If `return_sequences`: 4D tensor with shape: `(samples, timesteps,
        filters, new_rows)` if data_format='channels_first'
        or shape: `(samples, timesteps, new_rows, filters)` if
        `data_format='channels_last'`.
    - Else, 3D tensor with shape: `(samples, filters, new_rows)` if
        `data_format='channels_first'`
        or shape: `(samples, new_rows, filters)` if
        `data_format='channels_last'`.

    References:
    - [Shi et al., 2015](http://arxiv.org/abs/1506.04214v1)
        (the current implementation does not include the feedback loop on the
        cells output).

    """

    activation: ActivationSpec = "tanh"
    bias_constraint: TensorLike | None = None
    bias_initializer: InitializerSpec = "zeros"
    bias_regularizer: TensorLike | None = None
    data_format: DataFormatSpec = None
    dilation_rate: int | Sequence[int] = 1
    dropout: float = 0.0
    filters: int = 0
    kernel_constraint: TensorLike | None = None
    kernel_initializer: InitializerSpec = "glorot_uniform"
    kernel_regularizer: TensorLike | None = None
    kernel_size: int | Sequence[int] = 1
    padding: str = "valid"
    recurrent_activation: ActivationSpec = "sigmoid"
    recurrent_constraint: TensorLike | None = None
    recurrent_dropout: float = 0.0
    recurrent_initializer: InitializerSpec = "orthogonal"
    recurrent_regularizer: TensorLike | None = None
    strides: int | Sequence[int] = 1
    unit_forget_bias: bool = True
    use_bias: bool = True

    def __init__(
        self,
        filters: int,
        kernel_size: int | Sequence[int],
        strides: int | Sequence[int] = 1,
        padding: str = "valid",
        data_format: DataFormatSpec = None,
        dilation_rate: int | Sequence[int] = 1,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        unit_forget_bias: bool = True,
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        activity_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        seed: int | None = None,
        return_sequences: bool = False,
        return_state: bool = False,
        go_backwards: bool = False,
        stateful: bool = False,
        *,
        unroll: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ConvLSTM1D layer.

        Args:
            filters: Number of output convolutional filters.
            kernel_size: Size of the 1D convolutional kernel.
            strides: Stride length of the 1D convolution.
            padding: Padding mode (``"valid"`` or ``"same"``).
            data_format: Channel ordering (``"channels_last"`` or ``"channels_first"``).
            dilation_rate: Dilation rate for dilated 1D convolution.
            activation: Candidate/output activation function. Defaults to ``"tanh"``.
            recurrent_activation: Gate activation function. Defaults to ``"sigmoid"``.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` tensor.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` tensor.
            bias_initializer: Initializer for the ``bias`` vector.
            unit_forget_bias: Whether to initialize forget gate bias to 1.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            activity_regularizer: Optional regularizer for layer output activity.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            seed: Optional random seed.
            return_sequences: Whether to return the full output sequence or only the last step.
            return_state: Whether to return the final hidden and carry states alongside the output.
            go_backwards: Whether to process the input sequence backwards.
            stateful: Whether the final state of each batch is reused as the next initial state.
            unroll: Whether to unroll the recurrent loop symbolically.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            unit_forget_bias,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            activity_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            seed,
            unroll,
        )
        cell = ConvLSTMCell(
            filters=filters,
            kernel_size=kernel_size,
            rank=1,
            strides=strides,
            padding=padding,
            dilation_rate=dilation_rate,
            activation=activation,
            recurrent_activation=recurrent_activation,
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            recurrent_initializer=recurrent_initializer,
            bias_initializer=bias_initializer,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        _ = data_format
        kw_copy = dict(kwargs)
        z_mask = bool(kw_copy.pop("zero_output_for_mask", False))
        t_major = bool(kw_copy.pop("time_major", False))
        super().__init__(
            cell,
            return_sequences=return_sequences,
            return_state=return_state,
            go_backwards=go_backwards,
            stateful=stateful,
            unroll=unroll,
            zero_output_for_mask=z_mask,
            time_major=t_major,
            **kw_copy,
        )


class ConvLSTM2D(RNN):
    """2D Convolutional LSTM.

    Similar to an LSTM layer, but the input transformations
    and recurrent transformations are both convolutional.

    Args:
        filters: int, the dimension of the output space (the number of filters
            in the convolution).
        kernel_size: int or tuple/list of 2 integers, specifying the size of the
            convolution window.
        strides: int or tuple/list of 2 integers, specifying the stride length
            of the convolution. `strides > 1` is incompatible with
            `dilation_rate > 1`.
        padding: string, `"valid"` or `"same"` (case-insensitive).
            `"valid"` means no padding. `"same"` results in padding evenly to
            the left/right or up/down of the input such that output has the same
            height/width dimension as the input.
        data_format: string, either `"channels_last"` or `"channels_first"`.
            The ordering of the dimensions in the inputs. `"channels_last"`
            corresponds to inputs with shape `(batch, steps, features)`
            while `"channels_first"` corresponds to inputs with shape
            `(batch, features, steps)`. It defaults to the `image_data_format`
            value found in your Keras config file at `~/.keras/keras.json`.
            If you never set it, then it will be `"channels_last"`.
        dilation_rate: int or tuple/list of 2 integers, specifying the dilation
            rate to use for dilated convolution.
        activation: Activation function to use. By default hyperbolic tangent
            activation function is applied (`tanh(x)`).
        recurrent_activation: Activation function to use for the recurrent step.
        use_bias: Boolean, whether the layer uses a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs.
        recurrent_initializer: Initializer for the `recurrent_kernel` weights
            matrix, used for the linear transformation of the recurrent state.
        bias_initializer: Initializer for the bias vector.
        unit_forget_bias: Boolean. If `True`, add 1 to the bias of the forget
            gate at initialization.
            Use in combination with `bias_initializer="zeros"`.
            This is recommended in [Jozefowicz et al., 2015](
            http://www.jmlr.org/proceedings/papers/v37/jozefowicz15.pdf)
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix.
        bias_regularizer: Regularizer function applied to the bias vector.
        activity_regularizer: Regularizer function applied to.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix.
        bias_constraint: Constraint function applied to the bias vector.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state.
        seed: Random seed for dropout.
        return_sequences: Boolean. Whether to return the last output
            in the output sequence, or the full sequence. Default: `False`.
        return_state: Boolean. Whether to return the last state in addition
            to the output. Default: `False`.
        go_backwards: Boolean (default: `False`).
            If `True`, process the input sequence backwards and return the
            reversed sequence.
        stateful: Boolean (default False). If `True`, the last state
            for each sample at index i in a batch will be used as initial
            state for the sample of index i in the following batch.
        unroll: Boolean (default: `False`).
            If `True`, the network will be unrolled,
            else a symbolic loop will be used.
            Unrolling can speed-up a RNN,
            although it tends to be more memory-intensive.
            Unrolling is only suitable for short sequences.


    Call arguments:
        inputs: A 5D tensor.
        mask: Binary tensor of shape `(samples, timesteps)` indicating whether a
            given timestep should be masked.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode.
            This is only relevant if `dropout` or `recurrent_dropout` are set.
        initial_state: List of initial state tensors to be passed to the first
            call of the cell.

    Input shape:

    - If `data_format='channels_first'`:
        5D tensor with shape: `(samples, time, channels, rows, cols)`
    - If `data_format='channels_last'`:
        5D tensor with shape: `(samples, time, rows, cols, channels)`

    Output shape:

    - If `return_state`: a list of tensors. The first tensor is the output.
        The remaining tensors are the last states,
        each 4D tensor with shape: `(samples, filters, new_rows, new_cols)` if
        `data_format='channels_first'`
        or shape: `(samples, new_rows, new_cols, filters)` if
        `data_format='channels_last'`. `rows` and `cols` values might have
        changed due to padding.
    - If `return_sequences`: 5D tensor with shape: `(samples, timesteps,
        filters, new_rows, new_cols)` if data_format='channels_first'
        or shape: `(samples, timesteps, new_rows, new_cols, filters)` if
        `data_format='channels_last'`.
    - Else, 4D tensor with shape: `(samples, filters, new_rows, new_cols)` if
        `data_format='channels_first'`
        or shape: `(samples, new_rows, new_cols, filters)` if
        `data_format='channels_last'`.

    References:
    - [Shi et al., 2015](http://arxiv.org/abs/1506.04214v1)
        (the current implementation does not include the feedback loop on the
        cells output).

    """

    activation: ActivationSpec = "tanh"
    bias_constraint: TensorLike | None = None
    bias_initializer: InitializerSpec = "zeros"
    bias_regularizer: TensorLike | None = None
    data_format: DataFormatSpec = None
    dilation_rate: int | Sequence[int] = 1
    dropout: float = 0.0
    filters: int = 0
    kernel_constraint: TensorLike | None = None
    kernel_initializer: InitializerSpec = "glorot_uniform"
    kernel_regularizer: TensorLike | None = None
    kernel_size: int | Sequence[int] = 1
    padding: str = "valid"
    recurrent_activation: ActivationSpec = "sigmoid"
    recurrent_constraint: TensorLike | None = None
    recurrent_dropout: float = 0.0
    recurrent_initializer: InitializerSpec = "orthogonal"
    recurrent_regularizer: TensorLike | None = None
    strides: int | Sequence[int] = 1
    unit_forget_bias: bool = True
    use_bias: bool = True

    def __init__(
        self,
        filters: int,
        kernel_size: int | Sequence[int],
        strides: int | Sequence[int] = 1,
        padding: str = "valid",
        data_format: DataFormatSpec = None,
        dilation_rate: int | Sequence[int] = 1,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        unit_forget_bias: bool = True,
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        activity_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        seed: int | None = None,
        return_sequences: bool = False,
        return_state: bool = False,
        go_backwards: bool = False,
        stateful: bool = False,
        *,
        unroll: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ConvLSTM2D layer.

        Args:
            filters: Number of output convolutional filters.
            kernel_size: Size of the 2D convolutional kernel.
            strides: Stride length of the 2D convolution.
            padding: Padding mode (``"valid"`` or ``"same"``).
            data_format: Channel ordering (``"channels_last"`` or ``"channels_first"``).
            dilation_rate: Dilation rate for dilated 2D convolution.
            activation: Candidate/output activation function. Defaults to ``"tanh"``.
            recurrent_activation: Gate activation function. Defaults to ``"sigmoid"``.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` tensor.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` tensor.
            bias_initializer: Initializer for the ``bias`` vector.
            unit_forget_bias: Whether to initialize forget gate bias to 1.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            activity_regularizer: Optional regularizer for layer output activity.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            seed: Optional random seed.
            return_sequences: Whether to return the full output sequence or only the last step.
            return_state: Whether to return the final hidden and carry states alongside the output.
            go_backwards: Whether to process the input sequence backwards.
            stateful: Whether the final state of each batch is reused as the next initial state.
            unroll: Whether to unroll the recurrent loop symbolically.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            unit_forget_bias,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            activity_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            seed,
            unroll,
        )
        cell = ConvLSTMCell(
            filters=filters,
            kernel_size=kernel_size,
            rank=2,
            strides=strides,
            padding=padding,
            dilation_rate=dilation_rate,
            activation=activation,
            recurrent_activation=recurrent_activation,
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            recurrent_initializer=recurrent_initializer,
            bias_initializer=bias_initializer,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        _ = data_format
        kw_copy = dict(kwargs)
        z_mask = bool(kw_copy.pop("zero_output_for_mask", False))
        t_major = bool(kw_copy.pop("time_major", False))
        super().__init__(
            cell,
            return_sequences=return_sequences,
            return_state=return_state,
            go_backwards=go_backwards,
            stateful=stateful,
            unroll=unroll,
            zero_output_for_mask=z_mask,
            time_major=t_major,
            **kw_copy,
        )


class ConvLSTM3D(RNN):
    """3D Convolutional LSTM.

    Similar to an LSTM layer, but the input transformations
    and recurrent transformations are both convolutional.

    Args:
        filters: int, the dimension of the output space (the number of filters
            in the convolution).
        kernel_size: int or tuple/list of 3 integers, specifying the size of the
            convolution window.
        strides: int or tuple/list of 3 integers, specifying the stride length
            of the convolution. `strides > 1` is incompatible with
            `dilation_rate > 1`.
        padding: string, `"valid"` or `"same"` (case-insensitive).
            `"valid"` means no padding. `"same"` results in padding evenly to
            the left/right or up/down of the input such that output has the same
            height/width dimension as the input.
        data_format: string, either `"channels_last"` or `"channels_first"`.
            The ordering of the dimensions in the inputs. `"channels_last"`
            corresponds to inputs with shape `(batch, steps, features)`
            while `"channels_first"` corresponds to inputs with shape
            `(batch, features, steps)`. It defaults to the `image_data_format`
            value found in your Keras config file at `~/.keras/keras.json`.
            If you never set it, then it will be `"channels_last"`.
        dilation_rate: int or tuple/list of 3 integers, specifying the dilation
            rate to use for dilated convolution.
        activation: Activation function to use. By default hyperbolic tangent
            activation function is applied (`tanh(x)`).
        recurrent_activation: Activation function to use for the recurrent step.
        use_bias: Boolean, whether the layer uses a bias vector.
        kernel_initializer: Initializer for the `kernel` weights matrix,
            used for the linear transformation of the inputs.
        recurrent_initializer: Initializer for the `recurrent_kernel` weights
            matrix, used for the linear transformation of the recurrent state.
        bias_initializer: Initializer for the bias vector.
        unit_forget_bias: Boolean. If `True`, add 1 to the bias of the forget
            gate at initialization.
            Use in combination with `bias_initializer="zeros"`.
            This is recommended in [Jozefowicz et al., 2015](
            http://www.jmlr.org/proceedings/papers/v37/jozefowicz15.pdf)
        kernel_regularizer: Regularizer function applied to the `kernel` weights
            matrix.
        recurrent_regularizer: Regularizer function applied to the
            `recurrent_kernel` weights matrix.
        bias_regularizer: Regularizer function applied to the bias vector.
        activity_regularizer: Regularizer function applied to.
        kernel_constraint: Constraint function applied to the `kernel` weights
            matrix.
        recurrent_constraint: Constraint function applied to the
            `recurrent_kernel` weights matrix.
        bias_constraint: Constraint function applied to the bias vector.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            linear transformation of the inputs.
        recurrent_dropout: Float between 0 and 1. Fraction of the units to drop
            for the linear transformation of the recurrent state.
        seed: Random seed for dropout.
        return_sequences: Boolean. Whether to return the last output
            in the output sequence, or the full sequence. Default: `False`.
        return_state: Boolean. Whether to return the last state in addition
            to the output. Default: `False`.
        go_backwards: Boolean (default: `False`).
            If `True`, process the input sequence backwards and return the
            reversed sequence.
        stateful: Boolean (default False). If `True`, the last state
            for each sample at index i in a batch will be used as initial
            state for the sample of index i in the following batch.
        unroll: Boolean (default: `False`).
            If `True`, the network will be unrolled,
            else a symbolic loop will be used.
            Unrolling can speed-up a RNN,
            although it tends to be more memory-intensive.
            Unrolling is only suitable for short sequences.


    Call arguments:
        inputs: A 6D tensor.
        mask: Binary tensor of shape `(samples, timesteps)` indicating whether a
            given timestep should be masked.
        training: Python boolean indicating whether the layer should behave in
            training mode or in inference mode.
            This is only relevant if `dropout` or `recurrent_dropout` are set.
        initial_state: List of initial state tensors to be passed to the first
            call of the cell.

    Input shape:

    - If `data_format='channels_first'`:
        5D tensor with shape: `(samples, time, channels, *spatial_dims)`
    - If `data_format='channels_last'`:
        5D tensor with shape: `(samples, time, *spatial_dims, channels)`

    Output shape:

    - If `return_state`: a list of tensors. The first tensor is the output.
        The remaining tensors are the last states,
        each 4D tensor with shape: `(samples, filters, *spatial_dims)` if
        `data_format='channels_first'`
        or shape: `(samples, *spatial_dims, filters)` if
        `data_format='channels_last'`.
    - If `return_sequences`: 5D tensor with shape: `(samples, timesteps,
        filters, *spatial_dims)` if data_format='channels_first'
        or shape: `(samples, timesteps, *spatial_dims, filters)` if
        `data_format='channels_last'`.
    - Else, 4D tensor with shape: `(samples, filters, *spatial_dims)` if
        `data_format='channels_first'`
        or shape: `(samples, *spatial_dims, filters)` if
        `data_format='channels_last'`.

    References:
    - [Shi et al., 2015](http://arxiv.org/abs/1506.04214v1)
        (the current implementation does not include the feedback loop on the
        cells output).

    """

    activation: ActivationSpec = "tanh"
    bias_constraint: TensorLike | None = None
    bias_initializer: InitializerSpec = "zeros"
    bias_regularizer: TensorLike | None = None
    data_format: DataFormatSpec = None
    dilation_rate: int | Sequence[int] = 1
    dropout: float = 0.0
    filters: int = 0
    kernel_constraint: TensorLike | None = None
    kernel_initializer: InitializerSpec = "glorot_uniform"
    kernel_regularizer: TensorLike | None = None
    kernel_size: int | Sequence[int] = 1
    padding: str = "valid"
    recurrent_activation: ActivationSpec = "sigmoid"
    recurrent_constraint: TensorLike | None = None
    recurrent_dropout: float = 0.0
    recurrent_initializer: InitializerSpec = "orthogonal"
    recurrent_regularizer: TensorLike | None = None
    strides: int | Sequence[int] = 1
    unit_forget_bias: bool = True
    use_bias: bool = True

    def __init__(
        self,
        filters: int,
        kernel_size: int | Sequence[int],
        strides: int | Sequence[int] = 1,
        padding: str = "valid",
        data_format: DataFormatSpec = None,
        dilation_rate: int | Sequence[int] = 1,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        unit_forget_bias: bool = True,
        kernel_regularizer: RegularizerSpec | TensorLike = None,
        recurrent_regularizer: RegularizerSpec | TensorLike = None,
        bias_regularizer: RegularizerSpec | TensorLike = None,
        activity_regularizer: RegularizerSpec | TensorLike = None,
        kernel_constraint: ConstraintSpec | TensorLike = None,
        recurrent_constraint: ConstraintSpec | TensorLike = None,
        bias_constraint: ConstraintSpec | TensorLike = None,
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        seed: int | None = None,
        return_sequences: bool = False,
        return_state: bool = False,
        go_backwards: bool = False,
        stateful: bool = False,
        *,
        unroll: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ConvLSTM3D layer.

        Args:
            filters: Number of output convolutional filters.
            kernel_size: Size of the 3D convolutional kernel.
            strides: Stride length of the 3D convolution.
            padding: Padding mode (``"valid"`` or ``"same"``).
            data_format: Channel ordering (``"channels_last"`` or ``"channels_first"``).
            dilation_rate: Dilation rate for dilated 3D convolution.
            activation: Candidate/output activation function. Defaults to ``"tanh"``.
            recurrent_activation: Gate activation function. Defaults to ``"sigmoid"``.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` tensor.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` tensor.
            bias_initializer: Initializer for the ``bias`` vector.
            unit_forget_bias: Whether to initialize forget gate bias to 1.
            kernel_regularizer: Optional regularizer for ``kernel``.
            recurrent_regularizer: Optional regularizer for ``recurrent_kernel``.
            bias_regularizer: Optional regularizer for ``bias``.
            activity_regularizer: Optional regularizer for layer output activity.
            kernel_constraint: Optional constraint for ``kernel``.
            recurrent_constraint: Optional constraint for ``recurrent_kernel``.
            bias_constraint: Optional constraint for ``bias``.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            seed: Optional random seed.
            return_sequences: Whether to return the full output sequence or only the last step.
            return_state: Whether to return the final hidden and carry states alongside the output.
            go_backwards: Whether to process the input sequence backwards.
            stateful: Whether the final state of each batch is reused as the next initial state.
            unroll: Whether to unroll the recurrent loop symbolically.
            **kwargs: Base layer keyword arguments.
        """
        _ = (
            unit_forget_bias,
            kernel_regularizer,
            recurrent_regularizer,
            bias_regularizer,
            activity_regularizer,
            kernel_constraint,
            recurrent_constraint,
            bias_constraint,
            seed,
            unroll,
        )
        cell = ConvLSTMCell(
            filters=filters,
            kernel_size=kernel_size,
            rank=3,
            strides=strides,
            padding=padding,
            dilation_rate=dilation_rate,
            activation=activation,
            recurrent_activation=recurrent_activation,
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            recurrent_initializer=recurrent_initializer,
            bias_initializer=bias_initializer,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        _ = data_format
        kw_copy = dict(kwargs)
        z_mask = bool(kw_copy.pop("zero_output_for_mask", False))
        t_major = bool(kw_copy.pop("time_major", False))
        super().__init__(
            cell,
            return_sequences=return_sequences,
            return_state=return_state,
            go_backwards=go_backwards,
            stateful=stateful,
            unroll=unroll,
            zero_output_for_mask=z_mask,
            time_major=t_major,
            **kw_copy,
        )


class ConvLSTMCell(Layer):
    """Convolutional LSTM recurrent cell for 1D, 2D, and 3D spatial inputs."""

    def __init__(
        self,
        filters: int,
        kernel_size: int | Sequence[int],
        rank: int = 2,
        strides: int | Sequence[int] = 1,
        padding: str = "valid",
        dilation_rate: int | Sequence[int] = 1,
        activation: ActivationSpec = "tanh",
        recurrent_activation: ActivationSpec = "hard_sigmoid",
        use_bias: bool = True,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        recurrent_initializer: InitializerSpec = "orthogonal",
        bias_initializer: InitializerSpec = "zeros",
        dropout: float = 0.0,
        recurrent_dropout: float = 0.0,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ConvLSTMCell.

        Args:
            filters: Number of output convolutional filters.
            kernel_size: Size of the spatial convolutional kernel.
            rank: Spatial rank (1, 2, or 3). Defaults to ``2``.
            strides: Spatial convolution stride(s).
            padding: Padding mode (``"valid"`` or ``"same"``).
            dilation_rate: Spatial convolution dilation rate(s).
            activation: Candidate/output activation function. Defaults to ``"tanh"``.
            recurrent_activation: Gate activation function. Defaults to ``"hard_sigmoid"``.
            use_bias: Whether the cell uses an additive bias vector.
            kernel_initializer: Initializer for the input ``kernel`` tensor.
            recurrent_initializer: Initializer for the ``recurrent_kernel`` tensor.
            bias_initializer: Initializer for the ``bias`` vector.
            dropout: Input dropout rate in ``[0, 1]``.
            recurrent_dropout: Recurrent state dropout rate in ``[0, 1]``.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.kernel_initializer = kernel_initializer
        self.recurrent_initializer = recurrent_initializer
        self.bias_initializer = bias_initializer
        self.dropout = float(dropout)
        self.recurrent_dropout = float(recurrent_dropout)
        if isinstance(kernel_size, int):
            self.kernel_size: tuple[int, ...] = (kernel_size,) * rank
        else:
            self.kernel_size = tuple(int(k) for k in kernel_size)
        self.rank = int(rank)
        if isinstance(strides, int):
            self.strides: tuple[int, ...] = (strides,) * rank
        else:
            self.strides = tuple(int(s) for s in strides)
        self.padding = padding
        if isinstance(dilation_rate, int):
            self.dilation_rate: tuple[int, ...] = (dilation_rate,) * rank
        else:
            self.dilation_rate = tuple(int(d) for d in dilation_rate)
        self.use_bias = bool(use_bias)

        self.activation = _resolve_activation(activation)
        self.recurrent_activation = _resolve_activation(recurrent_activation)
        self.state_size: tuple[ShapeTuple, ShapeTuple] | None = None
        self.kernel: EvaluatedTensor | None = None
        self.recurrent_kernel: EvaluatedTensor | None = None
        self.bias: EvaluatedTensor | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create ``kernel``, ``recurrent_kernel``, and optional ``bias`` weights for ConvLSTMCell.

        Args:
            input_shape: Shape tuple ``(batch, *spatial_dims, channels)`` of a single timestep input.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        in_channels = parsed[-1] if len(parsed) > 0 else None

        kernel_shape: ShapeTuple = self.kernel_size + (in_channels, self.filters * 4)
        recurrent_kernel_shape: ShapeTuple = self.kernel_size + (self.filters, self.filters * 4)

        self.kernel = self.add_weight(
            shape=kernel_shape, initializer=self.kernel_initializer, name="kernel"
        )
        self.recurrent_kernel = self.add_weight(
            shape=recurrent_kernel_shape,
            initializer=self.recurrent_initializer,
            name="recurrent_kernel",
        )
        if self.use_bias:
            self.bias = self.add_weight(
                shape=(self.filters * 4,),
                initializer=self.bias_initializer,
                name="bias",
            )
        else:
            self.bias = None

        out_spatial: list[int | None] = []
        for d, k, s, _p, d_r in zip(
            parsed[1:-1],
            self.kernel_size,
            self.strides,
            (self.padding,) * self.rank if isinstance(self.padding, str) else self.padding,
            self.dilation_rate,
        ):
            if d is None:
                out_spatial.append(None)
                continue
            eff_k = k + (k - 1) * (d_r - 1)
            if isinstance(self.padding, str) and self.padding.lower() == "same":
                out_spatial.append((d + s - 1) // s)
            else:
                out_spatial.append((d - eff_k) // s + 1)
        state_shape: ShapeTuple = tuple(out_spatial) + (self.filters,)
        self.state_size = (state_shape, state_shape)
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        states: Sequence[TensorLike] | TensorLike | ConfigValue = (),
        training: bool | ConfigValue | TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> tuple[TensorLike, tuple[TensorLike, TensorLike]]:
        """Compute one timestep of Convolutional LSTM.

        Args:
            inputs: Single-timestep spatial input tensor.
            states: Pair of previous hidden and carry spatial state tensors ``[h_{t-1}, c_{t-1}]``.
            training: Whether the cell is executing in training mode.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            tuple[TensorLike, tuple[TensorLike, TensorLike]]: Output tensor and ``(h_t, c_t)`` state tuple.
        """
        _ = args, kwargs
        state_seq: Sequence[TensorLike | ConfigValue] = (
            states if isinstance(states, (tuple, list)) else (states, states)
        )
        h_tm1 = _as_eval_tensor(state_seq[0] if len(state_seq) > 0 else 0.0)
        c_tm1 = _as_eval_tensor(state_seq[1] if len(state_seq) > 1 else h_tm1)
        inputs_t = _as_eval_tensor(inputs)

        dim_nums: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] = (
            ((0, 3, 1, 2), (3, 2, 0, 1), (0, 3, 1, 2))
            if self.rank == 2
            else ((0, 4, 1, 2, 3), (4, 3, 0, 1, 2), (0, 4, 1, 2, 3))
            if self.rank == 3
            else ((0, 2, 1), (2, 1, 0), (0, 2, 1))
        )
        config_obj = ConvConfig(
            window_strides=self.strides,
            padding=self.padding,
            lhs_dilation=None,
            rhs_dilation=self.dilation_rate,
            dimension_numbers=dim_nums,
        )
        recurrent_config_obj = ConvConfig(
            window_strides=(1,) * self.rank,
            padding="SAME",
            lhs_dilation=None,
            rhs_dilation=self.dilation_rate,
            dimension_numbers=dim_nums,
        )

        inputs_dropped = inputs_t
        if bool(training) and self.dropout > 0.0:
            inputs_dropped = ops.dropout(inputs_t, rate=self.dropout)
        h_tm1_dropped = h_tm1
        if bool(training) and self.recurrent_dropout > 0.0:
            h_tm1_dropped = ops.dropout(h_tm1, rate=self.recurrent_dropout)
        z = _run_conv_general_dilated(inputs_dropped, _to_tensor(self.kernel), config_obj)
        z_recurrent = _run_conv_general_dilated(
            h_tm1_dropped, _to_tensor(self.recurrent_kernel), recurrent_config_obj
        )

        z = ops.add(z, z_recurrent)
        if self.use_bias:
            z = ops.add(z, _to_tensor(self.bias))

        splits = ops.split(z, 4, axis=-1)
        split_seq: Sequence[TensorLike] = (
            splits if isinstance(splits, (list, tuple)) else (splits, splits, splits, splits)
        )
        z0, z1, z2, z3 = split_seq[0], split_seq[1], split_seq[2], split_seq[3]

        rec_act = self.recurrent_activation
        act = self.activation
        i = _as_eval_tensor(rec_act(z0)) if rec_act is not None else _as_eval_tensor(z0)
        f = _as_eval_tensor(rec_act(z1)) if rec_act is not None else _as_eval_tensor(z1)
        c_p = _as_eval_tensor(act(z2)) if act is not None else _as_eval_tensor(z2)
        o = _as_eval_tensor(rec_act(z3)) if rec_act is not None else _as_eval_tensor(z3)

        c = ops.add(ops.multiply(f, c_tm1), ops.multiply(i, c_p))
        act_c = _as_eval_tensor(act(c)) if act is not None else c
        h = ops.multiply(o, act_c)

        return _wrap(h), (_wrap(h), _wrap(c))
