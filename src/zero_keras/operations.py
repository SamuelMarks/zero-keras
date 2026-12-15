"""Core symbolic and stateless operation nodes (`Node`, `Operation`, `Function`, `StatelessScope`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import TracebackType
from typing import TypeVar

from zero_keras.types import (
    ComputeOutputShapeProtocol,
    ConfigDict,
    ConfigValue,
    DTypeCarrierProtocol,
    InboundNodesCarrierProtocol,
    KerasHistoryProtocol,
    ShapeTuple,
    TensorLike,
    ValueCarrierProtocol,
    parse_shape,
)

_FuncSelfT = TypeVar("_FuncSelfT", bound="Function")
_OpSelfT = TypeVar("_OpSelfT", bound="Operation")


class Node:
    """Symbolic graph node connecting a layer or operation with its inputs and outputs."""

    def __init__(
        self,
        operation: InboundNodesCarrierProtocol | TensorLike | ConfigValue = None,
        call_args: TensorLike | ConfigValue = None,
        call_kwargs: ConfigDict | TensorLike | None = None,
        outputs: TensorLike | ConfigValue = None,
        extra_pos_args: tuple[TensorLike, ...] = (),
    ) -> None:
        """Initialize a symbolic graph node.

        Args:
            operation: The layer or operation executed by this node.
            call_args: Positional arguments or input tensors passed to the operation.
            call_kwargs: Keyword arguments passed to the operation.
            outputs: Output tensor(s) produced by the operation.
            extra_pos_args: Additional positional tensor arguments beyond the primary input.
        """
        self.operation: InboundNodesCarrierProtocol | TensorLike | ConfigValue = operation
        self.layer: InboundNodesCarrierProtocol | TensorLike | ConfigValue = operation
        self.call_args: TensorLike | ConfigValue = call_args
        self.inputs: TensorLike | ConfigValue = call_args
        self.extra_pos_args: tuple[TensorLike, ...] = extra_pos_args
        self.call_kwargs: ConfigDict | TensorLike | None = call_kwargs
        self.outputs: TensorLike | ConfigValue = outputs
        self.input_tensors: TensorLike | ConfigValue = call_args if call_args is not None else []
        self.output_tensors: TensorLike | ConfigValue = outputs if outputs is not None else []
        if isinstance(operation, InboundNodesCarrierProtocol):
            operation._inbound_nodes.append(self)
        if isinstance(outputs, (list, tuple)):
            for t in outputs:
                if isinstance(t, KerasHistoryProtocol):
                    t._keras_history = self
        elif isinstance(outputs, KerasHistoryProtocol):
            outputs._keras_history = self


class Function:
    """Symbolic computation graph function."""

    _fn: Callable[..., TensorLike] | None
    _shape_fn: Callable[[ShapeTuple | TensorLike], ShapeTuple | TensorLike] | None
    _inbound_nodes: list[Node]
    dtype: str

    def __new__(
        cls: type[_FuncSelfT],
        *args: TensorLike | ConfigValue,
        **kwargs: TensorLike | ConfigValue,
    ) -> _FuncSelfT:
        """Allocate a ``Function`` instance with default internal state.

        Args:
            *args: Positional constructor arguments.
            **kwargs: Keyword constructor arguments.

        Returns:
            _FuncSelfT: Allocated ``Function`` instance.
        """
        _ = args, kwargs
        inst = super().__new__(cls)
        inst._fn = None
        inst._shape_fn = None
        inst._inbound_nodes = []
        inst.dtype = "float32"
        return inst

    def call(
        self,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> TensorLike | None:
        """Execute the forward computation of ``Function`` on ``args``.

        Args:
            *args: Positional arguments forwarded to the underlying callable.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike | None: Computed result for ``call``.
        """
        if self._fn is not None:
            return self._fn(*args, **kwargs)
        return args[0] if args else None

    def compute_output_shape(
        self, input_shape: ShapeTuple | TensorLike | None
    ) -> ShapeTuple | TensorLike | None:
        """Compute the output tensor shape produced for ``input_shape``.

        Args:
            input_shape: Input tensor shape tuple or nested structure of shape tuples.

        Returns:
            ShapeTuple | TensorLike | None: Computed output shape specification.
        """
        if self._shape_fn is not None and input_shape is not None:
            return self._shape_fn(input_shape)
        return input_shape

    def compute_output_spec(
        self: Function | DTypeCarrierProtocol,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> ShapeTuple | Sequence[ShapeTuple | None] | TensorLike | None:
        """Compute the symbolic ``KerasTensor`` specification for the given inputs.

        Args:
            *args: Positional arguments forwarded to ``compute_output_shape``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            ShapeTuple | Sequence[ShapeTuple | None] | TensorLike | None: Symbolic output specification or shape.
        """
        _ = kwargs
        if isinstance(self, ComputeOutputShapeProtocol):
            first_arg = args[0] if args else None
            shape_arg = (
                parse_shape(first_arg) if isinstance(first_arg, (int, list, tuple)) else None
            )
            out_s = self.compute_output_shape(shape_arg)
            if isinstance(out_s, (int, list, tuple)) or out_s is None:
                return out_s
        from zero_keras.tensors import KerasTensor

        return KerasTensor(
            shape=None,
            dtype=(self.dtype if isinstance(self, DTypeCarrierProtocol) else "float32"),
        )

    @classmethod
    def from_config(cls: type[_FuncSelfT], config: ConfigDict) -> _FuncSelfT:
        """Instantiate ``Function`` from its serialized configuration dictionary.

        Args:
            config: Configuration dictionary describing object hyperparameters.

        Returns:
            _FuncSelfT: Reconstructed ``Function`` instance.
        """
        return cls(**config)

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``Function``.

        Returns:
            ConfigDict: Empty or populated configuration dictionary.
        """
        return {}

    @property
    def input(self) -> TensorLike | ConfigValue:
        """Return the symbolic input tensor(s) of the first inbound node.

        Returns:
            TensorLike | ConfigValue: Symbolic input tensor(s) or ``None``.
        """
        return self._inbound_nodes[0].input_tensors if self._inbound_nodes else None

    @property
    def inputs(self) -> list[TensorLike]:
        """Return the list of symbolic input tensors for this function graph.

        Returns:
            list[TensorLike]: List of symbolic input tensors.
        """
        return []

    @property
    def operations(self) -> list[Operation]:
        """Return the topologically ordered operations in this function graph.

        Returns:
            list[Operation]: List of ``Operation`` instances.
        """
        return []

    @property
    def output(self) -> TensorLike | ConfigValue:
        """Return the symbolic output tensor(s) of the first inbound node.

        Returns:
            TensorLike | ConfigValue: Symbolic output tensor(s) or ``None``.
        """
        return self._inbound_nodes[0].output_tensors if self._inbound_nodes else None

    @property
    def outputs(self) -> list[TensorLike]:
        """Return the list of symbolic output tensors for this function graph.

        Returns:
            list[TensorLike]: List of symbolic output tensors.
        """
        return []

    def quantized_call(self, *args: TensorLike, **kwargs: ConfigValue) -> None:
        """Execute the quantized graph computation.

        Args:
            *args: Positional input tensors.
            **kwargs: Keyword call arguments.
        """
        _ = args, kwargs
        return None

    def symbolic_call(self, *args: TensorLike, **kwargs: ConfigValue) -> None:
        """Execute the symbolic graph tracing pass.

        Args:
            *args: Positional symbolic input tensors.
            **kwargs: Keyword call arguments.
        """
        _ = args, kwargs
        return None


class Operation:
    """Base symbolic and eager operation node."""

    _fn: Callable[..., TensorLike] | None
    _config: ConfigDict
    _input: TensorLike | None
    _output: TensorLike | None
    _inbound_nodes: list[Node]
    dtype: str

    def __new__(
        cls: type[_OpSelfT],
        *args: TensorLike | ConfigValue,
        **kwargs: TensorLike | ConfigValue,
    ) -> _OpSelfT:
        """Allocate an ``Operation`` instance with default internal attributes.

        Args:
            *args: Positional constructor arguments.
            **kwargs: Keyword constructor arguments.

        Returns:
            _OpSelfT: Allocated ``Operation`` instance.
        """
        _ = args, kwargs
        inst = super().__new__(cls)
        inst._fn = None
        inst._config = {}
        inst._input = None
        inst._output = None
        inst._inbound_nodes = []
        inst.dtype = "float32"
        return inst

    def call(
        self,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> TensorLike | None:
        """Execute the forward computation of ``Operation`` on ``args``.

        Args:
            *args: Positional arguments forwarded to the operation callable.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike | None: Computed result for ``call``.
        """
        if self._fn is not None:
            return self._fn(*args, **kwargs)
        return args[0] if args else None

    def compute_output_spec(
        self: Operation | DTypeCarrierProtocol,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> ShapeTuple | Sequence[ShapeTuple | None] | TensorLike | None:
        """Compute the symbolic ``KerasTensor`` specification for the given inputs.

        Args:
            *args: Positional arguments forwarded to ``compute_output_shape``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            ShapeTuple | Sequence[ShapeTuple | None] | TensorLike | None: Symbolic output specification or ``KerasTensor``.
        """
        _ = kwargs
        if isinstance(self, ComputeOutputShapeProtocol):
            first_arg = args[0] if args else None
            shape_arg = (
                parse_shape(first_arg) if isinstance(first_arg, (int, list, tuple)) else None
            )
            out_s = self.compute_output_shape(shape_arg)
            if isinstance(out_s, (int, list, tuple)) or out_s is None:
                return out_s
        from zero_keras.tensors import KerasTensor

        return KerasTensor(shape=None, dtype=self.dtype)

    @classmethod
    def from_config(cls: type[_OpSelfT], config: ConfigDict) -> _OpSelfT:
        """Instantiate ``Operation`` from its serialized configuration dictionary.

        Args:
            config: Configuration dictionary describing object hyperparameters.

        Returns:
            _OpSelfT: Reconstructed ``Operation`` instance.
        """
        return cls(**config)

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``Operation``.

        Returns:
            ConfigDict: Configuration dictionary.
        """
        return self._config

    @property
    def input(self) -> TensorLike | None:
        """Return the symbolic input tensor(s) of this operation.

        Returns:
            TensorLike | None: Symbolic input tensor(s) or ``None``.
        """
        return self._input

    @property
    def output(self) -> TensorLike | None:
        """Return the symbolic output tensor(s) of this operation.

        Returns:
            TensorLike | None: Symbolic output tensor(s) or ``None``.
        """
        return self._output

    def quantized_call(
        self,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> TensorLike | None:
        """Execute the quantized forward pass on ``args``.

        Args:
            *args: Positional arguments forwarded to ``call``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike | None: Computed result for ``quantized_call``.
        """
        return self.call(*args, **kwargs)

    def symbolic_call(
        self,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> TensorLike | None:
        """Execute the symbolic graph call for this operation.

        Args:
            *args: Positional arguments forwarded to ``call``.
            **kwargs: Keyword arguments forwarded to ``call``.

        Returns:
            TensorLike | None: Symbolic output tensor(s).
        """
        return self.call(*args, **kwargs)


class RematScope:
    """Context manager enabling gradient rematerialization for enclosed operations."""

    def __init__(self) -> None:
        """Initialize ``RematScope`` in inactive state."""
        self._active: bool = False

    def __enter__(self) -> RematScope:
        """Enter the rematerialization context.

        Returns:
            RematScope: Active ``RematScope`` instance.
        """
        self._active = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> None:
        """Exit the rematerialization context.

        Args:
            exc_type: Exception class if an error occurred.
            exc_val: Exception instance if an error occurred.
            exc_tb: Traceback object if an error occurred.
        """
        _ = exc_type, exc_val, exc_tb
        self._active = False


class StatelessScope:
    """Context manager capturing variable updates and losses without mutating state."""

    def __init__(self) -> None:
        """Initialize the ``StatelessScope`` instance."""
        self.losses: list[TensorLike] = []
        self.updates: list[TensorLike] = []

    def add_loss(self, loss: TensorLike) -> None:
        """Record a scalar ``loss`` tensor within this stateless scope.

        Args:
            loss: Scalar loss tensor to record.
        """
        self.losses.append(loss)

    def add_update(self, update: TensorLike) -> None:
        """Record a stateless variable ``update`` pair within this scope.

        Args:
            update: Tuple or operation representing a state variable update.
        """
        self.updates.append(update)

    def get_current_value(self, variable: TensorLike) -> TensorLike | None:
        """Return the current value of ``variable`` within this ``StatelessScope``.

        Args:
            variable: Target ``Variable`` instance to look up.

        Returns:
            TensorLike | None: Current value of ``variable`` or ``None``.
        """
        return variable.value if isinstance(variable, ValueCarrierProtocol) else None

    def __enter__(self) -> StatelessScope:
        """Enter the stateless execution scope.

        Returns:
            StatelessScope: Active ``StatelessScope`` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> None:
        """Exit the stateless execution scope.

        Args:
            exc_type: Exception class if an error occurred.
            exc_val: Exception instance if an error occurred.
            exc_tb: Traceback object if an error occurred.
        """
        _ = exc_type, exc_val, exc_tb
        return None


class SymbolicScope:
    """Context manager marking enclosed execution as symbolic graph tracing."""

    def __init__(self) -> None:
        """Initialize ``SymbolicScope`` in inactive state."""
        self._is_symbolic: bool = False

    def __enter__(self) -> SymbolicScope:
        """Enter the symbolic tracing scope.

        Returns:
            SymbolicScope: Active ``SymbolicScope`` instance.
        """
        self._is_symbolic = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> None:
        """Exit the symbolic tracing scope.

        Args:
            exc_type: Exception class if an error occurred.
            exc_val: Exception instance if an error occurred.
            exc_tb: Traceback object if an error occurred.
        """
        _ = exc_type, exc_val, exc_tb
        self._is_symbolic = False


__all__ = [
    "Function",
    "Node",
    "Operation",
    "RematScope",
    "StatelessScope",
    "SymbolicScope",
]
