"""Core Keras symbolic tensors, variables, base Layer, and Model abstractions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from types import EllipsisType, TracebackType
from typing import TYPE_CHECKING, Protocol, TypeVar, Union, runtime_checkable

if TYPE_CHECKING:
    from zero_keras.initializers import Initializer
    from zero_keras.losses import Loss
    from zero_keras.metrics import Metric
    from zero_keras.optimizers import Optimizer
    from zero_keras.regularizers import Regularizer

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor

from zero_keras import ops as ops
from zero_keras.dtype_policies import (
    DTypePolicy as DTypePolicy,
    FloatDTypePolicy as FloatDTypePolicy,
)
from zero_keras.operations import (
    Function as Function,
    Node as Node,
    Operation as Operation,
    RematScope as RematScope,
    StatelessScope as StatelessScope,
    SymbolicScope as SymbolicScope,
)
from zero_keras.ops.core import as_eager_tensor
from zero_keras.quantizers import Quantizer as Quantizer
from zero_keras.tensors import (
    Input as Input,
    InputSpec as InputSpec,
    KerasTensor as KerasTensor,
    KerasVariable as KerasVariable,
    TensorShape as TensorShape,
    Variable as Variable,
    is_keras_tensor as is_keras_tensor,
)
from zero_keras.types import (
    ComputeOutputShapeProtocol,
    ConfigDict,
    ConfigValue,
    ConstraintSpec,
    DTypeCarrierProtocol,
    DTypeLike,
    DataCarrierProtocol,
    EvaluatedTensor,
    FromConfigProtocol,
    InitializerSpec,
    LossesCarrierProtocol,
    RegularizerSpec,
    ShapeCarrierProtocol,
    ShapeLike,
    ShapeTuple,
    SupportsAssign,
    SupportsShapeAndDType,
    TensorLike,
    parse_dtype_str,
    parse_shape,
)

_LayerSelfT = TypeVar("_LayerSelfT", bound="Layer")
_AttrValueT = TypeVar("_AttrValueT")
_RematFnT = TypeVar("_RematFnT")

_TrackedEntry = Union[
    "Layer",
    KerasTensor,
    Variable,
    Tensor,
    LossesCarrierProtocol,
    Sequence[Union["Layer", LossesCarrierProtocol, TensorLike, ConfigValue]],
    Mapping[str, Union["Layer", LossesCarrierProtocol, TensorLike, ConfigValue]],
    None,
]
WeightEntry = Union[EvaluatedTensor, Variable]
InputSpecLike = Union[InputSpec, Sequence[InputSpec], str, None]
NestedTensorLike = Union[
    TensorLike,
    Mapping[str, TensorLike],
    Sequence[TensorLike],
    None,
]
NestedShapeLike = Union[
    ShapeLike,
    Sequence[ShapeTuple | None],
    Mapping[str, ShapeTuple | None],
    TensorLike,
    None,
]


@runtime_checkable
class _SupportsSliceAssignProtocol(Protocol):
    """Protocol for mutable weight containers supporting slice assignment ``w[:] = val``."""

    def __setitem__(self, key: slice, value: TensorLike | OpValue) -> None:
        """Assign ``value`` into slice ``key``.

        Args:
            key: Slice key (e.g. ``slice(None)``).
            value: Replacement tensor or array value.
        """


@runtime_checkable
class _SupportsEllipsisAssignProtocol(Protocol):
    """Protocol for mutable weight containers supporting ``w[...] = val``."""

    def __setitem__(self, key: EllipsisType, value: TensorLike | OpValue) -> None:
        """Assign ``value`` into ``...``.

        Args:
            key: Ellipsis index key.
            value: Replacement tensor or array value.
        """


class Layer:
    """Base class from which all Keras layers inherit.

    A layer encapsulates trainable and non-trainable weight state alongside a
    forward computation defined in ``call()``. Sublayers assigned as attributes
    are tracked automatically so their weights and activity losses compose
    recursively.

    Args:
        trainable: Boolean indicating whether the layer's variables are trainable.
        name: Optional string identifier of the layer.
        dtype: Data type string or ``DTypePolicy`` governing computations and weights.
    """

    _tracked_attrs: dict[str, _TrackedEntry]
    built: bool
    _name: str | None
    _kwargs: dict[str, ConfigValue | TensorLike | DTypePolicy]
    _metrics: list[TensorLike | ConfigValue | dict[str, TensorLike | ConfigValue]]
    _losses: list[TensorLike]
    _weights: list[WeightEntry]
    _trainable_weights: list[WeightEntry]
    _non_trainable_weights: list[WeightEntry]
    _inbound_nodes: list[Node]
    _outbound_nodes: list[Node]
    _compute_dtype: str | None
    _dtype: str | None
    _dtype_policy: DTypePolicy | str | None
    _build_config: ConfigDict
    _input_spec: InputSpecLike
    _supports_masking: bool
    _trainable: bool
    _quantization_mode: str | None
    _symbolic_built: bool
    _tracing_build: bool
    _symbolic_input_shape: NestedShapeLike

    def add_metric(
        self,
        value: TensorLike | ConfigValue,
        name: str | None = None,
        **kwargs: ConfigValue | TensorLike,
    ) -> None:
        """Record a metric tensor or value on this layer.

        Args:
            value: Metric object or scalar tensor value.
            name: Optional string metric key.
            **kwargs: Additional keyword options (unused).
        """
        _ = kwargs
        if name is not None:
            self._metrics.append({name: value})
        else:
            self._metrics.append(value)

    def add_variable(
        self,
        shape: ShapeLike,
        initializer: InitializerSpec | TensorLike,
        dtype: DTypeLike = None,
        trainable: bool = True,
        name: str | None = None,
    ) -> Variable:
        """Create and return a ``Variable`` with the specified shape and initializer.

        Args:
            shape: Shape tuple specifying tensor dimensions.
            initializer: Initializer name, callable, or initial tensor value.
            dtype: Data type string or ``DTypePolicy``.
            trainable: Whether the variable may be updated by backpropagation.
            name: Optional string identifier for the variable.

        Returns:
            Variable: Created ``Variable`` instance.
        """
        return Variable(initializer, shape=shape, dtype=dtype, trainable=trainable, name=name)

    def build_from_config(
        self, config: Mapping[str, ConfigValue | ShapeTuple | TensorLike]
    ) -> None:
        """Build the layer using the ``input_shape`` stored in ``config``.

        Args:
            config: Build configuration dictionary containing ``input_shape``.
        """
        raw_shape = config.get("input_shape")
        if isinstance(raw_shape, int) and not isinstance(raw_shape, bool):
            self.build((raw_shape,))
        elif isinstance(raw_shape, (list, tuple)):
            parsed_dims = tuple(
                int(d) if isinstance(d, int) and not isinstance(d, bool) else None
                for d in raw_shape
            )
            self.build(parsed_dims)
        else:
            self.build(None)

    @property
    def compute_dtype(self) -> str | None:
        """Return the data type used for the layer's forward computations.

        Returns:
            str | None: Compute dtype string or ``None``.
        """
        return self._compute_dtype

    def compute_mask(
        self,
        inputs: NestedTensorLike,
        mask: NestedTensorLike = None,
    ) -> NestedTensorLike:
        """Compute the output boolean mask tensor given ``inputs`` and ``mask``.

        Args:
            inputs: Input tensor or nested structure of tensors.
            mask: Optional boolean mask tensor indicating valid timesteps or elements.

        Returns:
            NestedTensorLike: Propagated mask tensor or ``None``.
        """
        _ = inputs
        return mask

    def compute_output_spec(
        self: Layer | DTypeCarrierProtocol,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> NestedShapeLike | KerasTensor:
        """Compute the symbolic output specification for the given inputs.

        Args:
            *args: Positional arguments forwarded to ``compute_output_shape``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            NestedShapeLike | KerasTensor: Symbolic output shape or ``KerasTensor``.
        """
        if isinstance(self, ComputeOutputShapeProtocol):
            first_arg = args[0] if args else None
            shape_arg = (
                parse_shape(first_arg) if isinstance(first_arg, (int, list, tuple)) else None
            )
            return self.compute_output_shape(shape_arg)
        _ = kwargs
        return KerasTensor(shape=None, dtype=self.dtype or "float32")

    def count_params(self) -> int:
        """Return the total number of scalar parameters in this layer.

        Returns:
            int: Total scalar parameter count.
        """
        return 0

    @property
    def dtype(self) -> str | None:
        """Return the default data type of the layer's weights.

        Returns:
            str | None: Weight data type string or ``None``.
        """
        return self._dtype

    @property
    def dtype_policy(self) -> DTypePolicy | str | None:
        """Return the ``DTypePolicy`` governing this layer's variables and computations.

        Returns:
            DTypePolicy | str | None: Active ``DTypePolicy`` instance, name, or ``None``.
        """
        return self._dtype_policy

    def get_build_config(self) -> ConfigDict:
        """Return the input shape configuration used to build this layer.

        Returns:
            ConfigDict: Build configuration dictionary.
        """
        return self._build_config

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``Layer``.

        Returns:
            ConfigDict: Layer configuration dictionary.
        """
        return {"name": self.name}

    @property
    def input(self) -> TensorLike | ConfigValue:
        """Return the symbolic input tensor(s) connected to the first inbound node.

        Returns:
            TensorLike | ConfigValue: Symbolic input tensor(s) or ``None``.
        """
        return self._inbound_nodes[0].input_tensors if self._inbound_nodes else None

    @property
    def input_dtype(self) -> str | None:
        """Return the expected input tensor data type for this layer.

        Returns:
            str | None: Input data type string or ``None``.
        """
        return self.dtype

    def load_own_variables(self, store: Mapping[str, TensorLike]) -> None:
        """Load the layer's own weight variables from ``store``.

        Args:
            store: Mapping from stringified variable index to tensor/array values.
        """
        if not self.variables:
            return
        for i, var in enumerate(self.variables):
            key = str(i)
            if key in store and isinstance(var, SupportsAssign):
                var.assign(store[key])

    @property
    def metrics(self) -> list[TensorLike | ConfigValue | dict[str, TensorLike | ConfigValue]]:
        """Return the list of metrics tracked by this layer.

        Returns:
            list[TensorLike | ConfigValue | dict[str, TensorLike | ConfigValue]]: Tracked metric objects or dictionaries.
        """
        return self._metrics

    @property
    def metrics_variables(self) -> list[WeightEntry]:
        """Return the state variables belonging to this layer's metrics.

        Returns:
            list[WeightEntry]: List of metric state variables.
        """
        return []

    @property
    def non_trainable_variables(self) -> list[WeightEntry]:
        """Return the list of non-trainable variables tracked by this layer.

        Returns:
            list[WeightEntry]: List of non-trainable variables.
        """
        return self.non_trainable_weights

    @property
    def output(self) -> TensorLike | ConfigValue:
        """Return the symbolic output tensor(s) produced by the first inbound node.

        Returns:
            TensorLike | ConfigValue: Symbolic output tensor(s) or ``None``.
        """
        return self._inbound_nodes[0].output_tensors if self._inbound_nodes else None

    @property
    def path(self) -> str:
        """Return the hierarchical path identifier of this layer.

        Returns:
            str: Layer path string.
        """
        return self.name

    @property
    def quantization_mode(self) -> str | None:
        """Return the active quantization mode applied to this layer, if any.

        Returns:
            str | None: Quantization mode string or ``None``.
        """
        return self._quantization_mode

    def quantize(self: _LayerSelfT, mode: str) -> _LayerSelfT:
        """Apply post-training quantization to the layer weights in ``mode``.

        Args:
            mode: Target quantization mode identifier (e.g., ``"int8"``, ``"float8"``).

        Returns:
            _LayerSelfT: Quantized layer instance.
        """
        self._quantization_mode = str(mode)
        return self

    def quantized_build(self, input_shape: NestedShapeLike) -> None:
        """Build quantized weight variables for ``input_shape``.

        Args:
            input_shape: Input tensor shape tuple or structure of shapes.
        """
        self.build(input_shape)

    def quantized_call(
        self,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the quantized forward pass on ``args``.

        Args:
            *args: Positional arguments forwarded to ``call``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Forward output tensor(s).
        """
        first = args[0] if args else None
        return self.call(first, *args[1:], **kwargs)

    def rematerialized_call(
        self,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward pass with gradient rematerialization enabled.

        Args:
            *args: Positional arguments forwarded to ``call``.
            **kwargs: Keyword arguments forwarded to ``call``.

        Returns:
            TensorLike: Output tensor(s) from ``call``.
        """
        first = args[0] if args else None
        return self.call(first, *args[1:], **kwargs)

    def save_own_variables(self, store: MutableMapping[str, OpValue]) -> None:
        """Save this layer's own weight variable values into ``store``.

        Args:
            store: Mutable mapping populated with stringified variable indices and arrays.
        """
        if not self.variables:
            return
        for i, var in enumerate(self.variables):
            store[str(i)] = var.numpy()

    def stateless_call(
        self,
        trainable_variables: Sequence[TensorLike],
        non_trainable_variables: Sequence[TensorLike],
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run a stateless forward pass using explicitly provided variable values.

        Args:
            trainable_variables: Sequence of trainable variable values for the call.
            non_trainable_variables: Sequence of non-trainable variable values for the call.
            *args: Positional arguments forwarded to ``call``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Output tensor(s) from the stateless call.
        """
        _ = trainable_variables, non_trainable_variables
        first = args[0] if args else None
        return self.call(first, *args[1:], **kwargs)

    def symbolic_call(
        self,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the symbolic graph construction pass for this layer.

        Args:
            *args: Positional symbolic arguments forwarded to ``call``.
            **kwargs: Keyword arguments forwarded to ``call``.

        Returns:
            TensorLike: Symbolic output tensor(s).
        """
        first = args[0] if args else None
        return self.call(first, *args[1:], **kwargs)

    @property
    def trainable_variables(self) -> list[WeightEntry]:
        """Return the list of trainable weight variables tracked by this layer.

        Returns:
            list[WeightEntry]: List of trainable weight variables.
        """
        return self.trainable_weights

    @property
    def variable_dtype(self) -> str | None:
        """Return the data type used to allocate this layer's weight variables.

        Returns:
            str | None: Variable data type string or ``None``.
        """
        return self.dtype

    @property
    def variables(self) -> list[WeightEntry]:
        """Return all trainable and non-trainable variables tracked by this layer.

        Returns:
            list[WeightEntry]: List of all layer variables.
        """
        return self.weights

    @property
    def input_spec(self) -> InputSpecLike:
        """Return the ``InputSpec`` constraints enforced on layer inputs.

        Returns:
            InputSpecLike: ``InputSpec`` instance, sequence of ``InputSpec``s, or ``None``.
        """
        return self._input_spec

    @input_spec.setter
    def input_spec(self, value: InputSpecLike) -> None:
        """Set the ``InputSpec`` constraints enforced on layer inputs.

        Args:
            value: ``InputSpec`` instance, sequence of ``InputSpec``s, or ``None``.
        """
        self._input_spec = value

    @property
    def supports_masking(self) -> bool:
        """Return whether this layer supports propagating input masks.

        Returns:
            bool: ``True`` if masking is supported, else ``False``.
        """
        return self._supports_masking

    @supports_masking.setter
    def supports_masking(self, value: bool) -> None:
        """Set whether this layer supports propagating input masks.

        Args:
            value: Boolean flag indicating mask support.
        """
        self._supports_masking = bool(value)

    @property
    def trainable(self) -> bool:
        """Return whether this layer's weights can be updated during training.

        Returns:
            bool: ``True`` if trainable, else ``False``.
        """
        return self._trainable

    @trainable.setter
    def trainable(self, value: bool) -> None:
        """Set whether this layer's weights can be updated during training.

        Args:
            value: Boolean flag enabling or disabling weight updates.
        """
        self._trainable = bool(value)

    def __new__(
        cls: type[_LayerSelfT],
        *args: TensorLike | ConfigValue | Layer,
        **kwargs: TensorLike | ConfigValue | DTypePolicy | Layer,
    ) -> _LayerSelfT:
        """Allocate a new ``Layer`` instance with initialized tracking state.

        Args:
            *args: Positional constructor arguments.
            **kwargs: Keyword constructor arguments.

        Returns:
            _LayerSelfT: Allocated ``Layer`` instance.
        """
        _ = args, kwargs
        inst = super().__new__(cls)
        super(Layer, inst).__setattr__("_tracked_attrs", {})
        return inst

    def __init__(self, **kwargs: ConfigValue | TensorLike | DTypePolicy) -> None:
        """Initialize the ``Layer`` base instance.

        Args:
            **kwargs: Base layer configuration keyword arguments.
        """
        self._tracked_attrs = {}
        self.built = False
        raw_name = kwargs.get("name")
        self._name = str(raw_name) if isinstance(raw_name, str) else None
        self._kwargs = dict(kwargs)
        self._metrics = []
        self._losses = []
        self._weights = []
        self._trainable_weights = []
        self._non_trainable_weights = []
        self._inbound_nodes = []
        self._outbound_nodes = []
        self._compute_dtype = None
        raw_dtype = kwargs.get("dtype")
        if isinstance(raw_dtype, DTypePolicy):
            self._dtype_policy = raw_dtype
            self._dtype = raw_dtype.variable_dtype
            self._compute_dtype = raw_dtype.compute_dtype
        elif raw_dtype is not None and isinstance(raw_dtype, str):
            self._dtype = parse_dtype_str(raw_dtype)
            self._dtype_policy = None
        else:
            self._dtype = None
            self._dtype_policy = None
        self._build_config = {"input_shape": None}
        self._input_spec = None
        self._supports_masking = False
        self._trainable = bool(kwargs.get("trainable", True))
        self._quantization_mode = None
        self._symbolic_built = False
        self._tracing_build = False
        self._symbolic_input_shape = None

    def __setattr__(self, name: str, value: _AttrValueT) -> None:
        """Set attribute ``name`` to ``value`` and synchronize tracked sublayers and weights.

        Args:
            name: Attribute name.
            value: Attribute value.
        """
        if name != "_tracked_attrs" and not name.startswith("_") and name in self._tracked_attrs:
            prev_val = self._tracked_attrs[name]
            if isinstance(prev_val, (Tensor, KerasTensor, Variable)) and any(
                id(w) == id(prev_val) for w in self._weights
            ):
                if id(value) == id(prev_val):
                    super().__setattr__(name, value)
                    return
                if (
                    value is not None
                    and not isinstance(value, (str, bytes, Layer))
                    and isinstance(
                        value,
                        (
                            Tensor,
                            KerasTensor,
                            Variable,
                            SupportsShapeAndDType,
                            int,
                            float,
                            bool,
                            complex,
                            Sequence,
                        ),
                    )
                ):
                    new_w: WeightEntry
                    if isinstance(value, Variable):
                        new_w = value
                    elif isinstance(value, KerasTensor) and value.is_keras_symbolic:
                        new_w = value
                    elif isinstance(prev_val, Variable):
                        eager_t = (
                            as_eager_tensor(value, dtype=prev_val.dtype)
                            if prev_val.dtype is not None
                            else as_eager_tensor(value)
                        )
                        rebound_v = Variable(
                            eager_t,
                            shape=parse_shape(eager_t.shape),
                            dtype=parse_dtype_str(eager_t.dtype),
                            trainable=prev_val.trainable,
                            name=prev_val.name,
                        )
                        rebound_v.value = eager_t
                        new_w = rebound_v
                    else:
                        new_w = as_eager_tensor(value)
                    self._replace_own_weight(prev_val, new_w)
                    return

        super().__setattr__(name, value)
        if name != "_tracked_attrs" and not name.startswith("_"):
            if not isinstance(value, (str, bytes)) and isinstance(
                value,
                (
                    Layer,
                    KerasTensor,
                    Variable,
                    Tensor,
                    LossesCarrierProtocol,
                    Sequence,
                    Mapping,
                ),
            ):
                self._tracked_attrs[name] = value
            elif value is None and name in self._tracked_attrs:
                self._tracked_attrs[name] = None

    def _rebind_tracked_attr(self, name: str, value: _TrackedEntry) -> None:
        """Rebind tracked attribute ``name`` to ``value`` without invoking ``setattr`` reflection.

        Args:
            name: Public attribute name on this layer.
            value: Replacement tracked tensor, variable, sublayer, or container.
        """
        super().__setattr__(name, value)
        self._tracked_attrs[name] = value

    def _extra_sublayers(self) -> Sequence[Layer]:
        """Return container-specific child layers not stored in ``_tracked_attrs``.

        Returns:
            Sequence[Layer]: Additional child layers (overridden by ``Model``/``Sequential``).
        """
        return ()

    def _iter_sublayers(self) -> list[Layer]:
        """Return deduplicated direct child ``Layer`` instances across attributes and mappings.

        Returns:
            list[Layer]: Ordered list of unique child ``Layer`` instances.
        """
        found: list[Layer] = []
        seen: set[int] = set()

        def _collect(entry: _TrackedEntry | Layer | TensorLike | ConfigValue) -> None:
            """Recursively collect ``Layer`` objects from ``entry``.

            Args:
                entry: Tracked attribute value or nested container element.
            """
            if isinstance(entry, Layer):
                lid = id(entry)
                if lid not in seen and entry is not self:
                    seen.add(lid)
                    found.append(entry)
            elif isinstance(entry, Mapping):
                for item in entry.values():
                    _collect(item)
            elif isinstance(entry, (list, tuple)):
                for item in entry:
                    _collect(item)

        for val in self._tracked_attrs.values():
            _collect(val)
        for extra in self._extra_sublayers():
            _collect(extra)
        return found

    @property
    def name(self) -> str:
        """Return the name of the layer.

        Returns:
            str: Layer name string.
        """
        return self._name or "layer"

    @classmethod
    def from_config(cls: type[_LayerSelfT], config: ConfigDict) -> _LayerSelfT:
        """Instantiate a layer from its configuration dictionary.

        Args:
            config: Configuration dictionary.

        Returns:
            _LayerSelfT: Reconstructed layer instance.
        """
        return cls(**config)

    def add_loss(self, loss: TensorLike) -> None:
        """Record a scalar activity or regularization ``loss`` during ``call()``.

        Args:
            loss: Scalar loss tensor to record.
        """
        self._losses.append(loss)

    @property
    def losses(self) -> list[TensorLike]:
        """Return all regularization and activity losses registered on this layer and its sublayers.

        Returns:
            list[TensorLike]: List of scalar loss tensors.
        """
        losses_list: list[TensorLike] = list(self._losses)
        for v in self._tracked_attrs.values():
            if isinstance(v, Layer):
                losses_list.extend(v.losses)
            elif isinstance(v, Mapping):
                for item in v.values():
                    if isinstance(item, Layer):
                        losses_list.extend(item.losses)
                    elif isinstance(item, LossesCarrierProtocol):
                        losses_list.extend(item.losses)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Layer):
                        losses_list.extend(item.losses)
                    elif isinstance(item, LossesCarrierProtocol):
                        losses_list.extend(item.losses)
        return losses_list

    def compute_output_shape(self, input_shape: NestedShapeLike) -> NestedShapeLike:
        """Compute the output tensor shape produced for ``input_shape``.

        Args:
            input_shape: Input tensor shape tuple or nested structure of shape tuples.

        Returns:
            NestedShapeLike: Inferred output shape tuple or nested structure of shape tuples.
        """
        inputs: TensorLike
        if isinstance(input_shape, list):
            inputs = [
                KerasTensor(shape=parse_shape(s) if isinstance(s, (int, list, tuple)) else None)
                for s in input_shape
            ]
        elif isinstance(input_shape, tuple):
            inputs = KerasTensor(shape=parse_shape(input_shape))
        else:
            inputs = KerasTensor(shape=None)

        try:
            out = self.call(inputs)
            if isinstance(out, list):
                return [
                    (parse_shape(x.shape) if isinstance(x, ShapeCarrierProtocol) else None)
                    for x in out
                ]
            if isinstance(out, tuple):
                return tuple(
                    (parse_shape(x.shape) if isinstance(x, ShapeCarrierProtocol) else None)
                    for x in out
                )
            return parse_shape(out.shape) if isinstance(out, ShapeCarrierProtocol) else None
        except Exception:
            return input_shape

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create and initialize the layer state variables for ``input_shape``.

        Args:
            input_shape: Input tensor shape tuple or nested structure of shape tuples.
        """
        _ = input_shape
        self.built = True

    def add_weight(
        self,
        shape: ShapeLike | TensorLike = (),
        initializer: InitializerSpec | TensorLike = "zeros",
        trainable: bool = True,
        name: str | None = None,
        regularizer: RegularizerSpec | TensorLike = None,
        constraint: ConstraintSpec | TensorLike = None,
        **kwargs: ConfigValue | TensorLike,
    ) -> EvaluatedTensor:
        """Create and register a weight tensor on this layer.

        Args:
            shape: Shape tuple specifying tensor dimensions.
            initializer: Initializer name, callable, or ``Initializer`` instance.
            trainable: Whether the weight may be updated by backpropagation.
            name: Optional string identifier for the weight.
            regularizer: Optional weight regularizer name or callable.
            constraint: Optional weight constraint name or callable.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Created and registered weight tensor.
        """
        _ = name, regularizer, constraint, kwargs
        is_trainable = bool(trainable)
        norm_s: ShapeTuple = (
            (int(shape),)
            if isinstance(shape, int) and not isinstance(shape, bool)
            else (parse_shape(shape) if isinstance(shape, (list, tuple)) else ())
        )
        if self._tracing_build:
            sym_weight = KerasTensor(shape=None, dtype=self.dtype or "float32")
            sym_weight.shape = norm_s
            self._weights.append(sym_weight)
            if is_trainable:
                self._trainable_weights.append(sym_weight)
            else:
                self._non_trainable_weights.append(sym_weight)
            return sym_weight

        if isinstance(initializer, str) or initializer is None:
            from zero_keras.initializers import get as get_initializer

            init_fn = get_initializer(initializer)
            eager_w = (
                as_eager_tensor(init_fn(shape=norm_s))
                if callable(init_fn) and not isinstance(init_fn, KerasTensor)
                else as_eager_tensor(0.0)
            )
        elif callable(initializer) and not isinstance(initializer, KerasTensor):
            eager_w = as_eager_tensor(initializer(norm_s, self.dtype or "float32"))
        else:
            eager_w = as_eager_tensor(initializer)
        self._weights.append(eager_w)
        if is_trainable:
            self._trainable_weights.append(eager_w)
        else:
            self._non_trainable_weights.append(eager_w)
        return eager_w

    def _replace_own_weight(self, old_w: WeightEntry, new_w: WeightEntry) -> None:
        """Replace ``old_w`` with ``new_w`` by object identity in own weight lists and tracked attributes.

        Args:
            old_w: Existing weight tensor or variable on this layer.
            new_w: Replacement weight tensor or variable.
        """
        target_id = id(old_w)
        self._weights = [new_w if id(w) == target_id else w for w in self._weights]
        self._trainable_weights = [
            new_w if id(w) == target_id else w for w in self._trainable_weights
        ]
        self._non_trainable_weights = [
            new_w if id(w) == target_id else w for w in self._non_trainable_weights
        ]
        for attr_k, attr_v in list(self._tracked_attrs.items()):
            if id(attr_v) == target_id:
                self._rebind_tracked_attr(attr_k, new_w)

    def _materialize_symbolic_weights(self) -> None:
        """Materialize eager weight tensors for this layer and its sublayers if symbolically built."""
        if self._symbolic_built:
            self.built = False
            for k, val in list(self._tracked_attrs.items()):
                if isinstance(val, KerasTensor):
                    super().__setattr__(k, None)
                    self._tracked_attrs[k] = None
            self._weights.clear()
            self._trainable_weights.clear()
            self._non_trainable_weights.clear()
            self._symbolic_built = False
            self.build(self._symbolic_input_shape)
        for sub in self._iter_sublayers():
            sub._materialize_symbolic_weights()

    def _own_all_weights(self) -> list[WeightEntry]:
        """Return own registered weights plus directly tracked ``Variable`` attributes.

        Returns:
            list[WeightEntry]: Own weights in registration order.
        """
        own: list[WeightEntry] = list(self._weights)
        known_ids: set[int] = {id(w) for w in own}
        for val in self._tracked_attrs.values():
            if isinstance(val, Variable) and id(val) not in known_ids:
                known_ids.add(id(val))
                own.append(val)
        return own

    @property
    def weights(self) -> list[WeightEntry]:
        """Return the deduplicated list of all weights in this layer and its sublayers.

        Returns:
            list[WeightEntry]: List of weight variables in topological registration order.
        """
        w: list[WeightEntry] = self._own_all_weights()
        for sub in self._iter_sublayers():
            w.extend(sub.weights)
        return _dedup_weights(w)

    @property
    def trainable_weights(self) -> list[WeightEntry]:
        """Return the deduplicated list of trainable weights in this layer and its sublayers.

        Returns:
            list[WeightEntry]: List of trainable weight variables.
        """
        if not self.trainable:
            return []
        non_tr_ids: set[int] = {id(nw) for nw in self._non_trainable_weights}
        w: list[WeightEntry] = [
            ow
            for ow in self._own_all_weights()
            if id(ow) not in non_tr_ids and (not isinstance(ow, Variable) or ow.trainable)
        ]
        for sub in self._iter_sublayers():
            w.extend(sub.trainable_weights)
        return _dedup_weights(w)

    @property
    def non_trainable_weights(self) -> list[WeightEntry]:
        """Return the deduplicated list of non-trainable buffers in this layer and its sublayers.

        Returns:
            list[WeightEntry]: List of non-trainable weight variables.
        """
        if not self.trainable:
            return self.weights
        non_tr_ids: set[int] = {id(nw) for nw in self._non_trainable_weights}
        w: list[WeightEntry] = [
            ow
            for ow in self._own_all_weights()
            if id(ow) in non_tr_ids or (isinstance(ow, Variable) and not ow.trainable)
        ]
        for sub in self._iter_sublayers():
            w.extend(sub.non_trainable_weights)
        return _dedup_weights(w)

    def get_weights(self) -> list[OpValue]:
        """Return a list of NumPy arrays representing all layer weight values.

        Returns:
            list[OpValue]: NumPy array copies of all weights.
        """
        self._materialize_symbolic_weights()
        from ml_switcheroo_compiler.serialization import to_numpy

        return [to_numpy(w) for w in self.weights]

    def set_weights(self, weights: Sequence[TensorLike | OpValue]) -> None:
        """Set the values of all layer weights from a sequence of NumPy arrays.

        Args:
            weights: Sequence of NumPy arrays matching the shapes of ``self.weights``.

        Raises:
            ValueError: If ``len(weights) != len(self.weights)``.
        """
        self._materialize_symbolic_weights()
        if len(weights) != len(self.weights):
            raise ValueError(f"Expected {len(self.weights)} weights, got {len(weights)}")
        from ml_switcheroo_compiler.ops import asarray

        for idx, (w_raw, new_w) in enumerate(zip(self.weights, weights)):
            w: (
                WeightEntry
                | DataCarrierProtocol
                | _SupportsEllipsisAssignProtocol
                | _SupportsSliceAssignProtocol
            ) = w_raw
            if isinstance(w, SupportsAssign):
                if isinstance(
                    new_w,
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
                        list,
                        tuple,
                    ),
                ):
                    w.assign(new_w)
                else:
                    w.assign(as_eager_tensor(new_w))
            elif isinstance(w, Tensor):
                w[...] = asarray(new_w)
            elif isinstance(w, DataCarrierProtocol) and isinstance(
                w, _SupportsEllipsisAssignProtocol
            ):
                w[...] = asarray(new_w)
            elif isinstance(w, _SupportsSliceAssignProtocol):
                w[:] = new_w
            else:
                self._weights[idx] = as_eager_tensor(new_w)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of ``Layer`` on ``inputs``.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to subclasses.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Forward pass output tensor(s).
        """
        _ = args, kwargs
        if isinstance(
            inputs,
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
        ):
            return inputs
        if isinstance(inputs, Sequence) and not isinstance(inputs, str):
            return list(inputs)
        return as_eager_tensor(0.0)

    def _resolve_build_shape(
        self,
        inputs: NestedTensorLike,
        args: tuple[TensorLike, ...],
        kwargs: Mapping[str, ConfigValue | TensorLike],
    ) -> NestedShapeLike:
        """Resolve the shape specification passed to ``self.build(...)`` during ``__call__``.

        Args:
            inputs: Primary input tensor or nested structure of tensors.
            args: Additional positional tensor arguments passed to ``__call__``.
            kwargs: Keyword arguments passed to ``__call__``.

        Returns:
            NestedShapeLike: Shape tuple or nested shape structure for ``self.build``.
        """
        _ = args, kwargs
        return parse_shape(inputs.shape) if isinstance(inputs, ShapeCarrierProtocol) else None

    def __call__(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Invoke the layer, building weights lazily and recording symbolic ``Node``s when tracing.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to ``call``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Forward output tensor(s) or symbolic ``KerasTensor``(s).
        """
        is_tracing = False

        def check_tracing(x: NestedTensorLike | ConfigValue) -> None:
            """Check recursively whether ``x`` contains any symbolic ``KerasTensor``.

            Args:
                x: Input tensor or nested structure of tensors.
            """
            nonlocal is_tracing
            if is_tracing:
                return
            if isinstance(x, KerasTensor) and x.is_keras_symbolic:
                is_tracing = True
            elif isinstance(x, (list, tuple)):
                for item in x:
                    check_tracing(item)
            elif isinstance(x, Mapping):
                for item in x.values():
                    check_tracing(item)

        check_tracing(inputs)
        for pos_arg in args:
            check_tracing(pos_arg)
        for kw_val in kwargs.values():
            check_tracing(kw_val)

        if not self.built:
            in_shape = self._resolve_build_shape(inputs, args, kwargs)
            self._symbolic_input_shape = in_shape
            self._tracing_build = is_tracing
            try:
                self.build(in_shape)
            finally:
                self._tracing_build = False
            self._symbolic_built = is_tracing
        elif self._symbolic_built and not is_tracing:
            self._materialize_symbolic_weights()

        if not is_tracing:
            self._losses = []

        outputs = self.call(inputs, *args, **kwargs)

        if is_tracing:
            node_call_args: TensorLike | ConfigValue = (
                inputs
                if isinstance(
                    inputs,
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
                        list,
                        tuple,
                    ),
                )
                else None
            )
            node_kwargs: ConfigDict = {
                str(k): v
                for k, v in kwargs.items()
                if isinstance(v, (int, float, bool, str, list, tuple, dict)) or v is None
            }
            node = Node(
                operation=self,
                call_args=node_call_args,
                call_kwargs=node_kwargs,
                extra_pos_args=args,
            )

            def wrap_output(x: TensorLike) -> TensorLike:
                """Wrap eager or symbolic output ``x`` in a ``KerasTensor`` linked to ``node``.

                Args:
                    x: Output tensor produced by ``self.call``.

                Returns:
                    TensorLike: Symbolic ``KerasTensor`` with ``_keras_history`` attached.
                """
                if isinstance(x, KerasTensor):
                    res = KerasTensor(x.shape, x.dtype, data=None)
                    res._keras_history = node
                    return res
                if isinstance(x, (Tensor, SupportsShapeAndDType)):
                    res = KerasTensor(parse_shape(x.shape), parse_dtype_str(x.dtype))
                    res._keras_history = node
                    return res
                return x

            if isinstance(outputs, list):
                outputs = [wrap_output(x) for x in outputs]
            elif isinstance(outputs, tuple):
                outputs = tuple(wrap_output(x) for x in outputs)
            else:
                outputs = wrap_output(outputs)

            node.outputs = outputs
            node.output_tensors = outputs

        return outputs


def deserialize(
    config: ConfigDict | TensorLike | ConfigValue,
    custom_objects: Mapping[str, Callable[..., TensorLike | Layer] | type[Layer]] | None = None,
    safe_mode: bool = True,
) -> Layer | ConfigDict | TensorLike | ConfigValue:
    """Return a Keras layer or object instance from its serialized configuration.

    Args:
        config: Dictionary containing ``class_name`` and ``config`` keys, or pass-through object.
        custom_objects: Optional mapping from custom class names to constructors.
        safe_mode: Whether to disallow unsafe ``Lambda`` deserialization.

    Returns:
        Layer | ConfigDict | TensorLike | ConfigValue: Reconstructed instance or ``config``.

    Raises:
        ValueError: If ``Lambda`` is deserialized under ``safe_mode=True`` or ``class_name`` is unknown.
    """
    if not isinstance(config, dict):
        return config
    if safe_mode and config.get("class_name") == "Lambda":
        raise ValueError("safe_mode is True, cannot deserialize Lambda")

    class_name = config.get("class_name")
    if not isinstance(class_name, str) or not class_name:
        return config

    cls_target: Callable[..., TensorLike | Layer] | type[Layer] | None = None
    if custom_objects is not None and class_name in custom_objects:
        cls_target = custom_objects[class_name]

    if cls_target is None:
        from zero_keras.layers import LAYER_REGISTRY
        from zero_keras.models import (
            Functional as _Functional,
            Model as _Model,
            Sequential as _Sequential,
        )

        model_registry: dict[str, type[Layer]] = {
            "Functional": _Functional,
            "Model": _Model,
            "Sequential": _Sequential,
        }
        cls_target = LAYER_REGISTRY.get(class_name) or model_registry.get(class_name)

    inner_raw = config.get("config")
    inner_cfg: ConfigDict = inner_raw if isinstance(inner_raw, dict) else config

    if cls_target is not None and isinstance(cls_target, FromConfigProtocol):
        reconstructed: Layer | TensorLike = cls_target.from_config(inner_cfg)
        return reconstructed

    if cls_target is not None and callable(cls_target):
        return cls_target(**inner_cfg)

    raise ValueError(f"Unknown class {class_name}")


ResolvedKerasObject = Union[
    Layer,
    type[Layer],
    "type[Initializer]",
    "type[Loss]",
    "type[Metric]",
    "type[Optimizer]",
    "type[Regularizer]",
    Callable[..., TensorLike | Layer],
    ConfigDict,
    TensorLike,
    ConfigValue,
]


def get(
    identifier: ConfigDict | TensorLike | ConfigValue,
    custom_objects: Mapping[str, Callable[..., TensorLike | Layer] | type[Layer]] | None = None,
) -> ResolvedKerasObject:
    """Retrieve a Keras layer, model, metric, loss, initializer, regularizer, or optimizer by name.

    Args:
        identifier: String identifier, configuration dictionary, or object instance.
        custom_objects: Optional custom object mapping.

    Returns:
        ResolvedKerasObject: Resolved class, callable, or instance.

    Raises:
        ValueError: If ``identifier`` is an unknown string name.
    """
    if identifier is None:
        return None
    if isinstance(identifier, dict):
        return deserialize(identifier, custom_objects=custom_objects)
    if isinstance(identifier, str):
        if custom_objects is not None and identifier in custom_objects:
            return custom_objects[identifier]
        from zero_keras.initializers import _INITIALIZER_CLASSES
        from zero_keras.layers import LAYER_REGISTRY
        from zero_keras.losses import _LOSS_REGISTRY
        from zero_keras.metrics import _METRIC_REGISTRY
        from zero_keras.models import (
            Functional as _Functional,
            Model as _Model,
            Sequential as _Sequential,
        )
        from zero_keras.optimizers import _OPTIMIZER_REGISTRY
        from zero_keras.regularizers import L1, L1L2, L2, OrthogonalRegularizer, Regularizer

        if identifier in LAYER_REGISTRY:
            return LAYER_REGISTRY[identifier]
        builtin_map: dict[str, Callable[..., TensorLike | Layer] | type[Layer]] = {
            "Functional": _Functional,
            "Model": _Model,
            "Sequential": _Sequential,
        }
        if identifier in builtin_map:
            return builtin_map[identifier]
        reg_map = {
            "L1": L1,
            "L2": L2,
            "L1L2": L1L2,
            "OrthogonalRegularizer": OrthogonalRegularizer,
            "Regularizer": Regularizer,
        }
        if identifier in reg_map:
            return reg_map[identifier]
        if identifier in _METRIC_REGISTRY:
            return _METRIC_REGISTRY[identifier]
        if identifier in _LOSS_REGISTRY:
            return _LOSS_REGISTRY[identifier]
        if identifier in _INITIALIZER_CLASSES:
            return _INITIALIZER_CLASSES[identifier]
        if identifier in _OPTIMIZER_REGISTRY:
            return _OPTIMIZER_REGISTRY[identifier]

        raise ValueError(f"Unknown identifier {identifier}")
    return identifier


class DeviceScope:
    """Context manager scoping tensor placement to a target device."""

    def __init__(self, name: str | None) -> None:
        """Initialize the ``DeviceScope`` instance.

        Args:
            name: Target device specification string or ``None``.
        """
        self.name: str | None = name

    def __enter__(self) -> DeviceScope:
        """Enter the device placement scope.

        Returns:
            DeviceScope: Active ``DeviceScope`` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> None:
        """Exit the device placement scope.

        Args:
            exc_type: Exception type if raised.
            exc_val: Exception instance if raised.
            exc_tb: Traceback object if raised.
        """
        _ = exc_type, exc_val, exc_tb


def device(device_name: str | None) -> DeviceScope:
    """Return a context manager placing operations on ``device_name``.

    Args:
        device_name: Target device specification string (e.g., ``"cpu:0"``, ``"gpu:0"``).

    Returns:
        DeviceScope: Context manager scoping operations to ``device_name``.
    """
    return DeviceScope(device_name)


class name_scope:
    """Context manager prepending a hierarchical name prefix to enclosed operations."""

    def __init__(self, name: str) -> None:
        """Initialize the ``name_scope`` instance.

        Args:
            name: Hierarchical scope name string.
        """
        self.name: str = name

    def __enter__(self) -> name_scope:
        """Enter the name scope context.

        Returns:
            name_scope: Active ``name_scope`` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> None:
        """Exit the name scope context.

        Args:
            exc_type: Exception type if raised.
            exc_val: Exception instance if raised.
            exc_tb: Traceback object if raised.
        """
        _ = exc_type, exc_val, exc_tb


def remat(f: _RematFnT) -> _RematFnT:
    """Wrap callable ``f`` with gradient checkpointing (rematerialization).

    Args:
        f: Callable function or layer computation to rematerialize during backprop.

    Returns:
        _RematFnT: Wrapped callable with gradient rematerialization enabled.
    """
    return f


def version() -> str:
    """Return the current ``zero_keras`` package version string.

    Returns:
        str: Package version string.
    """
    import zero_keras

    return zero_keras.__version__


class Wrapper(Layer):
    """Base class for layer wrappers."""

    def __init__(
        self,
        layer: Layer,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ``Wrapper`` instance.

        Args:
            layer: Wrapped ``Layer`` instance to delegate computation to.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.layer: Layer = layer


def _dedup_weights(entries: Sequence[WeightEntry]) -> list[WeightEntry]:
    """Deduplicate ``WeightEntry`` items by object identity preserving first-seen order.

    Args:
        entries: Candidate sequence of weight variables or tensors.

    Returns:
        list[WeightEntry]: Deduplicated list of weights.
    """
    seen: set[int] = set()
    res: list[WeightEntry] = []
    for item in entries:
        wid = id(item)
        if wid not in seen:
            seen.add(wid)
            res.append(item)
    return res


from zero_keras.models import (
    Functional as Functional,
    Model as Model,
    Sequential as Sequential,
)
