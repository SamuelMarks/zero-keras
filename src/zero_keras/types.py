"""Central domain types and structural protocols for zero_keras.

Provides strict static type aliases and runtime-checkable protocols used across
all modules in zero_keras without relying on ``typing.Any`` or ``object``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import EllipsisType
from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeVar, Union, runtime_checkable

from ml_switcheroo_compiler.core.shape import OpValue, SymNode
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_types import (
    CanonicalAxisIndex,
    ConvKernelLayout,
    DType,
    IdentifierParseError,
    JsonValue,
    NonNegativeFloat,
    Ok,
    SeedU32,
    SpatialLayout,
    StateParadigm,
    UnitIntervalFloat,
    Valid,
    ValidatedShape,
    parse_canonical_axis,
    parse_dtype_result,
    parse_non_negative_float,
    parse_seed_u32,
    parse_unit_interval_float,
    validate_concrete_shape,
)

if TYPE_CHECKING:
    from zero_keras.operations import Node
    from zero_keras.tensors import KerasTensor, Variable

_ConfigSelfT = TypeVar("_ConfigSelfT", covariant=True)
LayerT = TypeVar("LayerT")
MetricT = TypeVar("MetricT")
OptimizerT = TypeVar("OptimizerT")

Scalar = Union[int, float, bool, complex, bytes]
ScalarValue = Union[int, float, bool, str]
DimensionValue = Union[int, None]
ShapeTuple = tuple[DimensionValue, ...]
ShapeSpec = Union[Sequence[DimensionValue], int]
ShapeLike = Union[ShapeTuple, Sequence[DimensionValue], int]
AxisSpec = Union[int, tuple[int, ...], list[int], None]
PaddingMode = Union[Literal["valid", "same", "causal", "full"], str]
DataFormat = Union[Literal["channels_last", "channels_first"], str, None]


@runtime_checkable
class DTypePolicyProtocol(Protocol):
    """Structural protocol for Keras DTypePolicy instances."""

    @property
    def name(self) -> str | None:
        """Return the policy name.

        Returns:
            str | None: Policy name string.
        """

    @property
    def compute_dtype(self) -> str:
        """Return the compute dtype string.

        Returns:
            str: Compute dtype.
        """

    @property
    def variable_dtype(self) -> str:
        """Return the variable storage dtype string.

        Returns:
            str: Variable dtype.
        """


DTypeLike = Union[str, DType, DTypePolicyProtocol, None]


@runtime_checkable
class SymbolicTensorProtocol(Protocol):
    """Structural protocol for symbolic or eager tensor objects."""

    @property
    def shape(self) -> tuple[int | str | SymNode | None, ...]:
        """Return the tensor shape tuple.

        Returns:
            tuple[int | str | SymNode | None, ...]: Dimensions of the tensor.
        """

    @property
    def dtype(self) -> str:
        """Return the standardized data type string.

        Returns:
            str: Data type name.
        """

    def __getitem__(
        self, key: int | slice | tuple[int | slice, ...]
    ) -> Tensor | SymbolicTensorProtocol:
        """Return a sliced or indexed sub-tensor.

        Args:
            key: Integer index, slice, or tuple of indices/slices.

        Returns:
            Tensor | SymbolicTensorProtocol: Indexed tensor view or sub-tensor.
        """


@runtime_checkable
class SupportsShapeAndDType(Protocol):
    """Structural protocol for objects exposing ``shape`` and ``dtype``."""

    @property
    def shape(self) -> tuple[int | str | SymNode | None, ...]:
        """Return the shape tuple.

        Returns:
            tuple[int | str | SymNode | None, ...]: Shape dimensions.
        """

    @property
    def dtype(self) -> str:
        """Return the dtype name.

        Returns:
            str: Dtype string.
        """


@runtime_checkable
class SupportsToNumpy(Protocol):
    """Structural protocol for objects exposing a ``numpy()`` conversion method."""

    def numpy(self) -> OpValue:
        """Convert the underlying data to a NumPy/backend array.

        Returns:
            OpValue: Converted backend array or tensor.
        """


SupportsNumpy = SupportsToNumpy


@runtime_checkable
class SupportsAssign(Protocol):
    """Structural protocol for mutable variable objects exposing ``assign``."""

    def assign(self, value: TensorLike) -> TensorLike | None:
        """Assign a new tensor value in-place.

        Args:
            value: Replacement tensor or scalar value.

        Returns:
            TensorLike | None: Updated variable or None.
        """


@runtime_checkable
class SupportsToBytes(Protocol):
    """Structural protocol for buffer-like objects exposing ``tobytes()``."""

    def tobytes(self) -> bytes:
        """Serialize raw element buffer to bytes.

        Returns:
            bytes: Raw byte representation.
        """


@runtime_checkable
class SupportsUnderlyingTensor(Protocol):
    """Structural protocol for wrapper objects holding an underlying ``_tensor``."""

    @property
    def _tensor(self) -> Tensor:
        """Return the underlying backend ``Tensor``.

        Returns:
            Tensor: Underlying tensor instance.
        """


@runtime_checkable
class SupportsCall(Protocol):
    """Structural protocol for callable objects accepting tensor inputs."""

    def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Invoke the callable on tensor inputs.

        Args:
            *args: Positional tensor arguments.
            **kwargs: Keyword configuration arguments.

        Returns:
            TensorLike: Evaluated tensor output.
        """


@runtime_checkable
class ShapeCarrierProtocol(Protocol):
    """Structural protocol for objects exposing a ``shape`` attribute."""

    @property
    def shape(self) -> tuple[int | str | SymNode | None, ...]:
        """Return the shape tuple.

        Returns:
            tuple[int | str | SymNode | None, ...]: Shape dimensions.
        """


@runtime_checkable
class DTypeCarrierProtocol(Protocol):
    """Structural protocol for objects exposing a ``dtype`` attribute."""

    @property
    def dtype(self) -> str:
        """Return the dtype string.

        Returns:
            str: Data type name.
        """


@runtime_checkable
class DataCarrierProtocol(Protocol):
    """Structural protocol for tensor wrappers exposing a ``data`` attribute."""

    @property
    def data(self) -> TensorLike:
        """Return the backing tensor data.

        Returns:
            TensorLike: Backing data.
        """


@runtime_checkable
class ValueCarrierProtocol(Protocol):
    """Structural protocol for variable wrappers exposing a ``value`` attribute."""

    @property
    def value(self) -> TensorLike:
        """Return the variable value.

        Returns:
            TensorLike: Variable value.
        """


@runtime_checkable
class InboundNodesCarrierProtocol(Protocol):
    """Structural protocol for operations tracking ``_inbound_nodes``."""

    _inbound_nodes: list[Node]


@runtime_checkable
class KerasHistoryProtocol(Protocol):
    """Structural protocol for symbolic tensors carrying ``_keras_history``."""

    _keras_history: Node | None


@runtime_checkable
class ConvConfigProtocol(Protocol):
    """Structural protocol for compiler ``ConvConfig`` instances."""

    window_strides: Sequence[int] | None
    padding: str | Sequence[tuple[int, int]]
    lhs_dilation: Sequence[int] | None
    rhs_dilation: Sequence[int] | None
    dimension_numbers: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None


@runtime_checkable
class ComputeOutputShapeProtocol(Protocol):
    """Structural protocol for layers/operations exposing ``compute_output_shape``."""

    def compute_output_shape(
        self,
        input_shape: ShapeTuple | None,
    ) -> (
        ShapeLike
        | Sequence[ShapeTuple | None]
        | Mapping[str, ShapeTuple | None]
        | TensorLike
        | None
    ):
        """Compute the output shape for ``input_shape``.

        Args:
            input_shape: Input shape specification.

        Returns:
            ShapeLike | Sequence[ShapeTuple | None] | Mapping[str, ShapeTuple | None] | TensorLike | None:
                Computed output shape.
        """


@runtime_checkable
class LossesCarrierProtocol(Protocol):
    """Structural protocol for layers or containers exposing a ``losses`` list."""

    @property
    def losses(self) -> list[TensorLike]:
        """Return tracked regularization or activity losses.

        Returns:
            list[TensorLike]: List of loss tensors.
        """


@runtime_checkable
class IdCarrierProtocol(Protocol):
    """Structural protocol for tensors/variables exposing an ``id`` attribute."""

    @property
    def id(self) -> int:
        """Return the unique identifier of the tensor/variable.

        Returns:
            int: Identifier integer.
        """


@runtime_checkable
class CallMethodProtocol(Protocol):
    """Structural protocol for objects exposing a ``call`` method."""

    def call(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Invoke the object's ``call`` method.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            TensorLike: Result of ``call``.
        """


@runtime_checkable
class VariablesCarrierProtocol(Protocol):
    """Structural protocol for optimizers/layers exposing a ``variables`` sequence."""

    @property
    def variables(self) -> Sequence[Variable | TensorLike]:
        """Return tracked state variables.

        Returns:
            Sequence[Variable | TensorLike]: Sequence of variables.
        """


@runtime_checkable
class BatchShapeCarrierProtocol(Protocol):
    """Structural protocol for symbolic tensors exposing ``batch_shape``."""

    @property
    def batch_shape(self) -> ShapeTuple:
        """Return the full batch shape tuple.

        Returns:
            ShapeTuple: Batch shape tuple.
        """


@runtime_checkable
class NameCarrierProtocol(Protocol):
    """Structural protocol for named Keras objects."""

    @property
    def name(self) -> str | None:
        """Return the object's name.

        Returns:
            str | None: Name string or ``None``.
        """


@runtime_checkable
class KwargsCarrierProtocol(Protocol):
    """Structural protocol for layers storing ``_kwargs``."""

    _kwargs: dict[str, ConfigValue]


@runtime_checkable
class FromConfigProtocol(Protocol, Generic[_ConfigSelfT]):
    """Structural protocol for classes exposing ``from_config``."""

    @classmethod
    def from_config(cls, config: ConfigDict) -> _ConfigSelfT:
        """Instantiate from a configuration dictionary.

        Args:
            config: Configuration dictionary.

        Returns:
            _ConfigSelfT: Reconstructed instance.
        """


@runtime_checkable
class EagerModeConfigProtocol(Protocol):
    """Structural protocol for backend config modules exposing ``eager_mode``."""

    eager_mode: bool


@runtime_checkable
class OptimizerBuildProtocol(Protocol):
    """Structural protocol for optimizers exposing ``build(var_list)``."""

    def build(self, var_list: Sequence[TensorLike]) -> None:
        """Build optimizer state for ``var_list``.

        Args:
            var_list: Sequence of variables.
        """


@runtime_checkable
class BuildableLayerProtocol(Protocol):
    """Structural protocol for layers supporting ``built`` and ``build()``."""

    built: bool

    def build(self, input_shape: ShapeLike | None = None) -> None:
        """Build the layer state for ``input_shape``.

        Args:
            input_shape: Input shape specification.
        """


@runtime_checkable
class MaskComputeProtocol(Protocol):
    """Structural protocol for layers supporting ``compute_mask()``."""

    def compute_mask(self, inputs: TensorLike, mask: TensorLike | None = None) -> TensorLike:
        """Compute an output mask tensor.

        Args:
            inputs: Input tensor.
            mask: Optional incoming mask tensor.

        Returns:
            TensorLike: Computed output mask.
        """


@runtime_checkable
class EndpointCallableProtocol(Protocol):
    """Structural protocol for export archive endpoint callables."""

    def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike | None:
        """Invoke the exported endpoint callable.

        Args:
            *args: Positional tensor arguments.
            **kwargs: Keyword configuration arguments.

        Returns:
            TensorLike | None: Endpoint output tensor.
        """


EpochLogCallbackProtocol = EndpointCallableProtocol


@runtime_checkable
class ScheduleFnProtocol(Protocol):
    """Structural protocol for epoch learning rate schedule functions."""

    def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Compute the scheduled learning rate for an epoch.

        Args:
            *args: Epoch index and optional current learning rate.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Updated learning rate value.
        """


PaddingSpec = Union[PaddingMode, int, Sequence[int], Sequence[tuple[int, int]]]
DataFormatSpec = DataFormat


@runtime_checkable
class VariableCarrierProtocol(Protocol):
    """Structural protocol for mutable variable objects exposing ``shape``, ``dtype``, ``value``, and ``assign``."""

    @property
    def shape(self) -> tuple[int | str | SymNode | None, ...]:
        """Return the variable shape tuple.

        Returns:
            tuple[int | str | SymNode | None, ...]: Shape dimensions.
        """

    @property
    def dtype(self) -> str:
        """Return the variable dtype string.

        Returns:
            str: Data type name.
        """

    @property
    def value(self) -> Tensor:
        """Return the underlying variable tensor value.

        Returns:
            Tensor: Backing tensor.
        """

    def assign(self, value: TensorLike) -> TensorLike | None:
        """Assign a new tensor value in-place.

        Args:
            value: Replacement tensor or scalar value.

        Returns:
            TensorLike | None: Updated variable or None.
        """


KerasTensorProtocol = SymbolicTensorProtocol
VariableProtocol = SupportsAssign

EvaluatedTensor = Union[Tensor, "KerasTensor"]
TensorOrVariable = Union[Tensor, "KerasTensor", "Variable"]
NumericTensor = Union[Tensor, SymbolicTensorProtocol]

ArrayLike = Union[
    Tensor,
    "KerasTensor",
    "Variable",
    SymbolicTensorProtocol,
    Sequence[float],
    Sequence[int],
    Sequence[Sequence[float]],
    Sequence[Sequence[int]],
    float,
    int,
    bool,
]

TensorOrArray = ArrayLike

SymbolicOrEagerTensor = Union[
    Tensor, "KerasTensor", "Variable", KerasTensorProtocol, VariableCarrierProtocol
]

TensorLike = Union[
    Tensor,
    "KerasTensor",
    "Variable",
    SymbolicTensorProtocol,
    VariableCarrierProtocol,
    SupportsShapeAndDType,
    Scalar,
    Sequence["TensorLike"],
]

TensorIndex = Union[
    int,
    slice,
    EllipsisType,
    None,
    TensorLike,
    tuple[Union[int, slice, EllipsisType, None, TensorLike], ...],
]

NestedTensor = Union[
    TensorLike,
    Sequence["NestedTensor"],
    Mapping[str, "NestedTensor"],
]

ConfigValue = Union[
    int,
    float,
    bool,
    str,
    None,
    tuple["ConfigValue", ...],
    list["ConfigValue"],
    dict[str, "ConfigValue"],
    SymbolicTensorProtocol,
    SupportsCall,
]

ConfigDict = dict[str, ConfigValue]
LayerConfigDict = dict[str, ConfigValue]


@runtime_checkable
class SupportsGetConfig(Protocol):
    """Structural protocol for serializable Keras objects with ``get_config``."""

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary.

        Returns:
            ConfigDict: Configuration dictionary.
        """


@runtime_checkable
class KerasSerializable(Protocol):
    """Structural protocol for Keras objects supporting ``get_config`` and ``from_config``."""

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary.

        Returns:
            ConfigDict: Configuration dictionary.
        """

    @classmethod
    def from_config(cls, config: ConfigDict) -> KerasSerializable:
        """Instantiate the object from its configuration dictionary.

        Args:
            config: Configuration dictionary.

        Returns:
            KerasSerializable: Reconstructed instance.
        """


@runtime_checkable
class SeedGeneratorProtocol(Protocol):
    """Structural protocol for random seed generators."""

    def next(self, ordered: bool = True) -> Tensor:
        """Advance and return the next seed state tensor.

        Args:
            ordered: Whether seed advancement is ordered.

        Returns:
            Tensor: Seed state tensor.
        """


SeedLike = Union[int, SeedGeneratorProtocol, Tensor, None]


@runtime_checkable
class ActivationProtocol(Protocol):
    """Structural protocol for Keras activation callables."""

    def __call__(self, x: TensorLike) -> TensorLike:
        """Evaluate the activation on input tensor ``x``.

        Args:
            x: Input tensor or scalar.

        Returns:
            TensorLike: Activated output tensor.
        """


ActivationSpec = Union[str, ActivationProtocol, Callable[[TensorLike], TensorLike], None]


@runtime_checkable
class InitializerProtocol(Protocol):
    """Structural protocol for Keras weight initializers."""

    def __call__(self, shape: ShapeLike, dtype: DTypeLike = None) -> TensorLike:
        """Generate an initialized weight tensor for the given shape and dtype.

        Args:
            shape: Target tensor shape.
            dtype: Optional target data type.

        Returns:
            TensorLike: Initialized weight tensor.
        """

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary.

        Returns:
            ConfigDict: Configuration dictionary.
        """


InitializerSpec = Union[
    str,
    InitializerProtocol,
    Callable[[ShapeLike, DTypeLike], TensorLike],
    None,
]


@runtime_checkable
class RegularizerProtocol(Protocol):
    """Structural protocol for Keras weight/activity regularizers."""

    def __call__(self, x: TensorLike) -> Tensor:
        """Compute regularization penalty for tensor ``x``.

        Args:
            x: Input weight or activity tensor.

        Returns:
            Tensor: Scalar penalty tensor.
        """

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary.

        Returns:
            ConfigDict: Configuration dictionary.
        """


RegularizerSpec = Union[str, RegularizerProtocol, Callable[[TensorLike], Tensor], None]


@runtime_checkable
class ConstraintProtocol(Protocol):
    """Structural protocol for Keras weight constraints."""

    def __call__(self, w: TensorLike) -> Tensor:
        """Project weight tensor ``w`` onto the constraint set.

        Args:
            w: Input weight tensor.

        Returns:
            Tensor: Constrained weight tensor.
        """

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary.

        Returns:
            ConfigDict: Configuration dictionary.
        """


ConstraintSpec = Union[str, ConstraintProtocol, Callable[[TensorLike], Tensor], None]


@runtime_checkable
class LearningRateScheduleProtocol(Protocol):
    """Structural protocol for optimizer learning-rate schedules."""

    def __call__(self, step: int | float | TensorLike) -> Tensor | float:
        """Compute learning rate for the given training step.

        Args:
            step: Current training step index.

        Returns:
            Tensor | float: Evaluated learning rate.
        """

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary.

        Returns:
            ConfigDict: Configuration dictionary.
        """


@runtime_checkable
class LayerProtocol(Protocol):
    """Structural protocol for Keras Layer instances."""

    name: str
    built: bool
    trainable: bool

    def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Invoke the layer forward pass.

        Args:
            *args: Positional input tensors.
            **kwargs: Keyword call options.

        Returns:
            TensorLike: Layer output tensor(s).
        """


@runtime_checkable
class RNNCellProtocol(Protocol):
    """Structural protocol for RNN step cells."""

    @property
    def state_size(self) -> int | tuple[int, ...]:
        """Return the state size(s) of the RNN cell.

        Returns:
            int | tuple[int, ...]: Cell state dimension(s).
        """

    def call(
        self,
        inputs: TensorLike,
        states: Sequence[TensorLike],
        training: bool | None = None,
    ) -> tuple[TensorLike, Sequence[TensorLike]]:
        """Execute one recurrent step.

        Args:
            inputs: Step input tensor.
            states: Previous recurrent state tensors.
            training: Whether in training mode.

        Returns:
            tuple[TensorLike, Sequence[TensorLike]]: Step output and new states.
        """


@runtime_checkable
class LossProtocol(Protocol):
    """Structural protocol for Keras Loss instances."""

    name: str
    reduction: str | None

    def __call__(
        self,
        y_true: TensorLike,
        y_pred: TensorLike,
        sample_weight: TensorLike | None = None,
    ) -> Tensor:
        """Evaluate the loss between ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth targets.
            y_pred: Predicted values.
            sample_weight: Optional sample weights.

        Returns:
            Tensor: Computed loss tensor.
        """


LossSpec = Union[str, LossProtocol, Callable[[TensorLike, TensorLike], TensorLike], None]


@runtime_checkable
class MetricProtocol(Protocol):
    """Structural protocol for stateful Keras Metric instances."""

    name: str

    def update_state(
        self,
        y_true: TensorLike,
        y_pred: TensorLike,
        sample_weight: TensorLike | None = None,
    ) -> None:
        """Accumulate metric statistics for a batch.

        Args:
            y_true: Ground-truth targets.
            y_pred: Predicted values.
            sample_weight: Optional sample weights.
        """

    def result(self) -> TensorLike:
        """Compute and return the current metric value.

        Returns:
            TensorLike: Current metric value.
        """

    def reset_state(self) -> None:
        """Reset all metric state variables to initial values."""


MetricSpec = Union[str, MetricProtocol, Callable[[TensorLike, TensorLike], TensorLike], None]


@runtime_checkable
class OptimizerProtocol(Protocol):
    """Structural protocol for Keras Optimizer instances."""

    iterations: int

    def apply_gradients(self, grads_and_vars: Sequence[tuple[TensorLike, TensorLike]]) -> None:
        """Apply gradients to variables.

        Args:
            grads_and_vars: Sequence of ``(gradient, variable)`` pairs.
        """


OptimizerSpec = Union[str, OptimizerProtocol, None]
LearningRateSpec = Union[float, TensorLike, LearningRateScheduleProtocol]
CustomObjectsDict = dict[
    str, Union[type[SupportsGetConfig], Callable[..., Union[SupportsGetConfig, TensorLike]]]
]


@runtime_checkable
class CallbackProtocol(Protocol):
    """Structural protocol for training lifecycle callbacks."""

    def on_train_begin(self, logs: dict[str, float] | None = None) -> None:
        """Handle start of training.

        Args:
            logs: Optional metric logs dictionary.
        """

    def on_train_end(self, logs: dict[str, float] | None = None) -> None:
        """Handle end of training.

        Args:
            logs: Optional metric logs dictionary.
        """

    def on_epoch_begin(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        """Handle start of an epoch.

        Args:
            epoch: Epoch index.
            logs: Optional metric logs dictionary.
        """

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        """Handle end of an epoch.

        Args:
            epoch: Epoch index.
            logs: Optional metric logs dictionary.
        """


ConfigSerializableProtocol = SupportsGetConfig
StatefulMetricProtocol = MetricProtocol


def parse_shape(
    raw: ShapeLike | Sequence[int | str | SymNode | None] | None,
) -> ShapeTuple:
    """Parse a permissive public ``ShapeLike`` specification into a closed ``ShapeTuple``.

    Args:
        raw: Integer dimension, sequence of dimensions, or ``None``.

    Returns:
        ShapeTuple: Normalized tuple of ``int | None`` dimensions.
    """
    if raw is None:
        return ()
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (raw,)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        dims: list[int | None] = []
        for d in raw:
            if isinstance(d, int) and not isinstance(d, bool):
                dims.append(d)
            elif isinstance(d, str) and d.lstrip("-").isdigit():
                dims.append(int(d))
            else:
                dims.append(None)
        return tuple(dims)
    return ()


def parse_int_shape(
    raw: ShapeLike | Sequence[int | str | SymNode | None] | None,
    dynamic_fallback: int = 1,
) -> tuple[int, ...]:
    """Parse a shape specification into a concrete ``tuple[int, ...]``.

    Args:
        raw: Integer dimension, sequence of dimensions, or ``None``.
        dynamic_fallback: Positive fallback integer substituted for ``None`` dimensions.

    Returns:
        tuple[int, ...]: Concrete integer shape tuple validated via ``validate_concrete_shape`` when non-negative.
    """
    parsed = parse_shape(raw)
    concrete = tuple(d if d is not None else dynamic_fallback for d in parsed)
    validated = validate_concrete_shape(concrete)
    if isinstance(validated, Valid):
        return tuple(int(d) for d in validated.value)
    return concrete


def parse_axes(
    axis: AxisSpec,
    rank: int | None = None,
) -> tuple[int, ...] | None:
    """Parse a permissive ``AxisSpec`` into a normalized ``tuple[int, ...]`` or ``None``.

    Args:
        axis: Single integer axis, sequence of axes, or ``None``.
        rank: Optional tensor rank used to normalize signed axis indices via ``parse_canonical_axis``.

    Returns:
        tuple[int, ...] | None: Normalized axis tuple, or ``None`` when ``axis is None``.
    """
    if axis is None:
        return None
    if isinstance(axis, bool):
        raw_axes: tuple[int, ...] = (int(axis),)
    elif isinstance(axis, int):
        raw_axes = (axis,)
    else:
        raw_axes = tuple(int(a) for a in axis)
    if rank is None:
        return raw_axes
    resolved: list[int] = []
    for a in raw_axes:
        canon = parse_canonical_axis(a, rank)
        resolved.append(int(canon.value) if isinstance(canon, Ok) else (a + rank if a < 0 else a))
    return tuple(resolved)


def parse_dtype_str(
    dtype: DTypeLike,
    default: str = "float32",
) -> str:
    """Parse a permissive ``DTypeLike`` specification into a canonical lowercase dtype string.

    Args:
        dtype: Dtype string, Tier-0 ``DType``, ``DTypePolicyProtocol``, or ``None``.
        default: Fallback dtype string when ``dtype is None``.

    Returns:
        str: Canonical lowercase dtype string (e.g. ``"float32"``).
    """
    if dtype is None:
        return default
    if isinstance(dtype, DTypePolicyProtocol):
        return str(dtype.compute_dtype)
    if isinstance(dtype, DType):
        return str(dtype.value)
    clean = str(dtype).strip()
    if not clean:
        return default
    parsed = parse_dtype_result(clean)
    if isinstance(parsed, Ok):
        return str(parsed.value.value)
    return str(DType.from_str(clean).value)


__all__ = [
    "ActivationProtocol",
    "ActivationSpec",
    "ArrayLike",
    "AxisSpec",
    "BatchShapeCarrierProtocol",
    "BuildableLayerProtocol",
    "CallMethodProtocol",
    "CallbackProtocol",
    "CanonicalAxisIndex",
    "ComputeOutputShapeProtocol",
    "ConfigDict",
    "ConfigSerializableProtocol",
    "ConfigValue",
    "ConstraintProtocol",
    "ConstraintSpec",
    "ConvConfigProtocol",
    "ConvKernelLayout",
    "CustomObjectsDict",
    "DType",
    "DTypeCarrierProtocol",
    "DTypeLike",
    "DTypePolicyProtocol",
    "DataCarrierProtocol",
    "DataFormat",
    "DataFormatSpec",
    "DimensionValue",
    "EagerModeConfigProtocol",
    "EndpointCallableProtocol",
    "EpochLogCallbackProtocol",
    "EvaluatedTensor",
    "FromConfigProtocol",
    "IdCarrierProtocol",
    "IdentifierParseError",
    "InboundNodesCarrierProtocol",
    "InitializerProtocol",
    "InitializerSpec",
    "JsonValue",
    "KerasHistoryProtocol",
    "KerasSerializable",
    "KerasTensorProtocol",
    "KwargsCarrierProtocol",
    "LayerConfigDict",
    "LayerProtocol",
    "LayerT",
    "LearningRateScheduleProtocol",
    "LearningRateSpec",
    "LossProtocol",
    "LossSpec",
    "LossesCarrierProtocol",
    "MaskComputeProtocol",
    "MetricProtocol",
    "MetricSpec",
    "MetricT",
    "NameCarrierProtocol",
    "NestedTensor",
    "NonNegativeFloat",
    "NumericTensor",
    "OptimizerBuildProtocol",
    "OptimizerProtocol",
    "OptimizerSpec",
    "OptimizerT",
    "PaddingMode",
    "PaddingSpec",
    "RNNCellProtocol",
    "RegularizerProtocol",
    "RegularizerSpec",
    "Scalar",
    "ScalarValue",
    "ScheduleFnProtocol",
    "SeedGeneratorProtocol",
    "SeedLike",
    "SeedU32",
    "ShapeCarrierProtocol",
    "ShapeLike",
    "ShapeSpec",
    "ShapeTuple",
    "SpatialLayout",
    "StateParadigm",
    "StatefulMetricProtocol",
    "SupportsAssign",
    "SupportsCall",
    "SupportsGetConfig",
    "SupportsNumpy",
    "SupportsShapeAndDType",
    "SupportsToBytes",
    "SupportsToNumpy",
    "SupportsUnderlyingTensor",
    "SymbolicOrEagerTensor",
    "SymbolicTensorProtocol",
    "TensorIndex",
    "TensorLike",
    "TensorOrArray",
    "TensorOrVariable",
    "UnitIntervalFloat",
    "ValidatedShape",
    "ValueCarrierProtocol",
    "VariableCarrierProtocol",
    "VariableProtocol",
    "VariablesCarrierProtocol",
    "parse_axes",
    "parse_canonical_axis",
    "parse_dtype_result",
    "parse_dtype_str",
    "parse_int_shape",
    "parse_non_negative_float",
    "parse_seed_u32",
    "parse_shape",
    "parse_unit_interval_float",
    "validate_concrete_shape",
]
