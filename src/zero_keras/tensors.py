"""Core symbolic and mutable tensor abstractions (`KerasTensor`, `Variable`, `KerasVariable`, `InputSpec`, `Input`)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Protocol, TypeVar, runtime_checkable

from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue, SymNode
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.core.tensor_comparison import TensorComparisonMixin
import ml_switcheroo_compiler.ops as backend_ops
from ml_switcheroo_compiler.serialization import to_numpy

from zero_keras.operations import Node
from zero_keras.types import (
    AxisSpec,
    ConfigDict,
    ConfigValue,
    ConstraintSpec,
    DTypeLike,
    EagerModeConfigProtocol,
    EvaluatedTensor,
    InitializerSpec,
    RegularizerSpec,
    ShapeCarrierProtocol,
    ShapeLike,
    ShapeTuple,
    TensorIndex,
    TensorLike,
    parse_dtype_str,
    parse_shape,
)

_ShapeSelfT = TypeVar("_ShapeSelfT", bound="TensorShape")
_SpecSelfT = TypeVar("_SpecSelfT", bound="InputSpec")
_VarSelfT = TypeVar("_VarSelfT", bound="Variable")
_CmpT = TypeVar("_CmpT")
_CallInT = TypeVar("_CallInT")


@runtime_checkable
class _AstypeCopyArrayProtocol(Protocol):
    """Protocol for backend/NumPy arrays supporting ``astype(..., copy=...)`` and ``copy()``."""

    def astype(self, dtype: str | DTypeLike, copy: bool = True) -> OpValue:
        """Cast array to ``dtype``.

        Args:
            dtype: Target dtype specifier.
            copy: Whether to allocate a copy.

        Returns:
            OpValue: Cast backend array.
        """

    def copy(self) -> OpValue:
        """Return an explicit copy of the backend array.

        Returns:
            OpValue: Copied backend array.
        """


class TensorShape(tuple[int | None, ...]):
    """Tuple representation of a tensor's dimensions."""

    def __new__(
        cls: type[_ShapeSelfT],
        dims: ShapeLike | Sequence[int | str | SymNode | None] | None = None,
    ) -> _ShapeSelfT:
        """Create a new ``TensorShape`` instance from ``dims``.

        Args:
            dims: Sequence of dimension sizes, integer dimension, or ``None``.

        Returns:
            _ShapeSelfT: Constructed ``TensorShape`` tuple.
        """
        if dims is None:
            return super().__new__(cls, ())
        return super().__new__(cls, parse_shape(dims))

    @property
    def dims(self) -> list[int | None]:
        """Return the dimensions of the shape as a list.

        Returns:
            list[int | None]: List of dimension values.
        """
        return list(self)

    @property
    def rank(self) -> int:
        """Return the number of dimensions (rank) of the tensor shape.

        Returns:
            int: Integer rank of the shape.
        """
        return len(self)

    def as_list(self) -> list[int | None]:
        """Return the tensor shape dimensions as a Python list.

        Returns:
            list[int | None]: List of dimension sizes.
        """
        return list(self)

    def is_fully_defined(self) -> bool:
        """Return whether every dimension in the shape is known (non-None).

        Returns:
            bool: ``True`` if all dimensions are non-None, else ``False``.
        """
        return all(d is not None for d in self)


class KerasTensor(TensorComparisonMixin):
    """Symbolic tensor representation carrying shape, dtype, and graph history."""

    def __init__(
        self,
        shape: ShapeLike | Sequence[int | str | SymNode | None] | None,
        dtype: DTypeLike = "float32",
        name: str | None = None,
        data: TensorLike | None = None,
        sparse: bool = False,
        ragged: bool = False,
    ) -> None:
        """Initialize a symbolic KerasTensor.

        Args:
            shape: Shape tuple of the symbolic tensor (or ``None`` if unranked).
            dtype: Data type string or ``DType``. Defaults to ``"float32"``.
            name: Optional symbolic tensor name.
            data: Optional backing eager tensor or array.
            sparse: Whether the symbolic tensor is sparse.
            ragged: Whether the symbolic tensor is ragged.
        """
        self.shape: ShapeTuple | None = None if shape is None else parse_shape(shape)
        self.dtype: str = parse_dtype_str(dtype)
        self.name: str | None = str(name) if name is not None else None
        self.batch_shape: ShapeTuple | None = self.shape
        self._sparse: bool = bool(sparse)
        self._ragged: bool = bool(ragged)
        self._keras_history: Node | None = None
        self.data: TensorLike | None = data

    @property
    def is_keras_symbolic(self) -> bool:
        """Return whether this ``KerasTensor`` is an unbacked Functional-API symbolic placeholder.

        Returns:
            bool: ``True`` when ``self.data is None``, else ``False``.
        """
        return self.data is None

    def __iter__(self) -> Iterator[KerasTensor]:
        """Disallow iteration over a symbolic ``KerasTensor``.

        Raises:
            TypeError: Always raised because symbolic ``KerasTensor`` instances are not iterable.
        """
        raise TypeError("KerasTensor is not iterable")

    @property
    def ndim(self) -> int | None:
        """Return the number of dimensions of the symbolic tensor.

        Returns:
            int | None: Number of dimensions, or ``None`` if shape is unknown.
        """
        return len(self.shape) if self.shape is not None else None

    @property
    def ragged(self) -> bool:
        """Return whether the symbolic tensor represents a ragged tensor.

        Returns:
            bool: ``True`` if ragged, else ``False``.
        """
        return self._ragged

    def reshape(
        self,
        shape: ShapeLike | Sequence[int | str | SymNode | None] | None,
    ) -> EvaluatedTensor:
        """Return a reshaped tensor or symbolic ``KerasTensor`` preserving graph history.

        Args:
            shape: Target shape tuple.

        Returns:
            EvaluatedTensor: Reshaped evaluated or symbolic tensor.
        """
        from zero_keras import ops

        target = parse_shape(shape) if shape is not None else ()
        if not self.is_keras_symbolic:
            concrete_target = tuple(-1 if d is None else int(d) for d in target)
            return ops.reshape(self, concrete_target)
        res = KerasTensor(shape=shape, dtype=self.dtype, name=self.name)
        from zero_keras.ops.core import _attach_symbolic_unary_history

        _attach_symbolic_unary_history(
            "reshape",
            self,
            res,
            lambda rt: ops.reshape(rt, tuple(-1 if d is None else int(d) for d in target)),
        )
        return res

    @property
    def sparse(self) -> bool:
        """Return whether the symbolic tensor represents a sparse tensor.

        Returns:
            bool: ``True`` if sparse, else ``False``.
        """
        return self._sparse

    def squeeze(self, axis: AxisSpec = None) -> EvaluatedTensor:
        """Remove dimensions of size 1 from the tensor shape.

        Args:
            axis: Optional axis or sequence of axes to squeeze.

        Returns:
            EvaluatedTensor: Squeezed evaluated or symbolic tensor.
        """
        from zero_keras import ops

        if not self.is_keras_symbolic:
            return ops.squeeze(self, axis=axis)
        if self.shape is None:
            res_unranked = KerasTensor(shape=None, dtype=self.dtype, name=self.name)
            from zero_keras.ops.core import _attach_symbolic_unary_history

            _attach_symbolic_unary_history(
                "squeeze",
                self,
                res_unranked,
                lambda rt: ops.squeeze(rt, axis=axis),
            )
            return res_unranked
        allowed_axes: set[int] | None = None
        if axis is not None:
            raw_axes = [axis] if isinstance(axis, int) else list(axis)
            allowed_axes = {(a + len(self.shape) if a < 0 else a) for a in raw_axes}
        new_shape = tuple(
            s
            for i, s in enumerate(self.shape)
            if s != 1 or (allowed_axes is not None and i not in allowed_axes)
        )
        res = KerasTensor(shape=new_shape, dtype=self.dtype, name=self.name)
        from zero_keras.ops.core import _attach_symbolic_unary_history

        _attach_symbolic_unary_history(
            "squeeze",
            self,
            res,
            lambda rt: ops.squeeze(rt, axis=axis),
        )
        return res

    def __call__(
        self,
        x: _CallInT,
        *args: TensorLike | ConfigValue,
        **kwargs: TensorLike | ConfigValue,
    ) -> _CallInT:
        """Return ``x`` unchanged when called as a callable.

        Args:
            x: Input value.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            _CallInT: The input ``x``.
        """
        _ = args, kwargs
        return x

    def item(self) -> float:
        """Extract a scalar float from a 0-D or 1-element backed ``KerasTensor``.

        Returns:
            float: Extracted scalar float value (or ``0.0`` when unbacked).
        """
        if self.data is not None:
            from zero_keras.ops.core import as_eager_tensor

            return float(as_eager_tensor(self.data).item())
        return 0.0

    def assign(self, value: TensorLike) -> EvaluatedTensor:
        """Assign ``value`` into this ``KerasTensor`` in-place and return the updated tensor.

        Args:
            value: Replacement tensor, scalar, or symbolic ``KerasTensor`` payload.

        Returns:
            EvaluatedTensor: This ``KerasTensor`` updated with ``value``.
        """
        if isinstance(value, KerasTensor) and value.is_keras_symbolic:
            self.data = None
            self.shape = value.shape
            self.batch_shape = value.shape
            self.dtype = value.dtype
            return self
        from zero_keras.ops.core import as_eager_tensor

        eager_val = as_eager_tensor(value)
        self.data = eager_val
        self.shape = parse_shape(eager_val.shape)
        self.batch_shape = self.shape
        self.dtype = parse_dtype_str(eager_val.dtype)
        return self

    def __add__(self, other: TensorLike) -> EvaluatedTensor:
        """Add ``other`` to this tensor.

        Args:
            other: Right-hand operand.

        Returns:
            EvaluatedTensor: Sum tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.add(self, other)

    def __radd__(self, other: TensorLike) -> EvaluatedTensor:
        """Add this tensor to ``other``.

        Args:
            other: Left-hand operand.

        Returns:
            EvaluatedTensor: Sum tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.add(other, self)

    def __sub__(self, other: TensorLike) -> EvaluatedTensor:
        """Subtract ``other`` from this tensor.

        Args:
            other: Right-hand operand.

        Returns:
            EvaluatedTensor: Difference tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.subtract(self, other)

    def __rsub__(self, other: TensorLike) -> EvaluatedTensor:
        """Subtract this tensor from ``other``.

        Args:
            other: Left-hand operand.

        Returns:
            EvaluatedTensor: Difference tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.subtract(other, self)

    def __mul__(self, other: TensorLike) -> EvaluatedTensor:
        """Multiply this tensor by ``other``.

        Args:
            other: Right-hand operand.

        Returns:
            EvaluatedTensor: Product tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.multiply(self, other)

    def __rmul__(self, other: TensorLike) -> EvaluatedTensor:
        """Multiply ``other`` by this tensor.

        Args:
            other: Left-hand operand.

        Returns:
            EvaluatedTensor: Product tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.multiply(other, self)

    def __truediv__(self, other: TensorLike) -> EvaluatedTensor:
        """Divide this tensor by ``other``.

        Args:
            other: Right-hand denominator operand.

        Returns:
            EvaluatedTensor: Quotient tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.true_divide(self, other)

    def __rtruediv__(self, other: TensorLike) -> EvaluatedTensor:
        """Divide ``other`` by this tensor.

        Args:
            other: Left-hand numerator operand.

        Returns:
            EvaluatedTensor: Quotient tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.true_divide(other, self)

    def __floordiv__(self, other: TensorLike) -> EvaluatedTensor:
        """Floor-divide this tensor by ``other``.

        Args:
            other: Right-hand denominator operand.

        Returns:
            EvaluatedTensor: Floor-quotient tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.floor_divide(self, other)

    def __rfloordiv__(self, other: TensorLike) -> EvaluatedTensor:
        """Floor-divide ``other`` by this tensor.

        Args:
            other: Left-hand numerator operand.

        Returns:
            EvaluatedTensor: Floor-quotient tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.floor_divide(other, self)

    def __mod__(self, other: TensorLike) -> EvaluatedTensor:
        """Compute elementwise remainder ``self % other``.

        Args:
            other: Right-hand divisor operand.

        Returns:
            EvaluatedTensor: Remainder tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.mod(self, other)

    def __pow__(self, other: TensorLike) -> EvaluatedTensor:
        """Raise this tensor to the power ``other``.

        Args:
            other: Exponent operand.

        Returns:
            EvaluatedTensor: Power tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.power(self, other)

    def __rpow__(self, other: TensorLike) -> EvaluatedTensor:
        """Raise ``other`` to the power of this tensor.

        Args:
            other: Base operand.

        Returns:
            EvaluatedTensor: Power tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.power(other, self)

    def __matmul__(self, other: TensorLike) -> EvaluatedTensor:
        """Matrix-multiply this tensor with ``other``.

        Args:
            other: Right-hand matrix/tensor operand.

        Returns:
            EvaluatedTensor: Matrix product tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.matmul(self, other)

    def __rmatmul__(self, other: TensorLike) -> EvaluatedTensor:
        """Matrix-multiply ``other`` with this tensor.

        Args:
            other: Left-hand matrix/tensor operand.

        Returns:
            EvaluatedTensor: Matrix product tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.matmul(other, self)

    def __neg__(self) -> EvaluatedTensor:
        """Negate this tensor.

        Returns:
            EvaluatedTensor: Negated tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.negative(self)

    def __abs__(self) -> EvaluatedTensor:
        """Compute elementwise absolute value of this tensor.

        Returns:
            EvaluatedTensor: Absolute value tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.abs(self)

    def __lt__(self, other: TensorLike) -> EvaluatedTensor:
        """Compare ``self < other`` elementwise.

        Args:
            other: Right-hand operand.

        Returns:
            EvaluatedTensor: Boolean comparison tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.less(self, other)

    def __le__(self, other: TensorLike) -> EvaluatedTensor:
        """Compare ``self <= other`` elementwise.

        Args:
            other: Right-hand operand.

        Returns:
            EvaluatedTensor: Boolean comparison tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.less_equal(self, other)

    def __gt__(self, other: TensorLike) -> EvaluatedTensor:
        """Compare ``self > other`` elementwise.

        Args:
            other: Right-hand operand.

        Returns:
            EvaluatedTensor: Boolean comparison tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.greater(self, other)

    def __ge__(self, other: TensorLike) -> EvaluatedTensor:
        """Compare ``self >= other`` elementwise.

        Args:
            other: Right-hand operand.

        Returns:
            EvaluatedTensor: Boolean comparison tensor or symbolic ``KerasTensor``.
        """
        from zero_keras import ops

        return ops.greater_equal(self, other)

    def _eq(self, other: OpValue) -> Tensor:
        """Compare elementwise equality ``self == other`` returning a compiler ``Tensor``.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Boolean equality tensor (or ones placeholder when unbacked).
        """
        if self.data is not None:
            from zero_keras.ops.core import as_eager_tensor

            return as_eager_tensor(self.data) == other
        safe_shape = (
            tuple(1 if x is None else x for x in self.shape) if self.shape is not None else ()
        )
        return backend_ops.ones(safe_shape)

    def _ne(self, other: OpValue) -> Tensor:
        """Compare elementwise inequality ``self != other`` returning a compiler ``Tensor``.

        Args:
            other: Right-hand operand.

        Returns:
            Tensor: Boolean inequality tensor (or zeros placeholder when unbacked).
        """
        if self.data is not None:
            from zero_keras.ops.core import as_eager_tensor

            return as_eager_tensor(self.data) != other
        safe_shape = (
            tuple(1 if x is None else x for x in self.shape) if self.shape is not None else ()
        )
        return backend_ops.zeros(safe_shape)

    def __bool__(self) -> bool:
        """Convert this tensor to a boolean in eager mode or raise ``TypeError``.

        Returns:
            bool: Boolean truth value in eager mode.

        Raises:
            TypeError: When evaluated as a Python boolean outside eager scalar mode.
        """
        from ml_switcheroo_compiler.core import config

        if (
            config.eager_mode if isinstance(config, EagerModeConfigProtocol) else False
        ) and self.data is not None:
            try:
                return bool(self.data)
            except Exception:
                pass
        raise TypeError(
            "Using a KerasTensor as a Python bool is not allowed. Use ops.cond or ops.where for data-dependent control flow, or enable eager execution."
        )

    def numpy(self) -> TensorLike | OpValue:
        """Return the backing tensor data.

        Returns:
            TensorLike | OpValue: Backing data array or ``None``.
        """
        return self.data

    def to_backend_array(
        self,
        dtype: DTypeLike = None,
        copy: bool | None = None,
    ) -> OpValue:
        """Convert this symbolic tensor to a NumPy/backend array.

        Args:
            dtype: Optional target NumPy dtype.
            copy: Optional boolean controlling copy behavior.

        Returns:
            OpValue: NumPy/backend array representation.
        """
        from zero_keras.ops.core import as_eager_tensor

        if self.data is not None:
            source: TensorLike = self.data
        else:
            fallback_shape = [d if d is not None else 1 for d in self.shape] if self.shape else [0]
            source = backend_ops.zeros(fallback_shape)

        raw_arr = as_eager_tensor(source).numpy()
        arr: OpValue | _AstypeCopyArrayProtocol = raw_arr

        if isinstance(arr, _AstypeCopyArrayProtocol):
            if dtype is not None:
                return arr.astype(parse_dtype_str(dtype), copy=copy if copy is not None else True)
            if copy:
                return arr.copy()
        return raw_arr

    def __array__(
        self,
        dtype: DTypeLike = None,
        copy: bool | None = None,
    ) -> OpValue:
        """Convert this symbolic tensor to a NumPy array.

        Args:
            dtype: Optional target NumPy dtype.
            copy: Optional boolean controlling copy behavior.

        Returns:
            OpValue: NumPy array representation.
        """
        return self.to_backend_array(dtype=dtype, copy=copy)

    def __getitem__(self, key: TensorIndex | OpValue) -> EvaluatedTensor:
        """Index into the backing tensor data or record a symbolic slice node.

        Args:
            key: Slice or index key.

        Returns:
            EvaluatedTensor: Indexed sub-tensor or symbolic ``KerasTensor``.
        """
        from zero_keras.ops.core import (
            _attach_symbolic_unary_history,
            _infer_getitem_shape,
            as_eager_tensor,
        )

        if self.data is not None:
            return as_eager_tensor(self.data)[key]
        out_shape = _infer_getitem_shape(self.shape, key)
        res = KerasTensor(out_shape, self.dtype)
        _attach_symbolic_unary_history(
            "getitem",
            self,
            res,
            lambda rt: as_eager_tensor(rt)[key],
        )
        return res


def Input(
    shape: ShapeLike | None = None,
    name: str | None = None,
    **kwargs: ConfigValue | TensorLike,
) -> KerasTensor:
    """Instantiate a symbolic ``KerasTensor`` entry point for a Functional model.

    Args:
        shape: Shape tuple specifying tensor dimensions (excluding batch dimension).
        name: Optional string identifier for the input tensor.
        **kwargs: Additional keyword configuration arguments (e.g., ``batch_size``, ``batch_shape``, ``dtype``).

    Returns:
        KerasTensor: Symbolic ``KerasTensor`` representing the model input.
    """
    raw_batch_shape = kwargs.get("batch_shape")
    resolved_batch_shape: ShapeTuple
    if isinstance(raw_batch_shape, Sequence) and not isinstance(raw_batch_shape, (str, bytes)):
        resolved_batch_shape = parse_shape(
            tuple(
                d if isinstance(d, int) and not isinstance(d, bool) else None
                for d in raw_batch_shape
            )
        )
    else:
        raw_bs = kwargs.get("batch_size")
        batch_size: int | None = (
            raw_bs if isinstance(raw_bs, int) and not isinstance(raw_bs, bool) else None
        )
        t_arg = kwargs.get("tensor")
        if shape is not None:
            resolved_batch_shape = (batch_size, *parse_shape(shape))
        elif t_arg is not None and isinstance(t_arg, ShapeCarrierProtocol):
            resolved_batch_shape = parse_shape(t_arg.shape)
        else:
            resolved_batch_shape = (batch_size,)
    raw_dtype = kwargs.get("dtype", "float32")
    dt_str = parse_dtype_str(raw_dtype) if isinstance(raw_dtype, (str, DType)) else "float32"
    kt = KerasTensor(
        resolved_batch_shape,
        dtype=dt_str,
        name=name,
        sparse=bool(kwargs.get("sparse", False)),
        ragged=bool(kwargs.get("ragged", False)),
    )
    kt.batch_shape = resolved_batch_shape
    return kt


class InputSpec:
    """Specification of rank, dtype, and shape for layer inputs."""

    dtype: str | None
    shape: ShapeTuple | None
    ndim: int | None
    max_ndim: int | None
    min_ndim: int | None
    axes: dict[int, int | None] | None
    allow_last_axis_squeeze: bool
    name: str | None
    optional: bool

    def __new__(
        cls: type[_SpecSelfT],
        *args: TensorLike | ConfigValue,
        **kwargs: TensorLike | ConfigValue,
    ) -> _SpecSelfT:
        """Allocate an ``InputSpec`` instance with default fields.

        Args:
            *args: Positional constructor arguments.
            **kwargs: Keyword constructor arguments.

        Returns:
            _SpecSelfT: Allocated ``InputSpec`` instance.
        """
        _ = args, kwargs
        inst = super().__new__(cls)
        inst.dtype = None
        inst.shape = None
        inst.ndim = None
        inst.max_ndim = None
        inst.min_ndim = None
        inst.axes = None
        inst.allow_last_axis_squeeze = False
        inst.name = None
        inst.optional = False
        return inst

    @classmethod
    def from_config(cls: type[_SpecSelfT], config: ConfigDict) -> _SpecSelfT:
        """Instantiate ``InputSpec`` from its serialized configuration dictionary.

        Args:
            config: Configuration dictionary describing object hyperparameters.

        Returns:
            _SpecSelfT: Reconstructed ``InputSpec`` instance.
        """
        raw_dtype = config.get("dtype")
        raw_shape = config.get("shape")
        raw_ndim = config.get("ndim")
        raw_max = config.get("max_ndim")
        raw_min = config.get("min_ndim")
        raw_axes = config.get("axes")
        axes_map: dict[int, int | None] | None = None
        if isinstance(raw_axes, Mapping):
            axes_map = {
                int(k): (int(v) if isinstance(v, int) and not isinstance(v, bool) else None)
                for k, v in raw_axes.items()
                if isinstance(k, (int, str)) and str(k).lstrip("-").isdigit()
            }
        raw_name = config.get("name")
        parsed_shape: ShapeTuple | None = None
        if isinstance(raw_shape, int) and not isinstance(raw_shape, bool):
            parsed_shape = (raw_shape,)
        elif isinstance(raw_shape, (list, tuple)):
            parsed_shape = tuple(
                int(d) if isinstance(d, int) and not isinstance(d, bool) else None
                for d in raw_shape
            )
        return cls(
            dtype=str(raw_dtype) if isinstance(raw_dtype, str) else None,
            shape=parsed_shape,
            ndim=int(raw_ndim)
            if isinstance(raw_ndim, int) and not isinstance(raw_ndim, bool)
            else None,
            max_ndim=int(raw_max)
            if isinstance(raw_max, int) and not isinstance(raw_max, bool)
            else None,
            min_ndim=int(raw_min)
            if isinstance(raw_min, int) and not isinstance(raw_min, bool)
            else None,
            axes=axes_map,
            allow_last_axis_squeeze=bool(config.get("allow_last_axis_squeeze", False)),
            name=str(raw_name) if isinstance(raw_name, str) else None,
            optional=bool(config.get("optional", False)),
        )

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``InputSpec``.

        Returns:
            ConfigDict: Configuration dictionary.
        """
        axes_cfg: ConfigDict = (
            {str(k): v for k, v in self.axes.items()} if self.axes is not None else {}
        )
        return {
            "dtype": self.dtype,
            "shape": list(self.shape) if self.shape is not None else None,
            "ndim": self.ndim,
            "max_ndim": self.max_ndim,
            "min_ndim": self.min_ndim,
            "axes": axes_cfg,
            "allow_last_axis_squeeze": self.allow_last_axis_squeeze,
            "name": self.name,
            "optional": self.optional,
        }

    def __init__(
        self,
        dtype: DTypeLike = None,
        shape: ShapeLike | Sequence[int | str | SymNode | None] | None = None,
        ndim: int | None = None,
        max_ndim: int | None = None,
        min_ndim: int | None = None,
        axes: Mapping[int, int | None] | None = None,
        allow_last_axis_squeeze: bool = False,
        name: str | None = None,
        optional: bool = False,
    ) -> None:
        """Initialize the ``InputSpec`` instance.

        Args:
            dtype: Expected data type string of the input tensor.
            shape: Expected shape tuple of the input tensor.
            ndim: Expected exact rank (number of dimensions) of the input.
            max_ndim: Maximum allowed rank (number of dimensions) of the input.
            min_ndim: Minimum allowed rank (number of dimensions) of the input.
            axes: Optional mapping from axis index to required dimension size.
            allow_last_axis_squeeze: Whether a trailing dimension of size 1 may be squeezed.
            name: Optional string identifier for the input tensor.
            optional: Whether the input entry is optional.
        """
        self.dtype = parse_dtype_str(dtype) if dtype is not None else None
        self.shape = parse_shape(shape) if shape is not None else None
        self.ndim = ndim
        self.max_ndim = max_ndim
        self.min_ndim = min_ndim
        self.axes = dict(axes) if axes is not None else {}
        self.allow_last_axis_squeeze = allow_last_axis_squeeze
        self.name = name
        self.optional = optional


class Variable:
    """Mutable tensor state variable."""

    _value: TensorLike | None
    _aggregation: str | None
    _constraint: ConstraintSpec
    _handle: TensorLike | ConfigValue
    _regularizer: RegularizerSpec
    _synchronization: str | None
    _gradient: TensorLike | None
    shape: ShapeTuple | None
    dtype: str | None
    initializer: InitializerSpec | TensorLike
    trainable: bool
    name: str | None

    def __new__(
        cls: type[_VarSelfT],
        *args: TensorLike | ConfigValue,
        **kwargs: TensorLike | ConfigValue,
    ) -> _VarSelfT:
        """Allocate a ``Variable`` instance with default internal attributes.

        Args:
            *args: Positional constructor arguments.
            **kwargs: Keyword constructor arguments.

        Returns:
            _VarSelfT: Allocated ``Variable`` instance.
        """
        _ = args, kwargs
        inst = super().__new__(cls)
        inst._value = None
        inst._aggregation = None
        inst._constraint = None
        inst._handle = None
        inst._regularizer = None
        inst._synchronization = None
        inst._gradient = None
        inst.shape = None
        inst.dtype = None
        inst.initializer = None
        inst.trainable = True
        inst.name = None
        return inst

    def __getitem__(self, key: TensorIndex | OpValue) -> EvaluatedTensor | None:
        """Index or slice the underlying variable tensor with ``key``.

        Args:
            key: Integer index, slice, or tuple of indices/slices.

        Returns:
            EvaluatedTensor | None: Indexed sub-tensor or ``None`` when uninitialized.
        """
        cur = self.value
        if cur is None:
            return None
        from zero_keras.ops.core import as_eager_tensor

        return as_eager_tensor(cur)[key]

    @property
    def aggregation(self) -> str | None:
        """Return the distributed variable aggregation strategy.

        Returns:
            str | None: Aggregation strategy string or ``None``.
        """
        return self._aggregation

    @aggregation.setter
    def aggregation(self, value: str | None) -> None:
        """Set the distributed variable aggregation strategy.

        Args:
            value: Aggregation strategy string or ``None``.
        """
        self._aggregation = value

    def assign(self, value: TensorLike) -> None:
        """Assign a new tensor ``value`` to this variable in-place.

        Args:
            value: New tensor or array value to store.
        """
        self.value = value

    def assign_add(self, value: TensorLike) -> None:
        """Add ``value`` to the current variable value in-place.

        Args:
            value: Increment tensor or scalar to add.
        """
        from zero_keras import ops

        cur = self.value
        self.value = ops.add(cur, value) if cur is not None else value

    def assign_sub(self, value: TensorLike) -> None:
        """Subtract ``value`` from the current variable value in-place.

        Args:
            value: Decrement tensor or scalar to subtract.
        """
        from zero_keras import ops

        cur = self.value
        self.value = ops.subtract(cur, value) if cur is not None else ops.negative(value)

    @property
    def constraint(self) -> ConstraintSpec:
        """Return the projection constraint function applied to this variable.

        Returns:
            ConstraintSpec: Constraint callable or ``None``.
        """
        return self._constraint

    @constraint.setter
    def constraint(self, value: ConstraintSpec) -> None:
        """Set the projection constraint function applied to this variable.

        Args:
            value: Constraint callable or ``None``.
        """
        self._constraint = value

    @property
    def handle(self) -> TensorLike | ConfigValue:
        """Return the backend resource handle associated with this variable.

        Returns:
            TensorLike | ConfigValue: Backend resource handle or ``None``.
        """
        return self._handle

    @handle.setter
    def handle(self, value: TensorLike | ConfigValue) -> None:
        """Set the backend resource handle associated with this variable.

        Args:
            value: Backend resource handle object.
        """
        self._handle = value

    @property
    def ndim(self) -> int:
        """Return the number of dimensions (rank) of this variable.

        Returns:
            int: Integer number of dimensions.
        """
        return len(self.shape) if self.shape is not None else 0

    def numpy(self) -> OpValue:
        """Convert the variable's current value to a NumPy array.

        Returns:
            OpValue: NumPy array copy of the variable value.
        """
        return to_numpy(self.value)

    def to_backend_array(self, dtype: DTypeLike = None) -> OpValue:
        """Return a NumPy/backend array representation of the variable.

        Args:
            dtype: Optional NumPy data type to cast the array to.

        Returns:
            OpValue: NumPy array representation of the variable.
        """
        from zero_keras.ops.core import as_eager_tensor

        cur = self.value
        source: TensorLike = cur if cur is not None else backend_ops.zeros([0])
        raw_res = as_eager_tensor(source).numpy()
        res: OpValue | _AstypeCopyArrayProtocol = raw_res

        if dtype is not None and isinstance(res, _AstypeCopyArrayProtocol):
            return res.astype(parse_dtype_str(dtype))
        return raw_res

    def __array__(self, dtype: DTypeLike = None) -> OpValue:
        """Return a NumPy array representation for ``np.asarray(variable)``.

        Args:
            dtype: Optional NumPy data type to cast the array to.

        Returns:
            OpValue: NumPy array representation of the variable.
        """
        return self.to_backend_array(dtype=dtype)

    def overwrite_with_gradient(self, gradient: TensorLike) -> None:
        """Directly overwrite the variable value with ``gradient``.

        Args:
            gradient: Gradient tensor used to overwrite the variable.
        """
        self._gradient = gradient
        self.value = gradient

    @property
    def path(self) -> str | None:
        """Return the hierarchical path name of this variable.

        Returns:
            str | None: Variable path string or ``None``.
        """
        return self.name

    @property
    def regularizer(self) -> RegularizerSpec:
        """Return the regularizer callable attached to this variable.

        Returns:
            RegularizerSpec: Regularizer callable or ``None``.
        """
        return self._regularizer

    @regularizer.setter
    def regularizer(self, value: RegularizerSpec) -> None:
        """Set the regularizer callable attached to this variable.

        Args:
            value: Regularizer callable or ``None``.
        """
        self._regularizer = value

    @property
    def synchronization(self) -> str | None:
        """Return the distributed synchronization policy for this variable.

        Returns:
            str | None: Synchronization policy identifier or ``None``.
        """
        return self._synchronization

    @synchronization.setter
    def synchronization(self, value: str | None) -> None:
        """Set the distributed synchronization policy for this variable.

        Args:
            value: Synchronization policy identifier or ``None``.
        """
        self._synchronization = value

    @property
    def value(self) -> TensorLike | None:
        """Return the current tensor value of this variable, initializing lazily if needed.

        Returns:
            TensorLike | None: Current underlying tensor value.
        """
        if self._value is not None:
            return self._value
        if self.shape is not None and self.initializer is not None:
            return self._tensor
        return None

    @value.setter
    def value(self, val: TensorLike | None) -> None:
        """Set the underlying tensor value of this variable.

        Args:
            val: New tensor or array value.
        """
        self._value = val

    def __add__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the elementwise sum ``self + other``.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            EvaluatedTensor: Sum tensor.
        """
        from zero_keras import ops

        return ops.add(self._tensor, other)

    def __radd__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the reflected elementwise sum ``other + self``.

        Args:
            other: Left-hand tensor or scalar operand.

        Returns:
            EvaluatedTensor: Sum tensor.
        """
        from zero_keras import ops

        return ops.add(other, self._tensor)

    def __sub__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the elementwise difference ``self - other``.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            EvaluatedTensor: Difference tensor.
        """
        from zero_keras import ops

        return ops.subtract(self._tensor, other)

    def __rsub__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the reflected elementwise difference ``other - self``.

        Args:
            other: Left-hand tensor or scalar operand.

        Returns:
            EvaluatedTensor: Difference tensor.
        """
        from zero_keras import ops

        return ops.subtract(other, self._tensor)

    def __mul__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the elementwise product ``self * other``.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            EvaluatedTensor: Product tensor.
        """
        from zero_keras import ops

        return ops.multiply(self._tensor, other)

    def __rmul__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the reflected elementwise product ``other * self``.

        Args:
            other: Left-hand tensor or scalar operand.

        Returns:
            EvaluatedTensor: Product tensor.
        """
        from zero_keras import ops

        return ops.multiply(other, self._tensor)

    def __truediv__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the elementwise quotient ``self / other``.

        Args:
            other: Right-hand tensor or scalar divisor.

        Returns:
            EvaluatedTensor: Quotient tensor.
        """
        from zero_keras import ops

        return ops.divide(self._tensor, other)

    def __rtruediv__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the reflected elementwise quotient ``other / self``.

        Args:
            other: Left-hand tensor or scalar dividend.

        Returns:
            EvaluatedTensor: Quotient tensor.
        """
        from zero_keras import ops

        return ops.divide(other, self._tensor)

    def __floordiv__(self, other: TensorLike) -> EvaluatedTensor:
        """Return the elementwise floor quotient ``self // other``.

        Args:
            other: Right-hand tensor or scalar divisor.

        Returns:
            EvaluatedTensor: Floor quotient tensor.
        """
        from zero_keras import ops

        return ops.floor_divide(self._tensor, other)

    def __pow__(self, other: TensorLike) -> EvaluatedTensor:
        """Return elementwise exponentiation ``self ** other``.

        Args:
            other: Exponent operand.

        Returns:
            EvaluatedTensor: Power tensor.
        """
        from zero_keras import ops

        return ops.power(self._tensor, other)

    def __neg__(self) -> EvaluatedTensor:
        """Return elementwise negation ``-self``.

        Returns:
            EvaluatedTensor: Negated tensor.
        """
        from zero_keras import ops

        return ops.negative(self._tensor)

    def __init__(
        self,
        initializer: InitializerSpec | TensorLike,
        shape: ShapeLike | Sequence[int | str | SymNode | None] | None = None,
        dtype: DTypeLike = None,
        trainable: bool = True,
        name: str | None = None,
    ) -> None:
        """Initialize a Keras Variable.

        Args:
            initializer: Initializer name, callable, or initial tensor value.
            shape: Shape tuple of the variable.
            dtype: Data type of the variable.
            trainable: Whether the variable is trainable.
            name: Optional variable name.
        """
        self.initializer = initializer
        self.shape = parse_shape(shape) if shape is not None else None
        self.dtype = parse_dtype_str(dtype) if dtype is not None else None
        self.trainable = trainable
        self.name = name
        self._value = None

    @property
    def _tensor(self) -> Tensor:
        """Materialize and return the backend ``Tensor`` backing this variable.

        Returns:
            Tensor: Materialized backend ``Tensor``.
        """
        from zero_keras.ops.core import as_eager_tensor

        if self._value is None and self.shape is not None:
            if isinstance(self.initializer, str):
                from zero_keras.initializers import get as get_initializer

                init_fn = get_initializer(self.initializer)
                if callable(init_fn) and not isinstance(init_fn, KerasTensor):
                    self._value = init_fn(shape=self.shape, dtype=self.dtype or "float32")
            elif callable(self.initializer) and not isinstance(self.initializer, KerasTensor):
                self._value = self.initializer(self.shape, self.dtype or "float32")
            elif self.initializer is not None:
                self._value = self.initializer
        if self._value is not None:
            return as_eager_tensor(self._value)
        return as_eager_tensor(backend_ops.zeros(()), dtype=self.dtype or "float32")


KerasVariable = Variable


def is_keras_tensor(x: TensorLike) -> bool:
    """Return whether ``x`` is a symbolic ``KerasTensor``.

    Args:
        x: Input tensor or array.

    Returns:
        bool: ``True`` if ``x`` is a ``KerasTensor``, else ``False``.
    """
    return isinstance(x, KerasTensor)


__all__ = [
    "Input",
    "InputSpec",
    "KerasTensor",
    "KerasVariable",
    "TensorShape",
    "Variable",
    "is_keras_tensor",
]
