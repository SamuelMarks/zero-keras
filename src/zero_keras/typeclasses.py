"""GHC Core-style typeclass witness dictionaries, algebraic codecs, and monoids for ``zero_keras``.

Provides explicit frozen witness dictionaries built on ``ml_switcheroo_ir.typeclasses``
for tensor shapes, symbolic/eager tensors, variables, dtypes, devices, configuration
dictionaries, and metric/loss accumulation without runtime reflection or ``typing.cast``.
"""

from __future__ import annotations

from collections.abc import Mapping

from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType, parse_dtype_result
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir.typeclasses import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    INT_EQ,
    INT_ORD,
    INT_SUM_MONOID,
    STR_EQ,
    STR_ORD,
    Codec,
    CodecError,
    Endo,
    Eq,
    Err,
    HashableWitness,
    Invalid,
    JsonCodec,
    Monoid,
    NonEmpty,
    Ok,
    Ord,
    Ordering,
    Pretty,
    Result,
    Semigroup,
    Valid,
    Validation,
    and_then,
    ap_validation,
    fold_result,
    fold_validation,
    map_err,
    map_result,
    map_validation,
    traverse_result,
    traverse_validation_ne,
    tuple_monoid,
    value_or,
    zip_validation2,
    zip_validation3,
)

from zero_keras.utils.generic_utils import standardize_dtype
from zero_keras.tensors import KerasTensor, TensorShape, Variable
from zero_keras.types import ConfigDict, ConfigValue, ShapeTuple


from zero_keras import ops
from zero_keras.ops.core import as_eager_tensor


def _tensor_flat_values(t: Tensor) -> tuple[float, ...]:
    """Extract deterministic flattened numeric values from a concrete compiler ``Tensor``.

    Args:
        t: Concrete backend ``Tensor``.

    Returns:
        tuple[float, ...]: Flattened scalar values in row-major order.
    """
    flat = as_eager_tensor(ops.ravel(t))
    dim0 = flat.shape[0] if len(flat.shape) > 0 else 0
    count = int(dim0) if isinstance(dim0, int) else 0
    return tuple(float(ops.get_item(flat, i).item()) for i in range(count))


def _compiler_tensors_equal(lhs: Tensor, rhs: Tensor) -> bool:
    """Compare two compiler ``Tensor`` values by shape, canonical dtype, and element values.

    Args:
        lhs: Left-hand compiler ``Tensor``.
        rhs: Right-hand compiler ``Tensor``.

    Returns:
        bool: ``True`` if shape, dtype, and all elements match within ``1e-6``.
    """
    if tuple(lhs.shape) != tuple(rhs.shape):
        return False
    if standardize_dtype(lhs.dtype) != standardize_dtype(rhs.dtype):
        return False
    vals_l = _tensor_flat_values(lhs)
    vals_r = _tensor_flat_values(rhs)
    return all(abs(a - b) <= 1e-6 for a, b in zip(vals_l, vals_r))


COMPILER_TENSOR_EQ: Eq[Tensor] = Eq(eq=_compiler_tensors_equal)


def _compare_dim(lhs: int | None, rhs: int | None) -> Ordering:
    """Order optional dimension sizes with ``None`` (dynamic) ordered before static integers.

    Args:
        lhs: Left dimension size or ``None``.
        rhs: Right dimension size or ``None``.

    Returns:
        Ordering: ``Ordering.LT``, ``Ordering.EQ``, or ``Ordering.GT``.
    """
    if lhs is None and rhs is None:
        return Ordering.EQ
    if lhs is None:
        return Ordering.LT
    if rhs is None:
        return Ordering.GT
    return INT_ORD.compare(lhs, rhs)


def _compare_shape_tuples(lhs: ShapeTuple, rhs: ShapeTuple) -> Ordering:
    """Lexicographically compare two ``ShapeTuple`` instances by rank then dimensions.

    Args:
        lhs: Left shape tuple.
        rhs: Right shape tuple.

    Returns:
        Ordering: Deterministic total ordering result.
    """
    rank_cmp = INT_ORD.compare(len(lhs), len(rhs))
    if rank_cmp is not Ordering.EQ:
        return rank_cmp
    for dl, dr in zip(lhs, rhs):
        dim_cmp = _compare_dim(dl, dr)
        if dim_cmp is not Ordering.EQ:
            return dim_cmp
    return Ordering.EQ


SHAPE_TUPLE_EQ: Eq[ShapeTuple] = Eq(eq=lambda a, b: a == b)
SHAPE_TUPLE_ORD: Ord[ShapeTuple] = Ord(
    eq_witness=SHAPE_TUPLE_EQ,
    compare=_compare_shape_tuples,
)
SHAPE_TUPLE_HASH: HashableWitness[ShapeTuple] = HashableWitness(
    eq_witness=SHAPE_TUPLE_EQ,
    hash_value=hash,
)
SHAPE_TUPLE_MONOID: Monoid[ShapeTuple] = Monoid(
    empty=lambda: (),
    semigroup=Semigroup(combine=lambda a, b: (*a, *b)),
)

TENSOR_SHAPE_EQ: Eq[TensorShape] = Eq(eq=lambda a, b: tuple(a) == tuple(b))
TENSOR_SHAPE_ORD: Ord[TensorShape] = Ord(
    eq_witness=TENSOR_SHAPE_EQ,
    compare=lambda a, b: _compare_shape_tuples(tuple(a), tuple(b)),
)
TENSOR_SHAPE_MONOID: Monoid[TensorShape] = Monoid(
    empty=lambda: TensorShape(()),
    semigroup=Semigroup(combine=lambda a, b: TensorShape((*tuple(a), *tuple(b)))),
)


def _keras_tensors_equal(lhs: KerasTensor, rhs: KerasTensor) -> bool:
    """Compare two ``KerasTensor`` instances structurally and by backing data if present.

    Args:
        lhs: Left ``KerasTensor``.
        rhs: Right ``KerasTensor``.

    Returns:
        bool: ``True`` when shape, dtype, sparse, ragged, and backing tensors match.
    """
    if lhs.shape != rhs.shape:
        return False
    if standardize_dtype(lhs.dtype) != standardize_dtype(rhs.dtype):
        return False
    if lhs.sparse != rhs.sparse or lhs.ragged != rhs.ragged:
        return False
    if isinstance(lhs.data, Tensor) and isinstance(rhs.data, Tensor):
        return COMPILER_TENSOR_EQ.eq(lhs.data, rhs.data)
    return (lhs.data is None) == (rhs.data is None)


KERAS_TENSOR_EQ: Eq[KerasTensor] = Eq(eq=_keras_tensors_equal)


def _variables_equal(lhs: Variable, rhs: Variable) -> bool:
    """Compare two ``Variable`` instances by shape, dtype, trainability, and backing tensor value.

    Args:
        lhs: Left ``Variable``.
        rhs: Right ``Variable``.

    Returns:
        bool: ``True`` if variable metadata and tensor payloads are equal.
    """
    if (lhs.shape or ()) != (rhs.shape or ()) or standardize_dtype(lhs.dtype) != standardize_dtype(
        rhs.dtype
    ):
        return False
    if bool(lhs.trainable) != bool(rhs.trainable):
        return False
    t_l = lhs._tensor
    t_r = rhs._tensor
    return COMPILER_TENSOR_EQ.eq(t_l, t_r)


VARIABLE_EQ: Eq[Variable] = Eq(eq=_variables_equal)


def _encode_keras_dtype_to_compiler(dtype_str: str) -> DType:
    """Encode a Keras dtype string into a canonical compiler ``DType``.

    Args:
        dtype_str: Keras dtype string (e.g. ``"float32"``).

    Returns:
        DType: Canonical compiler ``DType`` enum value (falling back to ``DType.float32`` only if empty).
    """
    parsed = parse_dtype_result(dtype_str if dtype_str else "float32")
    if isinstance(parsed, Err):
        return DType.float32
    return parsed.value


def _decode_compiler_dtype_to_keras(dt: DType) -> Result[CodecError, str]:
    """Decode a canonical compiler ``DType`` into its lowercase Keras dtype string.

    Args:
        dt: Canonical compiler ``DType``.

    Returns:
        Result[CodecError, str]: Always ``Ok(dt.value)``.
    """
    return Ok(str(dt.value))


KERAS_DTYPE_CODEC: Codec[DType, str] = Codec(
    encode=_encode_keras_dtype_to_compiler,
    decode=_decode_compiler_dtype_to_keras,
)


def parse_keras_dtype_wire(wire: str) -> Result[CodecError, DType]:
    """Validate and decode an arbitrary dtype wire string into ``Result[CodecError, DType]``.

    Args:
        wire: Candidate dtype name string.

    Returns:
        Result[CodecError, DType]: ``Ok(DType)`` if valid, else ``Err(CodecError)``.
    """
    parsed = parse_dtype_result(wire)
    if isinstance(parsed, Err):
        return Err(
            CodecError(
                path=("dtype",),
                expected="valid Keras dtype string",
                actual_description=repr(wire),
                message=str(parsed.error),
            )
        )
    return Ok(parsed.value)


KERAS_DTYPE_WIRE_CODEC: Codec[str, DType] = Codec(
    encode=lambda dt: str(dt.value),
    decode=parse_keras_dtype_wire,
)


def _encode_keras_device_to_compiler(dev_str: str) -> Device:
    """Encode a Keras device string (e.g., ``"cpu:0"``, ``"gpu:1"``) into a compiler ``Device``.

    Args:
        dev_str: Canonical Keras device string.

    Returns:
        Device: Compiler ``Device`` value.
    """
    clean = dev_str.strip().lower()
    if ":" in clean:
        kind_part, _, idx_part = clean.partition(":")
        ordinal = int(idx_part) if idx_part.isdigit() else 0
    else:
        kind_part = clean or "cpu"
        ordinal = 0
    if kind_part in ("gpu", "cuda"):
        return Device(DeviceType.GPU, ordinal)
    if kind_part == "webgpu":
        return Device(DeviceType.WEBGPU, ordinal)
    return Device(DeviceType.CPU, ordinal)


def _decode_compiler_device_to_keras(dev: Device) -> Result[CodecError, str]:
    """Decode a compiler ``Device`` into a canonical ``"<type>:<index>"`` Keras device string.

    Args:
        dev: Compiler ``Device`` value.

    Returns:
        Result[CodecError, str]: ``Ok("<type>:<index>")``.
    """
    return Ok(f"{dev.type}:{dev.index}")


KERAS_DEVICE_CODEC: Codec[Device, str] = Codec(
    encode=_encode_keras_device_to_compiler,
    decode=_decode_compiler_device_to_keras,
)


def parse_keras_device_wire(wire: str) -> Result[CodecError, Device]:
    """Validate and decode a device wire string into ``Result[CodecError, Device]``.

    Args:
        wire: Candidate device string (e.g. ``"cpu:0"``, ``"gpu:0"``, ``"webgpu:0"``).

    Returns:
        Result[CodecError, Device]: ``Ok(Device)`` if valid, else ``Err(CodecError)``.
    """
    clean = wire.strip().lower()
    if not clean:
        return Err(
            CodecError(
                path=("device",),
                expected="non-empty device string",
                actual_description="''",
                message="Device identifier cannot be empty.",
            )
        )
    if ":" in clean:
        kind_part, _, idx_part = clean.partition(":")
        if not idx_part.isdigit():
            return Err(
                CodecError(
                    path=("device", "index"),
                    expected="non-negative integer ordinal",
                    actual_description=repr(idx_part),
                    message=f"Invalid device index in {wire!r}.",
                )
            )
        ordinal = int(idx_part)
    else:
        kind_part = clean
        ordinal = 0

    if kind_part == "cpu":
        return Ok(Device(DeviceType.CPU, ordinal))
    if kind_part in ("gpu", "cuda"):
        return Ok(Device(DeviceType.GPU, ordinal))
    if kind_part == "webgpu":
        return Ok(Device(DeviceType.WEBGPU, ordinal))
    return Err(
        CodecError(
            path=("device", "type"),
            expected="'cpu', 'gpu', 'cuda', or 'webgpu'",
            actual_description=repr(kind_part),
            message=f"Unsupported device type {kind_part!r}.",
        )
    )


KERAS_DEVICE_WIRE_CODEC: Codec[str, Device] = Codec(
    encode=lambda dev: f"{dev.type}:{dev.index}",
    decode=parse_keras_device_wire,
)


def _combine_metric_logs(lhs: dict[str, float], rhs: dict[str, float]) -> dict[str, float]:
    """Associatively merge two metric log mappings with right-biased latest values.

    Args:
        lhs: Earlier metric log mapping.
        rhs: Newer metric log mapping.

    Returns:
        dict[str, float]: Fresh merged metric dictionary without mutating inputs.
    """
    merged = dict(lhs)
    merged.update(rhs)
    return merged


METRIC_LOGS_MONOID: Monoid[dict[str, float]] = Monoid(
    empty=dict,
    semigroup=Semigroup(combine=_combine_metric_logs),
)

LOSS_TUPLE_MONOID: Monoid[tuple[Tensor, ...]] = tuple_monoid()


def decode_req_int(cfg: Mapping[str, ConfigValue], key: str) -> Result[CodecError, int]:
    """Decode a required integer field ``key`` from a ``ConfigDict`` without ``typing.cast``.

    Args:
        cfg: Source configuration dictionary.
        key: Required field key.

    Returns:
        Result[CodecError, int]: ``Ok(int)`` or ``Err(CodecError)``.
    """
    if key not in cfg:
        return Err(
            CodecError(
                path=(key,),
                expected="int",
                actual_description="missing",
                message=f"Required integer field '{key}' is missing.",
            )
        )
    raw = cfg[key]
    if isinstance(raw, int) and not isinstance(raw, bool):
        return Ok(raw)
    return Err(
        CodecError(
            path=(key,),
            expected="int",
            actual_description=type(raw).__name__,
            message=f"Field '{key}' must be an int.",
        )
    )


def decode_opt_int(
    cfg: Mapping[str, ConfigValue],
    key: str,
    default: int | None = None,
) -> Result[CodecError, int | None]:
    """Decode an optional integer field ``key`` from a ``ConfigDict``.

    Args:
        cfg: Source configuration dictionary.
        key: Field key.
        default: Default integer or ``None`` when absent.

    Returns:
        Result[CodecError, int | None]: ``Ok(int | None)`` or ``Err(CodecError)``.
    """
    if key not in cfg or cfg[key] is None:
        return Ok(default)
    raw = cfg[key]
    if isinstance(raw, int) and not isinstance(raw, bool):
        return Ok(raw)
    return Err(
        CodecError(
            path=(key,),
            expected="int | None",
            actual_description=type(raw).__name__,
            message=f"Field '{key}' must be an int or None.",
        )
    )


def decode_req_float(cfg: Mapping[str, ConfigValue], key: str) -> Result[CodecError, float]:
    """Decode a required numeric float field ``key`` from a ``ConfigDict``.

    Args:
        cfg: Source configuration dictionary.
        key: Required field key.

    Returns:
        Result[CodecError, float]: ``Ok(float)`` or ``Err(CodecError)``.
    """
    if key not in cfg:
        return Err(
            CodecError(
                path=(key,),
                expected="float",
                actual_description="missing",
                message=f"Required float field '{key}' is missing.",
            )
        )
    raw = cfg[key]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return Ok(float(raw))
    return Err(
        CodecError(
            path=(key,),
            expected="float",
            actual_description=type(raw).__name__,
            message=f"Field '{key}' must be numeric.",
        )
    )


def decode_opt_float(
    cfg: Mapping[str, ConfigValue],
    key: str,
    default: float | None = None,
) -> Result[CodecError, float | None]:
    """Decode an optional float field ``key`` from a ``ConfigDict``.

    Args:
        cfg: Source configuration dictionary.
        key: Field key.
        default: Default float or ``None`` when absent.

    Returns:
        Result[CodecError, float | None]: ``Ok(float | None)`` or ``Err(CodecError)``.
    """
    if key not in cfg or cfg[key] is None:
        return Ok(default)
    raw = cfg[key]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return Ok(float(raw))
    return Err(
        CodecError(
            path=(key,),
            expected="float | None",
            actual_description=type(raw).__name__,
            message=f"Field '{key}' must be numeric or None.",
        )
    )


def decode_opt_bool(
    cfg: Mapping[str, ConfigValue],
    key: str,
    default: bool = False,
) -> Result[CodecError, bool]:
    """Decode an optional boolean field ``key`` from a ``ConfigDict``.

    Args:
        cfg: Source configuration dictionary.
        key: Field key.
        default: Default boolean when absent or ``None``.

    Returns:
        Result[CodecError, bool]: ``Ok(bool)`` or ``Err(CodecError)``.
    """
    if key not in cfg or cfg[key] is None:
        return Ok(default)
    raw = cfg[key]
    if isinstance(raw, bool):
        return Ok(raw)
    return Err(
        CodecError(
            path=(key,),
            expected="bool",
            actual_description=type(raw).__name__,
            message=f"Field '{key}' must be a bool.",
        )
    )


def decode_opt_str(
    cfg: Mapping[str, ConfigValue],
    key: str,
    default: str | None = None,
) -> Result[CodecError, str | None]:
    """Decode an optional string field ``key`` from a ``ConfigDict``.

    Args:
        cfg: Source configuration dictionary.
        key: Field key.
        default: Default string or ``None`` when absent.

    Returns:
        Result[CodecError, str | None]: ``Ok(str | None)`` or ``Err(CodecError)``.
    """
    if key not in cfg or cfg[key] is None:
        return Ok(default)
    raw = cfg[key]
    if isinstance(raw, str):
        return Ok(raw)
    return Err(
        CodecError(
            path=(key,),
            expected="str | None",
            actual_description=type(raw).__name__,
            message=f"Field '{key}' must be a str or None.",
        )
    )


def decode_opt_shape(
    cfg: Mapping[str, ConfigValue],
    key: str,
) -> Result[CodecError, ShapeTuple | None]:
    """Decode an optional ``ShapeTuple`` field ``key`` from a ``ConfigDict``.

    Args:
        cfg: Source configuration dictionary.
        key: Field key.

    Returns:
        Result[CodecError, ShapeTuple | None]: ``Ok(ShapeTuple | None)`` or ``Err(CodecError)``.
    """
    if key not in cfg or cfg[key] is None:
        return Ok(None)
    raw = cfg[key]
    if isinstance(raw, (list, tuple)):
        dims: list[int | None] = []
        for idx, item in enumerate(raw):
            if item is None:
                dims.append(None)
            elif isinstance(item, int) and not isinstance(item, bool):
                dims.append(item)
            else:
                return Err(
                    CodecError(
                        path=(key, str(idx)),
                        expected="int | None",
                        actual_description=type(item).__name__,
                        message=f"Invalid dimension at {key}[{idx}].",
                    )
                )
        return Ok(tuple(dims))
    return Err(
        CodecError(
            path=(key,),
            expected="sequence of (int | None)",
            actual_description=type(raw).__name__,
            message=f"Field '{key}' must be a shape list or tuple.",
        )
    )


__all__ = [
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "COMPILER_TENSOR_EQ",
    "Codec",
    "CodecError",
    "ConfigDict",
    "Endo",
    "Eq",
    "Err",
    "HashableWitness",
    "INT_EQ",
    "INT_ORD",
    "INT_SUM_MONOID",
    "Invalid",
    "JsonCodec",
    "KERAS_DEVICE_CODEC",
    "KERAS_DEVICE_WIRE_CODEC",
    "KERAS_DTYPE_CODEC",
    "KERAS_DTYPE_WIRE_CODEC",
    "KERAS_TENSOR_EQ",
    "LOSS_TUPLE_MONOID",
    "METRIC_LOGS_MONOID",
    "Monoid",
    "NonEmpty",
    "Ok",
    "Ord",
    "Ordering",
    "Pretty",
    "Result",
    "SHAPE_TUPLE_EQ",
    "SHAPE_TUPLE_HASH",
    "SHAPE_TUPLE_MONOID",
    "SHAPE_TUPLE_ORD",
    "STR_EQ",
    "STR_ORD",
    "Semigroup",
    "TENSOR_SHAPE_EQ",
    "TENSOR_SHAPE_MONOID",
    "TENSOR_SHAPE_ORD",
    "VARIABLE_EQ",
    "Valid",
    "Validation",
    "and_then",
    "ap_validation",
    "decode_opt_bool",
    "decode_opt_float",
    "decode_opt_int",
    "decode_opt_shape",
    "decode_opt_str",
    "decode_req_float",
    "decode_req_int",
    "fold_result",
    "fold_validation",
    "map_err",
    "map_result",
    "map_validation",
    "parse_keras_device_wire",
    "parse_keras_dtype_wire",
    "traverse_result",
    "traverse_validation_ne",
    "value_or",
    "zip_validation2",
    "zip_validation3",
]
