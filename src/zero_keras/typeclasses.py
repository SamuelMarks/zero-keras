"""GHC Core-style typeclass witness dictionaries, algebraic codecs, and monoids for ``zero_keras``.

Provides explicit frozen witness dictionaries built on Tier-0 ``ml_switcheroo_types``
for tensor shapes, symbolic/eager tensors, variables, dtypes, devices, configuration
dictionaries, and metric/loss accumulation without runtime reflection or ``typing.cast``.
"""

from __future__ import annotations

from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_types import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    DTYPE_EQ,
    DTYPE_HASH,
    DTYPE_ORD,
    DTYPE_PRETTY,
    DTYPE_STR_CODEC,
    INT_EQ,
    INT_ORD,
    INT_SUM_MONOID,
    STR_EQ,
    STR_ORD,
    Codec,
    CodecError,
    DType,
    Device as Tier0Device,
    DeviceType,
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
    contramap_eq,
    contramap_hash,
    contramap_ord,
    fold_result,
    fold_validation,
    lexical_pair_ord,
    map_err,
    map_result,
    map_validation,
    parse_device_spec,
    parse_dtype_result,
    traverse_result,
    traverse_validation_ne,
    tuple_eq,
    tuple_hash_witness,
    tuple_monoid,
    tuple_ord,
    value_or,
    zip_validation2,
    zip_validation3,
)
from ml_switcheroo_types.typeclasses.codec import (
    decode_numeric_list,
    decode_opt_bool,
    decode_opt_float,
    decode_opt_int,
    decode_opt_shape,
    decode_opt_str,
    decode_req_float,
    decode_req_int,
    decode_req_str,
)

from zero_keras import ops
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor, TensorShape, Variable
from zero_keras.types import ConfigDict, ShapeTuple
from zero_keras.utils.generic_utils import standardize_dtype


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


_DIM_EQ: Eq[int | None] = Eq(eq=lambda a, b: a == b)
_DIM_ORD: Ord[int | None] = Ord(eq_witness=_DIM_EQ, compare=_compare_dim)

SHAPE_TUPLE_EQ: Eq[ShapeTuple] = tuple_eq(_DIM_EQ)
SHAPE_TUPLE_ORD: Ord[ShapeTuple] = contramap_ord(
    lexical_pair_ord(INT_ORD, tuple_ord(_DIM_ORD)),
    lambda s: (len(s), s),
)
SHAPE_TUPLE_HASH: HashableWitness[ShapeTuple] = HashableWitness(
    eq_witness=SHAPE_TUPLE_EQ,
    hash_value=hash,
)
SHAPE_TUPLE_MONOID: Monoid[ShapeTuple] = tuple_monoid()

TENSOR_SHAPE_EQ: Eq[TensorShape] = contramap_eq(SHAPE_TUPLE_EQ, tuple)
TENSOR_SHAPE_ORD: Ord[TensorShape] = contramap_ord(SHAPE_TUPLE_ORD, tuple)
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
    """Encode a Keras dtype string into a canonical Tier-0 ``DType`` via ``DTYPE_STR_CODEC``.

    Args:
        dtype_str: Keras dtype string (e.g. ``"float32"``).

    Returns:
        DType: Canonical ``DType`` enum value (falling back to ``DType.float32`` on invalid wire input).
    """
    parsed = DTYPE_STR_CODEC.decode(dtype_str)
    if isinstance(parsed, Err):
        return DType.float32
    return parsed.value


def _decode_compiler_dtype_to_keras(dt: DType) -> Result[CodecError, str]:
    """Decode a canonical Tier-0 ``DType`` into its lowercase Keras dtype string.

    Args:
        dt: Canonical ``DType`` enum value.

    Returns:
        Result[CodecError, str]: Always ``Ok(DTYPE_STR_CODEC.encode(dt))``.
    """
    return Ok(DTYPE_STR_CODEC.encode(dt))


KERAS_DTYPE_CODEC: Codec[DType, str] = Codec(
    encode=_encode_keras_dtype_to_compiler,
    decode=_decode_compiler_dtype_to_keras,
)

KERAS_DTYPE_WIRE_CODEC: Codec[str, DType] = DTYPE_STR_CODEC
parse_keras_dtype_wire = DTYPE_STR_CODEC.decode


def _encode_keras_device_to_compiler(dev_str: str) -> Device:
    """Encode a Keras device string (e.g., ``"cpu:0"``, ``"gpu:1"``) into a compiler ``Device``.

    Args:
        dev_str: Canonical Keras device string.

    Returns:
        Device: Compiler ``Device`` value resolved via Tier-0 ``DEVICE_STR_CODEC``.
    """
    parsed = DEVICE_STR_CODEC.decode(dev_str)
    if isinstance(parsed, Ok):
        dt = (
            DeviceType.GPU
            if parsed.value.device_type is DeviceType.CUDA
            else parsed.value.device_type
        )
        return Device(dt, parsed.value.index)
    kind_part = dev_str.strip().lower().partition(":")[0]
    if kind_part in ("gpu", "cuda"):
        return Device(DeviceType.GPU, 0)
    return Device(DeviceType.CPU, 0)


def _decode_compiler_device_to_keras(dev: Device) -> Result[CodecError, str]:
    """Decode a compiler ``Device`` into a canonical ``"<type>:<index>"`` Keras device string.

    Args:
        dev: Compiler ``Device`` value.

    Returns:
        Result[CodecError, str]: ``Ok(DEVICE_STR_CODEC.encode(dev))``.
    """
    return Ok(DEVICE_STR_CODEC.encode(dev))


KERAS_DEVICE_CODEC: Codec[Device, str] = Codec(
    encode=_encode_keras_device_to_compiler,
    decode=_decode_compiler_device_to_keras,
)

KERAS_DEVICE_WIRE_CODEC: Codec[str, Tier0Device] = DEVICE_STR_CODEC
parse_keras_device_wire = DEVICE_STR_CODEC.decode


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

__all__ = [
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "COMPILER_TENSOR_EQ",
    "Codec",
    "CodecError",
    "ConfigDict",
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "DTYPE_EQ",
    "DTYPE_HASH",
    "DTYPE_ORD",
    "DTYPE_PRETTY",
    "DTYPE_STR_CODEC",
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
    "Tier0Device",
    "VARIABLE_EQ",
    "Valid",
    "Validation",
    "and_then",
    "ap_validation",
    "contramap_eq",
    "contramap_hash",
    "contramap_ord",
    "decode_numeric_list",
    "decode_opt_bool",
    "decode_opt_float",
    "decode_opt_int",
    "decode_opt_shape",
    "decode_opt_str",
    "decode_req_float",
    "decode_req_int",
    "decode_req_str",
    "fold_result",
    "fold_validation",
    "lexical_pair_ord",
    "map_err",
    "map_result",
    "map_validation",
    "parse_device_spec",
    "parse_dtype_result",
    "parse_keras_device_wire",
    "parse_keras_dtype_wire",
    "traverse_result",
    "traverse_validation_ne",
    "tuple_eq",
    "tuple_hash_witness",
    "tuple_monoid",
    "tuple_ord",
    "value_or",
    "zip_validation2",
    "zip_validation3",
]
