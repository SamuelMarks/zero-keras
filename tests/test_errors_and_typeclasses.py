"""Unit and algebraic-law tests for ``zero_keras.errors``, ``zero_keras.typeclasses``, and ``zero_keras.types``."""

from __future__ import annotations

from dataclasses import dataclass

from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_types import (
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_STR_CODEC,
    DTYPE_EQ,
    DTYPE_HASH,
    DTYPE_ORD,
    DTYPE_STR_CODEC,
    ConvKernelLayout,
    DType,
    Device as Tier0Device,
    DeviceType,
    SpatialLayout,
    StateParadigm,
    parse_canonical_axis,
    parse_dtype_result,
    parse_non_negative_float,
    parse_seed_u32,
    parse_unit_interval_float,
    tuple_eq,
    tuple_ord,
    validate_concrete_shape,
)
import ml_switcheroo_types.typeclasses.codec as mst_codec
from ml_switcheroo_types import (
    CodecError,
    Err,
    Invalid,
    JsonValue,
    NonEmpty,
    Ok,
    Ordering,
    Valid,
)
import pytest

from zero_keras.errors import (
    ZERO_KERAS_ERROR_EQ,
    ZERO_KERAS_ERROR_PRETTY,
    AxisBoundsFault,
    CompilerUpstreamFault,
    ConfigurationFault,
    DatasetPipelineFault,
    DTypeResolutionFault,
    GraphTopologyFault,
    LayerStateFault,
    LookupKeyFault,
    SerializationFault,
    ShapeUnificationFault,
    ZeroKerasDomainError,
    ZeroKerasError,
    ZeroKerasKeyError,
    ZeroKerasRuntimeError,
    ZeroKerasTypeError,
    ZeroKerasValueError,
    fault_to_exception,
    format_zero_keras_domain_error,
    identifier_error_to_fault,
    raise_on_fault,
    raise_on_invalid,
)
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor, TensorShape, Variable
from zero_keras.typeclasses import (
    COMPILER_TENSOR_EQ,
    INT_EQ,
    INT_ORD,
    KERAS_DEVICE_CODEC,
    KERAS_DEVICE_WIRE_CODEC,
    KERAS_DTYPE_CODEC,
    KERAS_DTYPE_WIRE_CODEC,
    KERAS_TENSOR_EQ,
    LOSS_TUPLE_MONOID,
    METRIC_LOGS_MONOID,
    SHAPE_TUPLE_EQ,
    SHAPE_TUPLE_HASH,
    SHAPE_TUPLE_MONOID,
    SHAPE_TUPLE_ORD,
    TENSOR_SHAPE_EQ,
    TENSOR_SHAPE_MONOID,
    TENSOR_SHAPE_ORD,
    VARIABLE_EQ,
    decode_numeric_list,
    decode_opt_bool,
    decode_opt_float,
    decode_opt_int,
    decode_opt_shape,
    decode_opt_str,
    decode_req_float,
    decode_req_int,
    decode_req_str,
    parse_keras_device_wire,
    parse_keras_dtype_wire,
)
from zero_keras.types import (
    parse_axes,
    parse_dtype_str,
    parse_int_shape,
    parse_shape,
)


def test_domain_error_variants_pretty_eq_and_exception_mapping() -> None:
    """Verify formatting, equality witnesses, and ``ZeroKerasError`` exception mapping across all 10 variants."""
    variants: tuple[ZeroKerasDomainError, ...] = (
        ShapeUnificationFault("matmul", "(2, 3)", (2, 4), "inner dims differ"),
        DTypeResolutionFault("bad_dt", "unknown precision identifier"),
        DTypeResolutionFault("object_dt", "unsupported Python type"),
        AxisBoundsFault(axis=5, rank=2, operation="sum"),
        LayerStateFault(layer_name="dense", invariant="built", reason="unbuilt layer"),
        GraphTopologyFault(node_desc="node_0", reason="disconnected graph"),
        SerializationFault(
            codec_error=CodecError(
                path=("config", "units"),
                expected="int",
                actual_description="str",
                message="must be integer",
            ),
            target_type="Dense",
        ),
        SerializationFault(
            codec_error=CodecError(
                path=(),
                expected="dict",
                actual_description="list",
                message="root must be mapping",
            ),
            target_type="Model",
        ),
        DatasetPipelineFault(stage="split", reason="empty dataset"),
        ConfigurationFault(component="Adam", parameter="learning_rate", reason="negative"),
        LookupKeyFault(namespace="layers", key="MissingLayer"),
        CompilerUpstreamFault(
            compiler_error=InvariantViolationFault(
                subsystem="ir",
                invariant="non_empty",
                context="empty block",
            )
        ),
    )

    for idx, fault in enumerate(variants):
        rendered = format_zero_keras_domain_error(fault)
        assert rendered == ZERO_KERAS_ERROR_PRETTY.render(fault)
        assert len(rendered) > 5
        assert ZERO_KERAS_ERROR_EQ.eq(fault, fault)
        other = variants[(idx + 1) % len(variants)]
        assert not ZERO_KERAS_ERROR_EQ.eq(fault, other)

    assert isinstance(fault_to_exception(variants[0]), ZeroKerasValueError)
    assert isinstance(fault_to_exception(variants[1]), ZeroKerasValueError)
    assert isinstance(fault_to_exception(variants[2]), ZeroKerasTypeError)
    assert isinstance(fault_to_exception(variants[3]), ZeroKerasValueError)
    assert isinstance(fault_to_exception(variants[4]), ZeroKerasRuntimeError)
    assert isinstance(fault_to_exception(variants[5]), ZeroKerasRuntimeError)
    assert isinstance(fault_to_exception(variants[6]), ZeroKerasValueError)
    assert "<root>" in format_zero_keras_domain_error(variants[7])
    assert isinstance(fault_to_exception(variants[8]), ZeroKerasValueError)
    assert isinstance(fault_to_exception(variants[9]), ZeroKerasValueError)
    assert isinstance(fault_to_exception(variants[10]), ZeroKerasKeyError)
    assert isinstance(fault_to_exception(variants[11]), ZeroKerasRuntimeError)

    assert raise_on_fault(Ok(123)) == 123
    with pytest.raises(ZeroKerasKeyError) as key_exc:
        raise_on_fault(Err(LookupKeyFault(namespace="metrics", key="unknown")))
    assert isinstance(key_exc.value, ZeroKerasError)
    assert isinstance(key_exc.value.fault, LookupKeyFault)

    assert raise_on_invalid(Valid("valid_payload")) == "valid_payload"
    with pytest.raises(ZeroKerasRuntimeError):
        raise_on_invalid(
            Invalid(
                NonEmpty(
                    head=GraphTopologyFault(node_desc="out", reason="cycle"),
                    tail=(),
                )
            )
        )


def test_tensor_shape_and_variable_typeclass_witnesses() -> None:
    """Verify ``Eq``, ``Ord``, ``HashableWitness``, and ``Monoid`` laws for tensors, shapes, and variables."""
    t_a = as_eager_tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    t_b = as_eager_tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    t_c = as_eager_tensor([[1.0, 2.0], [3.0, 9.0]], dtype="float32")
    t_d = as_eager_tensor([1.0, 2.0], dtype="float32")
    t_e = as_eager_tensor([[1, 2], [3, 4]], dtype="int32")
    t_empty = as_eager_tensor([], dtype="float32")

    assert COMPILER_TENSOR_EQ.eq(t_a, t_b)
    assert COMPILER_TENSOR_EQ.eq(t_empty, t_empty)
    assert not COMPILER_TENSOR_EQ.eq(t_a, t_c)
    assert not COMPILER_TENSOR_EQ.eq(t_a, t_d)
    assert not COMPILER_TENSOR_EQ.eq(t_a, t_e)

    s1 = (None, 4)
    s2 = (2, 4)
    s3 = (2, None)
    s4 = (2,)
    assert SHAPE_TUPLE_EQ.eq(s1, (None, 4))
    assert SHAPE_TUPLE_HASH.hash_value(s1) == hash((None, 4))
    assert SHAPE_TUPLE_ORD.compare(s4, s1) is Ordering.LT
    assert SHAPE_TUPLE_ORD.compare(s1, s1) is Ordering.EQ
    assert SHAPE_TUPLE_ORD.compare(s1, s2) is Ordering.LT
    assert SHAPE_TUPLE_ORD.compare(s2, s3) is Ordering.GT
    assert SHAPE_TUPLE_ORD.compare((2, 3), (2, 5)) is Ordering.LT

    # Monoid identity & associativity laws for SHAPE_TUPLE_MONOID and TENSOR_SHAPE_MONOID
    e_s = SHAPE_TUPLE_MONOID.empty()
    assert SHAPE_TUPLE_MONOID.semigroup.combine(e_s, s2) == s2
    assert SHAPE_TUPLE_MONOID.semigroup.combine(s2, e_s) == s2
    lhs_comb = SHAPE_TUPLE_MONOID.semigroup.combine(
        SHAPE_TUPLE_MONOID.semigroup.combine(s1, s2),
        s4,
    )
    rhs_comb = SHAPE_TUPLE_MONOID.semigroup.combine(
        s1,
        SHAPE_TUPLE_MONOID.semigroup.combine(s2, s4),
    )
    assert lhs_comb == rhs_comb

    ts1 = TensorShape((None, 4))
    ts2 = TensorShape((2, 4))
    assert TENSOR_SHAPE_EQ.eq(ts1, TensorShape((None, 4)))
    assert TENSOR_SHAPE_ORD.compare(ts1, ts2) is Ordering.LT
    ts_e = TENSOR_SHAPE_MONOID.empty()
    assert TENSOR_SHAPE_EQ.eq(TENSOR_SHAPE_MONOID.semigroup.combine(ts_e, ts2), ts2)

    # KerasTensor Eq branches
    kt_sym_a = KerasTensor((None, 3), dtype="float32")
    kt_sym_b = KerasTensor((None, 3), dtype="float32")
    kt_sym_diff_shape = KerasTensor((None, 4), dtype="float32")
    kt_sym_diff_dt = KerasTensor((None, 3), dtype="int32")
    kt_sym_sparse = KerasTensor((None, 3), dtype="float32", sparse=True)
    kt_backed_a = KerasTensor((2, 2), dtype="float32", data=t_a)
    kt_backed_b = KerasTensor((2, 2), dtype="float32", data=t_b)
    kt_backed_c = KerasTensor((2, 2), dtype="float32", data=t_c)
    kt_unbacked_22 = KerasTensor((2, 2), dtype="float32")

    assert KERAS_TENSOR_EQ.eq(kt_sym_a, kt_sym_b)
    assert not KERAS_TENSOR_EQ.eq(kt_sym_a, kt_sym_diff_shape)
    assert not KERAS_TENSOR_EQ.eq(kt_sym_a, kt_sym_diff_dt)
    assert not KERAS_TENSOR_EQ.eq(kt_sym_a, kt_sym_sparse)
    assert KERAS_TENSOR_EQ.eq(kt_backed_a, kt_backed_b)
    assert not KERAS_TENSOR_EQ.eq(kt_backed_a, kt_backed_c)
    assert not KERAS_TENSOR_EQ.eq(kt_backed_a, kt_unbacked_22)

    # Variable Eq branches
    v1 = Variable("zeros", shape=(2,), dtype="float32", trainable=True)
    v2 = Variable("zeros", shape=(2,), dtype="float32", trainable=True)
    v_diff_shape = Variable("zeros", shape=(3,), dtype="float32", trainable=True)
    v_diff_dt = Variable("zeros", shape=(2,), dtype="int32", trainable=True)
    v_non_train = Variable("zeros", shape=(2,), dtype="float32", trainable=False)
    v_ones = Variable("ones", shape=(2,), dtype="float32", trainable=True)

    assert VARIABLE_EQ.eq(v1, v2)
    assert not VARIABLE_EQ.eq(v1, v_diff_shape)
    assert not VARIABLE_EQ.eq(v1, v_diff_dt)
    assert not VARIABLE_EQ.eq(v1, v_non_train)
    assert not VARIABLE_EQ.eq(v1, v_ones)


def test_dtype_device_and_config_codecs() -> None:
    """Verify round-trip laws and error handling for dtype, device, metric-log, and config codecs."""
    for dt_name, dt_enum in (
        ("float32", DType.float32),
        ("float64", DType.float64),
        ("int32", DType.int32),
        ("bool", DType.bool),
    ):
        assert KERAS_DTYPE_CODEC.encode(dt_name) is dt_enum
        assert KERAS_DTYPE_CODEC.decode(dt_enum) == Ok(dt_name)
        assert KERAS_DTYPE_WIRE_CODEC.encode(dt_enum) == dt_name
        assert KERAS_DTYPE_WIRE_CODEC.decode(dt_name) == Ok(dt_enum)

    assert KERAS_DTYPE_CODEC.encode("") is DType.float32
    assert KERAS_DTYPE_CODEC.encode("unknown_dtype_xyz") is DType.float32
    assert isinstance(parse_keras_dtype_wire("unknown_dtype_xyz"), Err)

    assert KERAS_DEVICE_CODEC.encode("cpu:0") == Device(DeviceType.CPU, 0)
    assert KERAS_DEVICE_CODEC.encode("gpu:2") == Device(DeviceType.GPU, 2)
    assert KERAS_DEVICE_CODEC.encode("cuda:bad") == Device(DeviceType.GPU, 0)
    assert KERAS_DEVICE_CODEC.encode("webgpu") == Device(DeviceType.WEBGPU, 0)
    assert KERAS_DEVICE_CODEC.encode("") == Device(DeviceType.CPU, 0)
    assert KERAS_DEVICE_CODEC.decode(Device(DeviceType.GPU, 1)) == Ok("gpu:1")

    assert KERAS_DEVICE_WIRE_CODEC is DEVICE_STR_CODEC
    assert KERAS_DTYPE_WIRE_CODEC is DTYPE_STR_CODEC
    assert (
        KERAS_DEVICE_WIRE_CODEC.encode(Tier0Device(device_type=DeviceType.WEBGPU, index=0))
        == "webgpu:0"
    )
    assert parse_keras_device_wire("cpu") == Ok(Tier0Device(device_type=DeviceType.CPU, index=0))
    assert parse_keras_device_wire("gpu:1") == Ok(Tier0Device(device_type=DeviceType.GPU, index=1))
    assert parse_keras_device_wire("cuda:0") == Ok(
        Tier0Device(device_type=DeviceType.CUDA, index=0)
    )
    assert parse_keras_device_wire("tpu:0") == Ok(Tier0Device(device_type=DeviceType.TPU, index=0))
    assert parse_keras_device_wire("webgpu:3") == Ok(
        Tier0Device(device_type=DeviceType.WEBGPU, index=3)
    )
    assert KERAS_DEVICE_CODEC.encode("cuda:0") == Device(DeviceType.GPU, 0)
    assert isinstance(parse_keras_device_wire("   "), Err)
    assert isinstance(parse_keras_device_wire("gpu:notanint"), Err)
    assert isinstance(parse_keras_device_wire("unknown_backend_xyz:0"), Err)

    # Verify Tier-0 witness identity & laws for DTYPE_*, DEVICE_*, tuple_eq, tuple_ord
    assert DTYPE_EQ.eq(DType.float32, DType.float32)
    assert DTYPE_ORD.compare(DType.bool, DType.int64) in (Ordering.LT, Ordering.GT)
    assert isinstance(DTYPE_HASH.hash_value(DType.float32), int)
    d_cpu = Tier0Device(device_type=DeviceType.CPU, index=0)
    d_gpu = Tier0Device(device_type=DeviceType.GPU, index=1)
    assert DEVICE_EQ.eq(d_cpu, d_cpu)
    assert DEVICE_ORD.compare(d_cpu, d_gpu) is Ordering.LT
    assert isinstance(DEVICE_HASH.hash_value(d_cpu), int)
    assert tuple_eq(INT_EQ).eq((1, 2), (1, 2))
    assert tuple_ord(INT_ORD).compare((1, 2), (1, 3)) is Ordering.LT

    # Verify identity re-exports of Tier-0 config decoders
    assert decode_req_int is mst_codec.decode_req_int
    assert decode_opt_int is mst_codec.decode_opt_int
    assert decode_req_float is mst_codec.decode_req_float
    assert decode_opt_float is mst_codec.decode_opt_float
    assert decode_req_str is mst_codec.decode_req_str
    assert decode_opt_str is mst_codec.decode_opt_str
    assert decode_opt_bool is mst_codec.decode_opt_bool
    assert decode_opt_shape is mst_codec.decode_opt_shape
    assert decode_numeric_list is mst_codec.decode_numeric_list

    # Metric logs and loss tuple monoids
    m_empty = METRIC_LOGS_MONOID.empty()
    m_a = {"loss": 1.0, "acc": 0.5}
    m_b = {"acc": 0.8, "val_loss": 0.4}
    assert METRIC_LOGS_MONOID.semigroup.combine(m_empty, m_a) == m_a
    assert METRIC_LOGS_MONOID.semigroup.combine(m_a, m_b) == {
        "loss": 1.0,
        "acc": 0.8,
        "val_loss": 0.4,
    }
    t_loss = as_eager_tensor(0.5)
    assert LOSS_TUPLE_MONOID.semigroup.combine(LOSS_TUPLE_MONOID.empty(), (t_loss,)) == (t_loss,)

    # ConfigDict decoders (all Ok and Err branches)
    cfg: dict[str, JsonValue] = {
        "units": 16,
        "flag": True,
        "rate": 0.25,
        "int_rate": 2,
        "label": "dense_0",
        "none_val": None,
        "shape": [None, 8],
        "bad_shape_elem": [4, True],
        "weights_list": [0.1, 2, 0.5],
        "bad_weights_list": [0.1, "bad"],
    }
    assert decode_req_int(cfg, "units") == Ok(16)
    assert isinstance(decode_req_int(cfg, "missing"), Err)
    assert isinstance(decode_req_int(cfg, "flag"), Err)

    assert decode_opt_int(cfg, "units") == Ok(16)
    assert decode_opt_int(cfg, "missing", default=4) == Ok(4)
    assert decode_opt_int(cfg, "none_val", default=4) == Ok(4)
    assert isinstance(decode_opt_int(cfg, "flag"), Err)

    assert decode_req_float(cfg, "rate") == Ok(0.25)
    assert decode_req_float(cfg, "int_rate") == Ok(2.0)
    assert isinstance(decode_req_float(cfg, "missing"), Err)
    assert isinstance(decode_req_float(cfg, "flag"), Err)

    assert decode_opt_float(cfg, "rate") == Ok(0.25)
    assert decode_opt_float(cfg, "missing", default=0.1) == Ok(0.1)
    assert decode_opt_float(cfg, "none_val") == Ok(None)
    assert isinstance(decode_opt_float(cfg, "flag"), Err)

    assert decode_opt_bool(cfg, "flag") == Ok(True)
    assert decode_opt_bool(cfg, "missing", default=True) == Ok(True)
    assert isinstance(decode_opt_bool(cfg, "units"), Err)

    assert decode_req_str(cfg, "label") == Ok("dense_0")
    assert isinstance(decode_req_str(cfg, "missing"), Err)
    assert isinstance(decode_req_str(cfg, "units"), Err)

    assert decode_opt_str(cfg, "label") == Ok("dense_0")
    assert decode_opt_str(cfg, "missing", default="fallback") == Ok("fallback")
    assert isinstance(decode_opt_str(cfg, "units"), Err)

    assert decode_opt_shape(cfg, "shape") == Ok((None, 8))
    assert decode_opt_shape(cfg, "missing") == Ok(None)
    assert isinstance(decode_opt_shape(cfg, "bad_shape_elem"), Err)
    assert isinstance(decode_opt_shape(cfg, "units"), Err)

    assert decode_numeric_list(cfg, "weights_list") == Ok((0.1, 2.0, 0.5))
    assert isinstance(decode_numeric_list(cfg, "bad_weights_list"), Err)


def test_boundary_parsers_in_types() -> None:
    """Verify total boundary parsers ``parse_shape``, ``parse_int_shape``, ``parse_axes``, and ``parse_dtype_str``."""
    assert parse_shape(None) == ()
    assert parse_shape(5) == (5,)
    assert parse_shape([None, 3, -1, True]) == (None, 3, -1, None)
    assert parse_shape(["4", "bad"]) == (4, None)
    assert parse_shape(True) == ()

    assert parse_int_shape(4) == (4,)
    assert parse_int_shape((2, None, -3, 5)) == (2, 1, -3, 5)

    assert parse_axes(None) is None
    assert parse_axes(True) == (1,)
    assert parse_axes(-1, rank=3) == (2,)
    assert parse_axes((-2, 0), rank=4) == (2, 0)
    assert parse_axes((-9, 9), rank=2) == (-7, 9)
    assert parse_axes(1, rank=None) == (1,)

    @dataclass(frozen=True)
    class _PolicyStub:
        """Stub implementing ``DTypePolicyProtocol`` for ``parse_dtype_str`` testing."""

        name: str
        compute_dtype: str
        variable_dtype: str

    assert parse_dtype_str(None, default="float32") == "float32"
    assert parse_dtype_str(DType.int64) == "int64"
    assert parse_dtype_str(_PolicyStub("float16", "float16", "float16")) == "float16"
    assert parse_dtype_str("  FLOAT32 ") == "float32"
    assert parse_dtype_str("   ", default="int32") == "int32"
    with pytest.raises(ValueError):
        parse_dtype_str("not_a_real_dtype_xyz")

    # Tier-0 refinement smart constructors & identifier fault lifting
    assert isinstance(validate_concrete_shape((2, 4)), Valid)
    assert parse_canonical_axis(-1, 4) == Ok(3)
    assert parse_non_negative_float(0.0) == Ok(0.0)
    assert parse_unit_interval_float(0.5) == Ok(0.5)
    assert parse_seed_u32(123) == Ok(123)
    assert parse_dtype_result("bfloat16") == Ok(DType.bfloat16)
    assert SpatialLayout.NHWC.value == "NHWC"
    assert ConvKernelLayout.HWIO.value == "HWIO"
    assert StateParadigm.STATEFUL_OOP.value == "stateful_oop"

    bad_unit = parse_unit_interval_float(1.5)
    assert isinstance(bad_unit, Err)
    lifted_fault = identifier_error_to_fault(bad_unit.error, "Dropout", "rate")
    assert isinstance(lifted_fault, ConfigurationFault)
    assert "Dropout" in format_zero_keras_domain_error(lifted_fault)
