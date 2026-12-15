"""Unit and branch coverage tests for ``tensors``, ``contracts``, ``operations``, and ``ops``."""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
from unittest import mock

import ml_switcheroo_compiler.ops as msc_ops
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir.typeclasses import Ok

from zero_keras import ops
from zero_keras.contracts import KERAS_TENSOR_ISO
from zero_keras.operations import Function, Node, Operation
from zero_keras.ops.core import (
    _ContextArchiveProtocol,
    _broadcast_two_shapes,
    _coerce_pos_tensor_arg,
    _coerce_shape_arg,
    _compute_spatial_dim,
    _dispatch_op,
    _dispatch_tensor_op,
    _infer_symbolic_shape,
    _install_cached_backend_bindings,
    as_eager_tensor,
    compute_shape_propagation,
)
from zero_keras.tensors import InputSpec, KerasTensor, Variable
from zero_keras.types import (
    ConfigDict,
    ConfigValue,
    DTypeLike,
    ShapeLike,
    ShapeTuple,
    TensorLike,
)

from .conftest import assert_allclose_zero


class _DTypeOnlyCarrier:
    """Stub implementing ``DTypeCarrierProtocol`` without ``ComputeOutputShapeProtocol``."""

    @property
    def dtype(self) -> str:
        """Return the ``float16`` data type identifier.

        Returns:
            str: Data type string ``"float16"``.
        """
        return "float16"


class _NonTupleShapeOp(Operation):
    """``Operation`` subclass returning a non-sequence value from ``compute_output_shape``."""

    def compute_output_shape(
        self,
        input_shape: ShapeTuple | TensorLike | None = None,
    ) -> TensorLike:
        """Return a scalar float so ``compute_output_spec`` falls back to ``KerasTensor``.

        Args:
            input_shape: Normalized input shape tuple or symbolic tensor.

        Returns:
            TensorLike: Scalar float ``1.5``.
        """
        _ = input_shape
        return 1.5


class _ConvCfgStub:
    """Stub implementing both ``ConvConfigProtocol`` and ``SupportsShapeAndDType``."""

    def __init__(
        self,
        window_strides: Sequence[int] | None = (2, 2),
        padding: str | Sequence[tuple[int, int]] = "SAME",
        lhs_dilation: Sequence[int] | None = None,
        rhs_dilation: Sequence[int] | None = (1, 1),
        dimension_numbers: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    ) -> None:
        """Initialize the convolution configuration stub.

        Args:
            window_strides: Spatial stride sequence or ``None``.
            padding: Padding mode string or explicit pad pairs.
            lhs_dilation: Input dilation sequence or ``None``.
            rhs_dilation: Kernel dilation sequence or ``None``.
            dimension_numbers: Dimension numbers triple or ``None``.
        """
        self.window_strides: Sequence[int] | None = window_strides
        self.padding: str | Sequence[tuple[int, int]] = padding
        self.lhs_dilation: Sequence[int] | None = lhs_dilation
        self.rhs_dilation: Sequence[int] | None = rhs_dilation
        self.dimension_numbers: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = (
            dimension_numbers
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """Return an empty shape tuple for ``SupportsShapeAndDType`` compatibility.

        Returns:
            tuple[int, ...]: Empty shape tuple.
        """
        return ()

    @property
    def dtype(self) -> str:
        """Return a placeholder dtype string for ``SupportsShapeAndDType`` compatibility.

        Returns:
            str: Data type string ``"float32"``.
        """
        return "float32"


def _non_tuple_shape_fn(shape_in: ShapeTuple | TensorLike) -> ShapeTuple | TensorLike:
    """Return a non-sequence scalar float for ``Function._shape_fn`` fallback testing.

    Args:
        shape_in: Input shape tuple or tensor passed by ``Function.compute_output_shape``.

    Returns:
        ShapeTuple | TensorLike: Non-tuple scalar float ``2.5``.
    """
    _ = shape_in
    return 2.5


def _callable_ones_initializer(shape: ShapeLike, dtype: DTypeLike = None) -> Tensor:
    """Create a compiler ``Tensor`` of ones for ``Variable`` callable initializer testing.

    Args:
        shape: Requested variable shape tuple or integer dimension.
        dtype: Optional requested data type specification.

    Returns:
        Tensor: Initialized eager ``Tensor`` filled with ones.
    """
    concrete_shape: tuple[int, ...] = (
        (shape,) if isinstance(shape, int) else tuple(int(d) if d is not None else 1 for d in shape)
    )
    return as_eager_tensor(ops.ones(concrete_shape, dtype=dtype or "float32"))


def _custom_list_backend_op(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Return a mixed list of ``Tensor`` and Python float values from a backend callable.

    Args:
        *args: Positional backend operands.
        **kwargs: Keyword backend options.

    Returns:
        OpValue: Two-element list containing an eager ``Tensor`` and a scalar float.
    """
    _ = args, kwargs
    return [as_eager_tensor([1.0]), 2.0]


def _custom_scalar_backend_op(*args: OpValue, **kwargs: OpValue) -> OpValue:
    """Return a Python float scalar from a backend callable.

    Args:
        *args: Positional backend operands.
        **kwargs: Keyword backend options.

    Returns:
        OpValue: Scalar float ``3.5``.
    """
    _ = args, kwargs
    return 3.5


def _identity_grad_target(x: TensorLike) -> TensorLike:
    """Return ``x`` unchanged as a target function for ``ops.custom_gradient``.

    Args:
        x: Input tensor operand.

    Returns:
        TensorLike: Unchanged input operand.
    """
    return x


def test_keras_tensor_squeeze_item_and_backend_array() -> None:
    """Cover ``KerasTensor.squeeze``, ``item``, and ``to_backend_array`` fallback branches."""
    kt_s = KerasTensor(shape=(1, 2, 1), dtype="float32")
    sq_int = kt_s.squeeze(axis=0)
    assert sq_int.shape == (2, 1)

    sq_tuple = kt_s.squeeze(axis=(-1, 0))
    assert sq_tuple.shape == (2,)

    kt_scalar_backed = KerasTensor(shape=(), dtype="float32", data=ops.ones(()))
    assert kt_scalar_backed.item() == 1.0

    kt_unbacked = KerasTensor(shape=(100,), dtype="float32")
    assert kt_unbacked.data is None
    assert kt_unbacked.item() == 0.0

    with mock.patch.object(Tensor, "numpy", return_value=1.25):
        raw_non_proto = kt_scalar_backed.to_backend_array(dtype="float64", copy=True)
        assert raw_non_proto == 1.25


def test_keras_tensor_operators_backed_and_unbacked() -> None:
    """Cover arithmetic, matrix, unary, and comparison operators on backed and unbacked ``KerasTensor``s."""
    kt_b = KerasTensor(shape=(2,), dtype="float32", data=ops.convert_to_tensor([-4.0, 6.0]))
    kt_u = KerasTensor(shape=(100,), dtype="float32")
    assert kt_u.data is None

    assert_allclose_zero(kt_b // 2.0, [-2.0, 3.0])
    assert isinstance(kt_u // 2.0, KerasTensor)

    kt_pos_b = KerasTensor(shape=(2,), dtype="float32", data=ops.convert_to_tensor([2.0, 3.0]))
    assert_allclose_zero(7.0 // kt_pos_b, [3.0, 2.0])
    assert isinstance(7.0 // kt_u, KerasTensor)

    assert_allclose_zero(kt_pos_b % 2.0, [0.0, 1.0])
    assert isinstance(kt_u % 2.0, KerasTensor)

    rpow_b = 2.0**kt_pos_b
    rpow_u = 2.0**kt_u
    assert_allclose_zero(rpow_b, [4.0, 8.0])
    assert ops.shape(rpow_b) == (2,)
    assert isinstance(rpow_u, KerasTensor) and rpow_u.shape == (100,)

    mat_b = KerasTensor(
        shape=(2, 2),
        dtype="float32",
        data=ops.convert_to_tensor([[1.0, 2.0], [3.0, 4.0]]),
    )
    mat_u = KerasTensor(shape=(10, 10), dtype="float32")
    assert mat_u.data is None
    assert_allclose_zero(mat_b @ ops.eye(2), [[1.0, 2.0], [3.0, 4.0]])
    assert isinstance(mat_u @ mat_u, KerasTensor)

    assert_allclose_zero(abs(kt_b), [4.0, 6.0])
    assert isinstance(abs(kt_u), KerasTensor)

    assert_allclose_zero(kt_pos_b < 2.5, [1.0, 0.0])
    assert (kt_u < 2.5).dtype == "bool"

    assert_allclose_zero(kt_pos_b <= 2.0, [1.0, 0.0])
    assert (kt_u <= 2.0).dtype == "bool"

    assert_allclose_zero(kt_pos_b > 2.5, [0.0, 1.0])
    assert (kt_u > 2.5).dtype == "bool"

    assert_allclose_zero(kt_pos_b >= 3.0, [0.0, 1.0])
    assert (kt_u >= 3.0).dtype == "bool"

    ne_backed = kt_pos_b != as_eager_tensor([2.0, 9.0])
    assert_allclose_zero(ne_backed, [0.0, 1.0])

    kt_dyn = KerasTensor(shape=(None, 100), dtype="float32")
    assert kt_dyn.data is None
    ne_unbacked = kt_dyn != 1.0
    assert ne_unbacked.shape == (1, 100)

    kt_unranked = KerasTensor(shape=None, dtype="float32")
    ne_unranked = kt_unranked != 1.0
    assert ne_unranked.shape == ()


def test_input_spec_and_variable_branches() -> None:
    """Cover ``InputSpec.from_config`` variants and ``Variable`` indexing, operators, and ``_tensor``."""
    cfg_int_no_axes: ConfigDict = {
        "dtype": "float32",
        "shape": 8,
        "ndim": 1,
        "max_ndim": 2,
        "min_ndim": 1,
        "axes": None,
        "name": "vec_in",
    }
    spec_int = InputSpec.from_config(cfg_int_no_axes)
    assert spec_int.shape == (8,)
    assert spec_int.axes == {}

    axes_payload: ConfigDict = {"0": 4, "-1": None, "1": True, "invalid": 9}
    cfg_list_axes: ConfigDict = {
        "shape": [None, 16, True],
        "axes": axes_payload,
    }
    spec_list = InputSpec.from_config(cfg_list_axes)
    assert spec_list.shape == (None, 16, None)
    assert spec_list.axes == {0: 4, -1: None, 1: None}

    v_init = Variable("ones", shape=(3,), dtype="float32")
    elem0 = v_init[0]
    assert elem0 is not None
    assert_allclose_zero(elem0, [1.0])

    v_val = Variable("zeros", shape=(2,), dtype="float32")
    v_val.assign(ops.convert_to_tensor([5.0, 7.0]))
    assert_allclose_zero(v_val // 2.0, [2.0, 3.0])
    assert_allclose_zero(v_val**2.0, [25.0, 49.0])
    assert_allclose_zero(-v_val, [-5.0, -7.0])

    coerced_var_arr = msc_ops.asarray(v_val)
    assert_allclose_zero(coerced_var_arr, [5.0, 7.0])

    v_callable = Variable(_callable_ones_initializer, shape=(2,), dtype="float32")
    assert_allclose_zero(v_callable._tensor, [1.0, 1.0])

    v_direct_tensor = Variable(ops.convert_to_tensor([3.0, 4.0]), shape=(2,), dtype="float32")
    assert_allclose_zero(v_direct_tensor._tensor, [3.0, 4.0])

    v_none_init = Variable(None, shape=(2,), dtype="float32")
    assert v_none_init._tensor.shape == ()

    with mock.patch("zero_keras.initializers.get", return_value="non_callable_token"):
        v_non_callable_str = Variable("custom_token", shape=(2,), dtype="float32")
        assert v_non_callable_str._tensor.shape == ()


def test_contracts_and_operations_branches() -> None:
    """Cover ``contracts._keras_tensor_to_compiler`` materialization and ``operations`` branches."""
    kt_concrete_unbacked = KerasTensor(shape=(10, 10), dtype="float32")
    assert kt_concrete_unbacked.data is None
    lifted = KERAS_TENSOR_ISO.to_target(kt_concrete_unbacked)
    assert isinstance(lifted, Ok)
    assert lifted.value.shape == (10, 10)

    kt_out = KerasTensor(shape=(2,), dtype="float32")
    node = Node(operation=None, outputs=[42, kt_out])
    assert kt_out._keras_history is node

    fn = Function()
    fn._shape_fn = _non_tuple_shape_fn
    fn_spec = fn.compute_output_spec((2, 3))
    assert isinstance(fn_spec, KerasTensor) and fn_spec.shape is None

    carrier_spec = Function.compute_output_spec(_DTypeOnlyCarrier())
    assert isinstance(carrier_spec, KerasTensor) and carrier_spec.dtype == "float16"

    op_non_tuple = _NonTupleShapeOp()
    op_spec = op_non_tuple.compute_output_spec((2, 3))
    assert isinstance(op_spec, KerasTensor) and op_spec.shape is None

    op_carrier_spec = Operation.compute_output_spec(_DTypeOnlyCarrier())
    assert isinstance(op_carrier_spec, KerasTensor) and op_carrier_spec.dtype == "float16"


def test_ops_core_as_eager_and_symbolic_inference() -> None:
    """Cover ``as_eager_tensor``, ``_compute_spatial_dim``, ``_infer_symbolic_shape``, and ``_broadcast_two_shapes``."""
    v_two = Variable("ones", shape=(2,), dtype="float32")
    assert_allclose_zero(as_eager_tensor(v_two), [1.0, 1.0])

    kt_list_data = KerasTensor(shape=(2,), dtype="float32", data=[2.0, 5.0])
    assert_allclose_zero(as_eager_tensor(kt_list_data), [2.0, 5.0])

    kt_dyn_unbacked = KerasTensor(shape=(None, 65), dtype="float32")
    assert kt_dyn_unbacked.data is None
    eager_zeros = as_eager_tensor(kt_dyn_unbacked)
    assert eager_zeros.shape == (1, 65)

    assert _compute_spatial_dim(None, 3, 1, "VALID") is None
    assert _compute_spatial_dim(10, 3, 2, "SAME") == 5
    assert _compute_spatial_dim(10, 3, 2, "VALID", dilation=2) == 3

    kt_img = KerasTensor(shape=(2, 8, 8, 3), dtype="float32")
    kt_kern = KerasTensor(shape=(3, 3, 3, 16), dtype="float32")
    assert _infer_symbolic_shape("conv2d", (2, 8, 8, 3), (kt_img, kt_kern), {}) == (2, 6, 6, 16)

    cfg_stub = _ConvCfgStub(window_strides=(2, 2), padding="SAME", rhs_dilation=(1, 1))
    conv_dispatched = _dispatch_op(
        "conv2d",
        _custom_scalar_backend_op,
        (kt_img, kt_kern, cfg_stub),
        {},
        (("extra_fn", _identity_grad_target, None, True),),
    )
    assert isinstance(conv_dispatched, KerasTensor)
    assert conv_dispatched.shape == (2, 4, 4, 16)

    cfg_empty_seq = _ConvCfgStub(window_strides=(), padding="VALID", rhs_dilation=())
    assert _infer_symbolic_shape(
        "conv2d", (2, 8, 8, 3), (kt_img, kt_kern), {}, conv_cfg=cfg_empty_seq
    ) == (2, 6, 6, 16)

    assert _infer_symbolic_shape(
        "max_pool",
        (2, 8, 8, 3),
        (kt_img,),
        {"window_shape": (1, 2, 2, 1), "strides": (1, 2, 2, 1), "padding": "VALID"},
    ) == (2, 4, 4, 3)
    assert _infer_symbolic_shape(
        "average_pool",
        (2, 8, 8, 3),
        (kt_img,),
        {"window_shape": (1, 2, 2, 1)},
    ) == (2, 4, 4, 3)
    assert (
        _infer_symbolic_shape(
            "max_pool",
            (2, 8, 8, 3),
            (kt_img,),
            {"window_shape": ("bad", "bad", "bad", "bad")},
        )
        is None
    )

    kt_c1 = KerasTensor(shape=(2, 3), dtype="float32")
    kt_c2 = KerasTensor(shape=(2, 4), dtype="float32")
    assert _infer_symbolic_shape("concatenate", (2, 3), ([kt_c1, kt_c2],), {"axis": -1}) == (2, 7)
    kt_c_dyn = KerasTensor(shape=(2, None), dtype="float32")
    assert _infer_symbolic_shape("concatenate", (2, None), ([kt_c_dyn, kt_c2],), {"axis": 1}) == (
        2,
        None,
    )

    assert _infer_symbolic_shape("sum", (2, 4), (kt_c1,), {"axis": 1, "keepdims": True}) == (2, 1)
    assert _infer_symbolic_shape("pad", (None, 4), (kt_c_dyn, ((1, 1), (2, 2))), {}) == (None, 8)
    kt_3d = KerasTensor(shape=(2, 3, 4), dtype="float32")
    assert _infer_symbolic_shape("permute", (2, 3, 4), (kt_3d, (2, 0, 1)), {}) == (4, 2, 3)

    assert _broadcast_two_shapes((3, 1), (1, 4)) == (3, 4)
    assert _broadcast_two_shapes((3,), (4,)) == (None,)


def test_ops_core_shape_propagation_and_dispatch_helpers() -> None:
    """Cover ``_coerce_shape_arg``, ``compute_shape_propagation``, ``_ContextArchiveProtocol``, and ``custom_gradient``."""
    dims_with_none: ConfigValue = [None, 4]
    dims_invalid: ConfigValue = [4, "invalid"]
    assert _coerce_shape_arg(6) == (6,)
    assert _coerce_shape_arg(dims_with_none) == (None, 4)
    assert _coerce_shape_arg(dims_invalid) is None
    assert _coerce_shape_arg("invalid") is None

    assert compute_shape_propagation("add", None) == ()

    assert compute_shape_propagation("reshape", (2, 3), shape_kwargs={"newshape": (3, -1)}) == (
        3,
        2,
    )
    assert compute_shape_propagation("reshape", (2, 3), shape_kwargs={"newshape": (-1,)}) == (6,)
    assert compute_shape_propagation("reshape", (2, 3), shape_kwargs={"newshape": (4, -1)}) == (
        4,
        None,
    )
    assert compute_shape_propagation("reshape", (None, 3), shape_kwargs={"newshape": (-1, 3)}) == (
        None,
        3,
    )
    assert compute_shape_propagation("reshape", (2, 3), shape_kwargs={"newshape": "bad"}) == (2, 3)

    assert compute_shape_propagation("expand_dims", (2, 3), shape_kwargs={"axis": -1}) == (2, 3, 1)
    assert compute_shape_propagation("expand_dims", (2, 3), shape_kwargs={"axis": "bad"}) == (2, 3)

    assert compute_shape_propagation("squeeze", (1, 2, 1)) == (2,)
    assert compute_shape_propagation("squeeze", (1, 2, 1), shape_kwargs={"axis": -1}) == (1, 2)
    assert compute_shape_propagation("squeeze", (1, 2, 1), shape_kwargs={"axis": (0, 2)}) == (2,)
    assert compute_shape_propagation("squeeze", (1, 2, 1), shape_kwargs={"axis": "bad"}) == (
        1,
        2,
        1,
    )

    assert compute_shape_propagation("transpose", (2, 3, 4)) == (4, 3, 2)
    assert compute_shape_propagation("transpose", (2, 3, 4), shape_kwargs={"axes": (2, 0, 1)}) == (
        4,
        2,
        3,
    )
    assert compute_shape_propagation("transpose", (2, 3, 4), shape_kwargs={"axes": (0, 1)}) == (
        2,
        3,
        4,
    )

    assert compute_shape_propagation("ravel", (2, 3)) == (6,)
    assert compute_shape_propagation("flatten", (None, 3)) == (None,)

    assert compute_shape_propagation("broadcast_to", (3,), shape_kwargs={"shape": (2, 3)}) == (
        2,
        3,
    )
    assert compute_shape_propagation("broadcast_to", (3,), shape_kwargs={"shape": "bad"}) == (3,)

    assert compute_shape_propagation("one_hot", (2, 3), shape_kwargs={"num_classes": 5}) == (
        2,
        3,
        5,
    )
    assert compute_shape_propagation("one_hot", (2, 3), shape_kwargs={"num_classes": "bad"}) == (
        2,
        3,
    )

    assert compute_shape_propagation("mean", (2, 3, 4)) == ()
    assert compute_shape_propagation("mean", (2, 3, 4), shape_kwargs={"keepdims": True}) == (
        1,
        1,
        1,
    )
    assert compute_shape_propagation(
        "mean", (2, 3, 4), shape_kwargs={"axis": 1, "keepdims": True}
    ) == (2, 1, 4)
    assert compute_shape_propagation(
        "mean", (2, 3, 4), shape_kwargs={"axis": (0, -1), "keepdims": False}
    ) == (3,)

    assert _coerce_pos_tensor_arg("not_a_tensor") is None
    assert _coerce_pos_tensor_arg([1, "not_a_tensor"]) is None
    assert _coerce_pos_tensor_arg((1, 2)) == (1, 2)

    list_out = _dispatch_op("custom_list", _custom_list_backend_op, (1,), {})
    assert isinstance(list_out, list) and len(list_out) == 2

    scalar_tensor_out = _dispatch_tensor_op("custom_scalar", _custom_scalar_backend_op, (1,), {})
    assert isinstance(scalar_tensor_out, Tensor)
    assert_allclose_zero(scalar_tensor_out, [3.5])

    archive_dict: OpValue = {"a": as_eager_tensor([1.0]), "b": [2.0]}
    with _ContextArchiveProtocol(archive_dict) as loaded_map:
        assert set(loaded_map.keys()) == {"a", "b"}
        assert_allclose_zero(loaded_map["b"], [2.0])

    with _ContextArchiveProtocol(123) as empty_map:
        assert empty_map == {}

    with mock.patch.object(msc_ops, "custom_gradient", return_value=5.0):
        non_callable_cg = ops.custom_gradient(_identity_grad_target)
        assert isinstance(non_callable_cg, Tensor)
        assert_allclose_zero(non_callable_cg, [5.0])


def test_ops_image_resize_and_numpy_transpose_branches() -> None:
    """Cover ``ops.image.resize`` fallback size branch and ``ops.transpose`` integer/non-sequence ``axes``."""
    kt_3d = KerasTensor(shape=(4, 4, 3), dtype="float32")
    resized_short_tuple = ops.image.resize(kt_3d, size=(8,))
    assert isinstance(resized_short_tuple, KerasTensor)
    assert resized_short_tuple.shape == (1, 1, 3)

    resized_cf = ops.image.resize(
        KerasTensor(shape=(3, 4, 4), dtype="float32"),
        size=6,
        data_format="channels_first",
    )
    assert isinstance(resized_cf, KerasTensor)
    assert resized_cf.shape == (3, 6, 6)

    kt_2d = KerasTensor(shape=(2, 3), dtype="float32")
    tr_int = ops.transpose(kt_2d, axes=0)
    assert isinstance(tr_int, KerasTensor)

    tr_float = ops.transpose(kt_2d, axes=1.5)
    assert isinstance(tr_float, KerasTensor)

    assert _install_cached_backend_bindings(ModuleType("empty_proto_stub")) is False
    assert _install_cached_backend_bindings(None) is True
    first_sum = ops.add(ops.ones((2,), dtype="float32"), ops.ones((2,), dtype="float32"))
    second_sum = ops.add(first_sum, ops.ones((2,), dtype="float32"))
    assert_allclose_zero(second_sum, [3.0, 3.0])
