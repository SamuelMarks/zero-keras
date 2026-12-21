"""Comprehensive unit, numerical, symbolic, and serialization tests for all 17 Keras 3.16.0 APIs."""

from __future__ import annotations

from collections.abc import Mapping
import math
from types import ModuleType

from ml_switcheroo_compiler.backends.eager_registry.types_base import BackendOperand
from ml_switcheroo_compiler.core.tensor import Tensor
import pytest

from tests.conftest import assert_allclose_zero
from zero_keras import layers, losses, ops
from zero_keras.layers.preprocessing import _BatchDict
from zero_keras.ops.core import _install_cached_backend_bindings, as_eager_tensor
from zero_keras.tensors import KerasTensor, Variable
from zero_keras.types import ConfigDict, DTypeLike, ShapeLike, TensorLike, parse_int_shape


class _SampleProtoStub:
    """Stub satisfying ``_RuntimeProtocolModuleProtocol`` for cached binding extractor tests."""

    def __init__(self, return_empty: bool = False) -> None:
        """Initialize ``_SampleProtoStub``.

        Args:
            return_empty: Whether ``extract_numpy_module_bindings`` returns an empty table.
        """
        self.return_empty: bool = return_empty

    def extract_numpy_module_bindings(
        self,
        mod: ModuleType,
    ) -> Mapping[str, BackendOperand | ModuleType]:
        """Return synthetic symbol bindings for ``mod``.

        Args:
            mod: Target Python module.

        Returns:
            Mapping[str, BackendOperand | ModuleType]: Synthetic binding table.
        """
        _ = mod
        return {} if self.return_empty else {"abs": 1}


class _CustomWeightReg:
    """Custom regularizer satisfying ``SupportsGetConfig`` for ``TernaryDense`` config serialization."""

    def __call__(self, x: TensorLike) -> Tensor:
        """Compute zero penalty on ``x``.

        Args:
            x: Weight tensor.

        Returns:
            Tensor: Scalar penalty tensor.
        """
        return as_eager_tensor(ops.multiply(ops.sum(ops.square(x)), 0.0))

    def get_config(self) -> ConfigDict:
        """Return empty configuration dictionary.

        Returns:
            ConfigDict: Serializable config dict.
        """
        return {"factor": 0.0}


def test_cached_backend_bindings_protocol_stub_branches() -> None:
    """Verify ``_install_cached_backend_bindings`` with explicit protocol stubs and live re-install."""
    from ml_switcheroo_compiler.backends.static_module_bindings import read_bound_member

    sample_mod = ModuleType("sample_mod_with_ma")
    assert _install_cached_backend_bindings(_SampleProtoStub(return_empty=True)) is True
    _ = read_bound_member(sample_mod, "nonexistent")

    from ml_switcheroo_compiler.backends.registry import BackendRegistry

    BackendRegistry.try_load_optional_module("numpy.ma")
    np_mod = BackendRegistry.try_load_optional_module("numpy")
    assert _install_cached_backend_bindings(_SampleProtoStub(return_empty=False)) is True
    if isinstance(np_mod, ModuleType):
        found_ma, _ = read_bound_member(np_mod, "ma")
        assert found_ma is True
        # Exercise memoized cache-hit branch on second lookup
        found_ma_cached, _ = read_bound_member(np_mod, "ma")
        assert found_ma_cached is True

    # Restore full static bindings for subsequent tests
    assert _install_cached_backend_bindings(None) is True


def test_amax_amin_initial_and_column_stack_copysign_cov_float_power() -> None:
    """Test ``amax(initial=...)``, ``amin(initial=...)``, ``column_stack``, ``copysign``, ``cov``, and ``float_power``."""
    x = ops.convert_to_tensor([[1.0, 4.0], [2.0, 3.0]], dtype="float32")
    assert_allclose_zero(ops.amax(x, initial=10.0), 10.0)
    assert_allclose_zero(ops.amax(x, axis=1, initial=3.5), [4.0, 3.5])
    assert_allclose_zero(ops.amin(x, initial=-2.0), -2.0)
    assert_allclose_zero(ops.amin(x, axis=0, keepdims=True, initial=1.5), [[1.0, 1.5]])

    kt = KerasTensor(shape=(None, 4), dtype="float32")
    assert ops.amax(kt, axis=-1, initial=0.0).shape == (None,)
    assert ops.amin(kt, axis=-1, keepdims=True, initial=0.0).shape == (None, 1)

    # column_stack: 0D, 1D, 2D, 3D, symbolic, and empty error
    cs_1d = ops.column_stack([[1, 2, 3], [4, 5, 6]])
    assert ops.shape(cs_1d) == (3, 2)
    assert_allclose_zero(cs_1d, [[1, 4], [2, 5], [3, 6]])

    cs_0d = ops.column_stack([ops.convert_to_tensor(7), ops.convert_to_tensor(9)])
    assert ops.shape(cs_0d) == (1, 2)
    assert_allclose_zero(cs_0d, [[7, 9]])

    cs_2d = ops.column_stack([ops.ones((2, 2)), ops.zeros((2, 3))])
    assert ops.shape(cs_2d) == (2, 5)

    kt_a = KerasTensor(shape=(5,), dtype="float32")
    kt_b = KerasTensor(shape=(5, 2), dtype="float32")
    cs_sym = ops.column_stack([kt_a, kt_b])
    assert isinstance(cs_sym, KerasTensor)
    assert cs_sym.shape == (5, 3)

    with pytest.raises(ValueError, match="non-empty"):
        ops.column_stack([])

    # copysign: positive, negative, signed -0.0 / +0.0, float64, symbolic
    csign = ops.copysign([1.5, -2.5, 3.0, 4.0], [-1.0, 2.0, -0.0, 0.0])
    assert_allclose_zero(csign, [-1.5, 2.5, -3.0, 4.0])
    csign_64 = ops.copysign(
        ops.convert_to_tensor([2.0], dtype="float64"),
        ops.convert_to_tensor([-1.0], dtype="float64"),
    )
    assert ops.dtype(csign_64) == "float64"
    assert isinstance(ops.copysign(kt_a, kt_a), KerasTensor)

    # cov: 2D, 1D, 0D, float64, symbolic (static & dynamic), and 3D error
    cov_in = ops.convert_to_tensor([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]], dtype="float32")
    assert_allclose_zero(ops.cov(cov_in), [[2.0, 0.0, -2.0], [0.0, 0.0, 0.0], [-2.0, 0.0, 2.0]])
    cov_1d = ops.cov(ops.convert_to_tensor([1.0, 3.0, 5.0], dtype="float64"))
    assert ops.shape(cov_1d) == (1, 1)
    assert ops.dtype(cov_1d) == "float64"
    assert_allclose_zero(cov_1d, [[4.0]])
    cov_0d = ops.cov(ops.convert_to_tensor(2.0))
    assert ops.shape(cov_0d) == (1, 1)

    cov_sym_static = ops.cov(KerasTensor(shape=(3, 5), dtype="float32"))
    assert isinstance(cov_sym_static, KerasTensor)
    assert cov_sym_static.shape == (3, 3)
    cov_sym_dyn = ops.cov(KerasTensor(shape=(3, None), dtype="float32"))
    assert isinstance(cov_sym_dyn, KerasTensor)
    assert cov_sym_dyn.shape == (3, 3)

    with pytest.raises(ValueError, match="1D or 2D"):
        ops.cov(ops.ones((2, 2, 2)))

    # float_power: integer bases with negative exponents, float64, symbolic
    fp = ops.float_power([2, 4], [-1, -2])
    assert ops.dtype(fp) == "float32"
    assert_allclose_zero(fp, [0.5, 0.0625])
    fp64 = ops.float_power(
        ops.convert_to_tensor([9], dtype="int32"), ops.convert_to_tensor([0.5], dtype="float64")
    )
    assert ops.dtype(fp64) == "float64"
    assert_allclose_zero(fp64, [3.0])
    fp_sym = ops.float_power(
        KerasTensor(shape=(2,), dtype="int32"),
        KerasTensor(shape=(2,), dtype="int32"),
    )
    assert isinstance(fp_sym, KerasTensor)
    assert fp_sym.dtype == "float32"


def test_lgamma_gammainc_and_matrix_power() -> None:
    """Verify numerical accuracy, dtypes, symbolic shapes, and error cases for ``lgamma``, ``gammainc``, and ``matrix_power``."""
    pts = [0.25, 0.5, 1.0, 1.5, 2.0, 3.5, 5.0, -0.5, -1.25, -2.75]
    expected_lg = [math.lgamma(v) for v in pts]
    got_lg32 = ops.lgamma(ops.convert_to_tensor(pts, dtype="float32"))
    assert_allclose_zero(got_lg32, expected_lg, rtol=1e-5, atol=1e-5)

    got_lg64 = ops.lgamma(ops.convert_to_tensor(pts, dtype="float64"))
    assert ops.dtype(got_lg64) == "float64"
    assert_allclose_zero(got_lg64, expected_lg, rtol=1e-12, atol=1e-12)

    got_lg16 = ops.lgamma(ops.convert_to_tensor([1.0, 2.0, 3.0], dtype="float16"))
    assert ops.dtype(got_lg16) == "float16"
    got_lg_int = ops.lgamma(ops.convert_to_tensor([1, 2, 4], dtype="int32"))
    assert ops.dtype(got_lg_int) == "float32"
    assert_allclose_zero(got_lg_int, [0.0, 0.0, math.log(6.0)], rtol=1e-5, atol=1e-5)
    assert ops.lgamma(KerasTensor(shape=(None, 3), dtype="float32")).shape == (None, 3)

    # gammainc exact analytical identities:
    # P(1, x) = 1 - exp(-x); P(2, x) = 1 - (1 + x) * exp(-x); P(0.5, x^2) = erf(x)
    # Test both series region (x < a + 1) and continued-fraction region (x >= a + 1), plus x = 0
    xs_vals = [0.0, 0.3, 1.0, 2.5, 6.0, 12.0]
    p1 = ops.gammainc(1.0, ops.convert_to_tensor(xs_vals, dtype="float64"))
    assert ops.dtype(p1) == "float64"
    assert_allclose_zero(p1, [1.0 - math.exp(-v) for v in xs_vals], rtol=1e-10, atol=1e-10)

    p2 = ops.gammainc(2.0, ops.convert_to_tensor(xs_vals, dtype="float32"))
    assert_allclose_zero(
        p2,
        [1.0 - (1.0 + v) * math.exp(-v) for v in xs_vals],
        rtol=1e-5,
        atol=1e-5,
    )

    p_half = ops.gammainc(
        ops.convert_to_tensor([0.5, 0.5], dtype="float16"),
        ops.convert_to_tensor([0.25, 4.0], dtype="float16"),
    )
    assert ops.dtype(p_half) == "float16"
    assert_allclose_zero(p_half, [math.erf(0.5), math.erf(2.0)], rtol=2e-2, atol=2e-2)

    p_invalid = ops.gammainc([-1.0, 1.0], [1.0, -2.0])
    flat_inv = ops.convert_to_numpy(as_eager_tensor(p_invalid))
    assert math.isnan(float(as_eager_tensor(flat_inv)[0].item()))
    assert math.isnan(float(as_eager_tensor(flat_inv)[1].item()))

    gi_sym = ops.gammainc(
        KerasTensor(shape=(None, 1), dtype="float32"),
        KerasTensor(shape=(1, 4), dtype="float32"),
    )
    assert isinstance(gi_sym, KerasTensor)
    assert gi_sym.shape == (None, 4)

    # matrix_power: n=0, n>0, n<0, batched 3D, int with negative n, float64, symbolic, and errors
    mat = ops.convert_to_tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float64")
    assert_allclose_zero(ops.matrix_power(mat, 0), [[1.0, 0.0], [0.0, 1.0]])
    assert_allclose_zero(ops.matrix_power(mat, 1), [[1.0, 2.0], [3.0, 4.0]])
    assert_allclose_zero(ops.matrix_power(mat, 3), [[37.0, 54.0], [81.0, 118.0]])
    assert_allclose_zero(ops.matrix_power(mat, -1), [[-2.0, 1.0], [1.5, -0.5]])
    assert_allclose_zero(ops.matrix_power(mat, -2), [[5.5, -2.5], [-3.75, 1.75]])

    int_diag = ops.convert_to_tensor([[2, 0], [0, 4]], dtype="int32")
    assert_allclose_zero(ops.matrix_power(int_diag, -1), [[0.5, 0.0], [0.0, 0.25]])

    batched_mat = ops.stack([mat, ops.eye(2, dtype="float64")], axis=0)
    assert ops.shape(ops.matrix_power(batched_mat, 0)) == (2, 2, 2)
    assert ops.shape(ops.matrix_power(batched_mat, 2)) == (2, 2, 2)

    mp_sym = ops.linalg.matrix_power(KerasTensor(shape=(None, 3, 3), dtype="float32"), 4)
    assert isinstance(mp_sym, KerasTensor)
    assert mp_sym.shape == (None, 3, 3)

    with pytest.raises(TypeError, match="integer"):
        ops.matrix_power(mat, True)
    with pytest.raises(ValueError, match="at least a 2D"):
        ops.matrix_power(ops.ones((3,)), 2)
    with pytest.raises(ValueError, match="square"):
        ops.matrix_power(ops.ones((2, 3)), 2)


def test_grad_layer_normalization_rms_and_top_k_stability() -> None:
    """Test ``ops.grad``, ``ops.layer_normalization(rms_scaling=...)``, and ``ops.top_k(is_stable=...)``."""
    # Non-scalar output is summed before differentiating
    g_sq = ops.grad(lambda x: ops.multiply(x, x))
    assert_allclose_zero(g_sq(ops.convert_to_tensor([3.0, -4.0])), [6.0, -8.0])

    # Scalar output + Variable + non-differentiated Variable/Tensor argument + negative argnums + constant fn
    v = Variable(initializer=as_eager_tensor([2.0, 5.0]), shape=(2,), trainable=True)
    scale_var = Variable(initializer=as_eager_tensor(3.0), shape=(), trainable=False)
    g_second = ops.grad(lambda scale, w: ops.sum(ops.multiply(scale, ops.square(w))), argnums=-1)
    assert_allclose_zero(g_second(as_eager_tensor(3.0), v), [12.0, 30.0])
    assert_allclose_zero(g_second(scale_var, v), [12.0, 30.0])
    g_const = ops.grad(lambda _x: as_eager_tensor(5.0))
    assert_allclose_zero(g_const(as_eager_tensor([1.0, 2.0])), [0.0, 0.0])

    # Multiple argnums=(0, 1)
    g_both = ops.grad(lambda a, b: ops.multiply(a, ops.square(b)), argnums=(0, 1))
    both_res = g_both(as_eager_tensor([2.0, 3.0]), as_eager_tensor([4.0, 5.0]))
    assert isinstance(both_res, tuple) and len(both_res) == 2
    assert_allclose_zero(both_res[0], [16.0, 25.0])
    assert_allclose_zero(both_res[1], [16.0, 30.0])

    # Nested dict, tuple, and tensor-list pytrees (including broadcast shape alignment)
    g_dict = ops.grad(
        lambda d: ops.add(ops.sum(ops.multiply(d["lin"], 3.0)), ops.sum(ops.square(d["quad"])))
    )
    d_out = g_dict({"lin": as_eager_tensor([1.0, 2.0]), "quad": as_eager_tensor([4.0, 5.0])})
    assert isinstance(d_out, dict)
    assert ops.shape(d_out["lin"]) == (2,)
    assert_allclose_zero(d_out["lin"], [3.0, 3.0])
    assert_allclose_zero(d_out["quad"], [8.0, 10.0])

    g_pair = ops.grad(lambda tup: ops.sum(ops.add(ops.square(tup[0]), ops.multiply(tup[1], 2.0))))
    p_out = g_pair((as_eager_tensor([3.0]), as_eager_tensor([7.0])))
    assert isinstance(p_out, tuple)
    assert_allclose_zero(p_out[0], [6.0])
    assert_allclose_zero(p_out[1], [2.0])

    g_list = ops.grad(lambda lst: ops.sum(ops.add(ops.square(lst[0]), lst[1])))
    l_out = g_list([as_eager_tensor([4.0]), as_eager_tensor([9.0])])
    assert isinstance(l_out, list)
    assert_allclose_zero(l_out[0], [8.0])
    assert_allclose_zero(l_out[1], [1.0])

    with pytest.raises(ValueError, match="not bool"):
        ops.grad(lambda x: x, argnums=True)
    with pytest.raises(ValueError, match="not be empty"):
        ops.grad(lambda x: x, argnums=())
    with pytest.raises(ValueError, match="symbolic"):
        g_sq(KerasTensor(shape=(2,), dtype="float32"))

    # layer_normalization with keyword-only rms_scaling=True / False
    x_ln = ops.convert_to_tensor([[3.0, 4.0]], dtype="float32")
    gamma_ln = ops.convert_to_tensor([2.0, 0.5], dtype="float32")
    rms_no_gamma = ops.layer_normalization(x_ln, epsilon=0.0, rms_scaling=True)
    expected_rms = math.sqrt((9.0 + 16.0) / 2.0)
    assert_allclose_zero(rms_no_gamma, [[3.0 / expected_rms, 4.0 / expected_rms]])
    rms_with_gamma = ops.layer_normalization(x_ln, gamma=gamma_ln, epsilon=0.0, rms_scaling=True)
    assert_allclose_zero(
        rms_with_gamma,
        [[6.0 / expected_rms, 2.0 / expected_rms]],
    )
    std_ln = ops.layer_normalization(x_ln, gamma=gamma_ln, beta=ops.ones((2,)), rms_scaling=False)
    assert ops.shape(std_ln) == (1, 2)

    # top_k with is_stable=True (tie order preserved), is_stable=False, sorted=False, symbolic
    ties = [3.0, 1.0, 3.0, 3.0]
    res_stable = ops.top_k(ties, k=3, sorted=True, is_stable=True)
    assert isinstance(res_stable, tuple) and len(res_stable) == 2
    assert_allclose_zero(res_stable[0], [3.0, 3.0, 3.0])
    assert_allclose_zero(res_stable[1], [0, 2, 3])

    res_unsorted = ops.top_k(
        ops.convert_to_tensor([1.0, 5.0, 2.0, 5.0]),
        k=ops.convert_to_tensor(2, dtype="int32"),
        sorted=False,
        is_stable=True,
    )
    assert isinstance(res_unsorted, tuple)
    assert_allclose_zero(res_unsorted[0], [5.0, 5.0])
    assert_allclose_zero(res_unsorted[1], [1, 3])

    res_unstable = ops.top_k(ops.convert_to_tensor([1.0, 4.0, 2.0]), k=2, is_stable=False)
    assert isinstance(res_unstable, tuple)
    assert_allclose_zero(res_unstable[0], [4.0, 2.0])

    sym_topk = ops.top_k(KerasTensor(shape=(None, 5), dtype="float32"), k=2, is_stable=True)
    assert sym_topk is not None


def test_reconstruct_patches_2d_3d_layouts_padding_reductions_and_errors() -> None:
    """Verify ``ops.image.reconstruct_patches`` across 2D/3D, layouts, padding, reductions, symbolic shapes, and error guards."""
    # 1. 2D non-overlapping batched & unbatched channels_last
    p00 = [1.0, 2.0, 5.0, 6.0]
    p01 = [3.0, 4.0, 7.0, 8.0]
    p10 = [9.0, 10.0, 13.0, 14.0]
    p11 = [11.0, 12.0, 15.0, 16.0]
    patches_unb = ops.convert_to_tensor([[p00, p01], [p10, p11]], dtype="float32")
    rec_unb = ops.image.reconstruct_patches(patches_unb, size=2)
    assert ops.shape(rec_unb) == (4, 4, 1)
    expected_4x4 = [
        [[1.0], [2.0], [3.0], [4.0]],
        [[5.0], [6.0], [7.0], [8.0]],
        [[9.0], [10.0], [11.0], [12.0]],
        [[13.0], [14.0], [15.0], [16.0]],
    ]
    assert_allclose_zero(rec_unb, expected_4x4)

    # Explicit valid output_size + channels_first batched
    patches_batched = ops.expand_dims(patches_unb, axis=0)
    patches_cf = ops.transpose(patches_batched, (0, 3, 1, 2))
    rec_cf = ops.image.reconstruct_patches(
        patches_cf,
        size=(2, 2),
        output_size=(4, 4),
        strides=2,
        padding="valid",
        data_format="channels_first",
        reduction="mean",
    )
    assert ops.shape(rec_cf) == (1, 1, 4, 4)
    assert_allclose_zero(ops.transpose(rec_cf, (0, 2, 3, 1))[0], expected_4x4)

    # Overlapping patches (size=2, strides=1): mean vs sum reduction
    ov_p0 = [1.0, 2.0]
    ov_p1 = [2.0, 3.0]
    # 1x3 image [[1, 2, 3]] with patch size (1, 2), stride (1, 1) -> grid (1, 2), flat=2
    ov_patches = ops.convert_to_tensor([[[ov_p0, ov_p1]]], dtype="float32")
    rec_ov_mean = ops.image.reconstruct_patches(
        ov_patches,
        size=(1, 2),
        strides=(1, 1),
        reduction="mean",
    )
    assert_allclose_zero(rec_ov_mean, [[[[1.0], [2.0], [3.0]]]])
    rec_ov_sum = ops.image.reconstruct_patches(
        ov_patches,
        size=(1, 2),
        strides=(1, 1),
        reduction="sum",
    )
    assert_allclose_zero(rec_ov_sum, [[[[1.0], [4.0], [3.0]]]])

    # padding="same" cropping added border (grid 2x2 of 2x2 patches stride 2 -> covered 4x4, cropped to 3x3)
    rec_same = ops.image.reconstruct_patches(
        patches_batched,
        size=(2, 2),
        output_size=(3, 3),
        strides=(2, 2),
        padding="same",
    )
    assert ops.shape(rec_same) == (1, 3, 3, 1)

    # 3D volume patches (5D batched, size=2 -> 2x2x2=8 flat per channel)
    patches_3d = ops.ones((1, 2, 2, 2, 16), dtype="float32")
    rec_3d = ops.image.reconstruct_patches(patches_3d, size=2)
    assert ops.shape(rec_3d) == (1, 4, 4, 4, 2)

    # Symbolic KerasTensor (channels_last, channels_first, dynamic flat_dim=None)
    sym_cl = ops.image.reconstruct_patches(
        KerasTensor(shape=(None, 3, 3, 12), dtype="float32"),
        size=(2, 2),
    )
    assert isinstance(sym_cl, KerasTensor)
    assert sym_cl.shape == (None, 6, 6, 3)

    sym_cf = ops.image.reconstruct_patches(
        KerasTensor(shape=(12, 3, 3), dtype="float32"),
        size=(2, 2),
        data_format="channels_first",
    )
    assert isinstance(sym_cf, KerasTensor)
    assert sym_cf.shape == (3, 6, 6)

    sym_dyn = ops.image.reconstruct_patches(
        KerasTensor(shape=(None, None, None, None), dtype="float32"),
        size=(2, 2),
    )
    assert isinstance(sym_dyn, KerasTensor)
    assert sym_dyn.shape == (None, None, None, None)

    # Error validation branches
    with pytest.raises(ValueError, match="data_format"):
        ops.image.reconstruct_patches(patches_unb, size=2, data_format="nhwc_bad")
    with pytest.raises(ValueError, match="padding"):
        ops.image.reconstruct_patches(patches_unb, size=2, padding="causal")
    with pytest.raises(ValueError, match="reduction"):
        ops.image.reconstruct_patches(patches_unb, size=2, reduction="max")
    with pytest.raises(ValueError, match="length 2 or 3"):
        ops.image.reconstruct_patches(patches_unb, size=(2,))
    with pytest.raises(ValueError, match="rank"):
        ops.image.reconstruct_patches(ops.ones((2, 4)), size=2)
    with pytest.raises(ValueError, match="strides"):
        ops.image.reconstruct_patches(patches_unb, size=(2, 2), strides=(1, 1, 1))
    with pytest.raises(ValueError, match="divisible"):
        ops.image.reconstruct_patches(ops.ones((2, 2, 5)), size=(2, 2))
    with pytest.raises(ValueError, match="required when `padding='same'`"):
        ops.image.reconstruct_patches(patches_unb, size=2, padding="same")
    with pytest.raises(ValueError, match="output_size"):
        ops.image.reconstruct_patches(patches_unb, size=(2, 2), output_size=(4, 4, 4))
    with pytest.raises(ValueError, match="does not match valid coverage"):
        ops.image.reconstruct_patches(patches_unb, size=2, output_size=(5, 5))


def test_mosaic_and_ternary_dense_layers() -> None:
    """Verify ``layers.Mosaic`` and ``layers.TernaryDense`` forward, STE grad, symbolic, config, and error paths."""
    imgs = ops.ones((3, 8, 8, 3), dtype="float32")
    lbls = ops.convert_to_tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype="float32")

    mosaic = layers.Mosaic(offset=(0.25, 0.75), seed=7, bounding_box_format="xyxy")
    assert ops.shape(mosaic(imgs, training=True)) == (3, 8, 8, 3)
    assert ops.shape(mosaic(imgs, training=False)) == (3, 8, 8, 3)
    assert ops.shape(mosaic(ops.ones((8, 8, 3), dtype="float32"), training=True)) == (8, 8, 3)
    assert ops.shape(mosaic(ops.ones((1, 8, 8, 3), dtype="float32"), training=True)) == (1, 8, 8, 3)

    # Boundary center offsets (0.0, 0.0) and (1.0, 1.0) + scalar offset + channels_first
    m_zero = layers.Mosaic(offset=(0.0, 0.0), seed=1)
    assert ops.shape(m_zero(imgs, training=True)) == (3, 8, 8, 3)
    m_one = layers.Mosaic(offset=(1.0, 1.0), seed=1)
    assert ops.shape(m_one(imgs, training=True)) == (3, 8, 8, 3)
    m_cf = layers.Mosaic(offset=0.5, seed=3, data_format="channels_first")
    assert ops.shape(m_cf(ops.ones((2, 3, 8, 8), dtype="float32"), training=True)) == (2, 3, 8, 8)

    # Tuple (images, labels) in training=True, training=False, and batch_size=1
    tup_train = mosaic((imgs, lbls), training=True)
    assert isinstance(tup_train, tuple) and len(tup_train) == 2
    assert ops.shape(tup_train[0]) == (3, 8, 8, 3)
    assert ops.shape(tup_train[1]) == (3, 2)
    tup_1 = mosaic((ops.ones((1, 4, 4, 3)), ops.ones((1, 2))), training=True)
    assert isinstance(tup_1, tuple) and ops.shape(tup_1[1]) == (1, 2)
    tup_eval = mosaic((imgs, lbls), training=False)
    assert isinstance(tup_eval, tuple)

    # Dict with images, labels, and bounding_boxes (batch > 1 and batch == 1 and training=False)
    batch_dict = _BatchDict(
        {
            "images": imgs,
            "labels": lbls,
            "bounding_boxes": _BatchDict(
                {
                    "boxes": ops.ones((3, 2, 4), dtype="float32"),
                    "classes": ops.zeros((3, 2), dtype="int32"),
                }
            ),
        }
    )
    dict_train = mosaic(batch_dict, training=True)
    assert isinstance(dict_train, _BatchDict)
    assert ops.shape(dict_train["images"]) == (3, 8, 8, 3)
    assert ops.shape(dict_train["labels"]) == (3, 2)
    bb_out = dict_train["bounding_boxes"]
    assert isinstance(bb_out, _BatchDict)
    assert ops.shape(bb_out["boxes"]) == (3, 8, 4)

    batch_dict_1 = _BatchDict(
        {
            "images": ops.ones((1, 4, 4, 3), dtype="float32"),
            "bounding_boxes": _BatchDict(
                {
                    "boxes": ops.ones((1, 2, 4), dtype="float32"),
                    "classes": ops.zeros((1, 2), dtype="int32"),
                }
            ),
        }
    )
    dict_1_out = mosaic(batch_dict_1, training=True)
    assert isinstance(dict_1_out, _BatchDict)
    dict_no_bb = mosaic(_BatchDict({"images": imgs, "labels": lbls}), training=True)
    assert isinstance(dict_no_bb, _BatchDict) and "bounding_boxes" not in dict_no_bb
    assert isinstance(mosaic(batch_dict, training=False), _BatchDict)

    # Symbolic, compute_output_shape, get_config / from_config / deserialize
    kt_img = KerasTensor(shape=(None, 8, 8, 3), dtype="float32")
    assert isinstance(mosaic(kt_img), KerasTensor)
    assert mosaic.compute_output_shape((None, 8, 8, 3)) == (None, 8, 8, 3)
    assert mosaic.compute_output_shape({"images": (None, 8, 8, 3)}) == ()
    m_cfg = mosaic.get_config()
    m_restored = layers.Mosaic.from_config(m_cfg)
    assert m_restored.offset == (0.25, 0.75)
    assert isinstance(
        layers.deserialize({"class_name": "Mosaic", "config": m_cfg}),
        layers.Mosaic,
    )

    # Mosaic error guards
    with pytest.raises(ValueError, match="length 2"):
        layers.Mosaic(offset=(0.1, 0.2, 0.3))
    with pytest.raises(ValueError, match="0.0 <= lower <= upper"):
        layers.Mosaic(offset=(0.8, 0.2))
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        layers.Mosaic(offset=1.5)
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        layers.Mosaic(offset=-0.25)
    with pytest.raises(ValueError, match="data_format"):
        layers.Mosaic(data_format="bad_fmt")
    with pytest.raises(ValueError, match="bounding_box_format"):
        layers.Mosaic(bounding_box_format=None)(batch_dict, training=True)

    # TernaryDense: default threshold (BitNet), threshold=0.0 (±1), large threshold (all 0), STE grad
    def _custom_init(shape: ShapeLike, dtype: DTypeLike = None) -> TensorLike:
        """Return deterministic constant weights for testing custom callable serializer.

        Args:
            shape: Target kernel shape.
            dtype: Optional target dtype.

        Returns:
            TensorLike: Initialized weight tensor.
        """
        return ops.ones(parse_int_shape(shape), dtype=dtype or "float32")

    td_default = layers.TernaryDense(
        4,
        activation="relu",
        kernel_regularizer=_CustomWeightReg(),
    )
    x_td = ops.convert_to_tensor([[1.0, -2.0, 3.0]], dtype="float32")
    out_td = td_default(x_td)
    assert ops.shape(out_td) == (1, 4)
    td_default.build((1, 3))  # idempotent build branch
    assert td_default.compute_output_shape((None, 3)) == (None, 4)

    # threshold=0.0 -> all weights ±1 (no zeros)
    td_pm1 = layers.TernaryDense(2, threshold=0.0, use_bias=False, kernel_initializer=_custom_init)
    out_pm1 = td_pm1(ops.convert_to_tensor([[2.0, 3.0]], dtype="float32"))
    assert_allclose_zero(out_pm1, [[5.0, 5.0]])

    # threshold=1e9 -> all weights quantized to 0
    td_zero = layers.TernaryDense(2, threshold=1e9, use_bias=False)
    out_zero = td_zero(ops.convert_to_tensor([[2.0, 3.0]], dtype="float32"))
    assert_allclose_zero(out_zero, [[0.0, 0.0]])

    # Verify STE gradient flows straight through quantize_kernel!
    w_init = as_eager_tensor([[0.8, -0.1], [-0.9, 0.7]], dtype="float32")
    q_fwd = td_default.quantize_kernel(w_init)
    assert_allclose_zero(q_fwd, [[1.0, 0.0], [-1.0, 1.0]])
    ste_grad_fn = ops.grad(
        lambda k: ops.matmul(as_eager_tensor([[2.0, -3.0]]), td_default.quantize_kernel(k))
    )
    ste_dk = ste_grad_fn(w_init)
    assert_allclose_zero(ste_dk, [[2.0, 2.0], [-3.0, -3.0]])

    # Direct unbuilt call + activation=None + Dropout training mask branch coverage
    td_unbuilt = layers.TernaryDense(2)
    td_unbuilt.activation = None
    assert ops.shape(td_unbuilt.call(ops.ones((1, 3), dtype="float32"))) == (1, 2)
    assert ops.shape(layers.Dropout(0.5)(ops.ones((2, 4), dtype="float32"), training=True)) == (
        2,
        4,
    )
    assert ops.shape(
        layers.Dropout(0.5, seed=7, noise_shape=(2, 1))(
            ops.ones((2, 4), dtype="float32"), training=True
        )
    ) == (2, 4)

    # Symbolic KerasTensor & config round-trip
    sym_td = td_default(KerasTensor(shape=(None, 3), dtype="float32"))
    assert isinstance(sym_td, KerasTensor) and sym_td.shape == (None, 4)
    td_cfg = td_default.get_config()
    _ = td_pm1.get_config()
    td_restored = layers.TernaryDense.from_config(
        {
            "units": 4,
            "threshold": 0.25,
            "activation": "linear",
            "use_bias": True,
        }
    )
    assert td_restored.threshold == 0.25
    assert isinstance(
        layers.deserialize({"class_name": "TernaryDense", "config": {"units": 3}}),
        layers.TernaryDense,
    )

    with pytest.raises(ValueError, match="positive integer"):
        layers.TernaryDense(0)
    with pytest.raises(ValueError, match="positive integer"):
        layers.TernaryDense(True)
    with pytest.raises(ValueError, match="non-negative float"):
        layers.TernaryDense(4, threshold=-0.1)


def test_sparse_categorical_label_smoothing_and_focal_crossentropy() -> None:
    """Verify ``SparseCategoricalCrossentropy(label_smoothing=...)`` and ``SparseCategoricalFocalCrossentropy``."""
    y_idx = ops.convert_to_tensor([1, 2], dtype="int32")
    y_onehot = ops.one_hot(y_idx, 3, dtype="float32")
    probs = ops.convert_to_tensor([[0.05, 0.90, 0.05], [0.10, 0.70, 0.20]], dtype="float32")
    logits = ops.convert_to_tensor([[-1.5, 2.0, -0.5], [0.2, 1.8, -0.3]], dtype="float32")

    # 1. SparseCategoricalCrossentropy with label_smoothing matches CategoricalCrossentropy on one-hot!
    scce_smooth = losses.SparseCategoricalCrossentropy(label_smoothing=0.15)
    cce_smooth = losses.CategoricalCrossentropy(label_smoothing=0.15)
    assert_allclose_zero(
        scce_smooth(y_idx, probs), cce_smooth(y_onehot, probs), rtol=1e-5, atol=1e-5
    )

    scce_logits = losses.SparseCategoricalCrossentropy(from_logits=True, label_smoothing=0.2)
    cce_logits = losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.2)
    assert_allclose_zero(
        scce_logits(y_idx, logits),
        cce_logits(y_onehot, logits),
        rtol=1e-5,
        atol=1e-5,
    )

    # Non-trailing axis=1 and ignore_class
    probs_cf = ops.transpose(ops.expand_dims(probs, axis=-1), (0, 1, 2))
    probs_ax1 = ops.transpose(probs_cf, (0, 1, 2))  # shape (2, 3, 1) -> classes at axis=1
    scce_ax1 = losses.SparseCategoricalCrossentropy(axis=1, ignore_class=2, label_smoothing=0.1)
    out_ax1 = scce_ax1(ops.convert_to_tensor([[1], [2]], dtype="int32"), probs_ax1)
    assert out_ax1 is not None
    assert scce_smooth.get_config()["label_smoothing"] == 0.15

    with pytest.raises(ValueError, match="between 0 and 1"):
        losses.SparseCategoricalCrossentropy(label_smoothing=1.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        losses.sparse_categorical_crossentropy(y_idx, probs, label_smoothing=-0.1)

    # 2. SparseCategoricalFocalCrossentropy matches CategoricalFocalCrossentropy on one-hot!
    sfce = losses.SparseCategoricalFocalCrossentropy(alpha=0.25, gamma=2.0, from_logits=False)
    cfce = losses.CategoricalFocalCrossentropy(alpha=0.25, gamma=2.0, from_logits=False)
    assert_allclose_zero(sfce(y_idx, probs), cfce(y_onehot, probs), rtol=1e-5, atol=1e-5)

    sfce_logits = losses.SparseCategoricalFocalCrossentropy(
        alpha=[0.2, 0.5, 0.3],
        gamma=1.5,
        from_logits=True,
        reduction=None,
    )
    cfce_logits = losses.CategoricalFocalCrossentropy(
        alpha=ops.convert_to_tensor([0.2, 0.5, 0.3], dtype="float32"),
        gamma=1.5,
        from_logits=True,
        reduction=None,
    )
    assert_allclose_zero(
        sfce_logits(ops.expand_dims(y_idx, -1), logits),
        cfce_logits(y_onehot, logits),
        rtol=1e-5,
        atol=1e-5,
    )

    # Tensor alpha + axis=1 + ignore_class
    sfce_ax1 = losses.SparseCategoricalFocalCrossentropy(
        alpha=ops.convert_to_tensor([0.3, 0.3, 0.4], dtype="float32"),
        gamma=2.0,
        ignore_class=2,
        axis=1,
        reduction="none",
    )
    loss_ax1 = sfce_ax1(ops.convert_to_tensor([[1], [2]], dtype="int32"), probs_ax1)
    assert_allclose_zero(as_eager_tensor(loss_ax1)[1], [0.0])

    # Serialization, deserialization, and get() registry
    assert sfce.get_config()["alpha"] == 0.25
    assert sfce_logits.get_config()["alpha"] == [0.2, 0.5, 0.3]
    assert isinstance(sfce_ax1.get_config()["alpha"], str)
    ser = losses.serialize(sfce)
    deser = losses.deserialize(ser)
    assert isinstance(deser, losses.SparseCategoricalFocalCrossentropy)
    resolved_loss = losses.get("sparse_categorical_focal_crossentropy")
    assert isinstance(resolved_loss, losses.SparseCategoricalFocalCrossentropy)

    with pytest.raises(ValueError, match="non-negative"):
        losses.SparseCategoricalFocalCrossentropy(gamma=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        losses.sparse_categorical_focal_crossentropy(y_idx, probs, gamma=-0.5)
