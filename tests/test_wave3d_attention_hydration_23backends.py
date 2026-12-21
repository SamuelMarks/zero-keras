"""Wave 3D (`v3.15.1` upstream-parity shim) unit, dialect-contract, and 23-backend codegen tests for ``zero_keras``.

Covers:
1. ``Layer.__setattr__`` weight-list synchronization, ``KerasTensor.assign``, and unified weight typing.
2. ``RotaryEmbedding``, ``GroupedQueryAttention`` (with QK-RMSNorm, RoPE, and buffer-backed causal mask),
   ``RMSNormalization(zero_centered=True)``, ``Square -> Mul``, and identity ``Cast`` elision.
3. ``hydrate_keras_layer_from_archive`` and ``concretize_symbolic_keras_input``.
4. Clean lowering and verification across all 23 ``BackendRegistry`` compiler targets.
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib.util
import math
import sys

from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    lower_graph_for_backend,
    normalize_graph_input_nodes,
    sanitize_graph_node_identifiers,
)
from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.contracts import trace_functionalized_module_to_proven_graph
from ml_switcheroo_compiler.contracts.verification import (
    build_seeded_tensor_archive,
    extract_tensor_floats,
    generate_seeded_tensor,
    trace_and_verify_module,
    validate_edge_artifact,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import (
    DType as IRDType,
    Err,
    LogicalGraph,
    LogicalNode,
    Ok,
    TensorSpec,
)
from ml_switcheroo_ir.validation import audit_graph_grounding
import pytest

from tests.conftest import assert_allclose_zero
import zero_keras as keras
from zero_keras import GroupedQueryAttention, layers, ops
from zero_keras.contracts import (
    KERAS_FRONTEND_CONTRACT,
    KERAS_TENSOR_ISO,
    _canonicalize_traced_keras_graph,
    _infer_graph_value_elem_type,
    _infer_graph_value_rank,
    concretize_symbolic_keras_input,
    hydrate_keras_layer_from_archive,
)
from zero_keras.core_layers import Layer, NestedShapeLike, NestedTensorLike
from zero_keras.errors import ZeroKerasValueError
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor, Variable
from zero_keras.types import ConfigValue, TensorLike

ALL_23_COMPILER_BACKENDS: tuple[str, ...] = (
    "pure_python",
    "numpy",
    "jax",
    "pytorch",
    "tensorflow",
    "keras",
    "mlx",
    "dask",
    "numba",
    "cupy",
    "sparse",
    "awkward",
    "dpnp",
    "pyarrow_compute",
    "llvm_cpp",
    "cuda",
    "rocm",
    "metal",
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
)


EDGE_VALIDATED_BACKENDS: frozenset[str] = frozenset(
    {
        "edge_onnx",
        "edge_stablehlo",
        "edge_wasm_simd",
        "webgpu",
        "edge_webgl",
    }
)


class _DecoderAttentionBlock(keras.Model):
    """Composite decoder block combining zero-centered ``RMSNormalization``, ``RotaryEmbedding``, and causal ``GroupedQueryAttention``."""

    def __init__(self, d_model: int = 8, max_seq_len: int = 16) -> None:
        """Initialize the composite attention block.

        Args:
            d_model: Hidden feature width (divisible by 4).
            max_seq_len: Maximum sequence length for RoPE and causal buffers.
        """
        super().__init__(name="decoder_attention_block")
        self.pre_norm = layers.RMSNormalization(zero_centered=True, name="pre_norm")
        self.in_rope = layers.RotaryEmbedding(
            max_wavelength=10000.0,
            sequence_axis=1,
            feature_axis=-1,
            max_seq_len=max_seq_len,
            name="in_rope",
        )
        self.gqa = GroupedQueryAttention(
            head_dim=d_model // 2,
            num_query_heads=2,
            num_key_value_heads=1,
            use_bias=False,
            use_qk_norm=True,
            qk_norm_epsilon=1e-6,
            qk_zero_centered_rmsnorm=True,
            rope_theta=10000.0,
            max_seq_len=max_seq_len,
            use_causal_mask=True,
            name="gqa",
        )
        self.post_norm = layers.RMSNormalization(zero_centered=False, name="post_norm")

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run ``RMSNormalization -> RotaryEmbedding -> GroupedQueryAttention -> Residual -> RMSNormalization``.

        Args:
            inputs: Float32 sequence activations of shape ``(B, T, D)``.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Output sequence activations of shape ``(B, T, D)``.
        """
        _ = args, kwargs
        x_res = inputs if isinstance(inputs, (Tensor, KerasTensor)) else as_eager_tensor(0.0)
        normed = self.pre_norm(inputs)
        rotated = self.in_rope(normed)
        attn_out = self.gqa(rotated)
        return self.post_norm(ops.add(x_res, attn_out))


class _TrailingIdentityCastLayer(Layer):
    """Test layer emitting redundant float32 ``ops.cast`` nodes across single, tuple, and dict return trees."""

    def __init__(self, output_kind: str = "single") -> None:
        """Initialize the test layer with ``output_kind``.

        Args:
            output_kind: Return container mode (``"single"``, ``"tuple"``, or ``"dict"``).
        """
        super().__init__(name=f"trailing_cast_{output_kind}")
        self.output_kind: str = output_kind
        self.w: TensorLike | None = None

    def build(self, input_shape: NestedShapeLike = None) -> None:
        """Allocate a scalar scale weight.

        Args:
            input_shape: Input shape specification.
        """
        _ = input_shape
        self.w = self.add_weight(shape=(2,), initializer="ones", trainable=True, name="w")
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Multiply ``inputs`` by ``w`` and emit redundant ``float32`` casts at the output boundary.

        Args:
            inputs: Float32 input tensor of shape ``(B, 2)``.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Single tensor, tuple, or mapping wrapped in redundant ``float32`` casts.
        """
        _ = args, kwargs
        x_in = inputs if isinstance(inputs, (Tensor, KerasTensor)) else as_eager_tensor(0.0)
        w_val = self.w if self.w is not None else as_eager_tensor(1.0)
        prod = ops.multiply(ops.convert_to_tensor(x_in), ops.convert_to_tensor(w_val))
        casted = ops.cast(prod, "float32")
        if self.output_kind == "tuple":
            return (casted, ops.cast(ops.add(prod, 1.0), "float32"))
        return casted


class _HydrationCompositeModel(keras.Model):
    """Composite CNN+BN+Dense+Container model for testing ``hydrate_keras_layer_from_archive``."""

    def __init__(self) -> None:
        """Initialize nested sublayers and list-tracked weights."""
        super().__init__(name="hydration_composite")
        self.stem: dict[str, Layer] = {
            "conv": layers.Conv2D(2, kernel_size=2, use_bias=True, name="conv"),
        }
        self.bn = layers.BatchNormalization(name="bn")
        self.flat = layers.Flatten(name="flat")
        self.tail = keras.Sequential([layers.Dense(2, use_bias=True, name="fc")], name="tail")
        extra_w = self.add_weight(shape=(2,), initializer="zeros", trainable=True, name="extra_w")
        self.extra_pair: list[TensorLike] = [extra_w]

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run ``Conv2D -> BatchNormalization(inference) -> Flatten -> Dense + extra_w``.

        Args:
            inputs: NHWC input batch of shape ``(B, 3, 3, 1)``.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Output logits of shape ``(B, 2)``.
        """
        _ = args, kwargs
        h = self.stem["conv"](inputs)
        h = self.bn(h, training=False)
        h = self.flat(h)
        h = self.tail(h)
        return ops.add(h, ops.convert_to_tensor(self.extra_pair[0]))


def test_layer_setattr_weight_sync_keras_tensor_assign_and_unified_annotations() -> None:
    """Verify ``Layer.__setattr__`` weight synchronization, ``KerasTensor.assign``, and unified weight typing."""
    dense = layers.Dense(2, use_bias=True)
    x = as_eager_tensor([[1.0, 2.0, 3.0]], dtype="float32")
    _ = dense(x)

    # 1. Direct tensor & sequence assignment updates trainable_variables and functionalized params
    new_kernel = as_eager_tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype="float32")
    dense.kernel = new_kernel
    dense.bias = [0.5, -0.5]
    # Re-assigning identical object reference is a clean no-op
    dense.kernel = dense.kernel

    assert_allclose_zero(dense(x), [[4.5, 4.5]], atol=1e-6)
    assert id(dense.trainable_variables[0]) == id(dense.kernel)
    assert id(dense.trainable_variables[1]) == id(dense.bias)

    fn_res = KERAS_FRONTEND_CONTRACT.functionalize_module(dense)
    assert isinstance(fn_res, Ok)
    assert isinstance(fn_res.value.trainable_params, Mapping)
    p0 = fn_res.value.trainable_params["param_0"]
    p1 = fn_res.value.trainable_params["param_1"]
    assert isinstance(p0, Tensor) and isinstance(p1, Tensor)
    assert_allclose_zero(p0, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert_allclose_zero(p1, [0.5, -0.5])

    # 2. Variable wrapping preservation (both typed and dtype=None Variable) and symbolic KerasTensor
    dense.kernel = Variable(new_kernel, shape=(3, 2), dtype="float32", trainable=True, name="k_v")
    assert isinstance(dense.kernel, Variable)
    seq_payload: TensorLike = [[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]]
    dense.kernel = seq_payload
    assert isinstance(dense.kernel, Variable)
    assert_allclose_zero(dense(x), [[2.5, 3.5]], atol=1e-6)

    untyped_v = Variable(new_kernel, shape=(3, 2), dtype=None, trainable=True, name="k_untyped")
    dense.kernel = untyped_v
    new_kernel_like: TensorLike = new_kernel
    dense.kernel = new_kernel_like
    assert isinstance(dense.kernel, Variable)

    sym_w = KerasTensor(shape=(3, 2), dtype="float32")
    dense.kernel = sym_w
    assert dense.kernel is sym_w
    dense.kernel = new_kernel

    # Clearing an existing tracked weight slot with None takes the non-weight setattr fallthrough
    dense_clear = layers.Dense(2, use_bias=True)
    _ = dense_clear(x)
    dense_clear.bias = None
    assert dense_clear.bias is None

    # 3. KerasTensor.assign on backed & symbolic payloads
    kt = KerasTensor(shape=(2,), dtype="float32", data=as_eager_tensor([1.0, 2.0]))
    ret_kt = kt.assign([3.0, 4.0, 5.0])
    assert ret_kt is kt
    assert kt.shape == (3,)
    assert kt.batch_shape == (3,)
    assert not kt.is_keras_symbolic
    assert_allclose_zero(kt, [3.0, 4.0, 5.0])

    kt_sym_target = KerasTensor(shape=(2,), dtype="float32", data=as_eager_tensor([1.0, 2.0]))
    sym_payload = KerasTensor(shape=(None, 4), dtype="int32")
    ret_sym = kt_sym_target.assign(sym_payload)
    assert ret_sym is kt_sym_target
    assert kt_sym_target.is_keras_symbolic
    assert kt_sym_target.shape == (None, 4)
    assert kt_sym_target.dtype == "int32"

    # 4. Unified mypy-checked weight assignment across Conv2D, Embedding, EinsumDense, BN, LN, RMSNorm, MHA, GQA
    conv = layers.Conv2D(2, kernel_size=2)
    _ = conv(ops.ones((1, 3, 3, 1)))
    conv.kernel = ops.ones((2, 2, 1, 2))
    conv.bias = ops.zeros((2,))

    emb = layers.Embedding(4, 3)
    _ = emb(ops.ones((1, 2), dtype="int32"))
    emb.embeddings = ops.ones((4, 3))

    ed = layers.EinsumDense("...x,xy->...y", output_shape=2, bias_axes="y")
    _ = ed(ops.ones((1, 3)))
    ed.kernel = ops.ones((3, 2))
    ed.bias = ops.zeros((2,))

    bn = layers.BatchNormalization()
    _ = bn(ops.ones((2, 3)))
    bn.gamma = ops.ones((3,))
    bn.beta = ops.zeros((3,))
    bn.moving_mean = ops.zeros((3,))
    bn.moving_variance = ops.ones((3,))

    ln = layers.LayerNormalization()
    _ = ln(ops.ones((2, 3)))
    ln.gamma = ops.ones((3,))
    ln.beta = ops.zeros((3,))

    rms = layers.RMSNormalization(zero_centered=True)
    _ = rms(ops.ones((2, 3)))
    rms.gamma = ops.full((3,), 0.5)

    mha = layers.MultiHeadAttention(num_heads=2, key_dim=2, use_causal_mask=True)
    _ = mha(ops.ones((1, 3, 4)), ops.ones((1, 3, 4)))
    assert mha.query_dense is not None
    mha.query_dense.kernel = ops.ones((4, 2, 2))

    gqa = GroupedQueryAttention(
        head_dim=2,
        num_query_heads=2,
        num_key_value_heads=1,
        use_qk_norm=True,
        rope_theta=10000.0,
        use_causal_mask=True,
        max_seq_len=8,
    )
    _ = gqa(ops.ones((1, 3, 4)))
    assert gqa.query_dense is not None and gqa.query_norm is not None
    gqa.query_dense.kernel = ops.ones((4, 2, 2))
    gqa.query_norm.gamma = ops.ones((2,))


def test_rotary_embedding_rmsnorm_zero_centered_and_gqa_configs() -> None:
    """Verify ``RotaryEmbedding``, ``RMSNormalization(zero_centered=...)``, ``MultiHeadAttention``, and ``GroupedQueryAttention``."""
    assert GroupedQueryAttention is layers.GroupedQueryAttention
    assert layers.GroupedQueryAttention is layers.GroupQueryAttention

    # RotaryEmbedding validation faults
    with pytest.raises(ZeroKerasValueError):
        layers.RotaryEmbedding(max_wavelength=0.0)
    with pytest.raises(ZeroKerasValueError):
        layers.RotaryEmbedding(scaling_factor=-1.0)
    with pytest.raises(ZeroKerasValueError):
        layers.RotaryEmbedding(max_seq_len=0)

    bad_ax_rope = layers.RotaryEmbedding(sequence_axis=5)
    with pytest.raises(ZeroKerasValueError):
        bad_ax_rope.build((2, 4, 6))

    same_ax_rope = layers.RotaryEmbedding(sequence_axis=1, feature_axis=1)
    with pytest.raises(ZeroKerasValueError):
        same_ax_rope.build((2, 4, 6))

    odd_dim_rope = layers.RotaryEmbedding()
    with pytest.raises(ZeroKerasValueError):
        odd_dim_rope.build((2, 4, 3))

    # RotaryEmbedding numerical rotation, cache growth, float64 cast, config round-trip, and symbolic Functional call
    rope = layers.RotaryEmbedding(
        max_wavelength=10000.0,
        scaling_factor=2.0,
        sequence_axis=1,
        feature_axis=-1,
        max_seq_len=2,
    )
    rope.build((1, 2, 2))
    rope.build((1, 2, 2))  # idempotent build
    assert len(rope.non_trainable_weights) == 2
    assert len(rope.trainable_weights) == 0

    x_rope = as_eager_tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype="float32")
    y_rope = as_eager_tensor(rope(x_rope))
    # pos 0 -> angle 0 -> [1, 0]; pos 1 with scaling_factor 2.0 -> angle 0.5 -> [cos(0.5), sin(0.5)]
    assert_allclose_zero(
        y_rope,
        [[[1.0, 0.0], [math.cos(0.5), math.sin(0.5)]]],
        atol=1e-5,
    )
    # Trigger eager cache growth via start_index + seq_len > max_seq_len (2)
    y_grown = as_eager_tensor(rope(x_rope, start_index=3))
    assert ops.shape(y_grown) == (1, 2, 2)
    # Trigger non-float32 dtype cast branch
    y_f64 = as_eager_tensor(rope(ops.cast(x_rope, "float64")))
    assert ops.shape(y_f64) == (1, 2, 2)

    rope_cfg = rope.get_config()
    rope_restored = layers.RotaryEmbedding.from_config(rope_cfg)
    assert rope_restored.max_wavelength == 10000.0
    assert rope_restored.scaling_factor == 2.0
    assert rope_restored.max_seq_len == 2
    deser_rope = layers.deserialize({"class_name": "RotaryEmbedding", "config": rope_cfg})
    assert isinstance(deser_rope, layers.RotaryEmbedding)

    # Symbolic Functional + dynamic ("B", "T") ProvenGraph on RotaryEmbedding
    sym_in = keras.Input(shape=(None, 4), dtype="float32")
    sym_rope_out = layers.RotaryEmbedding(max_seq_len=16)(sym_in)
    rope_fn = keras.Model(sym_in, sym_rope_out)
    assert ops.shape(as_eager_tensor(rope_fn(ops.ones((2, 3, 4))))) == (2, 3, 4)
    dyn_rope_pg = trace_functionalized_module_to_proven_graph(
        KERAS_FRONTEND_CONTRACT,
        rope_fn,
        [TensorSpec(shape=("B", "T", 4), dtype=IRDType("float32"))],
        name="DynRotary",
    )
    assert isinstance(dyn_rope_pg, Ok)

    # RMSNormalization zero_centered=True vs False + get_config/from_config
    rms_zc = layers.RMSNormalization(epsilon=1e-6, zero_centered=True)
    x_rms = as_eager_tensor([[3.0, 4.0]], dtype="float32")  # rms = sqrt((9+16)/2) = sqrt(12.5)
    y_init = as_eager_tensor(rms_zc(x_rms))
    rms_std = layers.RMSNormalization(epsilon=1e-6, zero_centered=False)
    y_std = as_eager_tensor(rms_std(x_rms))
    assert_allclose_zero(y_init, y_std, atol=1e-6)
    rms_zc.gamma = [0.5, 0.5]  # (1.0 + 0.5) = 1.5x
    assert_allclose_zero(as_eager_tensor(rms_zc(x_rms)), ops.multiply(y_std, 1.5), atol=1e-5)

    rms_cfg = rms_zc.get_config()
    rms_rebuilt = layers.RMSNormalization.from_config(rms_cfg)
    assert rms_rebuilt.zero_centered is True

    # 1-D RMSNormalization with center=True exercises rank==1 (bcast_shape is None) center branch
    rms_1d = layers.RMSNormalization(center=True)
    assert ops.shape(as_eager_tensor(rms_1d(as_eager_tensor([3.0, 4.0])))) == (2,)

    # MultiHeadAttention & GroupedQueryAttention config round-trips, _causal_bias property, mask dtypes, and growth
    mha = layers.MultiHeadAttention(
        num_heads=2,
        key_dim=2,
        output_shape=(4,),
        attention_axes=(1,),
        max_seq_len=4,
        is_causal=True,
    )
    mha_cfg = mha.get_config()
    mha_rebuilt = layers.MultiHeadAttention.from_config(mha_cfg)
    assert mha_rebuilt.use_causal_mask is True
    assert mha_rebuilt.max_seq_len == 4

    _ = mha(ops.ones((1, 2, 4)), ops.ones((1, 2, 4)), attention_mask=ops.zeros((1, 1, 2, 2)))
    assert mha._causal_bias is not None
    mha._causal_bias = mha._causal_bias
    # Grow causal_bias eagerly on longer sequence (5 > 4) + non-float32 attention_mask
    _ = mha(
        ops.ones((1, 5, 4)),
        ops.ones((1, 5, 4)),
        attention_mask=ops.zeros((1, 1, 5, 5), dtype="int32"),
    )
    assert ops.shape(as_eager_tensor(mha._causal_bias)) == (
        1,
        1,
        5,
        5,
    )

    # Lazy causal_bias allocation when built without use_causal_mask and called directly with use_causal_mask=True
    mha_lazy = layers.MultiHeadAttention(num_heads=2, key_dim=2)
    mha_lazy.build((1, 3, 4))
    before_cb: TensorLike | None = mha_lazy.causal_bias
    assert before_cb is None
    _ = mha_lazy.call(ops.ones((1, 3, 4)), ops.ones((1, 3, 4)), use_causal_mask=True)
    after_cb: TensorLike | None = mha_lazy.causal_bias
    assert after_cb is not None

    gqa = GroupedQueryAttention(
        head_dim=2,
        num_query_heads=4,
        num_key_value_heads=2,
        use_qk_norm=True,
        qk_norm_epsilon=1e-5,
        qk_zero_centered_rmsnorm=True,
        rope_theta=10000.0,
        max_seq_len=12,
        use_causal_mask=True,
    )
    gqa_cfg = gqa.get_config()
    gqa_rebuilt = GroupedQueryAttention.from_config(gqa_cfg)
    assert gqa_rebuilt.use_qk_norm is True
    assert gqa_rebuilt.qk_zero_centered_rmsnorm is True
    assert gqa_rebuilt.rope_theta == 10000.0
    assert gqa_rebuilt.max_seq_len == 12
    assert gqa_rebuilt.use_causal_mask is True
    assert isinstance(
        layers.deserialize({"class_name": "GroupedQueryAttention", "config": gqa_cfg}),
        GroupedQueryAttention,
    )

    # Exercise both float32 (elided cast), int32 (cast applied) attention_mask, and float64 input on GQA
    q_in = ops.ones((1, 3, 8), dtype="float32")
    _ = gqa(q_in, attention_mask=ops.ones((1, 1, 3, 3), dtype="float32"))
    _ = gqa(q_in, attention_mask=ops.ones((1, 1, 3, 3), dtype="int32"))
    _ = gqa(ops.ones((1, 3, 8), dtype="float64"))

    # Exercise RotaryEmbedding with sequence_axis > feature_axis and odd-width traced RMSNormalization (7 -> 3 -> 1)
    rope_rev = layers.RotaryEmbedding(sequence_axis=2, feature_axis=1, max_seq_len=6)
    x_rev = ops.ones((1, 4, 3), dtype="float32")
    assert ops.shape(as_eager_tensor(rope_rev(x_rev))) == (1, 4, 3)

    rms_odd = layers.RMSNormalization(zero_centered=True, center=True)
    x_odd = generate_seeded_tensor((2, 3, 7), seed=7, scale=0.5)
    _ = rms_odd(x_odd)
    odd_bundle = trace_and_verify_module(
        KERAS_FRONTEND_CONTRACT,
        rms_odd,
        [x_odd],
        workload_name="rms_odd_7",
    )
    assert isinstance(odd_bundle, Ok)

    rms_ax1 = layers.RMSNormalization(axis=1, zero_centered=False)
    x_ax1 = generate_seeded_tensor((2, 4, 3), seed=9, scale=0.5)
    _ = rms_ax1(x_ax1)
    ax1_pg = trace_functionalized_module_to_proven_graph(
        KERAS_FRONTEND_CONTRACT,
        rms_ax1,
        [TensorSpec(shape=(2, 4, 3), dtype=IRDType("float32"))],
        name="rms_ax1",
    )
    assert isinstance(ax1_pg, Ok)


def test_rmsnorm_rotary_gqa_zero_forbidden_ops_and_all_23_backends_codegen() -> None:
    """Verify ``RMSNormalization + RotaryEmbedding + GroupedQueryAttention`` IR invariants and all 23 backends."""
    assert keras.__version__ == "3.16.0"
    block = _DecoderAttentionBlock(d_model=8, max_seq_len=8)
    x = generate_seeded_tensor((2, 4, 8), seed=42, scale=0.25)
    _ = block(x)

    bundle_res = trace_and_verify_module(
        KERAS_FRONTEND_CONTRACT,
        block,
        [x],
        workload_name="keras_rmsnorm_rope_gqa",
    )
    assert isinstance(bundle_res, Ok), f"trace_and_verify_module failed: {bundle_res}"
    bundle = bundle_res.value
    assert bundle.parity_verdict.matched is True

    traced_graph = bundle.proven_graph.thaw()
    grounding = audit_graph_grounding(traced_graph)
    assert grounding.hallucination_score == 0.0

    op_types = [n.op_type for n in traced_graph.nodes.values()]
    assert "CumSum" not in op_types and "Cumsum" not in op_types
    assert "GreaterOrEqual" not in op_types and "GreaterEqual" not in op_types
    assert "Square" not in op_types

    list_constants = [
        n
        for n in traced_graph.nodes.values()
        if n.op_type == "Constant" and isinstance(n.attributes.get("value"), (list, tuple))
    ]
    assert list_constants == []

    buffer_inputs = [inp for inp in traced_graph.inputs if inp.startswith("buffer_")]
    # in_rope (cos, sin) + gqa.rotary_embedding (cos, sin) + gqa.kv_repeat_zeros + gqa.causal_bias = 6 buffers
    assert len(buffer_inputs) == 6

    assert len(ALL_23_COMPILER_BACKENDS) == 23
    for opt_pkg in (
        "torch",
        "tensorflow",
        "mlx",
        "dask",
        "numba",
        "cupy",
        "sparse",
        "dpnp",
        "awkward",
        "pyarrow",
    ):
        try:
            _ = importlib.util.find_spec(opt_pkg)
        except ValueError:
            sys.modules.pop(opt_pkg, None)

    for backend_name in ALL_23_COMPILER_BACKENDS:
        avail = BackendRegistry.detect_runtime_availability(backend_name)
        assert avail.registered is True, f"Backend {backend_name!r} not registered"
        assert avail.codegen_available is True, f"Backend {backend_name!r} codegen unavailable"

        sanitized = sanitize_graph_node_identifiers(bundle.proven_graph.thaw())
        lowered = normalize_graph_input_nodes(lower_graph_for_backend(sanitized, backend_name))
        gen_cls = BackendRegistry.get(backend_name)
        generator = gen_cls(lowered)
        payload: str | bytes = (
            generator.serialize_model_to_bytes()
            if isinstance(generator, ONNXCodeGenerator)
            else generator.generate()
        )
        assert len(payload) > 0, f"Backend {backend_name!r} emitted empty payload"
        if backend_name in EDGE_VALIDATED_BACKENDS:
            edge_res = validate_edge_artifact(backend_name, payload)
            assert isinstance(edge_res, Ok), (
                f"Edge validation failed for {backend_name!r}: {edge_res}"
            )
            assert edge_res.value.signature_valid is True


def test_identity_cast_elision_and_square_canonicalization_branches() -> None:
    """Verify ``Square -> Mul`` and identity ``Cast`` elision across interior, output, and constant producers."""
    for kind in ("single", "tuple"):
        lyr = _TrailingIdentityCastLayer(output_kind=kind)
        sample = as_eager_tensor([[1.0, 2.0]], dtype="float32")
        _ = lyr(sample)
        pg_res = trace_functionalized_module_to_proven_graph(
            KERAS_FRONTEND_CONTRACT,
            lyr,
            [TensorSpec(shape=(1, 2), dtype=IRDType("float32"))],
            name=f"TrailingCast_{kind}",
        )
        assert isinstance(pg_res, Ok)
        ops_in_pg = [n.op_type for n in pg_res.value.thaw().nodes.values()]
        assert "Cast" not in ops_in_pg

    # Also cover Mapping branch in _remap_tensor_tree_proxies directly
    from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
    from ml_switcheroo_compiler.core.tensor import TensorConfig
    from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
    from zero_keras.contracts import _remap_tensor_tree_proxies

    with TracerSession():
        pt_a = Tensor(
            ProxyTensor("pa", (2, 3), "float32"),
            TensorConfig((2, 3), CompilerDType.Float32, None),
        )
        pt_b = Tensor(
            ProxyTensor("pb", (3, 4), "float32"),
            TensorConfig((3, 4), CompilerDType.Float32, None),
        )
        _ = ops.ones_like(pt_a)
        _ = ops.full_like(pt_a, 2.5, dtype="int32")
        _ = ops.einsum("ab,bc->ac", pt_a, pt_b)

    pt_map = {
        "out": Tensor(
            ProxyTensor("old_cast", (1, 2), "float32"),
            TensorConfig((1, 2), CompilerDType.Float32, None),
        ),
        "keep": Tensor(
            ProxyTensor("keep_id", (1, 2), "float32"),
            TensorConfig((1, 2), CompilerDType.Float32, None),
        ),
    }
    remapped_tree = _remap_tensor_tree_proxies(pt_map, {"old_cast": "src_x"})
    assert isinstance(remapped_tree, Mapping)

    # Direct graph canonicalization covering Square, pre-normalized Cast(to=...), and Constant/unknown elem types
    g = LogicalGraph(name="DirectCanon", inputs=["x"], outputs=["sq", "c_id_float", "c_keep_int"])
    g.input_specs["x"] = TensorSpec(shape=(2,), dtype=IRDType("float32"))
    g.nodes["sq"] = LogicalNode(
        id="sq",
        op_type="Square",
        domain="ai.custom",
        inputs=["x"],
        outputs=["sq"],
        attributes={},
    )
    g.nodes["cs"] = LogicalNode(
        id="cs",
        op_type="Cumsum",
        domain="ai.custom",
        inputs=["x"],
        outputs=["cs"],
        attributes={"axis": 0},
    )
    g.nodes["kf"] = LogicalNode(
        id="kf",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["kf"],
        attributes={"value": 1.5},
    )
    g.nodes["kb"] = LogicalNode(
        id="kb",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["kb"],
        attributes={"value": True},
    )
    g.nodes["ki"] = LogicalNode(
        id="ki",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["ki"],
        attributes={"value": 7},
    )
    g.nodes["custom_u"] = LogicalNode(
        id="custom_u",
        op_type="OpaqueCustomOp",
        domain="ai.custom",
        inputs=["x"],
        outputs=["custom_u"],
        attributes={},
    )
    g.nodes["c_id_float"] = LogicalNode(
        id="c_id_float",
        op_type="Cast",
        domain="ai.onnx",
        inputs=["kf"],
        outputs=["c_id_float"],
        attributes={"to": 1},
    )
    g.nodes["c_id_bool"] = LogicalNode(
        id="c_id_bool",
        op_type="Cast",
        domain="ai.onnx",
        inputs=["kb"],
        outputs=["c_id_bool"],
        attributes={"to": 9},
    )
    g.nodes["c_keep_int"] = LogicalNode(
        id="c_keep_int",
        op_type="Cast",
        domain="ai.onnx",
        inputs=["ki"],
        outputs=["c_keep_int"],
        attributes={"to": 1},
    )
    g.nodes["c_unknown"] = LogicalNode(
        id="c_unknown",
        op_type="Cast",
        domain="ai.onnx",
        inputs=["custom_u"],
        outputs=["c_unknown"],
        attributes={"to": 1},
    )
    g.nodes["smax_neg"] = LogicalNode(
        id="smax_neg",
        op_type="Softmax",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["smax_neg"],
        attributes={"axis": -1},
        shape_metadata=(2,),
    )
    g.nodes["smax_unknown"] = LogicalNode(
        id="smax_unknown",
        op_type="Softmax",
        domain="ai.onnx",
        inputs=["custom_u"],
        outputs=["smax_unknown"],
        attributes={"axis": -1},
    )
    remap = _canonicalize_traced_keras_graph(g)
    assert g.nodes["sq"].op_type == "Mul" and g.nodes["sq"].inputs == ["x", "x"]
    assert g.nodes["smax_neg"].attributes["axis"] == 0
    assert g.nodes["smax_unknown"].attributes["axis"] == -1
    assert "c_id_float" not in g.nodes and remap["c_id_float"] == "kf"
    assert "c_id_bool" not in g.nodes and remap["c_id_bool"] == "kb"
    assert "c_keep_int" in g.nodes
    assert "c_unknown" in g.nodes
    memo_check: dict[str, int | None] = {}
    assert _infer_graph_value_elem_type("sq", g, memo_check) == 1
    assert _infer_graph_value_elem_type("sq", g, memo_check) == 1
    assert _infer_graph_value_elem_type("missing_id", g, memo_check) is None
    assert _infer_graph_value_rank("x", g) == 1
    assert _infer_graph_value_rank("smax_neg", g) == 1
    assert _infer_graph_value_rank("custom_u", g) is None
    assert _infer_graph_value_rank("missing_id", g) is None


def test_concretize_symbolic_keras_input_and_hydrate_keras_layer_from_archive() -> None:
    """Verify ``concretize_symbolic_keras_input`` and ``hydrate_keras_layer_from_archive`` across all branches."""
    # 1. concretize_symbolic_keras_input preserves strict KERAS_TENSOR_ISO while concretizing dynamic batch dims
    dyn_in = keras.Input(shape=(4, 6), dtype="float32")
    assert isinstance(KERAS_TENSOR_ISO.to_target(dyn_in), Err)

    conc_default = concretize_symbolic_keras_input(dyn_in)
    assert isinstance(conc_default, Ok)
    assert ops.shape(conc_default.value) == (1, 4, 6)

    conc_b3 = concretize_symbolic_keras_input(dyn_in, default_batch_dim=3)
    assert isinstance(conc_b3, Ok)
    assert ops.shape(conc_b3.value) == (3, 4, 6)

    backed_in = KerasTensor(shape=(2, 2), dtype="float32", data=ops.ones((2, 2)))
    conc_backed = concretize_symbolic_keras_input(backed_in)
    assert isinstance(conc_backed, Ok) and ops.shape(conc_backed.value) == (2, 2)

    assert isinstance(concretize_symbolic_keras_input(dyn_in, default_batch_dim=0), Err)
    assert isinstance(concretize_symbolic_keras_input(KerasTensor(shape=None)), Err)
    neg_kt = KerasTensor(shape=(2,), dtype="float32")
    neg_kt.shape = (-2, 4)
    assert isinstance(concretize_symbolic_keras_input(neg_kt), Err)

    # 2. hydrate_keras_layer_from_archive (unbuilt error, slot/key/shape errors, transpose & OIHW->HWIO permute)
    unbuilt_dense = layers.Dense(2)
    empty_arch = FrozenTensorArchive.from_dict({})
    assert isinstance(hydrate_keras_layer_from_archive(unbuilt_dense, empty_arch, {}), Err)

    model = _HydrationCompositeModel()
    sample_img = as_eager_tensor(ops.ones((1, 3, 3, 1), dtype="float32"))
    _ = model(sample_img)

    # Conv2D kernel HWIO is (2, 2, 1, 2) -> OIHW in archive is (2, 1, 2, 2) (8 floats)
    # BN gamma/beta/mean/var are (2,) each
    # Dense kernel in Keras is (8, 2) -> transposed (out, in) in archive is (2, 8) (16 floats)
    # Dense bias is (2,), extra_w is (2,)
    archive = build_seeded_tensor_archive(
        {
            "conv_w_oihw": (2, 1, 2, 2),
            "conv_b": (2,),
            "bn_g": (2,),
            "bn_b": (2,),
            "bn_m": (2,),
            "bn_v": (2,),
            "fc_w_oi": (2, 8),
            "fc_b": (2,),
            "extra_w": (2,),
            "wrong_len": (5,),
        },
        seed=99,
        scale=0.3,
    )
    # Positive variance for BatchNorm stability
    arch_dict = archive.to_dict()
    arch_dict["bn_v"] = (1.0, 1.0)
    archive = FrozenTensorArchive.from_dict(arch_dict)

    hydrated_res = hydrate_keras_layer_from_archive(
        model,
        archive,
        {
            "stem.conv.kernel": "conv_w_oihw",
            "stem.conv.bias": "conv_b",
            "bn.gamma": "bn_g",
            "bn.beta": "bn_b",
            "bn.moving_mean": "bn_m",
            "bn.moving_variance": "bn_v",
            "tail.0.kernel": "fc_w_oi",
            "tail.layers.0.bias": "fc_b",
            "extra_pair.0": "extra_w",
        },
        transpose_linear=("tail.0.kernel",),
        permute_conv_oihw_to_hwio=("stem.conv.kernel",),
    )
    assert isinstance(hydrated_res, Ok)
    hydrated_model = hydrated_res.value
    assert hydrated_model is not model
    out_hydrated = as_eager_tensor(hydrated_model(sample_img))
    assert ops.shape(out_hydrated) == (1, 2)
    assert all(math.isfinite(v) for v in extract_tensor_floats(out_hydrated))

    # Failure branches: unknown slot, missing archive key, wrong element count, and scalar 0-D weight
    assert isinstance(
        hydrate_keras_layer_from_archive(model, archive, {"nonexistent.slot": "conv_b"}),
        Err,
    )
    assert isinstance(
        hydrate_keras_layer_from_archive(model, archive, {"bn.gamma": "missing_archive_key"}),
        Err,
    )
    assert isinstance(
        hydrate_keras_layer_from_archive(model, archive, {"bn.gamma": "wrong_len"}),
        Err,
    )

    att_scalar = layers.AdditiveAttention(use_scale=True)
    _ = att_scalar([ops.ones((1, 2, 3)), ops.ones((1, 2, 3))])
    scalar_arch = FrozenTensorArchive.from_dict({"sc": (2.5,)})
    att_hyd = hydrate_keras_layer_from_archive(att_scalar, scalar_arch, {"scale": "sc"})
    assert isinstance(att_hyd, Ok)
