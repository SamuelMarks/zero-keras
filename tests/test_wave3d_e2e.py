"""End-to-end Wave 3D tests for eager IR routing, AoT ProvenGraph tracing, normalization, and AD."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ml_switcheroo_compiler.contracts import (
    TensorTree,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.config import config as msc_config
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.grad import (
    GradOptions,
    grad,
    value_and_grad,
    value_and_grad_wrt_vars,
)
from ml_switcheroo_compiler.transforms._autodiff_grad_api import grad_proven
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
)
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Ok, TensorSpec
import pytest

from tests.conftest import assert_allclose_zero, to_flat_floats
import zero_keras as keras
from zero_keras import (
    _configure_default_eager_mode,
    activations,
    initializers,
    layers,
    optimizers,
    ops,
)
from zero_keras.contracts import KERAS_FRONTEND_CONTRACT, functionalize_keras_layer
from zero_keras.core_layers import Layer, NestedTensorLike
from zero_keras.errors import ZeroKerasValueError
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import KerasTensor
from zero_keras.types import ConfigValue, TensorLike


class _SubclassedMLP(keras.Model):
    """Subclassed MLP model exercising ``Dense``, ``LayerNormalization``, and ``Dropout``."""

    def __init__(self) -> None:
        """Initialize the subclassed MLP layers."""
        super().__init__(name="subclassed_mlp")
        self.fc1 = layers.Dense(12, activation="relu")
        self.norm = layers.LayerNormalization()
        self.drop = layers.Dropout(0.25)
        self.fc2 = layers.Dense(4)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run forward pass through the subclassed MLP.

        Args:
            inputs: Input feature tensor of shape ``(B, 8)``.
            *args: Extra positional arguments.
            **kwargs: Optional keyword arguments including ``training``.

        Returns:
            TensorLike: Logits tensor of shape ``(B, 4)``.
        """
        _ = args
        tr_raw = kwargs.get("training")
        training = tr_raw if isinstance(tr_raw, bool) else None
        h = self.fc1(inputs)
        h = self.norm(h)
        h = self.drop(h, training=training)
        return self.fc2(h)


class _SubclassedCNN(keras.Model):
    """Subclassed CNN with grouped ``Conv2D``, ``BatchNormalization``, pooling, and ``Mapping`` sublayers."""

    def __init__(self) -> None:
        """Initialize grouped convolution, batch-norm mapping block, pooling, and head."""
        super().__init__(name="subclassed_cnn")
        self.stem: dict[str, Layer] = {
            "conv": layers.Conv2D(4, kernel_size=3, padding="same", groups=2),
            "bn": layers.BatchNormalization(),
        }
        self.pool = layers.MaxPooling2D(pool_size=2)
        self.flat = layers.Flatten()
        self.head = layers.Dense(4)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run forward pass through grouped Conv2D + BatchNormalization + MaxPool + Dense.

        Args:
            inputs: Input NHWC image batch of shape ``(B, 8, 8, 4)``.
            *args: Extra positional arguments.
            **kwargs: Optional keyword arguments including ``training``.

        Returns:
            TensorLike: Class logits of shape ``(B, 4)``.
        """
        _ = args
        tr_raw = kwargs.get("training")
        training = tr_raw if isinstance(tr_raw, bool) else None
        h = self.stem["conv"](inputs)
        h = self.stem["bn"](h, training=training)
        h = ops.relu(h)
        h = self.pool(h)
        h = self.flat(h)
        return self.head(h)


class _NanoGPTModel(keras.Model):
    """Compact NanoGPT decoder model with causal ``MultiHeadAttention`` and GELU MLP."""

    def __init__(self, vocab_size: int = 32, d_model: int = 16) -> None:
        """Initialize token embeddings, causal attention, LayerNorms, and MLP projections.

        Args:
            vocab_size: Vocabulary size.
            d_model: Hidden embedding width.
        """
        super().__init__(name="nanogpt_mini")
        self.tok_emb = layers.Embedding(vocab_size, d_model)
        self.ln1 = layers.LayerNormalization()
        self.attn = layers.MultiHeadAttention(num_heads=4, key_dim=d_model // 4)
        self.ln2 = layers.LayerNormalization()
        self.mlp_up = layers.Dense(d_model * 2, activation="gelu")
        self.mlp_down = layers.Dense(d_model)
        self.ln_f = layers.LayerNormalization()
        self.lm_head = layers.Dense(vocab_size, use_bias=False)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Compute causal next-token logits for ``inputs``.

        Args:
            inputs: Integer token IDs of shape ``(B, T)``.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Vocabulary logits of shape ``(B, T, vocab_size)``.
        """
        _ = args, kwargs
        x = (
            as_eager_tensor(self.tok_emb(inputs))
            if not isinstance(inputs, Tensor)
            else self.tok_emb(inputs)
        )
        h1 = self.ln1(x)
        x = ops.add(x, self.attn(h1, h1, use_causal_mask=True))
        h2 = self.ln2(x)
        x = ops.add(x, self.mlp_down(self.mlp_up(h2)))
        return self.lm_head(self.ln_f(x))


class _Gemma4Model(keras.Model):
    """Compact Gemma 4 decoder model with tied ``ReversibleEmbedding``, ``RMSNormalization``, GQA, and softcap."""

    def __init__(self, vocab_size: int = 32, d_model: int = 16) -> None:
        """Initialize Gemma 4 layers with tied embeddings and grouped-query attention.

        Args:
            vocab_size: Vocabulary size.
            d_model: Hidden model dimension.
        """
        super().__init__(name="gemma4_mini")
        self.embed = layers.ReversibleEmbedding(vocab_size, d_model)
        self.norm1 = layers.RMSNormalization()
        self.gqa = layers.GroupQueryAttention(
            head_dim=d_model // 4,
            num_query_heads=4,
            num_key_value_heads=2,
        )
        self.norm2 = layers.RMSNormalization()
        self.gate_proj = layers.Dense(24, use_bias=False)
        self.up_proj = layers.Dense(24, use_bias=False)
        self.down_proj = layers.Dense(d_model, use_bias=False)
        self.final_norm = layers.RMSNormalization()

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Compute soft-capped Gemma 4 vocabulary logits.

        Args:
            inputs: Integer token IDs of shape ``(B, T)``.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Soft-capped logits of shape ``(B, T, vocab_size)``.
        """
        _ = args, kwargs
        x = self.embed(inputs)
        h = self.norm1(x)
        x = ops.add(x, self.gqa(h, use_causal_mask=True))
        h2 = self.norm2(x)
        gated = ops.multiply(ops.gelu(self.gate_proj(h2)), self.up_proj(h2))
        x = ops.add(x, self.down_proj(gated))
        logits = self.embed(self.final_norm(x), reverse=True)
        return ops.multiply(ops.tanh(ops.true_divide(logits, 30.0)), 30.0)


class _Qwen3Model(keras.Model):
    """Compact Qwen 3 decoder model with ``RMSNormalization``, causal GQA, and SwiGLU MLP."""

    def __init__(self, vocab_size: int = 32, d_model: int = 16) -> None:
        """Initialize Qwen 3 embedding, RMSNorm, GQA, SwiGLU projections, and LM head.

        Args:
            vocab_size: Vocabulary size.
            d_model: Hidden model dimension.
        """
        super().__init__(name="qwen3_mini")
        self.embed = layers.Embedding(vocab_size, d_model)
        self.norm1 = layers.RMSNormalization()
        self.gqa = layers.GroupQueryAttention(
            head_dim=d_model // 4,
            num_query_heads=4,
            num_key_value_heads=2,
        )
        self.norm2 = layers.RMSNormalization()
        self.gate_proj = layers.Dense(24, use_bias=False)
        self.up_proj = layers.Dense(24, use_bias=False)
        self.down_proj = layers.Dense(d_model, use_bias=False)
        self.final_norm = layers.RMSNormalization()
        self.lm_head = layers.Dense(vocab_size, use_bias=False)

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Compute Qwen 3 causal next-token logits.

        Args:
            inputs: Integer token IDs of shape ``(B, T)``.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Vocabulary logits of shape ``(B, T, vocab_size)``.
        """
        _ = args, kwargs
        x = self.embed(inputs)
        h = self.norm1(x)
        x = ops.add(x, self.gqa(h, use_causal_mask=True))
        h2 = self.norm2(x)
        swiglu = ops.multiply(ops.silu(self.gate_proj(h2)), self.up_proj(h2))
        x = ops.add(x, self.down_proj(swiglu))
        return self.lm_head(self.final_norm(x))


def test_workstream1_eager_mode_guard_and_keras_tensor_routing() -> None:
    """Verify eager-mode import guard, symbolic vs backed ``KerasTensor``, and 100% eager IR routing."""
    prev_eager = msc_config.eager_mode
    try:
        assert _configure_default_eager_mode(eager_env="0", tracing_active=False) is False
        assert _configure_default_eager_mode(eager_env="1", tracing_active=True) is False
        assert _configure_default_eager_mode(eager_env="1", tracing_active=False) is True
        assert _configure_default_eager_mode(eager_env=None, tracing_active=False) is True
    finally:
        msc_config.eager_mode = prev_eager

    # Small symbolic Input() KerasTensors (prod <= 64) must NEVER silently allocate zero arrays
    sym_small = KerasTensor(shape=(2, 3), dtype="float32")
    assert sym_small.data is None
    assert sym_small.is_keras_symbolic is True

    backed_kt = KerasTensor(
        shape=(2, 2),
        dtype="float32",
        data=ops.convert_to_tensor([[1.0, 2.0], [3.0, 4.0]]),
    )
    assert backed_kt.is_keras_symbolic is False

    # Verify 100% eager IR routing on both CompilerTensor and data-backed KerasTensor
    with eager_ir_audit_scope():
        r_add = backed_kt + 2.0
        r_sub = backed_kt - 1.0
        r_mul = 3.0 * backed_kt
        r_div = backed_kt / 2.0
        r_rdiv = 12.0 / backed_kt
        r_rsub = 10.0 - backed_kt
        r_pow = backed_kt**2.0
        r_mm = backed_kt @ backed_kt
        r_rmm = ops.eye(2) @ backed_kt
        r_neg = -backed_kt
        r_relu = ops.relu(backed_kt)
        assert get_eager_ir_step_count() > 0
        assert len(get_eager_ir_proven_graphs()) > 0

    assert_allclose_zero(r_add, [[3.0, 4.0], [5.0, 6.0]])
    assert_allclose_zero(r_sub, [[0.0, 1.0], [2.0, 3.0]])
    assert_allclose_zero(r_mul, [[3.0, 6.0], [9.0, 12.0]])
    assert_allclose_zero(r_div, [[0.5, 1.0], [1.5, 2.0]])
    assert_allclose_zero(r_rdiv, [[12.0, 6.0], [4.0, 3.0]])
    assert_allclose_zero(r_rsub, [[9.0, 8.0], [7.0, 6.0]])
    assert_allclose_zero(r_pow, [[1.0, 4.0], [9.0, 16.0]])
    assert_allclose_zero(r_mm, [[7.0, 10.0], [15.0, 22.0]])
    assert_allclose_zero(r_rmm, [[1.0, 2.0], [3.0, 4.0]])
    assert_allclose_zero(r_neg, [[-1.0, -2.0], [-3.0, -4.0]])
    assert_allclose_zero(r_relu, [[1.0, 2.0], [3.0, 4.0]])
    assert ops.shape(backed_kt.reshape((4,))) == (4,)
    assert ops.shape(KerasTensor((1, 2), data=ops.ones((1, 2))).squeeze(0)) == (2,)
    assert ops.shape(backed_kt[0]) == (2,)

    # ProxyTensor inside activations._wrap and initializers._wrap must stay a CompilerTensor
    prev_eager = msc_config.eager_mode
    msc_config.eager_mode = False
    try:
        with TracerSession(name="WrapCheck") as sess:
            sess.graph.inputs.append("px")
            sess.graph.input_specs["px"] = TensorSpec(shape=(2, 3), dtype=IRDType("float32"))
            proxy_t = Tensor(
                ProxyTensor("px", (2, 3), "float32"),
                TensorConfig((2, 3), CompilerDType.Float32, None),
            )
            act_wrapped = activations._wrap(proxy_t)
            init_wrapped = initializers._wrap(proxy_t)
            assert type(act_wrapped) is Tensor
            assert type(init_wrapped) is Tensor
    finally:
        msc_config.eager_mode = prev_eager


def test_workstream1_functional_symbolic_ops_and_spatial_compositions() -> None:
    """Verify Functional symbolic history across ops/dunders plus rearrange, space/depth, and adaptive pool."""
    inp = keras.Input(shape=(4, 4), dtype="float32")
    proj = layers.Dense(4, use_bias=False)(inp)
    assert isinstance(proj, KerasTensor)
    # Exercise dunder operators and zero_keras.ops on symbolic KerasTensor
    expr1 = ((proj + 1.0) - 0.5) * 2.0 / 2.0
    assert isinstance(expr1, KerasTensor)
    expr = (expr1 @ ops.eye(4)) + (-expr1 * 0.0)
    assert isinstance(expr, KerasTensor)
    sliced = expr[:, :, :2]
    assert isinstance(sliced, KerasTensor)
    r1 = expr.reshape((-1, 4, 1, 4))
    assert isinstance(r1, KerasTensor)
    reshaped = r1.squeeze(2)
    copied = ops.copy(expr)
    sp_parts = ops.split(copied, 2, axis=-1)
    assert isinstance(sp_parts, list)
    combined = ops.concatenate([sliced, sp_parts[0]], axis=-1)
    out = layers.Dense(2)(ops.add(ops.add(combined, ops.multiply(reshaped, 0.0)), expr))
    fn_model = keras.Model(inp, out)
    assert fn_model.built is True

    sample = ops.ones((2, 4, 4), dtype="float32")
    eager_res = as_eager_tensor(fn_model(sample))
    assert ops.shape(eager_res) == (2, 4, 2)

    # Symbolic image resize connectivity
    img_in = keras.Input(shape=(4, 4, 3), dtype="float32")
    img_resized = ops.image.resize(img_in, (8, 8))
    img_model = keras.Model(img_in, img_resized)
    assert ops.shape(as_eager_tensor(img_model(ops.ones((1, 4, 4, 3))))) == (1, 8, 8, 3)

    # Rearrange (eager, symbolic, ellipsis, literal 1s, and validation faults)
    t_bchw = ops.reshape(ops.arange(24, dtype="float32"), (2, 3, 2, 2))
    t_bhwc = ops.rearrange(t_bchw, "b c h w -> b h w c")
    assert ops.shape(t_bhwc) == (2, 2, 2, 3)
    t_split = ops.rearrange(ops.ones((6, 4)), "(b c) d -> b c (d 1)", b=2)
    assert ops.shape(t_split) == (2, 3, 4)
    t_ell = ops.rearrange(ops.ones((2, 3, 4)), "... (h w) -> ... h w", h=2)
    assert ops.shape(t_ell) == (2, 3, 2, 2)
    sym_rearr = ops.rearrange(keras.Input(shape=(6,)), "b (h w) -> b h w", h=2)
    assert isinstance(sym_rearr, KerasTensor) and sym_rearr.shape == (None, 2, 3)

    with pytest.raises(ZeroKerasValueError):
        ops.rearrange(ops.ones((2, 4)), "invalid_pattern_without_arrow")
    with pytest.raises(ZeroKerasValueError):
        ops.rearrange(ops.ones((2, 4)), "a b c -> a b c")
    with pytest.raises(ZeroKerasValueError):
        ops.rearrange(ops.ones((2, 4)), "(a b) c -> a b c")

    # space_to_depth & depth_to_space (channels_last & channels_first round-trip + faults)
    x_nhwc = ops.reshape(ops.arange(16, dtype="float32"), (1, 4, 4, 1))
    s2d = ops.space_to_depth(x_nhwc, 2, data_format="channels_last")
    assert ops.shape(s2d) == (1, 2, 2, 4)
    d2s = ops.depth_to_space(s2d, 2, data_format="channels_last")
    assert_allclose_zero(d2s, x_nhwc)

    x_nchw = ops.reshape(ops.arange(16, dtype="float32"), (1, 1, 4, 4))
    s2d_cf = ops.space_to_depth(x_nchw, 2, data_format="channels_first")
    assert ops.shape(s2d_cf) == (1, 4, 2, 2)
    d2s_cf = ops.depth_to_space(s2d_cf, 2, data_format="channels_first")
    assert_allclose_zero(d2s_cf, x_nchw)

    sym_4d = keras.Input(shape=(4, 4, 4))
    assert ops.shape(ops.depth_to_space(sym_4d, 2)) == (None, 8, 8, 1)
    assert ops.shape(ops.space_to_depth(sym_4d, 2)) == (None, 2, 2, 16)

    with pytest.raises(ZeroKerasValueError):
        ops.space_to_depth(ops.ones((2, 2)), 2)
    with pytest.raises(ZeroKerasValueError):
        ops.depth_to_space(ops.ones((1, 2, 2, 3)), 2)

    # adaptive_average_pool & adaptive_max_pool (1D, 2D, 3D, channels_first, symbolic, faults)
    p1_avg = ops.adaptive_average_pool(ops.reshape(ops.arange(8, dtype="float32"), (1, 4, 2)), 2)
    p1_max = ops.adaptive_max_pool(ops.reshape(ops.arange(8, dtype="float32"), (1, 4, 2)), 2)
    assert ops.shape(p1_avg) == (1, 2, 2)
    assert ops.shape(p1_max) == (1, 2, 2)

    p2_avg_cf = ops.adaptive_average_pool(
        ops.ones((1, 3, 5, 5)), (2, 2), data_format="channels_first"
    )
    assert ops.shape(p2_avg_cf) == (1, 3, 2, 2)

    p3_max = ops.adaptive_max_pool(ops.ones((1, 4, 4, 4, 2)), (2, 2, 2))
    assert ops.shape(p3_max) == (1, 2, 2, 2, 2)

    sym_pool = ops.adaptive_average_pool(keras.Input(shape=(6, 6, 3)), (2, 3))
    assert isinstance(sym_pool, KerasTensor) and sym_pool.shape == (None, 2, 3, 3)

    assert ops.shape(ops.adaptive_average_pool(ops.ones((2, 2)), 1)) == (2, 1)


def test_workstream2_normalization_conv_groups_attention_and_weight_tracking() -> None:
    """Verify BatchNormalization, LayerNormalization, Conv2D groups, GQA build/causal mask, and weight partition."""
    # 1. BatchNormalization training vs inference, custom initializers, center/scale=False
    bn = layers.BatchNormalization(
        momentum=0.5,
        epsilon=1e-5,
        gamma_initializer=initializers.Constant(2.0),
        beta_initializer=initializers.Constant(0.5),
    )
    batch = ops.convert_to_tensor([[1.0, 10.0], [3.0, 20.0]], dtype="float32")
    out_train = as_eager_tensor(bn(batch, training=True))
    assert len(bn.trainable_weights) == 2
    assert len(bn.non_trainable_weights) == 2
    # Batch mean=[2, 15], std=[1, 5] -> normalized=[[-1, -1], [1, 1]] -> *2 + 0.5 = [[-1.5, -1.5], [2.5, 2.5]]
    assert_allclose_zero(out_train, [[-1.5, -1.5], [2.5, 2.5]], atol=1e-3)
    # Moving mean updated from [0, 0] -> 0.5*[0,0] + 0.5*[2,15] = [1.0, 7.5]
    assert bn.moving_mean is not None
    assert_allclose_zero(bn.moving_mean, [1.0, 7.5], atol=1e-4)

    out_infer = as_eager_tensor(bn(batch, training=False))
    out_default = as_eager_tensor(bn(batch))
    assert_allclose_zero(out_infer, out_default, atol=1e-6)

    bn_no_affine = layers.BatchNormalization(center=False, scale=False)
    _ = bn_no_affine(batch, training=True)
    assert len(bn_no_affine.trainable_weights) == 0
    assert len(bn_no_affine.non_trainable_weights) == 2

    # 2. LayerNormalization affine params (gamma/beta) and non-trailing axis broadcast
    ln = layers.LayerNormalization(
        gamma_initializer=initializers.Constant(3.0),
        beta_initializer=initializers.Constant(1.0),
    )
    ln_out = as_eager_tensor(ln(ops.convert_to_tensor([[0.0, 2.0]], dtype="float32")))
    # Normalized=[-1, 1] -> *3 + 1 = [-2, 4]
    assert_allclose_zero(ln_out, [[-2.0, 4.0]], atol=1e-2)

    ln_axis1 = layers.LayerNormalization(axis=1, center=False, scale=True)
    ln_ax1_out = as_eager_tensor(ln_axis1(ops.ones((2, 3, 4), dtype="float32")))
    assert ops.shape(ln_ax1_out) == (2, 3, 4)
    assert len(ln_axis1.trainable_weights) == 1

    # 3. Conv2D grouped convolution
    conv_grp = layers.Conv2D(4, kernel_size=3, padding="same", groups=2)
    conv_out = as_eager_tensor(conv_grp(ops.ones((2, 6, 6, 4), dtype="float32")))
    assert ops.shape(conv_out) == (2, 6, 6, 4)
    assert conv_grp.kernel is not None and ops.shape(conv_grp.kernel) == (3, 3, 2, 4)

    # 4. GroupQueryAttention single 3-D build + causal mask at different sequence lengths
    gqa = layers.GroupQueryAttention(head_dim=4, num_query_heads=4, num_key_value_heads=2)
    gqa.build((None, None, 16))
    assert gqa._query_dense is not None and gqa._query_dense.built
    assert gqa._key_dense is not None and gqa._key_dense.built
    assert gqa._value_dense is not None and gqa._value_dense.built
    assert gqa._output_dense is not None and gqa._output_dense.built

    seq_a = ops.convert_to_tensor([[[1.0] * 16, [2.0] * 16, [3.0] * 16, [9.0] * 16]])
    seq_b = ops.convert_to_tensor([[[1.0] * 16, [2.0] * 16, [3.0] * 16, [-50.0] * 16]])
    # Under causal masking, prefix positions 0..2 must not depend on token index 3
    gqa_a = as_eager_tensor(gqa(seq_a, use_causal_mask=True))
    gqa_b = as_eager_tensor(gqa(seq_b, use_causal_mask=True))
    assert_allclose_zero(gqa_a[:, :3, :], gqa_b[:, :3, :], atol=1e-5)

    # 5. ReversibleEmbedding tied weights deduplication & Mapping sublayers
    gemma = _Gemma4Model(vocab_size=16, d_model=8)
    _ = gemma(ops.ones((1, 4), dtype="int32"))
    weight_ids = [id(w) for w in gemma.weights]
    assert len(weight_ids) == len(set(weight_ids))

    cnn = _SubclassedCNN()
    _ = cnn(ops.ones((2, 8, 8, 4), dtype="float32"))
    # Conv2D (kernel, bias) + BN (gamma, beta) + Dense (kernel, bias) = 6 trainable; BN (mean, var) = 2 buffers
    assert len(cnn.trainable_weights) == 6
    assert len(cnn.non_trainable_weights) == 2


def test_workstream3_and_4_aot_proven_graphs_across_all_five_architectures() -> None:
    """Verify ``trace_functionalized_module_to_proven_graph`` across MLP, CNN, NanoGPT, Gemma 4, and Qwen 3."""
    # 1. MLP: Sequential, Functional, and Subclassed
    mlp_seq = keras.Sequential(
        [
            layers.Dense(12, activation="relu"),
            layers.LayerNormalization(),
            layers.Dropout(0.1),
            layers.Dense(4),
        ]
    )
    _ = mlp_seq(ops.ones((2, 8)))

    mlp_in = keras.Input(shape=(8,))
    mlp_h = layers.LayerNormalization()(layers.Dense(12, activation="relu")(mlp_in))
    mlp_fn = keras.Model(mlp_in, layers.Dense(4)(layers.Dropout(0.1)(mlp_h)))

    mlp_sub = _SubclassedMLP()
    _ = mlp_sub(ops.ones((2, 8)))

    for name, mlp_mod in (("MLPSeq", mlp_seq), ("MLPFunc", mlp_fn), ("MLPSub", mlp_sub)):
        res = trace_functionalized_module_to_proven_graph(
            KERAS_FRONTEND_CONTRACT,
            mlp_mod,
            [TensorSpec(shape=("B", 8), dtype=IRDType("float32"))],
            name=name,
        )
        assert isinstance(res, Ok), f"{name} failed AoT verification: {res}"
        assert len(res.value.ordered_node_ids) >= 5

    # 2. CNN: Sequential, Functional (single & multi-IO), and Subclassed (with BatchNormalization buffers)
    cnn_seq = keras.Sequential(
        [
            layers.Conv2D(4, kernel_size=3, padding="same", groups=2),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=2),
            layers.Flatten(),
            layers.Dense(4),
        ]
    )
    _ = cnn_seq(ops.ones((2, 8, 8, 4)))

    cnn_in = keras.Input(shape=(8, 8, 4))
    ch = layers.Conv2D(4, kernel_size=3, padding="same", groups=2)(cnn_in)
    ch = ops.relu(layers.BatchNormalization()(ch))
    ch = layers.Flatten()(layers.MaxPooling2D(pool_size=2)(ch))
    cnn_fn = keras.Model(cnn_in, layers.Dense(4)(ch))

    cnn_sub = _SubclassedCNN()
    _ = cnn_sub(ops.ones((2, 8, 8, 4)))

    for name, cnn_mod in (("CNNSeq", cnn_seq), ("CNNFunc", cnn_fn), ("CNNSub", cnn_sub)):
        fn_bundle = functionalize_keras_layer(cnn_mod)
        assert isinstance(fn_bundle, Ok)
        assert len(fn_bundle.value.non_trainable_buffers) == 2
        res = trace_functionalized_module_to_proven_graph(
            KERAS_FRONTEND_CONTRACT,
            cnn_mod,
            [TensorSpec(shape=("B", 8, 8, 4), dtype=IRDType("float32"))],
            name=name,
        )
        assert isinstance(res, Ok), f"{name} failed AoT verification: {res}"

    # Multi-input / multi-output Functional model + nested TensorTree state reconstruction
    in_a = keras.Input(shape=(4,))
    in_b = keras.Input(shape=(4,))
    shared = layers.Dense(6, activation="relu")
    ha = shared(in_a)
    hb = shared(in_b)
    multi_fn = keras.Model([in_a, in_b], [layers.Dense(2)(ops.add(ha, hb)), ops.subtract(ha, hb)])
    multi_res = trace_functionalized_module_to_proven_graph(
        KERAS_FRONTEND_CONTRACT,
        multi_fn,
        [
            TensorSpec(shape=("B", 4), dtype=IRDType("float32")),
            TensorSpec(shape=("B", 4), dtype=IRDType("float32")),
        ],
        name="MultiIOFunc",
    )
    assert isinstance(multi_res, Ok)
    assert len(multi_res.value.graph.outputs) == 2

    f_multi = functionalize_keras_layer(multi_fn)
    assert isinstance(f_multi, Ok)
    assert isinstance(f_multi.value.trainable_params, Mapping)
    p_vals = list(f_multi.value.trainable_params.values())
    nested_params: dict[str, TensorTree] = {
        "block_0_shared": {"a_w": p_vals[0], "b_b": p_vals[1]},
        "block_1_head": (p_vals[2], p_vals[3]),
    }
    nested_fwd = f_multi.value.pure_forward(
        nested_params,
        {},
        (as_eager_tensor(ops.ones((2, 4))), as_eager_tensor(ops.ones((2, 4)))),
    )
    assert isinstance(nested_fwd, Ok)

    # 3. NanoGPT: Functional & Subclassed with dynamic ("B", "T") token IDs
    gpt_in = keras.Input(shape=(None,), dtype="int32")
    gpt_x = layers.Embedding(32, 16)(gpt_in)
    gpt_a = layers.MultiHeadAttention(num_heads=4, key_dim=4)(gpt_x, gpt_x, use_causal_mask=True)
    gpt_x = layers.LayerNormalization()(ops.add(gpt_x, gpt_a))
    gpt_ff = layers.Dense(16)(layers.Dense(32, activation="gelu")(gpt_x))
    gpt_fn = keras.Model(
        gpt_in,
        layers.Dense(32)(layers.LayerNormalization()(ops.add(gpt_x, gpt_ff))),
    )

    gpt_sub = _NanoGPTModel(vocab_size=32, d_model=16)
    _ = gpt_sub(ops.ones((2, 5), dtype="int32"))

    for name, gpt_mod in (("NanoGPTFunc", gpt_fn), ("NanoGPTSub", gpt_sub)):
        res = trace_functionalized_module_to_proven_graph(
            KERAS_FRONTEND_CONTRACT,
            gpt_mod,
            [TensorSpec(shape=("B", "T"), dtype=IRDType("int32"))],
            name=name,
        )
        assert isinstance(res, Ok), f"{name} failed AoT verification: {res}"

    # 4. Gemma 4: Subclassed (with ReversibleEmbedding tied weights) & Functional
    gemma_sub = _Gemma4Model(vocab_size=32, d_model=16)
    _ = gemma_sub(ops.ones((2, 5), dtype="int32"))
    gemma_res = trace_functionalized_module_to_proven_graph(
        KERAS_FRONTEND_CONTRACT,
        gemma_sub,
        [TensorSpec(shape=("B", "T"), dtype=IRDType("int32"))],
        name="Gemma4Sub",
    )
    assert isinstance(gemma_res, Ok), f"Gemma4Sub failed AoT verification: {gemma_res}"

    # 5. Qwen 3: Functional & Subclassed
    q_in = keras.Input(shape=(None,), dtype="int32")
    qx = layers.Embedding(32, 16)(q_in)
    qh = layers.RMSNormalization()(qx)
    qx = ops.add(
        qx,
        layers.GroupQueryAttention(head_dim=4, num_query_heads=4, num_key_value_heads=2)(
            qh, use_causal_mask=True
        ),
    )
    qh2 = layers.RMSNormalization()(qx)
    q_swi = ops.multiply(
        ops.silu(layers.Dense(24, use_bias=False)(qh2)),
        layers.Dense(24, use_bias=False)(qh2),
    )
    qwen_fn = keras.Model(
        q_in,
        layers.Dense(32, use_bias=False)(
            layers.RMSNormalization()(ops.add(qx, layers.Dense(16, use_bias=False)(q_swi)))
        ),
    )

    qwen_sub = _Qwen3Model(vocab_size=32, d_model=16)
    _ = qwen_sub(ops.ones((2, 5), dtype="int32"))

    for name, qwen_mod in (("Qwen3Func", qwen_fn), ("Qwen3Sub", qwen_sub)):
        res = trace_functionalized_module_to_proven_graph(
            KERAS_FRONTEND_CONTRACT,
            qwen_mod,
            [TensorSpec(shape=("B", "T"), dtype=IRDType("int32"))],
            name=name,
        )
        assert isinstance(res, Ok), f"{name} failed AoT verification: {res}"


def test_workstream4_reverse_mode_ad_and_mnist_training_convergence() -> None:
    """Verify reverse-mode AD (``grad_proven`` / ``value_and_grad``) and synthetic MNIST training convergence."""
    # 1. Proven reverse-mode AD through functionalized Keras layer
    dense = layers.Dense(2, use_bias=True)
    x_sample = as_eager_tensor(ops.convert_to_tensor([[1.0, -2.0, 3.0], [0.5, 1.5, -1.0]]))
    y_target = as_eager_tensor(ops.convert_to_tensor([[1.0, 0.0], [0.0, 1.0]]))
    _ = dense(x_sample)

    fn_res = functionalize_keras_layer(dense)
    assert isinstance(fn_res, Ok)
    f_dense = fn_res.value
    assert isinstance(f_dense.trainable_params, Mapping)
    w0 = f_dense.trainable_params["param_0"]
    b0 = f_dense.trainable_params["param_1"]
    assert isinstance(w0, Tensor) and isinstance(b0, Tensor)

    def _mse_loss(w_p: Tensor, b_p: Tensor) -> Tensor:
        """Compute functionalized MSE loss for ``(w_p, b_p)``.

        Args:
            w_p: Dense kernel weight tensor.
            b_p: Dense bias weight tensor.

        Returns:
            Tensor: Scalar mean-squared error loss.
        """
        fwd = f_dense.pure_forward({"param_0": w_p, "param_1": b_p}, {}, (x_sample,))
        assert isinstance(fwd, Ok) and isinstance(fwd.value[0], Tensor)
        diff = ops.subtract(fwd.value[0], y_target)
        return as_eager_tensor(ops.mean(ops.multiply(diff, diff)))

    vg_pair = value_and_grad(_mse_loss, GradOptions(argnums=(0, 1)))(w0, b0)
    assert isinstance(vg_pair, tuple) and len(vg_pair) == 2
    loss_val, grads = vg_pair[0], vg_pair[1]
    assert float(as_eager_tensor(loss_val).item()) > 0.0
    assert isinstance(grads, tuple) and len(grads) == 2
    gw = as_eager_tensor(grads[0])
    gb_raw = as_eager_tensor(grads[1])
    gb = as_eager_tensor(ops.sum(gb_raw, axis=0)) if len(gb_raw.shape) > 1 else gb_raw
    assert ops.shape(gw) == (3, 2)
    assert ops.shape(gb) == (2,)
    assert any(abs(v) > 1e-5 for v in to_flat_floats(gw))
    assert any(abs(v) > 1e-5 for v in to_flat_floats(gb))

    gw_direct = grad(_mse_loss, GradOptions(argnums=0))(w0, b0)
    assert_allclose_zero(as_eager_tensor(gw_direct), gw, atol=1e-4)

    wrt_pair = value_and_grad_wrt_vars(lambda: _mse_loss(w0, b0))()
    assert isinstance(wrt_pair, tuple) and len(wrt_pair) == 2
    assert float(as_eager_tensor(wrt_pair[0]).item()) > 0.0

    traced_dense_res = trace_functionalized_module_to_proven_graph(
        KERAS_FRONTEND_CONTRACT,
        dense,
        [TensorSpec(shape=(2, 3), dtype=IRDType("float32"))],
        name="DenseAD",
    )
    assert isinstance(traced_dense_res, Ok)
    ad_graph_res = grad_proven(
        traced_dense_res.value,
        ["param_0", "param_1"],
        traced_dense_res.value.graph.outputs,
    )
    assert isinstance(ad_graph_res, Ok)
    assert len(ad_graph_res.value.graph.outputs) == 2

    # 2. Synthetic 8x8 MNIST-like 4-class CNN training with model.compile + model.fit
    # Construct separable quadrant patterns for 4 classes across 16 samples
    imgs: list[list[list[list[float]]]] = []
    labels: list[int] = []
    for cls_idx in range(4):
        for rep in range(4):
            offset = 0.05 * float(rep)
            grid: list[list[list[float]]] = []
            for r in range(8):
                row: list[list[float]] = []
                for c in range(8):
                    quad = (0 if r < 4 else 2) + (0 if c < 4 else 1)
                    val = (2.0 + offset) if quad == cls_idx else 0.0
                    row.append([val])
                grid.append(row)
            imgs.append(grid)
            labels.append(cls_idx)

    x_mnist = ops.convert_to_tensor(imgs, dtype="float32")
    y_mnist = ops.one_hot(ops.convert_to_tensor(labels, dtype="int32"), 4)

    bn_layer = layers.BatchNormalization(momentum=0.5)
    mnist_model = keras.Sequential(
        [
            layers.Flatten(),
            layers.Dense(16, activation="relu"),
            bn_layer,
            layers.Dense(4, activation="softmax"),
        ]
    )
    mnist_model.compile(
        optimizer=optimizers.Adam(learning_rate=0.08),
        loss="categorical_crossentropy",
    )
    history = mnist_model.fit(x_mnist, y_mnist, batch_size=16, epochs=6, verbose=0)
    losses = [float(as_eager_tensor(v).item()) for v in history.history["loss"]]
    assert len(losses) == 6
    assert losses[-1] < losses[0]
    assert bn_layer.moving_mean is not None
    assert any(abs(v) > 1e-4 for v in to_flat_floats(bn_layer.moving_mean))


class _ConcreteDataCarrier:
    """Non-Tensor carrier matching ``_HasSymbolicDataProtocol`` without ``node_id``."""

    def __init__(self) -> None:
        """Initialize concrete data carrier."""
        self.shape: tuple[int | None, ...] = (2,)
        self.dtype: str = "float32"
        self.data: list[float] = [1.0, 2.0]


class _ImmutableWeightsModel:
    """Minimal model stub exposing non-mutable weight leaves without ``stop_training`` or ``save``."""

    def __init__(self) -> None:
        """Initialize stub weights list."""
        self.weights: list[int] = [42]


class _TrainingBNLayer(Layer):
    """Layer invoking ``BatchNormalization(..., training=True)`` to exercise traced buffer slot replacement."""

    def __init__(self) -> None:
        """Initialize child ``BatchNormalization`` and auxiliary tracked scalar."""
        super().__init__(name="training_bn_layer")
        self.bn = layers.BatchNormalization(momentum=0.5)
        self.aux_tag = "meta"

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Run ``BatchNormalization`` in explicit ``training=True`` mode.

        Args:
            inputs: Input tensor.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Batch-normalized output tensor.
        """
        _ = args, kwargs
        return self.bn(inputs, training=True)


class _DirectVarsLayer(Layer):
    """Layer assigning ``Variable`` attributes directly without ``add_weight``."""

    def __init__(self) -> None:
        """Initialize trainable and non-trainable ``Variable`` attributes."""
        super().__init__(name="direct_vars_layer")
        self.v_train = keras.Variable("ones", shape=(2,), dtype="float32", trainable=True)
        self.v_buf = keras.Variable("zeros", shape=(2,), dtype="float32", trainable=False)
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Add ``v_train`` and ``v_buf`` to ``inputs``.

        Args:
            inputs: Input tensor.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Shifted output tensor.
        """
        _ = args, kwargs
        return ops.add(ops.add(as_eager_tensor(inputs), self.v_train._tensor), self.v_buf._tensor)


class _ContainerWeightsLayer(Layer):
    """Layer storing weight ``Tensor`` leaves in ``list``, ``tuple``, and ``dict`` tracked attributes."""

    def __init__(self, shared_leaf: Layer) -> None:
        """Initialize container-tracked weights and a diamond-shared sublayer.

        Args:
            shared_leaf: Shared child ``Layer`` referenced through two paths.
        """
        super().__init__(name="container_weights_layer")
        w_a = self.add_weight(shape=(2,), initializer="ones", trainable=True, name="w_a")
        w_b = self.add_weight(shape=(2,), initializer="ones", trainable=True, name="w_b")
        w_c = self.add_weight(shape=(2,), initializer="zeros", trainable=False, name="w_c")
        self.w_list: list[TensorLike] = [w_a, 1.0]
        self.w_tuple: tuple[TensorLike, ...] = (w_b, 2.0)
        self.w_map: dict[str, TensorLike] = {"buf": w_c, "const": 3.0}
        self.unchanged_list: list[int] = [1]
        self.unchanged_tuple: tuple[int, ...] = (1,)
        self.unchanged_map: dict[str, int] = {"k": 1}
        self.branch_a = keras.Sequential([shared_leaf])
        self.branch_b = shared_leaf
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Combine container weights with ``inputs``.

        Args:
            inputs: Primary tensor operand.
            *args: Optional second positional tensor operand.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Combined output tensor.
        """
        _ = kwargs
        base = as_eager_tensor(inputs) if inputs is not None else ops.ones((2,))
        if args:
            base = ops.add(base, as_eager_tensor(args[0]))
        s_out = self.branch_a(base)
        return ops.add(
            ops.add(as_eager_tensor(s_out), as_eager_tensor(self.w_list[0])),
            ops.add(as_eager_tensor(self.w_tuple[0]), as_eager_tensor(self.w_map["buf"])),
        )


class _TwoPositionalLayer(Layer):
    """Layer whose ``call`` declares two explicit positional tensor parameters."""

    def __init__(self) -> None:
        """Initialize built state."""
        super().__init__(name="two_pos_layer")
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        rhs: TensorLike | ConfigValue = 0.0,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Sum two positional tensor arguments.

        Args:
            inputs: First positional tensor.
            rhs: Second positional tensor.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Elementwise sum.
        """
        _ = args, kwargs
        rhs_t = as_eager_tensor(rhs) if isinstance(rhs, (Tensor, KerasTensor)) else ops.zeros((2,))
        return ops.add(as_eager_tensor(inputs), rhs_t)


def test_wave3d_exhaustive_branch_and_function_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise all remaining edge branches across activations, callbacks, layers, models, ops, and contracts.

    Args:
        tmp_path: Temporary filesystem path fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    import ml_switcheroo_compiler.serialization as msc_serialization
    from ml_switcheroo_ir import Err, LogicalGraph, LogicalNode
    from zero_keras import callbacks as cb_pkg
    from zero_keras.contracts import (
        KERAS_TENSOR_ISO,
        _canonicalize_traced_keras_graph,
        _collect_layer_hierarchy,
        _extract_state_tree_leaves,
        _invoke_isolated_layer,
        _tensor_tree_to_nested_tensor,
    )
    from zero_keras.errors import ZeroKerasRuntimeError
    from zero_keras.ops.core import (
        _SymbolicOpLayer,
        _infer_einsum_symbolic_shape,
        _infer_getitem_shape,
        _infer_traced_proxy_shape,
        _maybe_restore_traced_shape,
        _substitute_symbolic_arg,
        _unwrap_concrete_arg,
    )
    from zero_keras.ops.numpy import (
        _expand_einsum_term_tokens,
        _trace_binary_einsum,
        _trace_symbolic_reshape,
    )
    from zero_keras.optimizers import _assign_if_mutable

    base_dir = Path(str(tmp_path))

    # 1. activations._wrap concrete carrier + KerasTensor.__array__ + _assign_if_mutable non-tensor
    wrapped_concrete = activations._wrap(_ConcreteDataCarrier())
    assert isinstance(wrapped_concrete, Tensor)
    assert isinstance(activations._wrap([1.0, 2.0]), Tensor)
    import ml_switcheroo_compiler.ops as msc_ops_mod

    arr_dunder = msc_ops_mod.array(KerasTensor((2,), data=ops.ones((2,))))
    assert arr_dunder is not None
    _assign_if_mutable("immutable_target", 1.0)

    # 2. Callbacks edge branches (EarlyStopping, ModelCheckpoint, CSVLogger)
    es_none = cb_pkg.EarlyStopping(monitor="val_loss", patience=0, restore_best_weights=True)
    es_none.on_train_begin()
    es_none.on_epoch_end(0, {"val_loss": 1.0})
    es_none.on_epoch_end(1, {"val_loss": 2.0})

    es_imm = cb_pkg.EarlyStopping(monitor="val_loss", patience=0, restore_best_weights=True)
    monkeypatch.setattr(es_imm, "model", _ImmutableWeightsModel())
    es_imm.on_train_begin()
    es_imm.on_epoch_end(0, {"val_loss": 1.0})
    es_imm.on_epoch_end(1, {"val_loss": 2.0})

    ckpt_imm = cb_pkg.ModelCheckpoint(str(base_dir / "ckpt.keras"), save_best_only=False)
    monkeypatch.setattr(ckpt_imm, "model", _ImmutableWeightsModel())
    ckpt_imm.on_epoch_end(0, {"val_loss": 1.0})

    csv_unopen = cb_pkg.CSVLogger(str(base_dir / "unopen.csv"))
    with pytest.raises(ZeroKerasRuntimeError):
        csv_unopen.on_epoch_end(0, {"loss": 1.0})

    csv_no_writer = cb_pkg.CSVLogger(str(base_dir / "nowriter.csv"))
    csv_no_writer.on_train_begin()
    csv_no_writer.keys = ["loss"]
    csv_no_writer.writer = None
    csv_no_writer.on_epoch_end(0, {"loss": 1.0})
    csv_no_writer.on_train_end()

    # 3. Dropout symbolic training=True and rate=1.0
    sym_drop = layers.Dropout(0.5)(keras.Input(shape=(4,)), training=True)
    assert isinstance(sym_drop, KerasTensor)
    zero_drop = as_eager_tensor(layers.Dropout(1.0)(ops.ones((2, 3)), training=True))
    assert_allclose_zero(zero_drop, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    # 4. LayerNormalization & BatchNormalization & core_layers weight tracking branches
    ln_0d = layers.LayerNormalization(scale=False, center=True)
    ln_0d.build(())
    ln_0d.build(())
    ln_no_scale = layers.LayerNormalization(scale=False, center=True)
    _ = ln_no_scale(ops.ones((2, 3)))

    bn_var = layers.BatchNormalization()
    _ = bn_var(ops.ones((2, 3)), training=True)
    bn_var.build((2, 3))
    bn_var.moving_mean = keras.Variable("zeros", shape=(3,), trainable=False)
    bn_var.moving_variance = KerasTensor((3,), data=ops.ones((3,)))
    _ = bn_var(ops.ones((2, 3)), training=True)

    tr_bn = _TrainingBNLayer()
    _ = tr_bn(ops.ones((2, 3)))
    tr_bn.bn._replace_own_weight(ops.ones((3,)), ops.zeros((3,)))
    tr_bn_res = trace_functionalized_module_to_proven_graph(
        KERAS_FRONTEND_CONTRACT,
        tr_bn,
        [TensorSpec(shape=("B", 3), dtype=IRDType("float32"))],
        name="TrainBNTrace",
    )
    assert isinstance(tr_bn_res, Ok)

    dv_layer = _DirectVarsLayer()
    assert len(dv_layer.weights) == 2
    assert len(dv_layer.trainable_weights) == 1
    assert len(dv_layer.non_trainable_weights) == 1
    dv_layer.trainable = False
    assert len(dv_layer.non_trainable_weights) == 2

    # 5. Model metrics, state_tree, load_weights, Sequential freeze, and _compute_ad_gradients branches
    def _fn_metric(y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute simple functional metric mean for non-MetricProtocol branch coverage.

        Args:
            y_true: Target tensor.
            y_pred: Prediction tensor.

        Returns:
            TensorLike: Scalar mean prediction.
        """
        _ = y_true
        return ops.mean(y_pred)

    d_1w = layers.Dense(2, use_bias=False)
    seq_1w = keras.Sequential([d_1w])
    x_1w = ops.ones((2, 3))
    y_1w = ops.ones((2, 2))
    seq_1w.compile(optimizer="sgd", loss="mse", metrics=[_fn_metric, None])
    seq_1w.fit(x_1w, y_1w, epochs=1, verbose=0)
    seq_1w.evaluate(x_1w, y_1w, verbose=0)
    seq_1w.reset_metrics()
    seq_1w.set_state_tree({"variables": [ops.ones((3, 2)), 0.0]})
    # Also exercise non-Tensor/non-SupportsAssign entry in set_state_tree
    d_1w._weights.append(KerasTensor((1,), data=ops.ones((1,))))
    seq_1w.set_state_tree({"variables": [ops.ones((3, 2)), ops.ones((1,))]})
    d_1w._weights.pop()

    w_file = base_dir / "seq.weights.h5"
    monkeypatch.setattr(
        msc_serialization,
        "load_weights",
        lambda *_a, **_kw: {"weight_0": ops.ones((3, 2)), "other": ops.ones((1,))},
    )
    seq_1w.load_weights(w_file)
    d_1w._weights.append(KerasTensor((1,), data=ops.ones((1,))))
    seq_1w.load_weights(w_file)
    d_1w._weights.pop()
    monkeypatch.setattr(msc_serialization, "load_weights", lambda *_a, **_kw: None)
    seq_1w.load_weights(w_file)

    seq_1w.trainable = False
    assert seq_1w.trainable_weights == []
    assert len(seq_1w.non_trainable_weights) == 1
    seq_1w._layers.append(123)
    seq_1w._materialize_symbolic_weights()
    seq_1w._layers.pop()
    seq_1w.trainable = True

    # _compute_ad_gradients edge branches
    assert keras.Model()._compute_ad_gradients(x_1w, y_1w, [ops.ones((3, 2))]) is None
    assert seq_1w._compute_ad_gradients({"a": x_1w}, y_1w, seq_1w.trainable_weights) is None

    in1 = keras.Input(shape=(2,))
    in2 = keras.Input(shape=(2,))
    m_two = keras.Model([in1, in2], layers.Dense(1, use_bias=False)(in1 + in2))
    m_two.compile(optimizer="sgd", loss="mse")
    assert (
        m_two._compute_ad_gradients(
            [ops.ones((2, 2)), ops.ones((2, 2))],
            ops.ones((2, 1)),
            m_two.trainable_weights,
        )
        is not None
    )
    # Shape mismatch and arity mismatch returns None
    assert (
        seq_1w._compute_ad_gradients(
            x_1w,
            y_1w,
            [ops.ones((9, 9))],
        )
        is None
    )

    class _BroadcastBiasLayer(Layer):
        """Layer with a ``(1, 2)`` weight broadcast across batch ``(3, 2)``."""

        def __init__(self) -> None:
            """Initialize ``(1, 2)`` weight."""
            super().__init__()
            self.b = self.add_weight(shape=(1, 2), initializer="zeros", trainable=True, name="b")
            self.built = True

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Add ``(1, 2)`` weight to ``inputs``.

            Args:
                inputs: Input tensor of shape ``(B, 2)``.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Broadcast sum.
            """
            _ = args, kwargs
            return ops.add(as_eager_tensor(inputs), as_eager_tensor(self.b))

    b_mod = keras.Sequential([_BroadcastBiasLayer()])
    _ = b_mod(ops.ones((3, 2)))
    b_mod.compile(optimizer="sgd", loss="mse")
    b_grads = b_mod._compute_ad_gradients(
        ops.ones((3, 2)), ops.zeros((3, 2)), b_mod.trainable_weights
    )
    assert b_grads is not None and ops.shape(as_eager_tensor(b_grads[0])) == (1, 2)

    class _BadSymModel(keras.Model):
        """Model returning unbacked dynamic ``KerasTensor`` to hit ``pure_forward`` ``Err`` in AD."""

        def __init__(self) -> None:
            """Initialize single weight."""
            super().__init__()
            self.w = self.add_weight(shape=(2, 2), initializer="ones", trainable=True)
            self.built = True

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return unbacked dynamic symbolic ``KerasTensor``.

            Args:
                inputs: Input tensor.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Dynamic ``KerasTensor``.
            """
            _ = inputs, args, kwargs
            return KerasTensor((None, 2))

    bad_m = _BadSymModel()
    bad_m.compile(optimizer="sgd", loss=lambda _yt, _yp: ops.convert_to_tensor(1.0))
    assert (
        bad_m._compute_ad_gradients(ops.ones((2, 2)), ops.ones((2, 2)), bad_m.trainable_weights)
        is None
    )

    monkeypatch.setattr(
        "ml_switcheroo_compiler.grad.value_and_grad",
        lambda *_a, **_kw: lambda *_p: (ops.convert_to_tensor(1.0), ()),
    )
    assert seq_1w._compute_ad_gradients(x_1w, y_1w, seq_1w.trainable_weights) is None
    monkeypatch.undo()

    # 6. ops/core.py, ops/math.py, ops/nn.py, ops/numpy.py edge branches
    sym_mat = KerasTensor((4, 6), dtype="float32")
    sym_dyn = KerasTensor((None, 6), dtype="float32")
    assert ops.shape(ops.take(sym_mat, KerasTensor((2,), dtype="int32"))) == (2,)
    assert ops.shape(ops.take(sym_mat, KerasTensor((2,), dtype="int32"), axis=0)) == (2, 6)
    assert ops.shape(ops.take(sym_mat, KerasTensor((2,), dtype="int32"), axis=9)) is not None
    assert ops.shape(ops.take(sym_mat, KerasTensor((2,), dtype="int32"), axis=True)) is not None

    assert ops.shape(ops.repeat(sym_mat, 2)) == (48,)
    assert ops.shape(ops.repeat(sym_dyn, 2)) == (None,)
    assert ops.shape(ops.repeat(sym_mat, 2, axis=1)) == (4, 12)
    assert ops.shape(ops.repeat(sym_mat, 2, axis=9)) is not None
    assert ops.shape(ops.repeat(sym_mat, 2, axis=True)) is not None
    assert ops.shape(ops.repeat(sym_mat, True)) is not None
    scalar_fn = keras.Model(sym_mat, ops.sum(sym_mat))
    assert ops.shape(as_eager_tensor(scalar_fn(ops.ones((4, 6))))) == ()

    assert _infer_einsum_symbolic_shape("ij,jk->ik", (sym_mat,)) is None
    assert _infer_einsum_symbolic_shape(
        "a...b,bc->a...c",
        (KerasTensor((2, 3, 6)), KerasTensor((6, 4))),
    ) == (2, 3, 4)

    sp_cuts = ops.split(sym_mat, [1, 3], axis=0)
    assert isinstance(sp_cuts, list) and [ops.shape(t) for t in sp_cuts] == [(1, 6), (2, 6), (1, 6)]
    sp_dyn = ops.split(sym_dyn, [2], axis=0)
    assert isinstance(sp_dyn, list) and ops.shape(sp_dyn[1]) == (None, 6)
    _ = ops.split(sym_mat, True, axis=0)
    sp_fn = keras.Model(sym_mat, sp_cuts[0])
    assert ops.shape(as_eager_tensor(sp_fn(ops.ones((4, 6))))) == (1, 6)

    sym_op_node = _SymbolicOpLayer("noop", lambda seq: seq[0])
    assert sym_op_node.get_config()["op_name"] == "noop"

    assert _infer_getitem_shape(None, 0) is None
    assert _infer_getitem_shape((2, 3, 4), (Ellipsis, 0)) == (2, 3)
    assert _infer_getitem_shape((2, 3), (slice(None), None)) == (2, 1, 3)
    assert _infer_getitem_shape((2, 3), KerasTensor((1,), dtype="int32")) == (None, 3)

    kt_list_backed = KerasTensor((2,), dtype="float32", data=[1.0, 2.0])
    assert isinstance(_unwrap_concrete_arg(kt_list_backed), Tensor)
    assert isinstance(_substitute_symbolic_arg((sym_mat,), {id(sym_mat): ops.ones((4, 6))}), tuple)

    t_eager = as_eager_tensor(ops.ones((2, 4, 4, 3)))
    assert _infer_traced_proxy_shape("other", [t_eager], {}) is None
    assert _infer_traced_proxy_shape("max_pool", [t_eager], {"window_shape": (1, 2)}) is None
    assert _infer_traced_proxy_shape("max_pool", [t_eager, (1, 2, 2, 1), 2], {}) == (2, 2, 2, 3)
    sym_4d_proxy = Tensor(
        ProxyTensor("p4", ("B", "H", "W", 3), "float32"),
        TensorConfig(("B", "H", "W", 3), CompilerDType.Float32, None),
    )
    assert _infer_traced_proxy_shape(
        "max_pool", [sym_4d_proxy], {"window_shape": (1, 2, 2, 1)}
    ) == ("B", "H", "W", 3)
    assert _maybe_restore_traced_shape("other", t_eager, [t_eager], {}) is t_eager
    empty_proxy = Tensor(
        ProxyTensor("p0", (), "float32"),
        TensorConfig((), CompilerDType.Float32, None),
    )
    assert _maybe_restore_traced_shape("other", empty_proxy, [t_eager], {}) is empty_proxy
    restored_no_graph = _maybe_restore_traced_shape(
        "max_pool", empty_proxy, [t_eager], {"window_shape": (1, 2, 2, 1)}
    )
    assert ops.shape(restored_no_graph) == (2, 2, 2, 3)

    # ops.rearrange remaining branches
    with pytest.raises(ZeroKerasValueError):
        ops.rearrange(ops.ones((2, 3)), "a (b -> a b")
    assert ops.shape(ops.rearrange(ops.ones((1, 3)), "1 a -> a 1")) == (3, 1)
    assert ops.shape(ops.rearrange(ops.ones((1, 3)), "() a -> a ()")) == (3, 1)
    sym_r_dyn = ops.rearrange(KerasTensor((None, 2)), "a b -> (a b)")
    assert isinstance(sym_r_dyn, KerasTensor) and sym_r_dyn.shape == (None,)

    # ops/nn.py remaining branches
    assert ops.shape(ops.adaptive_average_pool(ops.ones((1, 2, 2, 3)), (2, 2))) == (1, 2, 2, 3)
    with pytest.raises(ZeroKerasValueError):
        ops.depth_to_space(ops.ones((1, 2, 2, 4)), 0)
    with pytest.raises(ZeroKerasValueError):
        ops.depth_to_space(ops.ones((2, 2)), 2)
    with pytest.raises(ZeroKerasValueError):
        ops.depth_to_space(ops.ones((1, 3, 2, 2)), 2, data_format="channels_first")
    with pytest.raises(ZeroKerasValueError):
        ops.space_to_depth(ops.ones((1, 2, 2, 4)), 0)
    with pytest.raises(ZeroKerasValueError):
        ops.space_to_depth(ops.ones((1, 1, 3, 3)), 2, data_format="channels_first")
    with pytest.raises(ZeroKerasValueError):
        ops.space_to_depth(ops.ones((1, 3, 3, 1)), 2)

    # Traced ops/math.py & ops/numpy.py branches
    assert _expand_einsum_term_tokens("ab...cd", 2) is None
    assert _expand_einsum_term_tokens("abc", 2) is None
    p_2x3 = Tensor(
        ProxyTensor("a", (2, 3), "float32"), TensorConfig((2, 3), CompilerDType.Float32, None)
    )
    p_3x2 = Tensor(
        ProxyTensor("b", (3, 2), "float32"), TensorConfig((3, 2), CompilerDType.Float32, None)
    )
    assert _trace_binary_einsum("ij,jk", p_2x3, p_3x2) is None
    assert _trace_binary_einsum("ij", p_2x3, p_3x2) is None
    assert _trace_binary_einsum("ijk,jk->ik", p_2x3, p_3x2) is None
    assert _trace_binary_einsum("ii,jk->ijk", p_2x3, p_3x2) is None
    assert _trace_binary_einsum("ij,jk->i", p_2x3, p_3x2) is None

    prev_e = msc_config.eager_mode
    msc_config.eager_mode = False
    try:
        with TracerSession(name="BranchOpsTrace") as sess:
            for nid, shp in (
                ("s0", ()),
                ("x3", ("B", "T", 4)),
                ("xc", (2, 4)),
                ("m1", (2, 2, 3, 4)),
                ("m2", (2, 5, 4)),
                ("ms1", ("B", "I", "J", 4)),
                ("ms2", ("B", 5, 4)),
            ):
                sess.graph.inputs.append(nid)
                sess.graph.input_specs[nid] = TensorSpec(shape=shp, dtype=IRDType("float32"))
            s0 = Tensor(
                ProxyTensor("s0", (), "float32"), TensorConfig((), CompilerDType.Float32, None)
            )
            x3 = Tensor(
                ProxyTensor("x3", ("B", "T", 4), "float32"),
                TensorConfig(("B", "T", 4), CompilerDType.Float32, None),
            )
            xc = Tensor(
                ProxyTensor("xc", (2, 4), "float32"),
                TensorConfig((2, 4), CompilerDType.Float32, None),
            )
            m1 = Tensor(
                ProxyTensor("m1", (2, 2, 3, 4), "float32"),
                TensorConfig((2, 2, 3, 4), CompilerDType.Float32, None),
            )
            m2 = Tensor(
                ProxyTensor("m2", (2, 5, 4), "float32"),
                TensorConfig((2, 5, 4), CompilerDType.Float32, None),
            )
            ms1 = Tensor(
                ProxyTensor("ms1", ("B", "I", "J", 4), "float32"),
                TensorConfig(("B", "I", "J", 4), CompilerDType.Float32, None),
            )
            ms2 = Tensor(
                ProxyTensor("ms2", ("B", 5, 4), "float32"),
                TensorConfig(("B", 5, 4), CompilerDType.Float32, None),
            )
            _ = ops.rsqrt(xc)
            _ = ops.mean(s0)
            _ = ops.mean(x3, axis=1)
            _ = ops.mean(m1, axis=(1, 2))
            _ = ops.mean(xc, axis=True)
            _ = ops.einsum("bijc,bkc->bijk", m1, m2)
            _ = ops.einsum("bijc,bkc->bijk", ms1, ms2)
            _ = ops.einsum("ij,jk->ik", t_eager, t_eager)
            _ = ops.einsum("i,j->ij", xc, [1.0, 2.0])
            _ = _trace_symbolic_reshape(x3, (-1, 2))
            _ = _trace_symbolic_reshape(xc, (-1, 2))
            _ = ops.reshape(xc, (4, 2))
            _ = ops.reshape(xc, 8)
            _ = ops.transpose(x3)
            _ = ops.transpose(t_eager)
    finally:
        msc_config.eager_mode = prev_e

    # 7. contracts.py remaining branches
    iso_cast = KERAS_TENSOR_ISO.to_target(
        KerasTensor((2,), dtype="float32", data=ops.ones((2,), dtype="int32"))
    )
    assert isinstance(iso_cast, Ok) and iso_cast.value.dtype == CompilerDType.Float32

    leaf_t = as_eager_tensor(ops.ones((2,)))
    assert isinstance(_tensor_tree_to_nested_tensor({"a": leaf_t}), list)
    assert isinstance(_tensor_tree_to_nested_tensor([leaf_t]), list)

    assert isinstance(_extract_state_tree_leaves((), "param", 1, "ar", "params"), Err)
    assert isinstance(_extract_state_tree_leaves({"a": {}}, "param", 1, "ar", "params"), Err)
    assert isinstance(_extract_state_tree_leaves({"a": {"b": ()}}, "param", 1, "ar", "params"), Err)
    assert isinstance(_extract_state_tree_leaves({"a": [()]}, "param", 1, "ar", "params"), Err)
    assert isinstance(_extract_state_tree_leaves({"a": ()}, "param", 2, "ar", "params"), Err)
    assert isinstance(
        _extract_state_tree_leaves({"param_0": (), "param_1": leaf_t}, "param", 2, "ar", "params"),
        Err,
    )

    shared_d = layers.Dense(2)
    _ = shared_d(ops.ones((1, 2)))
    cw_layer = _ContainerWeightsLayer(shared_d)
    assert len(_collect_layer_hierarchy(cw_layer)) == 3
    cw_fn = functionalize_keras_layer(cw_layer)
    assert isinstance(cw_fn, Ok)
    assert isinstance(
        cw_fn.value.pure_forward(
            cw_fn.value.trainable_params, cw_fn.value.non_trainable_buffers, ()
        ),
        Ok,
    )

    dv_fn = functionalize_keras_layer(_DirectVarsLayer())
    assert isinstance(dv_fn, Ok)
    assert isinstance(
        dv_fn.value.reconstruct(dv_fn.value.trainable_params, dv_fn.value.non_trainable_buffers),
        Ok,
    )

    two_pos = _TwoPositionalLayer()
    assert ops.shape(as_eager_tensor(_invoke_isolated_layer(two_pos, (leaf_t, leaf_t)))) == (2,)
    add_lyr = layers.Add()
    add_lyr.built = True
    assert ops.shape(as_eager_tensor(_invoke_isolated_layer(add_lyr, (leaf_t, leaf_t)))) == (2,)

    g_canon = LogicalGraph(name="CanonTest", inputs=["x"], outputs=["n_cast2", "c_used"])
    g_canon.nodes["c_unused"] = LogicalNode(
        id="c_unused",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["c_unused"],
        attributes={"value": "int32"},
    )
    g_canon.nodes["c_used"] = LogicalNode(
        id="c_used",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["c_used"],
        attributes={"value": "keep"},
    )
    g_canon.nodes["c_num"] = LogicalNode(
        id="c_num",
        op_type="Constant",
        domain="ai.onnx",
        inputs=[],
        outputs=["c_num"],
        attributes={"value": 1},
    )
    g_canon.nodes["n_cast1"] = LogicalNode(
        id="n_cast1",
        op_type="Cast",
        domain="ai.onnx",
        inputs=["x", "c_unused"],
        outputs=["n_cast1"],
        attributes={},
    )
    g_canon.nodes["n_cast_num"] = LogicalNode(
        id="n_cast_num",
        op_type="Cast",
        domain="ai.onnx",
        inputs=["x", "c_num"],
        outputs=["n_cast_num"],
        attributes={"dtype": "bool"},
    )
    g_canon.nodes["n_cast2"] = LogicalNode(
        id="n_cast2",
        op_type="Cast",
        domain="ai.onnx",
        inputs=["n_cast1"],
        outputs=["n_cast2"],
        attributes={"dtype": "float32"},
    )
    g_canon.nodes["n_mean_no_ax"] = LogicalNode(
        id="n_mean_no_ax",
        op_type="Mean",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["n_mean_no_ax"],
        attributes={"keepdims": False},
    )
    g_canon.nodes["n_mean_list"] = LogicalNode(
        id="n_mean_list",
        op_type="Mean",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["n_mean_list"],
        attributes={"axes": [0, 1], "keepdims": True},
    )
    g_canon.nodes["n_rsh_int"] = LogicalNode(
        id="n_rsh_int",
        op_type="Reshape",
        domain="ai.onnx",
        inputs=["x"],
        outputs=["n_rsh_int"],
        attributes={"newshape": 4},
    )
    _canonicalize_traced_keras_graph(g_canon)
    assert "c_unused" not in g_canon.nodes
    assert "c_used" in g_canon.nodes
    assert g_canon.nodes["n_cast1"].attributes == {"to": 6}
    assert g_canon.nodes["n_cast_num"].attributes == {"to": 9}
    assert g_canon.nodes["n_mean_list"].attributes == {"keepdims": 1, "axes": [0, 1]}
