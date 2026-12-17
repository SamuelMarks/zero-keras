"""Attention layers (`MultiHeadAttention`, `Attention`, `AdditiveAttention`, `GroupQueryAttention`, `GroupedQueryAttention`, `RotaryEmbedding`) for zero_keras."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import string

from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.tracing.builder import TracingNodeBuilder
from ml_switcheroo_compiler.tracing.state import global_tracing_state
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

from zero_keras import ops
from zero_keras.activations import _to_tensor, _wrap, softmax, tanh
from zero_keras.core_layers import (
    DTypePolicy,
    KerasTensor,
    Layer,
    NestedShapeLike,
    NestedTensorLike,
    Variable,
)
from zero_keras.errors import AxisBoundsFault, ConfigurationFault, ZeroKerasValueError
from zero_keras.ops.core import _attach_symbolic_unary_history, as_eager_tensor
from zero_keras.types import (
    ConfigDict,
    ConfigValue,
    ConstraintSpec,
    EvaluatedTensor,
    InitializerSpec,
    RegularizerSpec,
    ShapeCarrierProtocol,
    ShapeTuple,
    SupportsShapeAndDType,
    SupportsUnderlyingTensor,
    TensorLike,
    parse_int_shape,
    parse_shape,
)
from zero_keras.utils.generic_utils import standardize_dtype

from .misc import EinsumDense
from .normalization import RMSNormalization


def _as_eval_tensor(inputs: NestedTensorLike | ConfigValue) -> EvaluatedTensor:
    """Convert ``NestedTensorLike | ConfigValue`` input into an ``EvaluatedTensor``.

    Args:
        inputs: Input tensor or configuration value passed to an attention layer.

    Returns:
        EvaluatedTensor: Converted backend or symbolic tensor.
    """
    return _to_tensor(
        inputs
        if isinstance(
            inputs,
            (
                Tensor,
                KerasTensor,
                Variable,
                SupportsShapeAndDType,
                SupportsUnderlyingTensor,
                int,
                float,
                bool,
                complex,
                bytes,
            ),
        )
        else ([_as_eval_tensor(x) for x in inputs] if isinstance(inputs, (list, tuple)) else None)
    )


def _parse_nested_shape(input_shape: NestedShapeLike) -> ShapeTuple:
    """Normalize ``NestedShapeLike`` into a flat ``ShapeTuple``.

    Args:
        input_shape: Input shape specification passed to ``build``.

    Returns:
        ShapeTuple: Normalized tuple of ``int | None`` dimensions.
    """
    return (
        (input_shape,)
        if isinstance(input_shape, int) and not isinstance(input_shape, bool)
        else (
            tuple(
                d if isinstance(d, int) and not isinstance(d, bool) else None for d in input_shape
            )
            if isinstance(input_shape, Sequence) and not isinstance(input_shape, (str, bytes))
            else ()
        )
    )


def _extract_qvk_shapes(
    input_shape: NestedShapeLike,
) -> tuple[ShapeTuple, ShapeTuple, ShapeTuple]:
    """Extract ``(query_shape, value_shape, key_shape)`` from ``input_shape``.

    Args:
        input_shape: Single shape tuple or sequence of ``[query, value, key]`` shapes.

    Returns:
        tuple[ShapeTuple, ShapeTuple, ShapeTuple]: Normalized query, value, and key shape tuples.
    """
    is_multi = (
        isinstance(input_shape, (tuple, list))
        and len(input_shape) > 0
        and isinstance(input_shape[0], (tuple, list))
    )
    seq_shapes: Sequence[NestedShapeLike] = (
        input_shape if is_multi and isinstance(input_shape, (tuple, list)) else ()
    )
    q_shape = (
        _parse_nested_shape(seq_shapes[0])
        if len(seq_shapes) > 0
        else _parse_nested_shape(input_shape)
    )
    v_shape = (
        _parse_nested_shape(seq_shapes[1])
        if len(seq_shapes) > 1 and isinstance(seq_shapes[1], (tuple, list))
        else q_shape
    )
    k_shape = (
        _parse_nested_shape(seq_shapes[2])
        if len(seq_shapes) > 2 and isinstance(seq_shapes[2], (tuple, list))
        else v_shape
    )
    return q_shape, v_shape, k_shape


def _build_causal_bias_tensor(max_t: int, max_s: int) -> EvaluatedTensor:
    """Construct a ``(1, 1, max_t, max_s)`` additive causal bias buffer (``0.0`` for ``j <= i``, ``-1e9`` for ``j > i``).

    Args:
        max_t: Maximum query sequence length.
        max_s: Maximum key/value sequence length.

    Returns:
        EvaluatedTensor: Eager ``float32`` tensor of shape ``(1, 1, max_t, max_s)``.
    """
    rows: list[list[float]] = [
        [0.0 if col <= row else -1e9 for col in range(max_s)] for row in range(max_t)
    ]
    return as_eager_tensor([[rows]], dtype="float32")


def _slice_buffer_axes(
    buf_raw: TensorLike | None,
    target: EvaluatedTensor,
    specs: Sequence[tuple[int, int, int]],
) -> EvaluatedTensor:
    """Slice pre-allocated buffer ``buf_raw`` to match ``target`` sequence axes across eager, symbolic, and AoT modes.

    Args:
        buf_raw: Pre-allocated non-trainable buffer tensor.
        target: Reference activation or score tensor providing dynamic/concrete axis extents.
        specs: Sequence of ``(buffer_axis, target_axis, start_offset)`` triples.

    Returns:
        EvaluatedTensor: Sliced buffer tensor broadcast-compatible with ``target``.
    """
    buf = _to_tensor(buf_raw)
    if isinstance(target, KerasTensor) and target.is_keras_symbolic:
        buf_s = parse_shape(buf.shape) or ()
        tgt_s = parse_shape(target.shape) or ()
        out_s = list(buf_s)
        for b_ax, t_ax, _st in specs:
            out_s[b_ax] = tgt_s[t_ax]
        res_kt = KerasTensor(shape=tuple(out_s), dtype=buf.dtype)
        _attach_symbolic_unary_history(
            "slice_buffer",
            target,
            res_kt,
            lambda rt: _slice_buffer_axes(buf, _to_tensor(rt), specs),
        )
        return res_kt

    buf_shape = buf.shape or ()
    tgt_shape = target.shape or ()
    if (
        global_tracing_state.is_tracing
        and isinstance(buf, Tensor)
        and any(isinstance(tgt_shape[t_ax], str) for _, t_ax, _ in specs)
    ):
        buf_id, _ = TracingNodeBuilder.extract_from_tensor(buf)
        out_dims: list[int | str] = [
            d if isinstance(d, (int, str)) and not isinstance(d, bool) else 1 for d in buf_shape
        ]
        starts: list[int] = []
        ends: list[int] = []
        axes: list[int] = []
        steps: list[int] = []
        for b_ax, t_ax, st in specs:
            t_dim = tgt_shape[t_ax]
            b_dim = buf_shape[b_ax]
            b_cap = b_dim if isinstance(b_dim, int) and not isinstance(b_dim, bool) else 1
            end_int = (
                st + t_dim if isinstance(t_dim, int) and not isinstance(t_dim, bool) else b_cap
            )
            out_dims[b_ax] = (
                t_dim
                if isinstance(t_dim, (int, str)) and not isinstance(t_dim, bool)
                else end_int - st
            )
            starts.append(st)
            ends.append(end_int)
            axes.append(b_ax)
            steps.append(1)
        out_tuple = tuple(out_dims)
        sl_nid = TracingNodeBuilder.create_tracing_logical_node(
            "Slice",
            [buf_id],
            {"starts": starts, "ends": ends, "axes": axes, "steps": steps},
            out_tuple,
        )
        return Tensor(
            ProxyTensor(sl_nid, out_tuple, buf.dtype.value),
            TensorConfig(out_tuple, buf.dtype, buf.device),
        )

    idx_list: list[slice] = [slice(None)] * len(buf_shape)
    for b_ax, t_ax, st in specs:
        raw_d = tgt_shape[t_ax]
        d_int = raw_d if isinstance(raw_d, int) and not isinstance(raw_d, bool) else 1
        idx_list[b_ax] = slice(st, st + d_int)
    return buf[tuple(idx_list)]


class RotaryEmbedding(Layer):
    """Rotary positional embedding (RoPE) layer with pre-allocated ``cos_cache`` and ``sin_cache`` buffers.

    Applies split-half rotary position embeddings along ``sequence_axis`` and ``feature_axis``
    using non-trainable buffer weights lifted cleanly as ``buffer_*`` inputs during AoT tracing.
    """

    def __init__(
        self,
        max_wavelength: float = 10000.0,
        scaling_factor: float = 1.0,
        sequence_axis: int = 1,
        feature_axis: int = -1,
        max_seq_len: int = 2048,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ``RotaryEmbedding`` layer.

        Args:
            max_wavelength: Maximum RoPE wavelength (base ``theta``). Defaults to ``10000.0``.
            scaling_factor: Linear position scaling factor. Defaults to ``1.0``.
            sequence_axis: Axis corresponding to token sequence positions. Defaults to ``1``.
            feature_axis: Axis corresponding to rotary head features (must have even size). Defaults to ``-1``.
            max_seq_len: Maximum pre-allocated sequence cache length. Defaults to ``2048``.
            **kwargs: Base layer keyword arguments.

        Raises:
            ZeroKerasValueError: If ``max_wavelength <= 0``, ``scaling_factor <= 0``, or ``max_seq_len <= 0``.
        """
        super().__init__(**kwargs)
        if float(max_wavelength) <= 0.0:
            raise ZeroKerasValueError(
                ConfigurationFault(
                    component="RotaryEmbedding",
                    parameter="max_wavelength",
                    reason=f"max_wavelength must be positive, got {max_wavelength}.",
                )
            )
        if float(scaling_factor) <= 0.0:
            raise ZeroKerasValueError(
                ConfigurationFault(
                    component="RotaryEmbedding",
                    parameter="scaling_factor",
                    reason=f"scaling_factor must be positive, got {scaling_factor}.",
                )
            )
        if int(max_seq_len) <= 0:
            raise ZeroKerasValueError(
                ConfigurationFault(
                    component="RotaryEmbedding",
                    parameter="max_seq_len",
                    reason=f"max_seq_len must be positive, got {max_seq_len}.",
                )
            )
        self.max_wavelength: float = float(max_wavelength)
        self.scaling_factor: float = float(scaling_factor)
        self.sequence_axis: int = int(sequence_axis)
        self.feature_axis: int = int(feature_axis)
        self.max_seq_len: int = int(max_seq_len)
        self.cos_cache: TensorLike | None = None
        self.sin_cache: TensorLike | None = None

    def _compute_trig_caches(
        self,
        rank: int,
        seq_ax: int,
        feat_ax: int,
        alloc_seq: int,
        rotary_dim: int,
    ) -> tuple[ShapeTuple, EvaluatedTensor, EvaluatedTensor]:
        """Compute broadcast-shaped cosine and sine tables for ``alloc_seq`` positions.

        Args:
            rank: Rank of the input activation tensor.
            seq_ax: Normalized non-negative sequence axis.
            feat_ax: Normalized non-negative feature axis.
            alloc_seq: Sequence length capacity to materialize.
            rotary_dim: Positive even rotary feature dimension.

        Returns:
            tuple[ShapeTuple, EvaluatedTensor, EvaluatedTensor]: ``(cache_shape, cos_tensor, sin_tensor)``.
        """
        half_dim = rotary_dim // 2
        inv_freqs = [
            1.0 / (self.max_wavelength ** (2.0 * float(k) / float(rotary_dim)))
            for k in range(half_dim)
        ]
        cos_rows: list[list[list[float]]] = []
        sin_rows: list[list[list[float]]] = []
        for pos in range(alloc_seq):
            scaled_pos = float(pos) / self.scaling_factor
            c_vec = [math.cos(scaled_pos * freq) for freq in inv_freqs]
            s_vec = [math.sin(scaled_pos * freq) for freq in inv_freqs]
            cos_rows.append([c_vec, s_vec])
            sin_rows.append([[-v for v in s_vec], c_vec])
        cache_dims: list[int] = []
        for i in range(rank):
            if i == feat_ax:
                cache_dims.extend((2, half_dim))
            elif i == seq_ax:
                cache_dims.append(alloc_seq)
            else:
                cache_dims.append(1)
        cache_shape: ShapeTuple = tuple(cache_dims)
        concrete_cache_shape = tuple(cache_dims)
        cos_base: EvaluatedTensor = as_eager_tensor(cos_rows, dtype="float32")
        sin_base: EvaluatedTensor = as_eager_tensor(sin_rows, dtype="float32")
        if seq_ax > feat_ax:
            cos_base = ops.transpose(cos_base, (1, 2, 0))
            sin_base = ops.transpose(sin_base, (1, 2, 0))
        cos_t = ops.reshape(cos_base, concrete_cache_shape)
        sin_t = ops.reshape(sin_base, concrete_cache_shape)
        return cache_shape, cos_t, sin_t

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``RotaryEmbedding``.

        Returns:
            ConfigDict: Layer configuration dictionary.
        """
        config = super().get_config()
        config.update(
            {
                "max_wavelength": self.max_wavelength,
                "scaling_factor": self.scaling_factor,
                "sequence_axis": self.sequence_axis,
                "feature_axis": self.feature_axis,
                "max_seq_len": self.max_seq_len,
            }
        )
        return config

    def build(self, input_shape: NestedShapeLike) -> None:
        """Pre-allocate non-trainable ``cos_cache`` and ``sin_cache`` buffers for ``input_shape``.

        Args:
            input_shape: Input tensor shape tuple.

        Raises:
            ZeroKerasValueError: If ``sequence_axis`` / ``feature_axis`` are out of bounds or rotary dimension is invalid.
        """
        if self.built:
            return
        parsed = _parse_nested_shape(input_shape)
        rank = len(parsed)
        seq_ax = self.sequence_axis if self.sequence_axis >= 0 else self.sequence_axis + rank
        feat_ax = self.feature_axis if self.feature_axis >= 0 else self.feature_axis + rank
        if not (0 <= seq_ax < rank) or not (0 <= feat_ax < rank) or seq_ax == feat_ax:
            bad_ax = self.sequence_axis if not (0 <= seq_ax < rank) else self.feature_axis
            raise ZeroKerasValueError(
                AxisBoundsFault(axis=bad_ax, rank=rank, operation="RotaryEmbedding.build")
            )
        rotary_dim = parsed[feat_ax]
        if not isinstance(rotary_dim, int) or rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ZeroKerasValueError(
                ConfigurationFault(
                    component="RotaryEmbedding",
                    parameter="feature_axis",
                    reason=f"Rotary feature dimension must be a positive even integer, got {rotary_dim!r}.",
                )
            )
        in_seq = parsed[seq_ax]
        alloc_seq = max(self.max_seq_len, in_seq if isinstance(in_seq, int) and in_seq > 0 else 0)
        cache_shape, cos_t, sin_t = self._compute_trig_caches(
            rank, seq_ax, feat_ax, alloc_seq, rotary_dim
        )
        self.cos_cache = self.add_weight(
            shape=cache_shape,
            initializer=cos_t,
            trainable=False,
            name="cos_cache",
        )
        self.sin_cache = self.add_weight(
            shape=cache_shape,
            initializer=sin_t,
            trainable=False,
            name="sin_cache",
        )
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        start_index: int | TensorLike | ConfigValue = 0,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Apply split-half rotary positional embeddings to ``inputs``.

        Args:
            inputs: Input tensor of shape ``(..., seq_len, ..., rotary_dim)``.
            start_index: Starting token position offset into the pre-allocated caches.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Rotated output tensor with the same shape and dtype as ``inputs``.
        """
        _ = args, kwargs
        start_idx = (
            start_index if isinstance(start_index, int) and not isinstance(start_index, bool) else 0
        )
        x = _as_eval_tensor(inputs)
        x_shape = parse_shape(x.shape) or ()
        rank = len(x_shape)
        seq_ax = self.sequence_axis if self.sequence_axis >= 0 else self.sequence_axis + rank
        feat_ax = self.feature_axis if self.feature_axis >= 0 else self.feature_axis + rank
        feat_dim = x_shape[feat_ax]
        rotary_dim = feat_dim if isinstance(feat_dim, int) else 0
        half_dim = rotary_dim // 2

        x_raw_shape = x.shape or ()
        cache_seq_ax = seq_ax if seq_ax < feat_ax else seq_ax + 1
        seq_dim = x_raw_shape[seq_ax] if seq_ax < len(x_raw_shape) else None
        is_sym_kt = isinstance(x, KerasTensor) and x.is_keras_symbolic
        if (
            not global_tracing_state.is_tracing
            and not is_sym_kt
            and isinstance(seq_dim, int)
            and not isinstance(seq_dim, bool)
        ):
            needed = start_idx + seq_dim
            cur_cos = _to_tensor(self.cos_cache)
            cur_cos_shape = cur_cos.shape or ()
            cur_cap_dim = cur_cos_shape[cache_seq_ax] if cache_seq_ax < len(cur_cos_shape) else None
            cur_cap = (
                cur_cap_dim
                if isinstance(cur_cap_dim, int) and not isinstance(cur_cap_dim, bool)
                else 0
            )
            if needed > cur_cap:
                _, new_cos, new_sin = self._compute_trig_caches(
                    rank, seq_ax, feat_ax, needed, rotary_dim
                )
                self.cos_cache = new_cos
                self.sin_cache = new_sin

        cos_s = _slice_buffer_axes(self.cos_cache, x, ((cache_seq_ax, seq_ax, start_idx),))
        sin_s = _slice_buffer_axes(self.sin_cache, x, ((cache_seq_ax, seq_ax, start_idx),))
        x_dt = standardize_dtype(x.dtype)
        if standardize_dtype(cos_s.dtype) != x_dt:
            cos_s = ops.cast(cos_s, x_dt)
            sin_s = ops.cast(sin_s, x_dt)

        concrete_in = [
            d for d in x_raw_shape if isinstance(d, int) and not isinstance(d, bool) and d > 0
        ]
        if not is_sym_kt and len(concrete_in) == rank and rank > 0:
            split_shape = (*concrete_in[:feat_ax], 2, half_dim, *concrete_in[feat_ax + 1 :])
            x_split = ops.reshape(x, split_shape)
            sl_0 = tuple(slice(0, 1) if i == feat_ax else slice(None) for i in range(rank + 1))
            sl_1 = tuple(slice(1, 2) if i == feat_ax else slice(None) for i in range(rank + 1))
            out_split = ops.add(
                ops.multiply(x_split[sl_0], cos_s),
                ops.multiply(x_split[sl_1], sin_s),
            )
            return _wrap(ops.reshape(out_split, tuple(concrete_in)))

        sl_first = tuple(slice(0, half_dim) if i == feat_ax else slice(None) for i in range(rank))
        sl_second = tuple(
            slice(half_dim, rotary_dim) if i == feat_ax else slice(None) for i in range(rank)
        )
        x1 = x[sl_first]
        x2 = x[sl_second]
        sl_c0 = tuple(0 if i == feat_ax else slice(None) for i in range(rank + 1))
        sl_c1 = tuple(1 if i == feat_ax else slice(None) for i in range(rank + 1))
        c_half = cos_s[sl_c0]
        s_half = cos_s[sl_c1]
        rot_1 = ops.subtract(ops.multiply(x1, c_half), ops.multiply(x2, s_half))
        rot_2 = ops.add(ops.multiply(x2, c_half), ops.multiply(x1, s_half))
        return _wrap(ops.concatenate([rot_1, rot_2], axis=feat_ax))


class AdditiveAttention(Layer):
    """Additive attention layer, a.k.a. Bahdanau-style attention.

    Inputs are a list with 2 or 3 elements:
    1. A `query` tensor of shape `(batch_size, Tq, dim)`.
    2. A `value` tensor of shape `(batch_size, Tv, dim)`.
    3. A optional `key` tensor of shape `(batch_size, Tv, dim)`. If none
        supplied, `value` will be used as `key`.

    The calculation follows the steps:
    1. Calculate attention scores using `query` and `key` with shape
        `(batch_size, Tq, Tv)` as a non-linear sum
        `scores = reduce_sum(tanh(query + key), axis=-1)`.
    2. Use scores to calculate a softmax distribution with shape
        `(batch_size, Tq, Tv)`.
    3. Use the softmax distribution to create a linear combination of `value`
        with shape `(batch_size, Tq, dim)`.

    Args:
        use_scale: If `True`, will create a scalar variable to scale the
            attention scores.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            attention scores. Defaults to `0.0`.

    Call arguments:
        inputs: List of the following tensors:
            - `query`: Query tensor of shape `(batch_size, Tq, dim)`.
            - `value`: Value tensor of shape `(batch_size, Tv, dim)`.
            - `key`: Optional key tensor of shape `(batch_size, Tv, dim)`. If
                not given, will use `value` for both `key` and `value`, which is
                the most common case.
        mask: List of the following tensors:
            - `query_mask`: A boolean mask tensor of shape `(batch_size, Tq)`.
                If given, the output will be zero at the positions where
                `mask==False`.
            - `value_mask`: A boolean mask tensor of shape `(batch_size, Tv)`.
                If given, will apply the mask such that values at positions
                 where `mask==False` do not contribute to the result.
        return_attention_scores: bool, it `True`, returns the attention scores
            (after masking and softmax) as an additional output argument.
        training: Python boolean indicating whether the layer should behave in
            training mode (adding dropout) or in inference mode (no dropout).
        use_causal_mask: Boolean. Set to `True` for decoder self-attention. Adds
            a mask such that position `i` cannot attend to positions `j > i`.
            This prevents the flow of information from the future towards the
            past. Defaults to `False`.

    Output:
        Attention outputs of shape `(batch_size, Tq, dim)`.
        (Optional) Attention scores after masking and softmax with shape
            `(batch_size, Tq, Tv)`.

    """

    def __init__(
        self,
        use_scale: bool = True,
        dropout: float = 0.0,
        causal: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the AdditiveAttention layer.

        Args:
            use_scale: Whether to create a learnable scalar scale weight.
            dropout: Dropout rate applied to attention scores.
            causal: Whether to apply a causal mask by default.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        raw_hd = kwargs.get("head_dim")
        self.head_dim: int | None = (
            int(raw_hd) if isinstance(raw_hd, int) and not isinstance(raw_hd, bool) else None
        )
        self.use_scale = bool(use_scale)
        self.dropout = float(dropout)
        self.causal = bool(causal)
        self.scale: TensorLike | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create the optional ``scale`` weight.

        Args:
            input_shape: Shape tuple or list of shape tuples for ``[query, value, ...]``.
        """
        _ = input_shape
        if self.built:
            return
        self.scale = (
            self.add_weight(shape=(), initializer="ones", name="scale") if self.use_scale else None
        )
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        mask: TensorLike | ConfigValue = None,
        training: bool | ConfigValue | TensorLike | None = None,
        return_attention_scores: bool | ConfigValue | TensorLike = False,
        use_causal_mask: bool | ConfigValue | TensorLike = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Compute Bahdanau-style additive attention over ``inputs``.

        Args:
            inputs: Sequence of ``[query, value]`` or ``[query, value, key]`` tensors.
            mask: Optional list of query and value masks.
            training: Whether the layer is executing in training mode.
            return_attention_scores: Whether to also return the softmax attention weights.
            use_causal_mask: Whether to apply a causal attention mask.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Attention output tensor, or ``(output, scores)`` tuple.
        """
        _ = args, kwargs
        seq: Sequence[NestedTensorLike] = (
            inputs
            if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes))
            else (inputs, inputs)
        )
        q_item = seq[0] if len(seq) > 0 else None
        v_item = seq[1] if len(seq) > 1 else q_item
        query = _as_eval_tensor(q_item)
        value = _as_eval_tensor(v_item)
        key = _as_eval_tensor(seq[2]) if len(seq) > 2 else value

        q_exp = ops.expand_dims(query, 2)
        k_exp = ops.expand_dims(key, 1)

        scores = _to_tensor(tanh(ops.add(q_exp, k_exp)))
        if self.use_scale:
            scores = ops.multiply(scores, _to_tensor(self.scale))
        scores = ops.sum(scores, axis=-1)

        if bool(use_causal_mask) or self.causal:
            q_dims = parse_int_shape(query.shape)
            k_dims = parse_int_shape(key.shape)
            seq_len_q = q_dims[-2] if len(q_dims) >= 2 else 1
            seq_len_k = k_dims[-2] if len(k_dims) >= 2 else 1
            causal_mask = ops.tril(ops.ones((seq_len_q, seq_len_k)))
            causal_mask = ops.cast(causal_mask, scores.dtype)
            scores = ops.where(ops.greater(causal_mask, 0.5), scores, _to_tensor(-1e9))

        if isinstance(mask, (list, tuple)) and len(mask) >= 2 and mask[1] is not None:
            v_mask = ops.cast(_as_eval_tensor(mask[1]), scores.dtype)
            v_mask = ops.expand_dims(v_mask, axis=1)
            scores = ops.where(ops.greater(v_mask, 0.5), scores, _to_tensor(-1e9))

        scores = _to_tensor(softmax(scores))
        if bool(training) and self.dropout > 0.0:
            scores = _to_tensor(ops.dropout(scores, self.dropout))

        out = ops.matmul(scores, value)
        if isinstance(mask, (list, tuple)) and len(mask) >= 1 and mask[0] is not None:
            q_mask = ops.cast(_as_eval_tensor(mask[0]), out.dtype)
            q_mask = ops.expand_dims(q_mask, axis=-1)
            out = ops.multiply(out, q_mask)

        if bool(return_attention_scores):
            return _wrap(out), _wrap(scores)
        return _wrap(out)


class Attention(Layer):
    """Dot-product attention layer, a.k.a. Luong-style attention.

    Inputs are a list with 2 or 3 elements:
    1. A `query` tensor of shape `(batch_size, Tq, dim)`.
    2. A `value` tensor of shape `(batch_size, Tv, dim)`.
    3. A optional `key` tensor of shape `(batch_size, Tv, dim)`. If none
        supplied, `value` will be used as a `key`.

    The calculation follows the steps:
    1. Calculate attention scores using `query` and `key` with shape
        `(batch_size, Tq, Tv)`.
    2. Use scores to calculate a softmax distribution with shape
        `(batch_size, Tq, Tv)`.
    3. Use the softmax distribution to create a linear combination of `value`
        with shape `(batch_size, Tq, dim)`.

    Args:
        use_scale: If `True`, will create a scalar variable to scale the
            attention scores.
        dropout: Float between 0 and 1. Fraction of the units to drop for the
            attention scores. Defaults to `0.0`.
        seed: A Python integer to use as random seed in case of `dropout`.
        score_mode: Function to use to compute attention scores, one of
            `{"dot", "concat"}`. `"dot"` refers to the dot product between the
            query and key vectors. `"concat"` refers to the hyperbolic tangent
            of the concatenation of the `query` and `key` vectors.

    Call arguments:
        inputs: List of the following tensors:
            - `query`: Query tensor of shape `(batch_size, Tq, dim)`.
            - `value`: Value tensor of shape `(batch_size, Tv, dim)`.
            - `key`: Optional key tensor of shape `(batch_size, Tv, dim)`. If
                not given, will use `value` for both `key` and `value`, which is
                the most common case.
        mask: List of the following tensors:
            - `query_mask`: A boolean mask tensor of shape `(batch_size, Tq)`.
                If given, the output will be zero at the positions where
                `mask==False`.
            - `value_mask`: A boolean mask tensor of shape `(batch_size, Tv)`.
                If given, will apply the mask such that values at positions
                 where `mask==False` do not contribute to the result.
        return_attention_scores: bool, it `True`, returns the attention scores
            (after masking and softmax) as an additional output argument.
        training: Python boolean indicating whether the layer should behave in
            training mode (adding dropout) or in inference mode (no dropout).
        use_causal_mask: Boolean. Set to `True` for decoder self-attention. Adds
            a mask such that position `i` cannot attend to positions `j > i`.
            This prevents the flow of information from the future towards the
            past. Defaults to `False`.

    Output:
        Attention outputs of shape `(batch_size, Tq, dim)`.
        (Optional) Attention scores after masking and softmax with shape
            `(batch_size, Tq, Tv)`.

    """

    def __init__(
        self,
        use_scale: bool = False,
        score_mode: str = "dot",
        dropout: float = 0.0,
        seed: int | None = None,
        causal: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the Luong-style dot-product Attention layer.

        Args:
            use_scale: Whether to create a learnable scalar scale weight.
            score_mode: Attention scoring function (``"dot"`` or ``"concat"``).
            dropout: Dropout rate applied to attention scores.
            seed: Optional random seed for dropout.
            causal: Whether to apply a causal mask by default.
            **kwargs: Base layer keyword arguments.
        """
        super().__init__(**kwargs)
        if score_mode not in ("dot", "concat"):
            raise ValueError(f"Invalid score_mode: {score_mode}. Expected 'dot' or 'concat'.")
        raw_hd = kwargs.get("head_dim")
        self.head_dim: int | None = (
            int(raw_hd) if isinstance(raw_hd, int) and not isinstance(raw_hd, bool) else None
        )
        self.use_scale = bool(use_scale)
        self.score_mode = str(score_mode)
        self.dropout = float(dropout)
        self.seed = seed
        self.causal = bool(causal)
        self.scale: TensorLike | None = None
        self.concat_score_weight: TensorLike | None = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create the optional ``scale`` and ``concat_score_weight`` weights.

        Args:
            input_shape: Shape tuple or list of shape tuples for ``[query, value, ...]``.
        """
        _ = input_shape
        if self.built:
            return
        if self.use_scale:
            self.scale = self.add_weight(shape=(), initializer="ones", name="scale")
        if self.score_mode == "concat":
            self.concat_score_weight = self.add_weight(
                shape=(), initializer="ones", name="concat_score_weight"
            )
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        mask: TensorLike | ConfigValue = None,
        training: bool | ConfigValue | TensorLike | None = None,
        return_attention_scores: bool | ConfigValue | TensorLike = False,
        use_causal_mask: bool | ConfigValue | TensorLike = False,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Compute Luong-style dot-product or concat attention over ``inputs``.

        Args:
            inputs: Sequence of ``[query, value]`` or ``[query, value, key]`` tensors.
            mask: Optional list of query and value masks.
            training: Whether the layer is executing in training mode.
            return_attention_scores: Whether to also return the softmax attention weights.
            use_causal_mask: Whether to apply a causal attention mask.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Attention output tensor, or ``(output, scores)`` tuple.
        """
        _ = args, kwargs
        seq: Sequence[NestedTensorLike] = (
            inputs
            if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes))
            else (inputs, inputs)
        )
        q_item = seq[0] if len(seq) > 0 else None
        v_item = seq[1] if len(seq) > 1 else q_item
        query = _as_eval_tensor(q_item)
        value = _as_eval_tensor(v_item)
        key = _as_eval_tensor(seq[2]) if len(seq) > 2 else value

        if self.score_mode == "concat":
            q_exp = ops.expand_dims(query, 2)
            k_exp = ops.expand_dims(key, 1)
            energies = _to_tensor(tanh(ops.add(q_exp, k_exp)))
            if self.use_scale and self.scale is not None:
                energies = ops.multiply(energies, _to_tensor(self.scale))
            energies = ops.multiply(energies, _to_tensor(self.concat_score_weight))
            scores = ops.sum(energies, axis=-1)
        else:
            k_t = ops.permute(key, (0, 2, 1))
            scores = ops.matmul(query, k_t)
            if self.use_scale:
                scores = ops.multiply(scores, _to_tensor(self.scale))

        if bool(use_causal_mask) or self.causal:
            q_dims = parse_int_shape(query.shape)
            k_dims = parse_int_shape(key.shape)
            seq_len_q = q_dims[-2] if len(q_dims) >= 2 else 1
            seq_len_k = k_dims[-2] if len(k_dims) >= 2 else 1
            causal_mask = ops.tril(ops.ones((seq_len_q, seq_len_k)))
            causal_mask = ops.cast(causal_mask, scores.dtype)
            scores = ops.where(ops.greater(causal_mask, 0.5), scores, _to_tensor(-1e9))

        if isinstance(mask, (list, tuple)) and len(mask) >= 2 and mask[1] is not None:
            v_mask = ops.cast(_as_eval_tensor(mask[1]), scores.dtype)
            v_mask = ops.expand_dims(v_mask, axis=1)
            scores = ops.where(ops.greater(v_mask, 0.5), scores, _to_tensor(-1e9))

        scores = _to_tensor(softmax(scores))
        if bool(training) and self.dropout > 0.0:
            scores = _to_tensor(ops.dropout(scores, self.dropout, seed=self.seed))

        out = ops.matmul(scores, value)
        if isinstance(mask, (list, tuple)) and len(mask) >= 1 and mask[0] is not None:
            q_mask = ops.cast(_as_eval_tensor(mask[0]), out.dtype)
            q_mask = ops.expand_dims(q_mask, axis=-1)
            out = ops.multiply(out, q_mask)

        if bool(return_attention_scores):
            return _wrap(out), _wrap(scores)
        return _wrap(out)


class MultiHeadAttention(Layer):
    """MultiHeadAttention layer.

    This is an implementation of multi-headed attention as described in the
    paper "Attention is all you Need"
    [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762).
    If `query`, `key,` `value` are the same, then
    this is self-attention. Each timestep in `query` attends to the
    corresponding sequence in `key`, and returns a fixed-width vector.

    This layer first projects `query`, `key` and `value`. These are
    (effectively) a list of tensors of length `num_attention_heads`, where the
    corresponding shapes are `(batch_size, <query dimensions>, key_dim)`,
    `(batch_size, <key/value dimensions>, key_dim)`,
    `(batch_size, <key/value dimensions>, value_dim)`.

    Then, the query and key tensors are dot-producted and scaled. These are
    softmaxed to obtain attention probabilities. The value tensors are then
    interpolated by these probabilities, then concatenated back to a single
    tensor.

    Finally, the result tensor with the last dimension as `value_dim` can take
    a linear projection and return.

    Args:
        num_heads: Number of attention heads.
        key_dim: Size of each attention head for query and key.
        value_dim: Size of each attention head for value.
        dropout: Dropout probability.
        use_bias: Boolean, whether the dense layers use bias vectors/matrices.
        output_shape: The expected shape of an output tensor, besides the batch
            and sequence dims. If not specified, projects back to the query
            feature dim (the query input's last dimension).
        attention_axes: axes over which the attention is applied. `None` means
            attention over all axes, but batch, heads, and features.
        flash_attention: If `None`, the layer attempts to use flash
            attention for faster and more memory-efficient attention
            computations when possible. This behavior can be configured using
            `keras.config.enable_flash_attention()` or
            `keras.config.disable_flash_attention()`.
        kernel_initializer: Initializer for dense layer kernels.
        bias_initializer: Initializer for dense layer biases.
        kernel_regularizer: Regularizer for dense layer kernels.
        bias_regularizer: Regularizer for dense layer biases.
        activity_regularizer: Regularizer for dense layer activity.
        kernel_constraint: Constraint for dense layer kernels.
        bias_constraint: Constraint for dense layer kernels.
        seed: Optional integer to seed the dropout layer.

    Call arguments:
        query: Query tensor of shape `(B, T, dim)`, where `B` is the batch size,
            `T` is the target sequence length, and dim is the feature dimension.
        value: Value tensor of shape `(B, S, dim)`, where `B` is the batch size,
            `S` is the source sequence length, and dim is the feature dimension.
        key: Optional key tensor of shape `(B, S, dim)`. If not given, will
            use `value` for both `key` and `value`, which is the most common
            case.
        attention_mask: a boolean mask of shape `(B, T, S)`, that prevents
            attention to certain positions. The boolean mask specifies which
            query elements can attend to which key elements, 1 indicates
            attention and 0 indicates no attention. Broadcasting can happen for
            the missing batch dimensions and the head dimension.
        return_attention_scores: A boolean to indicate whether the output should
            be `(attention_output, attention_scores)` if `True`, or
            `attention_output` if `False`. Defaults to `False`.
        training: Python boolean indicating whether the layer should behave in
            training mode (adding dropout) or in inference mode (no dropout).
            Will go with either using the training mode of the parent
            layer/model, or `False` (inference) if there is no parent layer.
        use_causal_mask: A boolean to indicate whether to apply a causal mask to
            prevent tokens from attending to future tokens (e.g., used in a
            decoder Transformer).

    Returns:
        attention_output: The result of the computation, of shape `(B, T, E)`,
            where `T` is for target sequence shapes and `E` is the query input
            last dimension if `output_shape` is `None`. Otherwise, the
            multi-head outputs are projected to the shape specified by
            `output_shape`.
        attention_scores: (Optional) multi-head attention coefficients over
            attention axes.

    """

    attention_axes: int | Sequence[int] | None = None
    causal_bias: TensorLike | None = None
    dropout: float = 0.0
    key_dense: EinsumDense | None = None
    key_dim: int = 0
    num_heads: int = 0
    output_dense: EinsumDense | None = None
    query_dense: EinsumDense | None = None
    use_bias: bool = True
    value_dense: EinsumDense | None = None
    value_dim: int = 0

    def __init__(
        self,
        num_heads: int,
        key_dim: int,
        value_dim: int | None = None,
        dropout: float = 0.0,
        use_bias: bool = True,
        output_shape: ShapeTuple | int | None = None,
        attention_axes: int | Sequence[int] | None = None,
        sliding_window: int | None = None,
        flash_attention: bool | None = None,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        bias_initializer: InitializerSpec = "zeros",
        kernel_regularizer: RegularizerSpec = None,
        bias_regularizer: RegularizerSpec = None,
        activity_regularizer: RegularizerSpec = None,
        kernel_constraint: ConstraintSpec = None,
        bias_constraint: ConstraintSpec = None,
        use_gate: bool = False,
        seed: int | None = None,
        use_causal_mask: bool = False,
        max_seq_len: int = 2048,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the MultiHeadAttention layer.

        Args:
            num_heads: Number of attention heads.
            key_dim: Size of each attention head for query and key.
            value_dim: Size of each attention head for value; defaults to ``key_dim``.
            dropout: Dropout probability on attention weights.
            use_bias: Whether projection dense layers include bias vectors.
            output_shape: Expected non-batch output feature shape.
            attention_axes: Axes over which attention is applied.
            sliding_window: Optional sliding attention window size.
            flash_attention: Whether to enable flash attention when supported.
            kernel_initializer: Initializer for projection kernels.
            bias_initializer: Initializer for projection biases.
            kernel_regularizer: Regularizer for projection kernels.
            bias_regularizer: Regularizer for projection biases.
            activity_regularizer: Regularizer for layer output activity.
            kernel_constraint: Constraint for projection kernels.
            bias_constraint: Constraint for projection biases.
            use_gate: Whether to apply gating on attention outputs.
            seed: Optional random seed for dropout.
            use_causal_mask: Whether to pre-allocate and apply a causal mask buffer by default.
            max_seq_len: Maximum pre-allocated causal mask sequence capacity.
            **kwargs: Base layer keyword arguments.
        """
        is_causal_kw = bool(kwargs.pop("is_causal", False))
        super().__init__(**kwargs)
        raw_hd = kwargs.get("head_dim")
        self.head_dim: int | None = (
            int(raw_hd) if isinstance(raw_hd, int) and not isinstance(raw_hd, bool) else None
        )
        self.num_heads = int(num_heads)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim) if value_dim is not None else int(key_dim)
        self.dropout = float(dropout)
        self.use_bias = bool(use_bias)
        self.output_shape_tuple = output_shape
        self.attention_axes = attention_axes
        self.sliding_window: int | None = (
            int(sliding_window) if sliding_window is not None else None
        )
        self.flash_attention = flash_attention
        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer
        self.kernel_regularizer = kernel_regularizer
        self.bias_regularizer = bias_regularizer
        self.activity_regularizer = activity_regularizer
        self.kernel_constraint = kernel_constraint
        self.bias_constraint = bias_constraint
        self.use_gate: bool = bool(use_gate)
        self.seed = seed
        self.use_causal_mask: bool = bool(use_causal_mask) or is_causal_kw
        self.max_seq_len: int = int(max_seq_len)
        self._allocate_causal_bias: bool = self.use_causal_mask
        self.causal_bias: TensorLike | None = None
        self._query_dense: EinsumDense | None = None
        self._key_dense: EinsumDense | None = None
        self._value_dense: EinsumDense | None = None
        self._output_dense: EinsumDense | None = None
        self.query_dense: EinsumDense | None = None
        self.key_dense: EinsumDense | None = None
        self.value_dense: EinsumDense | None = None
        self.output_dense: EinsumDense | None = None

    @property
    def _causal_bias(self) -> TensorLike | None:
        """Return the tracked non-trainable ``causal_bias`` buffer tensor.

        Returns:
            TensorLike | None: Causal bias buffer of shape ``(1, 1, max_T, max_S)`` or ``None``.
        """
        return self.causal_bias

    @_causal_bias.setter
    def _causal_bias(self, value: TensorLike | None) -> None:
        """Assign ``value`` to the tracked ``causal_bias`` buffer attribute.

        Args:
            value: Replacement causal bias tensor or ``None``.
        """
        self.causal_bias = value

    def _serialize_common_attention_fields(self) -> ConfigDict:
        """Serialize shared attention hyperparameters for ``get_config``.

        Returns:
            ConfigDict: Serialized ``output_shape`` and ``attention_axes`` entries.
        """
        out_shape_cfg: ConfigValue = (
            [d for d in self.output_shape_tuple]
            if isinstance(self.output_shape_tuple, tuple)
            else self.output_shape_tuple
        )
        axes_cfg: ConfigValue = (
            self.attention_axes
            if isinstance(self.attention_axes, int) or self.attention_axes is None
            else [int(a) for a in self.attention_axes]
        )
        return {
            "output_shape": out_shape_cfg,
            "attention_axes": axes_cfg,
        }

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``MultiHeadAttention``.

        Returns:
            ConfigDict: Layer configuration dictionary.
        """
        config = super().get_config()
        config.update(self._serialize_common_attention_fields())
        config.update(
            {
                "trainable": self.trainable,
                "num_heads": self.num_heads,
                "key_dim": self.key_dim,
                "value_dim": self.value_dim,
                "dropout": self.dropout,
                "use_bias": self.use_bias,
                "sliding_window": self.sliding_window,
                "flash_attention": self.flash_attention,
                "use_gate": self.use_gate,
                "seed": self.seed,
                "use_causal_mask": self.use_causal_mask,
                "max_seq_len": self.max_seq_len,
            }
        )
        return config

    def _resolve_causal_buffer_extents(
        self,
        q_shape: ShapeTuple,
        k_shape: ShapeTuple,
    ) -> tuple[int, int]:
        """Determine initial ``(max_T, max_S)`` buffer extents for ``causal_bias`` during ``build``.

        Args:
            q_shape: Query input shape tuple.
            k_shape: Key input shape tuple.

        Returns:
            tuple[int, int]: Positive ``(max_T, max_S)`` allocation extents.
        """
        q_t = q_shape[-2] if len(q_shape) >= 2 else None
        k_s = k_shape[-2] if len(k_shape) >= 2 else None
        if self.max_seq_len != 2048:
            cap_t = max(self.max_seq_len, q_t if isinstance(q_t, int) and q_t > 0 else 0)
            cap_s = max(self.max_seq_len, k_s if isinstance(k_s, int) and k_s > 0 else 0)
            return cap_t, cap_s
        cap_t = q_t if isinstance(q_t, int) and q_t > 0 else 64
        cap_s = k_s if isinstance(k_s, int) and k_s > 0 else 64
        return cap_t, cap_s

    def _apply_causal_bias(self, attention_scores: EvaluatedTensor) -> EvaluatedTensor:
        """Apply sliced non-trainable ``causal_bias`` buffer to ``attention_scores``.

        Args:
            attention_scores: Unnormalized attention logits of shape ``(..., H, T, S)``.

        Returns:
            EvaluatedTensor: Causally masked attention logits.
        """
        sc_shape = attention_scores.shape or ()
        sc_rank = len(sc_shape)
        raw_t = sc_shape[sc_rank - 2]
        raw_s = sc_shape[sc_rank - 1]
        need_t = (
            raw_t if isinstance(raw_t, int) and not isinstance(raw_t, bool) and raw_t > 0 else 64
        )
        need_s = (
            raw_s if isinstance(raw_s, int) and not isinstance(raw_s, bool) and raw_s > 0 else 64
        )
        if self.causal_bias is None:
            self.causal_bias = self.add_weight(
                shape=(1, 1, need_t, need_s),
                initializer=_build_causal_bias_tensor(need_t, need_s),
                trainable=False,
                name="causal_bias",
            )
        elif not global_tracing_state.is_tracing and not (
            isinstance(attention_scores, KerasTensor) and attention_scores.is_keras_symbolic
        ):
            cur_cb = _to_tensor(self.causal_bias)
            cur_cb_shape = cur_cb.shape or ()
            cb_t = cur_cb_shape[2] if len(cur_cb_shape) > 2 else None
            cb_s = cur_cb_shape[3] if len(cur_cb_shape) > 3 else None
            cur_t = cb_t if isinstance(cb_t, int) and not isinstance(cb_t, bool) else 0
            cur_s = cb_s if isinstance(cb_s, int) and not isinstance(cb_s, bool) else 0
            if need_t > cur_t or need_s > cur_s:
                grow_t = max(cur_t, need_t)
                grow_s = max(cur_s, need_s)
                self.causal_bias = _build_causal_bias_tensor(grow_t, grow_s)
        sliced_cb = _slice_buffer_axes(
            self.causal_bias,
            attention_scores,
            ((2, sc_rank - 2, 0), (3, sc_rank - 1, 0)),
        )
        return ops.add(attention_scores, sliced_cb)

    def _resolve_build_shape(
        self,
        inputs: NestedTensorLike,
        args: tuple[TensorLike, ...],
        kwargs: Mapping[str, ConfigValue | TensorLike],
    ) -> NestedShapeLike:
        """Resolve ``(query_shape, value_shape, key_shape)`` when ``value`` or ``key`` is supplied.

        Args:
            inputs: Primary ``query`` tensor.
            args: Optional positional ``(value,)`` or ``(value, key)`` tensors.
            kwargs: Optional keyword ``value`` / ``key`` arguments.

        Returns:
            NestedShapeLike: Single query shape tuple or ``(query_shape, value_shape, key_shape)``.
        """
        if bool(kwargs.get("use_causal_mask", False)) or bool(kwargs.get("is_causal", False)):
            self._allocate_causal_bias = True
        q_s: ShapeTuple = (
            parse_shape(inputs.shape) if isinstance(inputs, ShapeCarrierProtocol) else ()
        )
        v_arg: ConfigValue | TensorLike = args[0] if len(args) >= 1 else kwargs.get("value")
        k_arg: ConfigValue | TensorLike = args[1] if len(args) >= 2 else kwargs.get("key")
        if v_arg is None and k_arg is None:
            return q_s if q_s else None
        v_s: ShapeTuple = (
            parse_shape(v_arg.shape) if isinstance(v_arg, ShapeCarrierProtocol) else q_s
        )
        k_s: ShapeTuple = (
            parse_shape(k_arg.shape) if isinstance(k_arg, ShapeCarrierProtocol) else v_s
        )
        return (q_s, v_s, k_s)

    def build(self, input_shape: NestedShapeLike) -> None:
        """Build the query, key, value, and output ``EinsumDense`` projection layers and causal buffer.

        Args:
            input_shape: Shape tuple of the query tensor or tuple of input shape tuples.
        """
        q_shape, v_shape, k_shape = _extract_qvk_shapes(input_shape)

        out_dim = (
            (q_shape[-1] if len(q_shape) > 0 else None)
            if self.output_shape_tuple is None
            else (
                self.output_shape_tuple[-1]
                if isinstance(self.output_shape_tuple, tuple)
                else self.output_shape_tuple
            )
        )

        query_dense = EinsumDense(
            equation="...X,XHD->...HD",
            output_shape=(self.num_heads, self.key_dim),
            bias_axes="HD" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="query",
        )
        key_dense = EinsumDense(
            equation="...X,XHD->...HD",
            output_shape=(self.num_heads, self.key_dim),
            bias_axes="HD" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="key",
        )
        value_dense = EinsumDense(
            equation="...X,XHD->...HD",
            output_shape=(self.num_heads, self.value_dim),
            bias_axes="HD" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="value",
        )
        output_dense = EinsumDense(
            equation="...HD,HDO->...O",
            output_shape=(out_dim,),
            bias_axes="O" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="attention_output",
        )
        query_dense.build(q_shape)
        key_dense.build(k_shape)
        value_dense.build(v_shape)

        out_shape_input: ShapeTuple = tuple(q_shape[:-1]) + (self.num_heads, self.value_dim)
        output_dense.build(out_shape_input)
        self._query_dense = query_dense
        self._key_dense = key_dense
        self._value_dense = value_dense
        self._output_dense = output_dense
        self.query_dense = query_dense
        self.key_dense = key_dense
        self.value_dense = value_dense
        self.output_dense = output_dense
        if self.use_causal_mask or self._allocate_causal_bias:
            cap_t, cap_s = self._resolve_causal_buffer_extents(q_shape, k_shape)
            self.causal_bias = self.add_weight(
                shape=(1, 1, cap_t, cap_s),
                initializer=_build_causal_bias_tensor(cap_t, cap_s),
                trainable=False,
                name="causal_bias",
            )
        self.built = True

    def call(
        self,
        query: NestedTensorLike = None,
        /,
        value: TensorLike | ConfigValue = None,
        key: TensorLike | ConfigValue = None,
        attention_mask: TensorLike | ConfigValue = None,
        return_attention_scores: bool | ConfigValue | TensorLike = False,
        training: bool | ConfigValue | TensorLike | None = False,
        use_causal_mask: bool | ConfigValue | TensorLike = False,
        *args: TensorLike,
        **kwargs: NestedTensorLike | ConfigValue,
    ) -> TensorLike:
        """Compute scaled dot-product multi-head attention.

        Args:
            query: Query tensor of shape ``(B, T, dim)``.
            value: Value tensor of shape ``(B, S, dim)``.
            key: Optional key tensor of shape ``(B, S, dim)``; defaults to ``value``.
            attention_mask: Optional additive or boolean attention mask.
            return_attention_scores: Whether to also return attention weight scores.
            training: Whether the layer is executing in training mode.
            use_causal_mask: Whether to apply a lower-triangular causal mask.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Attention output tensor, or ``(attention_output, attention_scores)``.
        """
        _ = args
        q_raw = kwargs.get("query", kwargs.get("inputs")) if query is None else query
        q_t = _as_eval_tensor(q_raw)
        v_t = q_t if value is None else _as_eval_tensor(value)
        k_t = v_t if key is None else _as_eval_tensor(key)

        q_proj = _to_tensor(self._query_dense(q_t)) if self._query_dense is not None else q_t
        k_proj = _to_tensor(self._key_dense(k_t)) if self._key_dense is not None else k_t
        v_proj = _to_tensor(self._value_dense(v_t)) if self._value_dense is not None else v_t

        letters = string.ascii_lowercase
        b_dims = len(parse_shape(q_proj.shape)) - 3
        b_str = letters[:b_dims]
        nxt = letters[b_dims:]
        t_str, h_str, d_str, s_str = nxt[0], nxt[1], nxt[2], nxt[3]

        eq_scores = (
            f"{b_str}{t_str}{h_str}{d_str},{b_str}{s_str}{h_str}{d_str}"
            f"->{b_str}{h_str}{t_str}{s_str}"
        )
        attention_scores = ops.einsum(eq_scores, q_proj, k_proj)
        attention_scores = ops.multiply(
            attention_scores, _to_tensor(1.0 / math.sqrt(float(self.key_dim)))
        )

        if bool(use_causal_mask) or self.use_causal_mask:
            attention_scores = self._apply_causal_bias(attention_scores)

        if attention_mask is not None:
            att_mask_t = _as_eval_tensor(attention_mask)
            if standardize_dtype(att_mask_t.dtype) != "float32":
                att_mask_t = ops.cast(att_mask_t, "float32")
            attention_scores = ops.add(attention_scores, att_mask_t)

        attention_scores = ops.softmax(attention_scores, axis=-1)
        if bool(training) and self.dropout > 0.0:
            attention_scores = ops.dropout(attention_scores, self.dropout, seed=self.seed)

        eq_out = (
            f"{b_str}{h_str}{t_str}{s_str},{b_str}{s_str}{h_str}{d_str}"
            f"->{b_str}{t_str}{h_str}{d_str}"
        )
        att_inter = ops.einsum(eq_out, attention_scores, v_proj)

        attention_output = (
            self._output_dense(att_inter) if self._output_dense is not None else att_inter
        )

        if bool(return_attention_scores):
            return _wrap(attention_output), _wrap(attention_scores)
        return _wrap(attention_output)


class GroupQueryAttention(MultiHeadAttention):
    """Grouped Query Attention (GQA) layer sharing key/value heads across query groups."""

    query_norm: RMSNormalization | None = None
    key_norm: RMSNormalization | None = None
    rotary_embedding: RotaryEmbedding | None = None

    def __init__(
        self,
        head_dim: int,
        num_query_heads: int,
        num_key_value_heads: int,
        dropout: float = 0.0,
        use_bias: bool = True,
        sliding_window: int | None = None,
        flash_attention: bool | None = None,
        kernel_initializer: InitializerSpec = "glorot_uniform",
        bias_initializer: InitializerSpec = "zeros",
        kernel_regularizer: RegularizerSpec = None,
        bias_regularizer: RegularizerSpec = None,
        activity_regularizer: RegularizerSpec = None,
        kernel_constraint: ConstraintSpec = None,
        bias_constraint: ConstraintSpec = None,
        use_gate: bool = False,
        seed: int | None = None,
        num_heads: int | None = None,
        key_dim: int | None = None,
        value_dim: int | None = None,
        output_shape: ShapeTuple | int | None = None,
        attention_axes: int | Sequence[int] | None = None,
        use_qk_norm: bool = False,
        qk_norm_epsilon: float = 1e-6,
        qk_zero_centered_rmsnorm: bool = False,
        rope_theta: float | None = None,
        max_seq_len: int = 2048,
        use_causal_mask: bool = False,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the GroupQueryAttention layer.

        Args:
            head_dim: Size of each attention head for query and key.
            num_query_heads: Total number of query attention heads.
            num_key_value_heads: Number of key/value attention heads; must divide ``num_query_heads``.
            dropout: Dropout probability on attention weights.
            use_bias: Whether projection dense layers include bias vectors.
            sliding_window: Optional sliding attention window size.
            flash_attention: Whether to enable flash attention when supported.
            kernel_initializer: Initializer for projection kernels.
            bias_initializer: Initializer for projection biases.
            kernel_regularizer: Regularizer for projection kernels.
            bias_regularizer: Regularizer for projection biases.
            activity_regularizer: Regularizer for layer output activity.
            kernel_constraint: Constraint for projection kernels.
            bias_constraint: Constraint for projection biases.
            use_gate: Whether to apply gating on attention outputs.
            seed: Optional random seed for dropout.
            num_heads: Optional alias for ``num_query_heads``.
            key_dim: Optional alias for ``head_dim``.
            value_dim: Size of each attention head for value; defaults to ``head_dim``.
            output_shape: Expected non-batch output feature shape.
            attention_axes: Axes over which attention is applied.
            use_qk_norm: Whether to apply per-head ``RMSNormalization`` to projected queries and keys.
            qk_norm_epsilon: Numerical stability epsilon for QK ``RMSNormalization``.
            qk_zero_centered_rmsnorm: Whether QK ``RMSNormalization`` uses zero-centered ``(1 + gamma)`` scaling.
            rope_theta: Optional RoPE base wavelength; when provided, applies ``RotaryEmbedding`` to queries and keys.
            max_seq_len: Maximum pre-allocated sequence length for RoPE and causal bias caches.
            use_causal_mask: Whether to pre-allocate and apply a causal mask buffer by default.
            **kwargs: Base layer keyword arguments.
        """
        resolved_heads = int(num_heads) if num_heads is not None else int(num_query_heads)
        resolved_key_dim = int(key_dim) if key_dim is not None else int(head_dim)
        super().__init__(
            num_heads=resolved_heads,
            key_dim=resolved_key_dim,
            value_dim=value_dim,
            dropout=dropout,
            use_bias=use_bias,
            output_shape=output_shape,
            attention_axes=attention_axes,
            sliding_window=sliding_window,
            flash_attention=flash_attention,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            activity_regularizer=activity_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            use_gate=use_gate,
            seed=seed,
            use_causal_mask=use_causal_mask,
            max_seq_len=max_seq_len,
            **kwargs,
        )
        self.head_dim = resolved_key_dim
        self.num_query_heads = resolved_heads
        self.num_key_value_heads = int(num_key_value_heads)
        self.use_qk_norm: bool = bool(use_qk_norm)
        self.qk_norm_epsilon: float = float(qk_norm_epsilon)
        self.qk_zero_centered_rmsnorm: bool = bool(qk_zero_centered_rmsnorm)
        self.rope_theta: float | None = float(rope_theta) if rope_theta is not None else None
        self.query_norm: RMSNormalization | None = None
        self.key_norm: RMSNormalization | None = None
        self.rotary_embedding: RotaryEmbedding | None = None
        self.kv_repeat_zeros: TensorLike | None = None
        if self.num_heads % self.num_key_value_heads != 0:
            raise ZeroKerasValueError(
                ConfigurationFault(
                    component="GroupQueryAttention",
                    parameter="num_key_value_heads",
                    reason=(
                        f"num_heads ({self.num_heads}) must be divisible by "
                        f"num_key_value_heads ({self.num_key_value_heads})"
                    ),
                )
            )

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``GroupQueryAttention``.

        Returns:
            ConfigDict: Layer configuration dictionary.
        """
        config = Layer.get_config(self)
        config.update(self._serialize_common_attention_fields())
        config.update(
            {
                "trainable": self.trainable,
                "head_dim": self.key_dim,
                "num_query_heads": self.num_query_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "value_dim": self.value_dim,
                "dropout": self.dropout,
                "use_bias": self.use_bias,
                "sliding_window": self.sliding_window,
                "flash_attention": self.flash_attention,
                "use_gate": self.use_gate,
                "seed": self.seed,
                "use_qk_norm": self.use_qk_norm,
                "qk_norm_epsilon": self.qk_norm_epsilon,
                "qk_zero_centered_rmsnorm": self.qk_zero_centered_rmsnorm,
                "rope_theta": self.rope_theta,
                "max_seq_len": self.max_seq_len,
                "use_causal_mask": self.use_causal_mask,
            }
        )
        return config

    def build(self, input_shape: NestedShapeLike) -> None:
        """Build the grouped projections, optional QK-RMSNorms, RoPE caches, and causal bias buffer.

        Args:
            input_shape: Shape tuple of the query tensor or sequence of input shape tuples.
        """
        if input_shape is None:
            return
        q_shape, v_shape, k_shape = _extract_qvk_shapes(input_shape)

        out_dim = (
            (q_shape[-1] if len(q_shape) > 0 else None)
            if self.output_shape_tuple is None
            else (
                self.output_shape_tuple[-1]
                if isinstance(self.output_shape_tuple, tuple)
                else self.output_shape_tuple
            )
        )

        query_dense = EinsumDense(
            equation="...X,XHD->...HD",
            output_shape=(self.num_heads, self.key_dim),
            bias_axes="HD" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="query",
        )
        key_dense = EinsumDense(
            equation="...X,XHD->...HD",
            output_shape=(self.num_key_value_heads, self.key_dim),
            bias_axes="HD" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="key",
        )
        value_dense = EinsumDense(
            equation="...X,XHD->...HD",
            output_shape=(self.num_key_value_heads, self.value_dim),
            bias_axes="HD" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="value",
        )
        output_dense = EinsumDense(
            equation="...HD,HDO->...O",
            output_shape=(out_dim,),
            bias_axes="O" if self.use_bias else None,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            kernel_regularizer=self.kernel_regularizer,
            bias_regularizer=self.bias_regularizer,
            kernel_constraint=self.kernel_constraint,
            bias_constraint=self.bias_constraint,
            name="attention_output",
        )
        query_dense.build(q_shape)
        key_dense.build(k_shape)
        value_dense.build(v_shape)

        q_proj_shape: ShapeTuple = tuple(q_shape[:-1]) + (self.num_heads, self.key_dim)
        k_proj_shape: ShapeTuple = tuple(k_shape[:-1]) + (self.num_key_value_heads, self.key_dim)
        out_shape_input: ShapeTuple = tuple(q_shape[:-1]) + (self.num_heads, self.value_dim)
        output_dense.build(out_shape_input)
        self._query_dense = query_dense
        self._key_dense = key_dense
        self._value_dense = value_dense
        self._output_dense = output_dense
        self.query_dense = query_dense
        self.key_dense = key_dense
        self.value_dense = value_dense
        self.output_dense = output_dense

        if self.use_qk_norm:
            q_norm = RMSNormalization(
                axis=-1,
                epsilon=self.qk_norm_epsilon,
                zero_centered=self.qk_zero_centered_rmsnorm,
                name="query_norm",
            )
            k_norm = RMSNormalization(
                axis=-1,
                epsilon=self.qk_norm_epsilon,
                zero_centered=self.qk_zero_centered_rmsnorm,
                name="key_norm",
            )
            q_norm.build(q_proj_shape)
            k_norm.build(k_proj_shape)
            self.query_norm = q_norm
            self.key_norm = k_norm

        if self.rope_theta is not None:
            proj_rank = len(q_proj_shape)
            seq_ax = max(0, proj_rank - 3)
            rope = RotaryEmbedding(
                max_wavelength=self.rope_theta,
                sequence_axis=seq_ax,
                feature_axis=-1,
                max_seq_len=self.max_seq_len,
                name="rotary_embedding",
            )
            rope.build(q_proj_shape)
            self.rotary_embedding = rope

        num_repeats_build = self.num_heads // self.num_key_value_heads
        if num_repeats_build > 1:
            lead_ones = tuple(1 for _ in range(max(0, len(k_proj_shape) - 2)))
            self.kv_repeat_zeros = self.add_weight(
                shape=(*lead_ones, 1, num_repeats_build, 1),
                initializer="zeros",
                trainable=False,
                name="kv_repeat_zeros",
            )

        if self.use_causal_mask or self._allocate_causal_bias:
            cap_t, cap_s = self._resolve_causal_buffer_extents(q_shape, k_shape)
            self.causal_bias = self.add_weight(
                shape=(1, 1, cap_t, cap_s),
                initializer=_build_causal_bias_tensor(cap_t, cap_s),
                trainable=False,
                name="causal_bias",
            )

        self.built = True

    def call(
        self,
        query: NestedTensorLike = None,
        /,
        value: TensorLike | ConfigValue = None,
        key: TensorLike | ConfigValue = None,
        attention_mask: TensorLike | ConfigValue = None,
        return_attention_scores: bool | ConfigValue | TensorLike = False,
        training: bool | ConfigValue | TensorLike | None = False,
        use_causal_mask: bool | ConfigValue | TensorLike = False,
        *args: TensorLike,
        **kwargs: NestedTensorLike | ConfigValue,
    ) -> TensorLike:
        """Compute grouped-query scaled dot-product attention with optional QK-RMSNorm, RoPE, and causal buffer mask.

        Args:
            query: Query tensor of shape ``(B, T, dim)``.
            value: Value tensor of shape ``(B, S, dim)``.
            key: Optional key tensor of shape ``(B, S, dim)``; defaults to ``value``.
            attention_mask: Optional attention mask tensor.
            return_attention_scores: Whether to also return attention weight scores.
            training: Whether the layer is executing in training mode.
            use_causal_mask: Whether to apply a lower-triangular causal mask.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            TensorLike: Attention output tensor, or ``(attention_output, attention_scores)``.
        """
        _ = args
        q_raw = kwargs.get("query", kwargs.get("inputs")) if query is None else query
        if q_raw is None:
            zero_t = as_eager_tensor(0.0)
            return (zero_t, zero_t) if bool(return_attention_scores) else zero_t

        q_t = _as_eval_tensor(q_raw)
        v_t = q_t if value is None else _as_eval_tensor(value)
        k_t = v_t if key is None else _as_eval_tensor(key)

        q_proj = _to_tensor(self._query_dense(q_t)) if self._query_dense is not None else q_t
        k_proj = _to_tensor(self._key_dense(k_t)) if self._key_dense is not None else k_t
        v_proj = _to_tensor(self._value_dense(v_t)) if self._value_dense is not None else v_t

        if self.use_qk_norm and self.query_norm is not None and self.key_norm is not None:
            q_proj = _to_tensor(self.query_norm(q_proj))
            k_proj = _to_tensor(self.key_norm(k_proj))

        if self.rope_theta is not None and self.rotary_embedding is not None:
            q_proj = _to_tensor(self.rotary_embedding(q_proj))
            k_proj = _to_tensor(self.rotary_embedding(k_proj))

        num_repeats = self.num_heads // self.num_key_value_heads
        if num_repeats > 1:
            k_raw_s = k_proj.shape or ()
            v_raw_s = v_proj.shape or ()
            k_conc = [
                d for d in k_raw_s if isinstance(d, int) and not isinstance(d, bool) and d > 0
            ]
            v_conc = [
                d for d in v_raw_s if isinstance(d, int) and not isinstance(d, bool) and d > 0
            ]
            is_sym_kv = isinstance(k_proj, KerasTensor) and k_proj.is_keras_symbolic
            if (
                not is_sym_kv
                and self.kv_repeat_zeros is not None
                and len(k_conc) == len(k_raw_s)
                and len(v_conc) == len(v_raw_s)
                and len(k_conc) >= 2
            ):
                rep_zeros = _to_tensor(self.kv_repeat_zeros)
                k_dt = standardize_dtype(k_proj.dtype)
                if standardize_dtype(rep_zeros.dtype) != k_dt:
                    rep_zeros = ops.cast(rep_zeros, k_dt)
                k_exp = ops.reshape(k_proj, (*k_conc[:-2], self.num_key_value_heads, 1, k_conc[-1]))
                v_exp = ops.reshape(v_proj, (*v_conc[:-2], self.num_key_value_heads, 1, v_conc[-1]))
                k_proj = ops.reshape(
                    ops.add(k_exp, rep_zeros),
                    (*k_conc[:-2], self.num_heads, k_conc[-1]),
                )
                v_proj = ops.reshape(
                    ops.add(v_exp, rep_zeros),
                    (*v_conc[:-2], self.num_heads, v_conc[-1]),
                )
            elif global_tracing_state.is_tracing:
                kv_axis = len(k_raw_s) - 2 if len(k_raw_s) >= 2 else -2
                k_heads = [
                    k_proj[..., kv_i : kv_i + 1, :]
                    for kv_i in range(self.num_key_value_heads)
                    for _ in range(num_repeats)
                ]
                v_heads = [
                    v_proj[..., kv_i : kv_i + 1, :]
                    for kv_i in range(self.num_key_value_heads)
                    for _ in range(num_repeats)
                ]
                k_proj = ops.concatenate(k_heads, axis=kv_axis)
                v_proj = ops.concatenate(v_heads, axis=kv_axis)
            else:
                k_proj = ops.repeat(k_proj, num_repeats, axis=-2)
                v_proj = ops.repeat(v_proj, num_repeats, axis=-2)

        scale = 1.0 / math.sqrt(float(self.key_dim))

        letters = string.ascii_lowercase
        q_dims = parse_shape(q_proj.shape)
        b_dims = len(q_dims) - 3
        b_str = letters[:b_dims]
        nxt = letters[b_dims:]
        t_str, h_str, d_str, s_str = nxt[0], nxt[1], nxt[2], nxt[3]
        eq_scores = (
            f"{b_str}{t_str}{h_str}{d_str},{b_str}{s_str}{h_str}{d_str}"
            f"->{b_str}{h_str}{t_str}{s_str}"
        )
        attention_scores = ops.einsum(eq_scores, q_proj, k_proj)
        attention_scores = ops.multiply(attention_scores, scale)

        if attention_mask is not None:
            raw_mask = _as_eval_tensor(attention_mask)
            mask = (
                raw_mask
                if standardize_dtype(raw_mask.dtype) == "float32"
                else ops.cast(raw_mask, "float32")
            )
            attention_scores = ops.subtract(
                attention_scores,
                ops.multiply(1e9, ops.subtract(1.0, mask)),
            )

        if bool(use_causal_mask) or self.use_causal_mask:
            attention_scores = self._apply_causal_bias(attention_scores)

        attention_scores = ops.softmax(attention_scores, axis=-1)

        if bool(training) and self.dropout > 0.0:
            attention_scores = ops.dropout(attention_scores, self.dropout)

        eq_out = (
            f"{b_str}{h_str}{t_str}{s_str},{b_str}{s_str}{h_str}{d_str}"
            f"->{b_str}{t_str}{h_str}{d_str}"
        )
        att_inter = ops.einsum(eq_out, attention_scores, v_proj)
        attention_output = (
            self._output_dense(att_inter) if self._output_dense is not None else att_inter
        )

        if bool(return_attention_scores):
            return _wrap(attention_output), _wrap(attention_scores)
        return _wrap(attention_output)


GroupedQueryAttention = GroupQueryAttention
