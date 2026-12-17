"""Parametric ``FrontendDialectContract`` witness and law-verification suite for ``zero_keras``.

Implements ``KERAS_FRONTEND_CONTRACT`` connecting ``zero_keras`` tensors, dtypes, devices,
stateful OOP ``Layer`` modules, and ``SeedGenerator`` PRNG state to ``ml_switcheroo_compiler``'s
algebraic dialect conversion and state-lifting pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import inspect
import math
from typing import TypeVar

from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    ConvKernelLayout,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    permute_4d_conv_kernel,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.contracts.verification import materialize_archive_tensors
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    FrontendLiftFault,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_ir import AttributeValue, LogicalGraph, LogicalNode, resolve_canonical_op_domain
from ml_switcheroo_ir.typeclasses import (
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    STR_EQ,
    Validation,
)

from zero_keras import ops
from zero_keras.core_layers import Layer, NestedTensorLike, _TrackedEntry
from zero_keras.layers.core import Dense
from zero_keras.models import Functional
from zero_keras.ops.core import as_eager_tensor
from zero_keras.random import SeedGenerator
from zero_keras.tensors import KerasTensor, Variable
from zero_keras.typeclasses import (
    COMPILER_TENSOR_EQ,
    KERAS_DEVICE_CODEC,
    KERAS_DTYPE_CODEC,
    KERAS_TENSOR_EQ,
)
from zero_keras.types import (
    ConfigValue,
    LossesCarrierProtocol,
    TensorLike,
    ValueCarrierProtocol,
    parse_shape,
)
from zero_keras.utils.generic_utils import standardize_dtype


def _keras_tensor_to_compiler(kt: KerasTensor) -> Result[CompilerDomainError, Tensor]:
    """Lift a concrete ``KerasTensor`` into a canonical compiler ``Tensor``.

    Args:
        kt: Input ``KerasTensor``.

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok(Tensor)`` when concrete or materializable,
            or ``Err(FrontendLiftFault)`` when ``kt`` contains dynamic ``None`` dimensions.
    """
    target_dt = standardize_dtype(kt.dtype)
    if isinstance(kt.data, Tensor):
        if standardize_dtype(kt.data.dtype) == target_dt:
            return Ok(kt.data)
        return Ok(as_eager_tensor(ops.cast(kt.data, target_dt)))
    if kt.data is not None:
        return Ok(as_eager_tensor(kt.data, dtype=target_dt))
    raw_shape = kt.shape
    if not isinstance(raw_shape, (list, tuple)) or any(
        not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in raw_shape
    ):
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type="KerasTensor",
                reason=f"Cannot materialize unbacked symbolic KerasTensor with dynamic shape {raw_shape!r}.",
            )
        )
    concrete_shape = tuple(int(d) for d in raw_shape if isinstance(d, int))
    return Ok(as_eager_tensor(ops.zeros(concrete_shape, dtype=target_dt)))


def _compiler_tensor_to_keras(tensor: Tensor) -> Result[CompilerDomainError, KerasTensor]:
    """Wrap a canonical compiler ``Tensor`` into a concrete ``KerasTensor``.

    Args:
        tensor: Compiler ``Tensor`` instance.

    Returns:
        Result[CompilerDomainError, KerasTensor]: ``Ok(KerasTensor)`` preserving shape, dtype, and data.
    """
    return Ok(
        KerasTensor(
            shape=parse_shape(tensor.shape),
            dtype=standardize_dtype(tensor.dtype),
            data=tensor,
        )
    )


KERAS_TENSOR_ISO: CheckedIso[KerasTensor, Tensor] = CheckedIso(
    to_target=_keras_tensor_to_compiler,
    from_target=_compiler_tensor_to_keras,
)

_LayerT = TypeVar("_LayerT", bound=Layer)


def concretize_symbolic_keras_input(
    tensor: KerasTensor,
    *,
    default_batch_dim: int = 1,
) -> Result[CompilerDomainError, Tensor]:
    """Materialize a concrete or dynamic-batch symbolic ``KerasTensor`` into a zeroed compiler ``Tensor``.

    Preserves strict ``KERAS_TENSOR_ISO`` round-trip laws on concrete tensors while providing
    an explicit batch-concretizing helper that replaces dynamic ``None`` dimensions with
    ``default_batch_dim``.

    Args:
        tensor: Concrete or symbolic ``KerasTensor`` to lift into a compiler ``Tensor``.
        default_batch_dim: Positive integer size substituted for dynamic ``None`` dimensions.

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok(Tensor)`` on valid shape/dtype, or ``Err`` when
            ``default_batch_dim <= 0``, ``tensor.shape is None``, or dimensions are negative.
    """
    if default_batch_dim <= 0:
        return Err(
            InvariantViolationFault(
                subsystem="keras.tensor",
                invariant="positive_default_batch_dim",
                context=f"default_batch_dim must be >= 1, got {default_batch_dim}.",
            )
        )
    direct = _keras_tensor_to_compiler(tensor)
    if isinstance(direct, Ok):
        return direct
    raw_shape = tensor.shape
    if raw_shape is None:
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type="KerasTensor",
                reason="Cannot concretize unranked symbolic KerasTensor with shape=None.",
            )
        )
    concrete_dims: list[int] = []
    for d in raw_shape:
        if d is None:
            concrete_dims.append(int(default_batch_dim))
        elif not isinstance(d, int) or isinstance(d, bool) or d < 0:
            return Err(
                FrontendLiftFault(
                    source_span=None,
                    node_type="KerasTensor",
                    reason=f"Invalid dimension {d!r} in KerasTensor shape {raw_shape!r}.",
                )
            )
        else:
            concrete_dims.append(int(d))
    target_dt = standardize_dtype(tensor.dtype)
    with EagerMode():
        return Ok(as_eager_tensor(ops.zeros(tuple(concrete_dims), dtype=target_dt)))


def _seed_generators_equal(lhs: SeedGenerator, rhs: SeedGenerator) -> bool:
    """Compare two ``SeedGenerator`` instances by their normalized integer seed state.

    Args:
        lhs: Left ``SeedGenerator``.
        rhs: Right ``SeedGenerator``.

    Returns:
        bool: ``True`` if both carry equivalent integer seed states.
    """
    s_l = int(lhs.seed) if isinstance(lhs.seed, int) and not isinstance(lhs.seed, bool) else 0
    s_r = int(rhs.seed) if isinstance(rhs.seed, int) and not isinstance(rhs.seed, bool) else 0
    return s_l == s_r


SEED_GENERATOR_EQ: Eq[SeedGenerator] = Eq(eq=_seed_generators_equal)


def _split_seed_generator(
    gen: SeedGenerator,
    num: int,
) -> Result[CompilerDomainError, tuple[SeedGenerator, ...]]:
    """Purely split ``gen`` into ``num`` deterministic child ``SeedGenerator`` instances.

    Args:
        gen: Source ``SeedGenerator`` (never mutated).
        num: Number of derived sub-generators to produce (must be ``>= 1``).

    Returns:
        Result[CompilerDomainError, tuple[SeedGenerator, ...]]: ``Ok`` tuple of ``num`` generators,
            or ``Err(InvariantViolationFault)`` if ``num <= 0``.
    """
    if num <= 0:
        return Err(
            InvariantViolationFault(
                subsystem="keras.rng",
                invariant="split_count_positive",
                context=f"Requested split count {num} <= 0",
            )
        )
    base = int(gen.seed) if isinstance(gen.seed, int) and not isinstance(gen.seed, bool) else 0
    derived = tuple(
        SeedGenerator(seed=((base + idx + 1) * 1103515245 + 12345) & 0x7FFFFFFF)
        for idx in range(num)
    )
    return Ok(derived)


def _seed_generator_to_canonical(gen: SeedGenerator) -> Result[CompilerDomainError, Tensor]:
    """Purely encode a ``SeedGenerator`` into a 2-element ``int32`` canonical seed ``Tensor``.

    Args:
        gen: Source ``SeedGenerator`` (never mutated).

    Returns:
        Result[CompilerDomainError, Tensor]: ``Ok(Tensor)`` of shape ``(2,)`` and dtype ``int32``.
    """
    base = int(gen.seed) if isinstance(gen.seed, int) and not isinstance(gen.seed, bool) else 0
    return Ok(as_eager_tensor([base, 0], dtype="int32"))


def _seed_generator_from_canonical(
    seed_tensor: Tensor,
) -> Result[CompilerDomainError, SeedGenerator]:
    """Decode a canonical seed ``Tensor`` back into a ``SeedGenerator``.

    Args:
        seed_tensor: Canonical seed ``Tensor`` (non-empty integer tensor).

    Returns:
        Result[CompilerDomainError, SeedGenerator]: ``Ok(SeedGenerator)`` or ``Err(InvariantViolationFault)``.
    """
    flat = as_eager_tensor(ops.ravel(seed_tensor))
    dim0 = flat.shape[0] if len(flat.shape) > 0 else 0
    count = int(dim0) if isinstance(dim0, int) else 0
    if count == 0:
        return Err(
            InvariantViolationFault(
                subsystem="keras.rng",
                invariant="non_empty_canonical_seed",
                context=f"Empty seed tensor with shape {seed_tensor.shape!r}",
            )
        )
    seed_val = int(float(ops.get_item(flat, 0).item()))
    return Ok(SeedGenerator(seed=seed_val))


KERAS_RNG_DISCIPLINE: RNGDisciplineWitness[SeedGenerator] = RNGDisciplineWitness(
    split_key=_split_seed_generator,
    to_canonical_seed=_seed_generator_to_canonical,
    from_canonical_seed=_seed_generator_from_canonical,
)


def _extract_var_tensor(var: TensorLike) -> Tensor:
    """Extract a concrete or traced compiler ``Tensor`` from a ``Variable`` or tensor carrier.

    Args:
        var: Variable or tensor instance.

    Returns:
        Tensor: Compiler ``Tensor``.
    """
    if isinstance(var, Tensor):
        return var
    if isinstance(var, ValueCarrierProtocol) and var.value is not None:
        return var.value if isinstance(var.value, Tensor) else as_eager_tensor(var.value)
    return as_eager_tensor(var)


def _output_to_tensor_tree(raw: NestedTensorLike) -> Result[CompilerDomainError, TensorTree]:
    """Convert a layer forward return value into a strict ``TensorTree``.

    Args:
        raw: Layer forward output (tensor, sequence of tensors, or mapping).

    Returns:
        Result[CompilerDomainError, TensorTree]: Validated ``TensorTree`` or ``Err(FrontendLiftFault)``.
    """
    if isinstance(raw, Tensor):
        return Ok(raw)
    if isinstance(raw, KerasTensor):
        return _keras_tensor_to_compiler(raw)
    if isinstance(raw, Mapping):
        out_map: dict[str, TensorTree] = {}
        for k, v in raw.items():
            sub = _output_to_tensor_tree(v)
            if isinstance(sub, Err):
                return sub
            out_map[str(k)] = sub.value
        return Ok(out_map)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out_list: list[TensorTree] = []
        for item in raw:
            sub = _output_to_tensor_tree(item)
            if isinstance(sub, Err):
                return sub
            out_list.append(sub.value)
        return Ok(tuple(out_list))
    if raw is None:
        return Err(
            FrontendLiftFault(
                source_span=None,
                node_type="NoneType",
                reason="Layer forward pass returned None instead of a TensorTree.",
            )
        )
    return Ok(as_eager_tensor(raw))


def _tensor_tree_to_nested_tensor(tree: TensorTree) -> TensorLike:
    """Convert a ``TensorTree`` back into a ``zero_keras`` ``TensorLike`` structure.

    Args:
        tree: Input ``TensorTree`` (single ``Tensor``, sequence, or mapping).

    Returns:
        TensorLike: Unpacked ``Tensor`` or nested list of tensors.
    """
    if isinstance(tree, Tensor):
        return tree
    if isinstance(tree, Mapping):
        return [_tensor_tree_to_nested_tensor(tree[k]) for k in sorted(tree.keys())]
    return [_tensor_tree_to_nested_tensor(item) for item in tree]


def _collect_nested_leaves(
    node: TensorTree,
    path: str,
    acc: list[Tensor],
) -> Result[CompilerDomainError, None]:
    """Collect ``Tensor`` leaves from a nested ``TensorTree`` while rejecting empty sub-containers.

    Args:
        node: Current ``TensorTree`` node.
        path: Diagnostic path string for error messages.
        acc: Mutable accumulator of ``Tensor`` leaves.

    Returns:
        Result[CompilerDomainError, None]: ``Ok(None)`` when all leaves are ``Tensor``, else ``Err``.
    """
    if isinstance(node, Tensor):
        acc.append(node)
        return Ok(None)
    if isinstance(node, Mapping):
        if len(node) == 0:
            return Err(
                InvariantViolationFault(
                    subsystem="keras.functionalize",
                    invariant="leaf_is_tensor",
                    context=f"Empty mapping instead of Tensor leaf at {path}.",
                )
            )
        for k in sorted(node.keys()):
            sub_res = _collect_nested_leaves(node[k], f"{path}[{k!r}]", acc)
            if isinstance(sub_res, Err):
                return sub_res
        return Ok(None)
    if len(node) == 0:
        return Err(
            InvariantViolationFault(
                subsystem="keras.functionalize",
                invariant="leaf_is_tensor",
                context=f"Empty sequence instead of Tensor leaf at {path}.",
            )
        )
    for idx, item in enumerate(node):
        sub_res = _collect_nested_leaves(item, f"{path}[{idx}]", acc)
        if isinstance(sub_res, Err):
            return sub_res
    return Ok(None)


def _extract_state_tree_leaves(
    tree: TensorTree,
    prefix: str,
    expected_count: int,
    arity_invariant: str,
    tree_label: str,
) -> Result[CompilerDomainError, tuple[Tensor, ...]]:
    """Extract ordered ``Tensor`` leaves from flat ``prefix_<i>`` or nested ``Mapping`` state trees.

    Args:
        tree: Candidate parameter or buffer ``TensorTree``.
        prefix: Canonical flat key prefix (``"param"`` or ``"buffer"``).
        expected_count: Expected number of leaf tensors.
        arity_invariant: Invariant identifier on arity mismatch.
        tree_label: Diagnostic label (``"params"`` or ``"buffers"``).

    Returns:
        Result[CompilerDomainError, tuple[Tensor, ...]]: Ordered leaf tuple or ``Err``.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem="keras.functionalize",
                invariant="mapping_state_trees",
                context="Expected Mapping TensorTrees for trainable_params and non_trainable_buffers.",
            )
        )
    if expected_count == 0 and len(tree) == 0:
        return Ok(())

    expected_flat_keys = [f"{prefix}_{idx}" for idx in range(expected_count)]
    if len(tree) == expected_count and all(k in tree for k in expected_flat_keys):
        flat_leaves: list[Tensor] = []
        for k in expected_flat_keys:
            val = tree[k]
            if not isinstance(val, Tensor):
                return Err(
                    InvariantViolationFault(
                        subsystem="keras.functionalize",
                        invariant="leaf_is_tensor",
                        context=f"Missing Tensor at {tree_label}[{k!r}].",
                    )
                )
            flat_leaves.append(val)
        return Ok(tuple(flat_leaves))

    nested_leaves: list[Tensor] = []
    for k in sorted(tree.keys()):
        res = _collect_nested_leaves(tree[k], f"{tree_label}[{k!r}]", nested_leaves)
        if isinstance(res, Err):
            if len(tree) != expected_count:
                break
            return res
    if len(nested_leaves) != expected_count:
        return Err(
            InvariantViolationFault(
                subsystem="keras.functionalize",
                invariant=arity_invariant,
                context=f"Expected {expected_count} {tree_label}, got {len(nested_leaves)}.",
            )
        )
    return Ok(tuple(nested_leaves))


def _collect_layer_hierarchy(root: Layer) -> list[Layer]:
    """Collect ``root`` and all recursively reachable child ``Layer`` instances.

    Args:
        root: Top-level ``Layer`` or ``Model`` instance.

    Returns:
        list[Layer]: Deduplicated list of ``Layer`` objects in pre-order traversal.
    """
    visited: set[int] = set()
    ordered: list[Layer] = []

    def _walk(cur: Layer) -> None:
        """Visit ``cur`` and its direct sublayers recursively.

        Args:
            cur: Current ``Layer`` node.
        """
        cid = id(cur)
        if cid in visited:
            return
        visited.add(cid)
        ordered.append(cur)
        for child in cur._iter_sublayers():
            _walk(child)

    _walk(root)
    return ordered


def _rebind_tracked_container(
    entry: _TrackedEntry,
    replacements: Mapping[int, Tensor],
) -> tuple[bool, _TrackedEntry]:
    """Replace weight tensor objects inside ``entry`` by object identity without mutation.

    Args:
        entry: Tracked attribute value on a cloned ``Layer``.
        replacements: Mapping from ``id(old_weight)`` to replacement ``Tensor``.

    Returns:
        tuple[bool, _TrackedEntry]: ``(was_modified, updated_entry)``.
    """
    if id(entry) in replacements:
        return True, replacements[id(entry)]
    if isinstance(entry, list):
        changed_l = False
        new_list: list[Layer | LossesCarrierProtocol | TensorLike | ConfigValue] = []
        for item in entry:
            if id(item) in replacements:
                changed_l = True
                new_list.append(replacements[id(item)])
            else:
                new_list.append(item)
        return (True, new_list) if changed_l else (False, entry)
    if isinstance(entry, tuple):
        changed_t = False
        new_items: list[Layer | LossesCarrierProtocol | TensorLike | ConfigValue] = []
        for item in entry:
            if id(item) in replacements:
                changed_t = True
                new_items.append(replacements[id(item)])
            else:
                new_items.append(item)
        return (True, tuple(new_items)) if changed_t else (False, entry)
    if isinstance(entry, Mapping):
        changed_m = False
        new_map: dict[str, Layer | LossesCarrierProtocol | TensorLike | ConfigValue] = {}
        for k, item in entry.items():
            if id(item) in replacements:
                changed_m = True
                new_map[k] = replacements[id(item)]
            else:
                new_map[k] = item
        return (True, new_map) if changed_m else (False, entry)
    return False, entry


def _rebind_layer_weight_slots(
    cloned: Layer,
    trainable_params: Sequence[Tensor],
    non_trainable_buffers: Sequence[Tensor],
) -> None:
    """Functionally rebind weight slots on ``cloned`` and its sublayers without ``__setitem__``.

    Avoids ``CompilerTensor.__setitem__`` and lazy random initialization so ``_reconstruct``
    executes safely inside AoT ``TracerSession`` tracing when ``ProxyTensor`` leaves are bound.

    Args:
        cloned: Deep-copied ``Layer`` or ``Model`` hierarchy.
        trainable_params: Replacement trainable ``Tensor`` leaves in ``cloned.trainable_variables`` order.
        non_trainable_buffers: Replacement buffer ``Tensor`` leaves in ``cloned.non_trainable_variables`` order.
    """
    replacements: dict[int, Tensor] = {}
    for old_w, new_t in zip(cloned.trainable_variables, trainable_params):
        if isinstance(old_w, Variable):
            old_w.value = new_t
        else:
            replacements[id(old_w)] = new_t

    for old_b, new_t in zip(cloned.non_trainable_variables, non_trainable_buffers):
        if isinstance(old_b, Variable):
            old_b.value = new_t
        else:
            replacements[id(old_b)] = new_t

    if not replacements:
        return

    for sub in _collect_layer_hierarchy(cloned):
        sub._weights = [replacements.get(id(w), w) for w in sub._weights]
        sub._trainable_weights = [replacements.get(id(w), w) for w in sub._trainable_weights]
        sub._non_trainable_weights = [
            replacements.get(id(w), w) for w in sub._non_trainable_weights
        ]
        for attr_name, attr_val in list(sub._tracked_attrs.items()):
            changed, new_val = _rebind_tracked_container(attr_val, replacements)
            if changed:
                sub._rebind_tracked_attr(attr_name, new_val)


def _accepts_multiple_positional_tensors(layer: Layer, num_inputs: int) -> bool:
    """Return whether ``layer.call`` declares at least ``num_inputs`` distinct positional tensor parameters.

    Args:
        layer: Target ``Layer`` instance.
        num_inputs: Number of positional inputs supplied to ``pure_forward`` (``>= 2``).

    Returns:
        bool: ``True`` when ``layer(*inputs)`` should unpack positionally, ``False`` when ``layer(list(inputs))``
            should pass a sequence container.
    """
    sig = inspect.signature(layer.call)
    explicit_pos = [
        p
        for name, p in sig.parameters.items()
        if name != "self"
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and name not in ("training", "mask")
    ]
    return len(explicit_pos) >= num_inputs


_ONNX_ELEM_TYPE_CODES: dict[str, int] = {
    "float32": 1,
    "uint8": 2,
    "int8": 3,
    "uint16": 4,
    "int16": 5,
    "int32": 6,
    "int64": 7,
    "bool": 9,
    "float16": 10,
    "float64": 11,
    "uint32": 12,
    "uint64": 13,
    "bfloat16": 16,
}

_TRACED_OP_ALIASES: dict[str, str] = {
    "Matmul": "MatMul",
    "Subtract": "Sub",
    "Multiply": "Mul",
    "Divide": "Div",
    "TrueDivide": "Div",
    "Power": "Pow",
    "Negative": "Neg",
    "Concatenate": "Concat",
    "Maximum": "Max",
    "Minimum": "Min",
    "GreaterEqual": "GreaterOrEqual",
    "LessEqual": "LessOrEqual",
    "Take": "Gather",
    "SiLU": "Silu",
    "GELU": "Gelu",
}


_DTYPE_PRESERVING_FIRST_INPUT_OPS: frozenset[str] = frozenset(
    {
        "Abs",
        "Add",
        "AveragePool",
        "Concat",
        "Conv",
        "Cos",
        "Div",
        "Exp",
        "Gather",
        "Gelu",
        "Log",
        "MatMul",
        "Max",
        "MaxPool",
        "Min",
        "Mul",
        "Neg",
        "Pow",
        "ReduceMean",
        "ReduceSum",
        "Relu",
        "Reshape",
        "Sigmoid",
        "Silu",
        "Sin",
        "Slice",
        "Softmax",
        "Sqrt",
        "Sub",
        "Tanh",
        "Transpose",
    }
)


def _infer_graph_value_elem_type(
    val_id: str,
    graph: LogicalGraph,
    memo: dict[str, int | None],
) -> int | None:
    """Infer the ONNX TensorProto element type integer code for SSA value ``val_id`` in ``graph``.

    Args:
        val_id: SSA value or node identifier to inspect.
        graph: Enclosing ``LogicalGraph``.
        memo: Memoization table mapping visited value IDs to inferred element codes.

    Returns:
        int | None: ONNX element type integer code (e.g. ``1`` for ``float32``), or ``None`` if unknown.
    """
    if val_id in memo:
        return memo[val_id]
    memo[val_id] = None
    if val_id in graph.input_specs:
        code = _ONNX_ELEM_TYPE_CODES.get(graph.input_specs[val_id].dtype.value.lower())
        memo[val_id] = code
        return code
    prod = graph.nodes.get(val_id)
    if prod is None:
        return None
    if prod.op_type == "Cast":
        raw_to = prod.attributes.get("to")
        code = int(raw_to) if isinstance(raw_to, int) and not isinstance(raw_to, bool) else None
        memo[val_id] = code
        return code
    if prod.op_type == "Constant":
        val = prod.attributes.get("value")
        code = (
            9
            if isinstance(val, bool)
            else (6 if isinstance(val, int) else (1 if isinstance(val, float) else None))
        )
        memo[val_id] = code
        return code
    if prod.op_type in _DTYPE_PRESERVING_FIRST_INPUT_OPS and len(prod.inputs) >= 1:
        code = _infer_graph_value_elem_type(prod.inputs[0], graph, memo)
        memo[val_id] = code
        return code
    return None


def _infer_graph_value_rank(val_id: str, graph: LogicalGraph) -> int | None:
    """Resolve the tensor rank of SSA value ``val_id`` from ``graph.input_specs`` or ``shape_metadata``.

    Args:
        val_id: SSA input or node identifier.
        graph: Enclosing ``LogicalGraph``.

    Returns:
        int | None: Non-negative tensor rank when known, else ``None``.
    """
    base_id = val_id.split(":", 1)[0]
    spec = graph.input_specs.get(base_id)
    if spec is not None:
        return len(spec.shape)
    producer = graph.nodes.get(base_id)
    if producer is not None and producer.shape_metadata:
        return len(producer.shape_metadata)
    return None


def _remap_tensor_tree_proxies(tree: TensorTree, remap: Mapping[str, str]) -> TensorTree:
    """Rewrite ``ProxyTensor`` SSA node IDs in ``tree`` when trailing identity ``Cast`` nodes were elided.

    Args:
        tree: Output ``TensorTree`` returned by a traced forward pass.
        remap: Mapping from elided ``Cast`` node IDs to their upstream source SSA IDs.

    Returns:
        TensorTree: Updated ``TensorTree`` referencing live SSA IDs.
    """
    if isinstance(tree, Tensor):
        if isinstance(tree.data, ProxyTensor) and tree.data.id in remap:
            new_id = remap[tree.data.id]
            return Tensor(
                ProxyTensor(new_id, tree.data.shape, tree.data.dtype, tree.data.sparsity),
                TensorConfig(tree.shape, tree.dtype, tree.device),
            )
        return tree
    if isinstance(tree, Mapping):
        return {k: _remap_tensor_tree_proxies(v, remap) for k, v in tree.items()}
    return tuple(_remap_tensor_tree_proxies(item, remap) for item in tree)


def _canonicalize_traced_keras_graph(graph: LogicalGraph) -> dict[str, str]:
    """Normalize traced Keras operator aliases and attributes in ``graph`` to grounded ONNX/custom schemas.

    Args:
        graph: Active ``LogicalGraph`` populated during AoT ``TracerSession`` execution.

    Returns:
        dict[str, str]: Mapping from elided identity ``Cast`` node IDs to their upstream source SSA IDs.
    """
    extra_nodes: dict[str, LogicalNode] = {}
    candidate_str_consts: set[str] = set()

    for node in list(graph.nodes.values()):
        if node.op_type == "Constant" and isinstance(node.attributes.get("value"), str):
            candidate_str_consts.add(node.id)
            continue

        if node.op_type == "ConstantOfShape":
            node.domain = "ai.onnx"
            node.attributes = {k: v for k, v in node.attributes.items() if k != "dtype"}
            continue

        if node.op_type == "Square" and len(node.inputs) >= 1:
            x_in = node.inputs[0]
            node.domain = "ai.onnx"
            node.op_type = "Mul"
            node.inputs = [x_in, x_in]
            node.attributes = {}
            continue

        if node.op_type == "ReduceWindow":
            comp = str(node.attributes.get("computation", "max")).lower()
            node.domain = "ai.onnx"
            node.op_type = "AveragePool" if comp in ("avg", "mean") else "MaxPool"
            raw_win = node.attributes.get("window_dimensions")
            w_d = (
                [int(d) for d in raw_win if isinstance(d, int)]
                if isinstance(raw_win, (list, tuple))
                else []
            )
            raw_st = node.attributes.get("window_strides")
            s_d = (
                [int(d) for d in raw_st if isinstance(d, int)]
                if isinstance(raw_st, (list, tuple))
                else []
            )
            pool_attrs: dict[str, AttributeValue] = {
                "kernel_shape": (
                    w_d[1:-1] if len(w_d) >= 3 and w_d[0] == 1 and w_d[-1] == 1 else w_d[2:]
                ),
                "strides": (
                    s_d[1:-1] if len(s_d) >= 3 and s_d[0] == 1 and s_d[-1] == 1 else s_d[2:]
                ),
            }
            node.attributes = pool_attrs
            continue

        if node.op_type in ("Mean", "Sum") and (
            "axis" in node.attributes or "axes" in node.attributes or "keepdims" in node.attributes
        ):
            raw_ax = node.attributes.get("axis", node.attributes.get("axes"))
            keep_flag = 1 if bool(node.attributes.get("keepdims", False)) else 0
            in_rk = _infer_graph_value_rank(node.inputs[0], graph) if node.inputs else None
            ax_seq: list[int] | None = (
                [raw_ax]
                if isinstance(raw_ax, int) and not isinstance(raw_ax, bool)
                else (
                    [int(a) for a in raw_ax if isinstance(a, int)]
                    if isinstance(raw_ax, (list, tuple))
                    else None
                )
            )
            if ax_seq is not None and in_rk is not None and in_rk > 0:
                ax_seq = [a + in_rk if a < 0 else a for a in ax_seq]
            red_attrs: dict[str, AttributeValue] = {"keepdims": keep_flag}
            if ax_seq is not None:
                red_attrs["axes"] = ax_seq
            node.domain = "ai.onnx"
            node.op_type = "ReduceMean" if node.op_type == "Mean" else "ReduceSum"
            node.attributes = red_attrs
            continue

        if node.op_type == "Cumsum":
            ax_val = node.attributes.get("axis", 0)
            ax_int = int(ax_val) if isinstance(ax_val, int) and not isinstance(ax_val, bool) else 0
            ax_cid = f"{node.id}_axis"
            extra_nodes[ax_cid] = LogicalNode(
                id=ax_cid,
                op_type="Constant",
                domain="ai.onnx",
                inputs=[],
                outputs=[ax_cid],
                attributes={"value": ax_int},
                shape_metadata=(),
            )
            node.domain = "ai.onnx"
            node.op_type = "CumSum"
            node.inputs = [node.inputs[0], ax_cid]
            node.attributes = {}
            continue

        if node.op_type == "Reshape" and len(node.inputs) == 1 and "newshape" in node.attributes:
            raw_ns = node.attributes.get("newshape")
            ns_list = (
                [int(d) if isinstance(d, int) and not isinstance(d, bool) else -1 for d in raw_ns]
                if isinstance(raw_ns, (list, tuple))
                else (
                    [int(raw_ns)]
                    if isinstance(raw_ns, int) and not isinstance(raw_ns, bool)
                    else [-1]
                )
            )
            node.domain = "ai.onnx"
            node.attributes = {"shape": ns_list}
            continue

        if node.op_type == "Cast":
            if len(node.inputs) > 1 or "to" not in node.attributes:
                dt_str = str(node.attributes.get("dtype", "float32"))
                if len(node.inputs) >= 2 and node.inputs[1] in graph.nodes:
                    c_val = graph.nodes[node.inputs[1]].attributes.get("value")
                    if isinstance(c_val, str):
                        dt_str = c_val
                node.inputs = [node.inputs[0]]
                node.attributes = {"to": _ONNX_ELEM_TYPE_CODES.get(dt_str.lower(), 1)}
            node.domain = "ai.onnx"
            continue

        canon_name = _TRACED_OP_ALIASES.get(node.op_type, node.op_type)
        resolved = resolve_canonical_op_domain(canon_name)
        if isinstance(resolved, Ok):
            node.domain = str(resolved.value[0])
            node.op_type = str(resolved.value[1])
        if node.op_type in ("Softmax", "Concat") and "axis" in node.attributes and node.inputs:
            raw_axis = node.attributes.get("axis")
            in_rk_axis = _infer_graph_value_rank(node.inputs[0], graph)
            if (
                isinstance(raw_axis, int)
                and not isinstance(raw_axis, bool)
                and raw_axis < 0
                and in_rk_axis is not None
                and in_rk_axis > 0
            ):
                node.attributes = {**node.attributes, "axis": raw_axis + in_rk_axis}

    graph.nodes.update(extra_nodes)

    elem_memo: dict[str, int | None] = {}
    cast_remap: dict[str, str] = {}
    for nid, c_node in list(graph.nodes.items()):
        if c_node.op_type == "Cast" and len(c_node.inputs) == 1:
            src_id = cast_remap.get(c_node.inputs[0], c_node.inputs[0])
            raw_to = c_node.attributes.get("to")
            target_code = (
                int(raw_to) if isinstance(raw_to, int) and not isinstance(raw_to, bool) else None
            )
            src_code = _infer_graph_value_elem_type(src_id, graph, elem_memo)
            if target_code is not None and src_code == target_code:
                cast_remap[nid] = src_id
                for out_name in c_node.outputs:
                    cast_remap[out_name] = src_id
                del graph.nodes[nid]

    if cast_remap:
        for rem_node in graph.nodes.values():
            rem_node.inputs = [cast_remap.get(inp, inp) for inp in rem_node.inputs]
        graph.outputs = [cast_remap.get(out_id, out_id) for out_id in graph.outputs]

    referenced_ids: set[str] = set(graph.outputs)
    for n_chk in graph.nodes.values():
        referenced_ids.update(n_chk.inputs)
    for str_cid in candidate_str_consts:
        if str_cid not in referenced_ids and str_cid in graph.nodes:
            del graph.nodes[str_cid]

    return cast_remap


def _invoke_isolated_layer(isolated: Layer, inputs: tuple[Tensor, ...]) -> NestedTensorLike:
    """Invoke ``isolated`` on ``inputs`` supporting single-input, multi-input list, and multi-arg signatures.

    Args:
        isolated: Reconstructed isolated ``Layer`` or ``Model`` clone.
        inputs: Positional ``Tensor`` tuple supplied to ``pure_forward``.

    Returns:
        NestedTensorLike: Raw forward output from ``isolated``.
    """
    if len(inputs) == 0:
        return isolated(None)
    if len(inputs) == 1:
        return isolated(inputs[0])
    if isinstance(isolated, Functional) and isinstance(isolated.inputs, (list, tuple)):
        return isolated(list(inputs))
    if _accepts_multiple_positional_tensors(isolated, len(inputs)):
        return isolated(inputs[0], *inputs[1:])
    return isolated(list(inputs))


def functionalize_keras_layer(
    layer: _LayerT,
) -> Result[CompilerDomainError, FunctionalizedModule[_LayerT]]:
    """Decompose a built stateful OOP ``Layer`` into a pure ``FunctionalizedModule``.

    Args:
        layer: Built ``zero_keras.layers.Layer`` (or ``Model``) instance.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[_LayerT]]: Functionalized module bundle,
            or ``Err(InvariantViolationFault)`` if ``layer`` has not been built.
    """
    if not layer.built:
        return Err(
            InvariantViolationFault(
                subsystem="keras.functionalize",
                invariant="layer_must_be_built",
                context=f"Layer '{layer.name}' must be built before functionalization.",
            )
        )

    with EagerMode():
        layer._materialize_symbolic_weights()
        trainable_tree: dict[str, TensorTree] = {
            f"param_{idx}": _extract_var_tensor(v)
            for idx, v in enumerate(layer.trainable_variables)
        }
        buffer_tree: dict[str, TensorTree] = {
            f"buffer_{idx}": _extract_var_tensor(v)
            for idx, v in enumerate(layer.non_trainable_weights)
        }

    def _reconstruct(
        params: TensorTree,
        buffers: TensorTree,
    ) -> Result[CompilerDomainError, _LayerT]:
        """Reconstruct a fresh parameterized ``Layer`` clone without mutating ``layer`` or calling ``__setitem__``.

        Args:
            params: Trainable parameter ``TensorTree`` mapping (flat or nested).
            buffers: Non-trainable buffer ``TensorTree`` mapping (flat or nested).

        Returns:
            Result[CompilerDomainError, _LayerT]: Reconstructed ``Layer`` clone or ``Err``.
        """
        if not isinstance(params, Mapping) or not isinstance(buffers, Mapping):
            return Err(
                InvariantViolationFault(
                    subsystem="keras.functionalize",
                    invariant="mapping_state_trees",
                    context="Expected Mapping TensorTrees for trainable_params and non_trainable_buffers.",
                )
            )
        cloned: _LayerT = copy.deepcopy(layer)
        expected_params = len(cloned.trainable_variables)
        expected_buffers = len(cloned.non_trainable_weights)

        param_leaves_res = _extract_state_tree_leaves(
            params,
            prefix="param",
            expected_count=expected_params,
            arity_invariant="trainable_param_arity",
            tree_label="params",
        )
        if isinstance(param_leaves_res, Err):
            return param_leaves_res

        buffer_leaves_res = _extract_state_tree_leaves(
            buffers,
            prefix="buffer",
            expected_count=expected_buffers,
            arity_invariant="non_trainable_buffer_arity",
            tree_label="buffers",
        )
        if isinstance(buffer_leaves_res, Err):
            return buffer_leaves_res

        _rebind_layer_weight_slots(cloned, param_leaves_res.value, buffer_leaves_res.value)
        return Ok(cloned)

    def _pure_forward(
        params: TensorTree,
        buffers: TensorTree,
        inputs: tuple[Tensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute a side-effect-free forward pass on a freshly reconstructed ``Layer`` clone.

        Args:
            params: Trainable parameter ``TensorTree``.
            buffers: Non-trainable buffer ``TensorTree``.
            inputs: Tuple of positional input ``Tensor`` arguments.

        Returns:
            Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
                ``Ok((outputs_tree, updated_buffers_tree))`` or ``Err``.
        """
        rebuilt_res = _reconstruct(params, buffers)
        if isinstance(rebuilt_res, Err):
            return rebuilt_res
        isolated = rebuilt_res.value
        raw_out = _invoke_isolated_layer(isolated, inputs)
        out_tree_res = _output_to_tensor_tree(raw_out)
        if isinstance(out_tree_res, Err):
            return out_tree_res
        out_tree = out_tree_res.value
        from ml_switcheroo_compiler.tracing.state import global_tracing_state

        active_g = global_tracing_state.active_graph
        if (
            global_tracing_state.is_tracing
            and active_g is not None
            and not str(active_g.name or "").startswith(("vjp_", "jvp_", "grad_"))
        ):
            elided_remap = _canonicalize_traced_keras_graph(active_g)
            if elided_remap:
                out_tree = _remap_tensor_tree_proxies(out_tree, elided_remap)
        updated_buffers: dict[str, TensorTree] = {
            f"buffer_{idx}": _extract_var_tensor(v)
            for idx, v in enumerate(isolated.non_trainable_weights)
        }
        return Ok((out_tree, updated_buffers))

    return Ok(
        FunctionalizedModule(
            trainable_params=trainable_tree,
            non_trainable_buffers=buffer_tree,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


def _index_layer_weight_paths(
    root: Layer,
) -> dict[str, tuple[bool, str, Tensor]]:
    """Index trainable weight and non-trainable buffer slots on ``root`` by flat and dotted paths.

    Args:
        root: Built ``Layer`` or ``Model`` hierarchy.

    Returns:
        dict[str, tuple[bool, str, Tensor]]: Mapping from slot identifier (``param_i``, ``buffer_j``,
            or dotted attribute path such as ``fc1.kernel``) to ``(is_trainable, flat_key, tensor)``.
    """
    id_to_slot: dict[int, tuple[bool, str, Tensor]] = {}
    path_to_slot: dict[str, tuple[bool, str, Tensor]] = {}

    for idx, var in enumerate(root.trainable_variables):
        flat_k = f"param_{idx}"
        entry = (True, flat_k, _extract_var_tensor(var))
        id_to_slot[id(var)] = entry
        path_to_slot[flat_k] = entry

    for idx, buf in enumerate(root.non_trainable_weights):
        flat_k = f"buffer_{idx}"
        entry = (False, flat_k, _extract_var_tensor(buf))
        id_to_slot[id(buf)] = entry
        path_to_slot[flat_k] = entry

    visited: set[tuple[int, str]] = set()

    def _walk_entry(
        item: _TrackedEntry | Layer | TensorLike | ConfigValue,
        cur_path: str,
    ) -> None:
        """Register weight leaves or recurse into sublayers and tracked containers at ``cur_path``.

        Args:
            item: Tracked attribute value, sublayer, or container element.
            cur_path: Dotted hierarchical path leading to ``item``.
        """
        if id(item) in id_to_slot:
            path_to_slot[cur_path] = id_to_slot[id(item)]
            return
        if isinstance(item, Layer):
            _walk_layer(item, cur_path)
            return
        if isinstance(item, Mapping):
            for mk, mv in item.items():
                _walk_entry(mv, f"{cur_path}.{mk}")
            return
        if isinstance(item, (list, tuple)):
            for mi, mv in enumerate(item):
                _walk_entry(mv, f"{cur_path}.{mi}")

    def _walk_layer(cur: Layer, prefix: str) -> None:
        """Traverse ``cur._tracked_attrs`` and ``cur._extra_sublayers()`` without reflection.

        Args:
            cur: Current ``Layer`` node.
            prefix: Dotted path prefix for ``cur`` (empty string at ``root``).
        """
        visit_key = (id(cur), prefix)
        if visit_key in visited:
            return
        visited.add(visit_key)
        for attr_name, attr_val in cur._tracked_attrs.items():
            child_path = f"{prefix}.{attr_name}" if prefix else attr_name
            _walk_entry(attr_val, child_path)
        for extra_idx, extra_sub in enumerate(cur._extra_sublayers()):
            idx_path = f"{prefix}.{extra_idx}" if prefix else str(extra_idx)
            layers_path = f"{prefix}.layers.{extra_idx}" if prefix else f"layers.{extra_idx}"
            name_path = f"{prefix}.{extra_sub.name}" if prefix else extra_sub.name
            _walk_layer(extra_sub, idx_path)
            _walk_layer(extra_sub, layers_path)
            _walk_layer(extra_sub, name_path)

    _walk_layer(root, "")
    return path_to_slot


def hydrate_keras_layer_from_archive(
    layer: _LayerT,
    archive: FrozenTensorArchive,
    mapping: Mapping[str, str],
    *,
    transpose_linear: Sequence[str] = (),
    permute_conv_oihw_to_hwio: Sequence[str] = (),
) -> Result[CompilerDomainError, _LayerT]:
    """Hydrate a built ``Layer`` or ``Model`` from a canonical ``FrozenTensorArchive``.

    Resolves both functionalized keys (``param_0``, ``buffer_0``) and dotted sublayer attribute
    paths (``fc1.kernel``, ``bn.moving_mean``, ``0.kernel``), applies optional 2-D linear transpose
    or ``OIHW -> HWIO`` 4-D convolution kernel permutation, and returns a pure reconstructed clone
    via ``functionalize_keras_layer(layer).reconstruct(...)``.

    Args:
        layer: Built ``zero_keras`` ``Layer`` or ``Model`` template.
        archive: Immutable ``FrozenTensorArchive`` containing flat ``float`` payloads.
        mapping: Mapping from target layer weight/buffer slot path to archive entry key.
        transpose_linear: Optional slot paths or archive keys whose 2-D matrices require ``(1, 0)`` transpose.
        permute_conv_oihw_to_hwio: Optional slot paths or archive keys whose 4-D conv kernels are stored in ``OIHW``.

    Returns:
        Result[CompilerDomainError, _LayerT]: ``Ok(hydrated_layer)`` or ``Err(CompilerDomainError)``.
    """
    fn_res = functionalize_keras_layer(layer)
    if isinstance(fn_res, Err):
        return fn_res
    fm = fn_res.value

    with EagerMode():
        slot_index = _index_layer_weight_paths(layer)
        raw_archive = archive.to_dict()
        transpose_set = set(transpose_linear)
        permute_conv_set = set(permute_conv_oihw_to_hwio)

        new_params: dict[str, TensorTree] = (
            dict(fm.trainable_params) if isinstance(fm.trainable_params, Mapping) else {}
        )
        new_buffers: dict[str, TensorTree] = (
            dict(fm.non_trainable_buffers) if isinstance(fm.non_trainable_buffers, Mapping) else {}
        )

        for slot_path, archive_key in mapping.items():
            if slot_path not in slot_index:
                return Err(
                    InvariantViolationFault(
                        subsystem="keras.hydrate",
                        invariant="known_weight_slot",
                        context=f"Unknown weight or buffer slot {slot_path!r} on layer {layer.name!r}.",
                    )
                )
            if archive_key not in raw_archive:
                return Err(
                    InvariantViolationFault(
                        subsystem="keras.hydrate",
                        invariant="archive_key_present",
                        context=(
                            f"Archive key {archive_key!r} for slot {slot_path!r} "
                            "not found in FrozenTensorArchive."
                        ),
                    )
                )
            is_trainable, flat_key, cur_tensor = slot_index[slot_path]
            slot_shape = tuple(
                int(d) for d in cur_tensor.shape if isinstance(d, int) and not isinstance(d, bool)
            )
            expected_numel = math.prod(slot_shape) if slot_shape else 1
            flat_vals = raw_archive[archive_key]
            if len(flat_vals) != expected_numel:
                return Err(
                    InvariantViolationFault(
                        subsystem="keras.hydrate",
                        invariant="archive_shape_numel_match",
                        context=(
                            f"Archive key {archive_key!r} has {len(flat_vals)} elements, "
                            f"expected {expected_numel} for slot {slot_path!r} of shape {slot_shape!r}."
                        ),
                    )
                )
            dt_str = standardize_dtype(cur_tensor.dtype)
            if (slot_path in transpose_set or archive_key in transpose_set) and len(
                slot_shape
            ) == 2:
                src_2d = (slot_shape[1], slot_shape[0])
                mat_2d = materialize_archive_tensors(archive, {archive_key: src_2d}, dtype=dt_str)[
                    archive_key
                ]
                hydrated_t = as_eager_tensor(ops.transpose(mat_2d, (1, 0)))
            elif (slot_path in permute_conv_set or archive_key in permute_conv_set) and len(
                slot_shape
            ) == 4:
                src_oihw = (slot_shape[3], slot_shape[2], slot_shape[0], slot_shape[1])
                mat_4d = materialize_archive_tensors(
                    archive, {archive_key: src_oihw}, dtype=dt_str
                )[archive_key]
                hydrated_t = permute_4d_conv_kernel(
                    mat_4d, ConvKernelLayout.OIHW, ConvKernelLayout.HWIO
                )
            else:
                hydrated_t = materialize_archive_tensors(
                    archive, {archive_key: slot_shape}, dtype=dt_str
                )[archive_key]

            if is_trainable:
                new_params[flat_key] = hydrated_t
            else:
                new_buffers[flat_key] = hydrated_t

        return fm.reconstruct(new_params, new_buffers)


KERAS_FRONTEND_CONTRACT: FrontendDialectContract[
    KerasTensor,
    str,
    str,
    Layer,
    SeedGenerator,
] = FrontendDialectContract(
    dialect_name="keras",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.STATEFUL_OOP,
    tensor_iso=KERAS_TENSOR_ISO,
    dtype_codec=KERAS_DTYPE_CODEC,
    device_codec=KERAS_DEVICE_CODEC,
    functionalize_module=functionalize_keras_layer,
    rng_discipline=KERAS_RNG_DISCIPLINE,
)

KERAS_EQUALITY_WITNESSES: DialectEqualityWitnesses[
    KerasTensor,
    str,
    str,
    SeedGenerator,
] = DialectEqualityWitnesses(
    frontend_tensor_eq=KERAS_TENSOR_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_EQ,
    dtype_eq=STR_EQ,
    device_eq=STR_EQ,
    rng_eq=SEED_GENERATOR_EQ,
)


def build_keras_dialect_law_samples() -> DialectLawSamples[
    KerasTensor,
    str,
    str,
    Layer,
    SeedGenerator,
]:
    """Construct canonical sample values across all 5 axes of ``KERAS_FRONTEND_CONTRACT``.

    Returns:
        DialectLawSamples[KerasTensor, str, str, Layer, SeedGenerator]: Sample bundle for law verification.
    """
    t1 = as_eager_tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
    t2 = as_eager_tensor([10, 20], dtype="int32")
    kt1 = KerasTensor(shape=(2, 3), dtype="float32", data=t1)
    kt2 = KerasTensor(shape=(2,), dtype="int32", data=t2)

    dense_layer = Dense(4, name="law_dense")
    _ = dense_layer(t1)

    return DialectLawSamples(
        frontend_tensors=(kt1, kt2),
        compiler_tensors=(t1, t2),
        frontend_dtypes=("float32", "float64", "int32", "bool"),
        compiler_dtypes=(DType.float32, DType.float64, DType.int32, DType.bool),
        frontend_devices=("cpu:0", "gpu:0", "webgpu:0"),
        compiler_devices=(
            Device(DeviceType.CPU, 0),
            Device(DeviceType.GPU, 0),
            Device(DeviceType.WEBGPU, 0),
        ),
        sample_modules=(dense_layer,),
        sample_inputs=(t1,),
        sample_rngs=(SeedGenerator(seed=0), SeedGenerator(seed=42)),
    )


def verify_keras_frontend_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify all 5 algebraic laws of ``KERAS_FRONTEND_CONTRACT`` on canonical samples.

    Returns:
        Validation[NonEmpty[CompilerDomainError], None]: ``Valid(None)`` when all laws hold.
    """
    return verify_frontend_dialect_laws(
        KERAS_FRONTEND_CONTRACT,
        KERAS_EQUALITY_WITNESSES,
        build_keras_dialect_law_samples(),
    )


__all__ = [
    "KERAS_EQUALITY_WITNESSES",
    "KERAS_FRONTEND_CONTRACT",
    "KERAS_RNG_DISCIPLINE",
    "KERAS_TENSOR_ISO",
    "SEED_GENERATOR_EQ",
    "build_keras_dialect_law_samples",
    "concretize_symbolic_keras_input",
    "functionalize_keras_layer",
    "hydrate_keras_layer_from_archive",
    "verify_keras_frontend_contract",
]
