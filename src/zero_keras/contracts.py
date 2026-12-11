"""Parametric ``FrontendDialectContract`` witness and law-verification suite for ``zero_keras``.

Implements ``KERAS_FRONTEND_CONTRACT`` connecting ``zero_keras`` tensors, dtypes, devices,
stateful OOP ``Layer`` modules, and ``SeedGenerator`` PRNG state to ``ml_switcheroo_compiler``'s
algebraic dialect conversion and state-lifting pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.device import Device, DeviceType
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    FrontendLiftFault,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir.typeclasses import (
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    STR_EQ,
    Validation,
)

from zero_keras.utils.generic_utils import standardize_dtype
from zero_keras.core_layers import Layer, NestedTensorLike
from zero_keras.layers.core import Dense
from zero_keras.random import SeedGenerator
from zero_keras.tensors import KerasTensor
from zero_keras.typeclasses import (
    COMPILER_TENSOR_EQ,
    KERAS_DEVICE_CODEC,
    KERAS_DTYPE_CODEC,
    KERAS_TENSOR_EQ,
)
from zero_keras.types import SupportsAssign, TensorLike, ValueCarrierProtocol


from zero_keras import ops
from zero_keras.ops.core import as_eager_tensor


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
    shape_tuple = tuple(int(d) for d in tensor.shape if isinstance(d, int))
    return Ok(
        KerasTensor(
            shape=shape_tuple,
            dtype=standardize_dtype(tensor.dtype),
            data=tensor,
        )
    )


KERAS_TENSOR_ISO: CheckedIso[KerasTensor, Tensor] = CheckedIso(
    to_target=_keras_tensor_to_compiler,
    from_target=_compiler_tensor_to_keras,
)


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
    """Extract a concrete compiler ``Tensor`` from a ``Variable`` or tensor carrier.

    Args:
        var: Variable or tensor instance.

    Returns:
        Tensor: Concrete compiler ``Tensor``.
    """
    if isinstance(var, ValueCarrierProtocol) and var.value is not None:
        return as_eager_tensor(var.value)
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


def functionalize_keras_layer(
    layer: Layer,
) -> Result[CompilerDomainError, FunctionalizedModule[Layer]]:
    """Decompose a built stateful OOP ``Layer`` into a pure ``FunctionalizedModule``.

    Args:
        layer: Built ``zero_keras.layers.Layer`` (or ``Model``) instance.

    Returns:
        Result[CompilerDomainError, FunctionalizedModule[Layer]]: Functionalized module bundle,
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

    layer._materialize_symbolic_weights()
    trainable_tree: dict[str, TensorTree] = {
        f"param_{idx}": _extract_var_tensor(v) for idx, v in enumerate(layer.trainable_variables)
    }
    buffer_tree: dict[str, TensorTree] = {
        f"buffer_{idx}": _extract_var_tensor(v)
        for idx, v in enumerate(layer.non_trainable_variables)
    }

    def _reconstruct(
        params: TensorTree,
        buffers: TensorTree,
    ) -> Result[CompilerDomainError, Layer]:
        """Reconstruct a fresh parameterized ``Layer`` clone without mutating ``layer``.

        Args:
            params: Trainable parameter ``TensorTree`` mapping.
            buffers: Non-trainable buffer ``TensorTree`` mapping.

        Returns:
            Result[CompilerDomainError, Layer]: Reconstructed ``Layer`` clone or ``Err``.
        """
        if not isinstance(params, Mapping) or not isinstance(buffers, Mapping):
            return Err(
                InvariantViolationFault(
                    subsystem="keras.functionalize",
                    invariant="mapping_state_trees",
                    context="Expected Mapping TensorTrees for trainable_params and non_trainable_buffers.",
                )
            )
        cloned = copy.deepcopy(layer)
        cloned._materialize_symbolic_weights()

        if len(cloned.trainable_variables) != len(params):
            return Err(
                InvariantViolationFault(
                    subsystem="keras.functionalize",
                    invariant="trainable_param_arity",
                    context=f"Expected {len(cloned.trainable_variables)} params, got {len(params)}.",
                )
            )
        if len(cloned.non_trainable_variables) != len(buffers):
            return Err(
                InvariantViolationFault(
                    subsystem="keras.functionalize",
                    invariant="non_trainable_buffer_arity",
                    context=f"Expected {len(cloned.non_trainable_variables)} buffers, got {len(buffers)}.",
                )
            )

        for idx, var in enumerate(cloned.trainable_variables):
            key = f"param_{idx}"
            val = params.get(key)
            if not isinstance(val, Tensor):
                return Err(
                    InvariantViolationFault(
                        subsystem="keras.functionalize",
                        invariant="leaf_is_tensor",
                        context=f"Missing Tensor at params[{key!r}].",
                    )
                )
            if isinstance(var, SupportsAssign):
                var.assign(val)
            elif isinstance(var, Tensor):
                var[...] = val.data
            else:
                var.data = val

        for idx, var in enumerate(cloned.non_trainable_variables):
            key = f"buffer_{idx}"
            val = buffers.get(key)
            if not isinstance(val, Tensor):
                return Err(
                    InvariantViolationFault(
                        subsystem="keras.functionalize",
                        invariant="leaf_is_tensor",
                        context=f"Missing Tensor at buffers[{key!r}].",
                    )
                )
            if isinstance(var, SupportsAssign):
                var.assign(val)
            elif isinstance(var, Tensor):
                var[...] = val.data
            else:
                var.data = val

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
        raw_out = isolated(*inputs)
        out_tree_res = _output_to_tensor_tree(raw_out)
        if isinstance(out_tree_res, Err):
            return out_tree_res
        updated_buffers: dict[str, TensorTree] = {
            f"buffer_{idx}": _extract_var_tensor(v)
            for idx, v in enumerate(isolated.non_trainable_variables)
        }
        return Ok((out_tree_res.value, updated_buffers))

    return Ok(
        FunctionalizedModule(
            trainable_params=trainable_tree,
            non_trainable_buffers=buffer_tree,
            pure_forward=_pure_forward,
            reconstruct=_reconstruct,
        )
    )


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
    "functionalize_keras_layer",
    "verify_keras_frontend_contract",
]
