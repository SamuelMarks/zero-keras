"""Core tensor creation, casting, and control-flow operations (`zero_keras.ops.core`)."""

from __future__ import annotations

import builtins
from collections.abc import Callable, Mapping, Sequence
import contextlib
import inspect
import math
from types import ModuleType, TracebackType
from typing import Protocol, Union, overload, runtime_checkable

from ml_switcheroo_compiler.grad import GradOptions, grad as _msc_grad
from ml_switcheroo_types import Err

from ml_switcheroo_compiler.backends.eager_registry.types_base import (
    BackendArg,
    BackendOperand,
)
from ml_switcheroo_compiler.backends.registry import BackendRegistry
from ml_switcheroo_compiler.backends.static_module_bindings import (
    register_module_binding_extractor,
)
import ml_switcheroo_compiler.ops as msc_ops
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops.shape.dynamic_slicing import (
    dynamic_update_slice as _msc_dynamic_slicing_dynamic_update_slice,
)
from ml_switcheroo_compiler.ops.shape.scatter import (
    scatter as _msc_scatter_scatter,
    tensor_scatter_update as _msc_scatter_tensor_scatter_update,
)
from ml_switcheroo_compiler.ops.shape.slicing import slice as _msc_slicing_slice

from zero_keras.errors import ConfigurationFault, ShapeUnificationFault, raise_on_fault
from zero_keras.operations import Node
from zero_keras.types import (
    ConfigDict,
    ConfigValue,
    ConvConfigProtocol,
    DTypeCarrierProtocol,
    DTypeLike,
    DTypePolicyProtocol,
    EvaluatedTensor,
    NestedTensor,
    ShapeCarrierProtocol,
    ShapeTuple,
    SupportsCall,
    SupportsUnderlyingTensor,
    TensorIndex,
    TensorLike,
    parse_dtype_str,
    parse_shape,
)


@runtime_checkable
class _RuntimeProtocolModuleProtocol(Protocol):
    """Protocol for compiler runtime-protocol modules exposing ``extract_numpy_module_bindings``."""

    def extract_numpy_module_bindings(
        self,
        mod: ModuleType,
    ) -> Mapping[str, BackendOperand | ModuleType]:
        """Extract static runtime symbol bindings for ``mod``.

        Args:
            mod: Imported runtime backend module.

        Returns:
            Mapping[str, BackendOperand | ModuleType]: Statically bound symbol table.
        """


_CACHED_BACKEND_MODULES: tuple[str, ...] = (
    "numpy",
    "numpy.ma",
    "numpy.linalg",
    "numpy.fft",
    "numpy.random",
    "numpy.lib",
    "numpy.lib.stride_tricks",
    "scipy",
    "scipy.special",
    "scipy.linalg",
    "scipy.fft",
    "scipy.signal",
    "scipy.ndimage",
)


def _extract_static_module_members(
    mod: ModuleType,
) -> Mapping[str, BackendOperand | ModuleType]:
    """Extract non-dunder static attributes from ``mod`` via ``inspect.getattr_static``.

    Args:
        mod: Imported runtime backend module.

    Returns:
        Mapping[str, BackendOperand | ModuleType]: Statically extracted symbol mapping.
    """
    out: dict[str, BackendOperand | ModuleType] = {}
    for sym in dir(mod):
        if not sym.startswith("__"):
            out[sym] = inspect.getattr_static(mod, sym)
    return out


def _install_cached_backend_bindings(
    proto_mod: ModuleType | BackendArg | _RuntimeProtocolModuleProtocol | None = None,
) -> bool:
    """Memoize ``ml_switcheroo_compiler`` static NumPy/SciPy symbol tables per module instance.

    Args:
        proto_mod: Optional pre-loaded runtime protocol module or test stub.

    Returns:
        bool: ``True`` when memoized extractors were installed, ``False`` if unavailable.
    """
    BackendRegistry.try_load_optional_module("numpy.ma")
    if proto_mod is not None:
        if not isinstance(proto_mod, _RuntimeProtocolModuleProtocol):
            return False
        raw_extractor: Callable[[ModuleType], Mapping[str, BackendOperand | ModuleType]] = (
            proto_mod.extract_numpy_module_bindings
        )
    else:
        loaded = BackendRegistry.try_load_optional_module(
            "ml_switcheroo_compiler.backends.numpy._runtime_protocol"
        )
        raw_extractor = (
            loaded.extract_numpy_module_bindings
            if isinstance(loaded, _RuntimeProtocolModuleProtocol)
            else _extract_static_module_members
        )

    table_cache: dict[int, Mapping[str, BackendOperand | ModuleType]] = {}

    def _cached_extract(mod: ModuleType) -> Mapping[str, BackendOperand | ModuleType]:
        """Return memoized static symbol bindings for ``mod``.

        Args:
            mod: Imported runtime backend module.

        Returns:
            Mapping[str, BackendOperand | ModuleType]: Cached symbol table for ``mod``.
        """
        key = id(mod)
        cached = table_cache.get(key)
        if cached is None:
            extracted = dict(_extract_static_module_members(mod))
            extracted.update(raw_extractor(mod))
            cached = extracted
            table_cache[key] = cached
        return cached

    for mod_name in _CACHED_BACKEND_MODULES:
        register_module_binding_extractor(mod_name, _cached_extract)
    return True


_install_cached_backend_bindings()


@runtime_checkable
class _ArchiveContextManagerProtocol(Protocol):
    """Protocol for archive objects acting as context managers yielding ``dict[str, Tensor]``."""

    def __enter__(self) -> dict[str, Tensor]:
        """Enter archive context.

        Returns:
            dict[str, Tensor]: Loaded archive tensors.
        """

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Exit archive context.

        Args:
            exc_type: Exception class if raised.
            exc_val: Exception instance if raised.
            exc_tb: Traceback if raised.

        Returns:
            bool | None: Optional suppression flag.
        """


def as_eager_tensor(
    x: TensorLike | OpValue,
    dtype: DTypeLike = None,
) -> Tensor:
    """Coerce ``x`` unconditionally into a concrete compiler ``Tensor``.

    Args:
        x: Input tensor, symbolic ``KerasTensor``, ``Variable``, array, or scalar.
        dtype: Optional target dtype specification.

    Returns:
        Tensor: Concrete compiler ``Tensor`` instance.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(x, SupportsUnderlyingTensor):
        base: Tensor = x._tensor
    elif isinstance(x, KerasTensor):
        if isinstance(x.data, Tensor):
            base = x.data
        elif x.data is not None:
            base = msc_ops.asarray(x.data)
        else:
            safe_s = builtins.tuple(
                int(d) if isinstance(d, int) and d >= 0 else 1 for d in (x.shape or ())
            )
            base = msc_ops.zeros(safe_s)
    elif isinstance(x, Tensor):
        base = x
    else:
        base = msc_ops.asarray(x)

    if dtype is not None:
        dt_str = parse_dtype_str(dtype)
        casted: OpValue = msc_ops.cast(base, dt_str)
        return casted if isinstance(casted, Tensor) else msc_ops.asarray(casted)
    return base


def _compute_spatial_dim(
    in_dim: int | None,
    k_dim: int,
    stride: int,
    padding: str,
    dilation: int = 1,
) -> int | None:
    """Compute a single output spatial dimension for convolution or pooling.

    Args:
        in_dim: Input spatial dimension size or ``None``.
        k_dim: Kernel or pooling window extent.
        stride: Step stride size.
        padding: Padding mode string (``"SAME"``, ``"VALID"``, or ``"CAUSAL"``).
        dilation: Kernel dilation rate.

    Returns:
        int | None: Output spatial dimension size or ``None`` if dynamic.
    """
    if in_dim is None:
        return None
    s = max(1, int(stride))
    pad_upper = padding.upper()
    if pad_upper in ("SAME", "CAUSAL"):
        return math.ceil(in_dim / s)
    eff_k = (int(k_dim) - 1) * max(1, int(dilation)) + 1
    return max(1, math.floor((in_dim - eff_k) / s) + 1)


def _infer_symbolic_shape(
    name: str,
    in_shape: tuple[int | None, ...],
    call_args: tuple[TensorLike, ...],
    shape_kwargs: dict[str, ConfigValue],
    conv_cfg: ConvConfigProtocol | None = None,
    einsum_eq: str | None = None,
) -> tuple[int | None, ...] | list[tuple[int | None, ...]] | None:
    """Infer symbolic output tensor shape for operations not covered by the compiler registry.

    Args:
        name: Operation name.
        in_shape: Primary input shape tuple.
        call_args: Positional arguments passed to the operation.
        shape_kwargs: Keyword arguments passed to the operation.
        conv_cfg: Optional convolution configuration object passed positionally.
        einsum_eq: Optional einsum subscripts equation string when ``name == 'einsum'``.

    Returns:
        tuple[int | None, ...] | list[tuple[int | None, ...]] | None: Inferred output shape(s), or ``None`` to fall back.
    """
    if name in ("conv1d", "conv2d", "conv3d", "conv_general_dilated") and len(call_args) >= 2:
        kernel = call_args[1]
        k_shape = parse_shape(kernel.shape) if isinstance(kernel, ShapeCarrierProtocol) else None
        cfg: ConvConfigProtocol | TensorLike | ConfigValue = (
            conv_cfg
            if conv_cfg is not None
            else (call_args[2] if len(call_args) >= 3 else shape_kwargs.get("config"))
        )
        if k_shape is not None and len(in_shape) >= 3 and len(k_shape) >= 3:
            rank = len(in_shape) - 2
            out_channels: int | None = k_shape[-1]
            strides_seq = (
                cfg.window_strides
                if isinstance(cfg, ConvConfigProtocol) and cfg.window_strides is not None
                else (1,) * rank
            )
            pad_str = (
                str(cfg.padding)
                if isinstance(cfg, ConvConfigProtocol) and isinstance(cfg.padding, str)
                else "VALID"
            )
            dil_seq = (
                cfg.rhs_dilation
                if isinstance(cfg, ConvConfigProtocol) and cfg.rhs_dilation is not None
                else (1,) * rank
            )
            out_spatial = builtins.tuple(
                _compute_spatial_dim(
                    in_shape[1 + i],
                    int(k_shape[i] or 1),
                    int(strides_seq[i]) if i < len(strides_seq) else 1,
                    pad_str,
                    int(dil_seq[i]) if i < len(dil_seq) else 1,
                )
                for i in range(rank)
            )
            return (in_shape[0], *out_spatial, out_channels)

    if name in ("max_pool", "average_pool"):
        w_raw = shape_kwargs.get("window_shape")
        s_raw = shape_kwargs.get("strides")
        p_raw = str(shape_kwargs.get("padding", "VALID"))
        if isinstance(w_raw, (list, builtins.tuple)) and len(w_raw) == len(in_shape):
            w_ints = [int(v) for v in w_raw if isinstance(v, (int, float))]
            s_seq = (
                [int(v) for v in s_raw if isinstance(v, (int, float))]
                if isinstance(s_raw, (list, builtins.tuple))
                else w_ints
            )
            if len(w_ints) == len(in_shape) and len(s_seq) == len(in_shape):
                return builtins.tuple(
                    in_shape[i]
                    if w_ints[i] == 1 and s_seq[i] == 1
                    else _compute_spatial_dim(in_shape[i], w_ints[i], s_seq[i], p_raw)
                    for i in range(len(in_shape))
                )

    if name in ("Concatenate", "concatenate") and len(call_args) >= 1:
        seq = call_args[0]
        if isinstance(seq, (list, builtins.tuple)):
            shapes: list[ShapeTuple] = [
                parse_shape(t.shape)
                for t in seq
                if isinstance(t, ShapeCarrierProtocol) and t.shape is not None
            ]
            first_s = shapes[0]
            ndim = len(first_s)
            ax_raw = shape_kwargs.get("axis", call_args[1] if len(call_args) > 1 else -1)
            ax = int(ax_raw) if isinstance(ax_raw, int) else -1
            norm_ax = ax if ax >= 0 else ndim + ax
            axis_dims: list[int | None] = [s[norm_ax] for s in shapes if len(s) == ndim]
            known_axis_dims: list[int] = [d for d in axis_dims if d is not None]
            total_dim: int | None = (
                None if len(known_axis_dims) != len(axis_dims) else builtins.sum(known_axis_dims)
            )
            res_list: list[int | None] = list(first_s)
            res_list[norm_ax] = total_dim
            return builtins.tuple(res_list)

    if name in ("matmul", "dot") and len(call_args) >= 2:
        rhs = call_args[1]
        r_shape = parse_shape(rhs.shape) if isinstance(rhs, ShapeCarrierProtocol) else None
        if r_shape is not None and len(in_shape) >= 1 and len(r_shape) >= 2:
            return (*in_shape[:-1], r_shape[-1])

    if name in ("max", "amax", "min", "amin", "sum", "prod", "any", "all"):
        ax_val = shape_kwargs.get("axis", call_args[1] if len(call_args) > 1 else None)
        keep_val = bool(shape_kwargs.get("keepdims", call_args[2] if len(call_args) > 2 else False))
        ndim = len(in_shape)
        axes_list = (
            [int(a) for a in ax_val if isinstance(a, int)]
            if isinstance(ax_val, (list, builtins.tuple))
            else ([int(ax_val)] if isinstance(ax_val, int) else [])
        )
        norm_axes = {a if a >= 0 else ndim + a for a in axes_list}
        if keep_val:
            return builtins.tuple(1 if i in norm_axes else in_shape[i] for i in range(ndim))
        return builtins.tuple(in_shape[i] for i in range(ndim) if i not in norm_axes)

    if name == "pad" and len(call_args) >= 2:
        pads = call_args[1]
        if (
            isinstance(pads, (list, builtins.tuple))
            and len(pads) == len(in_shape)
            and all(isinstance(p, (list, builtins.tuple)) and len(p) == 2 for p in pads)
        ):
            return builtins.tuple(
                None if d is None else d + int(p[0]) + int(p[1]) for d, p in zip(in_shape, pads)
            )

    if name == "permute" and len(call_args) >= 2:
        perm = call_args[1]
        if (
            isinstance(perm, (list, builtins.tuple))
            and len(perm) == len(in_shape)
            and all(isinstance(p, int) and 0 <= p < len(in_shape) for p in perm)
        ):
            return builtins.tuple(in_shape[int(p)] for p in perm)

    if name == "take" and len(call_args) >= 2:
        src_arg, idx_arg = call_args[0], call_args[1]
        src_s = (
            parse_shape(src_arg.shape) if isinstance(src_arg, ShapeCarrierProtocol) else in_shape
        )
        idx_s = parse_shape(idx_arg.shape) if isinstance(idx_arg, ShapeCarrierProtocol) else ()
        ax_raw = shape_kwargs.get("axis", call_args[2] if len(call_args) >= 3 else None)
        if ax_raw is None:
            return idx_s
        if isinstance(ax_raw, int) and not isinstance(ax_raw, bool) and len(src_s) > 0:
            norm_ax = ax_raw if ax_raw >= 0 else len(src_s) + ax_raw
            if 0 <= norm_ax < len(src_s):
                return (*src_s[:norm_ax], *idx_s, *src_s[norm_ax + 1 :])

    if name == "repeat" and len(call_args) >= 2:
        rep_raw = call_args[1]
        ax_raw = shape_kwargs.get("axis", call_args[2] if len(call_args) >= 3 else None)
        if isinstance(rep_raw, int) and not isinstance(rep_raw, bool):
            if ax_raw is None:
                if builtins.all(d is not None and d >= 0 for d in in_shape):
                    total = math.prod(int(d) for d in in_shape if d is not None)
                    return (total * rep_raw,)
                return (None,)
            if isinstance(ax_raw, int) and not isinstance(ax_raw, bool) and len(in_shape) > 0:
                norm_ax = ax_raw if ax_raw >= 0 else len(in_shape) + ax_raw
                if 0 <= norm_ax < len(in_shape):
                    cur_d = in_shape[norm_ax]
                    new_d = (cur_d * rep_raw) if cur_d is not None else None
                    return builtins.tuple(
                        new_d if i == norm_ax else in_shape[i] for i in range(len(in_shape))
                    )

    if name == "einsum" and einsum_eq is not None and "->" in einsum_eq:
        return _infer_einsum_symbolic_shape(einsum_eq, call_args)

    return None


def _infer_einsum_symbolic_shape(
    equation: str,
    operands: tuple[TensorLike, ...],
) -> ShapeTuple | None:
    """Infer symbolic output shape for an explicit ``lhs->rhs`` einsum equation.

    Args:
        equation: Einsum subscripts string containing ``'->'``.
        operands: Positional tensor operands matching the comma-separated lhs terms.

    Returns:
        ShapeTuple | None: Inferred output shape tuple, or ``None`` if arity mismatches.
    """
    lhs_raw, rhs_raw = equation.replace(" ", "").split("->", 1)
    terms = lhs_raw.split(",")
    if len(terms) != len(operands):
        return None
    dim_map: dict[str, int | None] = {}
    ellipsis_dims: ShapeTuple = ()
    for term, op in zip(terms, operands):
        op_s = parse_shape(op.shape) if isinstance(op, ShapeCarrierProtocol) else ()
        if "..." in term:
            pre, post = term.split("...", 1)
            ell_len = builtins.max(0, len(op_s) - len(pre) - len(post))
            ellipsis_dims = op_s[len(pre) : len(pre) + ell_len]
            for ch, d in zip(pre, op_s[: len(pre)]):
                dim_map[ch] = d if dim_map.get(ch) is None else dim_map[ch]
            for ch, d in zip(post, op_s[len(pre) + ell_len :]):
                dim_map[ch] = d if dim_map.get(ch) is None else dim_map[ch]
        else:
            for ch, d in zip(term, op_s):
                dim_map[ch] = d if dim_map.get(ch) is None else dim_map[ch]
    out_dims: list[int | None] = []
    idx = 0
    while idx < len(rhs_raw):
        if rhs_raw[idx : idx + 3] == "...":
            out_dims.extend(ellipsis_dims)
            idx += 3
        else:
            out_dims.append(dim_map.get(rhs_raw[idx]))
            idx += 1
    return builtins.tuple(out_dims)


def _broadcast_two_shapes(lhs: ShapeTuple, rhs: ShapeTuple) -> ShapeTuple:
    """Compute NumPy-compatible broadcast shape between two symbolic shape tuples.

    Args:
        lhs: Left operand shape tuple.
        rhs: Right operand shape tuple.

    Returns:
        ShapeTuple: Broadcast output shape tuple.
    """
    rank = builtins.max(len(lhs), len(rhs))
    padded_l: ShapeTuple = (1,) * (rank - len(lhs)) + lhs
    padded_r: ShapeTuple = (1,) * (rank - len(rhs)) + rhs
    result: list[int | None] = []
    for dl, dr in zip(padded_l, padded_r):
        if dl == 1:
            result.append(dr)
        elif dr == 1 or dl == dr:
            result.append(dl)
        else:
            result.append(None)
    return builtins.tuple(result)


def _coerce_shape_arg(raw: TensorLike | ConfigValue) -> ShapeTuple | None:
    """Parse a candidate shape tuple/sequence or integer into a ``ShapeTuple``.

    Args:
        raw: Candidate shape argument from positional or keyword call arguments.

    Returns:
        ShapeTuple | None: Parsed ``ShapeTuple`` if valid, else ``None``.
    """
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (raw,)
    if isinstance(raw, (list, builtins.tuple)):
        parsed_dims: list[int | None] = []
        for d in raw:
            if d is None:
                parsed_dims.append(None)
            elif isinstance(d, int) and not isinstance(d, bool):
                parsed_dims.append(d)
            else:
                return None
        return builtins.tuple(parsed_dims)
    return None


def compute_shape_propagation(
    name: str,
    in_shape: ShapeTuple | None,
    call_args: tuple[TensorLike, ...] = (),
    shape_kwargs: dict[str, ConfigValue] | None = None,
) -> ShapeTuple | list[ShapeTuple]:
    """Propagate symbolic output tensor shape(s) for operation ``name``.

    Args:
        name: Canonical operation identifier.
        in_shape: Primary input tensor shape tuple, or ``None`` if unranked.
        call_args: Positional arguments passed to the operation.
        shape_kwargs: Optional keyword configuration arguments passed to the operation.

    Returns:
        ShapeTuple | list[ShapeTuple]: Inferred output shape tuple (or list of shape tuples).
    """
    if in_shape is None:
        return ()
    kw: dict[str, ConfigValue] = shape_kwargs if shape_kwargs is not None else {}
    ndim = len(in_shape)

    if name == "reshape":
        raw_target = call_args[1] if len(call_args) >= 2 else kw.get("newshape", kw.get("shape"))
        target = _coerce_shape_arg(raw_target)
        if target is not None:
            if -1 in target and builtins.all(d is not None and d >= 0 for d in in_shape):
                total = math.prod(int(d) for d in in_shape if d is not None)
                known = [int(d) for d in target if d is not None and d != -1]
                denom = math.prod(known) if known else 1
                inferred = (total // denom) if denom > 0 and total % denom == 0 else None
                return builtins.tuple(inferred if d == -1 else d for d in target)
            return builtins.tuple(None if d == -1 else d for d in target)

    if name == "expand_dims":
        ax_raw = call_args[1] if len(call_args) >= 2 else kw.get("axis", 0)
        if isinstance(ax_raw, int) and not isinstance(ax_raw, bool):
            out_rank = ndim + 1
            norm_ax = ax_raw if ax_raw >= 0 else out_rank + ax_raw
            clamped = builtins.max(0, builtins.min(out_rank, norm_ax))
            dims = list(in_shape)
            dims.insert(clamped, 1)
            return builtins.tuple(dims)

    if name == "squeeze":
        ax_raw = call_args[1] if len(call_args) >= 2 else kw.get("axis")
        if ax_raw is None:
            return builtins.tuple(d for d in in_shape if d != 1)
        axes = (
            [int(a) for a in ax_raw if isinstance(a, int)]
            if isinstance(ax_raw, (list, builtins.tuple))
            else ([int(ax_raw)] if isinstance(ax_raw, int) else [])
        )
        norm_axes = {a if a >= 0 else ndim + a for a in axes}
        return builtins.tuple(d for i, d in enumerate(in_shape) if not (i in norm_axes and d == 1))

    if name == "transpose":
        axes_raw = call_args[1] if len(call_args) >= 2 else kw.get("axes")
        if axes_raw is None:
            return builtins.tuple(reversed(in_shape))
        perm = _coerce_shape_arg(axes_raw)
        if (
            perm is not None
            and len(perm) == ndim
            and builtins.all(p is not None and 0 <= p < ndim for p in perm)
        ):
            return builtins.tuple(in_shape[int(p)] for p in perm if p is not None)

    if name in ("ravel", "flatten"):
        if builtins.all(d is not None and d >= 0 for d in in_shape):
            return (math.prod(int(d) for d in in_shape if d is not None),)
        return (None,)

    if name == "broadcast_to":
        raw_target = call_args[1] if len(call_args) >= 2 else kw.get("shape")
        target = _coerce_shape_arg(raw_target)
        if target is not None:
            return target

    if name == "one_hot":
        nc_raw = call_args[1] if len(call_args) >= 2 else kw.get("num_classes")
        if isinstance(nc_raw, int) and not isinstance(nc_raw, bool):
            return (*in_shape, int(nc_raw))

    if name == "split" and ndim > 0:
        sec_raw = call_args[1] if len(call_args) >= 2 else kw.get("indices_or_sections", 1)
        ax_raw = call_args[2] if len(call_args) >= 3 else kw.get("axis", 0)
        norm_ax = (
            (ax_raw if ax_raw >= 0 else ndim + ax_raw)
            if isinstance(ax_raw, int) and not isinstance(ax_raw, bool)
            else 0
        )
        clamped_ax = builtins.max(0, builtins.min(ndim - 1, norm_ax))
        ax_dim = in_shape[clamped_ax]
        if isinstance(sec_raw, int) and not isinstance(sec_raw, bool) and sec_raw >= 1:
            part_d = (ax_dim // sec_raw) if (ax_dim is not None and ax_dim % sec_raw == 0) else None
            part_shape = builtins.tuple(
                part_d if i == clamped_ax else in_shape[i] for i in range(ndim)
            )
            return [part_shape for _ in range(sec_raw)]
        if isinstance(sec_raw, (list, builtins.tuple)):
            cuts = [int(c) for c in sec_raw if isinstance(c, int) and not isinstance(c, bool)]
            bounds: list[int | None] = [0, *cuts, ax_dim]
            split_shapes: list[ShapeTuple] = []
            for start_b, end_b in zip(bounds[:-1], bounds[1:]):
                seg_d = (end_b - start_b) if (start_b is not None and end_b is not None) else None
                split_shapes.append(
                    builtins.tuple(seg_d if i == clamped_ax else in_shape[i] for i in range(ndim))
                )
            return split_shapes

    if name in ("mean", "var", "std", "argmax", "argmin", "count_nonzero", "logsumexp"):
        ax_val = kw.get("axis", call_args[1] if len(call_args) >= 2 else None)
        keep_val = bool(kw.get("keepdims", False))
        if ax_val is None:
            return (1,) * ndim if keep_val else ()
        axes_list = (
            [int(a) for a in ax_val if isinstance(a, int)]
            if isinstance(ax_val, (list, builtins.tuple))
            else ([int(ax_val)] if isinstance(ax_val, int) else [])
        )
        norm_axes = {a if a >= 0 else ndim + a for a in axes_list}
        if keep_val:
            return builtins.tuple(1 if i in norm_axes else in_shape[i] for i in range(ndim))
        return builtins.tuple(in_shape[i] for i in range(ndim) if i not in norm_axes)

    out_shape: ShapeTuple = in_shape
    for extra in call_args[1:]:
        if isinstance(extra, ShapeCarrierProtocol) and extra.shape is not None:
            out_shape = _broadcast_two_shapes(out_shape, parse_shape(extra.shape))
    return out_shape


_DispatchArg = Union[
    TensorLike,
    ConfigValue,
    DTypeLike,
    Callable[..., TensorLike],
    ConvConfigProtocol,
    Sequence["_DispatchArg"],
    Mapping[str, "_DispatchArg"],
]


def _coerce_pos_tensor_arg(
    arg: _DispatchArg,
) -> TensorLike | None:
    """Coerce a positional call argument into ``TensorLike`` when applicable for shape inference.

    Args:
        arg: Candidate positional argument passed to an operation.

    Returns:
        TensorLike | None: Narrowed ``TensorLike`` (including sequences of tensors) or ``None``.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(
        arg,
        (
            Tensor,
            KerasTensor,
            ShapeCarrierProtocol,
            int,
            float,
            bool,
            complex,
            bytes,
        ),
    ):
        return arg
    if isinstance(arg, (list, builtins.tuple)):
        items: list[TensorLike] = []
        for elem in arg:
            coerced = _coerce_pos_tensor_arg(elem)
            if coerced is None:
                return None
            items.append(coerced)
        return items if isinstance(arg, list) else builtins.tuple(items)
    return None


_BOOL_OUTPUT_OPS: frozenset[str] = frozenset(
    {
        "all",
        "any",
        "equal",
        "greater",
        "greater_equal",
        "isfinite",
        "isinf",
        "isnan",
        "less",
        "less_equal",
        "logical_and",
        "logical_not",
        "logical_or",
        "logical_xor",
        "not_equal",
    }
)

_SYMBOLIC_OP_COUNTER: list[int] = [0]


class _SymbolicOpLayer:
    """Lightweight Functional-DAG operation node replaying a ``zero_keras.ops`` call at runtime."""

    def __init__(
        self,
        op_name: str,
        eval_fn: Callable[[Sequence[TensorLike]], TensorLike],
    ) -> None:
        """Initialize a symbolic operation wrapper for ``Functional`` DAG tracking.

        Args:
            op_name: Canonical operation name.
            eval_fn: Runtime evaluator receiving resolved input tensors in positional order.
        """
        idx = _SYMBOLIC_OP_COUNTER[0]
        _SYMBOLIC_OP_COUNTER[0] = idx + 1
        self._op_name: str = op_name
        self.name: str = f"symbolic_{op_name}_{idx}"
        self._inbound_nodes: list[Node] = []
        self._eval_fn: Callable[[Sequence[TensorLike]], TensorLike] = eval_fn

    def get_config(self) -> ConfigDict:
        """Return serializable metadata for this symbolic operation node.

        Returns:
            ConfigDict: Dictionary containing ``name`` and ``op_name``.
        """
        return {"name": self.name, "op_name": self._op_name}

    def __call__(self, inputs: TensorLike) -> TensorLike:
        """Evaluate the recorded operation on concrete or compiler-traced ``inputs``.

        Args:
            inputs: Single tensor or sequence of resolved runtime tensors matching ``node.inputs``.

        Returns:
            TensorLike: Evaluated tensor or sequence of tensors.
        """
        rt_seq: Sequence[TensorLike] = (
            inputs if isinstance(inputs, (list, builtins.tuple)) else (inputs,)
        )
        return self._eval_fn(rt_seq)


def _infer_getitem_shape(
    in_shape: ShapeTuple | None,
    key: TensorIndex | OpValue,
) -> ShapeTuple | None:
    """Infer symbolic output shape for ``KerasTensor.__getitem__``.

    Args:
        in_shape: Symbolic input tensor shape or ``None``.
        key: Index or slice key tuple.

    Returns:
        ShapeTuple | None: Inferred sliced shape tuple, or ``None`` if unranked.
    """
    if in_shape is None:
        return None
    keys = key if isinstance(key, builtins.tuple) else (key,)
    out_dims: list[int | None] = []
    in_idx = 0
    for item in keys:
        if item is Ellipsis:
            remaining_explicit = builtins.sum(
                1 for k in keys if k is not Ellipsis and k is not None
            )
            ell_span = builtins.max(0, len(in_shape) - remaining_explicit)
            out_dims.extend(in_shape[in_idx : in_idx + ell_span])
            in_idx += ell_span
        elif item is None:
            out_dims.append(1)
        elif isinstance(item, int) and not isinstance(item, bool):
            in_idx += 1
        elif isinstance(item, builtins.slice):
            cur_d = in_shape[in_idx] if in_idx < len(in_shape) else None
            if cur_d is not None and cur_d >= 0:
                start, stop, step = item.indices(cur_d)
                out_dims.append(builtins.max(0, len(range(start, stop, step))))
            else:
                out_dims.append(None)
            in_idx += 1
        else:
            out_dims.append(None)
            in_idx += 1
    if in_idx < len(in_shape):
        out_dims.extend(in_shape[in_idx:])
    return builtins.tuple(out_dims)


def _attach_symbolic_unary_history(
    op_name: str,
    sym_in: TensorLike,
    sym_out: TensorLike,
    unary_fn: Callable[[TensorLike], TensorLike],
) -> None:
    """Attach a ``_SymbolicOpLayer`` ``Node`` linking ``sym_in`` to ``sym_out``.

    Args:
        op_name: Operation identifier for node naming.
        sym_in: Upstream symbolic ``KerasTensor``.
        sym_out: Downstream symbolic ``KerasTensor`` output.
        unary_fn: Runtime unary callable invoked during ``Functional.call``.
    """
    op_layer = _SymbolicOpLayer(op_name, lambda seq: unary_fn(seq[0]))
    _ = Node(operation=op_layer, call_args=[sym_in], call_kwargs={}, outputs=sym_out)


def _contains_keras_tensor(
    val: _DispatchArg | Sequence[_DispatchArg] | Mapping[str, _DispatchArg],
) -> bool:
    """Return whether ``val`` contains an unbacked Functional-API symbolic ``KerasTensor``.

    Data-backed ``KerasTensor`` instances (wrapping concrete arrays or compiler ``ProxyTensor``s)
    return ``False`` so they route directly through ``ml_switcheroo_compiler.ops``.

    Args:
        val: Candidate argument, sequence, or mapping.

    Returns:
        bool: ``True`` iff at least one leaf is a symbolic ``KerasTensor`` (``kt.is_keras_symbolic``).
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(val, KerasTensor):
        return val.is_keras_symbolic
    if isinstance(val, (list, builtins.tuple)):
        return builtins.any(_contains_keras_tensor(item) for item in val)
    if isinstance(val, Mapping):
        return builtins.any(_contains_keras_tensor(item) for item in val.values())
    return False


def _collect_symbolic_inputs(
    val: _DispatchArg | Sequence[_DispatchArg] | Mapping[str, _DispatchArg],
    acc: list[TensorLike],
    seen: set[int],
) -> None:
    """Collect unique symbolic ``KerasTensor`` leaves from ``val`` in traversal order.

    Args:
        val: Candidate argument, sequence, or mapping.
        acc: Mutable output list of symbolic ``KerasTensor`` objects.
        seen: Set of object IDs already added to ``acc``.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(val, KerasTensor):
        if val.is_keras_symbolic and id(val) not in seen:
            seen.add(id(val))
            acc.append(val)
        return
    if isinstance(val, (list, builtins.tuple)):
        for item in val:
            _collect_symbolic_inputs(item, acc, seen)
    elif isinstance(val, Mapping):
        for item in val.values():
            _collect_symbolic_inputs(item, acc, seen)


def _unwrap_concrete_arg(val: _DispatchArg) -> _DispatchArg:
    """Unwrap data-backed ``KerasTensor`` and ``Variable`` operands into compiler ``Tensor``s.

    Args:
        val: Raw argument destined for a compiler operation.

    Returns:
        _DispatchArg: Unwrapped argument with data-backed ``KerasTensor``s converted to ``Tensor``.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(val, SupportsUnderlyingTensor):
        return val._tensor
    if isinstance(val, KerasTensor) and not val.is_keras_symbolic:
        if isinstance(val.data, Tensor):
            return val.data
        return as_eager_tensor(val.data, dtype=val.dtype)
    if isinstance(val, list):
        return [_unwrap_concrete_arg(item) for item in val]
    if isinstance(val, builtins.tuple):
        return builtins.tuple(_unwrap_concrete_arg(item) for item in val)
    return val


def _substitute_symbolic_arg(
    val: _DispatchArg,
    sub_map: Mapping[int, TensorLike],
) -> _DispatchArg:
    """Substitute symbolic ``KerasTensor`` leaves using ``sub_map`` and unwrap concrete wrappers.

    Args:
        val: Template call argument recorded during Functional graph construction.
        sub_map: Mapping from ``id(symbolic_keras_tensor)`` to runtime tensor value.

    Returns:
        _DispatchArg: Resolved runtime argument ready for ``msc_op``.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(val, KerasTensor) and id(val) in sub_map:
        return _unwrap_concrete_arg(sub_map[id(val)])
    if isinstance(val, list):
        return [_substitute_symbolic_arg(item, sub_map) for item in val]
    if isinstance(val, builtins.tuple):
        return builtins.tuple(_substitute_symbolic_arg(item, sub_map) for item in val)
    return _unwrap_concrete_arg(val)


def _infer_traced_proxy_shape(
    name: str,
    unwrapped_args: Sequence[_DispatchArg],
    unwrapped_kwargs: Mapping[str, _DispatchArg],
) -> tuple[int | str, ...] | None:
    """Infer traced ``ProxyTensor`` shape preserving symbolic ``str`` dimensions when compiler shape is ``()``.

    Args:
        name: Standardized operation name.
        unwrapped_args: Unwrapped positional arguments passed to ``msc_op``.
        unwrapped_kwargs: Unwrapped keyword arguments passed to ``msc_op``.

    Returns:
        tuple[int | str, ...] | None: Restored shape tuple preserving ``int | str`` dims, or ``None``.
    """
    if (
        name not in ("max_pool", "average_pool", "avg_pool")
        or len(unwrapped_args) < 1
        or not isinstance(unwrapped_args[0], Tensor)
    ):
        return None
    in_dims = builtins.tuple(
        d if isinstance(d, (int, str)) and not isinstance(d, bool) else str(d)
        for d in unwrapped_args[0].shape
    )
    w_raw = unwrapped_kwargs.get(
        "window_shape", unwrapped_args[1] if len(unwrapped_args) >= 2 else None
    )
    s_raw = unwrapped_kwargs.get(
        "strides", unwrapped_args[2] if len(unwrapped_args) >= 3 else w_raw
    )
    p_raw = str(unwrapped_kwargs.get("padding", "VALID"))
    if not isinstance(w_raw, (list, builtins.tuple)) or len(w_raw) != len(in_dims):
        return None
    w_ints = [int(v) for v in w_raw if isinstance(v, (int, float))]
    s_ints = (
        [int(v) for v in s_raw if isinstance(v, (int, float))]
        if isinstance(s_raw, (list, builtins.tuple))
        else w_ints
    )
    pooled: list[int | str] = []
    for idx_p, cur_d in enumerate(in_dims):
        w_i = w_ints[idx_p] if idx_p < len(w_ints) else 1
        s_i = s_ints[idx_p] if idx_p < len(s_ints) else 1
        if w_i == 1 and s_i == 1:
            pooled.append(cur_d)
        elif isinstance(cur_d, int) and cur_d > 0:
            sp_d = _compute_spatial_dim(cur_d, w_i, s_i, p_raw)
            pooled.append(sp_d if sp_d is not None else cur_d)
        else:
            pooled.append(cur_d)
    return builtins.tuple(pooled)


def _maybe_restore_traced_shape(
    name: str,
    out_tensor: Tensor,
    unwrapped_args: Sequence[_DispatchArg],
    unwrapped_kwargs: Mapping[str, _DispatchArg],
) -> Tensor:
    """Attach inferred symbolic/concrete shape to a traced ``ProxyTensor`` when ``msc_op`` emitted ``()``.

    Args:
        name: Standardized operation name.
        out_tensor: Output ``Tensor`` with empty ``()`` shape.
        unwrapped_args: Unwrapped positional arguments passed to ``msc_op``.
        unwrapped_kwargs: Unwrapped keyword arguments passed to ``msc_op``.

    Returns:
        Tensor: ``Tensor`` with restored shape metadata when applicable.
    """
    from ml_switcheroo_compiler.core.tensor import TensorConfig
    from ml_switcheroo_compiler.tracing.state import global_tracing_state
    from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

    if not isinstance(out_tensor.data, ProxyTensor):
        return out_tensor
    inferred = _infer_traced_proxy_shape(name, unwrapped_args, unwrapped_kwargs)
    if inferred is None or len(inferred) == 0:
        return out_tensor
    node_id = str(out_tensor.data.id)
    active_g = global_tracing_state.active_graph
    if active_g is not None and node_id in active_g.nodes:
        active_g.nodes[node_id].shape_metadata = inferred
    return Tensor(
        ProxyTensor(node_id, inferred, out_tensor.dtype.value),
        TensorConfig(inferred, out_tensor.dtype, out_tensor.device),
    )


def _normalize_msc_output(out_raw: OpValue) -> TensorLike:
    """Normalize a raw ``ml_switcheroo_compiler.ops`` return payload into ``TensorLike``.

    Args:
        out_raw: Raw return value from ``msc_op``.

    Returns:
        TensorLike: Normalized ``Tensor``, ``KerasTensor``, scalar, list, or tuple.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(out_raw, (Tensor, KerasTensor)):
        return out_raw
    if isinstance(out_raw, (int, float, bool, complex, bytes)):
        return out_raw
    if isinstance(out_raw, list):
        return [
            item if isinstance(item, (Tensor, KerasTensor)) else as_eager_tensor(item)
            for item in out_raw
        ]
    if isinstance(out_raw, builtins.tuple):
        return builtins.tuple(
            item if isinstance(item, (Tensor, KerasTensor)) else as_eager_tensor(item)
            for item in out_raw
        )
    return as_eager_tensor(out_raw)


def _resolve_symbolic_output_dtype(
    name: str,
    primary_dtype: str,
    pos_tensors: tuple[TensorLike, ...],
    shape_kwargs: Mapping[str, ConfigValue],
) -> str:
    """Determine the symbolic ``KerasTensor`` dtype for operation ``name``.

    Args:
        name: Operation name.
        primary_dtype: Dtype string of the primary symbolic ``KerasTensor`` input.
        pos_tensors: Positional tensor operands passed to the operation.
        shape_kwargs: Keyword configuration arguments.

    Returns:
        str: Canonical output dtype string.
    """
    if name == "cast":
        raw_dt = shape_kwargs.get("dtype")
        if isinstance(raw_dt, str):
            return parse_dtype_str(raw_dt)
    if name in _BOOL_OUTPUT_OPS:
        return "bool"
    if (
        name == "take"
        and len(pos_tensors) >= 1
        and isinstance(pos_tensors[0], DTypeCarrierProtocol)
    ):
        return parse_dtype_str(pos_tensors[0].dtype)
    return primary_dtype


def _dispatch_op(
    name: str,
    msc_op: Callable[..., OpValue],
    args: tuple[TensorLike, ...],
    kwargs: dict[str, ConfigValue],
    bound_params: tuple[
        tuple[
            str,
            TensorLike | ConfigValue | DTypeLike | Callable[..., TensorLike],
            TensorLike | ConfigValue | DTypeLike | Callable[..., TensorLike],
            bool,
        ],
        ...,
    ] = (),
) -> TensorLike:
    """Execute an operation via ``ml_switcheroo_compiler.ops`` or record a symbolic Functional node.

    Args:
        name: Standardized operation name.
        msc_op: Underlying compiler callable.
        args: Positional tensor or scalar arguments.
        kwargs: Keyword configuration arguments.
        bound_params: Optional sequence of ``(name, value, default, is_mandatory)`` tuples.

    Returns:
        TensorLike: Resulting eager/traced ``Tensor``, symbolic ``KerasTensor``, or list/tuple.
    """
    import inspect
    from zero_keras.core_layers import KerasTensor

    call_args: list[_DispatchArg] = list(args[:1])
    call_kwargs: dict[str, _DispatchArg] = dict(kwargs)
    shape_kwargs: dict[str, ConfigValue] = dict(kwargs)
    sig_params: set[str] = set()
    req_pos = 1
    if bound_params:
        sig_obj = inspect.signature(msc_op)
        sig_params = set(sig_obj.parameters.keys())
        req_pos = builtins.sum(
            1
            for p in sig_obj.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        )
    for idx, (p_name, p_val_raw, p_default, is_mandatory) in enumerate(bound_params):
        _ = idx
        p_val: TensorLike | ConfigValue | Callable[..., TensorLike] = (
            parse_dtype_str(p_val_raw)
            if isinstance(p_val_raw, (DType, DTypePolicyProtocol))
            else p_val_raw
        )
        if is_mandatory:
            if p_val is not None or name == "cast":
                call_args.append(p_val)
                if isinstance(p_val, (int, float, bool, str, tuple, list, dict)) or p_val is None:
                    shape_kwargs.setdefault(p_name, p_val)
        elif (
            (p_val is not None)
            if p_default is None
            else (not isinstance(p_val, type(p_default)) or p_val != p_default)
        ):
            if isinstance(p_val, (int, float, bool, str, tuple, list, dict)) or p_val is None:
                shape_kwargs.setdefault(p_name, p_val)
            if len(call_args) < req_pos and p_name not in sig_params:
                call_args.append(p_val)
            elif p_name in sig_params or (
                "kwargs" in sig_params
                and p_name not in ("x1", "x2", "y", "stop", "step", "k", " axes")
            ):
                call_kwargs[p_name] = p_val
            else:
                call_args.append(p_val)
    call_args.extend(args[1:])

    if _contains_keras_tensor(call_args) or _contains_keras_tensor(call_kwargs):
        import zero_keras.ops as _zk_ops

        sym_inputs: list[TensorLike] = []
        seen_sym: set[int] = set()
        _collect_symbolic_inputs(call_args, sym_inputs, seen_sym)
        _collect_symbolic_inputs(call_kwargs, sym_inputs, seen_sym)
        primary_sym = sym_inputs[0]
        primary_kt = primary_sym if isinstance(primary_sym, KerasTensor) else KerasTensor(None)

        pos_list: list[TensorLike] = []
        conv_cfg: ConvConfigProtocol | None = None
        einsum_eq: str | None = (
            call_args[0]
            if name == "einsum" and len(call_args) >= 1 and isinstance(call_args[0], str)
            else None
        )
        for idx_a, a_raw in enumerate(call_args):
            if idx_a == 0 and einsum_eq is not None:
                continue
            if isinstance(a_raw, ConvConfigProtocol):
                conv_cfg = a_raw
            elif (coerced_a := _coerce_pos_tensor_arg(a_raw)) is not None:
                pos_list.append(coerced_a)
        pos_tensors: tuple[TensorLike, ...] = builtins.tuple(pos_list)
        custom_shape = (
            _infer_symbolic_shape(
                name,
                primary_kt.shape,
                pos_tensors,
                shape_kwargs,
                conv_cfg=conv_cfg,
                einsum_eq=einsum_eq,
            )
            if primary_kt.shape is not None
            else None
        )
        shape_or_shapes = (
            custom_shape
            if custom_shape is not None
            else _zk_ops.compute_shape_propagation(
                name, primary_kt.shape, pos_tensors, shape_kwargs
            )
        )
        out_dt = _resolve_symbolic_output_dtype(name, primary_kt.dtype, pos_tensors, shape_kwargs)
        saved_args = builtins.tuple(call_args)
        saved_kwargs = dict(call_kwargs)

        def _replay_symbolic_op(rt_seq: Sequence[TensorLike]) -> TensorLike:
            """Replay ``msc_op`` with symbolic ``KerasTensor`` inputs replaced by ``rt_seq``.

            Args:
                rt_seq: Runtime tensors corresponding to ``sym_inputs``.

            Returns:
                TensorLike: Normalized runtime output of ``msc_op``.
            """
            sub_map: dict[int, TensorLike] = {
                id(sym_t): rt_t for sym_t, rt_t in zip(sym_inputs, rt_seq)
            }
            resolved_a = [_substitute_symbolic_arg(a, sub_map) for a in saved_args]
            resolved_kw = {k: _substitute_symbolic_arg(v, sub_map) for k, v in saved_kwargs.items()}
            rep_out = _normalize_msc_output(msc_op(*resolved_a, **resolved_kw))
            if isinstance(rep_out, Tensor) and len(rep_out.shape) == 0:
                return _maybe_restore_traced_shape(name, rep_out, resolved_a, resolved_kw)
            return rep_out

        op_layer = _SymbolicOpLayer(name, _replay_symbolic_op)
        if isinstance(shape_or_shapes, list):
            multi_out: list[TensorLike] = [KerasTensor(s, dtype=out_dt) for s in shape_or_shapes]
            _ = Node(operation=op_layer, call_args=sym_inputs, call_kwargs={}, outputs=multi_out)
            return multi_out
        single_out = KerasTensor(shape_or_shapes, dtype=out_dt)
        _ = Node(operation=op_layer, call_args=sym_inputs, call_kwargs={}, outputs=single_out)
        return single_out

    unwrapped_args = [_unwrap_concrete_arg(a) for a in call_args]
    unwrapped_kwargs = {k: _unwrap_concrete_arg(v) for k, v in call_kwargs.items()}
    out_raw: OpValue = msc_op(*unwrapped_args, **unwrapped_kwargs)
    out_norm = _normalize_msc_output(out_raw)
    if isinstance(out_norm, Tensor) and len(out_norm.shape) == 0:
        return _maybe_restore_traced_shape(name, out_norm, unwrapped_args, unwrapped_kwargs)
    return out_norm


def _dispatch_tensor_op(
    name: str,
    msc_op: Callable[..., OpValue],
    args: tuple[TensorLike, ...],
    kwargs: dict[str, ConfigValue],
    bound_params: tuple[
        tuple[
            str,
            TensorLike | ConfigValue | DTypeLike | Callable[..., TensorLike],
            TensorLike | ConfigValue | DTypeLike | Callable[..., TensorLike],
            bool,
        ],
        ...,
    ] = (),
) -> EvaluatedTensor:
    """Execute a single-tensor operation eagerly or symbolically returning ``EvaluatedTensor``.

    Args:
        name: Standardized operation name.
        msc_op: Underlying compiler callable.
        args: Positional tensor or scalar arguments.
        kwargs: Keyword configuration arguments.
        bound_params: Optional sequence of ``(name, value, default, is_mandatory)`` tuples.

    Returns:
        EvaluatedTensor: Resulting eager ``Tensor`` or symbolic ``KerasTensor``.
    """
    from zero_keras.tensors import KerasTensor

    res = _dispatch_op(name, msc_op, args, kwargs, bound_params)
    if isinstance(res, (Tensor, KerasTensor)):
        return res
    return as_eager_tensor(res)


def _wrap_op(name: str, msc_op: SupportsCall) -> SupportsCall:
    """Create a symbolic-aware wrapper around a compiler operation.

    Args:
        name: Operation name.
        msc_op: Compiler operation callable.

    Returns:
        SupportsCall: Wrapped operation callable.
    """

    def wrapper(*args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
        """Invoke the wrapped operation.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(name, msc_op, args, kwargs)

    return wrapper


class _ContextArchiveProtocol:
    """Typed context manager wrapper for loaded ``.npz`` archive dictionaries."""

    def __init__(self, archive: OpValue) -> None:
        """Initialize the archive context wrapper.

        Args:
            archive: Raw archive object returned by backend ``load``.
        """
        self._archive: OpValue | _ArchiveContextManagerProtocol = archive
        self._stack: contextlib.ExitStack = contextlib.ExitStack()

    def __enter__(self) -> dict[str, Tensor]:
        """Enter context and return the mapping of archive array keys to tensors.

        Returns:
            dict[str, Tensor]: Mapping of array names to tensors.
        """
        if isinstance(self._archive, _ArchiveContextManagerProtocol):
            return self._stack.enter_context(self._archive)
        if isinstance(self._archive, dict):
            return {
                str(k): (v if isinstance(v, Tensor) else as_eager_tensor(v))
                for k, v in self._archive.items()
            }
        return {}

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None = None,
    ) -> None:
        """Exit archive context.

        Args:
            exc_type: Exception type if raised.
            exc_val: Exception instance if raised.
            exc_tb: Traceback object if raised.
        """
        _ = exc_type, exc_val, exc_tb
        self._stack.close()


def associative_scan(
    f: TensorLike,
    elems: TensorLike | None = None,
    reverse: bool | TensorLike = False,
    axis: TensorLike = 0,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> TensorLike:
    """Performs a scan with an associative binary operation, in parallel.

    Args:
        f: Callable function to wrap, differentiate, or map over inputs.
        elems: Sequence tensor scanned along its leading dimension.
        reverse: Whether to iterate or cumulate in reverse order along the axis.
        axis: Axis or axes along which the operation is performed.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        TensorLike: Operation result.
    """
    return _dispatch_op(
        "associative_scan",
        msc_ops.associative_scan,
        (f, *args),
        kwargs,
        (
            ("elems", elems, None, True),
            ("reverse", reverse, False, False),
            ("axis", axis, 0, False),
        ),
    )


def cast(
    x: TensorLike,
    dtype: DTypeLike | TensorLike = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Cast a tensor to the desired dtype.

    Args:
        x: Input tensor.
        dtype: Target or output tensor data type.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    from zero_keras.utils.generic_utils import standardize_dtype

    norm_dtype: TensorLike | str | None = (
        standardize_dtype(dtype) if isinstance(dtype, (str, DType, DTypePolicyProtocol)) else dtype
    )
    return _dispatch_tensor_op(
        "cast", msc_ops.cast, (x, *args), kwargs, (("dtype", norm_dtype, None, True),)
    )


def cond(
    pred: TensorLike,
    true_fn: Callable[[], TensorLike] | TensorLike | None = None,
    false_fn: Callable[[], TensorLike] | TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Conditionally applies `true_fn` or `false_fn`.

    Args:
        pred: Boolean scalar predicate selecting which branch to execute.
        true_fn: Callable invoked when ``pred`` evaluates to ``True``.
        false_fn: Callable invoked when ``pred`` evaluates to ``False``.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "cond",
        msc_ops.cond,
        (pred, *args),
        kwargs,
        (("true_fn", true_fn, None, True), ("false_fn", false_fn, None, True)),
    )


def convert_to_numpy(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> OpValue:
    """Convert a tensor to a NumPy array.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        OpValue: Result backend/NumPy array of ``convert_to_numpy``.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(x, KerasTensor) and x.data is None:
        return x
    return msc_ops.convert_to_numpy(as_eager_tensor(x), *args, **kwargs)


def convert_to_tensor(
    x: TensorLike,
    dtype: DTypeLike | TensorLike = None,
    sparse: bool | TensorLike | None = None,
    ragged: bool | TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Convert a NumPy array or Python array to a tensor.

    Args:
        x: Input tensor.
        dtype: Target or output tensor data type.
        sparse: Whether to return sparse coordinate grids instead of dense grids.
        ragged: Whether to return ragged outputs when segment lengths vary.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    from zero_keras.utils.generic_utils import standardize_dtype

    norm_dtype: TensorLike | str | None = (
        standardize_dtype(dtype) if isinstance(dtype, (str, DType, DTypePolicyProtocol)) else dtype
    )
    return _dispatch_tensor_op(
        "convert_to_tensor",
        msc_ops.convert_to_tensor,
        (x, *args),
        kwargs,
        (
            ("dtype", norm_dtype, None, False),
            ("sparse", sparse, None, False),
            ("ragged", ragged, None, False),
        ),
    )


def custom_gradient(
    f: Callable[..., TensorLike] | TensorLike,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> Callable[..., EvaluatedTensor] | TensorLike:
    """Decorator to define a function with a custom gradient.

    Args:
        f: Callable function to wrap, differentiate, or map over inputs.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        Callable[..., EvaluatedTensor] | TensorLike: Wrapped custom-gradient callable or symbolic tensor.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(f, KerasTensor):
        return f
    raw_wrapped = msc_ops.custom_gradient(f, *args, **kwargs)
    if callable(raw_wrapped):

        def _wrapped_custom_grad(
            *call_args: TensorLike,
        ) -> EvaluatedTensor:
            """Execute the custom-gradient wrapped forward callable.

            Args:
                *call_args: Positional tensor arguments.

            Returns:
                EvaluatedTensor: Forward computation output tensor.
            """
            res_val = raw_wrapped(*call_args)
            return (
                res_val if isinstance(res_val, (Tensor, KerasTensor)) else as_eager_tensor(res_val)
            )

        return _wrapped_custom_grad
    return as_eager_tensor(raw_wrapped)


def dtype(x: TensorLike) -> str:
    """Return the standardized dtype string of tensor ``x``.

    Args:
        x: Input tensor or symbolic KerasTensor.

    Returns:
        str: Standardized dtype string.
    """
    from zero_keras.types import SymbolicTensorProtocol
    from zero_keras.utils.generic_utils import standardize_dtype

    if isinstance(x, (Tensor, SymbolicTensorProtocol)):
        return str(standardize_dtype(x.dtype))
    t = convert_to_tensor(x)
    return str(standardize_dtype(t.dtype))


def dynamic_update_slice(
    inputs: TensorLike,
    update: TensorLike,
    start_indices: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Update a slice of ``inputs`` with ``update`` starting at ``start_indices``.

    Args:
        inputs: Destination tensor to update.
        update: Slice values to write into ``inputs``.
        start_indices: Starting coordinate indices for the slice update.
        *args: Additional positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Tensor with the updated slice.
    """
    pos = (
        (inputs, update, *args) if start_indices is None else (inputs, update, start_indices, *args)
    )
    return _dispatch_tensor_op(
        "dynamic_update_slice", _msc_dynamic_slicing_dynamic_update_slice, pos, kwargs
    )


def fori_loop(
    lower: TensorLike,
    upper: TensorLike | None = None,
    body_fun: TensorLike | None = None,
    init_val: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> TensorLike:
    """For loop implementation.

    Args:
        lower: Lower bound scalar or boolean flag indicating a lower-triangular matrix.
        upper: Upper bound scalar or boolean flag indicating an upper-triangular matrix.
        body_fun: Loop body function taking ``(index, state)`` and returning updated state.
        init_val: Initial loop carry state value.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        TensorLike: Operation result.
    """
    return _dispatch_op(
        "fori_loop",
        msc_ops.fori_loop,
        (lower, *args),
        kwargs,
        (
            ("upper", upper, None, True),
            ("body_fun", body_fun, None, True),
            ("init_val", init_val, None, True),
        ),
    )


def is_tensor(x: TensorLike) -> bool:
    """Return whether ``x`` is a backend Tensor, Variable, or KerasTensor.

    Args:
        x: Candidate value.

    Returns:
        bool: True if ``x`` is a tensor object.
    """
    from zero_keras.core_layers import KerasTensor, Variable

    return isinstance(x, (Tensor, KerasTensor, Variable))


@overload
def load(filepath: str, allow_pickle: bool = False) -> _ContextArchiveProtocol:
    """Load an ``.npz`` or ``.npy`` archive from a file path string.

    Args:
        filepath: Path to the archive file on disk.
        allow_pickle: Whether pickled object arrays are permitted.

    Returns:
        _ContextArchiveProtocol: Context manager yielding a dictionary of loaded arrays.
    """
    ...


@overload
def load(filepath: TensorLike, allow_pickle: bool = False) -> _ContextArchiveProtocol | TensorLike:
    """Load an archive or pass through a symbolic ``KerasTensor``.

    Args:
        filepath: Path or symbolic ``KerasTensor``.
        allow_pickle: Whether pickled object arrays are permitted.

    Returns:
        _ContextArchiveProtocol | TensorLike: Context manager or passed-through ``KerasTensor``.
    """
    ...


def load(
    filepath: str | TensorLike, allow_pickle: bool = False
) -> _ContextArchiveProtocol | TensorLike:
    """Load an ``.npz`` or ``.npy`` archive from ``filepath``.

    Args:
        filepath: Path to the archive file on disk.
        allow_pickle: Whether pickled object arrays are permitted.

    Returns:
        _ContextArchiveProtocol | TensorLike: Context manager yielding a dictionary of loaded arrays.
    """
    from zero_keras.core_layers import KerasTensor

    if isinstance(filepath, KerasTensor):
        return filepath
    raw = msc_ops.load(str(filepath), allow_pickle=allow_pickle)
    return _ContextArchiveProtocol(raw)


def map(
    f: TensorLike,
    xs: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Map a function over leading array axes.

    Args:
        f: Callable function to wrap, differentiate, or map over inputs.
        xs: Sequence of input tensors to combine.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("map", msc_ops.map, (f, *args), kwargs, (("xs", xs, None, True),))


def _tokenize_rearrange_side(side: str) -> list[str | tuple[str, ...]]:
    """Tokenize one side of an einops ``rearrange`` pattern into elementary axes and groups.

    Args:
        side: Left-hand or right-hand pattern side string.

    Returns:
        list[str | tuple[str, ...]]: Ordered axis tokens (``'...'``, ``'1'``, identifier, or group tuple).
    """
    normalized = side.replace("...", " ... ")
    tokens: list[str | tuple[str, ...]] = []
    idx = 0
    n = len(normalized)
    while idx < n:
        ch = normalized[idx]
        if ch.isspace():
            idx += 1
        elif ch == "(":
            end = normalized.find(")", idx + 1)
            if end < 0:
                raise_on_fault(
                    Err(
                        ConfigurationFault(
                            "ops.rearrange",
                            "pattern",
                            f"Unclosed parenthesis in rearrange pattern side {side!r}.",
                        )
                    )
                )
            inner = [tok for tok in normalized[idx + 1 : end].split() if tok != "1"]
            tokens.append(builtins.tuple(inner))
            idx = end + 1
        else:
            end = idx
            while end < n and not normalized[end].isspace() and normalized[end] not in ("(", ")"):
                end += 1
            tokens.append(normalized[idx:end])
            idx = end
    return tokens


def rearrange(tensor: TensorLike, pattern: str, **axes_lengths: ConfigValue) -> EvaluatedTensor:
    """Einops-style tensor rearrangement composed from compiler ``reshape`` and ``transpose`` ops.

    Args:
        tensor: Input tensor.
        pattern: Rearrangement pattern string (e.g., ``"b h w c -> b (h w) c"``).
        **axes_lengths: Explicit integer dimension sizes for decomposed axes.

    Returns:
        EvaluatedTensor: Rearranged tensor.
    """
    from zero_keras.ops.numpy import reshape as _np_reshape, transpose as _np_transpose
    from zero_keras.tensors import KerasTensor

    if "->" not in pattern:
        raise_on_fault(
            Err(
                ConfigurationFault(
                    "ops.rearrange",
                    "pattern",
                    f"Expected '->' in rearrange pattern, got {pattern!r}.",
                )
            )
        )
    lhs_str, rhs_str = pattern.split("->", 1)
    lhs_raw = _tokenize_rearrange_side(lhs_str)
    rhs_raw = _tokenize_rearrange_side(rhs_str)

    t: EvaluatedTensor = (
        tensor if isinstance(tensor, (Tensor, KerasTensor)) else convert_to_tensor(tensor)
    )
    in_shape = shape(t)
    ndim = len(in_shape)

    known_sizes: dict[str, int] = {
        k: int(v)
        for k, v in axes_lengths.items()
        if isinstance(v, int) and not isinstance(v, bool) and v > 0
    }

    has_lhs_ell = "..." in lhs_raw
    non_ell_count = len(lhs_raw) - (1 if has_lhs_ell else 0)
    if (not has_lhs_ell and non_ell_count != ndim) or (has_lhs_ell and non_ell_count > ndim):
        raise_on_fault(
            Err(
                ShapeUnificationFault(
                    operation="ops.rearrange",
                    expected=lhs_str.strip(),
                    actual=in_shape,
                    reason="Input tensor rank does not match rearrange pattern.",
                )
            )
        )
    ell_names: list[str] = [f"__ell_{i}" for i in range(ndim - non_ell_count)]

    expanded_lhs: list[str | tuple[str, ...]] = []
    for tok in lhs_raw:
        if tok == "...":
            expanded_lhs.extend(ell_names)
        else:
            expanded_lhs.append(tok)

    expanded_rhs: list[str | tuple[str, ...]] = []
    for tok in rhs_raw:
        if tok == "...":
            expanded_rhs.extend(ell_names)
        else:
            expanded_rhs.append(tok)

    axis_dims: dict[str, int | None] = {}
    lhs_elem_order: list[str] = []
    decomposed_shape: list[int] = []
    needs_decompose = False

    for tok, dim_val in zip(expanded_lhs, in_shape):
        if isinstance(tok, str):
            if tok == "1":
                needs_decompose = True
            else:
                resolved_d = dim_val if dim_val is not None else known_sizes.get(tok)
                axis_dims[tok] = resolved_d
                lhs_elem_order.append(tok)
                decomposed_shape.append(resolved_d if resolved_d is not None else -1)
        else:
            needs_decompose = True
            if len(tok) == 0:
                continue
            unknown_names = [a for a in tok if a not in known_sizes]
            known_prod = math.prod(known_sizes[a] for a in tok if a in known_sizes)
            if len(unknown_names) > 1 or (
                len(unknown_names) == 1 and dim_val is not None and dim_val % known_prod != 0
            ):
                raise_on_fault(
                    Err(
                        ConfigurationFault(
                            "ops.rearrange",
                            "axes_lengths",
                            f"Cannot infer decomposed axis lengths for group {tok!r} of size {dim_val!r}.",
                        )
                    )
                )
            for a in tok:
                if a in known_sizes:
                    d_a: int | None = known_sizes[a]
                else:
                    d_a = (dim_val // known_prod) if dim_val is not None else None
                axis_dims[a] = d_a
                lhs_elem_order.append(a)
                decomposed_shape.append(d_a if d_a is not None else -1)

    cur = _np_reshape(t, builtins.tuple(decomposed_shape)) if needs_decompose else t

    rhs_elem_order: list[str] = []
    for tok in expanded_rhs:
        if isinstance(tok, str):
            if tok != "1":
                rhs_elem_order.append(tok)
        else:
            rhs_elem_order.extend(tok)

    if rhs_elem_order != lhs_elem_order:
        perm = builtins.tuple(lhs_elem_order.index(ax) for ax in rhs_elem_order)
        cur = _np_transpose(cur, axes=perm)

    needs_compose = False
    target_rhs_shape: list[int] = []
    for tok in expanded_rhs:
        if isinstance(tok, str):
            if tok == "1":
                needs_compose = True
                target_rhs_shape.append(1)
            else:
                d_val = axis_dims.get(tok, known_sizes.get(tok))
                target_rhs_shape.append(d_val if d_val is not None else -1)
        else:
            needs_compose = True
            if len(tok) == 0:
                target_rhs_shape.append(1)
            else:
                grp_dims = [axis_dims.get(a, known_sizes.get(a)) for a in tok]
                if builtins.all(d is not None for d in grp_dims):
                    target_rhs_shape.append(math.prod(int(d) for d in grp_dims if d is not None))
                else:
                    target_rhs_shape.append(-1)

    return _np_reshape(cur, builtins.tuple(target_rhs_shape)) if needs_compose else cur


def saturate_cast(x: TensorLike, dtype: DTypeLike) -> EvaluatedTensor:
    """Perform a safe saturating cast of ``x`` to ``dtype``.

    Args:
        x: Input tensor.
        dtype: Target data type.

    Returns:
        EvaluatedTensor: Cast tensor.
    """
    _cast_op = cast
    return _cast_op(x, dtype)


def scan(
    f: TensorLike,
    init: TensorLike | None = None,
    xs: TensorLike | None = None,
    length: TensorLike | None = None,
    reverse: bool | TensorLike = False,
    unroll: TensorLike = 1,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> TensorLike:
    """Scan a function over leading array axes while carrying along state.

    Args:
        f: Callable function to wrap, differentiate, or map over inputs.
        init: Initial carry state passed to the first scan step.
        xs: Sequence of input tensors to combine.
        length: Fixed integer number of loop iterations.
        reverse: Whether to iterate or cumulate in reverse order along the axis.
        unroll: Boolean or integer specifying loop unrolling factor.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        TensorLike: Operation result.
    """
    return _dispatch_op(
        "scan",
        msc_ops.scan,
        (f, *args),
        kwargs,
        (
            ("init", init, None, True),
            ("xs", xs, None, False),
            ("length", length, None, False),
            ("reverse", reverse, False, False),
            ("unroll", unroll, 1, False),
        ),
    )


def scatter(
    indices: TensorLike,
    values: TensorLike | None = None,
    shape: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Returns a tensor of shape `shape` where `indices` are set to `values`.

    Args:
        indices: Integer index tensor specifying element positions.
        values: Tensor of values to insert or append.
        shape: Target tensor shape tuple or sequence of dimension sizes.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "scatter",
        _msc_scatter_scatter,
        (indices, *args),
        kwargs,
        (("values", values, None, True), ("shape", shape, None, True)),
    )


def scatter_update(
    inputs: TensorLike,
    indices: TensorLike | None = None,
    updates: TensorLike | None = None,
    reduction: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Update inputs via updates at scattered (sparse) indices.

    Args:
        inputs: Input tensor or tuple of input tensors.
        indices: Integer index tensor specifying element positions.
        updates: Tensor of values to scatter or write into the target positions.
        reduction: Loss reduction mode (``"sum_over_batch_size"``, ``"sum"``, or ``"none"``).
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "scatter_update",
        _msc_scatter_tensor_scatter_update,
        (inputs, *args),
        kwargs,
        (
            ("indices", indices, None, True),
            ("updates", updates, None, True),
            ("reduction", reduction, None, False),
        ),
    )


def shape(x: TensorLike) -> ShapeTuple:
    """Return the shape tuple of tensor ``x``.

    Args:
        x: Input tensor or symbolic KerasTensor.

    Returns:
        ShapeTuple: Shape tuple of dimensions.
    """
    from zero_keras.types import SymbolicTensorProtocol, parse_shape

    if isinstance(x, (Tensor, SymbolicTensorProtocol)):
        return parse_shape(x.shape)
    t = convert_to_tensor(x)
    return parse_shape(t.shape)


def slice(
    inputs: TensorLike,
    start_indices: TensorLike | None = None,
    shape: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Return a slice of an input tensor.

    Args:
        inputs: Input tensor or tuple of input tensors.
        start_indices: Sequence of starting index positions along each tensor dimension.
        shape: Target tensor shape tuple or sequence of dimension sizes.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "slice",
        _msc_slicing_slice,
        (inputs, *args),
        kwargs,
        (("start_indices", start_indices, None, True), ("shape", shape, None, True)),
    )


def slice_update(
    inputs: TensorLike,
    start_indices: TensorLike | None = None,
    updates: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Update an input by slicing in a tensor of updated values.

    Args:
        inputs: Input tensor or tuple of input tensors.
        start_indices: Sequence of starting index positions along each tensor dimension.
        updates: Tensor of values to scatter or write into the target positions.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "slice_update",
        _msc_dynamic_slicing_dynamic_update_slice,
        (inputs, *args),
        kwargs,
        (("start_indices", start_indices, None, True), ("updates", updates, None, True)),
    )


def stop_gradient(
    variable: TensorLike,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Stops gradient computation.

    Args:
        variable: Target variable or tensor to read or update.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op("stop_gradient", msc_ops.stop_gradient, (variable, *args), kwargs)


def switch(
    index: TensorLike,
    branches: TensorLike | None = None,
    *operands: TensorLike,
    **kwargs: ConfigValue,
) -> TensorLike:
    """Apply exactly one of the `branches` given by `index`.

    Args:
        index: Integer branch or element index tensor.
        branches: Sequence of branch callables selectable by ``index``.
        *operands: Positional arguments for ``operands``.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        TensorLike: Operation result.
    """
    return _dispatch_op(
        "switch", msc_ops.switch, (index, *operands), kwargs, (("branches", branches, None, True),)
    )


def unstack(
    x: TensorLike,
    num: TensorLike | None = None,
    axis: TensorLike = 0,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> TensorLike:
    """Unpacks the given dimension of a rank-R tensor into rank-(R-1) tensors.

    Args:
        x: Input tensor.
        num: Number of evenly spaced samples to generate.
        axis: Axis or axes along which the operation is performed.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        TensorLike: Operation result.
    """
    return _dispatch_op(
        "unstack",
        msc_ops.unstack,
        (x, *args),
        kwargs,
        (("num", num, None, False), ("axis", axis, 0, False)),
    )


def vectorized_map(
    function: TensorLike,
    elements: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> EvaluatedTensor:
    """Parallel map of `function` on axis 0 of tensor(s) `elements`.

    Args:
        function: Callable applied across slices or elements.
        elements: Input tensor of elements to test for membership.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Operation result.
    """
    return _dispatch_tensor_op(
        "vectorized_map",
        msc_ops.vectorized_map,
        (function, *args),
        kwargs,
        (("elements", elements, None, True),),
    )


def view(x: TensorLike, dtype: DTypeLike = None) -> EvaluatedTensor:
    """Return a view of tensor ``x`` reinterpreted as ``dtype``.

    Args:
        x: Input tensor.
        dtype: Optional target data type.

    Returns:
        EvaluatedTensor: Reinterpreted tensor view.
    """
    if dtype is None:
        from zero_keras.ops.numpy import copy

        return as_eager_tensor(copy(x)) if not isinstance(x, Tensor) else copy(x)
    dt_str = parse_dtype_str(dtype)
    return _dispatch_tensor_op(
        "bitcast", msc_ops.bitcast, (x,), {}, (("dtype", dt_str, None, True),)
    )


def view_as_complex(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Converts a real tensor with shape `(..., 2)` to a complex tensor, where the last dimension represents the real and imaginary components of a complex tensor.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``view_as_complex``.
    """
    return _dispatch_tensor_op("view_as_complex", msc_ops.view_as_complex, (x, *args), kwargs)


def view_as_real(x: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
    """Converts a complex tensor to a real tensor with shape `(..., 2)`, where the last dimension represents the real and imaginary components.

    Args:
        x: Primary input tensor or scalar operand.
        *args: Additional positional tensor or scalar operands.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        EvaluatedTensor: Result tensor of ``view_as_real``.
    """
    return _dispatch_tensor_op("view_as_real", msc_ops.view_as_real, (x, *args), kwargs)


def _prepare_grad_primal(val: NestedTensor) -> OpValue:
    """Convert a differentiated primal argument or nested container into concrete compiler ``Tensor`` leaves.

    Args:
        val: Primal tensor, variable, sequence, or dictionary of tensors.

    Returns:
        OpValue: Concrete compiler ``Tensor`` or nested structure of ``Tensor`` values.

    Raises:
        ValueError: If ``val`` contains an unbacked symbolic ``KerasTensor``.
    """
    from zero_keras.tensors import KerasTensor

    if isinstance(val, KerasTensor) and val.is_keras_symbolic:
        raise ValueError(
            "`keras.ops.grad` only supports concrete tensors, not symbolic KerasTensors."
        )
    if isinstance(val, Mapping):
        return {str(k): _prepare_grad_primal(v) for k, v in val.items()}
    if isinstance(val, builtins.tuple):
        return builtins.tuple(_prepare_grad_primal(v) for v in val)
    if isinstance(val, list) and builtins.any(
        isinstance(v, (Tensor, KerasTensor, SupportsUnderlyingTensor, Mapping)) for v in val
    ):
        return [_prepare_grad_primal(v) for v in val]
    return as_eager_tensor(val)


def _align_grad_output(grad_val: OpValue, primal_val: OpValue) -> NestedTensor:
    """Align differentiated gradient tree leaves to match the exact shape of ``primal_val`` leaves.

    Args:
        grad_val: Raw gradient value or nested structure produced by ``ml_switcheroo_compiler.grad``.
        primal_val: Prepared primal ``Tensor`` or nested structure of ``Tensor`` leaves.

    Returns:
        NestedTensor: Shape-aligned gradient ``Tensor`` or nested gradient container.
    """
    from zero_keras.ops.numpy import broadcast_to as _np_broadcast_to

    if isinstance(primal_val, Mapping) and isinstance(grad_val, Mapping):
        grad_by_str: dict[str, OpValue] = {str(gk): g_entry for gk, g_entry in grad_val.items()}
        return {
            str(k): _align_grad_output(grad_by_str.get(str(k)), pv) for k, pv in primal_val.items()
        }
    if isinstance(primal_val, builtins.tuple) and isinstance(grad_val, Sequence):
        return builtins.tuple(_align_grad_output(g, p) for g, p in zip(grad_val, primal_val))
    if isinstance(primal_val, list) and isinstance(grad_val, Sequence):
        out_list: list[NestedTensor] = [
            _align_grad_output(g, p) for g, p in zip(grad_val, primal_val)
        ]
        return out_list
    g_t = as_eager_tensor(grad_val)
    if isinstance(primal_val, Tensor) and builtins.tuple(g_t.shape) != builtins.tuple(
        primal_val.shape
    ):
        target_shape = builtins.tuple(int(d) for d in primal_val.shape if isinstance(d, int))
        return as_eager_tensor(_np_broadcast_to(g_t, target_shape))
    return g_t


def _to_op_value_primal(val: NestedTensor) -> OpValue:
    """Convert an arbitrary non-differentiated ``NestedTensor`` argument to an ``OpValue``.

    Args:
        val: Non-differentiated call argument.

    Returns:
        OpValue: Unwrapped concrete ``OpValue``.
    """
    if isinstance(val, (Tensor, int, float, bool, str)):
        return val
    return as_eager_tensor(val)


def grad(
    f: Callable[..., TensorLike],
    argnums: int | Sequence[int] = 0,
) -> Callable[..., NestedTensor]:
    """Return a function that computes the gradient of ``f`` with respect to ``argnums``.

    Non-scalar outputs returned by ``f`` are summed prior to differentiation, matching
    Keras 3 gradient-tape semantics on concrete tensors, variables, and nested structures.

    Args:
        f: Callable function returning a concrete tensor.
        argnums: Integer index or sequence of integer argument positions to differentiate.

    Returns:
        Callable[..., NestedTensor]: Gradient evaluation function matching ``f``'s signature.

    Raises:
        ValueError: If ``argnums`` is a boolean or an empty sequence.
    """
    if isinstance(argnums, bool):
        raise ValueError("`argnums` must be an int or sequence of ints, not bool.")
    if isinstance(argnums, int):
        is_single = True
        raw_targets: tuple[int, ...] = (argnums,)
    else:
        is_single = False
        raw_targets = builtins.tuple(int(i) for i in argnums)
        if len(raw_targets) == 0:
            raise ValueError("`argnums` sequence must not be empty.")

    def _scalar_objective(*primals: OpValue) -> OpValue:
        """Evaluate ``f`` and sum non-scalar outputs to form a scalar differentiation objective.

        Args:
            *primals: Traced or concrete primal arguments forwarded to ``f``.

        Returns:
            OpValue: Scalar objective tensor or traced scalar proxy.
        """
        out = f(*primals)
        out_t: OpValue = (
            out if isinstance(out, (Tensor, int, float, bool)) else as_eager_tensor(out)
        )
        if isinstance(out_t, Tensor) and len(out_t.shape) > 0:
            from zero_keras.ops.numpy import ones_like as _np_ones_like

            return msc_ops.sum(msc_ops.multiply(out_t, _np_ones_like(out_t)))
        return out_t

    def _evaluate_grad(*call_args: NestedTensor) -> NestedTensor:
        """Compute gradients of ``f`` at concrete ``call_args``.

        Args:
            *call_args: Concrete tensor, variable, or nested container arguments to ``f``.

        Returns:
            NestedTensor: Gradient for ``argnums`` (or tuple of gradients when ``argnums`` is a sequence).
        """
        n_args = len(call_args)
        norm_targets = builtins.tuple(idx if idx >= 0 else n_args + idx for idx in raw_targets)
        resolved_set = set(norm_targets)
        prepared: list[OpValue] = [
            _prepare_grad_primal(arg) if pos in resolved_set else _to_op_value_primal(arg)
            for pos, arg in enumerate(call_args)
        ]
        opt_argnums: int | tuple[int, ...] = norm_targets[0] if is_single else norm_targets
        compiled_grad = _msc_grad(_scalar_objective, options=GradOptions(argnums=opt_argnums))
        raw_grads = compiled_grad(*prepared)
        if is_single:
            return _align_grad_output(raw_grads, prepared[norm_targets[0]])
        grad_seq = raw_grads if isinstance(raw_grads, (list, builtins.tuple)) else (raw_grads,)
        return builtins.tuple(
            _align_grad_output(g, prepared[idx]) for g, idx in zip(grad_seq, norm_targets)
        )

    return _evaluate_grad


def while_loop(
    cond: TensorLike,
    body: TensorLike | None = None,
    loop_vars: TensorLike | None = None,
    maximum_iterations: TensorLike | None = None,
    *args: TensorLike,
    **kwargs: ConfigValue,
) -> TensorLike:
    """While loop implementation.

    Args:
        cond: Boolean predicate callable controlling loop continuation.
        body: Loop body callable executed on each iteration.
        loop_vars: Initial loop state tensor or tuple of tensors.
        maximum_iterations: Optional maximum number of while-loop iterations allowed.
        *args: Optional extra positional arguments.
        **kwargs: Optional keyword configuration arguments.

    Returns:
        TensorLike: Operation result.
    """
    return _dispatch_op(
        "while_loop",
        msc_ops.while_loop,
        (cond, *args),
        kwargs,
        (
            ("body", body, None, True),
            ("loop_vars", loop_vars, None, True),
            ("maximum_iterations", maximum_iterations, None, False),
        ),
    )


__all__ = [
    "associative_scan",
    "cast",
    "cond",
    "convert_to_numpy",
    "convert_to_tensor",
    "custom_gradient",
    "dtype",
    "dynamic_update_slice",
    "fori_loop",
    "grad",
    "is_tensor",
    "load",
    "map",
    "rearrange",
    "saturate_cast",
    "scan",
    "scatter",
    "scatter_update",
    "shape",
    "slice",
    "slice_update",
    "stop_gradient",
    "switch",
    "unstack",
    "vectorized_map",
    "view",
    "view_as_complex",
    "view_as_real",
    "while_loop",
]
