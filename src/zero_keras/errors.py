"""Closed algebraic domain error ADT and single unified boundary exception hierarchy for ``zero_keras``.

Models every internal domain failure as an immutable, frozen product variant inside the
closed sum type ``ZeroKerasDomainError`` equipped with explicit GHC Core-style ``Eq`` and
``Pretty`` witnesses, and bridges ``Result`` / ``Validation`` pipelines to upstream-compatible
Python exceptions through a single unified ``ZeroKerasError`` root class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_types import (
    CodecError,
    Eq,
    Err,
    IdentifierParseError,
    Invalid,
    NonEmpty,
    Pretty,
    Result,
    Validation,
)

from zero_keras.types import ShapeTuple

_T = TypeVar("_T")


@dataclass(frozen=True)
class ShapeUnificationFault:
    """Tensor shape mismatch or rank incompatibility fault."""

    operation: str
    expected: str
    actual: ShapeTuple
    reason: str


@dataclass(frozen=True)
class DTypeResolutionFault:
    """Unknown or incompatible tensor data type fault."""

    raw_dtype: str
    reason: str


@dataclass(frozen=True)
class AxisBoundsFault:
    """Out-of-bounds reduction, concatenation, or permutation axis fault."""

    axis: int
    rank: int
    operation: str


@dataclass(frozen=True)
class LayerStateFault:
    """Stateful ``Layer`` or ``Model`` lifecycle / variable binding fault."""

    layer_name: str
    invariant: str
    reason: str


@dataclass(frozen=True)
class GraphTopologyFault:
    """Symbolic ``Node`` / ``Functional`` DAG connectivity fault."""

    node_desc: str
    reason: str


@dataclass(frozen=True)
class SerializationFault:
    """Configuration or archive ``Codec`` decoding fault."""

    codec_error: CodecError
    target_type: str


@dataclass(frozen=True)
class DatasetPipelineFault:
    """Dataset directory discovery, windowing, or batch splitting fault."""

    stage: str
    reason: str


@dataclass(frozen=True)
class ConfigurationFault:
    """Invalid hyperparameter or public API argument fault."""

    component: str
    parameter: str
    reason: str


@dataclass(frozen=True)
class LookupKeyFault:
    """Missing named layer, metric, object, or weight key fault."""

    namespace: str
    key: str


@dataclass(frozen=True)
class CompilerUpstreamFault:
    """Tier-2 ``ml-switcheroo-compiler`` domain fault lifted into ``ZeroKerasDomainError``."""

    compiler_error: CompilerDomainError


ZeroKerasDomainError = (
    ShapeUnificationFault
    | DTypeResolutionFault
    | AxisBoundsFault
    | LayerStateFault
    | GraphTopologyFault
    | SerializationFault
    | DatasetPipelineFault
    | ConfigurationFault
    | LookupKeyFault
    | CompilerUpstreamFault
)


def format_zero_keras_domain_error(err: ZeroKerasDomainError) -> str:
    """Render a ``ZeroKerasDomainError`` variant deterministically into a diagnostic string.

    Args:
        err: Closed domain error variant to format.

    Returns:
        str: Human-readable diagnostic message.
    """
    if isinstance(err, ShapeUnificationFault):
        return (
            f"[{err.operation}] Shape mismatch: expected {err.expected}, "
            f"got {err.actual} ({err.reason})"
        )
    if isinstance(err, DTypeResolutionFault):
        return f"Invalid dtype {err.raw_dtype!r}: {err.reason}"
    if isinstance(err, AxisBoundsFault):
        return f"[{err.operation}] Axis {err.axis} is out of bounds for tensor of rank {err.rank}."
    if isinstance(err, LayerStateFault):
        return f"Layer '{err.layer_name}' violated '{err.invariant}': {err.reason}"
    if isinstance(err, GraphTopologyFault):
        return f"Graph topology error at '{err.node_desc}': {err.reason}"
    if isinstance(err, SerializationFault):
        path_str = ".".join(str(p) for p in err.codec_error.path) or "<root>"
        return (
            f"Failed decoding {err.target_type} at '{path_str}': "
            f"expected {err.codec_error.expected}, got {err.codec_error.actual_description} "
            f"({err.codec_error.message})"
        )
    if isinstance(err, DatasetPipelineFault):
        return f"Dataset pipeline error in '{err.stage}': {err.reason}"
    if isinstance(err, ConfigurationFault):
        return f"Invalid `{err.parameter}` for {err.component}: {err.reason}"
    if isinstance(err, LookupKeyFault):
        return f"Key '{err.key}' not found in {err.namespace}."
    return f"Compiler error: {format_compiler_domain_error(err.compiler_error)}"


ZERO_KERAS_ERROR_EQ: Eq[ZeroKerasDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_KERAS_ERROR_PRETTY: Pretty[ZeroKerasDomainError] = Pretty(
    render=format_zero_keras_domain_error
)


class ZeroKerasError(Exception):
    """Single unified root exception wrapping a closed ``ZeroKerasDomainError`` ADT value."""

    def __init__(self, fault: ZeroKerasDomainError) -> None:
        """Initialize ``ZeroKerasError`` with its structured algebraic ``fault``.

        Args:
            fault: Closed ``ZeroKerasDomainError`` variant describing the failure.
        """
        self.fault: ZeroKerasDomainError = fault
        super().__init__(format_zero_keras_domain_error(fault))


class ZeroKerasValueError(ZeroKerasError, ValueError):
    """Unified ``ZeroKerasError`` subtype compatible with upstream ``ValueError`` handlers."""


class ZeroKerasTypeError(ZeroKerasError, TypeError):
    """Unified ``ZeroKerasError`` subtype compatible with upstream ``TypeError`` handlers."""


class ZeroKerasKeyError(ZeroKerasError, KeyError):
    """Unified ``ZeroKerasError`` subtype compatible with upstream ``KeyError`` handlers."""


class ZeroKerasRuntimeError(ZeroKerasError, RuntimeError):
    """Unified ``ZeroKerasError`` subtype compatible with upstream ``RuntimeError`` handlers."""


def fault_to_exception(fault: ZeroKerasDomainError) -> ZeroKerasError:
    """Map a closed ``ZeroKerasDomainError`` variant to its corresponding ``ZeroKerasError`` subclass.

    Args:
        fault: Closed ``ZeroKerasDomainError`` variant.

    Returns:
        ZeroKerasError: Typed exception instance matching upstream Keras catch semantics.
    """
    if isinstance(fault, LookupKeyFault):
        return ZeroKerasKeyError(fault)
    if isinstance(fault, (LayerStateFault, GraphTopologyFault, CompilerUpstreamFault)):
        return ZeroKerasRuntimeError(fault)
    if isinstance(fault, DTypeResolutionFault) and "type" in fault.reason.lower():
        return ZeroKerasTypeError(fault)
    return ZeroKerasValueError(fault)


def raise_on_fault(res: Result[ZeroKerasDomainError, _T]) -> _T:
    """Unwrap an ``Ok`` value or raise the mapped ``ZeroKerasError`` at an imperative API boundary.

    Args:
        res: Total ``Result[ZeroKerasDomainError, _T]`` outcome.

    Returns:
        _T: Unwrapped ``Ok`` payload.

    Raises:
        ZeroKerasError: When ``res`` is ``Err(fault)``.
    """
    if isinstance(res, Err):
        raise fault_to_exception(res.error)
    return res.value


def raise_on_invalid(val: Validation[NonEmpty[ZeroKerasDomainError], _T]) -> _T:
    """Unwrap a ``Valid`` value or raise a ``ZeroKerasError`` for accumulated validation faults.

    Args:
        val: Applicative ``Validation[NonEmpty[ZeroKerasDomainError], _T]`` outcome.

    Returns:
        _T: Unwrapped ``Valid`` payload.

    Raises:
        ZeroKerasError: When ``val`` is ``Invalid(errors)`` (raising the primary head fault).
    """
    if isinstance(val, Invalid):
        raise fault_to_exception(val.errors.head)
    return val.value


def identifier_error_to_fault(
    err: IdentifierParseError,
    component: str,
    parameter: str,
) -> ConfigurationFault:
    """Lift a Tier-0 ``IdentifierParseError`` into a ``ConfigurationFault`` variant.

    Args:
        err: Tier-0 ``IdentifierParseError`` returned by a refinement parser.
        component: Keras component or class name rejecting the input.
        parameter: Parameter name that failed validation.

    Returns:
        ConfigurationFault: Structured ``ZeroKerasDomainError`` configuration fault.
    """
    return ConfigurationFault(component=component, parameter=parameter, reason=err.reason)


__all__ = [
    "AxisBoundsFault",
    "CompilerUpstreamFault",
    "ConfigurationFault",
    "DTypeResolutionFault",
    "DatasetPipelineFault",
    "GraphTopologyFault",
    "LayerStateFault",
    "LookupKeyFault",
    "SerializationFault",
    "ShapeUnificationFault",
    "ZERO_KERAS_ERROR_EQ",
    "ZERO_KERAS_ERROR_PRETTY",
    "ZeroKerasDomainError",
    "ZeroKerasError",
    "ZeroKerasKeyError",
    "ZeroKerasRuntimeError",
    "ZeroKerasTypeError",
    "ZeroKerasValueError",
    "fault_to_exception",
    "format_zero_keras_domain_error",
    "identifier_error_to_fault",
    "raise_on_fault",
    "raise_on_invalid",
]
