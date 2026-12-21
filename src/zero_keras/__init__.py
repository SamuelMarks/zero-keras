"""Pure-Python Keras 3 API implementation backed by ``ml-switcheroo-compiler``."""

from __future__ import annotations

__version__: str = "3.16.0"

import os

from ml_switcheroo_compiler.core.config import config as msc_config
from ml_switcheroo_compiler.tracing.state import global_tracing_state


def _configure_default_eager_mode(
    eager_env: str | None = None,
    tracing_active: bool | None = None,
) -> bool:
    """Enable compiler eager execution by default unless tracing or disabled via environment.

    Args:
        eager_env: Optional explicit value overriding ``SWITCHEROO_EAGER_MODE``.
        tracing_active: Optional explicit boolean overriding ``global_tracing_state.is_tracing``.

    Returns:
        bool: ``True`` if ``msc_config.eager_mode`` was enabled, ``False`` otherwise.
    """
    resolved_env = os.environ.get("SWITCHEROO_EAGER_MODE") if eager_env is None else eager_env
    is_tr = global_tracing_state.is_tracing if tracing_active is None else tracing_active
    should_enable = resolved_env != "0" and not is_tr
    if should_enable:
        msc_config.eager_mode = True
    return should_enable


_configure_default_eager_mode()


from zero_keras import (
    activations,
    applications,
    backend,
    callbacks,
    config,
    constraints,
    datasets,
    distribution,
    dtype_policies,
    export,
    initializers,
    layers,
    legacy,
    losses,
    metrics,
    mixed_precision,
    models,
    ops,
    optimizers,
    preprocessing,
    quantizers,
    random,
    regularizers,
    saving,
    tree,
    utils,
    visualization,
    wrappers,
)
from zero_keras.core_layers import (
    DTypePolicy,
    FloatDTypePolicy,
    Function,
    Input,
    InputSpec,
    KerasTensor,
    Layer,
    Model,
    Operation,
    Quantizer,
    RematScope,
    StatelessScope,
    SymbolicScope,
    Variable,
    device,
    name_scope,
    remat,
    version,
)
from zero_keras.initializers import Initializer
from zero_keras.layers.attention import GroupedQueryAttention
from zero_keras.losses import Loss
from zero_keras.metrics import Metric
from zero_keras.models import Sequential
from zero_keras.optimizers import Optimizer
from zero_keras.regularizers import Regularizer

__all__ = [
    "DTypePolicy",
    "FloatDTypePolicy",
    "Function",
    "GroupedQueryAttention",
    "Initializer",
    "Input",
    "InputSpec",
    "KerasTensor",
    "Layer",
    "Loss",
    "Metric",
    "Model",
    "Operation",
    "Optimizer",
    "Quantizer",
    "Regularizer",
    "RematScope",
    "Sequential",
    "StatelessScope",
    "SymbolicScope",
    "Variable",
    "__version__",
    "activations",
    "applications",
    "backend",
    "callbacks",
    "config",
    "constraints",
    "datasets",
    "device",
    "distribution",
    "dtype_policies",
    "export",
    "initializers",
    "layers",
    "legacy",
    "losses",
    "metrics",
    "mixed_precision",
    "models",
    "name_scope",
    "ops",
    "optimizers",
    "preprocessing",
    "quantizers",
    "random",
    "regularizers",
    "remat",
    "saving",
    "tree",
    "utils",
    "version",
    "visualization",
    "wrappers",
]
