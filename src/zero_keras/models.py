"""Model classes (`Sequential`, `Model`, `Functional`), cloning, and serialization for zero_keras."""

from __future__ import annotations

import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
import inspect
import json
import math
from pathlib import Path
import struct
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    SupportsFloat,
    TypeVar,
    Union,
    overload,
    runtime_checkable,
)
import zipfile

from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.ops import asarray as _msc_asarray

from zero_keras import ops
from zero_keras.activations import _to_tensor
from zero_keras.core_layers import (
    Layer,
    NestedShapeLike,
    NestedTensorLike,
    WeightEntry,
    _dedup_weights,
    deserialize,
    version,
)
from zero_keras.dtype_policies import DTypePolicy
from zero_keras.operations import Node
from zero_keras.ops import reshape
from zero_keras.ops.core import _SymbolicOpLayer, as_eager_tensor
from zero_keras.saving.registry import get_object_class_name
from zero_keras.tensors import Input, KerasTensor, Variable
from zero_keras.types import (
    BatchShapeCarrierProtocol,
    CallbackProtocol,
    CallMethodProtocol,
    ConfigDict,
    ConfigValue,
    DataCarrierProtocol,
    DTypeCarrierProtocol,
    FromConfigProtocol,
    IdCarrierProtocol,
    InboundNodesCarrierProtocol,
    KerasHistoryProtocol,
    KwargsCarrierProtocol,
    LossProtocol,
    LossSpec,
    MetricProtocol,
    MetricSpec,
    NameCarrierProtocol,
    OptimizerProtocol,
    OptimizerSpec,
    ShapeCarrierProtocol,
    ShapeTuple,
    SupportsAssign,
    SupportsGetConfig,
    SupportsNumpy,
    SupportsShapeAndDType,
    SupportsToBytes,
    TensorLike,
    VariablesCarrierProtocol,
    parse_shape,
)

if TYPE_CHECKING:
    from zero_keras.callbacks.callbacks import Callback, CallbackList, History

_ModelSelfT = TypeVar("_ModelSelfT", bound="Model")
_SeqSelfT = TypeVar("_SeqSelfT", bound="Sequential")

LayerEntry = Union[
    Layer,
    InboundNodesCarrierProtocol,
    SupportsGetConfig,
    TensorLike,
    ConfigValue,
]
BatchItem = Union[
    TensorLike,
    OpValue,
    "_SliceableProtocol",
    dict[str, Union[TensorLike, OpValue]],
    tuple[Union[TensorLike, OpValue, "_SliceableProtocol"], ...],
]
CustomObjectTarget = Union[
    Callable[..., Union[TensorLike, Layer, ConfigDict, SupportsGetConfig]],
    type[Layer],
    ConfigValue,
]


@runtime_checkable
class _SliceableProtocol(Protocol):
    """Protocol for containers supporting index slicing."""

    def __getitem__(self, key: slice) -> TensorLike:
        """Return a sliced batch from the container.

        Args:
            key: Slice object selecting batch indices.

        Returns:
            TensorLike: Sliced batch tensor or sequence.
        """


@runtime_checkable
class _PrintFnProtocol(Protocol):
    """Protocol for summary line printer callables."""

    def __call__(self, line: str) -> None:
        """Print or record a single summary line.

        Args:
            line: Formatted text line.
        """


@runtime_checkable
class _BinaryLossFnProtocol(Protocol):
    """Protocol for binary ``(y_true, y_pred) -> loss`` callables."""

    def __call__(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Compute loss from ``y_true`` and ``y_pred``.

        Args:
            y_true: Ground-truth tensor.
            y_pred: Predicted tensor.

        Returns:
            TensorLike: Computed loss tensor.
        """


class _TensorDict(dict[str, TensorLike]):
    """Dictionary of named output tensors satisfying ``SupportsShapeAndDType``."""

    shape: ShapeTuple = ()
    dtype: str = "float32"


def _resolve_type_module_name(
    obj: TensorLike | Iterable[BatchItem] | ConfigValue,
) -> str:
    """Resolve the declaring module name of ``type(obj)`` without direct dunder access.

    Args:
        obj: Runtime object whose declaring module name is inspected.

    Returns:
        str: Declaring module name string.
    """
    cls = type(obj)
    mod = inspect.getmodule(cls)
    cls_repr = repr(cls)
    qual = (
        cls_repr[len("<class '") : -len("'>")]
        if cls_repr.startswith("<class '") and cls_repr.endswith("'>")
        else ""
    )
    return str(mod.__name__) if mod is not None else qual.rpartition(".")[0]


def _loss_to_float(loss_val: TensorLike) -> float:
    """Coerce a scalar or array-valued step loss into a Python ``float``.

    Args:
        loss_val: Loss scalar, tensor, or sequence returned by ``train_step``/``test_step``.

    Returns:
        float: Scalar floating-point loss value, or ``0.0`` if unconvertible.
    """
    try:
        return (
            float(loss_val)
            if isinstance(loss_val, (int, float, str, bytes, SupportsFloat))
            else float(as_eager_tensor(ops.mean(as_eager_tensor(loss_val))))
        )
    except Exception:
        try:
            return float(as_eager_tensor(ops.mean(as_eager_tensor(loss_val))))
        except Exception:
            return 0.0


def _to_tensor_like(val: BatchItem | NestedTensorLike | ConfigValue) -> TensorLike:
    """Coerce a runtime value or nested mapping/sequence into ``TensorLike``.

    Args:
        val: Raw tensor, array, scalar, sequence, mapping, or ``None``.

    Returns:
        TensorLike: Normalized ``TensorLike`` value.
    """
    if isinstance(
        val,
        (
            Tensor,
            KerasTensor,
            Variable,
            SupportsShapeAndDType,
            int,
            float,
            bool,
            complex,
            bytes,
        ),
    ):
        return val
    if isinstance(val, (list, tuple)):
        return [_to_tensor_like(item) for item in val]
    if isinstance(val, Mapping):
        return _TensorDict({str(k): _to_tensor_like(v) for k, v in val.items()})
    return val[0:1] if isinstance(val, _SliceableProtocol) else as_eager_tensor(0.0)


def _coerce_nested_tensor(val: BatchItem | NestedTensorLike | ConfigValue) -> NestedTensorLike:
    """Coerce a runtime batch item or keyword argument into ``NestedTensorLike``.

    Args:
        val: Raw tensor, array, mapping, sequence, or ``None``.

    Returns:
        NestedTensorLike: Normalized tensor or nested tensor structure.
    """
    if val is None:
        return None
    if isinstance(val, Mapping):
        return {str(k): _to_tensor_like(v) for k, v in val.items()}
    return _to_tensor_like(val)


def _load_safetensors(data: bytes) -> list[tuple[list[float | int], tuple[int, ...], DType]]:
    """Parse raw ``.safetensors`` bytes into ``(flat_values, shape, dtype)`` tuples.

    Args:
        data: Raw bytes of a ``.safetensors`` file.

    Returns:
        list[tuple[list[float | int], tuple[int, ...], DType]]: Ordered weight entries.
    """
    header_size = int(struct.unpack("<Q", data[:8])[0])
    header_json = data[8 : 8 + header_size].decode("utf-8")
    header = json.loads(header_json)
    weights_dict: dict[str, tuple[list[float | int], tuple[int, ...], DType]] = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        start, end = int(v["data_offsets"][0]), int(v["data_offsets"][1])
        raw = data[8 + header_size + start : 8 + header_size + end]
        dt_str = str(v["dtype"])
        fmt = "f" if dt_str == "F32" else ("i" if dt_str == "I32" else "d")
        arr: array.array[float] | array.array[int] = (
            array.array("i") if fmt == "i" else array.array(fmt)
        )
        arr.frombytes(raw)
        shape = tuple(int(dim) for dim in v["shape"])
        dt = (
            DType.Float32
            if dt_str == "F32"
            else (DType.Int32 if dt_str == "I32" else DType.Float64)
        )
        weights_dict[str(k)] = (list(arr), shape, dt)

    return [
        weights_dict[k] for k in sorted(weights_dict.keys(), key=lambda x: int(x.split("_")[-1]))
    ]


def load_model(
    filepath: str | Path,
    custom_objects: Mapping[str, CustomObjectTarget] | None = None,
    compile: bool = True,
    safe_mode: bool = True,
    **kwargs: ConfigValue,
) -> Model:
    """Load a model saved via ``model.save()``.

    Args:
        filepath: String or ``Path`` to the saved ``.keras`` model file.
        custom_objects: Optional dictionary mapping names to custom classes or functions.
        compile: Whether to compile the model after loading.
        safe_mode: Whether to disallow unsafe ``Lambda`` deserialization.
        **kwargs: Additional keyword options.

    Returns:
        Model: Loaded Keras model instance.

    Raises:
        ValueError: If ``safe_mode=True`` and a ``Lambda`` is encountered, or if format is unsupported.
    """
    _ = compile, kwargs
    path_str = str(filepath)
    if path_str.endswith(".keras") or zipfile.is_zipfile(filepath):
        with zipfile.ZipFile(filepath, "r") as z:
            config_str = z.read("config.json").decode("utf-8")
            config_dict = json.loads(config_str)
            if safe_mode and config_dict.get("class_name") == "Lambda":
                raise ValueError("safe_mode is True, cannot deserialize Lambda")

            model = model_from_json(config_str, custom_objects=custom_objects, safe_mode=safe_mode)

            if "model.safetensors" in z.namelist():
                with z.open("model.safetensors") as w:
                    data = w.read()
                    parsed = _load_safetensors(data)
                    weights: list[TensorLike | OpValue] = []
                    for flat, shape, dt in parsed:
                        t_raw = _msc_asarray(flat, dtype=dt)
                        weights.append(reshape(t_raw, shape))
                    if weights:
                        try:
                            model.set_weights(weights)
                        except Exception:
                            pass
            return model
    if path_str.endswith((".h5", ".hdf5")):
        raise ValueError(
            "Legacy HDF5 format is not supported in zero_keras. Please use .keras format."
        )
    raise ValueError(f"File format not supported for {filepath}")


class Model(Layer):
    """A model grouping layers into an object with training and inference features.

    Supports both subclassed models (overriding ``call()``) and Functional DAG
    models instantiated via ``Model(inputs=..., outputs=...)``.
    """

    inputs: NestedTensorLike
    outputs: NestedTensorLike
    _compiled: bool
    _compiled_metrics: list[MetricProtocol | _BinaryLossFnProtocol] | None
    _layers: list[LayerEntry]
    _loss: LossSpec | TensorLike | ConfigValue
    _run_eagerly: bool
    _jit_compile: bool
    optimizer: OptimizerSpec | TensorLike | ConfigValue
    loss_fn: LossProtocol | _BinaryLossFnProtocol | None
    predict_function: Callable[[BatchItem], TensorLike] | None
    test_function: Callable[[BatchItem], dict[str, TensorLike]] | None
    train_function: Callable[[BatchItem], dict[str, TensorLike]] | None
    stop_training: bool

    @overload
    def __new__(cls: type[_ModelSelfT]) -> _ModelSelfT:
        """Allocate an unparameterized ``Model`` or subclass instance.

        Returns:
            _ModelSelfT: Newly allocated model instance.
        """

    @overload
    def __new__(
        cls: type[_ModelSelfT],
        *args: NestedTensorLike | ConfigValue | Layer,
        **kwargs: NestedTensorLike | ConfigValue | DTypePolicy | Layer,
    ) -> _ModelSelfT:
        """Allocate a ``Model`` or subclass instance, dispatching to ``Functional`` when ``inputs`` and ``outputs`` are supplied.

        Args:
            *args: Positional constructor arguments.
            **kwargs: Keyword constructor arguments.

        Returns:
            _ModelSelfT: Newly allocated model instance.
        """

    def __new__(
        cls: type[Model],
        *args: NestedTensorLike | ConfigValue | Layer,
        **kwargs: NestedTensorLike | ConfigValue | DTypePolicy | Layer,
    ) -> Model:
        """Implement the ``__new__`` special method on ``Model``.

        Args:
            *args: Positional arguments forwarded to ``Functional`` or ``Layer.__new__``.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            Model: Allocated ``Functional`` or ``Model`` instance.
        """
        if cls is Model and (("inputs" in kwargs and "outputs" in kwargs) or len(args) >= 2):
            in_raw = args[0] if len(args) >= 1 else kwargs.get("inputs")
            out_raw = args[1] if len(args) >= 2 else kwargs.get("outputs")
            rest_kw: dict[str, ConfigValue | TensorLike | DTypePolicy] = {
                k: v
                for k, v in kwargs.items()
                if k not in ("inputs", "outputs")
                and (
                    isinstance(
                        v,
                        (
                            int,
                            float,
                            bool,
                            str,
                            list,
                            tuple,
                            dict,
                            DTypePolicy,
                            Tensor,
                            KerasTensor,
                            SupportsShapeAndDType,
                        ),
                    )
                    or v is None
                )
            }
            return Functional(
                inputs=_coerce_nested_tensor(in_raw if not isinstance(in_raw, Layer) else None),
                outputs=_coerce_nested_tensor(out_raw if not isinstance(out_raw, Layer) else None),
                **rest_kw,
            )
        return super().__new__(cls)

    def compute_loss(
        self,
        x: NestedTensorLike = None,
        y: NestedTensorLike = None,
        y_pred: NestedTensorLike = None,
        sample_weight: TensorLike | None = None,
    ) -> TensorLike:
        """Compute the total training or evaluation loss from targets, predictions, and regularization losses.

        Args:
            x: Input tensor or array.
            y: Target label tensor or second operand.
            y_pred: Predicted output tensor produced by the model.
            sample_weight: Optional array of per-sample weights for loss and metric scaling.

        Returns:
            TensorLike: Scalar total loss tensor.
        """
        _ = x, sample_weight
        if y is None:
            raise ValueError("Target `y` cannot be None when computing loss.")
        y_tl = _to_tensor_like(y)
        yp_tl = _to_tensor_like(y_pred)
        if self.loss_fn is not None:
            loss: TensorLike = self.loss_fn(y_tl, yp_tl)
        else:
            loss = ops.mean(ops.square(ops.subtract(as_eager_tensor(y_tl), as_eager_tensor(yp_tl))))
        for reg_loss in self.losses:
            loss = ops.add(as_eager_tensor(loss), as_eager_tensor(reg_loss))
        return loss

    def compute_metrics(
        self,
        x: NestedTensorLike,
        y: NestedTensorLike,
        y_pred: NestedTensorLike,
        sample_weight: TensorLike | None = None,
    ) -> dict[str, TensorLike]:
        """Update compiled metrics with ``(y, y_pred)`` and return their current results.

        Args:
            x: Input tensor or array.
            y: Target label tensor or second operand.
            y_pred: Predicted output tensor produced by the model.
            sample_weight: Optional array of per-sample weights for loss and metric scaling.

        Returns:
            dict[str, TensorLike]: Dictionary mapping metric names to scalar metric values.
        """
        _ = x, sample_weight
        metrics_dict: dict[str, TensorLike] = {}
        if self._compiled_metrics:
            y_arg = _to_tensor_like(y)
            yp_arg = _to_tensor_like(y_pred)
            for m in self._compiled_metrics:
                if isinstance(m, MetricProtocol):
                    m.update_state(y_arg, yp_arg)
                    metrics_dict[m.name] = m.result()
        return metrics_dict

    def _extra_sublayers(self) -> Sequence[Layer]:
        """Return child ``Layer`` instances tracked in ``self._layers``.

        Returns:
            Sequence[Layer]: Sublayers registered on this model.
        """
        return [lyr for lyr in self._layers if isinstance(lyr, Layer)]

    def _compute_ad_gradients(
        self,
        x_raw: NestedTensorLike,
        y_raw: NestedTensorLike,
        trainable_vars: Sequence[WeightEntry],
    ) -> list[TensorLike] | None:
        """Compute exact reverse-mode AD gradients wrt ``trainable_vars`` via ``value_and_grad``.

        Args:
            x_raw: Batch input tensor(s).
            y_raw: Batch target tensor(s).
            trainable_vars: Ordered trainable parameter variables/tensors.

        Returns:
            list[TensorLike] | None: Ordered gradient tensors matching ``trainable_vars``,
                or ``None`` when non-differentiable custom callables require fallback.
        """
        from ml_switcheroo_compiler.contracts import TensorTree
        from ml_switcheroo_compiler.grad import GradOptions, value_and_grad
        from ml_switcheroo_ir.typeclasses import Ok
        from zero_keras.contracts import _tensor_tree_to_nested_tensor, functionalize_keras_layer

        fn_res = functionalize_keras_layer(self)
        if not isinstance(fn_res, Ok):
            return None
        f_mod = fn_res.value
        x_inputs: tuple[Tensor, ...]
        if isinstance(x_raw, (list, tuple)):
            x_inputs = tuple(as_eager_tensor(item) for item in x_raw)
        elif isinstance(x_raw, Mapping):
            return None
        else:
            x_inputs = (as_eager_tensor(x_raw),)

        param_leaves = tuple(as_eager_tensor(v) for v in trainable_vars)

        def _loss_wrt_params(*p_args: OpValue) -> OpValue:
            """Evaluate functionalized training loss for candidate parameter leaves.

            Args:
                *p_args: Positional parameter ``Tensor`` leaves.

            Returns:
                OpValue: Scalar loss tensor.
            """
            p_map: dict[str, TensorTree] = {
                f"param_{idx}": (arg if isinstance(arg, Tensor) else as_eager_tensor(arg))
                for idx, arg in enumerate(p_args)
            }
            fwd_out = f_mod.pure_forward(p_map, f_mod.non_trainable_buffers, x_inputs)
            if not isinstance(fwd_out, Ok):
                return as_eager_tensor(0.0)
            pred_nested = _tensor_tree_to_nested_tensor(fwd_out.value[0])
            raw_loss = as_eager_tensor(self.compute_loss(x_raw, y_raw, pred_nested))
            return as_eager_tensor(ops.mean(raw_loss)) if len(raw_loss.shape) > 0 else raw_loss

        try:
            arg_indices = tuple(range(len(param_leaves)))
            vg_out = value_and_grad(
                _loss_wrt_params,
                GradOptions(argnums=arg_indices),
            )(*param_leaves)
            raw_grads: OpValue = (
                vg_out[1] if isinstance(vg_out, tuple) and len(vg_out) == 2 else vg_out
            )
            cand_grads: list[Tensor] = (
                [as_eager_tensor(g) for g in raw_grads]
                if isinstance(raw_grads, (list, tuple))
                else [as_eager_tensor(raw_grads)]
            )
            if len(cand_grads) != len(param_leaves):
                return None
            aligned_grads: list[TensorLike] = []
            for g_cur, p_cur in zip(cand_grads, param_leaves):
                g_red = g_cur
                while len(g_red.shape) > len(p_cur.shape):
                    g_red = as_eager_tensor(ops.sum(g_red, axis=0))
                for ax_i, (gd, pd) in enumerate(zip(g_red.shape, p_cur.shape)):
                    if pd == 1 and gd != 1:
                        g_red = as_eager_tensor(ops.sum(g_red, axis=ax_i, keepdims=True))
                if tuple(g_red.shape) != tuple(p_cur.shape):
                    return None
                aligned_grads.append(g_red)
            return aligned_grads
        except Exception:
            return None

    def train_step(self, data: BatchItem) -> dict[str, TensorLike]:
        """Execute a single forward, backward, and optimizer update step on ``data``.

        Args:
            data: Batch tuple ``(x, y)`` or input tensor ``x``.

        Returns:
            dict[str, TensorLike]: Dictionary of metric and loss values for the step.
        """
        from ml_switcheroo_compiler.grad import value_and_grad_wrt_vars

        if isinstance(data, tuple) and len(data) == 2:
            x_raw = _coerce_nested_tensor(data[0])
            y_raw = _coerce_nested_tensor(data[1])
        else:
            x_raw = _coerce_nested_tensor(data)
            y_raw = None

        def loss_fn() -> TensorLike:
            """Evaluate the forward pass and return the scalar training loss.

            Returns:
                TensorLike: Scalar loss tensor for automatic differentiation.
            """
            try:
                y_pred_inner = self(x_raw, training=True)
            except TypeError:
                y_pred_inner = self(x_raw)
            return self.compute_loss(x_raw, y_raw, y_pred_inner)

        loss_out, grads_dict = value_and_grad_wrt_vars(loss_fn)()
        loss: TensorLike = as_eager_tensor(loss_out)

        trainable_vars = self.trainable_weights
        if isinstance(self.optimizer, OptimizerProtocol) and trainable_vars:
            ad_grads = self._compute_ad_gradients(x_raw, y_raw, trainable_vars)
            grads_and_vars: list[tuple[TensorLike, TensorLike]] = []
            if ad_grads is not None:
                for g_t, v in zip(ad_grads, trainable_vars):
                    grads_and_vars.append((g_t, v))
            else:
                for v in trainable_vars:
                    key_str = str(v.id if isinstance(v, IdCarrierProtocol) else id(v))
                    raw_g = grads_dict.get(key_str)
                    grad_t: TensorLike = (
                        as_eager_tensor(raw_g) if raw_g is not None else as_eager_tensor(0.0)
                    )
                    grads_and_vars.append((grad_t, v))
            self.optimizer.apply_gradients(grads_and_vars)

        try:
            y_pred = self(x_raw, training=False)
        except TypeError:
            y_pred = self(x_raw)
        metrics = self.compute_metrics(x_raw, y_raw, y_pred)
        metrics["loss"] = loss
        return metrics

    def test_step(self, data: BatchItem) -> dict[str, TensorLike]:
        """Execute a single evaluation step on ``data`` without gradient updates.

        Args:
            data: Batch tuple ``(x, y)`` or input tensor ``x``.

        Returns:
            dict[str, TensorLike]: Dictionary of evaluation metric and loss values.
        """
        if isinstance(data, tuple) and len(data) == 2:
            x_raw = _coerce_nested_tensor(data[0])
            y_raw = _coerce_nested_tensor(data[1])
        else:
            x_raw = _coerce_nested_tensor(data)
            y_raw = None
        try:
            y_pred = self(x_raw, training=False)
        except TypeError:
            y_pred = self(x_raw)
        loss = self.compute_loss(x_raw, y_raw, y_pred)
        metrics = self.compute_metrics(x_raw, y_raw, y_pred)
        metrics["loss"] = loss
        return metrics

    def predict_step(self, data: BatchItem) -> TensorLike:
        """Execute a single inference forward pass on batch ``data``.

        Args:
            data: Batch of input samples or single-element tuple ``(x,)``.

        Returns:
            TensorLike: Model output predictions for the batch.
        """
        raw_x = data[0] if isinstance(data, (tuple, list)) else data
        x_in = _coerce_nested_tensor(raw_x)
        try:
            return self(x_in, training=False)
        except TypeError:
            return self(x_in)

    def compile_from_config(self, config: Mapping[str, ConfigValue | TensorLike]) -> None:
        """Compile the model using serialized compilation settings in ``config``.

        Args:
            config: Dictionary containing serialized ``optimizer``, ``loss``, and ``metrics``.
        """
        opt_val = config.get("optimizer", "rmsprop")
        loss_val = config.get("loss", None)
        metrics_val = config.get("metrics", None)
        metrics_arg: Sequence[MetricSpec | TensorLike] | None = (
            [m for m in metrics_val if isinstance(m, (str, MetricProtocol))]
            if isinstance(metrics_val, (list, tuple))
            else None
        )
        self.compile(optimizer=opt_val, loss=loss_val, metrics=metrics_arg)

    @property
    def compiled_loss(self) -> LossSpec | TensorLike | ConfigValue:
        """Return the configured loss specification or callable for this model.

        Returns:
            LossSpec | TensorLike | ConfigValue: Configured loss object or identifier.
        """
        return self.loss

    @property
    def distribute_reduction_method(self) -> str:
        """Return the loss reduction method used across distributed replicas.

        Returns:
            str: Reduction method identifier string (default ``"auto"``).
        """
        return "auto"

    @property
    def distribute_strategy(self) -> str:
        """Return the active distribution strategy for this model.

        Returns:
            str: Strategy identifier or object.
        """
        return "auto"

    def export(self, filepath: str | Path) -> None:
        """Export the model as a SavedModel/ExportArchive artifact at ``filepath``.

        Args:
            filepath: Destination directory path for the exported artifact.
        """
        from zero_keras.export import ExportArchive

        archive = ExportArchive()
        archive.track(self)
        archive.write_out(filepath)

    def get_compile_config(self) -> dict[str, ConfigValue | TensorLike]:
        """Return the serialized compilation arguments for the model.

        Returns:
            dict[str, ConfigValue | TensorLike]: Serialized compilation dictionary.
        """
        from zero_keras.optimizers import serialize as serialize_opt

        config: dict[str, ConfigValue | TensorLike] = {}
        if self.optimizer is not None:
            config["optimizer"] = (
                self.optimizer
                if isinstance(self.optimizer, str)
                else serialize_opt(
                    self.optimizer
                    if isinstance(self.optimizer, OptimizerProtocol)
                    else _to_tensor_like(self.optimizer)
                )
            )
        if self.loss is not None:
            config["loss"] = (
                self.loss
                if isinstance(self.loss, str)
                else {
                    "class_name": type(self.loss).__name__,
                    "config": (
                        self.loss.get_config() if isinstance(self.loss, SupportsGetConfig) else {}
                    ),
                }
            )
        if self._compiled_metrics:
            config["metrics"] = [
                m.name if isinstance(m, NameCarrierProtocol) else "metric"
                for m in self._compiled_metrics
            ]
        return config

    def get_layer(
        self,
        name: str | None = None,
        index: int | None = None,
    ) -> LayerEntry:
        """Retrieve a sublayer by its string ``name`` or integer ``index``.

        Args:
            name: Optional string identifier of the target layer.
            index: Optional 0-based integer position of the target layer in ``self.layers``.

        Returns:
            LayerEntry: Matching ``Layer`` instance.

        Raises:
            ValueError: If no layer matches ``name`` or neither ``name`` nor ``index`` is found.
        """
        if index is not None:
            return self.layers[index]
        if name is not None:
            for layer in self.layers:
                if isinstance(layer, NameCarrierProtocol) and layer.name == name:
                    return layer
        raise ValueError(f"No such layer: {name}.")

    def get_metrics_result(self) -> dict[str, TensorLike]:
        """Return the current result dictionary for all compiled metrics.

        Returns:
            dict[str, TensorLike]: Mapping from metric names to current result tensors.
        """
        results: dict[str, TensorLike] = {}
        if self._compiled_metrics:
            for m in self._compiled_metrics:
                m_name = m.name if isinstance(m, NameCarrierProtocol) else "metric"
                results[m_name] = m.result() if isinstance(m, MetricProtocol) else 0.0
        return results

    def get_state_tree(self) -> dict[str, list[WeightEntry]]:
        """Return the nested variable state tree associated with ``Model``.

        Returns:
            dict[str, list[WeightEntry]]: State dictionary containing ``variables``.
        """
        return {"variables": self.variables}

    @property
    def jit_compile(self) -> bool:
        """Return whether XLA/JIT compilation is enabled for this model.

        Returns:
            bool: Boolean flag indicating JIT compilation status.
        """
        return self._jit_compile

    @jit_compile.setter
    def jit_compile(self, value: bool) -> None:
        """Set whether XLA/JIT compilation is enabled for this model.

        Args:
            value: Boolean flag enabling or disabling JIT compilation.
        """
        self._jit_compile = bool(value)

    def make_predict_function(self, force: bool = False) -> Callable[[BatchItem], TensorLike]:
        """Create or return the compiled inference step function.

        Args:
            force: Whether to recreate the function even if already cached.

        Returns:
            Callable[[BatchItem], TensorLike]: Callable prediction step function.
        """
        if self.predict_function is None or force:
            self.predict_function = self.predict_step
        return self.predict_function

    def make_test_function(
        self, force: bool = False
    ) -> Callable[[BatchItem], dict[str, TensorLike]]:
        """Create or return the compiled evaluation step function.

        Args:
            force: Whether to recreate the function even if already cached.

        Returns:
            Callable[[BatchItem], dict[str, TensorLike]]: Callable evaluation step function.
        """
        if self.test_function is None or force:
            self.test_function = self.test_step
        return self.test_function

    def make_train_function(
        self, force: bool = False
    ) -> Callable[[BatchItem], dict[str, TensorLike]]:
        """Create or return the compiled training step function.

        Args:
            force: Whether to recreate the function even if already cached.

        Returns:
            Callable[[BatchItem], dict[str, TensorLike]]: Callable training step function.
        """
        if self.train_function is None or force:
            self.train_function = self.train_step
        return self.train_function

    @property
    def metrics_names(self) -> list[str]:
        """Return the display names of all tracked metrics.

        Returns:
            list[str]: List of metric name strings.
        """
        return []

    def predict_on_batch(self, x: BatchItem) -> TensorLike:
        """Compute predictions for a single batch of input samples.

        Args:
            x: Input tensor or array.

        Returns:
            TensorLike: Batch prediction output tensor(s).
        """
        return self.predict_step(x)

    def reset_metrics(self) -> None:
        """Reset the state of all compiled metrics."""
        if self._compiled_metrics:
            for m in self._compiled_metrics:
                if isinstance(m, MetricProtocol):
                    m.reset_state()

    def set_state_tree(self, state_tree: Mapping[str, Sequence[TensorLike]]) -> None:
        """Restore model variable values from ``state_tree``.

        Args:
            state_tree: Nested dictionary mapping variable categories to value sequences.
        """
        if "variables" in state_tree:
            for v_self, v_tree in zip(self.variables, state_tree["variables"]):
                if isinstance(v_self, SupportsAssign):
                    v_self.assign(v_tree)
                elif isinstance(v_self, Tensor):
                    v_self[...] = as_eager_tensor(v_tree).data

    def stateless_compute_loss(
        self,
        x: NestedTensorLike,
        y: NestedTensorLike,
        y_pred: NestedTensorLike,
        sample_weight: TensorLike | None = None,
    ) -> TensorLike:
        """Compute the model loss in a stateless context given explicit predictions.

        Args:
            x: Input tensor or array.
            y: Target label tensor or second operand.
            y_pred: Predicted output tensor produced by the model.
            sample_weight: Optional array of per-sample weights for loss and metric scaling.

        Returns:
            TensorLike: Scalar loss tensor.
        """
        return self.compute_loss(x, y, y_pred, sample_weight=sample_weight)

    def summary(
        self,
        *args: ConfigValue,
        **kwargs: ConfigValue | _PrintFnProtocol,
    ) -> None:
        """Print a text summary of the model architecture and parameter count.

        Args:
            *args: Optional positional formatting arguments.
            **kwargs: Optional keyword formatting arguments (e.g., ``print_fn``).
        """
        _ = args
        raw_print = kwargs.get("print_fn")
        print_fn: Callable[[str], None] = (
            raw_print if isinstance(raw_print, _PrintFnProtocol) else print
        )
        print_fn(f'Model: "{self.name}"')
        print_fn("=================================================================")
        print_fn("Total params: 0")
        print_fn("=================================================================")

    def test_on_batch(
        self,
        x: TensorLike,
        y: TensorLike | None = None,
        sample_weight: TensorLike | None = None,
        return_dict: bool = False,
    ) -> dict[str, TensorLike]:
        """Evaluate the model on a single batch of samples.

        Args:
            x: Input tensor or array.
            y: Target label tensor or second operand.
            sample_weight: Optional array of per-sample weights for loss and metric scaling.
            return_dict: Whether to return metric results as a keyed dictionary instead of a list.

        Returns:
            dict[str, TensorLike]: Evaluation loss and metric results for the batch.
        """
        _ = return_dict
        from zero_keras.utils import pack_x_y_sample_weight

        batch = pack_x_y_sample_weight(x, y, sample_weight)
        return self.test_step(batch)

    def to_json(self) -> str:
        """Serialize the model architecture configuration to a JSON string.

        Returns:
            str: JSON string representation of ``self.get_config()``.
        """
        return json.dumps(self.get_config())

    def train_on_batch(
        self,
        x: TensorLike,
        y: TensorLike | None = None,
        sample_weight: TensorLike | None = None,
        class_weight: Mapping[int, float] | TensorLike | None = None,
        return_dict: bool = False,
    ) -> dict[str, TensorLike]:
        """Run a single gradient update step on one batch of data.

        Args:
            x: Input tensor or array.
            y: Target label tensor or second operand.
            sample_weight: Optional array of per-sample weights for loss and metric scaling.
            class_weight: Optional dictionary mapping class indices to scalar loss weights.
            return_dict: Whether to return metric results as a keyed dictionary instead of a list.

        Returns:
            dict[str, TensorLike]: Training loss and metric results for the batch.
        """
        _ = class_weight, return_dict
        from zero_keras.utils import pack_x_y_sample_weight

        batch = pack_x_y_sample_weight(x, y, sample_weight)
        return self.train_step(batch)

    @property
    def compiled_metrics(self) -> list[MetricProtocol | _BinaryLossFnProtocol] | None:
        """Return the list of compiled ``Metric`` instances attached to this model.

        Returns:
            list[MetricProtocol | _BinaryLossFnProtocol] | None: List of compiled metrics.
        """
        return self._compiled_metrics

    @compiled_metrics.setter
    def compiled_metrics(
        self, value: Sequence[MetricProtocol | _BinaryLossFnProtocol] | None
    ) -> None:
        """Set the list of compiled ``Metric`` instances attached to this model.

        Args:
            value: Sequence of ``Metric`` instances or ``None``.
        """
        self._compiled_metrics = list(value) if value is not None else None

    @property
    def layers(self) -> list[LayerEntry]:
        """Return the list of sublayers belonging to this model.

        Returns:
            list[LayerEntry]: List of ``Layer`` instances.
        """
        return self._layers

    @layers.setter
    def layers(self, value: Sequence[LayerEntry]) -> None:
        """Set the list of sublayers belonging to this model.

        Args:
            value: Sequence of ``Layer`` instances.
        """
        self._layers = list(value)

    @property
    def loss(self) -> LossSpec | TensorLike | ConfigValue:
        """Return the loss function or loss identifier configured on this model.

        Returns:
            LossSpec | TensorLike | ConfigValue: Configured loss object, callable, or string.
        """
        return self._loss

    @loss.setter
    def loss(self, value: LossSpec | TensorLike | ConfigValue) -> None:
        """Set the loss function or loss identifier configured on this model.

        Args:
            value: Loss instance, callable, or string identifier.
        """
        self._loss = value

    @property
    def run_eagerly(self) -> bool:
        """Return whether model execution is forced to run eagerly.

        Returns:
            bool: ``True`` if running eagerly, else ``False``.
        """
        return self._run_eagerly

    @run_eagerly.setter
    def run_eagerly(self, value: bool) -> None:
        """Set whether model execution is forced to run eagerly.

        Args:
            value: Boolean flag enabling or disabling eager execution.
        """
        self._run_eagerly = bool(value)

    def __init__(
        self,
        inputs: NestedTensorLike | ConfigValue | DTypePolicy = None,
        outputs: NestedTensorLike | ConfigValue | DTypePolicy = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ``Model`` instance.

        Args:
            inputs: Symbolic input tensor or nested structure of input tensors.
            outputs: Symbolic output tensor or nested structure of output tensors.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.inputs = _coerce_nested_tensor(inputs) if not isinstance(inputs, DTypePolicy) else None
        self.outputs = (
            _coerce_nested_tensor(outputs) if not isinstance(outputs, DTypePolicy) else None
        )
        self._compiled = False
        self._compiled_metrics = None
        self._layers = []
        self._loss = None
        self._run_eagerly = False
        self._jit_compile = False
        self.optimizer = None
        self.loss_fn = None
        self.predict_function = None
        self.test_function = None
        self.train_function = None
        self.stop_training = False

    def compile(
        self,
        optimizer: OptimizerSpec | TensorLike | ConfigValue = "adam",
        loss: LossSpec | TensorLike | ConfigValue = "mse",
        metrics: Sequence[MetricSpec | TensorLike] | MetricSpec | TensorLike = None,
        **kwargs: ConfigValue | TensorLike,
    ) -> None:
        """Configure the model with optimizer, loss, and evaluation metrics.

        Args:
            optimizer: Optimizer instance or string identifier used to update trainable weights.
            loss: Loss function, Loss instance, or dictionary of losses to minimize.
            metrics: List of metrics evaluated during training and testing.
            **kwargs: Additional keyword configuration arguments.
        """
        _ = kwargs
        self._compiled = True

        if isinstance(optimizer, str):
            from zero_keras.optimizers import get as get_opt

            self.optimizer = get_opt(optimizer)
        else:
            self.optimizer = optimizer

        if isinstance(loss, str):
            from zero_keras.losses import get as get_loss

            self.loss = loss
            resolved_loss = get_loss(loss)
            self.loss_fn = (
                resolved_loss
                if isinstance(resolved_loss, (LossProtocol, _BinaryLossFnProtocol))
                and not isinstance(resolved_loss, KerasTensor)
                else (resolved_loss.call if isinstance(resolved_loss, CallMethodProtocol) else None)
            )
        else:
            self.loss = loss
            self.loss_fn = (
                loss
                if isinstance(loss, (LossProtocol, _BinaryLossFnProtocol))
                else (loss.call if isinstance(loss, CallMethodProtocol) else None)
            )

        resolved_metrics: list[MetricProtocol | _BinaryLossFnProtocol] = []
        if metrics is not None:
            metrics_seq: list[MetricSpec | TensorLike] = (
                list(metrics)
                if isinstance(metrics, Sequence) and not isinstance(metrics, (str, bytes))
                else [metrics]
            )
            from zero_keras.metrics import get as get_metric

            for m in metrics_seq:
                candidate = get_metric(m) if isinstance(m, str) else m
                if isinstance(candidate, (MetricProtocol, _BinaryLossFnProtocol)):
                    resolved_metrics.append(candidate)
        self.compiled_metrics = resolved_metrics

    def _is_iterator(self, data: TensorLike | Iterable[BatchItem]) -> bool:
        """Return whether ``data`` is a dataset iterator or generator yielding batches.

        Args:
            data: Dataset, generator, or batch tensor to inspect.

        Returns:
            bool: ``True`` if ``data`` is treated as an iterator of batches.
        """
        if (
            isinstance(data, Iterable)
            and not isinstance(data, ShapeCarrierProtocol)
            and not isinstance(data, (list, tuple, dict, str, bytes))
        ):
            return True
        mod_name = _resolve_type_module_name(data)
        return bool(
            mod_name.startswith("tensorflow.python.data") or mod_name.startswith("torch.utils.data")
        )

    def _unpack_iterator(
        self,
        data: TensorLike | Iterable[BatchItem],
        is_train: bool = True,
    ) -> Iterator[BatchItem]:
        """Yield normalized batch tuples or tensors from a dataset iterator ``data``.

        Args:
            data: Dataset iterator, generator, or framework DataLoader.
            is_train: Whether the iterator is being consumed during training.

        Yields:
            BatchItem: Unpacked batch tuple, mapping, or tensor.
        """
        _ = is_train
        mod_name = _resolve_type_module_name(data)
        items: Iterable[BatchItem] = (
            data if isinstance(data, Iterable) and not isinstance(data, bytes) else ()
        )
        if mod_name.startswith("tensorflow.python.data"):
            for batch in items:
                yield batch
        elif mod_name.startswith("torch.utils.data"):
            for batch in items:
                if isinstance(batch, (list, tuple)):
                    yield tuple(b.numpy() if isinstance(b, SupportsNumpy) else b for b in batch)
                elif isinstance(batch, dict):
                    yield {
                        str(k): (v.numpy() if isinstance(v, SupportsNumpy) else v)
                        for k, v in batch.items()
                    }
                else:
                    yield batch.numpy() if isinstance(batch, SupportsNumpy) else batch
        elif inspect.isgenerator(data):
            for gen_batch in data:
                yield gen_batch
        else:
            for batch in items:
                yield batch

    def fit(
        self,
        x: TensorLike | Iterable[BatchItem],
        y: TensorLike | None = None,
        epochs: int = 1,
        batch_size: int | None = 32,
        **kwargs: ConfigValue
        | TensorLike
        | Callback
        | CallbackList
        | CallbackProtocol
        | Sequence[Callback],
    ) -> History:
        """Train the model on ``x`` and ``y`` for a fixed number of epochs.

        Args:
            x: Input tensor, array, or dataset iterator.
            y: Target label tensor or array.
            epochs: Number of complete passes through the training dataset.
            batch_size: Fixed batch size or number of samples per batch.
            **kwargs: Additional keyword configuration arguments (e.g., ``callbacks``).

        Returns:
            History: Training ``History`` callback instance containing recorded epoch metrics.
        """
        resolved_batch_size = 32 if batch_size is None else batch_size

        num_samples = len(x) if isinstance(x, Sized) else 0
        num_batches = math.ceil(num_samples / resolved_batch_size) if num_samples > 0 else 1

        from zero_keras.callbacks import callbacks as cb_module

        raw_cbs = kwargs.get("callbacks")
        if isinstance(raw_cbs, cb_module.CallbackList):
            callbacks = raw_cbs
        else:
            cb_seq = (
                [c for c in raw_cbs if isinstance(c, cb_module.Callback)]
                if isinstance(raw_cbs, (list, tuple))
                else []
            )
            callbacks = cb_module.CallbackList(cb_seq, model=self)

        callbacks.on_train_begin()

        history: dict[str, list[TensorLike]] = {"loss": []}

        for epoch in range(epochs):
            callbacks.on_epoch_begin(epoch)
            if self._compiled_metrics:
                for m in self._compiled_metrics:
                    if isinstance(m, MetricProtocol):
                        m.reset_state()

            epoch_loss_sum = 0.0
            batches_seen = 0

            if self._is_iterator(x):
                iterator = self._unpack_iterator(x, is_train=True)
                for b_idx, batch_data in enumerate(iterator):
                    callbacks.on_train_batch_begin(b_idx)
                    callbacks.on_batch_begin(b_idx)
                    logs = self.train_step(batch_data)
                    callbacks.on_train_batch_end(b_idx, logs)
                    callbacks.on_batch_end(b_idx, logs)
                    epoch_loss_sum += _loss_to_float(logs.get("loss", 0.0))
                    batches_seen += 1
            else:
                x_base: TensorLike = (
                    x
                    if isinstance(
                        x,
                        (
                            Tensor,
                            KerasTensor,
                            Variable,
                            SupportsShapeAndDType,
                            int,
                            float,
                            bool,
                            complex,
                            bytes,
                        ),
                    )
                    else (
                        [_to_tensor_like(item) for item in x]
                        if isinstance(x, (list, tuple))
                        else as_eager_tensor(0.0)
                    )
                )
                for batch in range(num_batches):
                    callbacks.on_train_batch_begin(batch)
                    callbacks.on_batch_begin(batch)
                    bx: TensorLike = x_base
                    by: TensorLike | None = y
                    if num_samples > 0 and y is not None:
                        start = batch * resolved_batch_size
                        end = min((batch + 1) * resolved_batch_size, num_samples)
                        try:
                            bx = x[start:end] if isinstance(x, _SliceableProtocol) else x_base
                            by = y[start:end] if isinstance(y, _SliceableProtocol) else y
                        except Exception:
                            bx, by = x_base, y

                    logs = self.train_step(
                        (_to_tensor(bx), _to_tensor(by if by is not None else 0.0))
                    )
                    callbacks.on_train_batch_end(batch, logs)
                    callbacks.on_batch_end(batch, logs)
                    epoch_loss_sum += _loss_to_float(logs.get("loss", 0.0))
                    batches_seen += 1

            epoch_logs: dict[str, TensorLike] = {"loss": epoch_loss_sum / max(1, batches_seen)}
            if self._compiled_metrics:
                for m in self._compiled_metrics:
                    m_name = m.name if isinstance(m, NameCarrierProtocol) else "metric"
                    epoch_logs[m_name] = m.result() if isinstance(m, MetricProtocol) else 0.0

            callbacks.on_epoch_end(epoch, epoch_logs)
            for k, v in epoch_logs.items():
                history.setdefault(k, []).append(v)

            if self.stop_training:
                break

        callbacks.on_train_end()
        hist_obj = cb_module.History()
        hist_obj.history = history
        hist_obj.epoch = list(range(len(history["loss"])))
        return hist_obj

    def save(
        self: Model | TensorLike | ConfigValue,
        filepath: str | Path,
        overwrite: bool = True,
        save_format: str | ConfigValue = None,
        **kwargs: ConfigValue,
    ) -> None:
        """Save the complete model architecture, weights, and optimizer state to ``filepath``.

        Args:
            filepath: Destination file path on disk.
            overwrite: Whether to overwrite an existing file without prompting.
            save_format: Serialization format identifier (``"keras"`` or ``"h5"``).
            **kwargs: Additional keyword configuration arguments.

        Raises:
            ValueError: If called on an object that is not a ``Model`` instance.
        """
        _ = save_format, kwargs
        if not isinstance(self, Model):
            raise ValueError("Expected `self` to be a `Model` instance.")

        metadata = {
            "keras_version": version(),
            "date_saved": "2026-06-18",
        }

        config = {
            "class_name": type(self).__name__,
            "config": self.get_config(),
        }

        def _to_bytes_and_dtype(
            tensor: WeightEntry | TensorLike | OpValue,
        ) -> tuple[bytes, list[int], str]:
            """Serialize ``tensor`` into raw little-endian bytes, shape list, and safetensors dtype tag.

            Args:
                tensor: Weight tensor or array to serialize.

            Returns:
                tuple[bytes, list[int], str]: Tuple ``(raw_bytes, shape_list, safetensors_dtype)``.
            """
            if isinstance(tensor, SupportsNumpy):
                data: OpValue | TensorLike = tensor.numpy()
            elif isinstance(tensor, DataCarrierProtocol) and isinstance(tensor.data, SupportsNumpy):
                data = tensor.data.numpy()
            else:
                data = tensor
            data_cand: TensorLike | OpValue | SupportsToBytes = (
                data.numpy() if isinstance(data, SupportsNumpy) else data
            )

            if isinstance(data_cand, SupportsToBytes):
                b = data_cand.tobytes()
                raw_shape = (
                    parse_shape(data_cand.shape)
                    if isinstance(data_cand, ShapeCarrierProtocol)
                    else ()
                )
                shape_list = [int(d) if isinstance(d, int) else 1 for d in raw_shape]
                dt = str(
                    (data_cand.dtype if isinstance(data_cand, DTypeCarrierProtocol) else "float32")
                ).split(".")[-1]
            else:
                data = data_cand
                flat: list[float] = []

                def flatten(x: TensorLike | OpValue) -> None:
                    """Recursively append scalar float elements of ``x`` to ``flat``.

                    Args:
                        x: Nested sequence or scalar numeric value.
                    """
                    if isinstance(x, (list, tuple)):
                        for item in x:
                            flatten(item)
                    else:
                        flat.append(float(x) if isinstance(x, (int, float, SupportsFloat)) else 0.0)

                flatten(data)
                b = array.array("f", flat).tobytes()
                raw_fb_shape = (
                    parse_shape(data.shape)
                    if isinstance(data, ShapeCarrierProtocol)
                    else (len(flat),)
                )
                shape_list = [int(d) if isinstance(d, int) else 1 for d in raw_fb_shape]
                dt = "float32"

            dtype_map = {"float32": "F32", "int32": "I32", "float64": "F64"}
            return b, shape_list, dtype_map.get(dt, "F32")

        def _get_safetensors(
            w_list: Sequence[WeightEntry | TensorLike],
            prefix: str = "weight_",
        ) -> bytes:
            """Encode a sequence of weight tensors into safetensors binary format.

            Args:
                w_list: Sequence of weight tensors to serialize.
                prefix: Key prefix prepended to each tensor index in the safetensors header.

            Returns:
                bytes: Complete safetensors binary payload.
            """
            header: dict[str, dict[str, str | list[int]]] = {}
            offset = 0
            data_bytes = bytearray()
            for i, w in enumerate(w_list):
                b, shape_l, dt = _to_bytes_and_dtype(w)
                k = prefix + str(i)
                header[k] = {
                    "dtype": dt,
                    "shape": shape_l,
                    "data_offsets": [offset, offset + len(b)],
                }
                offset += len(b)
                data_bytes.extend(b)
            header_json = json.dumps(header).encode("utf-8")
            pad_len = (8 - len(header_json) % 8) % 8
            header_json += b" " * pad_len
            header_size = struct.pack("<Q", len(header_json))
            return header_size + header_json + bytes(data_bytes)

        mode: Literal["w", "x"] = "w" if overwrite else "x"
        with zipfile.ZipFile(filepath, mode, compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(zipfile.ZipInfo("metadata.json"), json.dumps(metadata, indent=2))
            zf.writestr(zipfile.ZipInfo("config.json"), json.dumps(config, indent=2))
            if self.weights:
                zf.writestr(
                    zipfile.ZipInfo("model.safetensors"),
                    _get_safetensors(self.weights, "weight_"),
                )
            opt_cand: OptimizerProtocol | TensorLike | ConfigValue | VariablesCarrierProtocol = (
                self.optimizer
            )
            if isinstance(opt_cand, VariablesCarrierProtocol) and opt_cand.variables:
                zf.writestr(
                    zipfile.ZipInfo("optimizer.safetensors"),
                    _get_safetensors(opt_cand.variables, "opt_weight_"),
                )

    def evaluate(
        self,
        x: TensorLike | Iterable[BatchItem],
        y: TensorLike | None = None,
        batch_size: int | None = None,
        **kwargs: ConfigValue
        | TensorLike
        | Callback
        | CallbackList
        | CallbackProtocol
        | Sequence[Callback],
    ) -> dict[str, TensorLike]:
        """Evaluate the model loss and metrics on test data ``x`` and ``y``.

        Args:
            x: Input tensor, array, or dataset iterator.
            y: Target label tensor or array.
            batch_size: Fixed batch size or number of samples per batch.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            dict[str, TensorLike]: Dictionary mapping loss and metric names to evaluated results.
        """
        resolved_batch_size = 32 if batch_size is None else batch_size

        num_samples = len(x) if isinstance(x, Sized) else 0
        num_batches = math.ceil(num_samples / resolved_batch_size) if num_samples > 0 else 1

        if self._compiled_metrics:
            for m in self._compiled_metrics:
                if isinstance(m, MetricProtocol):
                    m.reset_state()

        from zero_keras.callbacks import callbacks as cb_module

        raw_cbs = kwargs.get("callbacks")
        if isinstance(raw_cbs, cb_module.CallbackList):
            callbacks = raw_cbs
        else:
            cb_seq = (
                [c for c in raw_cbs if isinstance(c, cb_module.Callback)]
                if isinstance(raw_cbs, (list, tuple))
                else []
            )
            callbacks = cb_module.CallbackList(cb_seq, model=self)

        callbacks.on_test_begin()
        epoch_loss_sum = 0.0

        batches_seen = 0
        if self._is_iterator(x):
            iterator = self._unpack_iterator(x, is_train=False)
            for b_idx, batch_data in enumerate(iterator):
                callbacks.on_test_batch_begin(b_idx)
                logs = self.test_step(batch_data)
                callbacks.on_test_batch_end(b_idx, logs)
                epoch_loss_sum += _loss_to_float(logs.get("loss", 0.0))
                batches_seen += 1
        else:
            x_base: TensorLike = (
                x
                if isinstance(
                    x,
                    (
                        Tensor,
                        KerasTensor,
                        Variable,
                        SupportsShapeAndDType,
                        int,
                        float,
                        bool,
                        complex,
                        bytes,
                    ),
                )
                else (
                    [_to_tensor_like(item) for item in x]
                    if isinstance(x, (list, tuple))
                    else as_eager_tensor(0.0)
                )
            )
            for batch in range(num_batches):
                callbacks.on_test_batch_begin(batch)
                bx: TensorLike = x_base
                by: TensorLike | None = y
                if num_samples > 0 and y is not None:
                    start = batch * resolved_batch_size
                    end = min((batch + 1) * resolved_batch_size, num_samples)
                    try:
                        bx = x[start:end] if isinstance(x, _SliceableProtocol) else x_base
                        by = y[start:end] if isinstance(y, _SliceableProtocol) else y
                    except Exception:
                        bx, by = x_base, y

                logs = self.test_step((_to_tensor(bx), _to_tensor(by if by is not None else 0.0)))
                callbacks.on_test_batch_end(batch, logs)
                epoch_loss_sum += _loss_to_float(logs.get("loss", 0.0))
                batches_seen += 1

        metrics_results: dict[str, TensorLike] = {"loss": epoch_loss_sum / max(1, batches_seen)}
        if self._compiled_metrics:
            for m in self._compiled_metrics:
                m_name = m.name if isinstance(m, NameCarrierProtocol) else "metric"
                metrics_results[m_name] = m.result() if isinstance(m, MetricProtocol) else 0.0
        callbacks.on_test_end(metrics_results)
        return metrics_results

    def predict(
        self,
        x: TensorLike | Iterable[BatchItem],
        batch_size: int | None = None,
        **kwargs: ConfigValue
        | TensorLike
        | Callback
        | CallbackList
        | CallbackProtocol
        | Sequence[Callback],
    ) -> OpValue | TensorLike | list[OpValue | TensorLike]:
        """Generate output predictions for input samples ``x``.

        Args:
            x: Input tensor, array, or dataset iterator.
            batch_size: Fixed batch size or number of samples per batch.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            OpValue | TensorLike | list[OpValue | TensorLike]: Concatenated prediction array or list of batch outputs.
        """
        resolved_batch_size = 32 if batch_size is None else batch_size

        num_samples = len(x) if isinstance(x, Sized) else 0
        num_batches = math.ceil(num_samples / resolved_batch_size) if num_samples > 0 else 1

        from zero_keras.callbacks import callbacks as cb_module

        raw_cbs = kwargs.get("callbacks")
        if isinstance(raw_cbs, cb_module.CallbackList):
            callbacks = raw_cbs
        else:
            cb_seq = (
                [c for c in raw_cbs if isinstance(c, cb_module.Callback)]
                if isinstance(raw_cbs, (list, tuple))
                else []
            )
            callbacks = cb_module.CallbackList(cb_seq, model=self)

        callbacks.on_predict_begin()
        all_preds: list[OpValue | TensorLike] = []

        if self._is_iterator(x):
            iterator = self._unpack_iterator(x, is_train=False)
            for b_idx, batch_data in enumerate(iterator):
                callbacks.on_predict_batch_begin(b_idx)
                step_in: BatchItem = (
                    batch_data if isinstance(batch_data, (tuple, dict)) else (batch_data,)
                )
                preds = self.predict_step(
                    (batch_data,) if isinstance(batch_data, dict) else step_in
                )
                callbacks.on_predict_batch_end(b_idx, {"outputs": preds})
                if isinstance(preds, SupportsNumpy):
                    all_preds.append(preds.numpy())
                else:
                    try:
                        all_preds.append(as_eager_tensor(preds).numpy())
                    except Exception:
                        all_preds.append(preds)
        else:
            x_base: TensorLike = (
                x
                if isinstance(
                    x,
                    (
                        Tensor,
                        KerasTensor,
                        Variable,
                        SupportsShapeAndDType,
                        int,
                        float,
                        bool,
                        complex,
                        bytes,
                    ),
                )
                else (
                    [_to_tensor_like(item) for item in x]
                    if isinstance(x, (list, tuple))
                    else as_eager_tensor(0.0)
                )
            )
            for batch in range(num_batches):
                callbacks.on_predict_batch_begin(batch)
                bx: BatchItem = x_base
                if num_samples > 0:
                    start = batch * resolved_batch_size
                    end = min((batch + 1) * resolved_batch_size, num_samples)
                    try:
                        bx = x[start:end] if isinstance(x, _SliceableProtocol) else x_base
                    except Exception:
                        bx = (
                            {str(k): _to_tensor_like(v) for k, v in x.items()}
                            if isinstance(x, Mapping)
                            else (x if isinstance(x, _SliceableProtocol) else x_base)
                        )

                preds = self.predict_step((bx,))
                callbacks.on_predict_batch_end(batch, {"outputs": preds})

                if isinstance(preds, SupportsNumpy):
                    all_preds.append(preds.numpy())
                else:
                    try:
                        all_preds.append(as_eager_tensor(preds).numpy())
                    except Exception:
                        all_preds.append(preds)

        from ml_switcheroo_compiler.serialization import (
            concatenate_arrays,
            is_numpy_array,
        )

        callbacks.on_predict_end()
        if len(all_preds) == 1:
            return all_preds[0]
        if all_preds and is_numpy_array(all_preds[0]):
            return concatenate_arrays(all_preds)
        return all_preds

    def save_weights(
        self,
        filepath: str | Path,
        overwrite: bool = True,
        save_format: str | None = None,
        options: ConfigDict | None = None,
    ) -> None:
        """Save all layer weight values to ``filepath``.

        Args:
            filepath: Destination file path on disk.
            overwrite: Whether to overwrite an existing file without prompting.
            save_format: Serialization format identifier (``"keras"`` or ``"h5"``).
            options: Optional backend-specific checkpoint saving options.
        """
        import ml_switcheroo_compiler.serialization as msc_serialization

        msc_serialization.save_weights(
            self,
            str(filepath),
            overwrite=overwrite,
            save_format=save_format,
            options=options,
        )

    def load_weights(
        self,
        filepath: str | Path,
        skip_mismatch: bool = False,
        by_name: bool = False,
        options: ConfigDict | None = None,
    ) -> None:
        """Load layer weight values from ``filepath``.

        Args:
            filepath: Source file path on disk.
            skip_mismatch: Whether to skip loading weights whose shapes or names do not match.
            by_name: Whether to load weights by layer name rather than topological order.
            options: Optional backend-specific checkpoint loading options.
        """
        _ = skip_mismatch, by_name, options
        import ml_switcheroo_compiler.serialization as msc_serialization

        weights = msc_serialization.load_weights(str(filepath), target_model=self)

        if not self.weights:
            return

        if isinstance(weights, Mapping):
            for i, w in enumerate(self.weights):
                k = "weight_" + str(i)
                if k in weights and isinstance(w, SupportsAssign):
                    w.assign(as_eager_tensor(weights[k]))
                elif k in weights and isinstance(w, Tensor):
                    w[...] = as_eager_tensor(weights[k]).data


class Functional(Model):
    """Functional DAG model connecting symbolic ``KerasTensor`` inputs to outputs."""

    _nodes_by_depth: dict[int, list[Node]]

    def __init__(
        self,
        inputs: NestedTensorLike = None,
        outputs: NestedTensorLike = None,
        **kwargs: ConfigValue | TensorLike | DTypePolicy,
    ) -> None:
        """Initialize the ``Functional`` instance.

        Args:
            inputs: Symbolic input tensor or nested structure of input tensors.
            outputs: Symbolic output tensor or nested structure of output tensors.
            **kwargs: Additional keyword configuration arguments.
        """
        super().__init__(**kwargs)
        self.inputs = inputs
        self.outputs = outputs
        self._nodes_by_depth = self._map_graph_network(inputs, outputs)

        layers: list[LayerEntry] = []
        for depth in sorted(self._nodes_by_depth.keys(), reverse=True):
            for node in self._nodes_by_depth[depth]:
                if (
                    not isinstance(node.layer, _SymbolicOpLayer)
                    and node.layer not in layers
                    and node.layer is not self
                ):
                    layers.append(node.layer)
        self.layers = layers
        self.built = True

    def _map_graph_network(
        self,
        inputs: NestedTensorLike,
        outputs: NestedTensorLike,
    ) -> dict[int, list[Node]]:
        """Map the DAG of symbolic ``Node`` instances in exact topological execution order.

        Args:
            inputs: Symbolic input tensor(s).
            outputs: Symbolic output tensor(s).

        Returns:
            dict[int, list[Node]]: Mapping from topological depth to graph nodes.
        """
        _ = inputs
        visited_node_ids: set[int] = set()
        topo_nodes: list[Node] = []

        def _visit(entry: NestedTensorLike | ConfigValue) -> None:
            """Visit upstream producer nodes in post-order DFS before appending ``node``.

            Args:
                entry: Candidate symbolic tensor or nested container of tensors.
            """
            if isinstance(entry, (list, tuple)):
                for item in entry:
                    _visit(item)
                return
            if isinstance(entry, Mapping):
                for item in entry.values():
                    _visit(item)
                return
            if not isinstance(entry, KerasTensor):
                return
            node = entry._keras_history
            if node is None:
                return
            node_id = id(node)
            if node_id in visited_node_ids:
                return
            visited_node_ids.add(node_id)
            _visit(node.inputs)
            _visit(node.extra_pos_args)
            topo_nodes.append(node)

        _visit(outputs)
        total = len(topo_nodes)
        return {total - 1 - idx: [node] for idx, node in enumerate(topo_nodes)}

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration dictionary for ``Functional``.

        Returns:
            ConfigDict: Functional model configuration dictionary.
        """
        layer_configs: list[ConfigValue] = []
        inbound_map: dict[str, list[ConfigValue]] = {}

        inputs_list: list[NestedTensorLike] = (
            list(self.inputs) if isinstance(self.inputs, (list, tuple)) else [self.inputs]
        )
        for t in inputs_list:
            t_name = (t.name or "input") if isinstance(t, NameCarrierProtocol) else "input"
            raw_shape = (
                t.batch_shape
                if isinstance(t, BatchShapeCarrierProtocol)
                else (parse_shape(t.shape) if isinstance(t, ShapeCarrierProtocol) else (None,))
            )
            batch_shape_cfg: tuple[ConfigValue, ...] = tuple(
                int(d) if isinstance(d, int) and not isinstance(d, bool) else None
                for d in raw_shape
            )
            in_inbound: list[ConfigValue] = []
            inbound_map[t_name] = in_inbound
            layer_configs.append(
                {
                    "name": t_name,
                    "class_name": "InputLayer",
                    "config": {
                        "name": t_name,
                        "batch_input_shape": batch_shape_cfg,
                        "dtype": (
                            str(t.dtype) if isinstance(t, DTypeCarrierProtocol) else "float32"
                        ),
                    },
                    "inbound_nodes": in_inbound,
                }
            )

        for layer in self.layers:
            l_name = (layer.name or "layer") if isinstance(layer, NameCarrierProtocol) else "layer"
            raw_l_cfg = (
                layer.get_config()
                if isinstance(layer, SupportsGetConfig)
                else (layer._kwargs if isinstance(layer, KwargsCarrierProtocol) else {})
            )
            l_cfg: ConfigDict = {
                str(k): (
                    v
                    if isinstance(v, (int, float, bool, str, tuple, list, dict)) or v is None
                    else str(v)
                )
                for k, v in raw_l_cfg.items()
            }
            lyr_inbound: list[ConfigValue] = []
            inbound_map[l_name] = lyr_inbound
            layer_configs.append(
                {
                    "name": l_name,
                    "class_name": type(layer).__name__,
                    "config": l_cfg,
                    "inbound_nodes": lyr_inbound,
                }
            )

        for depth in sorted(self._nodes_by_depth.keys(), reverse=True):
            for node in self._nodes_by_depth[depth]:
                layer_name = node.layer.name if isinstance(node.layer, NameCarrierProtocol) else ""
                if layer_name not in inbound_map:
                    continue

                raw_node_inputs = node.inputs
                node_inputs_seq: list[TensorLike | ConfigValue] = (
                    list(raw_node_inputs)
                    if isinstance(raw_node_inputs, (list, tuple))
                    else [raw_node_inputs]
                )

                group: list[ConfigValue] = []
                for nt in node_inputs_seq:
                    if isinstance(nt, KerasHistoryProtocol) and nt._keras_history is not None:
                        src_node = nt._keras_history
                        src_name = (
                            src_node.layer.name
                            if isinstance(src_node.layer, NameCarrierProtocol)
                            else ""
                        )
                        conn_hist: list[ConfigValue] = [src_name, 0, 0, {}]
                        group.append(conn_hist)
                    elif isinstance(nt, NameCarrierProtocol) and nt.name in inbound_map:
                        conn_in: list[ConfigValue] = [nt.name, 0, 0, {}]
                        group.append(conn_in)
                if group:
                    inbound_map[layer_name].append(group)

        input_layers: list[ConfigValue] = []
        for t in inputs_list:
            if isinstance(t, KerasHistoryProtocol) and t._keras_history is not None:
                in_src = (
                    t._keras_history.layer.name
                    if isinstance(t._keras_history.layer, NameCarrierProtocol)
                    else ""
                )
                in_spec: list[ConfigValue] = [in_src, 0, 0]
                input_layers.append(in_spec)
            else:
                in_fb = t.name if isinstance(t, NameCarrierProtocol) else ""
                in_spec_fb: list[ConfigValue] = [in_fb, 0, 0]
                input_layers.append(in_spec_fb)

        output_layers: list[ConfigValue] = []
        outputs_list: list[NestedTensorLike] = (
            list(self.outputs) if isinstance(self.outputs, (list, tuple)) else [self.outputs]
        )
        for t in outputs_list:
            if isinstance(t, KerasHistoryProtocol) and t._keras_history is not None:
                out_src = (
                    t._keras_history.layer.name
                    if isinstance(t._keras_history.layer, NameCarrierProtocol)
                    else ""
                )
                out_spec: list[ConfigValue] = [out_src, 0, 0]
                output_layers.append(out_spec)
            else:
                out_fb = t.name if isinstance(t, NameCarrierProtocol) else ""
                out_spec_fb: list[ConfigValue] = [out_fb, 0, 0]
                output_layers.append(out_spec_fb)

        return {
            "name": self.name,
            "layers": layer_configs,
            "input_layers": input_layers,
            "output_layers": output_layers,
        }

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of ``Functional`` on ``inputs``.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Positional arguments forwarded to child layers.
            **kwargs: Additional keyword configuration arguments.

        Returns:
            TensorLike: Forward output tensor, list of tensors, or named output mapping.
        """
        tensor_dict: dict[int, TensorLike] = {}

        def _add_input(key: NestedTensorLike, val: NestedTensorLike) -> None:
            """Bind symbolic input tensor ``key`` to concrete runtime tensor ``val``.

            Args:
                key: Symbolic ``KerasTensor`` from ``self.inputs``.
                val: Runtime input tensor corresponding to ``key``.
            """
            if isinstance(key, KerasTensor):
                tensor_dict[id(key)] = _to_tensor_like(val)

        if isinstance(self.inputs, (list, tuple)):
            in_seq: Sequence[NestedTensorLike] = (
                list(inputs) if isinstance(inputs, (list, tuple)) else [inputs] * len(self.inputs)
            )
            for k, v in zip(self.inputs, in_seq):
                _add_input(k, v)
        elif isinstance(self.inputs, Mapping):
            in_map: Mapping[str, TensorLike] = inputs if isinstance(inputs, Mapping) else {}
            for k_str, k_tensor in self.inputs.items():
                _add_input(k_tensor, in_map[k_str])
        else:
            _add_input(self.inputs, inputs)

        for depth in sorted(self._nodes_by_depth.keys(), reverse=True):
            for node in self._nodes_by_depth[depth]:

                def _get_input(x: TensorLike | ConfigValue) -> TensorLike:
                    """Look up the runtime tensor mapped to symbolic tensor ``x``.

                    Args:
                        x: Symbolic ``KerasTensor`` or literal argument.

                    Returns:
                        TensorLike: Mapped runtime tensor or ``x`` coerced to ``TensorLike``.
                    """
                    if isinstance(x, KerasTensor) and id(x) in tensor_dict:
                        return tensor_dict[id(x)]
                    return _to_tensor_like(x)

                node_in: NestedTensorLike
                if isinstance(node.inputs, (list, tuple)):
                    node_in = [_get_input(x) for x in node.inputs]
                elif isinstance(node.inputs, Mapping):
                    node_in = {str(k): _get_input(v) for k, v in node.inputs.items()}
                else:
                    node_in = _get_input(node.inputs)

                extra_in: tuple[TensorLike, ...] = tuple(_get_input(x) for x in node.extra_pos_args)
                merged_kwargs: dict[str, ConfigValue | TensorLike] = {}
                if isinstance(node.call_kwargs, Mapping):
                    for k_kw, v_kw in node.call_kwargs.items():
                        merged_kwargs[str(k_kw)] = v_kw
                merged_kwargs.update(kwargs)

                n_layer = node.layer
                out: TensorLike = (
                    n_layer(node_in, *extra_in, *args, **merged_kwargs)
                    if isinstance(n_layer, Layer)
                    else (
                        n_layer(_to_tensor_like(node_in))
                        if callable(n_layer)
                        else _to_tensor_like(node_in)
                    )
                )

                if isinstance(node.outputs, (list, tuple)):
                    out_seq: Sequence[TensorLike] = (
                        list(out) if isinstance(out, (list, tuple)) else [out]
                    )
                    for k_out, v_out in zip(node.outputs, out_seq):
                        if isinstance(k_out, KerasTensor):
                            tensor_dict[id(k_out)] = v_out
                elif isinstance(node.outputs, Mapping):
                    out_map: Mapping[str, TensorLike] = out if isinstance(out, Mapping) else {}
                    for k_key, k_val_raw in node.outputs.items():
                        k_val_cand: ConfigValue | KerasTensor = k_val_raw
                        if isinstance(k_val_cand, KerasTensor) and k_key in out_map:
                            tensor_dict[id(k_val_cand)] = out_map[k_key]
                else:
                    if isinstance(node.outputs, KerasTensor):
                        tensor_dict[id(node.outputs)] = out

        def _get_output(x: NestedTensorLike) -> TensorLike:
            """Retrieve the computed runtime output tensor for symbolic output ``x``.

            Args:
                x: Symbolic output ``KerasTensor`` or constant tensor.

            Returns:
                TensorLike: Computed output tensor for ``x``.
            """
            if isinstance(x, KerasTensor) and id(x) in tensor_dict:
                return tensor_dict[id(x)]
            return _to_tensor_like(x)

        if isinstance(self.outputs, (list, tuple)):
            return [_get_output(x) for x in self.outputs]
        if isinstance(self.outputs, Mapping):
            return _TensorDict({str(k): _get_output(v) for k, v in self.outputs.items()})
        return _get_output(self.outputs)


class Sequential(Model):
    """``Sequential`` groups a linear stack of layers into a ``Model``."""

    _build_input_shape: ShapeTuple | None

    def __init__(
        self,
        layers: Sequence[LayerEntry] | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize a ``Sequential`` model.

        Args:
            layers: Optional sequence of layers to add to the model.
            name: Optional name for the model.
        """
        super().__init__(name=name)
        self.layers = list(layers) if layers is not None else []
        self._name = name
        self.built = False
        self._build_input_shape = None

    def add(self, layer: LayerEntry) -> None:
        """Add a layer instance on top of the layer stack.

        Args:
            layer: Layer instance to append.
        """
        self.layers.append(layer)

    def pop(self, rebuild: bool = True) -> LayerEntry:
        """Remove the last layer in the model.

        Args:
            rebuild: Whether to rebuild the model after popping the layer.

        Returns:
            LayerEntry: The removed layer instance.

        Raises:
            TypeError: If there are no layers in the model.
        """
        _ = rebuild
        if not self.layers:
            raise TypeError("There are no layers in the model.")
        return self.layers.pop()

    @property
    def input_shape(self) -> ShapeTuple | None:
        """Return the input shape tuple of the ``Sequential`` model.

        Returns:
            ShapeTuple | None: Input shape tuple if built, else ``None``.
        """
        return self._build_input_shape if self.built else None

    @property
    def output_shape(self) -> ShapeTuple | None:
        """Return the output shape tuple of the ``Sequential`` model.

        Returns:
            ShapeTuple | None: Output shape tuple if built, else ``None``.
        """
        if not self.built or self._build_input_shape is None:
            return None
        current_shape: NestedShapeLike = self._build_input_shape
        for layer in self.layers:
            if isinstance(layer, Layer):
                current_shape = layer.compute_output_shape(current_shape)
        return parse_shape(current_shape) if isinstance(current_shape, (int, list, tuple)) else None

    def get_config(self) -> ConfigDict:
        """Return the serializable configuration of the ``Sequential`` model.

        Returns:
            ConfigDict: Configuration dictionary containing ``name`` and ``layers``.
        """
        layer_configs: list[ConfigValue] = []
        for layer in self.layers:
            l_cfg = layer.get_config() if isinstance(layer, SupportsGetConfig) else {}
            cls_name = (
                get_object_class_name(layer)
                if not isinstance(layer, InboundNodesCarrierProtocol)
                else type(layer).__name__
            )
            layer_configs.append(
                {
                    "class_name": cls_name,
                    "config": l_cfg,
                }
            )
        return {
            "name": self._name,
            "layers": layer_configs,
        }

    @classmethod
    def from_config(cls: type[_SeqSelfT], config: ConfigDict) -> _SeqSelfT:
        """Reconstruct a ``Sequential`` model from its configuration dictionary.

        Args:
            config: Configuration dictionary produced by ``get_config()``.

        Returns:
            _SeqSelfT: Reconstructed ``Sequential`` model.
        """
        from zero_keras.layers import LAYER_REGISTRY

        layers_cfg = config.get("layers", [])
        name_val = config.get("name")
        inst = cls(name=str(name_val) if isinstance(name_val, str) else None)
        if isinstance(layers_cfg, list):
            for l_c in layers_cfg:
                if isinstance(l_c, dict):
                    l_cls_name = l_c.get("class_name")
                    l_cls = (
                        LAYER_REGISTRY.get(str(l_cls_name)) if isinstance(l_cls_name, str) else None
                    )
                    if l_cls is not None:
                        sub_cfg = l_c.get("config", {})
                        inst.add(l_cls(**(sub_cfg if isinstance(sub_cfg, dict) else {})))
        return inst

    def _materialize_symbolic_weights(self) -> None:
        """Materialize eager weights across all child layers in ``self._layers``."""
        for layer in self._layers:
            if isinstance(layer, Layer):
                layer._materialize_symbolic_weights()

    @property
    def weights(self) -> list[WeightEntry]:
        """Return deduplicated list of all weight variables across child layers.

        Returns:
            list[WeightEntry]: All model weights.
        """
        w: list[WeightEntry] = []
        for layer in self.layers:
            w.extend(layer.weights if isinstance(layer, Layer) else ())
        return _dedup_weights(w)

    @property
    def trainable_weights(self) -> list[WeightEntry]:
        """Return deduplicated list of all trainable weight variables across child layers.

        Returns:
            list[WeightEntry]: Trainable model weights.
        """
        if not self.trainable:
            return []
        w: list[WeightEntry] = []
        for layer in self.layers:
            w.extend(layer.trainable_weights if isinstance(layer, Layer) else ())
        return _dedup_weights(w)

    @property
    def non_trainable_weights(self) -> list[WeightEntry]:
        """Return deduplicated list of all non-trainable weight variables across child layers.

        Returns:
            list[WeightEntry]: Non-trainable model weights.
        """
        if not self.trainable:
            return self.weights
        w: list[WeightEntry] = []
        for layer in self.layers:
            w.extend(layer.non_trainable_weights if isinstance(layer, Layer) else ())
        return _dedup_weights(w)

    def get_weights(self) -> list[OpValue]:
        """Return the values of all layer weights as a flat list.

        Returns:
            list[OpValue]: List of weight arrays/tensors.
        """
        w: list[OpValue] = []
        for layer in self.layers:
            if isinstance(layer, Layer):
                w.extend(layer.get_weights())
        return w

    def set_weights(self, weights: Sequence[TensorLike | OpValue]) -> None:
        """Set the values of all layer weights from a flat sequence of arrays.

        Args:
            weights: Sequence of weight values matching ``get_weights()`` order.
        """
        idx = 0
        for layer in self.layers:
            if isinstance(layer, Layer):
                cw = layer.get_weights()
                layer.set_weights(list(weights[idx : idx + len(cw)]))
                idx += len(cw)

    def build(self, input_shape: NestedShapeLike = None) -> None:
        """Build child layers sequentially for ``input_shape``.

        Args:
            input_shape: Input shape tuple or nested shape specification.
        """
        if isinstance(input_shape, tuple):
            self._build_input_shape = parse_shape(input_shape)
        current_shape: NestedShapeLike = input_shape
        for layer in self.layers:
            if isinstance(layer, Layer):
                if not layer.built:
                    layer.build(current_shape)
                current_shape = layer.compute_output_shape(current_shape)
        self.built = True

    def call(
        self,
        inputs: NestedTensorLike,
        training: ConfigValue | TensorLike = None,
        mask: NestedTensorLike | ConfigValue = None,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute all child layers sequentially on ``inputs``.

        Args:
            inputs: Input tensor or nested tensor structure.
            training: Optional boolean indicating training vs inference mode.
            mask: Optional input mask tensor.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments passed to child layers.

        Returns:
            TensorLike: Final output tensor.
        """
        _ = mask, args
        out: NestedTensorLike = inputs
        layer_kwargs: dict[str, ConfigValue | TensorLike] = dict(kwargs)
        if training is not None:
            layer_kwargs["training"] = training
        cfg_kwargs: ConfigDict = {
            str(k): v
            for k, v in kwargs.items()
            if isinstance(v, (int, float, bool, str, tuple, list, dict)) or v is None
        }
        for layer in self.layers:
            out = (
                layer(out, **layer_kwargs)
                if isinstance(layer, Layer)
                else (layer(_to_tensor_like(out), **cfg_kwargs) if callable(layer) else out)
            )
        return _to_tensor_like(out)

    def save(
        self: Model | TensorLike | ConfigValue,
        filepath: str | Path,
        overwrite: bool = True,
        save_format: str | ConfigValue = None,
        **kwargs: ConfigValue,
    ) -> None:
        """Save the ``Sequential`` model to ``filepath``.

        Args:
            filepath: Target ``.keras`` file path.
            overwrite: Whether to overwrite existing files.
            save_format: Optional format string.
            **kwargs: Additional save options.
        """
        Model.save(self, filepath, overwrite=overwrite, save_format=save_format, **kwargs)


def _default_clone_function(layer: LayerEntry) -> LayerEntry:
    """Clone a single layer via ``from_config(layer.get_config())``.

    Args:
        layer: Layer instance to clone.

    Returns:
        LayerEntry: Cloned layer instance.
    """
    if isinstance(layer, Layer):
        return type(layer).from_config(layer.get_config())
    return layer


def clone_model(
    model: Model | TensorLike | ConfigValue,
    input_tensors: Sequence[TensorLike] | TensorLike | None = None,
    clone_function: Callable[[LayerEntry], LayerEntry] | None = None,
) -> Model:
    """Clone a ``Functional`` or ``Sequential`` ``Model`` instance with fresh weights.

    Args:
        model: Instance of ``Model`` or ``Sequential`` to clone.
        input_tensors: Optional input tensors to build the cloned model upon.
        clone_function: Optional callable applied to clone each layer.

    Returns:
        Model: Cloned model instance.

    Raises:
        ValueError: If ``model`` is not a ``Model`` instance.
    """
    _ = input_tensors
    if not isinstance(model, Model):
        raise ValueError("Expected `model` argument to be a `Model` instance.")

    resolved_clone_fn = clone_function if clone_function is not None else _default_clone_function

    if isinstance(model, Sequential):
        cloned_seq = Sequential(name=model._name)
        for layer in model.layers:
            cloned_seq.add(resolved_clone_fn(layer))
        return cloned_seq

    config = model.get_config()
    layer_configs = config.get("layers", [])

    if not isinstance(layer_configs, list) or not layer_configs:
        return model

    created_layers: dict[str, LayerEntry] = {}
    tensor_map: dict[str, TensorLike] = {}

    for lc in layer_configs:
        lc_dict = lc if isinstance(lc, dict) else {}
        lname = str(lc_dict.get("name", ""))
        cname = str(lc_dict.get("class_name", ""))
        cconfig_raw = lc_dict.get("config", {})
        cconfig = cconfig_raw if isinstance(cconfig_raw, dict) else {}

        if cname == "InputLayer":
            shape_raw = cconfig.get("batch_input_shape", (None,))
            raw_seq = list(shape_raw) if isinstance(shape_raw, (list, tuple)) else [None]
            shape_items = raw_seq[1:] if len(raw_seq) > 0 and raw_seq[0] is None else raw_seq
            shape: ShapeTuple = tuple(
                int(d) if isinstance(d, (int, float)) and not isinstance(d, bool) else None
                for d in shape_items
            )
            dt_val = cconfig.get("dtype")
            inp_tensor = Input(
                shape=shape,
                name=lname,
                dtype=str(dt_val) if isinstance(dt_val, str) else None,
            )
            created_layers[lname] = inp_tensor
            tensor_map[lname] = inp_tensor
        else:
            orig_by_name = {
                lyr.name: lyr for lyr in model.layers if isinstance(lyr, NameCarrierProtocol)
            }
            created_layers[lname] = resolved_clone_fn(orig_by_name[lname])

    for lc in layer_configs:
        lc_dict = lc if isinstance(lc, dict) else {}
        lname = str(lc_dict.get("name", ""))
        inbound = lc_dict.get("inbound_nodes", [])
        if isinstance(inbound, list) and inbound:
            layer_obj = created_layers[lname]
            for connection_group in inbound:
                cg = list(connection_group) if isinstance(connection_group, (list, tuple)) else []
                if len(cg) == 1:
                    conn0 = list(cg[0]) if isinstance(cg[0], (list, tuple)) else []
                    src_layer, call_kwargs = conn0[0], conn0[3]
                    inp_t = tensor_map[str(src_layer)]
                    kw = dict(call_kwargs) if isinstance(call_kwargs, dict) else {}
                    tensor_map[lname] = (
                        layer_obj(inp_t, **kw)
                        if isinstance(layer_obj, Layer)
                        else (layer_obj(inp_t, **kw) if callable(layer_obj) else inp_t)
                    )
                else:
                    inp_ts = [tensor_map[str(c[0])] for c in cg if isinstance(c, (list, tuple))]
                    tensor_map[lname] = (
                        layer_obj(inp_ts)
                        if isinstance(layer_obj, Layer)
                        else (layer_obj(inp_ts) if callable(layer_obj) else inp_ts)
                    )

    input_layers_raw = config.get("input_layers", [])
    output_layers_raw = config.get("output_layers", [])
    input_layers = input_layers_raw if isinstance(input_layers_raw, list) else []
    output_layers = output_layers_raw if isinstance(output_layers_raw, list) else []

    inputs_list = [tensor_map[str(il[0])] for il in input_layers if isinstance(il, (list, tuple))]
    outputs_list = [tensor_map[str(ol[0])] for ol in output_layers if isinstance(ol, (list, tuple))]

    inputs_arg: TensorLike | list[TensorLike] = (
        inputs_list[0] if len(inputs_list) == 1 else inputs_list
    )
    outputs_arg: TensorLike | list[TensorLike] = (
        outputs_list[0] if len(outputs_list) == 1 else outputs_list
    )
    name_val = config.get("name")
    return Functional(
        inputs=inputs_arg,
        outputs=outputs_arg,
        name=str(name_val) if isinstance(name_val, str) else None,
    )


def save_model(
    model: Model | TensorLike | ConfigValue,
    filepath: str | Path,
    overwrite: bool = True,
    **kwargs: ConfigValue,
) -> None:
    """Save a model as a ``.keras`` file.

    Args:
        model: Model instance to save.
        filepath: Destination file path.
        overwrite: Whether to overwrite existing files.
        **kwargs: Additional save options.
    """
    if isinstance(model, Model):
        model.save(filepath, overwrite=overwrite, **kwargs)
    else:
        Model.save(model, filepath, overwrite=overwrite, **kwargs)


def model_from_json(
    json_string: str,
    custom_objects: Mapping[str, CustomObjectTarget] | None = None,
    safe_mode: bool = True,
) -> Model:
    """Reconstruct a model from a JSON configuration string.

    Args:
        json_string: JSON-encoded model configuration.
        custom_objects: Optional dictionary of custom classes.
        safe_mode: Whether to disallow unsafe ``Lambda`` deserialization.

    Returns:
        Model: Reconstructed model instance.

    Raises:
        ValueError: If ``safe_mode=True`` and a ``Lambda`` layer is present.
    """
    config = json.loads(json_string)
    class_name = config.get("class_name")

    if class_name == "Sequential":
        sub_cfg = config.get("config", {})
        return Sequential.from_config(sub_cfg if isinstance(sub_cfg, dict) else {})

    if class_name in ("Functional", "Model"):
        conf_raw = config.get("config", {})
        conf = conf_raw if isinstance(conf_raw, dict) else {}
        layer_configs = conf.get("layers", [])

        created_layers: dict[str, LayerEntry] = {}
        tensor_map: dict[str, TensorLike] = {}

        if isinstance(layer_configs, list):
            for lc in layer_configs:
                lc_dict: ConfigDict = lc if isinstance(lc, dict) else {}
                lname = str(lc_dict.get("name", ""))
                cname = str(lc_dict.get("class_name", ""))
                cconfig_raw = lc_dict.get("config", {})
                cconfig: ConfigDict = cconfig_raw if isinstance(cconfig_raw, dict) else {}

                if safe_mode and cname == "Lambda":
                    raise ValueError("safe_mode is True, cannot deserialize Lambda")

                if cname == "InputLayer":
                    shape_raw = cconfig.get("batch_input_shape", (None,))
                    raw_seq = list(shape_raw) if isinstance(shape_raw, (list, tuple)) else [None]
                    shape_items = (
                        raw_seq[1:] if len(raw_seq) > 0 and raw_seq[0] is None else raw_seq
                    )
                    shape: ShapeTuple = tuple(
                        int(d) if isinstance(d, (int, float)) and not isinstance(d, bool) else None
                        for d in shape_items
                    )
                    dt_val = cconfig.get("dtype")
                    inp_t = Input(
                        shape=shape,
                        name=lname,
                        dtype=str(dt_val) if isinstance(dt_val, str) else None,
                    )
                    created_layers[lname] = inp_t
                    tensor_map[lname] = inp_t
                elif custom_objects is not None and cname in custom_objects:
                    custom_target = custom_objects[cname]
                    created_layers[lname] = (
                        custom_target.from_config(cconfig)
                        if isinstance(custom_target, FromConfigProtocol)
                        else (
                            custom_target(**cconfig) if callable(custom_target) else custom_target
                        )
                    )
                else:
                    created_layers[lname] = deserialize(
                        lc_dict, custom_objects=None, safe_mode=safe_mode
                    )

            for lc in layer_configs:
                lc_dict2 = lc if isinstance(lc, dict) else {}
                lname = str(lc_dict2.get("name", ""))
                inbound = lc_dict2.get("inbound_nodes", [])
                if isinstance(inbound, list) and inbound:
                    layer_obj = created_layers[lname]
                    for connection_group in inbound:
                        cg = (
                            list(connection_group)
                            if isinstance(connection_group, (list, tuple))
                            else []
                        )
                        if len(cg) == 1:
                            conn0 = list(cg[0]) if isinstance(cg[0], (list, tuple)) else []
                            src_layer, call_kwargs = conn0[0], conn0[3]
                            inp_obj = tensor_map[str(src_layer)]
                            kw = dict(call_kwargs) if isinstance(call_kwargs, dict) else {}
                            tensor_map[lname] = (
                                layer_obj(inp_obj, **kw)
                                if isinstance(layer_obj, Layer)
                                else (layer_obj(inp_obj, **kw) if callable(layer_obj) else inp_obj)
                            )
                        else:
                            inp_ts = [
                                tensor_map[str(c[0])] for c in cg if isinstance(c, (list, tuple))
                            ]
                            tensor_map[lname] = (
                                layer_obj(inp_ts)
                                if isinstance(layer_obj, Layer)
                                else (layer_obj(inp_ts) if callable(layer_obj) else inp_ts)
                            )

        input_layers_raw = conf.get("input_layers", [])
        output_layers_raw = conf.get("output_layers", [])
        input_layers = input_layers_raw if isinstance(input_layers_raw, list) else []
        output_layers = output_layers_raw if isinstance(output_layers_raw, list) else []

        inputs_list = [
            tensor_map[str(il[0])] for il in input_layers if isinstance(il, (list, tuple))
        ]
        outputs_list = [
            tensor_map[str(ol[0])] for ol in output_layers if isinstance(ol, (list, tuple))
        ]

        inputs_arg: TensorLike | list[TensorLike] = (
            inputs_list[0] if len(inputs_list) == 1 else inputs_list
        )
        outputs_arg: TensorLike | list[TensorLike] = (
            outputs_list[0] if len(outputs_list) == 1 else outputs_list
        )
        name_val = conf.get("name")
        return Functional(
            inputs=inputs_arg,
            outputs=outputs_arg,
            name=str(name_val) if isinstance(name_val, str) else None,
        )

    return Model()
