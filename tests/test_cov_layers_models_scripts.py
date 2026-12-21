"""Targeted line, branch, and function coverage tests for core layers, models, tree, and scripts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir.schema.ghost import GhostRef
from ml_switcheroo_ir.typeclasses import Err
from ml_switcheroo_ir.types import JsonValue
import pytest
from scripts import (
    check_compliance,
    check_imports,
    generate_semantic_plan,
    lint_typing,
)

from zero_keras import core_layers, layers, models, ops, tree
from zero_keras.core_layers import (
    DTypePolicy,
    Input,
    KerasTensor,
    Layer,
    NestedShapeLike,
    NestedTensorLike,
    Node,
    Variable,
)
from zero_keras.layers import preprocessing, rnn
from zero_keras.models import Functional, Sequential
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ConfigValue,
    LossesCarrierProtocol,
    TensorLike,
)

NL = chr(10)

if TYPE_CHECKING:

    class _WeightStubBase(Variable):
        """Static ``Variable`` stub base providing a parameterless initializer."""

        def __init__(self) -> None:
            """Initialize static variable stub base."""
            super().__init__("zeros")

else:

    class _WeightStubBase:
        """Runtime base class for custom non-Variable weight protocol stubs."""


class _StandaloneLossCarrier:
    """Helper satisfying ``LossesCarrierProtocol`` without subclassing ``Layer``."""

    @property
    def losses(self) -> list[TensorLike]:
        """Return a single scalar activity loss tensor.

        Returns:
            list[TensorLike]: List containing one scalar eager tensor.
        """
        return [as_eager_tensor(0.5)]


class _UnderlyingOnlyWeight(_WeightStubBase):
    """Weight stub exposing ``_tensor`` without ``shape`` or ``dtype`` attributes."""

    @property
    def _tensor(self) -> Tensor:
        """Return a concrete two-element compiler ``Tensor``.

        Returns:
            Tensor: Concrete two-element float tensor.
        """
        return as_eager_tensor([3.0, 4.0])


class _PlainWeightStub(_WeightStubBase):
    """Read-only weight stub without ``assign``, ``data``, or ``__setitem__``."""


class _FloatWeightStub(_WeightStubBase):
    """Scalar float weight stub without ``numpy()`` or ``data`` attributes."""

    def __float__(self) -> float:
        """Return a scalar float value for safetensors fallback serialization.

        Returns:
            float: Constant float value ``2.5``.
        """
        return 2.5


class _SliceableBatchStub:
    """Container implementing ``__getitem__(slice)`` without sequence or shape protocols."""

    def __getitem__(self, key: slice) -> TensorLike:
        """Return an eager tensor slice for ``key``.

        Args:
            key: Slice object selecting batch indices.

        Returns:
            TensorLike: Single-element eager tensor slice.
        """
        _ = key
        return as_eager_tensor([9.0])


class _ToListCarrier:
    """Array-like stub implementing ``tolist()`` for ``_HasToListProtocol``."""

    def tolist(self) -> OpValue:
        """Return nested Python list tokens.

        Returns:
            OpValue: List of string and integer tokens.
        """
        return ["alpha", 42]


class _FailingEnvelopeCodec:
    """Stub codec returning ``Err`` from ``decode`` to exercise Pydantic fallback."""

    def decode(self, raw_data: JsonValue) -> Err[str]:
        """Return an ``Err`` result regardless of ``raw_data``.

        Args:
            raw_data: Raw JSON snapshot payload.

        Returns:
            Err[str]: Synthetic codec failure result.
        """
        _ = raw_data
        return Err("codec_fallback")


class _TrackedContainerLayer(Layer):
    """Custom layer exercising tracked attribute clearing and nested ``losses`` collection."""

    child: Layer | None
    loss_map: dict[str, Layer | LossesCarrierProtocol | ConfigValue]
    loss_seq: list[Layer | LossesCarrierProtocol | ConfigValue]

    def __init__(self) -> None:
        """Initialize ``_TrackedContainerLayer`` with tracked dict and list containers."""
        super().__init__()
        sub = Layer()
        sub.add_loss(as_eager_tensor(0.25))
        carrier = _StandaloneLossCarrier()
        self.child = sub
        self.loss_map = {
            "layer": sub,
            "carrier": carrier,
            "plain": 7,
        }
        self.loss_seq = [
            sub,
            carrier,
            9,
        ]


class _SymbolicTrackedListLayer(Layer):
    """Custom layer combining a symbolic weight with a non-``KerasTensor`` tracked list."""

    extra_items: list[int]
    w: TensorLike | None

    def __init__(self) -> None:
        """Initialize ``_SymbolicTrackedListLayer`` with a tracked list attribute."""
        super().__init__()
        self.extra_items = [1, 2]
        self.w = None

    def build(self, input_shape: NestedShapeLike) -> None:
        """Create a weight variable during symbolic or eager build.

        Args:
            input_shape: Input tensor shape tuple.
        """
        _ = input_shape
        self.w = self.add_weight(shape=(2,), initializer="zeros")
        self.built = True


class _DictOutputLayer(Layer):
    """Custom layer returning either a ``_TensorDict`` mapping or an eager ``Tensor``."""

    return_mapping: bool

    def __init__(self, return_mapping: bool = True) -> None:
        """Initialize ``_DictOutputLayer``.

        Args:
            return_mapping: Whether ``call`` returns a named mapping or a flat tensor.
        """
        super().__init__()
        self.return_mapping = return_mapping

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Compute forward output from ``inputs``.

        Args:
            inputs: Input tensor or mapping of named tensors.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Named tensor dictionary or eager tensor.
        """
        _ = args, kwargs
        base = (
            as_eager_tensor(inputs["x"])
            if isinstance(inputs, Mapping) and "x" in inputs
            else as_eager_tensor([[1.0, 2.0]])
        )
        if self.return_mapping:
            return models._TensorDict({"y": base})
        return base


def test_core_layers_remaining_lines_and_branches() -> None:
    """Cover remaining ``core_layers.py`` build, dtype, tracked losses, weight, and registry branches."""
    layer_cfg = Layer()
    layer_cfg.build_from_config({"input_shape": 4})
    assert layer_cfg.built is True

    layer_seq = Layer()
    layer_seq.build_from_config({"input_shape": [2, 3]})
    assert layer_seq.built is True

    layer_none = Layer()
    layer_none.build_from_config({"input_shape": None})
    assert layer_none.built is True

    policy = DTypePolicy("float16")
    layer_pol = Layer(dtype=policy)
    assert layer_pol.compute_dtype == "float16"
    assert layer_pol.dtype == "float16"

    layer_str = Layer(dtype="float32")
    assert layer_str.dtype == "float32"

    tracked = _TrackedContainerLayer()
    child_key = "child"
    assert tracked._tracked_attrs.get(child_key) is not None
    tracked.child = None
    assert tracked._tracked_attrs.get(child_key) is None
    collected_losses = tracked.losses
    assert len(collected_losses) == 4

    eager_w = tracked.add_weight(shape=(2,), initializer=as_eager_tensor([1.0, 2.0]))
    assert eager_w.shape == (2,)
    callable_w = tracked.add_weight(
        shape=(2,),
        initializer=lambda s, dt: as_eager_tensor([float(len(s)), float(len(dt))]),
    )
    assert callable_w.shape == (2,)

    sym_layer = _SymbolicTrackedListLayer()
    sym_in = Input(shape=(2,))
    _ = sym_layer(sym_in)
    assert sym_layer._symbolic_built is True
    materialized = sym_layer.get_weights()
    assert len(materialized) == 1

    var_layer = Layer()
    var_w = Variable([1.0, 2.0], shape=(2,), dtype="float32")
    var_layer._weights.append(var_w)
    var_layer.set_weights([_UnderlyingOnlyWeight()])
    assert var_w.shape == (2,)

    kt_layer = Layer()
    kt_w = KerasTensor(shape=(2,))
    kt_layer._weights.append(kt_w)
    kt_layer.set_weights([[5.0, 6.0]])
    assert kt_w.data is not None

    plain_layer = Layer()
    plain_layer._weights.append(_PlainWeightStub())
    plain_layer.set_weights([[7.0, 8.0]])
    assert isinstance(plain_layer._weights[0], Tensor)

    with pytest.raises(ValueError, match="Unknown class"):
        core_layers.deserialize({"class_name": "UnknownLayerXYZ", "config": {}})

    assert core_layers.get("Functional") is Functional
    assert core_layers.get("L1") is not None
    assert core_layers.get("Mean") is not None
    assert core_layers.get("CategoricalFocalCrossentropy") is not None
    assert core_layers.get("Zeros") is not None
    assert core_layers.get("Adam") is not None


def test_models_remaining_lines_and_branches(tmp_path: Path) -> None:
    """Cover ``_to_tensor_like``, safetensors fallback, and ``Functional`` mapping nodes in ``models.py``.

    Args:
        tmp_path: Temporary directory path fixture for saving model archives.
    """
    fallback_zero = models._to_tensor_like(None)
    assert isinstance(fallback_zero, Tensor)

    sliced_val = models._to_tensor_like(_SliceableBatchStub())
    assert isinstance(sliced_val, Tensor)

    seq = Sequential()
    stub_holder = Layer()
    stub_holder._weights.append(_FloatWeightStub())
    seq.add(stub_holder)
    archive_path = tmp_path / "float_stub_model.keras"
    seq.save(archive_path)
    assert archive_path.is_file()

    x_in = Input(shape=(2,), name="x_in")
    y_out = KerasTensor(shape=(None, 2), name="y_out")
    y_absent = KerasTensor(shape=(None, 2), name="y_absent")
    dict_layer = _DictOutputLayer(return_mapping=True)

    in_cfg = models._TensorDict({"x": x_in})
    out_cfg = models._TensorDict(
        {
            "y": y_out,
            "literal": as_eager_tensor(0.0),
            "absent": y_absent,
        }
    )
    node_map = Node(operation=dict_layer, call_args=in_cfg, outputs=out_cfg)
    y_out._keras_history = node_map

    func_map = Functional(inputs={"x": x_in}, outputs={"y": y_out})
    res_map = func_map({"x": as_eager_tensor([[3.0, 4.0]])})
    assert isinstance(res_map, Mapping)
    assert "y" in res_map

    dict_layer.return_mapping = False
    res_non_map = func_map({"x": as_eager_tensor([[3.0, 4.0]])})
    assert isinstance(res_non_map, Mapping)

    y_empty = KerasTensor(shape=(None, 2), name="y_empty")
    empty_in = models._TensorDict({})
    empty_out = models._TensorDict({})
    node_empty = Node(operation=dict_layer, call_args=empty_in, outputs=empty_out)
    y_empty._keras_history = node_empty
    func_empty = Functional(inputs=x_in, outputs=y_empty)
    res_empty = func_empty(as_eager_tensor([[1.0, 2.0]]))
    assert res_empty is not None

    y_scalar_node = KerasTensor(shape=(None, 2), name="y_scalar_node")
    node_single = Node(operation=dict_layer, call_args=x_in, outputs=y_scalar_node)
    y_scalar_node._keras_history = node_single
    func_single = Functional(inputs=x_in, outputs=y_scalar_node)
    res_single = func_single(as_eager_tensor([[1.0, 2.0]]))
    assert res_single is not None


def test_preprocessing_and_rnn_and_tree_remaining() -> None:
    """Cover ``_BatchDict``, ``_collect_vocab_tokens``, ``Bidirectional``, and ``tree`` branches."""
    batch_with_img = preprocessing._BatchDict({"images": ops.ones((2, 4, 4, 3), dtype="float32")})
    assert batch_with_img.shape == (2, 4, 4, 3)
    assert "float32" in batch_with_img.dtype

    batch_empty = preprocessing._BatchDict({})
    assert batch_empty.shape == ()
    assert batch_empty.dtype == "float32"

    max_boxes = layers.MaxNumBoundingBoxes(max_number=4)
    unbatched_boxes = max_boxes(ops.ones((2, 4), dtype="float32"))
    assert ops.shape(unbatched_boxes) == (2, 4)

    tokens: list[str | int] = []
    preprocessing._collect_vocab_tokens(_ToListCarrier(), tokens)
    preprocessing._collect_vocab_tokens(as_eager_tensor([11, 12]), tokens)
    preprocessing._collect_vocab_tokens(b"byte_tok", tokens)
    preprocessing._collect_vocab_tokens(3.5, tokens)
    preprocessing._collect_vocab_tokens(True, tokens)
    preprocessing._collect_vocab_tokens(None, tokens)
    assert "alpha" in tokens
    assert 42 in tokens
    assert 11 in tokens
    assert "byte_tok" in tokens
    assert "3.5" in tokens
    assert "True" in tokens

    cloned_cell = rnn._invoke_cell_factory(layers.SimpleRNNCell, (4,), {})
    assert isinstance(cloned_cell, layers.SimpleRNNCell)

    bi_rnn_unit_cell = layers.Bidirectional(layers.RNN(layers.SimpleRNNCell(4)))
    out_unit_cell = bi_rnn_unit_cell(ops.ones((2, 3, 4), dtype="float32"))
    assert ops.shape(out_unit_cell) == (2, 8)

    stacked = layers.StackedRNNCells([layers.SimpleRNNCell(4), layers.SimpleRNNCell(4)])
    rnn_stacked = layers.RNN(stacked)
    with pytest.raises(TypeError):
        layers.Bidirectional(rnn_stacked)

    bi_fallback = layers.Bidirectional(layers.SimpleRNN(4))
    bi_fallback.merge_mode = "custom_fallback"
    out_fallback = bi_fallback(ops.ones((2, 3, 4), dtype="float32"))
    assert ops.shape(out_fallback) == (2, 4)

    bi_none_mode = layers.Bidirectional(
        layers.SimpleRNN(4, return_state=False),
        merge_mode=None,
    )
    out_none_mode = bi_none_mode(ops.ones((2, 3, 4), dtype="float32"))
    assert isinstance(out_none_mode, list)
    assert len(out_none_mode) == 2

    mapped_dict = tree.map_structure(lambda a, b: a, {"k": 1}, {"k": 2})
    assert mapped_dict == {"k": 1}
    mapped_seq = tree.map_structure(lambda a, b: b, [1, 2], (3, 4))
    assert mapped_seq == [3, 4]

    shape_dict = tree.map_shape_structure(lambda *xs: xs[0], {"a": (2, 3)}, 99)
    assert shape_dict == {"a": (2, 3)}
    shape_list = tree.map_shape_structure(lambda *xs: xs[0], [(2, 3)], 99)
    assert shape_list == [(2, 3)]


def test_scripts_remaining_lines_and_branches(tmp_path: Path) -> None:
    """Cover remaining branches in ``check_compliance``, ``check_imports``, ``generate_semantic_plan``, and ``lint_typing``.

    Args:
        tmp_path: Temporary directory path fixture for synthetic files and snapshots.
    """
    existing_snap = tmp_path / "cached_keras.json"
    existing_snap.write_text("{}", encoding="utf-8")
    assert check_compliance._resolve_default_snapshot_path(existing_snap) == existing_snap

    missing_snap = tmp_path / "missing_keras.json"
    with mock.patch(
        "scripts.check_compliance._resolve_pkg_snapshot_path",
        return_value=Err("not_installed"),
    ):
        assert check_compliance._resolve_default_snapshot_path(missing_snap) == missing_snap
        default_home_snap = check_compliance._resolve_default_snapshot_path(None)
        assert default_home_snap.name == "keras_v3.16.0.json"

    ref_fn = GhostRef(name="const_val", api_path="keras.const_val", kind="function", params=[])
    non_callable_violations = check_compliance.verify_endpoint_contract(ref_fn, 123)
    assert non_callable_violations == ["keras.const_val: resolved symbol is not callable"]

    raw_envelope: JsonValue = {
        "schema_version": "2.0.0",
        "target": "keras",
        "version": "3.16.0",
        "categories": {},
    }
    with mock.patch(
        "scripts.check_compliance.SNAPSHOT_ENVELOPE_JSON_CODEC",
        new=_FailingEnvelopeCodec(),
    ):
        env = check_compliance._decode_snapshot_envelope(raw_envelope)
        assert env.version == "3.16.0"

    assert (
        check_imports.is_allowed_package("ml_ecosystem_snapshots", Path("scripts/tool.py")) is True
    )
    assert check_imports.is_allowed_package("cdd", Path("tests/test_sample.py")) is True
    assert check_imports.is_allowed_package("cdd", Path("src/zero_keras/sample.py")) is False

    with (
        mock.patch(
            "scripts.generate_semantic_plan._resolve_pkg_snapshot_path",
            return_value=Err("no_pkg_wheel"),
        ),
        mock.patch.object(Path, "home", return_value=tmp_path),
        pytest.raises(FileNotFoundError, match="Keras snapshot not found"),
    ):
        generate_semantic_plan.resolve_snapshot_path(missing_snap)

    lint_target = tmp_path / "bad_operator_and_dunders.py"
    bad_src_lines: list[str] = [
        '"""Synthetic lint target."""',
        "import operator",
        "from operator import add, attrgetter",
        "",
        "def bad_fn(x: int) -> int:",
        '    """Run synthetic bad expressions.',
        "",
        "    Args:",
        "        x: Input integer.",
        "",
        "    Returns:",
        "        int: Unchanged integer.",
        '    """',
        '    _ = operator.attrgetter("real")',
        "    _ = attrgetter('imag')",
        "    _ = add(x, 1)",
        "    return x",
    ]
    for idx in range(52):
        bad_src_lines.append(f"def missing_ann_{idx}(v):")
        bad_src_lines.append("    return v")
    lint_target.write_text(NL.join(bad_src_lines), encoding="utf-8")

    violations = lint_typing.check_file_typing(lint_target, strict_no_getattr=True)
    assert any("Disallowed import of 'operator.attrgetter'" in v for v in violations)
    assert any("Disallowed access to 'operator.attrgetter'" in v for v in violations)
    assert lint_typing.main([str(lint_target)]) == 1
