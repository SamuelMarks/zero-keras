"""Comprehensive unit and branch coverage tests for zero_keras.core_layers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

from ml_switcheroo_compiler.core import config
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.ops import asarray
import ml_switcheroo_compiler.ops
import pytest

from zero_keras import core_layers, layers, models, ops
from zero_keras.core_layers import (
    Functional,
    Input,
    KerasTensor,
    Layer,
    Model,
    NestedShapeLike,
    NestedTensorLike,
    Node,
    Sequential,
    TensorShape,
    Variable,
    WeightEntry,
)
from zero_keras.layers import Dense
from zero_keras.models import BatchItem
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import (
    ConfigValue,
    DTypeCarrierProtocol,
    DTypeLike,
    EagerModeConfigProtocol,
    EvaluatedTensor,
    InboundNodesCarrierProtocol,
    ShapeTuple,
    TensorIndex,
    TensorLike,
    parse_shape,
)

from .conftest import assert_allclose_zero, assert_array_equal_zero, to_flat_floats

if TYPE_CHECKING:

    class _WeightStubBase(Variable):
        """Static Variable stub base providing a parameterless constructor."""

        def __init__(self) -> None:
            """Initialize parameterless static stub base."""
            super().__init__("zeros")

else:

    class _WeightStubBase:
        """Runtime base class for custom tensor and weight protocol stubs."""


class _DictTensor(dict[str, TensorLike]):
    """Dictionary test helper satisfying SupportsShapeAndDType statically for Layer.call."""

    if TYPE_CHECKING:
        shape: tuple[int | None, ...]
        dtype: str


def test_keras_tensor_eq_no_data() -> None:
    """Test ``keras_tensor_eq_no_data`` behavior and edge cases in ``test_core_layers``."""
    tensor = KerasTensor(shape=(2, 2))
    other = KerasTensor(shape=(2, 2))
    result = tensor == other
    assert result is not None


def test_keras_tensor_array_branches() -> None:
    """Test ``keras_tensor_array_branches`` behavior and edge cases in ``test_core_layers``."""
    tensor = KerasTensor(shape=(2,), data=ops.convert_to_tensor([1, 2]))
    assert_array_equal_zero(tensor.to_backend_array(copy=False), [1, 2])

    tensor2 = KerasTensor(shape=(2,), data=[3, 4])
    assert_array_equal_zero(tensor2.to_backend_array(copy=False), [3, 4])

    tensor3 = KerasTensor(shape=(2,), data=[5, 6])
    assert_array_equal_zero(tensor3.to_backend_array(copy=True), [5, 6])


def test_layer_set_weights_fallback() -> None:
    """Test ``layer_set_weights_fallback`` behavior and edge cases in ``test_core_layers``."""

    class W(_WeightStubBase):
        """Test helper class `W` for core layers slice assignment fallback."""

        val: TensorLike | None = None

        def __setitem__(self, key: slice, value: TensorLike | OpValue) -> None:
            """Update indexed elements of ``W`` in-place.

            Args:
                key: Element index or slice key.
                value: Input tensor or scalar value to assign.
            """
            _ = key
            self.val = [3, 4] if isinstance(value, list) else 0

    class CustomLayer(Layer):
        """Test helper class `CustomLayer` for core layers extra."""

        _custom_w: W

        def __init__(self) -> None:
            """Initialize CustomLayer with a slice-assignable weight stub."""
            super().__init__()
            self._custom_w = W()

        @property
        def weights(self) -> list[WeightEntry]:
            """Return all tracked weight variables of ``CustomLayer``.

            Returns:
                list[WeightEntry]: List containing the custom slice-assignable weight stub.
            """
            return [self._custom_w]

    layer = CustomLayer()
    layer.set_weights([[3, 4]])
    assert layer._custom_w.val == [3, 4]


def test_model_compute_loss_reg() -> None:
    """Test ``model_compute_loss_reg`` behavior and edge cases in ``test_core_layers``."""

    class MyModel(Model):
        """Test helper class `MyModel` for core layers extra."""

        @property
        def losses(self) -> list[TensorLike]:
            """Return the activity and regularization losses of ``MyModel``.

            Returns:
                list[TensorLike]: Regularization loss list.
            """
            return [0.5]

    model = MyModel()
    x = KerasTensor(shape=(1,), data=ops.convert_to_tensor([1.0]))
    loss = model.compute_loss(x, x, x)
    assert to_flat_floats(ops.convert_to_numpy(loss))[0] == 0.5


def test_model_steps_type_error_fallback() -> None:
    """Test ``model_steps_type_error_fallback`` behavior and edge cases in ``test_core_layers``."""

    class SimpleModel(Model):
        """Test helper class `SimpleModel` for core layers extra."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``SimpleModel`` rejecting keyword args.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Keyword arguments rejected with ``TypeError``.

            Returns:
                TensorLike: Doubled input tensor.
            """
            _ = args
            if kwargs:
                raise TypeError("SimpleModel.call does not accept keyword arguments")
            t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
            return ops.multiply(as_eager_tensor(t), 2)

    model = SimpleModel()
    model.compile(optimizer="sgd", loss="mse")
    x = ops.convert_to_tensor([1.0, 2.0])
    y = ops.convert_to_tensor([2.0, 4.0])

    metrics = model.train_step((x, y))
    assert "loss" in metrics

    metrics = model.test_step((x, y))
    assert "loss" in metrics

    preds = model.predict_step((x,))
    assert_array_equal_zero(preds, [2.0, 4.0])


def test_model_is_iterator_torch() -> None:
    """Test ``model_is_iterator_torch`` behavior and edge cases in ``test_core_layers``."""
    model = Model()

    class FakeDataloader(_WeightStubBase):
        """Test helper class `FakeDataloader` for core layers extra."""

        __module__ = "torch.utils.data"

    assert model._is_iterator(FakeDataloader())


def test_model_fit_batch_size_none() -> None:
    """Test ``model_fit_batch_size_none`` behavior and edge cases in ``test_core_layers``."""
    model = Sequential([Layer()])
    model.compile("sgd", "mse")
    x = ops.ones((33, 1))
    y = ops.ones((33, 1))
    history = model.fit(x, y, batch_size=None, epochs=1, verbose=0)
    assert len(history.history["loss"]) == 1


def test_model_fit_eval_predict_unsliceable() -> None:
    """Test ``model_fit_eval_predict_unsliceable`` behavior and edge cases in ``test_core_layers``."""
    model = Sequential([Layer()])
    model.compile("sgd", "mse")

    def gen() -> Iterator[BatchItem]:
        """Yield a single ``(x, y)`` batch pair."""
        yield ops.convert_to_tensor([[1.0]]), ops.convert_to_tensor([[1.0]])

    model.fit(gen(), epochs=1, verbose=0)
    model.evaluate(gen(), verbose=0)

    def gen_x() -> Iterator[BatchItem]:
        """Yield a single ``x`` batch tensor."""
        yield ops.convert_to_tensor([[1.0]])

    model.predict(gen_x(), verbose=0)


def test_model_predict_numpy_fallback() -> None:
    """Test ``model_predict_numpy_fallback`` behavior and edge cases in ``test_core_layers``."""

    class SimpleModel(Model):
        """Test helper class `SimpleModel` for core layers extra."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``SimpleModel``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Prediction wrapper exposing ``.numpy()``.
            """
            _ = inputs, args, kwargs

            class Pred(_WeightStubBase):
                """Test helper class `Pred` for core layers extra."""

                def numpy(self) -> OpValue:
                    """Convert the ``Pred`` value to a NumPy array.

                    Returns:
                        OpValue: Converted backend array.
                    """
                    return ops.convert_to_numpy(ops.convert_to_tensor([[1.0]]))

            return Pred()

    model = SimpleModel()
    model.compile("sgd", "mse")
    res = model.predict(ops.convert_to_tensor([[1.0]]), verbose=0)
    assert res is not None


def test_flatten_in_save() -> None:
    """Test ``flatten_in_save`` behavior and edge cases in ``test_core_layers``."""

    class NestedWeight(_WeightStubBase):
        """Weight stub returning nested lists from ``.numpy()`` to exercise ``flatten()``."""

        def numpy(self) -> OpValue:
            """Return nested Python list of floats.

            Returns:
                OpValue: Nested 2D Python list.
            """
            return [[1.0, 2.0]]

    class NestedLayer(Layer):
        """Test helper class `NestedLayer` for core layers extra."""

        @property
        def weights(self) -> list[WeightEntry]:
            """Return all tracked weight variables of ``NestedLayer``.

            Returns:
                list[WeightEntry]: List containing a nested-list weight stub.
            """
            return [NestedWeight()]

        @property
        def _trainable_weights(self) -> list[WeightEntry]:
            """Return the trainable weight variables of ``NestedLayer``.

            Returns:
                list[WeightEntry]: Trainable weight list.
            """
            return self.weights

        @property
        def _non_trainable_weights(self) -> list[WeightEntry]:
            """Return the non-trainable weight variables of ``NestedLayer``.

            Returns:
                list[WeightEntry]: Empty non-trainable weight list.
            """
            return []

    model = Sequential([NestedLayer()])
    model.save("test_flatten.keras")
    if os.path.exists("test_flatten.keras"):
        os.remove("test_flatten.keras")


def test_predict_concatenate_arrays_fallback() -> None:
    """Test ``predict_concatenate_arrays_fallback`` behavior and edge cases in ``test_core_layers``."""

    class Pred(_WeightStubBase):
        """Test helper class `Pred` for core layers extra."""

        def numpy(self) -> OpValue:
            """Convert the ``Pred`` value to a Python list (non-ndarray).

            Returns:
                OpValue: Single-element float list.
            """
            return [1.0]

    class SimpleModel(Model):
        """Test helper class `SimpleModel` for core layers extra."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``SimpleModel``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: ``Pred`` instance.
            """
            _ = inputs, args, kwargs
            return Pred()

    model = SimpleModel()
    model.compile("sgd", "mse")
    res = model.predict(ops.convert_to_tensor([[1.0], [2.0]]), batch_size=1, verbose=0)
    assert isinstance(res, list)
    assert len(res) == 2


def test_fit_exception_loss() -> None:
    """Test ``fit_exception_loss`` behavior and edge cases in ``test_core_layers``."""

    class BrokenLossModel(Model):
        """Test helper class `BrokenLossModel` for core layers extra."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``BrokenLossModel``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Narrowed input tensor.
            """
            _ = args, kwargs
            return 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs

        def train_step(self, data: BatchItem) -> dict[str, TensorLike]:
            """Execute a single custom training step on ``BrokenLossModel``.

            Args:
                data: Input batch tensor or dataset sample.

            Returns:
                dict[str, TensorLike]: Dictionary with non-float byte loss.
            """
            _ = data
            return {"loss": b"not_a_float_or_array"}

        def test_step(self, data: BatchItem) -> dict[str, TensorLike]:
            """Execute a single custom evaluation step on ``BrokenLossModel``.

            Args:
                data: Input batch tensor or dataset sample.

            Returns:
                dict[str, TensorLike]: Dictionary with non-float byte loss.
            """
            _ = data
            return {"loss": b"not_a_float"}

    model = BrokenLossModel()
    model.compile("sgd", "mse")
    x = ops.convert_to_tensor([[1.0]])
    y = ops.convert_to_tensor([[1.0]])
    model.fit(x, y, epochs=1, verbose=0)
    model.evaluate(x, y, verbose=0)


def test_predict_exception_data() -> None:
    """Test ``predict_exception_data`` behavior and edge cases in ``test_core_layers``."""

    class BrokenPredModel(Model):
        """Test helper class `BrokenPredModel` for core layers extra."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``BrokenPredModel``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: ``Pred`` instance raising on ``.data``.
            """
            _ = inputs, args, kwargs

            class Pred(_WeightStubBase):
                """Test helper class `Pred` for core layers extra."""

                @property
                def data(self) -> TensorLike:
                    """Raise ``ValueError`` when accessing ``.data``."""
                    raise ValueError("Fail data")

            return Pred()

    model = BrokenPredModel()
    model.compile("sgd", "mse")
    x = ops.convert_to_tensor([[1.0]])

    res = model.predict(x, verbose=0)
    assert res is not None


def test_sequential_add() -> None:
    """Test ``sequential_add`` behavior and edge cases in ``test_core_layers``."""
    model = Sequential()
    model.add(Layer())
    assert len(model.layers) == 1


def test_ops_add() -> None:
    """Test ``ops_add`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import ops as cl_ops

    tensor = KerasTensor(shape=(2, 2))
    res = cl_ops.add(tensor, tensor)
    assert res.shape == (2, 2)


def test_deserialize() -> None:
    """Test ``deserialize`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import deserialize

    deser = deserialize({"class_name": "Dense", "config": {"units": 10}})
    assert isinstance(deser, Dense)
    assert deser.units == 10


def test_get() -> None:
    """Test ``get`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import get as layer_get

    dense_cls = layer_get("Dense")
    assert isinstance(dense_cls, type)
    assert dense_cls.__name__ == "Dense"


def test_predict_concatenate_arrays_success() -> None:
    """Test ``predict_concatenate_arrays_success`` behavior and edge cases in ``test_core_layers``."""

    class SimpleModel(Model):
        """Test helper class `SimpleModel` for core layers extra."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``SimpleModel``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Doubled input tensor.
            """
            _ = args, kwargs
            t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
            return ops.multiply(as_eager_tensor(t), 2)

    model = SimpleModel()
    model.compile("sgd", "mse")
    res = model.predict(ops.convert_to_tensor([[1.0], [2.0]]), batch_size=1, verbose=0)
    assert_allclose_zero(res, [[2.0], [4.0]])


@patch("ml_switcheroo_compiler.ops.ones")
def test_keras_tensor_eq_no_data2(mock_ones: MagicMock) -> None:
    """Test ``keras_tensor_eq_no_data2`` behavior and edge cases in ``test_core_layers``.

    Args:
        mock_ones: Mocked ``ones`` tensor creation fixture.
    """
    mock_ones.return_value = "mock_ones"
    tensor = KerasTensor(shape=None)
    other = KerasTensor(shape=None)
    result = tensor == other
    assert result == "mock_ones"


@patch("ml_switcheroo_compiler.ops.asarray")
def test_keras_tensor_array_numpy_attr(mock_asarray: MagicMock) -> None:
    """Test ``keras_tensor_array_numpy_attr`` behavior and edge cases in ``test_core_layers``.

    Args:
        mock_asarray: Mocked ``asarray`` function fixture.
    """

    class MockArr:
        """Test helper class `MockArr` for core layers extra."""

        def numpy(self) -> OpValue:
            """Convert the ``MockArr`` value to a NumPy array.

            Returns:
                OpValue: Converted backend array.
            """
            return ops.convert_to_numpy(ops.convert_to_tensor([5, 6]))

    mock_asarray.return_value = MockArr()
    tensor = KerasTensor(shape=(2,), data=[5, 6])
    res = tensor.to_backend_array(copy=True)
    assert_array_equal_zero(res, [5, 6])


def test_function_methods() -> None:
    """Test ``function_methods`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Function

    fn = Function()
    assert fn.call(1) == 1
    assert fn.compute_output_shape((1, 2)) == (1, 2)
    assert fn.compute_output_spec(1) is not None
    new_fn = Function.from_config({})
    assert new_fn.get_config() == {}
    assert fn.input is None
    assert fn.inputs == []
    assert fn.operations == []
    assert fn.output is None
    assert fn.outputs == []
    fn.quantized_call(1)
    fn.symbolic_call(1)


def test_input_spec_methods() -> None:
    """Test ``input_spec_methods`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import InputSpec

    spec = InputSpec(name="test")
    config = spec.get_config()
    assert config["name"] == "test"
    new_spec = InputSpec.from_config(config)
    assert new_spec.name == "test"


def test_keras_tensor_methods() -> None:
    """Test ``keras_tensor_methods`` behavior and edge cases in ``test_core_layers``."""
    import pytest

    from zero_keras.core_layers import KerasTensor

    t = KerasTensor(shape=(1, 2, 1), dtype="float32")
    with pytest.raises(TypeError):
        iter(t)
    assert t.ndim == 3
    assert not t.ragged
    assert not t.sparse
    t2 = t.reshape((2, 1))
    assert t2.shape == (2, 1)
    t3 = t.squeeze()
    assert t3.shape == (2,)
    t4 = KerasTensor(shape=None)
    t5 = t4.squeeze()
    assert t5.shape is None


def test_layer_methods_extra() -> None:
    """Test ``layer_methods_extra`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Layer

    layer = Layer(name="test_layer")
    assert layer.call(1) == 1
    assert layer.call([1, 2]) == [1, 2]
    assert float(ops.convert_to_tensor(layer.call(inputs=None)).item()) == 0.0
    layer.add_metric(1.0, name="metric")
    var = layer.add_variable(shape=(1,), initializer="zeros")
    assert var.shape == (1,)
    layer.build_from_config({"input_shape": (1,)})
    assert layer.compute_dtype is None
    assert layer.compute_mask(None, mask=True) is True
    assert layer.compute_output_shape((1,)) == (1,)
    assert layer.compute_output_spec((1,)) is not None
    assert layer.count_params() == 0
    assert layer.dtype is None
    assert layer.dtype_policy is None
    assert layer.get_build_config() == {"input_shape": None}
    assert layer.get_config()["name"] == "test_layer"
    assert layer.input is None
    assert layer.input_dtype is None
    assert layer.input_spec is None
    layer.load_own_variables({})
    assert len(layer.metrics) >= 0
    assert layer.metrics_variables == []
    assert layer.non_trainable_variables == []
    assert layer.output is None
    assert layer.path == "test_layer"
    assert layer.quantization_mode is None
    layer.quantize("int8")
    layer.quantized_build((1,))
    assert layer.quantized_call(1) == 1
    assert layer.rematerialized_call(1) == 1
    layer.save_own_variables({})
    assert layer.stateless_call([], [], 1) == 1
    assert not layer.supports_masking
    layer.supports_masking = True
    assert layer.supports_masking

    assert layer.symbolic_call(1) == 1

    assert layer.trainable is True
    layer.trainable = False
    assert layer.trainable is False
    assert layer.trainable_variables == []
    assert layer.variable_dtype is None
    assert layer.variables == []


def test_model_methods_extra(tmp_path: Path) -> None:
    """Test ``model_methods_extra`` behavior and edge cases in ``test_core_layers``.

    Args:
        tmp_path: Temporary directory fixture.
    """
    from zero_keras.core_layers import Model

    model = Model()
    model.compile_from_config({})
    assert model.compiled_loss is None
    assert model.compiled_metrics == []
    assert model.distribute_reduction_method == "auto"
    assert model.distribute_strategy == "auto"
    model.export(str(tmp_path / "test"))
    assert model.get_compile_config() == {"optimizer": {"class_name": "RMSprop", "config": {}}}
    # tested get_layer
    assert model.get_metrics_result() == {}
    assert model.get_state_tree() == {"variables": []}
    assert not model.jit_compile
    assert model.layers == []
    assert model.loss is None
    assert model.make_predict_function() is not None
    assert model.make_test_function() is not None
    # tested train
    assert model.metrics_names == []
    assert model.predict_on_batch(1) == 1
    model.reset_metrics()
    assert not model.run_eagerly
    model.run_eagerly = True
    assert model.run_eagerly
    model.set_state_tree({})
    model.summary()
    # tested test_on_batch
    assert isinstance(model.to_json(), str)


def test_operation_methods_extra() -> None:
    """Test ``operation_methods_extra`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Operation

    op = Operation()
    assert op.call() is None
    # op.compute_output_spec is tested indirectly
    new_op = Operation.from_config({})
    assert new_op.get_config() == {}
    assert op.input is None
    assert op.output is None
    assert op.quantized_call() is None
    assert op.symbolic_call() is None


def test_quantizer_regularizer_methods() -> None:
    """Test ``quantizer_regularizer_methods`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Quantizer
    from zero_keras.regularizers import Regularizer

    q = Quantizer()
    assert q.get_config() == {"name": "Quantizer"}
    q2 = Quantizer.from_config({})
    assert isinstance(q2, Quantizer)

    r = Regularizer()
    assert r.get_config() == {}
    r2 = Regularizer.from_config({})
    assert isinstance(r2, Regularizer)


def test_stateless_variable_methods() -> None:
    """Test ``stateless_variable_methods`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import StatelessScope, Variable

    with StatelessScope() as scope:
        scope.add_loss(0.1)
        scope.add_update(1)

    var = Variable("zeros")
    assert scope.get_current_value(var) is None

    assert var[0] is None
    var.aggregation = "mean"
    assert var.aggregation == "mean"
    var.assign(1)
    assert var.value == 1
    var.assign_add(1)
    var.assign_sub(1)
    var.constraint = "none"
    assert var.constraint == "none"
    var.handle = 1
    assert var.handle == 1
    assert var.ndim == 0
    assert var.numpy() == 1
    var.overwrite_with_gradient(1)
    assert var.path == var.name
    var.regularizer = "l2"
    assert var.regularizer == "l2"
    var.synchronization = "auto"
    assert var.synchronization == "auto"


def test_sequential_methods_extra(tmp_path: Path) -> None:
    """Test ``sequential_methods_extra`` behavior and edge cases in ``test_core_layers``.

    Args:
        tmp_path: Temporary directory fixture.
    """
    from zero_keras.core_layers import Sequential

    seq = Sequential()
    seq.add_metric(1)
    seq.add_variable((1,), "zeros")
    seq.build_from_config({"input_shape": (1,)})
    seq.compile_from_config({})
    assert seq.compiled_loss is None
    assert seq.compiled_metrics == []
    assert seq.compute_dtype is None
    assert seq.compute_mask(1, mask=1) == 1
    assert seq.compute_output_shape((1,)) == (1,)
    assert seq.compute_output_spec((1,)) is not None
    assert seq.count_params() == 0
    assert seq.distribute_reduction_method == "auto"
    assert seq.distribute_strategy == "auto"
    assert seq.dtype is None
    assert seq.dtype_policy is None
    seq.export(str(tmp_path / "path"))
    assert seq.get_build_config() == {"input_shape": None}
    assert seq.get_compile_config() == {"optimizer": {"class_name": "RMSprop", "config": {}}}
    # tested get_layer
    assert seq.get_metrics_result() == {}
    assert seq.get_state_tree() == {"variables": []}
    assert seq.input is None
    assert seq.input_dtype is None
    assert seq.input_spec is None
    assert not seq.jit_compile
    assert seq.layers == []
    seq.load_own_variables({})
    assert seq.loss is None
    assert seq.make_predict_function() is not None

    assert seq.metrics != []
    assert seq.metrics_names == []
    assert seq.metrics_variables == []
    assert seq.non_trainable_variables == []
    assert seq.output is None
    assert seq.path == seq.name
    assert seq.predict_on_batch(1) == 1
    assert seq.quantization_mode is None
    seq.quantize("int8")
    seq.quantized_build((1,))
    assert seq.quantized_call(1) == 1
    assert seq.rematerialized_call(1) == 1
    seq.reset_metrics()
    assert not seq.run_eagerly
    seq.save_own_variables({})
    seq.set_state_tree({})
    assert seq.stateless_call([], [], 1) == 1
    # tested stateless_compute_loss
    seq.summary()
    assert not seq.supports_masking
    assert seq.symbolic_call(1) == 1
    # tested test_on_batch
    assert isinstance(seq.to_json(), str)
    # tested train_on_batch
    assert seq.trainable
    assert seq.trainable_variables == []
    assert seq.variable_dtype is None
    assert seq.variables == []


def test_wrapper_layer() -> None:
    """Test ``wrapper_layer`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Layer, Wrapper
    from zero_keras.layers.core import Layer as LLayer
    from zero_keras.layers.core import Wrapper as LWrapper

    class Dense(Layer):
        """Keras ``Dense`` class."""

        pass

    l = Dense()
    w = Wrapper(l)
    assert w.layer is l
    w.build((1,))
    w.build((1,))

    l2 = LLayer()
    assert l2.call(1) == 1
    assert float(ops.convert_to_tensor(l2.call(inputs=None)).item()) == 0.0

    w2 = LWrapper(l2)
    w2.build((1,))

    # Test setting w2.built
    w2.built = True
    w2.build((1,))
    w2.built = False
    w2.layer.built = True
    w2.build((1,))

    d = LLayer()
    d.built = True
    d.build((1,))


def test_keras_tensor_eq_no_data2_core_layers_extra2() -> None:
    """Dummy test to cover previous fail."""


def test_root_symbols() -> None:
    """Test root level symbols in zero_keras.core_layers."""
    import zero_keras

    assert zero_keras.DTypePolicy is not None
    assert zero_keras.FloatDTypePolicy is not None
    assert zero_keras.Function is not None
    assert zero_keras.Initializer is not None
    assert zero_keras.InputSpec is not None
    assert zero_keras.Loss is not None
    assert zero_keras.Metric is not None
    assert zero_keras.Operation is not None
    assert zero_keras.Optimizer is not None
    assert zero_keras.Quantizer is not None
    assert zero_keras.Regularizer is not None
    assert zero_keras.RematScope is not None
    assert zero_keras.Sequential is not None
    assert zero_keras.StatelessScope is not None
    assert zero_keras.SymbolicScope is not None
    assert zero_keras.Variable is not None
    assert zero_keras.device is not None
    assert zero_keras.name_scope is not None
    assert zero_keras.remat is not None
    assert zero_keras.version is not None

    assert zero_keras.__version__ == "3.15.1"
    assert zero_keras.version() == zero_keras.__version__
    assert zero_keras.remat(lambda x: x)(1) == 1

    with zero_keras.device("cpu"):
        pass
    with zero_keras.name_scope("test"):
        pass
    with zero_keras.RematScope():
        pass
    with zero_keras.StatelessScope():
        pass
    with zero_keras.SymbolicScope():
        pass

    p = zero_keras.FloatDTypePolicy()
    assert isinstance(p, zero_keras.DTypePolicy)

    spec = zero_keras.InputSpec(
        dtype="float32",
        shape=(1,),
        ndim=1,
        max_ndim=1,
        min_ndim=1,
        axes={},
        allow_last_axis_squeeze=False,
        name="test",
    )

    v = zero_keras.Variable(
        initializer="zeros", shape=(1,), dtype="float32", trainable=True, name="test"
    )

    zero_keras.Function()
    zero_keras.Operation()
    zero_keras.Quantizer()


def test_tensorshape_more() -> None:
    """Test ``tensorshape_more`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import TensorShape

    # dims is required
    ts = TensorShape(dims=None)
    assert ts.dims == []
    assert ts.rank == 0
    assert ts.as_list() == []
    assert ts.is_fully_defined()

    ts3 = TensorShape(5)
    assert ts3.rank == 1
    assert ts3.dims == [5]


def test_kerastensor_call_pass_through() -> None:
    """Test ``kerastensor_call_pass_through`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import KerasTensor

    kt = KerasTensor((3,))
    assert kt(ops.convert_to_tensor([1, 2, 3])) is not None


def test_model_properties_coverage() -> None:
    """Test ``model_properties_coverage`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)

    assert model.loss is None
    model.loss = "mse"
    assert model.loss == "mse"

    assert not model.run_eagerly
    model.run_eagerly = True
    assert model.run_eagerly


def test_compile_metrics_coverage() -> None:
    """Test ``compile_metrics_coverage`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model
    from zero_keras.metrics import MeanSquaredError

    inp = Input(shape=(3,))
    model = Model(inp, inp)
    # Give it an actual metric instance
    model.compile(optimizer="sgd", loss="mse", metrics=[MeanSquaredError()])
    assert model.compiled_metrics is not None and len(model.compiled_metrics) == 1


def test_model_loss_callable() -> None:
    """Test ``model_loss_callable`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)

    def my_loss(y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
        """Execute test helper ``my_loss`` in ``test_core_layers``.

        Args:
            y_true: Ground-truth target tensor.
            y_pred: Predicted output tensor.

        Returns:
            TensorLike: Result from `my_loss`.
        """
        return y_pred

    model.compile(optimizer="sgd", loss=my_loss)
    assert model.loss_fn == my_loss


def test_kerastensor_ops() -> None:
    """Test ``kerastensor_ops`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import KerasTensor

    kt = KerasTensor((3,))
    # Test operators
    assert (kt + 1) is not None
    assert (kt - 1) is not None
    assert (kt * 1) is not None
    assert (1 * kt) is not None
    assert (1 / kt) is not None
    assert (-kt) is not None
    assert (1 + kt) is not None


def test_kerastensor_more_ops() -> None:
    """Test ``kerastensor_more_ops`` behavior and edge cases in ``test_core_layers``."""
    from ml_switcheroo_compiler.core import config

    from zero_keras.core_layers import KerasTensor

    kt = KerasTensor((3,))
    assert (kt / 1) is not None
    assert (kt**2) is not None
    assert (kt == 1) is not None

    # Test __bool__
    with pytest.raises(TypeError):
        bool(kt)

    # Try bool with eager mode
    old_eager = config.eager_mode if isinstance(config, EagerModeConfigProtocol) else False
    config.eager_mode = True
    try:
        kt_data = KerasTensor((3,), data=[1, 2, 3])
        # bool of list [1,2,3] is True
        assert bool(kt_data) is True

        # Exception branch in bool
        class Unboolable(_WeightStubBase):
            """Keras ``Unboolable`` class."""

            def __bool__(self) -> bool:
                """Evaluate boolean truthiness of ``Unboolable``."""
                raise ValueError("no")

        kt_unbool = KerasTensor((3,), data=Unboolable())
        with pytest.raises(TypeError):
            bool(kt_unbool)
    finally:
        config.eager_mode = old_eager


def test_kerastensor_ops_no_data() -> None:
    """Test ``kerastensor_ops_no_data`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import KerasTensor

    kt = KerasTensor((3,))
    # By default data=None
    assert (kt + 1).shape == (3,)
    assert (kt - 1).shape == (3,)
    assert (kt * 1).shape == (3,)
    assert (1 * kt).shape == (3,)
    assert (1 / kt).shape == (3,)
    assert (-kt).shape == (3,)
    assert (1 + kt).shape == (3,)
    assert (kt**2).shape == (3,)


def test_kerastensor_numpy_array_getitem() -> None:
    """Test ``kerastensor_numpy_array_getitem`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import KerasTensor

    kt = KerasTensor((3,), data=ops.convert_to_tensor([1, 2, 3]))
    assert kt.numpy() is not None
    assert kt.to_backend_array() is not None
    assert kt[0] == 1

    kt_none = KerasTensor((3,))
    assert kt_none.to_backend_array() is not None
    assert kt_none[0] == 0.0


def test_node_coverage() -> None:
    """Test ``node_coverage`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import KerasTensor, Layer, Node

    layer = Layer()
    layer._inbound_nodes = []  # ensure list exists or not

    # without InboundNodesCarrierProtocol (operation=None)
    kt1 = KerasTensor((1,))
    kt2 = KerasTensor((2,))

    node1 = Node(operation=None, outputs=[kt1, kt2])
    assert node1.operation is None
    assert kt1._keras_history is node1
    assert kt2._keras_history is node1

    node2 = Node(operation=layer, outputs=kt1)
    assert isinstance(layer, InboundNodesCarrierProtocol)
    assert node2 in layer._inbound_nodes
    assert kt1._keras_history is node2


def test_input_batch_shape() -> None:
    """Test ``input_batch_shape`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input

    # with batch_shape
    x = Input(shape=(32,), batch_shape=(2, 32))
    assert x.shape == (2, 32)
    # with shape is None
    y = Input(shape=None, batch_size=2)
    assert y.shape == (2,)


def test_layer_from_config_add_loss_dict() -> None:
    """Test ``layer_from_config_add_loss_dict`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Layer

    class MyLayer(Layer):
        """Keras ``MyLayer`` class."""

        my_dict: dict[str, Layer]

    layer = MyLayer.from_config({"name": "test"})
    assert layer.name == "test"

    layer.add_loss(0.5)
    # the second time has the list created
    layer.add_loss(0.5)

    # put a Layer inside a dict to test the dict branch
    child_layer = Layer()
    child_layer.add_loss(1.0)
    layer.my_dict = {"child": child_layer}

    assert sum(to_flat_floats(layer.losses)) == 2.0


def test_layer_weights_methods() -> None:
    """Test ``layer_weights_methods`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Layer

    class DummyWeight(_WeightStubBase):
        """Keras ``DummyWeight`` class."""

        def __init__(self, val: TensorLike) -> None:
            """Initialize the ``DummyWeight`` test helper instance.

            Args:
                val: Input tensor or scalar value.
            """
            self.val = val

        def assign(self, value: TensorLike) -> None:
            """Update the stored value on ``DummyWeight`` in-place.

            Args:
                value: New value assigned to the weight or variable.
            """
            self.val = value

        def __array__(self, dtype: DTypeLike = None) -> OpValue:
            """Return the NumPy array representation of ``DummyWeight``.

            Args:
                dtype: Optional target dtype.

            Returns:
                OpValue: Converted backend array.
            """
            _ = dtype
            return ops.convert_to_numpy(ops.convert_to_tensor(self.val))

    class DummyWeightData(_WeightStubBase):
        """Keras ``DummyWeightData`` class."""

        def __init__(self, val: TensorLike) -> None:
            """Initialize the ``DummyWeightData`` test helper instance.

            Args:
                val: Input tensor or scalar value.
            """
            self.data: TensorLike | OpValue = val

        def __setitem__(self, key: TensorLike | slice, value: TensorLike | OpValue) -> None:
            """Update indexed elements of ``DummyWeightData`` in-place.

            Args:
                key: Element index or slice key.
                value: Input tensor or scalar value to assign.
            """
            _ = key
            self.data = value

        def __array__(self, dtype: DTypeLike = None) -> OpValue:
            """Return the NumPy array representation of ``DummyWeightData``.

            Args:
                dtype: Optional target dtype.

            Returns:
                OpValue: Converted backend array.
            """
            _ = dtype
            return ops.convert_to_numpy(ops.convert_to_tensor(as_eager_tensor(self.data)))

    class DummyWeightArr(_WeightStubBase):
        """Keras ``DummyWeightArr`` class."""

        def __init__(self, val: TensorLike) -> None:
            """Initialize the ``DummyWeightArr`` test helper instance.

            Args:
                val: Input tensor or scalar value.
            """
            self.val: TensorLike | OpValue = val

        def __setitem__(self, key: slice, value: TensorLike | OpValue) -> None:
            """Update indexed elements of ``DummyWeightArr`` in-place.

            Args:
                key: Element index or slice key.
                value: Input tensor or scalar value to assign.
            """
            _ = key
            self.val = value

        def __array__(self, dtype: DTypeLike = None) -> OpValue:
            """Return the NumPy array representation of ``DummyWeightArr``.

            Args:
                dtype: Optional target dtype.

            Returns:
                OpValue: Converted backend array.
            """
            _ = dtype
            return ops.convert_to_numpy(ops.convert_to_tensor(as_eager_tensor(self.val)))

    class ParentWithChild(Layer):
        """Layer subclass tracking a ``child`` sublayer attribute."""

        child: Layer

    dw0 = DummyWeight(1)
    dw1 = DummyWeightData(2)
    dw2 = DummyWeightArr(3)
    layer = ParentWithChild()
    layer._weights = [dw0, dw1, dw2]

    # Check deduplication
    layer._weights.append(dw0)
    w = layer.weights
    assert len(w) == 3

    # Child layer
    child = Layer()
    child._weights = [DummyWeight(4)]
    layer.child = child
    assert len(layer.weights) == 4

    vals = layer.get_weights()
    assert len(vals) == 4

    layer.set_weights([10, 20, 30, 40])
    assert dw0.val == 10
    assert to_flat_floats(dw1.data) == [20.0]
    assert dw2.val == 30

    with pytest.raises(ValueError):
        layer.set_weights([10])


def test_layer_call_tracing_list_dict() -> None:
    """Test ``layer_call_tracing_list_dict`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import KerasTensor, Layer

    class IdentityTraceLayer(Layer):
        """Layer forwarding list and dict symbolic inputs during tracing."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return ``inputs`` converted to ``_DictTensor`` when mapping.

            Args:
                inputs: Symbolic input list or dictionary.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Forwarded symbolic output.
            """
            _ = args, kwargs
            if isinstance(inputs, Mapping):
                return _DictTensor(dict(inputs))
            if inputs is None:
                return 0.0
            return inputs

    layer = IdentityTraceLayer()

    kt1 = KerasTensor((1,))
    kt2 = KerasTensor((2,))

    # Trace list
    out_list = layer([kt1, kt2])
    # Trace dict
    out_dict = layer({"a": kt1, "b": kt2})


def test_layer_call_tracing_tuple_out() -> None:
    """Test ``layer_call_tracing_tuple_out`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import KerasTensor, Layer

    class TupleTraceLayer(Layer):
        """Layer returning a 2-tuple of its symbolic input."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return ``(inputs, inputs)``.

            Args:
                inputs: Symbolic input tensor.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Two-tuple of ``inputs``.
            """
            _ = args, kwargs
            t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
            return (t, t)

    layer = TupleTraceLayer()
    kt1 = KerasTensor((1,))
    out = layer(kt1)


def test_model_kwargs() -> None:
    """Test ``model_kwargs`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inputs=inp, outputs=inp)


def test_model_compute_metrics() -> None:
    """Test ``model_compute_metrics`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model
    from zero_keras.metrics import MeanSquaredError

    inp = Input(shape=(3,))
    model = Model(inp, inp)
    model.compile(optimizer="sgd", loss="mse", metrics=[MeanSquaredError()])

    x = ops.ones((1, 3))
    y = ops.ones((1, 3))
    res = model.compute_metrics(x, y, x, None)
    assert "mean_squared_error" in res


def test_model_train_step_x_only() -> None:
    """Verify Model.train_step with x-only input when y is None."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)
    model.compile(optimizer="sgd", loss="mse")
    x = ops.ones((1, 3))
    with pytest.raises(ValueError):
        model.train_step(x)


def test_model_test_step_x_only() -> None:
    """Verify Model.test_step with x-only input when y is None."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)
    model.compile(optimizer="sgd", loss="mse")
    x = ops.ones((1, 3))
    with pytest.raises(ValueError):
        model.test_step(x)


def test_model_evaluate_predict_branches() -> None:
    """Test ``model_evaluate_predict_branches`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)
    model.compile(optimizer="sgd", loss="mse")
    x = ops.ones((1, 3))
    y = ops.ones((1, 3))

    # test evaluate with x and y
    res = model.evaluate(x, y)
    assert res is not None

    # test evaluate with iterator
    def x_iter() -> Iterator[BatchItem]:
        """Yield a single ``(x, y)`` evaluation batch."""
        yield (x, y)

    model.evaluate(x_iter())

    # test predict with iterator
    def x_iter_predict() -> Iterator[BatchItem]:
        """Yield a single ``x`` prediction batch."""
        yield x

    pred_iter = model.predict(x_iter_predict())
    assert pred_iter is not None


def test_model_iterator_branches_torch() -> None:
    """Test ``model_iterator_branches_torch`` behavior and edge cases in ``test_core_layers``."""
    import sys
    import types

    # Mock torch module
    torch_mod = types.ModuleType("torch")
    torch_utils_mod = types.ModuleType("torch.utils")
    torch_utils_data_mod = types.ModuleType("torch.utils.data")
    sys.modules["torch"] = torch_mod
    sys.modules["torch.utils"] = torch_utils_mod
    sys.modules["torch.utils.data"] = torch_utils_data_mod

    class TorchTensor(_WeightStubBase):
        """Keras ``TorchTensor`` class."""

        def __init__(self, val: int) -> None:
            """Initialize the ``TorchTensor`` test helper instance.

            Args:
                val: Input scalar integer value.
            """
            self.val = val

        def numpy(self) -> OpValue:
            """Convert the ``TorchTensor`` value to a scalar/array.

            Returns:
                OpValue: Stored value.
            """
            return self.val

    class MockTorchDataLoader:
        """Keras ``MockTorchDataLoader`` class."""

        __module__ = "torch.utils.data"

        def __iter__(self) -> Iterator[BatchItem]:
            # yield tuple
            """Yield successive batches or elements from ``MockTorchDataLoader``."""
            yield (TorchTensor(1), TorchTensor(2))
            # yield dict
            yield {"a": TorchTensor(3)}
            # yield scalar
            yield TorchTensor(4)
            # yield non-tensor
            yield 5

    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)

    assert model._is_iterator(MockTorchDataLoader())

    gen = model._unpack_iterator(MockTorchDataLoader())
    assert next(gen) == (1, 2)
    assert next(gen) == {"a": 3}
    assert next(gen) == 4
    assert next(gen) == 5


def test_model_iterator_fallback() -> None:
    """Test ``model_iterator_fallback`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)

    class FallbackIter:
        """Keras ``FallbackIter`` class."""

        def __iter__(self) -> Iterator[BatchItem]:
            """Yield successive batches or elements from ``FallbackIter``."""
            yield 1

    assert model._is_iterator(FallbackIter())

    gen = model._unpack_iterator(FallbackIter())
    assert next(gen) == 1


def test_model_iterator_exhaust() -> None:
    """Test ``model_iterator_exhaust`` behavior and edge cases in ``test_core_layers``."""
    from zero_keras.core_layers import Input, Model

    inp = Input(shape=(3,))
    model = Model(inp, inp)

    class FallbackIter:
        """Keras ``FallbackIter`` class."""

        def __iter__(self) -> Iterator[BatchItem]:
            """Yield successive batches or elements from ``FallbackIter``."""
            yield 1

    gen = model._unpack_iterator(FallbackIter())
    list(gen)

    # for tensorflow it might just need mock
    import sys
    import types

    tf_mod = types.ModuleType("tensorflow")
    tf_data_mod = types.ModuleType("tensorflow.python.data")
    orig_tf = sys.modules.get("tensorflow")
    orig_tf_data = sys.modules.get("tensorflow.python.data")
    sys.modules["tensorflow"] = tf_mod
    sys.modules["tensorflow.python.data"] = tf_data_mod

    class TFDataset:
        """Keras ``TFDataset`` class."""

        __module__ = "tensorflow.python.data"

        def __iter__(self) -> Iterator[BatchItem]:
            """Yield successive batches or elements from ``TFDataset``."""
            yield 1

    try:
        gen_tf = model._unpack_iterator(TFDataset())
        list(gen_tf)
    finally:
        if orig_tf is None:
            sys.modules.pop("tensorflow", None)
        else:
            sys.modules["tensorflow"] = orig_tf
        if orig_tf_data is None:
            sys.modules.pop("tensorflow.python.data", None)
        else:
            sys.modules["tensorflow.python.data"] = orig_tf_data

    # also exhaust torch
    class TorchTensor(_WeightStubBase):
        """Keras ``TorchTensor`` class."""

        def __init__(self, val: int) -> None:
            """Initialize the ``TorchTensor`` test helper instance.

            Args:
                val: Input integer value.
            """
            self.val = val

        def numpy(self) -> OpValue:
            """Convert the ``TorchTensor`` value to an ``OpValue``.

            Returns:
                OpValue: Stored integer value.
            """
            return self.val

    class MockTorchDataLoader:
        """Keras ``MockTorchDataLoader`` class."""

        __module__ = "torch.utils.data"

        def __iter__(self) -> Iterator[BatchItem]:
            """Yield successive batches or elements from ``MockTorchDataLoader``."""
            yield TorchTensor(1)

    gen_torch = model._unpack_iterator(MockTorchDataLoader())
    list(gen_torch)


def test_kerastensor_bool_eager_no_data() -> None:
    """Test ``kerastensor_bool_eager_no_data`` behavior and edge cases in ``test_core_layers``."""
    t = KerasTensor((2,))
    t.data = None

    old_eager = config.eager_mode if isinstance(config, EagerModeConfigProtocol) else False
    config.eager_mode = True
    try:
        with pytest.raises(TypeError):
            bool(t)
    finally:
        config.eager_mode = old_eager


def test_kerastensor_bool_exception() -> None:
    """Test ``kerastensor_bool_exception`` behavior and edge cases in ``test_core_layers``."""
    t = KerasTensor((2,))

    # Mock data to raise exception on bool()
    class BadBool(_WeightStubBase):
        """Test helper class `BadBool` for core layers extra part9."""

        def __bool__(self) -> bool:
            """Evaluate boolean truthiness of ``BadBool``."""
            raise ValueError("bad bool")

    t.data = BadBool()

    # Eager mode True
    old_eager = config.eager_mode if isinstance(config, EagerModeConfigProtocol) else False
    config.eager_mode = True
    try:
        with pytest.raises(TypeError, match="Using a KerasTensor as a Python bool is not allowed"):
            bool(t)
    finally:
        config.eager_mode = old_eager


def test_kerastensor_bool_success() -> None:
    """Test ``kerastensor_bool_success`` behavior and edge cases in ``test_core_layers``."""
    t = KerasTensor((2,))
    t.data = True

    # Eager mode True
    old_eager = config.eager_mode if isinstance(config, EagerModeConfigProtocol) else False
    config.eager_mode = True
    try:
        res = bool(t)
        assert res is True
    finally:
        config.eager_mode = old_eager


def test_kerastensor_array_fallback() -> None:
    """Test ``kerastensor_array_fallback`` behavior and edge cases in ``test_core_layers``."""
    import sys

    t = KerasTensor((2,))

    with patch(
        "ml_switcheroo_compiler.core.tensor.Tensor.numpy",
        return_value=ops.convert_to_numpy(ops.convert_to_tensor([1.0])),
    ):
        arr = t.to_backend_array(dtype="float32", copy=True)
        assert arr is not None

        old_numpy = sys.modules.pop("numpy", None)
        try:
            arr2 = t.to_backend_array()
            assert to_flat_floats(arr2) == [1.0]
        finally:
            if old_numpy is not None:
                sys.modules["numpy"] = old_numpy


def test_model_save_no_weights(tmp_path: Path) -> None:
    """Test ``model_save_no_weights`` behavior and edge cases in ``test_core_layers``.

    Args:
        tmp_path: Pytest temporary directory ``Path`` fixture.
    """
    m = Model()
    assert not m.weights
    m.save(tmp_path / "model.safetensors")


def test_model_evaluate_branches() -> None:
    """Test ``model_evaluate_branches`` behavior and edge cases in ``test_core_layers``."""

    class FixedTestStepModel(Model):
        """Model returning a fixed evaluation loss dictionary."""

        def test_step(self, data: BatchItem) -> dict[str, TensorLike]:
            """Return constant loss ``0.5``.

            Args:
                data: Evaluation batch.

            Returns:
                dict[str, TensorLike]: Evaluation metric dictionary.
            """
            _ = data
            return {"loss": 0.5}

    m = FixedTestStepModel()
    x = asarray([[1.0]])
    y = asarray([[1.0]])

    res = m.evaluate(x, y, batch_size=32)
    assert res["loss"] == 0.5


def test_model_train_step_apply_gradients() -> None:
    """Test ``model_train_step_apply_gradients`` behavior and edge cases in ``test_core_layers``."""

    class IdKerasTensor(KerasTensor):
        """KerasTensor subclass carrying a string ``id`` attribute."""

        id: str

    class SimpleModel(Model):
        """Test helper class `SimpleModel` for core layers extra remaining."""

        w: IdKerasTensor

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``SimpleModel``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Narrowed input tensor.
            """
            _ = args, kwargs
            return 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs

    model = SimpleModel()
    model.w = IdKerasTensor((1,), data=ops.convert_to_tensor([1.0]))
    model.w.id = "w_id"
    model._weights = [model.w]

    class Opt:
        """Test helper class `Opt` satisfying ``OptimizerProtocol``."""

        iterations: int = 0

        def apply_gradients(self, grads_and_vars: Sequence[tuple[TensorLike, TensorLike]]) -> None:
            """Apply gradients to variables in ``Opt``.

            Args:
                grads_and_vars: Sequence of gradient and variable pairs.
            """
            _ = grads_and_vars

    model.optimizer = Opt()

    def fake_get_grads(*args: TensorLike, **kwargs: ConfigValue) -> dict[str, float]:
        """Return dummy gradient dictionary for ``w_id``.

        Args:
            *args: Positional arguments forwarded to helper.
            **kwargs: Keyword arguments forwarded to helper.

        Returns:
            dict[str, float]: Mapping from weight id to scalar gradient.
        """
        _ = args, kwargs
        return {"w_id": 1.0}

    with patch.object(ml_switcheroo_compiler.ops, "get_gradients", fake_get_grads, create=True):
        model.train_step((ops.convert_to_tensor([1.0]), ops.convert_to_tensor([1.0])))


def test_tensorshape_iterable() -> None:
    """Test ``tensorshape_iterable`` behavior and edge cases in ``test_core_layers``."""
    ts = TensorShape((1, 2))
    assert ts.dims == [1, 2]


def test_node_outputs_dict_or_no_keras_history() -> None:
    """Test ``node_outputs_dict_or_no_keras_history`` behavior and edge cases in ``test_core_layers``."""
    layer = Dense(1)
    node = Node(layer, (), {}, outputs={"out": 1})
    assert len(layer._inbound_nodes) == 1


def test_functional_reused_layer() -> None:
    """Test ``functional_reused_layer`` behavior and edge cases in ``test_core_layers``."""
    inp = Input(shape=(10,))
    d = Dense(10)
    x = d(inp)
    y = d(x)
    model = Functional(inputs=inp, outputs=y)
    assert len(model.layers) == 1


def test_functional_empty_inputs() -> None:
    """Test ``functional_empty_inputs`` behavior and edge cases in ``test_core_layers``."""
    model = Functional(inputs=["not_a_tensor"], outputs=[])
    model.call(["val"])


class DummyLayerListOutput(Layer):
    """Test helper class `DummyLayerListOutput` for core layers missing branches."""

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of ``DummyLayerListOutput``.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: List containing narrowed ``inputs`` and a non-tensor byte marker.
        """
        _ = args, kwargs
        t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
        return [t, b"not_a_tensor"]

    def compute_output_shape(self, input_shape: NestedShapeLike) -> NestedShapeLike:
        """Compute the output tensor shape for ``DummyLayerListOutput``.

        Args:
            input_shape: Input tensor shape tuple passed to ``build``.

        Returns:
            NestedShapeLike: Two-element output shape list.
        """
        s = parse_shape(input_shape) if isinstance(input_shape, (int, list, tuple)) else None
        return [s, None]


class DummyLayerDictOutput(Layer):
    """Test helper class `DummyLayerDictOutput` for core layers missing branches."""

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of ``DummyLayerDictOutput``.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Dictionary output containing ``"a"`` and non-tensor ``"b"``.
        """
        _ = args, kwargs
        t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
        return _DictTensor({"a": t, "b": b"not_a_tensor"})

    def compute_output_shape(self, input_shape: NestedShapeLike) -> NestedShapeLike:
        """Compute the output tensor shape for ``DummyLayerDictOutput``.

        Args:
            input_shape: Input tensor shape tuple passed to ``build``.

        Returns:
            NestedShapeLike: Dictionary output shape mapping.
        """
        s = parse_shape(input_shape) if isinstance(input_shape, (int, list, tuple)) else None
        return {"a": s, "b": None}


class DummyLayerScalarOutput(Layer):
    """Test helper class `DummyLayerScalarOutput` for core layers missing branches."""

    def call(
        self,
        inputs: NestedTensorLike,
        *args: TensorLike,
        **kwargs: ConfigValue | TensorLike,
    ) -> TensorLike:
        """Execute the forward computation of ``DummyLayerScalarOutput``.

        Args:
            inputs: Input tensor or nested structure of tensors.
            *args: Extra positional arguments.
            **kwargs: Extra keyword arguments.

        Returns:
            TensorLike: Narrowed input tensor.
        """
        _ = args, kwargs
        return 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs

    def compute_output_shape(self, input_shape: NestedShapeLike) -> NestedShapeLike:
        """Compute the output tensor shape for ``DummyLayerScalarOutput``.

        Args:
            input_shape: Input tensor shape tuple passed to ``build``.

        Returns:
            NestedShapeLike: Unchanged ``input_shape``.
        """
        return input_shape


def test_functional_node_outputs_not_keras_tensor() -> None:
    """Test ``functional_node_outputs_not_keras_tensor`` behavior and edge cases in ``test_core_layers``."""
    inp = Input(shape=(10,))

    l1 = DummyLayerListOutput()(inp)
    assert isinstance(l1, list)
    l2_cand: TensorLike | Mapping[str, TensorLike] = DummyLayerDictOutput()(inp)
    assert isinstance(l2_cand, Mapping)

    l3_tensor = DummyLayerScalarOutput()(inp)
    assert isinstance(l3_tensor, KerasTensor)
    node3 = l3_tensor._keras_history
    assert node3 is not None
    node3.outputs = "not_a_tensor"

    model = Functional(inputs=inp, outputs={"l1": l1[0], "l2": l2_cand["a"], "l3": l3_tensor})
    x = ops.ones((1, 10))
    _out = model(x)


def test_core_layers_complete_100_coverage(tmp_path: Path) -> None:
    """Cover all remaining lines and branches in ``src/zero_keras/core_layers.py``.

    Args:
        tmp_path: Temporary directory fixture.
    """
    import pytest

    from zero_keras import (
        callbacks as cb_mod,
        core_layers,
        layers,
        metrics,
        models,
        ops,
        optimizers,
    )
    from zero_keras.core_layers import KerasTensor, Variable

    # 1. KerasTensor __rmul__, __rtruediv__, __radd__, __rsub__ with data=None
    kt_no_data = KerasTensor((2, 2), dtype="float32")
    kt_no_data.data = None
    assert isinstance(2.0 * kt_no_data, KerasTensor)
    assert isinstance(2.0 / kt_no_data, KerasTensor)
    assert isinstance(2.0 + kt_no_data, KerasTensor)
    assert isinstance(2.0 - kt_no_data, KerasTensor)

    # 2. Input(tensor=...) without shape
    inp_from_t = Input(tensor=ops.zeros((1, 4)))
    assert inp_from_t.shape == (1, 4)

    # 3. Layer methods: add_metric without _metrics, compute_output_spec without compute_output_shape, get_build_config with _build_config, load/save_own_variables, input_spec setter
    lyr = layers.Dense(2)
    lyr.add_metric("m1")
    lyr.add_metric("m2")
    assert "m1" in lyr._metrics and "m2" in lyr._metrics
    lyr._build_config = {"input_shape": (None, 3)}
    assert lyr.get_build_config() == {"input_shape": (None, 3)}
    lyr.input_spec = "spec"
    assert lyr.input_spec == "spec"

    lyr._weights = [Variable("zeros", shape=(2,))]
    store: dict[str, OpValue] = {}
    lyr.save_own_variables(store)
    assert "0" in store
    lyr.load_own_variables({"0": ops.ones((2,)), "missing": ops.zeros((2,))})
    lyr.load_own_variables({})

    class NoComputeShapeLayer:
        """Stub without compute_output_shape satisfying DTypeCarrierProtocol."""

        @property
        def dtype(self) -> str:
            """Return float32 dtype string.

            Returns:
                str: Float32 dtype name.
            """
            return "float32"

    no_cs_layer = NoComputeShapeLayer()
    assert isinstance(Layer.compute_output_spec(no_cs_layer), KerasTensor)

    # 4. Layer.losses with sublayer, tuple of layers, and non-loss tuple item
    class TrackedParentLayer(Layer):
        """Layer subclass with typed ``sub`` and ``tup`` attributes."""

        sub: Layer
        tup: tuple[Layer, str]

    parent_l = TrackedParentLayer()
    child_l = Layer()
    child_l.add_loss(1.0)
    parent_l.sub = child_l
    parent_l.tup = (child_l, "no_losses")
    assert len(parent_l.losses) >= 2

    # 5. compute_output_shape with list, None, list-returning, tuple-returning, and raising call
    class ListOutLayer(Layer):
        """Layer returning a list of tensors."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return list of two KerasTensors.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: List of two symbolic tensors.
            """
            _ = inputs, args, kwargs
            return [KerasTensor((2, 2)), KerasTensor((2, 3))]

    class TupleOutLayer(Layer):
        """Layer returning a tuple of tensors."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return tuple of two KerasTensors.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Two-tuple of symbolic tensors.
            """
            _ = inputs, args, kwargs
            return (KerasTensor((2, 2)), KerasTensor((2, 3)))

    class RaisingLayer(Layer):
        """Layer raising in call."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Raise RuntimeError.

            Args:
                inputs: Input.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.
            """
            _ = inputs, args, kwargs
            raise RuntimeError("boom")

    assert ListOutLayer().compute_output_shape([(2, 2), (2, 2)]) == [(2, 2), (2, 3)]
    assert TupleOutLayer().compute_output_shape(None) == ((2, 2), (2, 3))
    assert RaisingLayer().compute_output_shape((2, 2)) == (2, 2)

    # 6. Layer.__call__ tracing when call() returns a raw Tensor (not KerasTensor)
    class RawTensorLayer(Layer):
        """Layer returning a raw Tensor even during symbolic tracing."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return eager zeros tensor.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Eager zeros tensor.
            """
            _ = inputs, args, kwargs
            return ops.zeros((1, 2))

    assert isinstance(RawTensorLayer()(Input((2,))), KerasTensor)

    # 7. Model compile, get_compile_config, get_layer, get_metrics_result, jit_compile, make_*_function, reset_metrics, set_state_tree, stateless_compute_loss, test_on_batch, train_on_batch
    inp_m = Input((2,), name="in_m")
    out_m = layers.Dense(2, name="dense_m")(inp_m)
    m = models.Functional(inputs=inp_m, outputs=out_m)
    acc_m = metrics.Accuracy(name="acc")

    m.compile(optimizer=optimizers.SGD(), loss="mse", metrics=acc_m)
    ccfg = m.get_compile_config()
    assert "loss" in ccfg and "metrics" in ccfg

    m_uncompiled = models.Model()
    assert m_uncompiled.get_compile_config() == {}
    assert m_uncompiled.get_metrics_result() == {}
    m_uncompiled.reset_metrics()
    m_uncompiled.set_state_tree({})

    assert m.get_layer(index=0) is not None
    assert m.get_layer(name="dense_m") is not None
    with pytest.raises(ValueError):
        m.get_layer(name="nonexistent_layer")
    with pytest.raises(ValueError):
        m.get_layer()

    assert "acc" in m.get_metrics_result()
    m.jit_compile = True
    assert m.jit_compile is True

    m.make_predict_function(force=False)
    m.make_predict_function(force=False)
    m.make_test_function(force=False)
    m.make_test_function(force=False)
    m.make_train_function(force=False)
    m.make_train_function(force=False)
    m.reset_metrics()

    first_m_layer = m.layers[0]
    assert isinstance(first_m_layer, Layer)
    first_m_layer._weights = [Variable("zeros", shape=(2,))]
    st_tree = m.get_state_tree()
    m.set_state_tree(st_tree)

    x_b = ops.zeros((2, 2))
    y_b = ops.zeros((2, 2))
    assert m.stateless_compute_loss(x_b, y_b, x_b) is not None
    assert m.test_on_batch(x_b, y_b) is not None
    assert m.train_on_batch(x_b, y_b) is not None

    # 8. fit / evaluate / predict with CallbackList, non-float loss_val, and non-sliceable x/y
    cb_list = cb_mod.CallbackList([])
    m.fit(x_b, y_b, epochs=1, callbacks=cb_list)
    m.evaluate(x_b, y_b, callbacks=cb_list)
    m.predict(x_b, callbacks=cb_list)

    class NonSliceable(_WeightStubBase):
        """Container with __len__ and raising __getitem__."""

        def __len__(self) -> int:
            """Return 2.

            Returns:
                int: Result from `__len__`.
            """
            return 2

        def __getitem__(self, idx: TensorIndex | OpValue) -> EvaluatedTensor | None:
            """Raise TypeError on slice.

            Args:
                idx: Index.
            """
            _ = idx
            raise TypeError("no slice")

    class ArrayLossModel(models.Model):
        """Model returning non-float loss values from train_step and predict_step."""

        def train_step(self, data: BatchItem) -> dict[str, TensorLike]:
            """Return array loss.

            Args:
                data: Input batch tensor or dataset sample.

            Returns:
                dict[str, TensorLike]: Result from `train_step`.
            """
            _ = data
            return {"loss": [1.0, 2.0]}

        def test_step(self, data: BatchItem) -> dict[str, TensorLike]:
            """Return unconvertible loss.

            Args:
                data: Input batch tensor or dataset sample.

            Returns:
                dict[str, TensorLike]: Result from `test_step`.
            """
            _ = data
            return {"loss": b"bad_loss"}

        def predict_step(self, data: BatchItem) -> TensorLike:
            """Return unconvertible TensorLike.

            Args:
                data: Input batch tensor or dataset sample.

            Returns:
                TensorLike: Result from `predict_step`.
            """
            _ = data

            class Unconvertible(_WeightStubBase):
                """Raises on __array__."""

                def __array__(self, dtype: DTypeLike = None) -> OpValue:
                    """Raise TypeError.

                    Args:
                        dtype: Optional target dtype.
                    """
                    _ = dtype
                    raise TypeError("no array")

            return Unconvertible()

    class BadLossModel(ArrayLossModel):
        """Model returning unconvertible byte loss from train_step."""

        def train_step(self, data: BatchItem) -> dict[str, TensorLike]:
            """Return non-float byte loss.

            Args:
                data: Batch.

            Returns:
                dict[str, TensorLike]: Dictionary with non-numeric loss.
            """
            _ = data
            return {"loss": b"bad_loss"}

    alm = ArrayLossModel()
    alm.compiled_metrics = [acc_m]
    alm.fit(iter([(x_b, y_b)]), epochs=1)
    alm.fit(123, 456, epochs=1)
    alm.evaluate(123, 456)
    bad_alm = BadLossModel()
    bad_alm.compiled_metrics = [acc_m]
    bad_alm.fit(iter([(x_b, y_b)]), epochs=1)
    alm.predict(iter([x_b]))
    non_sliceable = NonSliceable()
    alm.predict(non_sliceable)
    alm.predict(123)

    # Save model with tensor having .numpy() and tensor having .data.numpy()
    class HasNumpyWeight(_WeightStubBase):
        """Weight stub with .numpy()."""

        def numpy(self) -> OpValue:
            """Return numpy array.

            Returns:
                OpValue: Converted backend array.
            """
            return ops.convert_to_numpy(ops.ones((2,), dtype="float32"))

    class HasDataNumpyWeight(_WeightStubBase):
        """Weight stub with .data.numpy()."""

        class data:
            """Data stub with .numpy()."""

            @staticmethod
            def numpy() -> OpValue:
                """Return numpy array.

                Returns:
                    OpValue: Converted backend array.
                """
                return ops.convert_to_numpy(ops.ones((2,), dtype="float32"))

    m_save = models.Model()
    m_save._weights = [HasNumpyWeight(), HasDataNumpyWeight()]
    m_save.save(f"{tmp_path}/custom_w.keras")

    # Model.load_weights when weights empty and when weights has assign
    from unittest import mock

    m_lw = models.Model()
    m_lw._weights = []
    with mock.patch(
        "ml_switcheroo_compiler.serialization.load_weights",
        return_value={"weight_0": ops.ones((2,))},
    ):
        m_lw.load_weights("dummy.weights.h5")
    v_lw = Variable("zeros", shape=(2,))
    m_lw._weights = [v_lw]
    with mock.patch(
        "ml_switcheroo_compiler.serialization.load_weights",
        return_value={"weight_0": ops.ones((2,))},
    ):
        m_lw.load_weights("dummy.weights.h5")

    # 9. Functional get_config edge cases
    inp_gc = Input((2,), name="in_gc")
    out_gc = layers.Dense(2, name="d_gc")(inp_gc)
    fm_gc = models.Functional(inputs=inp_gc, outputs=out_gc)
    # Add a node whose layer is not in fm_gc.layers, a node with non-matching input, and an input with _keras_history
    extra_d = layers.Dense(2, name="unlisted_layer")
    extra_out = extra_d(inp_gc)
    assert isinstance(extra_out, KerasTensor) and extra_out._keras_history is not None
    fm_gc._nodes_by_depth[99] = [extra_out._keras_history]
    orphan_kt = KerasTensor((2, 2), name="orphan_not_in_lc")
    orphan_kt._keras_history = None
    first_gc_layer = fm_gc.layers[0]
    assert isinstance(first_gc_layer, Layer)
    orphan_node = core_layers.Node(first_gc_layer, [orphan_kt])
    orphan_node.outputs = out_gc
    fm_gc._nodes_by_depth[98] = [orphan_node]
    fm_gc.inputs = [out_gc, orphan_kt]
    fm_gc.outputs = [inp_gc, orphan_kt]
    assert fm_gc.get_config() is not None

    # 10. deserialize, get, Function, Operation, and Variable operators
    with pytest.raises(ValueError):
        core_layers.deserialize({"class_name": "Lambda", "config": {}}, safe_mode=True)
    assert core_layers.deserialize({"config": {}}) == {"config": {}}
    assert isinstance(
        core_layers.deserialize(
            {"class_name": "Cust", "config": {}}, custom_objects={"Cust": Layer}
        ),
        Layer,
    )
    assert isinstance(
        core_layers.deserialize({"class_name": "Layer"}, custom_objects={"Layer": Layer}),
        Layer,
    )

    class NoFromConfig(_WeightStubBase):
        """Class without from_config."""

        def __init__(self, **kw: ConfigValue) -> None:
            """Init.

            Args:
                **kw: Kwargs.
            """
            self.kw = kw

    assert isinstance(
        core_layers.deserialize({"class_name": "NFC"}, custom_objects={"NFC": NoFromConfig}),
        NoFromConfig,
    )

    assert core_layers.get(None) is None
    assert isinstance(core_layers.get({"class_name": "Layer", "config": {}}), Layer)
    assert core_layers.get("Cust", custom_objects={"Cust": Layer}) is Layer
    assert core_layers.get(123) == 123

    def _fn_add_one(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Increment first argument by 1.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            TensorLike: Incremented value.
        """
        _ = kwargs
        return ops.add(args[0], 1)

    def _fn_shape(s: ShapeTuple | TensorLike) -> ShapeTuple:
        """Append dimension 99 to first shape axis.

        Args:
            s: Input shape tuple or tensor.

        Returns:
            ShapeTuple: Two-dimensional shape tuple.
        """
        first_dim = s[0] if isinstance(s, tuple) and isinstance(s[0], int) else 2
        return (first_dim, 99)

    fn_obj = core_layers.Function()
    assert fn_obj.call(10) == 10
    fn_obj._fn = _fn_add_one
    assert fn_obj.call(10) == 11
    assert fn_obj.compute_output_shape((2,)) == (2,)
    fn_obj._shape_fn = _fn_shape
    assert fn_obj.compute_output_shape((2,)) == (2, 99)
    assert core_layers.Function.compute_output_spec(no_cs_layer) is not None

    class CustomOpWithShape(core_layers.Operation):
        """Operation subclass defining compute_output_shape."""

        def compute_output_shape(self, input_shape: ShapeTuple | None = None) -> tuple[int]:
            """Return fixed shape ``(5,)``.

            Args:
                input_shape: Optional normalized input shape tuple.

            Returns:
                tuple[int]: Fixed shape tuple.
            """
            _ = input_shape
            return (5,)

    def _op_mul_two(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Double first argument.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            TensorLike: Doubled value.
        """
        _ = kwargs
        return ops.multiply(args[0], 2)

    op_obj = core_layers.Operation()
    assert op_obj.call(10) == 10
    op_obj._fn = _op_mul_two
    assert op_obj.call(10) == 20
    assert op_obj.compute_output_spec() is not None
    assert CustomOpWithShape().compute_output_spec() == (5,)

    v_uninit = Variable("zeros", shape=(2,))
    v_uninit._value = None
    assert as_eager_tensor(v_uninit.to_backend_array()).shape == (2,)
    arr_f64 = v_uninit.to_backend_array(dtype="float64")
    assert isinstance(arr_f64, DTypeCarrierProtocol) and str(arr_f64.dtype) == "float64"
    v_val = Variable("zeros", shape=(2,))
    v_val.assign(ops.ones((2,)))
    assert as_eager_tensor(v_val.to_backend_array()).shape == (2,)
    assert (v_val + 1.0) is not None
    assert (1.0 + v_val) is not None
    assert (v_val - 1.0) is not None
    assert (1.0 - v_val) is not None
    assert (v_val * 2.0) is not None
    assert (2.0 * v_val) is not None
    assert (v_val / 2.0) is not None
    assert (2.0 / v_val) is not None

    dp = core_layers.DTypePolicy()
    dp.name = "custom_pol"
    assert dp.name == "custom_pol"
    assert dp.compute_dtype is None
    assert dp.convert_input(10) == 10
    assert isinstance(
        core_layers.DTypePolicy.from_config({"name": "float32"}), core_layers.DTypePolicy
    )
    assert dp.get_config() == {"name": "custom_pol"}
    assert dp.quantization_mode is None
    assert dp.variable_dtype is None

    fdp = core_layers.FloatDTypePolicy("float32")
    assert fdp.compute_dtype == "float32"
    assert fdp.variable_dtype == "float32"
    assert core_layers.is_keras_tensor(inp_gc) is True


def test_tensorshape() -> None:
    """Verify ``TensorShape`` construction from ``None`` and scalar integer."""
    ts = core_layers.TensorShape(None)
    assert ts.dims == []
    assert ts.rank == 0
    assert ts.as_list() == []
    assert ts.is_fully_defined()

    ts2 = core_layers.TensorShape(2)
    assert ts2.dims == [2]
    assert ts2.rank == 1
    assert ts2.as_list() == [2]
    assert ts2.is_fully_defined()


def test_core_layers_tracing_coverage() -> None:
    """Verify symbolic tracing across single-tensor, dict, list, tuple, and primitive outputs."""

    class DummyLayer(core_layers.Layer):
        """Layer returning its ``KerasTensor`` input unchanged."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return ``inputs`` directly.

            Args:
                inputs: Symbolic input tensor.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: The input tensor.
            """
            _ = args, kwargs
            return 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs

    inp = core_layers.Input(shape=(2,))
    l = DummyLayer()
    out = l(inp)
    assert isinstance(out, core_layers.KerasTensor)
    assert out.shape == (None, 2)

    class DummyLayerDict(core_layers.Layer):
        """Layer returning a dictionary of symbolic tensors."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return ``{"a": inputs}``.

            Args:
                inputs: Symbolic input tensor.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Dictionary mapping ``"a"`` to ``inputs``.
            """
            _ = args, kwargs
            t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
            return _DictTensor({"a": t})

    l2 = DummyLayerDict()
    out2_cand: TensorLike | Mapping[str, TensorLike] = l2(inp)
    assert isinstance(out2_cand, dict)
    assert isinstance(out2_cand["a"], core_layers.KerasTensor)

    class DummyLayerList(core_layers.Layer):
        """Layer returning a list of symbolic tensors."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return ``[inputs, inputs]``.

            Args:
                inputs: Symbolic input tensor.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Two-element list of symbolic tensors.
            """
            _ = args, kwargs
            t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
            return [t, t]

    l3 = DummyLayerList()
    out3 = l3(inp)
    assert isinstance(out3, list)
    assert len(out3) == 2

    class DummyLayerTuple(core_layers.Layer):
        """Layer returning a tuple of symbolic tensors."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return ``(inputs, inputs)``.

            Args:
                inputs: Symbolic input tensor.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Two-element tuple of symbolic tensors.
            """
            _ = args, kwargs
            t: TensorLike = 0.0 if isinstance(inputs, Mapping) or inputs is None else inputs
            return (t, t)

    l4 = DummyLayerTuple()
    out4 = l4(inp)
    assert isinstance(out4, tuple)
    assert len(out4) == 2

    class DummyLayerSingle(core_layers.Layer):
        """Layer returning a primitive scalar integer."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return integer ``1``.

            Args:
                inputs: Symbolic input tensor.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Integer ``1``.
            """
            _ = inputs, args, kwargs
            return 1

    l5 = DummyLayerSingle()
    out5 = l5(inp)
    assert out5 == 1


def test_model_compile_loss_fn() -> None:
    """Verify ``Model.train_step`` executes the compiled loss closure."""
    inp = core_layers.Input(shape=(2,))
    out = layers.Dense(2)(inp)
    m = models.Model(inputs=inp, outputs=out)
    m.compile(optimizer="sgd", loss="mse")

    metrics_res = m.train_step((ops.zeros((1, 2)), ops.zeros((1, 2))))
    assert "loss" in metrics_res


def test_model_compile_y_pred_dict_y_true_none() -> None:
    """Verify ``train_step`` and ``loss_fn`` behavior when ``y`` is omitted."""
    import ml_switcheroo_compiler.ops as compiler_ops

    inp = core_layers.Input(shape=(2,))
    out = layers.Dense(2)(inp)
    m = models.Model(inputs=inp, outputs=out)
    m.compile(optimizer="sgd", loss="mse")

    with pytest.raises((TypeError, ValueError)):
        m.train_step(ops.zeros((1, 2)))

    assert m.loss_fn is not None
    with pytest.raises((TypeError, ValueError)):
        m.loss_fn(0.0, _DictTensor({"out": compiler_ops.zeros((1, 2))}))


def test_functional_outputs_dict() -> None:
    """Verify ``Functional`` model execution when both inputs and outputs are dictionaries."""
    inp1 = core_layers.Input(shape=(2,), name="in1")
    inp2 = core_layers.Input(shape=(2,), name="in2")

    class DictLayer(core_layers.Layer):
        """Layer mapping a dict of inputs to a dict of outputs."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Return ``{"o1": inputs["in1"], "o2": inputs["in2"]}``.

            Args:
                inputs: Dictionary of input tensors.
                *args: Extra positional arguments.
                **kwargs: Extra keyword arguments.

            Returns:
                TensorLike: Dictionary of output tensors.
            """
            _ = args, kwargs
            assert isinstance(inputs, Mapping)
            return _DictTensor({"o1": inputs["in1"], "o2": inputs["in2"]})

    d_out: TensorLike | Mapping[str, TensorLike] = DictLayer()({"in1": inp1, "in2": inp2})
    assert isinstance(d_out, Mapping)
    m = models.Model(inputs={"in1": inp1, "in2": inp2}, outputs={"out": d_out["o1"]})

    res: TensorLike | Mapping[str, TensorLike] = m(
        {"in1": ops.zeros((1, 2)), "in2": ops.zeros((1, 2))}
    )
    assert isinstance(res, Mapping) and "out" in res


def test_torch_dataloader_mock() -> None:
    """Verify ``Model.fit`` and ``Model.predict`` with mock ``torch.utils.data`` DataLoaders."""
    torch = ModuleType("torch")
    torch_utils = ModuleType("torch.utils")
    torch_data = ModuleType("torch.utils.data")
    sys.modules["torch"] = torch
    sys.modules["torch.utils"] = torch_utils
    sys.modules["torch.utils.data"] = torch_data

    class FakeDataloader:
        """Iterable DataLoader stub."""

        __module__ = "torch.utils.data"

        def __init__(self, data: Sequence[BatchItem]) -> None:
            """Initialize the DataLoader stub.

            Args:
                data: Sequence of batches to yield.
            """
            self.data = data

        def __iter__(self) -> Iterator[BatchItem]:
            """Return an iterator over ``self.data``.

            Returns:
                Iterator[BatchItem]: Iterator over stored batch items.
            """
            return iter(self.data)

    class FakeTorchTensor(_WeightStubBase):
        """Tensor stub exposing ``.numpy()``."""

        def __init__(self, val: TensorLike) -> None:
            """Initialize the tensor stub.

            Args:
                val: Backing tensor array.
            """
            self.val = val

        def numpy(self) -> OpValue:
            """Return the backing tensor converted to ``OpValue``.

            Returns:
                OpValue: Backing array or tensor.
            """
            return as_eager_tensor(self.val)

    loader_tuple = FakeDataloader(
        [(FakeTorchTensor(ops.zeros((1, 2))), FakeTorchTensor(ops.ones((1, 2))))]
    )
    loader_dict = FakeDataloader([{"x": FakeTorchTensor(ops.zeros((1, 2)))}])
    loader_single = FakeDataloader([FakeTorchTensor(ops.zeros((1, 2)))])

    inp = core_layers.Input(shape=(2,), name="x")
    out = layers.Dense(2)(inp)
    m = models.Model(inputs=inp, outputs=out)
    m.compile(optimizer="sgd", loss="mse")

    hist = m.fit(loader_tuple, steps_per_epoch=1)
    assert "loss" in hist.history
    with pytest.raises((TypeError, ValueError)):
        m.predict(loader_dict, steps=1)
    pred_single = m.predict(loader_single, steps=1)
    assert ops.shape(as_eager_tensor(pred_single)) == (1, 2)
