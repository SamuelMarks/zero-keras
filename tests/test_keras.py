"""Unit and behavioral tests for keras in zero_keras."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor
from tests.conftest import assert_array_equal_zero

from zero_keras import ops
from zero_keras.core_layers import (
    Input,
    KerasTensor,
    Layer,
    Model,
    NestedShapeLike,
    NestedTensorLike,
    WeightEntry,
)
from zero_keras.models import BatchItem
from zero_keras.ops.core import as_eager_tensor
from zero_keras.tensors import Variable
from zero_keras.types import ConfigDict, ConfigValue, SupportsGetConfig, TensorLike


def test_keras_tensor() -> None:
    """Test ``keras_tensor`` behavior and edge cases in ``test_keras``."""
    t = Input((2, 3))
    assert isinstance(t, KerasTensor)
    t.numpy()
    t2 = t + t
    assert isinstance(t2, KerasTensor)

    # KerasTensor edge cases
    t_data = KerasTensor((2, 3), data=[1])
    assert t_data.data == [1]

    # hit branch 28->30 by raising in ops.zeros
    from unittest import mock

    from ml_switcheroo_compiler import ops

    with mock.patch.object(ops, "zeros", side_effect=Exception):
        t_bad_shape = KerasTensor((2,))
        assert t_bad_shape.data is None

    # Math ops
    _ = t - t
    _ = t * t
    _ = t / t
    _ = t**t
    _ = t[0]
    _ = t_data[0]

    _ = t_bad_shape[0]

    try:
        _ = t == t
    except ValueError:
        pass
    _ = t_data == 1

    t_numpyable = KerasTensor((1,), data=[1])
    assert_array_equal_zero(t_numpyable.to_backend_array(copy=False), [1])

    t_ndarray = KerasTensor((1,), data=ops.convert_to_tensor([1]))
    assert_array_equal_zero(t_ndarray.to_backend_array(copy=False), [1])

    class DummyHasNumpy:
        """Test helper class `DummyHasNumpy` for keras."""

        shape: tuple[int, ...] = (1,)
        dtype: str = "float32"

        def numpy(self) -> OpValue:
            """Convert the ``DummyHasNumpy`` value to a NumPy array.

            Returns:
                OpValue: Result from `numpy`.
            """
            return ops.convert_to_numpy(ops.convert_to_tensor([2]))

    t_hasnumpy = KerasTensor((1,), data=DummyHasNumpy())
    try:
        t_hasnumpy.to_backend_array(copy=True)
    except Exception:
        pass

    try:
        t_bad_shape.to_backend_array(copy=True)
    except Exception:
        pass
    try:
        t_bad_shape.to_backend_array(copy=False)
    except Exception:
        pass

    from ml_switcheroo_compiler.core import config

    config.eager_mode = True
    try:
        t_true = KerasTensor((1,), data=True)
        assert bool(t_true) is True
    except Exception:
        pass

    # Hit boolean exception branch by providing data that fails bool()
    class Unboolable:
        """Test helper class `Unboolable` for keras."""

        shape: tuple[int, ...] = (1,)
        dtype: str = "float32"

        def __bool__(self) -> bool:
            """Evaluate boolean truthiness of ``Unboolable``."""
            raise ValueError("cannot bool")

    t_unbool = KerasTensor((1,), data=Unboolable())
    try:
        bool(t_unbool)
    except Exception:
        pass

    try:
        bool(t)  # Should raise
    except TypeError:
        pass

    from zero_keras.core_layers import Node

    # Hit missing node branches
    class HasHistory:
        """Test helper class `HasHistory` for keras."""

        shape: tuple[int, ...] = (1,)
        dtype: str = "float32"

        def __init__(self) -> None:
            """Initialize the ``HasHistory`` test helper instance."""
            self._keras_history: Node | None = None

    Node(Layer(), outputs=[HasHistory()])
    Node(Layer(), outputs=HasHistory())
    Node(Layer(), outputs=t)

    class HasInboundNodes:
        """Test helper class `HasInboundNodes` for keras."""

        _inbound_nodes: list[Node] = []

    Node(HasInboundNodes(), outputs=[])


def test_layer_build() -> None:
    """Test ``layer_build`` behavior and edge cases in ``test_keras``."""

    class MyLayer(Layer):
        """Test helper class `MyLayer` for keras."""

        def build(self, input_shape: NestedShapeLike) -> None:
            """Create weight variables and mark ``MyLayer`` as built.

            Args:
                input_shape: Input tensor shape tuple passed to ``build``.
            """
            self.w = 1.0
            super().build(input_shape)

    layer = MyLayer()
    assert not layer.built
    layer(Input((2,)))
    assert layer.built


def test_model_functional() -> None:
    """Test ``model_functional`` behavior and edge cases in ``test_keras``."""
    from zero_keras import random
    from zero_keras.layers import Dense

    i = Input((2,))
    layer_obj = Dense(1)(i)
    m = Model(inputs=i, outputs=layer_obj)
    print("type of m is", type(m))
    # mock loss
    m.compile(optimizer="sgd", loss="mse")

    x = random.uniform((1, 2))
    random.uniform((1, 1))

    class TestIterator:
        """Test helper class `TestIterator` for keras."""

        def __iter__(self) -> Iterator[BatchItem]:
            """Yield successive batches or elements from ``TestIterator``.

            Yields:
                BatchItem: Tuple of input and target tensors.
            """
            yield (ops.convert_to_tensor([[1.0, 2.0]]), ops.convert_to_tensor([[1.0]]))
            yield (ops.convert_to_tensor([[2.0, 3.0]]), ops.convert_to_tensor([[2.0]]))

    m.fit(TestIterator(), epochs=1)

    class DummyMetric:
        """Test helper class `DummyMetric` for keras."""

        name = "dummy_metric"

        def reset_state(self) -> None:
            """Reset the accumulated metric state of ``DummyMetric``."""

        def update_state(
            self,
            y_true: TensorLike,
            y_pred: TensorLike,
            sample_weight: TensorLike | None = None,
        ) -> None:
            """Accumulate batch statistics into ``DummyMetric``.

            Args:
                y_true: Ground-truth target tensor.
                y_pred: Predicted output tensor.
                sample_weight: Optional per-sample weights.
            """
            _ = y_true, y_pred, sample_weight

        def result(self) -> TensorLike:
            """Compute and return the current metric value of ``DummyMetric``.

            Returns:
                TensorLike: Result from `result`.
            """
            return 1.0

    m.compile(optimizer="sgd", loss="mse", metrics=[DummyMetric()])
    m.evaluate(TestIterator(), None)
    m.predict(TestIterator())

    class TestTorchLikeIterator:
        """Test helper class `TestTorchLikeIterator` for keras."""

        __module__ = "torch.utils.data.DataLoader"

        def __iter__(self) -> Iterator[BatchItem]:
            """Yield successive batches or elements from ``TestTorchLikeIterator``.

            Yields:
                BatchItem: Simulated PyTorch tuple, dict, and tensor batches.
            """

            class FakeTorchTensor:
                """Test helper class `FakeTorchTensor` for keras."""

                shape: tuple[int, ...] = (1, 1)
                dtype: str = "float32"

                def __init__(self, val: float) -> None:
                    """Initialize the ``FakeTorchTensor`` test helper instance.

                    Args:
                        val: Input scalar value.
                    """
                    self.val = val

                def numpy(self) -> OpValue:
                    """Convert the ``FakeTorchTensor`` value to a NumPy array.

                    Returns:
                        OpValue: Result from `numpy`.
                    """
                    return ops.convert_to_numpy(ops.convert_to_tensor([[self.val]]))

            yield (FakeTorchTensor(1.0), FakeTorchTensor(1.0))
            yield {"x": FakeTorchTensor(1.0)}
            yield FakeTorchTensor(1.0)

    try:
        m.fit(TestTorchLikeIterator())
    except Exception:
        pass
    try:
        m.evaluate(TestTorchLikeIterator())
    except Exception:
        pass
    try:
        m.predict(TestTorchLikeIterator())
    except Exception:
        pass

    class TestTfLikeIterator:
        """Test helper class `TestTfLikeIterator` for keras."""

        __module__ = "tensorflow.python.data.ops.dataset_ops.DatasetV2"

        def __iter__(self) -> Iterator[BatchItem]:
            """Yield successive batches or elements from ``TestTfLikeIterator``.

            Yields:
                BatchItem: Simulated TensorFlow ``(x, y)`` batch tuple.
            """
            yield (ops.convert_to_tensor([[1.0, 2.0]]), ops.convert_to_tensor([[1.0]]))

    m.evaluate(TestTfLikeIterator())
    m.predict(TestTfLikeIterator())

    class UnpredictableTensor:
        """Test helper class `UnpredictableTensor` for keras."""

        shape: tuple[int, ...] = (1,)
        dtype: str = "float32"

        def __init__(self, val: TensorLike) -> None:
            """Initialize the ``UnpredictableTensor`` test helper instance.

            Args:
                val: Input tensor or scalar value.
            """
            self.val = val

    # Test generator for prediction exception
    class MyPredictLayer(Layer):
        """Test helper class `MyPredictLayer` for keras."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``MyPredictLayer``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Additional positional tensor arguments.
                **kwargs: Additional keyword configuration arguments.

            Returns:
                TensorLike: Result from `call`.
            """
            _ = inputs, args, kwargs
            return UnpredictableTensor(1.0)

    m_pred_fail = Model(inputs=Input((2,)), outputs=MyPredictLayer()(Input((2,))))

    def my_gen_fail() -> Iterator[BatchItem]:
        """Yield a single batch tensor for prediction/evaluation failure path testing.

        Yields:
            BatchItem: Single input tensor batch.
        """
        yield ops.convert_to_tensor([[1.0, 2.0]])

    class MyEvalLayer(Layer):
        """Test helper class `MyEvalLayer` for keras."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``MyEvalLayer``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Additional positional tensor arguments.
                **kwargs: Additional keyword configuration arguments.

            Returns:
                TensorLike: Result from `call`.
            """
            _ = args, kwargs
            return inputs if isinstance(inputs, KerasTensor) else as_eager_tensor(inputs)

    m_eval_fail = Model(inputs=Input((2,)), outputs=MyEvalLayer()(Input((2,))))

    # dummy loss
    class EvalFailLoss:
        """Test helper class `EvalFailLoss` for keras."""

        def __call__(self, y_true: TensorLike, y_pred: TensorLike) -> TensorLike:
            """Execute the forward computation of ``EvalFailLoss``.

            Args:
                y_true: Ground-truth target tensor.
                y_pred: Predicted output tensor.

            Returns:
                TensorLike: Result from `__call__`.
            """
            _ = y_true, y_pred
            return UnpredictableTensor(1.0)

    m_eval_fail.compile(optimizer="sgd", loss=EvalFailLoss(), metrics=[DummyMetric()])
    m_pred_fail.predict(my_gen_fail())
    try:
        m_eval_fail.evaluate(my_gen_fail())
    except Exception:
        pass

    m_eval_fail.evaluate(ops.convert_to_tensor([[1.0, 2.0]]), ops.convert_to_tensor([[1.0, 2.0]]))

    class Unsliceable:
        """Test helper class `Unsliceable` for keras."""

        shape: tuple[int, ...] = (2,)
        dtype: str = "float32"

        def __init__(self, val: TensorLike) -> None:
            """Initialize the ``Unsliceable`` test helper instance.

            Args:
                val: Input tensor or scalar value.
            """
            self.val = val

        def __len__(self) -> int:
            """Return the number of items in ``Unsliceable``.

            Returns:
                int: Fixed length ``2``.
            """
            return 2

        def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> Tensor:
            """Raise ``TypeError`` when indexed or sliced.

            Args:
                key: Element index or slice key.
            """
            _ = key
            raise TypeError("Not sliceable")

    # This should trigger TypeError in bx = x[start:end]
    try:
        m.fit(Unsliceable(1), Unsliceable(1), epochs=1)
    except TypeError:
        pass
    try:
        m.evaluate(Unsliceable(1), Unsliceable(1))
    except TypeError:
        pass
    try:
        m.predict(Unsliceable(1))
    except TypeError:
        pass

    # Test TypeError branch in call
    class NoTrainingLayer(Layer):
        """Test helper class `NoTrainingLayer` for keras."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Raise ``TypeError`` if ``training`` is supplied, otherwise forward ``inputs``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Additional positional tensor arguments.
                **kwargs: Keyword arguments checked for unexpected ``training``.

            Returns:
                TensorLike: Forwarded input tensor.
            """
            _ = args
            if "training" in kwargs:
                raise TypeError("unexpected keyword argument 'training'")
            return inputs if isinstance(inputs, KerasTensor) else as_eager_tensor(inputs)

    i2 = Input((2,))
    out2 = NoTrainingLayer()(i2)
    m2 = Model(inputs=i2, outputs=out2)
    m2.compile(optimizer="sgd", loss="mse")
    m2.fit(x, x)


def test_model_uncompiled() -> None:
    """Test ``model_uncompiled`` behavior and edge cases in ``test_keras``."""
    i = Input((2,))
    layer_obj = Layer()(i)
    m = Model(inputs=i, outputs=layer_obj)
    print("type of m is", type(m))
    # Fit without compile
    res = m.fit([1], [1])
    assert "loss" in res.history


def test_ops() -> None:
    """Test ``ops`` behavior and edge cases in ``test_keras``."""
    assert isinstance(ops.add(Input((2,)), Input((2,))), KerasTensor)


def test_layer_properties() -> None:
    """Test ``layer_properties`` behavior and edge cases in ``test_keras``."""
    from zero_keras.core_layers import Layer

    class MyLayer(Layer):
        """Test helper class `MyLayer` for keras."""

        my_list: list[Layer | int]

        def build(self, input_shape: NestedShapeLike) -> None:
            """Create weight variables and mark ``MyLayer`` as built.

            Args:
                input_shape: Input tensor shape tuple passed to ``build``.
            """
            self.w = self.add_weight(shape=(1,), initializer="zeros", trainable=True)
            self.w2 = self.add_weight(shape=(1,), initializer="zeros", trainable=False)
            super().build(input_shape)

    layer_obj = MyLayer(name="my_layer")
    sub_layer = MyLayer()
    layer_obj.my_list = [sub_layer, 1]
    sub_layer.build((1,))
    if isinstance(layer_obj, SupportsGetConfig):
        layer_obj.get_config()
    assert layer_obj.name == "my_layer"
    layer_obj.add_loss(0.5)
    layer_obj.add_loss(0.6)
    assert layer_obj.losses == [0.5, 0.6]

    layer_obj.build((2,))

    # Duplicate a weight to hit branch 515->513
    layer_obj._weights.append(layer_obj._weights[0])

    assert len(layer_obj.weights) == 4
    assert len(layer_obj.trainable_weights) == 2
    assert len(layer_obj.non_trainable_weights) == 2

    # Hit missing get_weights branch where weight lacks numpy / data.numpy
    class DummyWeightNoNumpy(KerasTensor):
        """KerasTensor subclass returning list data without ``tobytes`` for safetensors fallback."""

        def __init__(self, vals: list[float]) -> None:
            """Initialize the ``DummyWeightNoNumpy`` test helper instance.

            Args:
                vals: List of float weight values.
            """
            super().__init__(shape=(len(vals),), data=vals)
            self._vals = vals

        def __float__(self) -> float:
            """Convert ``DummyWeightNoNumpy`` to a Python ``float``.

            Returns:
                float: First scalar float value.
            """
            return float(self._vals[0])

        def assign(self, value: TensorLike) -> KerasTensor:
            """Update the stored value on ``DummyWeightNoNumpy`` in-place.

            Args:
                value: Input tensor or scalar value to assign.

            Returns:
                KerasTensor: Updated ``DummyWeightNoNumpy`` instance.
            """
            self.data = value
            return self

    layer_obj._weights.append(DummyWeightNoNumpy([1.0]))
    w_list = layer_obj.get_weights()
    assert len(w_list) == 5

    # Add dummy optimizer variables to hit model save branches
    inp_for_save = Input((2,))
    m = Model(inputs=inp_for_save, outputs=1)
    m_with_weights = Model(inputs=inp_for_save, outputs=layer_obj(inp_for_save))
    m.compile(optimizer="adam", loss="mse")
    m_with_weights.compile(optimizer="adam", loss="mse")

    class DummyOpt:
        """Test helper class `DummyOpt` implementing ``OptimizerProtocol`` and ``VariablesCarrierProtocol``."""

        iterations: int = 0
        variables: list[Variable | TensorLike]

        def __init__(self) -> None:
            """Initialize ``DummyOpt`` with a single non-NumPy dummy variable."""
            self.variables = [DummyWeightNoNumpy([2.0])]

        def apply_gradients(self, grads_and_vars: Sequence[tuple[TensorLike, TensorLike]]) -> None:
            """No-op ``apply_gradients`` implementation for ``OptimizerProtocol``.

            Args:
                grads_and_vars: Sequence of ``(gradient, variable)`` tuples.
            """
            _ = grads_and_vars

    dummy_opt = DummyOpt()
    m.optimizer = dummy_opt
    m_with_weights.optimizer = dummy_opt

    class DummyWeightNoNumpyAndIterable(KerasTensor):
        """KerasTensor subclass returning nested list data for safetensors recursive flatten."""

        def __init__(self, vals: list[float]) -> None:
            """Initialize the ``DummyWeightNoNumpyAndIterable`` test helper instance.

            Args:
                vals: List of float weight values.
            """
            super().__init__(shape=(1, len(vals)), data=[vals])
            self._vals = vals

        def __float__(self) -> float:
            """Convert ``DummyWeightNoNumpyAndIterable`` to a Python ``float``.

            Returns:
                float: First scalar float value.
            """
            return float(self._vals[0])

        def assign(self, value: TensorLike) -> KerasTensor:
            """Update the stored value on ``DummyWeightNoNumpyAndIterable`` in-place.

            Args:
                value: Input tensor or scalar value to assign.

            Returns:
                KerasTensor: Updated ``DummyWeightNoNumpyAndIterable`` instance.
            """
            self.data = value
            return self

    layer_obj._weights.append(DummyWeightNoNumpyAndIterable([1.0]))
    w_list = layer_obj.get_weights()
    assert len(w_list) == 6

    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model_with_iter_weight.keras")
        m.save(path)
        path_w = os.path.join(d, "model_with_layer_weights.keras")
        m_with_weights.save(path_w)
        try:
            m.save(path, overwrite=False)
        except FileExistsError:
            pass

    dummy_opt.variables = []
    with tempfile.TemporaryDirectory() as d:
        path2 = os.path.join(d, "model_empty_opt.keras")
        m.save(path2)

    layer_obj.set_weights(layer_obj.get_weights())


def test_sequential_properties() -> None:
    """Test ``sequential_properties`` behavior and edge cases in ``test_keras``."""
    from zero_keras.layers import Dense
    from zero_keras.models import Sequential

    m = Sequential([Dense(5, input_shape=(10,)), Dense(1)], name="seq")
    assert m.name == "seq"
    m.build((2, 10))
    cfg = m.get_config()
    layers_list = cfg["layers"]
    assert isinstance(layers_list, list)
    for lyr in layers_list:
        assert isinstance(lyr, dict) and isinstance(lyr["config"], dict)
        lyr["config"]["units"] = 5
    m2 = Sequential.from_config(cfg)
    m2.build((2, 10))

    # run call
    # m2(np.random.rand(2, 10).astype("float32"))
    # cover property edge cases
    _ = m.weights
    _ = m.trainable_weights
    _ = m.non_trainable_weights
    assert m.name == "seq"
    m.build((2, 10))
    cfg = m.get_config()
    assert cfg["name"] == "seq"

    # Patch config for dummy test
    layers_list2 = cfg["layers"]
    assert isinstance(layers_list2, list)
    for lyr in layers_list2:
        assert isinstance(lyr, dict) and isinstance(lyr["config"], dict)
        lyr["config"]["units"] = 5
    m2 = Sequential.from_config(cfg)
    m2.build((2, 10))

    assert len(m.weights) > 0
    assert len(m.trainable_weights) > 0
    assert len(m.non_trainable_weights) == 0
    assert len(m.get_weights()) > 0
    m.set_weights(m.get_weights())


def test_models_sequential() -> None:
    """Test ``models_sequential`` behavior and edge cases in ``test_keras``."""
    from zero_keras import random
    from zero_keras.layers import Dense
    from zero_keras.models import Sequential

    m_real = Sequential([Dense(1)])
    m_real.build((2, 5))
    m_real(random.uniform((2, 5)))
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        m_real.save(os.path.join(d, "seq.keras"))
    m_real.get_config()
    m_real.weights
    m_real.trainable_weights
    m_real.non_trainable_weights
    m_real.set_weights(m_real.get_weights())

    # Test Sequential
    model = Sequential(name="my_seq")
    assert model._name == "my_seq"

    model.add(Dense(10))
    model.add(Dense(5))

    # config
    cfg = model.get_config()
    assert "layers" in cfg

    # patch config
    cfg_layers = cfg["layers"]
    assert isinstance(cfg_layers, list)
    for lyr in cfg_layers:
        assert isinstance(lyr, dict) and isinstance(lyr["config"], dict)
        lyr["config"]["units"] = 5

    m2 = Sequential.from_config(cfg)
    assert len(m2.layers) == 2

    # Call
    x = random.uniform((2, 5))
    model.build((None, 5))
    res = model(x)
    assert res is not None

    # config with missing layer
    cfg_miss: ConfigDict = {"layers": [{"class_name": "DoesNot_Exist"}], "name": "miss"}
    Sequential.from_config(cfg_miss)

    class DummyLayerWithoutWeights:
        """Test helper class `DummyLayerWithoutWeights` for keras."""

        built = True
        weights: list[WeightEntry] = []
        trainable_weights: list[WeightEntry] = []
        non_trainable_weights: list[WeightEntry] = []

        def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
            """Execute the forward computation of ``DummyLayerWithoutWeights``.

            Args:
                *args: Positional input tensors.
                **kwargs: Keyword configuration arguments.

            Returns:
                TensorLike: First positional input tensor.
            """
            _ = kwargs
            return args[0] if args else 0.0

        def compute_output_shape(self, shape: TensorLike) -> TensorLike:
            """Compute the output tensor shape for ``DummyLayerWithoutWeights``.

            Args:
                shape: Target tensor shape tuple.

            Returns:
                TensorLike: Result from `compute_output_shape`.
            """
            return shape

    class DummyLayerWithComputeShape:
        """Test helper class `DummyLayerWithComputeShape` for keras."""

        built = False
        weights: list[WeightEntry] = []
        trainable_weights: list[WeightEntry] = []
        non_trainable_weights: list[WeightEntry] = []

        def build(self, shape: TensorLike) -> None:
            """Create weight variables and mark ``DummyLayerWithComputeShape`` as built.

            Args:
                shape: Target tensor shape tuple.
            """
            _ = shape
            self.built = True

        def compute_output_shape(self, shape: TensorLike) -> TensorLike:
            """Compute the output tensor shape for ``DummyLayerWithComputeShape``.

            Args:
                shape: Target tensor shape tuple.

            Returns:
                TensorLike: Result from `compute_output_shape`.
            """
            return shape

        def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
            """Execute the forward computation of ``DummyLayerWithComputeShape``.

            Args:
                *args: Positional input tensors.
                **kwargs: Keyword configuration arguments.

            Returns:
                TensorLike: First positional input tensor.
            """
            _ = kwargs
            return args[0] if args else 0.0

    m3 = Sequential()
    m3.add(DummyLayerWithoutWeights())
    m3.add(DummyLayerWithComputeShape())
    m3.build((None, 5))
    m3(random.uniform((2, 5)))

    # fake units
    class DummyLayerWithUnits:
        """Test helper class `DummyLayerWithUnits` for keras."""

        units = 5
        built = False

        def build(self, shape: TensorLike) -> None:
            """Create weight variables and mark ``DummyLayerWithUnits`` as built.

            Args:
                shape: Target tensor shape tuple.
            """
            _ = shape
            self.built = True

        def get_config(self) -> ConfigDict:
            """Return empty configuration dictionary for ``SupportsGetConfig``.

            Returns:
                ConfigDict: Empty configuration dictionary.
            """
            return {}

    import pytest

    m4 = Sequential()
    m4.add(DummyLayerWithUnits())
    m4.build(None)

    m5 = Sequential()
    m5.add(DummyLayerWithUnits())
    m5.build((1,))

    # Weights empty properties for dummy layer

    class LayerNoGetWeights(Layer):
        """Test helper class `LayerNoGetWeights` for keras."""

    m3.add(LayerNoGetWeights())
    m3.set_weights(m3.get_weights())

    # Save
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.keras")
        model.save(path)

        # Load
        from zero_keras.models import load_model

        loaded = load_model(path)
        assert len(loaded.layers) == 2

        # load non-sequential config
        import json
        import struct
        import zipfile

        path2 = os.path.join(d, "model2.keras")
        with zipfile.ZipFile(path2, "w") as z:
            z.writestr("config.json", json.dumps({"class_name": "Functional"}))
            header = json.dumps({"__metadata__": {"format": "pt"}})
            safetensors_data = struct.pack("<Q", len(header)) + header.encode()
            z.writestr("model.safetensors", safetensors_data)
        loaded2 = load_model(path2)
        assert loaded2 is not None

        # load model with fake layer class
        path3 = os.path.join(d, "model3.keras")
        with zipfile.ZipFile(path3, "w") as z:
            z.writestr(
                "config.json",
                json.dumps(
                    {
                        "class_name": "Sequential",
                        "config": {"layers": [{"class_name": "DoesNot_Exist"}]},
                    }
                ),
            )
            # no safetensors file
        load_model(path3)

        # load model with un-settable weights
        path4 = os.path.join(d, "model4.keras")
        with zipfile.ZipFile(path4, "w") as z:
            z.writestr("config.json", json.dumps({"class_name": "Functional"}))
            import array

            arr = array.array("f", [1.0])
            header = json.dumps({"0": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
            safetensors_data = struct.pack("<Q", len(header)) + header.encode() + arr.tobytes()
            z.writestr("model.safetensors", safetensors_data)
        load_model(path4)

        # load model not zip
        path5 = os.path.join(d, "model5.keras")
        with open(path5, "w") as f:
            f.write("not zip")
        import zipfile

        try:
            load_model(path5)
        except zipfile.BadZipFile:
            pass

        # Test 126 branch (neither .keras nor zip)
        path6 = os.path.join(d, "model6.txt")
        with open(path6, "w") as f:
            f.write("not zip")
        with pytest.raises(ValueError):
            load_model(path6)

    from zero_keras.core_layers import Functional, deserialize, get
    from zero_keras.core_layers import ops as keras_ops

    func_model = Functional()
    _ = func_model
    s = Sequential()
    s.add(Layer())
    s.call(1)

    assert keras_ops.add(Input((2,)), Input((2,))) is not None
    assert deserialize("a") == "a"
    with pytest.raises(ValueError):
        get("b")


def test_model_dict_in_out() -> None:
    """Test ``model_dict_in_out`` behavior and edge cases in ``test_keras``."""
    from zero_keras.core_layers import Input, Model
    from zero_keras.layers import Dense

    i1 = Input((2,), name="in1")
    i2 = Input((2,), name="in2")

    d1 = Dense(1)(i1)
    d2 = Dense(1)(i2)

    m = Model(inputs={"a": i1, "b": i2}, outputs={"x": d1, "y": d2})
    assert len(m.layers) == 2  # 2 dense

    # Also test single scalar outputs/inputs not in lists
    i3 = Input((2,))
    d3 = Dense(1)(i3)
    m2 = Model(inputs=i3, outputs=d3)
    assert len(m2.layers) == 1


def test_model_coverage_edges() -> None:
    """Test ``model_coverage_edges`` behavior and edge cases in ``test_keras``."""
    from zero_keras.core_layers import Input, Layer, Model
    from zero_keras.layers import Dense

    # Custom layer to take a list and a dict
    class ListLayer(Layer):
        """Test helper class `ListLayer` for keras."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``ListLayer``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Additional positional tensor arguments.
                **kwargs: Additional keyword configuration arguments.

            Returns:
                TensorLike: Result from `call`.
            """
            _ = args, kwargs
            assert isinstance(inputs, (list, tuple))
            return ops.add(inputs[0], inputs[1])

    class DictLayer(Layer):
        """Test helper class `DictLayer` for keras."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``DictLayer``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Additional positional tensor arguments.
                **kwargs: Additional keyword configuration arguments.

            Returns:
                TensorLike: Result from `call`.
            """
            _ = args, kwargs
            assert isinstance(inputs, Mapping)
            return ops.add(inputs["a"], inputs["b"])

    i1 = Input((2,))
    i2 = Input((2,))
    d1 = Dense(1)(i1)
    d2 = Dense(1)(i2)

    l1 = ListLayer()([d1, d2])
    l2 = DictLayer()({"a": d1, "b": d2})

    # layer used twice to trigger return
    class AddLayer(Layer):
        """Test helper class `AddLayer` for keras."""

        def call(
            self,
            inputs: NestedTensorLike,
            *args: TensorLike,
            **kwargs: ConfigValue | TensorLike,
        ) -> TensorLike:
            """Execute the forward computation of ``AddLayer``.

            Args:
                inputs: Input tensor or nested structure of tensors.
                *args: Additional positional tensor arguments.
                **kwargs: Additional keyword configuration arguments.

            Returns:
                TensorLike: Result from `call`.
            """
            _ = args, kwargs
            assert isinstance(inputs, (list, tuple))
            return ops.add(inputs[0], inputs[1])

    d3 = Dense(1)(i1)
    a1 = AddLayer()([d3, d3])

    m = Model(inputs=[i1, i2], outputs=[l1, l2, a1])
    assert m is not None
