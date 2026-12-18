"""Targeted unit and branch coverage tests for losses, metrics, optimizers, models, and callbacks."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from zero_keras import callbacks, layers, losses, metrics, models, ops, optimizers
from zero_keras.core_layers import Variable
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import ConfigValue, TensorIndex, TensorLike


def test_losses_remaining_coverage() -> None:
    """Cover remaining label_smoothing validation and serialize/get branches in ``losses.py``."""
    with pytest.raises(ValueError):
        losses.BinaryCrossentropy(label_smoothing=1.5)
    with pytest.raises(ValueError):
        losses.BinaryFocalCrossentropy(label_smoothing=-0.1)
    with pytest.raises(ValueError):
        losses.CategoricalCrossentropy(label_smoothing=2.0)
    with pytest.raises(ValueError):
        losses.CategoricalFocalCrossentropy(label_smoothing=-0.5)

    assert losses.serialize(None) is None
    assert isinstance(losses.serialize(losses.MeanSquaredError()), dict)
    assert losses.get("unknown_loss_xyz") == "unknown_loss_xyz"
    assert losses.get(123) == 123
    assert isinstance(
        losses.deserialize("custom_mse", custom_objects={"custom_mse": losses.MeanSquaredError}),
        losses.MeanSquaredError,
    )
    assert losses.deserialize("custom_val", custom_objects={"custom_val": "val_obj"}) == "val_obj"
    assert isinstance(
        losses.deserialize(
            {"class_name": "CustomLoss", "config": {}},
            custom_objects={"CustomLoss": losses.MeanAbsoluteError},
        ),
        losses.MeanAbsoluteError,
    )
    assert losses.deserialize(
        {"class_name": "CustomLossVal", "config": {}},
        custom_objects={"CustomLossVal": "not_callable"},
    ) == {"class_name": "CustomLossVal", "config": {}}

    assert losses.deserialize({"class_name": "MeanSquaredError", "config": "not_a_dict"}) == {
        "class_name": "MeanSquaredError",
        "config": "not_a_dict",
    }
    yt_s = ops.convert_to_tensor([[1], [2]], dtype="int32")
    yp_s = ops.convert_to_tensor([[0.1, 0.8, 0.1], [0.1, 0.2, 0.7]], dtype="float32")
    assert losses.sparse_categorical_crossentropy(yt_s, yp_s, ignore_class=2).shape == (2,)
    base_loss = losses.Loss()
    assert base_loss(ops.ones((2,)), ops.ones((2,))) is not None
    prebound_loss_cfg = {"class_name": "CustomLoss", "config": {}}
    assert isinstance(
        losses.deserialize(
            prebound_loss_cfg,
            custom_objects={"CustomLoss": losses.MeanAbsoluteError},
        ),
        losses.MeanAbsoluteError,
    )
    ell_index: TensorIndex = Ellipsis
    tuple_ell_index: TensorIndex = (Ellipsis, slice(None))
    assert ops.ones((2, 3))[ell_index].shape == (2, 3)
    assert ops.ones((2, 3))[tuple_ell_index].shape == (2, 3)


def test_metrics_remaining_coverage() -> None:
    """Cover remaining metric_type, curve, average, CategoricalCrossentropy, and serialize/get branches in ``metrics.py``."""
    with pytest.raises(ValueError):
        metrics._ConfusionMatrixMetric(thresholds=0.5, metric_type="BAD")

    m_cm = metrics.TruePositives(thresholds=[0.3, 0.7])
    m_cm.metric_type = "INVALID"
    with pytest.raises(ValueError):
        m_cm.update_state([1, 0], [0.8, 0.2])

    m_cm_single = metrics.TruePositives(thresholds=0.5)
    m_cm_single.metric_type = "INVALID"
    with pytest.raises(ValueError):
        m_cm_single.update_state([1, 0], [0.8, 0.2])

    m_auc = metrics.AUC()
    m_auc.curve = "INVALID_CURVE"
    with pytest.raises(ValueError):
        m_auc.result()

    with pytest.raises(ValueError):
        metrics.FBetaScore(num_classes=2, average="invalid_avg")

    assert metrics.serialize(None) is None
    assert isinstance(metrics.serialize(metrics.Accuracy()), dict)
    assert metrics.get("unknown_metric_xyz") == "unknown_metric_xyz"
    assert metrics.get(123) == 123
    assert isinstance(metrics.get("Accuracy"), metrics.Accuracy)
    assert metrics.get("IoU") == "IoU"
    assert isinstance(metrics.get("mae"), metrics.MeanAbsoluteError)
    assert isinstance(
        metrics.deserialize("custom_acc", custom_objects={"custom_acc": metrics.Accuracy}),
        metrics.Accuracy,
    )
    assert metrics.deserialize("custom_val", custom_objects={"custom_val": "val_obj"}) == "val_obj"
    assert isinstance(
        metrics.deserialize(
            {"class_name": "CustomMetric", "config": {}},
            custom_objects={"CustomMetric": metrics.MeanSquaredError},
        ),
        metrics.MeanSquaredError,
    )
    prebound_metric_cfg = {"class_name": "CustomMetric", "config": {}}
    assert isinstance(
        metrics.deserialize(
            prebound_metric_cfg,
            custom_objects={"CustomMetric": metrics.MeanSquaredError},
        ),
        metrics.MeanSquaredError,
    )
    assert metrics.deserialize(
        {"class_name": "CustomMetricVal", "config": {}},
        custom_objects={"CustomMetricVal": "not_callable"},
    ) == {"class_name": "CustomMetricVal", "config": {}}

    assert metrics.deserialize({"class_name": "Accuracy", "config": "not_a_dict"}) == {
        "class_name": "Accuracy",
        "config": "not_a_dict",
    }
    mean_m = metrics.Mean()
    mean_m.update_state(ops.ones((2, 3)), sample_weight=ops.ones((2,)))
    assert mean_m.result() is not None
    cc_m = metrics.ConcordanceCorrelation()
    cc_m.update_state([[1.0, 2.0]], [[1.0, 2.0]], sample_weight=[1.0])
    pc_m = metrics.PearsonCorrelation()
    pc_m.update_state([[1.0, 2.0]], [[1.0, 2.0]], sample_weight=[1.0])

    cce_m = metrics.CategoricalCrossentropy()
    yt = ops.convert_to_tensor([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    yp = ops.convert_to_tensor([[0.9, 0.1], [0.2, 0.8]], dtype="float32")
    cce_m.update_state(yt, yp)
    cce_m.update_state(yt, yp, sample_weight=[1.0, 0.5])
    assert cce_m.result() is not None

    for m_cls in [
        metrics.CosineSimilarity,
        metrics.MeanAbsoluteError,
        metrics.MeanAbsolutePercentageError,
        metrics.MeanSquaredError,
        metrics.MeanSquaredLogarithmicError,
        metrics.Hinge,
        metrics.SquaredHinge,
        metrics.CategoricalHinge,
        metrics.RootMeanSquaredError,
        metrics.KLDivergence,
        metrics.Poisson,
    ]:
        inst = m_cls()
        inst.update_state(yt, yp, sample_weight=[1.0, 0.5])
        assert inst.result() is not None


def test_optimizers_remaining_coverage() -> None:
    """Cover remaining Optimizer methods and new optimizer classes in ``optimizers/__init__.py``."""
    opt = optimizers.Optimizer(learning_rate=0.01)
    v = Variable("zeros", shape=(2,))
    opt.assign(v, ops.ones((2,)))
    opt.assign_add(v, ops.ones((2,)))
    opt.assign_sub(v, ops.ones((2,)))
    opt.exclude_from_weight_decay(var_list=[v], var_names=["w"])
    opt.exclude_from_weight_decay(var_list=None, var_names=None)

    opt.variables = [v]
    from ml_switcheroo_compiler.core.dtype import DType

    opt.add_variable(shape=(2,), dtype=DType.Float32)
    store: dict[str, TensorLike] = {}
    opt.save_own_variables(store)
    assert "0" in store
    opt.load_own_variables({"0": ops.zeros((2,)), "other": ops.ones((2,))})
    opt.load_own_variables({})
    opt.set_weights([ops.ones((2,))])
    opt.update_step(ops.ones((2,)), v, 0.01)

    adam = optimizers.Adam()
    adam.build([v])
    adam.build([v])

    sgd = optimizers.SGD()
    sgd.build([v])
    sgd.build([v])

    lso_plain = optimizers.LossScaleOptimizer(inner_optimizer="not_an_opt_obj")
    lso_plain.apply_gradients([(ops.ones((2,)), v)])

    om = optimizers.OptimizerMap(default_optimizer=opt, optimizer_map={"dense": opt})
    assert om.default_optimizer is opt
    mo = optimizers.MultiOptimizer(optimizer_map=om)
    assert mo.optimizer_map is om
    sf = optimizers.ScheduleFreeAdamW(learning_rate=0.002, warmup_steps=5)
    assert sf.warmup_steps == 5
    assert optimizers.deserialize(123) == 123
    assert optimizers.deserialize({"class_name": "UnknownOpt", "config": {}}) == {
        "class_name": "UnknownOpt",
        "config": {},
    }
    assert isinstance(optimizers.get("Adam"), optimizers.Adam)
    assert isinstance(optimizers.get("rmsprop"), optimizers.RMSprop)
    assert optimizers.get("LossScaleOptimizer") == "LossScaleOptimizer"
    assert isinstance(
        optimizers.deserialize("custom_opt", custom_objects={"custom_opt": optimizers.SGD}),
        optimizers.SGD,
    )
    assert (
        optimizers.deserialize("custom_val", custom_objects={"custom_val": "val_obj"}) == "val_obj"
    )
    assert isinstance(
        optimizers.deserialize(
            {"class_name": "CustomOpt", "config": {}},
            custom_objects={"CustomOpt": optimizers.AdamW},
        ),
        optimizers.AdamW,
    )
    assert optimizers.deserialize(
        {"class_name": "CustomOptVal", "config": {}},
        custom_objects={"CustomOptVal": "not_callable"},
    ) == {"class_name": "CustomOptVal", "config": {}}

    with pytest.raises(ValueError):
        layers.Attention(score_mode="invalid_mode")
    attn_concat = layers.Attention(use_scale=True, score_mode="concat", dropout=0.2, causal=True)
    q_t = ops.ones((2, 3, 4), dtype="float32")
    mask_t = [ops.ones((2, 3), dtype="float32"), ops.ones((2, 3), dtype="float32")]
    assert as_eager_tensor(attn_concat([q_t, q_t], mask=mask_t, training=True)).shape == (2, 3, 4)

    add_attn = layers.AdditiveAttention(use_scale=True, dropout=0.2, causal=True)
    assert as_eager_tensor(add_attn([q_t, q_t], mask=mask_t, training=True)).shape == (2, 3, 4)

    mha_d = layers.MultiHeadAttention(num_heads=2, key_dim=2, dropout=0.2)
    mha_d.build([(2, 3, 4), (2, 3, 4), (2, 3, 4)])
    assert as_eager_tensor(mha_d(q_t, q_t, training=True)).shape == (2, 3, 4)

    gqa_d = layers.GroupQueryAttention(head_dim=2, num_query_heads=4, num_key_value_heads=2)
    gqa_d.build([(2, 3, 4), (2, 3, 4), (2, 3, 4)])

    assert optimizers.deserialize({"class_name": "Adam", "config": "not_a_dict"}) == {
        "class_name": "Adam",
        "config": "not_a_dict",
    }
    rh = layers.RandomHeight(factor=(0.1, 0.2), seed=1)
    assert as_eager_tensor(rh(ops.ones((2, 8, 8, 3)), training=True)).shape[0] == 2
    assert as_eager_tensor(rh(ops.ones((2, 8)), training=True)).shape == (2, 8)
    rh_f = layers.RandomHeight(factor=0.2, seed=1)
    assert as_eager_tensor(rh_f(ops.ones((2, 8, 8, 3)), training=True)).shape[0] == 2
    rw = layers.RandomWidth(factor=(0.1, 0.2), seed=1)
    assert as_eager_tensor(rw(ops.ones((2, 8, 8, 3)), training=True)).shape[0] == 2
    assert as_eager_tensor(rw(ops.ones((2, 8)), training=True)).shape == (2, 8)
    rw_f = layers.RandomWidth(factor=0.2, seed=1)
    assert as_eager_tensor(rw_f(ops.ones((2, 8, 8, 3)), training=True)).shape[0] == 2
    rz = layers.RandomZoom(height_factor=0.1)
    assert as_eager_tensor(rz(ops.ones((2, 8)), training=True)).shape == (2, 8)


def test_models_and_callbacks_remaining_coverage(tmp_path: Path) -> None:
    """Cover remaining edge branches in ``models.py`` and ``callbacks/callbacks.py``.

    Args:
        tmp_path: Temporary directory fixture.
    """
    # models.load_model with Lambda in safe_mode=True
    bad_keras = tmp_path / "lambda.keras"
    with zipfile.ZipFile(bad_keras, "w") as z:
        z.writestr(
            "config.json",
            json.dumps({"class_name": "Lambda", "config": {}}),
        )
    with pytest.raises(ValueError):
        models.load_model(bad_keras, safe_mode=True)

    # model_from_json with Lambda inside Functional layers in safe_mode=True
    func_lambda_json = json.dumps(
        {
            "class_name": "Functional",
            "config": {
                "name": "m",
                "layers": [{"name": "l1", "class_name": "Lambda", "config": {}}],
                "input_layers": [],
                "output_layers": [],
            },
        }
    )
    with pytest.raises(ValueError):
        models.model_from_json(func_lambda_json, safe_mode=True)

    # Sequential.from_config with non-list layers and non-dict entry and unknown class
    models.Sequential.from_config({"name": "s", "layers": "not_a_list"})
    models.Sequential.from_config(
        {"name": "s", "layers": ["not_a_dict", {"class_name": "UnknownXYZ", "config": {}}]}
    )

    # Sequential.get_config & _default_clone_function with layer lacking get_config
    class NoConfigLayer:
        """Layer stub without ``get_config`` satisfying ``SupportsShapeAndDType``."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return empty shape tuple.

            Returns:
                tuple[int, ...]: Empty shape tuple.
            """
            return ()

        @property
        def dtype(self) -> str:
            """Return float32 dtype string.

            Returns:
                str: Dtype name.
            """
            return "float32"

    no_cfg: TensorLike = NoConfigLayer()
    s_nc = models.Sequential([no_cfg])
    assert s_nc.get_config() is not None
    assert models._default_clone_function(no_cfg) is no_cfg

    # clone_model with unmatched layer name
    inp = layers.Input(shape=(2,), name="in1")
    out = layers.Dense(2, name="d1")(inp)
    fm = models.Functional(inputs=inp, outputs=out)
    for lyr in fm.layers:
        if isinstance(lyr, layers.Layer):
            lyr._name = "renamed_layer"
    try:
        models.clone_model(fm)
    except KeyError:
        pass

    # save_model on object without .save attribute
    class NoSaveModel:
        """Model stub without ``save`` method satisfying ``SupportsShapeAndDType``."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return empty shape tuple.

            Returns:
                tuple[int, ...]: Empty shape tuple.
            """
            return ()

        @property
        def dtype(self) -> str:
            """Return float32 dtype string.

            Returns:
                str: Dtype name.
            """
            return "float32"

    from unittest import mock

    no_save: TensorLike = NoSaveModel()
    with mock.patch.object(models.Model, "save"):
        models.save_model(no_save, tmp_path / "nosave.keras")

    # model_from_json with multi-input layer connection group and non-list layer_configs
    models.model_from_json(
        json.dumps(
            {
                "class_name": "Functional",
                "config": {"layers": "not_a_list", "input_layers": [], "output_layers": []},
            }
        )
    )
    multi_json = json.dumps(
        {
            "class_name": "Functional",
            "config": {
                "name": "m_multi",
                "layers": [
                    {
                        "name": "i1",
                        "class_name": "InputLayer",
                        "config": {"batch_input_shape": [None, 2], "dtype": "float32"},
                        "inbound_nodes": [],
                    },
                    {
                        "name": "i2",
                        "class_name": "InputLayer",
                        "config": {"batch_input_shape": [None, 2], "dtype": "float32"},
                        "inbound_nodes": [],
                    },
                    {
                        "name": "add_l",
                        "class_name": "Add",
                        "config": {"name": "add_l"},
                        "inbound_nodes": [[["i1", 0, 0, {}], ["i2", 0, 0, {}]]],
                    },
                ],
                "input_layers": [["i1", 0, 0], ["i2", 0, 0]],
                "output_layers": [["add_l", 0, 0]],
            },
        }
    )
    reconstructed = models.model_from_json(multi_json)
    assert isinstance(reconstructed, models.Functional)
    assert isinstance(
        models.model_from_json(json.dumps({"class_name": "UnknownModelType"})),
        models.Model,
    )

    # callbacks remaining lines/branches
    cb_base = callbacks.Callback()
    cb_base.model = "my_model"
    assert cb_base.model == "my_model"

    hist = callbacks.History()
    hist.model = "hist_model"
    assert hist.model == "hist_model"

    mc_max = callbacks.ModelCheckpoint(
        filepath=str(tmp_path / "ckpt.keras"),
        monitor="val_acc",
        save_best_only=True,
        mode="max",
    )
    mc_max.model = models.Sequential([layers.Dense(2)])
    mc_max.on_train_begin()
    mc_max.on_epoch_end(0, logs={})  # current is None -> line 398
    mc_max.on_epoch_end(0, logs={"val_acc": 0.9})  # mode="max" -> line 403

    es = callbacks.EarlyStopping(monitor="val_acc", mode="max")
    es.model = models.Sequential([layers.Dense(2)])
    assert es.model is not None
    es.on_train_begin()
    es.on_epoch_end(0, logs={})
    es.on_epoch_end(0, logs={"val_acc": 0.8})

    ton = callbacks.TerminateOnNaN()
    ton.on_batch_end(0, logs={})  # loss is None

    csv_path = tmp_path / "log.csv"
    csv_cb = callbacks.CSVLogger(str(csv_path))
    csv_cb.on_train_begin()
    csv_cb.on_epoch_end(0, logs={"loss": 0.5})
    import gc

    del csv_cb
    gc.collect()  # closes open csv_file -> line 978
    csv_cb_no_file = callbacks.CSVLogger(str(csv_path))
    csv_cb_no_file.on_train_end()  # csv_file is None

    rlr = callbacks.ReduceLROnPlateau(monitor="val_loss", patience=1, cooldown=2, min_lr=0.1)
    assert rlr.get_monitor_value({"val_loss": 0.4}) == 0.4  # line 990

    class OptStub:
        """Optimizer stub with learning_rate."""

        learning_rate: TensorLike = 0.05

    class ModelWithOpt:
        """Model stub with optimizer."""

        stop_training: bool = False
        optimizer: OptStub | TensorLike | ConfigValue = OptStub()

    rlr.model = ModelWithOpt()
    rlr.on_train_begin()
    rlr.on_epoch_end(0, logs={"val_loss": 1.0})
    rlr.on_epoch_end(1, logs={"val_loss": 1.5})

    rlr.model = "no_opt"
    rlr.on_epoch_end(2, logs={"val_loss": 2.0})

    rlr.cooldown_counter = 2
    rlr.on_epoch_end(3, logs={"val_loss": 2.5})

    bar = callbacks.BackupAndRestore(backup_dir=str(tmp_path / "backup"), delete_checkpoint=False)
    bar.on_train_begin()
    bar.on_train_end()
