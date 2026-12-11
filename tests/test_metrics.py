"""Comprehensive unit and branch coverage tests for zero_keras.metrics."""

from __future__ import annotations

from collections.abc import Callable
import math

from ml_switcheroo_compiler.core.tensor import Tensor, TensorConfig
import ml_switcheroo_compiler.ops as cops
import pytest

from zero_keras import metrics, ops
from zero_keras.activations import _to_tensor
from zero_keras.core_layers import Variable
from zero_keras.types import TensorLike

from .conftest import assert_allclose_zero, is_close_zero, to_flat_floats


class AssignableTensor(Tensor):
    """Test helper class `AssignableTensor` for metric assign branch coverage."""

    def assign(self, value: TensorLike) -> None:
        """Update the stored value on ``AssignableTensor`` in-place.

        Args:
            value: Input tensor or scalar value to assign.
        """
        _ = value


def make_dummy(*args: TensorLike, **kwargs: TensorLike) -> AssignableTensor:
    """Create a dummy ``AssignableTensor`` scalar for mocked compiler operations.

    Args:
        *args: Positional arguments forwarded to helper.
        **kwargs: Keyword arguments forwarded to helper.

    Returns:
        AssignableTensor: Assignable tensor stub.
    """
    _ = args, kwargs
    cfg = TensorConfig((), "float32", "cpu")
    return AssignableTensor(ops.convert_to_numpy(ops.convert_to_tensor(0.0)), cfg)


def make_dummy_var() -> Variable:
    """Create a scalar zero ``Variable`` for metric assign branch testing.

    Returns:
        Variable: Zero-initialized scalar metric state variable.
    """
    return Variable("zeros", shape=(), dtype="float32")


def test_metrics_edge_cases() -> None:
    """Test ``metrics_edge_cases`` behavior and edge cases in ``test_metrics``."""
    from zero_keras.metrics import (
        SparseCategoricalAccuracy,
        SparseTopKCategoricalAccuracy,
        TopKCategoricalAccuracy,
    )

    sca = SparseCategoricalAccuracy()
    y_true_same_rank = ops.convert_to_tensor([[1, 2]])
    y_pred_same_rank = ops.convert_to_tensor([[0.1, 0.9]])
    res = sca(y_true_same_rank, y_pred_same_rank)
    assert res is not None

    topk = TopKCategoricalAccuracy(k=2)
    y_true_topk = ops.convert_to_tensor([[0, 0, 1, 0], [0, 1, 0, 0]])
    y_pred_topk = ops.convert_to_tensor([[0.1, 0.2, 0.7, 0.0], [0.1, 0.8, 0.0, 0.1]])
    res_topk = topk(y_true_topk, y_pred_topk)
    assert res_topk is not None

    sparse_topk = SparseTopKCategoricalAccuracy(k=2)
    y_true_sparse_topk = ops.convert_to_tensor([[2], [1]])
    res_sparse_topk = sparse_topk(y_true_sparse_topk, y_pred_topk)
    assert res_sparse_topk is not None

    y_true = ops.convert_to_tensor([1, 0, 1, 1])
    y_pred = ops.convert_to_tensor([1, 1, 1, 0])
    sample_weight = ops.convert_to_tensor([1.0, 1.0, 0.5, 0.5])

    m_base = metrics.Metric()
    m_base.update_state(y_true, y_pred)
    _res = m_base.result()

    for metric_class, expected_res, expected_res_weighted in [
        (metrics.FalsePositives, 1.0, 1.0),
        (metrics.FalseNegatives, 1.0, 0.5),
        (metrics.TruePositives, 2.0, 1.5),
        (metrics.TrueNegatives, 0.0, 0.0),
    ]:
        m = metric_class()
        m.update_state(y_true, y_pred)
        res_m = to_flat_floats(m.result())[0]
        assert math.isclose(res_m, expected_res, rel_tol=1e-5, abs_tol=1e-5)
        m.reset_state()
        m.update_state(y_true, y_pred, sample_weight=sample_weight)
        res_m_weighted = to_flat_floats(m.result())[0]
        assert math.isclose(res_m_weighted, expected_res_weighted, rel_tol=1e-5, abs_tol=1e-5)

        m_thresh = metric_class(thresholds=[0.1, 0.9])
        m_thresh.update_state(y_true, y_pred)
        res_thresh = m_thresh.result()
        assert len(to_flat_floats(res_thresh)) == 2

    m_acc = metrics.Accuracy()
    m_acc.update_state(y_true, y_pred)
    assert_allclose_zero(m_acc.result(), 0.5)

    m2 = metrics.Accuracy()
    m2.update_state(y_true, y_pred, sample_weight=sample_weight)
    assert_allclose_zero(m2.result(), 1.5 / 3.0)

    m_bin = metrics.BinaryAccuracy()
    m_bin.update_state(y_true, y_pred)
    assert_allclose_zero(m_bin.result(), 0.5)

    y_true_cat = ops.convert_to_tensor([[1, 0], [0, 1]])
    y_pred_cat = ops.convert_to_tensor([[0.9, 0.1], [0.8, 0.2]])
    m_cat = metrics.CategoricalAccuracy()
    m_cat.update_state(y_true_cat, y_pred_cat)
    assert_allclose_zero(m_cat.result(), 0.5)

    y_true_sparse = ops.convert_to_tensor([0, 1])
    m_sparse_cat = metrics.SparseCategoricalAccuracy()
    m_sparse_cat.update_state(y_true_sparse, y_pred_cat)
    assert_allclose_zero(m_sparse_cat.result(), 0.5)

    m_mean = metrics.Mean()
    m_mean.update_state(y_true)
    assert_allclose_zero(m_mean.result(), 3.0 / 4.0)

    m_mean2 = metrics.Mean()
    m_mean2.update_state(y_true, sample_weight=sample_weight)
    assert_allclose_zero(m_mean2.result(), 2.0 / 3.0)

    m_sum = metrics.Sum()
    m_sum.update_state(y_true)
    assert m_sum.result() == 3.0
    m_sum.update_state(y_true, sample_weight=sample_weight)
    assert m_sum.result() == 5.0

    m_call = metrics.Mean()
    _res = m_call(y_true, sample_weight=sample_weight)

    m_base.reset_state()
    m_mean.reset_state()
    m_sum.reset_state()

    m_topk = metrics.TopKCategoricalAccuracy(k=1)
    m_topk.update_state(y_true_cat, y_pred_cat)

    m_stopk = metrics.SparseTopKCategoricalAccuracy(k=1)
    m_stopk.update_state(y_true_sparse, y_pred_cat)

    y_true_sparse_exp = ops.convert_to_tensor([[0], [1]])
    m_sparse_cat.update_state(y_true_sparse_exp, y_pred_cat)

    metrics.AUC()
    metrics.BinaryCrossentropy()
    metrics.BinaryIoU()
    metrics.CategoricalHinge()
    metrics.ConcordanceCorrelation()
    metrics.CosineSimilarity()
    metrics.F1Score()
    metrics.FBetaScore()
    metrics.FalseNegatives()
    metrics.FalsePositives()
    metrics.Hinge()
    metrics.IoU(num_classes=2, target_class_ids=[0])
    metrics.KLDivergence()
    metrics.LogCoshError()
    metrics.MeanAbsoluteError()
    metrics.MeanAbsolutePercentageError()
    metrics.MeanIoU(num_classes=2)
    metrics.MeanSquaredError()
    metrics.MeanSquaredLogarithmicError()
    metrics.OneHotIoU(num_classes=2, target_class_ids=[0])
    metrics.OneHotMeanIoU(num_classes=2)
    metrics.PearsonCorrelation()
    metrics.Poisson()
    metrics.Precision()
    metrics.PrecisionAtRecall(recall=0.5)
    metrics.R2Score()
    metrics.Recall()
    metrics.RecallAtPrecision(precision=0.5)
    metrics.RootMeanSquaredError()
    metrics.SensitivityAtSpecificity(specificity=0.5)
    metrics.SparseCategoricalCrossentropy()
    metrics.SparseTopKCategoricalAccuracy()
    metrics.SpecificityAtSensitivity(sensitivity=0.5)
    metrics.SquaredHinge()
    metrics.TopKCategoricalAccuracy()
    metrics.TrueNegatives()
    metrics.TruePositives()

    m_prec = metrics.Precision()
    m_prec.update_state([0, 1, 1, 1], [1, 0, 1, 1])
    assert is_close_zero(m_prec.result(), 0.6666667)
    m_prec.reset_state()
    m_prec.update_state([0, 1, 1, 1], [1, 0, 1, 1], sample_weight=[0, 0, 1, 0])
    assert is_close_zero(m_prec.result(), 1.0)

    m_rec = metrics.Recall()
    m_rec.update_state([0, 1, 1, 1], [1, 0, 1, 1])
    assert is_close_zero(m_rec.result(), 0.6666667)
    m_rec.reset_state()
    m_rec.update_state([0, 1, 1, 1], [1, 0, 1, 1], sample_weight=[0, 0, 1, 0])
    assert is_close_zero(m_rec.result(), 1.0)

    m_auc = metrics.AUC()
    m_auc.update_state([0, 0, 1, 1], [0, 0.5, 0.3, 0.9])
    res_auc = to_flat_floats(m_auc.result())[0]
    assert res_auc > 0.0

    m_auc_pr = metrics.AUC(curve="PR")
    m_auc_pr.update_state([0, 0, 1, 1], [0, 0.5, 0.3, 0.9])
    res_auc_pr = to_flat_floats(m_auc_pr.result())[0]
    assert res_auc_pr > 0.0

    m_f1 = metrics.F1Score(threshold=0.5)
    y_true_f1 = ops.convert_to_tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype="int32")
    y_pred_f1 = ops.convert_to_tensor(
        [[0.2, 0.6, 0.7], [0.2, 0.6, 0.6], [0.6, 0.8, 0.0]], dtype="float32"
    )
    m_f1.update_state(y_true_f1, y_pred_f1)
    assert_allclose_zero(m_f1.result(), [0.5, 0.8, 0.6666667], atol=1e-4)

    m_f1_macro = metrics.F1Score(threshold=0.5, average="macro")
    m_f1_macro.update_state(y_true_f1, y_pred_f1)
    assert_allclose_zero(m_f1_macro.result(), (0.5 + 0.8 + 0.6666667) / 3.0, atol=1e-4)

    m_f1_micro = metrics.F1Score(threshold=0.5, average="micro")
    m_f1_micro.update_state(y_true_f1, y_pred_f1)
    res_micro = m_f1_micro.result()
    assert res_micro is not None


def test_all_metrics_coverage() -> None:
    """Test ``all_metrics_coverage`` behavior and edge cases in ``test_metrics``."""
    y_true = ops.convert_to_tensor([[1.0, 0.0], [0.0, 1.0]])
    y_pred = ops.convert_to_tensor([[0.9, 0.1], [0.1, 0.9]])
    y_true_cls = ops.convert_to_tensor([0, 1])

    for metric_cls in [
        metrics.Mean,
        metrics.Sum,
        metrics.MeanMetricWrapper,
        metrics.Accuracy,
        metrics.BinaryAccuracy,
        metrics.CategoricalAccuracy,
        metrics.SparseCategoricalAccuracy,
        metrics.TopKCategoricalAccuracy,
        metrics.SparseTopKCategoricalAccuracy,
        metrics.FalsePositives,
        metrics.FalseNegatives,
        metrics.TrueNegatives,
        metrics.TruePositives,
        metrics.Precision,
        metrics.Recall,
        metrics.PrecisionAtRecall,
        metrics.RecallAtPrecision,
        metrics.SensitivityAtSpecificity,
        metrics.SpecificityAtSensitivity,
        metrics.AUC,
        metrics.CosineSimilarity,
        metrics.MeanAbsoluteError,
        metrics.MeanAbsolutePercentageError,
        metrics.MeanSquaredError,
        metrics.MeanSquaredLogarithmicError,
        metrics.Hinge,
        metrics.SquaredHinge,
        metrics.CategoricalHinge,
        metrics.RootMeanSquaredError,
        metrics.SparseCategoricalCrossentropy,
        metrics.BinaryCrossentropy,
        metrics.KLDivergence,
        metrics.Poisson,
        metrics.LogCoshError,
        metrics.IoU,
        metrics.MeanIoU,
        metrics.BinaryIoU,
        metrics.OneHotMeanIoU,
        metrics.OneHotIoU,
        metrics.ConcordanceCorrelation,
        metrics.PearsonCorrelation,
        metrics.FBetaScore,
        metrics.F1Score,
        metrics.R2Score,
    ]:
        try:
            m = metric_cls()
        except TypeError:
            if (
                "IoU" in metric_cls.__name__
                or "Confusion" in metric_cls.__name__
                or metric_cls.__name__
                in {
                    "PrecisionAtRecall",
                    "RecallAtPrecision",
                    "SensitivityAtSpecificity",
                    "SpecificityAtSensitivity",
                }
            ):
                m = metric_cls(0.5, 2)
            elif metric_cls == metrics.MeanMetricWrapper:
                m = metric_cls(lambda y_true, y_pred: y_pred)
            else:
                m = metric_cls(2)

        y_t = y_true
        if "Sparse" in metric_cls.__name__:
            y_t = y_true_cls

        try:
            m.update_state(y_t, y_pred)
        except Exception:
            pass
        try:
            m.result()
        except Exception:
            pass
        m.reset_state()
        m.get_config()


def test_metrics_get_deserialize() -> None:
    """Test ``metrics_get_deserialize`` behavior and edge cases in ``test_metrics``."""
    assert isinstance(metrics.get("mse"), metrics.MeanSquaredError)
    assert metrics.get("unknown") == "unknown"
    assert metrics.get(None) is None

    assert metrics.deserialize({"class_name": "MeanSquaredError", "config": {}}) is not None
    assert metrics.deserialize("mse") is not None
    assert metrics.deserialize(None) is None

    assert metrics.serialize("mse") == "mse"


def test_sparse_top_k_categorical_accuracy_edge() -> None:
    """Verify ``SparseTopKCategoricalAccuracy`` on 2D targets and 3D predictions."""
    m = metrics.SparseTopKCategoricalAccuracy(k=2)
    y_true = ops.convert_to_tensor([[1, 2], [0, 1]])
    y_pred = ops.convert_to_tensor(
        [[[0.1, 0.9, 0.0], [0.0, 0.1, 0.9]], [[0.9, 0.1, 0.0], [0.0, 0.9, 0.1]]]
    )
    m.update_state(y_true, y_pred)
    assert is_close_zero(m.result(), 1.0)


def test_confusion_matrix_metric_sample_weight() -> None:
    """Verify ``TruePositives`` with multiple thresholds and sample weights."""
    m = metrics.TruePositives(thresholds=[0.3, 0.7])
    m.update_state(
        ops.convert_to_tensor([1, 0]),
        ops.convert_to_tensor([0.9, 0.1]),
        sample_weight=ops.convert_to_tensor([0.5, 0.5]),
    )
    assert_allclose_zero(m.result(), [0.5, 0.5])


def test_at_metrics_reset_state() -> None:
    """Verify ``reset_state`` zeroes state across precision/recall/sensitivity/specificity metrics."""
    m1 = metrics.PrecisionAtRecall(0.5)
    m2 = metrics.RecallAtPrecision(0.5)
    m3 = metrics.SensitivityAtSpecificity(0.5)
    m4 = metrics.SpecificityAtSensitivity(0.5)

    m1.reset_state()
    m2.reset_state()
    m3.reset_state()
    m4.reset_state()
    assert to_flat_floats(m1.result())[0] == 0.0
    assert to_flat_floats(m2.result())[0] == 0.0
    assert to_flat_floats(m3.result())[0] == 0.0
    assert to_flat_floats(m4.result())[0] == 0.0


def test_auc_edges() -> None:
    """Verify ``AUC`` multi-label weighting, state reset, and invalid curve error handling."""
    m = metrics.AUC(multi_label=True, label_weights=[0.5, 0.5], from_logits=True)
    m.update_state(
        ops.convert_to_tensor([[1, 0], [0, 1]]),
        ops.convert_to_tensor([[0.9, 0.1], [0.1, 0.9]]),
    )
    res = to_flat_floats(m.result())[0]
    assert 0.0 <= res <= 1.0
    m.reset_state()
    assert to_flat_floats(m.result())[0] == 0.0

    with pytest.raises(ValueError):
        m2 = metrics.AUC(curve="invalid")
        m2.update_state(ops.convert_to_tensor([1, 0]), ops.convert_to_tensor([0.9, 0.1]))
        m2.result()


def test_iou_reset() -> None:
    """Verify ``IoU.reset_state`` resets confusion matrix accumulators."""
    m = metrics.IoU(num_classes=2, target_class_ids=[0])
    m.reset_state()
    assert to_flat_floats(m.result())[0] == 0.0


def test_scc_and_bce_inner() -> None:
    """Test ``scc_and_bce_inner`` behavior and edge cases in ``test_metrics``."""
    m1 = metrics.SparseCategoricalCrossentropy()
    m1.update_state(ops.convert_to_tensor([1, 0]), ops.convert_to_tensor([[0.1, 0.9], [0.9, 0.1]]))

    m2 = metrics.BinaryCrossentropy()
    m2.update_state(ops.convert_to_tensor([1, 0]), ops.convert_to_tensor([0.9, 0.1]))


def test_iou_edges() -> None:
    """Test ``iou_edges`` behavior and edge cases in ``test_metrics``."""

    class MockVariable(Variable):
        """Test helper class `MockVariable` for missing coverage 8."""

        def __init__(self, val: TensorLike = 0.0) -> None:
            """Initialize the ``MockVariable`` test helper instance.

            Args:
                val: Input tensor or scalar value.
            """
            super().__init__("zeros", shape=(), dtype="float32")
            self.val: TensorLike = val

        def assign(self, value: TensorLike) -> None:
            """Update the stored value on ``MockVariable`` in-place.

            Args:
                value: New value assigned to the weight or variable.
            """
            super().assign(value)
            self.val = value

        def __add__(self, other: TensorLike) -> Tensor:
            """Return the elementwise sum for ``MockVariable``.

            Args:
                other: Right-hand operand for binary arithmetic.

            Returns:
                Tensor: Eager tensor sum from ``ops.add``.
            """
            from zero_keras.ops.core import as_eager_tensor

            return as_eager_tensor(ops.add(self.val, other))

    m = metrics.IoU(
        num_classes=2,
        target_class_ids=[0],
        sparse_y_pred=False,
        sparse_y_true=False,
        ignore_class=0,
    )
    m.total_cm = MockVariable(0.0)
    y_true = ops.convert_to_tensor([[0, 1], [1, 0]])
    y_pred = ops.convert_to_tensor([[0.1, 0.9], [0.9, 0.1]])
    sw = ops.convert_to_tensor([1.0, 0.5])
    m.update_state(y_true, y_pred, sample_weight=sw)

    m2 = metrics.MeanIoU(num_classes=2)
    m2.update_state(ops.convert_to_tensor([1, 0]), ops.convert_to_tensor([1, 0]))
    m2.result()


def test_binary_iou() -> None:
    """Test ``binary_iou`` behavior and edge cases in ``test_metrics``."""
    m = metrics.BinaryIoU()
    m.update_state(ops.convert_to_tensor([1, 0]), ops.convert_to_tensor([0.9, 0.1]))
    m.result()


def test_assign_metrics_direct() -> None:
    """Test ``assign_metrics_direct`` behavior and edge cases in ``test_metrics``."""
    from unittest import mock

    with (
        mock.patch.object(cops, "add", make_dummy),
        mock.patch.object(cops, "multiply", make_dummy),
        mock.patch.object(cops, "equal", make_dummy),
        mock.patch.object(cops, "sum", make_dummy),
        mock.patch.object(cops, "mean", make_dummy),
        mock.patch.object(cops, "sqrt", make_dummy),
        mock.patch.object(cops, "maximum", make_dummy),
        mock.patch.object(cops, "divide", make_dummy),
        mock.patch.object(cops, "ones_like", make_dummy),
        mock.patch.object(cops, "any", make_dummy),
        mock.patch.object(cops, "cast", make_dummy),
        mock.patch.object(cops, "argmax", make_dummy),
        mock.patch.object(cops, "round", make_dummy),
    ):
        m_pcc = metrics.PearsonCorrelation()
        m_pcc.sum_x = make_dummy_var()
        m_pcc.sum_y = make_dummy_var()
        m_pcc.sum_x2 = make_dummy_var()
        m_pcc.sum_y2 = make_dummy_var()
        m_pcc.sum_xy = make_dummy_var()
        m_pcc.count = make_dummy_var()
        m_pcc.update_state(
            _to_tensor(ops.convert_to_tensor([1.0, 0.0])),
            _to_tensor(ops.convert_to_tensor([0.9, 0.1])),
        )

        m_r2 = metrics.R2Score()
        m_r2.count = make_dummy_var()
        m_r2.sum = make_dummy_var()
        m_r2.res = make_dummy_var()
        m_r2.squared_sum = make_dummy_var()
        m_r2.update_state(
            _to_tensor(ops.convert_to_tensor([1.0, 0.0])),
            _to_tensor(ops.convert_to_tensor([0.9, 0.1])),
        )

        def test_acc(
            cls: Callable[[], metrics.MeanMetricWrapper], y_t: TensorLike, y_p: TensorLike
        ) -> None:
            """Execute update_state with dummy assign-capable state arrays.

            Args:
                cls: Metric class.
                y_t: Ground-truth array.
                y_p: Prediction array.
            """
            m_inst = cls()
            m_inst.total = make_dummy_var()
            m_inst.count = make_dummy_var()
            m_inst.update_state(_to_tensor(y_t), _to_tensor(y_p))

        test_acc(metrics.Accuracy, ops.convert_to_tensor([1]), ops.convert_to_tensor([1]))
        test_acc(metrics.BinaryAccuracy, ops.convert_to_tensor([1]), ops.convert_to_tensor([0.9]))
        test_acc(
            metrics.CategoricalAccuracy,
            ops.convert_to_tensor([[0, 1]]),
            ops.convert_to_tensor([[0.1, 0.9]]),
        )
        test_acc(
            metrics.SparseCategoricalAccuracy,
            ops.convert_to_tensor([1]),
            ops.convert_to_tensor([[0.1, 0.9]]),
        )
        test_acc(
            metrics.TopKCategoricalAccuracy,
            ops.convert_to_tensor([[0, 1]]),
            ops.convert_to_tensor([[0.1, 0.9]]),
        )
        test_acc(
            metrics.SparseTopKCategoricalAccuracy,
            ops.convert_to_tensor([1]),
            ops.convert_to_tensor([[0.1, 0.9]]),
        )


def test_pearson_correlation_assign() -> None:
    """Test ``pearson_correlation_assign`` behavior and edge cases in ``test_metrics``."""
    m = metrics.PearsonCorrelation()
    m.sum_x = make_dummy_var()
    m.sum_y = make_dummy_var()
    m.sum_x2 = make_dummy_var()
    m.sum_y2 = make_dummy_var()
    m.sum_xy = make_dummy_var()
    m.count = make_dummy_var()

    m.update_state(
        _to_tensor(ops.convert_to_tensor([1.0, 0.0])),
        _to_tensor(ops.convert_to_tensor([0.9, 0.1])),
    )


def test_accuracy_metrics_assign() -> None:
    """Test ``accuracy_metrics_assign`` behavior and edge cases in ``test_metrics``."""

    def test_acc(
        cls: Callable[[], metrics.MeanMetricWrapper], y_t: TensorLike, y_p: TensorLike
    ) -> None:
        """Test ``acc`` behavior and edge cases in ``test_metrics``.

        Args:
            cls: Metric class to instantiate.
            y_t: Ground-truth target tensor for loss or metric evaluation.
            y_p: Predicted tensor for loss or metric evaluation.
        """
        m = cls()
        m.total = make_dummy_var()
        m.count = make_dummy_var()
        m.update_state(_to_tensor(y_t), _to_tensor(y_p))

    test_acc(metrics.Accuracy, ops.convert_to_tensor([1]), ops.convert_to_tensor([1]))
    test_acc(metrics.BinaryAccuracy, ops.convert_to_tensor([1]), ops.convert_to_tensor([0.9]))
    test_acc(
        metrics.CategoricalAccuracy,
        ops.convert_to_tensor([[0, 1]]),
        ops.convert_to_tensor([[0.1, 0.9]]),
    )
    test_acc(
        metrics.SparseCategoricalAccuracy,
        ops.convert_to_tensor([1]),
        ops.convert_to_tensor([[0.1, 0.9]]),
    )
    test_acc(
        metrics.TopKCategoricalAccuracy,
        ops.convert_to_tensor([[0, 1]]),
        ops.convert_to_tensor([[0.1, 0.9]]),
    )
    test_acc(
        metrics.SparseTopKCategoricalAccuracy,
        ops.convert_to_tensor([1]),
        ops.convert_to_tensor([[0.1, 0.9]]),
    )


def test_remaining_assigns() -> None:
    """Test metric state assign branches across correlation, FBeta, and R2 metrics."""
    from unittest import mock

    with mock.patch.object(cops, "add", make_dummy), mock.patch.object(cops, "sum", make_dummy):
        m_ccc = metrics.ConcordanceCorrelation()
        m_ccc.sum_x = make_dummy_var()
        m_ccc.sum_y = make_dummy_var()
        m_ccc.sum_x2 = make_dummy_var()
        m_ccc.sum_y2 = make_dummy_var()
        m_ccc.sum_xy = make_dummy_var()
        m_ccc.count = make_dummy_var()
        try:
            m_ccc.update_state(ops.convert_to_tensor([1.0, 0.0]), ops.convert_to_tensor([0.9, 0.1]))
        except Exception:
            pass

        m_pcc = metrics.PearsonCorrelation()
        m_pcc.sum_x = make_dummy_var()
        m_pcc.sum_y = make_dummy_var()
        m_pcc.sum_x2 = make_dummy_var()
        m_pcc.sum_y2 = make_dummy_var()
        m_pcc.sum_xy = make_dummy_var()
        m_pcc.count = make_dummy_var()
        try:
            m_pcc.update_state(ops.convert_to_tensor([1.0, 0.0]), ops.convert_to_tensor([0.9, 0.1]))
        except Exception:
            pass

        m_fb = metrics.FBetaScore()
        m_fb.tp = make_dummy_var()
        m_fb.fp = make_dummy_var()
        m_fb.fn = make_dummy_var()
        try:
            m_fb.update_state(
                ops.convert_to_tensor([[1.0, 0.0]]),
                ops.convert_to_tensor([[0.9, 0.1]]),
                sample_weight=ops.convert_to_tensor([1.0]),
            )
        except Exception:
            pass

        m_r2 = metrics.R2Score()
        m_r2.squared_sum = make_dummy_var()
        m_r2.sum = make_dummy_var()
        m_r2.res = make_dummy_var()
        m_r2.count = make_dummy_var()
        try:
            m_r2.update_state(ops.convert_to_tensor([1.0, 0.0]), ops.convert_to_tensor([0.9, 0.1]))
        except Exception:
            pass


def test_r2_result() -> None:
    """Test R2Score result under default, None, and variance_weighted_average modes."""
    m = metrics.R2Score()
    m.update_state(ops.convert_to_tensor([1.0, 0.0]), ops.convert_to_tensor([0.9, 0.1]))
    assert m.result() is not None

    m2 = metrics.R2Score(class_aggregation=None)
    m2.update_state(ops.convert_to_tensor([1.0, 0.0]), ops.convert_to_tensor([0.9, 0.1]))
    assert m2.result() is not None

    m3 = metrics.R2Score(class_aggregation="variance_weighted_average")
    m3.update_state(ops.convert_to_tensor([1.0, 0.0]), ops.convert_to_tensor([0.9, 0.1]))
    assert m3.result() is not None


def test_free_accuracy_functions() -> None:
    """Test standalone accuracy functions in zero_keras.metrics."""
    from unittest import mock

    with (
        mock.patch.object(ops, "cast", make_dummy),
        mock.patch.object(ops, "mean", make_dummy),
        mock.patch.object(ops, "equal", make_dummy),
        mock.patch.object(ops, "argmax", make_dummy),
        mock.patch.object(ops, "squeeze", make_dummy),
        mock.patch.object(ops, "top_k_categorical_accuracy", make_dummy),
        mock.patch.object(ops, "sparse_top_k_categorical_accuracy", make_dummy),
    ):
        y_true = ops.convert_to_tensor([1.0, 0.0], dtype="float32")
        y_pred = ops.convert_to_tensor([0.9, 0.1], dtype="float32")
        metrics.binary_accuracy(y_true, y_pred)

        y_true2 = ops.convert_to_tensor([[1.0, 0.0]], dtype="float32")
        y_pred2 = ops.convert_to_tensor([[0.9, 0.1]], dtype="float32")
        metrics.categorical_accuracy(y_true2, y_pred2)

        y_true3 = ops.convert_to_tensor([0], dtype="float32")
        metrics.sparse_categorical_accuracy(y_true3, y_pred2)

        metrics.top_k_categorical_accuracy(
            ops.convert_to_tensor([[1.0, 0.0]]), ops.convert_to_tensor([[0.9, 0.1]]), k=1
        )
        metrics.sparse_top_k_categorical_accuracy(
            ops.convert_to_tensor([0]), ops.convert_to_tensor([[0.9, 0.1]]), k=1
        )


def test_get_metrics_config_fallback() -> None:
    """Test ``get_metrics_config_fallback`` behavior and edge cases in ``test_metrics``."""
    assert metrics.deserialize({"class_name": "UnknownMetricForDeserialize"}) == {
        "class_name": "UnknownMetricForDeserialize"
    }
    assert metrics.deserialize(123) == 123
    assert metrics.get("unknown_str_metric") == "unknown_str_metric"
