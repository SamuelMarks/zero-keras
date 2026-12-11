"""Extra unit tests for Metric base class methods and variable tracking."""

from __future__ import annotations


def test_metric_methods_extra() -> None:
    """Test Metric variable tracking, stateless methods, and configuration serialization."""
    from zero_keras.metrics import Metric

    m = Metric(name="test_metric")
    v1 = m.add_variable((1,), "zeros")
    v2 = m.add_weight()
    assert m.dtype is None
    assert m.get_config() == {"name": "test_metric"}
    m2 = Metric.from_config({"name": "test_metric2"})
    assert m2.name == "test_metric2"

    class _ConstantOneMetric(Metric):
        """Metric subclass returning ``1`` from ``result`` to test stateless wrappers."""

        def result(self) -> int:
            """Return constant integer ``1`` as metric result.

            Returns:
                int: Constant metric score ``1``.
            """
            return 1

    m.stateless_reset_state()
    m.stateless_update_state(1.0, 1.0)
    assert m.stateless_result() is not None
    m_one = _ConstantOneMetric(name="one_metric")
    assert m_one.stateless_result() == 1
    assert m.variables == [v1, v2]
    m.weights = [v1]
    assert m.variables == [v1]

    class _UninitializedMetric(Metric):
        """Metric subclass skipping ``super().__init__`` to exercise class-level fallback state."""

        def __init__(self) -> None:
            """Initialize without invoking ``Metric.__init__``."""

    raw_m = _UninitializedMetric()
    try:
        raw_m.add_variable((1,), "zeros")
        raw_m.add_weight()
    finally:
        Metric._weights.clear()
