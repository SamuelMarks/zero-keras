"""Comprehensive tests for ``zero_keras.wrappers`` Scikit-Learn estimators."""

from __future__ import annotations

from zero_keras import layers, models, ops, wrappers
from zero_keras.ops.core import as_eager_tensor
from zero_keras.types import ConfigValue, TensorLike

from .conftest import assert_allclose_zero, assert_array_equal_zero


def test_wrappers() -> None:
    """Verify SKLearnClassifier, SKLearnRegressor, and SKLearnTransformer."""
    x = ops.convert_to_tensor([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    y_cls = ops.convert_to_tensor([0, 1], dtype="int32")

    clf = wrappers.SKLearnClassifier(epochs=2, batch_size=16, verbose=0, custom_arg="val")
    params = clf.get_params()
    assert params["epochs"] == 2
    assert params["custom_arg"] == "val"
    clf.set_params(epochs=3, batch_size=8, verbose=1, extra=42)
    assert clf.epochs == 3
    assert clf.batch_size == 8
    assert clf.verbose == 1
    clf.fit(x, y_cls)
    probs = as_eager_tensor(ops.convert_to_numpy(clf.predict_proba(x)))
    assert probs.shape == (2, 2)
    preds = ops.convert_to_numpy(clf.predict(x))
    assert_array_equal_zero(preds, [0, 1])
    assert clf.score(x, y_cls) == 1.0

    clf_bin = wrappers.SKLearnClassifier()
    preds_1d = as_eager_tensor(ops.convert_to_numpy(clf_bin.predict([0.2, 0.8])))
    assert preds_1d.shape == (2,)

    class CallableIdentityLayer(layers.Identity):
        """Identity layer exposing shape and dtype for builder callable testing."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return empty shape tuple for SupportsShapeAndDType compliance.

            Returns:
                tuple[int, ...]: Empty shape tuple.
            """
            return ()

        @property
        def dtype(self) -> str:
            """Return float32 dtype string for SupportsShapeAndDType compliance.

            Returns:
                str: Default float32 dtype string.
            """
            return super().dtype or "float32"

    def build_identity_layer(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Build a simple Identity layer for wrapper testing.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            TensorLike: Identity layer instance.
        """
        _ = args, kwargs
        return CallableIdentityLayer()

    def build_invalid_model(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Return a non-layer scalar to exercise invalid model builder fallback.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            TensorLike: Non-layer scalar value.
        """
        _ = args, kwargs
        return 0

    clf_fn = wrappers.SKLearnClassifier(model=build_identity_layer)
    clf_fn.fit(x, y_cls)
    assert_allclose_zero(ops.convert_to_numpy(clf_fn.predict_proba(x)), [[1.0, 0.0], [0.0, 1.0]])

    clf_bad_fn = wrappers.SKLearnClassifier(model=build_invalid_model)
    clf_bad_fn.fit(x, y_cls)

    reg = wrappers.SKLearnRegressor()
    reg.fit(x, x)
    assert_allclose_zero(ops.convert_to_numpy(reg.predict(x)), [[1.0, 0.0], [0.0, 1.0]])
    assert reg.score(x, x) == 0.0

    class ProtocolSequential:
        """Thin adapter around Sequential satisfying LayerProtocol strictly."""

        name: str
        built: bool
        trainable: bool
        _seq: models.Sequential

        def __init__(self, seq_layers: list[layers.Layer]) -> None:
            """Initialize ProtocolSequential with an inner Sequential model.

            Args:
                seq_layers: List of layers to wrap in Sequential.
            """
            self._seq = models.Sequential(seq_layers)
            self.name = self._seq.name
            self.built = self._seq.built
            self.trainable = self._seq.trainable

        def __call__(self, *args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
            """Forward call delegating to the inner Sequential model.

            Args:
                *args: Positional input tensors.
                **kwargs: Keyword call options.

            Returns:
                TensorLike: Model output tensor.
            """
            _ = kwargs
            return self._seq(args[0] if args else None, *args[1:])

    seq_model = ProtocolSequential([layers.Identity()])
    reg_model = wrappers.SKLearnRegressor(model=seq_model)
    reg_model.fit(x, x)
    assert_allclose_zero(ops.convert_to_numpy(reg_model.predict(x)), [[1.0, 0.0], [0.0, 1.0]])

    trans = wrappers.SKLearnTransformer()
    out_t = ops.convert_to_numpy(trans.fit_transform(x))
    assert_allclose_zero(out_t, [[1.0, 0.0], [0.0, 1.0]])

    trans_model = wrappers.SKLearnTransformer(model=seq_model)
    assert_allclose_zero(ops.convert_to_numpy(trans_model.transform(x)), [[1.0, 0.0], [0.0, 1.0]])
