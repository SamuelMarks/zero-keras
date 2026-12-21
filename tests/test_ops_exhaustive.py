"""Exhaustive unit and branch coverage tests for ``zero_keras.ops``."""

from __future__ import annotations

from unittest import mock

from zero_keras import ops
from zero_keras.core_layers import KerasTensor, Variable
from zero_keras.types import ConfigValue, TensorLike

_ORIG_CONV1D_T = ops.conv1d_transpose
_ORIG_CONV2D_T = ops.conv2d_transpose
_ORIG_CONV3D_T = ops.conv3d_transpose


def test_dispatch_and_wrap_op_branches() -> None:
    """Test ``_dispatch_op`` and ``_wrap_op`` across eager, symbolic, and list-output branches."""
    kt = KerasTensor((2, 4), dtype="float32")

    # Symbolic positional and list args, plus scalar and list kwargs
    extra_list: list[ConfigValue] = [1, 2]
    res_single = ops._dispatch_op(
        "add",
        lambda *a, **k: a[0],
        ([kt], 1),
        {"axis": 0, "extra": extra_list},
    )
    assert isinstance(res_single, KerasTensor)

    # Symbolic multi-output list return from compute_shape_propagation
    with mock.patch(
        "zero_keras.ops.compute_shape_propagation",
        return_value=[(2, 2), (2, 2)],
    ):
        res_multi = ops._dispatch_op("split", lambda *a, **k: a[0], (kt, 2), {})
        assert isinstance(res_multi, list) and len(res_multi) == 2

    # _wrap_op wrapper invocation
    def _identity_op(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Return first positional argument unchanged.

        Args:
            *args: Positional tensor arguments.
            **kwargs: Keyword configuration arguments.

        Returns:
            TensorLike: First positional argument.
        """
        _ = kwargs
        return args[0]

    wrapped = ops._wrap_op("identity", _identity_op)
    assert wrapped(42) == 42


def test_all_top_level_and_image_ops_symbolic() -> None:
    """Invoke every operation in ``zero_keras.ops`` and ``zero_keras.ops.image`` symbolically."""
    kt = KerasTensor((2, 4), dtype="float32")
    kt.data = None
    kt_mat = KerasTensor((2, 2), dtype="float32")
    kt_mat.data = None

    skip_special = {
        "_dispatch_op",
        "_wrap_op",
        "cdist",
        "celu",
        "cholesky_inverse",
        "column_stack",
        "copy",
        "cov",
        "depth_to_space",
        "dtype",
        "elu",
        "extract_sequences",
        "gelu",
        "get_item",
        "glu",
        "grad",
        "hard_shrink",
        "hard_sigmoid",
        "hard_tanh",
        "is_tensor",
        "jvp",
        "layer_normalization",
        "leaky_relu",
        "lgamma",
        "matrix_power",
        "mel_filterbank",
        "multi_hot",
        "ndim",
        "psnr",
        "ptp",
        "ravel",
        "rearrange",
        "relu",
        "relu6",
        "repeat",
        "reverse",
        "rnn",
        "saturate_cast",
        "selu",
        "shape",
        "silu",
        "size",
        "soft_shrink",
        "sort",
        "space_to_depth",
        "sparse_top_k_categorical_accuracy",
        "sparsemax",
        "split",
        "swish",
        "tanh_shrink",
        "threshold",
        "top_k_categorical_accuracy",
        "transpose",
        "tril",
        "triu",
        "view",
    }

    with mock.patch("zero_keras.ops.compute_shape_propagation", return_value=(2, 4)):
        import inspect
        import sys

        ops_modules = {
            mod
            for mod_name, mod in sys.modules.items()
            if mod_name == "zero_keras.ops" or mod_name.startswith("zero_keras.ops.")
        }

        for name, fn in inspect.getmembers(ops):
            if (
                name.startswith("_")
                or not callable(fn)
                or isinstance(fn, type)
                or name in skip_special
            ):
                continue
            if inspect.getmodule(fn) not in ops_modules:
                continue
            out = fn(kt, (2, 4))
            assert isinstance(out, (KerasTensor, list))

        # Also directly invoke real ops.conv1d_transpose, conv2d_transpose, conv3d_transpose bypassed by conftest monkeypatch
        assert _ORIG_CONV1D_T(kt, kt) is not None
        assert _ORIG_CONV2D_T(kt, kt) is not None
        assert _ORIG_CONV3D_T(kt, kt) is not None

        image_ops_table = (
            ("adjust_brightness", ops.image.adjust_brightness),
            ("adjust_contrast", ops.image.adjust_contrast),
            ("adjust_hue", ops.image.adjust_hue),
            ("adjust_saturation", ops.image.adjust_saturation),
            ("affine_generator", ops.image.affine_generator),
            ("affine_transform", ops.image.affine_transform),
            ("auto_contrast", ops.image.auto_contrast),
            ("crop_images", ops.image.crop_images),
            ("degeneration", ops.image.degeneration),
            ("elastic_transform", ops.image.elastic_transform),
            ("equalization", ops.image.equalization),
            ("extract_patches", ops.image.extract_patches),
            ("extract_patches_3d", ops.image.extract_patches_3d),
            ("gaussian_blur", ops.image.gaussian_blur),
            ("hsv_to_rgb", ops.image.hsv_to_rgb),
            ("invert", ops.image.invert),
            ("map_coordinates", ops.image.map_coordinates),
            ("pad_images", ops.image.pad_images),
            ("perspective_transform", ops.image.perspective_transform),
            ("posterize", ops.image.posterize),
            ("random_color_jitter", ops.image.random_color_jitter),
            ("random_erasing", ops.image.random_erasing),
            ("random_flip", ops.image.random_flip),
            ("random_rotation", ops.image.random_rotation),
            ("resize_bicubic", ops.image.resize_bicubic),
            ("resize_bilinear", ops.image.resize_bilinear),
            ("resize_lanczos3", ops.image.resize_lanczos3),
            ("resize_nearest", ops.image.resize_nearest),
            ("rgb_to_grayscale", ops.image.rgb_to_grayscale),
            ("rgb_to_hsv", ops.image.rgb_to_hsv),
            ("sharpen", ops.image.sharpen),
            ("solarize", ops.image.solarize),
        )
        for _name, static_fn in image_ops_table:
            out_img = static_fn(kt, (2, 2))
            assert isinstance(out_img, (KerasTensor, list))


def test_custom_composed_ops_branches() -> None:
    """Cover every branch in custom composed operations in ``zero_keras.ops``."""
    x = ops.convert_to_tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    y = ops.convert_to_tensor([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    kt = KerasTensor((2, 4), dtype="float32")

    # cdist (positional and kwargs)
    assert ops.cdist(x, y) is not None
    assert ops.cdist(x=x, y=y) is not None

    # cholesky_inverse (upper=False and upper=True, positional and kwargs)
    assert ops.cholesky_inverse(y, False) is not None
    assert ops.cholesky_inverse(x=y, upper=True) is not None

    # depth_to_space & space_to_depth & copy (positional and kwargs)
    assert ops.copy(x) is not None
    assert ops.copy(x=x) is not None
    assert ops.copy(kt) is not None
    x4d = ops.ones((1, 4, 4, 4), dtype="float32")
    assert ops.depth_to_space(x4d, 2).shape == (1, 8, 8, 1)
    assert ops.depth_to_space(x=x4d, block_size=2).shape == (1, 8, 8, 1)
    assert ops.space_to_depth(x4d, 2).shape == (1, 2, 2, 16)
    assert ops.space_to_depth(x=x4d, block_size=2).shape == (1, 2, 2, 16)

    # dtype (Tensor, KerasTensor, raw python list)
    assert ops.dtype(x) == "float32"
    assert ops.dtype(kt) == "float32"
    assert ops.dtype([1.0, 2.0]) in ("float32", "float64")

    # extract_sequences
    seq = ops.convert_to_tensor([1.0, 2.0, 3.0, 4.0], dtype="float32")
    assert ops.extract_sequences(seq, 2, 1).shape == (3, 2)

    # get_item (Tensor, KerasTensor, list, raw scalar/nested)
    assert ops.get_item(x, 0) is not None
    assert ops.get_item(kt, 0) is not None
    assert ops.get_item([10, 20], 1) == 20
    assert ops.get_item([10, 20], x) == 10
    assert ops.get_item(ops.array([5, 6]), 0) is not None
    assert ops.get_item(x, (0, 1)) is not None

    # is_tensor
    v = Variable("zeros", shape=(2,))
    assert ops.is_tensor(x) is True
    assert ops.is_tensor(kt) is True
    assert ops.is_tensor(v) is True
    assert ops.is_tensor(123) is False

    # jvp (has_aux=False, has_aux=True, empty tangents)
    def _jvp_id(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Identity primal callable for JVP testing.

        Args:
            *args: Primal tensor arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            TensorLike: First primal argument.
        """
        _ = kwargs
        return args[0]

    def _jvp_aux(*args: TensorLike, **kwargs: ConfigValue) -> TensorLike:
        """Primal callable returning an auxiliary byte marker for JVP testing.

        Args:
            *args: Primal tensor arguments.
            **kwargs: Unused keyword arguments.

        Returns:
            TensorLike: Pair of primal output and auxiliary bytes.
        """
        _ = kwargs
        return (args[0], b"aux_val")

    p_out, t_out = ops.jvp(_jvp_id, [x], [y], has_aux=False)
    assert p_out is not None and t_out is not None
    p_out2, t_out2, aux = ops.jvp(_jvp_aux, [x], [y], has_aux=True)
    assert p_out2 is not None and t_out2 is not None and aux == b"aux_val"
    p_out3, t_out3 = ops.jvp(_jvp_id, [x], [], has_aux=False)
    assert p_out3 is not None and t_out3 is not None

    # layer_normalization (with and without gamma/beta)
    assert ops.layer_normalization(x) is not None
    gamma = ops.ones((2,), dtype="float32")
    beta = ops.zeros((2,), dtype="float32")
    assert ops.layer_normalization(x, gamma=gamma, beta=beta) is not None

    # mel_filterbank & multi_hot
    assert ops.mel_filterbank(num_mel_bins=8, num_spectrogram_bins=16).shape == (16, 8)
    idx_t = ops.convert_to_tensor([[0, 2], [1, 1]], dtype="int32")
    assert ops.multi_hot(idx_t, num_classes=4).shape == (2, 4)

    # ndim (Tensor, KerasTensor, raw list)
    assert ops.ndim(x) == 2
    assert ops.ndim(kt) == 2
    assert ops.ndim([[1, 2], [3, 4]]) == 2

    # psnr, ptp, ravel, rearrange, saturate_cast
    assert ops.psnr(x, y, 255.0) is not None
    assert ops.ptp(x, axis=-1) is not None
    assert ops.ravel(x).shape == (4,)
    assert ops.rearrange(x, "h w -> h w") is not None
    assert ops.dtype(ops.saturate_cast(x, "int32")) == "int32"

    # repeat (with and without dim)
    assert ops.repeat(x, 2, axis=0) is not None
    assert ops.repeat(x, 2, dim=0) is not None

    # reverse (dims, axes, no kw)
    assert ops.reverse(x, dims=0) is not None
    assert ops.reverse(x, axes=0) is not None
    assert ops.reverse(x, 0) is not None

    # rnn
    def dummy_cell(inp: TensorLike, st: TensorLike) -> tuple[TensorLike, TensorLike]:
        """Dummy RNN cell step.

        Args:
            inp: Step input.
            st: Step state.

        Returns:
            tuple[TensorLike, TensorLike]: ``(inp, st)``.
        """
        return inp, st

    assert ops.rnn(kt, [kt], dummy_cell) is not None

    # shape & size (Tensor, KerasTensor, raw list)
    assert ops.shape(x) == (2, 2)
    assert len(ops.shape(kt)) == 2
    assert ops.shape([[1, 2, 3]]) == (1, 3)

    assert ops.size(x) == 4
    assert ops.size(KerasTensor((None, 3), dtype="float32")) == 3

    # sort & split (with axis and with dim)
    assert ops.sort(x, axis=-1) is not None
    assert len(ops.split(x, 2, axis=0)) == 2
    assert len(ops.split(x, 2, dim=0)) == 2

    # sparse_top_k_categorical_accuracy & top_k_categorical_accuracy
    y_pred_logits = ops.convert_to_tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]], dtype="float32")
    y_true_1d = ops.convert_to_tensor([1, 0], dtype="int32")
    y_true_2d = ops.convert_to_tensor([[1], [0]], dtype="int32")
    y_true_oh = ops.convert_to_tensor([[0, 1, 0], [1, 0, 0]], dtype="float32")
    assert ops.sparse_top_k_categorical_accuracy(y_true_1d, y_pred_logits, k=1) is not None
    assert ops.sparse_top_k_categorical_accuracy(y_true_2d, y_pred_logits, k=1) is not None
    assert ops.top_k_categorical_accuracy(y_true_oh, y_pred_logits, k=1) is not None

    # transpose (axes kwarg, positional axes, default)
    assert ops.transpose(x).shape == (2, 2)
    assert ops.transpose(x, (1, 0)).shape == (2, 2)
    assert ops.transpose(x, axes=(1, 0)).shape == (2, 2)

    # tril, triu, view
    assert ops.tril(x) is not None
    assert ops.triu(x) is not None
    assert ops.view(x, None) is not None
    assert ops.view(x, "int32") is not None


def test_activation_wrappers_and_image_ops_in_ops() -> None:
    """Cover all activation wrappers and ``ops.image`` methods in ``zero_keras.ops``."""
    x = ops.convert_to_tensor([[-1.0, 0.5, 2.0, -0.5]], dtype="float32")
    activation_ops_table = (
        ("celu", ops.celu),
        ("elu", ops.elu),
        ("gelu", ops.gelu),
        ("glu", ops.glu),
        ("hard_shrink", ops.hard_shrink),
        ("hard_sigmoid", ops.hard_sigmoid),
        ("hard_tanh", ops.hard_tanh),
        ("leaky_relu", ops.leaky_relu),
        ("relu", ops.relu),
        ("relu6", ops.relu6),
        ("selu", ops.selu),
        ("silu", ops.silu),
        ("soft_shrink", ops.soft_shrink),
        ("sparsemax", ops.sparsemax),
        ("swish", ops.swish),
        ("tanh_shrink", ops.tanh_shrink),
    )
    for _act_name, fn in activation_ops_table:
        assert fn(x) is not None
    assert ops.threshold(x, 0.0, 0.0) is not None

    # ops.image.resize across 4D, 3D, 2D in both symbolic and eager modes + channels_first/last + scalar size
    for rank, shp in [(4, (2, 3, 8, 8)), (3, (3, 8, 8)), (2, (8, 8))]:
        kt_img = KerasTensor(shp, dtype="float32")
        eager_img = ops.zeros(shp, dtype="float32")
        assert ops.image.resize(kt_img, (4, 4), data_format="channels_last") is not None
        assert ops.image.resize(kt_img, (4, 4), data_format="channels_first") is not None
        assert ops.image.resize(eager_img, (4, 4), data_format="channels_last") is not None
        assert ops.image.resize(eager_img, (4, 4), data_format="channels_first") is not None
    assert ops.image.resize(images=ops.zeros((4, 4)), size=2).shape == (2, 2)

    # scale_and_translate, sobel_edges, ssim
    img4 = ops.zeros((1, 4, 4, 3), dtype="float32")
    assert ops.image.scale_and_translate(img4, (1, 2, 2, 3), (1.0, 1.0), (0.0, 0.0)).shape == (
        1,
        2,
        2,
        3,
    )
    assert ops.image.scale_and_translate(images=img4, output_shape=(2, 2)).shape == (1, 2, 2, 3)
    assert ops.image.scale_and_translate(images=img4, output_shape=1) is not None
    assert ops.image.sobel_edges(img4) is not None
    assert ops.image.sobel_edges(images=img4) is not None
    assert ops.image.ssim(img4, img4) is not None
    assert ops.image.ssim(image1=img4, image2=img4) is not None

    # ops.load with KerasTensor and with mock archive context manager
    kt_load = KerasTensor((2,), dtype="float32")
    assert ops.load(kt_load) is kt_load

    class DummyArchive:
        """Mock archive context manager."""

        def __enter__(self) -> dict[str, TensorLike]:
            """Enter archive context.

            Returns:
                dict[str, TensorLike]: Dummy archive dictionary.
            """
            return {"arr": ops.zeros((2,))}

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TensorLike | None = None,
        ) -> None:
            """Exit archive context.

            Args:
                exc_type: Exception type.
                exc_val: Exception instance.
                exc_tb: Traceback.
            """
            _ = exc_type, exc_val, exc_tb

    with mock.patch("ml_switcheroo_compiler.ops.load", return_value=DummyArchive()):
        loaded_arch = ops.load("dummy.npz")
        assert isinstance(loaded_arch, ops._ContextArchiveProtocol)
        with loaded_arch as arch:
            assert "arr" in arch

    # Variable._tensor with shape=None and _value=None
    v_noshape = Variable("zeros", shape=None)
    v_noshape._value = None
    assert v_noshape._tensor.shape == ()

    # Layers: Attention scale, Dense unbuilt call, InputLayer input_tensor, InputSpec, TimeDistributed, MaxNumberBoundingBoxes 2D, and Pooling channels_last
    from zero_keras import layers

    add_att_scale = layers.AdditiveAttention(use_scale=True)
    assert ops.shape(add_att_scale([ops.ones((1, 2, 3)), ops.ones((1, 2, 3))])) == (1, 2, 3)
    add_att_noscale = layers.AdditiveAttention(use_scale=False)
    assert ops.shape(add_att_noscale([ops.ones((1, 2, 3)), ops.ones((1, 2, 3))])) == (1, 2, 3)

    d_unbuilt = layers.Dense(2)
    assert ops.shape(d_unbuilt.call(ops.ones((1, 3)))) == (1, 2)
    d_unbuilt.build((1, 3))

    il_with_tensor = layers.InputLayer(input_tensor=kt_load)
    assert il_with_tensor.input_tensor is kt_load

    ispec = layers.InputSpec(dtype="float32", shape=(None, 4), ndim=2)
    assert ispec.dtype == "float32" and ispec.ndim == 2

    td_layer = layers.TimeDistributed(layers.Dense(2))
    assert ops.shape(td_layer(ops.ones((2, 3, 4)))) == (2, 3, 2)

    mnb = layers.MaxNumBoundingBoxes(max_number=5)
    assert ops.shape(mnb(ops.ones((2, 4)))) == (2, 4)

    for p_cls, shp in [
        (layers.AveragePooling1D, (1, 4, 2)),
        (layers.AveragePooling3D, (1, 4, 4, 4, 2)),
        (layers.MaxPooling1D, (1, 4, 2)),
        (layers.MaxPooling3D, (1, 4, 4, 4, 2)),
        (layers.GlobalAveragePooling1D, (1, 4, 2)),
        (layers.GlobalAveragePooling3D, (1, 4, 4, 4, 2)),
        (layers.GlobalMaxPooling1D, (1, 4, 2)),
        (layers.GlobalMaxPooling3D, (1, 4, 4, 4, 2)),
    ]:
        p_l = (
            p_cls(data_format="channels_last")
            if "Global" in p_cls.__name__
            else p_cls(pool_size=2, data_format="channels_last")
        )
        assert p_l(ops.ones(shp)) is not None
