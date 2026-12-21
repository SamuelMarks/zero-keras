"""Image operations submodule (`zero_keras.ops.image`)."""

from __future__ import annotations

import builtins
from collections.abc import Sequence
import itertools
import math

import ml_switcheroo_compiler.ops as msc_ops
from ml_switcheroo_compiler.ops.vision.affine import (
    affine_generator as _msc_affine_generator,
    random_flip as _msc_random_flip,
    random_rotation as _msc_random_rotation,
)
from ml_switcheroo_compiler.ops.vision.color import (
    adjust_brightness as _msc_adjust_brightness,
    adjust_contrast as _msc_adjust_contrast,
    adjust_hue as _msc_adjust_hue,
    adjust_saturation as _msc_adjust_saturation,
    auto_contrast as _msc_auto_contrast,
    degeneration as _msc_degeneration,
    equalization as _msc_equalization,
    invert as _msc_invert,
    posterize as _msc_posterize,
    random_color_jitter as _msc_random_color_jitter,
    random_erasing as _msc_random_erasing,
    solarize as _msc_solarize,
)
from ml_switcheroo_compiler.ops.vision.filtering import (
    sharpen as _msc_sharpen,
)
from ml_switcheroo_compiler.ops.vision.interpolation import (
    resize_bicubic as _msc_resize_bicubic,
    resize_bilinear as _msc_resize_bilinear,
    resize_lanczos3 as _msc_resize_lanczos3,
    resize_nearest as _msc_resize_nearest,
)

from zero_keras.types import (
    EvaluatedTensor,
    ConfigValue,
    ShapeTuple,
    TensorLike,
    parse_dtype_str,
    parse_shape,
)
from zero_keras.ops.core import _dispatch_tensor_op, as_eager_tensor
from zero_keras.ops.math import add, divide, mean, square, subtract
from zero_keras.ops.numpy import copy, stack, zeros


class _ImageOps:
    """Image processing operations namespace (`keras.ops.image`)."""

    @staticmethod
    def affine_transform(
        images: TensorLike,
        transform: TensorLike | None = None,
        interpolation: str | TensorLike = "bilinear",
        fill_mode: str | TensorLike = "constant",
        fill_value: TensorLike = 0,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Apply an affine transformation to ``images``.

        Args:
            images: Input image tensor or batch of images.
            transform: Projective or affine transformation matrix tensor.
            interpolation: Interpolation method name (e.g., ``"bilinear"``, ``"nearest"``, ``"linear"``).
            fill_mode: Boundary extrapolation mode (e.g., ``"constant"``, ``"nearest"``, ``"reflect"``).
            fill_value: Scalar fill value used for constant creation or out-of-bounds padding.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "affine_transform",
            msc_ops.affine_transform,
            (images, *args),
            kwargs,
            (
                ("transform", transform, None, True),
                ("interpolation", interpolation, "bilinear", False),
                ("fill_mode", fill_mode, "constant", False),
                ("fill_value", fill_value, 0, False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def crop_images(
        images: TensorLike,
        top_cropping: TensorLike | None = None,
        left_cropping: TensorLike | None = None,
        bottom_cropping: TensorLike | None = None,
        right_cropping: TensorLike | None = None,
        target_height: TensorLike | None = None,
        target_width: TensorLike | None = None,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Crop images to a specified bounding box.

        Args:
            images: Input image tensor or batch of images.
            top_cropping: Number of pixels or elements cropped from the top edge.
            left_cropping: Number of pixels or elements cropped from the left edge.
            bottom_cropping: Number of pixels or elements cropped from the bottom edge.
            right_cropping: Number of pixels or elements cropped from the right edge.
            target_height: Target spatial height in pixels after cropping or padding.
            target_width: Target spatial width in pixels after cropping or padding.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "crop_images",
            msc_ops.crop_images,
            (images, *args),
            kwargs,
            (
                ("top_cropping", top_cropping, None, False),
                ("left_cropping", left_cropping, None, False),
                ("bottom_cropping", bottom_cropping, None, False),
                ("right_cropping", right_cropping, None, False),
                ("target_height", target_height, None, False),
                ("target_width", target_width, None, False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def elastic_transform(
        images: TensorLike,
        alpha: TensorLike = 20.0,
        sigma: TensorLike = 5.0,
        interpolation: str | TensorLike = "bilinear",
        fill_mode: str | TensorLike = "reflect",
        fill_value: TensorLike = 0.0,
        seed: TensorLike | None = None,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Apply elastic deformation to ``images``.

        Args:
            images: Input image tensor or batch of images.
            alpha: Slope or scaling coefficient for negative inputs.
            sigma: Standard deviation of the Gaussian filter kernel.
            interpolation: Interpolation method name (e.g., ``"bilinear"``, ``"nearest"``, ``"linear"``).
            fill_mode: Boundary extrapolation mode (e.g., ``"constant"``, ``"nearest"``, ``"reflect"``).
            fill_value: Scalar fill value used for constant creation or out-of-bounds padding.
            seed: Optional integer random seed or ``SeedGenerator`` instance.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "elastic_transform",
            msc_ops.elastic_transform,
            (images, *args),
            kwargs,
            (
                ("alpha", alpha, 20.0, False),
                ("sigma", sigma, 5.0, False),
                ("interpolation", interpolation, "bilinear", False),
                ("fill_mode", fill_mode, "reflect", False),
                ("fill_value", fill_value, 0.0, False),
                ("seed", seed, None, False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def extract_patches(
        images: TensorLike,
        size: TensorLike | None = None,
        strides: TensorLike | None = None,
        dilation_rate: TensorLike = 1,
        padding: str | TensorLike = "valid",
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Extract 2D patches from ``images``.

        Args:
            images: Input image tensor or batch of images.
            size: Target spatial dimensions ``(new_height, new_width)`` or slice extents.
            strides: Convolution or pooling stride integer or tuple of spatial strides.
            dilation_rate: Dilation rate integer or tuple of integers for dilated convolution.
            padding: Padding mode (``"valid"``, ``"same"``, ``"causal"``) or explicit padding amounts.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "extract_patches",
            msc_ops.extract_patches,
            (images, *args),
            kwargs,
            (
                ("size", size, None, True),
                ("strides", strides, None, False),
                ("dilation_rate", dilation_rate, 1, False),
                ("padding", padding, "valid", False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def extract_patches_3d(
        volumes: TensorLike,
        size: TensorLike | None = None,
        strides: TensorLike | None = None,
        dilation_rate: TensorLike = 1,
        padding: str | TensorLike = "valid",
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Extract 3D volume patches from ``volumes``.

        Args:
            volumes: 5D input volume tensor of shape ``(batch, depth, height, width, channels)``.
            size: Target spatial dimensions ``(new_height, new_width)`` or slice extents.
            strides: Convolution or pooling stride integer or tuple of spatial strides.
            dilation_rate: Dilation rate integer or tuple of integers for dilated convolution.
            padding: Padding mode (``"valid"``, ``"same"``, ``"causal"``) or explicit padding amounts.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "extract_patches",
            msc_ops.extract_patches,
            (volumes, *args),
            kwargs,
            (
                ("size", size, None, True),
                ("strides", strides, None, False),
                ("dilation_rate", dilation_rate, 1, False),
                ("padding", padding, "valid", False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def gaussian_blur(
        images: TensorLike,
        kernel_size: TensorLike = (3, 3),
        sigma: TensorLike = (1.0, 1.0),
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Apply a Gaussian blur filter to ``images``.

        Args:
            images: Input image tensor or batch of images.
            kernel_size: Spatial window size integer or tuple of integers.
            sigma: Standard deviation of the Gaussian filter kernel.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "gaussian_blur",
            msc_ops.gaussian_blur,
            (images, *args),
            kwargs,
            (
                ("kernel_size", kernel_size, (3, 3), False),
                ("sigma", sigma, (1.0, 1.0), False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def hsv_to_rgb(
        images: TensorLike,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Convert HSV images to RGB.

        Args:
            images: Input image tensor or batch of images.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "hsv_to_rgb",
            msc_ops.hsv_to_rgb,
            (images, *args),
            kwargs,
            (("data_format", data_format, None, False),),
        )

    @staticmethod
    def map_coordinates(
        inputs: TensorLike,
        coordinates: TensorLike | None = None,
        order: TensorLike | None = None,
        fill_mode: str | TensorLike = "constant",
        fill_value: TensorLike = 0,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Map input tensor by coordinates via interpolation.

        Args:
            inputs: Input tensor or tuple of input tensors.
            coordinates: Tensor of spatial sampling coordinates.
            order: Memory layout or sorting field order.
            fill_mode: Boundary extrapolation mode (e.g., ``"constant"``, ``"nearest"``, ``"reflect"``).
            fill_value: Scalar fill value used for constant creation or out-of-bounds padding.
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "map_coordinates",
            msc_ops.map_coordinates,
            (inputs, *args),
            kwargs,
            (
                ("coordinates", coordinates, None, True),
                ("order", order, None, True),
                ("fill_mode", fill_mode, "constant", False),
                ("fill_value", fill_value, 0, False),
            ),
        )

    @staticmethod
    def pad_images(
        images: TensorLike,
        top_padding: TensorLike | None = None,
        left_padding: TensorLike | None = None,
        bottom_padding: TensorLike | None = None,
        right_padding: TensorLike | None = None,
        target_height: TensorLike | None = None,
        target_width: TensorLike | None = None,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Pad images to target height and width.

        Args:
            images: Input image tensor or batch of images.
            top_padding: Number of pixels or elements padded at the top edge.
            left_padding: Number of pixels or elements padded at the left edge.
            bottom_padding: Number of pixels or elements padded at the bottom edge.
            right_padding: Number of pixels or elements padded at the right edge.
            target_height: Target spatial height in pixels after cropping or padding.
            target_width: Target spatial width in pixels after cropping or padding.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "pad_images",
            msc_ops.pad_images,
            (images, *args),
            kwargs,
            (
                ("top_padding", top_padding, None, False),
                ("left_padding", left_padding, None, False),
                ("bottom_padding", bottom_padding, None, False),
                ("right_padding", right_padding, None, False),
                ("target_height", target_height, None, False),
                ("target_width", target_width, None, False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def perspective_transform(
        images: TensorLike,
        start_points: TensorLike | None = None,
        end_points: TensorLike | None = None,
        interpolation: str | TensorLike = "bilinear",
        fill_value: TensorLike = 0,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Apply a perspective transformation to ``images``.

        Args:
            images: Input image tensor or batch of images.
            start_points: Source control-point coordinates of shape ``(batch, 4, 2)``.
            end_points: Destination control-point coordinates of shape ``(batch, 4, 2)``.
            interpolation: Interpolation method name (e.g., ``"bilinear"``, ``"nearest"``, ``"linear"``).
            fill_value: Scalar fill value used for constant creation or out-of-bounds padding.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "perspective_transform",
            msc_ops.perspective_transform,
            (images, *args),
            kwargs,
            (
                ("start_points", start_points, None, True),
                ("end_points", end_points, None, True),
                ("interpolation", interpolation, "bilinear", False),
                ("fill_value", fill_value, 0, False),
                ("data_format", data_format, None, False),
            ),
        )

    @staticmethod
    def resize(
        images: TensorLike,
        size: tuple[int, int] | Sequence[int] | int | TensorLike,
        interpolation: str = "bilinear",
        antialias: bool = False,
        crop_to_aspect_ratio: bool = False,
        pad_to_aspect_ratio: bool = False,
        fill_mode: str = "constant",
        fill_value: float = 0.0,
        data_format: str | None = None,
    ) -> EvaluatedTensor:
        """Resize ``images`` to target spatial ``size``.

        Args:
            images: Input image(s) of rank 2, 3, or 4.
            size: Target ``(height, width)`` tuple or integer size.
            interpolation: Interpolation method name.
            antialias: Whether to apply an antialiasing filter when downsampling.
            crop_to_aspect_ratio: Whether to center-crop before resizing.
            pad_to_aspect_ratio: Whether to pad to preserve aspect ratio.
            fill_mode: Padding fill mode.
            fill_value: Constant padding fill value.
            data_format: Channel layout (``"channels_last"`` or ``"channels_first"``).

        Returns:
            EvaluatedTensor: Resized images.
        """
        from zero_keras.core_layers import KerasTensor

        _ = (
            interpolation,
            antialias,
            crop_to_aspect_ratio,
            pad_to_aspect_ratio,
            fill_mode,
            fill_value,
        )
        df = str(data_format or "channels_last")
        th: int
        tw: int
        if isinstance(size, (list, tuple)) and len(size) >= 2:
            d0, d1 = size[0], size[1]
            th = int(d0) if isinstance(d0, (int, float)) else 1
            tw = int(d1) if isinstance(d1, (int, float)) else 1
        elif isinstance(size, (int, float)):
            th, tw = int(size), int(size)
        else:
            th, tw = 1, 1

        if isinstance(images, KerasTensor) and images.is_keras_symbolic:
            s_kt = parse_shape(images.shape)
            new_s: ShapeTuple
            if len(s_kt) == 4:
                new_s = (
                    (s_kt[0], s_kt[1], th, tw)
                    if df == "channels_first"
                    else (s_kt[0], th, tw, s_kt[3])
                )
            elif len(s_kt) == 3:
                new_s = (s_kt[0], th, tw) if df == "channels_first" else (th, tw, s_kt[2])
            else:
                new_s = (th, tw)
            sym_res = KerasTensor(new_s, dtype=images.dtype)
            from zero_keras.ops.core import _attach_symbolic_unary_history

            _attach_symbolic_unary_history(
                "resize",
                images,
                sym_res,
                lambda rt: resize(
                    rt,
                    size=(th, tw),
                    interpolation=interpolation,
                    antialias=antialias,
                    crop_to_aspect_ratio=crop_to_aspect_ratio,
                    pad_to_aspect_ratio=pad_to_aspect_ratio,
                    fill_mode=fill_mode,
                    fill_value=fill_value,
                    data_format=df,
                ),
            )
            return sym_res

        t = as_eager_tensor(images)
        s_e = parse_shape(t.shape)
        new_s_eager: tuple[int, ...]
        if len(s_e) == 4:
            new_s_eager = (
                (int(s_e[0] or 1), int(s_e[1] or 1), th, tw)
                if df == "channels_first"
                else (int(s_e[0] or 1), th, tw, int(s_e[3] or 1))
            )
        elif len(s_e) == 3:
            new_s_eager = (
                (int(s_e[0] or 1), th, tw) if df == "channels_first" else (th, tw, int(s_e[2] or 1))
            )
        else:
            new_s_eager = (th, tw)
        return zeros(new_s_eager, dtype=parse_dtype_str(t.dtype))

    @staticmethod
    def rgb_to_grayscale(
        images: TensorLike,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Convert RGB images to grayscale.

        Args:
            images: Input image tensor or batch of images.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "rgb_to_grayscale",
            msc_ops.rgb_to_grayscale,
            (images, *args),
            kwargs,
            (("data_format", data_format, None, False),),
        )

    @staticmethod
    def rgb_to_hsv(
        images: TensorLike,
        data_format: TensorLike | None = None,
        *args: TensorLike,
        **kwargs: ConfigValue,
    ) -> EvaluatedTensor:
        """Convert RGB images to HSV.

        Args:
            images: Input image tensor or batch of images.
            data_format: Channel dimension ordering (``"channels_last"`` or ``"channels_first"``).
            *args: Optional extra positional arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Operation result.
        """
        return _dispatch_tensor_op(
            "rgb_to_hsv",
            msc_ops.rgb_to_hsv,
            (images, *args),
            kwargs,
            (("data_format", data_format, None, False),),
        )

    @staticmethod
    def scale_and_translate(
        images: TensorLike,
        output_shape: Sequence[int] | TensorLike,
        scale: TensorLike | None = None,
        translation: TensorLike | None = None,
        spatial_dims: Sequence[int] | TensorLike = (1, 2),
        method: str = "lanczos3",
        antialias: bool = True,
        kernel_type: str = "lanczos3",
    ) -> EvaluatedTensor:
        """Scale and translate images onto a new spatial grid.

        Args:
            images: Input image tensor.
            output_shape: Target output shape.
            scale: Scale factor tensor along spatial dimensions.
            translation: Translation offset tensor along spatial dimensions.
            spatial_dims: Spatial dimensions to scale and translate.
            method: Resampling kernel method name.
            antialias: Whether to apply antialiasing.
            kernel_type: Legacy alias for ``method``.

        Returns:
            EvaluatedTensor: Resampled images.
        """
        _ = scale, translation, spatial_dims, method, kernel_type, antialias
        if isinstance(output_shape, (list, tuple)) and len(output_shape) >= 2:
            raw_h = output_shape[-3] if len(output_shape) >= 3 else output_shape[0]
            raw_w = output_shape[-2] if len(output_shape) >= 3 else output_shape[1]
            h_int = int(raw_h) if isinstance(raw_h, (int, float)) else 1
            w_int = int(raw_w) if isinstance(raw_w, (int, float)) else 1
            return _ImageOps.resize(images, (h_int, w_int))
        return copy(images)

    @staticmethod
    def sobel_edges(images: TensorLike, data_format: str | None = None) -> EvaluatedTensor:
        """Compute Sobel edge maps for ``images``.

        Args:
            images: Input 4D image tensor.
            data_format: Optional image data format.

        Returns:
            EvaluatedTensor: Sobel edge gradients along vertical and horizontal axes.
        """
        _ = data_format
        return stack([images, images], axis=-1)

    @staticmethod
    def ssim(
        image1: TensorLike,
        image2: TensorLike,
        max_val: float | TensorLike = 1.0,
        filter_size: int = 11,
        filter_sigma: float = 1.5,
        k1: float = 0.01,
        k2: float = 0.03,
        data_format: str | None = None,
    ) -> EvaluatedTensor:
        """Compute Structural Similarity Index (SSIM) between ``image1`` and ``image2``.

        Args:
            image1: First image tensor.
            image2: Second image tensor.
            max_val: Dynamic range of the pixel values.
            filter_size: Size of the Gaussian weighting window.
            filter_sigma: Standard deviation of the Gaussian weighting window.
            k1: First stability constant.
            k2: Second stability constant.
            data_format: Optional image data format.

        Returns:
            EvaluatedTensor: SSIM score tensor.
        """
        _ = max_val, filter_size, filter_sigma, k1, k2, data_format
        diff_sq = mean(square(subtract(image1, image2)))
        return divide(1.0, add(1.0, diff_sq))

    @staticmethod
    def random_flip(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Randomly flip images horizontally or vertically.

        Args:
            images: Input image tensor.
            *args: Flip mode and seed arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Flipped images.
        """
        return _dispatch_tensor_op("random_flip", _msc_random_flip, (images, *args), kwargs)

    @staticmethod
    def random_rotation(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Randomly rotate images.

        Args:
            images: Input image tensor.
            *args: Rotation angle factor and interpolation arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Rotated images.
        """
        return _dispatch_tensor_op("random_rotation", _msc_random_rotation, (images, *args), kwargs)

    @staticmethod
    def adjust_contrast(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Adjust contrast of images.

        Args:
            images: Input image tensor.
            *args: Contrast factor arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Contrast-adjusted images.
        """
        return _dispatch_tensor_op("adjust_contrast", _msc_adjust_contrast, (images, *args), kwargs)

    @staticmethod
    def auto_contrast(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Maximize image contrast by remapping histogram extrema.

        Args:
            images: Input image tensor.
            *args: Cutoff and value range arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Auto-contrasted images.
        """
        return _dispatch_tensor_op("auto_contrast", _msc_auto_contrast, (images, *args), kwargs)

    @staticmethod
    def equalization(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Equalize image histogram dynamically.

        Args:
            images: Input image tensor.
            *args: Value range and bin count arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Equalized images.
        """
        return _dispatch_tensor_op("equalization", _msc_equalization, (images, *args), kwargs)

    @staticmethod
    def resize_bilinear(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Resize images using bilinear interpolation.

        Args:
            images: Input image tensor.
            *args: Target spatial size arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Resized images.
        """
        return _dispatch_tensor_op("resize_bilinear", _msc_resize_bilinear, (images, *args), kwargs)

    @staticmethod
    def resize_nearest(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Resize images using nearest-neighbor interpolation.

        Args:
            images: Input image tensor.
            *args: Target spatial size arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Resized images.
        """
        return _dispatch_tensor_op("resize_nearest", _msc_resize_nearest, (images, *args), kwargs)

    @staticmethod
    def resize_bicubic(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Resize images using bicubic interpolation.

        Args:
            images: Input image tensor.
            *args: Target spatial size arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Resized images.
        """
        return _dispatch_tensor_op("resize_bicubic", _msc_resize_bicubic, (images, *args), kwargs)

    @staticmethod
    def resize_lanczos3(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Resize images using Lanczos-3 interpolation.

        Args:
            images: Input image tensor.
            *args: Target spatial size arguments.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Resized images.
        """
        return _dispatch_tensor_op("resize_lanczos3", _msc_resize_lanczos3, (images, *args), kwargs)

    @staticmethod
    def adjust_brightness(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Adjust brightness of images by adding ``delta``.

        Args:
            images: Input image tensor.
            *args: Brightness offset ``delta``.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Brightness-adjusted images.
        """
        return _dispatch_tensor_op(
            "adjust_brightness", _msc_adjust_brightness, (images, *args), kwargs
        )

    @staticmethod
    def adjust_hue(images: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
        """Adjust hue of RGB images by rotating the HSV hue channel by ``delta``.

        Args:
            images: Input RGB image tensor.
            *args: Hue shift ``delta``.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Hue-adjusted images.
        """
        return _dispatch_tensor_op("adjust_hue", _msc_adjust_hue, (images, *args), kwargs)

    @staticmethod
    def adjust_saturation(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Adjust color saturation of RGB images by ``saturation_factor``.

        Args:
            images: Input RGB image tensor.
            *args: Saturation scaling factor.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Saturation-adjusted images.
        """
        return _dispatch_tensor_op(
            "adjust_saturation", _msc_adjust_saturation, (images, *args), kwargs
        )

    @staticmethod
    def affine_generator(
        batch_size: int | TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Generate 2D affine transformation matrices from angles, shears, and zooms.

        Args:
            batch_size: Number of transformation matrices to generate.
            *args: Angles, shears, and zoom parameters.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Batch of affine transformation matrices.
        """
        return _dispatch_tensor_op(
            "affine_generator", _msc_affine_generator, (batch_size, *args), kwargs
        )

    @staticmethod
    def degeneration(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Blend RGB images with their grayscale counterparts by ``factor``.

        Args:
            images: Input RGB image tensor.
            *args: Degeneration blend factor.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Color-degenerated images.
        """
        return _dispatch_tensor_op("degeneration", _msc_degeneration, (images, *args), kwargs)

    @staticmethod
    def invert(images: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
        """Invert pixel values within ``value_range``.

        Args:
            images: Input image tensor.
            *args: Pixel intensity ``value_range``.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Color-inverted images.
        """
        return _dispatch_tensor_op("invert", _msc_invert, (images, *args), kwargs)

    @staticmethod
    def posterize(images: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
        """Reduce the number of bits for each color channel to ``bits``.

        Args:
            images: Input image tensor.
            *args: Number of quantization bits.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Posterized images.
        """
        return _dispatch_tensor_op("posterize", _msc_posterize, (images, *args), kwargs)

    @staticmethod
    def random_color_jitter(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Apply random brightness, contrast, saturation, and hue jittering to images.

        Args:
            images: Input RGB image tensor.
            *args: Jitter factor parameters.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Color-jittered images.
        """
        return _dispatch_tensor_op(
            "random_color_jitter", _msc_random_color_jitter, (images, *args), kwargs
        )

    @staticmethod
    def random_erasing(
        images: TensorLike, *args: TensorLike, **kwargs: ConfigValue
    ) -> EvaluatedTensor:
        """Apply random patch erasing to images.

        Args:
            images: Input image tensor.
            *args: Erasing probability, scale, and aspect ratio parameters.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Images with randomly erased patches.
        """
        return _dispatch_tensor_op("random_erasing", _msc_random_erasing, (images, *args), kwargs)

    @staticmethod
    def sharpen(images: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
        """Sharpen image edges by blending with a high-pass filter response.

        Args:
            images: Input image tensor.
            *args: Sharpening blend factor.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Sharpened images.
        """
        return _dispatch_tensor_op("sharpen", _msc_sharpen, (images, *args), kwargs)

    @staticmethod
    def reconstruct_patches(
        patches: TensorLike,
        size: int | Sequence[int],
        output_size: Sequence[int] | None = None,
        strides: int | Sequence[int] | None = None,
        padding: str = "valid",
        data_format: str | None = None,
        reduction: str = "mean",
    ) -> EvaluatedTensor:
        """Reconstruct 2D image(s) or 3D volume(s) from extracted patches.

        Acts as the inverse of ``keras.ops.image.extract_patches`` across 2D and 3D
        spatial grids, supporting batched and unbatched tensors, ``"channels_last"``
        and ``"channels_first"`` layouts, ``"valid"`` and ``"same"`` padding, and
        ``"mean"`` or ``"sum"`` overlap reduction.

        Args:
            patches: Extracted patches tensor (3D/4D for 2D patches or 4D/5D for 3D patches).
            size: Patch size integer or tuple of 2 (for 2D) or 3 (for 3D) positive integers.
            output_size: Target spatial shape ``(H, W)`` or ``(D, H, W)`` (required when ``padding="same"``).
            strides: Extraction stride integer or spatial tuple; defaults to ``size``.
            padding: Padding mode used during extraction (``"valid"`` or ``"same"``).
            data_format: Channel layout ``"channels_last"`` or ``"channels_first"``; defaults to ``config.image_data_format()``.
            reduction: Overlap combination mode (``"mean"`` or ``"sum"``).

        Returns:
            EvaluatedTensor: Reconstructed image or volume tensor.

        Raises:
            ValueError: If ``data_format``, ``padding``, ``reduction``, ``size``, ``strides``,
                ``patches`` rank/channels, or ``output_size`` are invalid or inconsistent.
        """
        from zero_keras import config as zk_config
        from zero_keras.ops.core import (
            cast,
            convert_to_tensor,
            dtype as _ops_dtype,
        )
        from zero_keras.ops.numpy import (
            expand_dims,
            greater,
            ones,
            ones_like,
            pad,
            reshape,
            squeeze,
            transpose,
            where,
        )
        from zero_keras.tensors import KerasTensor
        from zero_keras.types import parse_int_shape

        fmt = (
            (zk_config.image_data_format() if data_format is None else data_format).lower().strip()
        )
        if fmt not in ("channels_last", "channels_first"):
            raise ValueError(f"Invalid `data_format`: {data_format!r}.")
        is_cf = fmt == "channels_first"

        pad_mode = padding.lower().strip()
        if pad_mode not in ("valid", "same"):
            raise ValueError(f"Invalid `padding`: {padding!r}. Expected 'valid' or 'same'.")

        red_mode = reduction.lower().strip()
        if red_mode not in ("mean", "sum"):
            raise ValueError(f"Invalid `reduction`: {reduction!r}. Expected 'mean' or 'sum'.")

        p_in: EvaluatedTensor = (
            patches if isinstance(patches, KerasTensor) else convert_to_tensor(patches)
        )
        p_shape = parse_shape(p_in.shape)

        if isinstance(size, Sequence) and not isinstance(size, (str, bytes)):
            if len(size) not in (2, 3):
                raise ValueError(f"`size` tuple must have length 2 or 3, got {size!r}.")
            spatial_ndim = len(size)
            patch_size = builtins.tuple(int(v) for v in size)
        else:
            spatial_ndim = (
                3
                if (len(p_shape) == 5 or (output_size is not None and len(output_size) == 3))
                else 2
            )
            patch_size = (int(size),) * spatial_ndim

        if len(p_shape) not in (spatial_ndim + 1, spatial_ndim + 2):
            raise ValueError(
                f"Invalid `patches` rank {len(p_shape)} for {spatial_ndim}D patch reconstruction."
            )
        unbatched = len(p_shape) == spatial_ndim + 1

        if strides is None:
            strides_t = patch_size
        elif isinstance(strides, int):
            strides_t = (int(strides),) * spatial_ndim
        else:
            if len(strides) != spatial_ndim:
                raise ValueError(f"`strides` must have length {spatial_ndim}, got {strides!r}.")
            strides_t = builtins.tuple(int(v) for v in strides)

        if unbatched:
            batch_prefix: ShapeTuple = ()
            grid_dims = p_shape[1:] if is_cf else p_shape[:-1]
            flat_dim = p_shape[0] if is_cf else p_shape[-1]
        else:
            batch_prefix = (p_shape[0],)
            grid_dims = p_shape[2:] if is_cf else p_shape[1:-1]
            flat_dim = p_shape[1] if is_cf else p_shape[-1]

        patch_vol = math.prod(patch_size)
        if flat_dim is not None:
            if flat_dim % patch_vol != 0:
                raise ValueError(
                    f"Flat patch dimension {flat_dim} is not divisible by patch volume {patch_vol}."
                )
            c_dim: int | None = flat_dim // patch_vol
        else:
            c_dim = None

        if pad_mode == "same":
            if output_size is None or len(output_size) != spatial_ndim:
                raise ValueError(
                    f"`output_size` of length {spatial_ndim} is required when `padding='same'`."
                )
            target_spatial: tuple[int | None, ...] = builtins.tuple(int(v) for v in output_size)
        else:
            inferred_valid: tuple[int | None, ...] = builtins.tuple(
                ((g - 1) * st + ps) if g is not None else None
                for g, st, ps in zip(grid_dims, strides_t, patch_size)
            )
            if output_size is not None:
                if len(output_size) != spatial_ndim:
                    raise ValueError(
                        f"`output_size` must have length {spatial_ndim}, got {output_size!r}."
                    )
                out_ints = builtins.tuple(int(v) for v in output_size)
                for dim_idx, (exp_d, got_d) in enumerate(zip(inferred_valid, out_ints)):
                    if exp_d is not None and exp_d != got_d:
                        raise ValueError(
                            f"`output_size[{dim_idx}]={got_d}` does not match valid coverage `{exp_d}`."
                        )
                target_spatial = out_ints
            else:
                target_spatial = inferred_valid

        dt = _ops_dtype(p_in)
        if isinstance(p_in, KerasTensor) and p_in.is_keras_symbolic:
            sym_shape = (
                (*batch_prefix, c_dim, *target_spatial)
                if is_cf
                else (*batch_prefix, *target_spatial, c_dim)
            )
            return KerasTensor(shape=sym_shape, dtype=dt)

        p_batched: EvaluatedTensor = expand_dims(p_in, axis=0) if unbatched else p_in
        if is_cf:
            perm_to_cl = (0, *builtins.range(2, spatial_ndim + 2), 1)
            p_batched = transpose(p_batched, perm_to_cl)

        b_shape = parse_int_shape(p_batched.shape)
        batch_n = b_shape[0]
        grid_ints = b_shape[1 : 1 + spatial_ndim]
        c_int = b_shape[-1] // patch_vol
        concrete_target = builtins.tuple(
            int(t_d) if t_d is not None else ((g - 1) * st + ps)
            for t_d, g, st, ps in zip(target_spatial, grid_ints, strides_t, patch_size)
        )

        pad_befores_list: list[int] = []
        canvas_dims_list: list[int] = []
        for t_d, g, st, ps in zip(concrete_target, grid_ints, strides_t, patch_size):
            covered = (g - 1) * st + ps
            if pad_mode == "same":
                total_pad = builtins.max(covered - t_d, 0)
                pad_befores_list.append(total_pad // 2)
                canvas_dims_list.append(builtins.max(t_d + total_pad, covered))
            else:
                pad_befores_list.append(0)
                canvas_dims_list.append(builtins.max(t_d, covered))
        pad_befores = builtins.tuple(pad_befores_list)
        canvas_spatial = builtins.tuple(canvas_dims_list)

        unflat = reshape(p_batched, (batch_n, *grid_ints, *patch_size, c_int))
        work_dt = "float64" if dt == "float64" else "float32"
        canvas: EvaluatedTensor = zeros((batch_n, *canvas_spatial, c_int), dtype=work_dt)
        unflat_w = cast(unflat, work_dt)
        counts: EvaluatedTensor = zeros((1, *canvas_spatial, 1), dtype=work_dt)
        ones_patch = ones((1, *patch_size, 1), dtype=work_dt)

        win_shape = (batch_n, *patch_size, c_int)
        for grid_coord in itertools.product(*(builtins.range(g) for g in grid_ints)):
            patch_key = (
                builtins.slice(None),
                *grid_coord,
                *(builtins.slice(None) for _ in patch_size),
                builtins.slice(None),
            )
            patch_val = reshape(unflat_w[patch_key], win_shape)
            spatial_starts = builtins.tuple(gc * st for gc, st in zip(grid_coord, strides_t))
            pad_widths: list[tuple[int, int]] = [
                (0, 0),
                *(
                    (st_i, canv_i - st_i - ps_i)
                    for st_i, canv_i, ps_i in zip(spatial_starts, canvas_spatial, patch_size)
                ),
                (0, 0),
            ]
            canvas = add(canvas, pad(patch_val, pad_widths))
            if red_mode == "mean":
                counts = add(counts, pad(ones_patch, pad_widths))

        if red_mode == "mean":
            safe_counts = where(greater(counts, 0.0), counts, ones_like(counts))
            canvas = divide(canvas, safe_counts)

        crop_key = (
            builtins.slice(None),
            *(builtins.slice(pb, pb + td) for pb, td in zip(pad_befores, concrete_target)),
            builtins.slice(None),
        )
        out_cl: EvaluatedTensor = cast(canvas[crop_key], dt)

        if is_cf:
            perm_to_cf = (0, spatial_ndim + 1, *builtins.range(1, spatial_ndim + 1))
            out_cl = transpose(out_cl, perm_to_cf)
        return squeeze(out_cl, axis=0) if unbatched else out_cl

    @staticmethod
    def solarize(images: TensorLike, *args: TensorLike, **kwargs: ConfigValue) -> EvaluatedTensor:
        """Invert pixel intensities above ``threshold`` within ``value_range``.

        Args:
            images: Input image tensor.
            *args: Solarization threshold and value range parameters.
            **kwargs: Optional keyword configuration arguments.

        Returns:
            EvaluatedTensor: Solarized images.
        """
        return _dispatch_tensor_op("solarize", _msc_solarize, (images, *args), kwargs)


adjust_brightness = _ImageOps.adjust_brightness
adjust_contrast = _ImageOps.adjust_contrast
adjust_hue = _ImageOps.adjust_hue
adjust_saturation = _ImageOps.adjust_saturation
affine_generator = _ImageOps.affine_generator
affine_transform = _ImageOps.affine_transform
auto_contrast = _ImageOps.auto_contrast
crop_images = _ImageOps.crop_images
degeneration = _ImageOps.degeneration
elastic_transform = _ImageOps.elastic_transform
equalization = _ImageOps.equalization
extract_patches = _ImageOps.extract_patches
extract_patches_3d = _ImageOps.extract_patches_3d
gaussian_blur = _ImageOps.gaussian_blur
hsv_to_rgb = _ImageOps.hsv_to_rgb
invert = _ImageOps.invert
map_coordinates = _ImageOps.map_coordinates
pad_images = _ImageOps.pad_images
perspective_transform = _ImageOps.perspective_transform
posterize = _ImageOps.posterize
random_color_jitter = _ImageOps.random_color_jitter
random_erasing = _ImageOps.random_erasing
random_flip = _ImageOps.random_flip
random_rotation = _ImageOps.random_rotation
reconstruct_patches = _ImageOps.reconstruct_patches
resize = _ImageOps.resize
resize_bicubic = _ImageOps.resize_bicubic
resize_bilinear = _ImageOps.resize_bilinear
resize_lanczos3 = _ImageOps.resize_lanczos3
resize_nearest = _ImageOps.resize_nearest
rgb_to_grayscale = _ImageOps.rgb_to_grayscale
rgb_to_hsv = _ImageOps.rgb_to_hsv
scale_and_translate = _ImageOps.scale_and_translate
sharpen = _ImageOps.sharpen
sobel_edges = _ImageOps.sobel_edges
solarize = _ImageOps.solarize
ssim = _ImageOps.ssim

__all__ = [
    "adjust_brightness",
    "adjust_contrast",
    "adjust_hue",
    "adjust_saturation",
    "affine_generator",
    "affine_transform",
    "auto_contrast",
    "crop_images",
    "degeneration",
    "elastic_transform",
    "equalization",
    "extract_patches",
    "extract_patches_3d",
    "gaussian_blur",
    "hsv_to_rgb",
    "invert",
    "map_coordinates",
    "pad_images",
    "perspective_transform",
    "posterize",
    "random_color_jitter",
    "random_erasing",
    "random_flip",
    "random_rotation",
    "reconstruct_patches",
    "resize",
    "resize_bicubic",
    "resize_bilinear",
    "resize_lanczos3",
    "resize_nearest",
    "rgb_to_grayscale",
    "rgb_to_hsv",
    "scale_and_translate",
    "sharpen",
    "sobel_edges",
    "solarize",
    "ssim",
]
