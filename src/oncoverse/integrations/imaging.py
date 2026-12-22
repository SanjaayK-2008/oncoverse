from __future__ import annotations

import importlib
import os
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .conversion import to_numpy, to_tensor
from .deep import TorchModelAdapter, _positive_int
from .lazy import import_api, require


def _is_pillow_image(image: Any) -> bool:
    return type(image).__module__.startswith("PIL.")


def _is_path(value: Any) -> bool:
    return isinstance(value, (str, os.PathLike))


def _local_image_path(path: str | Path) -> Path:
    text = str(path)
    if "://" in text:
        raise ValueError("only local image paths are supported")
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"image does not exist: {source}")
    return source


def _numeric_image(image: Any) -> np.ndarray:
    values = to_numpy(image)
    if hasattr(image, "detach") and values.ndim == 3 and values.shape[0] in (1, 3, 4):
        values = np.moveaxis(values, 0, -1)
    if values.size == 0 or values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError("image must contain finite real numeric values")
    if values.ndim == 2:
        return values
    if values.ndim != 3 or values.shape[-1] not in (1, 3, 4):
        raise ValueError("image must be HWC with 1, 3, or 4 channels; torch tensors may be CHW")
    return values


def _copy_image(image: Any) -> Any:
    if _is_pillow_image(image):
        pillow = require("Pillow")
        if not isinstance(image, pillow.Image.Image):
            raise TypeError("expected a Pillow Image")
        return image.copy()
    if _is_path(image):
        return _local_image_path(image)
    return np.array(_numeric_image(image), copy=True)


def _to_pillow(image: Any) -> Any:
    pillow = require("Pillow")
    if _is_pillow_image(image):
        if not isinstance(image, pillow.Image.Image):
            raise TypeError("expected a Pillow Image")
        return image.copy()
    values = _numeric_image(image)
    if values.dtype.kind == "b":
        values = values.astype(np.uint8)
    elif values.dtype.kind == "f" and values.min() >= 0 and values.max() <= 1:
        values = values * 255.0
    if values.dtype != np.uint8:
        values = np.clip(values, 0, 255).astype(np.uint8)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    try:
        return pillow.Image.fromarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("Pillow supports one, three, or four image channels") from exc


def _validate_size(size) -> tuple[int, int]:
    if isinstance(size, (str, bytes)):
        raise ValueError("size must be (width, height)")
    try:
        width, height = size
    except (TypeError, ValueError) as exc:
        raise ValueError("size must be (width, height)") from exc
    return _positive_int(width, "width"), _positive_int(height, "height")


def _color_name(color: str) -> str:
    value = str(color).lower()
    if value in ("grayscale", "l"):
        value = "gray"
    if value not in ("rgb", "bgr", "gray", "rgba"):
        raise ValueError("color must be 'RGB', 'BGR', 'gray', or 'RGBA'")
    return value


def load_image(path: str | Path, backend: str = "pillow", color: str = "RGB"):
    """Load a local image as Pillow, OpenCV-order HWC, or scikit-image RGB HWC."""
    source = _local_image_path(path)
    color = _color_name(color)
    backend = str(backend).lower()
    if backend == "pillow":
        if color == "bgr":
            raise ValueError("Pillow cannot represent BGR channel order; use backend='opencv'")
        pillow = require("Pillow")
        mode = {"rgb": "RGB", "gray": "L", "rgba": "RGBA"}[color]
        with pillow.Image.open(source) as image:
            return image.convert(mode).copy()
    if backend in ("opencv", "cv2"):
        image = opencv_read(source)
        code = "identity" if color == "bgr" else f"bgr2{color}"
        return opencv_cvt_color(image, code)
    if backend in ("skimage", "scikit-image"):
        require("scikit-image")
        io = importlib.import_module("skimage.io")
        image = np.asarray(io.imread(str(source)))
        if color == "gray":
            return skimage_rgb2gray(image)
        if image.ndim == 2 or image.shape[-1] == 1:
            image = np.repeat(image[..., 0] if image.ndim == 3 else image, 3, axis=-1)
        if color == "bgr":
            image = image[..., [2, 1, 0]]
        elif color == "rgba" and image.shape[-1] == 3:
            fill = 1.0 if image.dtype.kind == "f" else 255
            alpha = np.full((*image.shape[:2], 1), fill, dtype=image.dtype)
            image = np.concatenate((image, alpha), axis=-1)
        return image
    raise ValueError("backend must be 'pillow', 'opencv', or 'skimage'")


def opencv_read(path: str | Path) -> np.ndarray:
    """Read a local image as an 8-bit BGR ndarray."""
    source = _local_image_path(path)
    cv2 = require("opencv-python")
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {source}")
    return image


def _to_opencv(image: Any) -> np.ndarray:
    if _is_pillow_image(image):
        pillow = require("Pillow")
        if not isinstance(image, pillow.Image.Image):
            raise TypeError("expected a Pillow Image")
        image = image.copy()
        if image.mode not in ("L", "RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in image.mode else "RGB")
        values = np.asarray(image)
        if values.ndim == 3 and values.shape[-1] == 3:
            values = values[..., ::-1]
        elif values.ndim == 3 and values.shape[-1] == 4:
            values = values[..., [2, 1, 0, 3]]
    else:
        values = np.array(_numeric_image(image), copy=True)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.dtype.kind == "b":
        values = values.astype(np.uint8)
    elif values.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        values = values.astype(np.float32)
    return np.ascontiguousarray(values)


def opencv_cvt_color(image: Any, code: str | int) -> np.ndarray:
    """Convert OpenCV-order arrays; NumPy inputs are interpreted as BGR/BGRA."""
    cv2 = require("opencv-python")
    codes = {
        "identity": None, "bgr2rgb": cv2.COLOR_BGR2RGB,
        "rgb2bgr": cv2.COLOR_RGB2BGR, "bgr2gray": cv2.COLOR_BGR2GRAY,
        "rgb2gray": cv2.COLOR_RGB2GRAY, "bgr2rgba": cv2.COLOR_BGR2RGBA,
        "bgra2rgb": cv2.COLOR_BGRA2RGB, "bgra2bgr": cv2.COLOR_BGRA2BGR,
        "rgba2bgra": cv2.COLOR_RGBA2BGRA, "rgba2bgr": cv2.COLOR_RGBA2BGR,
        "bgra2gray": cv2.COLOR_BGRA2GRAY, "gray2bgr": cv2.COLOR_GRAY2BGR,
        "gray2rgb": cv2.COLOR_GRAY2RGB, "gray2rgba": cv2.COLOR_GRAY2RGBA,
    }
    values = _to_opencv(image)
    if isinstance(code, str):
        key = code.lower()
        if key not in codes:
            raise ValueError(f"unsupported color conversion {code!r}")
        if codes[key] is None:
            return values.copy()
        code = codes[key]
    elif not isinstance(code, (int, np.integer)):
        raise TypeError("code must be a supported string or OpenCV integer constant")
    return cv2.cvtColor(values, int(code))


def opencv_grayscale(image: Any) -> np.ndarray:
    """Convert a BGR/BGRA image to grayscale."""
    cv2 = require("opencv-python")
    values = _to_opencv(image)
    if values.ndim == 2:
        return values.copy()
    code = cv2.COLOR_BGRA2GRAY if values.shape[-1] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(values, code)


def opencv_resize(image: Any, size=(224, 224), interpolation: str = "linear") -> np.ndarray:
    """Resize an OpenCV-order image to ``(width, height)``."""
    cv2 = require("opencv-python")
    width, height = _validate_size(size)
    methods = {
        "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC,
        "nearest": cv2.INTER_NEAREST, "area": cv2.INTER_AREA,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    key = str(interpolation).lower()
    if key not in methods:
        raise ValueError(f"unknown interpolation {interpolation!r}")
    return cv2.resize(_to_opencv(image), (width, height), interpolation=methods[key])


def opencv_threshold(
    image: Any, thresh: float = 127, maxval: float = 255, type: str = "binary",
) -> tuple[float, np.ndarray]:
    """Threshold grayscale data and return ``(used_threshold, binary_image)``."""
    cv2 = require("opencv-python")
    values = opencv_grayscale(image)
    methods = {
        "binary": cv2.THRESH_BINARY, "binary_inv": cv2.THRESH_BINARY_INV,
        "trunc": cv2.THRESH_TRUNC, "tozero": cv2.THRESH_TOZERO,
        "tozero_inv": cv2.THRESH_TOZERO_INV,
    }
    key = str(type).lower()
    if key not in methods:
        raise ValueError(f"unknown threshold type {type!r}")
    return cv2.threshold(values, float(thresh), float(maxval), methods[key])


def opencv_gaussian_blur(image: Any, ksize=(5, 5), sigma: float = 0, **kwargs) -> np.ndarray:
    """Apply an OpenCV Gaussian blur with a positive odd-sized kernel."""
    cv2 = require("opencv-python")
    if isinstance(ksize, Integral) and not isinstance(ksize, (bool, np.bool_)):
        ksize = (int(ksize), int(ksize))
    try:
        kernel = tuple(_positive_int(value, "kernel size") for value in ksize)
    except TypeError as exc:
        raise TypeError("ksize must be an integer or pair of integers") from exc
    if len(kernel) != 2 or any(value % 2 == 0 for value in kernel):
        raise ValueError("Gaussian kernel dimensions must be positive odd integers")
    if not isinstance(sigma, Real) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be a non-negative finite number")
    return cv2.GaussianBlur(_to_opencv(image), kernel, float(sigma), **kwargs)


def _channel_stats(mean, std, channels: int) -> tuple[np.ndarray, np.ndarray]:
    def values(value, name):
        if value is None:
            return None
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 0:
            array = np.repeat(array, channels)
        if array.shape != (channels,) or not np.isfinite(array).all():
            raise ValueError(f"{name} must contain one finite value per channel")
        return array

    center, scale = values(mean, "mean"), values(std, "std")
    if (center is None) != (scale is None):
        raise ValueError("mean and std must be supplied together")
    if scale is not None and np.any(scale == 0):
        raise ValueError("std values must be non-zero")
    return center, scale


def _scale_values(values: np.ndarray) -> np.ndarray:
    result = values.astype(np.float32, copy=False)
    if values.dtype.kind in "ui":
        result = result / float(np.iinfo(values.dtype).max)
    elif values.dtype.kind == "b":
        result = result.astype(np.float32)
    elif values.min() < 0 or values.max() > 1:
        result = result / 255.0
    return result


def _hwc(values: np.ndarray) -> np.ndarray:
    return values[..., None] if values.ndim == 2 else values


def preprocess_image(
    image: Any,
    size=(224, 224),
    backend: str = "pillow",
    normalize: bool = False,
    color: str = "rgb",
    *,
    return_tensor: bool = False,
    interpolation: str = "bilinear",
    mean=None,
    std=None,
) -> Any:
    """Return HWC NumPy or CHW float32 tensors; NumPy is RGB except for OpenCV BGR."""
    width, height = _validate_size(size)
    color = _color_name(color)
    backend = str(backend).lower()
    if backend not in ("pillow", "opencv", "cv2", "skimage", "scikit-image", "torchvision"):
        raise ValueError("backend must be 'pillow', 'opencv', 'skimage', or 'torchvision'")
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be boolean")
    if not isinstance(return_tensor, (bool, np.bool_)):
        raise ValueError("return_tensor must be boolean")
    key = str(interpolation).lower()
    if _is_path(image):
        image = load_image(
            image, backend="opencv" if backend in ("opencv", "cv2") else "pillow",
            color="bgr" if backend in ("opencv", "cv2") else "rgb",
        )
    tensor_output = None
    if backend == "pillow":
        pillow = require("Pillow")
        methods = {
            "nearest": pillow.Image.Resampling.NEAREST,
            "bilinear": pillow.Image.Resampling.BILINEAR,
            "bicubic": pillow.Image.Resampling.BICUBIC,
            "lanczos": pillow.Image.Resampling.LANCZOS,
            "area": pillow.Image.Resampling.BOX,
        }
        if key not in methods:
            raise ValueError(f"unknown Pillow interpolation {interpolation!r}")
        pillow_image = _to_pillow(image)
        mode = {"rgb": "RGB", "gray": "L", "rgba": "RGBA"}.get(color, "RGB")
        values = np.array(
            pillow_image.convert(mode).resize((width, height), resample=methods[key]),
            copy=True,
        )
        if color == "bgr":
            values = values[..., ::-1]
    elif backend in ("opencv", "cv2"):
        methods = {"linear": "linear", "bilinear": "linear", "cubic": "cubic",
                   "bicubic": "cubic", "nearest": "nearest", "area": "area",
                   "lanczos": "lanczos"}
        if key not in methods:
            raise ValueError(f"unknown OpenCV interpolation {interpolation!r}")
        values = opencv_resize(image, (width, height), methods[key])
        if color == "gray":
            values = opencv_grayscale(values)
        elif color == "rgb":
            code = "gray2rgb" if values.ndim == 2 else "bgra2rgb" if values.shape[-1] == 4 else "bgr2rgb"
            values = opencv_cvt_color(values, code)
        elif color == "bgr" and values.ndim == 2:
            values = opencv_cvt_color(values, "gray2bgr")
        elif color == "bgr" and values.ndim == 3 and values.shape[-1] == 4:
            values = opencv_cvt_color(values, "bgra2bgr")
        elif color == "rgba":
            values = opencv_cvt_color(values, "bgr2rgba" if values.ndim == 2 or values.shape[-1] == 3 else "identity")
    elif backend in ("skimage", "scikit-image"):
        require("scikit-image")
        transform = importlib.import_module("skimage.transform")
        methods = {"nearest": 0, "bilinear": 1, "bicubic": 3, "area": 1}
        if key not in methods:
            raise ValueError(f"unknown scikit-image interpolation {interpolation!r}")
        source = np.asarray(_to_pillow(image)) if _is_pillow_image(image) else _numeric_image(image)
        values = np.asarray(transform.resize(
            source, (height, width), order=methods[key],
            anti_aliasing=key != "nearest", preserve_range=True,
        ))
        if color == "gray":
            values = skimage_rgb2gray(values)
        else:
            rgb = np.repeat(values, 3, axis=-1) if values.ndim == 2 or values.shape[-1] == 1 else values[..., :3]
            if color == "rgba":
                alpha = values[..., 3:4] if values.ndim == 3 and values.shape[-1] == 4 else np.full(
                    (*rgb.shape[:2], 1), 255 if np.issubdtype(values.dtype, np.integer) else 1.0,
                    dtype=values.dtype,
                )
                rgb = np.concatenate((rgb, alpha), axis=-1)
            values = rgb[..., ::-1] if color == "bgr" else rgb
    elif backend == "torchvision":
        transforms = import_api("torchvision", "transforms")
        modes = {
            "nearest": transforms.InterpolationMode.NEAREST,
            "bilinear": transforms.InterpolationMode.BILINEAR,
            "bicubic": transforms.InterpolationMode.BICUBIC,
            "lanczos": transforms.InterpolationMode.LANCZOS,
            "area": transforms.InterpolationMode.BOX,
        }
        if key not in modes:
            raise ValueError(f"unknown torchvision interpolation {interpolation!r}")
        pillow_image = _to_pillow(image).convert("RGBA" if color == "rgba" else "RGB")
        operations = [transforms.Resize((height, width), interpolation=modes[key])]
        if color == "gray":
            operations.append(transforms.Grayscale(num_output_channels=1))
        operations.append(transforms.ToTensor())
        tensor_output = transforms.Compose(operations)(pillow_image)
        if color == "bgr":
            tensor_output = tensor_output[[2, 1, 0]]
    channels = 1 if color == "gray" else 4 if color == "rgba" else 3
    center, scale = _channel_stats(mean, std, channels)
    if center is not None:
        normalize = True
    if tensor_output is not None:
        torch = require("torch")
        if center is not None:
            tensor_output = (tensor_output - torch.as_tensor(center, device=tensor_output.device)[:, None, None]) / torch.as_tensor(
                scale, device=tensor_output.device
            )[:, None, None]
        if return_tensor:
            return tensor_output.float()
        values = tensor_output.permute(1, 2, 0).detach().cpu().numpy()
        if not normalize:
            values = np.rint(values * 255.0).astype(np.uint8)
        return np.array(_hwc(values), copy=True)
    values = _hwc(values)
    if normalize or return_tensor:
        values = _scale_values(values)
    if not return_tensor:
        if center is not None:
            values = (values - center) / scale
        return np.array(values, copy=True)
    torch = require("torch")
    tensor = torch.as_tensor(np.moveaxis(values, -1, 0), dtype=torch.float32)
    if center is not None:
        tensor = (tensor - torch.as_tensor(center)[:, None, None]) / torch.as_tensor(scale)[:, None, None]
    return tensor


def skimage_rgb2gray(image: Any, **kwargs) -> np.ndarray:
    """Convert RGB/RGBA image data to scikit-image grayscale float values."""
    require("scikit-image")
    color = importlib.import_module("skimage.color")
    values = _numeric_image(image)
    if values.ndim == 2 or values.shape[-1] == 1:
        gray = values[..., 0] if values.ndim == 3 else values
        gray = gray.astype(np.float32)
        return gray / float(np.iinfo(values.dtype).max) if values.dtype.kind in "ui" else gray
    return np.asarray(color.rgb2gray(values[..., :3], **kwargs))


def skimage_gaussian(image: Any, sigma: float = 1, **kwargs) -> np.ndarray:
    """Apply Gaussian smoothing independently along image channels."""
    require("scikit-image")
    filters = importlib.import_module("skimage.filters")
    values = _numeric_image(image)
    if values.ndim == 3 and "channel_axis" not in kwargs:
        kwargs["channel_axis"] = -1
    return np.asarray(filters.gaussian(values, sigma=sigma, **kwargs))


def skimage_sobel(image: Any, **kwargs) -> np.ndarray:
    """Compute Sobel edges after converting color input to grayscale."""
    require("scikit-image")
    filters = importlib.import_module("skimage.filters")
    return np.asarray(filters.sobel(skimage_rgb2gray(image), **kwargs))


def regionprops_table(
    label_image: Any,
    intensity_image: Any = None,
    properties=("area", "centroid", "mean_intensity"),
) -> dict[str, np.ndarray]:
    """Measure non-negative integer labeled regions with scikit-image."""
    require("scikit-image")
    measure = importlib.import_module("skimage.measure")
    labels = _numeric_image(label_image)
    if labels.dtype.kind not in "iu" or labels.ndim not in (2, 3) or np.any(labels < 0):
        raise ValueError("label_image must be a non-negative integer 2D or 3D array")
    intensity = None if intensity_image is None else _numeric_image(intensity_image)
    if intensity is not None and intensity.shape != labels.shape:
        raise ValueError("intensity_image and label_image must have the same shape")
    properties = (properties,) if isinstance(properties, str) else tuple(properties)
    if not properties:
        raise ValueError("properties must not be empty")
    if intensity is None:
        properties = tuple(value for value in properties if value != "mean_intensity")
    return {key: np.asarray(value) for key, value in measure.regionprops_table(
        labels, intensity, properties=properties
    ).items()}


def skimage_watershed(image: Any, markers: Any = None, mask: Any = None, **kwargs) -> np.ndarray:
    """Wrap scikit-image watershed with image/marker shape validation."""
    require("scikit-image")
    segmentation = importlib.import_module("skimage.segmentation")
    values = _numeric_image(image)
    marker_values = None if markers is None else _numeric_image(markers)
    mask_values = None if mask is None else _numeric_image(mask)
    if marker_values is not None and marker_values.shape != values.shape:
        raise ValueError("markers and image must have the same shape")
    if mask_values is not None and mask_values.shape != values.shape:
        raise ValueError("mask and image must have the same shape")
    return np.asarray(segmentation.watershed(values, markers=marker_values, mask=mask_values, **kwargs))


region_measurements = regionprops_table


def make_albumentations(transforms=None):
    """Create an Albumentations Compose pipeline from callable transforms."""
    Compose = import_api("albumentations", "Compose")
    if transforms is None:
        transforms = []
    if isinstance(transforms, (str, bytes)):
        raise TypeError("transforms must be an iterable of Albumentations transforms")
    try:
        values = list(transforms)
    except TypeError as exc:
        raise TypeError("transforms must be an iterable") from exc
    if not all(callable(value) for value in values):
        raise TypeError("all transforms must be callable")
    return Compose(values)


def _monai_keys(keys) -> tuple[str, ...]:
    values = (keys,) if isinstance(keys, str) else tuple(keys)
    if not values or not all(isinstance(key, str) and key for key in values):
        raise ValueError("keys must contain at least one non-empty string")
    return values


def monai_compose(transforms=None, **kwargs):
    """Create a MONAI Compose pipeline."""
    require("monai")
    transforms_api = importlib.import_module("monai.transforms")
    return transforms_api.Compose([] if transforms is None else list(transforms), **kwargs)


def monai_load_image(keys="image", **kwargs):
    """Create a MONAI LoadImage transform for local medical-image paths."""
    require("monai")
    transforms = importlib.import_module("monai.transforms")
    kwargs.setdefault("image_only", True)
    return transforms.LoadImage(keys=_monai_keys(keys), **kwargs)


def monai_ensure_channel_first(keys="image", **kwargs):
    """Create a MONAI EnsureChannelFirst transform."""
    require("monai")
    transforms = importlib.import_module("monai.transforms")
    return transforms.EnsureChannelFirst(keys=_monai_keys(keys), **kwargs)


def monai_scale_intensity(keys="image", **kwargs):
    """Create a MONAI ScaleIntensity transform."""
    require("monai")
    transforms = importlib.import_module("monai.transforms")
    return transforms.ScaleIntensity(keys=_monai_keys(keys), **kwargs)


def monai_transform_pipeline(keys="image", load_image: bool = False):
    """Compose local loading, channel-first conversion, and intensity scaling."""
    key_values = _monai_keys(keys)
    if not isinstance(load_image, (bool, np.bool_)):
        raise ValueError("load_image must be boolean")
    operations = [monai_load_image(key_values)] if load_image else []
    operations.extend((monai_ensure_channel_first(key_values), monai_scale_intensity(key_values)))
    return monai_compose(operations)


def sliding_window_inference(
    model: Any, inputs: Any, roi_size, sw_batch_size: int = 1, **kwargs,
):
    """Run MONAI sliding-window inference on channel-first 2D or 3D tensors."""
    torch = require("torch")
    require("monai")
    inferers = importlib.import_module("monai.inferers")
    sw_batch_size = _positive_int(sw_batch_size, "sw_batch_size")
    tensor = to_tensor(inputs)
    if tensor.ndim not in (4, 5):
        raise ValueError("inputs must have shape (batch, channels, height, width) or 5D")
    spatial_dims = tensor.ndim - 2
    if isinstance(roi_size, Integral) and not isinstance(roi_size, (bool, np.bool_)):
        roi_size = (int(roi_size),) * spatial_dims
    roi = tuple(_positive_int(size, "roi size") for size in roi_size)
    if len(roi) != spatial_dims:
        raise ValueError("roi_size must match the input spatial dimensions")
    module = getattr(model, "model", model)
    if not callable(module):
        raise TypeError("model must be callable or expose a callable .model")
    parameter = next(module.parameters(), None) if hasattr(module, "parameters") else None
    if parameter is not None:
        tensor = tensor.to(device=parameter.device, dtype=parameter.dtype)
    original_training = {item: item.training for item in module.modules()} if hasattr(module, "modules") else {}
    try:
        if original_training:
            module.eval()
        with torch.inference_mode():
            result = inferers.sliding_window_inference(
                tensor, roi, sw_batch_size=sw_batch_size, predictor=module, **kwargs
            )
    finally:
        for item, training in original_training.items():
            item.training = training
    return result.detach().cpu()


sliding_window_predict = sliding_window_inference


class _TransformedImageDataset:
    def __init__(self, X, y=None, transform: Callable | None = None):
        if isinstance(X, np.ndarray) and X.ndim == 4:
            self.images = list(X)
        elif isinstance(X, (list, tuple)):
            self.images = list(X)
        elif isinstance(X, np.ndarray) or _is_pillow_image(X) or _is_path(X) or hasattr(X, "detach"):
            self.images = [X]
        else:
            try:
                self.images = list(X)
            except TypeError as exc:
                raise TypeError("X must be an image, path, or iterable of images") from exc
        if not self.images:
            raise ValueError("X must contain at least one image")
        self.transform = transform
        self.y = None
        if y is not None:
            self.y = to_numpy(y)
            if self.y.ndim not in (1, 2) or self.y.shape[0] != len(self.images):
                raise ValueError("y must align with the image samples")
            if self.y.dtype.kind not in "biuf" or not np.isfinite(self.y).all():
                raise ValueError("y must contain finite real numeric values")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = load_image(self.images[index]) if _is_path(self.images[index]) else _copy_image(self.images[index])
        value = self.transform(image)
        values = to_numpy(value)
        if not isinstance(value, np.ndarray) and not hasattr(value, "detach"):
            raise TypeError("image transforms must return a NumPy array or torch tensor")
        if values.ndim not in (2, 3) or values.size == 0 or values.dtype.kind not in "biuf" or not np.isfinite(values).all():
            raise ValueError("transformed images must be finite 2D or 3D numeric arrays")
        return value if self.y is None else (value, self.y[index])


class ImageModelAdapter(TorchModelAdapter):
    """Torch adapter applying validated transforms to PIL, array, or local-path images."""

    def __init__(self, model: Any, transform: Callable | None = None, **kwargs):
        if transform is not None and not callable(transform):
            raise TypeError("transform must be callable or None")
        self.transform = transform
        super().__init__(model, **kwargs)

    def _make_dataset(self, X, y=None):
        transform = self.transform
        if transform is None:
            transform = lambda image: preprocess_image(image, return_tensor=True, color="rgb")
        return _TransformedImageDataset(X, y, transform=transform)


ImageTorchAdapter = ImageModelAdapter


__all__ = [
    "ImageModelAdapter", "ImageTorchAdapter", "load_image", "make_albumentations",
    "monai_compose", "monai_ensure_channel_first", "monai_load_image",
    "monai_scale_intensity", "monai_transform_pipeline", "opencv_cvt_color",
    "opencv_gaussian_blur", "opencv_grayscale", "opencv_read", "opencv_resize",
    "opencv_threshold", "preprocess_image", "region_measurements",
    "regionprops_table", "skimage_gaussian", "skimage_rgb2gray", "skimage_sobel",
    "skimage_watershed", "sliding_window_inference", "sliding_window_predict",
]
