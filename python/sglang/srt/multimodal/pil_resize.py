"""Pillow's 8-bit bicubic resize in integer torch ops, bit for bit on any device.

Follows Pillow's src/libImaging/Resample.c: double coefficients quantized to 22 bits,
an integer sum and a uint8 clip per pass, and Pillow's pass order. A float resize such
as F.interpolate rounds differently, so its pixels differ from Pillow's.
"""

import functools
import math

import numpy as np
import PIL
import torch
from packaging.version import Version

# Resample.c's PRECISION_BITS for 8-bit images.
_PRECISION_BITS = 32 - 8 - 2
# Pillow 13 runs the vertical pass first when the height shrinks by more than twice
# the width (python-pillow/Pillow#9549); earlier versions always start horizontally.
_VERTICAL_PASS_CAN_GO_FIRST = Version(PIL.__version__).major >= 13


def _bicubic(x: np.ndarray) -> np.ndarray:
    # Resample.c's bicubic_filter, a = -0.5, in its operation order.
    x = np.abs(x)
    near = (1.5 * x - 2.5) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * -0.5
    return np.where(x < 1.0, near, np.where(x < 2.0, far, 0.0))


@functools.lru_cache(maxsize=256)
def _coefficients(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """[taps, out_size] input indices and int32 weights, as precompute_coeffs and
    normalize_coeffs_8bpc compute them; unused taps read the last pixel with weight 0."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 2.0 * filterscale
    taps = np.arange(math.ceil(support) * 2 + 1)
    center = (np.arange(out_size) + 0.5) * scale
    # astype truncates toward zero, as C's (int) cast does.
    xmin = np.maximum((center - support + 0.5).astype(np.int64), 0)
    xmax = np.minimum((center + support + 0.5).astype(np.int64), in_size) - xmin
    k = _bicubic(((taps + xmin[:, None]) - center[:, None] + 0.5) * (1.0 / filterscale))
    k[taps >= xmax[:, None]] = 0.0
    # Summed tap by tap as C does; np.sum adds pairwise.
    ww = np.add.accumulate(k, axis=1)[:, -1:]
    k = np.divide(k, ww, out=k, where=ww != 0.0)
    weights = (np.where(k < 0, -0.5, 0.5) + k * (1 << _PRECISION_BITS)).astype(np.int32)
    indices = np.minimum(xmin[:, None] + taps, in_size - 1)
    return np.ascontiguousarray(indices.T), np.ascontiguousarray(weights.T)


def _resample(pixels: torch.Tensor, *, dim: int, out_size: int) -> torch.Tensor:
    """One pass along `dim` of a uint8 tensor: an int32 sum per output, then a clip."""
    dim %= pixels.dim()
    indices, weights = _coefficients(pixels.shape[dim], out_size)
    # Copied per call: a caller may run this in a CUDA memory pool it then releases.
    indices = torch.from_numpy(indices).to(pixels.device)
    weights = torch.from_numpy(weights).to(pixels.device)
    # A tap's weights broadcast over the dimensions after `dim`.
    weight_shape = (out_size,) + (1,) * (pixels.dim() - 1 - dim)
    shape = list(pixels.shape)
    shape[dim] = out_size
    total = torch.full(
        shape, 1 << (_PRECISION_BITS - 1), dtype=torch.int32, device=pixels.device
    )
    for tap_indices, tap_weights in zip(indices, weights):
        tap = pixels.index_select(dim, tap_indices).to(torch.int32)
        total += tap * tap_weights.view(weight_shape)
    # Resample.c's clip8: an arithmetic shift, then a clamp to uint8.
    return (total >> _PRECISION_BITS).clamp_(0, 255).to(torch.uint8)


def resize_bicubic(pixels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """A [C, H, W] uint8 tensor resized to (height, width) as PIL's Image.resize does
    with BICUBIC, on the tensor's device."""
    in_height, in_width = pixels.shape[-2:]
    height, width = size
    vertical_first = (
        _VERTICAL_PASS_CAN_GO_FIRST
        and in_height - height > 0
        and in_height - height > (in_width - width) * 2
    )
    passes = (
        ((-2, height), (-1, width)) if vertical_first else ((-1, width), (-2, height))
    )
    for dim, out_size in passes:
        if pixels.shape[dim] != out_size:
            pixels = _resample(pixels, dim=dim, out_size=out_size)
    return pixels
