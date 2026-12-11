"""CLAHE, thresholding (including Otsu), in-range masking, and masked copy."""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Sequence

from mars_isp._buffers import storage
from mars_isp._ffi import (
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    NativeUnavailableError,
    _alloc_out_buf,
    _isp_function,
)
from mars_isp.cv.filters import _parse_img

if TYPE_CHECKING:
    import numpy as np

_THRESH_MODES = {"binary": 0, "binary_inv": 1, "trunc": 2, "tozero": 3, "tozero_inv": 4, "otsu": 5}


def clahe(
    src: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) per channel (preserves alpha)."""
    fn = _isp_function("mars_isp_clahe_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_clahe_v1 is unavailable")
        return None
    parsed = _parse_img(src, dtypes=("uint8", "uint16"), allowed_ch=(1, 3, 4))
    if parsed is None:
        if strict:
            raise ValueError("Expected 2D/3D (1/3/4ch) uint8 or uint16 array")
        return None
    s, sw, sh, ch = parsed
    gx, gy = int(tile_grid[0]), int(tile_grid[1])
    out_buf = _alloc_out_buf(out, s.shape, s.dtype, s)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(s.itemsize), float(clip_limit), gx, gy)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_clahe_v1 failed with status={rc}")
        return None
    return out_buf


def threshold(
    src: np.ndarray,
    thresh: float = 127.0,
    maxval: float = 255.0,
    mode: str = "binary",
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> tuple[float, np.ndarray] | None:
    """Apply thresholding (``binary``, ``binary_inv``, ``trunc``, ``tozero``, ``tozero_inv``, ``otsu``), returning ``(used_thresh, dst)``."""
    buffers = storage(src)

    mode_id = _THRESH_MODES.get(mode)
    if mode_id is None:
        raise ValueError(f"Unsupported threshold mode: {mode!r}")
    fn = _isp_function("mars_isp_threshold_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_INT, ctypes.POINTER(_C_FLOAT)))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_threshold_v1 is unavailable")
        return None
    if src is None or src.dtype.name not in ("uint8", "uint16") or src.size == 0:
        if strict:
            raise ValueError("Expected non-empty uint8 or uint16 array")
        return None
    s = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, s.shape, s.dtype, s)
    used_thr = _C_FLOAT(0.0)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, s.size, int(s.itemsize), float(thresh), float(maxval), mode_id, ctypes.byref(used_thr))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_threshold_v1 failed with status={rc}")
        return None
    return float(used_thr.value), out_buf


def in_range(
    src: np.ndarray,
    lower: float | Sequence[float],
    upper: float | Sequence[float],
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Return a uint8 mask (255 where ``lower <= px <= upper`` across all channels, else 0)."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_in_range_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_in_range_v1 is unavailable")
        return None
    parsed = _parse_img(src, dtypes=("uint8", "uint16", "float32"), allowed_ch=(1, 3, 4))
    if parsed is None:
        if strict:
            raise ValueError("Expected 2D/3D (1/3/4ch) uint8/uint16/float32 array")
        return None
    s, sw, sh, ch = parsed

    def limits(value):
        try:
            values = tuple(value)
        except TypeError:
            values = (value,)
        if len(values) == 1:
            values *= ch
        if len(values) != ch:
            raise ValueError(f"Expected a scalar or {ch} channel bounds")
        return (_C_FLOAT * ch)(*values)

    lo_arr, hi_arr = limits(lower), limits(upper)
    out_buf = _alloc_out_buf(out, (sh, sw), buffers.uint8, s)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, sw * sh, ch, int(s.itemsize), lo_arr, hi_arr)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_in_range_v1 failed with status={rc}")
        return None
    return out_buf


def copy_masked(
    src: np.ndarray,
    mask: np.ndarray,
    dst: np.ndarray,
    *,
    strict: bool = False,
) -> np.ndarray | None:
    """Copy pixels from ``src`` into ``dst`` in-place wherever ``mask != 0``."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_copy_masked_v1", (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_copy_masked_v1 is unavailable")
        return None
    parsed = _parse_img(src, dtypes=("uint8", "uint16", "float32"), allowed_ch=(1, 3, 4))
    if (
        parsed is None
        or mask is None
        or mask.ndim != 2
        or mask.dtype != buffers.uint8
        or dst is None
        or dst.shape != src.shape
        or dst.dtype != src.dtype
        or not dst.flags.c_contiguous
        or not dst.flags.writeable
        or buffers.shares_memory(src, dst)
    ):
        if strict:
            raise ValueError("Invalid src/mask/dst buffers for copy_masked")
        return None
    s, sw, sh, ch = parsed
    if mask.shape != (sh, sw):
        if strict:
            raise ValueError("mask shape must match image (H, W)")
        return None
    m = buffers.require(mask, requirements=["C", "A"])
    rc = fn(s.ctypes.data, m.ctypes.data, dst.ctypes.data, sw * sh, ch, int(s.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_copy_masked_v1 failed with status={rc}")
        return None
    return dst
