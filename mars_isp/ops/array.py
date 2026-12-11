"""Parallel Rust array compute bindings replacing slow single-threaded NumPy operations."""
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

if TYPE_CHECKING:
    import numpy as np

_SUPPORTED_DTYPES = ("uint8", "uint16", "float32")


def _require_array(arr: np.ndarray, *, dtypes: tuple[str, ...] = _SUPPORTED_DTYPES):
    buffers = storage(arr)

    if arr is None or arr.dtype.name not in dtypes or arr.size == 0:
        return None
    return buffers.require(arr, requirements=["C", "A"])


def absdiff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Compute element-wise ``|a - b|`` for ``uint8``, ``uint16``, or ``float32`` arrays in Rust."""
    fn = _isp_function("mars_isp_absdiff_v1", (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_absdiff_v1 is unavailable")
        return None
    sa = _require_array(a)
    sb = _require_array(b)
    if sa is None or sb is None or sa.shape != sb.shape or sa.dtype != sb.dtype:
        if strict:
            raise ValueError("Expected matching non-empty uint8/uint16/float32 arrays")
        return None
    out_buf = _alloc_out_buf(out, sa.shape, sa.dtype, sa, sb)
    rc = fn(sa.ctypes.data, sb.ctypes.data, out_buf.ctypes.data, sa.size, int(sa.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_absdiff_v1 failed with status={rc}")
        return None
    return out_buf


def add_weighted(
    a: np.ndarray,
    alpha: float,
    b: np.ndarray,
    beta: float,
    gamma: float = 0.0,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Compute ``a * alpha + b * beta + gamma`` (clamped for integers) in Rust."""
    fn = _isp_function("mars_isp_add_weighted_v1", (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_add_weighted_v1 is unavailable")
        return None
    sa = _require_array(a)
    sb = _require_array(b)
    if sa is None or sb is None or sa.shape != sb.shape or sa.dtype != sb.dtype:
        if strict:
            raise ValueError("Expected matching non-empty uint8/uint16/float32 arrays")
        return None
    out_buf = _alloc_out_buf(out, sa.shape, sa.dtype, sa, sb)
    rc = fn(sa.ctypes.data, sb.ctypes.data, out_buf.ctypes.data, sa.size, float(alpha), float(beta), float(gamma), int(sa.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_add_weighted_v1 failed with status={rc}")
        return None
    return out_buf


def scale_clamp(
    src: np.ndarray,
    gain: float = 1.0,
    bias: float = 0.0,
    lo: float = 0.0,
    hi: float = 255.0,
    *,
    dtype=None,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Compute fused ``clamp(src * gain + bias, lo, hi)`` with optional dtype cast in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_scale_clamp_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_scale_clamp_v1 is unavailable")
        return None
    s = _require_array(src)
    if s is None:
        if strict:
            raise ValueError("Expected non-empty uint8/uint16/float32 array")
        return None
    out_dt = buffers.dtype(dtype) if dtype is not None else s.dtype
    if out_dt.name not in _SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported output dtype: {out_dt}")
    out_buf = _alloc_out_buf(out, s.shape, out_dt, s)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, s.size, float(gain), float(bias), float(lo), float(hi), int(s.itemsize), int(out_dt.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_scale_clamp_v1 failed with status={rc}")
        return None
    return out_buf


def apply_lut(
    src: np.ndarray,
    lut: np.ndarray,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Apply 1D lookup table (256 for uint8, 65536 for uint16) to uint8/uint16 array in Rust."""
    fn = _isp_function("mars_isp_apply_lut_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_apply_lut_v1 is unavailable")
        return None
    s = _require_array(src, dtypes=("uint8", "uint16"))
    l = _require_array(lut, dtypes=("uint8", "uint16"))
    if s is None or l is None or l.ndim != 1:
        if strict:
            raise ValueError("Expected uint8/uint16 array and 1D uint8/uint16 LUT")
        return None
    out_buf = _alloc_out_buf(out, s.shape, l.dtype, s, l)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, s.size, l.ctypes.data, l.size, int(s.itemsize), int(l.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_apply_lut_v1 failed with status={rc}")
        return None
    return out_buf


def median_mad(src: np.ndarray, *, strict: bool = False) -> tuple[float, float] | None:
    """Compute ``(median, MAD)`` of a ``float32`` array via Rust ``select_nth_unstable``."""
    fn = _isp_function("mars_isp_median_mad_f32_v1", (_C_PTR, _C_SIZE, ctypes.POINTER(_C_FLOAT), ctypes.POINTER(_C_FLOAT)))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_median_mad_f32_v1 is unavailable")
        return None
    s = _require_array(src, dtypes=("float32",))
    if s is None:
        if strict:
            raise ValueError("Expected non-empty float32 array")
        return None
    med = _C_FLOAT(0.0)
    mad = _C_FLOAT(0.0)
    rc = fn(s.ctypes.data, s.size, ctypes.byref(med), ctypes.byref(mad))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_median_mad_f32_v1 failed with status={rc}")
        return None
    return float(med.value), float(mad.value)


def split_channels(src: np.ndarray, *, strict: bool = False) -> tuple[np.ndarray, ...] | None:
    """Split ``(H, W, 3|4)`` array into 3 or 4 contiguous ``(H, W)`` planes in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_split_channels_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_split_channels_v1 is unavailable")
        return None
    s = _require_array(src)
    if s is None or s.ndim != 3 or s.shape[2] not in (3, 4):
        if strict:
            raise ValueError("Expected (H, W, 3|4) uint8/uint16/float32 array")
        return None
    h, w, ch = s.shape
    planes = tuple(buffers.empty((h, w), dtype=s.dtype) for _ in range(ch))
    ptrs = (_C_PTR * ch)(*(p.ctypes.data for p in planes))
    rc = fn(s.ctypes.data, ptrs, h * w, ch, int(s.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_split_channels_v1 failed with status={rc}")
        return None
    return planes


def merge_channels(
    planes: Sequence[np.ndarray],
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Merge 3 or 4 contiguous ``(H, W)`` planes into ``(H, W, 3|4)`` in Rust."""
    fn = _isp_function("mars_isp_merge_channels_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_merge_channels_v1 is unavailable")
        return None
    ch = len(planes)
    if ch not in (3, 4):
        raise ValueError("Expected 3 or 4 planes")
    req = [_require_array(p) for p in planes]
    if any(p is None or p.ndim != 2 or p.shape != req[0].shape or p.dtype != req[0].dtype for p in req):
        if strict:
            raise ValueError("Expected matching 2D uint8/uint16/float32 planes")
        return None
    h, w = req[0].shape
    out_buf = _alloc_out_buf(out, (h, w, ch), req[0].dtype, *req)
    ptrs = (_C_PTR * ch)(*(p.ctypes.data for p in req))
    rc = fn(ptrs, out_buf.ctypes.data, h * w, ch, int(req[0].itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_merge_channels_v1 failed with status={rc}")
        return None
    return out_buf


def minmax(src: np.ndarray, *, strict: bool = False) -> tuple[float, float] | None:
    """Compute global ``(min, max)`` of ``uint8``/``uint16``/``float32`` array in Rust."""
    fn = _isp_function("mars_isp_minmax_v1", (_C_PTR, _C_SIZE, _C_SIZE, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_minmax_v1 is unavailable")
        return None
    s = _require_array(src)
    if s is None:
        if strict:
            raise ValueError("Expected non-empty uint8/uint16/float32 array")
        return None
    mn = ctypes.c_double(0.0)
    mx = ctypes.c_double(0.0)
    rc = fn(s.ctypes.data, s.size, int(s.itemsize), ctypes.byref(mn), ctypes.byref(mx))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_minmax_v1 failed with status={rc}")
        return None
    return float(mn.value), float(mx.value)


def histogram(src: np.ndarray, *, strict: bool = False) -> np.ndarray | None:
    """Compute ``uint32`` histogram (256 bins for uint8, 65536 bins for uint16) in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_histogram_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_histogram_v1 is unavailable")
        return None
    s = _require_array(src, dtypes=("uint8", "uint16"))
    if s is None:
        if strict:
            raise ValueError("Expected non-empty uint8 or uint16 array")
        return None
    n_bins = 256 if s.itemsize == 1 else 65536
    out = buffers.empty(n_bins, dtype=buffers.uint32)
    rc = fn(s.ctypes.data, s.size, int(s.itemsize), out.ctypes.data, n_bins)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_histogram_v1 failed with status={rc}")
        return None
    return out
