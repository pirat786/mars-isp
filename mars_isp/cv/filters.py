"""Spatial filters, Laplacian/focus score, morphology, and 2D convolution."""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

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


def _parse_img(src: np.ndarray, *, dtypes=("uint8", "uint16"), allowed_ch=(1, 3, 4)):
    import numpy as np

    if src is None or getattr(src, "ndim", 0) not in (2, 3) or src.dtype.name not in dtypes:
        return None
    sh, sw = src.shape[:2]
    ch = 1 if src.ndim == 2 else src.shape[2]
    if sh == 0 or sw == 0 or ch not in allowed_ch:
        return None
    return np.require(src, requirements=["C", "A"]), sw, sh, ch


def _require_c_array(src: np.ndarray, *, allowed_ch=(1, 3), allowed_dtypes=("uint8", "uint16", "float32")):
    if src is None or getattr(src, "ndim", 0) not in (2, 3) or src.dtype.name not in allowed_dtypes:
        return None
    h, w = src.shape[:2]
    ch = 1 if src.ndim == 2 else src.shape[2]
    if src.ndim == 3 and ch not in allowed_ch:
        return None
    import numpy as np

    return np.require(src, requirements=["C", "A"]), (h, w, ch, (ch,) if src.ndim == 3 else ())


def gaussian_blur(src: np.ndarray, sigma: float, *, out: np.ndarray | None = None) -> np.ndarray | None:
    """Separable 1D+1D Gaussian blur (BORDER_REFLECT) on 2D/3D uint8, uint16, or float32."""
    fn = _isp_function("mars_isp_gaussian_blur_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    req = _require_c_array(src) if fn is not None else None
    if req is None:
        return None
    src_c, (h, w, ch, _) = req
    out = _alloc_out_buf(out, src_c.shape, src_c.dtype, src_c)
    return out if fn(src_c.ctypes.data, out.ctypes.data, w, h, ch, float(sigma), int(src_c.itemsize)) == 0 else None


def sobel(
    src: np.ndarray,
    *,
    out_gx: np.ndarray | None = None,
    out_gy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """3x3 Sobel gradients (gx, gy as float32) on a 2D uint8, uint16, or float32 plane."""
    import numpy as np

    fn = _isp_function("mars_isp_sobel_v1", (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    req = _require_c_array(src, allowed_ch=()) if fn is not None else None
    if req is None:
        return None
    src_c, (h, w, _, _) = req
    out_gx = _alloc_out_buf(out_gx, (h, w), np.dtype("float32"), src_c)
    out_gy = _alloc_out_buf(out_gy, (h, w), np.dtype("float32"), src_c, out_gx)
    return (out_gx, out_gy) if fn(src_c.ctypes.data, out_gx.ctypes.data, out_gy.ctypes.data, w, h, int(src_c.itemsize)) == 0 else None


def _morph(src: np.ndarray, ksize: int, op: int, out: np.ndarray | None = None) -> np.ndarray | None:
    fn = _isp_function("mars_isp_morph_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE))
    req = _require_c_array(src, allowed_ch=()) if fn is not None else None
    if req is None:
        return None
    src_c, (h, w, _, _) = req
    out = _alloc_out_buf(out, (h, w), src_c.dtype, src_c)
    return out if fn(src_c.ctypes.data, out.ctypes.data, w, h, max(1, int(ksize)), int(op), int(src_c.itemsize)) == 0 else None


def erode(src: np.ndarray, ksize: int = 3, *, out: np.ndarray | None = None) -> np.ndarray | None:
    """Separable box erosion on a 2D uint8, uint16, or float32 plane."""
    return _morph(src, ksize, 0, out=out)


def dilate(src: np.ndarray, ksize: int = 3, *, out: np.ndarray | None = None) -> np.ndarray | None:
    """Separable box dilation on a 2D uint8, uint16, or float32 plane."""
    return _morph(src, ksize, 1, out=out)


def richardson_lucy(
    src: np.ndarray,
    sigma: float,
    iterations: int = 10,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Richardson-Lucy deconvolution with symmetric Gaussian PSF on a 2D float32 plane."""
    import numpy as np

    fn = _isp_function("mars_isp_richardson_lucy_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    if fn is None or src is None or src.ndim != 2:
        return None
    h, w = src.shape
    src_f = np.require(src, dtype=np.float32, requirements=["C", "A"])
    out = _alloc_out_buf(out, (h, w), np.dtype("float32"), src_f)
    if fn(src_f.ctypes.data, out.ctypes.data, w, h, float(sigma), max(0, int(iterations))) != 0:
        return None
    return out


def noise_sigma(src: np.ndarray) -> float | None:
    """Fast Immerkaer 3x3 noise sigma estimate (normalized [0, 1]) on 2D/3D uint8."""
    fn = _isp_function("mars_isp_noise_sigma_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR))
    parsed = _parse_img(src, dtypes=("uint8",), allowed_ch=(1, 3))
    if fn is None or parsed is None:
        return None
    src_c, w, h, ch = parsed
    out = _C_FLOAT(0.0)
    if fn(src_c.ctypes.data, w, h, ch, 1, ctypes.byref(out)) != 0:
        return None
    return float(out.value)


def temporal_denoise_bgra(
    cur: np.ndarray,
    prev: np.ndarray,
    out: np.ndarray | None = None,
    *,
    alpha: float = 0.3,
    motion_threshold: int = 10,
) -> np.ndarray | None:
    """Temporal EMA denoiser for ``(H, W, 4)`` BGRA/RGB32 uint8 frames with 4x4 motion mask."""
    import numpy as np

    fn = _isp_function(
        "mars_isp_temporal_denoise_bgra_v1",
        (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, ctypes.c_uint8),
    )
    if fn is None or cur is None or prev is None:
        return None
    if cur.ndim != 3 or cur.shape[2] != 4 or prev.shape != cur.shape:
        return None
    if cur.dtype != np.dtype("uint8") or prev.dtype != np.dtype("uint8"):
        return None
    h, w, _ = cur.shape
    cur_c = np.require(cur, requirements=["C", "A"])
    prev_c = np.require(prev, requirements=["C", "A"])
    out = _alloc_out_buf(out, cur.shape, np.dtype("uint8"), cur_c, prev_c)
    thr = max(0, min(255, int(motion_threshold)))
    if fn(cur_c.ctypes.data, prev_c.ctypes.data, out.ctypes.data, w, h, float(alpha), thr) != 0:
        return None
    return out


def median_blur(
    src: np.ndarray,
    ksize: int = 3,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Apply 3x3 or 5x5 median filter to 2D/3D (1/3/4ch) uint8/uint16 image."""
    fn = _isp_function("mars_isp_median_blur_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_median_blur_v1 is unavailable")
        return None
    if ksize not in (3, 5):
        raise ValueError("ksize must be 3 or 5")
    parsed = _parse_img(src, dtypes=("uint8", "uint16"), allowed_ch=(1, 3, 4))
    if parsed is None:
        if strict:
            raise ValueError("Expected 2D/3D (1/3/4ch) uint8 or uint16 array")
        return None
    s, sw, sh, ch = parsed
    out_buf = _alloc_out_buf(out, s.shape, s.dtype, s)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(s.itemsize), int(ksize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_median_blur_v1 failed with status={rc}")
        return None
    return out_buf


def laplacian(
    src: np.ndarray,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> tuple[np.ndarray, float] | None:
    """Compute 3x3 Laplacian ``float32`` map and its variance (focus score) on a 2D grayscale image."""
    import numpy as np

    fn = _isp_function("mars_isp_laplacian_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, ctypes.POINTER(ctypes.c_double)))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_laplacian_v1 is unavailable")
        return None
    parsed = _parse_img(src, dtypes=("uint8", "uint16", "float32"), allowed_ch=(1,))
    if parsed is None or src.ndim != 2:
        if strict:
            raise ValueError("Expected 2D uint8/uint16/float32 grayscale array")
        return None
    s, sw, sh, _ = parsed
    out_buf = _alloc_out_buf(out, (sh, sw), np.float32, s)
    var = ctypes.c_double(0.0)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, sw, sh, int(s.itemsize), ctypes.byref(var))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_laplacian_v1 failed with status={rc}")
        return None
    return out_buf, float(var.value)


def focus_score(src: np.ndarray, *, strict: bool = False) -> float | None:
    """Compute variance of 3x3 Laplacian (autofocus sharpness score) with zero output allocation."""
    fn = _isp_function("mars_isp_laplacian_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, ctypes.POINTER(ctypes.c_double)))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_laplacian_v1 is unavailable")
        return None
    parsed = _parse_img(src, dtypes=("uint8", "uint16", "float32"), allowed_ch=(1,))
    if parsed is None or src.ndim != 2:
        if strict:
            raise ValueError("Expected 2D uint8/uint16/float32 grayscale array")
        return None
    s, sw, sh, _ = parsed
    var = ctypes.c_double(0.0)
    rc = fn(s.ctypes.data, None, sw, sh, int(s.itemsize), ctypes.byref(var))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_laplacian_v1 failed with status={rc}")
        return None
    return float(var.value)


def filter2d(
    src: np.ndarray,
    kernel: np.ndarray,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Convolve 2D/3D (1/3/4ch) uint8/uint16/float32 image with an odd ``kh x kw`` (1..7) float32 kernel."""
    import numpy as np

    fn = _isp_function("mars_isp_filter2d_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_filter2d_v1 is unavailable")
        return None
    parsed = _parse_img(src, dtypes=("uint8", "uint16", "float32"), allowed_ch=(1, 3, 4))
    if parsed is None:
        if strict:
            raise ValueError("Expected 2D/3D (1/3/4ch) uint8/uint16/float32 array")
        return None
    k = np.require(kernel, dtype=np.float32, requirements=["C", "A"])
    if k.ndim != 2 or k.shape[0] not in (1, 3, 5, 7) or k.shape[1] not in (1, 3, 5, 7):
        raise ValueError("kernel must be 2D with odd dimensions up to 7x7")
    s, sw, sh, ch = parsed
    kh, kw = k.shape
    out_buf = _alloc_out_buf(out, s.shape, s.dtype, s)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(s.itemsize), k.ctypes.data, kw, kh)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_filter2d_v1 failed with status={rc}")
        return None
    return out_buf


def integral(
    src: np.ndarray,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Compute ``(H + 1, W + 1)`` integral image (``uint64`` for integers, ``float64`` for float32)."""
    import numpy as np

    fn = _isp_function("mars_isp_integral_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_integral_v1 is unavailable")
        return None
    parsed = _parse_img(src, dtypes=("uint8", "uint16", "float32"), allowed_ch=(1,))
    if parsed is None or src.ndim != 2:
        if strict:
            raise ValueError("Expected 2D uint8/uint16/float32 grayscale array")
        return None
    s, sw, sh, _ = parsed
    out_dt = np.float64 if s.dtype == np.float32 else np.uint64
    out_buf = _alloc_out_buf(out, (sh + 1, sw + 1), out_dt, s)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, sw, sh, int(s.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_integral_v1 failed with status={rc}")
        return None
    return out_buf
