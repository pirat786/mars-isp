"""Geometry transforms, stitching, spatial filters, and temporal denoise."""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

from mars_isp._ffi import (
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    _isp_function,
)

if TYPE_CHECKING:
    import numpy as np

_INTERP_MODES = {"nearest": 0, "bilinear": 1, "linear": 1, "bicubic": 2, "cubic": 2}
_BORDER_MODES = {"constant": 0, "replicate": 1, "reflect": 2}


def remap(
    src: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    *,
    interpolation: str = "bilinear",
    border_mode: str = "constant",
    border_value: int = 0,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Multi-threaded remap (nearest/bilinear; constant/replicate/reflect) for uint8/uint16 1ch or 3ch."""
    import numpy as np

    fn = _isp_function(
        "mars_isp_remap_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, ctypes.c_uint16),
    )
    if fn is None or src is None or src.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    if src.ndim == 2:
        sh, sw = src.shape
        ch = 1
        tail = ()
    elif src.ndim == 3 and src.shape[2] in (1, 3):
        sh, sw, ch = src.shape
        tail = (ch,)
    else:
        return None
    interp_i = _INTERP_MODES.get(interpolation.lower())
    border_i = _BORDER_MODES.get(border_mode.lower())
    if interp_i is None or border_i is None:
        raise ValueError(f"Unsupported interpolation={interpolation!r} or border_mode={border_mode!r}")
    mx = np.require(map_x, dtype=np.float32, requirements=["C", "A"])
    my = np.require(map_y, dtype=np.float32, requirements=["C", "A"])
    if mx.ndim != 2 or mx.shape != my.shape:
        return None
    dh, dw = mx.shape
    src_c = np.require(src, requirements=["C", "A"])
    out_shape = (dh, dw, *tail)
    if out is None or out.shape != out_shape or out.dtype != src_c.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty(out_shape, dtype=src_c.dtype)
    if fn(src_c.ctypes.data, sw, sh, out.ctypes.data, dw, dh, mx.ctypes.data, my.ctypes.data, ch, int(src_c.itemsize), interp_i, border_i, int(border_value)) != 0:
        return None
    return out


def polar_unwrap(
    src: np.ndarray,
    cx: float,
    cy: float,
    r_inner: float,
    r_outer: float,
    out_w: int | None = None,
    out_h: int | None = None,
    *,
    start_angle_deg: float = 0.0,
    sweep_deg: float = 360.0,
    interpolation: str = "bilinear",
    border_value: int = 0,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Direct polar ring unwrap with configurable angle, sector sweep, interpolation, and auto 1:1 size."""
    import math
    import numpy as np

    fn = _isp_function(
        "mars_isp_polar_unwrap_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint16),
    )
    if fn is None or src is None or src.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    if src.ndim == 2:
        sh, sw = src.shape
        ch = 1
        tail = ()
    elif src.ndim == 3 and src.shape[2] in (1, 3):
        sh, sw, ch = src.shape
        tail = (ch,)
    else:
        return None
    interp_i = _INTERP_MODES.get(interpolation.lower())
    if interp_i is None:
        raise ValueError(f"Unsupported interpolation={interpolation!r}")
    if out_w is None:
        out_w = max(1, int(round(2.0 * math.pi * max(abs(r_outer), 1.0) * abs(sweep_deg) / 360.0)))
    if out_h is None:
        out_h = max(1, int(round(abs(r_outer - r_inner))))
    src_c = np.require(src, requirements=["C", "A"])
    out_shape = (int(out_h), int(out_w), *tail)
    if out is None or out.shape != out_shape or out.dtype != src_c.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty(out_shape, dtype=src_c.dtype)
    if fn(
        src_c.ctypes.data, sw, sh, out.ctypes.data, int(out_w), int(out_h),
        float(cx), float(cy), float(r_inner), float(r_outer),
        math.radians(float(start_angle_deg)), math.radians(float(sweep_deg)),
        ch, int(src_c.itemsize), interp_i, int(border_value),
    ) != 0:
        return None
    return out


def resize(
    src: np.ndarray,
    width: int | None = None,
    height: int | None = None,
    *,
    dsize: tuple[int, int] | None = None,
    fx: float | None = None,
    fy: float | None = None,
    mode: str = "area",
    interpolation: str | None = None,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Multi-threaded resize ('area' or 'bilinear') supporting (w, h), dsize=(w, h), or fx/fy scale."""
    import numpy as np

    chosen = (interpolation or mode).lower()
    if chosen not in ("area", "bilinear"):
        raise ValueError(f"Unsupported resize interpolation {chosen!r}; expected 'area' or 'bilinear'")

    fn = _isp_function("mars_isp_resize_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT))
    if fn is None:
        if strict:
            from mars_isp._ffi import NativeUnavailableError
            raise NativeUnavailableError("mars_isp_resize_v1 is unavailable")
        return None
    if src is None or src.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        if strict:
            raise ValueError("Expected uint8 or uint16 array")
        return None
    if src.ndim == 2:
        sh, sw = src.shape
        ch = 1
        tail = ()
    elif src.ndim == 3 and src.shape[2] in (1, 3, 4):
        sh, sw, ch = src.shape
        tail = (ch,)
    else:
        if strict:
            raise ValueError("Expected 2D or 3D (1, 3, or 4 channels) array")
        return None
    if dsize is not None:
        width, height = dsize
    elif width is None or height is None:
        if fx is None and fy is None:
            raise ValueError("Provide (width, height), dsize, or fx/fy")
        sx = float(fx if fx is not None else fy)
        sy = float(fy if fy is not None else fx)
        width = max(1, int(round(sw * sx)))
        height = max(1, int(round(sh * sy)))
    src_c = np.require(src, requirements=["C", "A"])
    out_shape = (int(height), int(width), *tail)
    if out is None or out.shape != out_shape or out.dtype != src_c.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty(out_shape, dtype=src_c.dtype)
    mode_i = 1 if chosen == "area" else 0
    rc = fn(src_c.ctypes.data, sw, sh, out.ctypes.data, int(width), int(height), ch, int(src_c.itemsize), mode_i)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_resize_v1 failed with status={rc}")
        return None
    return out


def rotate(
    src: np.ndarray,
    angle_deg: float,
    *,
    center: tuple[float, float] | None = None,
    scale: float = 1.0,
    dsize: tuple[int, int] | None = None,
    border_value: int = 0,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Rotate uint8/uint16 1ch, 3ch, or 4ch image around center by angle_deg (CCW)."""
    import numpy as np

    fn = _isp_function(
        "mars_isp_rotate_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_SIZE, ctypes.c_uint16),
    )
    if fn is None:
        if strict:
            from mars_isp._ffi import NativeUnavailableError
            raise NativeUnavailableError("mars_isp_rotate_v1 is unavailable")
        return None
    if src is None or src.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        if strict:
            raise ValueError("Expected uint8 or uint16 array")
        return None
    if src.ndim == 2:
        sh, sw = src.shape
        ch = 1
        tail = ()
    elif src.ndim == 3 and src.shape[2] in (1, 3, 4):
        sh, sw, ch = src.shape
        tail = (ch,)
    else:
        if strict:
            raise ValueError("Expected 2D or 3D (1, 3, or 4 channels) array")
        return None
    dw, dh = dsize if dsize is not None else (sw, sh)
    cx, cy = center if center is not None else ((sw - 1) * 0.5, (sh - 1) * 0.5)
    src_c = np.require(src, requirements=["C", "A"])
    out_shape = (int(dh), int(dw), *tail)
    if out is None or out.shape != out_shape or out.dtype != src_c.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty(out_shape, dtype=src_c.dtype)
    rc = fn(
        src_c.ctypes.data, sw, sh, out.ctypes.data, int(dw), int(dh),
        float(angle_deg), float(cx), float(cy), float(scale),
        ch, int(src_c.itemsize), int(border_value),
    )
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_rotate_v1 failed with status={rc}")
        return None
    return out


def align_sad(
    a: np.ndarray,
    b: np.ndarray,
    *,
    min_overlap_x: int = 16,
    max_overlap_x: int = 256,
    max_dy: int = 8,
    stride_step: int = 2,
) -> tuple[int, int, float] | None:
    """Find horizontal strip overlap (dx, dy, confidence) via coarse-to-fine SAD."""
    import numpy as np

    fn = _isp_function("mars_isp_align_sad_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE, _C_PTR, _C_PTR, _C_PTR))
    if fn is None or a is None or b is None or a.dtype != np.dtype("uint8") or b.dtype != np.dtype("uint8") or a.ndim != b.ndim:
        return None
    if a.ndim == 2:
        ah, aw = a.shape
        bh, bw = b.shape
        ch = 1
    elif a.ndim == 3 and a.shape[2] == b.shape[2] and a.shape[2] in (1, 3):
        ah, aw, ch = a.shape
        bh, bw, _ = b.shape
    else:
        return None
    ac = np.require(a, requirements=["C", "A"])
    bc = np.require(b, requirements=["C", "A"])
    dx, dy, conf = _C_INT(0), _C_INT(0), _C_FLOAT(0.0)
    if fn(ac.ctypes.data, aw, ah, bc.ctypes.data, bw, bh, ch, int(min_overlap_x), int(max_overlap_x), int(max_dy), int(stride_step), ctypes.byref(dx), ctypes.byref(dy), ctypes.byref(conf)) != 0:
        return None
    return int(dx.value), int(dy.value), float(conf.value)


def blend_feather(
    left: np.ndarray,
    right: np.ndarray,
    dx: int,
    dy: int = 0,
    *,
    cosine: bool = True,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Horizontal feather blend (cosine or linear) of two uint8 strips."""
    import numpy as np

    fn = _isp_function("mars_isp_blend_feather_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE, _C_INT))
    if fn is None or left is None or right is None or left.dtype != np.dtype("uint8") or right.dtype != np.dtype("uint8") or left.ndim != right.ndim:
        return None
    if left.ndim == 2:
        lh, lw = left.shape
        rh, rw = right.shape
        ch = 1
        tail = ()
    elif left.ndim == 3 and left.shape[2] == right.shape[2] and left.shape[2] in (1, 3):
        lh, lw, ch = left.shape
        rh, rw, _ = right.shape
        tail = (ch,)
    else:
        return None
    lc = np.require(left, requirements=["C", "A"])
    rc = np.require(right, requirements=["C", "A"])
    dw = max(lw, int(dx) + rw)
    dh = max(lh, max(0, int(dy)) + rh)
    out_shape = (dh, dw, *tail)
    if out is None or out.shape != out_shape or out.dtype != np.dtype("uint8") or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty(out_shape, dtype=np.uint8)
    if fn(lc.ctypes.data, lw, lh, rc.ctypes.data, rw, rh, out.ctypes.data, dw, dh, int(dx), int(dy), ch, int(bool(cosine))) != 0:
        return None
    return out


def gaussian_blur(src: np.ndarray, sigma: float, *, out: np.ndarray | None = None) -> np.ndarray | None:
    """Separable 1D+1D Gaussian blur (BORDER_REFLECT) on 2D/3D uint8, uint16, or float32."""
    import numpy as np

    fn = _isp_function("mars_isp_gaussian_blur_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    if fn is None or src is None or src.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
        return None
    if src.ndim == 2:
        h, w = src.shape
        ch = 1
    elif src.ndim == 3 and src.shape[2] in (1, 3):
        h, w, ch = src.shape
    else:
        return None
    src_c = np.require(src, requirements=["C", "A"])
    if out is None or out.shape != src_c.shape or out.dtype != src_c.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty_like(src_c)
    if fn(src_c.ctypes.data, out.ctypes.data, w, h, ch, float(sigma), int(src_c.itemsize)) != 0:
        return None
    return out


def sobel(
    src: np.ndarray,
    *,
    out_gx: np.ndarray | None = None,
    out_gy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """3x3 Sobel gradients (gx, gy as float32) on a 2D uint8, uint16, or float32 plane."""
    import numpy as np

    fn = _isp_function("mars_isp_sobel_v1", (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None or src is None or src.ndim != 2 or src.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
        return None
    h, w = src.shape
    src_c = np.require(src, requirements=["C", "A"])
    if out_gx is None or out_gx.shape != (h, w) or out_gx.dtype != np.dtype("float32") or not out_gx.flags.c_contiguous or not out_gx.flags.writeable:
        out_gx = np.empty((h, w), dtype=np.float32)
    if out_gy is None or out_gy.shape != (h, w) or out_gy.dtype != np.dtype("float32") or not out_gy.flags.c_contiguous or not out_gy.flags.writeable:
        out_gy = np.empty((h, w), dtype=np.float32)
    if fn(src_c.ctypes.data, out_gx.ctypes.data, out_gy.ctypes.data, w, h, int(src_c.itemsize)) != 0:
        return None
    return out_gx, out_gy


def _morph(src: np.ndarray, ksize: int, op: int, out: np.ndarray | None = None) -> np.ndarray | None:
    import numpy as np

    fn = _isp_function("mars_isp_morph_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE))
    if fn is None or src is None or src.ndim != 2 or src.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
        return None
    h, w = src.shape
    src_c = np.require(src, requirements=["C", "A"])
    if out is None or out.shape != (h, w) or out.dtype != src_c.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty_like(src_c)
    if fn(src_c.ctypes.data, out.ctypes.data, w, h, max(1, int(ksize)), int(op), int(src_c.itemsize)) != 0:
        return None
    return out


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
    if out is None or out.shape != (h, w) or out.dtype != np.dtype("float32") or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty((h, w), dtype=np.float32)
    if fn(src_f.ctypes.data, out.ctypes.data, w, h, float(sigma), max(0, int(iterations))) != 0:
        return None
    return out


def noise_sigma(src: np.ndarray) -> float | None:
    """Fast Immerkaer 3x3 noise sigma estimate (normalized [0, 1]) on 2D/3D uint8."""
    import numpy as np

    fn = _isp_function("mars_isp_noise_sigma_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR))
    if fn is None or src is None or src.dtype != np.dtype("uint8"):
        return None
    if src.ndim == 2:
        h, w = src.shape
        ch = 1
    elif src.ndim == 3 and src.shape[2] in (1, 3):
        h, w, ch = src.shape
    else:
        return None
    src_c = np.require(src, requirements=["C", "A"])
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
    if (
        out is None
        or out.shape != cur.shape
        or out.dtype != np.dtype("uint8")
        or not out.flags.c_contiguous
        or not out.flags.writeable
    ):
        out = np.empty_like(cur_c)
    thr = max(0, min(255, int(motion_threshold)))
    if fn(cur_c.ctypes.data, prev_c.ctypes.data, out.ctypes.data, w, h, float(alpha), thr) != 0:
        return None
    return out
