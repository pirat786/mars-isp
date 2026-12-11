"""Geometry transforms, stitching, spatial filters, and temporal denoise."""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

from mars_isp._buffers import storage
from mars_isp._ffi import (
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    _alloc_out_buf,
    _isp_function,
    _parse_image_array,
)

if TYPE_CHECKING:
    import numpy as np

_INTERP_MODES = {"nearest": 0, "bilinear": 1, "linear": 1, "bicubic": 2, "cubic": 2}
_BORDER_MODES = {"constant": 0, "replicate": 1, "reflect": 2}


def _parse_2d_3d(arr, *, allowed_ch=(1, 3), allowed_dtypes=("uint8", "uint16")):
    """Return ``(h, w, ch, tail)`` for a valid 2D/3D array, or ``None``."""
    parsed = _parse_image_array(arr, dtypes=allowed_dtypes, allowed_ch=allowed_ch)
    if parsed is None:
        return None
    _, h, w, ch, tail = parsed
    return h, w, ch, tail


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
    buffers = storage(src)

    fn = _isp_function(
        "mars_isp_remap_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, ctypes.c_uint16),
    )
    parsed = _parse_2d_3d(src)
    if fn is None or parsed is None:
        return None
    sh, sw, ch, tail = parsed
    interp_i = _INTERP_MODES.get(interpolation.lower())
    border_i = _BORDER_MODES.get(border_mode.lower())
    if interp_i is None or border_i is None:
        raise ValueError(f"Unsupported interpolation={interpolation!r} or border_mode={border_mode!r}")
    mx = buffers.require(map_x, dtype=buffers.float32, requirements=["C", "A"])
    my = buffers.require(map_y, dtype=buffers.float32, requirements=["C", "A"])
    if mx.ndim != 2 or mx.shape != my.shape:
        return None
    dh, dw = mx.shape
    src_c = buffers.require(src, requirements=["C", "A"])
    out = _alloc_out_buf(out, (dh, dw, *tail), src_c.dtype, src_c)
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
    buffers = storage(src)

    fn = _isp_function(
        "mars_isp_polar_unwrap_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint16),
    )
    parsed = _parse_2d_3d(src)
    if fn is None or parsed is None:
        return None
    sh, sw, ch, tail = parsed
    interp_i = _INTERP_MODES.get(interpolation.lower())
    if interp_i is None:
        raise ValueError(f"Unsupported interpolation={interpolation!r}")
    if out_w is None:
        out_w = max(1, int(round(2.0 * math.pi * max(abs(r_outer), 1.0) * abs(sweep_deg) / 360.0)))
    if out_h is None:
        out_h = max(1, int(round(abs(r_outer - r_inner))))
    src_c = buffers.require(src, requirements=["C", "A"])
    out = _alloc_out_buf(out, (int(out_h), int(out_w), *tail), src_c.dtype, src_c)
    if fn(
        src_c.ctypes.data, sw, sh, out.ctypes.data, int(out_w), int(out_h),
        float(cx), float(cy), float(r_inner), float(r_outer),
        math.radians(float(start_angle_deg)), math.radians(float(sweep_deg)),
        ch, int(src_c.itemsize), interp_i, int(border_value),
    ) != 0:
        return None
    return out


def _prepare_strict_geo(symbol: str, argtypes: tuple, src: np.ndarray, *, strict: bool):
    fn = _isp_function(symbol, argtypes)
    if fn is None:
        if strict:
            from mars_isp._ffi import NativeUnavailableError
            raise NativeUnavailableError(f"{symbol} is unavailable")
        return None
    parsed = _parse_2d_3d(src, allowed_ch=(1, 3, 4))
    if parsed is None:
        if strict:
            if src is None or src.dtype.name not in ("uint8", "uint16"):
                raise ValueError("Expected uint8 or uint16 array")
            raise ValueError("Expected 2D or 3D (1, 3, or 4 channels) array")
        return None
    return fn, parsed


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
    buffers = storage(src)

    chosen = (interpolation or mode).lower()
    if chosen not in ("area", "bilinear"):
        raise ValueError(f"Unsupported resize interpolation {chosen!r}; expected 'area' or 'bilinear'")

    prep = _prepare_strict_geo(
        "mars_isp_resize_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT),
        src,
        strict=strict,
    )
    if prep is None:
        return None
    fn, (sh, sw, ch, tail) = prep
    if dsize is not None:
        width, height = dsize
    elif width is None or height is None:
        if fx is None and fy is None:
            raise ValueError("Provide (width, height), dsize, or fx/fy")
        sx = float(fx if fx is not None else fy)
        sy = float(fy if fy is not None else fx)
        width = max(1, int(round(sw * sx)))
        height = max(1, int(round(sh * sy)))
    src_c = buffers.require(src, requirements=["C", "A"])
    out = _alloc_out_buf(out, (int(height), int(width), *tail), src_c.dtype, src_c)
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
    buffers = storage(src)

    prep = _prepare_strict_geo(
        "mars_isp_rotate_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_SIZE, ctypes.c_uint16),
        src,
        strict=strict,
    )
    if prep is None:
        return None
    fn, (sh, sw, ch, tail) = prep
    dw, dh = dsize if dsize is not None else (sw, sh)
    cx, cy = center if center is not None else ((sw - 1) * 0.5, (sh - 1) * 0.5)
    src_c = buffers.require(src, requirements=["C", "A"])
    out = _alloc_out_buf(out, (int(dh), int(dw), *tail), src_c.dtype, src_c)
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


def rot90(
    src: np.ndarray,
    k: int = 1,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Rotate 2D or 3D (1/3/4ch, uint8/uint16/float32) image by ``k * 90`` degrees CCW (``np.rot90``)."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_rotate90_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_rotate90_v1 is unavailable")
        return None
    parsed = _parse_2d_3d(src, allowed_ch=(1, 3, 4), allowed_dtypes=("uint8", "uint16", "float32"))
    if parsed is None:
        if strict:
            raise ValueError("Expected 2D/3D (1/3/4ch) uint8, uint16, or float32 array")
        return None
    sh, sw, ch, tail = parsed
    k_norm = int(k) % 4
    out_shape = (sh, sw, *tail) if k_norm in (0, 2) else (sw, sh, *tail)
    src_c = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, out_shape, src_c.dtype, src_c)
    rc = fn(src_c.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(src_c.itemsize), k_norm)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_rotate90_v1 failed with status={rc}")
        return None
    return out_buf


def flip(
    src: np.ndarray,
    *,
    hflip: bool = False,
    vflip: bool = False,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Flip 2D or 3D (1/3/4ch, uint8/uint16/float32) image horizontally and/or vertically."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_flip_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_INT))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_flip_v1 is unavailable")
        return None
    parsed = _parse_2d_3d(src, allowed_ch=(1, 3, 4), allowed_dtypes=("uint8", "uint16", "float32"))
    if parsed is None:
        if strict:
            raise ValueError("Expected 2D/3D (1/3/4ch) uint8, uint16, or float32 array")
        return None
    sh, sw, ch, tail = parsed
    src_c = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, (sh, sw, *tail), src_c.dtype, src_c)
    rc = fn(src_c.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(src_c.itemsize), int(bool(hflip)), int(bool(vflip)))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_flip_v1 failed with status={rc}")
        return None
    return out_buf


def transpose(
    src: np.ndarray,
    *,
    transverse: bool = False,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Transpose (diagonal flip) or transverse (anti-diagonal flip) 2D/3D (1/3/4ch, uint8/uint16/float32) image."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_transpose_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_transpose_v1 is unavailable")
        return None
    parsed = _parse_2d_3d(src, allowed_ch=(1, 3, 4), allowed_dtypes=("uint8", "uint16", "float32"))
    if parsed is None:
        if strict:
            raise ValueError("Expected 2D/3D (1/3/4ch) uint8, uint16, or float32 array")
        return None
    sh, sw, ch, tail = parsed
    src_c = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, (sw, sh, *tail), src_c.dtype, src_c)
    rc = fn(src_c.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(src_c.itemsize), int(bool(transverse)))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_transpose_v1 failed with status={rc}")
        return None
    return out_buf


def crop(
    src: np.ndarray,
    x0: int,
    y0: int,
    width: int,
    height: int,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Crop ``(width, height)`` at ``(x0, y0)`` into a C-contiguous buffer in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_crop_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_crop_v1 is unavailable")
        return None
    parsed = _parse_2d_3d(src, allowed_ch=(1, 3, 4), allowed_dtypes=("uint8", "uint16", "float32"))
    if parsed is None or x0 < 0 or y0 < 0 or width <= 0 or height <= 0 or x0 + width > parsed[1] or y0 + height > parsed[0]:
        if strict:
            raise ValueError("Invalid source array or crop bounds")
        return None
    sh, sw, ch, tail = parsed
    src_c = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, (int(height), int(width), *tail), src_c.dtype, src_c)
    rc = fn(src_c.ctypes.data, sw, sh, out_buf.ctypes.data, int(x0), int(y0), int(width), int(height), ch, int(src_c.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_crop_v1 failed with status={rc}")
        return None
    return out_buf


_PAD_MODES = {"constant": 0, "reflect": 1, "edge": 2, "replicate": 2}


def pad(
    src: np.ndarray,
    padding: int | tuple[int, int] | tuple[int, int, int, int],
    *,
    mode: str = "constant",
    value: float = 0.0,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Pad 2D/3D (1/3/4ch, uint8/uint16/float32) image; ``padding`` is ``int``, ``(vert, horiz)``, or ``(top, bottom, left, right)``."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_pad_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, *([_C_SIZE] * 6), _C_INT, _C_FLOAT))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_pad_v1 is unavailable")
        return None
    mode_id = _PAD_MODES.get(mode)
    if mode_id is None:
        raise ValueError(f"Unsupported pad mode: {mode!r}")
    if isinstance(padding, int):
        top = bottom = left = right = int(padding)
    elif len(padding) == 2:
        top = bottom = int(padding[0])
        left = right = int(padding[1])
    elif len(padding) == 4:
        top, bottom, left, right = (int(v) for v in padding)
    else:
        raise ValueError("padding must be int, (vert, horiz), or (top, bottom, left, right)")
    parsed = _parse_2d_3d(src, allowed_ch=(1, 3, 4), allowed_dtypes=("uint8", "uint16", "float32"))
    if parsed is None or min(top, bottom, left, right) < 0:
        if strict:
            raise ValueError("Invalid source array or negative padding")
        return None
    sh, sw, ch, tail = parsed
    src_c = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, (sh + top + bottom, sw + left + right, *tail), src_c.dtype, src_c)
    rc = fn(src_c.ctypes.data, sw, sh, out_buf.ctypes.data, top, bottom, left, right, ch, int(src_c.itemsize), mode_id, float(value))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_pad_v1 failed with status={rc}")
        return None
    return out_buf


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
    buffers = storage(a)

    fn = _isp_function("mars_isp_align_sad_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE, _C_PTR, _C_PTR, _C_PTR))
    if fn is None or a is None or b is None or a.dtype != buffers.dtype("uint8") or b.dtype != buffers.dtype("uint8") or a.ndim != b.ndim:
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
    ac = buffers.require(a, requirements=["C", "A"])
    bc = buffers.require(b, requirements=["C", "A"])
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
    buffers = storage(left)

    fn = _isp_function("mars_isp_blend_feather_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE, _C_INT))
    if fn is None or left is None or right is None or left.dtype != buffers.dtype("uint8") or right.dtype != buffers.dtype("uint8") or left.ndim != right.ndim:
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
    lc = buffers.require(left, requirements=["C", "A"])
    rc = buffers.require(right, requirements=["C", "A"])
    dw = max(lw, int(dx) + rw)
    dh = max(lh, max(0, int(dy)) + rh)
    out = _alloc_out_buf(out, (dh, dw, *tail), buffers.dtype("uint8"), lc, rc)
    if fn(lc.ctypes.data, lw, lh, rc.ctypes.data, rw, rh, out.ctypes.data, dw, dh, int(dx), int(dy), ch, int(bool(cosine))) != 0:
        return None
    return out
