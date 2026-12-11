"""Color finishing, LUTs, encoding, and stream ISP parity operations."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
import sys
import threading
from typing import TYPE_CHECKING, Any

from mars_isp._ffi import (
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    _JpegVisitor,
    NativeUnavailableError,
    _isp_function,
    _load_stream_isp,
    _make_bytes_visitor,
    _require_rgb3d,
)

if TYPE_CHECKING:
    import numpy as np


class _DefringeConfig(ctypes.Structure):
    _fields_ = [
        ("contrast_lo", _C_FLOAT),
        ("contrast_hi", _C_FLOAT),
        ("bright_lo", _C_FLOAT),
        ("bright_span", _C_FLOAT),
        ("sobel_gain", _C_FLOAT),
        ("luma_shift", _C_FLOAT),
        ("max_frac", _C_FLOAT),
    ]


class _ChromaDenoiseConfig(ctypes.Structure):
    _fields_ = [
        ("gray_floor", _C_INT),
        ("gray_y_lo", _C_FLOAT),
        ("gray_y_span", _C_FLOAT),
    ]


class _AutoWbConfig(ctypes.Structure):
    _fields_ = [
        ("ring_lo", _C_FLOAT),
        ("ring_hi", _C_FLOAT),
        ("chroma_max", _C_FLOAT),
        ("target_med", _C_FLOAT),
        ("wb_floor", _C_FLOAT),
        ("wb_ceil", _C_FLOAT),
        ("gain_min", _C_FLOAT),
        ("gain_max", _C_FLOAT),
        ("lift_max", _C_FLOAT),
        ("lift_deadband", _C_FLOAT),
        ("luma_floor", _C_FLOAT),
        ("target_samples", ctypes.c_uint32),
    ]


def finish_still_rgb(
    rgb: np.ndarray,
    gains: Any,
    matrix: Any,
    lift: float,
    lut: np.ndarray | None = None,
    white_level: float = 255.0,
    *,
    use_ccm: bool = True,
    highlight_threshold: float = 0.70,
    gamma: float = 1.0,
    shoulder: float = 0.0,
    shade: tuple[float, ...] | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fused linear WB -> optional radial shade -> CCM (highlight protection) -> lift -> sRGB LUT."""
    import numpy as np

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    if lut is None:
        lut = srgb_lut(white_level, gamma=gamma, shoulder=shoulder)
    lut_arr = np.require(lut, requirements=["C", "A"])
    if lut_arr.ndim != 1 or lut_arr.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    gains_arr = np.ascontiguousarray(gains, dtype=np.float32)
    mat_arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if gains_arr.shape != (3,) or mat_arr.shape != (3, 3):
        return None
    h, w = rgb.shape[:2]
    if out is None or out.shape != (h, w, 3) or out.dtype != lut_arr.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty((h, w, 3), dtype=lut_arr.dtype)

    if rgb.dtype == np.dtype("uint16"):
        fn_u16 = _isp_function(
            "mars_isp_still_finish_u16_v1",
            (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE),
        )
        if fn_u16 is not None:
            shade_arr = None
            if shade is not None:
                shade_arr = np.ascontiguousarray(shade, dtype=np.float32)
                if shade_arr.shape != (7,):
                    return None
            src_u16 = np.require(rgb, dtype=np.uint16, requirements=["C", "A"])
            status = fn_u16(
                src_u16.ctypes.data, out.ctypes.data, w, h, gains_arr.ctypes.data, mat_arr.ctypes.data,
                int(bool(use_ccm)), float(lift), float(white_level), float(highlight_threshold),
                shade_arr.ctypes.data if shade_arr is not None else 0,
                lut_arr.ctypes.data, int(lut_arr.size), int(lut_arr.itemsize),
            )
            return out if status == 0 else None

    fn_v3 = _isp_function(
        "mars_isp_still_finish_v3",
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE),
    )
    if fn_v3 is None:
        return None
    src = np.require(rgb, dtype=np.float32, requirements=["C", "A"])
    shade_arr = None
    if shade is not None:
        shade_arr = np.ascontiguousarray(shade, dtype=np.float32)
        if shade_arr.shape != (7,):
            return None
    status = fn_v3(
        src.ctypes.data, out.ctypes.data, w, h, gains_arr.ctypes.data, mat_arr.ctypes.data,
        int(bool(use_ccm)), float(lift), float(white_level), float(highlight_threshold),
        shade_arr.ctypes.data if shade_arr is not None else 0,
        lut_arr.ctypes.data, int(lut_arr.size), int(lut_arr.itemsize),
    )
    return out if status == 0 else None



def sharpen_y(rgb: np.ndarray, amount: float = 0.25, spike_thresh: float = 6.0) -> np.ndarray | None:
    """Despeckle luma spikes and sharpen luminance in-place on uint8/uint16 RGB."""
    fn = _isp_function("mars_isp_sharpen_y_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    buf = _require_rgb3d(rgb, writeable=True)
    if fn is None or buf is None:
        return None
    h, w = buf.shape[:2]
    return buf if fn(buf.ctypes.data, w, h, float(amount), float(spike_thresh), int(buf.itemsize)) == 0 else None



def defringe(
    rgb: np.ndarray,
    strength: float = 0.85,
    *,
    contrast_lo: float = 0.12,
    contrast_hi: float = 0.30,
    bright_lo: float = 0.35,
    bright_span: float = 0.20,
    sobel_gain: float = 4.0,
    luma_shift: float = 0.704,
    max_frac: float = 0.12,
) -> np.ndarray | None:
    """Suppress purple fringe in-place on uint8/uint16 RGB, or return None if unavailable."""
    buf = _require_rgb3d(rgb, writeable=True)
    if buf is None:
        return None
    h, w = buf.shape[:2]
    native_v2 = _isp_function("mars_isp_defringe_v2", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_SIZE))
    if native_v2 is not None:
        cfg = _DefringeConfig(
            float(contrast_lo), float(contrast_hi), float(bright_lo),
            float(bright_span), float(sobel_gain), float(luma_shift), float(max_frac),
        )
        return buf if native_v2(buf.ctypes.data, w, h, float(strength), ctypes.byref(cfg), int(buf.itemsize)) == 0 else None
    native = _isp_function("mars_isp_defringe_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    if native is None:
        return None
    return buf if native(buf.ctypes.data, w, h, float(strength), int(buf.itemsize)) == 0 else None


def denoise_chroma(
    rgb: np.ndarray,
    strength: int = 4,
    *,
    gray_floor: bool = True,
    gray_y_lo: float = 12.0,
    gray_y_span: float = 36.0,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Denoise chroma on uint8/uint16 RGB preserving luminance, or return None if unavailable."""
    import numpy as np

    src = _require_rgb3d(rgb)
    if src is None:
        return None
    h, w = src.shape[:2]
    if (
        out is None
        or out.shape != src.shape
        or out.dtype != src.dtype
        or not out.flags.c_contiguous
        or not out.flags.writeable
        or np.shares_memory(src, out)
    ):
        out = np.empty_like(src)
    native_v3 = _isp_function("mars_isp_denoise_chroma_v3", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE))
    if native_v3 is not None:
        cfg = _ChromaDenoiseConfig(int(bool(gray_floor)), float(gray_y_lo), float(gray_y_span))
        rc = native_v3(src.ctypes.data, out.ctypes.data, w, h, max(1, int(strength)), ctypes.byref(cfg), int(src.itemsize))
        return out if rc == 0 else None
    native = _isp_function("mars_isp_denoise_chroma_v2", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE))
    if native is None:
        return None
    rc = native(src.ctypes.data, out.ctypes.data, w, h, max(1, int(strength)), int(bool(gray_floor)), int(src.itemsize))
    return out if rc == 0 else None


def radial_shade(
    rgb: np.ndarray,
    cx: float,
    cy: float,
    edge: float = 0.30,
    start: float = 1300.0,
    slope: float = 170.0,
    ref_r: float = 1895.0,
    boost: float = 5.0,
) -> np.ndarray | None:
    """Apply radial hyperbolic shading gain in-place on uint8, uint16, or float32 RGB."""
    native = _isp_function(
        "mars_isp_radial_shade_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE),
    )
    buf = _require_rgb3d(rgb, dtypes=("uint8", "uint16", "float32"), writeable=True)
    if native is None or buf is None:
        return None
    h, w = buf.shape[:2]
    rc = native(
        buf.ctypes.data, w, h,
        float(cx), float(cy), float(edge), float(start), float(slope), float(ref_r), float(boost),
        int(buf.itemsize),
    )
    return buf if rc == 0 else None


def mask_ring(rgb: np.ndarray, cx: float, cy: float, core_mask: float = 0.0, rim_mask: float = 0.0) -> np.ndarray | None:
    """Zero out pixels inside core_mask or outside rim_mask around (cx, cy) in-place."""
    native = _isp_function("mars_isp_mask_ring_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE))
    buf = _require_rgb3d(rgb, writeable=True)
    if native is None or buf is None:
        return None
    h, w = buf.shape[:2]
    rc = native(buf.ctypes.data, w, h, float(cx), float(cy), float(core_mask), float(rim_mask), int(buf.itemsize))
    return buf if rc == 0 else None


@lru_cache(maxsize=64)
def _srgb_lut_cached(n: int, g_key: float, sh_key: float, out16: bool) -> np.ndarray:
    import numpy as np

    dtype = np.uint16 if out16 else np.uint8
    native = _isp_function("mars_isp_srgb_lut_v1", (_C_PTR, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if native is None:
        raise RuntimeError("mars_isp_srgb_lut_v1 unavailable")
    out = np.empty(n, dtype=dtype)
    if native(out.ctypes.data, n, g_key, sh_key, out.itemsize) != 0:
        raise RuntimeError("mars_isp_srgb_lut_v1 failed")
    return out


def srgb_lut(white_level: float = 255.0, *, gamma: float = 1.0, shoulder: float = 0.0, out16: bool = False) -> np.ndarray:
    """Build (and cache) an sRGB tone LUT with optional extra shadow gamma and Reinhard shoulder."""
    n = max(int(round(float(white_level))), 1) + 1
    g = round(float(gamma), 4)
    sh = round(max(0.0, float(shoulder)), 4)
    return _srgb_lut_cached(n, g, sh, bool(out16))


@lru_cache(maxsize=32)
def _srgb_curve(gamma: float, shoulder: float = 0.0):
    return srgb_lut(255.0, gamma=gamma, shoulder=shoulder, out16=False)


def preview_tables(gains: Any, *, lift: float = 1.0, gamma: float = 1.0, curve: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build the RGB white-balance table and the uint8 tone table for a preview."""
    import numpy as np

    gains_arr = np.asarray(gains, dtype=np.float32)
    if gains_arr.shape != (3,) or not np.all(np.isfinite(gains_arr) & (gains_arr >= 0)):
        raise ValueError("Expected three finite nonnegative RGB gains")
    if not np.isfinite(lift) or lift < 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Expected finite nonnegative lift and positive gamma")
    if curve is None:
        curve = _srgb_curve(gamma)
    elif curve.shape != (256,) or curve.dtype != np.uint8:
        raise ValueError("Expected a 256-entry uint8 tone curve")
    x = np.arange(256, dtype=np.float32)
    wb = np.clip(np.rint(x[:, None] * gains_arr), 0, 255).astype(np.uint8).reshape(256, 1, 3)
    tone = curve[np.clip(np.rint(x * float(lift)), 0, 255).astype(np.uint8)]
    return wb, tone


def apply_preview(src, dst, matrix, gains, *, lift=1.0, gamma=1.0, curve=None, cv=None, log=None) -> bool:
    """Prepare the preview tables and apply the native RGB8 ISP."""
    wb, tone = preview_tables(gains, lift=lift, gamma=gamma, curve=curve)
    return try_apply(cv, src, dst, matrix, wb, tone, log=log)


def _resolve_dpi(dpi: float | tuple[float, float] | None) -> tuple[int, int]:
    if dpi is None:
        return (0, 0)
    if isinstance(dpi, (tuple, list)):
        dx, dy = float(dpi[0]), float(dpi[1])
    else:
        dx = dy = float(dpi)
    if dx <= 0 or dy <= 0:
        raise ValueError("dpi must be positive")
    return (min(65535, max(1, int(round(dx)))), min(65535, max(1, int(round(dy)))))


def _resolve_ppm(
    dpi: float | tuple[float, float] | None,
    px_per_meter: int | tuple[int, int] | None,
) -> tuple[int, int]:
    if px_per_meter is not None:
        if isinstance(px_per_meter, (tuple, list)):
            px, py = int(px_per_meter[0]), int(px_per_meter[1])
        else:
            px = py = int(px_per_meter)
        if px <= 0 or py <= 0:
            raise ValueError("px_per_meter must be positive")
        return (px, py)
    if dpi is not None:
        dx, dy = _resolve_dpi(dpi)
        return (max(1, int(round(dx / 0.0254))), max(1, int(round(dy / 0.0254))))
    return (0, 0)


def _prepare_png_array(frame: np.ndarray, *, strict: bool = False):
    if frame is None or getattr(frame, "ndim", 0) not in (2, 3):
        if strict:
            raise ValueError("Expected 2D or 3D NumPy array for PNG encoding")
        return None
    if frame.dtype.name not in ("uint8", "uint16"):
        if strict:
            raise ValueError(f"Unsupported PNG dtype {frame.dtype}; expected uint8 or uint16")
        return None
    if frame.ndim == 2:
        h, w = frame.shape
        ch = 1
    else:
        h, w, ch = frame.shape
        if ch not in (1, 3, 4):
            if strict:
                raise ValueError(f"Unsupported PNG channel count {ch}; expected 1, 3, or 4")
            return None
    if not frame.flags.c_contiguous:
        if strict:
            import numpy as np
            frame = np.ascontiguousarray(frame)
        else:
            return None
    return frame, w, h, ch


def encode_jpeg(
    frame: np.ndarray,
    quality: int = 70,
    *,
    bgr: bool = False,
    full_chroma: bool = False,
    dpi: float | tuple[float, float] | None = None,
    strict: bool = False,
) -> bytes | None:
    """Encode a contiguous RGB8/BGR8 frame to JPEG, or return None if unavailable."""
    dpi_x, dpi_y = _resolve_dpi(dpi)
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype.name != "uint8"
            or not frame.flags.c_contiguous or not 1 <= quality <= 100):
        raise ValueError("Expected contiguous RGB8 or BGR8 and JPEG quality 1 to 100")

    encode_v2 = _isp_function(
        "mars_isp_encode_jpeg_v2",
        (_C_PTR, *([_C_INT] * 5), ctypes.c_uint16, ctypes.c_uint16, _JpegVisitor, _C_PTR),
    ) if (dpi_x > 0 or dpi_y > 0) else None
    encode_v1 = _isp_function("mars_isp_encode_jpeg_v1", (_C_PTR, *([_C_INT] * 5), _JpegVisitor, _C_PTR))

    if encode_v2 is None and encode_v1 is None:
        if strict:
            raise NativeUnavailableError("mars_isp_encode_jpeg is unavailable")
        return None

    height, width = frame.shape[:2]
    receive, get_bytes = _make_bytes_visitor()
    if encode_v2 is not None:
        status = encode_v2(frame.ctypes.data, width, height, quality, bgr, full_chroma, dpi_x, dpi_y, receive, None)
    else:
        status = encode_v1(frame.ctypes.data, width, height, quality, bgr, full_chroma, receive, None)
    data = get_bytes() if status == 0 else None
    if data is None and strict:
        raise RuntimeError(f"mars_isp_encode_jpeg failed with status={status}")
    return data


def save_jpeg(
    path: str | os.PathLike[str],
    frame: np.ndarray,
    quality: int = 70,
    *,
    bgr: bool = False,
    full_chroma: bool = False,
    dpi: float | tuple[float, float] | None = None,
    strict: bool = False,
) -> bool:
    """Encode and write a contiguous RGB8/BGR8 frame directly to a JPEG file."""
    dpi_x, dpi_y = _resolve_dpi(dpi)
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype.name != "uint8"
            or not frame.flags.c_contiguous or not 1 <= quality <= 100):
        raise ValueError("Expected contiguous RGB8 or BGR8 and JPEG quality 1 to 100")
    fn = _isp_function(
        "mars_isp_save_jpeg_v1",
        (_C_PTR, _C_SIZE, _C_PTR, *([_C_INT] * 5), ctypes.c_uint16, ctypes.c_uint16),
    )
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_save_jpeg_v1 is unavailable")
        return False
    path_bytes = os.fspath(path).encode("utf-8")
    height, width = frame.shape[:2]
    status = fn(path_bytes, len(path_bytes), frame.ctypes.data, width, height, quality, bgr, full_chroma, dpi_x, dpi_y)
    if status != 0:
        if strict:
            raise RuntimeError(f"mars_isp_save_jpeg_v1 failed with status={status}")
        return False
    return True


def encode_png(
    frame: np.ndarray,
    level: int = 1,
    *,
    dpi: float | tuple[float, float] | None = None,
    px_per_meter: int | tuple[int, int] | None = None,
    strict: bool = False,
) -> bytes | None:
    """Encode a contiguous Gray/RGB/RGBA (uint8/uint16) frame to PNG, or return None if unavailable."""
    ppm_x, ppm_y = _resolve_ppm(dpi, px_per_meter)
    prepared = _prepare_png_array(frame, strict=strict)
    if prepared is None:
        return None
    buf, width, height, ch = prepared

    encode_v2 = _isp_function(
        "mars_isp_encode_png_v2",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint32, ctypes.c_uint32, _JpegVisitor, _C_PTR),
    )
    if encode_v2 is not None:
        receive, get_bytes = _make_bytes_visitor()
        status = encode_v2(
            buf.ctypes.data, width, height, ch, int(buf.itemsize), int(level), ppm_x, ppm_y, receive, None,
        )
        data = get_bytes() if status == 0 else None
        if data is None and strict:
            raise RuntimeError(f"mars_isp_encode_png_v2 failed with status={status}")
        return data

    encode_v1 = _isp_function("mars_isp_encode_png_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _JpegVisitor, _C_PTR))
    if encode_v1 is None or ch != 3:
        if strict:
            raise NativeUnavailableError("mars_isp_encode_png is unavailable for this format")
        return None
    receive, get_bytes = _make_bytes_visitor()
    status = encode_v1(buf.ctypes.data, width, height, int(buf.itemsize), int(level), receive, None)
    data = get_bytes() if status == 0 else None
    if data is None and strict:
        raise RuntimeError(f"mars_isp_encode_png_v1 failed with status={status}")
    return data


def save_png(
    path: str | os.PathLike[str],
    frame: np.ndarray,
    level: int = 1,
    *,
    dpi: float | tuple[float, float] | None = None,
    px_per_meter: int | tuple[int, int] | None = None,
    strict: bool = False,
) -> bool:
    """Stream-encode a Gray/RGB/RGBA (uint8/uint16) frame directly to a PNG file."""
    import numpy as np

    ppm_x, ppm_y = _resolve_ppm(dpi, px_per_meter)
    prepared = _prepare_png_array(frame, strict=strict)
    if prepared is None:
        return False
    buf, width, height, ch = prepared
    buf = np.ascontiguousarray(buf)
    fn = _isp_function(
        "mars_isp_save_png_v1",
        (_C_PTR, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint32, ctypes.c_uint32),
    )
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_save_png_v1 is unavailable")
        return False
    path_bytes = os.fspath(path).encode("utf-8")
    status = fn(
        path_bytes, len(path_bytes), buf.ctypes.data,
        width, height, ch, int(buf.itemsize), int(level), ppm_x, ppm_y,
    )
    if status != 0:
        if strict:
            raise RuntimeError(f"mars_isp_save_png_v1 failed with status={status}")
        return False
    return True


def encode_png16_gray(raw: np.ndarray, level: int = 3) -> bytes | None:
    """Encode a contiguous 2D uint16 Bayer/grayscale frame to 16-bit PNG in Rust."""
    import numpy as np

    encode = _isp_function("mars_isp_encode_png16_gray_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_INT, _JpegVisitor, _C_PTR))
    if encode is None or raw is None or getattr(raw, "ndim", 0) != 2 or raw.dtype != np.uint16:
        return None
    buf = np.ascontiguousarray(raw)
    height, width = buf.shape
    receive, get_bytes = _make_bytes_visitor()
    status = encode(buf.ctypes.data, width, height, int(level), receive, None)
    return get_bytes() if status == 0 else None


def compress_strip_bgr(bgr: np.ndarray, adler_in: int = 1, level: int = 1) -> tuple[bytes, int] | None:
    """Fused BGR->RGB + Sub filter + parallel raw deflate (Z_FULL_FLUSH) for IncrementalPng."""
    import numpy as np

    fn = _isp_function(
        "mars_isp_compress_strip_bgr_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_INT, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), _JpegVisitor, _C_PTR),
    )
    if fn is None or bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        return None
    buf = np.ascontiguousarray(bgr)
    height, width = buf.shape[:2]
    adler_out = ctypes.c_uint32(0)
    receive, get_bytes = _make_bytes_visitor()
    status = fn(buf.ctypes.data, width, height, int(level), int(adler_in) & 0xFFFFFFFF, ctypes.byref(adler_out), receive, None)
    result = get_bytes()
    if status != 0 or result is None:
        return None
    return result, int(adler_out.value)


def flip_rgb(frame: np.ndarray, *, hflip: bool = False, vflip: bool = False, out: np.ndarray | None = None) -> np.ndarray | None:
    """Flip a contiguous RGB8/RGB16 frame in Rust, returning a new array (or ``out``) or None if unavailable."""
    import numpy as np

    if not hflip and not vflip:
        return frame
    fn = _isp_function("mars_isp_flip_rgb_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_SIZE))
    src = _require_rgb3d(frame)
    if fn is None or src is None:
        return None
    if (
        out is None
        or out.shape != src.shape
        or out.dtype != src.dtype
        or not out.flags.c_contiguous
        or not out.flags.writeable
        or np.shares_memory(src, out)
    ):
        out = np.empty_like(src)
    h, w = src.shape[:2]
    rc = fn(src.ctypes.data, out.ctypes.data, w, h, int(bool(hflip)), int(bool(vflip)), int(src.itemsize))
    return out if rc == 0 else None


_AUTO_WB_SPECS = (
    (2, "mars_isp_auto_wb_lift_v2", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR)),
    (1, "mars_isp_auto_wb_lift_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_PTR, _C_PTR)),
)


def auto_wb_lift(
    rgb: np.ndarray,
    matrix: Any,
    white_level: float,
    *,
    use_ccm: bool = True,
    gains: Any = None,
    ring: tuple[float, float] = (0.32, 0.78),
    chroma_max: float = 0.22,
    target_med: float = 0.16,
    wb_floor: float = 0.02,
    wb_ceil: float = 0.90,
    gain_min: float = 0.01,
    gain_max: float = 4.0,
    lift_max: float = 3.5,
    lift_deadband: float = 1.05,
    luma_floor: float = 0.004,
    target_samples: int = 80_000,
) -> tuple[tuple[float, float, float], float] | None:
    """Compute gray-world WB gains (if gains is None) and dim-lift gain over the given ring/region."""
    import numpy as np

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    mat_arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if mat_arr.shape != (3, 3):
        return None
    compute_wb = gains is None
    g_arr = np.array(gains if gains is not None else (1.0, 1.0, 1.0), dtype=np.float32)
    if g_arr.shape != (3,):
        return None
    lift_val = _C_FLOAT(1.0)
    h, w = rgb.shape[:2]
    cfg = _AutoWbConfig(
        float(ring[0]), float(ring[1]), float(chroma_max), float(target_med),
        float(wb_floor), float(wb_ceil), float(gain_min), float(gain_max),
        float(lift_max), float(lift_deadband), float(luma_floor), max(1000, int(target_samples)),
    )

    if rgb.dtype == np.dtype("uint16"):
        fn_u16_v2 = _isp_function(
            "mars_isp_auto_wb_lift_u16_v2",
            (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_PTR, _C_PTR, _C_PTR),
        )
        if fn_u16_v2 is not None:
            src_u16 = np.require(rgb, dtype=np.uint16, requirements=["C", "A"])
            rc = fn_u16_v2(
                src_u16.ctypes.data, w, h, mat_arr.ctypes.data, int(bool(use_ccm)),
                float(white_level), int(bool(compute_wb)), ctypes.byref(cfg),
                g_arr.ctypes.data, ctypes.byref(lift_val),
            )
            if rc != 0:
                return None
            return (float(g_arr[0]), float(g_arr[1]), float(g_arr[2])), float(lift_val.value)
        fn_u16 = _isp_function(
            "mars_isp_auto_wb_lift_u16_v1",
            (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR),
        )
        if fn_u16 is not None:
            src_u16 = np.require(rgb, dtype=np.uint16, requirements=["C", "A"])
            rc = fn_u16(
                src_u16.ctypes.data, w, h, mat_arr.ctypes.data, int(bool(use_ccm)),
                float(white_level), int(bool(compute_wb)), float(ring[0]), float(ring[1]),
                float(chroma_max), float(target_med), g_arr.ctypes.data, ctypes.byref(lift_val),
            )
            if rc != 0:
                return None
            return (float(g_arr[0]), float(g_arr[1]), float(g_arr[2])), float(lift_val.value)

    fn_v3 = _isp_function(
        "mars_isp_auto_wb_lift_v3",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_PTR, _C_PTR, _C_PTR),
    )
    if fn_v3 is not None:
        src = np.require(rgb, dtype=np.float32, requirements=["C", "A"])
        rc = fn_v3(
            src.ctypes.data, w, h, mat_arr.ctypes.data, int(bool(use_ccm)),
            float(white_level), int(bool(compute_wb)), ctypes.byref(cfg),
            g_arr.ctypes.data, ctypes.byref(lift_val),
        )
        if rc != 0:
            return None
        return (float(g_arr[0]), float(g_arr[1]), float(g_arr[2])), float(lift_val.value)

    fn_v2 = _isp_function(
        "mars_isp_auto_wb_lift_v2",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR),
    )
    if fn_v2 is None:
        return None
    src = np.require(rgb, dtype=np.float32, requirements=["C", "A"])
    rc = fn_v2(
        src.ctypes.data, w, h, mat_arr.ctypes.data, int(bool(use_ccm)),
        float(white_level), int(bool(compute_wb)), float(ring[0]), float(ring[1]),
        float(chroma_max), float(target_med), g_arr.ctypes.data, ctypes.byref(lift_val),
    )
    if rc != 0:
        return None
    return (float(g_arr[0]), float(g_arr[1]), float(g_arr[2])), float(lift_val.value)


def neutralize_clipped(rgb: np.ndarray, white_level: float, gains: Any, *, green_frac: float = 0.98) -> np.ndarray | None:
    """Neutralize sensor-clipped pixels (green >= ``green_frac * white_level``) in-place on uint16/float32 RGB."""
    import numpy as np

    buf = _require_rgb3d(rgb, dtypes=("uint16", "float32"), writeable=True)
    if buf is None:
        return None
    g_arr = np.ascontiguousarray(gains, dtype=np.float32)
    if g_arr.shape != (3,):
        return None
    h, w = buf.shape[:2]
    fn_v2 = _isp_function("mars_isp_neutralize_clipped_v2", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_FLOAT, _C_SIZE))
    if fn_v2 is not None:
        rc = fn_v2(buf.ctypes.data, w, h, float(white_level), g_arr.ctypes.data, float(green_frac), int(buf.itemsize))
        return buf if rc == 0 else None
    fn = _isp_function("mars_isp_neutralize_clipped_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_SIZE))
    if fn is None:
        return None
    rc = fn(buf.ctypes.data, w, h, float(white_level), g_arr.ctypes.data, int(buf.itemsize))
    return buf if rc == 0 else None


_STREAM_ISP_LOCK = threading.Lock()
_stream_isp_key = None
_stream_isp_valid = False
_stream_isp_checking = False
_cached_matrix_key = None
_cached_coeff = None
_cached_wb_key = None
_cached_tables = None


def _run_stream_isp(apply, src, dst, coeff, wb, tone, *, hflip=False, vflip=False) -> bool:
    if hflip or vflip:
        flipped = _isp_function("mars_isp_apply_flipped_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_PTR, _C_PTR, _C_PTR))
        if flipped is None:
            return False
        h, w = src.shape[:2]
        return flipped(
            src.ctypes.data, dst.ctypes.data, w, h, int(bool(hflip)), int(bool(vflip)),
            coeff.ctypes.data, wb.ctypes.data, tone.ctypes.data,
        ) == 0
    apply(src.ctypes.data, dst.ctypes.data, src.size // 3, coeff.ctypes.data, wb.ctypes.data, tone.ctypes.data)
    return True


def _verify_stream_isp(cv, apply, matrix, coeff) -> bool:
    """Check every uint8 triplet against this build of OpenCV's CCM."""
    import numpy as np

    identity = np.arange(256, dtype=np.uint8)
    tables = np.tile(identity, (3, 1))
    chunk_size = 1 << 20
    rgb = np.empty((1024, 1024, 3), dtype=np.uint8)
    actual = np.empty_like(rgb)
    codes = np.arange(chunk_size, dtype=np.uint32).reshape(1024, 1024)
    rgb[:, :, 1] = codes >> 8
    rgb[:, :, 2] = codes
    for start in range(0, 1 << 24, chunk_size):
        rgb[:, :, 0] = (codes + start) >> 16
        _run_stream_isp(apply, rgb, actual, coeff, tables, identity)
        if not np.array_equal(actual, cv.transform(rgb, matrix)):
            return False
    tail = rgb[0, :15].copy()
    expected = cv.transform(tail.reshape(1, 15, 3), matrix).reshape(-1, 3)
    out = np.empty_like(tail)
    _run_stream_isp(apply, tail, out, coeff, tables, identity)
    return np.array_equal(out, expected)


def _check_stream_isp(cv, apply, key, matrix, coeff, log) -> None:
    global _stream_isp_key, _stream_isp_valid, _stream_isp_checking
    pkg = sys.modules.get("mars_isp")
    verify_fn = getattr(pkg, "_verify_stream_isp", _verify_stream_isp) if pkg is not None else _verify_stream_isp
    valid = False
    try:
        valid = verify_fn(cv, apply, matrix, coeff)
    except Exception as exc:
        if log is not None:
            log(f"stream: Rust ISP validation failed ({type(exc).__name__})")
    finally:
        with _STREAM_ISP_LOCK:
            _stream_isp_key = key
            _stream_isp_valid = valid
            _stream_isp_checking = False
            if pkg is not None:
                pkg._stream_isp_key = key
                pkg._stream_isp_valid = valid
                pkg._stream_isp_checking = False
    if log is not None:
        log("stream: Rust ISP verified" if valid else "stream: using OpenCV ISP after parity check")


def try_apply(cv, src, dst, matrix, wb, tone, *, log=None, hflip: bool = False, vflip: bool = False) -> bool:
    """Apply WB, CCM, tone and optional flip in place or into dst after OpenCV parity verification."""
    global _stream_isp_checking, _cached_matrix_key, _cached_coeff, _cached_wb_key, _cached_tables
    pkg = sys.modules.get("mars_isp")
    load_fn = getattr(pkg, "_load_stream_isp", _load_stream_isp) if pkg is not None else _load_stream_isp
    apply = load_fn()
    if apply is None or not dst.flags.c_contiguous or not dst.flags.writeable:
        return False
    if (hflip or vflip) and _isp_function("mars_isp_apply_flipped_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_PTR, _C_PTR, _C_PTR)) is None:
        return False
    if (
        not src.flags.c_contiguous or src.ndim != 3 or src.shape[2] != 3
        or src.shape != dst.shape or src.dtype.name != "uint8" or src.dtype != dst.dtype
    ):
        return False
    if src.ctypes.data != dst.ctypes.data and abs(src.ctypes.data - dst.ctypes.data) < src.nbytes:
        return False
    if (
        matrix.shape != (3, 3) or matrix.dtype.name != "float32"
        or wb.shape not in ((256, 1, 3), (256, 3)) or wb.dtype.name != "uint8"
        or tone.shape != (256,) or tone.dtype.name != "uint8" or not tone.flags.c_contiguous
    ):
        return False

    import numpy as np

    matrix_bytes = matrix.tobytes()
    wb_bytes = wb.tobytes()
    with _STREAM_ISP_LOCK:
        if _cached_matrix_key == matrix_bytes and _cached_coeff is not None:
            coeff = _cached_coeff
        else:
            if not np.all(np.abs(matrix) < 16):
                return False
            coeff = np.ascontiguousarray(np.rint(matrix * 1024).astype(np.int16))
            _cached_matrix_key = matrix_bytes
            _cached_coeff = coeff

        if cv is not None:
            key = (cv, matrix_bytes)
            cur_key = getattr(pkg, "_stream_isp_key", _stream_isp_key) if pkg is not None else _stream_isp_key
            cur_valid = getattr(pkg, "_stream_isp_valid", _stream_isp_valid) if pkg is not None else _stream_isp_valid
            cur_checking = getattr(pkg, "_stream_isp_checking", _stream_isp_checking) if pkg is not None else _stream_isp_checking
            if cur_key != key:
                if not cur_checking:
                    _stream_isp_checking = True
                    if pkg is not None:
                        pkg._stream_isp_checking = True
                    th_mod = getattr(pkg, "threading", threading) if pkg is not None else threading
                    th_mod.Thread(target=_check_stream_isp, name="mars-isp-check", daemon=True,
                                  args=(cv, apply, key, matrix.copy(), coeff, log)).start()
                return False
            if not cur_valid:
                return False

        if _cached_wb_key == wb_bytes and _cached_tables is not None:
            tables = _cached_tables
        else:
            tables = np.ascontiguousarray(wb.reshape(256, 3).T)
            _cached_wb_key = wb_bytes
            _cached_tables = tables

    if np.shares_memory(dst, tone):
        tone = tone.copy()
    return _run_stream_isp(apply, src, dst, coeff, tables, tone, hflip=hflip, vflip=vflip)


_BAYER_PATTERN_IDS = {"rggb": 0, "bggr": 1, "grbg": 2, "gbrg": 3}


def bayer8_stream_color(
    bayer: np.ndarray,
    pattern: str | int,
    dst: np.ndarray,
    matrix: np.ndarray,
    wb: np.ndarray,
    tone: np.ndarray,
    *,
    hflip: bool = False,
    vflip: bool = False,
) -> bool:
    """Fused Bayer8 edge-aware demosaic + WB + Q10 matrix + tone LUT + optional flip into dst."""
    global _cached_matrix_key, _cached_coeff, _cached_wb_key, _cached_tables
    fn = _isp_function(
        "mars_isp_bayer8_stream_v1",
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_PTR, _C_PTR, _C_PTR),
    )
    if fn is None or bayer is None or dst is None:
        return False
    pat_id = _BAYER_PATTERN_IDS.get(str(pattern).lower()) if not isinstance(pattern, int) else int(pattern)
    if pat_id is None or pat_id < 0 or pat_id > 3:
        return False
    if (
        bayer.ndim != 2 or bayer.dtype.name != "uint8" or not bayer.flags.c_contiguous
        or dst.ndim != 3 or dst.shape != (*bayer.shape, 3)
        or dst.dtype.name != "uint8" or not dst.flags.c_contiguous or not dst.flags.writeable
    ):
        return False
    if (
        matrix.shape != (3, 3) or matrix.dtype.name != "float32"
        or wb.shape not in ((256, 1, 3), (256, 3)) or wb.dtype.name != "uint8"
        or tone.shape != (256,) or tone.dtype.name != "uint8" or not tone.flags.c_contiguous
    ):
        return False

    import numpy as np

    matrix_bytes = matrix.tobytes()
    wb_bytes = wb.tobytes()
    with _STREAM_ISP_LOCK:
        if _cached_matrix_key == matrix_bytes and _cached_coeff is not None:
            coeff = _cached_coeff
        else:
            if not np.all(np.abs(matrix) < 16):
                return False
            coeff = np.ascontiguousarray(np.rint(matrix * 1024).astype(np.int16))
            _cached_matrix_key = matrix_bytes
            _cached_coeff = coeff
        if _cached_wb_key == wb_bytes and _cached_tables is not None:
            tables = _cached_tables
        else:
            tables = np.ascontiguousarray(wb.reshape(256, 3).T)
            _cached_wb_key = wb_bytes
            _cached_tables = tables

    if np.shares_memory(dst, tone):
        tone = tone.copy()
    h, w = bayer.shape
    return fn(
        bayer.ctypes.data, dst.ctypes.data, w, h, pat_id,
        1 if hflip else 0, 1 if vflip else 0,
        coeff.ctypes.data, tables.ctypes.data, tone.ctypes.data,
    ) == 0


