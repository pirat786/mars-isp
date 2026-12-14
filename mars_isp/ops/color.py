"""Color finishing, LUTs, encoding, and stream ISP parity operations."""
from __future__ import annotations

import ctypes
import math
from functools import lru_cache
import sys
import threading
from typing import TYPE_CHECKING, Any

from mars_isp._buffers import storage, default_storage
from mars_isp.image import Image, _Buffer
from mars_isp._ffi import (
    _filter_args,
    _run_strip_filter,
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    NativeUnavailableError,
    _alloc_out_buf,
    _bayer_pattern_id,
    _isp_function,
    _load_stream_isp,
    _load_versioned_fn,
    _require_rgb3d,
)
from mars_isp.io.codecs import (
    compress_strip_bgr,
    decode_jpeg,
    decode_png,
    encode_jpeg,
    encode_png,
    encode_png16_gray,
    save_jpeg,
    save_png,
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


_FINISH_ARGS = (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_INT,
                _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE)


def _packed_finish():
    return _isp_function("mars_isp_still_finish_packed_v1", _FINISH_ARGS + (_C_SIZE, _C_INT, _C_FLOAT))


def _malvar_functions():
    grid = _isp_function("mars_isp_malvar_grid_u16_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE))
    finish = _isp_function("mars_isp_malvar_finish_u16_v1", _FINISH_ARGS + (_C_SIZE, _C_INT, _C_FLOAT))
    return grid, finish


def _malvar_grid(raw, pattern, step):
    buffers = storage(raw)
    code = _bayer_pattern_id(pattern)
    if code is None:
        raise ValueError("Invalid Bayer pattern")
    h, w = raw.shape
    grid = buffers.empty(((h + step - 1) // step, (w + step - 1) // step, 3), dtype=raw.dtype)
    fn, _ = _malvar_functions()
    if fn(raw.ctypes.data, grid.ctypes.data, w, h, code, step):
        raise ValueError("Malvar sample grid failed")
    return grid


def finish_bayer_u16(raw, pattern, gains, matrix, *, lut, white_level, use_ccm=True,
                     highlight_threshold=0.70, shade=None, green_clip_frac=0.98):
    """Fuse Malvar, integer highlight correction and finishing for fixed white balance."""
    buffers = storage(raw)
    if raw.ndim != 2 or raw.dtype != buffers.dtype("uint16") or _bayer_pattern_id(pattern) is None:
        raise ValueError("Expected a uint16 Bayer plane and a valid CFA pattern")
    raw = buffers.require(raw, requirements=["C", "A"])
    lut = buffers.require(lut, requirements=["C", "A"])
    if lut.ndim != 1 or not lut.size or lut.dtype not in (buffers.dtype("uint8"), buffers.dtype("uint16")):
        raise ValueError("Expected a non-empty uint8 or uint16 LUT")
    if _malvar_functions()[1] is None:
        return None
    matrix = buffers.ascontiguousarray(matrix, dtype=buffers.float32)
    return _malvar_finish(raw, pattern, gains, matrix, 1.0, lut, white_level,
                          use_ccm=use_ccm, highlight_threshold=highlight_threshold,
                          shade=shade, out=None, green_clip_frac=green_clip_frac, round_clip=True)


def _malvar_finish(raw, pattern, gains, matrix, lift, lut, white_level, *, use_ccm,
                   highlight_threshold, shade, out, green_clip_frac, round_clip=False):
    buffers = storage(raw)
    matrix = buffers.require(matrix, dtype=buffers.float32, requirements=["C", "A"])
    gains_arr = buffers.ascontiguousarray(gains, dtype=buffers.float32)
    shade_arr = None if shade is None else buffers.ascontiguousarray(shade, dtype=buffers.float32)
    if (gains_arr.shape != (3,) or matrix.shape != (3, 3)
            or (shade_arr is not None and shade_arr.shape != (7,))):
        raise ValueError("Invalid color parameters")
    h, w = raw.shape
    out = _alloc_out_buf(out, (h, w, 3), lut.dtype, raw, lut)
    _, fn = _malvar_functions()
    rc = fn(raw.ctypes.data, out.ctypes.data, w, h, gains_arr.ctypes.data, matrix.ctypes.data,
            int(bool(use_ccm)), float(lift), float(white_level), float(highlight_threshold),
            shade_arr.ctypes.data if shade_arr is not None else 0,
            lut.ctypes.data, int(lut.size), int(lut.itemsize), _bayer_pattern_id(pattern),
              (2 if round_clip else 1) if green_clip_frac is not None else 0,
              .98 if green_clip_frac is None else float(green_clip_frac))
    return out if rc == 0 else None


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
    green_clip_frac: float | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Finish RGB without changing the source. Set green_clip_frac to neutralize before shading."""
    buffers = storage(rgb)

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    if lut is None:
        lut = srgb_lut(white_level, gamma=gamma, shoulder=shoulder, native_buffer=isinstance(rgb, Image))
    lut_arr = buffers.require(lut, requirements=["C", "A"])
    if lut_arr.ndim != 1 or lut_arr.dtype not in (buffers.dtype("uint8"), buffers.dtype("uint16")):
        return None
    gains_arr = buffers.ascontiguousarray(gains, dtype=buffers.float32)
    mat_arr = buffers.ascontiguousarray(matrix, dtype=buffers.float32)
    if gains_arr.shape != (3,) or mat_arr.shape != (3, 3):
        return None
    h, w = rgb.shape[:2]
    out = _alloc_out_buf(out, (h, w, 3), lut_arr.dtype, rgb, lut_arr)

    fn = None
    extra = ()
    dtype = rgb.dtype
    if green_clip_frac is None and dtype == buffers.dtype("uint16"):
        fn = _isp_function("mars_isp_still_finish_u16_v1", _FINISH_ARGS)
    elif dtype in (buffers.dtype("uint8"), buffers.dtype("uint16")):
        fn = _packed_finish()
        if fn is not None:
            extra = (int(rgb.itemsize), int(green_clip_frac is not None),
                     .98 if green_clip_frac is None else float(green_clip_frac))
    if fn is None:
        fn = _isp_function("mars_isp_still_finish_v3", _FINISH_ARGS)
        if fn is None:
            return None
        dtype = buffers.float32
    src = buffers.require(rgb, dtype=dtype, requirements=["C", "A"])
    if green_clip_frac is not None and not extra:
        if buffers.shares_memory(src, rgb):
            src = src.copy()
        if neutralize_clipped(src, white_level, gains_arr, green_frac=green_clip_frac) is None:
            return None
    shade_arr = None
    if shade is not None:
        shade_arr = buffers.ascontiguousarray(shade, dtype=buffers.float32)
        if shade_arr.shape != (7,):
            return None
    status = fn(
        src.ctypes.data, out.ctypes.data, w, h, gains_arr.ctypes.data, mat_arr.ctypes.data,
        int(bool(use_ccm)), float(lift), float(white_level), float(highlight_threshold),
        shade_arr.ctypes.data if shade_arr is not None else 0,
        lut_arr.ctypes.data, int(lut_arr.size), int(lut_arr.itemsize), *extra,
    )
    return out if status == 0 else None



def sharpen_y(rgb: np.ndarray, amount: float = 0.25, spike_thresh: float = 6.0, *,
              radius: int = 1, threshold: float = 0.0, tile_size: int = 0,
              memory_limit_mb: int = 0) -> np.ndarray | None:
    """Sharpen RGB luma in place. threshold is normalized, spike_thresh uses 8-bit units."""
    strip = _filter_args(radius, 64, tile_size, memory_limit_mb)
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    extra = (radius, float(threshold), *strip) if radius != 1 or threshold or any(strip) else ()
    return _run_strip_filter("mars_isp_sharpen_y", _require_rgb3d(rgb, writeable=True),
                             (float(amount), float(spike_thresh)), extra)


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
    loaded = _load_versioned_fn((
        (2, "mars_isp_defringe_v2", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_SIZE)),
        (1, "mars_isp_defringe_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE)),
    ))
    if loaded is None:
        return None
    ver, fn = loaded
    if ver == 2:
        cfg = _DefringeConfig(
            float(contrast_lo), float(contrast_hi), float(bright_lo),
            float(bright_span), float(sobel_gain), float(luma_shift), float(max_frac),
        )
        rc = fn(buf.ctypes.data, w, h, float(strength), ctypes.byref(cfg), int(buf.itemsize))
    else:
        rc = fn(buf.ctypes.data, w, h, float(strength), int(buf.itemsize))
    return buf if rc == 0 else None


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
    src = _require_rgb3d(rgb)
    if src is None:
        return None
    h, w = src.shape[:2]
    out = _alloc_out_buf(out, src.shape, src.dtype, src)
    loaded = _load_versioned_fn((
        (3, "mars_isp_denoise_chroma_v3", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE)),
        (2, "mars_isp_denoise_chroma_v2", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE)),
    ))
    if loaded is None:
        return None
    ver, fn = loaded
    if ver == 3:
        cfg = _ChromaDenoiseConfig(int(bool(gray_floor)), float(gray_y_lo), float(gray_y_span))
        rc = fn(src.ctypes.data, out.ctypes.data, w, h, max(1, int(strength)), ctypes.byref(cfg), int(src.itemsize))
    else:
        rc = fn(src.ctypes.data, out.ctypes.data, w, h, max(1, int(strength)), int(bool(gray_floor)), int(src.itemsize))
    return out if rc == 0 else None


def _inplace_chroma():
    return _isp_function("mars_isp_chroma_defringe_inplace_v1",
                         (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_FLOAT, _C_PTR))


def denoise_chroma_defringe(
    rgb: np.ndarray,
    *,
    chroma_strength: int = 4,
    gray_floor: bool = True,
    gray_y_lo: float = 12.0,
    gray_y_span: float = 36.0,
    defringe_strength: float = 0.85,
    contrast_lo: float = 0.12,
    contrast_hi: float = 0.30,
    bright_lo: float = 0.35,
    bright_span: float = 0.20,
    sobel_gain: float = 4.0,
    luma_shift: float = 0.704,
    max_frac: float = 0.12,
    out: np.ndarray | None = None,
    inplace: bool = False,
) -> np.ndarray | None:
    """Fuse chroma and fringe filtering. inplace=True needs private writable RGB8."""
    src = _require_rgb3d(rgb, writeable=inplace)
    if src is None:
        return None
    h, w = src.shape[:2]
    if inplace:
        if out is not None or src.itemsize != 1 or defringe_strength <= 0:
            raise ValueError("In-place filtering requires RGB8, positive defringe strength and no out")
        fn = _inplace_chroma()
        out = src
    else:
        out = _alloc_out_buf(out, src.shape, src.dtype, src)
        fn = _isp_function(
            "mars_isp_chroma_defringe_v1",
            (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_FLOAT, _C_PTR, _C_SIZE),
        )
    if fn is None:
        return None
    nr_cfg = _ChromaDenoiseConfig(int(bool(gray_floor)), float(gray_y_lo), float(gray_y_span))
    df_cfg = _DefringeConfig(
        float(contrast_lo), float(contrast_hi), float(bright_lo),
        float(bright_span), float(sobel_gain), float(luma_shift), float(max_frac),
    )
    args = (out.ctypes.data, w, h, max(1, int(chroma_strength)), ctypes.byref(nr_cfg),
            float(defringe_strength), ctypes.byref(df_cfg))
    rc = fn(*args) if inplace else fn(src.ctypes.data, *args, int(src.itemsize))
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
def _srgb_lut_cached(n: int, g_key: float, sh_key: float, out16: bool, native_buffer: bool | None) -> np.ndarray:
    buffers = default_storage(native_buffer)

    dtype = buffers.uint16 if out16 else buffers.uint8
    native = _isp_function("mars_isp_srgb_lut_v1", (_C_PTR, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if native is None:
        raise RuntimeError("mars_isp_srgb_lut_v1 unavailable")
    out = buffers.empty(n, dtype=dtype)
    if native(out.ctypes.data, n, g_key, sh_key, out.itemsize) != 0:
        raise RuntimeError("mars_isp_srgb_lut_v1 failed")
    return out


def srgb_lut(white_level: float = 255.0, *, gamma: float = 1.0, shoulder: float = 0.0, out16: bool = False, native_buffer: bool | None = None) -> np.ndarray:
    """Build (and cache) an sRGB tone LUT with optional extra shadow gamma and Reinhard shoulder."""
    n = max(int(round(float(white_level))), 1) + 1
    g = round(float(gamma), 4)
    sh = round(max(0.0, float(shoulder)), 4)
    return _srgb_lut_cached(n, g, sh, bool(out16), native_buffer)


@lru_cache(maxsize=32)
def _srgb_curve(gamma: float, shoulder: float = 0.0):
    return srgb_lut(255.0, gamma=gamma, shoulder=shoulder, out16=False)


def preview_tables(gains: Any, *, lift: float = 1.0, gamma: float = 1.0, curve: np.ndarray | None = None,
                   as_image: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build the RGB white-balance table and the uint8 tone table for a preview."""
    np = default_storage(as_image)
    if not hasattr(np, "asarray"):
        factors = tuple(ctypes.c_float(v).value for v in gains)
        if len(factors) != 3 or not all(math.isfinite(v) and v >= 0 for v in factors):
            raise ValueError("Expected three finite nonnegative RGB gains")
        if not math.isfinite(lift) or lift < 0 or not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("Expected finite nonnegative lift and positive gamma")
        if curve is None:
            curve = srgb_lut(gamma=gamma, native_buffer=True)
        if curve.shape != (256,) or curve.dtype.name != "uint8":
            raise ValueError("Expected a 256-entry uint8 tone curve")
        wb, tone = Image(1, 256, 3), _Buffer((256,), "uint8")
        lift = ctypes.c_float(lift).value
        def entry(value):
            return round(min(255., ctypes.c_float(value).value))
        for i in range(256):
            for c, gain in enumerate(factors):
                wb[i, 0, c] = entry(i * gain)
            tone[i] = curve[entry(i * lift)]
        return wb, tone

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
    wb, tone = preview_tables(gains, lift=lift, gamma=gamma, curve=curve, as_image=isinstance(src, Image))
    return try_apply(cv, src, dst, matrix, wb, tone, log=log)


def _inplace_flip():
    return _isp_function("mars_isp_flip_rgb_inplace_v1",
                         (_C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_SIZE))


def _flip_owned(frame, horizontal, vertical):
    """Only for pipeline-owned output. Never copy or mutate a borrowed hook result."""
    fn = _inplace_flip()
    if fn is None or _require_rgb3d(frame, writeable=True) is None:
        raise ValueError("In-place flip requires writable contiguous RGB8 or RGB16")
    h, w = frame.shape[:2]
    if fn(frame.ctypes.data, w, h, int(bool(horizontal)), int(bool(vertical)), frame.itemsize):
        raise ValueError("Invalid in-place flip dimensions")
    return frame


def flip_rgb(frame: np.ndarray, *, hflip: bool = False, vflip: bool = False, out: np.ndarray | None = None) -> np.ndarray | None:
    """Flip a contiguous RGB8/RGB16 frame in Rust, returning a new array (or ``out``) or None if unavailable."""
    if not hflip and not vflip:
        return frame
    fn = _isp_function("mars_isp_flip_rgb_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_SIZE))
    src = _require_rgb3d(frame)
    if fn is None or src is None:
        return None
    out = _alloc_out_buf(out, src.shape, src.dtype, src)
    h, w = src.shape[:2]
    rc = fn(src.ctypes.data, out.ctypes.data, w, h, int(bool(hflip)), int(bool(vflip)), int(src.itemsize))
    return out if rc == 0 else None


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
    buffers = storage(rgb)

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    mat_arr = buffers.ascontiguousarray(matrix, dtype=buffers.float32)
    if mat_arr.shape != (3, 3):
        return None
    compute_wb = gains is None
    g_arr = buffers.array(gains if gains is not None else (1.0, 1.0, 1.0), dtype=buffers.float32)
    if g_arr.shape != (3,):
        return None
    lift_val = _C_FLOAT(1.0)
    h, w = rgb.shape[:2]
    cfg = _AutoWbConfig(
        float(ring[0]), float(ring[1]), float(chroma_max), float(target_med),
        float(wb_floor), float(wb_ceil), float(gain_min), float(gain_max),
        float(lift_max), float(lift_deadband), float(luma_floor), max(1000, int(target_samples)),
    )

    v_cfg_args = (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_PTR, _C_PTR, _C_PTR)
    v_flat_args = (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR)
    candidates = (
        [("mars_isp_auto_wb_lift_u16_v2", v_cfg_args, buffers.uint16, True),
         ("mars_isp_auto_wb_lift_u16_v1", v_flat_args, buffers.uint16, False)]
        if rgb.dtype == buffers.dtype("uint16") else
        [("mars_isp_auto_wb_lift_u8_v1", v_cfg_args, buffers.uint8, True)]
        if rgb.dtype == buffers.dtype("uint8") else []
    ) + [
        ("mars_isp_auto_wb_lift_v3", v_cfg_args, buffers.float32, True),
        ("mars_isp_auto_wb_lift_v2", v_flat_args, buffers.float32, False),
    ]
    for sym, argtypes, dtype, use_cfg in candidates:
        fn = _isp_function(sym, argtypes)
        if fn is None:
            continue
        src = buffers.require(rgb, dtype=dtype, requirements=["C", "A"])
        mid_args = (ctypes.byref(cfg),) if use_cfg else (float(ring[0]), float(ring[1]), float(chroma_max), float(target_med))
        rc = fn(
            src.ctypes.data, w, h, mat_arr.ctypes.data, int(bool(use_ccm)),
            float(white_level), int(bool(compute_wb)), *mid_args,
            g_arr.ctypes.data, ctypes.byref(lift_val),
        )
        if rc != 0:
            return None
        return (float(g_arr[0]), float(g_arr[1]), float(g_arr[2])), float(lift_val.value)
    return None


def neutralize_clipped(rgb: np.ndarray, white_level: float, gains: Any, *, green_frac: float = 0.98) -> np.ndarray | None:
    """Neutralize sensor-clipped pixels (green >= ``green_frac * white_level``) in-place on uint16/float32 RGB."""
    buffers = storage(rgb)

    buf = _require_rgb3d(rgb, dtypes=("uint16", "float32"), writeable=True)
    if buf is None:
        return None
    g_arr = buffers.ascontiguousarray(gains, dtype=buffers.float32)
    if g_arr.shape != (3,):
        return None
    h, w = buf.shape[:2]
    loaded = _load_versioned_fn((
        (2, "mars_isp_neutralize_clipped_v2", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_FLOAT, _C_SIZE)),
        (1, "mars_isp_neutralize_clipped_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_SIZE)),
    ))
    if loaded is None:
        return None
    ver, fn = loaded
    if ver == 2:
        rc = fn(buf.ctypes.data, w, h, float(white_level), g_arr.ctypes.data, float(green_frac), int(buf.itemsize))
    else:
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


def _prepare_stream_tables(matrix, wb, tone, dst, *, cv=None, apply=None, pkg=None, log=None):
    """Validate stream ISP LUTs/matrix, return cached ``(coeff, tables, tone)`` or ``None``."""
    global _stream_isp_checking, _cached_matrix_key, _cached_coeff, _cached_wb_key, _cached_tables
    if isinstance(dst, Image):
        if cv is not None:
            raise ValueError("OpenCV parity verification requires ndarray buffers")
        matrix = storage(dst).ascontiguousarray(matrix, dtype="float32")
    if (
        matrix.shape != (3, 3) or matrix.dtype.name != "float32"
        or wb.shape not in ((256, 1, 3), (256, 3)) or wb.dtype.name != "uint8"
        or tone.shape != (256,) or tone.dtype.name != "uint8" or not tone.flags.c_contiguous
    ):
        return None

    if isinstance(dst, Image):
        if not isinstance(wb, _Buffer) or not isinstance(tone, _Buffer):
            return None
        coeff = _Buffer((9,), "int16")
        for i, v in enumerate(matrix.buffer.cast("B").cast("f")):
            if not abs(v) < 16:
                return None
            coeff[i] = round(v * 1024)
        tables = _Buffer((768,), "uint8")
        packed = wb.buffer.cast("B")
        for c in range(3):
            tables.buffer[c*256:(c+1)*256] = packed[c::3]
        if storage(dst).shares_memory(dst, tone):
            tone = _Buffer((256,), "uint8", tone.buffer, copy=True)
        return coeff, tables, tone

    import numpy as np

    matrix_bytes = matrix.tobytes()
    wb_bytes = wb.tobytes()
    with _STREAM_ISP_LOCK:
        if _cached_matrix_key == matrix_bytes and _cached_coeff is not None:
            coeff = _cached_coeff
        else:
            if not np.all(np.abs(matrix) < 16):
                return None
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
                return None
            if not cur_valid:
                return None

        if _cached_wb_key == wb_bytes and _cached_tables is not None:
            tables = _cached_tables
        else:
            tables = np.ascontiguousarray(wb.reshape(256, 3).T)
            _cached_wb_key = wb_bytes
            _cached_tables = tables

    if np.shares_memory(dst, tone):
        tone = tone.copy()
    return coeff, tables, tone


def try_apply(cv, src, dst, matrix, wb, tone, *, log=None, hflip: bool = False, vflip: bool = False) -> bool:
    """Apply WB, CCM, tone and optional flip in place or into dst after OpenCV parity verification."""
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
    prepared = _prepare_stream_tables(matrix, wb, tone, dst, cv=cv, apply=apply, pkg=pkg, log=log)
    if prepared is None:
        return False
    coeff, tables, tone = prepared
    return _run_stream_isp(apply, src, dst, coeff, tables, tone, hflip=hflip, vflip=vflip)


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
    fn = _isp_function(
        "mars_isp_bayer8_stream_v1",
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_PTR, _C_PTR, _C_PTR),
    )
    if fn is None or bayer is None or dst is None:
        return False
    pat_id = _bayer_pattern_id(pattern) if not isinstance(pattern, int) else int(pattern)
    if pat_id is None or pat_id < 0 or pat_id > 3:
        return False
    if (
        bayer.ndim != 2 or bayer.dtype.name != "uint8" or not bayer.flags.c_contiguous
        or dst.ndim != 3 or dst.shape != (*bayer.shape, 3)
        or dst.dtype.name != "uint8" or not dst.flags.c_contiguous or not dst.flags.writeable
    ):
        return False
    prepared = _prepare_stream_tables(matrix, wb, tone, dst)
    if prepared is None:
        return False
    coeff, tables, tone = prepared
    h, w = bayer.shape
    return fn(
        bayer.ctypes.data, dst.ctypes.data, w, h, pat_id,
        1 if hflip else 0, 1 if vflip else 0,
        coeff.ctypes.data, tables.ctypes.data, tone.ctypes.data,
    ) == 0


_CONVERT_MODES = {
    "swap_rb": 0,
    "rgb_to_bgr": 0,
    "bgr_to_rgb": 0,
    "rgba_to_bgra": 0,
    "bgra_to_rgba": 0,
    "rgba_to_rgb": 1,
    "rgb_to_rgba": 2,
    "rgb_to_gray": 3,
    "gray_to_rgb": 4,
    "u16_to_u8": 5,
    "u8_to_u16": 6,
}


def convert(src: np.ndarray, mode: str, *, out: np.ndarray | None = None, strict: bool = False) -> np.ndarray | None:
    """Convert pixel format in Rust: ``swap_rb``/``rgb_to_bgr``, ``rgba_to_rgb``, ``rgb_to_rgba``, ``rgb_to_gray``, ``gray_to_rgb``, ``u16_to_u8``, ``u8_to_u16``."""
    buffers = storage(src)

    mode_id = _CONVERT_MODES.get(mode)
    if mode_id is None:
        raise ValueError(f"Unsupported convert mode: {mode!r}")
    fn = _isp_function("mars_isp_convert_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_convert_v1 is unavailable")
        return None
    if src is None or getattr(src, "ndim", 0) not in (2, 3):
        if strict:
            raise ValueError("Expected 2D or 3D NumPy array")
        return None
    sh, sw = src.shape[:2]
    ch = 1 if src.ndim == 2 else src.shape[2]
    src_c = buffers.require(src, requirements=["C", "A"])
    out_dtype = buffers.uint8 if mode_id == 5 else (buffers.uint16 if mode_id == 6 else src_c.dtype)
    dst_ch = 3 if mode_id in (1, 4) else (4 if mode_id == 2 else (1 if mode_id == 3 else ch))
    out_shape = (sh, sw) if (mode_id == 3 or (src.ndim == 2 and dst_ch == 1)) else (sh, sw, dst_ch)
    out_buf = _alloc_out_buf(out, out_shape, out_dtype, src_c)
    rc = fn(src_c.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(src_c.itemsize), mode_id)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_convert_v1 failed with status={rc}")
        return None
    return out_buf


def invert(src: np.ndarray, *, out: np.ndarray | None = None, strict: bool = False) -> np.ndarray | None:
    """Invert a uint8/uint16 image (``max_val - x``) in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_invert_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_invert_v1 is unavailable")
        return None
    if src is None or src.dtype.name not in ("uint8", "uint16") or src.size == 0:
        if strict:
            raise ValueError("Expected non-empty uint8 or uint16 array")
        return None
    src_c = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, src_c.shape, src_c.dtype, src_c)
    rc = fn(src_c.ctypes.data, out_buf.ctypes.data, src_c.size, int(src_c.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_invert_v1 failed with status={rc}")
        return None
    return out_buf


def _hist_op_common(symbol: str, src: np.ndarray, out: np.ndarray | None, argtypes: tuple, extra_args: tuple, *, strict: bool):
    buffers = storage(src)

    fn = _isp_function(symbol, argtypes)
    if fn is None:
        if strict:
            raise NativeUnavailableError(f"{symbol} is unavailable")
        return None
    if src is None or getattr(src, "ndim", 0) not in (2, 3) or src.dtype.name not in ("uint8", "uint16"):
        if strict:
            raise ValueError("Expected 2D or 3D uint8/uint16 array")
        return None
    sh, sw = src.shape[:2]
    ch = 1 if src.ndim == 2 else src.shape[2]
    if ch not in (1, 3, 4):
        if strict:
            raise ValueError(f"Unsupported channel count {ch}")
        return None
    src_c = buffers.require(src, requirements=["C", "A"])
    out_buf = _alloc_out_buf(out, src_c.shape, src_c.dtype, src_c)
    rc = fn(src_c.ctypes.data, out_buf.ctypes.data, sw, sh, ch, int(src_c.itemsize), *extra_args)
    if rc != 0:
        if strict:
            raise RuntimeError(f"{symbol} failed with status={rc}")
        return None
    return out_buf


def autocontrast(
    src: np.ndarray,
    cutoff: float | tuple[float, float] = 0.0,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Stretch per-channel contrast using quantile ``cutoff`` in ``[0.0, 0.49]`` (preserves alpha)."""
    lo, hi = (float(cutoff[0]), float(cutoff[1])) if isinstance(cutoff, (tuple, list)) else (float(cutoff), float(cutoff))
    return _hist_op_common(
        "mars_isp_autocontrast_v1",
        src,
        out,
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT),
        (lo, hi),
        strict=strict,
    )


def equalize(src: np.ndarray, *, out: np.ndarray | None = None, strict: bool = False) -> np.ndarray | None:
    """Equalize per-channel histogram of a uint8/uint16 image (preserves alpha)."""
    return _hist_op_common(
        "mars_isp_equalize_v1",
        src,
        out,
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE),
        (),
        strict=strict,
    )


