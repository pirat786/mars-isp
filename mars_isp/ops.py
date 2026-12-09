"""Native ISP, demosaicing, LUT, and image encoding operations."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import sys
import threading
from typing import TYPE_CHECKING, Any

from mars_isp._ffi import (
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    _JpegVisitor,
    _check_bayer_out,
    _isp_function,
    _load_stream_isp,
    _load_versioned_fn,
    _require_bayer2d,
    _require_rgb3d,
)

if TYPE_CHECKING:
    import numpy as np

_BAYER_PATTERNS = {"RGGB": 0, "BGGR": 1, "GRBG": 2, "GBRG": 3}
_BAYER_ARGS = (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE)
_DEMOSAIC_SYMBOLS = {
    "ea": "mars_isp_demosaic_v1",
    "malvar5x5": "mars_isp_demosaic_malvar_v1",
    "rcd": "mars_isp_demosaic_rcd_v1",
    "ahd": "mars_isp_demosaic_ahd_v1",
}


def available() -> bool:
    """Return whether the native RGB8 ISP can be loaded."""
    return _load_stream_isp() is not None


def abi_version() -> int:
    """Return the native ABI version, or 0 if unavailable."""
    fn = _isp_function("mars_isp_abi_version", (), ctypes.c_uint32)
    return int(fn()) if fn is not None else 0


def black_level(raw: np.ndarray, black_pct: float, white_level: float = 1023.0) -> np.ndarray | None:
    """Subtract percentage black-level pedestal from uint8/uint16 plane in-place."""
    if black_pct <= 0.0:
        return raw
    buf = _require_bayer2d(raw, writeable=True)
    fn = _isp_function("mars_isp_black_level_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if fn is None or buf is None:
        return None
    h, w = buf.shape
    return buf if fn(buf.ctypes.data, w, h, float(black_pct), float(white_level), int(buf.itemsize)) == 0 else None


def demosaic(raw: np.ndarray, pattern: str, *, out: np.ndarray | None = None, method: str = "ea") -> np.ndarray | None:
    """Convert 2D uint8 or uint16 Bayer to RGB with the same dtype, or return None if unavailable.

    method: ``"ea"`` (3x3 edge-aware), ``"malvar5x5"`` (5x5 HQ), ``"rcd"``, or ``"ahd"``.
    """
    import numpy as np

    code = _BAYER_PATTERNS.get(pattern.upper())
    if code is None or raw.ndim != 2 or raw.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        raise ValueError("Expected a uint8 or uint16 Bayer plane and an RGGB/BGGR/GRBG/GBRG pattern")
    shape = (*raw.shape, 3)
    _check_bayer_out(raw, out, shape)
    symbol = _DEMOSAIC_SYMBOLS.get(method, "mars_isp_demosaic_v1")
    native = _isp_function(symbol, _BAYER_ARGS)
    if native is None and symbol != "mars_isp_demosaic_v1":
        native = _isp_function("mars_isp_demosaic_v1", _BAYER_ARGS)
    if native is None:
        return None
    if out is None:
        out = np.empty(shape, dtype=raw.dtype)
    if not raw.size:
        return out
    raw_c = np.require(raw, requirements=["C", "A"])
    height, width = raw_c.shape
    if native(raw_c.ctypes.data, out.ctypes.data, width, height, code, raw_c.itemsize) != 0:
        raise ValueError("Invalid Bayer frame dimensions")
    return out


def unpack_mono10(data: Any, width: int, height: int, padding: int = 0) -> np.ndarray | None:
    """Decode 4-pixel/5-byte Mars Bayer10 rows to uint16, or return None if unavailable."""
    import numpy as np

    if width <= 0 or width % 4 or height <= 0 or padding < 0:
        raise ValueError("Expected positive image dimensions, width divisible by four, and nonnegative padding")
    stride = width // 4 * 5 + padding
    raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size < stride * height:
        raise ValueError("Incomplete packed Bayer10 buffer")
    native = _isp_function("mars_isp_unpack_mono10_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if native is None:
        return None
    out = np.empty((height, width), dtype=np.uint16)
    if native(raw.ctypes.data, out.ctypes.data, width, height, stride) != 0:
        raise ValueError("Invalid packed Bayer10 buffer")
    return out


def bayer_cells(raw: np.ndarray, pattern: str, cell_step: int = 1, *, out: np.ndarray | None = None) -> np.ndarray | None:
    """Downsample 2x2 Bayer cells to RGB with step ``cell_step``, or return None if unavailable."""
    import numpy as np

    code = _BAYER_PATTERNS.get(pattern.upper())
    if code is None or raw.ndim != 2 or raw.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        raise ValueError("Expected a uint8 or uint16 Bayer plane and an RGGB/BGGR/GRBG/GBRG pattern")
    h, w = raw.shape
    even_h, even_w = h & ~1, w & ~1
    if even_h < 2 or even_w < 2:
        raise ValueError("Bayer plane must be at least 2x2")
    step = max(1, int(cell_step or 1))
    out_h = (even_h // 2 + step - 1) // step
    out_w = (even_w // 2 + step - 1) // step
    shape = (out_h, out_w, 3)
    _check_bayer_out(raw, out, shape)
    native = _isp_function("mars_isp_bayer_cells_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE))
    if native is None:
        return None
    if out is None:
        out = np.empty(shape, dtype=raw.dtype)
    raw_c = np.require(raw, requirements=["C", "A"])
    if native(raw_c.ctypes.data, out.ctypes.data, w, h, code, step, raw_c.itemsize) != 0:
        raise ValueError("Invalid Bayer frame dimensions")
    return out


def correct_defect_pixels(
    plane: np.ndarray,
    white_level: float,
    defect_map: tuple[Any, Any] | None = None,
    *,
    abs_thr_10bit: float = 12.0,
    rel_thr: float = 0.30,
) -> tuple[np.ndarray, int] | None:
    """Correct hot/cold and static defect pixels on a 2D Bayer plane, returning (float32, n_fixed) or None."""
    import numpy as np

    native = _isp_function(
        "mars_isp_dpc_v1",
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, ctypes.POINTER(_C_SIZE)),
    )
    if native is None or plane is None or getattr(plane, "ndim", 0) != 2:
        return None
    src = np.require(plane, dtype=np.float32, requirements=["C", "A"])
    h, w = src.shape
    if h == 0 or w == 0:
        return src.copy(), 0
    dst = np.empty((h, w), dtype=np.float32)
    dys_ptr = dxs_ptr = None
    dcount = 0
    if defect_map is not None:
        ys, xs = defect_map
        dys = np.ascontiguousarray(ys, dtype=np.int32)
        dxs = np.ascontiguousarray(xs, dtype=np.int32)
        dcount = min(int(dys.size), int(dxs.size))
        if dcount > 0:
            dys_ptr = dys.ctypes.data
            dxs_ptr = dxs.ctypes.data
    fixed = _C_SIZE(0)
    if native(
        src.ctypes.data, dst.ctypes.data, w, h, float(white_level),
        float(abs_thr_10bit), float(rel_thr), dys_ptr, dxs_ptr, dcount, ctypes.byref(fixed),
    ) != 0:
        return None
    return dst, int(fixed.value)


_STILL_FINISH_SPECS = (
    (3, "mars_isp_still_finish_v3", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE)),
    (2, "mars_isp_still_finish_v2", (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_SIZE, _C_SIZE)),
    (1, "mars_isp_still_finish_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_SIZE, _C_SIZE)),
)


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


def hotpix_cfa(raw: np.ndarray, sigma: float = 6.0) -> np.ndarray | None:
    """Filter hot/cold pixels on uint8/uint16 Bayer CFA in-place."""
    fn = _isp_function("mars_isp_hotpix_cfa_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    buf = _require_bayer2d(raw, writeable=True)
    if fn is None or buf is None:
        return None
    h, w = buf.shape
    return buf if fn(buf.ctypes.data, w, h, float(sigma), int(buf.itemsize)) == 0 else None


def denoise_bayer(raw: np.ndarray, strength: float = 1.0, white_level: float = 1023.0) -> np.ndarray | None:
    """Anscombe variance-stabilized Bayer CFA denoising before demosaic."""
    fn = _isp_function("mars_isp_denoise_bayer_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    buf = _require_bayer2d(raw, writeable=True)
    if fn is None or buf is None:
        return None
    h, w = buf.shape
    return buf if fn(buf.ctypes.data, w, h, float(strength), float(white_level), int(buf.itemsize)) == 0 else None


def sharpen_y(rgb: np.ndarray, amount: float = 0.25, spike_thresh: float = 6.0) -> np.ndarray | None:
    """Despeckle luma spikes and sharpen luminance in-place on uint8/uint16 RGB."""
    fn = _isp_function("mars_isp_sharpen_y_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    buf = _require_rgb3d(rgb, writeable=True)
    if fn is None or buf is None:
        return None
    h, w = buf.shape[:2]
    return buf if fn(buf.ctypes.data, w, h, float(amount), float(spike_thresh), int(buf.itemsize)) == 0 else None


def lsc_mesh(buf: np.ndarray, mesh: Any) -> np.ndarray | None:
    """Apply 2D per-channel LSC gain mesh [mesh_h, mesh_w, 3|4] in-place on Bayer or RGB."""
    import numpy as np

    fn = _isp_function("mars_isp_lsc_mesh_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None or buf is None or mesh is None or not buf.flags.c_contiguous or not buf.flags.aligned or not buf.flags.writeable:
        return None
    m = np.ascontiguousarray(mesh, dtype=np.float32)
    if m.ndim != 3 or m.shape[2] not in (3, 4):
        return None
    if buf.ndim == 2 and m.shape[2] == 4:
        h, w = buf.shape
    elif buf.ndim == 3 and buf.shape[2] == 3 and m.shape[2] == 3:
        h, w = buf.shape[:2]
    else:
        return None
    mh, mw, ch = m.shape
    return buf if fn(buf.ctypes.data, w, h, m.ctypes.data, mw, mh, ch, int(buf.itemsize)) == 0 else None


def defringe(rgb: np.ndarray, strength: float = 0.85) -> np.ndarray | None:
    """Suppress purple fringe in-place on uint8/uint16 RGB, or return None if unavailable."""
    native = _isp_function("mars_isp_defringe_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    buf = _require_rgb3d(rgb, writeable=True)
    if native is None or buf is None:
        return None
    h, w = buf.shape[:2]
    return buf if native(buf.ctypes.data, w, h, float(strength), int(buf.itemsize)) == 0 else None


def denoise_chroma(rgb: np.ndarray, strength: int = 4, *, gray_floor: bool = True) -> np.ndarray | None:
    """Denoise chroma on uint8/uint16 RGB preserving luminance, or return None if unavailable."""
    import numpy as np

    native = _isp_function("mars_isp_denoise_chroma_v2", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE))
    src = _require_rgb3d(rgb)
    if native is None or src is None:
        return None
    h, w = src.shape[:2]
    out = np.empty_like(src)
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


_SRGB_LUT_CACHE: dict[tuple[int, float, float, bool], Any] = {}


def srgb_lut(white_level: float = 255.0, *, gamma: float = 1.0, shoulder: float = 0.0, out16: bool = False) -> np.ndarray:
    """Build (and cache) an sRGB tone LUT with optional extra shadow gamma and Reinhard shoulder."""
    import numpy as np

    n = max(int(round(float(white_level))), 1) + 1
    g = float(gamma)
    sh = max(0.0, float(shoulder))
    key = (n, round(g, 4), round(sh, 4), bool(out16))
    cached = _SRGB_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    dtype = np.uint16 if out16 else np.uint8
    native = _isp_function("mars_isp_srgb_lut_v1", (_C_PTR, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if native is None:
        raise RuntimeError("mars_isp_srgb_lut_v1 unavailable")
    out = np.empty(n, dtype=dtype)
    if native(out.ctypes.data, n, g, sh, out.itemsize) != 0:
        raise RuntimeError("mars_isp_srgb_lut_v1 failed")
    _SRGB_LUT_CACHE[key] = out
    return out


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


def encode_jpeg(frame: np.ndarray, quality: int = 70, *, bgr: bool = False, full_chroma: bool = False) -> bytes | None:
    """Encode a contiguous RGB8/BGR8 frame via TurboJPEG, or return None if unavailable."""
    encode = _isp_function("mars_isp_encode_jpeg_v1", (_C_PTR, *([_C_INT] * 5), _JpegVisitor, _C_PTR))
    if encode is None:
        return None
    if (frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype.name != "uint8"
            or not frame.flags.c_contiguous or not 1 <= quality <= 100):
        raise ValueError("Expected contiguous RGB8 or BGR8 and JPEG quality 1 to 100")
    height, width = frame.shape[:2]
    result = None

    @_JpegVisitor
    def receive(data, size, _context):
        nonlocal result
        result = ctypes.string_at(data, size)

    status = encode(frame.ctypes.data, width, height, quality, bgr, full_chroma, receive, None)
    return result if status == 0 else None


def encode_png(frame: np.ndarray, level: int = 1) -> bytes | None:
    """Encode a contiguous RGB8 or RGB16 frame to PNG via native libz, or return None if unavailable."""
    encode = _isp_function("mars_isp_encode_png_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _JpegVisitor, _C_PTR))
    if encode is None or frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
        return None
    if frame.dtype.name not in ("uint8", "uint16") or not frame.flags.c_contiguous:
        return None
    height, width = frame.shape[:2]
    result = None

    @_JpegVisitor
    def receive(data, size, _context):
        nonlocal result
        result = ctypes.string_at(data, size)

    status = encode(frame.ctypes.data, width, height, int(frame.itemsize), int(level), receive, None)
    return result if status == 0 else None


def encode_png16_gray(raw: np.ndarray, level: int = 3) -> bytes | None:
    """Encode a contiguous 2D uint16 Bayer/grayscale frame to 16-bit PNG in Rust."""
    import numpy as np

    encode = _isp_function("mars_isp_encode_png16_gray_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_INT, _JpegVisitor, _C_PTR))
    if encode is None or raw is None or getattr(raw, "ndim", 0) != 2 or raw.dtype != np.uint16:
        return None
    buf = np.ascontiguousarray(raw)
    height, width = buf.shape
    result = None

    @_JpegVisitor
    def receive(data, size, _context):
        nonlocal result
        result = ctypes.string_at(data, size)

    status = encode(buf.ctypes.data, width, height, int(level), receive, None)
    return result if status == 0 else None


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
    result = None
    adler_out = ctypes.c_uint32(0)

    @_JpegVisitor
    def receive(data, size, _context):
        nonlocal result
        result = ctypes.string_at(data, size)

    status = fn(buf.ctypes.data, width, height, int(level), int(adler_in) & 0xFFFFFFFF, ctypes.byref(adler_out), receive, None)
    if status != 0 or result is None:
        return None
    return result, int(adler_out.value)


def flip_rgb(frame: np.ndarray, *, hflip: bool = False, vflip: bool = False) -> np.ndarray | None:
    """Flip a contiguous RGB8/RGB16 frame in Rust, returning a new array or None if unavailable."""
    import numpy as np

    if not hflip and not vflip:
        return frame
    fn = _isp_function("mars_isp_flip_rgb_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_SIZE))
    src = _require_rgb3d(frame)
    if fn is None or src is None:
        return None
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

    if rgb.dtype == np.dtype("uint16"):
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


def neutralize_clipped(rgb: np.ndarray, white_level: float, gains: Any) -> np.ndarray | None:
    """Neutralize sensor-clipped pixels (green >= 0.98 * white_level) in-place on uint16/float32 RGB."""
    import numpy as np

    fn = _isp_function("mars_isp_neutralize_clipped_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_SIZE))
    buf = _require_rgb3d(rgb, dtypes=("uint16", "float32"), writeable=True)
    if fn is None or buf is None:
        return None
    g_arr = np.ascontiguousarray(gains, dtype=np.float32)
    if g_arr.shape != (3,):
        return None
    h, w = buf.shape[:2]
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


def frame_stats(buf: np.ndarray, white_level: float | None = None) -> dict[str, float] | None:
    """Compute single-pass frame stats (min, max, mean, clipped_pct, focus) on 2D/3D uint8/uint16."""
    import numpy as np

    fn = _isp_function("mars_isp_frame_stats_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR))
    if fn is None or buf is None or buf.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    if buf.ndim == 2:
        h, w = buf.shape
        ch = 1
    elif buf.ndim == 3 and buf.shape[2] in (1, 3):
        h, w, ch = buf.shape
    else:
        return None
    src = np.require(buf, requirements=["C", "A"])
    wl = float(white_level) if white_level is not None else (255.0 if src.dtype == np.dtype("uint8") else 1023.0)
    out = (_C_FLOAT * 5)()
    if fn(src.ctypes.data, w, h, ch, int(src.itemsize), wl, out) != 0:
        return None
    return {"min": float(out[0]), "max": float(out[1]), "mean": float(out[2]), "clipped_pct": float(out[3]), "focus": float(out[4])}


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
) -> np.ndarray | None:
    """Multi-threaded resize ('area' or 'bilinear') supporting (w, h), dsize=(w, h), or fx/fy scale."""
    import numpy as np

    fn = _isp_function("mars_isp_resize_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT))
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
    chosen = (interpolation or mode).lower()
    mode_i = 1 if chosen == "area" else 0
    if fn(src_c.ctypes.data, sw, sh, out.ctypes.data, int(width), int(height), ch, int(src_c.itemsize), mode_i) != 0:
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
) -> np.ndarray | None:
    """Rotate uint8/uint16 1ch or 3ch image around center by angle_deg (CCW)."""
    import numpy as np

    fn = _isp_function(
        "mars_isp_rotate_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_SIZE, ctypes.c_uint16),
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
    dw, dh = dsize if dsize is not None else (sw, sh)
    cx, cy = center if center is not None else ((sw - 1) * 0.5, (sh - 1) * 0.5)
    src_c = np.require(src, requirements=["C", "A"])
    out_shape = (int(dh), int(dw), *tail)
    if out is None or out.shape != out_shape or out.dtype != src_c.dtype or not out.flags.c_contiguous or not out.flags.writeable:
        out = np.empty(out_shape, dtype=src_c.dtype)
    if fn(
        src_c.ctypes.data, sw, sh, out.ctypes.data, int(dw), int(dh),
        float(angle_deg), float(cx), float(cy), float(scale),
        ch, int(src_c.itemsize), int(border_value),
    ) != 0:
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


def estimate_cfa_black(
    raw: np.ndarray,
    pattern: str = "RGGB",
    white_level: float = 1023.0,
    *,
    max_dn8: float = 20.0,
    skip_dn8: float = 1.0,
) -> tuple[float, float, float, float] | None:
    """Estimate 4 CFA channel black levels ``(R, Gr, Gb, B)`` from the dark outer rim."""
    import numpy as np

    fn = _isp_function(
        "mars_isp_estimate_cfa_black_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, ctypes.c_uint32, ctypes.c_uint32, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR),
    )
    if fn is None or raw is None or getattr(raw, "ndim", 0) != 2:
        return None
    pat_code = _BAYER_PATTERNS.get(str(pattern).upper())
    if pat_code is None:
        return None
    arr = np.asarray(raw)
    dtype_map = {np.dtype("uint8"): 0, np.dtype("uint16"): 1, np.dtype("float32"): 2}
    dtype_code = dtype_map.get(arr.dtype)
    if dtype_code is None:
        arr = arr.astype(np.float32, copy=False)
        dtype_code = 2
    src_c = np.require(arr, requirements=["C", "A"])
    h, w = src_c.shape
    out = (ctypes.c_float * 4)()
    if fn(
        src_c.ctypes.data, w, h, dtype_code, pat_code,
        float(white_level), float(max_dn8), float(skip_dn8), out,
    ) != 0:
        return None
    return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))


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
