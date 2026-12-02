"""Python bindings for the Mars ISP and Aravis native library."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys
import threading

__all__ = [
    "available", "abi_version", "discover", "NativeBayerStream", "try_apply",
    "demosaic", "unpack_mono10", "bayer_cells", "correct_defect_pixels",
    "hotpix_cfa", "denoise_bayer", "sharpen_y", "lsc_mesh",
    "finish_still_rgb", "srgb_lut", "defringe", "denoise_chroma", "radial_shade", "mask_ring",
    "flip_rgb", "auto_wb_lift", "encode_png", "neutralize_clipped", "IspPipeline",
    "preview_tables", "apply_preview",
    "AravisBackend", "AravisCamera", "AravisError", "encode_jpeg",
]


@lru_cache(maxsize=1)
def _load_native_mars_library():
    if sys.platform == "win32":
        filename = "call_camera_isp.dll"
    elif sys.platform == "darwin":
        filename = "libcall_camera_isp.dylib"
    else:
        filename = "libcall_camera_isp.so"

    override = os.environ.get("MARS_ISP_LIBRARY") or os.environ.get("CALL_CAMERA_ISP_LIBRARY")
    paths = []
    if override:
        paths.append(Path(override).expanduser())
    module_file = globals().get("__file__")
    if module_file:
        pkg_dir = Path(module_file).resolve().parent
        paths.append(pkg_dir / filename)
        paths.append(pkg_dir.parent / "target" / "release" / filename)
    if sys.platform.startswith("linux"):
        paths.append(Path.home() / ".local" / "lib" / filename)
    for path in paths:
        try:
            return ctypes.CDLL(str(path.resolve(strict=True)))
        except OSError:
            continue
    return None


_C_PTR = ctypes.c_void_p
_C_SIZE = ctypes.c_size_t
_C_INT = ctypes.c_int
_C_FLOAT = ctypes.c_float
_C_TEXT = ctypes.c_char_p
_C_INT64 = ctypes.c_int64


@lru_cache(maxsize=None)
def _isp_function(symbol: str, argtypes: tuple, restype=_C_INT):
    fn = getattr(_load_native_mars_library(), symbol, None)
    if fn is not None:
        fn.argtypes = list(argtypes)
        fn.restype = restype
    return fn


def _is_writable_rgb(arr, dtypes=("uint8", "uint16")) -> bool:
    return (
        arr is not None
        and getattr(arr, "ndim", 0) == 3
        and arr.shape[2] == 3
        and arr.dtype.name in dtypes
        and arr.flags.c_contiguous
        and arr.flags.aligned
        and arr.flags.writeable
    )


def _check_bayer_out(raw, out, shape):
    import numpy as np

    if out is not None and (
        out.shape != shape or out.dtype != raw.dtype or not out.flags.c_contiguous
        or not out.flags.aligned or not out.flags.writeable or np.shares_memory(raw, out)
    ):
        raise ValueError("Expected a separate, contiguous and writable RGB output buffer")


def _load_stream_isp():
    return _isp_function("call_camera_isp_apply_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_PTR), None)


def available() -> bool:
    """Return whether the native RGB8 ISP can be loaded."""
    return _load_stream_isp() is not None


_BAYER_PATTERNS = {"RGGB": 0, "BGGR": 1, "GRBG": 2, "GBRG": 3}


def demosaic(raw, pattern: str, *, out=None, method: str = "ea"):
    """Convert 2D uint8 or uint16 Bayer to RGB with the same dtype, or return None if unavailable.

    method: ``"ea"`` (3x3 edge-aware), ``"malvar5x5"`` (5x5 HQ), ``"rcd"``, or ``"ahd"``.
    """
    import numpy as np

    code = _BAYER_PATTERNS.get(pattern.upper())
    if code is None or raw.ndim != 2 or raw.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        raise ValueError("Expected a uint8 or uint16 Bayer plane and an RGGB/BGGR/GRBG/GBRG pattern")
    shape = (*raw.shape, 3)
    _check_bayer_out(raw, out, shape)
    symbol_map = {
        "ea": "mars_isp_demosaic_v1",
        "malvar5x5": "mars_isp_demosaic_malvar_v1",
        "rcd": "mars_isp_demosaic_rcd_v1",
        "ahd": "mars_isp_demosaic_ahd_v1",
    }
    bayer_args = (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE)
    symbol = symbol_map.get(method, "mars_isp_demosaic_v1")
    native = _isp_function(symbol, bayer_args)
    if native is None and symbol != "mars_isp_demosaic_v1":
        native = _isp_function("mars_isp_demosaic_v1", bayer_args)
    if native is None:
        return None
    if out is None:
        out = np.empty(shape, dtype=raw.dtype)
    if not raw.size:
        return out
    raw = np.require(raw, requirements=["C", "A"])
    height, width = raw.shape
    if native(raw.ctypes.data, out.ctypes.data, width, height, code, raw.itemsize) != 0:
        raise ValueError("Invalid Bayer frame dimensions")
    return out


def unpack_mono10(data, width: int, height: int, padding: int = 0):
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


def bayer_cells(raw, pattern: str, cell_step: int = 1, *, out=None):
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
    raw = np.require(raw, requirements=["C", "A"])
    if native(raw.ctypes.data, out.ctypes.data, w, h, code, step, raw.itemsize) != 0:
        raise ValueError("Invalid Bayer frame dimensions")
    return out


def correct_defect_pixels(
    plane,
    white_level: float,
    defect_map=None,
    *,
    abs_thr_10bit: float = 12.0,
    rel_thr: float = 0.30,
):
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


def abi_version() -> int:
    """Return the native ABI version, or 0 if unavailable."""
    fn = _isp_function("mars_isp_abi_version", (), ctypes.c_uint32)
    return int(fn()) if fn is not None else 0


@lru_cache(maxsize=1)
def _load_still_finish_fn():
    fn_v3 = _isp_function(
        "mars_isp_still_finish_v3",
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE),
    )
    if fn_v3 is not None:
        return (3, fn_v3)
    fn_v2 = _isp_function(
        "mars_isp_still_finish_v2",
        (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_SIZE, _C_SIZE),
    )
    if fn_v2 is not None:
        return (2, fn_v2)
    fn_v1 = _isp_function(
        "mars_isp_still_finish_v1",
        (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_INT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_SIZE, _C_SIZE),
    )
    return (1, fn_v1) if fn_v1 is not None else None


def finish_still_rgb(
    rgb, gains, matrix, lift: float, lut=None, white_level: float = 255.0,
    *, use_ccm: bool = True, highlight_threshold: float = 0.70,
    gamma: float = 1.0, shoulder: float = 0.0, shade=None,
):
    """Fused linear WB -> optional radial shade -> CCM (highlight protection) -> lift -> sRGB LUT."""
    import numpy as np

    loaded = _load_still_finish_fn()
    if loaded is None or rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    ver, native = loaded
    if lut is None:
        lut = srgb_lut(white_level, gamma=gamma, shoulder=shoulder)
    lut_arr = np.require(lut, requirements=["C", "A"])
    if lut_arr.ndim != 1 or lut_arr.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    src = np.require(rgb, dtype=np.float32, requirements=["C", "A"])
    gains_arr = np.ascontiguousarray(gains, dtype=np.float32)
    mat_arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if gains_arr.shape != (3,) or mat_arr.shape != (3, 3):
        return None
    h, w = src.shape[:2]
    out = np.empty((h, w, 3), dtype=lut_arr.dtype)
    if ver == 3:
        shade_arr = None
        if shade is not None:
            shade_arr = np.ascontiguousarray(shade, dtype=np.float32)
            if shade_arr.shape != (7,):
                return None
        status = native(
            src.ctypes.data, out.ctypes.data, w, h, gains_arr.ctypes.data, mat_arr.ctypes.data,
            int(bool(use_ccm)), float(lift), float(white_level), float(highlight_threshold),
            shade_arr.ctypes.data if shade_arr is not None else 0,
            lut_arr.ctypes.data, int(lut_arr.size), int(lut_arr.itemsize),
        )
    elif ver == 2:
        if shade is not None:
            radial_shade(src, *shade)
        status = native(
            src.ctypes.data, out.ctypes.data, h * w, gains_arr.ctypes.data, mat_arr.ctypes.data,
            int(bool(use_ccm)), float(lift), float(white_level), float(highlight_threshold),
            lut_arr.ctypes.data, int(lut_arr.size), int(lut_arr.itemsize),
        )
    else:
        if shade is not None:
            radial_shade(src, *shade)
        status = native(
            src.ctypes.data, out.ctypes.data, h * w, gains_arr.ctypes.data, mat_arr.ctypes.data,
            int(bool(use_ccm)), float(lift), float(white_level),
            lut_arr.ctypes.data, int(lut_arr.size), int(lut_arr.itemsize),
        )
    return out if status == 0 else None


def hotpix_cfa(raw, sigma: float = 6.0):
    """Filter hot/cold pixels on uint8/uint16 Bayer CFA in-place."""
    import numpy as np

    fn = _isp_function("mars_isp_hotpix_cfa_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    if fn is None or raw is None or getattr(raw, "ndim", 0) != 2 or raw.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    if not raw.flags.c_contiguous or not raw.flags.aligned or not raw.flags.writeable:
        raw = np.require(raw, requirements=["C", "A", "W"])
    h, w = raw.shape
    return raw if fn(raw.ctypes.data, w, h, float(sigma), int(raw.itemsize)) == 0 else None


def denoise_bayer(raw, strength: float = 1.0, white_level: float = 1023.0):
    """Anscombe variance-stabilized Bayer CFA denoising before demosaic."""
    import numpy as np

    fn = _isp_function("mars_isp_denoise_bayer_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if fn is None or raw is None or getattr(raw, "ndim", 0) != 2 or raw.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    if not raw.flags.c_contiguous or not raw.flags.aligned or not raw.flags.writeable:
        raw = np.require(raw, requirements=["C", "A", "W"])
    h, w = raw.shape
    return raw if fn(raw.ctypes.data, w, h, float(strength), float(white_level), int(raw.itemsize)) == 0 else None


def sharpen_y(rgb, amount: float = 0.25, spike_thresh: float = 6.0):
    """Despeckle luma spikes and sharpen luminance in-place on uint8/uint16 RGB."""
    fn = _isp_function("mars_isp_sharpen_y_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if fn is None or not _is_writable_rgb(rgb):
        return None
    h, w = rgb.shape[:2]
    return rgb if fn(rgb.ctypes.data, w, h, float(amount), float(spike_thresh), int(rgb.itemsize)) == 0 else None


def lsc_mesh(buf, mesh):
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


def defringe(rgb, strength: float = 0.85):
    """Suppress purple fringe in-place on uint8/uint16 RGB, or return None if unavailable."""
    native = _isp_function("mars_isp_defringe_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_SIZE))
    if native is None or not _is_writable_rgb(rgb):
        return None
    h, w = rgb.shape[:2]
    return rgb if native(rgb.ctypes.data, w, h, float(strength), int(rgb.itemsize)) == 0 else None


@lru_cache(maxsize=1)
def _load_denoise_chroma_fn():
    fn2 = _isp_function("mars_isp_denoise_chroma_v2", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_SIZE))
    if fn2 is not None:
        return (2, fn2)
    fn1 = _isp_function("mars_isp_denoise_chroma_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE))
    return (1, fn1) if fn1 is not None else None


def denoise_chroma(rgb, strength: int = 4, *, gray_floor: bool = True):
    """Denoise chroma on uint8/uint16 RGB preserving luminance, or return None if unavailable."""
    import numpy as np

    loaded = _load_denoise_chroma_fn()
    if loaded is None or rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    if rgb.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    ver, native = loaded
    src = np.require(rgb, requirements=["C", "A"])
    h, w = src.shape[:2]
    out = np.empty_like(src)
    if ver == 2:
        rc = native(src.ctypes.data, out.ctypes.data, w, h, max(1, int(strength)), int(bool(gray_floor)), int(src.itemsize))
    else:
        rc = native(src.ctypes.data, out.ctypes.data, w, h, max(1, int(strength)), int(src.itemsize))
    return out if rc == 0 else None


def radial_shade(
    rgb,
    cx: float,
    cy: float,
    edge: float = 0.30,
    start: float = 1300.0,
    slope: float = 170.0,
    ref_r: float = 1895.0,
    boost: float = 5.0,
):
    """Apply radial hyperbolic shading gain in-place on uint8, uint16, or float32 RGB."""
    native = _isp_function(
        "mars_isp_radial_shade_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE),
    )
    if native is None or not _is_writable_rgb(rgb, ("uint8", "uint16", "float32")):
        return None
    h, w = rgb.shape[:2]
    rc = native(
        rgb.ctypes.data, w, h,
        float(cx), float(cy), float(edge), float(start), float(slope), float(ref_r), float(boost),
        int(rgb.itemsize),
    )
    return rgb if rc == 0 else None


def mask_ring(rgb, cx: float, cy: float, core_mask: float = 0.0, rim_mask: float = 0.0):
    """Zero out pixels inside core_mask or outside rim_mask around (cx, cy) in-place."""
    native = _isp_function("mars_isp_mask_ring_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if native is None or not _is_writable_rgb(rgb):
        return None
    h, w = rgb.shape[:2]
    rc = native(
        rgb.ctypes.data, w, h,
        float(cx), float(cy), float(core_mask), float(rim_mask),
        int(rgb.itemsize),
    )
    return rgb if rc == 0 else None


_SRGB_LUT_CACHE: dict[tuple[int, float, float, bool], object] = {}


def srgb_lut(white_level: float = 255.0, *, gamma: float = 1.0, shoulder: float = 0.0, out16: bool = False):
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
    if native is not None:
        out = np.empty(n, dtype=dtype)
        if native(out.ctypes.data, n, g, sh, out.itemsize) == 0:
            _SRGB_LUT_CACHE[key] = out
            return out
    x = np.arange(n, dtype=np.float32) / float(max(n - 1, 1))
    if sh > 0.0:
        x = ((1.0 + sh) * x) / (1.0 + sh * x)
    curve = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0031308), 1.0 / 2.4) - 0.055)
    if abs(g - 1.0) > 1e-4:
        curve = np.power(np.clip(curve, 0.0, 1.0), g)
    scale = 65535.0 if out16 else 255.0
    out = np.clip(np.rint(curve * scale), 0, int(scale)).astype(dtype)
    _SRGB_LUT_CACHE[key] = out
    return out


@lru_cache(maxsize=32)
def _srgb_curve(gamma: float, shoulder: float = 0.0):
    return srgb_lut(255.0, gamma=gamma, shoulder=shoulder, out16=False)


def preview_tables(gains, *, lift: float = 1.0, gamma: float = 1.0, curve=None):
    """Build the RGB white-balance table and the uint8 tone table for a preview."""
    import numpy as np

    gains = np.asarray(gains, dtype=np.float32)
    if gains.shape != (3,) or not np.all(np.isfinite(gains) & (gains >= 0)):
        raise ValueError("Expected three finite nonnegative RGB gains")
    if not np.isfinite(lift) or lift < 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Expected finite nonnegative lift and positive gamma")
    if curve is None:
        curve = _srgb_curve(gamma)
    elif curve.shape != (256,) or curve.dtype != np.uint8:
        raise ValueError("Expected a 256-entry uint8 tone curve")
    x = np.arange(256, dtype=np.float32)
    wb = np.clip(np.rint(x[:, None] * gains), 0, 255).astype(np.uint8).reshape(256, 1, 3)
    tone = curve[np.clip(np.rint(x * float(lift)), 0, 255).astype(np.uint8)]
    return wb, tone


def apply_preview(src, dst, matrix, gains, *, lift=1.0, gamma=1.0, curve=None, cv=None, log=None):
    """Prepare the preview tables and apply the native RGB8 ISP.

    When cv is supplied, apply only after verifying the matrix against OpenCV.
    Without cv, use native Q10 matrix arithmetic. Return False if unavailable
    or when the input is unsupported.
    """
    wb, tone = preview_tables(gains, lift=lift, gamma=gamma, curve=curve)
    return try_apply(cv, src, dst, matrix, wb, tone, log=log)


def discover() -> list[tuple[str, str, str]] | None:
    """Return ID, protocol and serial, or None if discovery must use the Python backend."""
    visitor = ctypes.CFUNCTYPE(None, _C_TEXT, _C_TEXT, _C_TEXT, _C_PTR)
    discover_fn = _isp_function("call_camera_aravis_discover_v1", (visitor, _C_PTR))
    if discover_fn is None:
        return None
    devices = []

    @visitor
    def receive(ident, protocol, serial, _context):
        devices.append(tuple((field or b"").decode("utf-8", errors="replace")
                             for field in (ident, protocol, serial)))

    return devices if discover_fn(receive, None) == 0 else None



_JpegVisitor = ctypes.CFUNCTYPE(None, _C_PTR, _C_SIZE, _C_PTR)


def encode_jpeg(frame, quality=70, *, bgr=False, full_chroma=False):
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


def encode_png(frame, level: int = 1):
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


def flip_rgb(frame, *, hflip: bool = False, vflip: bool = False):
    """Flip a contiguous RGB8/RGB16 frame in Rust, returning a new array or None if unavailable."""
    import numpy as np

    if not hflip and not vflip:
        return frame
    fn = _isp_function("mars_isp_flip_rgb_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_SIZE))
    if fn is None or frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
        return None
    if frame.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
        return None
    src = np.require(frame, requirements=["C", "A"])
    out = np.empty_like(src)
    h, w = src.shape[:2]
    rc = fn(src.ctypes.data, out.ctypes.data, w, h, int(bool(hflip)), int(bool(vflip)), int(src.itemsize))
    return out if rc == 0 else None


def auto_wb_lift(
    rgb,
    matrix,
    white_level: float,
    *,
    use_ccm: bool = True,
    gains=None,
    ring: tuple[float, float] = (0.32, 0.78),
    chroma_max: float = 0.22,
    target_med: float = 0.16,
):
    """Compute gray-world WB gains (if gains is None) and dim-lift gain over the given ring/region.

    Pass ``ring=(0.0, 1.0)`` to sample the entire frame instead of a fisheye ring.
    """
    import numpy as np

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    src = np.require(rgb, dtype=np.float32, requirements=["C", "A"])
    mat_arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if mat_arr.shape != (3, 3):
        return None
    compute_wb = gains is None
    g_arr = np.array(gains if gains is not None else (1.0, 1.0, 1.0), dtype=np.float32)
    if g_arr.shape != (3,):
        return None
    lift_val = _C_FLOAT(1.0)
    h, w = src.shape[:2]

    fn2 = _isp_function(
        "mars_isp_auto_wb_lift_v2",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR),
    )
    if fn2 is not None:
        r_lo, r_hi = float(ring[0]), float(ring[1])
        rc = fn2(
            src.ctypes.data, w, h, mat_arr.ctypes.data, int(bool(use_ccm)),
            float(white_level), int(bool(compute_wb)), r_lo, r_hi, float(chroma_max), float(target_med),
            g_arr.ctypes.data, ctypes.byref(lift_val),
        )
    else:
        fn = _isp_function(
            "mars_isp_auto_wb_lift_v1",
            (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_INT, _C_FLOAT, _C_INT, _C_PTR, _C_PTR),
        )
        if fn is None:
            return None
        rc = fn(
            src.ctypes.data, w, h, mat_arr.ctypes.data, int(bool(use_ccm)),
            float(white_level), int(bool(compute_wb)), g_arr.ctypes.data, ctypes.byref(lift_val),
        )
    if rc != 0:
        return None
    return (float(g_arr[0]), float(g_arr[1]), float(g_arr[2])), float(lift_val.value)


def neutralize_clipped(rgb, white_level: float, gains):
    """Neutralize sensor-clipped pixels (green >= 0.98 * white_level) in-place on uint16/float32 RGB."""
    import numpy as np

    fn = _isp_function("mars_isp_neutralize_clipped_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR, _C_SIZE))
    if fn is None or rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3:
        return None
    if rgb.dtype not in (np.dtype("uint16"), np.dtype("float32")):
        return None
    if not rgb.flags.c_contiguous or not rgb.flags.aligned or not rgb.flags.writeable:
        return None
    g_arr = np.ascontiguousarray(gains, dtype=np.float32)
    if g_arr.shape != (3,):
        return None
    h, w = rgb.shape[:2]
    rc = fn(rgb.ctypes.data, w, h, float(white_level), g_arr.ctypes.data, int(rgb.itemsize))
    return rgb if rc == 0 else None


class AravisError(RuntimeError):
    """A native Aravis operation failed."""


@lru_cache(maxsize=None)
def _aravis_function(operation, types, result=_C_INT):
    name = f"mars_aravis_{operation}_v1"
    function = getattr(_load_native_mars_library(), name, None)
    if function is None:
        raise AravisError(f"Native Aravis operation unavailable: {operation}")
    function.argtypes = types
    function.restype = result
    return function


def _aravis_check(operation, status):
    if status:
        raise AravisError(f"Aravis {operation} failed ({status})")


def _aravis_text(value):
    if "\0" in value:
        raise ValueError("Aravis names and feature values cannot contain NUL")
    return value.encode("utf-8")


class _AravisControls(ctypes.Structure):
    _fields_ = [("exposure_mode", _C_TEXT), ("test_image", _C_TEXT), ("values", ctypes.c_double * 7)]


class _AravisFrameFormat(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 64), ("kind", ctypes.c_uint8),
                ("bits", ctypes.c_uint8), ("packing", ctypes.c_uint8)]


class _FrameInfo(ctypes.Structure):
    _fields_ = [
        ("buffer", _C_PTR), ("data", _C_PTR), ("size", ctypes.c_size_t),
        ("width", _C_INT), ("height", _C_INT), ("padding", _C_INT),
        ("status", _C_INT), ("pixel_format", ctypes.c_uint),
    ]


class AravisFrame:
    """A popped buffer. Copy data before returning it to the stream."""

    def __init__(self, stream, info):
        self._stream = stream
        self._info = info
        self._data = None
        self._native_aravis_pointer = info.buffer

    def get_status(self):
        return self._info.status

    def get_image_width(self):
        return self._info.width

    def get_image_height(self):
        return self._info.height

    def get_image_padding(self):
        return self._info.padding

    def get_data_size(self):
        return self._info.size

    @property
    def pixel_format(self):
        return self._info.pixel_format

    def get_data(self):
        if not self._native_aravis_pointer:
            raise AravisError("Frame is already recycled")
        if self._data is None:
            self._data = ctypes.string_at(self._info.data, self._info.size) if self._info.data else b""
        return self._data

    def close(self):
        pointer, self._native_aravis_pointer = self._native_aravis_pointer, None
        if pointer is not None:
            self._stream._requeue(pointer)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


class AravisStream:
    """Rust-owned queue for one acquisition consumer."""

    def __init__(self, camera, pointer):
        self._camera = camera
        self._native_aravis_pointer = pointer
        self._pop = _aravis_function("pop", (_C_PTR, ctypes.c_uint64, _C_INT, ctypes.POINTER(_FrameInfo)))
        self._push = _aravis_function("requeue", (_C_PTR, _C_PTR), None)
        self._unref = _aravis_function("unref", (_C_PTR,), None)
        self._outstanding = 0

    def _pop_frame(self, timeout_us, latest):
        if not 0 <= timeout_us <= 2**64 - 1:
            raise ValueError("Invalid frame timeout")
        if not self._native_aravis_pointer:
            raise AravisError("Stream is closed")
        info = _FrameInfo()
        status = self._pop(self._native_aravis_pointer, timeout_us, latest, ctypes.byref(info))
        if status == 1:
            return None
        _aravis_check("pop", status)
        self._outstanding += 1
        return AravisFrame(self, info)

    def timeout_pop_buffer(self, timeout_us):
        return self._pop_frame(timeout_us, False)

    def pop_latest_buffer(self, timeout_us):
        return self._pop_frame(timeout_us, True)

    def try_pop_buffer(self):
        return self.timeout_pop_buffer(0)

    def _requeue(self, pointer):
        self._push(self._native_aravis_pointer, pointer)
        self._outstanding -= 1

    def push_buffer(self, buffer):
        if buffer._stream is not self:
            raise ValueError("Cannot queue a frame on another stream")
        buffer.close()

    def close(self):
        if self._outstanding:
            raise AravisError("Recycle outstanding frames before closing the stream")
        pointer, self._native_aravis_pointer = self._native_aravis_pointer, None
        if pointer:
            self._unref(pointer)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        pointer, self._native_aravis_pointer = getattr(self, "_native_aravis_pointer", None), None
        if pointer:
            self._unref(pointer)


class AravisCamera:
    """An Aravis 0.8 camera session using Rust. Serialize calls to each camera."""

    def __init__(self, device_id):
        self._pointer = None
        self._mars_acq = False
        self._unref = _aravis_function("unref", (_C_PTR,), None)
        open_camera = _aravis_function("open", (_C_TEXT, ctypes.POINTER(_C_PTR)))
        pointer = _C_PTR()
        _aravis_check("open", open_camera(_aravis_text(device_id), ctypes.byref(pointer)))
        self._pointer = pointer

    @classmethod
    def new(cls, device_id):
        return cls(device_id)

    def _call(self, operation, types, *values):
        if not self._pointer:
            raise AravisError("Camera is closed")
        function = _aravis_function(operation, (_C_PTR, *types))
        _aravis_check(operation, function(self._pointer, *values))

    def _get(self, feature_type, c_type, feature):
        value = c_type()
        operation = f"get_{feature_type}" if feature_type != "integer_increment" else feature_type
        self._call(operation, (_C_TEXT, ctypes.POINTER(c_type)), _aravis_text(feature), ctypes.byref(value))
        return value.value

    def _set(self, feature_type, c_type, feature, value):
        self._call(f"set_{feature_type}", (_C_TEXT, c_type), _aravis_text(feature), value)

    def get_string(self, feature):
        return (self._get("string", _C_TEXT, feature) or b"").decode("utf-8", errors="replace")

    def set_string(self, feature, value):
        self._set("string", _C_TEXT, feature, _aravis_text(value))

    def get_boolean(self, feature):
        return bool(self._get("boolean", _C_INT, feature))

    def set_boolean(self, feature, value):
        self._set("boolean", _C_INT, feature, bool(value))

    def get_integer(self, feature):
        return self._get("integer", _C_INT64, feature)

    def set_integer(self, feature, value):
        self._set("integer", _C_INT64, feature, value)

    def get_integer_increment(self, feature):
        return self._get("integer_increment", _C_INT64, feature)

    def get_float(self, feature):
        return self._get("float", ctypes.c_double, feature)

    def set_float(self, feature, value):
        self._set("float", ctypes.c_double, feature, value)

    def execute_command(self, feature):
        self._call("execute", (_C_TEXT,), _aravis_text(feature))

    def get_device(self):
        return self

    def get_width(self):
        return self.get_integer("Width")

    def get_height(self):
        return self.get_integer("Height")

    def _dimensions(self, operation, size=2):
        values = (_C_INT * size)()
        self._call(operation, (ctypes.POINTER(_C_INT),), values)
        return tuple(values)

    def get_sensor_size(self):
        return self._dimensions("sensor_size")

    def get_width_bounds(self):
        return self._dimensions("width_bounds")

    def get_height_bounds(self):
        return self._dimensions("height_bounds")

    def get_region(self):
        return self._dimensions("region", 4)

    def set_region(self, x, y, width, height):
        self._call("set_region", (_C_INT,) * 4, x, y, width, height)

    def set_binning(self, x, y):
        self._call("set_binning", (_C_INT, _C_INT), x, y)

    @property
    def supports_native_policy(self):
        library = _load_native_mars_library()
        return all(hasattr(library, f"mars_aravis_{name}_v1") for name in
                   ("apply_controls", "pick_format", "apply_roi"))

    def apply_capture_controls(self, *, exposure_auto=None, shutter=None, gain=None,
                               test_image="off", brightness=None, contrast=None,
                               saturation=None, sharpness=None, ev=None):
        """Apply the Mars exposure, gain and raw-capture controls."""
        mode = _aravis_text(exposure_auto.capitalize()) if exposure_auto is not None else None
        test_image = test_image or "off"
        pattern = "Off" if test_image == "off" else f"TestImage{test_image}"
        values = (shutter, gain, brightness, contrast, saturation, sharpness, ev)
        controls = _AravisControls(mode, _aravis_text(pattern), (ctypes.c_double * 7)(
            *(float(value) if value is not None else float("nan") for value in values)
        ))
        self._call("apply_controls", (ctypes.POINTER(_AravisControls),), ctypes.byref(controls))

    def pick_capture_format(self, prefer_10bit=True):
        """Return (kind, bits, packing, name), or None if no candidate is accepted."""
        if not self._pointer:
            raise AravisError("Camera is closed")
        select = _aravis_function("pick_format", (_C_PTR, _C_INT, ctypes.POINTER(_AravisFrameFormat)))
        selected = _AravisFrameFormat()
        status = select(self._pointer, bool(prefer_10bit), ctypes.byref(selected))
        if status == 1:
            return None
        _aravis_check("pick_format", status)
        return (("rggb", "bggr", "grbg", "gbrg", "rgb8", "bgr8")[selected.kind],
                selected.bits, ("8", "16", "packed10")[selected.packing],
                selected.name.decode("utf-8", errors="replace"))

    def apply_normalized_roi(self, roi):
        """Apply (x0, y0, x1, y1) and return its actual pixel region, or None."""
        if not self._pointer:
            raise AravisError("Camera is closed")
        coords = (ctypes.c_double * 4)(*roi)
        result = (_C_INT * 4)()
        apply = _aravis_function("apply_roi", (_C_PTR, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(_C_INT)))
        status = apply(self._pointer, coords, result)
        if status == 1:
            return None
        _aravis_check("apply_roi", status)
        return tuple(result)

    def configure_software_trigger(self, enabled):
        if not self._pointer:
            raise AravisError("Camera is closed")
        configure = _aravis_function("configure_trigger", (_C_PTR, _C_INT))
        result = configure(self._pointer, bool(enabled))
        if result < 0:
            _aravis_check("configure_trigger", result)
        return bool(result)

    def software_trigger(self):
        self._call("software_trigger", ())

    def start_acquisition(self):
        if not self._mars_acq:
            self._call("start", ())
            self._mars_acq = True

    def stop_acquisition(self):
        if self._mars_acq:
            self._call("stop", ())
            self._mars_acq = False

    def create_capture_stream(self, buffers=8):
        if not 1 <= buffers <= 64:
            raise ValueError("Expected 1 to 64 capture buffers")
        # Validate the release and read API before the native side allocates a queue.
        _aravis_function("pop", (_C_PTR, ctypes.c_uint64, _C_INT, ctypes.POINTER(_FrameInfo)))
        _aravis_function("requeue", (_C_PTR, _C_PTR), None)
        stream = _C_PTR()
        self._call("stream", (ctypes.c_uint, ctypes.POINTER(_C_PTR)), buffers, ctypes.byref(stream))
        return AravisStream(self, stream)

    def close(self):
        if self._pointer:
            try:
                self.stop_acquisition()
            finally:
                pointer, self._pointer = self._pointer, None
                self._unref(pointer)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except AravisError:
            pass


class AravisBackend:
    """Discovery plus camera factory for clients migrating from PyGObject."""

    Camera = AravisCamera

    class BufferStatus:
        SUCCESS = 0

    def __init__(self):
        _aravis_function("open", (_C_TEXT, ctypes.POINTER(_C_PTR)))
        self.update_device_list()

    def update_device_list(self, *, force=False):
        devices = discover()
        if devices is None:
            raise AravisError("Native Aravis discovery unavailable")
        self._devices = devices

    def get_n_devices(self):
        return len(self._devices)

    def get_device_id(self, index):
        return self._devices[index][0]


@lru_cache(maxsize=1)
def _load_bayer_stream_abi():
    setting = os.environ.get("MARS_ISP_BAYER_STREAM", os.environ.get("CALL_CAMERA_RUST_BAYER_STREAM"))
    if setting == "0":
        return None
    library = _load_native_mars_library()
    read = getattr(library, "call_camera_aravis_read_bayer8_v1", None)
    copy = getattr(library, "call_camera_aravis_copy_bayer8_v1", None)
    if read is None or copy is None:
        return None
    p, i = ctypes.c_void_p, ctypes.c_int
    read.argtypes = [p, ctypes.c_uint64, p, i, i, ctypes.POINTER(ctypes.c_uint64)]
    copy.argtypes = [p, p, i, i]
    read.restype = copy.restype = i
    return read, copy


class NativeBayerStream:
    """Read Bayer8 from an existing native AravisStream."""

    def __init__(self, pointer, shape, read, copy, *, stream=None, log=None):
        self.pointer = pointer
        self.shape = shape
        self._read = read
        self._copy = copy
        self._stream = stream
        self._log = log
        self._wait = ctypes.c_uint64()
        self.verified = False
        self.disabled = False

    @classmethod
    def open(cls, stream, width, height, *, log=None):
        """Use the full dimensions of the configured Bayer8 capture region."""
        if not isinstance(stream, AravisStream) or not 0 < min(width, height) <= max(width, height) <= 2**31 - 1:
            return None
        abi = _load_bayer_stream_abi()
        if abi is None:
            return None
        pointer = stream._native_aravis_pointer
        return cls(pointer, (height, width), *abi, stream=stream, log=log) if pointer else None

    def _writable_plane(self, plane):
        return (
            plane.shape == self.shape and plane.dtype.name == "uint8"
            and plane.flags.c_contiguous and plane.flags.writeable
        )

    def verify(self, buffer, reference, scratch):
        """Compare a native read with the copy from the same AravisFrame."""
        import numpy as np

        try:
            height, width = self.shape
            self.verified = (
                isinstance(buffer, AravisFrame)
                and buffer._stream is self._stream
                and bool(buffer._native_aravis_pointer)
                and reference.shape == self.shape
                and self._writable_plane(scratch)
                and not np.shares_memory(reference, scratch)
                and self._copy(buffer._native_aravis_pointer, scratch.ctypes.data, width, height) == 0
                and np.array_equal(reference, scratch)
            )
        except (AttributeError, TypeError, ValueError):
            self.verified = False
        self.disabled = not self.verified
        if self._log is not None:
            self._log("stream: Rust Bayer8 verified" if self.verified else "stream: using Python Bayer reader after parity check")

    def read_into(self, plane, timeout_us: int = 2_000_000):
        """Return a frame status and time spent waiting in milliseconds."""
        if self.disabled or not self.verified or not self._writable_plane(plane):
            return -1, 0.0
        if timeout_us <= 0:
            raise ValueError("Expected positive timeout_us")
        if self._stream is not None and not self._stream._native_aravis_pointer:
            return -1, 0.0
        height, width = self.shape
        result = self._read(self.pointer, timeout_us, plane.ctypes.data, width, height, ctypes.byref(self._wait))
        if result < 0:
            self.disabled = True
            if self._log is not None:
                self._log(f"stream: Rust Bayer8 reader unavailable ({result}), switching to Python")
        return result, self._wait.value / 1e6


_STREAM_ISP_LOCK = threading.Lock()
_stream_isp_key = None
_stream_isp_valid = False
_stream_isp_checking = False
_cached_matrix_key = None
_cached_coeff = None
_cached_wb_key = None
_cached_tables = None


def _run_stream_isp(apply, src, dst, coeff, wb, tone, *, hflip=False, vflip=False):
    if hflip or vflip:
        flipped = _isp_function("mars_isp_apply_flipped_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_INT, _C_INT, _C_PTR, _C_PTR, _C_PTR))
        if flipped is None:
            return False
        h, w = src.shape[:2]
        return flipped(
            src.ctypes.data, dst.ctypes.data, w, h, int(bool(hflip)), int(bool(vflip)),
            coeff.ctypes.data, wb.ctypes.data, tone.ctypes.data,
        ) == 0
    apply(src.ctypes.data, dst.ctypes.data, src.size // 3,
          coeff.ctypes.data, wb.ctypes.data, tone.ctypes.data)
    return True


def _verify_stream_isp(cv, apply, matrix, coeff):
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
    # Include a tiny array to catch OpenCV builds with different scalar tails.
    tail = rgb[0, :15].copy()
    expected = cv.transform(tail.reshape(1, 15, 3), matrix).reshape(-1, 3)
    out = np.empty_like(tail)
    _run_stream_isp(apply, tail, out, coeff, tables, identity)
    return np.array_equal(out, expected)


def _check_stream_isp(cv, apply, key, matrix, coeff, log):
    global _stream_isp_key, _stream_isp_valid, _stream_isp_checking
    valid = False
    try:
        valid = _verify_stream_isp(cv, apply, matrix, coeff)
    except Exception as exc:
        if log is not None:
            log(f"stream: Rust ISP validation failed ({type(exc).__name__})")
    finally:
        with _STREAM_ISP_LOCK:
            _stream_isp_key = key
            _stream_isp_valid = valid
            _stream_isp_checking = False
    if log is not None:
        log("stream: Rust ISP verified" if valid else "stream: using OpenCV ISP after parity check")


def try_apply(cv, src, dst, matrix, wb, tone, *, log=None, hflip: bool = False, vflip: bool = False) -> bool:
    """Apply WB, CCM, tone and optional flip in place or into dst after OpenCV parity verification.

    Input and output are contiguous H×W×3 uint8 arrays. Pass a float32 3×3
    matrix, a uint8 WB table in OpenCV layout (256×1×3 or 256×3), and a
    contiguous uint8 tone table of length 256. False leaves dst untouched.
    """
    global _stream_isp_checking, _cached_matrix_key, _cached_coeff, _cached_wb_key, _cached_tables
    apply = _load_stream_isp()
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
            if _stream_isp_key != key:
                if not _stream_isp_checking:
                    _stream_isp_checking = True
                    threading.Thread(target=_check_stream_isp, name="mars-isp-check", daemon=True,
                                     args=(cv, apply, key, matrix.copy(), coeff, log)).start()
                return False
            if not _stream_isp_valid:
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


try:
    from mars_isp.pipeline import IspPipeline  # noqa: E402
except ImportError:
    IspPipeline = None
