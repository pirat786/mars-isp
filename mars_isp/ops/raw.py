"""RAW Bayer, black-level, demosaicing, DPC, and frame-stats operations."""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

from mars_isp._ffi import (
    _C_FLOAT,
    _C_PTR,
    _C_SIZE,
    _check_bayer_out,
    _isp_function,
    _load_stream_isp,
    _require_bayer2d,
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
    keep_u16: bool = False,
    out: np.ndarray | None = None,
) -> tuple[np.ndarray, int] | None:
    """Correct hot/cold and static defect pixels on a 2D Bayer plane, returning (array, n_fixed) or None."""
    import numpy as np

    if plane is None or getattr(plane, "ndim", 0) != 2:
        return None
    use_u16_out = plane.dtype == np.uint16 and (keep_u16 or (out is not None and out.dtype == np.uint16))
    use_u16_in = plane.dtype == np.uint16
    if use_u16_out:
        fn_name = "mars_isp_dpc_u16_v1"
        target_dtype = np.dtype("uint16")
    elif use_u16_in:
        fn_name = "mars_isp_dpc_u16_to_f32_v1"
        target_dtype = np.dtype("float32")
    else:
        fn_name = "mars_isp_dpc_v1"
        target_dtype = np.dtype("float32")
    native = _isp_function(
        fn_name,
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, ctypes.POINTER(_C_SIZE)),
    )
    if native is None and use_u16_out:
        fn_name = "mars_isp_dpc_u16_to_f32_v1"
        target_dtype = np.dtype("float32")
        native = _isp_function(
            fn_name,
            (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, ctypes.POINTER(_C_SIZE)),
        )
    if native is None:
        return None
    src = np.require(plane, dtype=np.uint16 if use_u16_in else np.float32, requirements=["C", "A"])
    h, w = src.shape
    if h == 0 or w == 0:
        return src.copy(), 0
    if (
        out is None
        or out.shape != (h, w)
        or out.dtype != target_dtype
        or not out.flags.c_contiguous
        or not out.flags.writeable
        or np.shares_memory(src, out)
    ):
        dst = np.empty((h, w), dtype=target_dtype)
    else:
        dst = out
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



def frame_stats(
    buf: np.ndarray,
    white_level: float | None = None,
    *,
    clip_frac: float = 0.98,
    step: int = 0,
) -> dict[str, float] | None:
    """Compute single-pass frame stats (min, max, mean, clipped_pct, focus) on 2D/3D uint8/uint16."""
    import numpy as np

    if buf is None or buf.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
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
    fn_v2 = _isp_function("mars_isp_frame_stats_v2", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_PTR))
    if fn_v2 is not None:
        if fn_v2(src.ctypes.data, w, h, ch, int(src.itemsize), wl, float(clip_frac), max(0, int(step)), out) != 0:
            return None
        return {"min": float(out[0]), "max": float(out[1]), "mean": float(out[2]), "clipped_pct": float(out[3]), "focus": float(out[4])}
    fn = _isp_function("mars_isp_frame_stats_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_FLOAT, _C_PTR))
    if fn is None:
        return None
    if fn(src.ctypes.data, w, h, ch, int(src.itemsize), wl, out) != 0:
        return None
    return {"min": float(out[0]), "max": float(out[1]), "mean": float(out[2]), "clipped_pct": float(out[3]), "focus": float(out[4])}



def estimate_cfa_black(
    raw: np.ndarray,
    pattern: str = "RGGB",
    white_level: float = 1023.0,
    *,
    max_dn8: float = 20.0,
    skip_dn8: float = 1.0,
    rim_frac: float = 0.90,
    hi_rim_frac: float = 0.15,
    hi_fb_frac: float = 0.08,
    percentile: float = 0.05,
) -> tuple[float, float, float, float] | None:
    """Estimate 4 CFA channel black levels ``(R, Gr, Gb, B)`` from the dark outer rim (or full frame if ``rim_frac <= 0``)."""
    import numpy as np

    if raw is None or getattr(raw, "ndim", 0) != 2:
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
    fn_v2 = _isp_function(
        "mars_isp_estimate_cfa_black_v2",
        (_C_PTR, _C_SIZE, _C_SIZE, ctypes.c_uint32, ctypes.c_uint32, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR),
    )
    if fn_v2 is not None:
        if fn_v2(
            src_c.ctypes.data, w, h, dtype_code, pat_code,
            float(white_level), float(max_dn8), float(skip_dn8),
            float(rim_frac), float(hi_rim_frac), float(hi_fb_frac), float(percentile), out,
        ) != 0:
            return None
        return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))
    fn = _isp_function(
        "mars_isp_estimate_cfa_black_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, ctypes.c_uint32, ctypes.c_uint32, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR),
    )
    if fn is None:
        return None
    if fn(
        src_c.ctypes.data, w, h, dtype_code, pat_code,
        float(white_level), float(max_dn8), float(skip_dn8), out,
    ) != 0:
        return None
    return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))
