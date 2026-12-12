"""RAW Bayer, black-level, demosaicing, DPC, and frame-stats operations."""
from __future__ import annotations

import ctypes
from operator import index
from typing import TYPE_CHECKING, Any

from mars_isp._buffers import storage, default_storage
from mars_isp.image import Image
from mars_isp._ffi import (
    _require_fn,
    _filter_args,
    _run_strip_filter,
    _C_FLOAT,
    _C_PTR,
    _C_SIZE,
    _alloc_out_buf,
    _bayer_pattern_id,
    _check_bayer_out,
    _isp_function,
    _load_stream_isp,
    _require_bayer2d,
)

if TYPE_CHECKING:
    import numpy as np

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
    buffers = storage(raw)

    code = _bayer_pattern_id(pattern)
    if code is None or raw.ndim != 2 or raw.dtype not in (buffers.dtype("uint8"), buffers.dtype("uint16")):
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
        out = buffers.empty(shape, dtype=raw.dtype)
    if not raw.size:
        return out
    raw_c = buffers.require(raw, requirements=["C", "A"])
    height, width = raw_c.shape
    if native(raw_c.ctypes.data, out.ctypes.data, width, height, code, raw_c.itemsize) != 0:
        raise ValueError("Invalid Bayer frame dimensions")
    return out


_RAW_PACKING = {
    # Native format, bits per sample, required width multiple.
    "mipi10": (10, 10, 4), "mipi12": (12, 12, 2), "mipi14": (14, 14, 4),
    "raw12le": (112, 12, 1), "raw14le": (114, 14, 1),
}


def unpack_raw(data: Any, width: int, height: int, packing: str, *,
               stride: int | None = None, out: Image | np.ndarray | None = None,
               as_image: bool | None = None) -> Image | np.ndarray:
    """Decode packed rows into an H×W native uint16 plane without rescaling.

    mipi10/12/14 use complete groups of 4/2/4 pixels. raw12le and raw14le
    are continuous LSB-first streams starting at a byte boundary on each row.
    stride includes padding in bytes. Padding after the last row is optional.
    A supplied out must be writable, aligned, contiguous and disjoint.
    """
    if not isinstance(packing, str) or packing.lower() not in _RAW_PACKING:
        raise ValueError(f"Expected packing in {tuple(_RAW_PACKING)}")
    code, bits, group = _RAW_PACKING[packing.lower()]
    width, height = index(width), index(height)
    if width <= 0 or height <= 0 or width % group:
        raise ValueError(f"Expected positive dimensions and width divisible by {group}")
    row = (width * bits + 7) // 8
    stride = row if stride is None else index(stride)
    if not row <= stride <= ctypes.c_size_t(-1).value:
        raise ValueError("Invalid byte stride")
    raw = memoryview(data).cast("B")
    needed = (height - 1) * stride + row
    if raw.nbytes < needed:
        raise ValueError(f"Incomplete packed RAW buffer, need {needed} bytes")
    fn = _require_fn("mars_isp_unpack_raw_v1", (_C_PTR, _C_SIZE, _C_PTR, _C_SIZE,
                                              _C_SIZE, _C_SIZE, _C_SIZE, ctypes.c_uint32))
    shape = (height, width)
    if out is None:
        buffers = default_storage(as_image)
        out = buffers.empty(shape, dtype=buffers.uint16)
    elif (not isinstance(out, Image) and not isinstance(out, storage(out).ndarray)):
        raise TypeError("Expected an Image or NumPy output")
    elif (out.shape != shape or str(out.dtype) != "uint16"
          or not out.flags.writeable or not out.flags.c_contiguous or not out.flags.aligned
          or (as_image is not None and isinstance(out, Image) != as_image)):
        raise ValueError("Expected a writable aligned contiguous uint16 output matching shape and as_image")
    if isinstance(data, bytes):
        ptr = data
    elif raw.readonly:
        ptr = raw[:needed].tobytes()
    else:
        ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(raw))
    if fn(ptr, needed, out.ctypes.data, width * height, width, height, stride, code):
        raise ValueError("Invalid or overlapping packed RAW buffers")
    return out


def unpack_mono10(data: Any, width: int, height: int, padding: int = 0, *, as_image: bool | None = None) -> np.ndarray | None:
    """Decode 4-pixel/5-byte Mars Bayer10 rows to uint16, or return None if unavailable."""
    buffers = default_storage(as_image)

    if width <= 0 or width % 4 or height <= 0 or padding < 0:
        raise ValueError("Expected positive image dimensions, width divisible by four, and nonnegative padding")
    stride = width // 4 * 5 + padding
    raw = memoryview(data).cast("B")
    if raw.nbytes < stride * height:
        raise ValueError("Incomplete packed Bayer10 buffer")
    native = _isp_function("mars_isp_unpack_mono10_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if native is None:
        return None
    out = buffers.empty((height, width), dtype=buffers.uint16)
    if isinstance(data, bytes):
        ptr = data
    elif raw.readonly:
        ptr = raw.tobytes()
    else:
        ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(raw))
    if native(ptr, out.ctypes.data, width, height, stride) != 0:
        raise ValueError("Invalid packed Bayer10 buffer")
    return out


def bayer_cells(raw: np.ndarray, pattern: str, cell_step: int = 1, *, out: np.ndarray | None = None) -> np.ndarray | None:
    """Downsample 2x2 Bayer cells to RGB with step ``cell_step``, or return None if unavailable."""
    buffers = storage(raw)

    code = _bayer_pattern_id(pattern)
    if code is None or raw.ndim != 2 or raw.dtype not in (buffers.dtype("uint8"), buffers.dtype("uint16")):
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
        out = buffers.empty(shape, dtype=raw.dtype)
    raw_c = buffers.require(raw, requirements=["C", "A"])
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
    keep_u8: bool = False,
    out: np.ndarray | None = None,
) -> tuple[np.ndarray, int] | None:
    """Correct defects and return (array, n_fixed) or None.

    keep_u8 requests a byte result for Bayer8. Older native builds fall back to float32.
    """
    buffers = storage(plane)

    if plane is None or getattr(plane, "ndim", 0) != 2:
        return None
    use_u16_out = plane.dtype == buffers.uint16 and (keep_u16 or (out is not None and out.dtype == buffers.uint16))
    use_u16_in = plane.dtype == buffers.uint16
    use_u8 = keep_u8 and plane.dtype == buffers.uint8
    if use_u8:
        fn_name = "mars_isp_dpc_u8_v1"
        target_dtype = buffers.dtype("uint8")
    elif use_u16_out:
        fn_name = "mars_isp_dpc_u16_v1"
        target_dtype = buffers.dtype("uint16")
    elif use_u16_in:
        fn_name = "mars_isp_dpc_u16_to_f32_v1"
        target_dtype = buffers.dtype("float32")
    else:
        fn_name = "mars_isp_dpc_v1"
        target_dtype = buffers.dtype("float32")
    native = _isp_function(
        fn_name,
        (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, ctypes.POINTER(_C_SIZE)),
    )
    if native is None and (use_u16_out or use_u8):
        fn_name = "mars_isp_dpc_u16_to_f32_v1" if use_u16_out else "mars_isp_dpc_v1"
        use_u8 = False
        target_dtype = buffers.dtype("float32")
        native = _isp_function(
            fn_name,
            (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, ctypes.POINTER(_C_SIZE)),
        )
    if native is None:
        return None
    source_dtype = buffers.uint8 if use_u8 else (buffers.uint16 if use_u16_in else buffers.float32)
    src = buffers.require(plane, dtype=source_dtype, requirements=["C", "A"])
    h, w = src.shape
    if h == 0 or w == 0:
        return src.copy(), 0
    dst = _alloc_out_buf(out, (h, w), target_dtype, src)
    dys_ptr = dxs_ptr = None
    dcount = 0
    if defect_map is not None:
        ys, xs = defect_map
        dys = buffers.ascontiguousarray(ys, dtype=buffers.int32)
        dxs = buffers.ascontiguousarray(xs, dtype=buffers.int32)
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


def denoise_bayer(raw: np.ndarray, strength: float = 1.0, white_level: float = 1023.0, *,
                  radius: int = 2, tile_size: int = 0, memory_limit_mb: int = 0) -> np.ndarray | None:
    """In-place Anscombe denoising. Radius counts same-phase samples, tile_size counts raw rows."""
    strip = _filter_args(radius, 8, tile_size, memory_limit_mb)
    extra = (radius, *strip) if radius != 2 or any(strip) else ()
    return _run_strip_filter("mars_isp_denoise_bayer", _require_bayer2d(raw, writeable=True),
                             (float(strength), float(white_level)), extra)


def lsc_mesh(buf: np.ndarray, mesh: Any) -> np.ndarray | None:
    """Apply 2D per-channel LSC gain mesh [mesh_h, mesh_w, 3|4] in-place on Bayer or RGB."""
    buffers = storage(buf)

    fn = _isp_function("mars_isp_lsc_mesh_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None or buf is None or mesh is None or not buf.flags.c_contiguous or not buf.flags.aligned or not buf.flags.writeable:
        return None
    m = buffers.ascontiguousarray(mesh, dtype=buffers.float32)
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



def calibrate_raw(
    raw: Image | np.ndarray,
    *,
    dark: Image | np.ndarray | None = None,
    flat: Image | np.ndarray | None = None,
    pattern: str = "RGGB",
    white_level: int | None = None,
    equalize_green: bool = False,
    max_gain: float = 4.0,
    out: Image | np.ndarray | None = None,
) -> Image | np.ndarray:
    """Subtract a master dark and normalize a master flat per Bayer phase.

    The references contain uncorrected sensor values at the same pixel positions.
    Zero or saturated flat sites get dark correction only. At least one valid
    sample per phase is required with a flat. Output retains the input dtype.
    """
    src = _require_bayer2d(raw)
    code = _bayer_pattern_id(pattern)
    if src is None or not src.size or code is None or (dark is None and flat is None):
        raise ValueError("Expected uint8/uint16 Bayer data, a pattern and a dark or flat reference")
    full = 255 if src.itemsize == 1 else 65535
    white = full if white_level is None else index(white_level)
    if not 1 <= white <= full or type(equalize_green) is not bool or (equalize_green and flat is None):
        raise ValueError("Invalid white level or green equalization without a flat")
    buffers = storage(src)
    if out is not None:
        if (out.shape != src.shape or out.dtype != src.dtype or not out.flags.writeable
                or not out.flags.c_contiguous or not out.flags.aligned
                or isinstance(out, Image) != isinstance(src, Image)):
            raise ValueError("Expected a writable contiguous output of the same type and shape")
        for plane in (raw, dark, flat):
            if plane is not None and buffers.shares_memory(plane, out):
                raise ValueError("Calibration output must not overlap input planes")

    def master(plane):
        if plane is None:
            return None
        if plane.shape != src.shape or str(plane.dtype) not in ("uint8", "uint16", "float32"):
            raise ValueError("Expected a matching uint8, uint16 or float32 reference")
        store = storage(plane)
        return store.require(plane, dtype=store.float32, requirements=["C", "A"])

    d, f = master(dark), master(flat)
    fn = _require_fn("mars_isp_calibrate_raw_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE,
                     _C_PTR, _C_PTR, _C_SIZE, ctypes.c_uint32, ctypes.c_double, ctypes.c_int))
    if out is None:
        out = buffers.empty(src.shape, dtype=src.dtype)
    h, w = src.shape
    if fn(src.ctypes.data, out.ctypes.data, w, h, src.itemsize,
          None if d is None else d.ctypes.data, None if f is None else f.ctypes.data,
          code, white, max_gain, int(equalize_green)):
        raise ValueError("Check reference levels, valid flat samples per Bayer phase and max_gain >= 1")
    return out


def recommend_exposure(
    raw: Image | np.ndarray,
    current_us: float,
    *,
    white_level: float | None = None,
    roi: tuple[int, int, int, int] | None = None,
    target: float = 0.35,
    clip_frac: float = 0.98,
    max_clipped: float = 0.01,
    max_step_ev: float = 0.25,
    min_us: float = 1.0,
    max_us: float = 1000000.0,
) -> dict[str, float]:
    """Suggest the next integration time without sending camera commands.

    Meter the mean of a RAW rectangle (x, y, width, height) and count highlights
    over the entire image. Fractions use 0..1. Pass the actual exposure of the
    current frame, in microseconds. The default uint16 white level is 1023.
    """
    src = _require_bayer2d(raw)
    if src is None or not src.size:
        raise ValueError("Expected a nonempty uint8 or uint16 RAW plane")
    height, width = src.shape
    rect = (0, 0, width, height) if roi is None else tuple(map(index, roi))
    if len(rect) != 4 or any(v < 0 or v > max(width, height) for v in rect):
        raise ValueError("Expected an in-frame ROI (x, y, width, height)")
    if white_level is None:
        white_level = 255 if src.itemsize == 1 else 1023
    params = (ctypes.c_double * 8)(current_us, min_us, max_us, white_level, target,
                                   clip_frac, max_clipped, max_step_ev)
    result = (ctypes.c_double * 4)()
    fn = _require_fn("mars_isp_recommend_exposure_v1",
                     (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR, _C_PTR))
    if fn(src.ctypes.data, width, height, src.itemsize, (_C_SIZE * 4)(*rect), params, result):
        raise ValueError("Invalid exposure range, level, fractions, EV step or ROI")
    return dict(zip(("next_us", "delta_ev", "brightness", "clipped_fraction"), result))


def frame_stats(
    buf: np.ndarray,
    white_level: float | None = None,
    *,
    clip_frac: float = 0.98,
    step: int = 0,
) -> dict[str, float] | None:
    """Compute single-pass frame stats (min, max, mean, clipped_pct, focus) on 2D/3D uint8/uint16."""
    buffers = storage(buf)

    if buf is None or buf.dtype not in (buffers.dtype("uint8"), buffers.dtype("uint16")):
        return None
    if buf.ndim == 2:
        h, w = buf.shape
        ch = 1
    elif buf.ndim == 3 and buf.shape[2] in (1, 3):
        h, w, ch = buf.shape
    else:
        return None
    src = buffers.require(buf, requirements=["C", "A"])
    wl = float(white_level) if white_level is not None else (255.0 if src.dtype == buffers.dtype("uint8") else 1023.0)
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
    buffers = storage(raw)

    if raw is None or getattr(raw, "ndim", 0) != 2:
        return None
    pat_code = _bayer_pattern_id(str(pattern))
    if pat_code is None:
        return None
    arr = buffers.ascontiguousarray(raw)
    dtype_map = {buffers.dtype("uint8"): 0, buffers.dtype("uint16"): 1, buffers.dtype("float32"): 2}
    dtype_code = dtype_map.get(arr.dtype)
    if dtype_code is None:
        arr = arr.astype(buffers.float32, copy=False)
        dtype_code = 2
    src_c = buffers.require(arr, requirements=["C", "A"])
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
