"""Strip and panorama stitching bindings backed by the native mars_isp library."""
from __future__ import annotations

import ctypes
from typing import Literal, Sequence

import numpy as np
import numpy.typing as npt

from mars_isp._ffi import (
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    _C_TEXT,
    NativeUnavailableError,
    _isp_function,
)

_C_SSIZE = ctypes.c_ssize_t
_C_UINT32 = ctypes.c_uint32


class _MarsStitchFrame(ctypes.Structure):
    _fields_ = [
        ("data", _C_PTR),
        ("width", _C_SIZE),
        ("height", _C_SIZE),
        ("stride", _C_SIZE),
        ("format", _C_UINT32),
    ]


class _MarsStitchResult(ctypes.Structure):
    _fields_ = [
        ("data", _C_PTR),
        ("len", _C_SIZE),
        ("width", _C_SIZE),
        ("height", _C_SIZE),
        ("format", _C_UINT32),
        ("status", _C_INT),
    ]


class _MarsStitchAlignment(ctypes.Structure):
    _fields_ = [
        ("dx", _C_SSIZE),
        ("dy", _C_SSIZE),
        ("confidence", _C_FLOAT),
        ("status", _C_INT),
    ]


class _MarsStitchConfig(ctypes.Structure):
    _fields_ = [
        ("curve", _C_INT),
        ("blend_width", _C_SSIZE),
        ("low_band_width", _C_SSIZE),
        ("axis", _C_INT),
        ("gain_match", _C_INT),
        ("gain_mode", _C_INT),
        ("gain_clamp_min", _C_FLOAT),
        ("gain_clamp_max", _C_FLOAT),
    ]


_CURVE_CODES = {
    "cosine": 0,
    "linear": 1,
    "twoband": 2,
    "hard": 3,
    "overwrite": 4,
}
_METRIC_CODES = {
    "sad": 0,
    "zmsad": 1,
    "zero_mean_sad": 1,
    "zncc": 2,
    "ncc": 2,
}


def _require_fn(symbol: str, argtypes: tuple, restype=_C_INT):
    fn = _isp_function(symbol, argtypes, restype)
    if fn is None:
        raise NativeUnavailableError(f"mars_isp native symbol '{symbol}' is unavailable")
    return fn


def _free_result(res: _MarsStitchResult) -> None:
    if res.data:
        fn = _isp_function("mars_isp_stitch_free_v1", (_C_PTR, _C_SIZE), None)
        if fn is not None:
            fn(res.data, res.len)


def _result_to_array(res: _MarsStitchResult) -> npt.NDArray[np.uint8]:
    try:
        if res.status != 0 or not res.data:
            raise ValueError(f"mars_isp stitch failed with status {res.status}")
        ch = int(res.format)
        h = int(res.height)
        w = int(res.width)
        buf = (ctypes.c_uint8 * int(res.len)).from_address(res.data)
        flat = np.ctypeslib.as_array(buf)
        if ch == 1:
            return flat.reshape((h, w)).copy()
        return flat.reshape((h, w, ch)).copy()
    finally:
        _free_result(res)


def _prepare_frames(
    frames: Sequence[npt.NDArray[np.uint8]],
) -> tuple[list[npt.NDArray[np.uint8]], ctypes.Array[_MarsStitchFrame]]:
    if not frames:
        raise ValueError("frames must not be empty")
    kept: list[npt.NDArray[np.uint8]] = []
    c_frames = (_MarsStitchFrame * len(frames))()
    for i, arr in enumerate(frames):
        a = np.ascontiguousarray(arr, dtype=np.uint8)
        if a.ndim == 2:
            h, w = a.shape
            ch = 1
            stride = w
        elif a.ndim == 3 and a.shape[2] in (3, 4):
            h, w, ch = a.shape
            stride = w * ch
        else:
            raise ValueError("expected uint8 numpy array of shape (H, W) or (H, W, 3|4)")
        kept.append(a)
        c_frames[i] = _MarsStitchFrame(
            data=a.ctypes.data,
            width=w,
            height=h,
            stride=stride,
            format=ch,
        )
    return kept, c_frames


def _make_cfg(
    curve: str = "cosine",
    blend_width: int | None = None,
    low_band_width: int | None = None,
    axis: str = "horizontal",
    gain_match: bool = False,
    gain_mode: str = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> _MarsStitchConfig:
    return _MarsStitchConfig(
        curve=_CURVE_CODES.get(curve, 0),
        blend_width=-1 if blend_width is None else int(blend_width),
        low_band_width=-1 if low_band_width is None else int(low_band_width),
        axis=1 if axis == "vertical" else 0,
        gain_match=1 if gain_match else 0,
        gain_mode=1 if gain_mode == "rgb" else 0,
        gain_clamp_min=float(gain_clamp[0]),
        gain_clamp_max=float(gain_clamp[1]),
    )


def stitch_fixed(
    frames: Sequence[npt.NDArray[np.uint8]],
    dx: int,
    dy: int = 0,
    curve: Literal["cosine", "linear", "twoband", "hard", "overwrite"] = "cosine",
    blend_width: int | None = None,
    gain_match: bool = False,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    low_band_width: int | None = None,
    gain_mode: Literal["luma", "rgb"] = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> npt.NDArray[np.uint8]:
    """Stitch uint8 NumPy frames using a fixed step ``(dx, dy)``."""
    fn = _require_fn(
        "mars_isp_stitch_fixed_v1",
        (_C_PTR, _C_SIZE, _C_SSIZE, _C_SSIZE, _C_PTR),
        _MarsStitchResult,
    )
    kept, c_frames = _prepare_frames(frames)
    cfg = _make_cfg(curve, blend_width, low_band_width, axis, gain_match, gain_mode, gain_clamp)
    res = fn(c_frames, len(kept), int(dx), int(dy), ctypes.byref(cfg))
    return _result_to_array(res)


def stitch_fixed_to_png(
    frames: Sequence[npt.NDArray[np.uint8]],
    out_path: str,
    dx: int,
    dy: int = 0,
    curve: Literal["cosine", "linear", "twoband", "hard", "overwrite"] = "twoband",
    blend_width: int | None = None,
    gain_match: bool = False,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    low_band_width: int | None = None,
    gain_mode: Literal["luma", "rgb"] = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> tuple[int, int, int]:
    """Stitch uint8 NumPy frames with a fixed step and stream PNG directly to disk."""
    fn = _require_fn(
        "mars_isp_stitch_fixed_to_png_v1",
        (_C_PTR, _C_SIZE, _C_TEXT, _C_SSIZE, _C_SSIZE, _C_PTR, _C_PTR, _C_PTR, _C_PTR),
        _C_INT,
    )
    kept, c_frames = _prepare_frames(frames)
    cfg = _make_cfg(curve, blend_width, low_band_width, axis, gain_match, gain_mode, gain_clamp)
    w, h, ch = _C_SIZE(), _C_SIZE(), _C_SIZE()
    rc = fn(
        c_frames,
        len(kept),
        str(out_path).encode("utf-8"),
        int(dx),
        int(dy),
        ctypes.byref(cfg),
        ctypes.byref(w),
        ctypes.byref(h),
        ctypes.byref(ch),
    )
    if rc != 0:
        raise ValueError(f"mars_isp stitch_fixed_to_png failed with status {rc}")
    return int(w.value), int(h.value), int(ch.value)


def stitch_fixed_to_raw(
    frames: Sequence[npt.NDArray[np.uint8]],
    out_path: str,
    dx: int,
    dy: int = 0,
    curve: Literal["cosine", "linear", "twoband", "hard", "overwrite"] = "twoband",
    blend_width: int | None = None,
    gain_match: bool = False,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    low_band_width: int | None = None,
    gain_mode: Literal["luma", "rgb"] = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> tuple[int, int, int]:
    """Stitch uint8 NumPy frames with a fixed step and stream raw pixels directly to disk."""
    fn = _require_fn(
        "mars_isp_stitch_fixed_to_raw_v1",
        (_C_PTR, _C_SIZE, _C_TEXT, _C_SSIZE, _C_SSIZE, _C_PTR, _C_PTR, _C_PTR, _C_PTR),
        _C_INT,
    )
    kept, c_frames = _prepare_frames(frames)
    cfg = _make_cfg(curve, blend_width, low_band_width, axis, gain_match, gain_mode, gain_clamp)
    w, h, ch = _C_SIZE(), _C_SIZE(), _C_SIZE()
    rc = fn(
        c_frames,
        len(kept),
        str(out_path).encode("utf-8"),
        int(dx),
        int(dy),
        ctypes.byref(cfg),
        ctypes.byref(w),
        ctypes.byref(h),
        ctypes.byref(ch),
    )
    if rc != 0:
        raise ValueError(f"mars_isp stitch_fixed_to_raw failed with status {rc}")
    return int(w.value), int(h.value), int(ch.value)


def align_sad(
    prev: npt.NDArray[np.uint8],
    next: npt.NDArray[np.uint8],
    min_overlap_x: int = 16,
    max_overlap_x: int = 128,
    max_dy: int = 8,
    stride_step: int = 2,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    metric: Literal["sad", "zmsad", "zncc", "ncc"] = "sad",
    roi_margin: float = 0.0,
    coarse_to_fine: bool = True,
) -> tuple[int, int, float]:
    """Estimate relative shift ``(dx, dy, confidence)`` between two uint8 NumPy frames."""
    fn = _require_fn(
        "mars_isp_stitch_align_sad_v1",
        (_MarsStitchFrame, _MarsStitchFrame, _C_SIZE, _C_SIZE, _C_SSIZE, _C_SIZE, _C_INT, _C_INT, _C_FLOAT, _C_INT),
        _MarsStitchAlignment,
    )
    kept, c_frames = _prepare_frames([prev, next])
    res = fn(
        c_frames[0],
        c_frames[1],
        int(min_overlap_x),
        int(max_overlap_x),
        int(max_dy),
        int(stride_step),
        1 if axis == "vertical" else 0,
        _METRIC_CODES.get(metric, 0),
        float(roi_margin),
        1 if coarse_to_fine else 0,
    )
    if res.status != 0:
        raise ValueError(f"mars_isp align_sad failed with status {res.status}")
    return int(res.dx), int(res.dy), float(res.confidence)


def stitch_sad_with_report(
    frames: Sequence[npt.NDArray[np.uint8]],
    min_overlap_x: int = 16,
    max_overlap_x: int = 128,
    max_dy: int = 8,
    stride_step: int = 2,
    curve: Literal["cosine", "linear", "twoband", "hard", "overwrite"] = "cosine",
    blend_width: int | None = None,
    gain_match: bool = False,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    low_band_width: int | None = None,
    gain_mode: Literal["luma", "rgb"] = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
    metric: Literal["sad", "zmsad", "zncc", "ncc"] = "sad",
    roi_margin: float = 0.0,
    coarse_to_fine: bool = True,
    min_confidence: float = 0.0,
) -> tuple[npt.NDArray[np.uint8], list[tuple[int, int, float]]]:
    """Automatically align and stitch frames, returning ``(stitched_image, [(dx, dy, confidence), ...])``."""
    fn = _require_fn(
        "mars_isp_stitch_sad_v1",
        (
            _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_SSIZE, _C_SIZE,
            _C_INT, _C_FLOAT, _C_INT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE,
        ),
        _MarsStitchResult,
    )
    kept, c_frames = _prepare_frames(frames)
    cfg = _make_cfg(curve, blend_width, low_band_width, axis, gain_match, gain_mode, gain_clamp)
    n_align = max(0, len(kept) - 1)
    c_aligns = (_MarsStitchAlignment * max(1, n_align))()
    res = fn(
        c_frames,
        len(kept),
        int(min_overlap_x),
        int(max_overlap_x),
        int(max_dy),
        int(stride_step),
        _METRIC_CODES.get(metric, 0),
        float(roi_margin),
        1 if coarse_to_fine else 0,
        float(min_confidence),
        ctypes.byref(cfg),
        c_aligns,
        n_align,
    )
    img = _result_to_array(res)
    report = [(int(c_aligns[i].dx), int(c_aligns[i].dy), float(c_aligns[i].confidence)) for i in range(n_align)]
    return img, report


def stitch_sad(
    frames: Sequence[npt.NDArray[np.uint8]],
    min_overlap_x: int = 16,
    max_overlap_x: int = 128,
    max_dy: int = 8,
    stride_step: int = 2,
    curve: Literal["cosine", "linear", "twoband", "hard", "overwrite"] = "cosine",
    blend_width: int | None = None,
    gain_match: bool = False,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    low_band_width: int | None = None,
    gain_mode: Literal["luma", "rgb"] = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
    metric: Literal["sad", "zmsad", "zncc", "ncc"] = "sad",
    roi_margin: float = 0.0,
    coarse_to_fine: bool = True,
    min_confidence: float = 0.0,
) -> npt.NDArray[np.uint8]:
    """Automatically align and stitch uint8 NumPy frames."""
    img, _ = stitch_sad_with_report(
        frames,
        min_overlap_x=min_overlap_x,
        max_overlap_x=max_overlap_x,
        max_dy=max_dy,
        stride_step=stride_step,
        curve=curve,
        blend_width=blend_width,
        gain_match=gain_match,
        axis=axis,
        low_band_width=low_band_width,
        gain_mode=gain_mode,
        gain_clamp=gain_clamp,
        metric=metric,
        roi_margin=roi_margin,
        coarse_to_fine=coarse_to_fine,
        min_confidence=min_confidence,
    )
    return img


def stitch_placed(
    frames: Sequence[npt.NDArray[np.uint8]],
    placements: Sequence[tuple[int, int]],
    curve: Literal["cosine", "linear", "twoband", "hard", "overwrite"] = "hard",
    blend_width: int | None = None,
    low_band_width: int | None = None,
) -> npt.NDArray[np.uint8]:
    """Stitch uint8 NumPy frames at explicit ``(x, y)`` coordinates."""
    if len(frames) != len(placements):
        raise ValueError("frames and placements must have the same length")
    fn = _require_fn(
        "mars_isp_stitch_placed_v1",
        (_C_PTR, _C_PTR, _C_SIZE, _C_PTR),
        _MarsStitchResult,
    )
    kept, c_frames = _prepare_frames(frames)
    coords = (_C_SSIZE * (len(kept) * 2))()
    for i, (x, y) in enumerate(placements):
        coords[i * 2] = int(x)
        coords[i * 2 + 1] = int(y)
    cfg = _make_cfg(curve=curve, blend_width=blend_width, low_band_width=low_band_width)
    res = fn(c_frames, coords, len(kept), ctypes.byref(cfg))
    return _result_to_array(res)


def equalize_seam_ramp(
    strip: npt.NDArray[np.uint8],
    tail: npt.NDArray[np.uint8],
    smooth_radius: int = 120,
    gain_clamp: tuple[float, float] = (0.7, 1.45),
) -> npt.NDArray[np.uint8]:
    """Equalize a vertical radial brightness gradient across ``strip`` to match ``tail``."""
    fn = _require_fn(
        "mars_isp_stitch_equalize_ramp_v1",
        (_MarsStitchFrame, _MarsStitchFrame, _C_SIZE, _C_FLOAT, _C_FLOAT),
        _MarsStitchResult,
    )
    kept, c_frames = _prepare_frames([strip, tail])
    res = fn(c_frames[0], c_frames[1], int(smooth_radius), float(gain_clamp[0]), float(gain_clamp[1]))
    return _result_to_array(res)


def align_vertical_sectors(
    top: npt.NDArray[np.float32],
    bottom: npt.NDArray[np.float32],
    sectors: int,
    start_row: int,
    end_row: int,
) -> tuple[list[float], list[float]]:
    """Compute multi-threaded NCC across ``sectors`` vertical strips for shifts ``start_row..=end_row``."""
    fn = _require_fn(
        "mars_isp_stitch_align_vertical_sectors_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR),
        _C_INT,
    )
    t_arr = np.ascontiguousarray(top, dtype=np.float32)
    b_arr = np.ascontiguousarray(bottom, dtype=np.float32)
    if t_arr.ndim != 2 or b_arr.ndim != 2 or t_arr.shape != b_arr.shape:
        raise ValueError("top and bottom must be 2D float32 arrays of the same shape")
    rows, cols = t_arr.shape
    out_shifts = (_C_FLOAT * sectors)()
    out_nccs = (_C_FLOAT * sectors)()
    rc = fn(t_arr.ctypes.data, rows, cols, b_arr.ctypes.data, sectors, int(start_row), int(end_row), out_shifts, out_nccs)
    if rc != 0:
        raise ValueError(f"mars_isp align_vertical_sectors failed with status {rc}")
    return [float(out_shifts[i]) for i in range(sectors)], [float(out_nccs[i]) for i in range(sectors)]


def align_horizontal_sectors(
    sa: npt.NDArray[np.float32],
    sb: npt.NDArray[np.float32],
    sectors: int,
    limit: int,
) -> tuple[list[float], list[float]]:
    """Compute multi-threaded circular-wrapped NCC across ``sectors`` seam strips for shifts ``-limit..=limit``."""
    fn = _require_fn(
        "mars_isp_stitch_align_horizontal_sectors_v1",
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR),
        _C_INT,
    )
    a_arr = np.ascontiguousarray(sa, dtype=np.float32)
    b_arr = np.ascontiguousarray(sb, dtype=np.float32)
    if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape != b_arr.shape:
        raise ValueError("sa and sb must be 2D float32 arrays of the same shape")
    band, cols = a_arr.shape
    out_dxs = (_C_FLOAT * sectors)()
    out_nccs = (_C_FLOAT * sectors)()
    rc = fn(a_arr.ctypes.data, band, cols, b_arr.ctypes.data, sectors, int(limit), out_dxs, out_nccs)
    if rc != 0:
        raise ValueError(f"mars_isp align_horizontal_sectors failed with status {rc}")
    return [float(out_dxs[i]) for i in range(sectors)], [float(out_nccs[i]) for i in range(sectors)]


def stitch_vertical_seam(
    top: npt.NDArray[np.uint8],
    bottom: npt.NDArray[np.uint8],
    dy: int,
    feather_radius: int = 2,
    gain_match: bool = True,
    gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> npt.NDArray[np.uint8]:
    """Stitch two same-width frames vertically along a minimum-error DP seam."""
    fn = _require_fn(
        "mars_isp_stitch_vertical_seam_v1",
        (_MarsStitchFrame, _MarsStitchFrame, _C_SIZE, _C_SIZE, _C_INT, _C_FLOAT, _C_FLOAT),
        _MarsStitchResult,
    )
    kept, c_frames = _prepare_frames([top, bottom])
    res = fn(
        c_frames[0],
        c_frames[1],
        int(dy),
        int(feather_radius),
        1 if gain_match else 0,
        float(gain_clamp[0]),
        float(gain_clamp[1]),
    )
    return _result_to_array(res)


__all__ = [
    "align_horizontal_sectors",
    "align_sad",
    "align_vertical_sectors",
    "equalize_seam_ramp",
    "stitch_fixed",
    "stitch_fixed_to_png",
    "stitch_fixed_to_raw",
    "stitch_placed",
    "stitch_sad",
    "stitch_sad_with_report",
    "stitch_vertical_seam",
]
