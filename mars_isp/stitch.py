"""Strip and panorama stitching bindings backed by the native mars_isp library."""
from __future__ import annotations

import ctypes
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Literal, Sequence

from mars_isp.image import Image
from mars_isp._buffers import storage

if TYPE_CHECKING:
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
    _require_fn,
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
    "multiband": 5,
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


def _free_result(res: _MarsStitchResult) -> None:
    if res.data:
        fn = _isp_function("mars_isp_stitch_free_v1", (_C_PTR, _C_SIZE), None)
        if fn is not None:
            fn(res.data, res.len)


def _result_to_array(res: _MarsStitchResult, source) -> npt.NDArray[np.uint8]:
    try:
        if res.status != 0 or not res.data:
            raise ValueError(f"mars_isp stitch failed with status {res.status}")
        ch = int(res.format)
        h = int(res.height)
        w = int(res.width)
        buf = (ctypes.c_uint8 * int(res.len)).from_address(res.data)
        if isinstance(source, Image):
            return Image.from_buffer(buf, w, h, ch, copy=True)
        import numpy as np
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
        if isinstance(arr, Image):
            if arr.dtype != "uint8":
                raise ValueError("Stitching requires uint8 images")
            a = arr
        else:
            import numpy as np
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


_NextFrame = ctypes.CFUNCTYPE(_C_INT, ctypes.POINTER(_MarsStitchFrame), ctypes.POINTER(_C_SIZE))


def stitch_stream(
    frames, out_path, *, length: int, reorder: int = 0, late: Literal["error", "drop"] = "error",
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "cosine",
    blend_width: int | None = None, low_band_width: int | None = None,
    axis: Literal["horizontal", "vertical"] = "horizontal", gain_match: bool = False,
    gain_mode: Literal["luma", "rgb"] = "luma", gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> dict[str, int]:
    """Write (absolute pixel position, image) pairs to RAW or PNG.

    length is the final extent along axis. Sort with up to reorder frames of
    lookahead. Starts must increase from zero without gaps in coverage.
    Late or duplicate starts raise unless late="drop". Publish only at EOF.
    """
    import heapq
    import operator
    import os
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    path = Path(out_path)
    suffix = path.suffix.lower()
    if suffix not in (".png", ".raw"):
        raise ValueError("expected .png or .raw output")
    length, reorder = operator.index(length), operator.index(reorder)
    if not 0 < length <= 0xffffffff or reorder < 0 or late not in ("drop", "error"):
        raise ValueError("invalid length, reorder or late policy")
    if axis not in ("horizontal", "vertical") or curve not in _CURVE_CODES or gain_mode not in ("luma", "rgb"):
        raise ValueError("invalid axis, curve or gain_mode")
    cfg = _make_cfg(curve, blend_width, low_band_width, axis, gain_match, gain_mode, gain_clamp)
    fn = _require_fn("mars_isp_stitch_stream_v1", (_C_TEXT, _C_INT, _C_SIZE, _C_PTR, _NextFrame), _C_INT)

    def ordered():
        pending = []
        for seq, (position, image) in enumerate(frames):
            pos = operator.index(position)
            if pos < 0 or pos >= length:
                raise ValueError("position outside panorama")
            kept, _ = _prepare_frames([image])
            # A camera may reuse its capture buffer on the very next read.
            heapq.heappush(pending, (pos, seq, kept[0].copy() if reorder else kept[0]))
            if len(pending) > reorder:
                yield heapq.heappop(pending)
        while pending:
            yield heapq.heappop(pending)

    source = ordered()
    stats = dict(frames=0, dropped=0)
    last = -1
    current = failure = None

    @_NextFrame
    def pull(frame, offset):
        nonlocal last, current, failure
        try:
            for pos, _, image in source:
                if pos <= last:
                    if late == "error":
                        raise ValueError(f"late or duplicate position {pos} after {last}")
                    stats["dropped"] += 1
                    continue
                current, descriptor = _prepare_frames([image])
                frame[0] = desc = descriptor[0]
                offset[0] = last = pos
                stats.update(width=length if axis == "horizontal" else desc.width,
                             height=length if axis == "vertical" else desc.height, channels=desc.format)
                stats["frames"] += 1
                return 1
            return 0
        except BaseException as exc:
            failure = exc
            return -1

    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        rc = fn(str(staging).encode("utf-8"), suffix == ".png", length, ctypes.byref(cfg), pull)
        if failure is not None:
            raise failure
        if rc == -5:
            raise OSError("could not write panorama")
        if rc == -4:
            raise ValueError("stream must cover the entire length without gaps or overflow")
        if rc:
            raise ValueError(f"invalid stitch stream or inconsistent frame geometry ({rc})")
        os.replace(staging, path)
        return stats
    finally:
        source.close()
        staging.unlink(missing_ok=True)


def stitch_fixed(
    frames: Sequence[npt.NDArray[np.uint8]],
    dx: int,
    dy: int = 0,
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "cosine",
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
    return _result_to_array(res, kept[0])


def _stitch_fixed_to_file(
    symbol: str,
    label: str,
    frames: Sequence[npt.NDArray[np.uint8]],
    out_path: str,
    dx: int,
    dy: int,
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"],
    blend_width: int | None,
    gain_match: bool,
    axis: Literal["horizontal", "vertical"],
    low_band_width: int | None,
    gain_mode: Literal["luma", "rgb"],
    gain_clamp: tuple[float, float],
) -> tuple[int, int, int]:
    fn = _require_fn(
        symbol,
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
        raise ValueError(f"mars_isp {label} failed with status {rc}")
    return int(w.value), int(h.value), int(ch.value)


def stitch_fixed_to_png(
    frames: Sequence[npt.NDArray[np.uint8]],
    out_path: str,
    dx: int,
    dy: int = 0,
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "twoband",
    blend_width: int | None = None,
    gain_match: bool = False,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    low_band_width: int | None = None,
    gain_mode: Literal["luma", "rgb"] = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> tuple[int, int, int]:
    """Stitch uint8 NumPy frames with a fixed step and stream PNG directly to disk."""
    return _stitch_fixed_to_file(
        "mars_isp_stitch_fixed_to_png_v1", "stitch_fixed_to_png",
        frames, out_path, dx, dy, curve, blend_width, gain_match, axis, low_band_width, gain_mode, gain_clamp,
    )


def stitch_fixed_to_raw(
    frames: Sequence[npt.NDArray[np.uint8]],
    out_path: str,
    dx: int,
    dy: int = 0,
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "twoband",
    blend_width: int | None = None,
    gain_match: bool = False,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    low_band_width: int | None = None,
    gain_mode: Literal["luma", "rgb"] = "luma",
    gain_clamp: tuple[float, float] = (0.75, 1.35),
) -> tuple[int, int, int]:
    """Stitch uint8 NumPy frames with a fixed step and stream raw pixels directly to disk."""
    return _stitch_fixed_to_file(
        "mars_isp_stitch_fixed_to_raw_v1", "stitch_fixed_to_raw",
        frames, out_path, dx, dy, curve, blend_width, gain_match, axis, low_band_width, gain_mode, gain_clamp,
    )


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
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "cosine",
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
    img = _result_to_array(res, kept[0])
    report = [(int(c_aligns[i].dx), int(c_aligns[i].dy), float(c_aligns[i].confidence)) for i in range(n_align)]
    return img, report


def stitch_sad(
    frames: Sequence[npt.NDArray[np.uint8]],
    min_overlap_x: int = 16,
    max_overlap_x: int = 128,
    max_dy: int = 8,
    stride_step: int = 2,
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "cosine",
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


class _QualityLimits(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in
                ("min_focus", "min_focus_ratio", "min_mean", "max_mean", "max_clipped_pct", "max_dark_pct",
                 "duplicate_mae")] + [("lookback", _C_SIZE)]


class _FrameQuality(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in
                ("focus", "focus_threshold", "mean", "clipped_pct", "dark_pct", "mae")] + [
                    ("reference", _C_SIZE), ("reasons", _C_UINT32)]


class FrameQualityError(ValueError):
    """Quality-aware stitching failed. report retains all original frame indices."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def frame_quality(frames, *, min_focus=20.0, min_focus_ratio=0.15, min_mean=15.0, max_mean=240.0,
                  max_clipped_pct=10.0, max_dark_pct=60.0, duplicate_mae=0.0, lookback=1):
    """Audit matching uint8 gray/RGB/RGBA frames without modifying the sequence.

    Brightness uses luma excluding the one-pixel border. Focus is full-frame
    Laplacian variance with absolute and series-median cutoffs.
    MAE compares all color samples, excluding alpha, against
    up to lookback previous accepted frames. Set lookback=0 to disable it.
    """
    from operator import index

    if not frames or any(f.dtype.name != "uint8" or f.shape != frames[0].shape for f in frames):
        raise ValueError("Expected a nonempty sequence of matching uint8 frames")
    lookback = index(lookback)
    if lookback < 0:
        raise ValueError("lookback must be nonnegative")
    limits = _QualityLimits(min_focus, min_focus_ratio, min_mean, max_mean, max_clipped_pct, max_dark_pct,
                            duplicate_mae, min(lookback, len(frames)))
    kept, inputs = _prepare_frames(frames)
    out = (_FrameQuality * len(kept))()
    fn = _require_fn("mars_isp_stitch_quality_v1", (_C_PTR, _C_SIZE, _C_PTR, _C_PTR))
    if fn(inputs, len(kept), ctypes.byref(limits), out):
        raise ValueError("Invalid quality thresholds or frames smaller than 3x3")
    flags = ((1, "low_focus"), (2, "overexposed"), (4, "underexposed"), (8, "duplicate"))
    return [dict(source_index=i, accepted=not r.reasons,
                 reasons=[name for bit, name in flags if r.reasons & bit],
                 focus=r.focus, focus_threshold=r.focus_threshold, mean=r.mean, clipped_pct=r.clipped_pct, dark_pct=r.dark_pct,
                 reference=None if r.mae < 0 else r.reference, mae=None if r.mae < 0 else r.mae)
            for i, r in enumerate(out)]


class _PyramidPlacement(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in
                ("x", "y", "dx", "dy", "confidence", "phase_gap")] + [
                    ("method", _C_UINT32), ("levels", _C_UINT32), ("linked", _C_UINT32)]


def align_pyramid(frames, *, axis="horizontal", min_overlap=None, max_drift=8,
                  phase_threshold=0.15, min_confidence=0.55, fallback="zncc",
                  correct_drift=True):
    """Estimate forward frame origins from matching uint8 gray/RGB/RGBA strips.

    Returns a list of dictionaries. x/y are cumulative placements, dx/dy are
    the original pair estimates. linked marks a constraint to frame i-2.
    """
    if not frames or axis not in ("horizontal", "vertical") or fallback not in ("sad", "zncc"):
        raise ValueError("Expected frames, horizontal/vertical axis and sad/zncc fallback")
    if any(f.dtype.name != "uint8" or f.shape != frames[0].shape for f in frames):
        raise ValueError("Expected matching uint8 frames")
    kept, inputs = _prepare_frames(frames)
    h, w = kept[0].shape[:2]
    along, across = (w, h) if axis == "horizontal" else (h, w)
    if min_overlap is None:
        min_overlap = max(8, along // 4)
    if not (8 <= min_overlap <= along and 0 <= max_drift <= across // 2):
        raise ValueError("Invalid minimum overlap or transverse drift bound")
    fn = _require_fn("mars_isp_stitch_pyramid_v1",
                     (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_UINT32, _C_UINT32,
                      ctypes.c_double, ctypes.c_double, _C_UINT32, _C_PTR), _C_INT)
    out = (_PyramidPlacement * len(kept))()
    rc = fn(inputs, len(kept), min_overlap, max_drift, axis == "vertical",
            fallback == "sad", phase_threshold, min_confidence, bool(correct_drift), out)
    if rc > 0:
        raise ValueError(f"No reliable alignment for frame {rc} (zero-based)")
    if rc < 0:
        raise ValueError("Expected at least 16x16 pixels and thresholds in [0, 1]")
    methods = ("origin", "phase", "sad", "zncc")
    return [dict(x=r.x, y=r.y, dx=r.dx, dy=r.dy, confidence=r.confidence,
                 phase_gap=r.phase_gap, method=methods[r.method], levels=r.levels,
                 linked=bool(r.linked)) for r in out]


def stitch_pyramid_with_report(frames, *, axis="horizontal", curve="cosine",
                               blend_width=None, low_band_width=None, correct_rotation=False,
                               quality="off", quality_options=None, min_rotation=0.08, timings=None, **options):
    """Stitch with optional quality modes off, report (keep all), or filter.

    With checks enabled, each input has a report row. Skipped frames have no
    placement keys. A FrameQualityError carries the audit if registration fails.
    """
    if curve not in _CURVE_CODES:
        raise ValueError("Unknown blending curve")
    if not 0 <= min_rotation <= 45:
        raise ValueError("Invalid minimum rotation")
    if timings is not None:
        timings.clear()
        start = perf_counter_ns()
    if quality not in ("off", "report", "filter"):
        raise ValueError("Expected quality='off', 'report' or 'filter'")
    if quality == "off":
        if quality_options is not None:
            raise ValueError("Choose quality='report' or 'filter' to use quality_options")
        return _stitch_pyramid(frames, axis, curve, blend_width, low_band_width,
                               correct_rotation, options, min_rotation, timings)
    audit = frame_quality(frames, **(quality_options or {}))
    if timings is not None:
        timings["quality"] = (perf_counter_ns()-start)/1e6
    selected = []
    report = []
    for row in audit:
        skip = quality == "filter" and not row["accepted"]
        report.append(dict(source_index=row["source_index"], quality=row, skipped=skip))
        if not skip:
            selected.append(row["source_index"])
    if not selected:
        raise FrameQualityError("No frames passed quality checks", report)
    try:
        image, placements = _stitch_pyramid([frames[i] for i in selected], axis, curve,
                                            blend_width, low_band_width, correct_rotation, options, min_rotation, timings)
    except ValueError as exc:
        raise FrameQualityError(f"Stitching failed on selected frames: {exc}", report) from exc
    for i, placement in zip(selected, placements):
        report[i].update(placement)
    return image, report


def _stitch_pyramid(frames, axis, curve, blend_width, low_band_width, correct_rotation, options, min_rotation, timings):
    if timings is not None:
        start = perf_counter_ns()
    if correct_rotation and frames:
        from mars_isp.ops.geo import rotate
        leveled = [frames[0]]
        angles = [0.0]
        # Relax only the seed search. Final alignment uses the requested threshold.
        seed_options = dict(options, min_confidence=0.0, correct_drift=False)
        for i, current in enumerate(frames[1:], 1):
            previous = leveled[-1]
            try:
                seed = align_pyramid([previous, current], axis=axis, **seed_options)[1]
            except ValueError as exc:
                raise ValueError(f"Cannot initialize rotation for frame {i}: {exc}") from exc
            rc, values = _rotation_result(previous, current, round(seed["dx"]), round(seed["dy"]))
            angle = 0.0
            if rc == 0 and abs(values[0]) >= min_rotation:
                candidate = rotate(current, -values[0], strict=True)
                try:
                    check = align_pyramid([previous, candidate], axis=axis, **seed_options)[1]
                except ValueError:
                    check = None
                if check and check["confidence"] > seed["confidence"]:
                    current, angle = candidate, values[0]
            angles.append(angle)
            leveled.append(current)
        frames = leveled
        if timings is not None:
            timings["rotation"] = (perf_counter_ns()-start)/1e6
            start = perf_counter_ns()
    report = align_pyramid(frames, axis=axis, **options)
    if correct_rotation:
        for row, angle in zip(report, angles):
            row["tilt_deg"] = angle
    positions = [(round(r["x"]), round(r["y"])) for r in report]
    if timings is not None:
        timings["alignment"] = (perf_counter_ns()-start)/1e6
        start = perf_counter_ns()
    image = stitch_placed(frames, positions, curve, blend_width, low_band_width, axis=axis)
    if timings is not None:
        timings["blend"] = (perf_counter_ns()-start)/1e6
    return image, report


def stitch_placed(
    frames: Sequence[npt.NDArray[np.uint8]],
    placements: Sequence[tuple[int, int]],
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "hard",
    blend_width: int | None = None,
    low_band_width: int | None = None,
    *, axis: Literal["horizontal", "vertical"] = "horizontal",
) -> npt.NDArray[np.uint8]:
    """Stitch uint8 NumPy frames at explicit ``(x, y)`` coordinates."""
    if axis not in ("horizontal", "vertical"):
        raise ValueError("Invalid stitching axis")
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
    cfg = _make_cfg(axis=axis, curve=curve, blend_width=blend_width, low_band_width=low_band_width)
    res = fn(c_frames, coords, len(kept), ctypes.byref(cfg))
    return _result_to_array(res, kept[0])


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
    return _result_to_array(res, kept[0])


def _align_sectors_common(
    symbol: str,
    label: str,
    a: npt.NDArray[np.float32],
    b: npt.NDArray[np.float32],
    sectors: int,
    argtypes: tuple,
    *args: int,
) -> tuple[list[float], list[float]]:
    buffers = storage(a)
    fn = _require_fn(symbol, argtypes, _C_INT)
    a_arr = buffers.ascontiguousarray(a, dtype=buffers.float32)
    b_arr = buffers.ascontiguousarray(b, dtype=buffers.float32)
    if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape != b_arr.shape:
        raise ValueError("input arrays must be 2D float32 arrays of the same shape")
    rows, cols = a_arr.shape
    out_a = (_C_FLOAT * sectors)()
    out_b = (_C_FLOAT * sectors)()
    rc = fn(a_arr.ctypes.data, rows, cols, b_arr.ctypes.data, sectors, *args, out_a, out_b)
    if rc != 0:
        raise ValueError(f"mars_isp {label} failed with status {rc}")
    return [float(out_a[i]) for i in range(sectors)], [float(out_b[i]) for i in range(sectors)]


def align_vertical_sectors(
    top: npt.NDArray[np.float32],
    bottom: npt.NDArray[np.float32],
    sectors: int,
    start_row: int,
    end_row: int,
) -> tuple[list[float], list[float]]:
    """Compute multi-threaded NCC across ``sectors`` vertical strips for shifts ``start_row..=end_row``."""
    return _align_sectors_common(
        "mars_isp_stitch_align_vertical_sectors_v1", "align_vertical_sectors",
        top, bottom, sectors,
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR),
        int(start_row), int(end_row),
    )


def align_horizontal_sectors(
    sa: npt.NDArray[np.float32],
    sb: npt.NDArray[np.float32],
    sectors: int,
    limit: int,
) -> tuple[list[float], list[float]]:
    """Compute multi-threaded circular-wrapped NCC across ``sectors`` seam strips for shifts ``-limit..=limit``."""
    return _align_sectors_common(
        "mars_isp_stitch_align_horizontal_sectors_v1", "align_horizontal_sectors",
        sa, sb, sectors,
        (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR),
        int(limit),
    )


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
    return _result_to_array(res, kept[0])


def flip_180(arr: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Return a C-contiguous 180-degree rotated copy of a uint8 image array."""
    from mars_isp.ops.geo import rot90
    buffers = storage(arr)

    out = rot90(buffers.ascontiguousarray(arr, dtype=buffers.uint8), 2, strict=True)
    assert out is not None
    return out


def _half_resolution(frame):
    if isinstance(frame, Image):
        from mars_isp.ops import compose_maps, merge_channels, remap, split_channels
        if frame.channels == 4:
            return merge_channels([_half_resolution(ch) for ch in split_channels(frame, strict=True)], strict=True)
        h, w = frame.shape[:2]
        maps = compose_maps((w+1)//2, (h+1)//2, [("matrix", (2,0,0, 0,2,0, 0,0,1))], as_image=True)
        return remap(frame, *maps, interpolation="nearest")
    return storage(frame).ascontiguousarray(frame[::2, ::2])


def align_halves(
    top: npt.NDArray[np.uint8],
    bottom: npt.NDArray[np.uint8],
    *,
    rotate_bottom_180: bool = False,
    min_overlap: int = 40,
    max_overlap: int | None = None,
    max_drift_x: int = 120,
) -> tuple[int, int, float]:
    """Two-stage coarse-to-fine vertical ZMSAD alignment returning ``(dy, dx, confidence)``."""
    from mars_isp.ops.geo import crop
    (top_arr, bot_arr), _ = _prepare_frames([top, bottom])
    if rotate_bottom_180:
        bot_arr = flip_180(bot_arr)

    max_ov = max_overlap if max_overlap is not None else int(min(top_arr.shape[0], bot_arr.shape[0]) * 0.9)
    min_ov = min(int(min_overlap), max(8, max_ov // 2))

    if max(top_arr.shape[0], top_arr.shape[1]) > 900 and max_ov - min_ov > 40:
        t_ds = _half_resolution(top_arr)
        b_ds = _half_resolution(bot_arr)
        dx_2, dy_2, _ = align_sad(
            t_ds,
            b_ds,
            min_overlap_x=max(8, min_ov // 2),
            max_overlap_x=max(16, max_ov // 2),
            max_dy=max(4, int(max_drift_x) // 2),
            stride_step=2,
            axis="vertical",
            metric="zmsad",
            roi_margin=0.1,
        )
        dx_est = int(dx_2) * 2
        ov_est = top_arr.shape[0] - int(dy_2) * 2
        ref_min_ov = max(min_ov, ov_est - 10)
        ref_max_ov = min(max_ov, ov_est + 10)
        if ref_min_ov <= ref_max_ov:
            x0_t = max(0, dx_est)
            x0_b = max(0, -dx_est)
            cw = min(top_arr.shape[1] - x0_t, bot_arr.shape[1] - x0_b)
            if cw >= 64:
                t_win = crop(top_arr, x0_t, 0, cw, top_arr.shape[0], strict=True)
                b_win = crop(bot_arr, x0_b, 0, cw, bot_arr.shape[0], strict=True)
                r_dx, r_dy, r_conf = align_sad(
                    t_win,
                    b_win,
                    min_overlap_x=ref_min_ov,
                    max_overlap_x=ref_max_ov,
                    max_dy=10,
                    stride_step=1,
                    axis="vertical",
                    metric="zmsad",
                    roi_margin=0.1,
                )
                return int(r_dy), int(dx_est + r_dx), float(r_conf)

    dx_out, dy_out, conf = align_sad(
        top_arr,
        bot_arr,
        min_overlap_x=min_ov,
        max_overlap_x=int(max_ov),
        max_dy=int(max_drift_x),
        stride_step=1,
        axis="vertical",
        metric="zmsad",
        roi_margin=0.1,
    )
    return int(dy_out), int(dx_out), float(conf)


def _rotation_result(reference, moving, dx, dy):
    if any(f.dtype.name != "uint8" for f in (reference, moving)):
        raise ValueError("Expected uint8 frames")
    kept, pair = _prepare_frames([reference, moving])
    fn = _require_fn("mars_isp_estimate_rotation_v1",
                     (_MarsStitchFrame, _MarsStitchFrame, _C_SSIZE, _C_SSIZE, _C_PTR))
    values = (ctypes.c_double * 3)()
    rc = fn(pair[0], pair[1], dx, dy, values)
    return rc, values


def estimate_rotation(reference, moving, *, dx=0, dy=0):
    """Estimate small rotation of moving relative to reference in mars.rotate degrees.

    dx, dy locate the origin of the unrotated moving frame on the reference canvas.
    """
    rc, values = _rotation_result(reference, moving, dx, dy)
    if rc == -2:
        raise ValueError("No reliable small rotation in the common region")
    if rc:
        raise ValueError("Expected matching formats and overlap at least 32x64 or 64x32")
    return dict(angle_deg=values[0], phase_gap=values[1], mad_deg=values[2])


def correct_tilt(reference, moving, *, dx=0, dy=0, border_value=0):
    """Undo the measured rotation about the moving frame center, retaining its size."""
    from mars_isp.ops.geo import rotate
    report = estimate_rotation(reference, moving, dx=dx, dy=dy)
    return rotate(moving, -report["angle_deg"], border_value=border_value, strict=True), report


def close_panorama(strip, *, min_overlap, max_overlap, max_drift=4,
                   axis="horizontal", min_confidence=0.65):
    """Close a single unwrapped turn with repeated content at the ends.

    Returns (image, report). Drift is tail displacement relative to the head,
    positive down for horizontal strips and right for vertical strips.
    """
    if strip.dtype.name != "uint8" or axis not in ("horizontal", "vertical"):
        raise ValueError("Expected uint8 strip and horizontal or vertical axis")
    kept, frames = _prepare_frames([strip])
    h, w = kept[0].shape[:2]
    along, across = (w, h) if axis == "horizontal" else (h, w)
    if not (8 <= min_overlap <= max_overlap <= along//2 and 0 <= max_drift <= across//2
            and across >= 8 and 0 <= min_confidence <= 1):
        raise ValueError("Invalid overlap, drift, dimensions or confidence")
    fn = _require_fn("mars_isp_close_panorama_v1",
                     (_MarsStitchFrame, _C_SIZE, _C_SIZE, _C_SIZE, _C_UINT32,
                      ctypes.c_double, _C_PTR), _MarsStitchResult)
    values = (ctypes.c_double * 3)()
    res = fn(frames[0], min_overlap, max_overlap, max_drift, axis == "vertical",
             min_confidence, values)
    if res.status == -2:
        raise ValueError("No unique, reliable cyclic seam")
    report = dict(overlap=int(values[0]), drift=int(values[1]), confidence=values[2])
    return _result_to_array(res, kept[0]), report


def estimate_halves_tilt(top, bottom, dy, dx) -> float:
    """Compatibility path for automatic stitching. Keep the original on weak evidence."""
    rc, values = _rotation_result(top, bottom, dx, dy)
    return 0.0 if rc else values[0]


def stitch_halves_with_report(
    top: npt.NDArray[np.uint8],
    bottom: npt.NDArray[np.uint8],
    *,
    rotate_bottom_180: bool = True,
    offset: tuple[int, int] | None = None,
    min_overlap: int = 150,
    max_overlap: int | None = None,
    max_drift_x: int = 120,
    seam_overlap: int | None = 140,
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "twoband",
    blend_width: int | None = 6,
    low_band_width: int | None = 48,
    gain_match: bool = True,
    gain_mode: Literal["luma", "rgb"] = "rgb",
    crop_margins: bool = True,
    auto_rotate: bool = True,
    use_dp_seam: bool = True,
    feather_radius: int = 2,
) -> tuple[npt.NDArray[np.uint8], dict[str, Any]]:
    """Align and stitch two core halves, returning ``(stitched, report)`` with ``dy, dx, confidence, tilt_deg, method``."""
    from mars_isp.ops.geo import crop
    (top_arr, bot_arr), _ = _prepare_frames([top, bottom])
    if rotate_bottom_180:
        bot_arr = flip_180(bot_arr)

    confidence = 1.0
    tilt_deg = 0.0
    if offset is None:
        dy, dx, base_conf = align_halves(
            top_arr,
            bot_arr,
            rotate_bottom_180=False,
            min_overlap=min_overlap,
            max_overlap=max_overlap,
            max_drift_x=max_drift_x,
        )
        confidence = float(base_conf)
        if auto_rotate:
            tilt = estimate_halves_tilt(top_arr, bot_arr, dy, dx)
            if 0.08 <= abs(tilt) <= 2.5:
                from mars_isp.ops.geo import rotate as _geo_rotate
                rot_bot = _geo_rotate(bot_arr, -tilt)
                if rot_bot is not None:
                    r_dy, r_dx, r_conf = align_halves(
                        top_arr,
                        rot_bot,
                        rotate_bottom_180=False,
                        min_overlap=min_overlap,
                        max_overlap=max_overlap,
                        max_drift_x=max_drift_x,
                    )
                    if r_conf >= base_conf - 0.002:
                        bot_arr, dy, dx = rot_bot, r_dy, r_dx
                        confidence = float(r_conf)
                        tilt_deg = float(tilt)
    else:
        dy, dx = int(offset[0]), int(offset[1])

    if crop_margins:
        x0_top = max(0, dx)
        x0_bot = max(0, -dx)
        common_w = min(top_arr.shape[1] - x0_top, bot_arr.shape[1] - x0_bot)
        if common_w > 0:
            top_arr = crop(top_arr, x0_top, 0, common_w, top_arr.shape[0], strict=True)
            bot_arr = crop(bot_arr, x0_bot, 0, common_w, bot_arr.shape[0], strict=True)
            dx = 0

    actual_overlap = top_arr.shape[0] - dy
    if (
        use_dp_seam
        and dx == 0
        and top_arr.shape[1] == bot_arr.shape[1]
        and actual_overlap >= 8
        and dy + bot_arr.shape[0] > top_arr.shape[0]
    ):
        dp_band = 220
        if actual_overlap > dp_band:
            trim_top = actual_overlap - dp_band
            if trim_top < bot_arr.shape[0] - 16:
                bot_arr = crop(bot_arr, 0, trim_top, bot_arr.shape[1], bot_arr.shape[0]-trim_top, strict=True)
                dy = top_arr.shape[0] - dp_band
        out = stitch_vertical_seam(
            top_arr,
            bot_arr,
            dy=dy,
            feather_radius=feather_radius,
            gain_match=gain_match,
        )
        return out, {
            "dy": int(dy),
            "dx": int(dx),
            "confidence": float(confidence),
            "tilt_deg": float(tilt_deg),
            "method": "dp_seam",
        }

    if seam_overlap is not None and actual_overlap > seam_overlap and dy + bot_arr.shape[0] > top_arr.shape[0]:
        trim_top = actual_overlap - seam_overlap
        if trim_top < bot_arr.shape[0] - 16:
            if offset is None:
                band = min(seam_overlap + 40, top_arr.shape[0], bot_arr.shape[0] - trim_top)
                if band >= 48 and top_arr.shape[1] >= 64:
                    pad = min(20, trim_top)
                    s_top = crop(top_arr, 0, top_arr.shape[0]-band, top_arr.shape[1], band, strict=True)
                    s_bot = crop(bot_arr, 0, trim_top-pad, bot_arr.shape[1], band+pad, strict=True)
                    _, ldy, _ = align_sad(
                        s_top,
                        s_bot,
                        min_overlap_x=max(24, band - 32),
                        max_overlap_x=band,
                        max_dy=14,
                        stride_step=1,
                        axis="vertical",
                        metric="zmsad",
                        roi_margin=0.1,
                    )
                    shift_y = ldy - pad
                    trim_top = max(0, min(bot_arr.shape[0] - 16, trim_top - shift_y))
            bot_arr = crop(bot_arr, 0, trim_top, bot_arr.shape[1], bot_arr.shape[0]-trim_top, strict=True)
            dy = top_arr.shape[0] - (actual_overlap - trim_top)

    out = stitch_fixed(
        [top_arr, bot_arr],
        dx=dx,
        dy=dy,
        curve=curve,
        blend_width=blend_width,
        low_band_width=low_band_width,
        gain_match=gain_match,
        gain_mode=gain_mode,
        axis="vertical",
    )
    return out, {
        "dy": int(dy),
        "dx": int(dx),
        "confidence": float(confidence),
        "tilt_deg": float(tilt_deg),
        "method": "fixed",
    }


def stitch_halves(
    top: npt.NDArray[np.uint8],
    bottom: npt.NDArray[np.uint8],
    *,
    rotate_bottom_180: bool = True,
    offset: tuple[int, int] | None = None,
    min_overlap: int = 150,
    max_overlap: int | None = None,
    max_drift_x: int = 120,
    seam_overlap: int | None = 140,
    curve: Literal["cosine", "linear", "twoband", "multiband", "hard", "overwrite"] = "twoband",
    blend_width: int | None = 6,
    low_band_width: int | None = 48,
    gain_match: bool = True,
    gain_mode: Literal["luma", "rgb"] = "rgb",
    crop_margins: bool = True,
    auto_rotate: bool = True,
    use_dp_seam: bool = True,
    feather_radius: int = 2,
) -> tuple[npt.NDArray[np.uint8], tuple[int, int]]:
    """Align and stitch two core halves into a single image array, returning ``(stitched, (dy, dx))``."""
    out, report = stitch_halves_with_report(
        top,
        bottom,
        rotate_bottom_180=rotate_bottom_180,
        offset=offset,
        min_overlap=min_overlap,
        max_overlap=max_overlap,
        max_drift_x=max_drift_x,
        seam_overlap=seam_overlap,
        curve=curve,
        blend_width=blend_width,
        low_band_width=low_band_width,
        gain_match=gain_match,
        gain_mode=gain_mode,
        crop_margins=crop_margins,
        auto_rotate=auto_rotate,
        use_dp_seam=use_dp_seam,
        feather_radius=feather_radius,
    )
    return out, (report["dy"], report["dx"])


__all__ = [
    "stitch_stream",
    "align_halves",
    "align_horizontal_sectors",
    "align_sad",
    "align_pyramid",
    "frame_quality",
    "FrameQualityError",
    "stitch_pyramid_with_report",
    "align_vertical_sectors",
    "equalize_seam_ramp",
    "estimate_halves_tilt",
    "estimate_rotation",
    "correct_tilt",
    "close_panorama",
    "flip_180",
    "stitch_fixed",
    "stitch_fixed_to_png",
    "stitch_fixed_to_raw",
    "stitch_halves",
    "stitch_halves_with_report",
    "stitch_placed",
    "stitch_sad",
    "stitch_sad_with_report",
    "stitch_vertical_seam",
]
