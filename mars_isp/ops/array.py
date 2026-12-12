"""Parallel Rust array compute bindings replacing slow single-threaded NumPy operations."""
from __future__ import annotations

import ctypes
import operator
from typing import TYPE_CHECKING, Sequence

from mars_isp._buffers import storage
from mars_isp.image import Image
from mars_isp._ffi import (
    _C_FLOAT,
    _C_INT,
    _C_PTR,
    _C_SIZE,
    NativeUnavailableError,
    _alloc_out_buf,
    _isp_function,
)

if TYPE_CHECKING:
    import numpy as np

_SUPPORTED_DTYPES = ("uint8", "uint16", "float32")


class _StatisticsConfig(ctypes.Structure):
    _fields_ = [(name, _C_SIZE) for name in (
        "width", "height", "channels", "sample_bytes", "x", "y",
        "roi_width", "roi_height", "per_channel", "ddof",
    )]


class _StatisticsResult(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("count", "count_nonzero", "integer_sum", "argmin", "argmax")]
    _fields_ += [(name, ctypes.c_double) for name in ("sum", "min", "max", "mean", "var", "std")]


_DEFAULT_FIELDS = ("count", "count_nonzero", "sum", "min", "max", "mean", "var", "std")
_FIELD_BITS = {name: 1 << i for i, name in enumerate((*_DEFAULT_FIELDS, "argmin", "argmax"))}


def statistics(
    src: Image | np.ndarray, *, per_channel: bool = False,
    mask: Image | np.ndarray | None = None, roi: tuple[int, int, int, int] | None = None,
    percentiles: Sequence[float] = (), ddof: int = 0, histogram: bool = False,
    fields: Sequence[str] | str | None = None, nonfinite: str = "raise",
) -> dict | tuple[dict, ...]:
    """Compute U8/U16/F32 statistics in Rust. ROI is (x, y, width, height).

    Select pixels with a full-size nonzero uint8 or boolean mask. Return one dict
    or a tuple of dicts in channel order. Percentiles use linear interpolation
    and preserve request order. Optional histograms are independent uint64 views.
    fields selects scalar outputs. argmin/argmax are first flat indices in the
    full image (pixel indices per channel). nonfinite='omit' skips NaN and Inf.
    Empty selections and count <= ddof for variance/std raise ValueError.
    """
    s = _require_array(src)
    if s is None or s.ndim not in (2, 3) or not getattr(s.dtype, "isnative", True):
        raise ValueError("Expected a non-empty native uint8, uint16 or float32 HxW or HxWxC image")
    floating = s.itemsize == 4
    if floating and histogram:
        raise ValueError("Histograms require uint8 or uint16")
    if nonfinite not in ("raise", "omit"):
        raise ValueError("nonfinite must be 'raise' or 'omit'")
    names = _DEFAULT_FIELDS if fields is None else ((fields,) if isinstance(fields, str) else tuple(fields))
    flags = 0
    for name in names:
        if name not in _FIELD_BITS:
            raise ValueError(f"Unknown statistics field: {name!r}")
        flags |= _FIELD_BITS[name]
    height, width = s.shape[:2]
    channels = s.shape[2] if s.ndim == 3 else 1
    if not 1 <= channels <= 4:
        raise ValueError("Expected 1 to 4 channels")
    selected = None
    if mask is not None:
        selected = _require_array(mask, dtypes=("uint8", "bool"))
        if selected is None or selected.shape != (height, width):
            raise ValueError("Expected a full-size HxW uint8 or boolean mask")
    x, y, w, h = (0, 0, width, height) if roi is None else map(operator.index, roi)
    if x < 0 or y < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        raise ValueError("ROI must be a non-empty rectangle inside the image")
    per_channel = bool(per_channel)
    groups = channels if per_channel else 1
    ddof = operator.index(ddof)
    if ddof < 0 or (("var" in names or "std" in names) and ddof >= w * h * (channels // groups)):
        raise ValueError("Expected 0 <= ddof < sample count")
    if "var" not in names and "std" not in names:
        ddof = 0
    qs = tuple(map(float, percentiles))
    if any(not 0 <= q <= 100 for q in qs):
        raise ValueError("Percentiles must be in [0, 100]")
    if not names and not qs and not histogram:
        raise ValueError("Request at least one field, percentile or histogram")
    fn = _isp_function("mars_isp_statistics_v2", (
        _C_PTR, _C_PTR, _C_PTR, ctypes.c_uint32, ctypes.c_uint32,
        _C_PTR, _C_SIZE, _C_PTR, _C_PTR, _C_PTR,
    ))
    if fn is None:
        raise NativeUnavailableError("mars_isp_statistics_v2 requires an updated native library")
    cfg = _StatisticsConfig(width, height, channels, s.itemsize, x, y, w, h,
                            int(per_channel), ddof)
    requested = (ctypes.c_double * len(qs))(*qs)
    values = (ctypes.c_double * (groups * len(qs)))()
    results = (_StatisticsResult * groups)()
    levels = 1 << (8 * s.itemsize)
    bins = (ctypes.c_uint64 * (groups * levels))() if histogram else None
    rc = fn(s.ctypes.data, selected.ctypes.data if selected is not None else None,
            ctypes.byref(cfg), flags, int(nonfinite == "omit"), requested, len(qs), results, values, bins)
    if rc == -3:
        raise ValueError("NaN or infinity in selection, use nonfinite='omit' to skip")
    if rc == -2:
        raise ValueError("Empty selection or sample count <= ddof")
    if rc:
        raise ValueError("Invalid statistics arguments or image too large")
    output = []
    for i, result in enumerate(results):
        row = {name: getattr(result, name) for name in names}
        if not floating:
            if "sum" in row:
                row["sum"] = result.integer_sum
            for name in ("min", "max"):
                if name in row:
                    row[name] = int(row[name])
        if qs or fields is None:
            row["percentiles"] = tuple(values[i * len(qs):(i + 1) * len(qs)])
        if bins is not None:
            row["histogram"] = memoryview(bins).cast("B").cast("Q")[i * levels:(i + 1) * levels]
        output.append(row)
    return tuple(output) if per_channel else output[0]


def _scalar(src, name, options):
    rows = statistics(src, fields=name, **options)
    if isinstance(rows, tuple):
        return tuple(row[name] for row in rows)
    return rows[name]


def sum(src, **options):
    """Exact integer sum or compensated float64 sum."""
    return _scalar(src, "sum", options)


def mean(src, **options):
    """Arithmetic mean of selected samples."""
    return _scalar(src, "mean", options)


def var(src, **options):
    """Variance with denominator count - ddof."""
    return _scalar(src, "var", options)


def std(src, **options):
    """Standard deviation with denominator count - ddof."""
    return _scalar(src, "std", options)


def count_nonzero(src, **options):
    """Number of nonzero samples."""
    return _scalar(src, "count_nonzero", options)


def argmin(src, **options):
    """First minimum index in the original image, in row-major order."""
    return _scalar(src, "argmin", options)


def argmax(src, **options):
    """First maximum index in the original image, in row-major order."""
    return _scalar(src, "argmax", options)


def _quantiles(src, q, scale, options):
    try:
        iterator = iter(q)
    except TypeError:
        iterator = None
    requested = (float(q) * scale,) if iterator is None else tuple(float(v) * scale for v in iterator)
    rows = statistics(src, fields=(), percentiles=requested, **options)

    def unpack(row):
        values = row["percentiles"]
        return values[0] if iterator is None else values

    return tuple(map(unpack, rows)) if isinstance(rows, tuple) else unpack(rows)


def percentile(src, q, **options):
    """Linear percentile for a scalar or sequence in [0, 100]."""
    return _quantiles(src, q, 1.0, options)


def quantile(src, q, **options):
    """Linear quantile for a scalar or sequence in [0, 1]."""
    return _quantiles(src, q, 100.0, options)


def median(src, **options):
    """Middle value, averaging the two central samples for an even count."""
    return percentile(src, 50, **options)


def _require_array(arr: np.ndarray, *, dtypes: tuple[str, ...] = _SUPPORTED_DTYPES):
    buffers = storage(arr)

    if arr is None or arr.dtype.name not in dtypes or arr.size == 0:
        return None
    return buffers.require(arr, requirements=["C", "A"])


def absdiff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Compute element-wise ``|a - b|`` for ``uint8``, ``uint16``, or ``float32`` arrays in Rust."""
    fn = _isp_function("mars_isp_absdiff_v1", (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_absdiff_v1 is unavailable")
        return None
    sa = _require_array(a)
    sb = _require_array(b)
    if sa is None or sb is None or sa.shape != sb.shape or sa.dtype != sb.dtype:
        if strict:
            raise ValueError("Expected matching non-empty uint8/uint16/float32 arrays")
        return None
    out_buf = _alloc_out_buf(out, sa.shape, sa.dtype, sa, sb)
    rc = fn(sa.ctypes.data, sb.ctypes.data, out_buf.ctypes.data, sa.size, int(sa.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_absdiff_v1 failed with status={rc}")
        return None
    return out_buf


def add_weighted(
    a: np.ndarray,
    alpha: float,
    b: np.ndarray,
    beta: float,
    gamma: float = 0.0,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Compute ``a * alpha + b * beta + gamma`` (clamped for integers) in Rust."""
    fn = _isp_function("mars_isp_add_weighted_v1", (_C_PTR, _C_PTR, _C_PTR, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_add_weighted_v1 is unavailable")
        return None
    sa = _require_array(a)
    sb = _require_array(b)
    if sa is None or sb is None or sa.shape != sb.shape or sa.dtype != sb.dtype:
        if strict:
            raise ValueError("Expected matching non-empty uint8/uint16/float32 arrays")
        return None
    out_buf = _alloc_out_buf(out, sa.shape, sa.dtype, sa, sb)
    rc = fn(sa.ctypes.data, sb.ctypes.data, out_buf.ctypes.data, sa.size, float(alpha), float(beta), float(gamma), int(sa.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_add_weighted_v1 failed with status={rc}")
        return None
    return out_buf


def scale_clamp(
    src: np.ndarray,
    gain: float = 1.0,
    bias: float = 0.0,
    lo: float = 0.0,
    hi: float = 255.0,
    *,
    dtype=None,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Compute fused ``clamp(src * gain + bias, lo, hi)`` with optional dtype cast in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_scale_clamp_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_scale_clamp_v1 is unavailable")
        return None
    s = _require_array(src)
    if s is None:
        if strict:
            raise ValueError("Expected non-empty uint8/uint16/float32 array")
        return None
    out_dt = buffers.dtype(dtype) if dtype is not None else s.dtype
    if out_dt.name not in _SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported output dtype: {out_dt}")
    out_buf = _alloc_out_buf(out, s.shape, out_dt, s)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, s.size, float(gain), float(bias), float(lo), float(hi), int(s.itemsize), int(out_dt.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_scale_clamp_v1 failed with status={rc}")
        return None
    return out_buf


def apply_lut(
    src: np.ndarray,
    lut: np.ndarray,
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Apply 1D lookup table (256 for uint8, 65536 for uint16) to uint8/uint16 array in Rust."""
    fn = _isp_function("mars_isp_apply_lut_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_apply_lut_v1 is unavailable")
        return None
    s = _require_array(src, dtypes=("uint8", "uint16"))
    l = _require_array(lut, dtypes=("uint8", "uint16"))
    if s is None or l is None or l.ndim != 1:
        if strict:
            raise ValueError("Expected uint8/uint16 array and 1D uint8/uint16 LUT")
        return None
    out_buf = _alloc_out_buf(out, s.shape, l.dtype, s, l)
    rc = fn(s.ctypes.data, out_buf.ctypes.data, s.size, l.ctypes.data, l.size, int(s.itemsize), int(l.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_apply_lut_v1 failed with status={rc}")
        return None
    return out_buf


def median_mad(src: np.ndarray, *, strict: bool = False) -> tuple[float, float] | None:
    """Compute ``(median, MAD)`` of a ``float32`` array via Rust ``select_nth_unstable``."""
    fn = _isp_function("mars_isp_median_mad_f32_v1", (_C_PTR, _C_SIZE, ctypes.POINTER(_C_FLOAT), ctypes.POINTER(_C_FLOAT)))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_median_mad_f32_v1 is unavailable")
        return None
    s = _require_array(src, dtypes=("float32",))
    if s is None:
        if strict:
            raise ValueError("Expected non-empty float32 array")
        return None
    med = _C_FLOAT(0.0)
    mad = _C_FLOAT(0.0)
    rc = fn(s.ctypes.data, s.size, ctypes.byref(med), ctypes.byref(mad))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_median_mad_f32_v1 failed with status={rc}")
        return None
    return float(med.value), float(mad.value)


def split_channels(src: np.ndarray, *, strict: bool = False) -> tuple[np.ndarray, ...] | None:
    """Split ``(H, W, 3|4)`` array into 3 or 4 contiguous ``(H, W)`` planes in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_split_channels_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_split_channels_v1 is unavailable")
        return None
    s = _require_array(src)
    if s is None or s.ndim != 3 or s.shape[2] not in (3, 4):
        if strict:
            raise ValueError("Expected (H, W, 3|4) uint8/uint16/float32 array")
        return None
    h, w, ch = s.shape
    planes = tuple(buffers.empty((h, w), dtype=s.dtype) for _ in range(ch))
    ptrs = (_C_PTR * ch)(*(p.ctypes.data for p in planes))
    rc = fn(s.ctypes.data, ptrs, h * w, ch, int(s.itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_split_channels_v1 failed with status={rc}")
        return None
    return planes


def merge_channels(
    planes: Sequence[np.ndarray],
    *,
    out: np.ndarray | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Merge 3 or 4 contiguous ``(H, W)`` planes into ``(H, W, 3|4)`` in Rust."""
    fn = _isp_function("mars_isp_merge_channels_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_merge_channels_v1 is unavailable")
        return None
    ch = len(planes)
    if ch not in (3, 4):
        raise ValueError("Expected 3 or 4 planes")
    req = [_require_array(p) for p in planes]
    if any(p is None or p.ndim != 2 or p.shape != req[0].shape or p.dtype != req[0].dtype for p in req):
        if strict:
            raise ValueError("Expected matching 2D uint8/uint16/float32 planes")
        return None
    h, w = req[0].shape
    out_buf = _alloc_out_buf(out, (h, w, ch), req[0].dtype, *req)
    ptrs = (_C_PTR * ch)(*(p.ctypes.data for p in req))
    rc = fn(ptrs, out_buf.ctypes.data, h * w, ch, int(req[0].itemsize))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_merge_channels_v1 failed with status={rc}")
        return None
    return out_buf


def minmax(src: np.ndarray, *, strict: bool = False) -> tuple[float, float] | None:
    """Compute global ``(min, max)`` of ``uint8``/``uint16``/``float32`` array in Rust."""
    fn = _isp_function("mars_isp_minmax_v1", (_C_PTR, _C_SIZE, _C_SIZE, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_minmax_v1 is unavailable")
        return None
    s = _require_array(src)
    if s is None:
        if strict:
            raise ValueError("Expected non-empty uint8/uint16/float32 array")
        return None
    mn = ctypes.c_double(0.0)
    mx = ctypes.c_double(0.0)
    rc = fn(s.ctypes.data, s.size, int(s.itemsize), ctypes.byref(mn), ctypes.byref(mx))
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_minmax_v1 failed with status={rc}")
        return None
    return float(mn.value), float(mx.value)


def histogram(src: np.ndarray, *, strict: bool = False) -> np.ndarray | None:
    """Compute ``uint32`` histogram (256 bins for uint8, 65536 bins for uint16) in Rust."""
    buffers = storage(src)

    fn = _isp_function("mars_isp_histogram_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_SIZE))
    if fn is None:
        if strict:
            raise NativeUnavailableError("mars_isp_histogram_v1 is unavailable")
        return None
    s = _require_array(src, dtypes=("uint8", "uint16"))
    if s is None:
        if strict:
            raise ValueError("Expected non-empty uint8 or uint16 array")
        return None
    n_bins = 256 if s.itemsize == 1 else 65536
    out = buffers.empty(n_bins, dtype=buffers.uint32)
    rc = fn(s.ctypes.data, s.size, int(s.itemsize), out.ctypes.data, n_bins)
    if rc != 0:
        if strict:
            raise RuntimeError(f"mars_isp_histogram_v1 failed with status={rc}")
        return None
    return out
