"""RAW Bayer helpers: trimmed-mean stacking and hot/defect pixel map calibration."""
from __future__ import annotations

import ctypes
import os

from mars_isp._ffi import _C_FLOAT, _C_PTR, _C_SIZE, _isp_function


class RawStacker:
    """Streaming trimmed-mean stacker: ``(sum - min - max) / (n - 2)`` without storing all frames."""

    def __init__(self):
        self.n = 0
        self._sum = None
        self._min = None
        self._max = None
        self.dtype = None

    def add(self, plane) -> None:
        import numpy as np

        p = np.asarray(plane)
        if self._sum is None:
            self.dtype = p.dtype
            self._sum = p.astype(np.float32)
            self._min = p.copy()
            self._max = p.copy()
        else:
            if p.shape != self._sum.shape:
                raise ValueError(f"frame size mismatch in stack: {p.shape} vs {self._sum.shape}")
            if (
                p.dtype == np.uint16
                and self._min.dtype == np.uint16
                and self._max.dtype == np.uint16
                and self._sum.flags.c_contiguous
                and self._min.flags.c_contiguous
                and self._max.flags.c_contiguous
            ):
                fn = _isp_function("mars_isp_stack_accum_u16_v1", (_C_PTR, _C_PTR, _C_PTR, _C_PTR, _C_SIZE))
                if fn is not None:
                    pc = np.require(p, dtype=np.uint16, requirements=["C", "A"])
                    if fn(pc.ctypes.data, self._sum.ctypes.data, self._min.ctypes.data, self._max.ctypes.data, int(pc.size)) == 0:
                        self.n += 1
                        return
            self._sum += p
            np.minimum(self._min, p, out=self._min)
            np.maximum(self._max, p, out=self._max)
        self.n += 1

    def result(self):
        """Return float32 plane in sensor DN, or ``None`` if empty."""
        import numpy as np

        if self.n == 0:
            return None
        if self.n < 3:
            return self._sum / float(self.n)
        out = self._sum.astype(np.float32, copy=True)
        out -= self._min
        out -= self._max
        out /= float(self.n - 2)
        return out


def load_defect_map(path: str, log=None):
    """Load ``(ys, xs)`` defect coordinates from a ``.npy`` file or ``'y:x,y:x'`` string."""
    import numpy as np

    if not path:
        return None
    if not os.path.isfile(path):
        try:
            pairs = [p.split(":") for p in path.split(",") if ":" in p]
            arr = np.array([[int(y), int(x)] for y, x in pairs], dtype=np.intp)
        except ValueError:
            if log is not None:
                log(f"dpc: invalid defect map string: {path[:60]}")
            return None
        return (arr[:, 0], arr[:, 1]) if len(arr) else None
    try:
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] != 2 or not len(arr):
            return None
        return arr[:, 0].astype(np.intp), arr[:, 1].astype(np.intp)
    except Exception as exc:
        if log is not None:
            log(f"dpc: failed to read defect map {path}: {exc}")
        return None


def build_defect_map(
    dark_plane,
    white_level: float = 1023.0,
    min_dn_10bit: float = 6.0,
    *,
    sigma: float = 8.0,
    ref_white_level: float = 1023.0,
):
    """Build an ``N x 2`` ``(y, x)`` int32 hot-pixel coordinate map from a dark frame."""
    import numpy as np

    arr = np.asarray(dark_plane)
    scale = float(white_level) / max(float(ref_white_level), 1.0)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    if arr.ndim == 2 and arr.dtype == np.uint16:
        fn = _isp_function(
            "mars_isp_defect_map_u16_v1",
            (_C_PTR, _C_SIZE, _C_SIZE, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_PTR, _C_PTR, _C_SIZE, ctypes.POINTER(_C_SIZE)),
        )
        if fn is not None:
            src_c = np.require(arr, dtype=np.uint16, requirements=["C", "A"])
            h, w = src_c.shape
            cap = max(4096, min(int(arr.size), 262_144))
            ys_buf = np.empty(cap, dtype=np.int32)
            xs_buf = np.empty(cap, dtype=np.int32)
            cnt = _C_SIZE(0)
            if fn(
                src_c.ctypes.data, w, h, float(white_level), float(ref_white_level),
                float(sigma), float(min_dn_10bit), ys_buf.ctypes.data, xs_buf.ctypes.data,
                cap, ctypes.byref(cnt),
            ) == 0:
                n_found = int(cnt.value)
                if n_found <= cap:
                    return np.stack([ys_buf[:n_found], xs_buf[:n_found]], axis=1)
                ys_buf = np.empty(n_found, dtype=np.int32)
                xs_buf = np.empty(n_found, dtype=np.int32)
                if fn(
                    src_c.ctypes.data, w, h, float(white_level), float(ref_white_level),
                    float(sigma), float(min_dn_10bit), ys_buf.ctypes.data, xs_buf.ctypes.data,
                    n_found, ctypes.byref(cnt),
                ) == 0:
                    return np.stack([ys_buf, xs_buf], axis=1)
    if np.issubdtype(arr.dtype, np.unsignedinteger) and arr.dtype.itemsize <= 2:
        hist = np.bincount(arr.ravel())
        n = int(arr.size)
        mid_lo = (n - 1) // 2
        mid_hi = n // 2
        cdf = np.cumsum(hist)
        v_lo = float(np.searchsorted(cdf, mid_lo, side="right"))
        v_hi = float(np.searchsorted(cdf, mid_hi, side="right"))
        med = 0.5 * (v_lo + v_hi)

        nz = np.flatnonzero(hist)
        dists = np.abs(nz.astype(np.float64) - med)
        order = np.argsort(dists, kind="mergesort")
        d_sorted = dists[order]
        c_cdf = np.cumsum(hist[nz[order]])
        m_lo = float(d_sorted[np.searchsorted(c_cdf, mid_lo, side="right")])
        m_hi = float(d_sorted[np.searchsorted(c_cdf, mid_hi, side="right")])
        mad = 0.5 * (m_lo + m_hi)

        thr = max(med + float(sigma) * max(mad, scale), float(min_dn_10bit) * scale)
        ys, xs = np.nonzero(arr >= thr)
        return np.stack([ys, xs], axis=1).astype(np.int32)

    a = arr.astype(np.float32)
    from mars_isp.ops.array import median_mad

    mm = median_mad(a)
    if mm is not None:
        med, mad = mm
    else:
        med = float(np.median(a))
        mad = float(np.median(np.abs(a - med)))
    thr = max(med + float(sigma) * max(mad, scale), float(min_dn_10bit) * scale)
    ys, xs = np.nonzero(a >= thr)
    return np.stack([ys, xs], axis=1).astype(np.int32)
