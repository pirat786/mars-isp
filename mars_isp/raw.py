"""RAW Bayer helpers: trimmed-mean stacking and hot/defect pixel map calibration."""
from __future__ import annotations

import os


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
        out = self._sum - self._min.astype(np.float32) - self._max.astype(np.float32)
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

    a = np.asarray(dark_plane).astype(np.float32)
    scale = float(white_level) / max(float(ref_white_level), 1.0)
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    thr = max(med + float(sigma) * max(mad, scale), float(min_dn_10bit) * scale)
    ys, xs = np.nonzero(a >= thr)
    return np.stack([ys, xs], axis=1).astype(np.int32)
