"""Single-pass kernels and reusable inverse coordinate maps."""
from __future__ import annotations

import ctypes as ct
import math
from operator import index

from mars_isp._buffers import default_storage, storage
from mars_isp._ffi import _C_INT, _C_PTR, _C_SIZE, _require_fn
from mars_isp.image import Image


def _values(value, n):
    try:
        values = tuple(map(float, value))
    except TypeError:
        values = (float(value),) * n
    if len(values) != n or not all(math.isfinite(x) for x in values):
        raise ValueError(f"expected {n} finite values")
    return values


def _input(src):
    if (src.dtype.name not in ("uint8", "uint16") or src.ndim not in (2, 3)
            or not src.size or (src.ndim == 3 and not 1 <= src.shape[2] <= 4)):
        raise ValueError("expected nonempty uint8/uint16 image with 1–4 channels")
    return storage(src).require(src, requirements=["C", "A"])


def _output(src, shape, dtype, out):
    b = storage(src)
    if out is None:
        return b.empty(shape, dtype=dtype)
    if (isinstance(src, Image) != isinstance(out, Image) or out.shape != shape
            or out.dtype != dtype or not out.flags.writeable or not out.flags.c_contiguous
            or not out.flags.aligned or b.shares_memory(src, out)):
        raise ValueError("expected a separate, aligned, writable contiguous output")
    return out


def _point(src, params, count, out):
    s = _input(src)
    dst = _output(src, s.shape, s.dtype, out)
    fn = _require_fn("mars_isp_fused_point_v1", (_C_PTR, _C_PTR, _C_SIZE, _C_SIZE,
                     _C_SIZE, _C_SIZE, _C_PTR, _C_PTR), _C_INT)
    h, w, *tail = s.shape
    p = (ct.c_float * len(params))(*params)
    if fn(s.ctypes.data, dst.ctypes.data, w, h, tail[0] if tail else 1, s.itemsize, p, count):
        raise ValueError("invalid point operation parameters")
    return dst


def black_gain(src, black=0., gain=1., *, out=None):
    """Saturating round(max(src-black, 0)*gain) with scalar or per-channel parameters."""
    ch = src.shape[2] if src.ndim == 3 else 1
    if not 1 <= ch <= 4:
        raise ValueError("expected 1–4 channels")
    gains = _values(gain, ch)
    if min(gains) < 0:
        raise ValueError("gain must be nonnegative")
    return _point(src, _values(black, ch) + gains, None, out)


def threshold_count(src, thresh: float, maxval: float | None = None, *, out=None):
    """Return (binary image, number of samples strictly above thresh)."""
    if maxval is None:
        maxval = 255 if src.itemsize == 1 else 65535
    count = _C_SIZE()
    dst = _point(src, (float(thresh), float(maxval)), ct.byref(count), out)
    return dst, count.value


def resize_normalize(src, width: int, height: int, *, swap_rb: bool = False,
                     scale=None, bias=0., out=None):
    """Bilinear RGB to float32 with half-pixel centres and output-order scale/bias."""
    s = _input(src)
    w, h = index(width), index(height)
    if min(w, h) <= 0 or s.ndim != 3 or s.shape[2] != 3:
        raise ValueError("expected RGB and positive dimensions")
    if scale is None:
        scale = 1. / (255 if s.itemsize == 1 else 65535)
    p = (ct.c_float * 6)(*_values(scale, 3), *_values(bias, 3))
    dst = _output(src, (h, w, 3), storage(s).float32, out)
    fn = _require_fn("mars_isp_resize_normalize_v1", (_C_PTR, _C_SIZE, _C_SIZE,
                     _C_PTR, _C_SIZE, _C_SIZE, _C_SIZE, _C_INT, _C_PTR), _C_INT)
    if fn(s.ctypes.data, s.shape[1], s.shape[0], dst.ctypes.data, w, h, s.itemsize, bool(swap_rb), p):
        raise ValueError("invalid normalization parameters")
    return dst


class _Step(ct.Structure):
    _fields_ = [("kind", ct.c_uint32), ("p", ct.c_double * 9),
                ("width", _C_SIZE), ("height", _C_SIZE), ("x", _C_PTR), ("y", _C_PTR)]


def compose_maps(width: int, height: int, steps, *, as_image: bool | None = None):
    """Build float32 maps in destination-to-source order for a single remap.

    Steps: ('crop', x, y), ('rotate', degrees, cx, cy[, scale]),
    ('matrix', nine row-major coefficients), ('remap', map_x, map_y),
    ('polar', cx, cy, inner, outer[, start_deg, sweep_deg]).
    Rotation is about the given pivot. Polar uses output dimensions and goes first.
    """
    w, h = index(width), index(height)
    if min(w, h) <= 0:
        raise ValueError("expected positive dimensions")
    b = default_storage(as_image)
    desc, keep = [], []
    for name, *args in steps:
        d = _Step()
        if name == "crop":
            x, y = _values(args, 2)
            d.p[:] = (1, 0, x, 0, 1, y, 0, 0, 1)
        elif name == "rotate":
            angle, x, y, scale = _values(args + ([1] if len(args) == 3 else []), 4)
            if scale <= 0:
                raise ValueError("scale must be positive")
            a = math.radians(-angle)
            c, s = math.cos(a)/scale, math.sin(a)/scale
            d.p[:] = (c, -s, x-c*x+s*y, s, c, y-s*x-c*y, 0, 0, 1)
        elif name == "matrix" and len(args) == 1:
            d.p[:] = _values(tuple(args[0]), 9)
        elif name == "polar" and not desc:
            x, y, r0, r1, start, sweep = _values(args + ([0, 360] if len(args) == 4 else []), 6)
            d.kind = 1
            d.p[:6] = (x, y, r0, (r1-r0)/max(h-1, 1), math.radians(start), math.radians(sweep)/w)
        elif name == "remap" and len(args) == 2:
            mx, my = [storage(m).require(m, dtype=storage(m).float32, requirements=["C", "A"])
                      for m in args]
            if mx.ndim != 2 or mx.shape != my.shape or not mx.size:
                raise ValueError("expected matching 2D coordinate planes")
            keep.extend((mx, my))
            d.kind, d.height, d.width = 2, *mx.shape
            d.x, d.y = mx.ctypes.data, my.ctypes.data
        else:
            raise ValueError(f"invalid map step or order: {name}")
        desc.append(d)
    fn = _require_fn("mars_isp_compose_maps_v1", (_C_PTR, _C_SIZE, _C_SIZE, _C_SIZE,
                     _C_PTR, _C_PTR), _C_INT)
    mx, my = (b.empty((h, w), dtype=b.float32) for _ in range(2))
    if fn((_Step * len(desc))(*desc), len(desc), w, h, mx.ctypes.data, my.ctypes.data):
        raise ValueError("invalid coordinate transform")
    return mx, my
