"""Select storage for shared ctypes wrappers. All pixel kernels live in Rust."""
from __future__ import annotations

import sys
from .image import Image, _Buffer, _DType

uint8 = _DType("uint8")
uint16 = _DType("uint16")
float32 = _DType("float32")
int32 = _DType("int32")
uint32 = _DType("uint32")
uint64 = _DType("uint64")
float64 = _DType("float64")
dtype = _DType


def default_storage(as_image=None):
    """Calls without an image input preserve ndarray outputs when NumPy is installed."""
    if as_image is not True:
        try:
            import numpy
            return numpy
        except ModuleNotFoundError as exc:
            if as_image is False or exc.name != "numpy":
                raise
    return sys.modules[__name__]


def storage(source):
    if isinstance(source, (_Buffer, _DType)):
        return sys.modules[__name__]
    import numpy
    return numpy


def empty(shape, dtype):
    if not isinstance(shape, int) and dtype in (float64, uint64):
        return _Buffer(shape, dtype)
    if isinstance(shape, int):
        return _Buffer((shape,), dtype)
    h, w, *tail = shape
    return Image(w, h, *tail, dtype=dtype)


def shares_memory(a, b):
    return (a.ctypes.data < b.ctypes.data + b.nbytes
            and b.ctypes.data < a.ctypes.data + a.nbytes)


def require(src, dtype=None, requirements=()):
    """Image buffers already satisfy C, aligned and writable requirements."""
    if not isinstance(src, _Buffer):
        raise TypeError("Expected Image or a native parameter buffer")
    if dtype is None or dtype == src.dtype:
        return src
    from .ops.array import scale_clamp
    limits = {uint8: (0, 255), uint16: (0, 65535), float32: (-3.4028234e38, 3.4028234e38)}
    lo, hi = limits[dtype]
    return scale_clamp(src, lo=lo, hi=hi, dtype=dtype, strict=True)


def ascontiguousarray(src, dtype=None):
    if isinstance(src, _Buffer):
        return require(src, dtype)
    # Only for small coefficients and defect coordinates, never a pixel loop.
    values = tuple(src)
    if not values:
        raise ValueError("Empty parameter array")
    if hasattr(values[0], "__iter__"):
        rows = [tuple(row) for row in values]
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("Unequal row lengths")
        shape = (len(rows), len(rows[0]))
        values = tuple(x for row in rows for x in row)
    else:
        shape = (len(values),)
    result = _Buffer(shape, dtype)
    flat = result.buffer.cast("B").cast(result.buffer.format)
    for i, value in enumerate(values):
        flat[i] = value
    return result


def array(values, dtype):
    return ascontiguousarray(values, dtype)
