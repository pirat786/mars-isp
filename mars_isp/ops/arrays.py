"""Packed image operations. Only shapes, parameters and ownership are handled here."""
from __future__ import annotations

import ctypes as ct
from math import isfinite, prod
from operator import index

from mars_isp._buffers import storage
from mars_isp._ffi import NativeUnavailableError, _isp_function
from mars_isp.image import _Buffer
from .array import _require_array, merge_channels, scale_clamp, statistics

_P, _N, _U = ct.c_void_p, ct.c_size_t, ct.c_uint32
_TYPES = {"uint8": ct.c_uint8, "uint16": ct.c_uint16, "float32": ct.c_float}


def _call(name, signature, *args):
    symbol = f"mars_isp_{name}_v1"
    fn = _isp_function(symbol, signature)
    if fn is None:
        raise NativeUnavailableError(f"Native library lacks {symbol}")
    if fn(*args):
        raise ValueError(f"Invalid arguments for {name}")


def _input(value, *, mask=False):
    types = ("bool", "uint8") if mask else tuple(_TYPES)
    if getattr(value, "ndim", None) not in (2, 3):
        raise ValueError("Expected HxW or HxWxC input")
    a = _require_array(value, dtypes=types)
    if a is None or not getattr(a.dtype, "isnative", True) or (a.ndim == 3 and a.shape[2] > 4):
        raise ValueError(f"Expected nonempty native {types} input with 1 to 4 channels")
    return a


def _output(ref, out, shape, dtype, *sources):
    """Keep vector and accumulator storage separate from supported image dtypes."""
    native = isinstance(ref, _Buffer)
    if out is not None:
        if (native != isinstance(out, _Buffer) or out.shape != shape or out.dtype.name != dtype
                or not getattr(out.dtype, "isnative", True) or not out.flags.writeable
                or not out.flags.c_contiguous or not out.flags.aligned):
            raise ValueError("Expected matching, aligned, writable contiguous out")
        for src in (ref, *sources):
            if (src.ctypes.data < out.ctypes.data + out.nbytes
                    and out.ctypes.data < src.ctypes.data + src.nbytes):
                raise ValueError("out must not overlap any input")
        return out
    if native and (dtype == "uint64" or len(shape) not in (2, 3)
                   or (len(shape) == 3 and not 2 <= shape[2] <= 4)):
        return _Buffer(shape, dtype)
    return storage(ref).empty(shape, dtype=dtype)


def _axis(axis, ndim):
    axis = index(axis)
    if not -ndim <= axis < ndim:
        raise ValueError("Axis outside input dimensions")
    return axis % ndim


def _axis_op(src, axis, op, shift, out):
    a = _input(src)
    shape = a.shape if axis is not None else (a.size,)
    k = _axis(axis, a.ndim) if axis is not None else 0
    n = shape[k]
    target = a.shape if op == 2 else shape
    dtype = a.dtype.name
    if op == 0:
        if n < 2:
            raise ValueError("diff needs at least two samples along the selected axis")
        target = shape[:k] + (n - 1,) + shape[k + 1:]
    elif op == 1 and dtype != "float32":
        dtype = "uint64"
    dst = _output(a, out, target, dtype)
    _call("axis", (_P, _P, _N, _N, _N, _N, _U, _N), a.ctypes.data, dst.ctypes.data,
          prod(shape[:k]), n, prod(shape[k + 1:]), a.itemsize, op, index(shift) % n)
    return dst


def diff(src, axis=-1, *, out=None):
    """First forward differences. Unsigned subtraction wraps like NumPy."""
    return _axis_op(src, axis, 0, 0, out)


def cumsum(src, axis=None, *, out=None):
    """Inclusive prefix sum in uint64 or float32. None flattens in row-major order."""
    return _axis_op(src, axis, 1, 0, out)


def roll(src, shift, axis=None, *, out=None):
    """Circular shift on one axis or on the flattened array, preserving shape."""
    return _axis_op(src, axis, 2, shift, out)


def _scalar(value, dtype):
    if dtype == "float32":
        return ct.c_float(float(value))
    value = index(value)
    if not 0 <= value < (1 << (8 * ct.sizeof(_TYPES[dtype]))):
        raise ValueError("Scalar outside image dtype")
    return _TYPES[dtype](value)


def where(mask, x, y, *, out=None):
    """Choose x for nonzero mask samples, y otherwise. HxW masks select whole pixels."""
    m = _input(mask, mask=True)
    args = [x, y]
    arrays = {i: _input(v) for i, v in enumerate(args) if getattr(v, "ndim", 0)}
    a = next(iter(arrays.values()), m)
    dtype = a.dtype.name
    if not arrays:
        try:
            low, high = sorted((index(x), index(y)))
            dtype = "uint8" if 0 <= low <= high <= 255 else "uint16"
            if low < 0 or high > 65535:
                dtype = "float32"
        except TypeError:
            dtype = "float32"
    if any(v.shape != a.shape or v.dtype.name != a.dtype.name for v in arrays.values()):
        raise ValueError("Expected matching image shapes and dtypes")
    if m.shape not in (a.shape, a.shape[:2]):
        raise ValueError("Mask must match the image or its spatial dimensions")
    dst = _output(a, out, a.shape, dtype, m, *arrays.values())
    pointers = []
    flags = 0
    for i, arg in enumerate(args):
        if i in arrays:
            pointers.append(arrays[i].ctypes.data)
        else:
            flags |= 1 << i
            pointers.append(ct.byref(_scalar(arg, dtype)))
    _call("where", (_P, _P, _P, _P, _N, _N, _N, _U), m.ctypes.data, *pointers,
          dst.ctypes.data, a.size, a.size // m.size, dst.itemsize, flags)
    return dst


def _limits(a, lo, hi):
    lo, hi = float(lo), float(hi)
    if not all(isfinite(ct.c_float(v).value) for v in (lo, hi)) or lo > hi:
        raise ValueError("Expected ordered finite limits")
    if a.itemsize < 4 and (not lo.is_integer() or not hi.is_integer()):
        raise ValueError("Integer images require integer endpoints")
    return lo, hi


def clip(src, lo, hi, *, out=None):
    """Clamp to inclusive limits and preserve input dtype."""
    a = _input(src)
    lo, hi = _limits(a, lo, hi)
    dst = _output(a, out, a.shape, a.dtype.name)
    return scale_clamp(a, lo=lo, hi=hi, out=dst, strict=True)


def normalize(src, lo=0, hi=None, *, out=None):
    """Stretch global min/max. Default upper bound is the integer maximum or 1.0."""
    a = _input(src)
    maximum = {1: 255, 2: 65535, 4: 1.0}[a.itemsize]
    lo, hi = _limits(a, lo, maximum if hi is None else hi)
    if a.itemsize == 4:
        bounds = statistics(a, fields=("min", "max"))
        start, end = bounds["min"], bounds["max"]
        if start == end:
            return interp(a, (start,), (lo,), out=out)
        return interp(a, (start, end), (lo, hi), out=out)
    if lo < 0 or hi > maximum:
        raise ValueError("Normalization limits outside image dtype")
    dst = _output(a, out, a.shape, a.dtype.name)
    _call("normalize_uint", (_P, _P, _N, _N, _U, _U), a.ctypes.data, dst.ctypes.data,
          a.size, a.itemsize, int(lo), int(hi))
    return dst


def interp(src, xp, fp, *, out=None):
    """Linear interpolation to float32 with endpoint extension and increasing knots."""
    a = _input(src)
    xs, ys = tuple(map(float, xp)), tuple(map(float, fp))
    if not xs or len(xs) != len(ys):
        raise ValueError("Expected equally sized nonempty xp and fp")
    dst = _output(a, out, a.shape, "float32")
    vec = ct.c_double * len(xs)
    _call("interp", (_P, _P, _N, _N, _P, _P, _N), a.ctypes.data, dst.ctypes.data,
          a.size, a.itemsize, vec(*xs), vec(*ys), len(xs))
    return dst


def bincount(src, minlength=0):
    """Count flattened U8/U16 samples in uint64 bins up to and including the maximum."""
    a = _input(src)
    minimum = index(minlength)
    if minimum < 0 or a.itemsize == 4:
        raise ValueError("Expected unsigned integer image and nonnegative minlength")
    row = statistics(a, fields="max", histogram=True)
    count = row["max"] + 1
    length = max(count, minimum)
    dst = _output(a, None, (length,), "uint64")
    ct.memmove(dst.ctypes.data, ct.addressof(ct.c_char.from_buffer(row["histogram"])), count * 8)
    if length > count:
        ct.memset(dst.ctypes.data + count * 8, 0, (length - count) * 8)
    return dst


def _join(inputs, axis, insert, out):
    arrays = tuple(map(_input, inputs))
    if not arrays:
        raise ValueError("At least one image is required")
    a = arrays[0]
    k = _axis(axis, a.ndim + int(insert))
    for b in arrays[1:]:
        if (b.dtype.name != a.dtype.name or b.ndim != a.ndim
                or any(x != y and (insert or i != k) for i, (x, y) in enumerate(zip(a.shape, b.shape)))):
            raise ValueError("Incompatible input shapes or dtypes")
    n = len(arrays)
    if insert:
        shape = a.shape[:k] + (n,) + a.shape[k:]
    else:
        shape = a.shape[:k] + (sum(b.shape[k] for b in arrays),) + a.shape[k + 1:]
    dst = _output(a, out, shape, a.dtype.name, *arrays[1:])
    if insert and k == 2 and a.ndim == 2 and n in (3, 4) and all(type(b) is type(a) for b in arrays):
        return merge_channels(arrays, out=dst, strict=True)
    rows = prod(a.shape[:k])
    pointers = (_P * n)(*(b.ctypes.data for b in arrays))
    sizes = (_N * n)(*(b.nbytes // rows for b in arrays))
    _call("join", (_P, _P, _N, _N, _P), pointers, sizes, n, rows, dst.ctypes.data)
    return dst


def stack(inputs, axis=0, *, out=None):
    """Insert an axis. Use axis=-1 to combine grayscale planes into color channels."""
    return _join(inputs, axis, True, out)


def concatenate(inputs, axis=0, *, out=None):
    """Join images along an existing dimension."""
    return _join(inputs, axis, False, out)


def copy_contiguous(src, *, out=None):
    """Return a separate packed copy, even when the input is already contiguous."""
    return _join((src,), 0, False, out)
