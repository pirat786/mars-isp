"""Owned or borrowed packed images for the native ABI."""
from __future__ import annotations

import ctypes
import math
import operator
import struct
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

_FORMATS = {"uint8": "B", "uint16": "H", "float32": "f", "uint32": "I", "int32": "i", "uint64": "Q"}


class _DType(str):
    @property
    def name(self):
        return str(self)

    @property
    def itemsize(self):
        return struct.calcsize(_FORMATS[self])


class _Address(NamedTuple):
    data: int


class _Flags(NamedTuple):
    c_contiguous: bool = True
    aligned: bool = True
    writeable: bool = True


class _Buffer:
    """Fixed layout shared by Image and small native parameter vectors."""

    __slots__ = ("_view", "_dtype", "_address")
    flags = _Flags()

    def __init__(self, shape, dtype, data=None, *, copy=False):
        if hasattr(self, "_view"):
            raise TypeError("Cannot reinitialize exported storage")
        shape = tuple(map(operator.index, shape))
        if not shape or min(shape) <= 0 or dtype not in _FORMATS:
            raise ValueError("Invalid buffer shape or dtype")
        self._dtype = _DType(dtype)
        n = math.prod(shape) * self.itemsize
        if data is None:
            data = bytearray(n)
        view = memoryview(data)
        if view.format.lstrip("@=<>!") not in ("B", "b", "c", "H", "f", "I", "i", "Q"):
            raise ValueError("Expected a numeric pixel buffer")
        if view.itemsize > 1:
            order = view.format[0]
            if ((order in ">!" and sys.byteorder == "little")
                    or (order == "<" and sys.byteorder == "big")
                    or view.format.lstrip("@=<>!") != _FORMATS[dtype]):
                raise ValueError("Expected native-endian samples matching dtype")
        if not view.c_contiguous or view.nbytes != n:
            raise ValueError(f"Expected a contiguous buffer of exactly {n} bytes")
        if copy:
            view = memoryview(bytearray(view.cast("B")))
        elif view.readonly:
            raise ValueError("Read-only buffer requires copy=True")
        address = ctypes.addressof(ctypes.c_char.from_buffer(view))
        if address % self.itemsize:
            raise ValueError("Unaligned buffer requires copy=True")
        self._view = view.cast("B").cast(_FORMATS[dtype], shape)
        self._address = _Address(address)

    @property
    def buffer(self):
        """Writable typed view. Retains the exporter while in use."""
        return memoryview(self._view)

    def __buffer__(self, flags):
        return self.buffer

    @property
    def __array_interface__(self):
        kind = {"float32": "f", "int32": "i"}.get(self.dtype, "u")
        endian = "|" if self.itemsize == 1 else ("<" if sys.byteorder == "little" else ">")
        return {"shape": self.shape, "typestr": f"{endian}{kind}{self.itemsize}",
                "data": (self.ctypes.data, False), "version": 3}

    @property
    def ctypes(self):
        return self._address

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return self._view.shape

    @property
    def ndim(self):
        return self._view.ndim

    @property
    def itemsize(self):
        return self._dtype.itemsize

    @property
    def nbytes(self):
        return self._view.nbytes

    @property
    def size(self):
        return self.nbytes // self.itemsize

    def __getitem__(self, key):
        return self._view[key]

    def __setitem__(self, key, value):
        self._view[key] = value


class Image(_Buffer):
    """Packed, native-endian pixels. Index as image[y, x] or image[y, x, c]."""

    __slots__ = ()

    def __init__(self, width: int, height: int, channels: int = 1, dtype: str = "uint8",
                 *, data=None, copy: bool = False):
        channels = operator.index(channels)
        if channels not in (1, 2, 3, 4) or dtype not in ("uint8", "uint16", "float32"):
            raise ValueError("Expected 1–4 channels of uint8, uint16 or float32")
        shape = (height, width) if channels == 1 else (height, width, channels)
        super().__init__(shape, dtype, data, copy=copy)

    @classmethod
    def from_buffer(cls, data, width: int, height: int, channels: int = 1,
                    dtype: str = "uint8", *, copy: bool = False) -> Image:
        """Borrow packed bytes by default. Camera leases must outlive the image."""
        return cls(width, height, channels, dtype, data=data, copy=copy)

    @property
    def width(self):
        return self.shape[1]

    @property
    def height(self):
        return self.shape[0]

    @property
    def channels(self):
        return self.shape[2] if self.ndim == 3 else 1

    @property
    def stride(self):
        return self._view.strides[0]

    def copy(self) -> Image:
        return Image(self.width, self.height, self.channels, self.dtype, data=self.buffer, copy=True)

    def save(self, path, **options) -> None:
        from .io.codecs import save_jpeg, save_png
        writer = {".png": save_png, ".jpg": save_jpeg, ".jpeg": save_jpeg}.get(Path(path).suffix.lower())
        if writer is None:
            raise ValueError("Expected .png, .jpg or .jpeg")
        if not writer(path, self, strict=True, **options):
            raise OSError(f"Cannot save {path}")

    def resize(self, width: int, height: int, *, mode="area", out: Image | None = None) -> Image:
        from .ops.geo import resize
        return resize(self, width, height, mode=mode, out=out, strict=True)

    def statistics(self, **options) -> dict | tuple[dict, ...]:
        """Return native image statistics. See mars_isp.statistics for options."""
        from .ops.array import statistics
        return statistics(self, **options)

    def sum(self, **options):
        from .ops.array import sum
        return sum(self, **options)

    def mean(self, **options):
        from .ops.array import mean
        return mean(self, **options)

    def var(self, **options):
        from .ops.array import var
        return var(self, **options)

    def std(self, **options):
        from .ops.array import std
        return std(self, **options)

    def count_nonzero(self, **options):
        from .ops.array import count_nonzero
        return count_nonzero(self, **options)

    def argmin(self, **options):
        from .ops.array import argmin
        return argmin(self, **options)

    def argmax(self, **options):
        from .ops.array import argmax
        return argmax(self, **options)

    def median(self, **options):
        from .ops.array import median
        return median(self, **options)

    def percentile(self, q, **options):
        from .ops.array import percentile
        return percentile(self, q, **options)

    def quantile(self, q, **options):
        from .ops.array import quantile
        return quantile(self, q, **options)

    def normalize(self, lo=0, hi=None, *, out=None) -> Image:
        """Stretch global min/max to the requested range. Constants become lo."""
        from .ops.arrays import normalize
        return normalize(self, lo, hi, out=out)

    def clip(self, lo, hi, *, out=None):
        from .ops.arrays import clip
        return clip(self, lo, hi, out=out)

    def diff(self, axis=-1, *, out=None):
        from .ops.arrays import diff
        return diff(self, axis, out=out)

    def cumsum(self, axis=None, *, out=None):
        from .ops.arrays import cumsum
        return cumsum(self, axis, out=out)

    def roll(self, shift, axis=None, *, out=None):
        from .ops.arrays import roll
        return roll(self, shift, axis, out=out)

    def interp(self, xp, fp, *, out=None):
        from .ops.arrays import interp
        return interp(self, xp, fp, out=out)

    def bincount(self, minlength=0):
        from .ops.arrays import bincount
        return bincount(self, minlength)

    def gamma(self, exponent: float) -> Image:
        """Apply x ** exponent to samples scaled to [0, 1]."""
        from .ops.array import apply_lut
        if not math.isfinite(exponent) or exponent <= 0:
            raise ValueError("Expected a finite positive exponent")
        return apply_lut(self, _gamma_table(self.dtype, exponent), strict=True)


def _maximum(dtype):
    if dtype not in ("uint8", "uint16"):
        raise ValueError("Expected an integer image")
    return 255 if dtype == "uint8" else 65535


@lru_cache(maxsize=16)
def _gamma_table(dtype, exponent):
    maximum = _maximum(dtype)
    table = _Buffer((maximum + 1,), dtype)
    for i in range(maximum + 1):
        table[i] = round(maximum * (i / maximum) ** exponent)
    return table


def imread(path) -> Image:
    """Read PNG or JPEG by signature, independent of the file extension."""
    from .io.codecs import _invoke_image_decoder
    data = Path(path).read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        symbol = "mars_isp_decode_png_v1"
    elif data.startswith(b"\xff\xd8"):
        symbol = "mars_isp_decode_jpeg_v1"
    else:
        raise ValueError("Expected PNG or JPEG")
    return _invoke_image_decoder(symbol, data, strict=True, as_image=True)
