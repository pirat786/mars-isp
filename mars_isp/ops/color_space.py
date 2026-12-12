"""Packed sRGB, D65 XYZ/Lab and signed YUV. All pixel math runs in Rust."""
import ctypes as ct

from mars_isp._ffi import NativeUnavailableError, _isp_function
from .arrays import _input, _output

_P, _N = ct.c_void_p, ct.c_size_t


def _triples(src, floating):
    a = _input(src)
    if a.ndim != 3 or a.shape[2] != 3 or (floating and a.dtype.name != "float32"):
        raise ValueError("Expected HxWx3 float32" if floating else "Expected HxWx3 RGB")
    return a


def _run(symbol, signature, *args):
    fn = _isp_function(symbol, signature)
    if fn is None:
        raise NativeUnavailableError(f"Native library lacks {symbol}")
    rc = fn(*args)
    if rc == -2:
        raise ValueError("Color conversion requires finite samples and results")
    if rc:
        raise ValueError(f"Invalid arguments for {symbol}")


def _convert(src, mode, out, dtype="float32"):
    a = _triples(src, mode % 2)
    dtype = getattr(dtype, "name", getattr(dtype, "__name__", dtype))
    if dtype not in ("uint8", "uint16", "float32"):
        raise ValueError("Expected uint8, uint16 or float32 RGB output")
    dst = _output(a, out, a.shape, dtype)
    _run("mars_isp_color_space_v1", (_P, _P, _N, _N, _N, ct.c_uint32),
         a.ctypes.data, dst.ctypes.data, a.size // 3, a.itemsize, dst.itemsize, mode)
    return dst


def rgb_to_xyz(src, *, out=None):
    """Decode sRGB to float32 XYZ, D65 with Ywhite=1."""
    return _convert(src, 0, out)


def xyz_to_rgb(src, *, dtype="float32", out=None):
    """Encode float32 D65 XYZ to sRGB, clipping out-of-gamut channels."""
    return _convert(src, 1, out, dtype)


def rgb_to_yuv(src, *, out=None):
    """Full-range encoded RGB to float32 Y, U=0.492(B-Y), V=0.877(R-Y)."""
    return _convert(src, 2, out)


def yuv_to_rgb(src, *, dtype="float32", out=None):
    """Convert float32 full-range YUV with signed chroma to RGB."""
    return _convert(src, 3, out, dtype)


def rgb_to_lab(src, *, out=None):
    """Decode sRGB to float32 CIELAB with D65 white and L* in [0, 100]."""
    return _convert(src, 4, out)


def lab_to_rgb(src, *, dtype="float32", out=None):
    """Encode float32 D65 CIELAB to sRGB, clipping out-of-gamut channels."""
    return _convert(src, 5, out, dtype)


def delta_e76(left, right, *, out=None):
    """CIE76 Euclidean distance between matching float32 Lab images, HxW."""
    a, b = _triples(left, True), _triples(right, True)
    if a.shape != b.shape:
        raise ValueError("Expected matching Lab shapes")
    dst = _output(a, out, a.shape[:2], "float32", b)
    _run("mars_isp_delta_e76_v1", (_P, _P, _P, _N),
         a.ctypes.data, b.ctypes.data, dst.ctypes.data, dst.size)
    return dst


def apply_linear_rgb(src, gains=(1, 1, 1), matrix=(1, 0, 0, 0, 1, 0, 0, 0, 1), *,
                     exposure=1.0, white_level=None, highlight_threshold=0.70,
                     use_ccm=True, out=None):
    """Apply WB, protected CCM and an exposure multiplier to packed linear RGB.

    Returns float32 in source units before LUT and rounding. White defaults to
    255, 65535 or 1 for uint8, uint16 or float32. The matrix is row-major.
    """
    a = _triples(src, False)
    if white_level is None:
        white_level = {1: 255, 2: 65535, 4: 1}[a.itemsize]
    gains, matrix = tuple(gains), tuple(matrix)
    if len(matrix) == 3:
        try:
            rows = [tuple(row) for row in matrix]
        except TypeError as exc:
            raise ValueError("Expected 3x3 matrix") from exc
        if any(len(row) != 3 for row in rows):
            raise ValueError("Expected 3x3 matrix")
        matrix = sum(rows, ())
    if len(gains) != 3 or len(matrix) != 9:
        raise ValueError("Expected three gains and nine matrix coefficients")
    g, m = (ct.c_float * 3)(*gains), (ct.c_float * 9)(*matrix)
    dst = _output(a, out, a.shape, "float32")
    _run("mars_isp_linear_rgb_v1", (_P, _P, _N, _N, _N, _P, _P,
                                   ct.c_float, ct.c_float, ct.c_float, ct.c_uint32),
         a.ctypes.data, dst.ctypes.data, a.shape[1], a.shape[0], a.itemsize,
         g, m, exposure, white_level, highlight_threshold, bool(use_ccm))
    return dst
