"""Sensor profiles, chart calibration and aligned exposure sequences."""
from __future__ import annotations

import ctypes as ct
from bisect import bisect_left
from math import isfinite
from operator import index

from mars_isp._buffers import storage
from .arrays import _call, _input, _output, _P, _N, _U
from .color_space import _triples

_D, _F = ct.c_double, ct.c_float


def temperature_profile(profiles, temperature: float, *, out=None):
    """Interpolate matching dark or flat planes at sensor temperature in Celsius.

    Supply (degrees, plane) pairs. Outside the table use the nearest endpoint.
    Output is float32 in sensor units, ready for calibrate_raw.
    """
    pairs = sorted(((float(t), _input(a)) for t, a in profiles), key=lambda p: p[0])
    degrees = [t for t, _ in pairs]
    temperature = float(temperature)
    if (not pairs or not isfinite(temperature) or not all(map(isfinite, degrees))
            or len(set(degrees)) != len(degrees)):
        raise ValueError("Expected distinct finite sensor temperatures")
    planes = [a for _, a in pairs]
    first = planes[0]
    if first.ndim != 2 or any(a.shape != first.shape for a in planes):
        raise ValueError("Expected matching HxW reference planes")
    hi = min(bisect_left(degrees, temperature), len(planes) - 1)
    lo = max(0, hi - 1)
    dst = _output(first, out, first.shape, "float32", *planes[1:])

    def floating(plane):
        buf = storage(plane)
        return buf.require(plane, dtype=buf.float32, requirements=["C", "A"])

    a, b = floating(planes[lo]), floating(planes[hi])
    _call("temperature_profile", (_P, _P, _P, _N, _D, _D, _D),
          a.ctypes.data, b.ctypes.data, dst.ctypes.data, first.size,
          degrees[lo], degrees[hi], temperature)
    return dst


def correct_chromatic(src, *, red=(0., 0., 1.), blue=(0., 0., 1.), center=None, out=None):
    """Align R and B to G by inverse sampling with (dx, dy, scale) per channel.

    Offsets and center use pixel coordinates. Bilinear sampling clamps at edges.
    """
    a = _triples(src, False)
    h, w = a.shape[:2]
    red, blue = tuple(red), tuple(blue)
    center = ((w - 1) / 2, (h - 1) / 2) if center is None else tuple(center)
    if len(red) != 3 or len(blue) != 3 or len(center) != 2:
        raise ValueError("Expected two (dx, dy, scale) triples and a center pair")
    params = (_F * 8)(*red, *blue, *center)
    dst = _output(a, out, a.shape, a.dtype.name)
    _call("correct_chromatic", (_P, _P, _N, _N, _N, _P),
          a.ctypes.data, dst.ctypes.data, w, h, a.itemsize, params)
    return dst


def fit_ccm(measured, target) -> tuple[float, ...]:
    """Fit a row-major 3x3 CCM from matching linear RGB chart triples by QR."""
    rows = []
    for src, dst in zip(measured, target, strict=True):
        src, dst = tuple(src), tuple(dst)
        if len(src) != 3 or len(dst) != 3:
            raise ValueError("Expected linear RGB triples")
        rows.extend(src + dst)
    if len(rows) < 18:
        raise ValueError("Expected at least three independent patch pairs")
    matrix = (_D * 9)()
    _call("fit_ccm", (_P, _N, _P), (_D * len(rows))(*rows), len(rows) // 6, matrix)
    return tuple(matrix)


def _bracket(frames, exposures, reference, white, threshold, mode, out):
    inputs = [_input(frame) for frame in frames]
    if len(inputs) < 2:
        raise ValueError("Expected at least two aligned frames")
    a = inputs[0]
    if any(p.shape != a.shape or p.dtype.name != a.dtype.name for p in inputs):
        raise ValueError("All frames must have the same shape and dtype")
    if mode == 2:
        if a.ndim != 2 or a.itemsize == 4:
            raise ValueError("Expected HxW uint8 or uint16 RAW frames")
        times = None
    else:
        if a.ndim == 3 and a.shape[2] != 3:
            raise ValueError("Expected a plane or linear RGB")
        exposures = tuple(exposures)
        if len(exposures) != len(inputs):
            raise ValueError("Expected one exposure per frame")
        times = (_D * len(inputs))(*exposures)
    ref = len(inputs) // 2 if reference is None else index(reference)
    if ref < 0:
        ref += len(inputs)
    if not 0 <= ref < len(inputs):
        raise ValueError("Reference index outside sequence")
    white = {1: 255, 2: 65535, 4: 1}[a.itemsize] if white is None else white
    dst = _output(a, out, a.shape, a.dtype.name if mode == 2 else "float32", *inputs[1:])
    pointers = (_P * len(inputs))(*(p.ctypes.data for p in inputs))
    _call("bracket", (_P, _N, _N, _N, _N, _P, _N, _D, _D, _U, _P),
          pointers, len(inputs), a.shape[0] * a.shape[1], 1 if a.ndim == 2 else 3,
          a.itemsize, times, ref, white, threshold, mode, dst.ctypes.data)
    return dst


def merge_hdr(frames, exposures, *, reference=None, white_level=None, motion=0.08, out=None):
    """Merge registered linear images into float32 at the reference exposure, allowing values >1."""
    return _bracket(frames, exposures, reference, white_level, motion, 0, out)


def exposure_fusion(frames, exposures, *, reference=None, white_level=None, motion=0.08, out=None):
    """Blend well-exposed samples into normalized float32 while rejecting moving pixels."""
    return _bracket(frames, exposures, reference, white_level, motion, 1, out)


def temporal_raw(frames, *, reference=-1, threshold=12.0, out=None):
    """Average same-site Bayer samples within threshold DN of the reference frame."""
    return _bracket(frames, None, reference, None, threshold, 2, out)


def local_tone_map(src, *, sigma=3.0, shadows=0.5, shoulder=1.0, out=None):
    """Map nonnegative linear float32 RGB to [0,1] with local shadow lift and highlight compression."""
    a = _triples(src, True)
    dst = _output(a, out, a.shape, "float32")
    _call("local_tone_map", (_P, _P, _N, _N, _F, _F, _F),
          a.ctypes.data, dst.ctypes.data, a.shape[1], a.shape[0], sigma, shadows, shoulder)
    return dst
