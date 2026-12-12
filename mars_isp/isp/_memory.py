"""ISP image buffer accounting and selection of native streaming kernels."""
from ctypes import c_float
from math import sqrt

from mars_isp.ops.color import _malvar_functions


def sample_step(pixels, target):
    # Reproduce Rust f32 casts and rounding at perfect-square boundaries.
    target = max(1000, int(target))
    ratio = c_float(c_float(pixels).value / c_float(target).value).value
    return max(1, int(c_float(sqrt(ratio)).value))


def malvar_step(pipe, raw):
    if (not pipe.fuse_demosaic or not pipe.fuse_color or pipe.raw_only
            or pipe.linear_hook is not None or pipe.demosaic != "malvar5x5"
            or str(raw.dtype) != "uint16" or raw.ndim != 2):
        return 0
    step = sample_step(raw.size, pipe.wb_target_samples)
    return step if step >= 2 and all(_malvar_functions()) else 0
