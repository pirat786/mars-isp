"""Full-reference image metrics backed by the native library."""
import ctypes as ct

from mars_isp._ffi import NativeUnavailableError, _isp_function
from .arrays import _input


def _quality(left, right, mode, data_range=None):
    a, b = _input(left), _input(right)
    if a.shape != b.shape or a.dtype.name != b.dtype.name:
        raise ValueError("Expected matching shapes and dtypes")
    channels = a.shape[2] if a.ndim == 3 else 1
    if mode == 2 and min(a.shape[:2]) < 7:
        raise ValueError("SSIM requires at least 7x7 pixels")
    if mode == 3 and channels not in (1, 3):
        raise ValueError("Expected grayscale or RGB overlap")
    if data_range is None:
        data_range = {1: 255, 2: 65535, 4: 1}[a.itemsize]
    ptr, size = ct.c_void_p, ct.c_size_t
    fn = _isp_function("mars_isp_quality_v1", (ptr, ptr, size, size, size, size,
                                             ct.c_double, ct.c_uint32, ptr))
    if fn is None:
        raise NativeUnavailableError("Native library lacks mars_isp_quality_v1")
    out = (ct.c_double * 4)()
    rc = fn(a.ctypes.data, b.ctypes.data, a.shape[1], a.shape[0], channels,
            a.itemsize, float(data_range), mode, out)
    if rc:
        raise ValueError("Expected finite samples and a finite positive data_range")
    return out


def mse(left, right):
    """Mean squared error across all pixels and channels."""
    return _quality(left, right, 0)[0]


def psnr(left, right, *, data_range=None):
    """Peak signal-to-noise ratio in dB. Identical images give positive infinity."""
    return _quality(left, right, 1, data_range)[0]


def ssim(left, right, *, data_range=None):
    """Mean SSIM over channels and valid uniform 7x7 windows, sample covariance."""
    return _quality(left, right, 2, data_range)[0]


def seam_metrics(left, right):
    """Compare two aligned grayscale or RGB overlap strips in input units.

    Bias is right minus left. Gradient MAE includes all horizontal and vertical
    adjacent pairs. A single pixel has zero gradient error.
    """
    values = _quality(left, right, 3)
    return dict(zip(("bias", "mae", "rmse", "gradient_mae"), values))
