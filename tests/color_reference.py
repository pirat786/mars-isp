"""Independent NumPy reference derived from sRGB chromaticities, not a Rust LUT."""
import numpy as np

WHITE = np.array([.3127 / .329, 1, .3583 / .329])
_x, _y = np.array([.64, .30, .15]), np.array([.33, .60, .06])
_primaries = np.stack((_x / _y, np.ones(3), (1 - _x - _y) / _y))
XYZ = _primaries * np.linalg.solve(_primaries, WHITE)
_y601 = np.array([.299, .587, .114])
YUV = np.stack((_y601, .492 * (np.eye(3)[2] - _y601), .877 * (np.eye(3)[0] - _y601)))
RGB_XYZ = np.linalg.inv(XYZ)
RGB_YUV = np.linalg.inv(YUV)


def forward(rgb, space, dtype=np.float64):
    a = rgb.astype(dtype)
    if rgb.dtype.kind == "u":
        a /= np.iinfo(rgb.dtype).max
    else:
        np.clip(a, 0, 1, out=a)
    if space == "yuv":
        return a @ YUV.T.astype(dtype)
    linear = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
    xyz = linear @ XYZ.T.astype(dtype)
    if space == "xyz":
        return xyz
    t = xyz / WHITE.astype(dtype)
    f = np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


def inverse(src, space, dtype=np.float64):
    a = src.astype(dtype, copy=False)
    if space == "yuv":
        return np.clip(a @ RGB_YUV.T.astype(dtype), 0, 1)
    if space == "lab":
        light, green, blue = np.moveaxis(a, -1, 0)
        y = (light + 16) / 116
        f = np.stack((y + green / 500, y, y - blue / 200), axis=-1)
        a = WHITE.astype(dtype) * np.where(f > 6/29, f**3, (116*f - 16) * (27/24389))
    c = a @ RGB_XYZ.T.astype(dtype)
    np.clip(c, 0, 1, out=c)
    return np.where(c <= .0031308, 12.92*c, 1.055*c**(1/2.4) - .055)


def distance(a, b):
    return np.linalg.norm(a - b, axis=-1)
