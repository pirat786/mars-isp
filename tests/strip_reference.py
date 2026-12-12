"""Independent NumPy references for local ISP filters."""
import numpy as np


def sharpen(rgb, radius=3, amount=.8, threshold=.02, spike_thresh=0.):
    top = np.iinfo(rgb.dtype).max
    img = rgb.astype(np.float32)
    y = .299 * img[..., 0] + .587 * img[..., 1] + .114 * img[..., 2]
    clean = y
    if spike_thresh:
        patches = np.lib.stride_tricks.sliding_window_view(np.pad(y, 1, mode="edge"), (3, 3))
        median = np.median(patches, axis=(-2, -1))
        clean = np.where(np.abs(y - median) > spike_thresh * (top / 255), median, y)
    size = 2 * radius + 1
    integral = np.pad(np.pad(y, radius, mode="edge"), ((1, 0), (1, 0)))
    integral = integral.cumsum(0, dtype=np.float64).cumsum(1)
    total = integral[size:, size:] + integral[:-size, :-size]
    total -= integral[:-size, size:] + integral[size:, :-size]
    detail = clean - (total / size**2).astype(np.float32)
    boost = np.where(np.abs(detail) > threshold * top, detail * amount, 0)
    delta = (clean + boost).clip(0, top) - y
    return ((img + delta[..., None]).clip(0, top) + .5).astype(rgb.dtype)


def denoise(raw, radius=3, strength=1., white_level=1023.):
    plane = 2 * np.sqrt(raw.astype(np.float32) + .375)
    h, w = raw.shape
    scale = np.float32(.5 / max(.85 * strength, .25)**2)
    total = np.zeros_like(plane)
    weights = np.zeros_like(plane)
    for dy in range(-2 * radius, 2 * radius + 1, 2):
        for dx in range(-2 * radius, 2 * radius + 1, 2):
            if abs(dy) >= h or abs(dx) >= w:
                continue
            dst = np.s_[max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
            src = plane[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)]
            d = src - plane[dst]
            weight = np.exp(-d * d * scale)
            total[dst] += weight * src
            weights[dst] += weight
    value = total / weights
    return ((.25 * value * value - .375).clip(0, min(white_level, np.iinfo(raw.dtype).max)) + .5).astype(raw.dtype)
