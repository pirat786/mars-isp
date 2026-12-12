"""Classical computer-vision operations (filters, masks/thresholds, template matching)."""
from __future__ import annotations

from mars_isp.cv.filters import (
    _morph,
    dilate,
    erode,
    filter2d,
    focus_score,
    gaussian_blur,
    integral,
    laplacian,
    median_blur,
    noise_sigma,
    richardson_lucy,
    sobel,
    temporal_denoise_bgra,
)
from mars_isp.cv.masks import clahe, copy_masked, in_range, threshold
from mars_isp.cv.match import match_template, phase_correlate

__all__ = [
    "clahe",
    "copy_masked",
    "dilate",
    "erode",
    "filter2d",
    "focus_score",
    "gaussian_blur",
    "in_range",
    "integral",
    "laplacian",
    "match_template", "phase_correlate",
    "median_blur",
    "noise_sigma",
    "richardson_lucy",
    "sobel",
    "temporal_denoise_bgra",
    "threshold",
]
