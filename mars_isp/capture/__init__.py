"""Camera capture backends (Aravis, GenTL) and live stream helpers."""
from __future__ import annotations

from mars_isp.capture.aravis import (
    AravisBackend,
    AravisCamera,
    AravisError,
    AravisFrame,
    AravisStream,
    NativeBayerStream,
    discover,
)
from mars_isp.capture.gentl import (
    GentlAravis,
    GentlBuffer,
    GentlCamera,
    GentlStream,
    discover_cti_files,
    prefer_usb_cti,
    register_cti_dirs,
    set_log_fn as set_gentl_log_fn,
)
from mars_isp.capture.stream import (
    LatestFramePipeline,
    PlanePool,
    acquire_stream_plane,
    copy_stream_plane,
    crop_roi,
    crop_roi_with_norm,
    embed_jpeg_roi_tag,
    extract_jpeg_roi_tag,
    flip_roi_norm,
    parse_stream_roi,
    release_stream_plane,
)

__all__ = [
    "AravisBackend",
    "AravisCamera",
    "AravisError",
    "AravisFrame",
    "AravisStream",
    "NativeBayerStream",
    "discover",
    "GentlAravis",
    "GentlBuffer",
    "GentlCamera",
    "GentlStream",
    "discover_cti_files",
    "prefer_usb_cti",
    "register_cti_dirs",
    "set_gentl_log_fn",
    "LatestFramePipeline",
    "PlanePool",
    "acquire_stream_plane",
    "copy_stream_plane",
    "release_stream_plane",
    "parse_stream_roi",
    "flip_roi_norm",
    "crop_roi",
    "crop_roi_with_norm",
    "embed_jpeg_roi_tag",
    "extract_jpeg_roi_tag",
]
