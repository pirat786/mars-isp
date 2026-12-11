"""Python bindings for the Mars ISP and Aravis native library."""
from __future__ import annotations

import threading

__version__ = "0.10.1"

from mars_isp._ffi import (
    NativeUnavailableError,
    _load_native_mars_library,
    _load_stream_isp,
    get_num_threads,
    info,
    set_num_threads,
    simd_caps,
)
from mars_isp.aravis import (
    AravisBackend,
    AravisCamera,
    AravisError,
    AravisFrame,
    AravisStream,
    NativeBayerStream,
    discover,
)
from mars_isp.ops import (
    _stream_isp_checking,
    _stream_isp_key,
    _stream_isp_valid,
    _verify_stream_isp,
    abi_version,
    align_sad,
    apply_preview,
    auto_wb_lift,
    available,
    bayer8_stream_color,
    bayer_cells,
    black_level,
    blend_feather,
    correct_defect_pixels,
    defringe,
    demosaic,
    denoise_bayer,
    denoise_chroma,
    dilate,
    encode_jpeg,
    encode_png,
    encode_png16_gray,
    compress_strip_bgr,
    erode,
    estimate_cfa_black,
    finish_still_rgb,
    flip_rgb,
    frame_stats,
    gaussian_blur,
    hotpix_cfa,
    lsc_mesh,
    mask_ring,
    neutralize_clipped,
    noise_sigma,
    polar_unwrap,
    preview_tables,
    radial_shade,
    remap,
    resize,
    richardson_lucy,
    rotate,
    save_jpeg,
    save_png,
    sharpen_y,
    sobel,
    srgb_lut,
    temporal_denoise_bgra,
    try_apply,
    unpack_mono10,
)
from mars_isp.dng import write_dng
from mars_isp.optics import (
    build_borehole_unwrap_maps,
    build_borehole_wall_maps,
    build_fisheye_undistort_maps,
    rho_per_focal,
    theta_from_rho_per_focal,
)
from mars_isp.gentl import (
    GentlAravis,
    GentlBuffer,
    GentlCamera,
    GentlStream,
    discover_cti_files,
    prefer_usb_cti,
    register_cti_dirs,
    set_log_fn as set_gentl_log_fn,
)
from mars_isp.pipeline import (
    DEMOSAIC_METHODS,
    POST_STEPS,
    RAW_STEPS,
    IspPipeline,
    IspWorkspace,
    apply_step,
    available_steps,
)
from mars_isp import stitch
from mars_isp.raw import RawStacker, build_defect_map, load_defect_map
from mars_isp.stream import (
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
    "__version__", "NativeUnavailableError", "set_num_threads", "get_num_threads", "simd_caps", "info",
    "available", "abi_version", "discover", "NativeBayerStream", "try_apply", "bayer8_stream_color",
    "black_level", "estimate_cfa_black", "demosaic", "unpack_mono10", "bayer_cells", "correct_defect_pixels",
    "hotpix_cfa", "denoise_bayer", "sharpen_y", "lsc_mesh", "frame_stats",
    "remap", "polar_unwrap", "resize", "rotate", "align_sad", "blend_feather",
    "gaussian_blur", "sobel", "erode", "dilate", "richardson_lucy", "noise_sigma", "temporal_denoise_bgra",
    "finish_still_rgb", "srgb_lut", "defringe", "denoise_chroma", "radial_shade", "mask_ring",
    "flip_rgb", "auto_wb_lift", "encode_png", "save_png", "encode_png16_gray", "compress_strip_bgr", "neutralize_clipped",
    "IspPipeline", "IspWorkspace", "apply_step", "available_steps", "RAW_STEPS", "POST_STEPS", "DEMOSAIC_METHODS",
    "preview_tables", "apply_preview",
    "AravisBackend", "AravisCamera", "AravisError", "AravisFrame", "AravisStream", "encode_jpeg", "save_jpeg",
    "GentlAravis", "GentlBuffer", "GentlCamera", "GentlStream", "discover_cti_files", "prefer_usb_cti", "register_cti_dirs", "set_gentl_log_fn",
    "RawStacker", "build_defect_map", "load_defect_map", "write_dng",
    "LatestFramePipeline", "PlanePool", "acquire_stream_plane", "copy_stream_plane", "release_stream_plane",
    "parse_stream_roi", "flip_roi_norm", "crop_roi", "crop_roi_with_norm", "embed_jpeg_roi_tag", "extract_jpeg_roi_tag",
    "rho_per_focal", "theta_from_rho_per_focal",
    "build_fisheye_undistort_maps", "build_borehole_unwrap_maps", "build_borehole_wall_maps",
    "stitch",
]
