//! Strip and panorama stitching core (ported from corestitch) with C-ABI exports.

pub mod align;
pub mod blend;
pub mod image;
pub mod pipeline;
mod pyramid;
mod ring;
mod quality;
mod stream;
pub use quality::{mars_isp_stitch_quality_v1, FrameQuality, QualityLimits};
pub use ring::{mars_isp_close_panorama_v1, mars_isp_estimate_rotation_v1};
pub use pyramid::{mars_isp_stitch_pyramid_v1, PyramidPlacement};
pub mod seam;
pub mod sink;

use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;

pub use align::{
    align_horizontal_sectors_ncc, align_vertical_sectors_ncc, transpose_view, AlignMetric,
    Aligner, Alignment, FixedStepAligner, SadAligner,
};
pub use blend::{
    equalize_vertical_ramp, FeatherBlender, HardCutBlender, OverwriteBlender, RampCurve,
    MultiBandBlender, TwoBandBlender,
};
pub use image::{ImageBuf, ImageView, PixelFormat, StitchError};
pub use pipeline::{Axis, GainMode, StitchConfig, StitchPipeline};
pub use seam::stitch_vertical_dp_seam;
pub use sink::{FrameSink, MemoryCanvas, StreamingPngSink, StreamingRawSink};

#[repr(C)]
pub struct MarsStitchFrame {
    pub data: *const u8,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub format: u32,
}

#[repr(C)]
pub struct MarsStitchResult {
    pub data: *mut u8,
    pub len: usize,
    pub width: usize,
    pub height: usize,
    pub format: u32,
    pub status: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MarsStitchAlignment {
    pub dx: isize,
    pub dy: isize,
    pub confidence: f32,
    pub status: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MarsStitchConfig {
    pub curve: i32,
    pub blend_width: isize,
    pub low_band_width: isize,
    pub axis: i32,
    pub gain_match: i32,
    pub gain_mode: i32,
    pub gain_clamp_min: f32,
    pub gain_clamp_max: f32,
}

impl Default for MarsStitchConfig {
    fn default() -> Self {
        Self {
            curve: 0,
            blend_width: -1,
            low_band_width: -1,
            axis: 0,
            gain_match: 0,
            gain_mode: 0,
            gain_clamp_min: 0.75,
            gain_clamp_max: 1.35,
        }
    }
}

impl MarsStitchResult {
    fn error(code: i32) -> Self {
        Self {
            data: std::ptr::null_mut(),
            len: 0,
            width: 0,
            height: 0,
            format: 0,
            status: code,
        }
    }

    fn from_image(img: ImageBuf) -> Self {
        let boxed = img.data.into_boxed_slice();
        let len = boxed.len();
        let ptr = Box::into_raw(boxed) as *mut u8;
        Self {
            data: ptr,
            len,
            width: img.width,
            height: img.height,
            format: img.format.channels() as u32,
            status: 0,
        }
    }
}

fn parse_format(code: u32) -> Option<PixelFormat> {
    match code {
        1 => Some(PixelFormat::Gray8),
        3 => Some(PixelFormat::Rgb8),
        4 => Some(PixelFormat::Rgba8),
        _ => None,
    }
}

fn parse_metric(code: i32) -> AlignMetric {
    match code {
        1 => AlignMetric::ZeroMeanSad,
        2 => AlignMetric::Zncc,
        _ => AlignMetric::Sad,
    }
}

fn parse_curve_name(code: i32) -> &'static str {
    match code {
        1 => "linear",
        2 => "twoband",
        3 => "hard",
        4 => "overwrite",
        5 => "multiband",
        _ => "cosine",
    }
}

fn build_stitch_config(cfg: MarsStitchConfig) -> (StitchConfig, &'static str, Option<usize>, Option<usize>) {
    let mut sc = StitchConfig {
        gain_match: cfg.gain_match != 0,
        gain_mode: if cfg.gain_mode == 1 { GainMode::Rgb } else { GainMode::Luma },
        gain_clamp: (cfg.gain_clamp_min, cfg.gain_clamp_max),
        axis: if cfg.axis == 1 { Axis::Vertical } else { Axis::Horizontal },
        ..StitchConfig::default()
    };
    if sc.gain_clamp.0 <= 0.0 || sc.gain_clamp.1 < sc.gain_clamp.0 {
        sc.gain_clamp = (0.75, 1.35);
    }
    let blend_width = if cfg.blend_width >= 0 { Some(cfg.blend_width as usize) } else { None };
    let low_band_width = if cfg.low_band_width >= 0 { Some(cfg.low_band_width as usize) } else { None };
    (sc, parse_curve_name(cfg.curve), blend_width, low_band_width)
}

unsafe fn collect_views<'a>(
    frames: *const MarsStitchFrame,
    frame_count: usize,
) -> Result<Vec<ImageView<'a>>, i32> {
    if frames.is_null() || frame_count == 0 {
        return Err(-1);
    }
    let raw_frames = unsafe { crate::ffi_slice(frames, frame_count) }.ok_or(-1)?;
    let mut views = Vec::with_capacity(frame_count);
    for f in raw_frames {
        if f.data.is_null() || f.width == 0 || f.height == 0 {
            return Err(-2);
        }
        let fmt = parse_format(f.format).ok_or(-3)?;
        let min_row = f.width.checked_mul(fmt.channels()).ok_or(-2)?;
        let stride = if f.stride == 0 { min_row } else { f.stride };
        if stride < min_row {
            return Err(-2);
        }
        let total = stride
            .checked_mul(f.height - 1)
            .and_then(|v| v.checked_add(min_row))
            .ok_or(-2)?;
        let bytes = unsafe { crate::ffi_slice(f.data, total) }.ok_or(-2)?;
        let view = ImageView::with_stride(f.width, f.height, stride, fmt, bytes).map_err(|_| -4)?;
        views.push(view);
    }
    Ok(views)
}

fn dispatch_stitch_into<A: Aligner, S: FrameSink>(
    views: &[ImageView<'_>],
    aligner: A,
    sink: &mut S,
    curve: &str,
    blend_width: Option<usize>,
    low_band_width: Option<usize>,
    cfg: StitchConfig,
) -> Result<Vec<Alignment>, StitchError> {
    let ramp = match curve {
        "linear" => RampCurve::Linear,
        _ => RampCurve::Cosine,
    };
    match curve {
        "multiband" => StitchPipeline::new(
            aligner,
            MultiBandBlender::new(low_band_width.unwrap_or(32), blend_width.unwrap_or(8)),
            cfg,
        )
        .stitch_into(views, sink),
        "twoband" => StitchPipeline::new(
            aligner,
            TwoBandBlender::new(low_band_width.unwrap_or(32), blend_width.unwrap_or(8)),
            cfg,
        )
        .stitch_into(views, sink),
        "overwrite" => StitchPipeline::new(aligner, OverwriteBlender, cfg).stitch_into(views, sink),
        "hard" => StitchPipeline::new(aligner, FeatherBlender::with_max_width(ramp, 0), cfg)
            .stitch_into(views, sink),
        _ => {
            let blender = match blend_width {
                Some(bw) => FeatherBlender::with_max_width(ramp, bw),
                None => FeatherBlender::new(ramp),
            };
            StitchPipeline::new(aligner, blender, cfg).stitch_into(views, sink)
        }
    }
}

fn run_stitch_to_memory<A: Aligner>(
    views: &[ImageView<'_>],
    aligner: A,
    curve: &str,
    blend_width: Option<usize>,
    low_band_width: Option<usize>,
    cfg: StitchConfig,
) -> Result<(ImageBuf, Vec<Alignment>), StitchError> {
    let mut canvas = MemoryCanvas::new();
    let alignments = dispatch_stitch_into(views, aligner, &mut canvas, curve, blend_width, low_band_width, cfg)?;
    Ok((canvas.into_image()?, alignments))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_free_v1(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    unsafe {
        let slice_ptr = core::ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice_ptr));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_fixed_v1(
    frames: *const MarsStitchFrame,
    frame_count: usize,
    dx: isize,
    dy: isize,
    cfg_ptr: *const MarsStitchConfig,
) -> MarsStitchResult {
    let views = match unsafe { collect_views(frames, frame_count) } {
        Ok(v) => v,
        Err(code) => return MarsStitchResult::error(code),
    };
    let raw_cfg = if cfg_ptr.is_null() { MarsStitchConfig::default() } else { unsafe { *cfg_ptr } };
    let (cfg, curve, bw, lbw) = build_stitch_config(raw_cfg);
    match run_stitch_to_memory(&views, FixedStepAligner::new(dx, dy), curve, bw, lbw, cfg) {
        Ok((img, _)) => MarsStitchResult::from_image(img),
        Err(_) => MarsStitchResult::error(-5),
    }
}

trait FileFrameSink: FrameSink + Sized {
    fn create_file(path: &str) -> Result<Self, image::StitchError>;
    fn finish_file(&mut self) -> Result<(), image::StitchError>;
    fn dims(&self) -> (usize, usize, Option<PixelFormat>);
}

impl FileFrameSink for StreamingPngSink {
    fn create_file(path: &str) -> Result<Self, image::StitchError> { Self::create(path) }
    fn finish_file(&mut self) -> Result<(), image::StitchError> { self.flush() }
    fn dims(&self) -> (usize, usize, Option<PixelFormat>) { self.dimensions() }
}

impl FileFrameSink for StreamingRawSink {
    fn create_file(path: &str) -> Result<Self, image::StitchError> { Self::create(path) }
    fn finish_file(&mut self) -> Result<(), image::StitchError> { self.flush() }
    fn dims(&self) -> (usize, usize, Option<PixelFormat>) { self.dimensions() }
}

#[allow(clippy::too_many_arguments)]
unsafe fn stitch_fixed_to_file_common<S: FileFrameSink>(
    frames: *const MarsStitchFrame,
    frame_count: usize,
    out_path: *const c_char,
    dx: isize,
    dy: isize,
    cfg_ptr: *const MarsStitchConfig,
    out_w: *mut usize,
    out_h: *mut usize,
    out_ch: *mut usize,
) -> i32 {
    if out_path.is_null() {
        return -1;
    }
    let path_str = match unsafe { CStr::from_ptr(out_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let views = match unsafe { collect_views(frames, frame_count) } {
        Ok(v) => v,
        Err(code) => return code,
    };
    let raw_cfg = if cfg_ptr.is_null() { MarsStitchConfig::default() } else { unsafe { *cfg_ptr } };
    let (cfg, curve, bw, lbw) = build_stitch_config(raw_cfg);

    let mut sink = match S::create_file(path_str) {
        Ok(s) => s,
        Err(_) => return -6,
    };
    if dispatch_stitch_into(&views, FixedStepAligner::new(dx, dy), &mut sink, curve, bw, lbw, cfg).is_err() {
        return -5;
    }
    if sink.finish_file().is_err() {
        return -6;
    }
    let (w, h, fmt) = sink.dims();
    let ch = fmt.map(|f| f.channels()).unwrap_or(0);
    unsafe {
        if !out_w.is_null() { *out_w = w; }
        if !out_h.is_null() { *out_h = h; }
        if !out_ch.is_null() { *out_ch = ch; }
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_fixed_to_png_v1(
    frames: *const MarsStitchFrame,
    frame_count: usize,
    out_path: *const c_char,
    dx: isize,
    dy: isize,
    cfg_ptr: *const MarsStitchConfig,
    out_w: *mut usize,
    out_h: *mut usize,
    out_ch: *mut usize,
) -> i32 {
    unsafe {
        stitch_fixed_to_file_common::<StreamingPngSink>(
            frames, frame_count, out_path, dx, dy, cfg_ptr, out_w, out_h, out_ch,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_fixed_to_raw_v1(
    frames: *const MarsStitchFrame,
    frame_count: usize,
    out_path: *const c_char,
    dx: isize,
    dy: isize,
    cfg_ptr: *const MarsStitchConfig,
    out_w: *mut usize,
    out_h: *mut usize,
    out_ch: *mut usize,
) -> i32 {
    unsafe {
        stitch_fixed_to_file_common::<StreamingRawSink>(
            frames, frame_count, out_path, dx, dy, cfg_ptr, out_w, out_h, out_ch,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_sad_v1(
    frames: *const MarsStitchFrame,
    frame_count: usize,
    min_overlap_x: usize,
    max_overlap_x: usize,
    max_dy: isize,
    stride_step: usize,
    metric: i32,
    roi_margin: f32,
    coarse_to_fine: i32,
    min_confidence: f32,
    cfg_ptr: *const MarsStitchConfig,
    out_alignments: *mut MarsStitchAlignment,
    out_alignments_cap: usize,
) -> MarsStitchResult {
    let views = match unsafe { collect_views(frames, frame_count) } {
        Ok(v) => v,
        Err(code) => return MarsStitchResult::error(code),
    };
    let raw_cfg = if cfg_ptr.is_null() { MarsStitchConfig::default() } else { unsafe { *cfg_ptr } };
    let (mut cfg, curve, bw, lbw) = build_stitch_config(raw_cfg);
    let aligner = SadAligner {
        min_overlap_x,
        max_overlap_x,
        max_dy,
        stride_step,
        metric: parse_metric(metric),
        roi_margin,
        coarse_to_fine: coarse_to_fine != 0,
        min_confidence,
    };

    let res = if cfg.axis == Axis::Horizontal {
        run_stitch_to_memory(&views, aligner, curve, bw, lbw, cfg)
    } else {
        let transposed: Result<Vec<ImageBuf>, StitchError> = views.iter().copied().map(transpose_view).collect();
        match transposed {
            Ok(t_bufs) => {
                let t_views: Vec<ImageView<'_>> = t_bufs.iter().map(ImageBuf::as_view).collect();
                cfg.axis = Axis::Horizontal;
                run_stitch_to_memory(&t_views, aligner, curve, bw, lbw, cfg).and_then(|(stitched_t, als)| {
                    let img = transpose_view(stitched_t.as_view())?;
                    let mapped = als
                        .into_iter()
                        .map(|a| Alignment { dx: a.dy, dy: a.dx, confidence: a.confidence })
                        .collect();
                    Ok((img, mapped))
                })
            }
            Err(e) => Err(e),
        }
    };

    match res {
        Ok((img, als)) => {
            if !out_alignments.is_null() && out_alignments_cap > 0 {
                let n = als.len().min(out_alignments_cap);
                let out_slice = unsafe { slice::from_raw_parts_mut(out_alignments, n) };
                for (i, a) in als.into_iter().take(n).enumerate() {
                    out_slice[i] = MarsStitchAlignment {
                        dx: a.dx,
                        dy: a.dy,
                        confidence: a.confidence,
                        status: 0,
                    };
                }
            }
            MarsStitchResult::from_image(img)
        }
        Err(_) => MarsStitchResult::error(-5),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_placed_v1(
    frames: *const MarsStitchFrame,
    placements_xy: *const isize,
    frame_count: usize,
    cfg_ptr: *const MarsStitchConfig,
) -> MarsStitchResult {
    if placements_xy.is_null() || frame_count == 0 {
        return MarsStitchResult::error(-1);
    }
    let views = match unsafe { collect_views(frames, frame_count) } {
        Ok(v) => v,
        Err(code) => return MarsStitchResult::error(code),
    };
    let coords_raw = unsafe { slice::from_raw_parts(placements_xy, frame_count * 2) };
    let placements: Vec<(isize, isize)> = coords_raw.as_chunks::<2>().0.iter().map(|c| (c[0], c[1])).collect();
    let raw_cfg = if cfg_ptr.is_null() { MarsStitchConfig::default() } else { unsafe { *cfg_ptr } };
    let (cfg, curve, bw, lbw) = build_stitch_config(raw_cfg);
    let ramp = if curve == "linear" { RampCurve::Linear } else { RampCurve::Cosine };

    let res = match curve {
        "hard" => StitchPipeline::new(FixedStepAligner::new(0, 0), HardCutBlender, cfg)
            .stitch_placed_to_memory(&views, &placements),
        "overwrite" => StitchPipeline::new(FixedStepAligner::new(0, 0), OverwriteBlender, cfg)
            .stitch_placed_to_memory(&views, &placements),
        "multiband" => StitchPipeline::new(
            FixedStepAligner::new(0, 0),
            MultiBandBlender::new(lbw.unwrap_or(32), bw.unwrap_or(8)),
            cfg,
        )
        .stitch_placed_to_memory(&views, &placements),
        "twoband" => StitchPipeline::new(
            FixedStepAligner::new(0, 0),
            TwoBandBlender::new(lbw.unwrap_or(32), bw.unwrap_or(8)),
            cfg,
        )
        .stitch_placed_to_memory(&views, &placements),
        _ => {
            let blender = match bw {
                Some(w) => FeatherBlender::with_max_width(ramp, w),
                None => FeatherBlender::new(ramp),
            };
            StitchPipeline::new(FixedStepAligner::new(0, 0), blender, cfg)
                .stitch_placed_to_memory(&views, &placements)
        }
    };
    match res {
        Ok(img) => MarsStitchResult::from_image(img),
        Err(_) => MarsStitchResult::error(-5),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_align_sad_v1(
    prev: MarsStitchFrame,
    next: MarsStitchFrame,
    min_overlap_x: usize,
    max_overlap_x: usize,
    max_dy: isize,
    stride_step: usize,
    axis: i32,
    metric: i32,
    roi_margin: f32,
    coarse_to_fine: i32,
) -> MarsStitchAlignment {
    let frames = [prev, next];
    let views = match unsafe { collect_views(frames.as_ptr(), 2) } {
        Ok(v) => v,
        Err(code) => return MarsStitchAlignment { dx: 0, dy: 0, confidence: 0.0, status: code },
    };
    let aligner = SadAligner {
        min_overlap_x,
        max_overlap_x,
        max_dy,
        stride_step,
        metric: parse_metric(metric),
        roi_margin,
        coarse_to_fine: coarse_to_fine != 0,
        min_confidence: 0.0,
    };
    let res = if axis == 0 {
        aligner.align(views[0], views[1])
    } else {
        transpose_view(views[0]).and_then(|pt| {
            let nt = transpose_view(views[1])?;
            let r = aligner.align(pt.as_view(), nt.as_view())?;
            Ok(Alignment { dx: r.dy, dy: r.dx, confidence: r.confidence })
        })
    };
    match res {
        Ok(a) => MarsStitchAlignment { dx: a.dx, dy: a.dy, confidence: a.confidence, status: 0 },
        Err(_) => MarsStitchAlignment { dx: 0, dy: 0, confidence: 0.0, status: -5 },
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_equalize_ramp_v1(
    strip: MarsStitchFrame,
    tail: MarsStitchFrame,
    smooth_radius: usize,
    gain_min: f32,
    gain_max: f32,
) -> MarsStitchResult {
    let frames = [strip, tail];
    let views = match unsafe { collect_views(frames.as_ptr(), 2) } {
        Ok(v) => v,
        Err(code) => return MarsStitchResult::error(code),
    };
    if views[0].width != views[1].width || views[0].format != views[1].format {
        return MarsStitchResult::error(-4);
    }
    let mut out = match ImageBuf::new(views[0].width, views[0].height, views[0].format) {
        Ok(b) => b,
        Err(_) => return MarsStitchResult::error(-5),
    };
    let ch = views[0].format.channels();
    let row_bytes = views[0].width * ch;
    for y in 0..views[0].height {
        let src_row = &views[0].data[y * views[0].stride..y * views[0].stride + row_bytes];
        let dst_row = &mut out.data[y * row_bytes..(y + 1) * row_bytes];
        dst_row.copy_from_slice(src_row);
    }
    let mut tail_buf = vec![0u8; views[1].height * row_bytes];
    for y in 0..views[1].height {
        let src_row = &views[1].data[y * views[1].stride..y * views[1].stride + row_bytes];
        tail_buf[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src_row);
    }
    equalize_vertical_ramp(
        &mut out.data,
        out.width,
        out.height,
        ch,
        &tail_buf,
        views[1].height,
        smooth_radius,
        (gain_min, gain_max),
    );
    MarsStitchResult::from_image(out)
}

unsafe fn align_sectors_ffi_common(
    a: *const f32,
    rows: usize,
    cols: usize,
    b: *const f32,
    sectors: usize,
    out_a: *mut f32,
    out_b: *mut f32,
    run: impl FnOnce(&[f32], &[f32]) -> (Vec<f32>, Vec<f32>),
) -> i32 {
    if sectors == 0 {
        return -1;
    }
    let Some(len) = crate::checked_samples(rows, cols, 1) else {
        return -1;
    };
    let (Some(a_s), Some(b_s), Some(oa), Some(ob)) = (
        unsafe { crate::ffi_slice(a, len) },
        unsafe { crate::ffi_slice(b, len) },
        unsafe { crate::ffi_slice_mut(out_a, sectors) },
        unsafe { crate::ffi_slice_mut(out_b, sectors) },
    ) else {
        return -1;
    };
    let (va, vb) = run(a_s, b_s);
    let n = va.len().min(sectors);
    oa[..n].copy_from_slice(&va[..n]);
    ob[..n].copy_from_slice(&vb[..n]);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_align_vertical_sectors_v1(
    top: *const f32,
    rows: usize,
    cols: usize,
    bottom: *const f32,
    sectors: usize,
    start_row: usize,
    end_row: usize,
    out_shifts: *mut f32,
    out_nccs: *mut f32,
) -> i32 {
    unsafe {
        align_sectors_ffi_common(top, rows, cols, bottom, sectors, out_shifts, out_nccs, |t, b| {
            align_vertical_sectors_ncc(t, b, rows, cols, sectors, start_row, end_row)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_align_horizontal_sectors_v1(
    sa: *const f32,
    band: usize,
    cols: usize,
    sb: *const f32,
    sectors: usize,
    limit: usize,
    out_dxs: *mut f32,
    out_nccs: *mut f32,
) -> i32 {
    unsafe {
        align_sectors_ffi_common(sa, band, cols, sb, sectors, out_dxs, out_nccs, |a, b| {
            align_horizontal_sectors_ncc(a, b, band, cols, sectors, limit)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_vertical_seam_v1(
    top: MarsStitchFrame,
    bottom: MarsStitchFrame,
    dy: usize,
    feather_radius: usize,
    gain_match: i32,
    gain_min: f32,
    gain_max: f32,
) -> MarsStitchResult {
    let frames = [top, bottom];
    let views = match unsafe { collect_views(frames.as_ptr(), 2) } {
        Ok(v) => v,
        Err(code) => return MarsStitchResult::error(code),
    };
    match stitch_vertical_dp_seam(
        views[0],
        views[1],
        dy,
        feather_radius,
        gain_match != 0,
        (gain_min, gain_max),
    ) {
        Ok(img) => MarsStitchResult::from_image(img),
        Err(_) => MarsStitchResult::error(-5),
    }
}
