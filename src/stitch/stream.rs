use super::*;
use blend::Blender;
use pipeline::SeriesGain;

type Next = unsafe extern "C" fn(*mut MarsStitchFrame, *mut usize) -> i32;

/// Pull one frame at a time. The callback owns its bytes until the next call.
/// Returns 1 for a frame, 0 at EOF and a negative status to abort.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_stream_v1(
    path: *const c_char, png: i32, length: usize, config: *const MarsStitchConfig,
    next: Option<Next>,
) -> i32 {
    let Some(next) = next else { return -1 };
    if path.is_null() || config.is_null() || length == 0 || length > isize::MAX as usize {
        return -1;
    }
    let Ok(path) = unsafe { CStr::from_ptr(path) }.to_str() else { return -1 };
    let config = unsafe { *config };
    if !config.gain_clamp_min.is_finite() || !config.gain_clamp_max.is_finite() {
        return -1;
    }
    let result = if png != 0 {
        run::<StreamingPngSink>(path, length, config, next)
    } else {
        run::<StreamingRawSink>(path, length, config, next)
    };
    result.err().unwrap_or(0)
}

fn run<S: FileFrameSink>(path: &str, length: usize, raw: MarsStitchConfig, next: Next) -> Result<(), i32> {
    let (cfg, curve, bw, lw) = build_stitch_config(raw);
    let blender: Box<dyn Blender> = match curve {
        "multiband" => Box::new(MultiBandBlender::new(lw.unwrap_or(32), bw.unwrap_or(8))),
        "twoband" => Box::new(TwoBandBlender::new(lw.unwrap_or(32), bw.unwrap_or(8))),
        "hard" => Box::new(FeatherBlender::with_max_width(RampCurve::Cosine, 0)),
        "overwrite" => Box::new(OverwriteBlender),
        _ => {
            let ramp = if curve == "linear" { RampCurve::Linear } else { RampCurve::Cosine };
            Box::new(match bw {
                Some(w) => FeatherBlender::with_max_width(ramp, w),
                None => FeatherBlender::new(ramp),
            })
        }
    };
    let vertical = cfg.axis == Axis::Vertical;
    let mut sink = S::create_file(path).map_err(|_| -5)?;
    let mut previous: Option<ImageBuf> = None;
    let mut series = SeriesGain::new();
    let mut shape = None;
    let mut last = 0;
    let mut end = 0;
    loop {
        let mut frame = MarsStitchFrame {
            data: std::ptr::null(), width: 0, height: 0, stride: 0, format: 0,
        };
        let mut pos = 0;
        match unsafe { next(&mut frame, &mut pos) } {
            0 => break,
            1 => {}
            _ => return Err(-6),
        }
        let view = unsafe { collect_views(&frame, 1) }?[0];
        let (w, h) = (view.width, view.height);
        let size = if vertical { h } else { w };
        let new_end = pos.checked_add(size).filter(|&v| v <= length).ok_or(-4)?;
        if pos > end || (shape.is_some() && pos <= last) { return Err(-4); }
        let dims = (w, h, view.format);
        if let Some(expected) = shape {
            if dims != expected { return Err(-3); }
        } else {
            let (cw, ch) = if vertical { (w, length) } else { (length, h) };
            cw.checked_mul(ch).and_then(|v| v.checked_mul(view.format.channels()))
                .filter(|&n| n <= isize::MAX as usize).ok_or(-4)?;
            if cw > u32::MAX as usize || ch > u32::MAX as usize { return Err(-4); }
            sink.init(cw, ch, view.format).map_err(|_| -5)?;
            shape = Some(dims);
        }
        let overlap = end - pos;
        let corrected = series.apply(cfg, previous.as_ref().map(ImageBuf::as_view), view, overlap, 0, 0)
            .map_err(|_| -3)?;
        if vertical {
            sink.blit_frame_vertical(corrected, 0, pos as isize, overlap, &*blender)
        } else {
            sink.blit_frame(corrected, pos as isize, 0, overlap, &*blender)
        }.map_err(|_| -5)?;
        if cfg.gain_match {
            if previous.is_none() {
                previous = Some(ImageBuf::new(w, h, view.format).map_err(|_| -3)?);
            }
            let mut saved = previous.as_mut().unwrap().as_mut();
            for y in 0..h { saved.row_mut(y).copy_from_slice(view.row(y)); }
        }
        last = pos;
        end = new_end;
    }
    if end != length { return Err(-4); }
    sink.finish_file().map_err(|_| -5)
}
