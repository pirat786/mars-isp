//! Pre-alignment quality checks on the original, unwarped strip frames.
use super::{ImageView, MarsStitchFrame, collect_views, pyramid::gray_sample};
use crate::{ffi_slice, ffi_slice_mut, mars_isp_frame_stats_v2, mars_isp_laplacian_v1};

const LOW_FOCUS: u32 = 1;
const OVEREXPOSED: u32 = 2;
const UNDEREXPOSED: u32 = 4;
const DUPLICATE: u32 = 8;

#[repr(C)]
pub struct QualityLimits {
    pub min_focus: f64,
    pub min_focus_ratio: f64,
    pub min_mean: f64,
    pub max_mean: f64,
    pub max_clipped_pct: f64,
    pub max_dark_pct: f64,
    pub duplicate_mae: f64,
    pub lookback: usize,
}

impl QualityLimits {
    fn valid(&self) -> bool {
        self.min_focus.is_finite() && self.min_focus >= 0.0
            && (0.0..=1.0).contains(&self.min_focus_ratio)
            && (0.0..=255.0).contains(&self.min_mean)
            && (self.min_mean..=255.0).contains(&self.max_mean)
            && (0.0..=100.0).contains(&self.max_clipped_pct)
            && (0.0..=100.0).contains(&self.max_dark_pct)
            && (0.0..=255.0).contains(&self.duplicate_mae)
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct FrameQuality {
    pub focus: f64,
    pub focus_threshold: f64,
    pub mean: f64,
    pub clipped_pct: f64,
    pub dark_pct: f64,
    pub mae: f64,
    pub reference: usize,
    pub reasons: u32,
}

fn inspect(view: ImageView<'_>, gray: &mut [u8], limits: &QualityLimits) -> FrameQuality {
    let (w, h) = (view.width, view.height);
    let channels = view.format.channels();
    let data = if channels == 1 && view.stride == w {
        view.data
    } else {
        crate::parallel_rows_mut(gray, w, h, w*h, 65_536, |y0, rows| {
            for (j, dst) in rows.chunks_exact_mut(w).enumerate() {
                let row = view.row(y0 + j);
                for (v, pixel) in dst.iter_mut().zip(row.chunks_exact(channels)) {
                    *v = gray_sample(pixel);
                }
            }
        });
        &*gray
    };
    let opt = crate::settings::current();
    let clip = (opt.bright_level as f32 - 0.5) / 255.0;
    let mut focus = 0.0;
    let mut stats = [0f32; 5];
    // Dimensions and packing were checked; both outputs are independent stack values.
    unsafe {
        mars_isp_laplacian_v1(data.as_ptr(), std::ptr::null_mut(), w, h, 1, &mut focus);
        mars_isp_frame_stats_v2(data.as_ptr(), w, h, 1, 1, 255., clip, 1, &mut stats);
    }
    // Match frame_stats(step=1): omit the outermost pixel on all sides.
    let dark: usize = data[w..w*(h-1)].chunks_exact(w)
        .map(|r| r[1..w-1].iter().filter(|&&v| v <= opt.dark_level as u8).count()).sum();
    let dark_pct = dark as f64 * 100.0 / ((w-2)*(h-2)) as f64;
    let mean = f64::from(stats[2]);
    let clipped_pct = f64::from(stats[3]);
    let mut reasons = 0;
    if focus < limits.min_focus { reasons |= LOW_FOCUS; }
    if mean > limits.max_mean || clipped_pct > limits.max_clipped_pct {
        reasons |= OVEREXPOSED;
    }
    if mean < limits.min_mean || dark_pct > limits.max_dark_pct {
        reasons |= UNDEREXPOSED;
    }
    FrameQuality {
        focus, focus_threshold: limits.min_focus, mean, clipped_pct, dark_pct, reasons,
        mae: -1., reference: usize::MAX,
    }
}

// Compare color samples directly. Equal luma alone does not imply a duplicate.
fn difference(a: ImageView<'_>, b: ImageView<'_>) -> f64 {
    let c = a.format.channels();
    let mut total = 0u64;
    for y in 0..a.height {
        let (x, z) = (a.row(y), b.row(y));
        if c == 4 {
            for (p, q) in x.chunks_exact(4).zip(z.chunks_exact(4)) {
                for k in 0..3 {
                    total += u64::from(p[k].abs_diff(q[k]));
                }
            }
        } else {
            total += x.iter().zip(z).map(|(&l, &r)| u64::from(l.abs_diff(r))).sum::<u64>();
        }
    }
    total as f64 / (a.width*a.height*c.min(3)) as f64
}

fn evaluate(views: &[ImageView<'_>], limits: &QualityLimits, out: &mut [FrameQuality]) {
    let first = views[0];
    let packed_gray = first.format.channels() == 1 && views.iter().all(|v| v.stride == v.width);
    let mut gray = if packed_gray { Vec::new() } else { vec![0; first.width*first.height] };
    for (&view, row) in views.iter().zip(out.iter_mut()) {
        *row = inspect(view, &mut gray, limits);
    }
    // A series-relative threshold catches directional blur in textured scenes.
    // Exclude obviously unfocused and badly exposed frames from the baseline.
    let mut baseline: Vec<_> = out.iter().filter(|r| r.reasons == 0)
        .map(|r| r.focus).collect();
    baseline.sort_unstable_by(f64::total_cmp);
    let n = baseline.len();
    let typical = if n == 0 { 0.0 } else {
        (baseline[(n-1)/2] + baseline[n/2]) * 0.5
    };
    let threshold = limits.min_focus.max(typical * limits.min_focus_ratio);
    let mut accepted = std::collections::VecDeque::new();
    for (i, (&v, row)) in views.iter().zip(out.iter_mut()).enumerate() {
        row.focus_threshold = threshold;
        if row.focus < threshold { row.reasons |= LOW_FOCUS; }
        for &j in accepted.iter().rev() {
            let error = difference(v, views[j]);
            if row.mae < 0. || error < row.mae {
                row.reference = j;
                row.mae = error;
            }
            if error == 0. { break; }
        }
        if row.mae >= 0. && row.mae <= limits.duplicate_mae {
            row.reasons |= DUPLICATE;
        }
        if row.reasons == 0 && limits.lookback > 0 {
            if accepted.len() == limits.lookback { accepted.pop_front(); }
            accepted.push_back(i);
        }
    }
}

/// # Safety
/// Supply count readable frame descriptors, valid row storage, one limits
/// structure, and a separate writable array of count FrameQuality entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_quality_v1(
    frames: *const MarsStitchFrame, count: usize, limits: *const QualityLimits,
    out: *mut FrameQuality,
) -> i32 {
    let Some([limits]) = (unsafe { ffi_slice(limits, 1) }) else { return -1 };
    if count == 0 || !limits.valid() { return -1; }
    let Ok(views) = (unsafe { collect_views(frames, count) }) else { return -1 };
    let first = views[0];
    if first.width < 3 || first.height < 3 || views.iter().any(|v|
        (v.width, v.height, v.format) != (first.width, first.height, first.format)) {
        return -1;
    }
    let Some(rows) = (unsafe { ffi_slice_mut(out, count) }) else { return -1 };
    evaluate(&views, limits, rows);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stitch::PixelFormat;

    fn limits() -> QualityLimits {
        QualityLimits {
            min_focus: 10., min_focus_ratio: 0.15, min_mean: 15., max_mean: 240., max_clipped_pct: 10.,
            max_dark_pct: 60., duplicate_mae: 0., lookback: 2,
        }
    }

    #[test]
    fn padded_rows_and_rejected_predecessor() {
        let mut data = [80u8; 60];
        data[14] = 170;
        let a = ImageView::with_stride(8, 6, 10, PixelFormat::Gray8, &data).unwrap();
        let b = ImageView::new(8, 6, PixelFormat::Gray8, &[0; 48]).unwrap();
        let mut out = [FrameQuality::default(); 3];
        evaluate(&[a, b, a], &limits(), &mut out);
        assert_eq!(out[0].reasons, 0);
        assert_eq!(out[1].reasons, LOW_FOCUS | UNDEREXPOSED);
        assert_eq!(out[2].reasons, DUPLICATE);
        assert_eq!(out[2].reference, 0);
    }

    #[test]
    fn invalid_thresholds_and_empty_input() {
        let mut cfg = limits();
        cfg.min_mean = f64::NAN;
        assert!(!cfg.valid());
        assert_eq!(unsafe {
            mars_isp_stitch_quality_v1(std::ptr::null(), 0, &limits(), std::ptr::null_mut())
        }, -1);
    }
}
