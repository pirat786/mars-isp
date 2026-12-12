//! Software-only RAW metering. Frame stats omit the border for focus estimation,
//! while exposure control must include every CFA phase and the complete border.

fn measure<T: Copy + Into<u32>>(
    src: &[T], width: usize, [x, y, w, h]: [usize; 4], threshold: u32,
) -> (f64, f64) {
    let clipped = src.iter().map(|&v| usize::from(v.into() >= threshold)).sum::<usize>();
    let sum = src.chunks_exact(width).skip(y).take(h).map(|row| {
        row[x..x + w].iter().map(|&v| u64::from(v.into())).sum::<u64>()
    }).sum::<u64>();
    (sum as f64 / (w * h) as f64, clipped as f64 / src.len() as f64)
}

fn recommend(mean: f64, clipped: f64, params: [f64; 8]) -> [f64; 4] {
    let [current, min_us, max_us, white, target, _, limit, max_step] = params;
    let brightness = mean / white;
    let mut ev = if mean == 0.0 { max_step } else { (target / brightness).log2() };
    if clipped > limit {
        // A dark ROI cannot override highlight protection in the rest of the frame.
        ev = ev.min(-((clipped - limit) / (1.0 - limit)).sqrt());
    }
    let next = (current * ev.clamp(-max_step, max_step).exp2()).clamp(min_us, max_us);
    [next, (next / current).log2(), brightness, clipped]
}

/// # Safety
/// src covers width * height aligned samples. roi, params and result point to
/// disjoint arrays of 4 usize, 8 f64 and 4 writable f64 respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_recommend_exposure_v1(
    src: *const u8, width: usize, height: usize, sample_bytes: usize,
    roi: *const [usize; 4], params: *const [f64; 8], result: *mut [f64; 4],
) -> i32 {
    let Some(n) = crate::checked_samples(width, height, 1) else { return -1 };
    if n as u64 > u64::MAX / 65535 { return -1; }
    let Some([area]) = (unsafe { crate::ffi_slice(roi, 1) }) else { return -1 };
    let rect = *area;
    let Some([p]) = (unsafe { crate::ffi_slice(params, 1) }) else { return -1 };
    let Some([out]) = (unsafe { crate::ffi_slice_mut(result, 1) }) else { return -1 };
    let [x, y, w, h] = rect;
    let [current, min_us, max_us, white, target, clip, limit, step] = *p;
    let full = match sample_bytes { 1 => 255.0, 2 => 65535.0, _ => return -1 };
    if w == 0 || h == 0 || x >= width || y >= height || w > width - x || h > height - y
        || !p.iter().all(|v| v.is_finite()) || min_us <= 0.0 || current < min_us || current > max_us
        || !(1.0..=full).contains(&white) || target <= 0.0 || target > 1.0
        || clip <= 0.0 || clip > 1.0 || !(0.0..=1.0).contains(&limit)
        || !(0.0..=16.0).contains(&step)
    {
        return -1;
    }
    let threshold = (clip * white).ceil() as u32;
    let (mean, clipped) = if sample_bytes == 1 {
        let Some(s) = (unsafe { crate::ffi_slice(src, n) }) else { return -1 };
        measure(s, width, rect, threshold)
    } else {
        let Some(s) = (unsafe { crate::ffi_slice(src.cast::<u16>(), n) }) else { return -1 };
        measure(s, width, rect, threshold)
    };
    *out = recommend(mean, clipped, *p);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_roi_with_clipping_and_limits() {
        let mut p = [1000., 800., 1200., 255., 0.4, 0.98, 0.01, 0.5];
        assert_eq!(recommend(0., 0., p)[0], 1200.);
        assert_eq!(recommend(0., 0.5, p)[0], 800.);
        p[7] = 0.;
        assert_eq!(recommend(255., 1., p)[0], 1000.);
        assert_eq!(measure(&[0u8, 255, 0, 0], 2, [0, 0, 1, 2], 250), (0., 0.25));
    }
}
