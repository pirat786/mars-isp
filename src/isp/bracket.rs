//! Registered linear exposure brackets and same-site temporal RAW filtering.
use crate::{SampleConvert, ffi_slice, ffi_slice_mut, parallel_rows_mut};

fn merge<T: SampleConvert>(
    frames: &[&[T]], dst: &mut [f32], times: &[f64], reference: usize,
    channels: usize, white: f64, motion: f64, fusion: bool,
) {
    let count = dst.len() / channels;
    let factors: Vec<_> = times.iter().map(|t| times[reference] / t).collect();
    parallel_rows_mut(dst, channels, count, count, 32_768, |start, chunk| {
        for (j, pixel) in chunk.chunks_exact_mut(channels).enumerate() {
            let i = (start + j) * channels;
            let anchor = &frames[reference][i..i + channels];
            let mut sum = [0.0; 3];
            let mut total = 0.0;
            for (frame, &factor) in frames.iter().zip(&factors) {
                let mut values = [0.0_f64; 3];
                let mut peak = 0.0_f64;
                let mut diff = 0.0_f64;
                for c in 0..channels {
                    let v = (f64::from(frame[i + c].to_f32()) / white).min(1.0);
                    let a = (f64::from(anchor[c].to_f32()) / white).min(1.0);
                    // Compare in the brighter exposure, including its saturation.
                    let error = if factor >= 1.0 {
                        (v * factor).min(1.0) - a
                    } else {
                        v - (a / factor).min(1.0)
                    };
                    diff = diff.max(error.abs());
                    peak = peak.max(v);
                    values[c] = if fusion { v } else { v * factor };
                }
                if diff > motion { continue; }
                let weight = peak * (1.0 - peak);
                total += weight;
                for c in 0..channels { sum[c] += values[c] * weight; }
            }
            for c in 0..channels {
                pixel[c] = if total > 0.0 { (sum[c] / total) as f32 }
                    else { (f64::from(anchor[c].to_f32()) / white).min(1.0) as f32 };
            }
        }
    });
}

fn temporal<T: SampleConvert>(frames: &[&[T]], out: &mut [T], reference: usize, threshold: f64) {
    let n = out.len();
    parallel_rows_mut(out, 1, n, n, 65_536, |start, chunk| {
        for (j, dst) in chunk.iter_mut().enumerate() {
            let i = start + j;
            let current = f64::from(frames[reference][i].to_f32());
            let mut total = 0.0;
            let mut count = 0;
            for frame in frames {
                let v = f64::from(frame[i].to_f32());
                if (v - current).abs() <= threshold {
                    total += v;
                    count += 1;
                }
            }
            *dst = T::from_f32((total / f64::from(count)).round() as f32);
        }
    });
}

/// # Safety
/// frames points to count packed input buffers, each of pixels * channels samples.
/// times contains count doubles for modes 0 and 1. dst is disjoint and writable
/// for the same sample count, float32 for modes 0/1 and input type for mode 2.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_bracket_v1(
    frames: *const *const u8, count: usize, pixels: usize, channels: usize, bytes: usize,
    times: *const f64, reference: usize, white: f64, threshold: f64, mode: u32, dst: *mut u8,
) -> i32 {
    if count < 2 || reference >= count || pixels == 0 || !matches!(channels, 1 | 3)
        || mode > 2 || !threshold.is_finite() || threshold < 0.0
        || (mode == 2 && (channels != 1 || bytes == 4)) { return -1; }
    let Some(n) = pixels.checked_mul(channels) else { return -1 };
    let Some(pointers) = (unsafe { ffi_slice(frames, count) }) else { return -1 };
    let t = if mode == 2 { &[][..] } else {
        let Some(t) = (unsafe { ffi_slice(times, count) }) else { return -1 };
        if !white.is_finite() || white <= 0.0 || threshold > 1.0
            || t.iter().any(|&v| !v.is_finite() || v <= 0.0
                || !(1e-12..=1e12).contains(&(t[reference] / v))) { return -1; }
        t
    };
    macro_rules! run {
        ($ty:ty) => {{
            let mut inputs = Vec::with_capacity(count);
            for &ptr in pointers {
                let Some(src) = (unsafe { ffi_slice(ptr.cast::<$ty>(), n) }) else { return -1 };
                if bytes == 4 && src.iter().any(|x| !x.to_f32().is_finite() || x.to_f32() < 0.0) {
                    return -1;
                }
                inputs.push(src);
            }
            if mode == 2 {
                let Some(out) = (unsafe { ffi_slice_mut(dst.cast::<$ty>(), n) }) else { return -1 };
                temporal(&inputs, out, reference, threshold);
            } else {
                let Some(out) = (unsafe { ffi_slice_mut(dst.cast::<f32>(), n) }) else { return -1 };
                merge(&inputs, out, t, reference, channels, white, threshold, mode == 1);
            }
        }};
    }
    match bytes { 1 => run!(u8), 2 => run!(u16), 4 => run!(f32), _ => return -1 }
    0
}

/// # Safety
/// src and dst are disjoint float32 linear RGB images, dst is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_local_tone_map_v1(
    src: *const f32, dst: *mut f32, w: usize, h: usize, sigma: f32, shadows: f32, shoulder: f32,
) -> i32 {
    let Some(n) = crate::checked_samples(w, h, 3) else { return -1 };
    let Some(src) = (unsafe { ffi_slice(src, n) }) else { return -1 };
    let Some(dst) = (unsafe { ffi_slice_mut(dst, n) }) else { return -1 };
    if !(0.05..=128.0).contains(&sigma) || !(0.0..=16.0).contains(&shadows)
        || !(0.0..=16.0).contains(&shoulder)
        || src.iter().any(|&v| !v.is_finite() || v < 0.0) { return -1; }
    let mut luma = vec![0.0; w * h];
    let mut base = vec![0.0; w * h];
    if shadows > 0.0 {
        for (p, l) in src.chunks_exact(3).zip(&mut luma) {
            *l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).min(1.0);
        }
        crate::cv::gaussian_blur_f32_plane(&luma, &mut base, w, h, sigma);
    }
    let count = w * h;
    parallel_rows_mut(dst, 3, count, count, 65_536, |start, block| {
        for (j, out) in block.chunks_exact_mut(3).enumerate() {
            let i = start + j;
            let p = &src[3*i..3*i+3];
            let peak = f64::from(p[0].max(p[1]).max(p[2]));
            let lift = 1.0 + f64::from(shadows) / (1.0 + 8.0 * f64::from(base[i]));
            let gain = lift / (1.0 + f64::from(shoulder) * peak * lift).max(peak * lift);
            for c in 0..3 { out[c] = (f64::from(p[c]) * gain) as f32; }
        }
    });
    0
}

#[test]
fn bracket_recovers_clipped_reference_and_rejects_motion() {
    let short = [0.5f32, 0.0];
    let long = [1.0f32, 0.6];
    let mut dst = [0.0; 2];
    merge(&[&short, &long], &mut dst, &[1., 4.], 1, 1, 1., 0.05, false);
    assert_eq!(dst, [2., 0.6]);
    let mut raw = [0; 2];
    temporal(&[&[12u16, 200], &[14, 30]], &mut raw, 1, 5.);
    assert_eq!(raw, [13, 30]);
}
