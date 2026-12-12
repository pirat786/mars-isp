//! Sensor-space dark subtraction and flat-field normalization by Bayer phase.
use crate::bayer::bayer_colors;

fn phase_means(
    flat: &[f32], dark: Option<&[f32]>, width: usize, colors: [usize; 4],
    white: f64, equalize: bool,
) -> Option<[f64; 4]> {
    let mut total = [0.0; 4];
    let mut count = [0usize; 4];
    for (y, row) in flat.chunks_exact(width).enumerate() {
        for (x, &value) in row.iter().enumerate() {
            let phase = (y & 1) * 2 + (x & 1);
            let signal = f64::from(value) - dark.map_or(0.0, |d| f64::from(d[y * width + x]));
            if signal > 0.0 && f64::from(value) < white {
                total[phase] += signal;
                count[phase] += 1;
            }
        }
    }
    if count.contains(&0) { return None; }
    let mut means = core::array::from_fn(|i| total[i] / count[i] as f64);
    if equalize {
        let (a, b) = if colors[0] == 1 { (0, 3) } else { (1, 2) };
        let green = (means[a] + means[b]) * 0.5;
        means[a] = green;
        means[b] = green;
    }
    Some(means)
}

/// # Safety
/// src and dst must cover width * height aligned samples of sample_bytes bytes.
/// Each non-null reference covers as many f32 samples. Output must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_calibrate_raw_v1(
    src: *const u8, dst: *mut u8, width: usize, height: usize, sample_bytes: usize,
    dark: *const f32, flat: *const f32, pattern: usize, white_level: u32,
    max_gain: f64, equalize_green: i32,
) -> i32 {
    let Some(n) = crate::checked_samples(width, height, 1) else { return -1 };
    let Some(colors) = bayer_colors(pattern) else { return -1 };
    let full = match sample_bytes { 1 => 255, 2 => 65535, _ => return -1 };
    if white_level == 0 || white_level > full || !max_gain.is_finite() || max_gain < 1.0
        || !matches!(equalize_green, 0 | 1) || (flat.is_null() && (dark.is_null() || equalize_green != 0))
    {
        return -1;
    }
    let white = f64::from(white_level);
    let reference = |ptr: *const f32| {
        if ptr.is_null() { return Some(None); }
        let data = unsafe { crate::ffi_slice(ptr, n) }?;
        data.iter().all(|&v| (0.0..=full as f32).contains(&v)).then_some(Some(data))
    };
    let (Some(dark), Some(flat)) = (reference(dark), reference(flat)) else { return -1 };
    let means = if let Some(f) = flat {
        let Some(m) = phase_means(f, dark, width, colors, white, equalize_green == 1) else {
            return -1;
        };
        m
    } else {
        [1.0; 4]
    };
    macro_rules! apply {
        ($ty:ty) => {{
            let Some(input) = (unsafe { crate::ffi_slice(src.cast::<$ty>(), n) }) else { return -1 };
            let Some(output) = (unsafe { crate::ffi_slice_mut(dst.cast::<$ty>(), n) }) else { return -1 };
            crate::parallel_rows_mut(output, width, height, n, 131_072, |start, rows| {
                for (dy, row) in rows.chunks_exact_mut(width).enumerate() {
                    let y = start + dy;
                    for (x, out) in row.iter_mut().enumerate() {
                        let i = y * width + x;
                        let black = dark.map_or(0.0, |d| f64::from(d[i]));
                        let mut signal = (f64::from(input[i]) - black).max(0.0);
                        if let Some(f) = flat {
                            let value = f64::from(f[i]);
                            if value > black && value < white {
                                let phase = (y & 1) * 2 + (x & 1);
                                signal *= (means[phase] / (value - black)).min(max_gain);
                            }
                        }
                        *out = signal.min(white).round() as $ty;
                    }
                }
            });
        }};
    }
    if sample_bytes == 1 { apply!(u8); } else { apply!(u16); }
    0
}

#[cfg(test)]
#[test]
fn flat_means_ignore_unusable_sites_and_balance_only_green() {
    let flat = [50., 70., 0., 255., 90., 40., 110., 20.];
    let dark = [10.; 8];
    let means = phase_means(&flat, Some(&dark), 4, [0, 1, 1, 2], 255., true);
    assert_eq!(means, Some([40., 75., 75., 20.]));
    assert!(phase_means(&dark, Some(&dark), 4, [0, 1, 1, 2], 255., false).is_none());
}
