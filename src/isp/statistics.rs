//! Integer and floating-point statistics for packed image buffers.
use crate::{ffi_slice, ffi_slice_mut, parallel_for, parallel_threads};
use std::sync::OnceLock;

mod reduce;
use reduce::*;
pub use reduce::StatisticsResultV2;

#[repr(C)]
pub struct StatisticsConfig {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub sample_bytes: usize,
    pub x: usize,
    pub y: usize,
    pub roi_width: usize,
    pub roi_height: usize,
    pub per_channel: usize,
    pub ddof: usize,
}

#[repr(C)]
#[derive(Default, Debug, Copy, Clone)]
pub struct StatisticsResult {
    pub count: u64,
    pub nonzero: u64,
    pub sum: u64,
    pub min: u64,
    pub max: u64,
    pub mean: f64,
    pub variance: f64,
    pub stddev: f64,
}

fn accumulate<T: Copy + Into<usize> + Sync>(
    src: &[T], mask: Option<&[u8]>, c: &StatisticsConfig, bins: &mut [u64],
) {
    let levels = 1 << (8 * c.sample_bytes);
    let pixels = c.roi_width * c.roi_height;
    let samples = pixels * c.channels;
    if mask.is_none() && (c.per_channel == 0 || c.channels == 1) && c.roi_width == c.width
        && u32::try_from(samples).is_ok()
    {
        let start = c.y * c.width * c.channels;
        let mut fast = vec![0u32; levels];
        super::histogram(&src[start..start + samples], &mut fast);
        for (dst, n) in bins.iter_mut().zip(fast) {
            *dst = n.into();
        }
        return;
    }

    let channel_stride = c.per_channel * levels;
    let count = |first: usize, end: usize, dst: &mut [u64]| {
        for y in first..end {
            let start = y * c.width + c.x;
            let row = &src[start * c.channels..][..c.roi_width * c.channels];
            if mask.is_none() && channel_stride == 0 {
                for &v in row {
                    dst[v.into()] += 1;
                }
                continue;
            }
            // Fixed pixel widths let the compiler unroll the channel loop.
            let selected = mask.map(|m| &m[start..start + c.roi_width]);
            match c.channels {
                1 => count_row::<T, 1>(row, selected, channel_stride, dst),
                2 => count_row::<T, 2>(row, selected, channel_stride, dst),
                3 => count_row::<T, 3>(row, selected, channel_stride, dst),
                4 => count_row::<T, 4>(row, selected, channel_stride, dst),
                _ => unreachable!(),
            }
        }
    };
    // Limit temporary worker histograms to 16 MiB, even for four U16 channels.
    let threads = parallel_threads(c.roi_height, samples, 131_072)
        .min((samples / (4 * bins.len())).max(1))
        .min((16 << 20) / size_of_val(bins));
    if threads == 1 {
        count(c.y, c.y + c.roi_height, bins);
        return;
    }
    let locals: Vec<_> = (0..threads).map(|_| OnceLock::new()).collect();
    let rows = c.roi_height.div_ceil(threads);
    parallel_for(threads, threads, |i| {
        locals[i].get_or_init(|| {
            let mut local = vec![0; bins.len()];
            let start = c.y + i * rows;
            count(start, (start + rows).min(c.y + c.roi_height), &mut local);
            local
        });
    });
    for local in locals {
        for (total, n) in bins.iter_mut().zip(local.into_inner().unwrap()) {
            *total += n;
        }
    }
}

#[inline]
fn count_row<T: Copy + Into<usize>, const C: usize>(
    row: &[T], mask: Option<&[u8]>, stride: usize, bins: &mut [u64],
) {
    for (x, pixel) in row.as_chunks::<C>().0.iter().enumerate() {
        if mask.is_some_and(|m| m[x] == 0) {
            continue;
        }
        for (ch, &v) in pixel.iter().enumerate() {
            bins[ch * stride + v.into()] += 1;
        }
    }
}

fn summarize(hist: &[u64], ddof: u64, fields: u32) -> Option<StatisticsResult> {
    let mut r = StatisticsResult { min: u64::MAX, ..Default::default() };
    let mut squares = 0u128;
    for (i, &n) in hist.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let v = i as u64;
        if fields & MIN != 0 { r.min = r.min.min(v); }
        if fields & MAX != 0 { r.max = v; }
        r.count += n;
        if fields & NEED_SUM != 0 { r.sum += v * n; }
        if fields & MOMENTS != 0 { squares += u128::from(v * n) * u128::from(v); }
    }
    if r.count <= ddof {
        return None;
    }
    if fields & NONZERO != 0 { r.nonzero = r.count - hist[0]; }
    if fields & MEAN != 0 { r.mean = r.sum as f64 / r.count as f64; }
    if fields & MOMENTS == 0 { return Some(r); }
    // Subtract in integer arithmetic to preserve small variance near saturation.
    let numerator = squares * u128::from(r.count) - u128::from(r.sum).pow(2);
    r.variance = numerator as f64 / (r.count as f64 * (r.count - ddof) as f64);
    if fields & STD != 0 { r.stddev = r.variance.sqrt(); }
    Some(r)
}

fn quantiles(hist: &[u64], n: u64, ordered: &[(usize, f64)], out: &mut [f64]) {
    let mut lo = 0;
    let mut cumulative = hist[0];
    let mut hi = 0;
    for &(index, q) in ordered {
        let rank = (q / 100.0) * (n - 1) as f64;
        while cumulative <= rank as u64 {
            lo += 1;
            cumulative += hist[lo];
            hi = lo;
        }
        if rank.fract() > 0.0 && cumulative == rank as u64 + 1 {
            if hi == lo {
                hi += 1;
                while hist[hi] == 0 {
                    hi += 1;
                }
            }
            out[index] = lo as f64 + (hi - lo) as f64 * rank.fract();
        } else {
            out[index] = lo as f64;
        }
    }
}

/// # Safety
/// Packed input and optional mask must span the configured image. Outputs must
/// be disjoint, aligned and sized as specified in aravis_capture.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_statistics_v1(
    src: *const u8, mask: *const u8, config: *const StatisticsConfig,
    q: *const f64, nq: usize, results: *mut StatisticsResult, values: *mut f64, bins: *mut u64,
) -> i32 {
    let Some([c]) = (unsafe { ffi_slice(config, 1) }) else { return -1 };
    if !matches!(c.sample_bytes, 1 | 2) || !(1..=4).contains(&c.channels) { return -1; }
    let groups = if c.per_channel == 1 { c.channels } else { 1 };
    let Some(out) = (unsafe { ffi_slice_mut(results, groups) }) else { return -1 };
    let mut tmp = [StatisticsResultV2::default(); 4];
    let rc = unsafe {
        mars_isp_statistics_v2(src, mask, config, DEFAULT, 0, q, nq, tmp.as_mut_ptr(), values, bins)
    };
    if rc == 0 {
        for (dst, r) in out.iter_mut().zip(tmp) {
            *dst = StatisticsResult {
                count: r.count, nonzero: r.nonzero, sum: r.integer_sum,
                min: r.min as u64, max: r.max as u64, mean: r.mean,
                variance: r.variance, stddev: r.stddev,
            };
        }
    }
    rc
}

/// # Safety
/// Same buffer contract as v1 with StatisticsResultV2 output records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_statistics_v2(
    src: *const u8, mask: *const u8, config: *const StatisticsConfig,
    fields: u32, omit_nonfinite: u32, q: *const f64, nq: usize,
    results: *mut StatisticsResultV2, values: *mut f64, bins: *mut u64,
) -> i32 {
    let Some([c]) = (unsafe { ffi_slice(config, 1) }) else { return -1 };
    let Some(pixels) = c.width.checked_mul(c.height) else { return -1 };
    let Some(len) = pixels.checked_mul(c.channels) else { return -1 };
    // 48-bit counts and 16-bit samples keep sum in u64 and variance terms in u128.
    if !(1..=4).contains(&c.channels) || !matches!(c.sample_bytes, 1 | 2 | 4)
        || fields & !(DEFAULT | ARGMIN | ARGMAX) != 0 || omit_nonfinite > 1
        || (c.sample_bytes == 4 && !bins.is_null())
        || (fields == 0 && nq == 0 && bins.is_null())
        || c.per_channel > 1 || len as u64 > (1u64 << 48)
        || c.roi_width == 0 || c.roi_height == 0
        || c.x >= c.width || c.y >= c.height
        || c.roi_width > c.width - c.x || c.roi_height > c.height - c.y
    {
        return -1;
    }
    let groups = if c.per_channel == 1 { c.channels } else { 1 };
    let Some(num_values) = groups.checked_mul(nq) else { return -1 };
    let Some(out) = (unsafe { ffi_slice_mut(results, groups) }) else { return -1 };
    let (qs, vals) = if nq == 0 {
        (&[][..], &mut [][..])
    } else {
        let Some(qs) = (unsafe { ffi_slice(q, nq) }) else { return -1 };
        let Some(vals) = (unsafe { ffi_slice_mut(values, num_values) }) else { return -1 };
        if qs.iter().any(|q| !(0.0..=100.0).contains(q)) {
            return -1;
        }
        (qs, vals)
    };
    let selected = if mask.is_null() {
        None
    } else {
        let Some(m) = (unsafe { ffi_slice(mask, pixels) }) else { return -1 };
        Some(m)
    };
    let ddof = if fields & MOMENTS != 0 { c.ddof as u64 } else { 0 };
    if c.sample_bytes == 4 {
        let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), len) }) else { return -1 };
        return reduce(s, selected, c, fields, omit_nonfinite != 0, qs, vals, out);
    }
    let scalar_only = bins.is_null() && nq == 0;
    if scalar_only && selected.is_none() && fields & !(COUNT | SUM | MEAN) == 0 {
        if c.sample_bytes == 1 {
            let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1 };
            simple_integer(s, c, fields, out);
        } else {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1 };
            simple_integer(s, c, fields, out);
        }
        return 0;
    }
    let indices = fields & (ARGMIN | ARGMAX);
    // Large integer reductions benefit from the existing parallel histogram.
    let direct = scalar_only && fields != DEFAULT
        && (indices != 0 || c.roi_width * c.roi_height * c.channels < 65536);
    if direct || indices != 0 {
        let requested = if direct { fields } else { indices };
        let rc = if c.sample_bytes == 1 {
            let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1 };
            reduce(s, selected, c, requested, false, &[], &mut [], out)
        } else {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1 };
            reduce(s, selected, c, requested, false, &[], &mut [], out)
        };
        if direct || rc != 0 { return rc; }
    }
    let levels = 1 << (8 * c.sample_bytes);
    let mut owned;
    let hist = if bins.is_null() {
        owned = vec![0; groups * levels];
        &mut owned[..]
    } else {
        let Some(h) = (unsafe { ffi_slice_mut(bins, groups * levels) }) else { return -1 };
        h.fill(0);
        h
    };
    if c.sample_bytes == 1 {
        let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1 };
        accumulate(s, selected, c, hist);
    } else {
        let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1 };
        accumulate(s, selected, c, hist);
    }
    let mut ordered: Vec<_> = qs.iter().copied().enumerate().collect();
    ordered.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    for (i, counts) in hist.chunks_exact(levels).enumerate() {
        let Some(r) = summarize(counts, ddof, fields) else { return -2 };
        let (argmin, argmax) = if indices == 0 { (0, 0) } else { (out[i].argmin, out[i].argmax) };
        out[i] = StatisticsResultV2 {
            count: r.count, nonzero: r.nonzero, integer_sum: r.sum, sum: r.sum as f64,
            min: r.min as f64, max: r.max as f64, mean: r.mean,
            variance: r.variance, stddev: r.stddev, argmin, argmax,
        };
        quantiles(counts, r.count, &ordered, &mut vals[i * nq..][..nq]);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_counts_preserve_one_level_of_variance() {
        let n = 1u64 << 48;
        let mut hist = vec![0; 65536];
        hist[65534] = 1;
        hist[65535] = n - 1;
        let r = summarize(&hist, 0, DEFAULT).unwrap();
        assert_eq!(r.sum, n * 65535 - 1);
        assert_eq!(r.variance, (n - 1) as f64 / (n as f64).powi(2));
        assert!(summarize(&hist, n, DEFAULT).is_none());
    }

    #[test]
    fn overlapping_percentile_ranks_skip_empty_bins() {
        let hist = [0, 1, 0, 0, 2, 0, 1];
        let mut values = [0.0; 6];
        let order = [(2, 0.), (3, 12.5), (4, 25.), (0, 50.), (5, 75.), (1, 100.)];
        quantiles(&hist, 4, &order, &mut values);
        assert_eq!(values, [4., 6., 1., 2.125, 3.25, 4.5]);
    }

    #[test]
    fn float_cancellation_nonfinite_and_first_indices() {
        let c = StatisticsConfig {
            width: 4, height: 1, channels: 1, sample_bytes: 4,
            x: 0, y: 0, roi_width: 4, roi_height: 1, per_channel: 0, ddof: 0,
        };
        let src = [1e20f32, 1., -1e20, f32::NAN];
        let mut r = StatisticsResultV2::default();
        let run = |omit, output: &mut StatisticsResultV2| unsafe {
            mars_isp_statistics_v2(
                src.as_ptr().cast(), std::ptr::null(), &c, DEFAULT | ARGMIN | ARGMAX, omit,
                std::ptr::null(), 0, output, std::ptr::null_mut(), std::ptr::null_mut(),
            )
        };
        assert_eq!(run(0, &mut r), -3);
        assert_eq!(run(1, &mut r), 0);
        assert_eq!((r.count, r.sum, r.argmin, r.argmax), (3, 1., 2, 0));
    }

    #[test]
    fn integer_direct_sum_respects_channel_and_roi() {
        let src = [1u16, 2, 3, 4, 5, 6, 65535, 100];
        let c = StatisticsConfig {
            width: 2, height: 2, channels: 2, sample_bytes: 2,
            x: 1, y: 0, roi_width: 1, roi_height: 2, per_channel: 1, ddof: 0,
        };
        let mut out = [StatisticsResultV2::default(); 2];
        simple_integer(&src, &c, SUM | MEAN, &mut out);
        assert_eq!((out[0].integer_sum, out[1].mean), (65538, 52.));
    }

    #[test]
    fn checked_roi_and_mask() {
        let src = [1u16, 2, 3, 4, 65535, 0];
        let mut c = StatisticsConfig {
            width: 3, height: 2, channels: 1, sample_bytes: 2,
            x: 1, y: 0, roi_width: 2, roi_height: 2, per_channel: 0, ddof: 0,
        };
        let mut result = StatisticsResult::default();
        let mask = [0u8, 1, 0, 0, 1, 0];
        let run = |config: &StatisticsConfig, output: &mut StatisticsResult| unsafe {
            mars_isp_statistics_v1(
                src.as_ptr().cast(), mask.as_ptr(), config, std::ptr::null(), 0,
                output, std::ptr::null_mut(), std::ptr::null_mut(),
            )
        };
        assert_eq!(run(&c, &mut result), 0);
        assert_eq!((result.count, result.sum), (2, 65537));
        c.ddof = 2;
        assert_eq!(run(&c, &mut result), -2);
        c.x = usize::MAX;
        assert_eq!(run(&c, &mut result), -1);
        c.width = usize::MAX;
        assert_eq!(run(&c, &mut result), -1);
    }
}
