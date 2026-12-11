//! Pixel format conversions, invert, autocontrast, and histogram equalization.
use crate::{LUMA_B, LUMA_G, LUMA_R, checked_samples, ffi_slice, ffi_slice_mut, parallel_zip_rows};

trait PixelSample: Copy + Send + Sync {
    const MAX_VAL: usize;
    fn to_idx(self) -> usize;
    fn from_u32(v: u32) -> Self;
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
    fn invert_val(self) -> Self;
}

impl PixelSample for u8 {
    const MAX_VAL: usize = 255;
    #[inline(always)]
    fn to_idx(self) -> usize {
        usize::from(self)
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v.min(255) as u8
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 255.0) as u8
    }
    #[inline(always)]
    fn invert_val(self) -> Self {
        255 - self
    }
}

impl PixelSample for u16 {
    const MAX_VAL: usize = 65535;
    #[inline(always)]
    fn to_idx(self) -> usize {
        usize::from(self)
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v.min(65535) as u16
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 65535.0) as u16
    }
    #[inline(always)]
    fn invert_val(self) -> Self {
        65535 - self
    }
}

fn convert_typed<T: PixelSample>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    mode: i32,
) {
    let pixels = w * h;
    let src_row = w * ch;
    let dst_ch = match mode {
        1 => 3,
        2 => 4,
        3 => 1,
        4 => 3,
        _ => ch,
    };
    let dst_row = w * dst_ch;
    parallel_zip_rows(src, dst, src_row, dst_row, h, pixels, 65_536, |_, s_chunk, d_chunk| {
        match mode {
            0 => {
                for (sp, dp) in s_chunk.chunks_exact(ch).zip(d_chunk.chunks_exact_mut(ch)) {
                    dp[0] = sp[2];
                    dp[1] = sp[1];
                    dp[2] = sp[0];
                    if ch == 4 {
                        dp[3] = sp[3];
                    }
                }
            }
            1 => {
                for (sp, dp) in s_chunk.chunks_exact(4).zip(d_chunk.chunks_exact_mut(3)) {
                    dp[0] = sp[0];
                    dp[1] = sp[1];
                    dp[2] = sp[2];
                }
            }
            2 => {
                let alpha = T::from_u32(T::MAX_VAL as u32);
                for (sp, dp) in s_chunk.chunks_exact(3).zip(d_chunk.chunks_exact_mut(4)) {
                    dp[0] = sp[0];
                    dp[1] = sp[1];
                    dp[2] = sp[2];
                    dp[3] = alpha;
                }
            }
            3 => {
                for (sp, dp) in s_chunk.chunks_exact(3).zip(d_chunk.iter_mut()) {
                    *dp = T::from_f32(LUMA_R * sp[0].to_f32() + LUMA_G * sp[1].to_f32() + LUMA_B * sp[2].to_f32());
                }
            }
            4 => {
                for (&g, dp) in s_chunk.iter().zip(d_chunk.chunks_exact_mut(3)) {
                    dp[0] = g;
                    dp[1] = g;
                    dp[2] = g;
                }
            }
            _ => {}
        }
    });
}

/// Convert pixel formats in parallel:
/// `0` = swap R/B (`3|4ch`), `1` = RGBA->RGB (`4ch`), `2` = RGB->RGBA (`3ch`),
/// `3` = RGB->Gray BT.601 (`3ch`), `4` = Gray->RGB (`1ch`),
/// `5` = u16->u8 (`>> 8`, `sample_bytes=2`), `6` = u8->u16 (`* 257`, `sample_bytes=1`).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for their respective dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_convert_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    mode: i32,
) -> i32 {
    let dst_ch = match mode {
        0 if matches!(channels, 3 | 4) => channels,
        1 if channels == 4 => 3,
        2 if channels == 3 => 4,
        3 if channels == 3 => 1,
        4 if channels == 1 => 3,
        5 | 6 if matches!(channels, 1 | 3 | 4) => channels,
        _ => return -1,
    };
    let Some(s_len) = checked_samples(width, height, channels) else {
        return -1;
    };
    let Some(d_len) = checked_samples(width, height, dst_ch) else {
        return -1;
    };
    match (mode, sample_bytes) {
        (5, 2) => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), s_len) }, unsafe { ffi_slice_mut(dst, d_len) }) else {
                return -1;
            };
            let row = width * channels;
            parallel_zip_rows(s, d, row, row, height, width * height, 65_536, |_, sc, dc| {
                for (&v, out) in sc.iter().zip(dc.iter_mut()) {
                    *out = (v >> 8) as u8;
                }
            });
            0
        }
        (6, 1) => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, s_len) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), d_len) }) else {
                return -1;
            };
            let row = width * channels;
            parallel_zip_rows(s, d, row, row, height, width * height, 65_536, |_, sc, dc| {
                for (&v, out) in sc.iter().zip(dc.iter_mut()) {
                    *out = u16::from(v) * 257;
                }
            });
            0
        }
        (0..=4, 1) => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, s_len) }, unsafe { ffi_slice_mut(dst, d_len) }) else {
                return -1;
            };
            convert_typed(s, d, width, height, channels, mode);
            0
        }
        (0..=4, 2) => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), s_len) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), d_len) }) else {
                return -1;
            };
            convert_typed(s, d, width, height, channels, mode);
            0
        }
        _ => -1,
    }
}

fn invert_typed<T: PixelSample>(src: &[T], dst: &mut [T]) {
    let len = src.len();
    let chunk = 65_536usize;
    let rows = len.div_ceil(chunk);
    parallel_zip_rows(src, dst, chunk, chunk, rows, len, 131_072, |_, sc, dc| {
        for (&s, d) in sc.iter().zip(dc.iter_mut()) {
            *d = s.invert_val();
        }
    });
}

/// Invert `u8` or `u16` buffer (`max_val - x`) in parallel.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `len` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_invert_v1(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    sample_bytes: usize,
) -> i32 {
    if len == 0 {
        return -1;
    }
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, len) }, unsafe { ffi_slice_mut(dst, len) }) else {
                return -1;
            };
            invert_typed(s, d);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), len) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), len) }) else {
                return -1;
            };
            invert_typed(s, d);
            0
        }
        _ => -1,
    }
}

fn apply_luts_typed<T: PixelSample>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    active_ch: usize,
    luts: &[Vec<T>],
) {
    let row = w * ch;
    parallel_zip_rows(src, dst, row, row, h, w * h, 65_536, |_, sc, dc| {
        if ch == 1 {
            let lut = &luts[0];
            for (&s, d) in sc.iter().zip(dc.iter_mut()) {
                *d = lut[s.to_idx()];
            }
        } else {
            for (sp, dp) in sc.chunks_exact(ch).zip(dc.chunks_exact_mut(ch)) {
                for c in 0..active_ch {
                    dp[c] = luts[c][sp[c].to_idx()];
                }
                if ch == 4 {
                    dp[3] = sp[3];
                }
            }
        }
    });
}

fn build_hists<T: PixelSample>(src: &[T], ch: usize, active_ch: usize) -> Vec<Vec<u32>> {
    let bins = T::MAX_VAL + 1;
    let mut hists = vec![vec![0u32; bins]; active_ch];
    if ch == 1 {
        let h0 = &mut hists[0];
        for &v in src {
            h0[v.to_idx()] += 1;
        }
    } else {
        for px in src.chunks_exact(ch) {
            for c in 0..active_ch {
                hists[c][px[c].to_idx()] += 1;
            }
        }
    }
    hists
}

fn autocontrast_typed<T: PixelSample>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    cutoff_lo: f32,
    cutoff_hi: f32,
) {
    let active_ch = if ch == 4 { 3 } else { ch };
    let pixels = (w * h) as u64;
    let lo_cut = ((f64::from(cutoff_lo.clamp(0.0, 0.49)) * pixels as f64).floor() as u64).min(pixels.saturating_sub(1));
    let hi_cut = ((f64::from(cutoff_hi.clamp(0.0, 0.49)) * pixels as f64).floor() as u64).min(pixels.saturating_sub(1));
    let bins = T::MAX_VAL + 1;
    let hists = build_hists(src, ch, active_ch);

    let mut luts = Vec::with_capacity(active_ch);
    for hist in &hists {
        let mut acc = 0u64;
        let mut lo = 0usize;
        for (i, &c) in hist.iter().enumerate() {
            acc += u64::from(c);
            if acc > lo_cut {
                lo = i;
                break;
            }
        }
        acc = 0;
        let mut hi = T::MAX_VAL;
        for (i, &c) in hist.iter().enumerate().rev() {
            acc += u64::from(c);
            if acc > hi_cut {
                hi = i;
                break;
            }
        }
        let mut lut = vec![T::from_u32(0); bins];
        if hi <= lo {
            for (i, v) in lut.iter_mut().enumerate() {
                *v = T::from_u32(i as u32);
            }
        } else {
            let scale = T::MAX_VAL as f64 / (hi - lo) as f64;
            for (i, v) in lut.iter_mut().enumerate() {
                let val = if i <= lo {
                    0
                } else if i >= hi {
                    T::MAX_VAL as u32
                } else {
                    (((i - lo) as f64 * scale) + 0.5) as u32
                };
                *v = T::from_u32(val);
            }
        }
        luts.push(lut);
    }
    apply_luts_typed(src, dst, w, h, ch, active_ch, &luts);
}

/// Stretch contrast per channel using histogram quantile cutoffs (`cutoff_lo`, `cutoff_hi` in `[0.0, 0.49]`).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_autocontrast_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    cutoff_lo: f32,
    cutoff_hi: f32,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) {
        return -1;
    }
    let Some(samples) = checked_samples(width, height, channels) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, samples) }, unsafe { ffi_slice_mut(dst, samples) }) else {
                return -1;
            };
            autocontrast_typed(s, d, width, height, channels, cutoff_lo, cutoff_hi);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), samples) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), samples) }) else {
                return -1;
            };
            autocontrast_typed(s, d, width, height, channels, cutoff_lo, cutoff_hi);
            0
        }
        _ => -1,
    }
}

fn equalize_typed<T: PixelSample>(src: &[T], dst: &mut [T], w: usize, h: usize, ch: usize) {
    let active_ch = if ch == 4 { 3 } else { ch };
    let pixels = (w * h) as u64;
    let bins = T::MAX_VAL + 1;
    let hists = build_hists(src, ch, active_ch);

    let mut luts = Vec::with_capacity(active_ch);
    for hist in &hists {
        let mut lut = vec![T::from_u32(0); bins];
        let mut cdf = 0u64;
        let mut cdf_min = None;
        for &c in hist {
            if c > 0 {
                cdf_min = Some(u64::from(c));
                break;
            }
        }
        let cmin = cdf_min.unwrap_or(0);
        let denom = pixels.saturating_sub(cmin);
        if denom == 0 {
            for (i, v) in lut.iter_mut().enumerate() {
                *v = T::from_u32(i as u32);
            }
        } else {
            let max_f = T::MAX_VAL as f64;
            let denom_f = denom as f64;
            for (i, &c) in hist.iter().enumerate() {
                cdf += u64::from(c);
                let val = if cdf <= cmin {
                    0
                } else {
                    (((cdf - cmin) as f64 * max_f / denom_f) + 0.5) as u32
                };
                lut[i] = T::from_u32(val);
            }
        }
        luts.push(lut);
    }
    apply_luts_typed(src, dst, w, h, ch, active_ch, &luts);
}

/// Equalize histogram per channel (`u8` / `u16`, 1/3/4ch, preserves alpha).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_equalize_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) {
        return -1;
    }
    let Some(samples) = checked_samples(width, height, channels) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, samples) }, unsafe { ffi_slice_mut(dst, samples) }) else {
                return -1;
            };
            equalize_typed(s, d, width, height, channels);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), samples) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), samples) }) else {
                return -1;
            };
            equalize_typed(s, d, width, height, channels);
            0
        }
        _ => -1,
    }
}
