use crate::parallel_zip_rows;

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
mod avx2;
#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
use avx2::{finish_still_u16_row_avx2, finish_still_v3_row_avx2};
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
use neon::{finish_still_u16_row_neon, finish_still_v3_row_neon};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn still_finish_pixel<L: FinishOutput>(
    lut: &[L],
    r_in: f32,
    g_in: f32,
    b_in: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    use_ccm: bool,
    lift: f32,
    white: f32,
    highlight_threshold: f32,
    max_idx: f32,
) -> [L; 3] {
    let r = (r_in * gains[0]).clamp(0.0, white);
    let g = (g_in * gains[1]).clamp(0.0, white);
    let b = (b_in * gains[2]).clamp(0.0, white);

    let (mut o0, mut o1, mut o2) = if use_ccm {
        let mut c0 = m[0] * r + m[1] * g + m[2] * b;
        let c1 = m[3] * r + m[4] * g + m[5] * b;
        let mut c2 = m[6] * r + m[7] * g + m[8] * b;
        if g > highlight_threshold * white {
            if c0 < r {
                c0 = r;
            }
            if c2 < b {
                c2 = b;
            }
        }
        (c0.clamp(0.0, white), c1.clamp(0.0, white), c2.clamp(0.0, white))
    } else {
        (r, g, b)
    };

    if (lift - 1.0).abs() > 1e-6 {
        o0 = (o0 * lift).clamp(0.0, white);
        o1 = (o1 * lift).clamp(0.0, white);
        o2 = (o2 * lift).clamp(0.0, white);
    }

    [o0, o1, o2].map(|v| L::encode(v, lut, max_idx))
}

// The monomorphized float path stops before rounding and the tone curve.
trait FinishOutput: Copy + Send + Sync {
    fn linear(_dst: &mut [Self]) -> Option<&mut [f32]> { None }
    fn encode(v: f32, lut: &[Self], max_idx: f32) -> Self {
        lut[(v + 0.5).clamp(0.0, max_idx) as usize]
    }
}

impl FinishOutput for u8 {}
impl FinishOutput for u16 {}
impl FinishOutput for f32 {
    fn linear(dst: &mut [Self]) -> Option<&mut [f32]> { Some(dst) }
    fn encode(v: f32, _: &[Self], _: f32) -> Self { v }
}

/// Fused linear still ISP: linear WB -> CCM (with highlight protection) -> lift -> sRGB LUT.
///
/// # Safety
/// `src` must be valid for `pixels * 3` aligned `f32` values, `dst` for `pixels * 3 * out_bytes`
/// bytes (aligned for `u16` when `out_bytes == 2`), `lut` for `lut_len * out_bytes` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_v1(
    src: *const f32,
    dst: *mut u8,
    pixels: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    unsafe {
        mars_isp_still_finish_v2(
            src, dst, pixels, gains, matrix, use_ccm, lift, white_level, 0.70, lut, lut_len, out_bytes,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_still_v2_typed<L: FinishOutput>(
    src_slice: &[f32],
    dst_slice: &mut [L],
    lut_slice: &[L],
    pixels: usize,
    gains: [f32; 3],
    m: [f32; 9],
    ccm_on: bool,
    lift: f32,
    white_level: f32,
    hi_thr: f32,
    max_idx: f32,
) {
    let run_chunk = |_: usize, s_chunk: &[f32], d_chunk: &mut [L]| {
        let chunk_px = s_chunk.len() / 3;
        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if crate::has_avx2() && chunk_px >= 8 {
            x_tail = unsafe {
                finish_still_v3_row_avx2(
                    s_chunk, d_chunk, lut_slice, chunk_px, None, 0.0,
                    gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if chunk_px >= 4 {
            x_tail = unsafe {
                finish_still_v3_row_neon(
                    s_chunk, d_chunk, lut_slice, chunk_px, None, 0.0,
                    gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                )
            };
        }
        for (sp, dp) in s_chunk[x_tail * 3..].as_chunks::<3>().0.iter().zip(d_chunk[x_tail * 3..].chunks_exact_mut(3)) {
            dp.copy_from_slice(&still_finish_pixel(lut_slice,
                sp[0], sp[1], sp[2], gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
            ));
        }
    };
    crate::parallel_zip_rows(src_slice, dst_slice, 3, 3, pixels, pixels, 262_144, run_chunk);
}

/// Fused linear still ISP with configurable highlight protection threshold.
///
/// # Safety
/// Same requirements as `mars_isp_still_finish_v1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_v2(
    src: *const f32,
    dst: *mut u8,
    pixels: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    highlight_threshold: f32,
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    if src.is_null()
        || dst.is_null()
        || gains.is_null()
        || matrix.is_null()
        || lut.is_null()
        || !src.is_aligned()
        || lut_len == 0
        || !white_level.is_finite()
        || white_level <= 0.0
        || !lift.is_finite()
        || lift < 0.0
        || !highlight_threshold.is_finite()
    {
        return -1;
    }
    if pixels == 0 {
        return 0;
    }
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if samples > isize::MAX as usize / core::mem::size_of::<f32>() {
        return -1;
    }
    let gains = unsafe { *gains };
    let m = unsafe { *matrix };
    let ccm_on = use_ccm != 0;
    let hi_thr = highlight_threshold.clamp(0.0, 1.0);
    let max_idx = (lut_len - 1) as f32;
    let src_slice = unsafe { core::slice::from_raw_parts(src, samples) };

    match out_bytes {
        1 => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut, lut_len) };
            finish_still_v2_typed(src_slice, dst_slice, lut_slice, pixels, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            finish_still_v2_typed(src_slice, dst_slice, lut_slice, pixels, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        _ => -1,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Clip {
    gains: [f32; 3],
    inv: [f32; 3],
    white: f32,
    green: f32,
}

impl Clip {
    pub(super) fn new(gains: [f32; 3], white: f32, frac: f32) -> Self {
        let gains = gains.map(|g| g.max(1e-3));
        let frac = if frac.is_finite() && frac > 0.0 { frac } else { 0.98 };
        Self { gains, inv: gains.map(|g| 1.0 / g), white, green: frac * white }
    }

    #[inline]
    pub(super) fn correct(&self, [r, g, b]: [f32; 3]) -> Option<[f32; 3]> {
        if g < self.green { return None; }
        let top = (r * self.gains[0]).max(g * self.gains[1]).max(b * self.gains[2]);
        (top >= self.white).then(|| self.inv.map(|v| top * v))
    }
}

// Float callers borrow the original row. Integer callers widen only one row
// per worker, preserving fractional and over-range values until color finishing.
trait FinishSource: Copy + Send + Sync {
    fn prepare<'a>(row: &'a [Self], scratch: &'a mut Vec<f32>, clip: Option<Clip>) -> &'a [f32];
}

impl FinishSource for f32 {
    fn prepare<'a>(row: &'a [Self], _: &'a mut Vec<f32>, _: Option<Clip>) -> &'a [f32] {
        row
    }
}

fn widen<'a, T: Copy + Into<f32>>(row: &[T], scratch: &'a mut Vec<f32>, clip: Option<Clip>) -> &'a [f32] {
    scratch.resize(row.len(), 0.0);
    if let Some(clip) = clip {
        for (src, dst) in row.as_chunks::<3>().0.iter().zip(scratch.as_chunks_mut::<3>().0) {
            let px = src.map(Into::into);
            *dst = clip.correct(px).unwrap_or(px);
        }
    } else {
        for (dst, &src) in scratch.iter_mut().zip(row) {
            *dst = src.into();
        }
    }
    scratch
}

impl FinishSource for u8 {
    fn prepare<'a>(row: &[Self], scratch: &'a mut Vec<f32>, clip: Option<Clip>) -> &'a [f32] {
        widen(row, scratch, clip)
    }
}

impl FinishSource for u16 {
    fn prepare<'a>(row: &[Self], scratch: &'a mut Vec<f32>, clip: Option<Clip>) -> &'a [f32] {
        widen(row, scratch, clip)
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_still_v3_typed<S: FinishSource, L: FinishOutput>(
    src_slice: &[S],
    dst_slice: &mut [L],
    lut_slice: &[L],
    width: usize,
    height: usize,
    strip: Option<(usize, &mut Vec<f32>)>,
    sh: Option<[f32; 7]>,
    gains: [f32; 3],
    m: [f32; 9],
    ccm_on: bool,
    lift: f32,
    white_level: f32,
    hi_thr: f32,
    max_idx: f32,
    clip: Option<Clip>,
) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    let invalid = AtomicBool::new(false);
    let row_samples = width * 3;
    let pixels = width * height;
    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();

    let run_rows = |y0: usize, s_chunk: &[S], d_chunk: &mut [L], scratch: &mut Vec<f32>| {
        let cy = sh.map_or(0.0, |p| p[1]);
        let shade_params = sh.map(|[cx, _cy, edge, start, slope, ref_r, boost]| {
            let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
            let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
            (cx, edge, start, 1.0 / slope, ref_scale, max_gain)
        });
        for (dy_i, (sr, dr)) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)).enumerate() {
            let sr = S::prepare(sr, scratch, clip);
            // Check float input while this row is hot, only for the linear API.
            if L::linear(dr).is_some() && !sr.iter().all(|v| v.is_finite()) {
                invalid.store(true, Ordering::Relaxed);
                return;
            }
            let dy = (y0 + dy_i) as f32 - cy;
            #[allow(unused_mut)]
            let mut x_tail = 0usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if use_avx2 && width >= 8 {
                x_tail = unsafe {
                    finish_still_v3_row_avx2(
                        sr, dr, lut_slice, width, sh, dy, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
            #[cfg(target_arch = "aarch64")]
            if width >= 4 {
                x_tail = unsafe {
                    finish_still_v3_row_neon(
                        sr, dr, lut_slice, width, sh, dy, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
            if let Some((cx, edge, start, inv_slope, ref_scale, max_gain)) = shade_params {
                let dy2 = dy * dy;
                for x in x_tail..width {
                    let dx = x as f32 - cx;
                    let d = (dx * dx + dy2).sqrt();
                    let over = (d - start).max(0.0);
                    let mut sg = 1.0 / (1.0 + over * inv_slope);
                    if ref_scale > 1.0 {
                        sg = (sg * ref_scale).min(max_gain);
                    }
                    sg = sg.max(edge);
                    let sp = &sr[x * 3..x * 3 + 3];
                    let dp = &mut dr[x * 3..x * 3 + 3];
                    dp.copy_from_slice(&still_finish_pixel(lut_slice,
                        sp[0] * sg, sp[1] * sg, sp[2] * sg,
                        gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    ));
                }
            } else {
                for (sp, dp) in sr[x_tail * 3..].as_chunks::<3>().0.iter().zip(dr[x_tail * 3..].chunks_exact_mut(3)) {
                    dp.copy_from_slice(&still_finish_pixel(lut_slice,
                        sp[0], sp[1], sp[2], gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    ));
                }
            }
        }
    };

    if let Some((y0, scratch)) = strip {
        run_rows(y0, src_slice, dst_slice, scratch);
    } else {
        parallel_zip_rows(src_slice, dst_slice, row_samples, row_samples, height, pixels, 262_144,
                          |y, src, dst| run_rows(y, src, dst, &mut Vec::new()));
    }
    !invalid.into_inner()
}

/// Fused linear WB -> optional radial shading -> CCM (highlight protection) -> lift -> sRGB LUT.
/// `shade_params`: optional pointer to 7 f32 `[cx, cy, edge, start, slope, ref_r, boost]` (or null).
///
/// # Safety
/// Same requirements as `mars_isp_still_finish_v2`, plus `src` must have `width * height * 3` f32s.
#[allow(clippy::too_many_arguments)]
unsafe fn still_finish_dispatch<S: Copy>(
    src: *const S,
    dst: *mut u8,
    width: usize,
    height: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    highlight_threshold: f32,
    shade_params: *const [f32; 7],
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
    source_channels: usize,
    run_u8: impl FnOnce(&[S], &mut [u8], &[u8], Option<[f32; 7]>, [f32; 3], [f32; 9], bool, f32, f32),
    run_u16: impl FnOnce(&[S], &mut [u16], &[u16], Option<[f32; 7]>, [f32; 3], [f32; 9], bool, f32, f32),
) -> i32 {
    if gains.is_null()
        || matrix.is_null()
        || lut.is_null()
        || lut_len == 0
        || !white_level.is_finite()
        || white_level <= 0.0
        || !lift.is_finite()
        || lift < 0.0
        || !highlight_threshold.is_finite()
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 {
        return if src.is_null() || dst.is_null() || !src.is_aligned() { -1 } else { 0 };
    }
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let Some(src_slice) = (unsafe { crate::ffi_slice(src, pixels * source_channels) }) else {
        return -1;
    };
    let sh = if shade_params.is_null() {
        None
    } else {
        let s = unsafe { *shade_params };
        if !s[4].is_finite() || s[4] <= 0.0 {
            return -1;
        }
        Some(s)
    };
    let gains = unsafe { *gains };
    let m = unsafe { *matrix };
    let ccm_on = use_ccm != 0;
    let hi_thr = highlight_threshold.clamp(0.0, 1.0);
    let max_idx = (lut_len - 1) as f32;
    match out_bytes {
        1 => {
            let (Some(dst_slice), Some(lut_slice)) = (
                unsafe { crate::ffi_slice_mut(dst, samples) },
                unsafe { crate::ffi_slice(lut, lut_len) },
            ) else {
                return -1;
            };
            run_u8(src_slice, dst_slice, lut_slice, sh, gains, m, ccm_on, hi_thr, max_idx);
            0
        }
        2 => {
            let (Some(dst_slice), Some(lut_slice)) = (
                unsafe { crate::ffi_slice_mut(dst.cast::<u16>(), samples) },
                unsafe { crate::ffi_slice(lut.cast::<u16>(), lut_len) },
            ) else {
                return -1;
            };
            run_u16(src_slice, dst_slice, lut_slice, sh, gains, m, ccm_on, hi_thr, max_idx);
            0
        }
        _ => -1,
    }
}

/// Packed RGB to sRGB with optional highlight neutralization before shading.
/// # Safety
/// The disjoint src and dst buffers hold width * height * 3 samples of the
/// indicated sizes. Matrix, gains, optional shade and LUT follow v3.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_packed_v1(
    src: *const u8, dst: *mut u8, width: usize, height: usize,
    gains: *const [f32; 3], matrix: *const [f32; 9], use_ccm: i32,
    lift: f32, white: f32, threshold: f32, shade: *const [f32; 7],
    lut: *const u8, lut_len: usize, out_bytes: usize,
    in_bytes: usize, neutralize: i32, green_frac: f32,
) -> i32 {
    if !matches!(neutralize, 0 | 1) { return -1; }
    macro_rules! dispatch {
        ($sample:ty) => {{
            unsafe {
                still_finish_dispatch(
                    src.cast::<$sample>(), dst, width, height, gains, matrix, use_ccm, lift,
                    white, threshold, shade, lut, lut_len, out_bytes, 3,
                    |s, d, l, sh, g, m, ccm, hi, max_i| {
                        let clip = (neutralize != 0).then(|| Clip::new(g, white, green_frac));
                        finish_still_v3_typed(s, d, l, width, height, None, sh, g, m, ccm, lift, white, hi, max_i, clip);
                    },
                    |s, d, l, sh, g, m, ccm, hi, max_i| {
                        let clip = (neutralize != 0).then(|| Clip::new(g, white, green_frac));
                        finish_still_v3_typed(s, d, l, width, height, None, sh, g, m, ccm, lift, white, hi, max_i, clip);
                    },
                )
            }
        }};
    }
    match in_bytes {
        1 => dispatch!(u8),
        2 => dispatch!(u16),
        _ => -1,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_v3(
    src: *const f32,
    dst: *mut u8,
    width: usize,
    height: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    highlight_threshold: f32,
    shade_params: *const [f32; 7],
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    unsafe {
        still_finish_dispatch(
            src, dst, width, height, gains, matrix, use_ccm, lift, white_level,
            highlight_threshold, shade_params, lut, lut_len, out_bytes, 3,
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                finish_still_v3_typed(s, d, l, width, height, None, sh, g, m, ccm, lift, white_level, hi, max_i, None);
            },
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                finish_still_v3_typed(s, d, l, width, height, None, sh, g, m, ccm, lift, white_level, hi, max_i, None);
            },
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_still_u16_typed<L: FinishOutput>(
    src_slice: &[u16],
    dst_slice: &mut [L],
    lut_slice: &[L],
    width: usize,
    height: usize,
    origin: Option<usize>,
    sh: Option<[f32; 7]>,
    gains: [f32; 3],
    m: [f32; 9],
    ccm_on: bool,
    lift: f32,
    white_level: f32,
    hi_thr: f32,
    max_idx: f32,
) {
    let row_samples = width * 3;
    let pixels = width * height;
    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();
    let run_rows = |y0: usize, s_chunk: &[u16], d_chunk: &mut [L]| {
        let cy = sh.map_or(0.0, |p| p[1]);
        let shade_params = sh.map(|[cx, _cy, edge, start, slope, ref_r, boost]| {
            let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
            let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
            (cx, edge, start, 1.0 / slope, ref_scale, max_gain)
        });
        for (dy_i, (sr, dr)) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)).enumerate() {
            let dy = (y0 + dy_i) as f32 - cy;
            #[allow(unused_mut)]
            let mut x_tail = 0usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if use_avx2 && width >= 8 {
                x_tail = unsafe {
                    finish_still_u16_row_avx2(
                        sr, dr, lut_slice, width, sh, dy, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
            #[cfg(target_arch = "aarch64")]
            if width >= 4 {
                x_tail = unsafe {
                    finish_still_u16_row_neon(
                        sr, dr, lut_slice, width, sh, dy, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
            if let Some((cx, edge, start, inv_slope, ref_scale, max_gain)) = shade_params {
                let dy2 = dy * dy;
                for x in x_tail..width {
                    let dx = x as f32 - cx;
                    let d = (dx * dx + dy2).sqrt();
                    let over = (d - start).max(0.0);
                    let mut sg = 1.0 / (1.0 + over * inv_slope);
                    if ref_scale > 1.0 {
                        sg = (sg * ref_scale).min(max_gain);
                    }
                    sg = sg.max(edge);
                    let o = x * 3;
                    dr[o..o + 3].copy_from_slice(&still_finish_pixel(lut_slice,
                        f32::from(sr[o]) * sg, f32::from(sr[o + 1]) * sg, f32::from(sr[o + 2]) * sg,
                        gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    ));
                }
            } else {
                for x in x_tail..width {
                    let o = x * 3;
                    dr[o..o + 3].copy_from_slice(&still_finish_pixel(lut_slice,
                        f32::from(sr[o]), f32::from(sr[o + 1]), f32::from(sr[o + 2]),
                        gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    ));
                }
            }
        }
    };
    if let Some(y0) = origin {
        run_rows(y0, src_slice, dst_slice);
    } else {
        parallel_zip_rows(src_slice, dst_slice, row_samples, row_samples, height, pixels, 262_144, run_rows);
    }
}

#[allow(clippy::too_many_arguments)]
fn malvar_finish<L: FinishOutput>(
    raw: &[u16], dst: &mut [L], lut: &[L], width: usize, height: usize, colors: [usize; 4],
    shade: Option<[f32; 7]>, gains: [f32; 3], matrix: [f32; 9], ccm: bool, lift: f32,
    white: f32, hi: f32, max_idx: f32, clip: Option<Clip>, round_clip: bool,
) {
    // Small strips keep linear RGB local. Both kernels use absolute row numbers
    // for CFA parity, reflected neighbors and the radial shading center.
    let stride = width * 3;
    let rows = (16_384 / stride).clamp(1, 16).min(height);
    let avx2 = crate::has_avx2();
    crate::parallel_rows_mut(dst, stride, height, width * height, 131_072, |start, chunk| {
        let mut scratch = vec![0u16; rows * stride];
        // Reuse the widened row across all clipped strips in this worker band.
        let mut widened = Vec::new();
        for (i, out) in chunk.chunks_mut(rows * stride).enumerate() {
            let y = start + i * rows;
            let rgb = &mut scratch[..out.len()];
            crate::bayer::malvar_demosaic::demosaic_malvar_rows(
                raw, rgb, y, width, height, colors, 65535, avx2,
            );
            let count = out.len() / stride;
            // Match the standalone u16 neutralizer before the SIMD shading pass.
            if let Some(correction) = clip.filter(|_| round_clip) {
                for px in rgb.as_chunks_mut::<3>().0 {
                    if let Some(v) = correction.correct(px.map(f32::from)) {
                        *px = v.map(|c| (c + 0.5) as u16);
                    }
                }
            }
            if clip.is_some() && !round_clip {
                finish_still_v3_typed(rgb, out, lut, width, count, Some((y, &mut widened)), shade, gains,
                                      matrix, ccm, lift, white, hi, max_idx, clip);
            } else {
                finish_still_u16_typed(rgb, out, lut, width, count, Some(y), shade, gains,
                                       matrix, ccm, lift, white, hi, max_idx);
            }
        }
    });
}

/// Malvar demosaic and finish without materializing a complete linear RGB frame.
/// # Safety
/// Same contracts as packed finish except src contains width*height Bayer16 samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_malvar_finish_u16_v1(
    src: *const u16, dst: *mut u8, width: usize, height: usize,
    gains: *const [f32; 3], matrix: *const [f32; 9], use_ccm: i32,
    lift: f32, white: f32, threshold: f32, shade: *const [f32; 7],
    lut: *const u8, lut_len: usize, out_bytes: usize,
    pattern: usize, neutralize: i32, green_frac: f32,
) -> i32 {
    let Some(colors) = crate::bayer::bayer_colors(pattern) else { return -1 };
    if !matches!(neutralize, 0..=2) { return -1; }
    unsafe {
        still_finish_dispatch(
            src, dst, width, height, gains, matrix, use_ccm, lift, white, threshold, shade,
            lut, lut_len, out_bytes, 1,
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                let clip = (neutralize != 0).then(|| Clip::new(g, white, green_frac));
                malvar_finish(s, d, l, width, height, colors, sh, g, m, ccm, lift, white, hi, max_i, clip, neutralize == 2);
            },
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                let clip = (neutralize != 0).then(|| Clip::new(g, white, green_frac));
                malvar_finish(s, d, l, width, height, colors, sh, g, m, ccm, lift, white, hi, max_i, clip, neutralize == 2);
            },
        )
    }
}

/// Zero-alloc `uint16` version of `mars_isp_still_finish_v3` (skips 240 MB float32 conversion).
///
/// # Safety
/// `src` must have `width * height * 3` `u16` elements; `dst` and `lut` must be valid for `out_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_still_finish_u16_v1(
    src: *const u16,
    dst: *mut u8,
    width: usize,
    height: usize,
    gains: *const [f32; 3],
    matrix: *const [f32; 9],
    use_ccm: i32,
    lift: f32,
    white_level: f32,
    highlight_threshold: f32,
    shade_params: *const [f32; 7],
    lut: *const u8,
    lut_len: usize,
    out_bytes: usize,
) -> i32 {
    unsafe {
        still_finish_dispatch(
            src, dst, width, height, gains, matrix, use_ccm, lift, white_level,
            highlight_threshold, shade_params, lut, lut_len, out_bytes, 3,
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                finish_still_u16_typed(s, d, l, width, height, None, sh, g, m, ccm, lift, white_level, hi, max_i);
            },
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                finish_still_u16_typed(s, d, l, width, height, None, sh, g, m, ccm, lift, white_level, hi, max_i);
            },
        )
    }
}


/// Linear RGB with the same intermediate clipping and highlight guard as still finish.
/// # Safety
/// Supply disjoint, aligned packed buffers of width * height RGB pixels and valid
/// arrays of 3 gains and 9 row-major matrix coefficients.
#[cfg(not(target_os = "android"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_linear_rgb_v1(
    src: *const u8, dst: *mut f32, width: usize, height: usize, sample_bytes: usize,
    gains: *const [f32; 3], matrix: *const [f32; 9], exposure: f32, white: f32,
    threshold: f32, use_ccm: u32,
) -> i32 {
    use crate::{ffi_slice, ffi_slice_mut};
    let Some(len) = width.checked_mul(height).and_then(|n| n.checked_mul(3)) else { return -1 };
    if len == 0 || use_ccm > 1 || !white.is_finite() || white <= 0.0
        || !exposure.is_finite() || exposure < 0.0 || !(0.0..=1.0).contains(&threshold)
    {
        return -1;
    }
    let Some(&[g]) = (unsafe { ffi_slice(gains, 1) }) else { return -1 };
    let Some(&[m]) = (unsafe { ffi_slice(matrix, 1) }) else { return -1 };
    if g.iter().any(|v| !v.is_finite() || *v < 0.0)
        || m.iter().any(|v| !v.is_finite())
        || m.chunks_exact(3).any(|row| row.iter().map(|x| x.abs() as f64).sum::<f64>()
            * white as f64 > f32::MAX as f64)
    {
        return -1;
    }
    let Some(d) = (unsafe { ffi_slice_mut(dst, len) }) else { return -1 };
    let on = use_ccm != 0;
    match sample_bytes {
        1 => {
            let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1 };
            parallel_zip_rows(s, d, width * 3, width * 3, height, len / 3, 262_144, |_, a, b| {
                for (p, q) in a.as_chunks::<3>().0.iter().zip(b.as_chunks_mut::<3>().0) {
                    let [r, green, blue] = p.map(f32::from);
                    *q = still_finish_pixel(&[], r, green, blue, g, &m, on, exposure, white, threshold, 0.0);
                }
            });
        }
        2 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1 };
            finish_still_u16_typed(s, d, &[], width, height, None, None, g, m, on, exposure, white, threshold, 0.0);
        }
        4 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), len) }) else { return -1 };
            if !finish_still_v3_typed(s, d, &[], width, height, None, None, g, m, on,
                                      exposure, white, threshold, 0.0, None) {
                return -2;
            }
        }
        _ => return -1,
    }
    0
}

#[cfg(all(test, not(target_os = "android")))]
#[test]
fn linear_rgb_checks_buffers_and_preserves_fractional_values() {
    let src = [31u16, 40, 250].repeat(17);
    let mut dst = [0f32; 51];
    let gains = [1.5, 1.0, 2.0];
    let m = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let mut run = |width| unsafe {
        mars_isp_linear_rgb_v1(src.as_ptr().cast(), dst.as_mut_ptr(), width, 1, 2,
                               &gains, &m, 0.5, 255., 0.7, 1)
    };
    assert_eq!(run(usize::MAX), -1);
    assert_eq!(run(0), -1);
    assert_eq!(run(17), 0);
    assert!(dst.chunks_exact(3).all(|p| p == [23.25, 20., 127.5]));
}
