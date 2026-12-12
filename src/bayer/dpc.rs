use core::slice;

use crate::{median9_f32 as median9, median9_u16, reflect_idx};

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dpc_pixel_u16(
    n0: u16, n1: u16, n2: u16,
    n3: u16, c: u16,  n5: u16,
    n6: u16, n7: u16, n8: u16,
    abs_thr: f32,
    rel_thr: f32,
) -> (u16, bool) {
    let mn = n0.min(n1).min(n2).min(n3).min(n5).min(n6).min(n7).min(n8);
    let mx = n0.max(n1).max(n2).max(n3).max(n5).max(n6).max(n7).max(n8);
    let mn_f = f32::from(mn);
    let mx_f = f32::from(mx);
    let c_f = f32::from(c);
    let thr_hi = abs_thr.max(rel_thr * mx_f);
    let thr_lo = abs_thr.max(rel_thr * mn_f);
    if c_f > mx_f + thr_hi || c_f < mn_f - thr_lo {
        (median9_u16([n0, n1, n2, n3, c, n5, n6, n7, n8]), true)
    } else {
        (c, false)
    }
}



#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::__m256;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn defect_mask(center: __m256, mn: __m256, mx: __m256, abs: __m256, rel: __m256) -> __m256 {
    use core::arch::x86_64::*;
    let hi = _mm256_add_ps(mx, _mm256_max_ps(abs, _mm256_mul_ps(rel, mx)));
    let lo = _mm256_sub_ps(mn, _mm256_max_ps(abs, _mm256_mul_ps(rel, mn)));
    _mm256_or_ps(
        _mm256_cmp_ps(center, hi, _CMP_GT_OQ),
        _mm256_cmp_ps(center, lo, _CMP_LT_OQ),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dpc_row_avx2<T: Copy + Into<f32>>(
    r_top: &[T],
    r_mid: &[T],
    r_bot: &[T],
    out_row: &mut [T],
    width: usize,
    abs_thr: f32,
    rel_thr: f32,
    load: impl Fn(*const T) -> __m256,
    from_median: impl Fn(f32) -> T,
) -> (usize, usize) {
    use core::arch::x86_64::*;

    let mut fixed = 0usize;
    let mut x = 2usize;
    let abs_v = _mm256_set1_ps(abs_thr);
    let rel_v = _mm256_set1_ps(rel_thr);
    let limit = width.saturating_sub(2);

    while x + 8 <= limit {
        unsafe {
            let n0 = load(r_top.as_ptr().add(x - 2));
            let n1 = load(r_top.as_ptr().add(x));
            let n2 = load(r_top.as_ptr().add(x + 2));
            let n3 = load(r_mid.as_ptr().add(x - 2));
            let center = load(r_mid.as_ptr().add(x));
            let n5 = load(r_mid.as_ptr().add(x + 2));
            let n6 = load(r_bot.as_ptr().add(x - 2));
            let n7 = load(r_bot.as_ptr().add(x));
            let n8 = load(r_bot.as_ptr().add(x + 2));

            let mn01 = _mm256_min_ps(n0, n1);
            let mn23 = _mm256_min_ps(n2, n3);
            let mn56 = _mm256_min_ps(n5, n6);
            let mn78 = _mm256_min_ps(n7, n8);
            let mn = _mm256_min_ps(_mm256_min_ps(mn01, mn23), _mm256_min_ps(mn56, mn78));

            let mx01 = _mm256_max_ps(n0, n1);
            let mx23 = _mm256_max_ps(n2, n3);
            let mx56 = _mm256_max_ps(n5, n6);
            let mx78 = _mm256_max_ps(n7, n8);
            let mx = _mm256_max_ps(_mm256_max_ps(mx01, mx23), _mm256_max_ps(mx56, mx78));

            let mask = defect_mask(center, mn, mx, abs_v, rel_v);
            let bad = _mm256_movemask_ps(mask);

            out_row[x..x + 8].copy_from_slice(&r_mid[x..x + 8]);
            if bad != 0 {
                for k in 0..8 {
                    let xi = x + k;
                    let c = r_mid[xi];
                    if (bad & (1 << k)) != 0 {
                        out_row[xi] = from_median(median9([
                            r_top[xi - 2], r_top[xi], r_top[xi + 2],
                            r_mid[xi - 2], c,         r_mid[xi + 2],
                            r_bot[xi - 2], r_bot[xi], r_bot[xi + 2],
                        ].map(Into::into)));
                        fixed += 1;
                    }
                }
            }
        }
        x += 8;
    }
    (x, fixed)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dpc_row_u16_avx2(
    r_top: &[u16],
    r_mid: &[u16],
    r_bot: &[u16],
    out_row: &mut [f32],
    width: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> (usize, usize) {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load8_u16_as_f32(ptr: *const u16) -> __m256 {
        unsafe { _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.cast()))) }
    }

    let mut fixed = 0usize;
    let mut x = 2usize;
    let abs_v = _mm256_set1_ps(abs_thr);
    let rel_v = _mm256_set1_ps(rel_thr);
    let limit = width.saturating_sub(2);

    while x + 8 <= limit {
        unsafe {
            let n0 = load8_u16_as_f32(r_top.as_ptr().add(x - 2));
            let n1 = load8_u16_as_f32(r_top.as_ptr().add(x));
            let n2 = load8_u16_as_f32(r_top.as_ptr().add(x + 2));
            let n3 = load8_u16_as_f32(r_mid.as_ptr().add(x - 2));
            let center = load8_u16_as_f32(r_mid.as_ptr().add(x));
            let n5 = load8_u16_as_f32(r_mid.as_ptr().add(x + 2));
            let n6 = load8_u16_as_f32(r_bot.as_ptr().add(x - 2));
            let n7 = load8_u16_as_f32(r_bot.as_ptr().add(x));
            let n8 = load8_u16_as_f32(r_bot.as_ptr().add(x + 2));

            let mn = _mm256_min_ps(
                _mm256_min_ps(_mm256_min_ps(n0, n1), _mm256_min_ps(n2, n3)),
                _mm256_min_ps(_mm256_min_ps(n5, n6), _mm256_min_ps(n7, n8)),
            );
            let mx = _mm256_max_ps(
                _mm256_max_ps(_mm256_max_ps(n0, n1), _mm256_max_ps(n2, n3)),
                _mm256_max_ps(_mm256_max_ps(n5, n6), _mm256_max_ps(n7, n8)),
            );

            let mask = defect_mask(center, mn, mx, abs_v, rel_v);
            let bad = _mm256_movemask_ps(mask);

            let result = if bad == 0 {
                center
            } else {
                fixed += bad.count_ones() as usize;
                // All inputs are exactly representable u16 values.
                let med = crate::median9_by(
                    [n0, n1, n2, n3, center, n5, n6, n7, n8],
                    |a, b| _mm256_min_ps(a, b),
                    |a, b| _mm256_max_ps(a, b),
                );
                _mm256_blendv_ps(center, med, mask)
            };
            _mm256_storeu_ps(out_row.as_mut_ptr().add(x), result);
        }
        x += 8;
    }
    (x, fixed)
}

#[inline(always)]
fn dpc_pixel(
    n0: f32, n1: f32, n2: f32,
    n3: f32, center: f32, n5: f32,
    n6: f32, n7: f32, n8: f32,
    abs_thr: f32,
    rel_thr: f32,
) -> (f32, bool) {
    let mn = n0.min(n1).min(n2).min(n3).min(n5).min(n6).min(n7).min(n8);
    let mx = n0.max(n1).max(n2).max(n3).max(n5).max(n6).max(n7).max(n8);
    let thr_hi = abs_thr.max(rel_thr * mx);
    let thr_lo = abs_thr.max(rel_thr * mn);
    if center > mx + thr_hi || center < mn - thr_lo {
        (median9([n0, n1, n2, n3, center, n5, n6, n7, n8]), true)
    } else {
        (center, false)
    }
}

#[allow(clippy::too_many_arguments)]
fn dpc_rows_impl<S: Copy, D: Copy>(
    src: &[S],
    dst_rows: &mut [D],
    y_start: usize,
    width: usize,
    height: usize,
    mut simd_row: impl FnMut(&[S], &[S], &[S], &mut [D]) -> (usize, usize),
    mut scalar_px: impl FnMut(S, S, S, S, S, S, S, S, S) -> (D, bool),
) -> usize {
    let mut fixed = 0usize;
    let row_count = dst_rows.len() / width;
    for dy_local in 0..row_count {
        let y = y_start + dy_local;
        let py = y % 2;
        let cy = y / 2;
        let ch_h = (height - py).div_ceil(2);
        let ry_m1 = reflect_idx(cy as isize - 1, ch_h) * 2 + py;
        let ry_p1 = reflect_idx(cy as isize + 1, ch_h) * 2 + py;
        let r_top = &src[ry_m1 * width..(ry_m1 + 1) * width];
        let r_mid = &src[y * width..(y + 1) * width];
        let r_bot = &src[ry_p1 * width..(ry_p1 + 1) * width];
        let out_row = &mut dst_rows[dy_local * width..(dy_local + 1) * width];

        let left_end = width.min(2);
        let inner_end = width.saturating_sub(2);
        for x in (0..left_end).chain(inner_end.max(left_end)..width) {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;
            let (val, hit) = scalar_px(
                r_top[rx_m1], r_top[x], r_top[rx_p1],
                r_mid[rx_m1], r_mid[x], r_mid[rx_p1],
                r_bot[rx_m1], r_bot[x], r_bot[rx_p1],
            );
            out_row[x] = val;
            fixed += usize::from(hit);
        }

        let mut x = 2usize;
        if inner_end > 2 {
            let (next_x, simd_fixed) = simd_row(r_top, r_mid, r_bot, out_row);
            x = next_x;
            fixed += simd_fixed;
        }
        while x < inner_end {
            let (val, hit) = scalar_px(
                r_top[x - 2], r_top[x], r_top[x + 2],
                r_mid[x - 2], r_mid[x], r_mid[x + 2],
                r_bot[x - 2], r_bot[x], r_bot[x + 2],
            );
            out_row[x] = val;
            fixed += usize::from(hit);
            x += 1;
        }
    }
    fixed
}

fn dpc_rows(
    src: &[f32],
    dst_rows: &mut [f32],
    y_start: usize,
    width: usize,
    height: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> usize {
    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();
    dpc_rows_impl(
        src, dst_rows, y_start, width, height,
        |r_top, r_mid, r_bot, out_row| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                return unsafe {
                    dpc_row_avx2(r_top, r_mid, r_bot, out_row, width, abs_thr, rel_thr,
                                 |p| core::arch::x86_64::_mm256_loadu_ps(p), |x| x)
                };
            }
            let _ = (r_top, r_mid, r_bot, out_row);
            (2, 0)
        },
        |a, b, c, d, e, f, g, h, i| dpc_pixel(a, b, c, d, e, f, g, h, i, abs_thr, rel_thr),
    )
}

fn dpc_rows_u8(
    src: &[u8], dst: &mut [u8], start: usize, width: usize, height: usize,
    abs_thr: f32, rel_thr: f32,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    let avx2 = crate::has_avx2();
    dpc_rows_impl(
        src, dst, start, width, height,
        |top, mid, bot, out| {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                use core::arch::x86_64::*;
                // Load exactly eight bytes even at the last interior block.
                return unsafe {
                    dpc_row_avx2(top, mid, bot, out, width, abs_thr, rel_thr,
                        |p| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()))),
                        |x| x as u8)
                };
            }
            let _ = (top, mid, bot, out);
            (2, 0)
        },
        |a, b, c, d, e, f, g, h, i| {
            let (v, hit) = dpc_pixel_u16(a.into(), b.into(), c.into(), d.into(), e.into(),
                                          f.into(), g.into(), h.into(), i.into(), abs_thr, rel_thr);
            (v as u8, hit)
        },
    )
}

/// Correct a Bayer8 plane directly. The median of nine bytes is always a byte.
/// # Safety
/// Supply separate width * height byte planes, valid coordinate arrays for
/// defect_count pairs when present, and an optional writable count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_dpc_u8_v1(
    src: *const u8, dst: *mut u8, width: usize, height: usize,
    white_level: f32, abs_thr_10bit: f32, rel_thr: f32,
    defect_ys: *const i32, defect_xs: *const i32, defect_count: usize,
    out_fixed: *mut usize,
) -> i32 {
    unsafe {
        dpc_ffi_common(src, dst, width, height, white_level, abs_thr_10bit, rel_thr,
                       defect_ys, defect_xs, defect_count, out_fixed,
                       dpc_rows_u8, f32::from, |x| x as u8)
    }
}

fn dpc_rows_u16(
    src: &[u16],
    dst_rows: &mut [f32],
    y_start: usize,
    width: usize,
    height: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> usize {
    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();
    dpc_rows_impl(
        src, dst_rows, y_start, width, height,
        |r_top, r_mid, r_bot, out_row| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                return unsafe { dpc_row_u16_avx2(r_top, r_mid, r_bot, out_row, width, abs_thr, rel_thr) };
            }
            let _ = (r_top, r_mid, r_bot, out_row);
            (2, 0)
        },
        |a, b, c, d, e, f, g, h, i| dpc_pixel(
            f32::from(a), f32::from(b), f32::from(c),
            f32::from(d), f32::from(e), f32::from(f),
            f32::from(g), f32::from(h), f32::from(i),
            abs_thr, rel_thr,
        ),
    )
}

/// Defect pixel correction on a 2D Bayer plane in float32.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height` `f32` values.
#[allow(clippy::too_many_arguments)]
unsafe fn dpc_ffi_common<S: Copy + Send + Sync, D: Copy + PartialEq + Send + Sync>(
    src: *const S,
    dst: *mut D,
    width: usize,
    height: usize,
    white_level: f32,
    abs_thr_10bit: f32,
    rel_thr: f32,
    defect_ys: *const i32,
    defect_xs: *const i32,
    defect_count: usize,
    out_fixed: *mut usize,
    rows_fn: fn(&[S], &mut [D], usize, usize, usize, f32, f32) -> usize,
    to_f32: fn(S) -> f32,
    from_med: fn(f32) -> D,
) -> i32 {
    if !white_level.is_finite() || white_level <= 0.0 {
        return -1;
    }
    let Some(pixels) = crate::checked_samples(width, height, 1) else {
        return -1;
    };
    let (Some(src_slice), Some(dst_slice)) = (
        unsafe { crate::ffi_slice(src, pixels) },
        unsafe { crate::ffi_slice_mut(dst, pixels) },
    ) else {
        return -1;
    };
    let abs_thr = abs_thr_10bit * white_level / 1023.0;

    let fixed_acc = core::sync::atomic::AtomicUsize::new(0);
    crate::parallel_rows_mut(dst_slice, width, height, pixels, 262_144, |y_start, chunk| {
        let n = rows_fn(src_slice, chunk, y_start, width, height, abs_thr, rel_thr);
        fixed_acc.fetch_add(n, core::sync::atomic::Ordering::Relaxed);
    });
    let mut fixed = fixed_acc.into_inner();

    if defect_count > 0 && !defect_ys.is_null() && !defect_xs.is_null() {
        let ys = unsafe { slice::from_raw_parts(defect_ys, defect_count) };
        let xs = unsafe { slice::from_raw_parts(defect_xs, defect_count) };
        for (&y_i, &x_i) in ys.iter().zip(xs.iter()) {
            if y_i >= 0 && x_i >= 0 {
                let (y, x) = (y_i as usize, x_i as usize);
                if y < height && x < width {
                    let idx = y * width + x;
                    let py = y % 2;
                    let px = x % 2;
                    let cy = y / 2;
                    let cx = x / 2;
                    let ch_h = (height - py).div_ceil(2);
                    let ch_w = (width - px).div_ceil(2);
                    let mut vals = [0.0f32; 9];
                    let mut k = 0usize;
                    for dy in -1isize..=1 {
                        let ry = reflect_idx(cy as isize + dy, ch_h) * 2 + py;
                        for dx in -1isize..=1 {
                            let rx = reflect_idx(cx as isize + dx, ch_w) * 2 + px;
                            vals[k] = to_f32(src_slice[ry * width + rx]);
                            k += 1;
                        }
                    }
                    let med = from_med(median9(vals));
                    let orig = from_med(to_f32(src_slice[idx]));
                    if dst_slice[idx] == orig && dst_slice[idx] != med {
                        fixed += 1;
                    }
                    dst_slice[idx] = med;
                }
            }
        }
    }

    if !out_fixed.is_null() {
        unsafe { *out_fixed = fixed };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_dpc_v1(
    src: *const f32,
    dst: *mut f32,
    width: usize,
    height: usize,
    white_level: f32,
    abs_thr_10bit: f32,
    rel_thr: f32,
    defect_ys: *const i32,
    defect_xs: *const i32,
    defect_count: usize,
    out_fixed: *mut usize,
) -> i32 {
    unsafe {
        dpc_ffi_common(
            src, dst, width, height, white_level, abs_thr_10bit, rel_thr,
            defect_ys, defect_xs, defect_count, out_fixed,
            dpc_rows, |v| v, |m| m,
        )
    }
}

/// Defect pixel correction reading a 2D Bayer plane in uint16 directly into float32.
///
/// # Safety
/// `src` (`u16`) and `dst` (`f32`) must be valid, aligned and disjoint for `width * height` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_dpc_u16_to_f32_v1(
    src: *const u16,
    dst: *mut f32,
    width: usize,
    height: usize,
    white_level: f32,
    abs_thr_10bit: f32,
    rel_thr: f32,
    defect_ys: *const i32,
    defect_xs: *const i32,
    defect_count: usize,
    out_fixed: *mut usize,
) -> i32 {
    unsafe {
        dpc_ffi_common(
            src, dst, width, height, white_level, abs_thr_10bit, rel_thr,
            defect_ys, defect_xs, defect_count, out_fixed,
            dpc_rows_u16, f32::from, |m| m,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dpc_row_u16_to_u16_avx2(
    r_top: &[u16],
    r_mid: &[u16],
    r_bot: &[u16],
    out_row: &mut [u16],
    width: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> (usize, usize) {
    use core::arch::x86_64::*;

    let mut fixed = 0usize;
    let mut x = 2usize;
    let abs_u16 = abs_thr.floor().clamp(0.0, 65535.0) as u16;
    let rel_q16 = (rel_thr * 65536.0).floor().clamp(0.0, 65535.0) as u16;
    let abs_v = _mm256_set1_epi16(abs_u16 as i16);
    let rel_v = _mm256_set1_epi16(rel_q16 as i16);
    let limit = width.saturating_sub(2);

    while x + 16 <= limit {
        unsafe {
            let t_ptr = r_top.as_ptr().add(x);
            let m_ptr = r_mid.as_ptr().add(x);
            let b_ptr = r_bot.as_ptr().add(x);

            let n0 = _mm256_loadu_si256(t_ptr.sub(2).cast());
            let n1 = _mm256_loadu_si256(t_ptr.cast());
            let n2 = _mm256_loadu_si256(t_ptr.add(2).cast());
            let n3 = _mm256_loadu_si256(m_ptr.sub(2).cast());
            let center = _mm256_loadu_si256(m_ptr.cast());
            let n5 = _mm256_loadu_si256(m_ptr.add(2).cast());
            let n6 = _mm256_loadu_si256(b_ptr.sub(2).cast());
            let n7 = _mm256_loadu_si256(b_ptr.cast());
            let n8 = _mm256_loadu_si256(b_ptr.add(2).cast());

            let mn01 = _mm256_min_epu16(n0, n1);
            let mn23 = _mm256_min_epu16(n2, n3);
            let mn56 = _mm256_min_epu16(n5, n6);
            let mn78 = _mm256_min_epu16(n7, n8);
            let mn = _mm256_min_epu16(_mm256_min_epu16(mn01, mn23), _mm256_min_epu16(mn56, mn78));

            let mx01 = _mm256_max_epu16(n0, n1);
            let mx23 = _mm256_max_epu16(n2, n3);
            let mx56 = _mm256_max_epu16(n5, n6);
            let mx78 = _mm256_max_epu16(n7, n8);
            let mx = _mm256_max_epu16(_mm256_max_epu16(mx01, mx23), _mm256_max_epu16(mx56, mx78));

            let thr_hi = _mm256_max_epu16(abs_v, _mm256_mulhi_epu16(mx, rel_v));
            let thr_lo = _mm256_max_epu16(abs_v, _mm256_mulhi_epu16(mn, rel_v));

            let hi_bound = _mm256_adds_epu16(mx, thr_hi);
            let lo_bound = _mm256_subs_epu16(mn, thr_lo);
            let hi_bad = _mm256_subs_epu16(center, hi_bound);
            let lo_bad = _mm256_subs_epu16(lo_bound, center);
            let any = _mm256_or_si256(hi_bad, lo_bad);

            let result = if _mm256_testz_si256(any, any) != 0 {
                center
            } else {
                // Q16 is only a prefilter. Recheck both halves in f32 to
                // preserve the scalar thresholds even near rounding boundaries.
                let widen = |v| _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v));
                let low = |v| widen(_mm256_castsi256_si128(v));
                let high = |v| widen(_mm256_extracti128_si256::<1>(v));
                let abs = _mm256_set1_ps(abs_thr);
                let rel = _mm256_set1_ps(rel_thr);
                let check = |c, lo, hi| _mm256_castps_si256(defect_mask(c, lo, hi, abs, rel));
                let lower = check(low(center), low(mn), low(mx));
                let upper = check(high(center), high(mn), high(mx));
                // packs_epi32 interleaves 128-bit halves. Restore sample order.
                let mask = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(lower, upper));
                let mask = _mm256_andnot_si256(
                    _mm256_cmpeq_epi16(any, _mm256_setzero_si256()), mask,
                );
                fixed += _mm256_movemask_epi8(mask).count_ones() as usize / 2;
                let med = crate::median9_by(
                    [n0, n1, n2, n3, center, n5, n6, n7, n8],
                    |a, b| _mm256_min_epu16(a, b),
                    |a, b| _mm256_max_epu16(a, b),
                );
                _mm256_blendv_epi8(center, med, mask)
            };
            _mm256_storeu_si256(out_row.as_mut_ptr().add(x).cast(), result);
        }
        x += 16;
    }
    (x, fixed)
}

#[cfg(target_arch = "aarch64")]
unsafe fn dpc_row_u16_to_u16_neon(
    r_top: &[u16],
    r_mid: &[u16],
    r_bot: &[u16],
    out_row: &mut [u16],
    width: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> (usize, usize) {
    use core::arch::aarch64::*;

    let mut fixed = 0usize;
    let mut x = 2usize;
    let abs_u16 = abs_thr.floor().clamp(0.0, 65535.0) as u16;
    let rel_q16 = (rel_thr * 65536.0).floor().clamp(0.0, 65535.0) as u16;
    let abs_v = unsafe { vdupq_n_u16(abs_u16) };
    let rel_v = unsafe { vdupq_n_u16(rel_q16) };
    let limit = width.saturating_sub(2);

    #[inline(always)]
    unsafe fn mulhi_u16(a: uint16x8_t, b_low: uint16x4_t) -> uint16x8_t {
        unsafe {
            let lo = vshrn_n_u32::<16>(vmull_u16(vget_low_u16(a), b_low));
            let hi = vshrn_n_u32::<16>(vmull_u16(vget_high_u16(a), b_low));
            vcombine_u16(lo, hi)
        }
    }

    while x + 8 <= limit {
        unsafe {
            let t_ptr = r_top.as_ptr().add(x);
            let m_ptr = r_mid.as_ptr().add(x);
            let b_ptr = r_bot.as_ptr().add(x);

            let n0 = vld1q_u16(t_ptr.sub(2));
            let n1 = vld1q_u16(t_ptr);
            let n2 = vld1q_u16(t_ptr.add(2));
            let n3 = vld1q_u16(m_ptr.sub(2));
            let center = vld1q_u16(m_ptr);
            let n5 = vld1q_u16(m_ptr.add(2));
            let n6 = vld1q_u16(b_ptr.sub(2));
            let n7 = vld1q_u16(b_ptr);
            let n8 = vld1q_u16(b_ptr.add(2));

            let mn01 = vminq_u16(n0, n1);
            let mn23 = vminq_u16(n2, n3);
            let mn56 = vminq_u16(n5, n6);
            let mn78 = vminq_u16(n7, n8);
            let mn = vminq_u16(vminq_u16(mn01, mn23), vminq_u16(mn56, mn78));

            let mx01 = vmaxq_u16(n0, n1);
            let mx23 = vmaxq_u16(n2, n3);
            let mx56 = vmaxq_u16(n5, n6);
            let mx78 = vmaxq_u16(n7, n8);
            let mx = vmaxq_u16(vmaxq_u16(mx01, mx23), vmaxq_u16(mx56, mx78));

            let thr_hi = vmaxq_u16(abs_v, mulhi_u16(mx, vget_low_u16(rel_v)));
            let thr_lo = vmaxq_u16(abs_v, mulhi_u16(mn, vget_low_u16(rel_v)));

            let hi_bound = vqaddq_u16(mx, thr_hi);
            let lo_bound = vqsubq_u16(mn, thr_lo);
            let hi_bad = vqsubq_u16(center, hi_bound);
            let lo_bad = vqsubq_u16(lo_bound, center);
            let any = vorrq_u16(hi_bad, lo_bad);

            vst1q_u16(out_row.as_mut_ptr().add(x), center);
            if vmaxvq_u16(any) != 0 {
                let mut lanes = [0u16; 8];
                vst1q_u16(lanes.as_mut_ptr(), any);
                for (k, &flag) in lanes.iter().enumerate() {
                    if flag != 0 {
                        let xi = x + k;
                        let (val, hit) = dpc_pixel_u16(
                            r_top[xi - 2], r_top[xi], r_top[xi + 2],
                            r_mid[xi - 2], r_mid[xi], r_mid[xi + 2],
                            r_bot[xi - 2], r_bot[xi], r_bot[xi + 2],
                            abs_thr, rel_thr,
                        );
                        out_row[xi] = val;
                        fixed += usize::from(hit);
                    }
                }
            }
        }
        x += 8;
    }
    (x, fixed)
}

#[allow(clippy::too_many_arguments)]
fn dpc_rows_u16_to_u16(
    src: &[u16],
    dst_rows: &mut [u16],
    y_start: usize,
    width: usize,
    height: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> usize {
    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();
    let int_ok = (0.0..1.0).contains(&rel_thr) && (0.0..=65535.0).contains(&abs_thr);
    dpc_rows_impl(
        src, dst_rows, y_start, width, height,
        |r_top, r_mid, r_bot, out_row| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && int_ok {
                return unsafe { dpc_row_u16_to_u16_avx2(r_top, r_mid, r_bot, out_row, width, abs_thr, rel_thr) };
            }
            #[cfg(target_arch = "aarch64")]
            if int_ok {
                return unsafe { dpc_row_u16_to_u16_neon(r_top, r_mid, r_bot, out_row, width, abs_thr, rel_thr) };
            }
            let _ = (r_top, r_mid, r_bot, out_row, int_ok);
            (2, 0)
        },
        |a, b, c, d, e, f, g, h, i| dpc_pixel_u16(a, b, c, d, e, f, g, h, i, abs_thr, rel_thr),
    )
}

/// Defect pixel correction reading and writing a 2D uint16 Bayer plane directly.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height` `u16` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_dpc_u16_v1(
    src: *const u16,
    dst: *mut u16,
    width: usize,
    height: usize,
    white_level: f32,
    abs_thr_10bit: f32,
    rel_thr: f32,
    defect_ys: *const i32,
    defect_xs: *const i32,
    defect_count: usize,
    out_fixed: *mut usize,
) -> i32 {
    unsafe {
        dpc_ffi_common(
            src, dst, width, height, white_level, abs_thr_10bit, rel_thr,
            defect_ys, defect_xs, defect_count, out_fixed,
            dpc_rows_u16_to_u16, f32::from, |m| (m + 0.5).clamp(0.0, 65535.0) as u16,
        )
    }
}

