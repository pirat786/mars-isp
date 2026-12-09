use core::{mem::size_of, slice};
use super::Sample;
#[cfg(test)]
use super::{PATTERNS, ea_demosaic::demosaic_rows, mars_isp_demosaic_malvar_v1, mars_isp_demosaic_v1};

fn unpack_mono10_rows(
    input: &[u8],
    output: &mut [u16],
    width: usize,
    stride: usize,
    row_bytes: usize,
) {
    for (row, out) in input.chunks_exact(stride).zip(output.chunks_exact_mut(width)) {
        for (packed, pixels) in row[..row_bytes]
            .chunks_exact(5)
            .zip(out.chunks_exact_mut(4))
        {
            let low = u16::from(packed[4]);
            pixels[0] = (u16::from(packed[0]) << 2) | (low & 3);
            pixels[1] = (u16::from(packed[1]) << 2) | ((low >> 2) & 3);
            pixels[2] = (u16::from(packed[2]) << 2) | ((low >> 4) & 3);
            pixels[3] = (u16::from(packed[3]) << 2) | ((low >> 6) & 3);
        }
    }
}

/// Decode the Mars/Hikrobot format that stores four high bytes followed by one
/// byte containing the four low two-bit samples.
///
/// # Safety
/// src must be valid for height * stride bytes and dst for width * height
/// aligned u16 samples. The buffers must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_unpack_mono10_v1(
    src: *const u8,
    dst: *mut u16,
    width: usize,
    height: usize,
    stride: usize,
) -> i32 {
    let Some(row_bytes) = (width / 4).checked_mul(5) else {
        return -1;
    };
    let Some(input_len) = stride.checked_mul(height) else {
        return -1;
    };
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0
        || width % 4 != 0
        || stride < row_bytes
        || src.is_null()
        || dst.is_null()
        || !dst.is_aligned()
        || input_len > isize::MAX as usize
        || pixels > isize::MAX as usize / size_of::<u16>()
    {
        return -1;
    }
    let input = unsafe { slice::from_raw_parts(src, input_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, pixels) };

    crate::parallel_zip_rows(input, output, stride, width, height, pixels, 262_144, |_, in_chunk, out_chunk| {
        unpack_mono10_rows(in_chunk, out_chunk, width, stride, row_bytes);
    });
    0
}

fn bayer_cells_rows<T: Sample>(
    src: &[T],
    dst_rows: &mut [T],
    oy_start: usize,
    src_width: usize,
    out_width: usize,
    pattern: usize,
    step: usize,
) {
    let dst_stride = out_width * 3;
    let out_rows = dst_rows.len() / dst_stride;
    let stride2 = step * 2;
    for doy in 0..out_rows {
        let sy = (oy_start + doy) * stride2;
        let r0 = &src[sy * src_width..(sy + 1) * src_width];
        let r1 = &src[(sy + 1) * src_width..(sy + 2) * src_width];
        let out_row = &mut dst_rows[doy * dst_stride..(doy + 1) * dst_stride];
        for ox in 0..out_width {
            let sx = ox * stride2;
            let (a, b, c, d) = (
                r0[sx].to_u32(),
                r0[sx + 1].to_u32(),
                r1[sx].to_u32(),
                r1[sx + 1].to_u32(),
            );
            let (r, g, bl) = match pattern {
                0 => (a, (b + c) >> 1, d),
                1 => (d, (b + c) >> 1, a),
                2 => (b, (a + d) >> 1, c),
                _ => (c, (a + d) >> 1, b),
            };
            let base = ox * 3;
            out_row[base] = T::from_u32(r);
            out_row[base + 1] = T::from_u32(g);
            out_row[base + 2] = T::from_u32(bl);
        }
    }
}

/// Downsample 2x2 Bayer cells into RGB with step `cell_step` (8- or 16-bit).
///
/// # Safety
/// `src` must contain `width * height` samples and `dst` must contain `out_h * out_w * 3`
/// samples, aligned for `u16` when `sample_bytes == 2`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_bayer_cells_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    cell_step: usize,
    sample_bytes: usize,
) -> i32 {
    if pattern >= 4 || src.is_null() || dst.is_null() || width < 2 || height < 2 {
        return -1;
    }
    let even_w = width & !1;
    let even_h = height & !1;
    let step = cell_step.max(1);
    let out_w = (even_w / 2).div_ceil(step);
    let out_h = (even_h / 2).div_ceil(step);
    let Some(src_pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(dst_samples) = out_w.checked_mul(out_h).and_then(|p| p.checked_mul(3)) else {
        return -1;
    };

    let run_typed = |s: &[u8], d: &mut [u8]| {
        let dst_stride = out_w * 3;
        crate::parallel_rows_mut(d, dst_stride, out_h, out_w * out_h, 65_536, |oy_start, chunk| {
            bayer_cells_rows(s, chunk, oy_start, width, out_w, pattern, step);
        });
    };
    let run_typed_u16 = |s: &[u16], d: &mut [u16]| {
        let dst_stride = out_w * 3;
        crate::parallel_rows_mut(d, dst_stride, out_h, out_w * out_h, 65_536, |oy_start, chunk| {
            bayer_cells_rows(s, chunk, oy_start, width, out_w, pattern, step);
        });
    };

    unsafe {
        match sample_bytes {
            1 if dst_samples <= isize::MAX as usize => {
                run_typed(
                    slice::from_raw_parts(src, src_pixels),
                    slice::from_raw_parts_mut(dst, dst_samples),
                );
            }
            2 if dst_samples <= isize::MAX as usize / size_of::<u16>()
                && src.cast::<u16>().is_aligned()
                && dst.cast::<u16>().is_aligned() =>
            {
                run_typed_u16(
                    slice::from_raw_parts(src.cast::<u16>(), src_pixels),
                    slice::from_raw_parts_mut(dst.cast::<u16>(), dst_samples),
                );
            }
            _ => return -1,
        }
    }
    0
}

#[inline(always)]
fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if i < 0 {
        ((-i - 1) as usize) % len
    } else if i as usize >= len {
        let over = i as usize - len;
        (len - 1).saturating_sub(over % len)
    } else {
        i as usize
    }
}

#[inline(always)]
fn median9(mut v: [f32; 9]) -> f32 {
    for i in 1..9 {
        let key = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > key {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = key;
    }
    v[4]
}

#[inline(always)]
fn cfa_median_at(src: &[f32], width: usize, height: usize, y: usize, x: usize) -> f32 {
    let py = y % 2;
    let px = x % 2;
    let cy = y / 2;
    let cx = x / 2;
    let ch_h = (height - py).div_ceil(2);
    let ch_w = (width - px).div_ceil(2);
    let mut vals = [0.0f32; 9];
    let mut k = 0;
    for dy in -1..=1isize {
        let ry = reflect_idx(cy as isize + dy, ch_h) * 2 + py;
        let row = &src[ry * width..(ry + 1) * width];
        for dx in -1..=1isize {
            let rx = reflect_idx(cx as isize + dx, ch_w) * 2 + px;
            vals[k] = row[rx];
            k += 1;
        }
    }
    median9(vals)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dpc_row_f32_avx2(
    r_top: &[f32],
    r_mid: &[f32],
    r_bot: &[f32],
    out_row: &mut [f32],
    width: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> (usize, usize) {
    use core::arch::x86_64::*;

    let mut fixed = 0usize;
    let mut x = 2usize;
    let abs_v = _mm256_set1_ps(abs_thr);
    let rel_v = _mm256_set1_ps(rel_thr);
    let limit = width.saturating_sub(2);

    while x + 8 <= limit {
        unsafe {
            let n0 = _mm256_loadu_ps(r_top.as_ptr().add(x - 2));
            let n1 = _mm256_loadu_ps(r_top.as_ptr().add(x));
            let n2 = _mm256_loadu_ps(r_top.as_ptr().add(x + 2));
            let n3 = _mm256_loadu_ps(r_mid.as_ptr().add(x - 2));
            let center = _mm256_loadu_ps(r_mid.as_ptr().add(x));
            let n5 = _mm256_loadu_ps(r_mid.as_ptr().add(x + 2));
            let n6 = _mm256_loadu_ps(r_bot.as_ptr().add(x - 2));
            let n7 = _mm256_loadu_ps(r_bot.as_ptr().add(x));
            let n8 = _mm256_loadu_ps(r_bot.as_ptr().add(x + 2));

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

            let thr_hi = _mm256_max_ps(abs_v, _mm256_mul_ps(rel_v, mx));
            let thr_lo = _mm256_max_ps(abs_v, _mm256_mul_ps(rel_v, mn));
            let hi_mask = _mm256_cmp_ps(center, _mm256_add_ps(mx, thr_hi), _CMP_GT_OQ);
            let lo_mask = _mm256_cmp_ps(center, _mm256_sub_ps(mn, thr_lo), _CMP_LT_OQ);
            let bad = _mm256_movemask_ps(_mm256_or_ps(hi_mask, lo_mask));

            if bad == 0 {
                _mm256_storeu_ps(out_row.as_mut_ptr().add(x), center);
            } else {
                for k in 0..8 {
                    let xi = x + k;
                    let c = r_mid[xi];
                    if (bad & (1 << k)) != 0 {
                        out_row[xi] = median9([
                            r_top[xi - 2], r_top[xi], r_top[xi + 2],
                            r_mid[xi - 2], c,         r_mid[xi + 2],
                            r_bot[xi - 2], r_bot[xi], r_bot[xi + 2],
                        ]);
                        fixed += 1;
                    } else {
                        out_row[xi] = c;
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

            let thr_hi = _mm256_max_ps(abs_v, _mm256_mul_ps(rel_v, mx));
            let thr_lo = _mm256_max_ps(abs_v, _mm256_mul_ps(rel_v, mn));
            let hi_mask = _mm256_cmp_ps(center, _mm256_add_ps(mx, thr_hi), _CMP_GT_OQ);
            let lo_mask = _mm256_cmp_ps(center, _mm256_sub_ps(mn, thr_lo), _CMP_LT_OQ);
            let bad = _mm256_movemask_ps(_mm256_or_ps(hi_mask, lo_mask));

            if bad == 0 {
                _mm256_storeu_ps(out_row.as_mut_ptr().add(x), center);
            } else {
                for k in 0..8 {
                    let xi = x + k;
                    let c = f32::from(r_mid[xi]);
                    if (bad & (1 << k)) != 0 {
                        out_row[xi] = median9([
                            f32::from(r_top[xi - 2]), f32::from(r_top[xi]), f32::from(r_top[xi + 2]),
                            f32::from(r_mid[xi - 2]), c,                    f32::from(r_mid[xi + 2]),
                            f32::from(r_bot[xi - 2]), f32::from(r_bot[xi]), f32::from(r_bot[xi + 2]),
                        ]);
                        fixed += 1;
                    } else {
                        out_row[xi] = c;
                    }
                }
            }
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

fn dpc_rows(
    src: &[f32],
    dst_rows: &mut [f32],
    y_start: usize,
    width: usize,
    height: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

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
        for x in 0..left_end {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;
            let (val, hit) = dpc_pixel(
                r_top[rx_m1], r_top[x], r_top[rx_p1],
                r_mid[rx_m1], r_mid[x], r_mid[rx_p1],
                r_bot[rx_m1], r_bot[x], r_bot[rx_p1],
                abs_thr, rel_thr,
            );
            out_row[x] = val;
            fixed += usize::from(hit);
        }

        let inner_end = width.saturating_sub(2);
        let mut x = 2usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && inner_end > 2 {
            let (next_x, avx_fixed) = unsafe {
                dpc_row_f32_avx2(r_top, r_mid, r_bot, out_row, width, abs_thr, rel_thr)
            };
            x = next_x;
            fixed += avx_fixed;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx2;

        while x < inner_end {
            let (val, hit) = dpc_pixel(
                r_top[x - 2], r_top[x], r_top[x + 2],
                r_mid[x - 2], r_mid[x], r_mid[x + 2],
                r_bot[x - 2], r_bot[x], r_bot[x + 2],
                abs_thr, rel_thr,
            );
            out_row[x] = val;
            fixed += usize::from(hit);
            x += 1;
        }

        for x in inner_end.max(left_end)..width {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;
            let (val, hit) = dpc_pixel(
                r_top[rx_m1], r_top[x], r_top[rx_p1],
                r_mid[rx_m1], r_mid[x], r_mid[rx_p1],
                r_bot[rx_m1], r_bot[x], r_bot[rx_p1],
                abs_thr, rel_thr,
            );
            out_row[x] = val;
            fixed += usize::from(hit);
        }
    }
    fixed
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
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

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
        for x in 0..left_end {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;
            let (val, hit) = dpc_pixel(
                f32::from(r_top[rx_m1]), f32::from(r_top[x]), f32::from(r_top[rx_p1]),
                f32::from(r_mid[rx_m1]), f32::from(r_mid[x]), f32::from(r_mid[rx_p1]),
                f32::from(r_bot[rx_m1]), f32::from(r_bot[x]), f32::from(r_bot[rx_p1]),
                abs_thr, rel_thr,
            );
            out_row[x] = val;
            fixed += usize::from(hit);
        }

        let inner_end = width.saturating_sub(2);
        let mut x = 2usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && inner_end > 2 {
            let (next_x, avx_fixed) = unsafe {
                dpc_row_u16_avx2(r_top, r_mid, r_bot, out_row, width, abs_thr, rel_thr)
            };
            x = next_x;
            fixed += avx_fixed;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_avx2;

        while x < inner_end {
            let (val, hit) = dpc_pixel(
                f32::from(r_top[x - 2]), f32::from(r_top[x]), f32::from(r_top[x + 2]),
                f32::from(r_mid[x - 2]), f32::from(r_mid[x]), f32::from(r_mid[x + 2]),
                f32::from(r_bot[x - 2]), f32::from(r_bot[x]), f32::from(r_bot[x + 2]),
                abs_thr, rel_thr,
            );
            out_row[x] = val;
            fixed += usize::from(hit);
            x += 1;
        }

        for x in inner_end.max(left_end)..width {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;
            let (val, hit) = dpc_pixel(
                f32::from(r_top[rx_m1]), f32::from(r_top[x]), f32::from(r_top[rx_p1]),
                f32::from(r_mid[rx_m1]), f32::from(r_mid[x]), f32::from(r_mid[rx_p1]),
                f32::from(r_bot[rx_m1]), f32::from(r_bot[x]), f32::from(r_bot[rx_p1]),
                abs_thr, rel_thr,
            );
            out_row[x] = val;
            fixed += usize::from(hit);
        }
    }
    fixed
}

/// Defect pixel correction on a 2D Bayer plane in float32.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height` `f32` values.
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
    if src.is_null()
        || dst.is_null()
        || !src.is_aligned()
        || !dst.is_aligned()
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 || pixels > isize::MAX as usize / size_of::<f32>() {
        return -1;
    }
    let src_slice = unsafe { slice::from_raw_parts(src, pixels) };
    let dst_slice = unsafe { slice::from_raw_parts_mut(dst, pixels) };
    let abs_thr = abs_thr_10bit * white_level / 1023.0;

    let threads = crate::parallel_threads(height, pixels, 262_144);
    let mut fixed = if threads > 1 {
        let rows_per = height.div_ceil(threads);
        let counts: std::vec::Vec<usize> = std::thread::scope(|scope| {
            let mut handles = std::vec::Vec::with_capacity(threads);
            for (t_idx, chunk) in dst_slice.chunks_mut(rows_per * width).enumerate() {
                let y_start = t_idx * rows_per;
                handles.push(scope.spawn(move || {
                    dpc_rows(src_slice, chunk, y_start, width, height, abs_thr, rel_thr)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or(0)).collect()
        });
        counts.into_iter().sum()
    } else {
        dpc_rows(src_slice, dst_slice, 0, width, height, abs_thr, rel_thr)
    };

    if defect_count > 0 && !defect_ys.is_null() && !defect_xs.is_null() {
        let ys = unsafe { slice::from_raw_parts(defect_ys, defect_count) };
        let xs = unsafe { slice::from_raw_parts(defect_xs, defect_count) };
        for (&y_i, &x_i) in ys.iter().zip(xs.iter()) {
            if y_i >= 0 && x_i >= 0 {
                let (y, x) = (y_i as usize, x_i as usize);
                if y < height && x < width {
                    let idx = y * width + x;
                    let med = cfa_median_at(src_slice, width, height, y, x);
                    if dst_slice[idx] == src_slice[idx] && dst_slice[idx] != med {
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
    if src.is_null()
        || dst.is_null()
        || !src.is_aligned()
        || !dst.is_aligned()
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 || pixels > isize::MAX as usize / size_of::<f32>() {
        return -1;
    }
    let src_slice = unsafe { slice::from_raw_parts(src, pixels) };
    let dst_slice = unsafe { slice::from_raw_parts_mut(dst, pixels) };
    let abs_thr = abs_thr_10bit * white_level / 1023.0;

    let threads = crate::parallel_threads(height, pixels, 262_144);
    let mut fixed = if threads > 1 {
        let rows_per = height.div_ceil(threads);
        let counts: std::vec::Vec<usize> = std::thread::scope(|scope| {
            let mut handles = std::vec::Vec::with_capacity(threads);
            for (t_idx, chunk) in dst_slice.chunks_mut(rows_per * width).enumerate() {
                let y_start = t_idx * rows_per;
                handles.push(scope.spawn(move || {
                    dpc_rows_u16(src_slice, chunk, y_start, width, height, abs_thr, rel_thr)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or(0)).collect()
        });
        counts.into_iter().sum()
    } else {
        dpc_rows_u16(src_slice, dst_slice, 0, width, height, abs_thr, rel_thr)
    };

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
                            vals[k] = f32::from(src_slice[ry * width + rx]);
                            k += 1;
                        }
                    }
                    let med = median9(vals);
                    if dst_slice[idx] == f32::from(src_slice[idx]) && dst_slice[idx] != med {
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

fn dpc_rows_u16_to_u16(
    src: &[u16],
    dst_rows: &mut [u16],
    y_start: usize,
    width: usize,
    height: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let mut fixed = 0usize;
    let row_count = dst_rows.len() / width;
    let mut row_f32 = if use_avx2 { vec![0.0f32; width] } else { Vec::new() };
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
        for x in 0..left_end {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;
            let (val, hit) = dpc_pixel(
                f32::from(r_top[rx_m1]), f32::from(r_top[x]), f32::from(r_top[rx_p1]),
                f32::from(r_mid[rx_m1]), f32::from(r_mid[x]), f32::from(r_mid[rx_p1]),
                f32::from(r_bot[rx_m1]), f32::from(r_bot[x]), f32::from(r_bot[rx_p1]),
                abs_thr, rel_thr,
            );
            out_row[x] = (val + 0.5).clamp(0.0, 65535.0) as u16;
            fixed += usize::from(hit);
        }

        let inner_end = width.saturating_sub(2);
        let mut x = 2usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && inner_end > 2 {
            let (next_x, avx_fixed) = unsafe {
                dpc_row_u16_avx2(r_top, r_mid, r_bot, &mut row_f32, width, abs_thr, rel_thr)
            };
            for (dst_px, &v) in out_row[2..next_x].iter_mut().zip(row_f32[2..next_x].iter()) {
                *dst_px = (v + 0.5).clamp(0.0, 65535.0) as u16;
            }
            x = next_x;
            fixed += avx_fixed;
        }

        while x < inner_end {
            let (val, hit) = dpc_pixel(
                f32::from(r_top[x - 2]), f32::from(r_top[x]), f32::from(r_top[x + 2]),
                f32::from(r_mid[x - 2]), f32::from(r_mid[x]), f32::from(r_mid[x + 2]),
                f32::from(r_bot[x - 2]), f32::from(r_bot[x]), f32::from(r_bot[x + 2]),
                abs_thr, rel_thr,
            );
            out_row[x] = (val + 0.5).clamp(0.0, 65535.0) as u16;
            fixed += usize::from(hit);
            x += 1;
        }

        for x in inner_end.max(left_end)..width {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;
            let (val, hit) = dpc_pixel(
                f32::from(r_top[rx_m1]), f32::from(r_top[x]), f32::from(r_top[rx_p1]),
                f32::from(r_mid[rx_m1]), f32::from(r_mid[x]), f32::from(r_mid[rx_p1]),
                f32::from(r_bot[rx_m1]), f32::from(r_bot[x]), f32::from(r_bot[rx_p1]),
                abs_thr, rel_thr,
            );
            out_row[x] = (val + 0.5).clamp(0.0, 65535.0) as u16;
            fixed += usize::from(hit);
        }
    }
    fixed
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
    if src.is_null()
        || dst.is_null()
        || !src.is_aligned()
        || !dst.is_aligned()
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 || pixels > isize::MAX as usize / size_of::<u16>() {
        return -1;
    }
    let src_slice = unsafe { slice::from_raw_parts(src, pixels) };
    let dst_slice = unsafe { slice::from_raw_parts_mut(dst, pixels) };
    let abs_thr = abs_thr_10bit * white_level / 1023.0;

    let threads = crate::parallel_threads(height, pixels, 262_144);
    let mut fixed = if threads > 1 {
        let rows_per = height.div_ceil(threads);
        let counts: std::vec::Vec<usize> = std::thread::scope(|scope| {
            let mut handles = std::vec::Vec::with_capacity(threads);
            for (t_idx, chunk) in dst_slice.chunks_mut(rows_per * width).enumerate() {
                let y_start = t_idx * rows_per;
                handles.push(scope.spawn(move || {
                    dpc_rows_u16_to_u16(src_slice, chunk, y_start, width, height, abs_thr, rel_thr)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or(0)).collect()
        });
        counts.into_iter().sum()
    } else {
        dpc_rows_u16_to_u16(src_slice, dst_slice, 0, width, height, abs_thr, rel_thr)
    };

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
                            vals[k] = f32::from(src_slice[ry * width + rx]);
                            k += 1;
                        }
                    }
                    let med = (median9(vals) + 0.5).clamp(0.0, 65535.0) as u16;
                    if dst_slice[idx] == src_slice[idx] && dst_slice[idx] != med {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demosaic_rejects_unaligned_u16_and_bad_args() {
        let raw = [0u8; 64];
        let mut out = [0u8; 192];
        unsafe {
            assert_eq!(
                mars_isp_demosaic_v1(raw.as_ptr().add(1), out.as_mut_ptr(), 4, 4, 0, 2),
                -1
            );
            assert_eq!(mars_isp_demosaic_v1(raw.as_ptr(), out.as_mut_ptr(), 4, 4, 9, 1), -1);
            assert_eq!(mars_isp_demosaic_v1(raw.as_ptr(), out.as_mut_ptr(), 4, 4, 0, 4), -1);
        }
    }

    #[test]
    fn demosaic_u8_all_patterns_and_small_dims() {
        let small = [10u8; 4];
        let mut small_out = [99u8; 12];
        unsafe {
            assert_eq!(
                mars_isp_demosaic_v1(small.as_ptr(), small_out.as_mut_ptr(), 2, 2, 0, 1),
                0
            );
        }
        assert!(small_out.iter().all(|&v| v == 0));

        // 5x5 uniform green, red, blue checks on all 4 patterns
        let (w, h) = (5, 5);
        for pat in 0..4 {
            let mut bayer = vec![0u8; w * h];
            let colors = PATTERNS[pat];
            for y in 0..h {
                for x in 0..w {
                    let c = colors[(y % 2) * 2 + (x % 2)];
                    bayer[y * w + x] = match c {
                        0 => 200,
                        1 => 120,
                        _ => 40,
                    };
                }
            }
            let mut rgb = vec![0u8; w * h * 3];
            unsafe {
                assert_eq!(
                    mars_isp_demosaic_v1(bayer.as_ptr(), rgb.as_mut_ptr(), w, h, pat, 1),
                    0
                );
            }
            for px in rgb.chunks_exact(3) {
                assert_eq!(px, &[200, 120, 40], "pattern {pat}");
            }
        }
    }

    #[test]
    fn demosaic_u16_edge_aware_green() {
        let (w, h) = (5, 5);
        let mut bayer = vec![100u16; w * h];
        // Center (2, 2) in RGGB is Red; horizontal neighbors (1,2) and (3,2) have strong edge
        bayer[2 * w + 1] = 100;
        bayer[2 * w + 3] = 500;
        bayer[1 * w + 2] = 200;
        bayer[3 * w + 2] = 200;
        let mut rgb = vec![0u16; w * h * 3];
        unsafe {
            assert_eq!(
                mars_isp_demosaic_v1(
                    bayer.as_ptr().cast::<u8>(),
                    rgb.as_mut_ptr().cast::<u8>(),
                    w,
                    h,
                    0,
                    2
                ),
                0
            );
        }
        let center = (2 * w + 2) * 3;
        assert_eq!(rgb[center], 100);
        // Should pick vertical green (200) since |100 - 500| > |200 - 200|
        assert_eq!(rgb[center + 1], 200);
    }

    #[test]
    fn unpack_mono10_with_padding() {
        // 4 pixels + 2 padding bytes = 7 bytes/row, 2 rows
        let src = [
            10u8, 20, 30, 40, 0b11_10_01_00, 0xAA, 0xBB,
            50u8, 60, 70, 80, 0b00_01_10_11, 0xCC, 0xDD,
        ];
        let mut dst = [0u16; 8];
        unsafe {
            assert_eq!(mars_isp_unpack_mono10_v1(src.as_ptr(), dst.as_mut_ptr(), 4, 2, 7), 0);
        }
        assert_eq!(
            dst,
            [
                (10 << 2) | 0,
                (20 << 2) | 1,
                (30 << 2) | 2,
                (40 << 2) | 3,
                (50 << 2) | 3,
                (60 << 2) | 2,
                (70 << 2) | 1,
                (80 << 2) | 0,
            ]
        );
    }

    #[test]
    fn bayer_cells_u8_u16_and_step() {
        // 4x4 RGGB: two 2x2 cells per row, 2 rows of cells
        let src = [
            100u8, 40, 200, 60,
            60, 20, 80, 30,
            10, 50, 20, 70,
            50, 80, 70, 90,
        ];
        let mut dst = [0u8; 2 * 2 * 3];
        unsafe {
            assert_eq!(mars_isp_bayer_cells_v1(src.as_ptr(), dst.as_mut_ptr(), 4, 4, 0, 1, 1), 0);
        }
        assert_eq!(&dst[0..3], &[100, 50, 20]); // cell (0,0): R=100, G=(40+60)/2=50, B=20
        assert_eq!(&dst[3..6], &[200, 70, 30]); // cell (0,1): R=200, G=(60+80)/2=70, B=30
        assert_eq!(&dst[6..9], &[10, 50, 80]);

        let mut dst_step2 = [0u8; 3];
        unsafe {
            assert_eq!(mars_isp_bayer_cells_v1(src.as_ptr(), dst_step2.as_mut_ptr(), 4, 4, 0, 2, 1), 0);
        }
        assert_eq!(&dst_step2, &[100, 50, 20]);

        let src16: [u16; 16] = src.map(|v| u16::from(v) * 4);
        let mut dst16 = [0u16; 12];
        unsafe {
            assert_eq!(
                mars_isp_bayer_cells_v1(
                    src16.as_ptr().cast::<u8>(),
                    dst16.as_mut_ptr().cast::<u8>(),
                    4,
                    4,
                    0,
                    1,
                    2,
                ),
                0
            );
        }
        assert_eq!(&dst16[0..3], &[400, 200, 80]);
    }

    #[test]
    fn dpc_fixes_hot_cold_and_static_defects() {
        let (w, h) = (8, 8);
        let mut src = vec![200.0f32; w * h];
        src[2 * w + 2] = 950.0; // hot pixel
        src[4 * w + 4] = 5.0;   // cold pixel
        src[0] = 200.0;         // static defect at (0,0) with neighbor value 200
        let mut dst = vec![0.0f32; w * h];
        let mut fixed = 0usize;
        let dys = [2i32, 0];
        let dxs = [2i32, 0];
        unsafe {
            assert_eq!(
                mars_isp_dpc_v1(
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    w,
                    h,
                    1023.0,
                    12.0,
                    0.30,
                    dys.as_ptr(),
                    dxs.as_ptr(),
                    2,
                    &mut fixed,
                ),
                0
            );
        }
        assert_eq!(fixed, 2);
        assert_eq!(dst[2 * w + 2], 200.0);
        assert_eq!(dst[4 * w + 4], 200.0);
    }

    #[test]
    fn demosaic_simd_matches_scalar_on_odd_widths() {
        for (w, h) in [(37usize, 19usize), (65, 33)] {
            let src8: Vec<u8> = (0..w * h).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let src16: Vec<u16> = (0..w * h).map(|i| ((i * 257 + 19) & 0x3FF) as u16).collect();
            for pat in 0..4 {
                let colors = PATTERNS[pat];
                let mut dst_simd8 = vec![0u8; w * h * 3];
                let mut dst_scal8 = vec![0u8; w * h * 3];
                demosaic_rows(&src8, &mut dst_simd8[w * 3..(h - 1) * w * 3], 1, w, colors, true);
                demosaic_rows(&src8, &mut dst_scal8[w * 3..(h - 1) * w * 3], 1, w, colors, false);
                assert_eq!(dst_simd8, dst_scal8, "u8 pat={pat} {w}x{h}");

                let mut dst_simd16 = vec![0u16; w * h * 3];
                let mut dst_scal16 = vec![0u16; w * h * 3];
                demosaic_rows(&src16, &mut dst_simd16[w * 3..(h - 1) * w * 3], 1, w, colors, true);
                demosaic_rows(&src16, &mut dst_scal16[w * 3..(h - 1) * w * 3], 1, w, colors, false);
                assert_eq!(dst_simd16, dst_scal16, "u16 pat={pat} {w}x{h}");
            }
        }
    }

    #[test]
    fn demosaic_malvar_u8_u16_all_patterns_uniform_colors() {
        let (w, h) = (12, 10);
        for pat in 0..4 {
            let colors = PATTERNS[pat];
            let mut bayer8 = vec![0u8; w * h];
            let mut bayer16 = vec![0u16; w * h];
            for y in 0..h {
                for x in 0..w {
                    let c = colors[(y % 2) * 2 + (x % 2)];
                    let v = match c {
                        0 => 180,
                        1 => 110,
                        _ => 60,
                    };
                    bayer8[y * w + x] = v;
                    bayer16[y * w + x] = u16::from(v) * 16;
                }
            }
            let mut rgb8 = vec![0u8; w * h * 3];
            let mut rgb16 = vec![0u16; w * h * 3];
            unsafe {
                assert_eq!(mars_isp_demosaic_malvar_v1(bayer8.as_ptr(), rgb8.as_mut_ptr(), w, h, pat, 1), 0);
                assert_eq!(
                    mars_isp_demosaic_malvar_v1(
                        bayer16.as_ptr().cast::<u8>(),
                        rgb16.as_mut_ptr().cast::<u8>(),
                        w,
                        h,
                        pat,
                        2,
                    ),
                    0
                );
            }
            for px in rgb8.chunks_exact(3) {
                assert_eq!(px, &[180, 110, 60], "u8 pat={pat}");
            }
            for px in rgb16.chunks_exact(3) {
                assert_eq!(px, &[180 * 16, 110 * 16, 60 * 16], "u16 pat={pat}");
            }
        }
    }
}
