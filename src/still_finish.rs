use crate::parallel_zip_rows;

#[inline(always)]

#[allow(clippy::too_many_arguments)]
fn still_finish_pixel(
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
) -> [usize; 3] {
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

    [
        (o0 + 0.5).clamp(0.0, max_idx) as usize,
        (o1 + 0.5).clamp(0.0, max_idx) as usize,
        (o2 + 0.5).clamp(0.0, max_idx) as usize,
    ]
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
fn finish_still_v2_typed<L: Copy + Send + Sync>(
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
        for (sp, dp) in s_chunk.chunks_exact(3).zip(d_chunk.chunks_exact_mut(3)) {
            let [i0, i1, i2] = still_finish_pixel(
                sp[0], sp[1], sp[2], gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
            );
            dp[0] = lut_slice[i0];
            dp[1] = lut_slice[i1];
            dp[2] = lut_slice[i2];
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

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_v3_row_avx2<L: Copy>(
    sr: &[f32],
    dr: &mut [L],
    lut: &[L],
    width: usize,
    cx: f32,
    dy2: f32,
    edge: f32,
    start: f32,
    inv_slope: f32,
    ref_scale: f32,
    max_gain: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    ccm_on: bool,
    lift: f32,
    white: f32,
    hi_thr: f32,
    max_idx: f32,
) -> usize {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let dy2_v = _mm256_set1_ps(dy2);
    let start_v = _mm256_set1_ps(start);
    let inv_slope_v = _mm256_set1_ps(inv_slope);
    let edge_v = _mm256_set1_ps(edge);
    let ref_on = ref_scale > 1.0;
    let ref_scale_v = _mm256_set1_ps(ref_scale);
    let max_gain_v = _mm256_set1_ps(max_gain);
    let g0_v = _mm256_set1_ps(gains[0]);
    let g1_v = _mm256_set1_ps(gains[1]);
    let g2_v = _mm256_set1_ps(gains[2]);
    let white_v = _mm256_set1_ps(white);
    let hi_w_v = _mm256_set1_ps(hi_thr * white);
    let max_idx_v = _mm256_set1_ps(max_idx);
    let lift_on = (lift - 1.0).abs() > 1e-6;
    let lift_v = _mm256_set1_ps(lift);
    let dx_step = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);

    let m00 = _mm256_set1_ps(m[0]); let m01 = _mm256_set1_ps(m[1]); let m02 = _mm256_set1_ps(m[2]);
    let m10 = _mm256_set1_ps(m[3]); let m11 = _mm256_set1_ps(m[4]); let m12 = _mm256_set1_ps(m[5]);
    let m20 = _mm256_set1_ps(m[6]); let m21 = _mm256_set1_ps(m[7]); let m22 = _mm256_set1_ps(m[8]);

    let mut x = 0usize;
    while x + 8 <= width {
        unsafe {
            let mut r_in_a = [0.0f32; 8];
            let mut g_in_a = [0.0f32; 8];
            let mut b_in_a = [0.0f32; 8];
            let sp = sr.as_ptr().add(x * 3);
            for i in 0..8 {
                r_in_a[i] = *sp.add(i * 3);
                g_in_a[i] = *sp.add(i * 3 + 1);
                b_in_a[i] = *sp.add(i * 3 + 2);
            }
            let r_in = _mm256_loadu_ps(r_in_a.as_ptr());
            let g_in = _mm256_loadu_ps(g_in_a.as_ptr());
            let b_in = _mm256_loadu_ps(b_in_a.as_ptr());

            let dx = _mm256_add_ps(_mm256_set1_ps(x as f32 - cx), dx_step);
            let d = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), dy2_v));
            let over = _mm256_max_ps(_mm256_sub_ps(d, start_v), zero);
            let mut sg = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(over, inv_slope_v)));
            if ref_on {
                sg = _mm256_min_ps(_mm256_mul_ps(sg, ref_scale_v), max_gain_v);
            }
            sg = _mm256_max_ps(sg, edge_v);

            let r = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(r_in, sg), g0_v), zero), white_v);
            let g = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(g_in, sg), g1_v), zero), white_v);
            let b = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_mul_ps(b_in, sg), g2_v), zero), white_v);

            let (mut o0, mut o1, mut o2) = if ccm_on {
                let mut c0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m00, r), _mm256_mul_ps(m01, g)), _mm256_mul_ps(m02, b));
                let c1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m10, r), _mm256_mul_ps(m11, g)), _mm256_mul_ps(m12, b));
                let mut c2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m20, r), _mm256_mul_ps(m21, g)), _mm256_mul_ps(m22, b));
                let hi = _mm256_cmp_ps::<_CMP_GT_OQ>(g, hi_w_v);
                c0 = _mm256_blendv_ps(c0, _mm256_max_ps(c0, r), hi);
                c2 = _mm256_blendv_ps(c2, _mm256_max_ps(c2, b), hi);
                (
                    _mm256_min_ps(_mm256_max_ps(c0, zero), white_v),
                    _mm256_min_ps(_mm256_max_ps(c1, zero), white_v),
                    _mm256_min_ps(_mm256_max_ps(c2, zero), white_v),
                )
            } else {
                (r, g, b)
            };

            if lift_on {
                o0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o0, lift_v), zero), white_v);
                o1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o1, lift_v), zero), white_v);
                o2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o2, lift_v), zero), white_v);
            }

            let i0_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o0, half), zero), max_idx_v));
            let i1_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o1, half), zero), max_idx_v));
            let i2_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o2, half), zero), max_idx_v));

            let mut i0_a = [0i32; 8];
            let mut i1_a = [0i32; 8];
            let mut i2_a = [0i32; 8];
            _mm256_storeu_si256(i0_a.as_mut_ptr().cast::<__m256i>(), i0_v);
            _mm256_storeu_si256(i1_a.as_mut_ptr().cast::<__m256i>(), i1_v);
            _mm256_storeu_si256(i2_a.as_mut_ptr().cast::<__m256i>(), i2_v);
            let dp = dr.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dp.add(i * 3) = *lut.get_unchecked(i0_a[i] as usize);
                *dp.add(i * 3 + 1) = *lut.get_unchecked(i1_a[i] as usize);
                *dp.add(i * 3 + 2) = *lut.get_unchecked(i2_a[i] as usize);
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_v3_row_neon<L: Copy>(
    sr: &[f32],
    dr: &mut [L],
    lut: &[L],
    width: usize,
    cx: f32,
    dy2: f32,
    edge: f32,
    start: f32,
    inv_slope: f32,
    ref_scale: f32,
    max_gain: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    ccm_on: bool,
    lift: f32,
    white: f32,
    hi_thr: f32,
    max_idx: f32,
) -> usize {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let one = unsafe { vdupq_n_f32(1.0) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let dy2_v = unsafe { vdupq_n_f32(dy2) };
    let start_v = unsafe { vdupq_n_f32(start) };
    let inv_slope_v = unsafe { vdupq_n_f32(inv_slope) };
    let edge_v = unsafe { vdupq_n_f32(edge) };
    let ref_on = ref_scale > 1.0;
    let ref_scale_v = unsafe { vdupq_n_f32(ref_scale) };
    let max_gain_v = unsafe { vdupq_n_f32(max_gain) };
    let g0_v = unsafe { vdupq_n_f32(gains[0]) };
    let g1_v = unsafe { vdupq_n_f32(gains[1]) };
    let g2_v = unsafe { vdupq_n_f32(gains[2]) };
    let white_v = unsafe { vdupq_n_f32(white) };
    let hi_w_v = unsafe { vdupq_n_f32(hi_thr * white) };
    let max_idx_v = unsafe { vdupq_n_f32(max_idx) };
    let lift_on = (lift - 1.0).abs() > 1e-6;
    let lift_v = unsafe { vdupq_n_f32(lift) };
    let step_arr = [0.0f32, 1.0, 2.0, 3.0];
    let dx_step = unsafe { vld1q_f32(step_arr.as_ptr()) };

    let m00 = unsafe { vdupq_n_f32(m[0]) }; let m01 = unsafe { vdupq_n_f32(m[1]) }; let m02 = unsafe { vdupq_n_f32(m[2]) };
    let m10 = unsafe { vdupq_n_f32(m[3]) }; let m11 = unsafe { vdupq_n_f32(m[4]) }; let m12 = unsafe { vdupq_n_f32(m[5]) };
    let m20 = unsafe { vdupq_n_f32(m[6]) }; let m21 = unsafe { vdupq_n_f32(m[7]) }; let m22 = unsafe { vdupq_n_f32(m[8]) };

    let mut x = 0usize;
    while x + 4 <= width {
        unsafe {
            let px = vld3q_f32(sr.as_ptr().add(x * 3));
            let dx = vaddq_f32(vdupq_n_f32(x as f32 - cx), dx_step);
            let d = vsqrtq_f32(vaddq_f32(vmulq_f32(dx, dx), dy2_v));
            let over = vmaxq_f32(vsubq_f32(d, start_v), zero);
            let mut sg = vdivq_f32(one, vaddq_f32(one, vmulq_f32(over, inv_slope_v)));
            if ref_on {
                sg = vminq_f32(vmulq_f32(sg, ref_scale_v), max_gain_v);
            }
            sg = vmaxq_f32(sg, edge_v);

            let r = vminq_f32(vmaxq_f32(vmulq_f32(vmulq_f32(px.0, sg), g0_v), zero), white_v);
            let g = vminq_f32(vmaxq_f32(vmulq_f32(vmulq_f32(px.1, sg), g1_v), zero), white_v);
            let b = vminq_f32(vmaxq_f32(vmulq_f32(vmulq_f32(px.2, sg), g2_v), zero), white_v);

            let (mut o0, mut o1, mut o2) = if ccm_on {
                let mut c0 = vaddq_f32(vaddq_f32(vmulq_f32(m00, r), vmulq_f32(m01, g)), vmulq_f32(m02, b));
                let c1 = vaddq_f32(vaddq_f32(vmulq_f32(m10, r), vmulq_f32(m11, g)), vmulq_f32(m12, b));
                let mut c2 = vaddq_f32(vaddq_f32(vmulq_f32(m20, r), vmulq_f32(m21, g)), vmulq_f32(m22, b));
                let hi = vcgtq_f32(g, hi_w_v);
                c0 = vbslq_f32(hi, vmaxq_f32(c0, r), c0);
                c2 = vbslq_f32(hi, vmaxq_f32(c2, b), c2);
                (
                    vminq_f32(vmaxq_f32(c0, zero), white_v),
                    vminq_f32(vmaxq_f32(c1, zero), white_v),
                    vminq_f32(vmaxq_f32(c2, zero), white_v),
                )
            } else {
                (r, g, b)
            };

            if lift_on {
                o0 = vminq_f32(vmaxq_f32(vmulq_f32(o0, lift_v), zero), white_v);
                o1 = vminq_f32(vmaxq_f32(vmulq_f32(o1, lift_v), zero), white_v);
                o2 = vminq_f32(vmaxq_f32(vmulq_f32(o2, lift_v), zero), white_v);
            }

            let i0_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o0, half), zero), max_idx_v));
            let i1_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o1, half), zero), max_idx_v));
            let i2_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o2, half), zero), max_idx_v));

            let mut i0_a = [0u32; 4];
            let mut i1_a = [0u32; 4];
            let mut i2_a = [0u32; 4];
            vst1q_u32(i0_a.as_mut_ptr(), i0_v);
            vst1q_u32(i1_a.as_mut_ptr(), i1_v);
            vst1q_u32(i2_a.as_mut_ptr(), i2_v);
            let dp = dr.as_mut_ptr().add(x * 3);
            for i in 0..4 {
                *dp.add(i * 3) = *lut.get_unchecked(i0_a[i] as usize);
                *dp.add(i * 3 + 1) = *lut.get_unchecked(i1_a[i] as usize);
                *dp.add(i * 3 + 2) = *lut.get_unchecked(i2_a[i] as usize);
            }
        }
        x += 4;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn finish_still_v3_typed<L: Copy + Send + Sync>(
    src_slice: &[f32],
    dst_slice: &mut [L],
    lut_slice: &[L],
    width: usize,
    height: usize,
    sh: [f32; 7],
    gains: [f32; 3],
    m: [f32; 9],
    ccm_on: bool,
    lift: f32,
    white_level: f32,
    hi_thr: f32,
    max_idx: f32,
) {
    let [cx, cy, edge, start, slope, ref_r, boost] = sh;
    let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
    let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
    let inv_slope = 1.0 / slope;
    let row_samples = width * 3;
    let pixels = width * height;

    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    let _use_avx2 = false;

    let run_rows = |y0: usize, s_chunk: &[f32], d_chunk: &mut [L]| {
        for (dy_i, (sr, dr)) in s_chunk.chunks_exact(row_samples).zip(d_chunk.chunks_exact_mut(row_samples)).enumerate() {
            let dy = (y0 + dy_i) as f32 - cy;
            let dy2 = dy * dy;
            #[allow(unused_mut)]
            let mut x_tail = 0usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if use_avx2 && width >= 8 {
                x_tail = unsafe {
                    finish_still_v3_row_avx2(
                        sr, dr, lut_slice, width, cx, dy2, edge, start, inv_slope,
                        ref_scale, max_gain, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
            #[cfg(target_arch = "aarch64")]
            if width >= 4 {
                x_tail = unsafe {
                    finish_still_v3_row_neon(
                        sr, dr, lut_slice, width, cx, dy2, edge, start, inv_slope,
                        ref_scale, max_gain, gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    )
                };
            }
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
                let [i0, i1, i2] = still_finish_pixel(
                    sp[0] * sg, sp[1] * sg, sp[2] * sg,
                    gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                );
                dp[0] = lut_slice[i0];
                dp[1] = lut_slice[i1];
                dp[2] = lut_slice[i2];
            }
        }
    };

    parallel_zip_rows(src_slice, dst_slice, row_samples, row_samples, height, pixels, 262_144, run_rows);
}

/// Fused linear WB -> optional radial shading -> CCM (highlight protection) -> lift -> sRGB LUT.
/// `shade_params`: optional pointer to 7 f32 `[cx, cy, edge, start, slope, ref_r, boost]` (or null).
///
/// # Safety
/// Same requirements as `mars_isp_still_finish_v2`, plus `src` must have `width * height * 3` f32s.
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
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if shade_params.is_null() {
        return unsafe {
            mars_isp_still_finish_v2(
                src, dst, pixels, gains, matrix, use_ccm, lift, white_level,
                highlight_threshold, lut, lut_len, out_bytes,
            )
        };
    }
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
    let sh = unsafe { *shade_params };
    if !sh[4].is_finite() || sh[4] <= 0.0 {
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
            finish_still_v3_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            finish_still_v3_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        _ => -1,
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_u16_row_avx2<L: Copy>(
    sr: &[u16],
    dr: &mut [L],
    lut: &[L],
    width: usize,
    sh: Option<[f32; 7]>,
    dy: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    ccm_on: bool,
    lift: f32,
    white: f32,
    hi_thr: f32,
    max_idx: f32,
) -> usize {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let (shade_on, cx, dy2_v, start_v, inv_slope_v, edge_v, ref_on, ref_scale_v, max_gain_v) =
        if let Some([cx, _cy, edge, start, slope, ref_r, boost]) = sh {
            let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
            let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
            (
                true, cx, _mm256_set1_ps(dy * dy), _mm256_set1_ps(start),
                _mm256_set1_ps(1.0 / slope), _mm256_set1_ps(edge),
                ref_scale > 1.0, _mm256_set1_ps(ref_scale), _mm256_set1_ps(max_gain),
            )
        } else {
            (false, 0.0, zero, zero, zero, zero, false, one, one)
        };
    let g0_v = _mm256_set1_ps(gains[0]);
    let g1_v = _mm256_set1_ps(gains[1]);
    let g2_v = _mm256_set1_ps(gains[2]);
    let white_v = _mm256_set1_ps(white);
    let hi_w_v = _mm256_set1_ps(hi_thr * white);
    let max_idx_v = _mm256_set1_ps(max_idx);
    let lift_on = (lift - 1.0).abs() > 1e-6;
    let lift_v = _mm256_set1_ps(lift);
    let dx_step = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);

    let m00 = _mm256_set1_ps(m[0]); let m01 = _mm256_set1_ps(m[1]); let m02 = _mm256_set1_ps(m[2]);
    let m10 = _mm256_set1_ps(m[3]); let m11 = _mm256_set1_ps(m[4]); let m12 = _mm256_set1_ps(m[5]);
    let m20 = _mm256_set1_ps(m[6]); let m21 = _mm256_set1_ps(m[7]); let m22 = _mm256_set1_ps(m[8]);

    let ra_mask = _mm256_setr_epi8(
        0, 1, -1, -1, 6, 7, -1, -1, 12, 13, -1, -1, -1, -1, -1, -1,
        0, 1, -1, -1, 6, 7, -1, -1, 12, 13, -1, -1, -1, -1, -1, -1,
    );
    let rb_mask = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 6, 7, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 6, 7, -1, -1,
    );
    let ga_mask = _mm256_setr_epi8(
        2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1,
        2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1,
    );
    let gb_mask = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, 9, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 8, 9, -1, -1,
    );
    let ba_mask = _mm256_setr_epi8(
        4, 5, -1, -1, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4, 5, -1, -1, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let bb_mask = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1, 10, 11, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1, 10, 11, -1, -1,
    );

    let mut x = 0usize;
    while x + 9 <= width {
        unsafe {
            let sp = sr.as_ptr().add(x * 3);
            let a0 = _mm_loadu_si128(sp.cast());
            let b0 = _mm_loadu_si128(sp.add(6).cast());
            let a2 = _mm_loadu_si128(sp.add(12).cast());
            let b2 = _mm_loadu_si128(sp.add(18).cast());
            let va = _mm256_set_m128i(a2, a0);
            let vb = _mm256_set_m128i(b2, b0);
            let mut r_in = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_shuffle_epi8(va, ra_mask), _mm256_shuffle_epi8(vb, rb_mask)));
            let mut g_in = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_shuffle_epi8(va, ga_mask), _mm256_shuffle_epi8(vb, gb_mask)));
            let mut b_in = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_shuffle_epi8(va, ba_mask), _mm256_shuffle_epi8(vb, bb_mask)));

            if shade_on {
                let dx = _mm256_add_ps(_mm256_set1_ps(x as f32 - cx), dx_step);
                let d = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), dy2_v));
                let over = _mm256_max_ps(_mm256_sub_ps(d, start_v), zero);
                let mut sg = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(over, inv_slope_v)));
                if ref_on {
                    sg = _mm256_min_ps(_mm256_mul_ps(sg, ref_scale_v), max_gain_v);
                }
                sg = _mm256_max_ps(sg, edge_v);
                r_in = _mm256_mul_ps(r_in, sg);
                g_in = _mm256_mul_ps(g_in, sg);
                b_in = _mm256_mul_ps(b_in, sg);
            }

            let r = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(r_in, g0_v), zero), white_v);
            let g = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(g_in, g1_v), zero), white_v);
            let b = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(b_in, g2_v), zero), white_v);

            let (mut o0, mut o1, mut o2) = if ccm_on {
                let mut c0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m00, r), _mm256_mul_ps(m01, g)), _mm256_mul_ps(m02, b));
                let c1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m10, r), _mm256_mul_ps(m11, g)), _mm256_mul_ps(m12, b));
                let mut c2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m20, r), _mm256_mul_ps(m21, g)), _mm256_mul_ps(m22, b));
                let hi = _mm256_cmp_ps::<_CMP_GT_OQ>(g, hi_w_v);
                c0 = _mm256_blendv_ps(c0, _mm256_max_ps(c0, r), hi);
                c2 = _mm256_blendv_ps(c2, _mm256_max_ps(c2, b), hi);
                (
                    _mm256_min_ps(_mm256_max_ps(c0, zero), white_v),
                    _mm256_min_ps(_mm256_max_ps(c1, zero), white_v),
                    _mm256_min_ps(_mm256_max_ps(c2, zero), white_v),
                )
            } else {
                (r, g, b)
            };

            if lift_on {
                o0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o0, lift_v), zero), white_v);
                o1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o1, lift_v), zero), white_v);
                o2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o2, lift_v), zero), white_v);
            }

            let i0_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o0, half), zero), max_idx_v));
            let i1_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o1, half), zero), max_idx_v));
            let i2_v = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o2, half), zero), max_idx_v));

            let mut i0_a = [0i32; 8];
            let mut i1_a = [0i32; 8];
            let mut i2_a = [0i32; 8];
            _mm256_storeu_si256(i0_a.as_mut_ptr().cast::<__m256i>(), i0_v);
            _mm256_storeu_si256(i1_a.as_mut_ptr().cast::<__m256i>(), i1_v);
            _mm256_storeu_si256(i2_a.as_mut_ptr().cast::<__m256i>(), i2_v);
            let dp = dr.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dp.add(i * 3) = *lut.get_unchecked(i0_a[i] as usize);
                *dp.add(i * 3 + 1) = *lut.get_unchecked(i1_a[i] as usize);
                *dp.add(i * 3 + 2) = *lut.get_unchecked(i2_a[i] as usize);
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_u16_row_neon<L: Copy>(
    sr: &[u16],
    dr: &mut [L],
    lut: &[L],
    width: usize,
    sh: Option<[f32; 7]>,
    dy: f32,
    gains: [f32; 3],
    m: &[f32; 9],
    ccm_on: bool,
    lift: f32,
    white: f32,
    hi_thr: f32,
    max_idx: f32,
) -> usize {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let one = unsafe { vdupq_n_f32(1.0) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let (shade_on, cx, dy2_v, start_v, inv_slope_v, edge_v, ref_on, ref_scale_v, max_gain_v) =
        if let Some([cx, _cy, edge, start, slope, ref_r, boost]) = sh {
            let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
            let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
            unsafe {
                (
                    true, cx, vdupq_n_f32(dy * dy), vdupq_n_f32(start),
                    vdupq_n_f32(1.0 / slope), vdupq_n_f32(edge),
                    ref_scale > 1.0, vdupq_n_f32(ref_scale), vdupq_n_f32(max_gain),
                )
            }
        } else {
            (false, 0.0, zero, zero, zero, zero, false, one, one)
        };
    let g0_v = unsafe { vdupq_n_f32(gains[0]) };
    let g1_v = unsafe { vdupq_n_f32(gains[1]) };
    let g2_v = unsafe { vdupq_n_f32(gains[2]) };
    let white_v = unsafe { vdupq_n_f32(white) };
    let hi_w_v = unsafe { vdupq_n_f32(hi_thr * white) };
    let max_idx_v = unsafe { vdupq_n_f32(max_idx) };
    let lift_on = (lift - 1.0).abs() > 1e-6;
    let lift_v = unsafe { vdupq_n_f32(lift) };
    let step_arr = [0.0f32, 1.0, 2.0, 3.0];
    let dx_step = unsafe { vld1q_f32(step_arr.as_ptr()) };

    let m00 = unsafe { vdupq_n_f32(m[0]) }; let m01 = unsafe { vdupq_n_f32(m[1]) }; let m02 = unsafe { vdupq_n_f32(m[2]) };
    let m10 = unsafe { vdupq_n_f32(m[3]) }; let m11 = unsafe { vdupq_n_f32(m[4]) }; let m12 = unsafe { vdupq_n_f32(m[5]) };
    let m20 = unsafe { vdupq_n_f32(m[6]) }; let m21 = unsafe { vdupq_n_f32(m[7]) }; let m22 = unsafe { vdupq_n_f32(m[8]) };

    let mut x = 0usize;
    while x + 4 <= width {
        unsafe {
            let px = vld3_u16(sr.as_ptr().add(x * 3));
            let mut r_in = vcvtq_f32_u32(vmovl_u16(px.0));
            let mut g_in = vcvtq_f32_u32(vmovl_u16(px.1));
            let mut b_in = vcvtq_f32_u32(vmovl_u16(px.2));

            if shade_on {
                let dx = vaddq_f32(vdupq_n_f32(x as f32 - cx), dx_step);
                let d = vsqrtq_f32(vaddq_f32(vmulq_f32(dx, dx), dy2_v));
                let over = vmaxq_f32(vsubq_f32(d, start_v), zero);
                let mut sg = vdivq_f32(one, vaddq_f32(one, vmulq_f32(over, inv_slope_v)));
                if ref_on {
                    sg = vminq_f32(vmulq_f32(sg, ref_scale_v), max_gain_v);
                }
                sg = vmaxq_f32(sg, edge_v);
                r_in = vmulq_f32(r_in, sg);
                g_in = vmulq_f32(g_in, sg);
                b_in = vmulq_f32(b_in, sg);
            }

            let r = vminq_f32(vmaxq_f32(vmulq_f32(r_in, g0_v), zero), white_v);
            let g = vminq_f32(vmaxq_f32(vmulq_f32(g_in, g1_v), zero), white_v);
            let b = vminq_f32(vmaxq_f32(vmulq_f32(b_in, g2_v), zero), white_v);

            let (mut o0, mut o1, mut o2) = if ccm_on {
                let mut c0 = vaddq_f32(vaddq_f32(vmulq_f32(m00, r), vmulq_f32(m01, g)), vmulq_f32(m02, b));
                let c1 = vaddq_f32(vaddq_f32(vmulq_f32(m10, r), vmulq_f32(m11, g)), vmulq_f32(m12, b));
                let mut c2 = vaddq_f32(vaddq_f32(vmulq_f32(m20, r), vmulq_f32(m21, g)), vmulq_f32(m22, b));
                let hi = vcgtq_f32(g, hi_w_v);
                c0 = vbslq_f32(hi, vmaxq_f32(c0, r), c0);
                c2 = vbslq_f32(hi, vmaxq_f32(c2, b), c2);
                (
                    vminq_f32(vmaxq_f32(c0, zero), white_v),
                    vminq_f32(vmaxq_f32(c1, zero), white_v),
                    vminq_f32(vmaxq_f32(c2, zero), white_v),
                )
            } else {
                (r, g, b)
            };

            if lift_on {
                o0 = vminq_f32(vmaxq_f32(vmulq_f32(o0, lift_v), zero), white_v);
                o1 = vminq_f32(vmaxq_f32(vmulq_f32(o1, lift_v), zero), white_v);
                o2 = vminq_f32(vmaxq_f32(vmulq_f32(o2, lift_v), zero), white_v);
            }

            let i0_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o0, half), zero), max_idx_v));
            let i1_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o1, half), zero), max_idx_v));
            let i2_v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o2, half), zero), max_idx_v));

            let mut i0_a = [0u32; 4];
            let mut i1_a = [0u32; 4];
            let mut i2_a = [0u32; 4];
            vst1q_u32(i0_a.as_mut_ptr(), i0_v);
            vst1q_u32(i1_a.as_mut_ptr(), i1_v);
            vst1q_u32(i2_a.as_mut_ptr(), i2_v);
            let dp = dr.as_mut_ptr().add(x * 3);
            for i in 0..4 {
                *dp.add(i * 3) = *lut.get_unchecked(i0_a[i] as usize);
                *dp.add(i * 3 + 1) = *lut.get_unchecked(i1_a[i] as usize);
                *dp.add(i * 3 + 2) = *lut.get_unchecked(i2_a[i] as usize);
            }
        }
        x += 4;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn finish_still_u16_typed<L: Copy + Send + Sync>(
    src_slice: &[u16],
    dst_slice: &mut [L],
    lut_slice: &[L],
    width: usize,
    height: usize,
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
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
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
                    let [i0, i1, i2] = still_finish_pixel(
                        f32::from(sr[o]) * sg, f32::from(sr[o + 1]) * sg, f32::from(sr[o + 2]) * sg,
                        gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    );
                    dr[o] = lut_slice[i0];
                    dr[o + 1] = lut_slice[i1];
                    dr[o + 2] = lut_slice[i2];
                }
            } else {
                for x in x_tail..width {
                    let o = x * 3;
                    let [i0, i1, i2] = still_finish_pixel(
                        f32::from(sr[o]), f32::from(sr[o + 1]), f32::from(sr[o + 2]),
                        gains, &m, ccm_on, lift, white_level, hi_thr, max_idx,
                    );
                    dr[o] = lut_slice[i0];
                    dr[o + 1] = lut_slice[i1];
                    dr[o + 2] = lut_slice[i2];
                }
            }
        }
    };
    parallel_zip_rows(src_slice, dst_slice, row_samples, row_samples, height, pixels, 262_144, run_rows);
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
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 {
        return 0;
    }
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if samples > isize::MAX as usize / core::mem::size_of::<u16>() {
        return -1;
    }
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
    let src_slice = unsafe { core::slice::from_raw_parts(src, samples) };
    match out_bytes {
        1 => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut, lut_len) };
            finish_still_u16_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        2 if dst.cast::<u16>().is_aligned() && lut.cast::<u16>().is_aligned() => {
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            let lut_slice = unsafe { core::slice::from_raw_parts(lut.cast::<u16>(), lut_len) };
            finish_still_u16_typed(src_slice, dst_slice, lut_slice, width, height, sh, gains, m, ccm_on, lift, white_level, hi_thr, max_idx);
            0
        }
        _ => -1,
    }
}

