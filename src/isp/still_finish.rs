use crate::parallel_zip_rows;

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

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
macro_rules! still_finish_avx2_loop {
    ($dr:expr, $lut:expr, $width:expr, $sh:expr, $dy2:expr, $gains:expr, $m:expr, $ccm_on:expr, $lift:expr, $white:expr, $hi_thr:expr, $max_idx:expr, $guard:expr, |$x:ident| $load:expr) => {{
        use core::arch::x86_64::*;
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let half = _mm256_set1_ps(0.5);
        let (shade_on, cx, dy2_v, start_v, inv_slope_v, edge_v, ref_on, ref_scale_v, max_gain_v) =
            if let Some([cx, _cy, edge, start, slope, ref_r, boost]) = $sh {
                let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
                let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
                (
                    true, cx, _mm256_set1_ps($dy2), _mm256_set1_ps(start),
                    _mm256_set1_ps(1.0 / slope), _mm256_set1_ps(edge),
                    ref_scale > 1.0, _mm256_set1_ps(ref_scale), _mm256_set1_ps(max_gain),
                )
            } else {
                (false, 0.0, zero, zero, zero, zero, false, one, one)
            };
        let (g0_v, g1_v, g2_v) = (_mm256_set1_ps($gains[0]), _mm256_set1_ps($gains[1]), _mm256_set1_ps($gains[2]));
        let white_v = _mm256_set1_ps($white);
        let hi_w_v = _mm256_set1_ps($hi_thr * $white);
        let max_idx_v = _mm256_set1_ps($max_idx);
        let lift_on = ($lift - 1.0).abs() > 1e-6;
        let lift_v = _mm256_set1_ps($lift);
        let dx_step = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let (m00, m01, m02) = (_mm256_set1_ps($m[0]), _mm256_set1_ps($m[1]), _mm256_set1_ps($m[2]));
        let (m10, m11, m12) = (_mm256_set1_ps($m[3]), _mm256_set1_ps($m[4]), _mm256_set1_ps($m[5]));
        let (m20, m21, m22) = (_mm256_set1_ps($m[6]), _mm256_set1_ps($m[7]), _mm256_set1_ps($m[8]));

        let mut $x = 0usize;
        while $x + $guard <= $width {
            unsafe {
                let (mut r_in, mut g_in, mut b_in): (__m256, __m256, __m256) = $load;
                if shade_on {
                    let dx = _mm256_add_ps(_mm256_set1_ps($x as f32 - cx), dx_step);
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
                let (mut o0, mut o1, mut o2) = if $ccm_on {
                    let mut c0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m00, r), _mm256_mul_ps(m01, g)), _mm256_mul_ps(m02, b));
                    let c1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m10, r), _mm256_mul_ps(m11, g)), _mm256_mul_ps(m12, b));
                    let mut c2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m20, r), _mm256_mul_ps(m21, g)), _mm256_mul_ps(m22, b));
                    let hi = _mm256_cmp_ps::<_CMP_GT_OQ>(g, hi_w_v);
                    c0 = _mm256_blendv_ps(c0, _mm256_max_ps(c0, r), hi);
                    c2 = _mm256_blendv_ps(c2, _mm256_max_ps(c2, b), hi);
                    (_mm256_min_ps(_mm256_max_ps(c0, zero), white_v), _mm256_min_ps(_mm256_max_ps(c1, zero), white_v), _mm256_min_ps(_mm256_max_ps(c2, zero), white_v))
                } else {
                    (r, g, b)
                };
                if lift_on {
                    o0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o0, lift_v), zero), white_v);
                    o1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o1, lift_v), zero), white_v);
                    o2 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(o2, lift_v), zero), white_v);
                }
                if let Some(dst) = FinishOutput::linear($dr) {
                    let mut rgb = [[0f32; 8]; 3];
                    _mm256_storeu_ps(rgb[0].as_mut_ptr(), o0);
                    _mm256_storeu_ps(rgb[1].as_mut_ptr(), o1);
                    _mm256_storeu_ps(rgb[2].as_mut_ptr(), o2);
                    for (i, p) in dst[$x * 3..][..24].as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        *p = [rgb[0][i], rgb[1][i], rgb[2][i]];
                    }
                    $x += 8;
                    continue;
                }
                let mut i0_a = [0i32; 8];
                let mut i1_a = [0i32; 8];
                let mut i2_a = [0i32; 8];
                _mm256_storeu_si256(i0_a.as_mut_ptr().cast::<__m256i>(), _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o0, half), zero), max_idx_v)));
                _mm256_storeu_si256(i1_a.as_mut_ptr().cast::<__m256i>(), _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o1, half), zero), max_idx_v)));
                _mm256_storeu_si256(i2_a.as_mut_ptr().cast::<__m256i>(), _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(o2, half), zero), max_idx_v)));
                let dp = $dr.as_mut_ptr().add($x * 3);
                for i in 0..8 {
                    *dp.add(i * 3) = *$lut.get_unchecked(i0_a[i] as usize);
                    *dp.add(i * 3 + 1) = *$lut.get_unchecked(i1_a[i] as usize);
                    *dp.add(i * 3 + 2) = *$lut.get_unchecked(i2_a[i] as usize);
                }
            }
            $x += 8;
        }
        $x
    }};
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_v3_row_avx2<L: FinishOutput>(
    sr: &[f32],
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
    still_finish_avx2_loop!(
        dr, lut, width, sh, dy * dy,
        gains, m, ccm_on, lift, white, hi_thr, max_idx, 8,
        |x| {
            let mut r_in_a = [0.0f32; 8];
            let mut g_in_a = [0.0f32; 8];
            let mut b_in_a = [0.0f32; 8];
            let sp = sr.as_ptr().add(x * 3);
            for i in 0..8 {
                r_in_a[i] = *sp.add(i * 3);
                g_in_a[i] = *sp.add(i * 3 + 1);
                b_in_a[i] = *sp.add(i * 3 + 2);
            }
            (_mm256_loadu_ps(r_in_a.as_ptr()), _mm256_loadu_ps(g_in_a.as_ptr()), _mm256_loadu_ps(b_in_a.as_ptr()))
        }
    )
}

#[cfg(target_arch = "aarch64")]
macro_rules! still_finish_neon_loop {
    ($dr:expr, $lut:expr, $width:expr, $sh:expr, $dy2:expr, $gains:expr, $m:expr, $ccm_on:expr, $lift:expr, $white:expr, $hi_thr:expr, $max_idx:expr, |$x:ident| $load:expr) => {{
        use core::arch::aarch64::*;
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let one = vdupq_n_f32(1.0);
            let half = vdupq_n_f32(0.5);
            let (shade_on, cx, dy2_v, start_v, inv_slope_v, edge_v, ref_on, ref_scale_v, max_gain_v) =
                if let Some([cx, _cy, edge, start, slope, ref_r, boost]) = $sh {
                    let ref_scale = if ref_r > start && boost > 1.0 { 1.0 + (ref_r - start) / slope } else { 1.0 };
                    let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
                    (
                        true, cx, vdupq_n_f32($dy2), vdupq_n_f32(start),
                        vdupq_n_f32(1.0 / slope), vdupq_n_f32(edge),
                        ref_scale > 1.0, vdupq_n_f32(ref_scale), vdupq_n_f32(max_gain),
                    )
                } else {
                    (false, 0.0, zero, zero, zero, zero, false, one, one)
                };
            let (g0_v, g1_v, g2_v) = (vdupq_n_f32($gains[0]), vdupq_n_f32($gains[1]), vdupq_n_f32($gains[2]));
            let white_v = vdupq_n_f32($white);
            let hi_w_v = vdupq_n_f32($hi_thr * $white);
            let max_idx_v = vdupq_n_f32($max_idx);
            let lift_on = ($lift - 1.0).abs() > 1e-6;
            let lift_v = vdupq_n_f32($lift);
            let step_arr = [0.0f32, 1.0, 2.0, 3.0];
            let dx_step = vld1q_f32(step_arr.as_ptr());
            let (m00, m01, m02) = (vdupq_n_f32($m[0]), vdupq_n_f32($m[1]), vdupq_n_f32($m[2]));
            let (m10, m11, m12) = (vdupq_n_f32($m[3]), vdupq_n_f32($m[4]), vdupq_n_f32($m[5]));
            let (m20, m21, m22) = (vdupq_n_f32($m[6]), vdupq_n_f32($m[7]), vdupq_n_f32($m[8]));

            let mut $x = 0usize;
            while $x + 4 <= $width {
                let (mut r_in, mut g_in, mut b_in): (float32x4_t, float32x4_t, float32x4_t) = $load;
                if shade_on {
                    let dx = vaddq_f32(vdupq_n_f32($x as f32 - cx), dx_step);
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
                let (mut o0, mut o1, mut o2) = if $ccm_on {
                    let mut c0 = vaddq_f32(vaddq_f32(vmulq_f32(m00, r), vmulq_f32(m01, g)), vmulq_f32(m02, b));
                    let c1 = vaddq_f32(vaddq_f32(vmulq_f32(m10, r), vmulq_f32(m11, g)), vmulq_f32(m12, b));
                    let mut c2 = vaddq_f32(vaddq_f32(vmulq_f32(m20, r), vmulq_f32(m21, g)), vmulq_f32(m22, b));
                    let hi = vcgtq_f32(g, hi_w_v);
                    c0 = vbslq_f32(hi, vmaxq_f32(c0, r), c0);
                    c2 = vbslq_f32(hi, vmaxq_f32(c2, b), c2);
                    (vminq_f32(vmaxq_f32(c0, zero), white_v), vminq_f32(vmaxq_f32(c1, zero), white_v), vminq_f32(vmaxq_f32(c2, zero), white_v))
                } else {
                    (r, g, b)
                };
                if lift_on {
                    o0 = vminq_f32(vmaxq_f32(vmulq_f32(o0, lift_v), zero), white_v);
                    o1 = vminq_f32(vmaxq_f32(vmulq_f32(o1, lift_v), zero), white_v);
                    o2 = vminq_f32(vmaxq_f32(vmulq_f32(o2, lift_v), zero), white_v);
                }
                if let Some(dst) = FinishOutput::linear($dr) {
                    vst3q_f32(dst.as_mut_ptr().add($x * 3), float32x4x3_t(o0, o1, o2));
                    $x += 4;
                    continue;
                }
                let mut i0_a = [0u32; 4];
                let mut i1_a = [0u32; 4];
                let mut i2_a = [0u32; 4];
                vst1q_u32(i0_a.as_mut_ptr(), vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o0, half), zero), max_idx_v)));
                vst1q_u32(i1_a.as_mut_ptr(), vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o1, half), zero), max_idx_v)));
                vst1q_u32(i2_a.as_mut_ptr(), vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(o2, half), zero), max_idx_v)));
                let dp = $dr.as_mut_ptr().add($x * 3);
                for i in 0..4 {
                    *dp.add(i * 3) = *$lut.get_unchecked(i0_a[i] as usize);
                    *dp.add(i * 3 + 1) = *$lut.get_unchecked(i1_a[i] as usize);
                    *dp.add(i * 3 + 2) = *$lut.get_unchecked(i2_a[i] as usize);
                }
                $x += 4;
            }
            $x
        }
    }};
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_v3_row_neon<L: FinishOutput>(
    sr: &[f32],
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
    still_finish_neon_loop!(
        dr, lut, width, sh, dy * dy,
        gains, m, ccm_on, lift, white, hi_thr, max_idx,
        |x| {
            let px = vld3q_f32(sr.as_ptr().add(x * 3));
            (px.0, px.1, px.2)
        }
    )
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

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_u16_row_avx2<L: FinishOutput>(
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
    still_finish_avx2_loop!(
        dr, lut, width, sh, dy * dy, gains, m, ccm_on, lift, white, hi_thr, max_idx, 9,
        |x| {
            let sp = sr.as_ptr().add(x * 3);
            let va = _mm256_set_m128i(_mm_loadu_si128(sp.add(12).cast()), _mm_loadu_si128(sp.cast()));
            let vb = _mm256_set_m128i(_mm_loadu_si128(sp.add(18).cast()), _mm_loadu_si128(sp.add(6).cast()));
            (
                _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_shuffle_epi8(va, ra_mask), _mm256_shuffle_epi8(vb, rb_mask))),
                _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_shuffle_epi8(va, ga_mask), _mm256_shuffle_epi8(vb, gb_mask))),
                _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_shuffle_epi8(va, ba_mask), _mm256_shuffle_epi8(vb, bb_mask))),
            )
        }
    )
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_still_u16_row_neon<L: FinishOutput>(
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
    still_finish_neon_loop!(
        dr, lut, width, sh, dy * dy, gains, m, ccm_on, lift, white, hi_thr, max_idx,
        |x| {
            let px = vld3_u16(sr.as_ptr().add(x * 3));
            (vcvtq_f32_u32(vmovl_u16(px.0)), vcvtq_f32_u32(vmovl_u16(px.1)), vcvtq_f32_u32(vmovl_u16(px.2)))
        }
    )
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
    white: f32, hi: f32, max_idx: f32, clip: Option<Clip>,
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
            if clip.is_some() {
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
    if !matches!(neutralize, 0 | 1) { return -1; }
    unsafe {
        still_finish_dispatch(
            src, dst, width, height, gains, matrix, use_ccm, lift, white, threshold, shade,
            lut, lut_len, out_bytes, 1,
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                let clip = (neutralize != 0).then(|| Clip::new(g, white, green_frac));
                malvar_finish(s, d, l, width, height, colors, sh, g, m, ccm, lift, white, hi, max_i, clip);
            },
            |s, d, l, sh, g, m, ccm, hi, max_i| {
                let clip = (neutralize != 0).then(|| Clip::new(g, white, green_frac));
                malvar_finish(s, d, l, width, height, colors, sh, g, m, ccm, lift, white, hi, max_i, clip);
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
