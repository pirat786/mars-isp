use super::FinishOutput;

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

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_still_v3_row_avx2<L: FinishOutput>(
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

#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_still_u16_row_avx2<L: FinishOutput>(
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
