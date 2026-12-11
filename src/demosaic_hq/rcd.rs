use crate::bayer::{Sample, reflect_cfa};
use super::{clamp_f32_to_u32, demosaic_hq_abi};

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn rcd_green_row_avx2(
    rm2: &[f32],
    rm1: &[f32],
    r0: &[f32],
    rp1: &[f32],
    rp2: &[f32],
    g_row: &mut [f32],
    width: usize,
    first_is_green: bool,
    max_val_f: f32,
) -> usize {
    use core::arch::x86_64::*;
    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let eps = _mm256_set1_ps(1e-3);
    let half = _mm256_set1_ps(0.5);
    let quarter = _mm256_set1_ps(0.25);
    let two = _mm256_set1_ps(2.0);
    let zero = _mm256_setzero_ps();
    let vmax = _mm256_set1_ps(max_val_f);
    let green_mask = if first_is_green {
        _mm256_castsi256_ps(_mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0))
    } else {
        _mm256_castsi256_ps(_mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1))
    };

    let mut x = 2usize;
    while x + 8 <= width - 2 {
        unsafe {
            let c = _mm256_loadu_ps(r0.as_ptr().add(x));
            let l = _mm256_loadu_ps(r0.as_ptr().add(x - 1));
            let r = _mm256_loadu_ps(r0.as_ptr().add(x + 1));
            let ll = _mm256_loadu_ps(r0.as_ptr().add(x - 2));
            let rr = _mm256_loadu_ps(r0.as_ptr().add(x + 2));
            let u = _mm256_loadu_ps(rm1.as_ptr().add(x));
            let d = _mm256_loadu_ps(rp1.as_ptr().add(x));
            let uu = _mm256_loadu_ps(rm2.as_ptr().add(x));
            let dd = _mm256_loadu_ps(rp2.as_ptr().add(x));

            let two_c = _mm256_mul_ps(two, c);
            let lap_h = _mm256_sub_ps(two_c, _mm256_add_ps(ll, rr));
            let lap_v = _mm256_sub_ps(two_c, _mm256_add_ps(uu, dd));
            let h_grad = _mm256_add_ps(
                _mm256_add_ps(_mm256_and_ps(_mm256_sub_ps(l, r), abs_mask), _mm256_and_ps(lap_h, abs_mask)),
                eps,
            );
            let v_grad = _mm256_add_ps(
                _mm256_add_ps(_mm256_and_ps(_mm256_sub_ps(u, d), abs_mask), _mm256_and_ps(lap_v, abs_mask)),
                eps,
            );
            let g_h = _mm256_add_ps(_mm256_mul_ps(half, _mm256_add_ps(l, r)), _mm256_mul_ps(quarter, lap_h));
            let g_v = _mm256_add_ps(_mm256_mul_ps(half, _mm256_add_ps(u, d)), _mm256_mul_ps(quarter, lap_v));
            let hw = _mm256_mul_ps(v_grad, v_grad);
            let vw = _mm256_mul_ps(h_grad, h_grad);
            let g_est = _mm256_div_ps(
                _mm256_add_ps(_mm256_mul_ps(hw, g_h), _mm256_mul_ps(vw, g_v)),
                _mm256_add_ps(hw, vw),
            );
            let g_clamped = _mm256_min_ps(_mm256_max_ps(g_est, zero), vmax);
            let res = _mm256_blendv_ps(g_clamped, c, green_mask);
            _mm256_storeu_ps(g_row.as_mut_ptr().add(x), res);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn rcd_green_row_neon(
    rm2: &[f32],
    rm1: &[f32],
    r0: &[f32],
    rp1: &[f32],
    rp2: &[f32],
    g_row: &mut [f32],
    width: usize,
    first_is_green: bool,
    max_val_f: f32,
) -> usize {
    use core::arch::aarch64::*;
    let eps = unsafe { vdupq_n_f32(1e-3) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let quarter = unsafe { vdupq_n_f32(0.25) };
    let two = unsafe { vdupq_n_f32(2.0) };
    let zero = unsafe { vdupq_n_f32(0.0) };
    let vmax = unsafe { vdupq_n_f32(max_val_f) };
    let mask_arr: [u32; 4] = if first_is_green { [!0, 0, !0, 0] } else { [0, !0, 0, !0] };
    let green_mask = unsafe { vld1q_u32(mask_arr.as_ptr()) };

    let mut x = 2usize;
    while x + 4 <= width - 2 {
        unsafe {
            let c = vld1q_f32(r0.as_ptr().add(x));
            let l = vld1q_f32(r0.as_ptr().add(x - 1));
            let r = vld1q_f32(r0.as_ptr().add(x + 1));
            let ll = vld1q_f32(r0.as_ptr().add(x - 2));
            let rr = vld1q_f32(r0.as_ptr().add(x + 2));
            let u = vld1q_f32(rm1.as_ptr().add(x));
            let d = vld1q_f32(rp1.as_ptr().add(x));
            let uu = vld1q_f32(rm2.as_ptr().add(x));
            let dd = vld1q_f32(rp2.as_ptr().add(x));

            let two_c = vmulq_f32(two, c);
            let lap_h = vsubq_f32(two_c, vaddq_f32(ll, rr));
            let lap_v = vsubq_f32(two_c, vaddq_f32(uu, dd));
            let h_grad = vaddq_f32(vaddq_f32(vabdq_f32(l, r), vabsq_f32(lap_h)), eps);
            let v_grad = vaddq_f32(vaddq_f32(vabdq_f32(u, d), vabsq_f32(lap_v)), eps);
            let g_h = vaddq_f32(vmulq_f32(half, vaddq_f32(l, r)), vmulq_f32(quarter, lap_h));
            let g_v = vaddq_f32(vmulq_f32(half, vaddq_f32(u, d)), vmulq_f32(quarter, lap_v));
            let hw = vmulq_f32(v_grad, v_grad);
            let vw = vmulq_f32(h_grad, h_grad);
            let g_est = vdivq_f32(vaddq_f32(vmulq_f32(hw, g_h), vmulq_f32(vw, g_v)), vaddq_f32(hw, vw));
            let g_clamped = vminq_f32(vmaxq_f32(g_est, zero), vmax);
            let res = vbslq_f32(green_mask, c, g_clamped);
            vst1q_f32(g_row.as_mut_ptr().add(x), res);
        }
        x += 4;
    }
    x
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rcd_pass2a_row_avx2(
    r0: &[f32],
    rm1: &[f32],
    rp1: &[f32],
    g0: &[f32],
    gm1: &[f32],
    gp1: &[f32],
    r_out: &mut [f32],
    b_out: &mut [f32],
    width: usize,
    red_row: bool,
    first_is_green: bool,
    max_val_f: f32,
) -> usize {
    use core::arch::x86_64::*;
    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let eps = _mm256_set1_ps(1e-3);
    let half = _mm256_set1_ps(0.5);
    let zero = _mm256_setzero_ps();
    let vmax = _mm256_set1_ps(max_val_f);
    let mut x = 1usize;
    while x + 8 <= width - 1 {
        unsafe {
            let nw = _mm256_loadu_ps(rm1.as_ptr().add(x - 1));
            let ne = _mm256_loadu_ps(rm1.as_ptr().add(x + 1));
            let sw = _mm256_loadu_ps(rp1.as_ptr().add(x - 1));
            let se = _mm256_loadu_ps(rp1.as_ptr().add(x + 1));

            let d_nw = _mm256_sub_ps(nw, _mm256_loadu_ps(gm1.as_ptr().add(x - 1)));
            let d_ne = _mm256_sub_ps(ne, _mm256_loadu_ps(gm1.as_ptr().add(x + 1)));
            let d_sw = _mm256_sub_ps(sw, _mm256_loadu_ps(gp1.as_ptr().add(x - 1)));
            let d_se = _mm256_sub_ps(se, _mm256_loadu_ps(gp1.as_ptr().add(x + 1)));

            let g_nwse = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_and_ps(_mm256_sub_ps(nw, se), abs_mask),
                    _mm256_and_ps(_mm256_sub_ps(d_nw, d_se), abs_mask),
                ),
                eps,
            );
            let g_nesw = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_and_ps(_mm256_sub_ps(ne, sw), abs_mask),
                    _mm256_and_ps(_mm256_sub_ps(d_ne, d_sw), abs_mask),
                ),
                eps,
            );
            let w_nwse = _mm256_mul_ps(g_nesw, g_nesw);
            let w_nesw = _mm256_mul_ps(g_nwse, g_nwse);
            let opp_diff = _mm256_div_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(w_nwse, _mm256_mul_ps(half, _mm256_add_ps(d_nw, d_se))),
                    _mm256_mul_ps(w_nesw, _mm256_mul_ps(half, _mm256_add_ps(d_ne, d_sw))),
                ),
                _mm256_add_ps(w_nwse, w_nesw),
            );
            let opp = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(g0.as_ptr().add(x)), opp_diff), zero), vmax);
            let c = _mm256_loadu_ps(r0.as_ptr().add(x));
            let _ = first_is_green;
            if red_row {
                _mm256_storeu_ps(r_out.as_mut_ptr().add(x), c);
                _mm256_storeu_ps(b_out.as_mut_ptr().add(x), opp);
            } else {
                _mm256_storeu_ps(b_out.as_mut_ptr().add(x), c);
                _mm256_storeu_ps(r_out.as_mut_ptr().add(x), opp);
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn rcd_pass2a_row_neon(
    r0: &[f32],
    rm1: &[f32],
    rp1: &[f32],
    g0: &[f32],
    gm1: &[f32],
    gp1: &[f32],
    r_out: &mut [f32],
    b_out: &mut [f32],
    width: usize,
    red_row: bool,
    max_val_f: f32,
) -> usize {
    use core::arch::aarch64::*;
    let eps = unsafe { vdupq_n_f32(1e-3) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let zero = unsafe { vdupq_n_f32(0.0) };
    let vmax = unsafe { vdupq_n_f32(max_val_f) };
    let mut x = 1usize;
    while x + 4 <= width - 1 {
        unsafe {
            let nw = vld1q_f32(rm1.as_ptr().add(x - 1));
            let ne = vld1q_f32(rm1.as_ptr().add(x + 1));
            let sw = vld1q_f32(rp1.as_ptr().add(x - 1));
            let se = vld1q_f32(rp1.as_ptr().add(x + 1));

            let d_nw = vsubq_f32(nw, vld1q_f32(gm1.as_ptr().add(x - 1)));
            let d_ne = vsubq_f32(ne, vld1q_f32(gm1.as_ptr().add(x + 1)));
            let d_sw = vsubq_f32(sw, vld1q_f32(gp1.as_ptr().add(x - 1)));
            let d_se = vsubq_f32(se, vld1q_f32(gp1.as_ptr().add(x + 1)));

            let g_nwse = vaddq_f32(vaddq_f32(vabdq_f32(nw, se), vabdq_f32(d_nw, d_se)), eps);
            let g_nesw = vaddq_f32(vaddq_f32(vabdq_f32(ne, sw), vabdq_f32(d_ne, d_sw)), eps);
            let w_nwse = vmulq_f32(g_nesw, g_nesw);
            let w_nesw = vmulq_f32(g_nwse, g_nwse);
            let opp_diff = vdivq_f32(
                vaddq_f32(
                    vmulq_f32(w_nwse, vmulq_f32(half, vaddq_f32(d_nw, d_se))),
                    vmulq_f32(w_nesw, vmulq_f32(half, vaddq_f32(d_ne, d_sw))),
                ),
                vaddq_f32(w_nwse, w_nesw),
            );
            let opp = vminq_f32(vmaxq_f32(vaddq_f32(vld1q_f32(g0.as_ptr().add(x)), opp_diff), zero), vmax);
            let c = vld1q_f32(r0.as_ptr().add(x));
            if red_row {
                vst1q_f32(r_out.as_mut_ptr().add(x), c);
                vst1q_f32(b_out.as_mut_ptr().add(x), opp);
            } else {
                vst1q_f32(b_out.as_mut_ptr().add(x), c);
                vst1q_f32(r_out.as_mut_ptr().add(x), opp);
            }
        }
        x += 4;
    }
    x
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rcd_pass2b_row_avx2<T: Sample>(
    r_row: &[f32],
    r_m1: &[f32],
    r_p1: &[f32],
    b_row: &[f32],
    b_m1: &[f32],
    b_p1: &[f32],
    g0: &[f32],
    gm1: &[f32],
    gp1: &[f32],
    out_row: &mut [T],
    width: usize,
    first_is_green: bool,
    max_val: i32,
) -> usize {
    use core::arch::x86_64::*;
    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let eps = _mm256_set1_ps(1e-3);
    let half = _mm256_set1_ps(0.5);
    let zero = _mm256_setzero_ps();
    let vmax = _mm256_set1_ps(max_val as f32);
    // x starts at 1 (odd), so x%2==1 has color=row_colors[1]; green_mask is true if !first_is_green at x=1
    let green_mask = if !first_is_green {
        _mm256_castsi256_ps(_mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0))
    } else {
        _mm256_castsi256_ps(_mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1))
    };

    let mut x = 1usize;
    while x + 8 <= width - 1 {
        unsafe {
            let g_l = _mm256_loadu_ps(g0.as_ptr().add(x - 1));
            let g_r = _mm256_loadu_ps(g0.as_ptr().add(x + 1));
            let g_u = _mm256_loadu_ps(gm1.as_ptr().add(x));
            let g_d = _mm256_loadu_ps(gp1.as_ptr().add(x));
            let g_c = _mm256_loadu_ps(g0.as_ptr().add(x));

            let dr_l = _mm256_sub_ps(_mm256_loadu_ps(r_row.as_ptr().add(x - 1)), g_l);
            let dr_r = _mm256_sub_ps(_mm256_loadu_ps(r_row.as_ptr().add(x + 1)), g_r);
            let dr_u = _mm256_sub_ps(_mm256_loadu_ps(r_m1.as_ptr().add(x)), g_u);
            let dr_d = _mm256_sub_ps(_mm256_loadu_ps(r_p1.as_ptr().add(x)), g_d);

            let db_l = _mm256_sub_ps(_mm256_loadu_ps(b_row.as_ptr().add(x - 1)), g_l);
            let db_r = _mm256_sub_ps(_mm256_loadu_ps(b_row.as_ptr().add(x + 1)), g_r);
            let db_u = _mm256_sub_ps(_mm256_loadu_ps(b_m1.as_ptr().add(x)), g_u);
            let db_d = _mm256_sub_ps(_mm256_loadu_ps(b_p1.as_ptr().add(x)), g_d);

            let h_w = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_and_ps(_mm256_sub_ps(g_l, g_r), abs_mask),
                    _mm256_and_ps(_mm256_sub_ps(dr_l, dr_r), abs_mask),
                ),
                _mm256_add_ps(_mm256_and_ps(_mm256_sub_ps(db_l, db_r), abs_mask), eps),
            );
            let v_w = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_and_ps(_mm256_sub_ps(g_u, g_d), abs_mask),
                    _mm256_and_ps(_mm256_sub_ps(dr_u, dr_d), abs_mask),
                ),
                _mm256_add_ps(_mm256_and_ps(_mm256_sub_ps(db_u, db_d), abs_mask), eps),
            );
            let wh = _mm256_mul_ps(v_w, v_w);
            let wv = _mm256_mul_ps(h_w, h_w);
            let inv_sum = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_add_ps(wh, wv));

            let r_est = _mm256_add_ps(
                g_c,
                _mm256_mul_ps(
                    _mm256_add_ps(
                        _mm256_mul_ps(wh, _mm256_mul_ps(half, _mm256_add_ps(dr_l, dr_r))),
                        _mm256_mul_ps(wv, _mm256_mul_ps(half, _mm256_add_ps(dr_u, dr_d))),
                    ),
                    inv_sum,
                ),
            );
            let b_est = _mm256_add_ps(
                g_c,
                _mm256_mul_ps(
                    _mm256_add_ps(
                        _mm256_mul_ps(wh, _mm256_mul_ps(half, _mm256_add_ps(db_l, db_r))),
                        _mm256_mul_ps(wv, _mm256_mul_ps(half, _mm256_add_ps(db_u, db_d))),
                    ),
                    inv_sum,
                ),
            );

            let rf = _mm256_blendv_ps(_mm256_loadu_ps(r_row.as_ptr().add(x)), r_est, green_mask);
            let bf = _mm256_blendv_ps(_mm256_loadu_ps(b_row.as_ptr().add(x)), b_est, green_mask);

            let r_i = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(rf, half), zero), vmax));
            let g_i = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(g_c, half), zero), vmax));
            let b_i = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(bf, half), zero), vmax));

            let mut ra = [0i32; 8];
            let mut ga = [0i32; 8];
            let mut ba = [0i32; 8];
            _mm256_storeu_si256(ra.as_mut_ptr().cast::<__m256i>(), r_i);
            _mm256_storeu_si256(ga.as_mut_ptr().cast::<__m256i>(), g_i);
            _mm256_storeu_si256(ba.as_mut_ptr().cast::<__m256i>(), b_i);
            for i in 0..8 {
                let o = (x + i) * 3;
                out_row[o] = T::from_u32(ra[i] as u32);
                out_row[o + 1] = T::from_u32(ga[i] as u32);
                out_row[o + 2] = T::from_u32(ba[i] as u32);
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn rcd_pass2b_row_neon<T: Sample>(
    r_row: &[f32],
    r_m1: &[f32],
    r_p1: &[f32],
    b_row: &[f32],
    b_m1: &[f32],
    b_p1: &[f32],
    g0: &[f32],
    gm1: &[f32],
    gp1: &[f32],
    out_row: &mut [T],
    width: usize,
    first_is_green: bool,
    max_val: i32,
) -> usize {
    use core::arch::aarch64::*;
    let eps = unsafe { vdupq_n_f32(1e-3) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let zero = unsafe { vdupq_n_f32(0.0) };
    let vmax = unsafe { vdupq_n_f32(max_val as f32) };
    let mask_arr: [u32; 4] = if !first_is_green { [!0, 0, !0, 0] } else { [0, !0, 0, !0] };
    let green_mask = unsafe { vld1q_u32(mask_arr.as_ptr()) };

    let mut x = 1usize;
    while x + 4 <= width - 1 {
        unsafe {
            let g_l = vld1q_f32(g0.as_ptr().add(x - 1));
            let g_r = vld1q_f32(g0.as_ptr().add(x + 1));
            let g_u = vld1q_f32(gm1.as_ptr().add(x));
            let g_d = vld1q_f32(gp1.as_ptr().add(x));
            let g_c = vld1q_f32(g0.as_ptr().add(x));

            let dr_l = vsubq_f32(vld1q_f32(r_row.as_ptr().add(x - 1)), g_l);
            let dr_r = vsubq_f32(vld1q_f32(r_row.as_ptr().add(x + 1)), g_r);
            let dr_u = vsubq_f32(vld1q_f32(r_m1.as_ptr().add(x)), g_u);
            let dr_d = vsubq_f32(vld1q_f32(r_p1.as_ptr().add(x)), g_d);

            let db_l = vsubq_f32(vld1q_f32(b_row.as_ptr().add(x - 1)), g_l);
            let db_r = vsubq_f32(vld1q_f32(b_row.as_ptr().add(x + 1)), g_r);
            let db_u = vsubq_f32(vld1q_f32(b_m1.as_ptr().add(x)), g_u);
            let db_d = vsubq_f32(vld1q_f32(b_p1.as_ptr().add(x)), g_d);

            let h_w = vaddq_f32(vaddq_f32(vabdq_f32(g_l, g_r), vabdq_f32(dr_l, dr_r)), vaddq_f32(vabdq_f32(db_l, db_r), eps));
            let v_w = vaddq_f32(vaddq_f32(vabdq_f32(g_u, g_d), vabdq_f32(dr_u, dr_d)), vaddq_f32(vabdq_f32(db_u, db_d), eps));
            let wh = vmulq_f32(v_w, v_w);
            let wv = vmulq_f32(h_w, h_w);
            let inv_sum = vdivq_f32(vdupq_n_f32(1.0), vaddq_f32(wh, wv));

            let r_est = vaddq_f32(
                g_c,
                vmulq_f32(
                    vaddq_f32(vmulq_f32(wh, vmulq_f32(half, vaddq_f32(dr_l, dr_r))), vmulq_f32(wv, vmulq_f32(half, vaddq_f32(dr_u, dr_d)))),
                    inv_sum,
                ),
            );
            let b_est = vaddq_f32(
                g_c,
                vmulq_f32(
                    vaddq_f32(vmulq_f32(wh, vmulq_f32(half, vaddq_f32(db_l, db_r))), vmulq_f32(wv, vmulq_f32(half, vaddq_f32(db_u, db_d)))),
                    inv_sum,
                ),
            );

            let rf = vbslq_f32(green_mask, r_est, vld1q_f32(r_row.as_ptr().add(x)));
            let bf = vbslq_f32(green_mask, b_est, vld1q_f32(b_row.as_ptr().add(x)));

            let r_i = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(rf, half), zero), vmax));
            let g_i = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(g_c, half), zero), vmax));
            let b_i = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(bf, half), zero), vmax));

            let mut ra = [0u32; 4];
            let mut ga = [0u32; 4];
            let mut ba = [0u32; 4];
            vst1q_u32(ra.as_mut_ptr(), r_i);
            vst1q_u32(ga.as_mut_ptr(), g_i);
            vst1q_u32(ba.as_mut_ptr(), b_i);
            for i in 0..4 {
                let o = (x + i) * 3;
                out_row[o] = T::from_u32(ra[i]);
                out_row[o + 1] = T::from_u32(ga[i]);
                out_row[o + 2] = T::from_u32(ba[i]);
            }
        }
        x += 4;
    }
    x
}

/// Fast directional green + color-difference RCD (Ratio Corrected Demosaicing) on a padded band.
pub(super) fn rcd_band<T: Sample>(
    src: &[T],
    dst_band: &mut [T],
    y0: usize,
    y1: usize,
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
) {
    let pad = 4usize;
    let a = y0.saturating_sub(pad);
    let b = (y1 + pad).min(height);
    let bh = b - a;
    let n = bh * width;

    // 1. Store raw float and compute directional H/V green candidates + weights
    let mut raw = vec![0.0f32; n];
    for by in 0..bh {
        let y = a + by;
        let s_row = &src[y * width..(y + 1) * width];
        let r_row = &mut raw[by * width..(by + 1) * width];
        for x in 0..width {
            r_row[x] = s_row[x].to_u32() as f32;
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let mut green = raw.clone();
    for by in 0..bh {
        let y = a + by;
        let row_colors = &colors[(y % 2) * 2..][..2];
        let ym2 = reflect_cfa(by as isize - 2, bh);
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let yp2 = reflect_cfa(by as isize + 2, bh);
        let rm2 = &raw[ym2 * width..(ym2 + 1) * width];
        let rm1 = &raw[ym1 * width..(ym1 + 1) * width];
        let r0 = &raw[by * width..(by + 1) * width];
        let rp1 = &raw[yp1 * width..(yp1 + 1) * width];
        let rp2 = &raw[yp2 * width..(yp2 + 1) * width];
        let g_row = &mut green[by * width..(by + 1) * width];

        #[allow(unused_mut)]
        let mut x_start = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if width >= 12 && has_avx2 {
            for x in 0..2 {
                if row_colors[x % 2] != 1 {
                    let xm2 = reflect_cfa(x as isize - 2, width);
                    let xm1 = reflect_cfa(x as isize - 1, width);
                    let xp1 = reflect_cfa(x as isize + 1, width);
                    let xp2 = reflect_cfa(x as isize + 2, width);
                    let c = r0[x];
                    let l = r0[xm1];
                    let r = r0[xp1];
                    let ll = r0[xm2];
                    let rr = r0[xp2];
                    let u = rm1[x];
                    let d = rp1[x];
                    let uu = rm2[x];
                    let dd = rp2[x];
                    let h_grad = (l - r).abs() + (2.0 * c - ll - rr).abs() + 1e-3;
                    let v_grad = (u - d).abs() + (2.0 * c - uu - dd).abs() + 1e-3;
                    let g_h = 0.5 * (l + r) + 0.25 * (2.0 * c - ll - rr);
                    let g_v = 0.5 * (u + d) + 0.25 * (2.0 * c - uu - dd);
                    let hw = v_grad * v_grad;
                    let vw = h_grad * h_grad;
                    g_row[x] = ((hw * g_h + vw * g_v) / (hw + vw)).clamp(0.0, max_val as f32);
                }
            }
            x_start = unsafe {
                rcd_green_row_avx2(rm2, rm1, r0, rp1, rp2, g_row, width, row_colors[0] == 1, max_val as f32)
            };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 8 {
            for x in 0..2 {
                if row_colors[x % 2] != 1 {
                    let xm2 = reflect_cfa(x as isize - 2, width);
                    let xm1 = reflect_cfa(x as isize - 1, width);
                    let xp1 = reflect_cfa(x as isize + 1, width);
                    let xp2 = reflect_cfa(x as isize + 2, width);
                    let c = r0[x];
                    let l = r0[xm1];
                    let r = r0[xp1];
                    let ll = r0[xm2];
                    let rr = r0[xp2];
                    let u = rm1[x];
                    let d = rp1[x];
                    let uu = rm2[x];
                    let dd = rp2[x];
                    let h_grad = (l - r).abs() + (2.0 * c - ll - rr).abs() + 1e-3;
                    let v_grad = (u - d).abs() + (2.0 * c - uu - dd).abs() + 1e-3;
                    let g_h = 0.5 * (l + r) + 0.25 * (2.0 * c - ll - rr);
                    let g_v = 0.5 * (u + d) + 0.25 * (2.0 * c - uu - dd);
                    let hw = v_grad * v_grad;
                    let vw = h_grad * h_grad;
                    g_row[x] = ((hw * g_h + vw * g_v) / (hw + vw)).clamp(0.0, max_val as f32);
                }
            }
            x_start = unsafe {
                rcd_green_row_neon(rm2, rm1, r0, rp1, rp2, g_row, width, row_colors[0] == 1, max_val as f32)
            };
        }

        for x in x_start..width {
            if row_colors[x % 2] == 1 {
                continue;
            }
            let xm2 = reflect_cfa(x as isize - 2, width);
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);
            let xp2 = reflect_cfa(x as isize + 2, width);

            let c = r0[x];
            let l = r0[xm1];
            let r = r0[xp1];
            let ll = r0[xm2];
            let rr = r0[xp2];
            let u = rm1[x];
            let d = rp1[x];
            let uu = rm2[x];
            let dd = rp2[x];

            let h_grad = (l - r).abs() + (2.0 * c - ll - rr).abs() + 1e-3;
            let v_grad = (u - d).abs() + (2.0 * c - uu - dd).abs() + 1e-3;

            let g_h = 0.5 * (l + r) + 0.25 * (2.0 * c - ll - rr);
            let g_v = 0.5 * (u + d) + 0.25 * (2.0 * c - uu - dd);

            let hw = v_grad * v_grad;
            let vw = h_grad * h_grad;
            let g_est = (hw * g_h + vw * g_v) / (hw + vw);
            g_row[x] = g_est.clamp(0.0, max_val as f32);
        }
    }

    // 2. Output RGB: interpolate R-G and B-G using diagonal & cardinal gradients
    let mut r_out = vec![0.0f32; n];
    let mut b_out = vec![0.0f32; n];

    // Pass 2a: R and B at known sites + opposite chroma at R/B sites (diagonal directional)
    for by in 0..bh {
        let y = a + by;
        let row_colors = &colors[(y % 2) * 2..][..2];
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let r0 = &raw[by * width..(by + 1) * width];
        let gm1 = &green[ym1 * width..(ym1 + 1) * width];
        let g0 = &green[by * width..(by + 1) * width];
        let gp1 = &green[yp1 * width..(yp1 + 1) * width];
        let rm1 = &raw[ym1 * width..(ym1 + 1) * width];
        let rp1 = &raw[yp1 * width..(yp1 + 1) * width];

        let r_row = &mut r_out[by * width..(by + 1) * width];
        let b_row = &mut b_out[by * width..(by + 1) * width];
        let red_row = row_colors.contains(&0);

        #[allow(unused_mut)]
        let mut x_start = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if width >= 10 && has_avx2 {
            if row_colors[0] != 1 {
                let xm1 = reflect_cfa(-1, width);
                let xp1 = reflect_cfa(1, width);
                let d_nw = rm1[xm1] - gm1[xm1];
                let d_ne = rm1[xp1] - gm1[xp1];
                let d_sw = rp1[xm1] - gp1[xm1];
                let d_se = rp1[xp1] - gp1[xp1];
                let g_nwse = (rm1[xm1] - rp1[xp1]).abs() + (d_nw - d_se).abs() + 1e-3;
                let g_nesw = (rm1[xp1] - rp1[xm1]).abs() + (d_ne - d_sw).abs() + 1e-3;
                let w_nwse = g_nesw * g_nesw;
                let w_nesw = g_nwse * g_nwse;
                let opp = (g0[0] + (w_nwse * 0.5 * (d_nw + d_se) + w_nesw * 0.5 * (d_ne + d_sw)) / (w_nwse + w_nesw)).clamp(0.0, max_val as f32);
                if red_row { r_row[0] = r0[0]; b_row[0] = opp; } else { b_row[0] = r0[0]; r_row[0] = opp; }
            }
            x_start = unsafe {
                rcd_pass2a_row_avx2(r0, rm1, rp1, g0, gm1, gp1, r_row, b_row, width, red_row, row_colors[0] == 1, max_val as f32)
            };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 6 {
            if row_colors[0] != 1 {
                let xm1 = reflect_cfa(-1, width);
                let xp1 = reflect_cfa(1, width);
                let d_nw = rm1[xm1] - gm1[xm1];
                let d_ne = rm1[xp1] - gm1[xp1];
                let d_sw = rp1[xm1] - gp1[xm1];
                let d_se = rp1[xp1] - gp1[xp1];
                let g_nwse = (rm1[xm1] - rp1[xp1]).abs() + (d_nw - d_se).abs() + 1e-3;
                let g_nesw = (rm1[xp1] - rp1[xm1]).abs() + (d_ne - d_sw).abs() + 1e-3;
                let w_nwse = g_nesw * g_nesw;
                let w_nesw = g_nwse * g_nwse;
                let opp = (g0[0] + (w_nwse * 0.5 * (d_nw + d_se) + w_nesw * 0.5 * (d_ne + d_sw)) / (w_nwse + w_nesw)).clamp(0.0, max_val as f32);
                if red_row { r_row[0] = r0[0]; b_row[0] = opp; } else { b_row[0] = r0[0]; r_row[0] = opp; }
            }
            x_start = unsafe {
                rcd_pass2a_row_neon(r0, rm1, rp1, g0, gm1, gp1, r_row, b_row, width, red_row, max_val as f32)
            };
        }

        for x in x_start..width {
            let color = row_colors[x % 2];
            if color == 1 {
                continue;
            }
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);

            let d_nw = rm1[xm1] - gm1[xm1];
            let d_ne = rm1[xp1] - gm1[xp1];
            let d_sw = rp1[xm1] - gp1[xm1];
            let d_se = rp1[xp1] - gp1[xp1];

            let g_nwse = (rm1[xm1] - rp1[xp1]).abs() + (d_nw - d_se).abs() + 1e-3;
            let g_nesw = (rm1[xp1] - rp1[xm1]).abs() + (d_ne - d_sw).abs() + 1e-3;

            let w_nwse = g_nesw * g_nesw;
            let w_nesw = g_nwse * g_nwse;
            let opp_diff = (w_nwse * 0.5 * (d_nw + d_se) + w_nesw * 0.5 * (d_ne + d_sw)) / (w_nwse + w_nesw);
            let opp = (g0[x] + opp_diff).clamp(0.0, max_val as f32);

            if color == 0 {
                r_row[x] = r0[x];
                b_row[x] = opp;
            } else {
                b_row[x] = r0[x];
                r_row[x] = opp;
            }
        }
    }

    // Pass 2b: R and B at G sites using cardinal color-difference gradients
    let stride = width * 3;
    for (local_y, y) in (y0..y1).enumerate() {
        let by = y - a;
        let row_colors = &colors[(y % 2) * 2..][..2];
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let g0 = &green[by * width..(by + 1) * width];
        let gm1 = &green[ym1 * width..(ym1 + 1) * width];
        let gp1 = &green[yp1 * width..(yp1 + 1) * width];
        let out_row = &mut dst_band[local_y * stride..(local_y + 1) * stride];

        let r_row = &r_out[by * width..(by + 1) * width];
        let r_m1 = &r_out[ym1 * width..(ym1 + 1) * width];
        let r_p1 = &r_out[yp1 * width..(yp1 + 1) * width];
        let b_row = &b_out[by * width..(by + 1) * width];
        let b_m1 = &b_out[ym1 * width..(ym1 + 1) * width];
        let b_p1 = &b_out[yp1 * width..(yp1 + 1) * width];

        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if width >= 10 && has_avx2 {
            {
                let x = 0usize;
                let (rv, gv, bv) = if row_colors[0] == 1 {
                    let xm1 = reflect_cfa(-1, width);
                    let xp1 = reflect_cfa(1, width);
                    let g_c = g0[0];
                    let dr_l = r_row[xm1] - g0[xm1]; let dr_r = r_row[xp1] - g0[xp1];
                    let dr_u = r_m1[0] - gm1[0]; let dr_d = r_p1[0] - gp1[0];
                    let db_l = b_row[xm1] - g0[xm1]; let db_r = b_row[xp1] - g0[xp1];
                    let db_u = b_m1[0] - gm1[0]; let db_d = b_p1[0] - gp1[0];
                    let h_w = (g0[xm1] - g0[xp1]).abs() + (dr_l - dr_r).abs() + (db_l - db_r).abs() + 1e-3;
                    let v_w = (gm1[0] - gp1[0]).abs() + (dr_u - dr_d).abs() + (db_u - db_d).abs() + 1e-3;
                    let wh = v_w * v_w; let wv = h_w * h_w;
                    (
                        clamp_f32_to_u32(g_c + (wh * 0.5 * (dr_l + dr_r) + wv * 0.5 * (dr_u + dr_d)) / (wh + wv), max_val),
                        clamp_f32_to_u32(g_c, max_val),
                        clamp_f32_to_u32(g_c + (wh * 0.5 * (db_l + db_r) + wv * 0.5 * (db_u + db_d)) / (wh + wv), max_val),
                    )
                } else {
                    (clamp_f32_to_u32(r_row[0], max_val), clamp_f32_to_u32(g0[0], max_val), clamp_f32_to_u32(b_row[0], max_val))
                };
                out_row[x * 3] = T::from_u32(rv);
                out_row[x * 3 + 1] = T::from_u32(gv);
                out_row[x * 3 + 2] = T::from_u32(bv);
            }
            x_tail = unsafe {
                rcd_pass2b_row_avx2(r_row, r_m1, r_p1, b_row, b_m1, b_p1, g0, gm1, gp1, out_row, width, row_colors[0] == 1, max_val)
            };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 6 {
            {
                let x = 0usize;
                let (rv, gv, bv) = if row_colors[0] == 1 {
                    let xm1 = reflect_cfa(-1, width);
                    let xp1 = reflect_cfa(1, width);
                    let g_c = g0[0];
                    let dr_l = r_row[xm1] - g0[xm1]; let dr_r = r_row[xp1] - g0[xp1];
                    let dr_u = r_m1[0] - gm1[0]; let dr_d = r_p1[0] - gp1[0];
                    let db_l = b_row[xm1] - g0[xm1]; let db_r = b_row[xp1] - g0[xp1];
                    let db_u = b_m1[0] - gm1[0]; let db_d = b_p1[0] - gp1[0];
                    let h_w = (g0[xm1] - g0[xp1]).abs() + (dr_l - dr_r).abs() + (db_l - db_r).abs() + 1e-3;
                    let v_w = (gm1[0] - gp1[0]).abs() + (dr_u - dr_d).abs() + (db_u - db_d).abs() + 1e-3;
                    let wh = v_w * v_w; let wv = h_w * h_w;
                    (
                        clamp_f32_to_u32(g_c + (wh * 0.5 * (dr_l + dr_r) + wv * 0.5 * (dr_u + dr_d)) / (wh + wv), max_val),
                        clamp_f32_to_u32(g_c, max_val),
                        clamp_f32_to_u32(g_c + (wh * 0.5 * (db_l + db_r) + wv * 0.5 * (db_u + db_d)) / (wh + wv), max_val),
                    )
                } else {
                    (clamp_f32_to_u32(r_row[0], max_val), clamp_f32_to_u32(g0[0], max_val), clamp_f32_to_u32(b_row[0], max_val))
                };
                out_row[x * 3] = T::from_u32(rv);
                out_row[x * 3 + 1] = T::from_u32(gv);
                out_row[x * 3 + 2] = T::from_u32(bv);
            }
            x_tail = unsafe {
                rcd_pass2b_row_neon(r_row, r_m1, r_p1, b_row, b_m1, b_p1, g0, gm1, gp1, out_row, width, row_colors[0] == 1, max_val)
            };
        }

        for x in x_tail..width {
            let color = row_colors[x % 2];
            let idx = by * width + x;
            let (rv, gv, bv) = if color == 1 {
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let g_c = g0[x];

                let dr_l = r_out[by * width + xm1] - g0[xm1];
                let dr_r = r_out[by * width + xp1] - g0[xp1];
                let dr_u = r_out[ym1 * width + x] - gm1[x];
                let dr_d = r_out[yp1 * width + x] - gp1[x];

                let db_l = b_out[by * width + xm1] - g0[xm1];
                let db_r = b_out[by * width + xp1] - g0[xp1];
                let db_u = b_out[ym1 * width + x] - gm1[x];
                let db_d = b_out[yp1 * width + x] - gp1[x];

                let h_w = (g0[xm1] - g0[xp1]).abs() + (dr_l - dr_r).abs() + (db_l - db_r).abs() + 1e-3;
                let v_w = (gm1[x] - gp1[x]).abs() + (dr_u - dr_d).abs() + (db_u - db_d).abs() + 1e-3;
                let wh = v_w * v_w;
                let wv = h_w * h_w;

                let r_est = g_c + (wh * 0.5 * (dr_l + dr_r) + wv * 0.5 * (dr_u + dr_d)) / (wh + wv);
                let b_est = g_c + (wh * 0.5 * (db_l + db_r) + wv * 0.5 * (db_u + db_d)) / (wh + wv);
                (
                    clamp_f32_to_u32(r_est, max_val),
                    clamp_f32_to_u32(g_c, max_val),
                    clamp_f32_to_u32(b_est, max_val),
                )
            } else {
                (
                    clamp_f32_to_u32(r_out[idx], max_val),
                    clamp_f32_to_u32(g0[x], max_val),
                    clamp_f32_to_u32(b_out[idx], max_val),
                )
            };
            let o = x * 3;
            out_row[o] = T::from_u32(rv);
            out_row[o + 1] = T::from_u32(gv);
            out_row[o + 2] = T::from_u32(bv);
        }
    }
}

/// Adaptive Homogeneity-Directed (AHD) demosaicing on a padded band.

/// Demosaic Bayer8 or Bayer16 with Ratio Corrected Demosaicing (RCD).
///
/// # Safety
/// `src` must be valid for `width * height` samples and `dst` for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_rcd_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    demosaic_hq_abi(src, dst, width, height, pattern, sample_bytes, 0)
}

