//! High-quality Bayer demosaicing algorithms: RCD (Ratio Corrected Demosaicing) and AHD (Adaptive Homogeneity-Directed).
use core::mem::size_of;
use core::slice;

use crate::bayer::{Sample, bayer_colors, reflect_cfa};

const BAND_ROWS: usize = 256;

#[inline(always)]
fn clamp_i32(v: i32, hi: i32) -> i32 {
    v.clamp(0, hi)
}

#[inline(always)]
fn clamp_f32_to_u32(v: f32, max_val: i32) -> u32 {
    (v + 0.5).clamp(0.0, max_val as f32) as u32
}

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

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn ahd_ycrcb_avx2(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    y_out: &mut [f32],
    cb_out: &mut [f32],
    cr_out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let kr = _mm256_set1_ps(0.299);
    let kg = _mm256_set1_ps(0.587);
    let kb = _mm256_set1_ps(0.114);
    let n = r.len();
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let rv = _mm256_loadu_ps(r.as_ptr().add(i));
            let gv = _mm256_loadu_ps(g.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let yy = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(kr, rv), _mm256_mul_ps(kg, gv)),
                _mm256_mul_ps(kb, bv),
            );
            _mm256_storeu_ps(y_out.as_mut_ptr().add(i), yy);
            _mm256_storeu_ps(cr_out.as_mut_ptr().add(i), _mm256_sub_ps(rv, yy));
            _mm256_storeu_ps(cb_out.as_mut_ptr().add(i), _mm256_sub_ps(bv, yy));
        }
        i += 8;
    }
    while i < n {
        let yy = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
        y_out[i] = yy;
        cr_out[i] = r[i] - yy;
        cb_out[i] = b[i] - yy;
        i += 1;
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn ahd_vote_row_avx2<T: Sample>(
    yh: &[f32], crh: &[f32], cbh: &[f32],
    yv: &[f32], crv: &[f32], cbv: &[f32],
    rh: &[f32], gh: &[f32], bh_pl: &[f32],
    rv: &[f32], gv: &[f32], bv_pl: &[f32],
    ym1: usize, by: usize, yp1: usize,
    width: usize,
    max_val: i32,
    out_row: &mut [T],
) -> usize {
    use core::arch::x86_64::*;
    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let eps = _mm256_set1_ps(1e-3);
    let half = _mm256_set1_ps(0.5);
    let zero_f = _mm256_setzero_ps();
    let vmax = _mm256_set1_ps(max_val as f32);
    let mut x = 1usize;
    let offsets = [
        (ym1, -1isize), (ym1, 0), (ym1, 1),
        (by, -1),                 (by, 1),
        (yp1, -1),      (yp1, 0), (yp1, 1),
    ];

    while x + 8 <= width - 1 {
        unsafe {
            let c = by * width + x;
            let yhc = _mm256_loadu_ps(yh.as_ptr().add(c));
            let crhc = _mm256_loadu_ps(crh.as_ptr().add(c));
            let cbhc = _mm256_loadu_ps(cbh.as_ptr().add(c));
            let yvc = _mm256_loadu_ps(yv.as_ptr().add(c));
            let crvc = _mm256_loadu_ps(crv.as_ptr().add(c));
            let cbvc = _mm256_loadu_ps(cbv.as_ptr().add(c));

            let mut max_lh = zero_f;
            let mut max_ch = zero_f;
            let mut max_lv = zero_f;
            let mut max_cv = zero_f;
            let mut dlh_arr = [zero_f; 8];
            let mut dch_arr = [zero_f; 8];
            let mut dlv_arr = [zero_f; 8];
            let mut dcv_arr = [zero_f; 8];

            for (k, &(ry, dx)) in offsets.iter().enumerate() {
                let nb = (ry * width + x) as isize + dx;
                let nb = nb as usize;
                let dlh = _mm256_and_ps(_mm256_sub_ps(yhc, _mm256_loadu_ps(yh.as_ptr().add(nb))), abs_mask);
                let dch = _mm256_add_ps(
                    _mm256_and_ps(_mm256_sub_ps(crhc, _mm256_loadu_ps(crh.as_ptr().add(nb))), abs_mask),
                    _mm256_and_ps(_mm256_sub_ps(cbhc, _mm256_loadu_ps(cbh.as_ptr().add(nb))), abs_mask),
                );
                let dlv = _mm256_and_ps(_mm256_sub_ps(yvc, _mm256_loadu_ps(yv.as_ptr().add(nb))), abs_mask);
                let dcv = _mm256_add_ps(
                    _mm256_and_ps(_mm256_sub_ps(crvc, _mm256_loadu_ps(crv.as_ptr().add(nb))), abs_mask),
                    _mm256_and_ps(_mm256_sub_ps(cbvc, _mm256_loadu_ps(cbv.as_ptr().add(nb))), abs_mask),
                );
                dlh_arr[k] = dlh;
                dch_arr[k] = dch;
                dlv_arr[k] = dlv;
                dcv_arr[k] = dcv;
                max_lh = _mm256_max_ps(max_lh, dlh);
                max_ch = _mm256_max_ps(max_ch, dch);
                max_lv = _mm256_max_ps(max_lv, dlv);
                max_cv = _mm256_max_ps(max_cv, dcv);
            }

            let eps_l = _mm256_add_ps(_mm256_min_ps(max_lh, max_lv), eps);
            let eps_c = _mm256_add_ps(_mm256_min_ps(max_ch, max_cv), eps);

            let mut score_h = _mm256_setzero_si256();
            let mut score_v = _mm256_setzero_si256();
            for k in 0..8 {
                let mh = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(dlh_arr[k], eps_l),
                    _mm256_cmp_ps::<_CMP_LE_OQ>(dch_arr[k], eps_c),
                );
                let mv = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(dlv_arr[k], eps_l),
                    _mm256_cmp_ps::<_CMP_LE_OQ>(dcv_arr[k], eps_c),
                );
                score_h = _mm256_sub_epi32(score_h, _mm256_castps_si256(mh));
                score_v = _mm256_sub_epi32(score_v, _mm256_castps_si256(mv));
            }

            let h_wins = _mm256_castsi256_ps(_mm256_cmpgt_epi32(score_h, score_v));
            let v_wins = _mm256_castsi256_ps(_mm256_cmpgt_epi32(score_v, score_h));

            let rhv = _mm256_loadu_ps(rh.as_ptr().add(c));
            let ghv = _mm256_loadu_ps(gh.as_ptr().add(c));
            let bhv = _mm256_loadu_ps(bh_pl.as_ptr().add(c));
            let rvv = _mm256_loadu_ps(rv.as_ptr().add(c));
            let gvv = _mm256_loadu_ps(gv.as_ptr().add(c));
            let bvv = _mm256_loadu_ps(bv_pl.as_ptr().add(c));

            let r_avg = _mm256_mul_ps(half, _mm256_add_ps(rhv, rvv));
            let g_avg = _mm256_mul_ps(half, _mm256_add_ps(ghv, gvv));
            let b_avg = _mm256_mul_ps(half, _mm256_add_ps(bhv, bvv));

            let rf = _mm256_blendv_ps(_mm256_blendv_ps(r_avg, rvv, v_wins), rhv, h_wins);
            let gf = _mm256_blendv_ps(_mm256_blendv_ps(g_avg, gvv, v_wins), ghv, h_wins);
            let bf = _mm256_blendv_ps(_mm256_blendv_ps(b_avg, bvv, v_wins), bhv, h_wins);

            let r_i = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(rf, zero_f), vmax));
            let g_i = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(gf, zero_f), vmax));
            let b_i = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(bf, zero_f), vmax));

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

#[cfg(target_arch = "aarch64")]
unsafe fn ahd_ycrcb_neon(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    y_out: &mut [f32],
    cb_out: &mut [f32],
    cr_out: &mut [f32],
) {
    use core::arch::aarch64::*;
    let kr = unsafe { vdupq_n_f32(0.299) };
    let kg = unsafe { vdupq_n_f32(0.587) };
    let kb = unsafe { vdupq_n_f32(0.114) };
    let n = r.len();
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            let rv = vld1q_f32(r.as_ptr().add(i));
            let gv = vld1q_f32(g.as_ptr().add(i));
            let bv = vld1q_f32(b.as_ptr().add(i));
            let yy = vaddq_f32(vaddq_f32(vmulq_f32(kr, rv), vmulq_f32(kg, gv)), vmulq_f32(kb, bv));
            vst1q_f32(y_out.as_mut_ptr().add(i), yy);
            vst1q_f32(cr_out.as_mut_ptr().add(i), vsubq_f32(rv, yy));
            vst1q_f32(cb_out.as_mut_ptr().add(i), vsubq_f32(bv, yy));
        }
        i += 4;
    }
    while i < n {
        let yy = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
        y_out[i] = yy;
        cr_out[i] = r[i] - yy;
        cb_out[i] = b[i] - yy;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn ahd_vote_row_neon<T: Sample>(
    yh: &[f32], crh: &[f32], cbh: &[f32],
    yv: &[f32], crv: &[f32], cbv: &[f32],
    rh: &[f32], gh: &[f32], bh_pl: &[f32],
    rv: &[f32], gv: &[f32], bv_pl: &[f32],
    ym1: usize, by: usize, yp1: usize,
    width: usize,
    max_val: i32,
    out_row: &mut [T],
) -> usize {
    use core::arch::aarch64::*;
    let eps = unsafe { vdupq_n_f32(1e-3) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let zero_f = unsafe { vdupq_n_f32(0.0) };
    let vmax = unsafe { vdupq_n_f32(max_val as f32) };
    let mut x = 1usize;
    let offsets = [
        (ym1, -1isize), (ym1, 0), (ym1, 1),
        (by, -1),                 (by, 1),
        (yp1, -1),      (yp1, 0), (yp1, 1),
    ];

    while x + 4 <= width - 1 {
        unsafe {
            let c = by * width + x;
            let yhc = vld1q_f32(yh.as_ptr().add(c));
            let crhc = vld1q_f32(crh.as_ptr().add(c));
            let cbhc = vld1q_f32(cbh.as_ptr().add(c));
            let yvc = vld1q_f32(yv.as_ptr().add(c));
            let crvc = vld1q_f32(crv.as_ptr().add(c));
            let cbvc = vld1q_f32(cbv.as_ptr().add(c));

            let mut max_lh = zero_f;
            let mut max_ch = zero_f;
            let mut max_lv = zero_f;
            let mut max_cv = zero_f;
            let mut dlh_arr = [zero_f; 8];
            let mut dch_arr = [zero_f; 8];
            let mut dlv_arr = [zero_f; 8];
            let mut dcv_arr = [zero_f; 8];

            for (k, &(ry, dx)) in offsets.iter().enumerate() {
                let nb = ((ry * width + x) as isize + dx) as usize;
                let dlh = vabdq_f32(yhc, vld1q_f32(yh.as_ptr().add(nb)));
                let dch = vaddq_f32(
                    vabdq_f32(crhc, vld1q_f32(crh.as_ptr().add(nb))),
                    vabdq_f32(cbhc, vld1q_f32(cbh.as_ptr().add(nb))),
                );
                let dlv = vabdq_f32(yvc, vld1q_f32(yv.as_ptr().add(nb)));
                let dcv = vaddq_f32(
                    vabdq_f32(crvc, vld1q_f32(crv.as_ptr().add(nb))),
                    vabdq_f32(cbvc, vld1q_f32(cbv.as_ptr().add(nb))),
                );
                dlh_arr[k] = dlh;
                dch_arr[k] = dch;
                dlv_arr[k] = dlv;
                dcv_arr[k] = dcv;
                max_lh = vmaxq_f32(max_lh, dlh);
                max_ch = vmaxq_f32(max_ch, dch);
                max_lv = vmaxq_f32(max_lv, dlv);
                max_cv = vmaxq_f32(max_cv, dcv);
            }

            let eps_l = vaddq_f32(vminq_f32(max_lh, max_lv), eps);
            let eps_c = vaddq_f32(vminq_f32(max_ch, max_cv), eps);

            let mut score_h = vdupq_n_s32(0);
            let mut score_v = vdupq_n_s32(0);
            for k in 0..8 {
                let mh = vandq_u32(vcleq_f32(dlh_arr[k], eps_l), vcleq_f32(dch_arr[k], eps_c));
                let mv = vandq_u32(vcleq_f32(dlv_arr[k], eps_l), vcleq_f32(dcv_arr[k], eps_c));
                score_h = vsubq_s32(score_h, vreinterpretq_s32_u32(mh));
                score_v = vsubq_s32(score_v, vreinterpretq_s32_u32(mv));
            }

            let h_wins = vcgtq_s32(score_h, score_v);
            let v_wins = vcgtq_s32(score_v, score_h);

            let rhv = vld1q_f32(rh.as_ptr().add(c));
            let ghv = vld1q_f32(gh.as_ptr().add(c));
            let bhv = vld1q_f32(bh_pl.as_ptr().add(c));
            let rvv = vld1q_f32(rv.as_ptr().add(c));
            let gvv = vld1q_f32(gv.as_ptr().add(c));
            let bvv = vld1q_f32(bv_pl.as_ptr().add(c));

            let r_avg = vmulq_f32(half, vaddq_f32(rhv, rvv));
            let g_avg = vmulq_f32(half, vaddq_f32(ghv, gvv));
            let b_avg = vmulq_f32(half, vaddq_f32(bhv, bvv));

            let rf = vbslq_f32(h_wins, rhv, vbslq_f32(v_wins, rvv, r_avg));
            let gf = vbslq_f32(h_wins, ghv, vbslq_f32(v_wins, gvv, g_avg));
            let bf = vbslq_f32(h_wins, bhv, vbslq_f32(v_wins, bvv, b_avg));

            let r_i = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(rf, zero_f), vmax));
            let g_i = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(gf, zero_f), vmax));
            let b_i = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(bf, zero_f), vmax));

            let mut ra = [0i32; 4];
            let mut ga = [0i32; 4];
            let mut ba = [0i32; 4];
            vst1q_s32(ra.as_mut_ptr(), r_i);
            vst1q_s32(ga.as_mut_ptr(), g_i);
            vst1q_s32(ba.as_mut_ptr(), b_i);
            for i in 0..4 {
                let o = (x + i) * 3;
                out_row[o] = T::from_u32(ra[i] as u32);
                out_row[o + 1] = T::from_u32(ga[i] as u32);
                out_row[o + 2] = T::from_u32(ba[i] as u32);
            }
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
fn rcd_band<T: Sample>(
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
        if width >= 12 && std::arch::is_x86_feature_detected!("avx2") {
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
        if width >= 10 && std::arch::is_x86_feature_detected!("avx2") {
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
        if width >= 10 && std::arch::is_x86_feature_detected!("avx2") {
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
fn ahd_band<T: Sample>(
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

    let mut raw = vec![0.0f32; n];
    for by in 0..bh {
        let y = a + by;
        let s_row = &src[y * width..(y + 1) * width];
        let r_row = &mut raw[by * width..(by + 1) * width];
        for x in 0..width {
            r_row[x] = s_row[x].to_u32() as f32;
        }
    }

    // 1. Directional H and V green planes (Hamilton-Adams)
    let mut gh = raw.clone();
    let mut gv = raw.clone();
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
        for x in 0..width {
            if row_colors[x % 2] == 1 {
                continue;
            }
            let xm2 = reflect_cfa(x as isize - 2, width);
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);
            let xp2 = reflect_cfa(x as isize + 2, width);
            let c = r0[x];
            gh[by * width + x] = (0.5 * (r0[xm1] + r0[xp1]) + 0.25 * (2.0 * c - r0[xm2] - r0[xp2])).clamp(0.0, max_val as f32);
            gv[by * width + x] = (0.5 * (rm1[x] + rp1[x]) + 0.25 * (2.0 * c - rm2[x] - rp2[x])).clamp(0.0, max_val as f32);
        }
    }

    // 2. Interpolate R and B for both H and V hypotheses
    let interp_rb = |g_plane: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut r_pl = vec![0.0f32; n];
        let mut b_pl = vec![0.0f32; n];
        // R/B at opposite R/B sites (diagonal average of color difference)
        for by in 0..bh {
            let y = a + by;
            let row_colors = &colors[(y % 2) * 2..][..2];
            let ym1 = reflect_cfa(by as isize - 1, bh);
            let yp1 = reflect_cfa(by as isize + 1, bh);
            for x in 0..width {
                let color = row_colors[x % 2];
                let idx = by * width + x;
                if color == 1 {
                    continue;
                }
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let opp_d = 0.25
                    * ((raw[ym1 * width + xm1] - g_plane[ym1 * width + xm1])
                        + (raw[ym1 * width + xp1] - g_plane[ym1 * width + xp1])
                        + (raw[yp1 * width + xm1] - g_plane[yp1 * width + xm1])
                        + (raw[yp1 * width + xp1] - g_plane[yp1 * width + xp1]));
                let opp = (g_plane[idx] + opp_d).clamp(0.0, max_val as f32);
                if color == 0 {
                    r_pl[idx] = raw[idx];
                    b_pl[idx] = opp;
                } else {
                    b_pl[idx] = raw[idx];
                    r_pl[idx] = opp;
                }
            }
        }
        // R/B at G sites
        for by in 0..bh {
            let y = a + by;
            let row_colors = &colors[(y % 2) * 2..][..2];
            let ym1 = reflect_cfa(by as isize - 1, bh);
            let yp1 = reflect_cfa(by as isize + 1, bh);
            let red_row = row_colors.contains(&0);
            for x in 0..width {
                if row_colors[x % 2] != 1 {
                    continue;
                }
                let idx = by * width + x;
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let g_c = g_plane[idx];
                let h_r = 0.5 * ((r_pl[by * width + xm1] - g_plane[by * width + xm1]) + (r_pl[by * width + xp1] - g_plane[by * width + xp1]));
                let v_r = 0.5 * ((r_pl[ym1 * width + x] - g_plane[ym1 * width + x]) + (r_pl[yp1 * width + x] - g_plane[yp1 * width + x]));
                let h_b = 0.5 * ((b_pl[by * width + xm1] - g_plane[by * width + xm1]) + (b_pl[by * width + xp1] - g_plane[by * width + xp1]));
                let v_b = 0.5 * ((b_pl[ym1 * width + x] - g_plane[ym1 * width + x]) + (b_pl[yp1 * width + x] - g_plane[yp1 * width + x]));
                if red_row {
                    r_pl[idx] = (g_c + h_r).clamp(0.0, max_val as f32);
                    b_pl[idx] = (g_c + v_b).clamp(0.0, max_val as f32);
                } else {
                    r_pl[idx] = (g_c + v_r).clamp(0.0, max_val as f32);
                    b_pl[idx] = (g_c + h_b).clamp(0.0, max_val as f32);
                }
            }
        }
        (r_pl, b_pl)
    };

    let (rh, bh_pl) = interp_rb(&gh);
    let (rv, bv_pl) = interp_rb(&gv);

    // 3. Perceptual Y, Cb, Cr for H and V homogeneity comparison
    let mut yh = vec![0.0f32; n];
    let mut cbh = vec![0.0f32; n];
    let mut crh = vec![0.0f32; n];
    let mut yv = vec![0.0f32; n];
    let mut cbv = vec![0.0f32; n];
    let mut crv = vec![0.0f32; n];
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    let _use_avx2 = false;

    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if use_avx2 {
        unsafe {
            ahd_ycrcb_avx2(&rh, &gh, &bh_pl, &mut yh, &mut cbh, &mut crh);
            ahd_ycrcb_avx2(&rv, &gv, &bv_pl, &mut yv, &mut cbv, &mut crv);
        }
    } else {
        for i in 0..n {
            let yy_h = 0.299 * rh[i] + 0.587 * gh[i] + 0.114 * bh_pl[i];
            yh[i] = yy_h;
            crh[i] = rh[i] - yy_h;
            cbh[i] = bh_pl[i] - yy_h;

            let yy_v = 0.299 * rv[i] + 0.587 * gv[i] + 0.114 * bv_pl[i];
            yv[i] = yy_v;
            crv[i] = rv[i] - yy_v;
            cbv[i] = bv_pl[i] - yy_v;
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        ahd_ycrcb_neon(&rh, &gh, &bh_pl, &mut yh, &mut cbh, &mut crh);
        ahd_ycrcb_neon(&rv, &gv, &bv_pl, &mut yv, &mut cbv, &mut crv);
    }
    #[cfg(not(any(all(target_arch = "x86_64", not(target_os = "android")), target_arch = "aarch64")))]
    for i in 0..n {
        let yy_h = 0.299 * rh[i] + 0.587 * gh[i] + 0.114 * bh_pl[i];
        yh[i] = yy_h;
        crh[i] = rh[i] - yy_h;
        cbh[i] = bh_pl[i] - yy_h;

        let yy_v = 0.299 * rv[i] + 0.587 * gv[i] + 0.114 * bv_pl[i];
        yv[i] = yy_v;
        crv[i] = rv[i] - yy_v;
        cbv[i] = bv_pl[i] - yy_v;
    }

    // 4. Local homogeneity voting in 3x3 window
    let stride = width * 3;
    for (local_y, y) in (y0..y1).enumerate() {
        let by = y - a;
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let out_row = &mut dst_band[local_y * stride..(local_y + 1) * stride];

        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_avx2 && width >= 10 {
            {
                let x = 0usize;
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let c = by * width + x;
                let nbs = [
                    ym1 * width + xm1, ym1 * width + x, ym1 * width + xp1,
                    by * width + xm1,                    by * width + xp1,
                    yp1 * width + xm1, yp1 * width + x, yp1 * width + xp1,
                ];
                let (mut max_lh, mut max_ch, mut max_lv, mut max_cv) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &nb in &nbs {
                    max_lh = max_lh.max((yh[c] - yh[nb]).abs());
                    max_ch = max_ch.max((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs());
                    max_lv = max_lv.max((yv[c] - yv[nb]).abs());
                    max_cv = max_cv.max((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs());
                }
                let eps_l = max_lh.min(max_lv) + 1e-3;
                let eps_c = max_ch.min(max_cv) + 1e-3;
                let (mut score_h, mut score_v) = (0i32, 0i32);
                for &nb in &nbs {
                    if (yh[c] - yh[nb]).abs() <= eps_l && ((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs()) <= eps_c { score_h += 1; }
                    if (yv[c] - yv[nb]).abs() <= eps_l && ((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs()) <= eps_c { score_v += 1; }
                }
                let (rf, gf, bf) = if score_h > score_v { (rh[c], gh[c], bh_pl[c]) }
                    else if score_v > score_h { (rv[c], gv[c], bv_pl[c]) }
                    else { (0.5 * (rh[c] + rv[c]), 0.5 * (gh[c] + gv[c]), 0.5 * (bh_pl[c] + bv_pl[c])) };
                out_row[0] = T::from_u32(clamp_i32((rf + 0.5) as i32, max_val) as u32);
                out_row[1] = T::from_u32(clamp_i32((gf + 0.5) as i32, max_val) as u32);
                out_row[2] = T::from_u32(clamp_i32((bf + 0.5) as i32, max_val) as u32);
            }
            x_tail = unsafe {
                ahd_vote_row_avx2(
                    &yh, &crh, &cbh, &yv, &crv, &cbv,
                    &rh, &gh, &bh_pl, &rv, &gv, &bv_pl,
                    ym1, by, yp1, width, max_val, out_row,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 6 {
            {
                let x = 0usize;
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let c = by * width + x;
                let nbs = [
                    ym1 * width + xm1, ym1 * width + x, ym1 * width + xp1,
                    by * width + xm1,                    by * width + xp1,
                    yp1 * width + xm1, yp1 * width + x, yp1 * width + xp1,
                ];
                let (mut max_lh, mut max_ch, mut max_lv, mut max_cv) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &nb in &nbs {
                    max_lh = max_lh.max((yh[c] - yh[nb]).abs());
                    max_ch = max_ch.max((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs());
                    max_lv = max_lv.max((yv[c] - yv[nb]).abs());
                    max_cv = max_cv.max((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs());
                }
                let eps_l = max_lh.min(max_lv) + 1e-3;
                let eps_c = max_ch.min(max_cv) + 1e-3;
                let (mut score_h, mut score_v) = (0i32, 0i32);
                for &nb in &nbs {
                    if (yh[c] - yh[nb]).abs() <= eps_l && ((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs()) <= eps_c { score_h += 1; }
                    if (yv[c] - yv[nb]).abs() <= eps_l && ((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs()) <= eps_c { score_v += 1; }
                }
                let (rf, gf, bf) = if score_h > score_v { (rh[c], gh[c], bh_pl[c]) }
                    else if score_v > score_h { (rv[c], gv[c], bv_pl[c]) }
                    else { (0.5 * (rh[c] + rv[c]), 0.5 * (gh[c] + gv[c]), 0.5 * (bh_pl[c] + bv_pl[c])) };
                out_row[0] = T::from_u32(clamp_i32((rf + 0.5) as i32, max_val) as u32);
                out_row[1] = T::from_u32(clamp_i32((gf + 0.5) as i32, max_val) as u32);
                out_row[2] = T::from_u32(clamp_i32((bf + 0.5) as i32, max_val) as u32);
            }
            x_tail = unsafe {
                ahd_vote_row_neon(
                    &yh, &crh, &cbh, &yv, &crv, &cbv,
                    &rh, &gh, &bh_pl, &rv, &gv, &bv_pl,
                    ym1, by, yp1, width, max_val, out_row,
                )
            };
        }

        for x in x_tail..width {
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);
            let c = by * width + x;

            let nbs = [
                ym1 * width + xm1, ym1 * width + x, ym1 * width + xp1,
                by * width + xm1,                    by * width + xp1,
                yp1 * width + xm1, yp1 * width + x, yp1 * width + xp1,
            ];

            let mut max_lh = 0.0f32;
            let mut max_ch = 0.0f32;
            let mut max_lv = 0.0f32;
            let mut max_cv = 0.0f32;
            for &nb in &nbs {
                max_lh = max_lh.max((yh[c] - yh[nb]).abs());
                max_ch = max_ch.max((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs());
                max_lv = max_lv.max((yv[c] - yv[nb]).abs());
                max_cv = max_cv.max((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs());
            }
            let eps_l = max_lh.min(max_lv) + 1e-3;
            let eps_c = max_ch.min(max_cv) + 1e-3;

            let mut score_h = 0i32;
            let mut score_v = 0i32;
            for &nb in &nbs {
                if (yh[c] - yh[nb]).abs() <= eps_l && ((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs()) <= eps_c {
                    score_h += 1;
                }
                if (yv[c] - yv[nb]).abs() <= eps_l && ((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs()) <= eps_c {
                    score_v += 1;
                }
            }

            let (rf, gf, bf) = if score_h > score_v {
                (rh[c], gh[c], bh_pl[c])
            } else if score_v > score_h {
                (rv[c], gv[c], bv_pl[c])
            } else {
                (0.5 * (rh[c] + rv[c]), 0.5 * (gh[c] + gv[c]), 0.5 * (bh_pl[c] + bv_pl[c]))
            };

            let o = x * 3;
            out_row[o] = T::from_u32(clamp_i32((rf + 0.5) as i32, max_val) as u32);
            out_row[o + 1] = T::from_u32(clamp_i32((gf + 0.5) as i32, max_val) as u32);
            out_row[o + 2] = T::from_u32(clamp_i32((bf + 0.5) as i32, max_val) as u32);
        }
    }
}

fn run_banded<T: Sample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
    mode: usize,
) {
    let stride = width * 3;
    let pixels = width * height;
    let band_fn = if mode == 0 { rcd_band::<T> } else { ahd_band::<T> };
    #[cfg(not(target_os = "android"))]
    {
        if height >= 128 && pixels >= 131_072 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(height);
            if threads > 1 {
                let rows_per = height.div_ceil(threads).max(BAND_ROWS.min(height));
                let band_elems = rows_per * stride;
                std::thread::scope(|scope| {
                    for (b_idx, chunk) in dst.chunks_mut(band_elems).enumerate() {
                        let y0 = b_idx * rows_per;
                        let y1 = (y0 + chunk.len() / stride).min(height);
                        scope.spawn(move || band_fn(src, chunk, y0, y1, width, height, colors, max_val));
                    }
                });
                return;
            }
        }
    }
    band_fn(src, dst, 0, height, width, height, colors, max_val);
}

fn demosaic_hq_abi(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
    mode: usize,
) -> i32 {
    let Some(colors) = bayer_colors(pattern) else {
        return -1;
    };
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if pixels == 0 || src.is_null() || dst.is_null() {
        return -1;
    }
    unsafe {
        match sample_bytes {
            1 if samples <= isize::MAX as usize => {
                run_banded(
                    slice::from_raw_parts(src, pixels),
                    slice::from_raw_parts_mut(dst, samples),
                    width,
                    height,
                    colors,
                    255,
                    mode,
                );
                0
            }
            2 if samples <= isize::MAX as usize / size_of::<u16>()
                && src.cast::<u16>().is_aligned()
                && dst.cast::<u16>().is_aligned() =>
            {
                run_banded(
                    slice::from_raw_parts(src.cast::<u16>(), pixels),
                    slice::from_raw_parts_mut(dst.cast::<u16>(), samples),
                    width,
                    height,
                    colors,
                    65535,
                    mode,
                );
                0
            }
            _ => -1,
        }
    }
}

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

/// Demosaic Bayer8 or Bayer16 with Adaptive Homogeneity-Directed (AHD) interpolation.
///
/// # Safety
/// `src` must be valid for `width * height` samples and `dst` for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_ahd_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    demosaic_hq_abi(src, dst, width, height, pattern, sample_bytes, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcd_and_ahd_preserve_uniform_colors_u8_u16() {
        let w = 16usize;
        let h = 16usize;
        for pat in 0..4usize {
            let colors = bayer_colors(pat).unwrap();
            let mut bayer8 = vec![0u8; w * h];
            let mut bayer16 = vec![0u16; w * h];
            let vals = [180u16, 110u16, 55u16];
            let vals16 = [18000u16, 11000u16, 5500u16];
            for y in 0..h {
                for x in 0..w {
                    let c = colors[(y % 2) * 2 + (x % 2)];
                    bayer8[y * w + x] = vals[c] as u8;
                    bayer16[y * w + x] = vals16[c];
                }
            }
            for func in [mars_isp_demosaic_rcd_v1, mars_isp_demosaic_ahd_v1] {
                let mut rgb8 = vec![0u8; w * h * 3];
                let mut rgb16 = vec![0u16; w * h * 3];
                unsafe {
                    assert_eq!(func(bayer8.as_ptr(), rgb8.as_mut_ptr(), w, h, pat, 1), 0);
                    assert_eq!(func(bayer16.as_ptr().cast::<u8>(), rgb16.as_mut_ptr().cast::<u8>(), w, h, pat, 2), 0);
                }
                for px in rgb8.chunks_exact(3) {
                    assert_eq!(px, [180, 110, 55]);
                }
                for px in rgb16.chunks_exact(3) {
                    assert_eq!(px, [18000, 11000, 5500]);
                }
            }
        }
    }
}
