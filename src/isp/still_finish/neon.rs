use super::FinishOutput;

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
                    let r2 = vfmaq_f32(dy2_v, dx, dx);
                    let r2_safe = vmaxq_f32(r2, vdupq_n_f32(1e-30));
                    let mut inv = vrsqrteq_f32(r2_safe);
                    inv = vmulq_f32(inv, vrsqrtsq_f32(vmulq_f32(r2_safe, inv), inv));
                    let d = vbslq_f32(vcgtq_f32(r2, zero), vmulq_f32(r2, inv), zero);
                    let over = vmaxq_f32(vsubq_f32(d, start_v), zero);
                    let denom = vfmaq_f32(one, over, inv_slope_v);
                    let mut sg = vrecpeq_f32(denom);
                    sg = vmulq_f32(sg, vrecpsq_f32(denom, sg));
                    sg = vmulq_f32(sg, vrecpsq_f32(denom, sg));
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
                    let mut c0 = vfmaq_f32(vfmaq_f32(vmulq_f32(m00, r), m01, g), m02, b);
                    let c1 = vfmaq_f32(vfmaq_f32(vmulq_f32(m10, r), m11, g), m12, b);
                    let mut c2 = vfmaq_f32(vfmaq_f32(vmulq_f32(m20, r), m21, g), m22, b);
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

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_still_v3_row_neon<L: FinishOutput>(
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

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_still_u16_row_neon<L: FinishOutput>(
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
