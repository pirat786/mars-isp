#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn sobel_row_avx2(
    rt: &[f32],
    rm: &[f32],
    rb: &[f32],
    e_row: &mut [f32],
    bw: usize,
    contrast_lo: f32,
    inv_gain: f32,
    inv_span: f32,
) -> (usize, bool) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let lo = _mm256_set1_ps(contrast_lo);
    let ig = _mm256_set1_ps(inv_gain);
    let is = _mm256_set1_ps(inv_span);
    let thr = contrast_lo / inv_gain;
    let thr2_v = _mm256_set1_ps(thr * thr);
    let mut any_v = zero;
    let mut x = 1usize;
    while x + 8 < bw {
        unsafe {
            let rt_m = _mm256_loadu_ps(rt.as_ptr().add(x - 1));
            let rt_0 = _mm256_loadu_ps(rt.as_ptr().add(x));
            let rt_p = _mm256_loadu_ps(rt.as_ptr().add(x + 1));
            let rm_m = _mm256_loadu_ps(rm.as_ptr().add(x - 1));
            let rm_p = _mm256_loadu_ps(rm.as_ptr().add(x + 1));
            let rb_m = _mm256_loadu_ps(rb.as_ptr().add(x - 1));
            let rb_0 = _mm256_loadu_ps(rb.as_ptr().add(x));
            let rb_p = _mm256_loadu_ps(rb.as_ptr().add(x + 1));

            let gx = _mm256_sub_ps(
                _mm256_add_ps(_mm256_add_ps(rt_p, rb_p), _mm256_mul_ps(two, rm_p)),
                _mm256_add_ps(_mm256_add_ps(rt_m, rb_m), _mm256_mul_ps(two, rm_m)),
            );
            let gy = _mm256_sub_ps(
                _mm256_add_ps(_mm256_add_ps(rb_m, rb_p), _mm256_mul_ps(two, rb_0)),
                _mm256_add_ps(_mm256_add_ps(rt_m, rt_p), _mm256_mul_ps(two, rt_0)),
            );
            let g2 = _mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy));
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(g2, thr2_v)) == 0 {
                _mm256_storeu_ps(e_row.as_mut_ptr().add(x), zero);
            } else {
                let mag = _mm256_sqrt_ps(g2);
                let e = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(mag, ig), lo), is);
                let ec = _mm256_min_ps(_mm256_max_ps(e, zero), one);
                any_v = _mm256_max_ps(any_v, ec);
                _mm256_storeu_ps(e_row.as_mut_ptr().add(x), ec);
            }
        }
        x += 8;
    }
    let any = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(any_v, zero)) != 0;
    (x, any)
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn sobel_row_neon(
    rt: &[f32],
    rm: &[f32],
    rb: &[f32],
    e_row: &mut [f32],
    bw: usize,
    contrast_lo: f32,
    inv_gain: f32,
    inv_span: f32,
) -> (usize, bool) {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let one = unsafe { vdupq_n_f32(1.0) };
    let two = unsafe { vdupq_n_f32(2.0) };
    let lo = unsafe { vdupq_n_f32(contrast_lo) };
    let ig = unsafe { vdupq_n_f32(inv_gain) };
    let is = unsafe { vdupq_n_f32(inv_span) };
    let mut any_v = zero;
    let mut x = 1usize;
    while x + 4 <= bw - 1 {
        unsafe {
            let rt_m = vld1q_f32(rt.as_ptr().add(x - 1));
            let rt_0 = vld1q_f32(rt.as_ptr().add(x));
            let rt_p = vld1q_f32(rt.as_ptr().add(x + 1));
            let rm_m = vld1q_f32(rm.as_ptr().add(x - 1));
            let rm_p = vld1q_f32(rm.as_ptr().add(x + 1));
            let rb_m = vld1q_f32(rb.as_ptr().add(x - 1));
            let rb_0 = vld1q_f32(rb.as_ptr().add(x));
            let rb_p = vld1q_f32(rb.as_ptr().add(x + 1));

            let gx = vsubq_f32(
                vaddq_f32(vaddq_f32(rt_p, rb_p), vmulq_f32(two, rm_p)),
                vaddq_f32(vaddq_f32(rt_m, rb_m), vmulq_f32(two, rm_m)),
            );
            let gy = vsubq_f32(
                vaddq_f32(vaddq_f32(rb_m, rb_p), vmulq_f32(two, rb_0)),
                vaddq_f32(vaddq_f32(rt_m, rt_p), vmulq_f32(two, rt_0)),
            );
            let mag = vsqrtq_f32(vaddq_f32(vmulq_f32(gx, gx), vmulq_f32(gy, gy)));
            let e = vmulq_f32(vsubq_f32(vmulq_f32(mag, ig), lo), is);
            let ec = vminq_f32(vmaxq_f32(e, zero), one);
            any_v = vmaxq_f32(any_v, ec);
            vst1q_f32(e_row.as_mut_ptr().add(x), ec);
        }
        x += 4;
    }
    let any = unsafe { vmaxvq_f32(any_v) } > 0.0;
    (x, any)
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn defringe_hmax35_row_avx2(er: &[f32], h3: &mut [f32], h5: &mut [f32], bw: usize) -> usize {
    use core::arch::x86_64::*;
    let mut x = 2usize;
    while x + 8 <= bw - 2 {
        unsafe {
            let ptr = er.as_ptr().add(x);
            let vm2 = _mm256_loadu_ps(ptr.sub(2));
            let vm1 = _mm256_loadu_ps(ptr.sub(1));
            let v0 = _mm256_loadu_ps(ptr);
            let vp1 = _mm256_loadu_ps(ptr.add(1));
            let vp2 = _mm256_loadu_ps(ptr.add(2));
            let m3 = _mm256_max_ps(_mm256_max_ps(vm1, v0), vp1);
            let m5 = _mm256_max_ps(_mm256_max_ps(m3, vm2), vp2);
            _mm256_storeu_ps(h3.as_mut_ptr().add(x), m3);
            _mm256_storeu_ps(h5.as_mut_ptr().add(x), m5);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn defringe_hmax35_row_neon(er: &[f32], h3: &mut [f32], h5: &mut [f32], bw: usize) -> usize {
    use core::arch::aarch64::*;
    let mut x = 2usize;
    while x + 4 <= bw - 2 {
        unsafe {
            let ptr = er.as_ptr().add(x);
            let vm2 = vld1q_f32(ptr.sub(2));
            let vm1 = vld1q_f32(ptr.sub(1));
            let v0 = vld1q_f32(ptr);
            let vp1 = vld1q_f32(ptr.add(1));
            let vp2 = vld1q_f32(ptr.add(2));
            let m3 = vmaxq_f32(vmaxq_f32(vm1, v0), vp1);
            let m5 = vmaxq_f32(vmaxq_f32(m3, vm2), vp2);
            vst1q_f32(h3.as_mut_ptr().add(x), m3);
            vst1q_f32(h5.as_mut_ptr().add(x), m5);
        }
        x += 4;
    }
    x
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn defringe_vmax5_row_avx2(
    r_m2: &[f32],
    r_m1: &[f32],
    r_0: &[f32],
    r_p1: &[f32],
    r_p2: &[f32],
    d_row: &mut [f32],
    bw: usize,
) -> usize {
    use core::arch::x86_64::*;
    let mut x = 0usize;
    while x + 8 <= bw {
        unsafe {
            let m0 = _mm256_max_ps(
                _mm256_loadu_ps(r_m2.as_ptr().add(x)),
                _mm256_loadu_ps(r_m1.as_ptr().add(x)),
            );
            let m1 = _mm256_max_ps(
                _mm256_loadu_ps(r_0.as_ptr().add(x)),
                _mm256_loadu_ps(r_p1.as_ptr().add(x)),
            );
            let d = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_loadu_ps(r_p2.as_ptr().add(x)));
            _mm256_storeu_ps(d_row.as_mut_ptr().add(x), d);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn defringe_vmax5_row_neon(
    r_m2: &[f32],
    r_m1: &[f32],
    r_0: &[f32],
    r_p1: &[f32],
    r_p2: &[f32],
    d_row: &mut [f32],
    bw: usize,
) -> usize {
    use core::arch::aarch64::*;
    let mut x = 0usize;
    while x + 4 <= bw {
        unsafe {
            let m0 = vmaxq_f32(vld1q_f32(r_m2.as_ptr().add(x)), vld1q_f32(r_m1.as_ptr().add(x)));
            let m1 = vmaxq_f32(vld1q_f32(r_0.as_ptr().add(x)), vld1q_f32(r_p1.as_ptr().add(x)));
            let d = vmaxq_f32(vmaxq_f32(m0, m1), vld1q_f32(r_p2.as_ptr().add(x)));
            vst1q_f32(d_row.as_mut_ptr().add(x), d);
        }
        x += 4;
    }
    x
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn defringe_gauss_h9_row_avx2(s_row: &[f32], t_row: &mut [f32], k: &[f32; 9], bw: usize) -> usize {
    use core::arch::x86_64::*;
    let k0 = _mm256_set1_ps(k[0]);
    let k1 = _mm256_set1_ps(k[1]);
    let k2 = _mm256_set1_ps(k[2]);
    let k3 = _mm256_set1_ps(k[3]);
    let k4 = _mm256_set1_ps(k[4]);
    let mut x = 4usize;
    while x + 8 <= bw - 4 {
        unsafe {
            let p = s_row.as_ptr().add(x);
            let s0 = _mm256_add_ps(_mm256_loadu_ps(p.sub(4)), _mm256_loadu_ps(p.add(4)));
            let s1 = _mm256_add_ps(_mm256_loadu_ps(p.sub(3)), _mm256_loadu_ps(p.add(3)));
            let s2 = _mm256_add_ps(_mm256_loadu_ps(p.sub(2)), _mm256_loadu_ps(p.add(2)));
            let s3 = _mm256_add_ps(_mm256_loadu_ps(p.sub(1)), _mm256_loadu_ps(p.add(1)));
            let s4 = _mm256_loadu_ps(p);
            let mut acc = _mm256_mul_ps(s4, k4);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(s3, k3));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(s2, k2));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(s1, k1));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(s0, k0));
            _mm256_storeu_ps(t_row.as_mut_ptr().add(x), acc);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn defringe_gauss_h9_row_neon(s_row: &[f32], t_row: &mut [f32], k: &[f32; 9], bw: usize) -> usize {
    use core::arch::aarch64::*;
    let (k0, k1, k2, k3, k4) = unsafe {
        (
            vdupq_n_f32(k[0]),
            vdupq_n_f32(k[1]),
            vdupq_n_f32(k[2]),
            vdupq_n_f32(k[3]),
            vdupq_n_f32(k[4]),
        )
    };
    let mut x = 4usize;
    while x + 4 <= bw - 4 {
        unsafe {
            let p = s_row.as_ptr().add(x);
            let s0 = vaddq_f32(vld1q_f32(p.sub(4)), vld1q_f32(p.add(4)));
            let s1 = vaddq_f32(vld1q_f32(p.sub(3)), vld1q_f32(p.add(3)));
            let s2 = vaddq_f32(vld1q_f32(p.sub(2)), vld1q_f32(p.add(2)));
            let s3 = vaddq_f32(vld1q_f32(p.sub(1)), vld1q_f32(p.add(1)));
            let s4 = vld1q_f32(p);
            let mut acc = vmulq_f32(s4, k4);
            acc = vfmaq_f32(acc, s3, k3);
            acc = vfmaq_f32(acc, s2, k2);
            acc = vfmaq_f32(acc, s1, k1);
            acc = vfmaq_f32(acc, s0, k0);
            vst1q_f32(t_row.as_mut_ptr().add(x), acc);
        }
        x += 4;
    }
    x
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn defringe_hmax9_row_avx2(l_row: &[f32], h_row: &mut [f32], bw: usize) -> usize {
    use core::arch::x86_64::*;
    let mut x = 4usize;
    while x + 8 <= bw - 4 {
        unsafe {
            let p = l_row.as_ptr().add(x);
            let m0 = _mm256_max_ps(_mm256_loadu_ps(p.sub(4)), _mm256_loadu_ps(p.sub(3)));
            let m1 = _mm256_max_ps(_mm256_loadu_ps(p.sub(2)), _mm256_loadu_ps(p.sub(1)));
            let m2 = _mm256_max_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(1)));
            let m3 = _mm256_max_ps(_mm256_loadu_ps(p.add(2)), _mm256_loadu_ps(p.add(3)));
            let m01 = _mm256_max_ps(m0, m1);
            let m23 = _mm256_max_ps(m2, m3);
            let mx = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_loadu_ps(p.add(4)));
            _mm256_storeu_ps(h_row.as_mut_ptr().add(x), mx);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn defringe_hmax9_row_neon(l_row: &[f32], h_row: &mut [f32], bw: usize) -> usize {
    use core::arch::aarch64::*;
    let mut x = 4usize;
    while x + 4 <= bw - 4 {
        unsafe {
            let p = l_row.as_ptr().add(x);
            let m0 = vmaxq_f32(vld1q_f32(p.sub(4)), vld1q_f32(p.sub(3)));
            let m1 = vmaxq_f32(vld1q_f32(p.sub(2)), vld1q_f32(p.sub(1)));
            let m2 = vmaxq_f32(vld1q_f32(p), vld1q_f32(p.add(1)));
            let m3 = vmaxq_f32(vld1q_f32(p.add(2)), vld1q_f32(p.add(3)));
            let m01 = vmaxq_f32(m0, m1);
            let m23 = vmaxq_f32(m2, m3);
            let mx = vmaxq_f32(vmaxq_f32(m01, m23), vld1q_f32(p.add(4)));
            vst1q_f32(h_row.as_mut_ptr().add(x), mx);
        }
        x += 4;
    }
    x
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn defringe_shift_row_avx2(
    m_row: &[f32],
    t: [&[f32]; 9],
    l: [&[f32]; 9],
    k: &[f32; 9],
    s_row: &mut [f32],
    bw: usize,
    inv_top: f32,
    bright_lo: f32,
    inv_bright_span: f32,
    limit: f32,
    inv_limit: f32,
    scale_k: f32,
) -> usize {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let inv_top_v = _mm256_set1_ps(inv_top);
    let blo_v = _mm256_set1_ps(bright_lo);
    let ibs_v = _mm256_set1_ps(inv_bright_span);
    let two_lim_v = _mm256_set1_ps(2.0 * limit);
    let ilim_v = _mm256_set1_ps(inv_limit);
    let sk_v = _mm256_set1_ps(scale_k);
    let kv = [
        _mm256_set1_ps(k[0]), _mm256_set1_ps(k[1]), _mm256_set1_ps(k[2]),
        _mm256_set1_ps(k[3]), _mm256_set1_ps(k[4]), _mm256_set1_ps(k[5]),
        _mm256_set1_ps(k[6]), _mm256_set1_ps(k[7]), _mm256_set1_ps(k[8]),
    ];
    let mut x = 0usize;
    while x + 8 <= bw {
        unsafe {
            let m = _mm256_loadu_ps(m_row.as_ptr().add(x));
            let m_pos = _mm256_max_ps(m, zero);
            let mut blur_e = _mm256_mul_ps(_mm256_loadu_ps(t[0].as_ptr().add(x)), kv[0]);
            let mut mx_lum = _mm256_loadu_ps(l[0].as_ptr().add(x));
            for i in 1..9 {
                blur_e = _mm256_add_ps(blur_e, _mm256_mul_ps(_mm256_loadu_ps(t[i].as_ptr().add(x)), kv[i]));
                mx_lum = _mm256_max_ps(mx_lum, _mm256_loadu_ps(l[i].as_ptr().add(x)));
            }
            let near_b = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(mx_lum, inv_top_v), blo_v), ibs_v), zero), one);
            let weak = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(two_lim_v, m_pos), ilim_v), zero), one);
            let sh = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(sk_v, blur_e), _mm256_mul_ps(near_b, weak)), m_pos);
            _mm256_storeu_ps(s_row.as_mut_ptr().add(x), sh);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn defringe_shift_row_neon(
    m_row: &[f32],
    t: [&[f32]; 9],
    l: [&[f32]; 9],
    k: &[f32; 9],
    s_row: &mut [f32],
    bw: usize,
    inv_top: f32,
    bright_lo: f32,
    inv_bright_span: f32,
    limit: f32,
    inv_limit: f32,
    scale_k: f32,
) -> usize {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let one = unsafe { vdupq_n_f32(1.0) };
    let inv_top_v = unsafe { vdupq_n_f32(inv_top) };
    let blo_v = unsafe { vdupq_n_f32(bright_lo) };
    let ibs_v = unsafe { vdupq_n_f32(inv_bright_span) };
    let two_lim_v = unsafe { vdupq_n_f32(2.0 * limit) };
    let ilim_v = unsafe { vdupq_n_f32(inv_limit) };
    let sk_v = unsafe { vdupq_n_f32(scale_k) };
    let kv = unsafe {
        [
            vdupq_n_f32(k[0]), vdupq_n_f32(k[1]), vdupq_n_f32(k[2]),
            vdupq_n_f32(k[3]), vdupq_n_f32(k[4]), vdupq_n_f32(k[5]),
            vdupq_n_f32(k[6]), vdupq_n_f32(k[7]), vdupq_n_f32(k[8]),
        ]
    };
    let mut x = 0usize;
    while x + 4 <= bw {
        unsafe {
            let m = vld1q_f32(m_row.as_ptr().add(x));
            let m_pos = vmaxq_f32(m, zero);
            let mut blur_e = vmulq_f32(vld1q_f32(t[0].as_ptr().add(x)), kv[0]);
            let mut mx_lum = vld1q_f32(l[0].as_ptr().add(x));
            for i in 1..9 {
                blur_e = vfmaq_f32(blur_e, vld1q_f32(t[i].as_ptr().add(x)), kv[i]);
                mx_lum = vmaxq_f32(mx_lum, vld1q_f32(l[i].as_ptr().add(x)));
            }
            let near_b = vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vmulq_f32(mx_lum, inv_top_v), blo_v), ibs_v), zero), one);
            let weak = vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(two_lim_v, m_pos), ilim_v), zero), one);
            let sh = vmulq_f32(vmulq_f32(vmulq_f32(sk_v, blur_e), vmulq_f32(near_b, weak)), m_pos);
            vst1q_f32(s_row.as_mut_ptr().add(x), sh);
        }
        x += 4;
    }
    x
}


#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn defringe_u8_lum_neon(src: &[u8], lum: &mut [f32], m_buf: &mut [f32]) -> (usize, f32, bool) {
    use core::arch::aarch64::*;
    let n_px = lum.len();
    unsafe {
        let kr = vdupq_n_f32(crate::LUMA_R);
        let kg = vdupq_n_f32(crate::LUMA_G);
        let kb = vdupq_n_f32(crate::LUMA_B);
        let half = vdupq_n_f32(0.5);
        let zero = vdupq_n_f32(0.0);
        let mut vmax = zero;
        let mut has_mag_v = vdupq_n_u32(0);
        let mut i = 0usize;
        while i + 8 <= n_px {
            let px = vld3_u8(src.as_ptr().add(i * 3));
            let r16 = vmovl_u8(px.0);
            let g16 = vmovl_u8(px.1);
            let b16 = vmovl_u8(px.2);

            let r_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16)));
            let g_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16)));
            let b_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16)));
            let l_lo = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r_lo), kg, g_lo), kb, b_lo);
            let m_lo = vsubq_f32(vmulq_f32(vaddq_f32(r_lo, b_lo), half), g_lo);
            vst1q_f32(lum.as_mut_ptr().add(i), l_lo);
            vst1q_f32(m_buf.as_mut_ptr().add(i), m_lo);
            vmax = vmaxq_f32(vmax, l_lo);
            has_mag_v = vorrq_u32(has_mag_v, vcgtq_f32(m_lo, zero));

            let r_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16)));
            let g_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
            let b_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16)));
            let l_hi = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r_hi), kg, g_hi), kb, b_hi);
            let m_hi = vsubq_f32(vmulq_f32(vaddq_f32(r_hi, b_hi), half), g_hi);
            vst1q_f32(lum.as_mut_ptr().add(i + 4), l_hi);
            vst1q_f32(m_buf.as_mut_ptr().add(i + 4), m_hi);
            vmax = vmaxq_f32(vmax, l_hi);
            has_mag_v = vorrq_u32(has_mag_v, vcgtq_f32(m_hi, zero));

            i += 8;
        }
        (i, vmaxvq_f32(vmax), vmaxvq_u32(has_mag_v) != 0)
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn defringe_u8_lum_avx2(
    src: &[u8],
    lum: &mut [f32],
    m_buf: &mut [f32],
) -> (usize, f32, bool) {
    use core::arch::x86_64::*;
    let n_px = lum.len().min(m_buf.len()).min(src.len() / 3);
    let kr = _mm256_set1_ps(crate::LUMA_R);
    let kg = _mm256_set1_ps(crate::LUMA_G);
    let kb = _mm256_set1_ps(crate::LUMA_B);
    let half = _mm256_set1_ps(0.5);
    let zero = _mm256_setzero_ps();
    let r_mask = _mm256_setr_epi8(
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
    );
    let g_mask = _mm256_setr_epi8(
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
    );
    let b_mask = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
    );
    let mut vmax = zero;
    let mut has_mag_v = zero;
    let mut i = 0usize;
    while i + 10 <= n_px {
        unsafe {
            let sp = src.as_ptr().add(i * 3);
            let v0 = _mm_loadu_si128(sp.cast());
            let v1 = _mm_loadu_si128(sp.add(12).cast());
            let v = _mm256_set_m128i(v1, v0);
            let r = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, r_mask));
            let g = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, g_mask));
            let b = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, b_mask));

            let l_v = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(kr, r), _mm256_mul_ps(kg, g)), _mm256_mul_ps(kb, b));
            let m_v = _mm256_sub_ps(_mm256_mul_ps(_mm256_add_ps(r, b), half), g);
            _mm256_storeu_ps(lum.as_mut_ptr().add(i), l_v);
            _mm256_storeu_ps(m_buf.as_mut_ptr().add(i), m_v);
            vmax = _mm256_max_ps(vmax, l_v);
            has_mag_v = _mm256_or_ps(has_mag_v, _mm256_cmp_ps::<_CMP_GT_OQ>(m_v, zero));
        }
        i += 8;
    }
    let mut max_arr = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(max_arr.as_mut_ptr(), vmax) };
    let max_lum = max_arr.into_iter().fold(0.0f32, f32::max);
    let has_mag = _mm256_movemask_ps(has_mag_v) != 0;
    (i, max_lum, has_mag)
}

