//! Post-processing filters: purple-fringe suppression and chroma denoising.
use core::mem::size_of;
use core::slice;

const DEFRINGE_CONTRAST_LO: f32 = 0.12;
const DEFRINGE_CONTRAST_HI: f32 = 0.30;
const DEFRINGE_BRIGHT_LO: f32 = 0.35;
const DEFRINGE_BRIGHT_SPAN: f32 = 0.20;
const DEFRINGE_SOBEL_GAIN: f32 = 4.0;
const DEFRINGE_BAND_ROWS: usize = 256;
const DEFRINGE_LUMA_SHIFT: f32 = 0.704;
const DEFRINGE_MAX_FRAC: f32 = 0.12;

#[inline(always)]
fn clamp_idx(i: isize, len: usize) -> usize {
    if i <= 0 {
        0
    } else if i as usize >= len {
        len - 1
    } else {
        i as usize
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn sobel_row_avx2(
    rt: &[f32],
    rm: &[f32],
    rb: &[f32],
    e_row: &mut [f32],
    bw: usize,
    inv_gain: f32,
    inv_span: f32,
) -> (usize, bool) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let lo = _mm256_set1_ps(DEFRINGE_CONTRAST_LO);
    let ig = _mm256_set1_ps(inv_gain);
    let is = _mm256_set1_ps(inv_span);
    let mut any_v = zero;
    let mut x = 1usize;
    while x + 8 <= bw - 1 {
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
            let mag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(gx, gx), _mm256_mul_ps(gy, gy)));
            let e = _mm256_mul_ps(_mm256_sub_ps(_mm256_mul_ps(mag, ig), lo), is);
            let ec = _mm256_min_ps(_mm256_max_ps(e, zero), one);
            any_v = _mm256_max_ps(any_v, ec);
            _mm256_storeu_ps(e_row.as_mut_ptr().add(x), ec);
        }
        x += 8;
    }
    let any = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(any_v, zero)) != 0;
    (x, any)
}

#[cfg(target_arch = "aarch64")]
unsafe fn sobel_row_neon(
    rt: &[f32],
    rm: &[f32],
    rb: &[f32],
    e_row: &mut [f32],
    bw: usize,
    inv_gain: f32,
    inv_span: f32,
) -> (usize, bool) {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let one = unsafe { vdupq_n_f32(1.0) };
    let two = unsafe { vdupq_n_f32(2.0) };
    let lo = unsafe { vdupq_n_f32(DEFRINGE_CONTRAST_LO) };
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
unsafe fn defringe_hmax35_row_avx2(er: &[f32], h3: &mut [f32], h5: &mut [f32], bw: usize) -> usize {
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
unsafe fn defringe_hmax35_row_neon(er: &[f32], h3: &mut [f32], h5: &mut [f32], bw: usize) -> usize {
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
unsafe fn defringe_vmax5_row_avx2(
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
unsafe fn defringe_vmax5_row_neon(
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
unsafe fn defringe_gauss_h9_row_avx2(s_row: &[f32], t_row: &mut [f32], k: &[f32; 9], bw: usize) -> usize {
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
unsafe fn defringe_gauss_h9_row_neon(s_row: &[f32], t_row: &mut [f32], k: &[f32; 9], bw: usize) -> usize {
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
unsafe fn defringe_hmax9_row_avx2(l_row: &[f32], h_row: &mut [f32], bw: usize) -> usize {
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
unsafe fn defringe_hmax9_row_neon(l_row: &[f32], h_row: &mut [f32], bw: usize) -> usize {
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
unsafe fn defringe_shift_row_avx2(
    m_row: &[f32],
    t: [&[f32]; 9],
    l: [&[f32]; 9],
    k: &[f32; 9],
    s_row: &mut [f32],
    bw: usize,
    inv_top: f32,
    inv_bright_span: f32,
    limit: f32,
    inv_limit: f32,
    scale_k: f32,
) -> usize {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let inv_top_v = _mm256_set1_ps(inv_top);
    let blo_v = _mm256_set1_ps(DEFRINGE_BRIGHT_LO);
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
unsafe fn defringe_shift_row_neon(
    m_row: &[f32],
    t: [&[f32]; 9],
    l: [&[f32]; 9],
    k: &[f32; 9],
    s_row: &mut [f32],
    bw: usize,
    inv_top: f32,
    inv_bright_span: f32,
    limit: f32,
    inv_limit: f32,
    scale_k: f32,
) -> usize {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let one = unsafe { vdupq_n_f32(1.0) };
    let inv_top_v = unsafe { vdupq_n_f32(inv_top) };
    let blo_v = unsafe { vdupq_n_f32(DEFRINGE_BRIGHT_LO) };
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

struct DefringeScratch {
    lum: Vec<f32>,
    m_buf: Vec<f32>,
    edge: Vec<f32>,
    hmax3: Vec<f32>,
    hmax5: Vec<f32>,
    shifts: Vec<f32>,
}

impl DefringeScratch {
    fn new(max_bh: usize, sub_rows: usize, bw: usize) -> Self {
        let n = max_bh * bw;
        Self {
            lum: vec![0.0; n],
            m_buf: vec![0.0; n],
            edge: vec![0.0; n],
            hmax3: vec![0.0; n],
            hmax5: vec![0.0; n],
            shifts: vec![0.0; sub_rows * bw],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_defringe_band(
    bw: usize,
    bh: usize,
    y0: usize,
    y1: usize,
    a: usize,
    top: f32,
    strength: f32,
    sc: &mut DefringeScratch,
) -> bool {
    let n = bh * bw;
    let lum = &sc.lum[..n];
    let m_buf = &sc.m_buf[..n];
    let mut max_lum = 0.0f32;
    let mut has_magenta = false;
    for (&l, &m) in lum.iter().zip(m_buf.iter()) {
        if l > max_lum {
            max_lum = l;
        }
        if m > 0.0 {
            has_magenta = true;
        }
    }
    if !has_magenta || max_lum < DEFRINGE_BRIGHT_LO * top {
        return false;
    }

    let edge = &mut sc.edge[..n];
    edge.fill(0.0);
    let inv_gain = 1.0 / (DEFRINGE_SOBEL_GAIN * top);
    let inv_span = 1.0 / (DEFRINGE_CONTRAST_HI - DEFRINGE_CONTRAST_LO);
    let mut any_edge = false;

    for y in 0..bh {
        let ym = clamp_idx(y as isize - 1, bh);
        let yp = clamp_idx(y as isize + 1, bh);
        let rt = &lum[ym * bw..(ym + 1) * bw];
        let rm = &lum[y * bw..(y + 1) * bw];
        let rb = &lum[yp * bw..(yp + 1) * bw];
        let e_row = &mut edge[y * bw..(y + 1) * bw];
        if bw > 2 {
            let mut gx = (rt[1] + 2.0 * rm[1] + rb[1]) - (rt[0] + 2.0 * rm[0] + rb[0]);
            let mut gy = (rb[0] + 2.0 * rb[0] + rb[1]) - (rt[0] + 2.0 * rt[0] + rt[1]);
            let e0 = ((gx * gx + gy * gy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
            if e0 > 0.0 {
                any_edge = true;
                e_row[0] = e0.min(1.0);
            }
            #[allow(unused_mut)]
            let mut x_tail = 1usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 10 && std::arch::is_x86_feature_detected!("avx2") {
                let (xt, any) = unsafe { sobel_row_avx2(rt, rm, rb, e_row, bw, inv_gain, inv_span) };
                x_tail = xt;
                if any {
                    any_edge = true;
                }
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 6 {
                let (xt, any) = unsafe { sobel_row_neon(rt, rm, rb, e_row, bw, inv_gain, inv_span) };
                x_tail = xt;
                if any {
                    any_edge = true;
                }
            }
            for x in x_tail..bw - 1 {
                let gxx = (rt[x + 1] + 2.0 * rm[x + 1] + rb[x + 1]) - (rt[x - 1] + 2.0 * rm[x - 1] + rb[x - 1]);
                let gyy = (rb[x - 1] + 2.0 * rb[x] + rb[x + 1]) - (rt[x - 1] + 2.0 * rt[x] + rt[x + 1]);
                let e = ((gxx * gxx + gyy * gyy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
                if e > 0.0 {
                    any_edge = true;
                    e_row[x] = e.min(1.0);
                }
            }
            let lx = bw - 1;
            gx = (rt[lx] + 2.0 * rm[lx] + rb[lx]) - (rt[lx - 1] + 2.0 * rm[lx - 1] + rb[lx - 1]);
            gy = (rb[lx - 1] + 2.0 * rb[lx] + rb[lx]) - (rt[lx - 1] + 2.0 * rt[lx] + rt[lx]);
            let el = ((gx * gx + gy * gy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
            if el > 0.0 {
                any_edge = true;
                e_row[lx] = el.min(1.0);
            }
        } else {
            for x in 0..bw {
                let xm = clamp_idx(x as isize - 1, bw);
                let xp = clamp_idx(x as isize + 1, bw);
                let gx = (rt[xp] + 2.0 * rm[xp] + rb[xp]) - (rt[xm] + 2.0 * rm[xm] + rb[xm]);
                let gy = (rb[xm] + 2.0 * rb[x] + rb[xp]) - (rt[xm] + 2.0 * rt[x] + rt[xp]);
                let e = ((gx * gx + gy * gy).sqrt() * inv_gain - DEFRINGE_CONTRAST_LO) * inv_span;
                if e > 0.0 {
                    any_edge = true;
                    e_row[x] = e.min(1.0);
                }
            }
        }
    }
    if !any_edge {
        return false;
    }

    // Separable 5x5 ellipse dilation (|dx| + |dy| <= 3)
    let hmax3 = &mut sc.hmax3[..n];
    let hmax5 = &mut sc.hmax5[..n];
    for y in 0..bh {
        let er = &edge[y * bw..(y + 1) * bw];
        let h3 = &mut hmax3[y * bw..(y + 1) * bw];
        let h5 = &mut hmax5[y * bw..(y + 1) * bw];
        if bw > 4 {
            for x in 0..2 {
                let xm2 = clamp_idx(x as isize - 2, bw);
                let xm1 = clamp_idx(x as isize - 1, bw);
                let xp1 = clamp_idx(x as isize + 1, bw);
                let xp2 = clamp_idx(x as isize + 2, bw);
                let m3 = er[xm1].max(er[x]).max(er[xp1]);
                h3[x] = m3;
                h5[x] = m3.max(er[xm2]).max(er[xp2]);
            }
            #[allow(unused_mut)]
            let mut x_tail = 2usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 12 && std::arch::is_x86_feature_detected!("avx2") {
                x_tail = unsafe { defringe_hmax35_row_avx2(er, h3, h5, bw) };
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 8 {
                x_tail = unsafe { defringe_hmax35_row_neon(er, h3, h5, bw) };
            }
            for x in x_tail..bw - 2 {
                let m3 = er[x - 1].max(er[x]).max(er[x + 1]);
                h3[x] = m3;
                h5[x] = m3.max(er[x - 2]).max(er[x + 2]);
            }
            for x in bw - 2..bw {
                let xm2 = clamp_idx(x as isize - 2, bw);
                let xm1 = clamp_idx(x as isize - 1, bw);
                let xp1 = clamp_idx(x as isize + 1, bw);
                let xp2 = clamp_idx(x as isize + 2, bw);
                let m3 = er[xm1].max(er[x]).max(er[xp1]);
                h3[x] = m3;
                h5[x] = m3.max(er[xm2]).max(er[xp2]);
            }
        } else {
            for x in 0..bw {
                let xm2 = clamp_idx(x as isize - 2, bw);
                let xm1 = clamp_idx(x as isize - 1, bw);
                let xp1 = clamp_idx(x as isize + 1, bw);
                let xp2 = clamp_idx(x as isize + 2, bw);
                let m3 = er[xm1].max(er[x]).max(er[xp1]);
                h3[x] = m3;
                h5[x] = m3.max(er[xm2]).max(er[xp2]);
            }
        }
    }
    let dil = &mut sc.edge[..n];
    for y in 0..bh {
        let ym2 = clamp_idx(y as isize - 2, bh);
        let ym1 = clamp_idx(y as isize - 1, bh);
        let yp1 = clamp_idx(y as isize + 1, bh);
        let yp2 = clamp_idx(y as isize + 2, bh);
        let r_m2 = &hmax3[ym2 * bw..(ym2 + 1) * bw];
        let r_m1 = &hmax5[ym1 * bw..(ym1 + 1) * bw];
        let r_0 = &hmax5[y * bw..(y + 1) * bw];
        let r_p1 = &hmax5[yp1 * bw..(yp1 + 1) * bw];
        let r_p2 = &hmax3[yp2 * bw..(yp2 + 1) * bw];
        let d_row = &mut dil[y * bw..(y + 1) * bw];
        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if bw >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            x_tail = unsafe { defringe_vmax5_row_avx2(r_m2, r_m1, r_0, r_p1, r_p2, d_row, bw) };
        }
        #[cfg(target_arch = "aarch64")]
        if bw >= 4 {
            x_tail = unsafe { defringe_vmax5_row_neon(r_m2, r_m1, r_0, r_p1, r_p2, d_row, bw) };
        }
        for x in x_tail..bw {
            d_row[x] = r_m2[x].max(r_m1[x]).max(r_0[x]).max(r_p1[x]).max(r_p2[x]);
        }
    }

    // Separable Gaussian blur sigma=1.5 (radius 4)
    const KERNEL: [f32; 9] = [
        0.007614, 0.036075, 0.109586, 0.213445, 0.266560, 0.213445, 0.109586, 0.036075, 0.007614,
    ];
    let tmp = &mut sc.hmax3[..n];
    for y in 0..bh {
        let s_row = &dil[y * bw..(y + 1) * bw];
        let t_row = &mut tmp[y * bw..(y + 1) * bw];
        if bw > 8 {
            for x in 0..4 {
                let mut acc = 0.0f32;
                for (k_i, &kw) in KERNEL.iter().enumerate() {
                    acc += s_row[clamp_idx(x as isize + k_i as isize - 4, bw)] * kw;
                }
                t_row[x] = acc;
            }
            #[allow(unused_mut)]
            let mut x_tail = 4usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 16 && std::arch::is_x86_feature_detected!("avx2") {
                x_tail = unsafe { defringe_gauss_h9_row_avx2(s_row, t_row, &KERNEL, bw) };
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 12 {
                x_tail = unsafe { defringe_gauss_h9_row_neon(s_row, t_row, &KERNEL, bw) };
            }
            for x in x_tail..bw - 4 {
                t_row[x] = s_row[x - 4] * KERNEL[0]
                    + s_row[x - 3] * KERNEL[1]
                    + s_row[x - 2] * KERNEL[2]
                    + s_row[x - 1] * KERNEL[3]
                    + s_row[x] * KERNEL[4]
                    + s_row[x + 1] * KERNEL[5]
                    + s_row[x + 2] * KERNEL[6]
                    + s_row[x + 3] * KERNEL[7]
                    + s_row[x + 4] * KERNEL[8];
            }
            for x in bw - 4..bw {
                let mut acc = 0.0f32;
                for (k_i, &kw) in KERNEL.iter().enumerate() {
                    acc += s_row[clamp_idx(x as isize + k_i as isize - 4, bw)] * kw;
                }
                t_row[x] = acc;
            }
        } else {
            for x in 0..bw {
                let mut acc = 0.0f32;
                for (k_i, &kw) in KERNEL.iter().enumerate() {
                    acc += s_row[clamp_idx(x as isize + k_i as isize - 4, bw)] * kw;
                }
                t_row[x] = acc;
            }
        }
    }

    // Separable 9x9 max for near_bright
    let lum_hmax = &mut sc.hmax5[..n];
    for y in 0..bh {
        let l_row = &lum[y * bw..(y + 1) * bw];
        let h_row = &mut lum_hmax[y * bw..(y + 1) * bw];
        if bw > 8 {
            for x in 0..4 {
                let mut mx = 0.0f32;
                for dx in -4..=4isize {
                    mx = mx.max(l_row[clamp_idx(x as isize + dx, bw)]);
                }
                h_row[x] = mx;
            }
            #[allow(unused_mut)]
            let mut x_tail = 4usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if bw >= 16 && std::arch::is_x86_feature_detected!("avx2") {
                x_tail = unsafe { defringe_hmax9_row_avx2(l_row, h_row, bw) };
            }
            #[cfg(target_arch = "aarch64")]
            if bw >= 12 {
                x_tail = unsafe { defringe_hmax9_row_neon(l_row, h_row, bw) };
            }
            for x in x_tail..bw - 4 {
                h_row[x] = l_row[x - 4]
                    .max(l_row[x - 3])
                    .max(l_row[x - 2])
                    .max(l_row[x - 1])
                    .max(l_row[x])
                    .max(l_row[x + 1])
                    .max(l_row[x + 2])
                    .max(l_row[x + 3])
                    .max(l_row[x + 4]);
            }
            for x in bw - 4..bw {
                let mut mx = 0.0f32;
                for dx in -4..=4isize {
                    mx = mx.max(l_row[clamp_idx(x as isize + dx, bw)]);
                }
                h_row[x] = mx;
            }
        } else {
            for x in 0..bw {
                let mut mx = 0.0f32;
                for dx in -4..=4isize {
                    mx = mx.max(l_row[clamp_idx(x as isize + dx, bw)]);
                }
                h_row[x] = mx;
            }
        }
    }

    let limit = DEFRINGE_MAX_FRAC * top;
    let inv_limit = 1.0 / limit;
    let inv_bright_span = 1.0 / DEFRINGE_BRIGHT_SPAN;
    let inv_top = 1.0 / top;
    let scale_k = strength / (1.0 + DEFRINGE_LUMA_SHIFT);

    let m_buf = &sc.m_buf[..n];
    let tmp = &sc.hmax3[..n];
    let lum_hmax = &sc.hmax5[..n];
    let out_shifts = &mut sc.shifts[..(y1 - y0) * bw];

    for (local_y, y) in (y0..y1).enumerate() {
        let by = y - a;
        let m_row = &m_buf[by * bw..(by + 1) * bw];
        let s_row = &mut out_shifts[local_y * bw..(local_y + 1) * bw];
        let ym4 = clamp_idx(by as isize - 4, bh);
        let ym3 = clamp_idx(by as isize - 3, bh);
        let ym2 = clamp_idx(by as isize - 2, bh);
        let ym1 = clamp_idx(by as isize - 1, bh);
        let yp1 = clamp_idx(by as isize + 1, bh);
        let yp2 = clamp_idx(by as isize + 2, bh);
        let yp3 = clamp_idx(by as isize + 3, bh);
        let yp4 = clamp_idx(by as isize + 4, bh);
        let t0 = &tmp[ym4 * bw..(ym4 + 1) * bw];
        let t1 = &tmp[ym3 * bw..(ym3 + 1) * bw];
        let t2 = &tmp[ym2 * bw..(ym2 + 1) * bw];
        let t3 = &tmp[ym1 * bw..(ym1 + 1) * bw];
        let t4 = &tmp[by * bw..(by + 1) * bw];
        let t5 = &tmp[yp1 * bw..(yp1 + 1) * bw];
        let t6 = &tmp[yp2 * bw..(yp2 + 1) * bw];
        let t7 = &tmp[yp3 * bw..(yp3 + 1) * bw];
        let t8 = &tmp[yp4 * bw..(yp4 + 1) * bw];
        let l0 = &lum_hmax[ym4 * bw..(ym4 + 1) * bw];
        let l1 = &lum_hmax[ym3 * bw..(ym3 + 1) * bw];
        let l2 = &lum_hmax[ym2 * bw..(ym2 + 1) * bw];
        let l3 = &lum_hmax[ym1 * bw..(ym1 + 1) * bw];
        let l4 = &lum_hmax[by * bw..(by + 1) * bw];
        let l5 = &lum_hmax[yp1 * bw..(yp1 + 1) * bw];
        let l6 = &lum_hmax[yp2 * bw..(yp2 + 1) * bw];
        let l7 = &lum_hmax[yp3 * bw..(yp3 + 1) * bw];
        let l8 = &lum_hmax[yp4 * bw..(yp4 + 1) * bw];
        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if bw >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            x_tail = unsafe {
                defringe_shift_row_avx2(
                    m_row,
                    [t0, t1, t2, t3, t4, t5, t6, t7, t8],
                    [l0, l1, l2, l3, l4, l5, l6, l7, l8],
                    &KERNEL,
                    s_row,
                    bw,
                    inv_top,
                    inv_bright_span,
                    limit,
                    inv_limit,
                    scale_k,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if bw >= 4 {
            x_tail = unsafe {
                defringe_shift_row_neon(
                    m_row,
                    [t0, t1, t2, t3, t4, t5, t6, t7, t8],
                    [l0, l1, l2, l3, l4, l5, l6, l7, l8],
                    &KERNEL,
                    s_row,
                    bw,
                    inv_top,
                    inv_bright_span,
                    limit,
                    inv_limit,
                    scale_k,
                )
            };
        }
        for x in x_tail..bw {
            let m = m_row[x];
            if m <= 0.0 {
                s_row[x] = 0.0;
                continue;
            }
            let blur_e = t0[x] * KERNEL[0]
                + t1[x] * KERNEL[1]
                + t2[x] * KERNEL[2]
                + t3[x] * KERNEL[3]
                + t4[x] * KERNEL[4]
                + t5[x] * KERNEL[5]
                + t6[x] * KERNEL[6]
                + t7[x] * KERNEL[7]
                + t8[x] * KERNEL[8];
            let mx_lum = l0[x]
                .max(l1[x])
                .max(l2[x])
                .max(l3[x])
                .max(l4[x])
                .max(l5[x])
                .max(l6[x])
                .max(l7[x])
                .max(l8[x]);
            let near_bright = ((mx_lum * inv_top - DEFRINGE_BRIGHT_LO) * inv_bright_span).clamp(0.0, 1.0);
            let weak = ((2.0 * limit - m) * inv_limit).clamp(0.0, 1.0);
            s_row[x] = scale_k * blur_e * near_bright * weak * m;
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
unsafe fn defringe_u8_lum_neon(src: &[u8], lum: &mut [f32], m_buf: &mut [f32]) -> usize {
    use core::arch::aarch64::*;
    let n_px = lum.len();
    let kr = unsafe { vdupq_n_f32(0.299) };
    let kg = unsafe { vdupq_n_f32(0.587) };
    let kb = unsafe { vdupq_n_f32(0.114) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let mut i = 0usize;
    while i + 8 <= n_px {
        unsafe {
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

            let r_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16)));
            let g_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
            let b_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16)));
            let l_hi = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r_hi), kg, g_hi), kb, b_hi);
            let m_hi = vsubq_f32(vmulq_f32(vaddq_f32(r_hi, b_hi), half), g_hi);
            vst1q_f32(lum.as_mut_ptr().add(i + 4), l_hi);
            vst1q_f32(m_buf.as_mut_ptr().add(i + 4), m_hi);
        }
        i += 8;
    }
    i
}

fn defringe_band_u8(band_out: &mut [u8], full_src: &[u8], y0_band: usize, y1_band: usize, width: usize, height: usize, strength: f32) {
    let sub_rows = (y1_band - y0_band).max(1);
    let pad = 8usize;
    let mut sc = DefringeScratch::new(sub_rows + 2 * pad, sub_rows, width);
    let stride = width * 3;
    let mut y0 = y0_band;
    while y0 < y1_band {
        let y1 = (y0 + sub_rows).min(y1_band);
        let a = y0.saturating_sub(pad);
        let b = (y1 + pad).min(height);
        let bh = b - a;
        let src_band = &full_src[a * stride..b * stride];
        #[cfg(target_arch = "aarch64")]
        let i_start = unsafe {
            let n = bh * width;
            defringe_u8_lum_neon(src_band, &mut sc.lum[..n], &mut sc.m_buf[..n])
        };
        #[cfg(not(target_arch = "aarch64"))]
        let i_start = 0usize;
        for (k, px) in src_band[i_start * 3..].chunks_exact(3).enumerate() {
            let i = i_start + k;
            let r = px[0] as f32;
            let g = px[1] as f32;
            let bl = px[2] as f32;
            sc.lum[i] = 0.299 * r + 0.587 * g + 0.114 * bl;
            sc.m_buf[i] = (r + bl) * 0.5 - g;
        }
        if process_defringe_band(width, bh, y0, y1, a, 255.0, strength, &mut sc) {
            let out_sub = &mut band_out[(y0 - y0_band) * stride..(y1 - y0_band) * stride];
            let shifts = &sc.shifts[..(y1 - y0) * width];
            for (px, &sh) in out_sub.chunks_exact_mut(3).zip(shifts.iter()) {
                if sh > 0.0 {
                    let r = (px[0] as f32 - sh).clamp(0.0, 255.0);
                    let g = (px[1] as f32 + DEFRINGE_LUMA_SHIFT * sh).clamp(0.0, 255.0);
                    let bl = (px[2] as f32 - sh).clamp(0.0, 255.0);
                    px[0] = (r + 0.5) as u8;
                    px[1] = (g + 0.5) as u8;
                    px[2] = (bl + 0.5) as u8;
                }
            }
        }
        y0 = y1;
    }
}

fn defringe_band_u16(band_out: &mut [u16], full_src: &[u16], y0_band: usize, y1_band: usize, width: usize, height: usize, strength: f32) {
    let sub_rows = (y1_band - y0_band).max(1);
    let pad = 8usize;
    let mut sc = DefringeScratch::new(sub_rows + 2 * pad, sub_rows, width);
    let stride = width * 3;
    let mut y0 = y0_band;
    while y0 < y1_band {
        let y1 = (y0 + sub_rows).min(y1_band);
        let a = y0.saturating_sub(pad);
        let b = (y1 + pad).min(height);
        let bh = b - a;
        for (i, px) in full_src[a * stride..b * stride].chunks_exact(3).enumerate() {
            let r = px[0] as f32;
            let g = px[1] as f32;
            let bl = px[2] as f32;
            sc.lum[i] = 0.299 * r + 0.587 * g + 0.114 * bl;
            sc.m_buf[i] = (r + bl) * 0.5 - g;
        }
        if process_defringe_band(width, bh, y0, y1, a, 65535.0, strength, &mut sc) {
            let out_sub = &mut band_out[(y0 - y0_band) * stride..(y1 - y0_band) * stride];
            let shifts = &sc.shifts[..(y1 - y0) * width];
            for (px, &sh) in out_sub.chunks_exact_mut(3).zip(shifts.iter()) {
                if sh > 0.0 {
                    let r = (px[0] as f32 - sh).clamp(0.0, 65535.0);
                    let g = (px[1] as f32 + DEFRINGE_LUMA_SHIFT * sh).clamp(0.0, 65535.0);
                    let bl = (px[2] as f32 - sh).clamp(0.0, 65535.0);
                    px[0] = (r + 0.5) as u16;
                    px[1] = (g + 0.5) as u16;
                    px[2] = (bl + 0.5) as u16;
                }
            }
        }
        y0 = y1;
    }
}

/// Suppress purple fringe along high-contrast edges in-place (uint8 or uint16 RGB).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_defringe_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    strength: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null() || !strength.is_finite() || strength < 0.0 {
        return -1;
    }
    if strength == 0.0 || width == 0 || height == 0 {
        return 0;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(height);
    let band_rows = if pixels >= 131_072 && threads > 1 {
        height.div_ceil(threads).max(64)
    } else {
        DEFRINGE_BAND_ROWS
    };

    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            let src_copy = buf.to_vec();
            let stride = width * 3;
            let band_bytes = band_rows * stride;
            let num_bands = height.div_ceil(band_rows);
            if num_bands > 1 && pixels >= 131_072 {
                std::thread::scope(|scope| {
                    for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                        let y0 = b_idx * band_rows;
                        let y1 = (y0 + band_rows).min(height);
                        let src_ref = &src_copy;
                        scope.spawn(move || {
                            defringe_band_u8(chunk, src_ref, y0, y1, width, height, strength);
                        });
                    }
                });
            } else {
                for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                    let y0 = b_idx * band_rows;
                    let y1 = (y0 + band_rows).min(height);
                    defringe_band_u8(chunk, &src_copy, y0, y1, width, height, strength);
                }
            }
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            let src_copy = buf.to_vec();
            let stride = width * 3;
            let band_bytes = band_rows * stride;
            let num_bands = height.div_ceil(band_rows);
            if num_bands > 1 && pixels >= 131_072 {
                std::thread::scope(|scope| {
                    for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                        let y0 = b_idx * band_rows;
                        let y1 = (y0 + band_rows).min(height);
                        let src_ref = &src_copy;
                        scope.spawn(move || {
                            defringe_band_u16(chunk, src_ref, y0, y1, width, height, strength);
                        });
                    }
                });
            } else {
                for (b_idx, chunk) in buf.chunks_mut(band_bytes).enumerate() {
                    let y0 = b_idx * band_rows;
                    let y1 = (y0 + band_rows).min(height);
                    defringe_band_u16(chunk, &src_copy, y0, y1, width, height, strength);
                }
            }
            0
        }
        _ => -1,
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn apply_chroma_u8_avx2(
    src_row: &[u8],
    dst_row: &mut [u8],
    cr_row: &[f32],
    cb_row: &[f32],
) -> usize {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let top = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let kr = _mm256_set1_ps(0.299);
    let kg = _mm256_set1_ps(0.587);
    let kb = _mm256_set1_ps(0.114);
    let k_cr_r = _mm256_set1_ps(1.403);
    let k_cr_g = _mm256_set1_ps(-0.714);
    let k_cb_g = _mm256_set1_ps(-0.344);
    let k_cb_b = _mm256_set1_ps(1.773);

    let width = cr_row.len();
    let mut x = 0usize;
    while x + 8 <= width {
        unsafe {
            let mut ra = [0.0f32; 8];
            let mut ga = [0.0f32; 8];
            let mut ba = [0.0f32; 8];
            let sp = src_row.as_ptr().add(x * 3);
            for i in 0..8 {
                ra[i] = *sp.add(i * 3) as f32;
                ga[i] = *sp.add(i * 3 + 1) as f32;
                ba[i] = *sp.add(i * 3 + 2) as f32;
            }
            let r = _mm256_loadu_ps(ra.as_ptr());
            let g = _mm256_loadu_ps(ga.as_ptr());
            let b = _mm256_loadu_ps(ba.as_ptr());
            let yv = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(kr, r), _mm256_mul_ps(kg, g)), _mm256_mul_ps(kb, b));
            let cr = _mm256_loadu_ps(cr_row.as_ptr().add(x));
            let cb = _mm256_loadu_ps(cb_row.as_ptr().add(x));

            let r_out = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(yv, _mm256_mul_ps(k_cr_r, cr)), zero), top);
            let g_out = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(yv, _mm256_add_ps(_mm256_mul_ps(k_cr_g, cr), _mm256_mul_ps(k_cb_g, cb))), zero), top);
            let b_out = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(yv, _mm256_mul_ps(k_cb_b, cb)), zero), top);

            let ri = _mm256_cvttps_epi32(_mm256_add_ps(r_out, half));
            let gi = _mm256_cvttps_epi32(_mm256_add_ps(g_out, half));
            let bi = _mm256_cvttps_epi32(_mm256_add_ps(b_out, half));
            let mut ro = [0i32; 8];
            let mut go = [0i32; 8];
            let mut bo = [0i32; 8];
            _mm256_storeu_si256(ro.as_mut_ptr().cast::<__m256i>(), ri);
            _mm256_storeu_si256(go.as_mut_ptr().cast::<__m256i>(), gi);
            _mm256_storeu_si256(bo.as_mut_ptr().cast::<__m256i>(), bi);
            let dp = dst_row.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dp.add(i * 3) = ro[i] as u8;
                *dp.add(i * 3 + 1) = go[i] as u8;
                *dp.add(i * 3 + 2) = bo[i] as u8;
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_chroma_u8_neon(
    src_row: &[u8],
    dst_row: &mut [u8],
    cr_row: &[f32],
    cb_row: &[f32],
) -> usize {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let top = unsafe { vdupq_n_f32(255.0) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let kr = unsafe { vdupq_n_f32(0.299) };
    let kg = unsafe { vdupq_n_f32(0.587) };
    let kb = unsafe { vdupq_n_f32(0.114) };
    let k_cr_r = unsafe { vdupq_n_f32(1.403) };
    let k_cr_g = unsafe { vdupq_n_f32(-0.714) };
    let k_cb_g = unsafe { vdupq_n_f32(-0.344) };
    let k_cb_b = unsafe { vdupq_n_f32(1.773) };

    let width = cr_row.len();
    let mut x = 0usize;
    while x + 8 <= width {
        unsafe {
            let px = vld3_u8(src_row.as_ptr().add(x * 3));
            let r16 = vmovl_u8(px.0);
            let g16 = vmovl_u8(px.1);
            let b16 = vmovl_u8(px.2);

            let r_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16)));
            let g_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16)));
            let b_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16)));
            let y_lo = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r_lo), kg, g_lo), kb, b_lo);
            let cr_lo = vld1q_f32(cr_row.as_ptr().add(x));
            let cb_lo = vld1q_f32(cb_row.as_ptr().add(x));
            let ro_lo = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_lo, k_cr_r, cr_lo), zero), top), half));
            let go_lo = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(vfmaq_f32(y_lo, k_cr_g, cr_lo), k_cb_g, cb_lo), zero), top), half));
            let bo_lo = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_lo, k_cb_b, cb_lo), zero), top), half));

            let r_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16)));
            let g_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
            let b_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16)));
            let y_hi = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r_hi), kg, g_hi), kb, b_hi);
            let cr_hi = vld1q_f32(cr_row.as_ptr().add(x + 4));
            let cb_hi = vld1q_f32(cb_row.as_ptr().add(x + 4));
            let ro_hi = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_hi, k_cr_r, cr_hi), zero), top), half));
            let go_hi = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(vfmaq_f32(y_hi, k_cr_g, cr_hi), k_cb_g, cb_hi), zero), top), half));
            let bo_hi = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_hi, k_cb_b, cb_hi), zero), top), half));

            let out_rgb = uint8x8x3_t(
                vqmovn_u16(vcombine_u16(vqmovn_u32(ro_lo), vqmovn_u32(ro_hi))),
                vqmovn_u16(vcombine_u16(vqmovn_u32(go_lo), vqmovn_u32(go_hi))),
                vqmovn_u16(vcombine_u16(vqmovn_u32(bo_lo), vqmovn_u32(bo_hi))),
            );
            vst3_u8(dst_row.as_mut_ptr().add(x * 3), out_rgb);
        }
        x += 8;
    }
    x
}

trait ChromaSample: Copy + Send + Sync {
    fn to_u32(self) -> u32;
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
    fn apply_chroma_row_simd(
        _src_row: &[Self],
        _dst_row: &mut [Self],
        _cr_row: &[f32],
        _cb_row: &[f32],
        _use_avx2: bool,
    ) -> usize {
        0
    }
}

impl ChromaSample for u8 {
    #[inline(always)]
    fn to_u32(self) -> u32 { self as u32 }
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5) as u8 }
    #[inline(always)]
    fn apply_chroma_row_simd(
        src_row: &[Self],
        dst_row: &mut [Self],
        cr_row: &[f32],
        cb_row: &[f32],
        use_avx2: bool,
    ) -> usize {
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_avx2 && cr_row.len() >= 8 {
            return unsafe { apply_chroma_u8_avx2(src_row, dst_row, cr_row, cb_row) };
        }
        #[cfg(target_arch = "aarch64")]
        if cr_row.len() >= 8 {
            return unsafe { apply_chroma_u8_neon(src_row, dst_row, cr_row, cb_row) };
        }
        let _ = (src_row, dst_row, cr_row, cb_row, use_avx2);
        0
    }
}

impl ChromaSample for u16 {
    #[inline(always)]
    fn to_u32(self) -> u32 { self as u32 }
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5) as u16 }
}

#[inline(always)]
fn median9_f32(mut v: [f32; 9]) -> f32 {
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

fn median_and_blur_plane(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut med = vec![0.0f32; n];
    for y in 0..h {
        let ym = clamp_idx(y as isize - 1, h);
        let yp = clamp_idx(y as isize + 1, h);
        let r_m = &src[ym * w..(ym + 1) * w];
        let r_0 = &src[y * w..(y + 1) * w];
        let r_p = &src[yp * w..(yp + 1) * w];
        let out_m = &mut med[y * w..(y + 1) * w];
        if w > 2 {
            out_m[0] = median9_f32([
                r_m[0], r_m[0], r_m[1],
                r_0[0], r_0[0], r_0[1],
                r_p[0], r_p[0], r_p[1],
            ]);
            for x in 1..w - 1 {
                out_m[x] = median9_f32([
                    r_m[x - 1], r_m[x], r_m[x + 1],
                    r_0[x - 1], r_0[x], r_0[x + 1],
                    r_p[x - 1], r_p[x], r_p[x + 1],
                ]);
            }
            let lx = w - 1;
            out_m[lx] = median9_f32([
                r_m[lx - 1], r_m[lx], r_m[lx],
                r_0[lx - 1], r_0[lx], r_0[lx],
                r_p[lx - 1], r_p[lx], r_p[lx],
            ]);
        } else {
            for x in 0..w {
                let xm = clamp_idx(x as isize - 1, w);
                let xp = clamp_idx(x as isize + 1, w);
                out_m[x] = median9_f32([
                    r_m[xm], r_m[x], r_m[xp],
                    r_0[xm], r_0[x], r_0[xp],
                    r_p[xm], r_p[x], r_p[xp],
                ]);
            }
        }
    }
    // Separable Gaussian sigma=1.0 (radius 3)
    const GK: [f32; 7] = [0.004433, 0.054006, 0.242036, 0.399050, 0.242036, 0.054006, 0.004433];
    let mut tmp = vec![0.0f32; n];
    for y in 0..h {
        let m_row = &med[y * w..(y + 1) * w];
        let t_row = &mut tmp[y * w..(y + 1) * w];
        if w > 6 {
            for x in 0..3 {
                let mut acc = 0.0f32;
                for (ki, &kw) in GK.iter().enumerate() {
                    acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                }
                t_row[x] = acc;
            }
            for x in 3..w - 3 {
                t_row[x] = m_row[x - 3] * GK[0]
                    + m_row[x - 2] * GK[1]
                    + m_row[x - 1] * GK[2]
                    + m_row[x] * GK[3]
                    + m_row[x + 1] * GK[4]
                    + m_row[x + 2] * GK[5]
                    + m_row[x + 3] * GK[6];
            }
            for x in w - 3..w {
                let mut acc = 0.0f32;
                for (ki, &kw) in GK.iter().enumerate() {
                    acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                }
                t_row[x] = acc;
            }
        } else {
            for x in 0..w {
                let mut acc = 0.0f32;
                for (ki, &kw) in GK.iter().enumerate() {
                    acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                }
                t_row[x] = acc;
            }
        }
    }
    let mut out = vec![0.0f32; n];
    for y in 0..h {
        let ym3 = clamp_idx(y as isize - 3, h);
        let ym2 = clamp_idx(y as isize - 2, h);
        let ym1 = clamp_idx(y as isize - 1, h);
        let yp1 = clamp_idx(y as isize + 1, h);
        let yp2 = clamp_idx(y as isize + 2, h);
        let yp3 = clamp_idx(y as isize + 3, h);
        let r_m3 = &tmp[ym3 * w..(ym3 + 1) * w];
        let r_m2 = &tmp[ym2 * w..(ym2 + 1) * w];
        let r_m1 = &tmp[ym1 * w..(ym1 + 1) * w];
        let r_0 = &tmp[y * w..(y + 1) * w];
        let r_p1 = &tmp[yp1 * w..(yp1 + 1) * w];
        let r_p2 = &tmp[yp2 * w..(yp2 + 1) * w];
        let r_p3 = &tmp[yp3 * w..(yp3 + 1) * w];
        let o_row = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            o_row[x] = r_m3[x] * GK[0]
                + r_m2[x] * GK[1]
                + r_m1[x] * GK[2]
                + r_0[x] * GK[3]
                + r_p1[x] * GK[4]
                + r_p2[x] * GK[5]
                + r_p3[x] * GK[6];
        }
    }
    out
}

fn denoise_chroma_impl<T: ChromaSample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    strength: usize,
    k_scale: f32,
    mid: f32,
    top: f32,
    gray_floor: bool,
) {
    let scale = strength.max(1);
    let sw = (width / scale).max(1);
    let sh = (height / scale).max(1);
    let sn = sw * sh;
    let mut sy_buf = vec![0.0f32; sn];
    let mut scr_buf = vec![0.0f32; sn];
    let mut scb_buf = vec![0.0f32; sn];

    let step_y = height as f32 / sh as f32;
    let step_x = width as f32 / sw as f32;
    let mut x_bounds = Vec::with_capacity(sw);
    for ox in 0..sw {
        let x0 = ((ox as f32) * step_x) as usize;
        let x1 = (((ox + 1) as f32) * step_x).ceil() as usize;
        x_bounds.push((x0, x1.clamp(x0 + 1, width)));
    }

    let downsample_chunk = |oy_start: usize, sy_c: &mut [f32], scr_c: &mut [f32], scb_c: &mut [f32]| {
        let rows_in_chunk = sy_c.len() / sw;
        for dy in 0..rows_in_chunk {
            let oy = oy_start + dy;
            let y0 = ((oy as f32) * step_y) as usize;
            let y1 = (((oy + 1) as f32) * step_y).ceil() as usize;
            let y1 = y1.clamp(y0 + 1, height);
            let y_cnt = (y1 - y0) as u32;
            let base = dy * sw;
            for (ox, &(x0, x1)) in x_bounds.iter().enumerate() {
                let mut sr = 0u32;
                let mut sg = 0u32;
                let mut sb = 0u32;
                for y in y0..y1 {
                    let row = &src[y * width * 3..(y + 1) * width * 3];
                    for px in row[x0 * 3..x1 * 3].chunks_exact(3) {
                        sr += px[0].to_u32();
                        sg += px[1].to_u32();
                        sb += px[2].to_u32();
                    }
                }
                let inv_cnt = 1.0 / (y_cnt * (x1 - x0) as u32) as f32;
                let r = sr as f32 * inv_cnt;
                let g = sg as f32 * inv_cnt;
                let b = sb as f32 * inv_cnt;
                let y_val = 0.299 * r + 0.587 * g + 0.114 * b;
                sy_c[base + ox] = y_val;
                scr_c[base + ox] = (r - y_val) * 0.713 + mid;
                scb_c[base + ox] = (b - y_val) * 0.564 + mid;
            }
        }
    };

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);

    if sh >= 64 && width * height >= 131_072 && threads > 1 {
        let ds_threads = threads.min(sh);
        let rows_per = sh.div_ceil(ds_threads);
        std::thread::scope(|scope| {
            for (t_idx, ((sy_c, scr_c), scb_c)) in sy_buf
                .chunks_mut(rows_per * sw)
                .zip(scr_buf.chunks_mut(rows_per * sw))
                .zip(scb_buf.chunks_mut(rows_per * sw))
                .enumerate()
            {
                let oy_start = t_idx * rows_per;
                scope.spawn(move || downsample_chunk(oy_start, sy_c, scr_c, scb_c));
            }
        });
    } else {
        downsample_chunk(0, &mut sy_buf, &mut scr_buf, &mut scb_buf);
    }

    let (mut cr_clean, mut cb_clean) = if sn >= 16_384 && threads > 1 {
        std::thread::scope(|scope| {
            let h_cr = scope.spawn(|| median_and_blur_plane(&scr_buf, sw, sh));
            let cb = median_and_blur_plane(&scb_buf, sw, sh);
            (h_cr.join().unwrap(), cb)
        })
    } else {
        (
            median_and_blur_plane(&scr_buf, sw, sh),
            median_and_blur_plane(&scb_buf, sw, sh),
        )
    };

    if gray_floor {
        let y_lo = 12.0 * k_scale;
        let inv_y_span = 1.0 / (36.0 * k_scale);
        for i in 0..sn {
            let t = ((sy_buf[i] - y_lo) * inv_y_span).clamp(0.0, 1.0);
            let smooth = t * t * (3.0 - 2.0 * t);
            cr_clean[i] = mid + (cr_clean[i] - mid) * smooth;
            cb_clean[i] = mid + (cb_clean[i] - mid) * smooth;
        }
    }

    let scale_y = sh as f32 / height as f32;
    let scale_x = sw as f32 / width as f32;
    let mut x_sample = Vec::with_capacity(width);
    for x in 0..width {
        let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
        let x0 = fx as usize;
        let x1 = (x0 + 1).min(sw - 1);
        x_sample.push((x0, x1, fx - x0 as f32));
    }

    let row_samples = width * 3;
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    let use_avx2 = false;

    let process_rows = |y_start: usize, dst_chunk: &mut [T]| {
        let cr_ref = &cr_clean;
        let cb_ref = &cb_clean;
        let x_map = &x_sample;
        let mut cr_row = vec![0.0f32; width];
        let mut cb_row = vec![0.0f32; width];
        for (dy, dst_row) in dst_chunk.chunks_exact_mut(row_samples).enumerate() {
            let y = y_start + dy;
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let cr_r0 = &cr_ref[y0 * sw..(y0 + 1) * sw];
            let cr_r1 = &cr_ref[y1 * sw..(y1 + 1) * sw];
            let cb_r0 = &cb_ref[y0 * sw..(y0 + 1) * sw];
            let cb_r1 = &cb_ref[y1 * sw..(y1 + 1) * sw];
            let src_row = &src[y * row_samples..(y + 1) * row_samples];
            for (x, &(x0, x1, wx)) in x_map.iter().enumerate() {
                let cr_t = cr_r0[x0] + (cr_r0[x1] - cr_r0[x0]) * wx;
                let cr_b = cr_r1[x0] + (cr_r1[x1] - cr_r1[x0]) * wx;
                cr_row[x] = (cr_t + (cr_b - cr_t) * wy) - mid;
                let cb_t = cb_r0[x0] + (cb_r0[x1] - cb_r0[x0]) * wx;
                let cb_b = cb_r1[x0] + (cb_r1[x1] - cb_r1[x0]) * wx;
                cb_row[x] = (cb_t + (cb_b - cb_t) * wy) - mid;
            }
            let done = T::apply_chroma_row_simd(src_row, dst_row, &cr_row, &cb_row, use_avx2);
            for x in done..width {
                let sp = &src_row[x * 3..x * 3 + 3];
                let dp = &mut dst_row[x * 3..x * 3 + 3];
                let r = sp[0].to_f32();
                let g = sp[1].to_f32();
                let b = sp[2].to_f32();
                let y_val = 0.299 * r + 0.587 * g + 0.114 * b;
                let cr = cr_row[x];
                let cb = cb_row[x];
                dp[0] = T::from_f32((y_val + 1.403 * cr).clamp(0.0, top));
                dp[1] = T::from_f32((y_val - 0.714 * cr - 0.344 * cb).clamp(0.0, top));
                dp[2] = T::from_f32((y_val + 1.773 * cb).clamp(0.0, top));
            }
        }
    };

    if height >= 128 && width * height >= 131_072 && threads > 1 {
        let up_threads = threads.min(height);
        let rows_per = height.div_ceil(up_threads);
        std::thread::scope(|scope| {
            for (t_idx, chunk) in dst.chunks_mut(rows_per * row_samples).enumerate() {
                let y_start = t_idx * rows_per;
                scope.spawn(move || process_rows(y_start, chunk));
            }
        });
        return;
    }
    process_rows(0, dst);
}

/// Denoise chroma (Cr/Cb at reduced resolution) with optional deep-shadow gray floor.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_chroma_v2(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: usize,
    gray_floor: i32,
    sample_bytes: usize,
) -> i32 {
    if src.is_null() || dst.is_null() || width == 0 || height == 0 || strength == 0 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let gf = gray_floor != 0;
    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let s = unsafe { slice::from_raw_parts(src, samples) };
            let d = unsafe { slice::from_raw_parts_mut(dst, samples) };
            denoise_chroma_impl(s, d, width, height, strength, 1.0, 128.0, 255.0, gf);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>()
            && src.cast::<u16>().is_aligned()
            && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { slice::from_raw_parts(src.cast::<u16>(), samples) };
            let d = unsafe { slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            denoise_chroma_impl(s, d, width, height, strength, 257.0, 32768.0, 65535.0, gf);
            0
        }
        _ => -1,
    }
}

/// Denoise chroma (Cr/Cb at reduced resolution) while preserving full luminance sharpness.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_chroma_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: usize,
    sample_bytes: usize,
) -> i32 {
    unsafe { mars_isp_denoise_chroma_v2(src, dst, width, height, strength, 1, sample_bytes) }
}

/// Apply radial shading gain in-place (hyperbolic falloff/boost matching server_360).
/// Supports `sample_bytes` = 1 (uint8), 2 (uint16), or 4 (float32).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_radial_shade_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    edge: f32,
    start: f32,
    slope: f32,
    ref_r: f32,
    boost: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null()
        || width == 0
        || height == 0
        || !cx.is_finite()
        || !cy.is_finite()
        || !edge.is_finite()
        || !start.is_finite()
        || !slope.is_finite()
        || slope <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let ref_scale = if ref_r > start && boost > 1.0 {
        1.0 + (ref_r - start) / slope
    } else {
        1.0
    };
    let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
    let inv_slope = 1.0 / slope;
    let row_samples = width * 3;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(height);

    let gain_at = |dx: f32, dy2: f32| -> f32 {
        let d = (dx * dx + dy2).sqrt();
        let over = (d - start).max(0.0);
        let mut g = 1.0 / (1.0 + over * inv_slope);
        if ref_scale > 1.0 {
            g = (g * ref_scale).min(max_gain);
        }
        g.max(edge)
    };

    match sample_bytes {
        4 if samples <= isize::MAX as usize / size_of::<f32>() && rgb.cast::<f32>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<f32>(), samples) };
            let process = |y0: usize, chunk: &mut [f32]| {
                for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, px) in row.chunks_exact_mut(3).enumerate() {
                        let g = gain_at(x as f32 - cx, dy2);
                        px[0] *= g;
                        px[1] *= g;
                        px[2] *= g;
                    }
                }
            };
            if height >= 128 && pixels >= 131_072 && threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in buf.chunks_mut(rows_per * row_samples).enumerate() {
                        let y0 = t_idx * rows_per;
                        scope.spawn(move || process(y0, chunk));
                    }
                });
            } else {
                process(0, buf);
            }
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            let process = |y0: usize, chunk: &mut [u16]| {
                for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, px) in row.chunks_exact_mut(3).enumerate() {
                        let g = gain_at(x as f32 - cx, dy2);
                        px[0] = (px[0] as f32 * g + 0.5).clamp(0.0, 65535.0) as u16;
                        px[1] = (px[1] as f32 * g + 0.5).clamp(0.0, 65535.0) as u16;
                        px[2] = (px[2] as f32 * g + 0.5).clamp(0.0, 65535.0) as u16;
                    }
                }
            };
            if height >= 128 && pixels >= 131_072 && threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in buf.chunks_mut(rows_per * row_samples).enumerate() {
                        let y0 = t_idx * rows_per;
                        scope.spawn(move || process(y0, chunk));
                    }
                });
            } else {
                process(0, buf);
            }
            0
        }
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            let process = |y0: usize, chunk: &mut [u8]| {
                for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                    let dy = (y0 + dy_i) as f32 - cy;
                    let dy2 = dy * dy;
                    for (x, px) in row.chunks_exact_mut(3).enumerate() {
                        let g = gain_at(x as f32 - cx, dy2);
                        px[0] = (px[0] as f32 * g + 0.5).clamp(0.0, 255.0) as u8;
                        px[1] = (px[1] as f32 * g + 0.5).clamp(0.0, 255.0) as u8;
                        px[2] = (px[2] as f32 * g + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            };
            if height >= 128 && pixels >= 131_072 && threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in buf.chunks_mut(rows_per * row_samples).enumerate() {
                        let y0 = t_idx * rows_per;
                        scope.spawn(move || process(y0, chunk));
                    }
                });
            } else {
                process(0, buf);
            }
            0
        }
        _ => -1,
    }
}

/// Zero out pixels outside `rim_mask` or inside `core_mask` around `(cx, cy)`.
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_mask_ring_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    core_mask: f32,
    rim_mask: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null() || width == 0 || height == 0 || !cx.is_finite() || !cy.is_finite() {
        return -1;
    }
    if core_mask <= 0.0 && rim_mask <= 0.0 {
        return 0;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let row_samples = width * 3;
    let rim2 = rim_mask * rim_mask;
    let core2 = core_mask * core_mask;

    fn mask_rows<T: Default + Copy>(
        y0: usize,
        chunk: &mut [T],
        width: usize,
        row_samples: usize,
        cx: f32,
        cy: f32,
        core_mask: f32,
        rim_mask: f32,
        core2: f32,
        rim2: f32,
    ) {
        let zero = T::default();
        for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
            let dy = (y0 + dy_i) as f32 - cy;
            let ady = dy.abs();
            if rim_mask > 0.0 {
                if ady >= rim_mask {
                    row.fill(zero);
                    continue;
                }
                let half = (rim2 - dy * dy).sqrt();
                let left = ((cx - half).ceil().max(0.0) as usize).min(width);
                let right = (((cx + half) as isize + 1).max(0) as usize).min(width);
                row[..left * 3].fill(zero);
                row[right * 3..].fill(zero);
            }
            if core_mask > 0.0 && ady < core_mask {
                let inner = (core2 - dy * dy).sqrt();
                let c0 = ((cx - inner).floor().max(0.0) as usize).min(width);
                let c1 = (((cx + inner) as isize + 1).max(0) as usize).min(width);
                if c0 < c1 {
                    row[c0 * 3..c1 * 3].fill(zero);
                }
            }
        }
    }

    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defringe_skips_dark_frame_and_reduces_magenta_edge() {
        let (w, h) = (16, 16);
        let mut dark = vec![15u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_defringe_v1(dark.as_mut_ptr(), w, h, 0.85, 1), 0);
        }
        assert!(dark.iter().all(|&v| v == 15));

        let mut img = vec![230u8; w * h * 3];
        for x in 0..w {
            let idx = (8 * w + x) * 3;
            img[idx] = 140;
            img[idx + 1] = 80;
            img[idx + 2] = 140;
        }
        let before_rb = img[(8 * w + 8) * 3];
        let before_g = img[(8 * w + 8) * 3 + 1];
        unsafe {
            assert_eq!(mars_isp_defringe_v1(img.as_mut_ptr(), w, h, 0.85, 1), 0);
        }
        assert!(img[(8 * w + 8) * 3] < before_rb);
        assert!(img[(8 * w + 8) * 3 + 1] > before_g);
    }

    #[test]
    fn denoise_chroma_preserves_luma_and_desaturates_deep_shadows() {
        let (w, h) = (16, 16);
        let mut src = vec![0u8; w * h * 3];
        for i in 0..w * h {
            src[i * 3] = if i % 2 == 0 { 12 } else { 4 };
            src[i * 3 + 1] = 8;
            src[i * 3 + 2] = if i % 2 == 0 { 4 } else { 12 };
        }
        let mut dst = vec![0u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_denoise_chroma_v1(src.as_ptr(), dst.as_mut_ptr(), w, h, 4, 1), 0);
        }
        // Deep shadows (Y <= 12) should be neutralized toward gray when gray_floor=1
        for px in dst.chunks_exact(3) {
            assert!(px[0].abs_diff(px[2]) <= 1);
        }

        // With gray_floor=0, dark violet/saturated color is preserved
        let mut dark_violet = vec![0u8; w * h * 3];
        for px in dark_violet.chunks_exact_mut(3) {
            px[0] = 18;
            px[1] = 2;
            px[2] = 24;
        }
        let mut dst_uv = vec![0u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_denoise_chroma_v2(dark_violet.as_ptr(), dst_uv.as_mut_ptr(), w, h, 4, 0, 1), 0);
        }
        assert!(dst_uv[2] > dst_uv[1] + 10);
    }

    #[test]
    fn radial_shade_and_mask_ring_work_as_expected() {
        let (w, h) = (16, 16);
        let mut f_img = vec![100.0f32; w * h * 3];
        unsafe {
            assert_eq!(
                mars_isp_radial_shade_v1(f_img.as_mut_ptr().cast::<u8>(), w, h, 8.0, 8.0, 0.3, 2.0, 4.0, 6.0, 3.0, 4),
                0
            );
        }
        // Center pixel (d=0 <= start=2) has gain = 1.0 * (1 + (6-2)/4) = 2.0 -> 200.0
        assert!((f_img[(8 * w + 8) * 3] - 200.0).abs() < 1e-3);

        let mut u_img = vec![200u8; w * h * 3];
        unsafe {
            assert_eq!(mars_isp_mask_ring_v1(u_img.as_mut_ptr(), w, h, 8.0, 8.0, 2.0, 6.0, 1), 0);
        }
        assert_eq!(&u_img[(8 * w + 8) * 3..(8 * w + 8) * 3 + 3], &[0, 0, 0]);
        assert_eq!(&u_img[0..3], &[0, 0, 0]);
        assert_eq!(&u_img[(8 * w + 12) * 3..(8 * w + 12) * 3 + 3], &[200, 200, 200]);
    }
}
