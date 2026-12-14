//! Encoded sRGB, D65 XYZ/Lab and signed full-range YUV. Packed RGB order.
use crate::{ffi_slice, ffi_slice_mut, parallel_zip_rows};
use crate::pool::array_chunk;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const WHITE: [f64; 3] = [0.3127 / 0.3290, 1.0, 0.3583 / 0.3290];
const DELTA: f64 = 6.0 / 29.0;
// Derived from sRGB primaries with D65 xy=(0.3127, 0.3290), Ywhite=1.
const XYZ: [[f64; 3]; 3] = [
    [0.412390799265959, 0.357584339383878, 0.180480788401834],
    [0.212639005871510, 0.715168678767756, 0.072192315360734],
    [0.019330818715592, 0.119194779794626, 0.950532152249661],
];
const RGB: [[f64; 3]; 3] = [
    [3.240969941904523, -1.537383177570094, -0.498610760293004],
    [-0.969243636280880, 1.875967501507720, 0.041555057407176],
    [0.055630079696994, -0.203976958888976, 1.056971514242878],
];

#[inline]
fn transform(m: &[[f64; 3]; 3], [r, g, b]: [f64; 3]) -> [f64; 3] {
    m.map(|[x, y, z]| x * r + y * g + z * b)
}

fn linear(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn encode(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

fn lab([x, y, z]: [f64; 3]) -> [f64; 3] {
    let [fx, fy, fz] = [x / WHITE[0], y, z / WHITE[2]].map(|t| {
        if t > DELTA * DELTA * DELTA { t.cbrt() } else { t / (3.0 * DELTA * DELTA) + 4.0 / 29.0 }
    });
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn unlab([l, a, b]: [f64; 3]) -> [f64; 3] {
    let fy = (l + 16.0) / 116.0;
    let [x, y, z] = [fy + a / 500.0, fy, fy - b / 200.0].map(|f| {
        if f > DELTA { f * f * f } else { 3.0 * DELTA * DELTA * (f - 4.0 / 29.0) }
    });
    [x * WHITE[0], y, z * WHITE[2]]
}

const INV_255: f64 = 1.0 / 255.0;
const INV_0877: f64 = 1.0 / 0.877;
const INV_0492: f64 = 1.0 / 0.492;
const INV_0587: f64 = 1.0 / 0.587;

fn yuv([r, g, b]: [f64; 3]) -> [f64; 3] {
    let y = crate::rgb_to_y_bt601(r as f32, g as f32, b as f32) as f64;
    [y, 0.492 * (b - y), 0.877 * (r - y)]
}

fn unyuv([y, u, v]: [f64; 3]) -> [f64; 3] {
    let r = y + v * INV_0877;
    let b = y + u * INV_0492;
    let g = (y - 0.299 * r - 0.114 * b) * INV_0587;
    [r, g, b].map(|v| v.clamp(0.0, 1.0))
}

trait Channel: Copy + Send + Sync + Into<f64> {
    const MAXIMUM: f64;
    fn store(v: f64) -> Self;
}
impl Channel for u8 {
    const MAXIMUM: f64 = 255.0;
    fn store(v: f64) -> Self { (v * Self::MAXIMUM).round() as u8 }
}
impl Channel for u16 {
    const MAXIMUM: f64 = 65535.0;
    fn store(v: f64) -> Self { (v * Self::MAXIMUM).round() as u16 }
}
impl Channel for f32 {
    const MAXIMUM: f64 = 1.0;
    fn store(v: f64) -> Self { v as f32 }
}

fn decode_table(bytes: usize) -> &'static [f64] {
    static U8: OnceLock<Vec<f64>> = OnceLock::new();
    static U16: OnceLock<Vec<f64>> = OnceLock::new();
    let (cache, max) = if bytes == 1 { (&U8, 255) } else { (&U16, 65535) };
    cache.get_or_init(|| (0..=max).map(|i| linear(i as f64 / max as f64)).collect())
}

fn pixels<S: Channel, D: Channel>(
    src: &[S], dst: &mut [D], op: impl Fn([f64; 3]) -> [f64; 3] + Sync,
) -> i32 {
    let n = src.len() / 3;
    let invalid = AtomicBool::new(false);
    parallel_zip_rows(src, dst, array_chunk() * 3, array_chunk() * 3, n.div_ceil(array_chunk()), n, 131072, |_, a, b| {
        for (&p, q) in a.as_chunks::<3>().0.iter().zip(b.as_chunks_mut::<3>().0) {
            let v = p.map(Into::into);
            if size_of::<S>() == 4 && !v.iter().all(|x| x.is_finite()) {
                invalid.store(true, Ordering::Relaxed);
                return;
            }
            *q = op(v).map(D::store);
        }
    });
    if invalid.into_inner() { -2 } else { 0 }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store4_f64_triples_f32(
    dst: *mut f32,
    c0: core::arch::x86_64::__m256d,
    c1: core::arch::x86_64::__m256d,
    c2: core::arch::x86_64::__m256d,
) {
    use core::arch::x86_64::*;
    let p0: [f32; 4] = unsafe { core::mem::transmute(_mm256_cvtpd_ps(c0)) };
    let p1: [f32; 4] = unsafe { core::mem::transmute(_mm256_cvtpd_ps(c1)) };
    let p2: [f32; 4] = unsafe { core::mem::transmute(_mm256_cvtpd_ps(c2)) };
    for k in 0..4 {
        unsafe {
            *dst.add(k * 3) = p0[k];
            *dst.add(k * 3 + 1) = p1[k];
            *dst.add(k * 3 + 2) = p2[k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rgb_u8_to_yuv_avx2(src: &[u8], dst: &mut [f32]) -> usize {
    use core::arch::x86_64::*;
    let inv = _mm256_set1_pd(INV_255);
    let kr = _mm256_set1_pd(0.299);
    let kg = _mm256_set1_pd(0.587);
    let kb = _mm256_set1_pd(0.114);
    let ku = _mm256_set1_pd(0.492);
    let kv = _mm256_set1_pd(0.877);
    let n = src.len() / 3;
    let mut i = 0usize;
    while i + 4 <= n {
        let b_off = i * 3;
        unsafe {
            let r = _mm256_mul_pd(_mm256_set_pd(src[b_off + 9] as f64, src[b_off + 6] as f64, src[b_off + 3] as f64, src[b_off] as f64), inv);
            let g = _mm256_mul_pd(_mm256_set_pd(src[b_off + 10] as f64, src[b_off + 7] as f64, src[b_off + 4] as f64, src[b_off + 1] as f64), inv);
            let b = _mm256_mul_pd(_mm256_set_pd(src[b_off + 11] as f64, src[b_off + 8] as f64, src[b_off + 5] as f64, src[b_off + 2] as f64), inv);
            let y = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(kr, r), _mm256_mul_pd(kg, g)), _mm256_mul_pd(kb, b));
            let u = _mm256_mul_pd(ku, _mm256_sub_pd(b, y));
            let v = _mm256_mul_pd(kv, _mm256_sub_pd(r, y));
            store4_f64_triples_f32(dst.as_mut_ptr().add(b_off), y, u, v);
        }
        i += 4;
    }
    i * 3
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rgb_u8_to_yuv_neon(src: &[u8], dst: &mut [f32]) -> usize {
    use core::arch::aarch64::*;
    let inv = vdupq_n_f64(INV_255);
    let kr = vdupq_n_f64(0.299);
    let kg = vdupq_n_f64(0.587);
    let kb = vdupq_n_f64(0.114);
    let ku = vdupq_n_f64(0.492);
    let kv = vdupq_n_f64(0.877);
    let n = src.len() / 3;
    let mut i = 0usize;
    while i + 2 <= n {
        let o = i * 3;
        let r = vmulq_f64(vcombine_f64(vdup_n_f64(src[o] as f64), vdup_n_f64(src[o + 3] as f64)), inv);
        let g = vmulq_f64(vcombine_f64(vdup_n_f64(src[o + 1] as f64), vdup_n_f64(src[o + 4] as f64)), inv);
        let b = vmulq_f64(vcombine_f64(vdup_n_f64(src[o + 2] as f64), vdup_n_f64(src[o + 5] as f64)), inv);
        let y = vfmaq_f64(vfmaq_f64(vmulq_f64(kr, r), kg, g), kb, b);
        let u = vmulq_f64(ku, vsubq_f64(b, y));
        let v = vmulq_f64(kv, vsubq_f64(r, y));
        let py = vcvt_f32_f64(y);
        let pu = vcvt_f32_f64(u);
        let pv = vcvt_f32_f64(v);
        dst[o] = vget_lane_f32::<0>(py);
        dst[o + 1] = vget_lane_f32::<0>(pu);
        dst[o + 2] = vget_lane_f32::<0>(pv);
        dst[o + 3] = vget_lane_f32::<1>(py);
        dst[o + 4] = vget_lane_f32::<1>(pu);
        dst[o + 5] = vget_lane_f32::<1>(pv);
        i += 2;
    }
    i * 3
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rgb_f32_to_yuv_avx2(src: &[f32], dst: &mut [f32]) -> (usize, bool) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let kr = _mm256_set1_pd(0.299);
    let kg = _mm256_set1_pd(0.587);
    let kb = _mm256_set1_pd(0.114);
    let ku = _mm256_set1_pd(0.492);
    let kv = _mm256_set1_pd(0.877);
    let abs_mask = _mm256_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
    let inf = _mm256_set1_pd(f64::INFINITY);
    let n = src.len() / 3;
    let mut i = 0usize;
    while i + 4 <= n {
        let o = i * 3;
        unsafe {
            let r_raw = _mm256_set_pd(src[o + 9] as f64, src[o + 6] as f64, src[o + 3] as f64, src[o] as f64);
            let g_raw = _mm256_set_pd(src[o + 10] as f64, src[o + 7] as f64, src[o + 4] as f64, src[o + 1] as f64);
            let b_raw = _mm256_set_pd(src[o + 11] as f64, src[o + 8] as f64, src[o + 5] as f64, src[o + 2] as f64);
            let ok_r = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(r_raw, abs_mask), inf);
            let ok_g = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(g_raw, abs_mask), inf);
            let ok_b = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(b_raw, abs_mask), inf);
            if _mm256_movemask_pd(_mm256_and_pd(_mm256_and_pd(ok_r, ok_g), ok_b)) != 0xF {
                return (o, true);
            }
            let r = _mm256_min_pd(one, _mm256_max_pd(zero, r_raw));
            let g = _mm256_min_pd(one, _mm256_max_pd(zero, g_raw));
            let b = _mm256_min_pd(one, _mm256_max_pd(zero, b_raw));
            let y = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(kr, r), _mm256_mul_pd(kg, g)), _mm256_mul_pd(kb, b));
            let u = _mm256_mul_pd(ku, _mm256_sub_pd(b, y));
            let v = _mm256_mul_pd(kv, _mm256_sub_pd(r, y));
            store4_f64_triples_f32(dst.as_mut_ptr().add(o), y, u, v);
        }
        i += 4;
    }
    (i * 3, false)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn yuv_f32_to_rgb_f32_avx2(src: &[f32], dst: &mut [f32]) -> (usize, bool) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let inv_v = _mm256_set1_pd(INV_0877);
    let inv_u = _mm256_set1_pd(INV_0492);
    let inv_g = _mm256_set1_pd(INV_0587);
    let kr = _mm256_set1_pd(0.299);
    let kb = _mm256_set1_pd(0.114);
    let abs_mask = _mm256_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
    let inf = _mm256_set1_pd(f64::INFINITY);
    let n = src.len() / 3;
    let mut i = 0usize;
    while i + 4 <= n {
        let o = i * 3;
        unsafe {
            let y = _mm256_set_pd(src[o + 9] as f64, src[o + 6] as f64, src[o + 3] as f64, src[o] as f64);
            let u = _mm256_set_pd(src[o + 10] as f64, src[o + 7] as f64, src[o + 4] as f64, src[o + 1] as f64);
            let v = _mm256_set_pd(src[o + 11] as f64, src[o + 8] as f64, src[o + 5] as f64, src[o + 2] as f64);
            let ok_y = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(y, abs_mask), inf);
            let ok_u = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(u, abs_mask), inf);
            let ok_v = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(v, abs_mask), inf);
            if _mm256_movemask_pd(_mm256_and_pd(_mm256_and_pd(ok_y, ok_u), ok_v)) != 0xF {
                return (o, true);
            }
            let r_raw = _mm256_add_pd(y, _mm256_mul_pd(v, inv_v));
            let b_raw = _mm256_add_pd(y, _mm256_mul_pd(u, inv_u));
            let g_raw = _mm256_mul_pd(_mm256_sub_pd(_mm256_sub_pd(y, _mm256_mul_pd(kr, r_raw)), _mm256_mul_pd(kb, b_raw)), inv_g);
            let r = _mm256_min_pd(one, _mm256_max_pd(zero, r_raw));
            let g = _mm256_min_pd(one, _mm256_max_pd(zero, g_raw));
            let b = _mm256_min_pd(one, _mm256_max_pd(zero, b_raw));
            store4_f64_triples_f32(dst.as_mut_ptr().add(o), r, g, b);
        }
        i += 4;
    }
    (i * 3, false)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn yuv_f32_to_rgb_f32_neon(src: &[f32], dst: &mut [f32]) -> (usize, bool) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f64(0.0);
    let one = vdupq_n_f64(1.0);
    let inv_v = vdupq_n_f64(INV_0877);
    let inv_u = vdupq_n_f64(INV_0492);
    let inv_g = vdupq_n_f64(INV_0587);
    let kr = vdupq_n_f64(0.299);
    let kb = vdupq_n_f64(0.114);
    let n = src.len() / 3;
    let mut i = 0usize;
    while i + 2 <= n {
        let o = i * 3;
        if !src[o..o + 6].iter().all(|x| x.is_finite()) {
            return (o, true);
        }
        let y = vcombine_f64(vdup_n_f64(src[o] as f64), vdup_n_f64(src[o + 3] as f64));
        let u = vcombine_f64(vdup_n_f64(src[o + 1] as f64), vdup_n_f64(src[o + 4] as f64));
        let v = vcombine_f64(vdup_n_f64(src[o + 2] as f64), vdup_n_f64(src[o + 5] as f64));
        let r_raw = vfmaq_f64(y, v, inv_v);
        let b_raw = vfmaq_f64(y, u, inv_u);
        let g_raw = vmulq_f64(vsubq_f64(vsubq_f64(y, vmulq_f64(kr, r_raw)), vmulq_f64(kb, b_raw)), inv_g);
        let r = vminq_f64(one, vmaxq_f64(zero, r_raw));
        let g = vminq_f64(one, vmaxq_f64(zero, g_raw));
        let b = vminq_f64(one, vmaxq_f64(zero, b_raw));
        let pr = vcvt_f32_f64(r);
        let pg = vcvt_f32_f64(g);
        let pb = vcvt_f32_f64(b);
        dst[o] = vget_lane_f32::<0>(pr);
        dst[o + 1] = vget_lane_f32::<0>(pg);
        dst[o + 2] = vget_lane_f32::<0>(pb);
        dst[o + 3] = vget_lane_f32::<1>(pr);
        dst[o + 4] = vget_lane_f32::<1>(pg);
        dst[o + 5] = vget_lane_f32::<1>(pb);
        i += 2;
    }
    (i * 3, false)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rgb_u8_to_xyz_avx2(src: &[u8], dst: &mut [f32], lut: &[f64]) -> usize {
    use core::arch::x86_64::*;
    let m00 = _mm256_set1_pd(XYZ[0][0]);
    let m01 = _mm256_set1_pd(XYZ[0][1]);
    let m02 = _mm256_set1_pd(XYZ[0][2]);
    let m10 = _mm256_set1_pd(XYZ[1][0]);
    let m11 = _mm256_set1_pd(XYZ[1][1]);
    let m12 = _mm256_set1_pd(XYZ[1][2]);
    let m20 = _mm256_set1_pd(XYZ[2][0]);
    let m21 = _mm256_set1_pd(XYZ[2][1]);
    let m22 = _mm256_set1_pd(XYZ[2][2]);
    let n = src.len() / 3;
    let mut i = 0usize;
    while i + 4 <= n {
        let o = i * 3;
        unsafe {
            let r = _mm256_set_pd(lut[src[o + 9] as usize], lut[src[o + 6] as usize], lut[src[o + 3] as usize], lut[src[o] as usize]);
            let g = _mm256_set_pd(lut[src[o + 10] as usize], lut[src[o + 7] as usize], lut[src[o + 4] as usize], lut[src[o + 1] as usize]);
            let b = _mm256_set_pd(lut[src[o + 11] as usize], lut[src[o + 8] as usize], lut[src[o + 5] as usize], lut[src[o + 2] as usize]);
            let x = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(m00, r), _mm256_mul_pd(m01, g)), _mm256_mul_pd(m02, b));
            let y = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(m10, r), _mm256_mul_pd(m11, g)), _mm256_mul_pd(m12, b));
            let z = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(m20, r), _mm256_mul_pd(m21, g)), _mm256_mul_pd(m22, b));
            store4_f64_triples_f32(dst.as_mut_ptr().add(o), x, y, z);
        }
        i += 4;
    }
    i * 3
}

fn forward<S: Channel>(s: &[S], d: &mut [f32], mode: u32) -> i32 {
    if mode == 2 {
        if size_of::<S>() == 1 {
            let s_u8 = unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len()) };
            let n = s_u8.len() / 3;
            parallel_zip_rows(s_u8, d, array_chunk() * 3, array_chunk() * 3, n.div_ceil(array_chunk()), n, 131_072, |_, a, b| {
                let start = crate::simd_dispatch!(
                    avx2 => unsafe { rgb_u8_to_yuv_avx2(a, b) },
                    neon => unsafe { rgb_u8_to_yuv_neon(a, b) },
                    fallback => 0,
                );
                for (&p, q) in a[start..].as_chunks::<3>().0.iter().zip(b[start..].as_chunks_mut::<3>().0) {
                    *q = yuv(p.map(|v| (v as f64) * INV_255)).map(|v| v as f32);
                }
            });
            return 0;
        }
        if size_of::<S>() == 4 {
            let s_f32 = unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<f32>(), s.len()) };
            let n = s_f32.len() / 3;
            let invalid = AtomicBool::new(false);
            parallel_zip_rows(s_f32, d, array_chunk() * 3, array_chunk() * 3, n.div_ceil(array_chunk()), n, 131_072, |_, a, b| {
                let (start, bad) = crate::simd_dispatch!(
                    avx2 => unsafe { rgb_f32_to_yuv_avx2(a, b) },
                    fallback => (0, false),
                );
                if bad {
                    invalid.store(true, Ordering::Relaxed);
                    return;
                }
                for (&p, q) in a[start..].as_chunks::<3>().0.iter().zip(b[start..].as_chunks_mut::<3>().0) {
                    let v = p.map(f64::from);
                    if !v.iter().all(|x| x.is_finite()) {
                        invalid.store(true, Ordering::Relaxed);
                        return;
                    }
                    *q = yuv(v.map(|x| x.clamp(0.0, 1.0))).map(|x| x as f32);
                }
            });
            return if invalid.into_inner() { -2 } else { 0 };
        }
        return pixels(s, d, |p| yuv(p.map(|v| (v / S::MAXIMUM).clamp(0.0, 1.0))));
    }
    let lut = if size_of::<S>() < 4 { decode_table(size_of::<S>()) } else { &[] };
    if mode == 0 && size_of::<S>() == 1 {
        let s_u8 = unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len()) };
        let n = s_u8.len() / 3;
        parallel_zip_rows(s_u8, d, array_chunk() * 3, array_chunk() * 3, n.div_ceil(array_chunk()), n, 131_072, |_, a, b| {
            let start = crate::simd_dispatch!(
                avx2 => unsafe { rgb_u8_to_xyz_avx2(a, b, lut) },
                fallback => 0,
            );
            for (&p, q) in a[start..].as_chunks::<3>().0.iter().zip(b[start..].as_chunks_mut::<3>().0) {
                let rgb = p.map(|v| lut[v as usize]);
                *q = transform(&XYZ, rgb).map(|v| v as f32);
            }
        });
        return 0;
    }
    pixels(s, d, |p| {
        let rgb = p.map(|v| {
            if size_of::<S>() < 4 { lut[v as usize] } else { linear(v.clamp(0.0, 1.0)) }
        });
        let xyz = transform(&XYZ, rgb);
        if mode == 4 { lab(xyz) } else { xyz }
    })
}

fn inverse<D: Channel>(s: &[f32], d: &mut [D], mode: u32) -> i32 {
    if mode == 3 {
        if size_of::<D>() == 4 {
            let d_f32 = unsafe { core::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<f32>(), d.len()) };
            let n = s.len() / 3;
            let invalid = AtomicBool::new(false);
            parallel_zip_rows(s, d_f32, array_chunk() * 3, array_chunk() * 3, n.div_ceil(array_chunk()), n, 131_072, |_, a, b| {
                let (start, bad) = crate::simd_dispatch!(
                    avx2 => unsafe { yuv_f32_to_rgb_f32_avx2(a, b) },
                    neon => unsafe { yuv_f32_to_rgb_f32_neon(a, b) },
                    fallback => (0, false),
                );
                if bad {
                    invalid.store(true, Ordering::Relaxed);
                    return;
                }
                for (&p, q) in a[start..].as_chunks::<3>().0.iter().zip(b[start..].as_chunks_mut::<3>().0) {
                    let v = p.map(f64::from);
                    if !v.iter().all(|x| x.is_finite()) {
                        invalid.store(true, Ordering::Relaxed);
                        return;
                    }
                    *q = unyuv(v).map(|x| x as f32);
                }
            });
            return if invalid.into_inner() { -2 } else { 0 };
        }
        return pixels(s, d, unyuv);
    }
    pixels(s, d, |p| transform(&RGB, if mode == 5 { unlab(p) } else { p }).map(encode))
}

/// # Safety
/// Disjoint packed buffers must each span 3*pixels aligned samples of the given type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_color_space_v1(
    src: *const u8, dst: *mut u8, pixels: usize, src_bytes: usize, dst_bytes: usize, mode: u32,
) -> i32 {
    let Some(len) = pixels.checked_mul(3) else { return -1 };
    if len == 0 || mode > 5 { return -1; }
    if mode % 2 == 0 {
        if dst_bytes != 4 { return -1; }
        let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<f32>(), len) }) else { return -1 };
        match src_bytes {
            1 => unsafe { ffi_slice(src, len) }.map_or(-1, |s| forward(s, d, mode)),
            2 => unsafe { ffi_slice(src.cast::<u16>(), len) }.map_or(-1, |s| forward(s, d, mode)),
            4 => unsafe { ffi_slice(src.cast::<f32>(), len) }.map_or(-1, |s| forward(s, d, mode)),
            _ => -1,
        }
    } else {
        if src_bytes != 4 { return -1; }
        let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), len) }) else { return -1 };
        match dst_bytes {
            1 => unsafe { ffi_slice_mut(dst, len) }.map_or(-1, |d| inverse(s, d, mode)),
            2 => unsafe { ffi_slice_mut(dst.cast::<u16>(), len) }.map_or(-1, |d| inverse(s, d, mode)),
            4 => unsafe { ffi_slice_mut(dst.cast::<f32>(), len) }.map_or(-1, |d| inverse(s, d, mode)),
            _ => -1,
        }
    }
}

/// # Safety
/// Inputs span 3*pixels Lab floats each. Separate output spans pixels floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_delta_e76_v1(
    left: *const f32, right: *const f32, dst: *mut f32, pixels: usize,
) -> i32 {
    let Some(len) = pixels.checked_mul(3) else { return -1 };
    if len == 0 { return -1; }
    let Some(a) = (unsafe { ffi_slice(left, len) }) else { return -1 };
    let Some(b) = (unsafe { ffi_slice(right, len) }) else { return -1 };
    let Some(d) = (unsafe { ffi_slice_mut(dst, pixels) }) else { return -1 };
    let invalid = AtomicBool::new(false);
    parallel_zip_rows(a, d, array_chunk() * 3, array_chunk(), pixels.div_ceil(array_chunk()), pixels, 131072, |row, l, out| {
        let r = &b[row * array_chunk() * 3..][..l.len()];
        for ((x, y), v) in l.as_chunks::<3>().0.iter().zip(r.as_chunks::<3>().0).zip(out) {
            let dl = x[0] as f64 - y[0] as f64;
            let da = x[1] as f64 - y[1] as f64;
            let db = x[2] as f64 - y[2] as f64;
            *v = (dl * dl + da * da + db * db).sqrt() as f32;
            if !v.is_finite() {
                invalid.store(true, Ordering::Relaxed);
                return;
            }
        }
    });
    if invalid.into_inner() { -2 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d65_and_transfer_breakpoints() {
        let white = transform(&XYZ, [1.; 3]);
        for (x, y) in white.into_iter().zip(WHITE) { assert!((x - y).abs() < 1e-12); }
        for v in [0., 0.001, 0.04045, 0.04046, 0.1, 0.5, 1.] {
            assert!((encode(linear(v)) - v).abs() < 5e-8);
            let xyz = WHITE.map(|w| w * v);
            for (x, y) in unlab(lab(xyz)).into_iter().zip(xyz) {
                assert!((x - y).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn gray_ramp_round_trips_every_u16() {
        let source: Vec<u16> = (0..=u16::MAX).flat_map(|x| [x; 3]).collect();
        let mut intermediate = vec![0f32; source.len()];
        let mut result = vec![0u16; source.len()];
        for mode in [0, 2, 4] {
            assert_eq!(forward(&source, &mut intermediate, mode), 0);
            assert_eq!(inverse(&intermediate, &mut result, mode + 1), 0);
            assert!(result == source, "mode {mode}");
        }
    }

    #[test]
    fn rejects_bad_color_layouts() {
        let rgb = [0u8; 3];
        let mut dest = [0f32; 3];
        let dst = dest.as_mut_ptr().cast();
        unsafe {
            for (n, src_size, dst_size, mode) in [
                (0, 1, 4, 0), (usize::MAX, 1, 4, 0), (1, 1, 1, 0),
                (1, 1, 4, 1), (1, 1, 4, 6), (1, 3, 4, 0),
            ] {
                assert_eq!(mars_isp_color_space_v1(rgb.as_ptr(), dst, n, src_size, dst_size, mode), -1);
            }
        }
    }

    #[test]
    fn cie76_known_distance() {
        let a = [50.0f32, 0., 0.];
        let b = [50.0f32, -3., 4.];
        let mut out = 0f32;
        unsafe {
            assert_eq!(mars_isp_delta_e76_v1(a.as_ptr(), b.as_ptr(), &mut out, 1), 0);
        }
        assert_eq!(out, 5.);
    }
}
