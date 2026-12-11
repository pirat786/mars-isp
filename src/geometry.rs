//! Geometry, polar unwrap, resize, and strip stitching (align + feather blend).

pub(super) trait GeoSample: Copy + Default + Send + Sync {
    fn from_f32(v: f32) -> Self;
    fn to_f32(self) -> f32;
}

impl GeoSample for u8 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 255.0) as u8
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

impl GeoSample for u16 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 65535.0) as u16
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

#[inline(always)]
pub(super) fn bilinear_sample<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    out: &mut [T],
) {
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    if !(fx >= 0.0 && fy >= 0.0 && fx <= max_x && fy <= max_y) {
        for v in out.iter_mut() {
            *v = T::default();
        }
        return;
    }
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = if x0 + 1 < sw { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < sh { y0 + 1 } else { y0 };
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let row0 = y0 * sw * ch;
    let row1 = y1 * sw * ch;
    let i00 = row0 + x0 * ch;
    let i10 = row0 + x1 * ch;
    let i01 = row1 + x0 * ch;
    let i11 = row1 + x1 * ch;
    unsafe {
        for c in 0..ch {
            let v = src.get_unchecked(i00 + c).to_f32() * w00
                + src.get_unchecked(i10 + c).to_f32() * w10
                + src.get_unchecked(i01 + c).to_f32() * w01
                + src.get_unchecked(i11 + c).to_f32() * w11;
            *out.get_unchecked_mut(c) = T::from_f32(v);
        }
    }
}

#[inline(always)]
pub(super) fn bilinear_u8_fast(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    out: &mut [u8],
) {
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    if !(fx >= 0.0 && fy >= 0.0 && fx <= max_x && fy <= max_y) {
        for v in out.iter_mut() {
            *v = 0;
        }
        return;
    }
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = if x0 + 1 < sw { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < sh { y0 + 1 } else { y0 };
    let tx = ((fx - x0 as f32) * 256.0 + 0.5) as u32;
    let ty = ((fy - y0 as f32) * 256.0 + 0.5) as u32;
    let ix = 256 - tx;
    let iy = 256 - ty;
    let w00 = ix * iy;
    let w10 = tx * iy;
    let w01 = ix * ty;
    let w11 = tx * ty;
    let row0 = y0 * sw * ch;
    let row1 = y1 * sw * ch;
    let i00 = row0 + x0 * ch;
    let i10 = row0 + x1 * ch;
    let i01 = row1 + x0 * ch;
    let i11 = row1 + x1 * ch;
    unsafe {
        if ch == 3 || ch == 4 {
            let p00 = src.as_ptr().add(i00);
            let p10 = src.as_ptr().add(i10);
            let p01 = src.as_ptr().add(i01);
            let p11 = src.as_ptr().add(i11);
            let dp = out.as_mut_ptr();
            for c in 0..ch {
                let s = u32::from(*p00.add(c)) * w00
                    + u32::from(*p10.add(c)) * w10
                    + u32::from(*p01.add(c)) * w01
                    + u32::from(*p11.add(c)) * w11;
                *dp.add(c) = ((s + 32768) >> 16) as u8;
            }
        } else {
            let s = u32::from(*src.get_unchecked(i00)) * w00
                + u32::from(*src.get_unchecked(i10)) * w10
                + u32::from(*src.get_unchecked(i01)) * w01
                + u32::from(*src.get_unchecked(i11)) * w11;
            *out.get_unchecked_mut(0) = ((s + 32768) >> 16) as u8;
        }
    }
}

#[inline(always)]
unsafe fn blend4_u8_px(src: &[u8], i00: usize, dx: usize, dy: usize, w00: u32, w10: u32, w01: u32, w11: u32, ch: usize, out: *mut u8) {
    unsafe {
        let p00 = src.as_ptr().add(i00);
        let p10 = p00.add(dx);
        let p01 = p00.add(dy);
        let p11 = p01.add(dx);
        if ch == 3 || ch == 4 {
            for c in 0..ch {
                let s = u32::from(*p00.add(c)) * w00
                    + u32::from(*p10.add(c)) * w10
                    + u32::from(*p01.add(c)) * w01
                    + u32::from(*p11.add(c)) * w11;
                *out.add(c) = ((s + 32768) >> 16) as u8;
            }
        } else {
            let s = u32::from(*p00) * w00
                + u32::from(*p10) * w10
                + u32::from(*p01) * w01
                + u32::from(*p11) * w11;
            *out = ((s + 32768) >> 16) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bilinear_u8_8_avx2(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: core::arch::x86_64::__m256,
    fy: core::arch::x86_64::__m256,
    out_ptr: *mut u8,
) -> bool {
    use core::arch::x86_64::*;
    unsafe {
        let zero_f = _mm256_setzero_ps();
        let max_x = _mm256_set1_ps((sw - 1) as f32);
        let max_y = _mm256_set1_ps((sh - 1) as f32);
        let ok_x = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(fx, zero_f), _mm256_cmp_ps::<_CMP_LE_OQ>(fx, max_x));
        let ok_y = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(fy, zero_f), _mm256_cmp_ps::<_CMP_LE_OQ>(fy, max_y));
        if _mm256_movemask_ps(_mm256_and_ps(ok_x, ok_y)) != 0xFF {
            return false;
        }
        let scale256 = _mm256_set1_ps(256.0);
        let c256 = _mm256_set1_epi32(256);
        let sw_i = _mm256_set1_epi32(sw as i32);
        let ch_i = _mm256_set1_epi32(ch as i32);
        let sw_m1 = _mm256_set1_epi32((sw - 1) as i32);
        let sh_m1 = _mm256_set1_epi32((sh - 1) as i32);
        let row_step = sw * ch;

        let x0 = _mm256_cvttps_epi32(fx);
        let y0 = _mm256_cvttps_epi32(fy);
        let tx = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(fx, _mm256_cvtepi32_ps(x0)), scale256));
        let ty = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(fy, _mm256_cvtepi32_ps(y0)), scale256));
        let ix = _mm256_sub_epi32(c256, tx);
        let iy = _mm256_sub_epi32(c256, ty);
        let w00 = _mm256_mullo_epi32(ix, iy);
        let w10 = _mm256_mullo_epi32(tx, iy);
        let w01 = _mm256_mullo_epi32(ix, ty);
        let w11 = _mm256_mullo_epi32(tx, ty);
        let idx00 = _mm256_mullo_epi32(_mm256_add_epi32(_mm256_mullo_epi32(y0, sw_i), x0), ch_i);
        let dx_mask = _mm256_cmpgt_epi32(sw_m1, x0);
        let dy_mask = _mm256_cmpgt_epi32(sh_m1, y0);

        let mut i00_a = [0i32; 8];
        let mut dx_a = [0i32; 8];
        let mut dy_a = [0i32; 8];
        let mut w00_a = [0u32; 8];
        let mut w10_a = [0u32; 8];
        let mut w01_a = [0u32; 8];
        let mut w11_a = [0u32; 8];
        _mm256_storeu_si256(i00_a.as_mut_ptr().cast(), idx00);
        _mm256_storeu_si256(dx_a.as_mut_ptr().cast(), dx_mask);
        _mm256_storeu_si256(dy_a.as_mut_ptr().cast(), dy_mask);
        _mm256_storeu_si256(w00_a.as_mut_ptr().cast(), w00);
        _mm256_storeu_si256(w10_a.as_mut_ptr().cast(), w10);
        _mm256_storeu_si256(w01_a.as_mut_ptr().cast(), w01);
        _mm256_storeu_si256(w11_a.as_mut_ptr().cast(), w11);

        for k in 0..8 {
            let dx = if dx_a[k] != 0 { ch } else { 0 };
            let dy = if dy_a[k] != 0 { row_step } else { 0 };
            blend4_u8_px(
                src, i00_a[k] as usize, dx, dy,
                w00_a[k], w10_a[k], w01_a[k], w11_a[k],
                ch, out_ptr.add(k * ch),
            );
        }
        true
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn bilinear_u8_row_avx2(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    mx: &[f32],
    my: &[f32],
    out_row: &mut [u8],
) -> usize {
    use core::arch::x86_64::*;
    let dw = mx.len().min(my.len());
    let mut x = 0usize;
    while x + 8 <= dw {
        unsafe {
            let fx = _mm256_loadu_ps(mx.as_ptr().add(x));
            let fy = _mm256_loadu_ps(my.as_ptr().add(x));
            if !bilinear_u8_8_avx2(src, sw, sh, ch, fx, fy, out_row.as_mut_ptr().add(x * ch)) {
                for k in 0..8 {
                    bilinear_u8_fast(src, sw, sh, ch, mx[x + k], my[x + k], &mut out_row[(x + k) * ch..(x + k + 1) * ch]);
                }
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn polar_u8_row_avx2(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    cos_tab: &[f32],
    sin_tab: &[f32],
    cx: f32,
    cy: f32,
    rho: f32,
    out_row: &mut [u8],
) -> usize {
    use core::arch::x86_64::*;
    let ow = cos_tab.len().min(sin_tab.len());
    let cx_v = _mm256_set1_ps(cx);
    let cy_v = _mm256_set1_ps(cy);
    let rho_v = _mm256_set1_ps(rho);
    let mut x = 0usize;
    while x + 8 <= ow {
        unsafe {
            let cs = _mm256_loadu_ps(cos_tab.as_ptr().add(x));
            let sn = _mm256_loadu_ps(sin_tab.as_ptr().add(x));
            let fx = _mm256_add_ps(cx_v, _mm256_mul_ps(rho_v, cs));
            let fy = _mm256_add_ps(cy_v, _mm256_mul_ps(rho_v, sn));
            if !bilinear_u8_8_avx2(src, sw, sh, ch, fx, fy, out_row.as_mut_ptr().add(x * ch)) {
                for k in 0..8 {
                    bilinear_u8_fast(
                        src, sw, sh, ch,
                        cx + rho * cos_tab[x + k], cy + rho * sin_tab[x + k],
                        &mut out_row[(x + k) * ch..(x + k + 1) * ch],
                    );
                }
            }
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bilinear_u8_4_neon(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: core::arch::aarch64::float32x4_t,
    fy: core::arch::aarch64::float32x4_t,
    out_ptr: *mut u8,
) -> bool {
    use core::arch::aarch64::*;
    unsafe {
        let zero_f = vdupq_n_f32(0.0);
        let max_x = vdupq_n_f32((sw - 1) as f32);
        let max_y = vdupq_n_f32((sh - 1) as f32);
        let ok_x = vandq_u32(vcgeq_f32(fx, zero_f), vcleq_f32(fx, max_x));
        let ok_y = vandq_u32(vcgeq_f32(fy, zero_f), vcleq_f32(fy, max_y));
        if vminvq_u32(vandq_u32(ok_x, ok_y)) != u32::MAX {
            return false;
        }
        let scale256 = vdupq_n_f32(256.0);
        let c256 = vdupq_n_u32(256);
        let sw_u = vdupq_n_u32(sw as u32);
        let ch_u = vdupq_n_u32(ch as u32);
        let sw_m1 = vdupq_n_u32((sw - 1) as u32);
        let sh_m1 = vdupq_n_u32((sh - 1) as u32);
        let row_step = sw * ch;

        let x0 = vcvtq_u32_f32(fx);
        let y0 = vcvtq_u32_f32(fy);
        let tx = vcvtnq_u32_f32(vmulq_f32(vsubq_f32(fx, vcvtq_f32_u32(x0)), scale256));
        let ty = vcvtnq_u32_f32(vmulq_f32(vsubq_f32(fy, vcvtq_f32_u32(y0)), scale256));
        let ix = vsubq_u32(c256, tx);
        let iy = vsubq_u32(c256, ty);
        let w00 = vmulq_u32(ix, iy);
        let w10 = vmulq_u32(tx, iy);
        let w01 = vmulq_u32(ix, ty);
        let w11 = vmulq_u32(tx, ty);
        let idx00 = vmulq_u32(vmlaq_u32(x0, y0, sw_u), ch_u);
        let dx_mask = vcltq_u32(x0, sw_m1);
        let dy_mask = vcltq_u32(y0, sh_m1);

        let mut i00_a = [0u32; 4];
        let mut dx_a = [0u32; 4];
        let mut dy_a = [0u32; 4];
        let mut w00_a = [0u32; 4];
        let mut w10_a = [0u32; 4];
        let mut w01_a = [0u32; 4];
        let mut w11_a = [0u32; 4];
        vst1q_u32(i00_a.as_mut_ptr(), idx00);
        vst1q_u32(dx_a.as_mut_ptr(), dx_mask);
        vst1q_u32(dy_a.as_mut_ptr(), dy_mask);
        vst1q_u32(w00_a.as_mut_ptr(), w00);
        vst1q_u32(w10_a.as_mut_ptr(), w10);
        vst1q_u32(w01_a.as_mut_ptr(), w01);
        vst1q_u32(w11_a.as_mut_ptr(), w11);

        for k in 0..4 {
            let dx = if dx_a[k] != 0 { ch } else { 0 };
            let dy = if dy_a[k] != 0 { row_step } else { 0 };
            blend4_u8_px(
                src, i00_a[k] as usize, dx, dy,
                w00_a[k], w10_a[k], w01_a[k], w11_a[k],
                ch, out_ptr.add(k * ch),
            );
        }
        true
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn bilinear_u8_row_neon(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    mx: &[f32],
    my: &[f32],
    out_row: &mut [u8],
) -> usize {
    use core::arch::aarch64::*;
    let dw = mx.len().min(my.len());
    unsafe {
        let mut x = 0usize;
        while x + 4 <= dw {
            let fx = vld1q_f32(mx.as_ptr().add(x));
            let fy = vld1q_f32(my.as_ptr().add(x));
            if !bilinear_u8_4_neon(src, sw, sh, ch, fx, fy, out_row.as_mut_ptr().add(x * ch)) {
                for k in 0..4 {
                    bilinear_u8_fast(src, sw, sh, ch, mx[x + k], my[x + k], &mut out_row[(x + k) * ch..(x + k + 1) * ch]);
                }
            }
            x += 4;
        }
        x
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn polar_u8_row_neon(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    cos_tab: &[f32],
    sin_tab: &[f32],
    cx: f32,
    cy: f32,
    rho: f32,
    out_row: &mut [u8],
) -> usize {
    use core::arch::aarch64::*;
    let ow = cos_tab.len().min(sin_tab.len());
    unsafe {
        let cx_v = vdupq_n_f32(cx);
        let cy_v = vdupq_n_f32(cy);
        let rho_v = vdupq_n_f32(rho);
        let mut x = 0usize;
        while x + 4 <= ow {
            let cs = vld1q_f32(cos_tab.as_ptr().add(x));
            let sn = vld1q_f32(sin_tab.as_ptr().add(x));
            let fx = vfmaq_f32(cx_v, rho_v, cs);
            let fy = vfmaq_f32(cy_v, rho_v, sn);
            if !bilinear_u8_4_neon(src, sw, sh, ch, fx, fy, out_row.as_mut_ptr().add(x * ch)) {
                for k in 0..4 {
                    bilinear_u8_fast(
                        src, sw, sh, ch,
                        cx + rho * cos_tab[x + k], cy + rho * sin_tab[x + k],
                        &mut out_row[(x + k) * ch..(x + k + 1) * ch],
                    );
                }
            }
            x += 4;
        }
        x
    }
}

#[inline(always)]
pub(super) fn cubic_weights(t: f32) -> [f32; 4] {
    let a = -0.5f32;
    let t2 = t * t;
    let t3 = t2 * t;
    [
        a * (t3 - 2.0 * t2 + t),
        (a + 2.0) * t3 - (a + 3.0) * t2 + 1.0,
        -(a + 2.0) * t3 + (2.0 * a + 3.0) * t2 - a * t,
        a * (t2 - t3),
    ]
}

const CUBIC_LUT_Q10: [[i32; 4]; 1024] = {
    let mut tab = [[0_i32; 4]; 1024];
    let s = 1024_i64;
    let den = 2 * s * s;
    let mut k = 0_usize;
    while k < 1024 {
        let u = k as i64;
        let su = s - u;
        let w0 = ((-u * su * su) / den) as i32;
        let w1 = ((2 * s * s * s - 5 * s * u * u + 3 * u * u * u) / den) as i32;
        let w2 = ((u * (s * s + 4 * s * u - 3 * u * u)) / den) as i32;
        let w3 = (-(u * u * su) / den) as i32;
        let sum = w0 + w1 + w2 + w3;
        tab[k] = [w0, w1 + (1024 - sum), w2, w3];
        k += 1;
    }
    tab
};

#[inline(always)]
pub(super) fn bicubic_u8_fast(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    out: &mut [u8],
) {
    if !(fx >= 0.0 && fy >= 0.0 && fx <= (sw - 1) as f32 && fy <= (sh - 1) as f32) {
        out.fill(0);
        return;
    }
    let qx = (fx * 1024.0 + 0.5) as usize;
    let qy = (fy * 1024.0 + 0.5) as usize;
    let ix = (qx >> 10).min(sw - 1);
    let iy = (qy >> 10).min(sh - 1);
    let wx = unsafe { CUBIC_LUT_Q10.get_unchecked(qx & 1023) };
    let wy = unsafe { CUBIC_LUT_Q10.get_unchecked(qy & 1023) };

    unsafe {
        if ix >= 1 && ix + 2 < sw && iy >= 1 && iy + 2 < sh {
            let stride = sw * ch;
            let mut base = (iy - 1) * stride + (ix - 1) * ch;
            if ch == 3 {
                let (wx0, wx1, wx2, wx3) = (wx[0], wx[1], wx[2], wx[3]);
                let mut a0 = 0_i32;
                let mut a1 = 0_i32;
                let mut a2 = 0_i32;
                for &wyj in wy {
                    let p = src.as_ptr().add(base);
                    let r0 = i32::from(*p) * wx0 + i32::from(*p.add(3)) * wx1 + i32::from(*p.add(6)) * wx2 + i32::from(*p.add(9)) * wx3;
                    let r1 = i32::from(*p.add(1)) * wx0 + i32::from(*p.add(4)) * wx1 + i32::from(*p.add(7)) * wx2 + i32::from(*p.add(10)) * wx3;
                    let r2 = i32::from(*p.add(2)) * wx0 + i32::from(*p.add(5)) * wx1 + i32::from(*p.add(8)) * wx2 + i32::from(*p.add(11)) * wx3;
                    a0 += r0 * wyj;
                    a1 += r1 * wyj;
                    a2 += r2 * wyj;
                    base += stride;
                }
                let dp = out.as_mut_ptr();
                *dp = ((a0 + (1 << 19)) >> 20).clamp(0, 255) as u8;
                *dp.add(1) = ((a1 + (1 << 19)) >> 20).clamp(0, 255) as u8;
                *dp.add(2) = ((a2 + (1 << 19)) >> 20).clamp(0, 255) as u8;
                return;
            }
            let (wx0, wx1, wx2, wx3) = (wx[0], wx[1], wx[2], wx[3]);
            let mut a0 = 0_i32;
            for &wyj in wy {
                let p = src.as_ptr().add(base);
                let r0 = i32::from(*p) * wx0 + i32::from(*p.add(1)) * wx1 + i32::from(*p.add(2)) * wx2 + i32::from(*p.add(3)) * wx3;
                a0 += r0 * wyj;
                base += stride;
            }
            *out.get_unchecked_mut(0) = ((a0 + (1 << 19)) >> 20).clamp(0, 255) as u8;
            return;
        }

        let xs = [
            ix.saturating_sub(1),
            ix,
            (ix + 1).min(sw - 1),
            (ix + 2).min(sw - 1),
        ];
        let mut acc = [0_i32; 3];
        for (j, &wyj) in wy.iter().enumerate() {
            let y = (iy as isize + j as isize - 1).clamp(0, sh as isize - 1) as usize;
            let row = y * sw * ch;
            let mut r_acc = [0_i32; 3];
            for (i, &wxi) in wx.iter().enumerate() {
                let idx = row + xs[i] * ch;
                for c in 0..ch {
                    r_acc[c] += i32::from(*src.get_unchecked(idx + c)) * wxi;
                }
            }
            for c in 0..ch {
                acc[c] += r_acc[c] * wyj;
            }
        }
        for c in 0..ch {
            *out.get_unchecked_mut(c) = ((acc[c] + (1 << 19)) >> 20).clamp(0, 255) as u8;
        }
    }
}

#[inline(always)]
pub(super) fn bicubic_sample<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    out: &mut [T],
) {
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    if !(fx >= 0.0 && fy >= 0.0 && fx <= max_x && fy <= max_y) {
        out.fill(T::default());
        return;
    }
    let ix = fx.floor() as isize;
    let iy = fy.floor() as isize;
    let wx = cubic_weights(fx - ix as f32);
    let wy = cubic_weights(fy - iy as f32);

    unsafe {
        if ix >= 1 && ix + 2 < sw as isize && iy >= 1 && iy + 2 < sh as isize {
            let x0 = (ix - 1) as usize;
            let y0 = (iy - 1) as usize;
            let stride = sw * ch;
            let mut base = y0 * stride + x0 * ch;
            if ch == 3 {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let wx0 = wx[0];
                let wx1 = wx[1];
                let wx2 = wx[2];
                let wx3 = wx[3];
                for &wyj in &wy {
                    let p = src.as_ptr().add(base);
                    let r0 = (*p).to_f32() * wx0 + (*p.add(3)).to_f32() * wx1 + (*p.add(6)).to_f32() * wx2 + (*p.add(9)).to_f32() * wx3;
                    let r1 = (*p.add(1)).to_f32() * wx0 + (*p.add(4)).to_f32() * wx1 + (*p.add(7)).to_f32() * wx2 + (*p.add(10)).to_f32() * wx3;
                    let r2 = (*p.add(2)).to_f32() * wx0 + (*p.add(5)).to_f32() * wx1 + (*p.add(8)).to_f32() * wx2 + (*p.add(11)).to_f32() * wx3;
                    a0 += r0 * wyj;
                    a1 += r1 * wyj;
                    a2 += r2 * wyj;
                    base += stride;
                }
                *out.get_unchecked_mut(0) = T::from_f32(a0);
                *out.get_unchecked_mut(1) = T::from_f32(a1);
                *out.get_unchecked_mut(2) = T::from_f32(a2);
                return;
            }
            let mut acc = 0.0f32;
            for &wyj in &wy {
                let p = src.as_ptr().add(base);
                let r = (*p).to_f32() * wx[0] + (*p.add(1)).to_f32() * wx[1] + (*p.add(2)).to_f32() * wx[2] + (*p.add(3)).to_f32() * wx[3];
                acc += r * wyj;
                base += stride;
            }
            *out.get_unchecked_mut(0) = T::from_f32(acc);
            return;
        }

        let xs = [
            (ix - 1).clamp(0, sw as isize - 1) as usize,
            ix.clamp(0, sw as isize - 1) as usize,
            (ix + 1).clamp(0, sw as isize - 1) as usize,
            (ix + 2).clamp(0, sw as isize - 1) as usize,
        ];
        let mut acc = [0.0f32; 3];
        for (j, &wyj) in wy.iter().enumerate() {
            let y = (iy + j as isize - 1).clamp(0, sh as isize - 1) as usize;
            let row = y * sw * ch;
            let mut r_acc = [0.0f32; 3];
            for (i, &wxi) in wx.iter().enumerate() {
                let idx = row + xs[i] * ch;
                for c in 0..ch {
                    r_acc[c] += src.get_unchecked(idx + c).to_f32() * wxi;
                }
            }
            for c in 0..ch {
                acc[c] += r_acc[c] * wyj;
            }
        }
        for c in 0..ch {
            *out.get_unchecked_mut(c) = T::from_f32(acc[c]);
        }
    }
}

#[inline(always)]
pub(super) fn sample_nearest<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    border_mode: i32,
    border_val: T,
    out: &mut [T],
) {
    let mut ix = fx.round() as isize;
    let mut iy = fy.round() as isize;
    if ix < 0 || iy < 0 || ix >= sw as isize || iy >= sh as isize {
        if border_mode == 1 {
            ix = ix.clamp(0, sw as isize - 1);
            iy = iy.clamp(0, sh as isize - 1);
        } else {
            out.fill(border_val);
            return;
        }
    }
    let idx = (iy as usize * sw + ix as usize) * ch;
    out.copy_from_slice(&src[idx..idx + ch]);
}


mod optics_maps;
mod warp;
mod resize_stitch;

pub use optics_maps::{mars_isp_fisheye_maps_v1, mars_isp_polar_maps_v1};
pub use warp::{
    mars_isp_crop_v1, mars_isp_flip_v1, mars_isp_pad_v1, mars_isp_polar_unwrap_v1,
    mars_isp_remap_v1, mars_isp_rotate90_v1, mars_isp_rotate_v1, mars_isp_transpose_v1,
};
pub use resize_stitch::{mars_isp_align_sad_v1, mars_isp_blend_feather_v1, mars_isp_resize_v1};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remap_and_resize_and_polar_unwrap_work() {
        let src = vec![100u8; 16 * 16 * 3];
        let mut dst = vec![0u8; 8 * 8 * 3];
        let mx = vec![4.0f32; 8 * 8];
        let my = vec![4.0f32; 8 * 8];
        unsafe {
            assert_eq!(mars_isp_remap_v1(src.as_ptr(), 16, 16, dst.as_mut_ptr(), 8, 8, mx.as_ptr(), my.as_ptr(), 3, 1, 1, 0, 0), 0);
        }
        assert_eq!(dst[0], 100);

        let mut resized = vec![0u8; 8 * 8 * 3];
        unsafe {
            assert_eq!(mars_isp_resize_v1(src.as_ptr(), 16, 16, resized.as_mut_ptr(), 8, 8, 3, 1, 1), 0);
        }
        assert_eq!(resized[0], 100);

        let mut pan = vec![0u8; 32 * 4 * 3];
        unsafe {
            assert_eq!(mars_isp_polar_unwrap_v1(src.as_ptr(), 16, 16, pan.as_mut_ptr(), 32, 4, 8.0, 8.0, 2.0, 6.0, 0.0, std::f32::consts::TAU, 3, 1, 1, 0), 0);
        }
        assert_eq!(pan[0], 100);

        let mut rot = vec![0u8; 16 * 16 * 3];
        unsafe {
            assert_eq!(mars_isp_rotate_v1(src.as_ptr(), 16, 16, rot.as_mut_ptr(), 16, 16, 45.0, 7.5, 7.5, 1.0, 3, 1, 0), 0);
        }
        assert_eq!(rot[8 * 16 * 3 + 8 * 3], 100);

        let small = [1u8, 2, 3, 4, 5, 6]; // 3x2 (w=3, h=2)
        let mut r90 = [0u8; 6];
        let mut r180 = [0u8; 6];
        let mut r270 = [0u8; 6];
        let mut r0 = [0u8; 6];
        unsafe {
            assert_eq!(mars_isp_rotate90_v1(small.as_ptr(), r0.as_mut_ptr(), 3, 2, 1, 1, 0), 0);
            assert_eq!(mars_isp_rotate90_v1(small.as_ptr(), r90.as_mut_ptr(), 3, 2, 1, 1, 1), 0);
            assert_eq!(mars_isp_rotate90_v1(small.as_ptr(), r180.as_mut_ptr(), 3, 2, 1, 1, 2), 0);
            assert_eq!(mars_isp_rotate90_v1(small.as_ptr(), r270.as_mut_ptr(), 3, 2, 1, 1, 3), 0);
        }
        assert_eq!(r0, small);
        assert_eq!(r90, [3, 6, 2, 5, 1, 4]);
        assert_eq!(r180, [6, 5, 4, 3, 2, 1]);
        assert_eq!(r270, [4, 1, 5, 2, 6, 3]);
    }

    #[test]
    fn align_sad_and_feather_blend_work() {
        let (w, h) = (64, 16);
        let mut full = vec![0u8; 96 * h];
        for y in 0..h {
            for x in 0..96 {
                full[y * 96 + x] = ((x * 7 + y * 13) & 0xFF) as u8;
            }
        }
        let mut left = vec![0u8; w * h];
        let mut right = vec![0u8; w * h];
        for y in 0..h {
            left[y * w..(y + 1) * w].copy_from_slice(&full[y * 96..y * 96 + w]);
            right[y * w..(y + 1) * w].copy_from_slice(&full[y * 96 + 32..y * 96 + 32 + w]);
        }
        let (mut dx, mut dy, mut conf) = (0i32, 0i32, 0.0f32);
        unsafe {
            assert_eq!(
                mars_isp_align_sad_v1(left.as_ptr(), w, h, right.as_ptr(), w, h, 1, 16, 48, 2, 1, &mut dx, &mut dy, &mut conf),
                0
            );
        }
        assert_eq!((dx, dy), (32, 0));
        assert!(conf > 0.99);

        let mut blended = vec![0u8; 96 * h];
        unsafe {
            assert_eq!(
                mars_isp_blend_feather_v1(left.as_ptr(), w, h, right.as_ptr(), w, h, blended.as_mut_ptr(), 96, h, 32, 0, 1, 1),
                0
            );
        }
        assert_eq!(blended, full);
    }
}
