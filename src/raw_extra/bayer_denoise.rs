use core::{mem::size_of, slice};
use super::cfa_subplanes_process;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn denoise_anscombe_row_avx2(
    ans: &[f32],
    o_row: &mut [f32],
    y: usize,
    sw: usize,
    inv_2h2: f32,
    white_level: f32,
) -> usize {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn fast_exp_neg(x: __m256) -> __m256 {
        unsafe {
            let log2e = _mm256_set1_ps(1.44269504);
            let max_z = _mm256_set1_ps(80.0);
            let z = _mm256_min_ps(_mm256_mul_ps(x, log2e), max_z);
            let n_f = _mm256_floor_ps(z);
            let f = _mm256_sub_ps(z, n_f);
            let c0 = _mm256_set1_ps(1.0);
            let c1 = _mm256_set1_ps(-0.6931472);
            let c2 = _mm256_set1_ps(0.2402265);
            let c3 = _mm256_set1_ps(-0.0555041);
            let poly = _mm256_add_ps(c0, _mm256_mul_ps(f, _mm256_add_ps(c1, _mm256_mul_ps(f, _mm256_add_ps(c2, _mm256_mul_ps(f, c3))))));
            let n_i = _mm256_cvtps_epi32(n_f);
            let pow2_neg_n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(127), n_i), 23));
            _mm256_mul_ps(poly, pow2_neg_n)
        }
    }

    let inv2h2_v = _mm256_set1_ps(inv_2h2);
    let eps = _mm256_set1_ps(1e-6);
    let qtr = _mm256_set1_ps(0.25);
    let c375 = _mm256_set1_ps(0.375);
    let zero = _mm256_setzero_ps();
    let wlvl = _mm256_set1_ps(white_level);

    let mut x = 2usize;
    while x + 8 <= sw - 2 {
        unsafe {
            let c = _mm256_loadu_ps(ans.as_ptr().add(y * sw + x));
            let mut sum = zero;
            let mut wsum = zero;
            for yy in y - 2..=y + 2 {
                let row_ptr = ans.as_ptr().add(yy * sw + x);
                for dx in -2isize..=2 {
                    let nb = _mm256_loadu_ps(row_ptr.offset(dx));
                    let d = _mm256_sub_ps(nb, c);
                    let w = fast_exp_neg(_mm256_mul_ps(_mm256_mul_ps(d, d), inv2h2_v));
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(nb, w));
                    wsum = _mm256_add_ps(wsum, w);
                }
            }
            let a = _mm256_div_ps(sum, _mm256_max_ps(wsum, eps));
            let lin = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_mul_ps(qtr, _mm256_mul_ps(a, a)), c375), zero), wlvl);
            _mm256_storeu_ps(o_row.as_mut_ptr().add(x), lin);
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn denoise_anscombe_row_neon(
    ans: &[f32],
    o_row: &mut [f32],
    y: usize,
    sw: usize,
    inv_2h2: f32,
    white_level: f32,
) -> usize {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn fast_exp_neg(x: float32x4_t) -> float32x4_t {
        unsafe {
            let log2e = vdupq_n_f32(1.44269504);
            let max_z = vdupq_n_f32(80.0);
            let z = vminq_f32(vmulq_f32(x, log2e), max_z);
            let n_f = vrndmq_f32(z);
            let f = vsubq_f32(z, n_f);
            let c0 = vdupq_n_f32(1.0);
            let c1 = vdupq_n_f32(-0.6931472);
            let c2 = vdupq_n_f32(0.2402265);
            let c3 = vdupq_n_f32(-0.0555041);
            let poly = vaddq_f32(c0, vmulq_f32(f, vaddq_f32(c1, vmulq_f32(f, vaddq_f32(c2, vmulq_f32(f, c3))))));
            let n_i = vcvtq_s32_f32(n_f);
            let pow2_neg_n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vsubq_s32(vdupq_n_s32(127), n_i)));
            vmulq_f32(poly, pow2_neg_n)
        }
    }

    let inv2h2_v = unsafe { vdupq_n_f32(inv_2h2) };
    let eps = unsafe { vdupq_n_f32(1e-6) };
    let qtr = unsafe { vdupq_n_f32(0.25) };
    let c375 = unsafe { vdupq_n_f32(0.375) };
    let zero = unsafe { vdupq_n_f32(0.0) };
    let wlvl = unsafe { vdupq_n_f32(white_level) };

    let mut x = 2usize;
    while x + 4 <= sw - 2 {
        unsafe {
            let c = vld1q_f32(ans.as_ptr().add(y * sw + x));
            let mut sum = zero;
            let mut wsum = zero;
            for yy in y - 2..=y + 2 {
                let row_ptr = ans.as_ptr().add(yy * sw + x);
                for dx in -2isize..=2 {
                    let nb = vld1q_f32(row_ptr.offset(dx));
                    let d = vsubq_f32(nb, c);
                    let w = fast_exp_neg(vmulq_f32(vmulq_f32(d, d), inv2h2_v));
                    sum = vaddq_f32(sum, vmulq_f32(nb, w));
                    wsum = vaddq_f32(wsum, w);
                }
            }
            let a = vdivq_f32(sum, vmaxq_f32(wsum, eps));
            let lin = vminq_f32(vmaxq_f32(vsubq_f32(vmulq_f32(qtr, vmulq_f32(a, a)), c375), zero), wlvl);
            vst1q_f32(o_row.as_mut_ptr().add(x), lin);
        }
        x += 4;
    }
    x
}

fn denoise_anscombe_subplane(plane: &[f32], sw: usize, sh: usize, strength: f32, white_level: f32) -> Vec<f32> {
    let n = sw * sh;
    let mut ans = Vec::with_capacity(n);
    for &v in plane {
        ans.push(2.0 * (v.max(0.0) + 0.375).sqrt());
    }
    // Fast 5x5 range-weighted bilateral filter in Anscombe domain (sigma_range ~ strength)
    let h = (0.85 * strength).max(0.25);
    let inv_2h2 = 0.5 / (h * h);
    let mut out = vec![0.0f32; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _use_avx2 = false;

    for y in 0..sh {
        let o_row = &mut out[y * sw..(y + 1) * sw];
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(sh - 1);
        #[allow(unused_mut)]
        let mut x_tail = 0usize;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && y >= 2 && y + 2 < sh && sw >= 12 {
            for x in 0..2 {
                let c = ans[y * sw + x];
                let (mut sum, mut wsum) = (0.0f32, 0.0f32);
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(sw - 1);
                for yy in y0..=y1 {
                    let row = &ans[yy * sw..(yy + 1) * sw];
                    for xx in x0..=x1 {
                        let d = row[xx] - c;
                        let w = (-d * d * inv_2h2).exp();
                        sum += row[xx] * w;
                        wsum += w;
                    }
                }
                let a = sum / wsum.max(1e-6);
                o_row[x] = (0.25 * a * a - 0.375).clamp(0.0, white_level);
            }
            x_tail = unsafe { denoise_anscombe_row_avx2(&ans, o_row, y, sw, inv_2h2, white_level) };
        }
        #[cfg(target_arch = "aarch64")]
        if y >= 2 && y + 2 < sh && sw >= 8 {
            for x in 0..2 {
                let c = ans[y * sw + x];
                let (mut sum, mut wsum) = (0.0f32, 0.0f32);
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(sw - 1);
                for yy in y0..=y1 {
                    let row = &ans[yy * sw..(yy + 1) * sw];
                    for xx in x0..=x1 {
                        let d = row[xx] - c;
                        let w = (-d * d * inv_2h2).exp();
                        sum += row[xx] * w;
                        wsum += w;
                    }
                }
                let a = sum / wsum.max(1e-6);
                o_row[x] = (0.25 * a * a - 0.375).clamp(0.0, white_level);
            }
            x_tail = unsafe { denoise_anscombe_row_neon(&ans, o_row, y, sw, inv_2h2, white_level) };
        }
        for x in x_tail..sw {
            let c = ans[y * sw + x];
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(sw - 1);
            for yy in y0..=y1 {
                let row = &ans[yy * sw..(yy + 1) * sw];
                for xx in x0..=x1 {
                    let d = row[xx] - c;
                    let w = (-d * d * inv_2h2).exp();
                    sum += row[xx] * w;
                    wsum += w;
                }
            }
            let a = sum / wsum.max(1e-6);
            let lin = (0.25 * a * a - 0.375).clamp(0.0, white_level);
            o_row[x] = lin;
        }
    }
    out
}

fn denoise_bayer_impl<T: Copy + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    strength: f32,
    white_level: f32,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    cfa_subplanes_process(
        buf,
        width,
        height,
        to_f32,
        |sub, sw, sh| denoise_anscombe_subplane(sub, sw, sh, strength, white_level),
        from_f32,
    );
}

/// Variance-stabilized (Anscombe) Bayer CFA denoising per sub-plane before demosaic.
///
/// # Safety
/// `raw` must be valid, writable and aligned for `width * height` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_bayer_v1(
    raw: *mut u8,
    width: usize,
    height: usize,
    strength: f32,
    white_level: f32,
    sample_bytes: usize,
) -> i32 {
    if raw.is_null()
        || width < 4
        || height < 4
        || !strength.is_finite()
        || strength <= 0.0
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    match sample_bytes {
        1 if pixels <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(raw, pixels) };
            denoise_bayer_impl(buf, width, height, strength, white_level, |v| v as f32, |v| (v + 0.5).clamp(0.0, 255.0) as u8);
            0
        }
        2 if pixels <= isize::MAX as usize / size_of::<u16>() && raw.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(raw.cast::<u16>(), pixels) };
            denoise_bayer_impl(buf, width, height, strength, white_level, |v| v as f32, |v| (v + 0.5).clamp(0.0, 65535.0) as u16);
            0
        }
        _ => -1,
    }
}

