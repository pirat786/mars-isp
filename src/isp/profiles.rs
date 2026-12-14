//! Sensor temperature interpolation, lateral color alignment and chart calibration.
use crate::{SampleConvert, ffi_slice, ffi_slice_mut, parallel_rows_mut};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn interp_temp_avx2(a: &[f32], b: &[f32], dst: &mut [f32], t: f64) -> (usize, bool) {
    use core::arch::x86_64::*;
    let w0 = _mm256_set1_pd(1.0 - t);
    let w1 = _mm256_set1_pd(t);
    let zero = _mm256_setzero_pd();
    let inf = _mm256_set1_pd(f64::INFINITY);
    let mut i = 0usize;
    while i + 4 <= dst.len() {
        unsafe {
            let va = _mm256_cvtps_pd(_mm_loadu_ps(a.as_ptr().add(i)));
            let vb = _mm256_cvtps_pd(_mm_loadu_ps(b.as_ptr().add(i)));
            let ok_a = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(va, zero), _mm256_cmp_pd::<_CMP_LT_OQ>(va, inf));
            let ok_b = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(vb, zero), _mm256_cmp_pd::<_CMP_LT_OQ>(vb, inf));
            if _mm256_movemask_pd(_mm256_and_pd(ok_a, ok_b)) != 0xF {
                return (i, true);
            }
            let r = _mm256_add_pd(_mm256_mul_pd(w0, va), _mm256_mul_pd(w1, vb));
            _mm_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtpd_ps(r));
        }
        i += 4;
    }
    (i, false)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn interp_temp_neon(a: &[f32], b: &[f32], dst: &mut [f32], t: f64) -> (usize, bool) {
    use core::arch::aarch64::*;
    let w0 = vdupq_n_f64(1.0 - t);
    let w1 = vdupq_n_f64(t);
    let mut i = 0usize;
    while i + 2 <= dst.len() {
        let a0 = a[i];
        let a1 = a[i + 1];
        let b0 = b[i];
        let b1 = b[i + 1];
        if !a0.is_finite() || a0 < 0.0 || !a1.is_finite() || a1 < 0.0
            || !b0.is_finite() || b0 < 0.0 || !b1.is_finite() || b1 < 0.0
        {
            return (i, true);
        }
        let va = vcvt_f64_f32(unsafe { vld1_f32(a.as_ptr().add(i)) });
        let vb = vcvt_f64_f32(unsafe { vld1_f32(b.as_ptr().add(i)) });
        let r = vfmaq_f64(vmulq_f64(w0, va), w1, vb);
        unsafe { vst1_f32(dst.as_mut_ptr().add(i), vcvt_f32_f64(r)) };
        i += 2;
    }
    (i, false)
}

/// # Safety
/// Each input has n float samples. Output is writable and disjoint from both.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_temperature_profile_v1(
    a: *const f32, b: *const f32, dst: *mut f32, n: usize,
    low: f64, high: f64, temperature: f64,
) -> i32 {
    if n == 0 || !temperature.is_finite() || !(high - low).is_finite() || high < low {
        return -1;
    }
    let Some(a) = (unsafe { ffi_slice(a, n) }) else { return -1 };
    let Some(b) = (unsafe { ffi_slice(b, n) }) else { return -1 };
    let Some(dst) = (unsafe { ffi_slice_mut(dst, n) }) else { return -1 };
    let t = if high == low { 0.0 } else { ((temperature - low) / (high - low)).clamp(0.0, 1.0) };
    let chunk = crate::pool::array_chunk();
    let rows = n.div_ceil(chunk);
    let invalid = AtomicBool::new(false);
    crate::parallel_zip_rows(a, dst, chunk, chunk, rows, n, 131_072, |r0, first, out| {
        let b_slice = &b[r0 * chunk..r0 * chunk + out.len()];
        let (start, bad) = crate::simd_dispatch!(
            avx2 => unsafe { interp_temp_avx2(first, b_slice, out, t) },
            neon => unsafe { interp_temp_neon(first, b_slice, out, t) },
            fallback => (0, false),
        );
        if bad {
            invalid.store(true, Ordering::Relaxed);
            return;
        }
        for ((z, &x), &y) in out[start..].iter_mut().zip(&first[start..]).zip(&b_slice[start..]) {
            if !x.is_finite() || x < 0.0 || !y.is_finite() || y < 0.0 {
                invalid.store(true, Ordering::Relaxed);
                return;
            }
            *z = ((1.0 - t) * f64::from(x) + t * f64::from(y)) as f32;
        }
    });
    if invalid.into_inner() { -1 } else { 0 }
}

#[inline(always)]
fn bilinear_channel<T: SampleConvert>(src: &[T], w: usize, h: usize, ch: usize, fx: f32, fy: f32) -> T {
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let i00 = (y0 * w + x0) * 3 + ch;
    let i10 = (y0 * w + x1) * 3 + ch;
    let i01 = (y1 * w + x0) * 3 + ch;
    let i11 = (y1 * w + x1) * 3 + ch;
    T::from_f32(
        src[i00].to_f32() * w00
            + src[i10].to_f32() * w10
            + src[i01].to_f32() * w01
            + src[i11].to_f32() * w11,
    )
}

fn align<T: SampleConvert>(src: &[T], dst: &mut [T], w: usize, h: usize, p: &[f32], check_finite: bool) -> i32 {
    let (cx, cy) = (p[6], p[7]);
    let w_max = (w - 1) as f32;
    let h_max = (h - 1) as f32;
    let invalid = AtomicBool::new(false);
    parallel_rows_mut(dst, 3 * w, h, w * h, 65_536, |y0, block| {
        for (dy, row) in block.chunks_exact_mut(3 * w).enumerate() {
            let y = y0 + dy;
            let row_src = &src[y * w * 3..(y + 1) * w * 3];
            if check_finite && row_src.iter().any(|v| !v.to_f32().is_finite()) {
                invalid.store(true, Ordering::Relaxed);
                return;
            }
            let fy_r = (y as f32 + p[1] + (y as f32 - cy) * (p[2] - 1.0)).clamp(0.0, h_max);
            let fy_b = (y as f32 + p[4] + (y as f32 - cy) * (p[5] - 1.0)).clamp(0.0, h_max);
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                pixel[1] = row_src[x * 3 + 1];
                let fx_r = (x as f32 + p[0] + (x as f32 - cx) * (p[2] - 1.0)).clamp(0.0, w_max);
                let fx_b = (x as f32 + p[3] + (x as f32 - cx) * (p[5] - 1.0)).clamp(0.0, w_max);
                pixel[0] = bilinear_channel(src, w, h, 0, fx_r, fy_r);
                pixel[2] = bilinear_channel(src, w, h, 2, fx_b, fy_b);
            }
        }
    });
    if invalid.into_inner() { -1 } else { 0 }
}

/// # Safety
/// src/dst cover disjoint packed RGB frames. params contains eight floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_correct_chromatic_v1(
    src: *const u8, dst: *mut u8, w: usize, h: usize, bytes: usize, params: *const f32,
) -> i32 {
    let Some(n) = crate::checked_samples(w, h, 3) else { return -1 };
    let Some(p) = (unsafe { ffi_slice(params, 8) }) else { return -1 };
    if w.max(h) > 1 << 24 || !p.iter().all(|v| v.is_finite()) || p[2] <= 0.0 || p[5] <= 0.0 {
        return -1;
    }
    macro_rules! run {
        ($t:ty, $chk:expr) => {{
            let Some(s) = (unsafe { ffi_slice(src.cast::<$t>(), n) }) else { return -1 };
            let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<$t>(), n) }) else { return -1 };
            align(s, d, w, h, p, $chk)
        }};
    }
    match bytes { 1 => run!(u8, false), 2 => run!(u16, false), 4 => run!(f32, true), _ => -1 }
}

// Apply the same Givens rotations to the three target columns and the design matrix.
fn fit_ccm(data: &[f64]) -> Option<[f64; 9]> {
    let mut r = [[0.0_f64; 6]; 3];
    for patch in data.chunks_exact(6) {
        let mut row: [f64; 6] = patch.try_into().ok()?;
        for (k, pivot) in r.iter_mut().enumerate() {
            let norm = pivot[k].hypot(row[k]);
            if norm == 0.0 { continue; }
            let (cos, sin) = (pivot[k] / norm, row[k] / norm);
            for j in k..6 {
                let (a, b) = (pivot[j], row[j]);
                pivot[j] = cos * a + sin * b;
                row[j] = cos * b - sin * a;
            }
        }
    }
    let scale = r[0][0].max(r[1][1]).max(r[2][2]);
    let mut matrix = [0.0; 9];
    for (c, x) in matrix.chunks_exact_mut(3).enumerate() {
        for i in (0..3).rev() {
            if r[i][i] <= scale * 1e-10 { return None; }
            let residual = (i+1..3).fold(r[i][3+c], |s, j| s - r[i][j] * x[j]);
            x[i] = residual / r[i][i];
        }
    }
    matrix.iter().all(|v| v.is_finite()).then_some(matrix)
}

/// # Safety
/// data holds n rows of six doubles, out holds nine disjoint writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_fit_ccm_v1(data: *const f64, n: usize, out: *mut f64) -> i32 {
    let Some(len) = n.checked_mul(6) else { return -1 };
    let Some(data) = (unsafe { ffi_slice(data, len) }) else { return -1 };
    let Some(out) = (unsafe { ffi_slice_mut(out, 9) }) else { return -1 };
    if n < 3 || !data.iter().all(|x| x.is_finite()) { return -1; }
    let Some(matrix) = fit_ccm(data) else { return -1 };
    out.copy_from_slice(&matrix);
    0
}

#[test]
fn chart_maps_columns_to_output_rows() {
    let chart = [1.,0.,0., 1.,2.,3., 0.,1.,0., 4.,5.,6., 0.,0.,1., 7.,8.,9.];
    assert_eq!(fit_ccm(&chart), Some([1.,4.,7., 2.,5.,8., 3.,6.,9.]));
    assert!(fit_ccm(&[1.; 18]).is_none());
}

#[test]
fn temperature_endpoints_and_fractional_dn() {
    let a = [0.0, 5.0];
    let b = [2.0, 10.0];
    let mut out = [0.0; 2];
    for (t, expected) in [(-30., a), (15., [0.5, 6.25]), (31., b)] {
        let rc = unsafe {
            mars_isp_temperature_profile_v1(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 2, 10., 30., t)
        };
        assert_eq!(rc, 0);
        assert_eq!(out, expected);
    }
}
