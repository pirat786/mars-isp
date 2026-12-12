//! Sensor temperature interpolation, lateral color alignment and chart calibration.
use crate::{SampleConvert, ffi_slice, ffi_slice_mut, parallel_rows_mut};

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
    if a.iter().chain(b).any(|v| !v.is_finite() || *v < 0.0) { return -1; }
    let t = if high == low { 0.0 } else { ((temperature - low) / (high - low)).clamp(0.0, 1.0) };
    crate::parallel_zip_rows(a, dst, 1, 1, n, n, 131_072, |start, first, out| {
        for ((z, &x), &y) in out.iter_mut().zip(first).zip(&b[start..]) {
            *z = ((1.0 - t) * f64::from(x) + t * f64::from(y)) as f32;
        }
    });
    0
}

fn align<T: SampleConvert>(src: &[T], dst: &mut [T], w: usize, h: usize, p: &[f32]) {
    let (cx, cy) = (p[6], p[7]);
    parallel_rows_mut(dst, 3 * w, h, w * h, 65_536, |y0, block| {
        for (dy, row) in block.chunks_exact_mut(3 * w).enumerate() {
            let y = y0 + dy;
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let i = (y * w + x) * 3;
                pixel[1] = src[i + 1];
                for (channel, params) in [(0, &p[..3]), (2, &p[3..6])] {
                    let fx = x as f32 + params[0] + (x as f32 - cx) * (params[2] - 1.0);
                    let fy = y as f32 + params[1] + (y as f32 - cy) * (params[2] - 1.0);
                    let mut rgb = [T::default(); 3];
                    crate::geometry::bilinear_sample(src, w, h, 3,
                        fx.clamp(0.0, (w - 1) as f32), fy.clamp(0.0, (h - 1) as f32), &mut rgb);
                    pixel[channel] = rgb[channel];
                }
            }
        }
    });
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
        ($t:ty) => {{
            let Some(s) = (unsafe { ffi_slice(src.cast::<$t>(), n) }) else { return -1 };
            let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<$t>(), n) }) else { return -1 };
            if bytes == 4 && s.iter().any(|v| !v.to_f32().is_finite()) { return -1; }
            align(s, d, w, h, p);
        }};
    }
    match bytes { 1 => run!(u8), 2 => run!(u16), 4 => run!(f32), _ => return -1 }
    0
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
