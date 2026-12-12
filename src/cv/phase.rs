//! Translation from the normalized cross-power spectrum of two luminance images.
use super::template::{inverse_2d, rfft2d_forward_colmajor};
use crate::{checked_samples, ffi_slice, ffi_slice_mut};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{cell::RefCell, f64::consts::TAU, sync::Arc};

struct Workspace {
    w: usize,
    h: usize,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    col: Arc<dyn Fft<f32>>,
    inv_col: Arc<dyn Fft<f32>>,
    real: Vec<f32>,
    a: Vec<Complex32>,
    b: Vec<Complex32>,
    wx: Vec<f32>,
    wy: Vec<f32>,
    samples: Vec<(usize, isize, Complex32)>,
}

thread_local! {
    // At most one size per calling thread, independent of the worker pool.
    static CACHE: RefCell<Option<Workspace>> = const { RefCell::new(None) };
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5*(TAU*i as f64/(n-1) as f64).cos()) as f32).collect()
}

fn wrap(x: f64, n: usize) -> f64 {
    // Stabilize the sign of a half-period shift against f32 FFT roundoff.
    let x = if (x - x.round()).abs() < 1e-5 { x.round() } else { x };
    let n = n as f64;
    (x + n/2.).rem_euclid(n) - n/2.
}

impl Workspace {
    fn new(w: usize, h: usize) -> Self {
        let mut rows = RealFftPlanner::new();
        let mut cols = FftPlanner::new();
        let len = (w/2 + 1)*h;
        Self {
            w, h,
            forward: rows.plan_fft_forward(w),
            inverse: rows.plan_fft_inverse(w),
            col: cols.plan_fft_forward(h),
            inv_col: cols.plan_fft_inverse(h),
            real: vec![0.; w*h],
            a: vec![Complex32::default(); len],
            b: vec![Complex32::default(); len],
            wx: hann(w),
            wy: hann(h),
            samples: Vec::new(),
        }
    }

    fn transform<T: Copy + Into<f32>>(
        &mut self, src: &[T], c: usize, window: bool, first: bool,
    ) -> Result<bool, i32> {
        let mut sum = 0.;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for (v, p) in self.real.iter_mut().zip(src.chunks_exact(c)) {
            *v = if c == 1 { p[0].into() } else {
                0.299*p[0].into() + 0.587*p[1].into() + 0.114*p[2].into()
            };
            sum += f64::from(*v);
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        if !sum.is_finite() {
            return Err(-2);
        }
        let mean = sum / self.real.len() as f64;
        let span = f64::from(hi) - f64::from(lo);
        if span <= 1e-6 * mean.abs() {
            return Ok(false);
        }
        let scale = 1. / span;
        for (y, row) in self.real.chunks_exact_mut(self.w).enumerate() {
            for (x, v) in row.iter_mut().enumerate() {
                *v = ((f64::from(*v) - mean)*scale) as f32;
                if window {
                    *v *= self.wx[x]*self.wy[y];
                }
            }
        }
        let dst = if first { &mut self.a } else { &mut self.b };
        rfft2d_forward_colmajor(&mut self.real, dst, self.w, self.h,
                               self.forward.as_ref(), self.col.as_ref());
        Ok(true)
    }

    // After removing the integer translation, fit the residual phase plane
    // near the origin. Low frequencies also tolerate bilinear interpolation.
    fn refine(&self, x: usize, y: usize) -> (f64, f64) {
        let residual = crate::settings::current().residual;
        let (mut xx, mut xy, mut yy, mut xp, mut yp) = (0., 0., 0., 0., 0.);
        for &(i, j, z) in &self.samples {
            let u = i as f64 / self.w as f64;
            let v = j as f64 / self.h as f64;
            let phase = f64::from(z.arg()) / TAU + u*x as f64 + v*y as f64;
            let p = phase.round() - phase;
            if p.abs() > residual {
                continue;
            }
            xx += u*u;
            xy += u*v;
            yy += v*v;
            xp += u*p;
            yp += v*p;
        }
        let det = xx*yy - xy*xy;
        if det <= 1e-12 {
            return (0., 0.);
        }
        (((xp*yy - yp*xy)/det).clamp(-0.5, 0.5),
         ((yp*xx - xp*xy)/det).clamp(-0.5, 0.5))
    }

    fn estimate(&mut self) -> [f64; 3] {
        let (w, h) = (self.w, self.h);
        self.a[0] = Complex32::default();
        let mut strongest = 0f32;
        for (a, b) in self.a.iter_mut().zip(&self.b) {
            *a = a.conj() * b;
            strongest = strongest.max(a.norm_sqr());
        }
        let floor = strongest * 1e-16;
        for z in &mut self.a {
            let power = z.norm_sqr();
            *z = if power > floor { *z / power.sqrt() } else { Complex32::default() };
        }
        self.samples.clear();
        let opt = crate::settings::current();
        let divisor = opt.band_divisor as usize;
        let guard = opt.guard as usize;
        let ry = (h/divisor) as isize;
        for i in (0..=w/divisor).step_by(w.div_ceil(opt.grid as usize)) {
            for j in (-ry..=ry).step_by(h.div_ceil(opt.grid as usize)) {
                let z = self.a[i*h + j.rem_euclid(h as isize) as usize];
                if z.norm_sqr() > 0.5 {
                    self.samples.push((i, j, z));
                }
            }
        }
        inverse_2d(&mut self.a, &mut self.b, &mut self.real, w, h,
                   self.inverse.as_ref(), self.inv_col.as_ref());
        let (mut index, mut peak) = (0, 0f32);
        for (i, &v) in self.real.iter().enumerate() {
            if v > peak {
                index = i;
                peak = v;
            }
        }
        let (x, y) = (index % w, index / w);
        let mut other = 0f32;
        for (j, row) in self.real.chunks_exact(w).enumerate() {
            let dy = j.abs_diff(y);
            for (i, &v) in row.iter().enumerate() {
                let dx = i.abs_diff(x);
                if dx.min(w-dx) > guard || dy.min(h-dy) > guard {
                    other = other.max(v);
                }
            }
        }
        // The inverse FFT is unscaled. Penalize both weak and ambiguous peaks.
        let confidence = (f64::from(peak-other) / (w*h) as f64).clamp(0., 1.);
        if confidence < 1e-6 {
            return [0.; 3];
        }
        let (fx, fy) = self.refine(x, y);
        [wrap(x as f64 + fx, w), wrap(y as f64 + fy, h), confidence]
    }
}

/// # Safety
/// Inputs are aligned packed arrays of w*h*c samples, output is three separate doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_phase_correlate_v1(
    a: *const u8, b: *const u8, w: usize, h: usize, c: usize, bytes: usize,
    window: u32, out: *mut f64,
) -> i32 {
    let Some(n) = checked_samples(w, h, c) else { return -1 };
    if w < 8 || h < 8 || !matches!(c, 1 | 3) || window > 1
        || n > isize::MAX as usize / 16 {
        return -1;
    }
    let Some(dst) = (unsafe { ffi_slice_mut(out, 3) }) else { return -1 };
    macro_rules! run {
        ($ty:ty) => {{
            let Some(left) = (unsafe { ffi_slice(a.cast::<$ty>(), n) }) else { return -1 };
            let Some(right) = (unsafe { ffi_slice(b.cast::<$ty>(), n) }) else { return -1 };
            CACHE.with(|cell| {
                let mut cache = cell.borrow_mut();
                if cache.as_ref().is_some_and(|p| (p.w, p.h) != (w, h)) {
                    *cache = None;
                }
                let p = cache.get_or_insert_with(|| Workspace::new(w, h));
                let first = p.transform(left, c, window != 0, true)?;
                let second = p.transform(right, c, window != 0, false)?;
                Ok(if first && second { p.estimate() } else { [0.; 3] })
            })
        }};
    }
    let result: Result<[f64; 3], i32> = match bytes {
        1 => run!(u8),
        2 => run!(u16),
        4 => run!(f32),
        _ => return -1,
    };
    match result {
        Ok(values) => { dst.copy_from_slice(&values); 0 }
        Err(code) => code,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_dimensions_and_direction() {
        let mut a = [0u8; 17*19];
        let mut b = a;
        a[17*5 + 2] = 100;
        b[17*2 + 7] = 200;
        let mut out = [0.; 3];
        let status = unsafe {
            mars_isp_phase_correlate_v1(a.as_ptr(), b.as_ptr(), 17, 19, 1, 1, 0, out.as_mut_ptr())
        };
        assert_eq!(status, 0);
        assert_eq!(&out[..2], &[5., -3.]);
        assert!(out[2] > 0.99);
        assert_eq!(wrap(8. - 1e-7, 16), -8.);
    }

    #[test]
    fn invalid_or_flat() {
        let a = [0u8; 64];
        let mut out = [1.; 3];
        for (width, code) in [(usize::MAX, -1), (7, -1), (8, 0)] {
            let status = unsafe {
                mars_isp_phase_correlate_v1(a.as_ptr(), a.as_ptr(), width, 8, 1, 1, 0, out.as_mut_ptr())
            };
            assert_eq!(status, code);
        }
        assert_eq!(out, [0.; 3]);
    }
}
