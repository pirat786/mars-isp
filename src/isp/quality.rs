//! Full-reference metrics on matching packed images.
use crate::{ffi_slice, ffi_slice_mut, parallel_for, parallel_threads};
use std::sync::OnceLock;

type Sums = [f64; 5];

fn reduce(rows: usize, work: usize, f: impl Fn(usize, usize) -> Sums + Sync) -> Sums {
    let n = parallel_threads(rows, work, 131_072);
    if n == 1 {
        return f(0, rows);
    }
    let parts: Vec<_> = (0..n).map(|_| OnceLock::new()).collect();
    parallel_for(n, n, |i| {
        parts[i].get_or_init(|| f(rows * i / n, rows * (i + 1) / n));
    });
    let mut total = [0.; 5];
    for part in parts {
        for (sum, v) in total.iter_mut().zip(part.into_inner().unwrap()) {
            *sum += v;
        }
    }
    total
}

#[inline]
fn moments(x: f64, y: f64) -> Sums {
    [x, y, x*x, y*y, x*y]
}

// 7x7 uniform window, sample covariance. Keep only the vertical sums of one row.
fn structural<T: Copy + Into<f64> + Sync>(
    a: &[T], b: &[T], w: usize, h: usize, c: usize, peak: f64,
) -> f64 {
    let stride = w * c;
    let c1 = (0.01 * peak).powi(2);
    let c2 = (0.03 * peak).powi(2);
    let total = reduce(h - 6, a.len(), |start, end| {
        let mut cols = vec![[0.; 5]; stride];
        let mut sum = 0.;
        for y in start..end + 6 {
            for (i, col) in cols.iter_mut().enumerate() {
                let j = y * stride + i;
                if y >= start + 7 {
                    let k = j - 7 * stride;
                    for (v, old) in col.iter_mut().zip(moments(a[k].into(), b[k].into())) {
                        *v -= old;
                    }
                }
                for (v, new) in col.iter_mut().zip(moments(a[j].into(), b[j].into())) {
                    *v += new;
                }
            }
            if y < start + 6 {
                continue;
            }
            for ch in 0..c {
                let mut win = [0.; 5];
                for x in 0..w {
                    let i = x*c + ch;
                    for k in 0..5 {
                        if x >= 7 {
                            win[k] -= cols[i - 7*c][k];
                        }
                        win[k] += cols[i][k];
                    }
                    if x >= 6 {
                        let [sx, sy, xx, yy, xy] = win;
                        let mx = sx / 49.;
                        let my = sy / 49.;
                        let vx = ((xx - sx*mx) / 48.).max(0.);
                        let vy = ((yy - sy*my) / 48.).max(0.);
                        let cov = (xy - sx*my) / 48.;
                        sum += ((2.*mx*my + c1) * (2.*cov + c2))
                             / ((mx*mx + my*my + c1) * (vx + vy + c2));
                    }
                }
            }
        }
        [sum, 0., 0., 0., 0.]
    });
    total[0] / ((w - 6) * (h - 6) * c) as f64
}

#[inline]
fn luma<T: Copy + Into<f64>>(p: &[T]) -> f64 {
    if p.len() == 1 {
        p[0].into()
    } else {
        0.299*p[0].into() + 0.587*p[1].into() + 0.114*p[2].into()
    }
}

fn seam<T: Copy + Into<f64> + Sync>(
    a: &[T], b: &[T], w: usize, h: usize, c: usize,
) -> Sums {
    let diff = |i: usize| luma(&b[i..i+c]) - luma(&a[i..i+c]);
    let [bias, mae, sq, grad, _] = reduce(h, a.len(), |start, end| {
        let mut sums = [0.; 5];
        for y in start..end {
            let mut prev = 0.;
            for x in 0..w {
                let i = (y*w + x)*c;
                let d = diff(i);
                sums[0] += d;
                sums[1] += d.abs();
                sums[2] += d*d;
                if x > 0 {
                    sums[3] += (d - prev).abs();
                }
                if y > 0 {
                    sums[3] += (d - diff(i - w*c)).abs();
                }
                prev = d;
            }
        }
        sums
    });
    let n = (w*h) as f64;
    let edges = ((w-1)*h + (h-1)*w).max(1) as f64;
    [bias/n, mae/n, (sq/n).sqrt(), grad/edges, 0.]
}

trait Sample: Copy + Into<f64> + Sync {
    fn squared_error(a: &[Self], b: &[Self]) -> f64;
}

// Even the largest uint16 differences fit in u64 over a block. Integer
// accumulation lets LLVM vectorize the reduction without reassociating floats.
macro_rules! integer_sample {
    ($t:ty) => {
        impl Sample for $t {
            fn squared_error(a: &[Self], b: &[Self]) -> f64 {
                a.chunks(65536).zip(b.chunks(65536)).map(|(x, y)| {
                    x.iter().zip(y).map(|(&l, &r)| {
                        let d = u32::from(l.abs_diff(r));
                        u64::from(d*d)
                    }).sum::<u64>() as f64
                }).sum()
            }
        }
    };
}

integer_sample!(u8);
integer_sample!(u16);

impl Sample for f32 {
    fn squared_error(a: &[Self], b: &[Self]) -> f64 {
        a.iter().zip(b).map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d*d
        }).sum()
    }
}

fn measure<T: Sample>(
    a: &[T], b: &[T], w: usize, h: usize, c: usize, peak: f64, mode: u32,
) -> Sums {
    if mode == 3 {
        return seam(a, b, w, h, c);
    }
    if mode == 2 {
        return [structural(a, b, w, h, c, peak), 0., 0., 0., 0.];
    }
    let total = reduce(h, a.len(), |start, end| {
        let range = start*w*c..end*w*c;
        let sum = T::squared_error(&a[range.clone()], &b[range]);
        [sum, 0., 0., 0., 0.]
    });
    let mse = total[0] / a.len() as f64;
    let value = if mode == 0 { mse } else { 20.*peak.log10() - 10.*mse.log10() };
    [value, 0., 0., 0., 0.]
}

/// # Safety
/// Both inputs must contain w*h*c aligned samples. Output is a separate array
/// of four doubles for seam metrics or one double for scalar metrics.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_quality_v1(
    a: *const u8, b: *const u8, w: usize, h: usize, c: usize, bytes: usize,
    peak: f64, mode: u32, out: *mut f64,
) -> i32 {
    let Some(len) = w.checked_mul(h).and_then(|n| n.checked_mul(c)) else { return -1 };
    if len == 0 || !(1..=4).contains(&c) || mode > 3 || !peak.is_finite() || peak <= 0.
        || (mode == 2 && (w < 7 || h < 7)) || (mode == 3 && !matches!(c, 1 | 3))
    {
        return -1;
    }
    let n = if mode == 3 { 4 } else { 1 };
    let Some(dst) = (unsafe { ffi_slice_mut(out, n) }) else { return -1 };
    macro_rules! run {
        ($ty:ty) => {{
            let Some(x) = (unsafe { ffi_slice(a.cast::<$ty>(), len) }) else { return -1 };
            let Some(y) = (unsafe { ffi_slice(b.cast::<$ty>(), len) }) else { return -1 };
            measure(x, y, w, h, c, peak, mode)
        }};
    }
    let result = match bytes {
        1 => run!(u8),
        2 => run!(u16),
        4 => run!(f32),
        _ => return -1,
    };
    if result[..n].iter().any(|v| !v.is_finite() && !(mode == 1 && *v == f64::INFINITY)) {
        return -2;
    }
    dst.copy_from_slice(&result[..n]);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_pair() {
        let a = [0u8; 49];
        let b = [10u8; 49];
        assert_eq!(u16::squared_error(&[0; 2], &[65535; 2]), 8589672450.);
        assert_eq!(measure(&a, &b, 7, 7, 1, 100., 0)[0], 100.);
        assert_eq!(measure(&a, &b, 7, 7, 1, 100., 1)[0], 20.);
        assert_eq!(structural(&a, &b, 7, 7, 1, 100.), 1./101.);
        assert_eq!(seam(&a, &b, 7, 7, 1), [10., 10., 10., 0., 0.]);
    }

    #[test]
    fn invalid_dimensions() {
        let a = [1u8; 9];
        let mut out = 0.;
        for w in [0, 3, usize::MAX] {
            assert_eq!(unsafe {
                mars_isp_quality_v1(a.as_ptr(), a.as_ptr(), w, 3, 1, 1, 255., 2, &mut out)
            }, -1);
        }
    }
}
