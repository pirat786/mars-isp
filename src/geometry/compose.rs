use crate::{checked_samples, ffi_slice, ffi_slice_mut};

#[repr(C)]
pub struct MapStep {
    kind: u32,
    p: [f64; 9],
    width: usize,
    height: usize,
    x: *const f32,
    y: *const f32,
}

enum Step<'a> {
    Matrix([f64; 9]),
    Polar([f64; 9]),
    Map(usize, usize, &'a [f32], &'a [f32]),
}

impl Step<'_> {
    fn at(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let (u, v) = match self {
            Self::Matrix(m) => {
                let w = m[6]*x + m[7]*y + m[8];
                ((m[0]*x + m[1]*y + m[2])/w, (m[3]*x + m[4]*y + m[5])/w)
            }
            Self::Polar(p) => {
                let (s, c) = (p[4] + x*p[5]).sin_cos();
                let r = p[2] + y*p[3];
                (p[0] + r*c, p[1] + r*s)
            }
            Self::Map(w, h, mx, my) => {
                if x < 0. || y < 0. || x > (w-1) as f64 || y > (h-1) as f64 { return None; }
                let sample = |map: &[f32]| {
                    let mut out = [0.];
                    super::bilinear_sample(map, *w, *h, 1, x as f32, y as f32, &mut out);
                    out[0] as f64
                };
                (sample(mx), sample(my))
            }
        };
        (u.is_finite() && v.is_finite()).then_some((u, v))
    }
}

/// # Safety
/// Both output planes must be separate, writable and hold width*height floats.
/// Input descriptors and referenced map pairs must remain valid during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_compose_maps_v1(
    steps: *const MapStep, count: usize, width: usize, height: usize,
    mx: *mut f32, my: *mut f32,
) -> i32 {
    let Some(n) = checked_samples(width, height, 1) else { return -1 };
    let Some(desc) = (unsafe { ffi_slice(steps, count) }) else { return -1 };
    let Some(xs) = (unsafe { ffi_slice_mut(mx, n) }) else { return -1 };
    let Some(ys) = (unsafe { ffi_slice_mut(my, n) }) else { return -1 };
    let mut ops = Vec::new();
    for d in desc {
        if !d.p.iter().all(|v| v.is_finite()) { return -1; }
        ops.push(match d.kind {
            0 => Step::Matrix(d.p),
            1 => Step::Polar(d.p),
            2 => {
                let Some(m) = checked_samples(d.width, d.height, 1) else { return -1 };
                let Some(x) = (unsafe { ffi_slice(d.x, m) }) else { return -1 };
                let Some(y) = (unsafe { ffi_slice(d.y, m) }) else { return -1 };
                Step::Map(d.width, d.height, x, y)
            }
            _ => return -1,
        });
    }
    for y in 0..height {
        for x in 0..width {
            let pair = ops.iter().try_fold((x as f64, y as f64), |(u,v), op| op.at(u,v));
            let (u,v) = pair.unwrap_or((-1.,-1.));
            if u.abs() > f32::MAX as f64 || v.abs() > f32::MAX as f64 { return -1; }
            xs[y*width+x] = u as f32;
            ys[y*width+x] = v as f32;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn horizon_and_fractional_map() {
        let plane = [0., 2., 4., 6.];
        assert_eq!(Step::Map(2, 2, &plane, &plane).at(0.5, 0.25), Some((2., 2.)));
        assert_eq!(Step::Matrix([0.; 9]).at(0., 0.), None);
    }
}
