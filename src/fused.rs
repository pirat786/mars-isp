//! Single-pass camera and preprocessing operations.
use crate::{checked_samples, ffi_slice, ffi_slice_mut, parallel_rows_mut, SampleConvert};
use std::sync::atomic::{AtomicUsize, Ordering};

/// # Safety
/// Caller provides non-overlapping packed buffers of w*h*ch samples.
/// Parameters contain one black level and gain per channel, or a threshold
/// and a foreground value. Count is writable for binary thresholding.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_fused_point_v1(
    src: *const u8, dst: *mut u8, w: usize, h: usize, ch: usize, bytes: usize,
    params: *const f32, count: *mut usize,
) -> i32 {
    let Some(n) = checked_samples(w, h, ch) else { return -1 };
    if !(1..=4).contains(&ch) { return -1; }
    let binary = !count.is_null();
    let Some(p) = (unsafe { ffi_slice(params, if binary { 2 } else { ch * 2 }) }) else { return -1 };
    if !p.iter().all(|v| v.is_finite()) { return -1; }
    fn run<T: SampleConvert>(s: &[T], d: &mut [T], h: usize, ch: usize, p: &[f32], binary: bool) -> usize {
        let total = AtomicUsize::new(0);
        let stride = s.len() / h;
        parallel_rows_mut(d, stride, h, s.len()/ch, 65536, |y, block| {
            let input = &s[y * stride..][..block.len()];
            if binary {
                let mut hits = 0;
                let yes = T::from_f32(p[1]);
                for (out, v) in block.iter_mut().zip(input) {
                    let hit = v.to_f32() > p[0];
                    hits += hit as usize;
                    *out = if hit { yes } else { T::default() };
                }
                total.fetch_add(hits, Ordering::Relaxed);
            } else {
                for (out, pixel) in block.chunks_exact_mut(ch).zip(input.chunks_exact(ch)) {
                    for c in 0..ch {
                        out[c] = T::from_f32((pixel[c].to_f32() - p[c]).max(0.) * p[ch+c]);
                    }
                }
            }
        });
        total.load(Ordering::Relaxed)
    }
    macro_rules! apply {
        ($t:ty) => {{
            let Some(s) = (unsafe { ffi_slice(src.cast::<$t>(), n) }) else { return -1 };
            let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<$t>(), n) }) else { return -1 };
            run(s, d, h, ch, p, binary)
        }};
    }
    let hits = match bytes { 1 => apply!(u8), 2 => apply!(u16), _ => return -1 };
    if binary { unsafe { count.write(hits) }; }
    0
}

/// # Safety
/// Source is packed RGB8/16. Destination is separate packed RGB float32.
/// Parameters contain three scale values followed by three biases in output order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_resize_normalize_v1(
    src: *const u8, sw: usize, sh: usize, dst: *mut f32, dw: usize, dh: usize,
    bytes: usize, reverse: i32, params: *const f32,
) -> i32 {
    let Some(n) = checked_samples(sw, sh, 3) else { return -1 };
    let Some(m) = checked_samples(dw, dh, 3) else { return -1 };
    let Some(d) = (unsafe { ffi_slice_mut(dst, m) }) else { return -1 };
    let Some(p) = (unsafe { ffi_slice(params, 6) }) else { return -1 };
    if !p.iter().all(|v| v.is_finite()) { return -1; }
    fn run<T: SampleConvert>(s: &[T], sw: usize, sh: usize, d: &mut [f32],
                             dw: usize, dh: usize, reverse: bool, p: &[f32]) {
        let axis = |i: usize, len: usize, out: usize| {
            let x = ((i as f64 + 0.5) * len as f64 / out as f64 - 0.5).clamp(0., (len-1) as f64);
            let a = x as usize;
            (a * 3, (a+1).min(len-1) * 3, (x - a as f64) as f32)
        };
        let xs: Vec<_> = (0..dw).map(|x| axis(x, sw, dw)).collect();
        parallel_rows_mut(d, dw*3, dh, dw*dh, 16384, |y0, block| {
            for (dy, row) in block.chunks_exact_mut(dw*3).enumerate() {
                let (top, bottom, ty) = axis(y0+dy, sh, dh);
                let a = &s[top*sw..];
                let b = &s[bottom*sw..];
                for (out, &(l, r, tx)) in row.chunks_exact_mut(3).zip(&xs) {
                    for c in 0..3 {
                        let j = if reverse { 2-c } else { c };
                        let across = |v: &[T]| v[l+j].to_f32()*(1.-tx) + v[r+j].to_f32()*tx;
                        out[c] = (across(a)*(1.-ty) + across(b)*ty)*p[c] + p[3+c];
                    }
                }
            }
        });
    }
    match bytes {
        1 => {
            let Some(s) = (unsafe { ffi_slice(src, n) }) else { return -1 };
            run(s, sw, sh, d, dw, dh, reverse != 0, p);
        }
        2 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), n) }) else { return -1 };
            run(s, sw, sh, d, dw, dh, reverse != 0, p);
        }
        _ => return -1,
    }
    0
}
