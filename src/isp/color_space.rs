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

fn yuv([r, g, b]: [f64; 3]) -> [f64; 3] {
    let y = crate::rgb_to_y_bt601(r as f32, g as f32, b as f32) as f64;
    [y, 0.492 * (b - y), 0.877 * (r - y)]
}

fn unyuv([y, u, v]: [f64; 3]) -> [f64; 3] {
    let r = y + v / 0.877;
    let b = y + u / 0.492;
    let g = (y - 0.299 * r - 0.114 * b) / 0.587;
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

fn forward<S: Channel>(s: &[S], d: &mut [f32], mode: u32) -> i32 {
    if mode == 2 {
        return pixels(s, d, |p| yuv(p.map(|v| (v / S::MAXIMUM).clamp(0.0, 1.0))));
    }
    let lut = if size_of::<S>() < 4 { decode_table(size_of::<S>()) } else { &[] };
    pixels(s, d, |p| {
        let rgb = p.map(|v| {
            if size_of::<S>() < 4 { lut[v as usize] } else { linear(v.clamp(0.0, 1.0)) }
        });
        let xyz = transform(&XYZ, rgb);
        if mode == 4 { lab(xyz) } else { xyz }
    })
}

fn inverse<D: Channel>(s: &[f32], d: &mut [D], mode: u32) -> i32 {
    if mode == 3 { return pixels(s, d, unyuv); }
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
