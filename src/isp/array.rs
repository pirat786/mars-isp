//! Parallel array compute primitives replacing slow single-threaded NumPy operations on large frames.
use crate::{ffi_slice, ffi_slice_mut, parallel_for, parallel_threads, parallel_zip_rows};

const CHUNK: usize = 65_536;

/// Element-wise `|a - b|` for `u8`, `u16`, or `f32` buffers in parallel.
///
/// # Safety
/// `a`, `b`, and `dst` must be valid, aligned for `sample_bytes`, and `dst` must not alias `a` or `b`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_absdiff_v1(
    a: *const u8,
    b: *const u8,
    dst: *mut u8,
    len: usize,
    sample_bytes: usize,
) -> i32 {
    if len == 0 {
        return -1;
    }
    let rows = len.div_ceil(CHUNK);
    match sample_bytes {
        1 => {
            let (Some(sa), Some(sb), Some(d)) = (
                unsafe { ffi_slice(a, len) },
                unsafe { ffi_slice(b, len) },
                unsafe { ffi_slice_mut(dst, len) },
            ) else {
                return -1;
            };
            parallel_zip_rows(sa, d, CHUNK, CHUNK, rows, len, 131_072, |r0, ca, cd| {
                let cb = &sb[r0 * CHUNK..r0 * CHUNK + ca.len()];
                for ((&va, &vb), out) in ca.iter().zip(cb.iter()).zip(cd.iter_mut()) {
                    *out = va.abs_diff(vb);
                }
            });
            0
        }
        2 => {
            let (Some(sa), Some(sb), Some(d)) = (
                unsafe { ffi_slice(a.cast::<u16>(), len) },
                unsafe { ffi_slice(b.cast::<u16>(), len) },
                unsafe { ffi_slice_mut(dst.cast::<u16>(), len) },
            ) else {
                return -1;
            };
            parallel_zip_rows(sa, d, CHUNK, CHUNK, rows, len, 131_072, |r0, ca, cd| {
                let cb = &sb[r0 * CHUNK..r0 * CHUNK + ca.len()];
                for ((&va, &vb), out) in ca.iter().zip(cb.iter()).zip(cd.iter_mut()) {
                    *out = va.abs_diff(vb);
                }
            });
            0
        }
        4 => {
            let (Some(sa), Some(sb), Some(d)) = (
                unsafe { ffi_slice(a.cast::<f32>(), len) },
                unsafe { ffi_slice(b.cast::<f32>(), len) },
                unsafe { ffi_slice_mut(dst.cast::<f32>(), len) },
            ) else {
                return -1;
            };
            parallel_zip_rows(sa, d, CHUNK, CHUNK, rows, len, 131_072, |r0, ca, cd| {
                let cb = &sb[r0 * CHUNK..r0 * CHUNK + ca.len()];
                for ((&va, &vb), out) in ca.iter().zip(cb.iter()).zip(cd.iter_mut()) {
                    *out = (va - vb).abs();
                }
            });
            0
        }
        _ => -1,
    }
}

/// Element-wise `a * alpha + b * beta + gamma` (clamped for `u8`/`u16`) in parallel.
///
/// # Safety
/// `a`, `b`, and `dst` must be valid, aligned for `sample_bytes`, and `dst` must not alias `a` or `b`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_add_weighted_v1(
    a: *const u8,
    b: *const u8,
    dst: *mut u8,
    len: usize,
    alpha: f32,
    beta: f32,
    gamma: f32,
    sample_bytes: usize,
) -> i32 {
    if len == 0 {
        return -1;
    }
    let rows = len.div_ceil(CHUNK);
    match sample_bytes {
        1 => {
            let (Some(sa), Some(sb), Some(d)) = (
                unsafe { ffi_slice(a, len) },
                unsafe { ffi_slice(b, len) },
                unsafe { ffi_slice_mut(dst, len) },
            ) else {
                return -1;
            };
            parallel_zip_rows(sa, d, CHUNK, CHUNK, rows, len, 131_072, |r0, ca, cd| {
                let cb = &sb[r0 * CHUNK..r0 * CHUNK + ca.len()];
                for ((&va, &vb), out) in ca.iter().zip(cb.iter()).zip(cd.iter_mut()) {
                    let v = f32::from(va) * alpha + f32::from(vb) * beta + gamma;
                    *out = v.round().clamp(0.0, 255.0) as u8;
                }
            });
            0
        }
        2 => {
            let (Some(sa), Some(sb), Some(d)) = (
                unsafe { ffi_slice(a.cast::<u16>(), len) },
                unsafe { ffi_slice(b.cast::<u16>(), len) },
                unsafe { ffi_slice_mut(dst.cast::<u16>(), len) },
            ) else {
                return -1;
            };
            parallel_zip_rows(sa, d, CHUNK, CHUNK, rows, len, 131_072, |r0, ca, cd| {
                let cb = &sb[r0 * CHUNK..r0 * CHUNK + ca.len()];
                for ((&va, &vb), out) in ca.iter().zip(cb.iter()).zip(cd.iter_mut()) {
                    let v = f32::from(va) * alpha + f32::from(vb) * beta + gamma;
                    *out = v.round().clamp(0.0, 65535.0) as u16;
                }
            });
            0
        }
        4 => {
            let (Some(sa), Some(sb), Some(d)) = (
                unsafe { ffi_slice(a.cast::<f32>(), len) },
                unsafe { ffi_slice(b.cast::<f32>(), len) },
                unsafe { ffi_slice_mut(dst.cast::<f32>(), len) },
            ) else {
                return -1;
            };
            parallel_zip_rows(sa, d, CHUNK, CHUNK, rows, len, 131_072, |r0, ca, cd| {
                let cb = &sb[r0 * CHUNK..r0 * CHUNK + ca.len()];
                for ((&va, &vb), out) in ca.iter().zip(cb.iter()).zip(cd.iter_mut()) {
                    *out = va * alpha + vb * beta + gamma;
                }
            });
            0
        }
        _ => -1,
    }
}

trait ScaleIn: Copy + Sync {
    fn to_f32(self) -> f32;
}
impl ScaleIn for u8 {
    #[inline(always)]
    fn to_f32(self) -> f32 { f32::from(self) }
}
impl ScaleIn for u16 {
    #[inline(always)]
    fn to_f32(self) -> f32 { f32::from(self) }
}
impl ScaleIn for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 { self }
}

trait ScaleOut: Copy + Send {
    fn from_f32_clamped(v: f32, lo: f32, hi: f32) -> Self;
}
impl ScaleOut for u8 {
    #[inline(always)]
    fn from_f32_clamped(v: f32, lo: f32, hi: f32) -> Self {
        v.clamp(lo, hi).round().clamp(0.0, 255.0) as u8
    }
}
impl ScaleOut for u16 {
    #[inline(always)]
    fn from_f32_clamped(v: f32, lo: f32, hi: f32) -> Self {
        v.clamp(lo, hi).round().clamp(0.0, 65535.0) as u16
    }
}
impl ScaleOut for f32 {
    #[inline(always)]
    fn from_f32_clamped(v: f32, lo: f32, hi: f32) -> Self {
        v.clamp(lo, hi)
    }
}

fn scale_clamp_typed<S: ScaleIn, D: ScaleOut>(
    src: &[S],
    dst: &mut [D],
    gain: f32,
    bias: f32,
    lo: f32,
    hi: f32,
) {
    let len = src.len();
    let rows = len.div_ceil(CHUNK);
    parallel_zip_rows(src, dst, CHUNK, CHUNK, rows, len, 131_072, |_, sc, dc| {
        for (&s, d) in sc.iter().zip(dc.iter_mut()) {
            *d = D::from_f32_clamped(s.to_f32() * gain + bias, lo, hi);
        }
    });
}

/// Fused `(src * gain + bias).clamp(lo, hi)` with optional dtype conversion (`1`=`u8`, `2`=`u16`, `4`=`f32`).
///
/// # Safety
/// `src` and `dst` must be valid, aligned for their respective element sizes, and disjoint for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_scale_clamp_v1(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    gain: f32,
    bias: f32,
    lo: f32,
    hi: f32,
    src_bytes: usize,
    dst_bytes: usize,
) -> i32 {
    if len == 0 || lo > hi {
        return -1;
    }
    unsafe {
        match (src_bytes, dst_bytes) {
            (1, 1) => {
                let (Some(s), Some(d)) = (ffi_slice(src, len), ffi_slice_mut(dst, len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (1, 2) => {
                let (Some(s), Some(d)) = (ffi_slice(src, len), ffi_slice_mut(dst.cast::<u16>(), len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (1, 4) => {
                let (Some(s), Some(d)) = (ffi_slice(src, len), ffi_slice_mut(dst.cast::<f32>(), len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (2, 1) => {
                let (Some(s), Some(d)) = (ffi_slice(src.cast::<u16>(), len), ffi_slice_mut(dst, len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (2, 2) => {
                let (Some(s), Some(d)) = (ffi_slice(src.cast::<u16>(), len), ffi_slice_mut(dst.cast::<u16>(), len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (2, 4) => {
                let (Some(s), Some(d)) = (ffi_slice(src.cast::<u16>(), len), ffi_slice_mut(dst.cast::<f32>(), len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (4, 1) => {
                let (Some(s), Some(d)) = (ffi_slice(src.cast::<f32>(), len), ffi_slice_mut(dst, len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (4, 2) => {
                let (Some(s), Some(d)) = (ffi_slice(src.cast::<f32>(), len), ffi_slice_mut(dst.cast::<u16>(), len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            (4, 4) => {
                let (Some(s), Some(d)) = (ffi_slice(src.cast::<f32>(), len), ffi_slice_mut(dst.cast::<f32>(), len)) else { return -1; };
                scale_clamp_typed(s, d, gain, bias, lo, hi);
            }
            _ => return -1,
        }
    }
    0
}

/// Apply 1D lookup table (`u8` -> `256` entries, `u16` -> `65536` entries) to `u8`/`u16` output in parallel.
///
/// # Safety
/// `src`, `dst`, and `lut` must be valid, aligned, and disjoint for `len` and `lut_len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_apply_lut_v1(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    lut: *const u8,
    lut_len: usize,
    src_bytes: usize,
    dst_bytes: usize,
) -> i32 {
    if len == 0 {
        return -1;
    }
    let rows = len.div_ceil(CHUNK);
    unsafe {
        match (src_bytes, dst_bytes) {
            (1, 1) if lut_len >= 256 => {
                let (Some(s), Some(d), Some(l)) = (ffi_slice(src, len), ffi_slice_mut(dst, len), ffi_slice(lut, 256)) else { return -1; };
                parallel_zip_rows(s, d, CHUNK, CHUNK, rows, len, 131_072, |_, sc, dc| {
                    for (&v, out) in sc.iter().zip(dc.iter_mut()) {
                        *out = l[usize::from(v)];
                    }
                });
            }
            (1, 2) if lut_len >= 256 => {
                let (Some(s), Some(d), Some(l)) = (ffi_slice(src, len), ffi_slice_mut(dst.cast::<u16>(), len), ffi_slice(lut.cast::<u16>(), 256)) else { return -1; };
                parallel_zip_rows(s, d, CHUNK, CHUNK, rows, len, 131_072, |_, sc, dc| {
                    for (&v, out) in sc.iter().zip(dc.iter_mut()) {
                        *out = l[usize::from(v)];
                    }
                });
            }
            (2, 1) if lut_len >= 65_536 => {
                let (Some(s), Some(d), Some(l)) = (ffi_slice(src.cast::<u16>(), len), ffi_slice_mut(dst, len), ffi_slice(lut, 65_536)) else { return -1; };
                parallel_zip_rows(s, d, CHUNK, CHUNK, rows, len, 131_072, |_, sc, dc| {
                    for (&v, out) in sc.iter().zip(dc.iter_mut()) {
                        *out = l[usize::from(v)];
                    }
                });
            }
            (2, 2) if lut_len >= 65_536 => {
                let (Some(s), Some(d), Some(l)) = (ffi_slice(src.cast::<u16>(), len), ffi_slice_mut(dst.cast::<u16>(), len), ffi_slice(lut.cast::<u16>(), 65_536)) else { return -1; };
                parallel_zip_rows(s, d, CHUNK, CHUNK, rows, len, 131_072, |_, sc, dc| {
                    for (&v, out) in sc.iter().zip(dc.iter_mut()) {
                        *out = l[usize::from(v)];
                    }
                });
            }
            _ => return -1,
        }
    }
    0
}

/// Compute `median` and `MAD` (`median(|x - median|)`) of a `f32` array via `select_nth_unstable`.
///
/// # Safety
/// `src` must be valid for `len` `f32` values; `out_med` and `out_mad` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_median_mad_f32_v1(
    src: *const f32,
    len: usize,
    out_med: *mut f32,
    out_mad: *mut f32,
) -> i32 {
    if len == 0 || out_med.is_null() || out_mad.is_null() {
        return -1;
    }
    let Some(s) = (unsafe { ffi_slice(src, len) }) else {
        return -1;
    };
    let mut buf: Vec<f32> = s.iter().copied().filter(|v| v.is_finite()).collect();
    if buf.is_empty() {
        return -1;
    }
    let n = buf.len();
    let mid = n / 2;
    let (_, &mut hi, _) = buf.select_nth_unstable_by(mid, f32::total_cmp);
    let med = if n % 2 == 1 {
        hi
    } else {
        let lo = buf[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lo + hi)
    };
    for v in &mut buf {
        *v = (*v - med).abs();
    }
    let (_, &mut m_hi, _) = buf.select_nth_unstable_by(mid, f32::total_cmp);
    let mad = if n % 2 == 1 {
        m_hi
    } else {
        let m_lo = buf[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        0.5 * (m_lo + m_hi)
    };
    unsafe {
        *out_med = med;
        *out_mad = mad;
    }
    0
}

fn split_typed<T: Copy + Send + Sync>(src: &[T], planes: &mut [&mut [T]], pixels: usize, ch: usize) {
    let threads = parallel_threads(pixels.div_ceil(CHUNK), pixels, 65_536);
    let per = pixels.div_ceil(threads);
    let p_addrs: Vec<usize> = planes.iter_mut().map(|p| p.as_mut_ptr() as usize).collect();
    let p_addrs_ref = &p_addrs;
    parallel_for(threads, threads, |t_idx| {
        let start = t_idx * per;
        if start >= pixels {
            return;
        }
        let end = (start + per).min(pixels);
        let cnt = end - start;
        let s_slice = &src[start * ch..end * ch];
        if ch == 3 {
            let p0 = unsafe { core::slice::from_raw_parts_mut((p_addrs_ref[0] as *mut T).add(start), cnt) };
            let p1 = unsafe { core::slice::from_raw_parts_mut((p_addrs_ref[1] as *mut T).add(start), cnt) };
            let p2 = unsafe { core::slice::from_raw_parts_mut((p_addrs_ref[2] as *mut T).add(start), cnt) };
            for i in 0..cnt {
                p0[i] = s_slice[i * 3];
                p1[i] = s_slice[i * 3 + 1];
                p2[i] = s_slice[i * 3 + 2];
            }
        } else {
            let p0 = unsafe { core::slice::from_raw_parts_mut((p_addrs_ref[0] as *mut T).add(start), cnt) };
            let p1 = unsafe { core::slice::from_raw_parts_mut((p_addrs_ref[1] as *mut T).add(start), cnt) };
            let p2 = unsafe { core::slice::from_raw_parts_mut((p_addrs_ref[2] as *mut T).add(start), cnt) };
            let p3 = unsafe { core::slice::from_raw_parts_mut((p_addrs_ref[3] as *mut T).add(start), cnt) };
            for i in 0..cnt {
                p0[i] = s_slice[i * 4];
                p1[i] = s_slice[i * 4 + 1];
                p2[i] = s_slice[i * 4 + 2];
                p3[i] = s_slice[i * 4 + 3];
            }
        }
    });
}

fn merge_typed<T: Copy + Send + Sync>(planes: &[&[T]], dst: &mut [T], pixels: usize, ch: usize) {
    let row = CHUNK * ch;
    let rows = pixels.div_ceil(CHUNK);
    crate::parallel_rows_mut(dst, row, rows, pixels, 65_536, |r0, d_chunk| {
        let start = r0 * CHUNK;
        let cnt = d_chunk.len() / ch;
        if ch == 3 {
            let p0 = &planes[0][start..start + cnt];
            let p1 = &planes[1][start..start + cnt];
            let p2 = &planes[2][start..start + cnt];
            for i in 0..cnt {
                d_chunk[i * 3] = p0[i];
                d_chunk[i * 3 + 1] = p1[i];
                d_chunk[i * 3 + 2] = p2[i];
            }
        } else {
            let p0 = &planes[0][start..start + cnt];
            let p1 = &planes[1][start..start + cnt];
            let p2 = &planes[2][start..start + cnt];
            let p3 = &planes[3][start..start + cnt];
            for i in 0..cnt {
                d_chunk[i * 4] = p0[i];
                d_chunk[i * 4 + 1] = p1[i];
                d_chunk[i * 4 + 2] = p2[i];
                d_chunk[i * 4 + 3] = p3[i];
            }
        }
    });
}

/// Deinterleave `H x W x (3|4)` buffer into `3` or `4` contiguous `H x W` planes (`u8`/`u16`/`f32`).
///
/// # Safety
/// `src` must be valid for `pixels * channels` elements; `planes` must hold `channels` non-null, aligned, disjoint pointers of `pixels` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_split_channels_v1(
    src: *const u8,
    planes: *const *mut u8,
    pixels: usize,
    channels: usize,
    sample_bytes: usize,
) -> i32 {
    if !matches!(channels, 3 | 4) || pixels == 0 || planes.is_null() {
        return -1;
    }
    let Some(total) = pixels.checked_mul(channels) else {
        return -1;
    };
    let Some(ptrs) = (unsafe { ffi_slice(planes, channels) }) else {
        return -1;
    };
    unsafe {
        match sample_bytes {
            1 => {
                let Some(s) = ffi_slice(src, total) else { return -1; };
                let mut pl = Vec::with_capacity(channels);
                for &p in ptrs {
                    let Some(sl) = ffi_slice_mut(p, pixels) else { return -1; };
                    pl.push(sl);
                }
                split_typed(s, &mut pl, pixels, channels);
            }
            2 => {
                let Some(s) = ffi_slice(src.cast::<u16>(), total) else { return -1; };
                let mut pl = Vec::with_capacity(channels);
                for &p in ptrs {
                    let Some(sl) = ffi_slice_mut(p.cast::<u16>(), pixels) else { return -1; };
                    pl.push(sl);
                }
                split_typed(s, &mut pl, pixels, channels);
            }
            4 => {
                let Some(s) = ffi_slice(src.cast::<u32>(), total) else { return -1; };
                let mut pl = Vec::with_capacity(channels);
                for &p in ptrs {
                    let Some(sl) = ffi_slice_mut(p.cast::<u32>(), pixels) else { return -1; };
                    pl.push(sl);
                }
                split_typed(s, &mut pl, pixels, channels);
            }
            _ => return -1,
        }
    }
    0
}

/// Interleave `3` or `4` contiguous `H x W` planes into `H x W x (3|4)` (`u8`/`u16`/`f32`).
///
/// # Safety
/// `planes` must hold `channels` valid pointers of `pixels` elements; `dst` must be valid for `pixels * channels` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_merge_channels_v1(
    planes: *const *const u8,
    dst: *mut u8,
    pixels: usize,
    channels: usize,
    sample_bytes: usize,
) -> i32 {
    if !matches!(channels, 3 | 4) || pixels == 0 || planes.is_null() {
        return -1;
    }
    let Some(total) = pixels.checked_mul(channels) else {
        return -1;
    };
    let Some(ptrs) = (unsafe { ffi_slice(planes, channels) }) else {
        return -1;
    };
    unsafe {
        match sample_bytes {
            1 => {
                let Some(d) = ffi_slice_mut(dst, total) else { return -1; };
                let mut pl = Vec::with_capacity(channels);
                for &p in ptrs {
                    let Some(sl) = ffi_slice(p, pixels) else { return -1; };
                    pl.push(sl);
                }
                merge_typed(&pl, d, pixels, channels);
            }
            2 => {
                let Some(d) = ffi_slice_mut(dst.cast::<u16>(), total) else { return -1; };
                let mut pl = Vec::with_capacity(channels);
                for &p in ptrs {
                    let Some(sl) = ffi_slice(p.cast::<u16>(), pixels) else { return -1; };
                    pl.push(sl);
                }
                merge_typed(&pl, d, pixels, channels);
            }
            4 => {
                let Some(d) = ffi_slice_mut(dst.cast::<u32>(), total) else { return -1; };
                let mut pl = Vec::with_capacity(channels);
                for &p in ptrs {
                    let Some(sl) = ffi_slice(p.cast::<u32>(), pixels) else { return -1; };
                    pl.push(sl);
                }
                merge_typed(&pl, d, pixels, channels);
            }
            _ => return -1,
        }
    }
    0
}

/// Compute global `(min, max)` of a `u8`, `u16`, or `f32` buffer in parallel.
///
/// # Safety
/// `src` must be valid for `len` elements; `out_min` and `out_max` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_minmax_v1(
    src: *const u8,
    len: usize,
    sample_bytes: usize,
    out_min: *mut f64,
    out_max: *mut f64,
) -> i32 {
    if len == 0 || out_min.is_null() || out_max.is_null() {
        return -1;
    }
    let threads = parallel_threads(len.div_ceil(CHUNK), len, 131_072);
    let per = len.div_ceil(threads);
    let (mn_val, mx_val) = match sample_bytes {
        1 => {
            let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1; };
            let res: Vec<std::sync::Mutex<(u8, u8)>> = (0..threads).map(|_| std::sync::Mutex::new((255, 0))).collect();
            parallel_for(threads, threads, |t| {
                let st = t * per;
                if st >= len { return; }
                let en = (st + per).min(len);
                let (mut mn, mut mx) = (255u8, 0u8);
                for &v in &s[st..en] {
                    if v < mn { mn = v; }
                    if v > mx { mx = v; }
                }
                if let Ok(mut g) = res[t].lock() { *g = (mn, mx); }
            });
            let (mut mn, mut mx) = (255u8, 0u8);
            for m in res {
                if let Ok(g) = m.lock() {
                    if g.0 < mn { mn = g.0; }
                    if g.1 > mx { mx = g.1; }
                }
            }
            (f64::from(mn), f64::from(mx))
        }
        2 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1; };
            let res: Vec<std::sync::Mutex<(u16, u16)>> = (0..threads).map(|_| std::sync::Mutex::new((u16::MAX, 0))).collect();
            parallel_for(threads, threads, |t| {
                let st = t * per;
                if st >= len { return; }
                let en = (st + per).min(len);
                let (mut mn, mut mx) = (u16::MAX, 0u16);
                for &v in &s[st..en] {
                    if v < mn { mn = v; }
                    if v > mx { mx = v; }
                }
                if let Ok(mut g) = res[t].lock() { *g = (mn, mx); }
            });
            let (mut mn, mut mx) = (u16::MAX, 0u16);
            for m in res {
                if let Ok(g) = m.lock() {
                    if g.0 < mn { mn = g.0; }
                    if g.1 > mx { mx = g.1; }
                }
            }
            (f64::from(mn), f64::from(mx))
        }
        4 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), len) }) else { return -1; };
            let res: Vec<std::sync::Mutex<(f32, f32)>> = (0..threads).map(|_| std::sync::Mutex::new((f32::INFINITY, f32::NEG_INFINITY))).collect();
            parallel_for(threads, threads, |t| {
                let st = t * per;
                if st >= len { return; }
                let en = (st + per).min(len);
                let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in &s[st..en] {
                    if v < mn { mn = v; }
                    if v > mx { mx = v; }
                }
                if let Ok(mut g) = res[t].lock() { *g = (mn, mx); }
            });
            let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
            for m in res {
                if let Ok(g) = m.lock() {
                    if g.0 < mn { mn = g.0; }
                    if g.1 > mx { mx = g.1; }
                }
            }
            (f64::from(mn), f64::from(mx))
        }
        _ => return -1,
    };
    unsafe {
        *out_min = mn_val;
        *out_max = mx_val;
    }
    0
}

/// Compute `u8` (256 bins) or `u16` (65536 bins) histogram in parallel.
///
/// # Safety
/// `src` must be valid for `len` elements and `out_bins` must be valid for `n_bins` `u32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_histogram_v1(
    src: *const u8,
    len: usize,
    sample_bytes: usize,
    out_bins: *mut u32,
    n_bins: usize,
) -> i32 {
    if len == 0 {
        return -1;
    }
    let Some(bins) = (unsafe { ffi_slice_mut(out_bins, n_bins) }) else {
        return -1;
    };
    bins.fill(0);
    let threads = parallel_threads(len.div_ceil(CHUNK), len, 131_072);
    let per = len.div_ceil(threads);
    match sample_bytes {
        1 if n_bins >= 256 => {
            let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1; };
            let locals: Vec<std::sync::Mutex<Vec<u32>>> = (0..threads).map(|_| std::sync::Mutex::new(vec![0u32; 256])).collect();
            parallel_for(threads, threads, |t| {
                let st = t * per;
                if st >= len { return; }
                let en = (st + per).min(len);
                let mut h = [0u32; 256];
                for &v in &s[st..en] {
                    h[usize::from(v)] += 1;
                }
                if let Ok(mut g) = locals[t].lock() {
                    g.copy_from_slice(&h);
                }
            });
            for loc in locals {
                if let Ok(g) = loc.lock() {
                    for (dst, &cnt) in bins[..256].iter_mut().zip(g.iter()) {
                        *dst += cnt;
                    }
                }
            }
            0
        }
        2 if n_bins >= 65_536 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1; };
            for &v in s {
                bins[usize::from(v)] += 1;
            }
            0
        }
        _ => -1,
    }
}
