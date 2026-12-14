//! Parallel array compute primitives replacing slow single-threaded NumPy operations on large frames.
use crate::{ffi_slice, ffi_slice_mut, parallel_for, parallel_threads, parallel_zip_rows};

use crate::pool::array_chunk;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weighted_integer_avx2<T>(
    a: &[T], b: &[T], dst: &mut [T], weights: [f32; 3],
) -> usize {
    use core::arch::x86_64::*;
    let [alpha, beta, gamma] = weights.map(|v| _mm256_set1_ps(v));
    let limit = _mm256_set1_ps(if size_of::<T>() == 1 { 255.0 } else { 65535.0 });
    let mut i = 0;
    // Called only for u8/u16 slices of equal length.
    while i + 8 <= dst.len() {
        unsafe {
            let load = |p: *const T| {
                let v = if size_of::<T>() == 1 {
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(i).cast()))
                } else {
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(i).cast()))
                };
                _mm256_cvtepi32_ps(v)
            };
            let x = _mm256_mul_ps(load(a.as_ptr()), alpha);
            let y = _mm256_mul_ps(load(b.as_ptr()), beta);
            let v = _mm256_add_ps(_mm256_add_ps(x, y), gamma);
            let clamped = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), limit);
            let rounded = crate::round_samples(clamped);
            let packed = _mm_packus_epi32(
                _mm256_castsi256_si128(rounded), _mm256_extracti128_si256::<1>(rounded),
            );
            let out = dst.as_mut_ptr().add(i);
            if size_of::<T>() == 1 {
                _mm_storel_epi64(out.cast(), _mm_packus_epi16(packed, packed));
            } else {
                _mm_storeu_si128(out.cast(), packed);
            }
        }
        i += 8;
    }
    i
}

unsafe fn binary_op<T: Copy + Send + Sync>(
    a: *const u8,
    b: *const u8,
    dst: *mut u8,
    len: usize,
    weights: Option<[f32; 3]>,
    op: impl Fn(T, T) -> T + Sync,
) -> i32 {
    let (Some(sa), Some(sb), Some(d)) = (
        unsafe { ffi_slice(a.cast::<T>(), len) },
        unsafe { ffi_slice(b.cast::<T>(), len) },
        unsafe { ffi_slice_mut(dst.cast::<T>(), len) },
    ) else {
        return -1;
    };
    let rows = len.div_ceil(array_chunk());
    let min_pixels = if weights.is_none() && size_of::<T>() == 1 {
        524_288
    } else if weights.is_none() && size_of::<T>() == 2 {
        262_144
    } else {
        131_072
    };
    parallel_zip_rows(sa, d, array_chunk(), array_chunk(), rows, len, min_pixels, |r0, ca, cd| {
        let cb = &sb[r0 * array_chunk()..r0 * array_chunk() + ca.len()];
        let first = match weights {
            Some(_weights) if size_of::<T>() <= 2 => crate::simd_dispatch!(
                avx2 => unsafe { weighted_integer_avx2(ca, cb, cd, _weights) },
                fallback => 0,
            ),
            _ => 0,
        };
        for ((&va, &vb), out) in ca[first..].iter().zip(&cb[first..]).zip(&mut cd[first..]) {
            *out = op(va, vb);
        }
    });
    0
}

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
    match sample_bytes {
        1 => unsafe { binary_op::<u8>(a, b, dst, len, None, u8::abs_diff) },
        2 => unsafe { binary_op::<u16>(a, b, dst, len, None, u16::abs_diff) },
        4 => unsafe { binary_op::<f32>(a, b, dst, len, None, |x, y| (x - y).abs()) },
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
    let weights = Some([alpha, beta, gamma]);
    let weighted = |x: f32, y: f32| x * alpha + y * beta + gamma;
    unsafe {
        match sample_bytes {
            1 => binary_op::<u8>(a, b, dst, len, weights, |x, y| weighted(x.into(), y.into()).round() as u8),
            2 => binary_op::<u16>(a, b, dst, len, weights, |x, y| weighted(x.into(), y.into()).round() as u16),
            4 => binary_op::<f32>(a, b, dst, len, None, weighted),
            _ => -1,
        }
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
    let rows = len.div_ceil(array_chunk());
    parallel_zip_rows(src, dst, array_chunk(), array_chunk(), rows, len, 131_072, |_, sc, dc| {
        for (&s, d) in sc.iter().zip(dc.iter_mut()) {
            *d = D::from_f32_clamped(s.to_f32() * gain + bias, lo, hi);
        }
    });
}

pub(super) fn map_integer<S, D, const N: usize>(
    src: &[S], dst: &mut [D], convert: impl Fn(usize) -> D + Sync,
) where S: Copy + Into<usize> + Sync, D: Copy + Send + Sync {
    let rows = src.len().div_ceil(array_chunk());
    if src.len() < N * 4 {
        parallel_zip_rows(src, dst, array_chunk(), array_chunk(), rows, src.len(), 131_072, |_, a, b| {
            for (&x, y) in a.iter().zip(b) { *y = convert(x.into()); }
        });
        return;
    }
    // Keep the 65536-entry U16 table on the heap.
    let table: Vec<_> = (0..N).map(convert).collect();
    let lut: &[D; N] = table.as_slice().try_into().unwrap();
    parallel_zip_rows(src, dst, array_chunk(), array_chunk(), rows, src.len(), 131_072, |_, a, b| {
        for (&x, y) in a.iter().zip(b) { *y = lut[x.into()]; }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clamp_u8_avx2(src: &[u8], dst: &mut [u8], lo: u8, hi: u8) -> usize {
    use core::arch::x86_64::*;
    let vlo = _mm256_set1_epi8(lo as i8);
    let vhi = _mm256_set1_epi8(hi as i8);
    let mut i = 0;
    while i + 32 <= dst.len() {
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let c = _mm256_min_epu8(_mm256_max_epu8(v, vlo), vhi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), c);
        }
        i += 32;
    }
    i
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn clamp_u8_neon(src: &[u8], dst: &mut [u8], lo: u8, hi: u8) -> usize {
    use core::arch::aarch64::*;
    let vlo = vdupq_n_u8(lo);
    let vhi = vdupq_n_u8(hi);
    let mut i = 0;
    while i + 16 <= dst.len() {
        unsafe {
            let v = vld1q_u8(src.as_ptr().add(i));
            let c = vminq_u8(vmaxq_u8(v, vlo), vhi);
            vst1q_u8(dst.as_mut_ptr().add(i), c);
        }
        i += 16;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clamp_u16_avx2(src: &[u16], dst: &mut [u16], lo: u16, hi: u16) -> usize {
    use core::arch::x86_64::*;
    let vlo = _mm256_set1_epi16(lo as i16);
    let vhi = _mm256_set1_epi16(hi as i16);
    let mut i = 0;
    while i + 16 <= dst.len() {
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let c = _mm256_min_epu16(_mm256_max_epu16(v, vlo), vhi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), c);
        }
        i += 16;
    }
    i
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn clamp_u16_neon(src: &[u16], dst: &mut [u16], lo: u16, hi: u16) -> usize {
    use core::arch::aarch64::*;
    let vlo = vdupq_n_u16(lo);
    let vhi = vdupq_n_u16(hi);
    let mut i = 0;
    while i + 8 <= dst.len() {
        unsafe {
            let v = vld1q_u16(src.as_ptr().add(i));
            let c = vminq_u16(vmaxq_u16(v, vlo), vhi);
            vst1q_u16(dst.as_mut_ptr().add(i), c);
        }
        i += 8;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clamp_f32_avx2(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) -> usize {
    use core::arch::x86_64::*;
    let vlo = _mm256_set1_ps(lo);
    let vhi = _mm256_set1_ps(hi);
    let mut i = 0;
    while i + 8 <= dst.len() {
        unsafe {
            let v = _mm256_loadu_ps(src.as_ptr().add(i));
            let c = _mm256_min_ps(vhi, _mm256_max_ps(vlo, v));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), c);
        }
        i += 8;
    }
    i
}

fn clamp_u8_fast(src: &[u8], dst: &mut [u8], lo: u8, hi: u8) {
    let chunk = array_chunk().max(65_536);
    let rows = src.len().div_ceil(chunk);
    parallel_zip_rows(src, dst, chunk, chunk, rows, src.len(), 262_144, |_, sc, dc| {
        let i = crate::simd_dispatch!(
            avx2 => unsafe { clamp_u8_avx2(sc, dc, lo, hi) },
            neon => unsafe { clamp_u8_neon(sc, dc, lo, hi) },
            fallback => 0,
        );
        for (&v, out) in sc[i..].iter().zip(&mut dc[i..]) {
            *out = v.clamp(lo, hi);
        }
    });
}

fn clamp_u16_fast(src: &[u16], dst: &mut [u16], lo: u16, hi: u16) {
    let chunk = array_chunk().max(32_768);
    let rows = src.len().div_ceil(chunk);
    parallel_zip_rows(src, dst, chunk, chunk, rows, src.len(), 131_072, |_, sc, dc| {
        let i = crate::simd_dispatch!(
            avx2 => unsafe { clamp_u16_avx2(sc, dc, lo, hi) },
            neon => unsafe { clamp_u16_neon(sc, dc, lo, hi) },
            fallback => 0,
        );
        for (&v, out) in sc[i..].iter().zip(&mut dc[i..]) {
            *out = v.clamp(lo, hi);
        }
    });
}

fn clamp_f32_fast(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    let chunk = array_chunk().max(32_768);
    let rows = src.len().div_ceil(chunk);
    parallel_zip_rows(src, dst, chunk, chunk, rows, src.len(), 131_072, |_, sc, dc| {
        let i = crate::simd_dispatch!(
            avx2 => unsafe { clamp_f32_avx2(sc, dc, lo, hi) },
            fallback => 0,
        );
        for (&v, out) in sc[i..].iter().zip(&mut dc[i..]) {
            *out = v.clamp(lo, hi);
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
    if len == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
        return -1;
    }
    let pure_clamp = gain == 1.0 && bias == 0.0;
    unsafe {
        match (src_bytes, dst_bytes) {
            (1, 1) => {
                let (Some(s), Some(d)) = (ffi_slice(src, len), ffi_slice_mut(dst, len)) else { return -1; };
                if pure_clamp && lo.fract() == 0.0 && hi.fract() == 0.0 && lo >= 0.0 && hi <= 255.0 {
                    clamp_u8_fast(s, d, lo as u8, hi as u8);
                } else {
                    map_integer::<_, _, 256>(s, d, |x| u8::from_f32_clamped(x as f32 * gain + bias, lo, hi));
                }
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
                if pure_clamp && lo.fract() == 0.0 && hi.fract() == 0.0 && lo >= 0.0 && hi <= 65535.0 {
                    clamp_u16_fast(s, d, lo as u16, hi as u16);
                } else {
                    map_integer::<_, _, 65536>(s, d, |x| u16::from_f32_clamped(x as f32 * gain + bias, lo, hi));
                }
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
                if pure_clamp {
                    clamp_f32_fast(s, d, lo, hi);
                } else {
                    scale_clamp_typed(s, d, gain, bias, lo, hi);
                }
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
    unsafe fn apply<S: Copy + Into<usize> + Sync, D: Copy + Send + Sync, const BINS: usize>(
        src: *const u8, dst: *mut u8, len: usize, lut: *const u8,
    ) -> i32 {
        let (Some(s), Some(d), Some(table)) = (unsafe {
            (ffi_slice(src.cast::<S>(), len), ffi_slice_mut(dst.cast::<D>(), len),
             ffi_slice(lut.cast::<D>(), BINS))
        }) else { return -1; };
        let table: &[D; BINS] = table.try_into().unwrap();
        let rows = len.div_ceil(array_chunk());
        parallel_zip_rows(s, d, array_chunk(), array_chunk(), rows, len, 131_072, |_, sc, dc| {
            for (&v, out) in sc.iter().zip(dc) {
                *out = table[v.into()];
            }
        });
        0
    }
    unsafe {
        match (src_bytes, dst_bytes) {
            (1, 1) if lut_len >= 256 => apply::<u8, u8, 256>(src, dst, len, lut),
            (1, 2) if lut_len >= 256 => apply::<u8, u16, 256>(src, dst, len, lut),
            (2, 1) if lut_len >= 65_536 => apply::<u16, u8, 65_536>(src, dst, len, lut),
            (2, 2) if lut_len >= 65_536 => apply::<u16, u16, 65_536>(src, dst, len, lut),
            _ => -1,
        }
    }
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
    let threads = parallel_threads(pixels.div_ceil(array_chunk()), pixels, 65_536);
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
    let row = array_chunk() * ch;
    let rows = pixels.div_ceil(array_chunk());
    crate::parallel_rows_mut(dst, row, rows, pixels, 65_536, |r0, d_chunk| {
        let start = r0 * array_chunk();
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
    unsafe fn run<T: Copy + Send + Sync>(
        src: *const u8, ptrs: &[*mut u8], pixels: usize, total: usize,
    ) -> i32 {
        let Some(image) = (unsafe { ffi_slice(src.cast::<T>(), total) }) else { return -1; };
        let mut planes = Vec::with_capacity(ptrs.len());
        for &ptr in ptrs {
            let Some(plane) = (unsafe { ffi_slice_mut(ptr.cast::<T>(), pixels) }) else { return -1; };
            planes.push(plane);
        }
        split_typed(image, &mut planes, pixels, ptrs.len());
        0
    }
    unsafe {
        match sample_bytes {
            1 => run::<u8>(src, ptrs, pixels, total),
            2 => run::<u16>(src, ptrs, pixels, total),
            4 => run::<u32>(src, ptrs, pixels, total),
            _ => -1,
        }
    }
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
    unsafe fn run<T: Copy + Send + Sync>(
        dst: *mut u8, ptrs: &[*const u8], pixels: usize, total: usize,
    ) -> i32 {
        let Some(image) = (unsafe { ffi_slice_mut(dst.cast::<T>(), total) }) else { return -1; };
        let mut planes = Vec::with_capacity(ptrs.len());
        for &ptr in ptrs {
            let Some(plane) = (unsafe { ffi_slice(ptr.cast::<T>(), pixels) }) else { return -1; };
            planes.push(plane);
        }
        merge_typed(&planes, image, pixels, ptrs.len());
        0
    }
    unsafe {
        match sample_bytes {
            1 => run::<u8>(dst, ptrs, pixels, total),
            2 => run::<u16>(dst, ptrs, pixels, total),
            4 => run::<u32>(dst, ptrs, pixels, total),
            _ => -1,
        }
    }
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
    let threads = parallel_threads(len.div_ceil(array_chunk()), len, 131_072);
    let per = len.div_ceil(threads);
    unsafe fn minmax_typed<T: Copy + PartialOrd + Send + Sync>(
        src: *const u8,
        len: usize,
        threads: usize,
        per: usize,
        init: (T, T),
        to_f64: fn(T) -> f64,
    ) -> Option<(f64, f64)> {
        let s = unsafe { ffi_slice(src.cast::<T>(), len) }?;
        let res: Vec<std::sync::Mutex<(T, T)>> = (0..threads).map(|_| std::sync::Mutex::new(init)).collect();
        parallel_for(threads, threads, |t| {
            let st = t * per;
            if st >= len { return; }
            let en = (st + per).min(len);
            let (mut mn, mut mx) = init;
            for &v in &s[st..en] {
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            if let Ok(mut g) = res[t].lock() { *g = (mn, mx); }
        });
        let (mut mn, mut mx) = init;
        for m in res {
            if let Ok(g) = m.lock() {
                if g.0 < mn { mn = g.0; }
                if g.1 > mx { mx = g.1; }
            }
        }
        Some((to_f64(mn), to_f64(mx)))
    }
    let Some((mn_val, mx_val)) = (match sample_bytes {
        1 => unsafe { minmax_typed::<u8>(src, len, threads, per, (255, 0), f64::from) },
        2 => unsafe { minmax_typed::<u16>(src, len, threads, per, (u16::MAX, 0), f64::from) },
        4 => unsafe { minmax_typed::<f32>(src, len, threads, per, (f32::INFINITY, f32::NEG_INFINITY), f64::from) },
        _ => None,
    }) else {
        return -1;
    };
    unsafe {
        *out_min = mn_val;
        *out_max = mx_val;
    }
    0
}

pub(crate) fn histogram<T: Copy + Into<usize> + Sync>(src: &[T], bins: &mut [u32]) {
    let len = src.len();
    let min_pixels = if size_of::<T>() == 1 { 524_288 } else { 131_072 };
    // Bound the cost of zeroing and merging the larger 16-bit tables.
    let threads = parallel_threads(len.div_ceil(array_chunk()), len, min_pixels)
        .min((len / (4 * bins.len())).max(1));
    let count = |samples: &[T], hist: &mut [u32]| {
        // Independent counters break the dependency chain on flat images.
        if size_of::<T>() == 1 && samples.len() >= 4096 {
            let mut aux = [[0u32; 256]; 3];
            let mut groups = samples.chunks_exact(4);
            for group in &mut groups {
                hist[group[0].into()] += 1;
                aux[0][group[1].into()] += 1;
                aux[1][group[2].into()] += 1;
                aux[2][group[3].into()] += 1;
            }
            for &v in groups.remainder() {
                hist[v.into()] += 1;
            }
            for i in 0..256 {
                hist[i] += aux[0][i] + aux[1][i] + aux[2][i];
            }
            return;
        }
        for &v in samples {
            hist[v.into()] += 1;
        }
    };
    if threads == 1 {
        count(src, bins);
        return;
    }
    let per = len.div_ceil(threads);
    let locals: Vec<_> = (0..threads).map(|_| std::sync::OnceLock::new()).collect();
    parallel_for(threads, threads, |i| {
        locals[i].get_or_init(|| {
            let mut local = vec![0u32; bins.len()];
            let start = i * per;
            count(&src[start..(start + per).min(len)], &mut local);
            local
        });
    });
    for local in locals {
        let local = local.into_inner().expect("completed histogram task");
        for (sum, &value) in bins.iter_mut().zip(&local) {
            *sum += value;
        }
    }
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
    match sample_bytes {
        1 if n_bins >= 256 => {
            let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1; };
            histogram(s, &mut bins[..256]);
        }
        2 if n_bins >= 65_536 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1; };
            histogram(s, &mut bins[..65_536]);
        }
        _ => return -1,
    }
    0
}
