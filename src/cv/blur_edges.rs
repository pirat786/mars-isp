use crate::parallel_rows_mut;
use super::filters::reflect_idx;

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let s = sigma.max(0.05);
    let r = (s * 3.0).ceil().max(1.0) as usize;
    let size = 2 * r + 1;
    let mut k = vec![0.0_f32; size];
    let inv2s2 = 1.0 / (2.0 * s * s);
    let mut sum = 0.0_f32;
    for (idx, v) in k.iter_mut().enumerate() {
        let d = idx as f32 - r as f32;
        let w = (-d * d * inv2s2).exp();
        *v = w;
        sum += w;
    }
    let inv_sum = 1.0 / sum;
    for v in &mut k {
        *v *= inv_sum;
    }
    k
}

trait BlurSample: Copy + Send + Sync {
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
}

impl BlurSample for u8 {
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5).clamp(0.0, 255.0) as u8 }
}

impl BlurSample for u16 {
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5).clamp(0.0, 65535.0) as u16 }
}

impl BlurSample for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 { self }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { v }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn vert_accum_row_avx2(rows: &[&[f32]], kernel: &[f32], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let len = out.len();
    let mut x = 0usize;
    while x + 8 <= len {
        unsafe {
            let mut acc = _mm256_setzero_ps();
            for (&r, &k) in rows.iter().zip(kernel.iter()) {
                let kv = _mm256_set1_ps(k);
                let rv = _mm256_loadu_ps(r.as_ptr().add(x));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(rv, kv));
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(x), acc);
        }
        x += 8;
    }
    while x < len {
        let mut acc = 0.0_f32;
        for (&r, &k) in rows.iter().zip(kernel.iter()) {
            acc += r[x] * k;
        }
        out[x] = acc;
        x += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn vert_accum_row_neon(rows: &[&[f32]], kernel: &[f32], out: &mut [f32]) {
    use core::arch::aarch64::*;
    let len = out.len();
    let mut x = 0usize;
    while x + 4 <= len {
        unsafe {
            let mut acc = vdupq_n_f32(0.0);
            for (&r, &k) in rows.iter().zip(kernel.iter()) {
                let kv = vdupq_n_f32(k);
                let rv = vld1q_f32(r.as_ptr().add(x));
                acc = vfmaq_f32(acc, rv, kv);
            }
            vst1q_f32(out.as_mut_ptr().add(x), acc);
        }
        x += 4;
    }
    while x < len {
        let mut acc = 0.0_f32;
        for (&r, &k) in rows.iter().zip(kernel.iter()) {
            acc += r[x] * k;
        }
        out[x] = acc;
        x += 1;
    }
}

#[inline(always)]
fn vert_accum_row(rows: &[&[f32]], kernel: &[f32], out: &mut [f32], use_avx2: bool) {
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if use_avx2 && out.len() >= 8 {
        unsafe { vert_accum_row_avx2(rows, kernel, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if out.len() >= 4 {
        let _ = use_avx2;
        unsafe { vert_accum_row_neon(rows, kernel, out) };
        return;
    }
    let _ = use_avx2;
    let len = out.len();
    let mut x = 0usize;
    while x + 8 <= len {
        let mut acc = [0.0_f32; 8];
        for (&r, &k) in rows.iter().zip(kernel.iter()) {
            let s = &r[x..x + 8];
            for i in 0..8 {
                acc[i] += s[i] * k;
            }
        }
        out[x..x + 8].copy_from_slice(&acc);
        x += 8;
    }
    while x < len {
        let mut acc = 0.0_f32;
        for (&r, &k) in rows.iter().zip(kernel.iter()) {
            acc += r[x] * k;
        }
        out[x] = acc;
        x += 1;
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn horiz_blur_u8_row_avx2(row: &[u8], out_row: &mut [f32], kernel: &[f32], r: usize, w: usize) -> usize {
    use core::arch::x86_64::*;
    let kc = _mm256_set1_ps(kernel[r]);
    let mut x = r;
    unsafe {
        let sp = row.as_ptr();
        let dp = out_row.as_mut_ptr();
        while x + r + 8 <= w {
            let vc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(x).cast())));
            let mut acc = _mm256_mul_ps(vc, kc);
            for d in 1..=r {
                let kw = _mm256_set1_ps(kernel[r - d]);
                let vl = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(x - d).cast())));
                let vr = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(x + d).cast())));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_add_ps(vl, vr), kw));
            }
            _mm256_storeu_ps(dp.add(x), acc);
            x += 8;
        }
    }
    x
}

fn gaussian_blur_typed<T: BlurSample>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    sigma: f32,
) {
    let kernel = gaussian_kernel_1d(sigma);
    let mut tmp = vec![0.0_f32; w * ch * h];
    let use_avx2 = crate::has_avx2();
    gaussian_blur_typed_with_scratch(src, dst, w, h, ch, &kernel, &mut tmp, use_avx2);
}

fn gaussian_blur_typed_with_scratch<T: BlurSample>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    kernel: &[f32],
    tmp: &mut [f32],
    use_avx2: bool,
) {
    let r = kernel.len() / 2;
    let kc = kernel[r];
    let row_elems = w * ch;

    // Horizontal pass: T -> f32 tmp (using kernel symmetry)
    parallel_rows_mut(tmp, row_elems, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_row) in chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            let row = &src[y * row_elems..(y + 1) * row_elems];
            if ch == 1 {
                if w > 2 * r {
                    for x in 0..r {
                        let mut acc = row[x].to_f32() * kc;
                        for d in 1..=r {
                            let l = row[reflect_idx(x as isize - d as isize, w)].to_f32();
                            let ri = row[reflect_idx(x as isize + d as isize, w)].to_f32();
                            acc += (l + ri) * kernel[r - d];
                        }
                        out_row[x] = acc;
                    }
                    #[allow(unused_mut)]
                    let mut x_start = r;
                    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                    if use_avx2 && core::mem::size_of::<T>() == 1 && w >= 2 * r + 8 {
                        let row_u8 = unsafe { core::slice::from_raw_parts(row.as_ptr().cast::<u8>(), w) };
                        x_start = unsafe { horiz_blur_u8_row_avx2(row_u8, out_row, &kernel, r, w) };
                    }
                    for x in x_start..(w - r) {
                        let mut acc = row[x].to_f32() * kc;
                        for d in 1..=r {
                            acc += (row[x - d].to_f32() + row[x + d].to_f32()) * kernel[r - d];
                        }
                        out_row[x] = acc;
                    }
                    for x in (w - r)..w {
                        let mut acc = row[x].to_f32() * kc;
                        for d in 1..=r {
                            let l = row[reflect_idx(x as isize - d as isize, w)].to_f32();
                            let ri = row[reflect_idx(x as isize + d as isize, w)].to_f32();
                            acc += (l + ri) * kernel[r - d];
                        }
                        out_row[x] = acc;
                    }
                } else {
                    for x in 0..w {
                        let mut acc = row[x].to_f32() * kc;
                        for d in 1..=r {
                            let l = row[reflect_idx(x as isize - d as isize, w)].to_f32();
                            let ri = row[reflect_idx(x as isize + d as isize, w)].to_f32();
                            acc += (l + ri) * kernel[r - d];
                        }
                        out_row[x] = acc;
                    }
                }
            } else if w > 2 * r {
                for x in 0..r {
                    let c = x * 3;
                    let (mut a0, mut a1, mut a2) = (row[c].to_f32() * kc, row[c + 1].to_f32() * kc, row[c + 2].to_f32() * kc);
                    for d in 1..=r {
                        let l = reflect_idx(x as isize - d as isize, w) * 3;
                        let ri = reflect_idx(x as isize + d as isize, w) * 3;
                        let kw = kernel[r - d];
                        a0 += (row[l].to_f32() + row[ri].to_f32()) * kw;
                        a1 += (row[l + 1].to_f32() + row[ri + 1].to_f32()) * kw;
                        a2 += (row[l + 2].to_f32() + row[ri + 2].to_f32()) * kw;
                    }
                    out_row[c] = a0; out_row[c + 1] = a1; out_row[c + 2] = a2;
                }
                for x in r..(w - r) {
                    let c = x * 3;
                    let (mut a0, mut a1, mut a2) = (row[c].to_f32() * kc, row[c + 1].to_f32() * kc, row[c + 2].to_f32() * kc);
                    for d in 1..=r {
                        let l = (x - d) * 3;
                        let ri = (x + d) * 3;
                        let kw = kernel[r - d];
                        a0 += (row[l].to_f32() + row[ri].to_f32()) * kw;
                        a1 += (row[l + 1].to_f32() + row[ri + 1].to_f32()) * kw;
                        a2 += (row[l + 2].to_f32() + row[ri + 2].to_f32()) * kw;
                    }
                    out_row[c] = a0; out_row[c + 1] = a1; out_row[c + 2] = a2;
                }
                for x in (w - r)..w {
                    let c = x * 3;
                    let (mut a0, mut a1, mut a2) = (row[c].to_f32() * kc, row[c + 1].to_f32() * kc, row[c + 2].to_f32() * kc);
                    for d in 1..=r {
                        let l = reflect_idx(x as isize - d as isize, w) * 3;
                        let ri = reflect_idx(x as isize + d as isize, w) * 3;
                        let kw = kernel[r - d];
                        a0 += (row[l].to_f32() + row[ri].to_f32()) * kw;
                        a1 += (row[l + 1].to_f32() + row[ri + 1].to_f32()) * kw;
                        a2 += (row[l + 2].to_f32() + row[ri + 2].to_f32()) * kw;
                    }
                    out_row[c] = a0; out_row[c + 1] = a1; out_row[c + 2] = a2;
                }
            } else {
                for x in 0..w {
                    let c = x * 3;
                    let (mut a0, mut a1, mut a2) = (row[c].to_f32() * kc, row[c + 1].to_f32() * kc, row[c + 2].to_f32() * kc);
                    for d in 1..=r {
                        let l = reflect_idx(x as isize - d as isize, w) * 3;
                        let ri = reflect_idx(x as isize + d as isize, w) * 3;
                        let kw = kernel[r - d];
                        a0 += (row[l].to_f32() + row[ri].to_f32()) * kw;
                        a1 += (row[l + 1].to_f32() + row[ri + 1].to_f32()) * kw;
                        a2 += (row[l + 2].to_f32() + row[ri + 2].to_f32()) * kw;
                    }
                    out_row[c] = a0; out_row[c + 1] = a1; out_row[c + 2] = a2;
                }
            }
        }
    });

    // Vertical pass: f32 tmp -> T dst (SIMD row accumulation)
    parallel_rows_mut(dst, row_elems, h, w * h, 16_384, |y0, chunk| {
        let mut rows: Vec<&[f32]> = Vec::with_capacity(kernel.len());
        let mut scratch = vec![0.0_f32; row_elems];
        for (dy, out_row) in chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            rows.clear();
            for ki in 0..kernel.len() {
                let sy = reflect_idx(y as isize + ki as isize - r as isize, h);
                rows.push(&tmp[sy * row_elems..(sy + 1) * row_elems]);
            }
            vert_accum_row(&rows, kernel, &mut scratch, use_avx2);
            for (o, &v) in out_row.iter_mut().zip(scratch.iter()) {
                *o = T::from_f32(v);
            }
        }
    });
}

#[cfg(test)]
pub(super) fn gaussian_blur_f32_plane(src: &[f32], dst: &mut [f32], w: usize, h: usize, sigma: f32) {
    gaussian_blur_typed(src, dst, w, h, 1, sigma);
}

/// Separable 1D+1D Gaussian blur (`BORDER_REFLECT`).
/// `sample_bytes`: 1 (`u8`), 2 (`u16`), 4 (`f32`). `channels`: 1 or 3.
///
/// # Safety
/// `src_ptr` and `dst_ptr` must be valid for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_gaussian_blur_v1(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    width: u32,
    height: u32,
    channels: u32,
    sigma: f32,
    sample_bytes: u32,
) -> i32 {
    let ch = channels as usize;
    if ch != 1 && ch != 3 {
        return -2;
    }
    let w = width as usize;
    let h = height as usize;
    let Some(elems) = crate::checked_samples(w, h, ch) else {
        return -1;
    };

    match sample_bytes {
        1 => {
            let (Some(src), Some(dst)) = (unsafe { crate::ffi_slice(src_ptr, elems) }, unsafe { crate::ffi_slice_mut(dst_ptr, elems) }) else { return -1; };
            gaussian_blur_typed(src, dst, w, h, ch, sigma);
            0
        }
        2 => {
            let (Some(src), Some(dst)) = (unsafe { crate::ffi_slice(src_ptr.cast::<u16>(), elems) }, unsafe { crate::ffi_slice_mut(dst_ptr.cast::<u16>(), elems) }) else { return -1; };
            gaussian_blur_typed(src, dst, w, h, ch, sigma);
            0
        }
        4 => {
            let (Some(src), Some(dst)) = (unsafe { crate::ffi_slice(src_ptr.cast::<f32>(), elems) }, unsafe { crate::ffi_slice_mut(dst_ptr.cast::<f32>(), elems) }) else { return -1; };
            gaussian_blur_typed(src, dst, w, h, ch, sigma);
            0
        }
        _ => -3,
    }
}

fn sobel_3x3_f32(src: &[f32], gx: &mut [f32], gy: &mut [f32], w: usize, h: usize) {
    let run_band = |y0: usize, gx_band: &mut [f32], gy_band: &mut [f32]| {
        for (dy, (out_gx, out_gy)) in gx_band
            .chunks_exact_mut(w)
            .zip(gy_band.chunks_exact_mut(w))
            .enumerate()
        {
            let y = y0 + dy;
            let ym1 = reflect_idx(y as isize - 1, h);
            let yp1 = reflect_idx(y as isize + 1, h);
            let r0 = &src[ym1 * w..(ym1 + 1) * w];
            let r1 = &src[y * w..(y + 1) * w];
            let r2 = &src[yp1 * w..(yp1 + 1) * w];

            if w >= 3 {
                let x0 = reflect_idx(-1, w);
                out_gx[0] = (r0[1] - r0[x0]) + 2.0 * (r1[1] - r1[x0]) + (r2[1] - r2[x0]);
                out_gy[0] = (r2[x0] - r0[x0]) + 2.0 * (r2[0] - r0[0]) + (r2[1] - r0[1]);

                for x in 1..w - 1 {
                    out_gx[x] = (r0[x + 1] - r0[x - 1])
                        + 2.0 * (r1[x + 1] - r1[x - 1])
                        + (r2[x + 1] - r2[x - 1]);
                    out_gy[x] = (r2[x - 1] - r0[x - 1])
                        + 2.0 * (r2[x] - r0[x])
                        + (r2[x + 1] - r0[x + 1]);
                }

                let x1 = reflect_idx(w as isize, w);
                out_gx[w - 1] =
                    (r0[x1] - r0[w - 2]) + 2.0 * (r1[x1] - r1[w - 2]) + (r2[x1] - r2[w - 2]);
                out_gy[w - 1] =
                    (r2[w - 2] - r0[w - 2]) + 2.0 * (r2[w - 1] - r0[w - 1]) + (r2[x1] - r0[x1]);
            } else {
                for x in 0..w {
                    let xm1 = reflect_idx(x as isize - 1, w);
                    let xp1 = reflect_idx(x as isize + 1, w);
                    out_gx[x] =
                        (r0[xp1] - r0[xm1]) + 2.0 * (r1[xp1] - r1[xm1]) + (r2[xp1] - r2[xm1]);
                    out_gy[x] =
                        (r2[xm1] - r0[xm1]) + 2.0 * (r2[x] - r0[x]) + (r2[xp1] - r0[xp1]);
                }
            }
        }
    };

    let threads = crate::parallel_threads(h, w * h, 16_384);
    if threads > 1 && w > 0 {
        let rows_per = h.div_ceil(threads);
        let n_chunks = h.div_ceil(rows_per);
        let gx_addr = gx.as_mut_ptr() as usize;
        let gy_addr = gy.as_mut_ptr() as usize;
        crate::parallel_for(n_chunks, threads, |t| {
            let y0 = t * rows_per;
            let cnt_rows = (h - y0).min(rows_per);
            let off = y0 * w;
            let len = cnt_rows * w;
            unsafe {
                let gxb = std::slice::from_raw_parts_mut((gx_addr as *mut f32).add(off), len);
                let gyb = std::slice::from_raw_parts_mut((gy_addr as *mut f32).add(off), len);
                run_band(y0, gxb, gyb);
            }
        });
    } else {
        run_band(0, gx, gy);
    }
}

/// 3x3 Sobel gradients (`gx`, `gy` as `f32`) on 2D grayscale image (`u8`/`u16`/`f32`).
///
/// # Safety
/// `src_ptr`, `dst_gx_ptr`, and `dst_gy_ptr` must be valid for `width * height` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_sobel_v1(
    src_ptr: *const u8,
    dst_gx_ptr: *mut f32,
    dst_gy_ptr: *mut f32,
    width: u32,
    height: u32,
    sample_bytes: u32,
) -> i32 {
    if src_ptr.is_null() || dst_gx_ptr.is_null() || dst_gy_ptr.is_null() || width == 0 || height == 0
    {
        return -1;
    }
    let w = width as usize;
    let h = height as usize;
    let Some(n) = crate::checked_samples(w, h, 1) else {
        return -1;
    };
    let (Some(gx), Some(gy)) = (unsafe { crate::ffi_slice_mut(dst_gx_ptr, n) }, unsafe { crate::ffi_slice_mut(dst_gy_ptr, n) }) else {
        return -1;
    };

    match sample_bytes {
        1 => {
            let Some(src) = (unsafe { crate::ffi_slice(src_ptr, n) }) else { return -1; };
            let src_f: Vec<f32> = src.iter().map(|&v| v as f32).collect();
            sobel_3x3_f32(&src_f, gx, gy, w, h);
            0
        }
        2 => {
            let Some(src) = (unsafe { crate::ffi_slice(src_ptr.cast::<u16>(), n) }) else { return -1; };
            let src_f: Vec<f32> = src.iter().map(|&v| v as f32).collect();
            sobel_3x3_f32(&src_f, gx, gy, w, h);
            0
        }
        4 => {
            let Some(src) = (unsafe { crate::ffi_slice(src_ptr.cast::<f32>(), n) }) else { return -1; };
            sobel_3x3_f32(src, gx, gy, w, h);
            0
        }
        _ => -3,
    }
}


/// Richardson-Lucy deconvolution for a symmetric Gaussian PSF on a 2D `f32` plane.
///
/// # Safety
/// `src_ptr` and `dst_ptr` must be valid for `width * height` `f32` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_richardson_lucy_v1(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    width: u32,
    height: u32,
    sigma: f32,
    iterations: u32,
) -> i32 {
    let w = width as usize;
    let h = height as usize;
    let Some(n) = crate::checked_samples(w, h, 1) else {
        return -1;
    };
    let (Some(src), Some(est)) = (unsafe { crate::ffi_slice(src_ptr, n) }, unsafe { crate::ffi_slice_mut(dst_ptr, n) }) else {
        return -1;
    };

    est.copy_from_slice(src);
    if iterations == 0 || sigma <= 0.05 {
        return 0;
    }

    let kernel = gaussian_kernel_1d(sigma);
    let use_avx2 = crate::has_avx2();
    let mut tmp = vec![0.0_f32; n];
    let mut conv = vec![0.0_f32; n];
    let mut ratio = vec![0.0_f32; n];
    let mut corr = vec![0.0_f32; n];
    let eps = 1e-4_f32;

    for _ in 0..iterations {
        gaussian_blur_typed_with_scratch(est, &mut conv, w, h, 1, &kernel, &mut tmp, use_avx2);
        for i in 0..n {
            ratio[i] = src[i] / conv[i].max(eps);
        }
        gaussian_blur_typed_with_scratch(&ratio, &mut corr, w, h, 1, &kernel, &mut tmp, use_avx2);
        for i in 0..n {
            est[i] *= corr[i];
        }
    }
    0
}
