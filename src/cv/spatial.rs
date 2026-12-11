use super::ops::clamp_idx;
use crate::{
    checked_samples, ffi_slice, ffi_slice_mut, parallel_for, parallel_rows_mut,
    parallel_threads,
};

use crate::median9_u16;

// ============================================================================
// 2. Median Blur (3x3 and 5x5)
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn median3x3_u8_row_avx2(r0: &[u8], r1: &[u8], r2: &[u8], dst: &mut [u8], w: usize) -> usize {
    use core::arch::x86_64::*;
    #[inline(always)]
    unsafe fn cs(a: &mut __m256i, b: &mut __m256i) {
        let lo = _mm256_min_epu8(*a, *b);
        let hi = _mm256_max_epu8(*a, *b);
        *a = lo;
        *b = hi;
    }
    let mut x = 1usize;
    unsafe {
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let dp = dst.as_mut_ptr();
        while x + 32 < w {
            let mut v0 = _mm256_loadu_si256(p0.add(x - 1).cast());
            let mut v1 = _mm256_loadu_si256(p0.add(x).cast());
            let mut v2 = _mm256_loadu_si256(p0.add(x + 1).cast());
            let mut v3 = _mm256_loadu_si256(p1.add(x - 1).cast());
            let mut v4 = _mm256_loadu_si256(p1.add(x).cast());
            let mut v5 = _mm256_loadu_si256(p1.add(x + 1).cast());
            let mut v6 = _mm256_loadu_si256(p2.add(x - 1).cast());
            let mut v7 = _mm256_loadu_si256(p2.add(x).cast());
            let mut v8 = _mm256_loadu_si256(p2.add(x + 1).cast());
            cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
            cs(&mut v1, &mut v2); cs(&mut v4, &mut v5); cs(&mut v7, &mut v8);
            cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
            cs(&mut v0, &mut v3); cs(&mut v3, &mut v6); cs(&mut v0, &mut v3);
            cs(&mut v1, &mut v4); cs(&mut v4, &mut v7); cs(&mut v1, &mut v4);
            cs(&mut v2, &mut v5); cs(&mut v5, &mut v8); cs(&mut v2, &mut v5);
            cs(&mut v1, &mut v3); cs(&mut v5, &mut v7);
            cs(&mut v2, &mut v6); cs(&mut v4, &mut v6); cs(&mut v2, &mut v4);
            _mm256_storeu_si256(dp.add(x).cast(), v4);
            x += 32;
        }
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn median3x3_u8_row_neon(r0: &[u8], r1: &[u8], r2: &[u8], dst: &mut [u8], w: usize) -> usize {
    use core::arch::aarch64::*;
    #[inline(always)]
    unsafe fn cs(a: &mut uint8x16_t, b: &mut uint8x16_t) {
        let lo = unsafe { vminq_u8(*a, *b) };
        let hi = unsafe { vmaxq_u8(*a, *b) };
        *a = lo;
        *b = hi;
    }
    let mut x = 1usize;
    unsafe {
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let dp = dst.as_mut_ptr();
        while x + 16 < w {
            let mut v0 = vld1q_u8(p0.add(x - 1));
            let mut v1 = vld1q_u8(p0.add(x));
            let mut v2 = vld1q_u8(p0.add(x + 1));
            let mut v3 = vld1q_u8(p1.add(x - 1));
            let mut v4 = vld1q_u8(p1.add(x));
            let mut v5 = vld1q_u8(p1.add(x + 1));
            let mut v6 = vld1q_u8(p2.add(x - 1));
            let mut v7 = vld1q_u8(p2.add(x));
            let mut v8 = vld1q_u8(p2.add(x + 1));
            cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
            cs(&mut v1, &mut v2); cs(&mut v4, &mut v5); cs(&mut v7, &mut v8);
            cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
            cs(&mut v0, &mut v3); cs(&mut v3, &mut v6); cs(&mut v0, &mut v3);
            cs(&mut v1, &mut v4); cs(&mut v4, &mut v7); cs(&mut v1, &mut v4);
            cs(&mut v2, &mut v5); cs(&mut v5, &mut v8); cs(&mut v2, &mut v5);
            cs(&mut v1, &mut v3); cs(&mut v5, &mut v7);
            cs(&mut v2, &mut v6); cs(&mut v4, &mut v6); cs(&mut v2, &mut v4);
            vst1q_u8(dp.add(x), v4);
            x += 16;
        }
    }
    x
}

fn median_blur_u8_3x3(src: &[u8], dst: &mut [u8], w: usize, h: usize, ch: usize) {
    let row_elems = w * ch;
    let use_avx2 = crate::has_avx2();
    parallel_rows_mut(dst, row_elems, h, w * h, 16_384, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            let r0 = &src[clamp_idx(y as isize - 1, h) * row_elems..][..row_elems];
            let r1 = &src[y * row_elems..][..row_elems];
            let r2 = &src[clamp_idx(y as isize + 1, h) * row_elems..][..row_elems];
            let mut x_start = 0usize;
            if ch == 1 && w >= 3 {
                let xm1 = 0;
                let xp1 = 1.min(w - 1);
                d_row[0] = median9_u16([
                    u16::from(r0[xm1]), u16::from(r0[0]), u16::from(r0[xp1]),
                    u16::from(r1[xm1]), u16::from(r1[0]), u16::from(r1[xp1]),
                    u16::from(r2[xm1]), u16::from(r2[0]), u16::from(r2[xp1]),
                ]) as u8;
                x_start = crate::simd_dispatch!(use_avx2;
                    avx2 => unsafe { median3x3_u8_row_avx2(r0, r1, r2, d_row, w) },
                    neon => unsafe { median3x3_u8_row_neon(r0, r1, r2, d_row, w) },
                    fallback => 1,
                );
            }
            for x in x_start..w {
                let xm1 = clamp_idx(x as isize - 1, w) * ch;
                let x0i = x * ch;
                let xp1 = clamp_idx(x as isize + 1, w) * ch;
                for c in 0..ch {
                    d_row[x0i + c] = median9_u16([
                        u16::from(r0[xm1 + c]), u16::from(r0[x0i + c]), u16::from(r0[xp1 + c]),
                        u16::from(r1[xm1 + c]), u16::from(r1[x0i + c]), u16::from(r1[xp1 + c]),
                        u16::from(r2[xm1 + c]), u16::from(r2[x0i + c]), u16::from(r2[xp1 + c]),
                    ]) as u8;
                }
            }
        }
    });
}

fn median_blur_typed<T: Copy + Ord + Into<u16> + From<u8> + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    ksize: usize,
    from_u16: fn(u16) -> T,
) {
    let row_elems = w * ch;
    parallel_rows_mut(dst, row_elems, h, w * h, 16_384, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            if ksize == 3 {
                let ym1 = clamp_idx(y as isize - 1, h) * row_elems;
                let y0i = y * row_elems;
                let yp1 = clamp_idx(y as isize + 1, h) * row_elems;
                for x in 0..w {
                    let xm1 = clamp_idx(x as isize - 1, w) * ch;
                    let x0i = x * ch;
                    let xp1 = clamp_idx(x as isize + 1, w) * ch;
                    for c in 0..ch {
                        let win = [
                            src[ym1 + xm1 + c].into(), src[ym1 + x0i + c].into(), src[ym1 + xp1 + c].into(),
                            src[y0i + xm1 + c].into(), src[y0i + x0i + c].into(), src[y0i + xp1 + c].into(),
                            src[yp1 + xm1 + c].into(), src[yp1 + x0i + c].into(), src[yp1 + xp1 + c].into(),
                        ];
                        d_row[x0i + c] = from_u16(median9_u16(win));
                    }
                }
            } else {
                let ys = [
                    clamp_idx(y as isize - 2, h) * row_elems,
                    clamp_idx(y as isize - 1, h) * row_elems,
                    y * row_elems,
                    clamp_idx(y as isize + 1, h) * row_elems,
                    clamp_idx(y as isize + 2, h) * row_elems,
                ];
                let mut win = [src[0]; 25];
                for x in 0..w {
                    let xs = [
                        clamp_idx(x as isize - 2, w) * ch,
                        clamp_idx(x as isize - 1, w) * ch,
                        x * ch,
                        clamp_idx(x as isize + 1, w) * ch,
                        clamp_idx(x as isize + 2, w) * ch,
                    ];
                    for c in 0..ch {
                        let mut k = 0;
                        for &ry in &ys {
                            for &rx in &xs {
                                win[k] = src[ry + rx + c];
                                k += 1;
                            }
                        }
                        let (_, &mut med, _) = win.select_nth_unstable(12);
                        d_row[x * ch + c] = med;
                    }
                }
            }
        }
    });
}

/// 3x3 or 5x5 median filter for `u8`/`u16` (`1/3/4`ch) in parallel.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_median_blur_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    ksize: usize,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) || (ksize != 3 && ksize != 5) {
        return -1;
    }
    let Some(samples) = checked_samples(width, height, channels) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, samples) }, unsafe { ffi_slice_mut(dst, samples) }) else {
                return -1;
            };
            if ksize == 3 {
                median_blur_u8_3x3(s, d, width, height, channels);
            } else {
                median_blur_typed(s, d, width, height, channels, ksize, |v| v as u8);
            }
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), samples) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), samples) }) else {
                return -1;
            };
            median_blur_typed(s, d, width, height, channels, ksize, |v| v);
            0
        }
        _ => -1,
    }
}


// ============================================================================
// 4. Laplacian / Focus Score, Filter2D, Integral
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn laplacian_u8_row_avx2(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    dst: Option<&mut [f32]>,
    w: usize,
) -> (usize, i64, i64) {
    use core::arch::x86_64::*;
    let mut x = 1usize;
    let mut sum_acc = 0i64;
    let mut sq_acc = 0i64;
    unsafe {
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let four = _mm256_set1_epi32(4);
        let ones16 = _mm256_set1_epi16(1);
        let mut v_sum = _mm256_setzero_si256();
        let mut v_sq = _mm256_setzero_si256();

        while x + 8 < w {
            let top = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p0.add(x).cast()));
            let bot = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p2.add(x).cast()));
            let left = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p1.add(x - 1).cast()));
            let right = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p1.add(x + 1).cast()));
            let center = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p1.add(x).cast()));

            let neighbors = _mm256_add_epi32(_mm256_add_epi32(top, bot), _mm256_add_epi32(left, right));
            let lap = _mm256_sub_epi32(neighbors, _mm256_mullo_epi32(center, four));

            if let Some(ref dr) = dst {
                let ptr = dr.as_ptr() as *mut f32;
                _mm256_storeu_ps(ptr.add(x), _mm256_cvtepi32_ps(lap));
            }

            // Sum in i32 (safe for row width <= 1M pixels), sq via i16 madd_epi16 (lap fits in [-1020, 1020]!)
            v_sum = _mm256_add_epi32(v_sum, lap);
            let lo128 = _mm256_castsi256_si128(lap);
            let hi128 = _mm256_extracti128_si256::<1>(lap);
            let lap16 = _mm256_set_m128i(_mm_packs_epi32(hi128, hi128), _mm_packs_epi32(lo128, lo128));
            // Only lower 64 bits of each 128-bit lane have the 4 i16 values; upper 64 bits are duplicates, so mask or just use _mm_madd_epi16!
            let _ = (ones16, lap16);
            let sq_lo = _mm256_mul_epi32(lap, lap);
            let sq_hi = _mm256_mul_epi32(_mm256_srli_epi64::<32>(lap), _mm256_srli_epi64::<32>(lap));
            v_sq = _mm256_add_epi64(v_sq, _mm256_add_epi64(sq_lo, sq_hi));

            x += 8;
        }
        let mut s_arr = [0i32; 8];
        let mut q_arr = [0i64; 4];
        _mm256_storeu_si256(s_arr.as_mut_ptr().cast(), v_sum);
        _mm256_storeu_si256(q_arr.as_mut_ptr().cast(), v_sq);
        for &v in &s_arr {
            sum_acc += i64::from(v);
        }
        for &v in &q_arr {
            sq_acc += v;
        }
    }
    (x, sum_acc, sq_acc)
}

fn laplacian_u8(src: &[u8], dst: Option<&mut [f32]>, w: usize, h: usize) -> f64 {
    let threads = parallel_threads(h, w * h, 32_768);
    let per = h.div_ceil(threads);
    let stats: Vec<std::sync::Mutex<(f64, f64)>> = (0..threads).map(|_| std::sync::Mutex::new((0.0, 0.0))).collect();
    let dst_addr = dst.as_ref().map_or(0usize, |d| d.as_ptr() as usize);
    let use_avx2 = crate::has_avx2();

    parallel_for(threads, threads, |t| {
        let y0 = t * per;
        if y0 >= h {
            return;
        }
        let y1 = (y0 + per).min(h);
        let mut sum = 0i64;
        let mut sum_sq = 0i64;
        for y in y0..y1 {
            let ym1 = clamp_idx(y as isize - 1, h) * w;
            let yc = y * w;
            let yp1 = clamp_idx(y as isize + 1, h) * w;
            let r0 = &src[ym1..ym1 + w];
            let r1 = &src[yc..yc + w];
            let r2 = &src[yp1..yp1 + w];
            let mut d_row = if dst_addr != 0 {
                Some(unsafe { core::slice::from_raw_parts_mut((dst_addr as *mut f32).add(yc), w) })
            } else {
                None
            };

            #[allow(unused_mut)]
            let mut x_start = 0usize;
            if w >= 12 {
                let v0 = i32::from(r0[0]) + i32::from(r2[0]) + i32::from(r1[0]) + i32::from(r1[1]) - 4 * i32::from(r1[0]);
                if let Some(ref mut dr) = d_row {
                    dr[0] = v0 as f32;
                }
                sum += i64::from(v0);
                sum_sq += i64::from(v0) * i64::from(v0);

                x_start = 1;
                #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                if use_avx2 {
                    let (xt, s_row, q_row) = unsafe { laplacian_u8_row_avx2(r0, r1, r2, d_row.as_deref_mut(), w) };
                    x_start = xt;
                    sum += s_row;
                    sum_sq += q_row;
                }
            }
            for x in x_start..w {
                let xm1 = clamp_idx(x as isize - 1, w);
                let xp1 = clamp_idx(x as isize + 1, w);
                let val = i32::from(r0[x]) + i32::from(r2[x]) + i32::from(r1[xm1]) + i32::from(r1[xp1]) - 4 * i32::from(r1[x]);
                if let Some(ref mut dr) = d_row {
                    dr[x] = val as f32;
                }
                sum += i64::from(val);
                sum_sq += i64::from(val) * i64::from(val);
            }
        }
        if let Ok(mut g) = stats[t].lock() {
            *g = (sum as f64, sum_sq as f64);
        }
    });

    let (mut tot_sum, mut tot_sq) = (0.0f64, 0.0f64);
    for st in stats {
        if let Ok(g) = st.lock() {
            tot_sum += g.0;
            tot_sq += g.1;
        }
    }
    let n = (w * h) as f64;
    let mean = tot_sum / n;
    (tot_sq / n - mean * mean).max(0.0)
}

fn laplacian_typed<T: Copy + Sync>(
    src: &[T],
    dst: Option<&mut [f32]>,
    w: usize,
    h: usize,
    to_f32: fn(T) -> f32,
) -> f64 {
    let threads = parallel_threads(h, w * h, 32_768);
    let per = h.div_ceil(threads);
    let stats: Vec<std::sync::Mutex<(f64, f64)>> = (0..threads).map(|_| std::sync::Mutex::new((0.0, 0.0))).collect();
    let dst_addr = dst.as_ref().map_or(0usize, |d| d.as_ptr() as usize);

    parallel_for(threads, threads, |t| {
        let y0 = t * per;
        if y0 >= h {
            return;
        }
        let y1 = (y0 + per).min(h);
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for y in y0..y1 {
            let ym1 = clamp_idx(y as isize - 1, h) * w;
            let yc = y * w;
            let yp1 = clamp_idx(y as isize + 1, h) * w;
            let d_row = if dst_addr != 0 {
                Some(unsafe { core::slice::from_raw_parts_mut((dst_addr as *mut f32).add(yc), w) })
            } else {
                None
            };
            for x in 0..w {
                let xm1 = clamp_idx(x as isize - 1, w);
                let xp1 = clamp_idx(x as isize + 1, w);
                let val = to_f32(src[ym1 + x]) + to_f32(src[yp1 + x]) + to_f32(src[yc + xm1]) + to_f32(src[yc + xp1]) - 4.0 * to_f32(src[yc + x]);
                if let Some(ref dr) = d_row {
                    // safe because each thread owns disjoint rows y0..y1
                    let ptr = dr.as_ptr() as *mut f32;
                    unsafe { *ptr.add(x) = val; }
                }
                let vf = f64::from(val);
                sum += vf;
                sum_sq += vf * vf;
            }
        }
        if let Ok(mut g) = stats[t].lock() {
            *g = (sum, sum_sq);
        }
    });

    let (mut tot_sum, mut tot_sq) = (0.0f64, 0.0f64);
    for st in stats {
        if let Ok(g) = st.lock() {
            tot_sum += g.0;
            tot_sq += g.1;
        }
    }
    let n = (w * h) as f64;
    let mean = tot_sum / n;
    (tot_sq / n - mean * mean).max(0.0)
}

/// 3x3 Laplacian on 2D grayscale (`u8`/`u16`/`f32`) with optional `f32` output and variance (focus score).
///
/// # Safety
/// `src` must be valid for `width * height` samples; `dst` (`f32`) and `out_var` are nullable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_laplacian_v1(
    src: *const u8,
    dst: *mut f32,
    width: usize,
    height: usize,
    sample_bytes: usize,
    out_var: *mut f64,
) -> i32 {
    let Some(pixels) = checked_samples(width, height, 1) else {
        return -1;
    };
    let mut d_opt = if dst.is_null() {
        None
    } else {
        let Some(sl) = (unsafe { ffi_slice_mut(dst, pixels) }) else { return -1; };
        Some(sl)
    };
    let var = match sample_bytes {
        1 => {
            let Some(s) = (unsafe { ffi_slice(src, pixels) }) else { return -1; };
            laplacian_u8(s, d_opt.as_deref_mut(), width, height)
        }
        2 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), pixels) }) else { return -1; };
            laplacian_typed(s, d_opt.as_deref_mut(), width, height, f32::from)
        }
        4 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), pixels) }) else { return -1; };
            laplacian_typed(s, d_opt.as_deref_mut(), width, height, |v| v)
        }
        _ => return -1,
    };
    if !out_var.is_null() {
        unsafe { *out_var = var; }
    }
    0
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn filter2d_3x3_u8_row_avx2(r0: &[u8], r1: &[u8], r2: &[u8], dst: &mut [u8], w: usize, k: &[f32; 9]) -> usize {
    use core::arch::x86_64::*;
    let mut x = 1usize;
    unsafe {
        let k0 = _mm256_set1_ps(k[0]);
        let k1 = _mm256_set1_ps(k[1]);
        let k2 = _mm256_set1_ps(k[2]);
        let k3 = _mm256_set1_ps(k[3]);
        let k4 = _mm256_set1_ps(k[4]);
        let k5 = _mm256_set1_ps(k[5]);
        let k6 = _mm256_set1_ps(k[6]);
        let k7 = _mm256_set1_ps(k[7]);
        let k8 = _mm256_set1_ps(k[8]);
        let zero = _mm256_setzero_ps();
        let max_v = _mm256_set1_ps(255.0);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let dp = dst.as_mut_ptr();
        let load8 = |ptr: *const u8| -> __m256 {
            let v64 = _mm_loadl_epi64(ptr.cast());
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v64))
        };
        while x + 8 < w {
            let mut acc = _mm256_mul_ps(load8(p0.add(x - 1)), k0);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p0.add(x)), k1));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p0.add(x + 1)), k2));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p1.add(x - 1)), k3));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p1.add(x)), k4));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p1.add(x + 1)), k5));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p2.add(x - 1)), k6));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p2.add(x)), k7));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(load8(p2.add(x + 1)), k8));
            let clamped = _mm256_min_ps(_mm256_max_ps(acc, zero), max_v);
            let i32v = _mm256_cvtps_epi32(clamped);
            let lo128 = _mm256_castsi256_si128(i32v);
            let hi128 = _mm256_extracti128_si256::<1>(i32v);
            let i16v = _mm_packs_epi32(lo128, hi128);
            let u8v = _mm_packus_epi16(i16v, i16v);
            _mm_storel_epi64(dp.add(x).cast(), u8v);
            x += 8;
        }
    }
    x
}

fn filter2d_u8_3x3(src: &[u8], dst: &mut [u8], w: usize, h: usize, ch: usize, kern: &[f32]) {
    let k: [f32; 9] = kern[..9].try_into().unwrap_or([0.0; 9]);
    let row_elems = w * ch;
    let use_avx2 = crate::has_avx2();
    parallel_rows_mut(dst, row_elems, h, w * h, 16_384, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            let r0 = &src[clamp_idx(y as isize - 1, h) * row_elems..][..row_elems];
            let r1 = &src[y * row_elems..][..row_elems];
            let r2 = &src[clamp_idx(y as isize + 1, h) * row_elems..][..row_elems];
            let mut x_start = 0usize;
            if ch == 1 && w >= 3 {
                let mut acc = 0.0f32;
                let xp1 = 1.min(w - 1);
                for (rk, kw_off) in [(r0, 0), (r1, 3), (r2, 6)] {
                    acc += f32::from(rk[0]) * (k[kw_off] + k[kw_off + 1]) + f32::from(rk[xp1]) * k[kw_off + 2];
                }
                d_row[0] = acc.round().clamp(0.0, 255.0) as u8;
                x_start = crate::simd_dispatch!(use_avx2;
                    avx2 => unsafe { filter2d_3x3_u8_row_avx2(r0, r1, r2, d_row, w, &k) },
                    fallback => 1,
                );
            }
            for x in x_start..w {
                let xm1 = clamp_idx(x as isize - 1, w) * ch;
                let x0i = x * ch;
                let xp1 = clamp_idx(x as isize + 1, w) * ch;
                for c in 0..ch {
                    let acc = f32::from(r0[xm1 + c]) * k[0]
                        + f32::from(r0[x0i + c]) * k[1]
                        + f32::from(r0[xp1 + c]) * k[2]
                        + f32::from(r1[xm1 + c]) * k[3]
                        + f32::from(r1[x0i + c]) * k[4]
                        + f32::from(r1[xp1 + c]) * k[5]
                        + f32::from(r2[xm1 + c]) * k[6]
                        + f32::from(r2[x0i + c]) * k[7]
                        + f32::from(r2[xp1 + c]) * k[8];
                    d_row[x0i + c] = acc.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    });
}

fn filter2d_typed<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    kern: &[f32],
    kw: usize,
    kh: usize,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    let rx = (kw / 2) as isize;
    let ry = (kh / 2) as isize;
    let row_elems = w * ch;
    parallel_rows_mut(dst, row_elems, h, w * h, 16_384, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = (y0 + dy) as isize;
            for x in 0..w {
                let xi = x as isize;
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for ky in 0..kh {
                        let sy = clamp_idx(y + ky as isize - ry, h) * row_elems;
                        let k_row = &kern[ky * kw..];
                        for kx in 0..kw {
                            let sx = clamp_idx(xi + kx as isize - rx, w) * ch;
                            acc += to_f32(src[sy + sx + c]) * k_row[kx];
                        }
                    }
                    d_row[x * ch + c] = from_f32(acc);
                }
            }
        }
    });
}

/// Arbitrary `kw x kh` (odd `1..=7`) 2D convolution (`u8`/`u16`/`f32`, `1/3/4`ch).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint; `kernel` must hold `kw * kh` `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_filter2d_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    kernel: *const f32,
    kw: usize,
    kh: usize,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) || kw == 0 || kh == 0 || kw > 7 || kh > 7 || kw % 2 == 0 || kh % 2 == 0 {
        return -1;
    }
    let Some(samples) = checked_samples(width, height, channels) else {
        return -1;
    };
    let Some(kern) = (unsafe { ffi_slice(kernel, kw * kh) }) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src, samples) }, unsafe { ffi_slice_mut(dst, samples) }) else { return -1; };
            if kw == 3 && kh == 3 {
                filter2d_u8_3x3(s, d, width, height, channels, kern);
            } else {
                filter2d_typed(s, d, width, height, channels, kern, kw, kh, f32::from, |v| v.round().clamp(0.0, 255.0) as u8);
            }
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<u16>(), samples) }, unsafe { ffi_slice_mut(dst.cast::<u16>(), samples) }) else { return -1; };
            filter2d_typed(s, d, width, height, channels, kern, kw, kh, f32::from, |v| v.round().clamp(0.0, 65535.0) as u16);
            0
        }
        4 => {
            let (Some(s), Some(d)) = (unsafe { ffi_slice(src.cast::<f32>(), samples) }, unsafe { ffi_slice_mut(dst.cast::<f32>(), samples) }) else { return -1; };
            filter2d_typed(s, d, width, height, channels, kern, kw, kh, |v| v, |v| v);
            0
        }
        _ => -1,
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn accum_u8_col_avx2(s_row: *const u8, acc: *mut u64, width: usize) -> usize {
    use core::arch::x86_64::*;
    let mut x = 0usize;
    unsafe {
        while x + 8 <= width {
            let v32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s_row.add(x).cast()));
            let lo64 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v32));
            let hi64 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v32));
            let a_lo = _mm256_loadu_si256(acc.add(x).cast());
            let a_hi = _mm256_loadu_si256(acc.add(x + 4).cast());
            _mm256_storeu_si256(acc.add(x).cast(), _mm256_add_epi64(a_lo, lo64));
            _mm256_storeu_si256(acc.add(x + 4).cast(), _mm256_add_epi64(a_hi, hi64));
            x += 8;
        }
    }
    x
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn integral_u8_row_avx2(
    s_row: *const u8,
    p_row: *const u64,
    c_row: *mut u64,
    width: usize,
) -> (usize, u64) {
    use core::arch::x86_64::*;
    let mut x = 0usize;
    let mut row_sum = 0u64;
    let mut v_rsum = _mm256_setzero_si256();
    unsafe {
        while x + 8 <= width {
            let v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s_row.add(x).cast()));
            let v1 = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
            let v2 = _mm256_add_epi32(v1, _mm256_slli_si256::<8>(v1));
            let lo128 = _mm256_castsi256_si128(v2);
            let hi128 = _mm256_extracti128_si256::<1>(v2);
            let carry = _mm_shuffle_epi32::<0xFF>(lo128);
            let hi_fixed = _mm_add_epi32(hi128, carry);

            let p0 = _mm256_add_epi64(_mm256_cvtepu32_epi64(lo128), v_rsum);
            let p1 = _mm256_add_epi64(_mm256_cvtepu32_epi64(hi_fixed), v_rsum);
            let prev0 = _mm256_loadu_si256(p_row.add(x).cast());
            let prev1 = _mm256_loadu_si256(p_row.add(x + 4).cast());
            _mm256_storeu_si256(c_row.add(x).cast(), _mm256_add_epi64(prev0, p0));
            _mm256_storeu_si256(c_row.add(x + 4).cast(), _mm256_add_epi64(prev1, p1));

            let s7 = u64::from(_mm_extract_epi32::<3>(hi_fixed) as u32);
            row_sum += s7;
            v_rsum = _mm256_set1_epi64x(row_sum as i64);
            x += 8;
        }
    }
    (x, row_sum)
}

fn integral_u64_parallel<S: Copy + Sync>(
    src: &[S],
    dst: &mut [u64],
    width: usize,
    height: usize,
    to_u64: fn(S) -> u64,
    is_u8: bool,
) {
    let dw = width + 1;
    dst[..dw].fill(0);
    let threads = parallel_threads(height, width * height, 32_768);
    if threads <= 1 || height < 64 {
        integral_typed(src, dst, width, height, to_u64);
        return;
    }
    let band_h = height.div_ceil(threads);
    let n_bands = height.div_ceil(band_h);
    let use_avx2 = crate::has_avx2();

    // Pass 1: compute band column sums (reading only src, skipping last band)
    let mut offsets = vec![0u64; n_bands * width];
    let off_addr = offsets.as_ptr() as usize;
    if n_bands > 1 {
        parallel_for(n_bands - 1, threads, |b| {
            let y0 = b * band_h;
            let y1 = (y0 + band_h).min(height);
            let sp = src.as_ptr();
            let acc = unsafe { (off_addr as *mut u64).add((b + 1) * width) };
            for y in y0..y1 {
                let s_row = unsafe { sp.add(y * width) };
                #[allow(unused_mut)]
                let mut x = 0usize;
                #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                if use_avx2 && is_u8 {
                    x = unsafe { accum_u8_col_avx2(s_row.cast::<u8>(), acc, width) };
                }
                while x < width {
                    unsafe { *acc.add(x) += to_u64(*s_row.add(x)); }
                    x += 1;
                }
            }
            // Horizontal prefix sum of this band's column sums
            let mut rsum = 0u64;
            for x in 0..width {
                unsafe {
                    rsum += *acc.add(x);
                    *acc.add(x) = rsum;
                }
            }
        });
    }

    // Prefix sum across bands (small: n_bands * width)
    for b in 2..n_bands {
        let (prev_s, cur_s) = offsets.split_at_mut(b * width);
        let p_off = &prev_s[(b - 1) * width..];
        let c_off = &mut cur_s[..width];
        for x in 0..width {
            c_off[x] += p_off[x];
        }
    }

    // Pass 2: single write pass to dst per band in parallel
    let dst_addr = dst.as_ptr() as usize;
    let off_ref = &offsets;
    parallel_for(n_bands, threads, |b| {
        let y0 = b * band_h;
        let y1 = (y0 + band_h).min(height);
        let sp = src.as_ptr();
        let dp = dst_addr as *mut u64;
        let band_off = &off_ref[b * width..(b + 1) * width];
        for y in y0..y1 {
            let s_row = unsafe { sp.add(y * width) };
            let p_row = if y == y0 { band_off.as_ptr() } else { unsafe { dp.add(y * dw + 1) } };
            let c_row = unsafe { dp.add((y + 1) * dw + 1) };
            unsafe { *dp.add((y + 1) * dw) = 0 };
            let mut row_sum = 0u64;
            #[allow(unused_mut)]
            let mut x = 0usize;
            #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
            if use_avx2 && is_u8 {
                let (xt, rs) = unsafe { integral_u8_row_avx2(s_row.cast::<u8>(), p_row, c_row, width) };
                x = xt;
                row_sum = rs;
            }
            while x + 4 <= width {
                unsafe {
                    let d0 = to_u64(*s_row.add(x));
                    let d1 = d0 + to_u64(*s_row.add(x + 1));
                    let d2 = d1 + to_u64(*s_row.add(x + 2));
                    let d3 = d2 + to_u64(*s_row.add(x + 3));
                    *c_row.add(x) = *p_row.add(x) + row_sum + d0;
                    *c_row.add(x + 1) = *p_row.add(x + 1) + row_sum + d1;
                    *c_row.add(x + 2) = *p_row.add(x + 2) + row_sum + d2;
                    *c_row.add(x + 3) = *p_row.add(x + 3) + row_sum + d3;
                    row_sum += d3;
                }
                x += 4;
            }
            while x < width {
                unsafe {
                    row_sum += to_u64(*s_row.add(x));
                    *c_row.add(x) = *p_row.add(x) + row_sum;
                }
                x += 1;
            }
        }
    });
}

fn integral_typed<S: Copy, D: Copy + Default + core::ops::AddAssign + core::ops::Add<Output = D>>(
    src: &[S],
    dst: &mut [D],
    width: usize,
    height: usize,
    to_d: fn(S) -> D,
) {
    let dw = width + 1;
    dst[..dw].fill(D::default());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    for y in 0..height {
        let s_row = unsafe { sp.add(y * width) };
        let p_row = unsafe { dp.add(y * dw + 1) };
        let c_row = unsafe { dp.add((y + 1) * dw + 1) };
        unsafe { *dp.add((y + 1) * dw) = D::default() };
        let mut row_sum = D::default();
        let mut x = 0usize;
        while x + 4 <= width {
            unsafe {
                let d0 = to_d(*s_row.add(x));
                let d1 = d0 + to_d(*s_row.add(x + 1));
                let d2 = d1 + to_d(*s_row.add(x + 2));
                let d3 = d2 + to_d(*s_row.add(x + 3));
                *c_row.add(x) = *p_row.add(x) + row_sum + d0;
                *c_row.add(x + 1) = *p_row.add(x + 1) + row_sum + d1;
                *c_row.add(x + 2) = *p_row.add(x + 2) + row_sum + d2;
                *c_row.add(x + 3) = *p_row.add(x + 3) + row_sum + d3;
                row_sum += d3;
            }
            x += 4;
        }
        while x < width {
            unsafe {
                row_sum += to_d(*s_row.add(x));
                *c_row.add(x) = *p_row.add(x) + row_sum;
            }
            x += 1;
        }
    }
}

/// Compute `(height + 1) x (width + 1)` integral image (`u64` for `u8`/`u16`, `f64` for `f32`).
///
/// # Safety
/// `src` must hold `width * height` samples and `dst` must hold `(width + 1) * (height + 1)` `u64`/`f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_integral_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    sample_bytes: usize,
) -> i32 {
    let Some(s_len) = checked_samples(width, height, 1) else {
        return -1;
    };
    let Some(d_len) = checked_samples(width + 1, height + 1, 1) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let Some(s) = (unsafe { ffi_slice(src, s_len) }) else { return -1; };
            let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<u64>(), d_len) }) else { return -1; };
            integral_u64_parallel(s, d, width, height, u64::from, true);
            0
        }
        2 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), s_len) }) else { return -1; };
            let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<u64>(), d_len) }) else { return -1; };
            integral_u64_parallel(s, d, width, height, u64::from, false);
            0
        }
        4 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), s_len) }) else { return -1; };
            let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<f64>(), d_len) }) else { return -1; };
            integral_typed(s, d, width, height, f64::from);
            0
        }
        _ => -1,
    }
}

