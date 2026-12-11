use crate::parallel_rows_mut;

#[inline(always)]
fn morph_ext<T: Copy + PartialOrd>(a: T, b: T, is_dilate: bool) -> T {
    if is_dilate {
        if a > b { a } else { b }
    } else if a < b {
        a
    } else {
        b
    }
}

/// 1D Van Herk / Gil-Werman O(1)-per-pixel box erode/dilate for `k = 2*r + 1`.
fn van_herk_1d<T: Copy + PartialOrd>(
    row: &[T],
    out: &mut [T],
    prefix: &mut [T],
    suffix: &mut [T],
    r: usize,
    is_dilate: bool,
) {
    let n = row.len();
    let k = 2 * r + 1;
    let mut b0 = 0;
    while b0 < n {
        let b1 = (b0 + k).min(n);
        let mut p = row[b0];
        prefix[b0] = p;
        for i in (b0 + 1)..b1 {
            p = morph_ext(p, row[i], is_dilate);
            prefix[i] = p;
        }
        let mut s = row[b1 - 1];
        suffix[b1 - 1] = s;
        for i in (b0..(b1 - 1)).rev() {
            s = morph_ext(s, row[i], is_dilate);
            suffix[i] = s;
        }
        b0 = b1;
    }

    // Left border (window clipped at 0)
    let left_end = r.min(n);
    for x in 0..left_end {
        out[x] = prefix[(x + r).min(n - 1)];
    }
    // Interior: lo = x - r and hi = x + r span a block boundary of size k = 2r + 1
    if n > 2 * r {
        for x in r..(n - r) {
            out[x] = morph_ext(suffix[x - r], prefix[x + r], is_dilate);
        }
    }
    // Right border (window clipped at n - 1)
    let right_start = n.saturating_sub(r).max(left_end);
    for x in right_start..n {
        let lo = x.saturating_sub(r);
        let hi = n - 1;
        if lo / k == hi / k {
            out[x] = suffix[lo];
        } else {
            out[x] = morph_ext(suffix[lo], prefix[hi], is_dilate);
        }
    }
}

/// Separable 1D+1D morphological box `erode` (`is_dilate=false`) or `dilate` (`is_dilate=true`).
fn morph_box_t<T: Copy + PartialOrd + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ksize: usize,
    is_dilate: bool,
) {
    if ksize <= 1 {
        dst[..w * h].copy_from_slice(&src[..w * h]);
        return;
    }
    let r = ksize / 2;
    let k = 2 * r + 1;
    let mut tmp = src[..w * h].to_vec();

    // Horizontal 1D pass: src -> tmp
    parallel_rows_mut(&mut tmp, w, h, w * h, 16_384, |y0, chunk| {
        let mut prefix = src[..w].to_vec();
        let mut suffix = src[..w].to_vec();
        for (dy, out_row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let row = &src[y * w..(y + 1) * w];
            if w > k && r >= 2 {
                van_herk_1d(row, out_row, &mut prefix, &mut suffix, r, is_dilate);
            } else {
                for x in 0..w {
                    let lo = x.saturating_sub(r);
                    let hi = (x + r).min(w - 1);
                    let mut acc = row[lo];
                    for &v in &row[lo + 1..=hi] {
                        acc = morph_ext(acc, v, is_dilate);
                    }
                    out_row[x] = acc;
                }
            }
        }
    });

    // Vertical 1D pass: tmp -> dst (column-strip Van Herk for SIMD vectorization)
    if h > k && r >= 2 && w >= 64 {
        const COL_STRIP: usize = 64;
        let strips = w.div_ceil(COL_STRIP);
        let threads = crate::parallel_threads(h, w * h, 16_384).min(strips);
        let dst_ptr_addr = dst.as_mut_ptr() as usize;

        let process_strip = |s_idx: usize| {
            let x0 = s_idx * COL_STRIP;
            let sw = (w - x0).min(COL_STRIP);
            let mut prefix = vec![tmp[0]; h * sw];
            let mut suffix = vec![tmp[0]; h * sw];

            let mut b0 = 0;
            while b0 < h {
                let b1 = (b0 + k).min(h);
                prefix[b0 * sw..(b0 + 1) * sw].copy_from_slice(&tmp[b0 * w + x0..b0 * w + x0 + sw]);
                for y in (b0 + 1)..b1 {
                    let prev = &prefix[(y - 1) * sw..y * sw];
                    let cur = &tmp[y * w + x0..y * w + x0 + sw];
                    let mut row_buf = [tmp[0]; COL_STRIP];
                    for i in 0..sw {
                        row_buf[i] = morph_ext(prev[i], cur[i], is_dilate);
                    }
                    prefix[y * sw..(y + 1) * sw].copy_from_slice(&row_buf[..sw]);
                }
                suffix[(b1 - 1) * sw..b1 * sw]
                    .copy_from_slice(&tmp[(b1 - 1) * w + x0..(b1 - 1) * w + x0 + sw]);
                for y in (b0..(b1 - 1)).rev() {
                    let next = &suffix[(y + 1) * sw..(y + 2) * sw];
                    let cur = &tmp[y * w + x0..y * w + x0 + sw];
                    let mut row_buf = [tmp[0]; COL_STRIP];
                    for i in 0..sw {
                        row_buf[i] = morph_ext(next[i], cur[i], is_dilate);
                    }
                    suffix[y * sw..(y + 1) * sw].copy_from_slice(&row_buf[..sw]);
                }
                b0 = b1;
            }

            let dst_base = dst_ptr_addr as *mut T;
            let left_end = r.min(h);
            for y in 0..left_end {
                let p_idx = (y + r).min(h - 1);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        prefix[p_idx * sw..].as_ptr(),
                        dst_base.add(y * w + x0),
                        sw,
                    );
                }
            }
            if h > 2 * r {
                for y in r..(h - r) {
                    let s_row = &suffix[(y - r) * sw..(y - r + 1) * sw];
                    let p_row = &prefix[(y + r) * sw..(y + r + 1) * sw];
                    let d_row = unsafe { std::slice::from_raw_parts_mut(dst_base.add(y * w + x0), sw) };
                    for i in 0..sw {
                        d_row[i] = morph_ext(s_row[i], p_row[i], is_dilate);
                    }
                }
            }
            let right_start = h.saturating_sub(r).max(left_end);
            for y in right_start..h {
                let lo = y.saturating_sub(r);
                let hi = h - 1;
                let d_row = unsafe { std::slice::from_raw_parts_mut(dst_base.add(y * w + x0), sw) };
                if lo / k == hi / k {
                    d_row.copy_from_slice(&suffix[lo * sw..(lo + 1) * sw]);
                } else {
                    let s_row = &suffix[lo * sw..(lo + 1) * sw];
                    let p_row = &prefix[hi * sw..(hi + 1) * sw];
                    for i in 0..sw {
                        d_row[i] = morph_ext(s_row[i], p_row[i], is_dilate);
                    }
                }
            }
        };

        if threads > 1 {
            let per = strips.div_ceil(threads);
            crate::parallel_for(threads, threads, |t| {
                let s0 = t * per;
                let s1 = ((t + 1) * per).min(strips);
                for s in s0..s1 {
                    process_strip(s);
                }
            });
        } else {
            for s in 0..strips {
                process_strip(s);
            }
        }
        return;
    }

    parallel_rows_mut(dst, w, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(h - 1);
            out_row.copy_from_slice(&tmp[lo * w..(lo + 1) * w]);
            if is_dilate {
                for sy in lo + 1..=hi {
                    let in_row = &tmp[sy * w..(sy + 1) * w];
                    for x in 0..w {
                        if in_row[x] > out_row[x] {
                            out_row[x] = in_row[x];
                        }
                    }
                }
            } else {
                for sy in lo + 1..=hi {
                    let in_row = &tmp[sy * w..(sy + 1) * w];
                    for x in 0..w {
                        if in_row[x] < out_row[x] {
                            out_row[x] = in_row[x];
                        }
                    }
                }
            }
        }
    });
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn morph_3x3_u8_row_avx2<const DILATE: bool>(r0: &[u8], r1: &[u8], r2: &[u8], out: &mut [u8], w: usize) -> usize {
    use core::arch::x86_64::*;
    #[inline(always)]
    unsafe fn ext(a: __m256i, b: __m256i, dilate: bool) -> __m256i {
        unsafe { if dilate { _mm256_max_epu8(a, b) } else { _mm256_min_epu8(a, b) } }
    }
    let mut x = 1usize;
    unsafe {
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let dp = out.as_mut_ptr();
        while x + 33 <= w {
            let cm = ext(ext(_mm256_loadu_si256(p0.add(x).cast()), _mm256_loadu_si256(p1.add(x).cast()), DILATE), _mm256_loadu_si256(p2.add(x).cast()), DILATE);
            let lm = ext(ext(_mm256_loadu_si256(p0.add(x - 1).cast()), _mm256_loadu_si256(p1.add(x - 1).cast()), DILATE), _mm256_loadu_si256(p2.add(x - 1).cast()), DILATE);
            let rm = ext(ext(_mm256_loadu_si256(p0.add(x + 1).cast()), _mm256_loadu_si256(p1.add(x + 1).cast()), DILATE), _mm256_loadu_si256(p2.add(x + 1).cast()), DILATE);
            _mm256_storeu_si256(dp.add(x).cast(), ext(ext(lm, cm, DILATE), rm, DILATE));
            x += 32;
        }
    }
    x
}

fn morph_3x3_u8(src: &[u8], dst: &mut [u8], w: usize, h: usize, is_dilate: bool) {
    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();
    parallel_rows_mut(dst, w, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let r0 = &src[y.saturating_sub(1) * w..][..w];
            let r1 = &src[y * w..][..w];
            let r2 = &src[(y + 1).min(h - 1) * w..][..w];
            if w >= 3 {
                let c0 = morph_ext(morph_ext(r0[0], r1[0], is_dilate), r2[0], is_dilate);
                let c1 = morph_ext(morph_ext(r0[1], r1[1], is_dilate), r2[1], is_dilate);
                out_row[0] = morph_ext(c0, c1, is_dilate);
                #[allow(unused_mut)]
                let mut x = 1usize;
                #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                if use_avx2 && w >= 34 {
                    x = unsafe {
                        if is_dilate {
                            morph_3x3_u8_row_avx2::<true>(r0, r1, r2, out_row, w)
                        } else {
                            morph_3x3_u8_row_avx2::<false>(r0, r1, r2, out_row, w)
                        }
                    };
                }
                while x + 1 < w {
                    let vl = morph_ext(morph_ext(r0[x - 1], r1[x - 1], is_dilate), r2[x - 1], is_dilate);
                    let vm = morph_ext(morph_ext(r0[x], r1[x], is_dilate), r2[x], is_dilate);
                    let vr = morph_ext(morph_ext(r0[x + 1], r1[x + 1], is_dilate), r2[x + 1], is_dilate);
                    out_row[x] = morph_ext(morph_ext(vl, vm, is_dilate), vr, is_dilate);
                    x += 1;
                }
                let lx = w - 1;
                let cl = morph_ext(morph_ext(r0[lx - 1], r1[lx - 1], is_dilate), r2[lx - 1], is_dilate);
                let cr = morph_ext(morph_ext(r0[lx], r1[lx], is_dilate), r2[lx], is_dilate);
                out_row[lx] = morph_ext(cl, cr, is_dilate);
            } else {
                for x in 0..w {
                    let lo = x.saturating_sub(1);
                    let hi = (x + 1).min(w - 1);
                    let mut acc = r0[lo];
                    for rx in [r0, r1, r2] {
                        for &v in &rx[lo..=hi] {
                            acc = morph_ext(acc, v, is_dilate);
                        }
                    }
                    out_row[x] = acc;
                }
            }
        }
    });
}

/// Separable box morphology on 2D plane: `op=0` erode, `op=1` dilate.
/// `sample_bytes`: 1 (`u8`), 2 (`u16`), 4 (`f32`).
///
/// # Safety
/// `src_ptr` and `dst_ptr` must be valid for `width * height` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_morph_v1(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    width: u32,
    height: u32,
    ksize: u32,
    op: i32,
    sample_bytes: u32,
) -> i32 {
    let Some(n) = crate::checked_samples(width as usize, height as usize, 1) else {
        return -1;
    };
    if op != 0 && op != 1 {
        return -2;
    }
    let w = width as usize;
    let h = height as usize;
    let k = (ksize as usize).max(1);
    let is_dilate = op == 1;

    match sample_bytes {
        1 => {
            let (Some(src), Some(dst)) = (unsafe { crate::ffi_slice(src_ptr, n) }, unsafe { crate::ffi_slice_mut(dst_ptr, n) }) else { return -1; };
            if k == 3 {
                morph_3x3_u8(src, dst, w, h, is_dilate);
            } else {
                morph_box_t(src, dst, w, h, k, is_dilate);
            }
            0
        }
        2 => {
            let (Some(src), Some(dst)) = (unsafe { crate::ffi_slice(src_ptr.cast::<u16>(), n) }, unsafe { crate::ffi_slice_mut(dst_ptr.cast::<u16>(), n) }) else { return -1; };
            morph_box_t(src, dst, w, h, k, is_dilate);
            0
        }
        4 => {
            let (Some(src), Some(dst)) = (unsafe { crate::ffi_slice(src_ptr.cast::<f32>(), n) }, unsafe { crate::ffi_slice_mut(dst_ptr.cast::<f32>(), n) }) else { return -1; };
            morph_box_t(src, dst, w, h, k, is_dilate);
            0
        }
        _ => -3,
    }
}

/// Fast Immerkaer 3x3 noise sigma estimate (normalized to `[0, 1]`) on `u8` 1ch/3ch BGR.
///
/// # Safety
/// `src_ptr` must be valid for `width * height * channels` bytes, and `out_sigma` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_noise_sigma_v1(
    src_ptr: *const u8,
    width: u32,
    height: u32,
    channels: u32,
    sample_bytes: u32,
    out_sigma: *mut f32,
) -> i32 {
    if out_sigma.is_null() || width < 4 || height < 4 || sample_bytes != 1 {
        return -1;
    }
    let ch = channels as usize;
    if ch != 1 && ch != 3 {
        return -2;
    }
    let w = width as usize;
    let h = height as usize;
    let Some(n) = crate::checked_samples(w, h, ch) else {
        return -1;
    };
    let Some(src) = (unsafe { crate::ffi_slice(src_ptr, n) }) else {
        return -1;
    };

    let inner_rows = h - 2;
    let threads = crate::parallel_threads(inner_rows, w * h, 16_384);
    let mut hist = [0_u32; 1024];

    let process_band = |y_start: usize, y_end: usize, local_hist: &mut [u32; 1024]| {
        let mut r0 = vec![0_i32; w];
        let mut r1 = vec![0_i32; w];
        let mut r2 = vec![0_i32; w];

        let fill_gray = |y: usize, dst: &mut [i32]| {
            if ch == 1 {
                let row = &src[y * w..(y + 1) * w];
                for x in 0..w {
                    dst[x] = i32::from(row[x]);
                }
            } else {
                let row = &src[y * w * 3..(y + 1) * w * 3];
                for x in 0..w {
                    let p = x * 3;
                    dst[x] = (29 * i32::from(row[p]) + 150 * i32::from(row[p + 1]) + 77 * i32::from(row[p + 2]) + 128) >> 8;
                }
            }
        };

        fill_gray(y_start - 1, &mut r0);
        fill_gray(y_start, &mut r1);
        for y in y_start..y_end {
            fill_gray(y + 1, &mut r2);
            for x in 1..(w - 1) {
                let lap = (r0[x - 1] - 2 * r0[x] + r0[x + 1])
                    - 2 * (r1[x - 1] - 2 * r1[x] + r1[x + 1])
                    + (r2[x - 1] - 2 * r2[x] + r2[x + 1]);
                let idx = (lap.unsigned_abs() as usize).min(1023);
                local_hist[idx] += 1;
            }
            std::mem::swap(&mut r0, &mut r1);
            std::mem::swap(&mut r1, &mut r2);
        }
    };

    if threads > 1 {
        let per = inner_rows.div_ceil(threads);
        let locals: Vec<std::sync::Mutex<[u32; 1024]>> =
            (0..threads).map(|_| std::sync::Mutex::new([0_u32; 1024])).collect();
        crate::parallel_for(threads, threads, |t| {
            let y0 = 1 + t * per;
            let y1 = (1 + (t + 1) * per).min(h - 1);
            if y0 < y1
                && let Ok(mut lh) = locals[t].lock() {
                    process_band(y0, y1, &mut lh);
                }
        });
        for m in locals {
            if let Ok(lh) = m.into_inner() {
                for (d, &s) in hist.iter_mut().zip(lh.iter()) {
                    *d += s;
                }
            }
        }
    } else {
        process_band(1, h - 1, &mut hist);
    }

    let total = (w - 2) * (h - 2);
    let target = total / 2;
    let mut acc = 0_usize;
    let mut med = 0_usize;
    for (val, &cnt) in hist.iter().enumerate() {
        acc += cnt as usize;
        if acc > target {
            med = val;
            break;
        }
    }
    let sigma = (med as f32 / 255.0) * 1.4826 / 6.0;
    unsafe { *out_sigma = sigma.max(0.005); }
    0
}

/// Temporal EMA denoiser for `(H, W, 4)` BGRA/RGB32 `u8` frames with 4x4 block motion mask.
///
/// Static blocks are blended as `(1 - alpha) * prev + alpha * cur`; moving blocks (and their
/// 3x3 block neighborhood) are copied directly from `cur` to prevent ghosting.
///
/// # Safety
/// `cur`, `prev`, and `out` must be valid for `w * h * 4` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_temporal_denoise_bgra_v1(
    cur: *const u8,
    prev: *const u8,
    out: *mut u8,
    w: usize,
    h: usize,
    alpha: f32,
    motion_threshold: u8,
) -> i32 {
    if !alpha.is_finite() {
        return -1;
    }
    let Some(bytes) = crate::checked_samples(w, h, 4) else {
        return -1;
    };
    let (Some(cur_s), Some(prev_s), Some(out_s)) = (
        unsafe { crate::ffi_slice(cur, bytes) },
        unsafe { crate::ffi_slice(prev, bytes) },
        unsafe { crate::ffi_slice_mut(out, bytes) },
    ) else {
        return -1;
    };
    let a = alpha.clamp(0.01, 0.99);
    let a_q = (a * 1024.0 + 0.5).round() as u32;
    let inv_q = 1024u32.saturating_sub(a_q);
    let thr = motion_threshold as u32;

    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut raw_motion = vec![0u8; bw * bh];
    let row_bytes = w * 4;

    parallel_rows_mut(&mut raw_motion, bw, bh, w * h, 32_768, |by0, m_chunk| {
        for (dby, m_row) in m_chunk.chunks_exact_mut(bw).enumerate() {
            let by = by0 + dby;
            let y0 = by * 4;
            let y1 = (y0 + 4).min(h);
            for (bx, slot) in m_row.iter_mut().enumerate() {
                let x0 = bx * 4;
                let x1 = (x0 + 4).min(w);
                let mut sum_diff = 0u32;
                let mut cnt = 0u32;
                for y in y0..y1 {
                    let r_off = y * row_bytes;
                    for x in x0..x1 {
                        let p = r_off + x * 4;
                        let lc = (cur_s[p] as u32 * 29 + cur_s[p + 1] as u32 * 150 + cur_s[p + 2] as u32 * 77) >> 8;
                        let lp = (prev_s[p] as u32 * 29 + prev_s[p + 1] as u32 * 150 + prev_s[p + 2] as u32 * 77) >> 8;
                        sum_diff += lc.abs_diff(lp);
                        cnt += 1;
                    }
                }
                if cnt > 0 && (sum_diff / cnt) > thr {
                    *slot = 1;
                }
            }
        }
    });

    let mut dilated = vec![0u8; bw * bh];
    parallel_rows_mut(&mut dilated, bw, bh, w * h, 65_536, |by0, d_chunk| {
        for (dby, d_row) in d_chunk.chunks_exact_mut(bw).enumerate() {
            let by = by0 + dby;
            let y_lo = by.saturating_sub(1);
            let y_hi = (by + 1).min(bh - 1);
            for (bx, slot) in d_row.iter_mut().enumerate() {
                let x_lo = bx.saturating_sub(1);
                let x_hi = (bx + 1).min(bw - 1);
                let mut hit = 0u8;
                'outer: for yy in y_lo..=y_hi {
                    for xx in x_lo..=x_hi {
                        if raw_motion[yy * bw + xx] != 0 {
                            hit = 1;
                            break 'outer;
                        }
                    }
                }
                *slot = hit;
            }
        }
    });

    parallel_rows_mut(out_s, row_bytes, h, w * h, 32_768, |y0, chunk| {
        for (dy, out_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            let y = y0 + dy;
            let by = y / 4;
            let m_row = &dilated[by * bw..(by + 1) * bw];
            let r_off = y * row_bytes;
            let c_row = &cur_s[r_off..r_off + row_bytes];
            let p_row = &prev_s[r_off..r_off + row_bytes];
            for bx in 0..bw {
                let x0 = bx * 4;
                let x1 = (x0 + 4).min(w);
                let b0 = x0 * 4;
                let b1 = x1 * 4;
                if m_row[bx] != 0 {
                    out_row[b0..b1].copy_from_slice(&c_row[b0..b1]);
                } else {
                    for px in (b0..b1).step_by(4) {
                        out_row[px] = ((inv_q * p_row[px] as u32 + a_q * c_row[px] as u32 + 512) >> 10) as u8;
                        out_row[px + 1] = ((inv_q * p_row[px + 1] as u32 + a_q * c_row[px + 1] as u32 + 512) >> 10) as u8;
                        out_row[px + 2] = ((inv_q * p_row[px + 2] as u32 + a_q * c_row[px + 2] as u32 + 512) >> 10) as u8;
                        out_row[px + 3] = c_row[px + 3];
                    }
                }
            }
        }
    });
    0
}

