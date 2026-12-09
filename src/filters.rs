//! Image filtering primitives: separable Gaussian blur, 3x3 Sobel,
//! separable morphological erode/dilate, and Richardson-Lucy deconvolution.

use crate::parallel_rows_mut;

#[inline]
fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    let mut x = i;
    while x < 0 || x >= n {
        if x < 0 {
            x = -x - 1;
        }
        if x >= n {
            x = 2 * n - 1 - x;
        }
    }
    x as usize
}

/// Build normalized 1D Gaussian kernel (`OpenCV`-compatible radius: `ceil(3*sigma)`).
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

fn gaussian_blur_f32_plane(src: &[f32], dst: &mut [f32], w: usize, h: usize, sigma: f32) {
    let kernel = gaussian_kernel_1d(sigma);
    let r = kernel.len() / 2;
    let mut tmp = vec![0.0_f32; w * h];

    // Horizontal pass: src -> tmp
    parallel_rows_mut(&mut tmp, w, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let row = &src[y * w..(y + 1) * w];
            if w > 2 * r {
                for x in 0..r {
                    let mut acc = 0.0_f32;
                    for (ki, &k) in kernel.iter().enumerate() {
                        acc += row[reflect_idx(x as isize + ki as isize - r as isize, w)] * k;
                    }
                    out_row[x] = acc;
                }
                let mut x = r;
                while x + 4 <= w - r {
                    let mut a0 = 0.0_f32;
                    let mut a1 = 0.0_f32;
                    let mut a2 = 0.0_f32;
                    let mut a3 = 0.0_f32;
                    let base = x - r;
                    for (ki, &k) in kernel.iter().enumerate() {
                        let p = base + ki;
                        a0 += row[p] * k;
                        a1 += row[p + 1] * k;
                        a2 += row[p + 2] * k;
                        a3 += row[p + 3] * k;
                    }
                    out_row[x] = a0;
                    out_row[x + 1] = a1;
                    out_row[x + 2] = a2;
                    out_row[x + 3] = a3;
                    x += 4;
                }
                while x < w - r {
                    let mut acc = 0.0_f32;
                    for (&p, &k) in row[x - r..=x + r].iter().zip(kernel.iter()) {
                        acc += p * k;
                    }
                    out_row[x] = acc;
                    x += 1;
                }
                for x in (w - r)..w {
                    let mut acc = 0.0_f32;
                    for (ki, &k) in kernel.iter().enumerate() {
                        acc += row[reflect_idx(x as isize + ki as isize - r as isize, w)] * k;
                    }
                    out_row[x] = acc;
                }
            } else {
                for x in 0..w {
                    let mut acc = 0.0_f32;
                    for (ki, &k) in kernel.iter().enumerate() {
                        acc += row[reflect_idx(x as isize + ki as isize - r as isize, w)] * k;
                    }
                    out_row[x] = acc;
                }
            }
        }
    });

    // Vertical pass: tmp -> dst (single write pass with 8-wide register accumulation)
    parallel_rows_mut(dst, w, h, w * h, 16_384, |y0, chunk| {
        let mut rows: Vec<&[f32]> = Vec::with_capacity(kernel.len());
        for (dy, out_row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            rows.clear();
            for ki in 0..kernel.len() {
                let sy = reflect_idx(y as isize + ki as isize - r as isize, h);
                rows.push(&tmp[sy * w..(sy + 1) * w]);
            }
            let mut x = 0;
            while x + 8 <= w {
                let mut acc = [0.0_f32; 8];
                for (&in_row, &k) in rows.iter().zip(kernel.iter()) {
                    let s = &in_row[x..x + 8];
                    for i in 0..8 {
                        acc[i] += s[i] * k;
                    }
                }
                out_row[x..x + 8].copy_from_slice(&acc);
                x += 8;
            }
            while x < w {
                let mut acc = 0.0_f32;
                for (&in_row, &k) in rows.iter().zip(kernel.iter()) {
                    acc += in_row[x] * k;
                }
                out_row[x] = acc;
                x += 1;
            }
        }
    });
}

fn gaussian_blur_f32_3ch(src: &[f32], dst: &mut [f32], w: usize, h: usize, sigma: f32) {
    let kernel = gaussian_kernel_1d(sigma);
    let r = kernel.len() / 2;
    let row_elems = w * 3;
    let mut tmp = vec![0.0_f32; row_elems * h];

    parallel_rows_mut(&mut tmp, row_elems, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_row) in chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            let row = &src[y * row_elems..(y + 1) * row_elems];
            for x in 0..w {
                let mut a0 = 0.0_f32;
                let mut a1 = 0.0_f32;
                let mut a2 = 0.0_f32;
                if x >= r && x + r < w {
                    for (ki, &k) in kernel.iter().enumerate() {
                        let p = (x + ki - r) * 3;
                        a0 += row[p] * k;
                        a1 += row[p + 1] * k;
                        a2 += row[p + 2] * k;
                    }
                } else {
                    for (ki, &k) in kernel.iter().enumerate() {
                        let sx = reflect_idx(x as isize + ki as isize - r as isize, w) * 3;
                        a0 += row[sx] * k;
                        a1 += row[sx + 1] * k;
                        a2 += row[sx + 2] * k;
                    }
                }
                let d = x * 3;
                out_row[d] = a0;
                out_row[d + 1] = a1;
                out_row[d + 2] = a2;
            }
        }
    });

    parallel_rows_mut(dst, row_elems, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_row) in chunk.chunks_exact_mut(row_elems).enumerate() {
            let y = y0 + dy;
            out_row.fill(0.0);
            for (ki, &k) in kernel.iter().enumerate() {
                let sy = reflect_idx(y as isize + ki as isize - r as isize, h);
                let in_row = &tmp[sy * row_elems..(sy + 1) * row_elems];
                for i in 0..row_elems {
                    out_row[i] += in_row[i] * k;
                }
            }
        }
    });
}

fn gaussian_blur_u8(src: &[u8], dst: &mut [u8], w: usize, h: usize, ch: usize, sigma: f32) {
    let n = w * h * ch;
    let src_f: Vec<f32> = src[..n].iter().map(|&v| v as f32).collect();
    let mut dst_f = vec![0.0_f32; n];
    if ch == 1 {
        gaussian_blur_f32_plane(&src_f, &mut dst_f, w, h, sigma);
    } else {
        gaussian_blur_f32_3ch(&src_f, &mut dst_f, w, h, sigma);
    }
    for (o, &v) in dst[..n].iter_mut().zip(dst_f.iter()) {
        *o = v.round().clamp(0.0, 255.0) as u8;
    }
}

fn gaussian_blur_u16(src: &[u16], dst: &mut [u16], w: usize, h: usize, ch: usize, sigma: f32) {
    let n = w * h * ch;
    let src_f: Vec<f32> = src[..n].iter().map(|&v| v as f32).collect();
    let mut dst_f = vec![0.0_f32; n];
    if ch == 1 {
        gaussian_blur_f32_plane(&src_f, &mut dst_f, w, h, sigma);
    } else {
        gaussian_blur_f32_3ch(&src_f, &mut dst_f, w, h, sigma);
    }
    for (o, &v) in dst[..n].iter_mut().zip(dst_f.iter()) {
        *o = v.round().clamp(0.0, 65535.0) as u16;
    }
}

/// Separable 1D+1D Gaussian blur (`BORDER_REFLECT`).
/// `sample_bytes`: 1 (`u8`), 2 (`u16`), 4 (`f32`). `channels`: 1 or 3.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_gaussian_blur_v1(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    width: u32,
    height: u32,
    channels: u32,
    sigma: f32,
    sample_bytes: u32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let ch = channels as usize;
    if ch != 1 && ch != 3 {
        return -2;
    }
    let w = width as usize;
    let h = height as usize;
    let elems = w * h * ch;

    match sample_bytes {
        1 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr, elems) };
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, elems) };
            gaussian_blur_u8(src, dst, w, h, ch, sigma);
            0
        }
        2 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u16, elems) };
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u16, elems) };
            gaussian_blur_u16(src, dst, w, h, ch, sigma);
            0
        }
        4 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, elems) };
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, elems) };
            if ch == 1 {
                gaussian_blur_f32_plane(src, dst, w, h, sigma);
            } else {
                gaussian_blur_f32_3ch(src, dst, w, h, sigma);
            }
            0
        }
        _ => -3,
    }
}

fn sobel_3x3_f32(src: &[f32], gx: &mut [f32], gy: &mut [f32], w: usize, h: usize) {
    // Horizontal derivative pass + vertical smoothing can also be done directly in 3x3
    // since we have 3 rows in cache; direct 3x3 is fast and avoids temporary buffer.
    parallel_rows_mut(gx, w, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_gx) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let ym1 = reflect_idx(y as isize - 1, h);
            let yp1 = reflect_idx(y as isize + 1, h);
            let r0 = &src[ym1 * w..(ym1 + 1) * w];
            let r1 = &src[y * w..(y + 1) * w];
            let r2 = &src[yp1 * w..(yp1 + 1) * w];

            if w >= 3 {
                let x0 = reflect_idx(-1, w);
                out_gx[0] = (r0[1] - r0[x0]) + 2.0 * (r1[1] - r1[x0]) + (r2[1] - r2[x0]);

                for x in 1..w - 1 {
                    out_gx[x] = (r0[x + 1] - r0[x - 1])
                        + 2.0 * (r1[x + 1] - r1[x - 1])
                        + (r2[x + 1] - r2[x - 1]);
                }

                let x1 = reflect_idx(w as isize, w);
                out_gx[w - 1] =
                    (r0[x1] - r0[w - 2]) + 2.0 * (r1[x1] - r1[w - 2]) + (r2[x1] - r2[w - 2]);
            } else {
                for x in 0..w {
                    let xm1 = reflect_idx(x as isize - 1, w);
                    let xp1 = reflect_idx(x as isize + 1, w);
                    out_gx[x] =
                        (r0[xp1] - r0[xm1]) + 2.0 * (r1[xp1] - r1[xm1]) + (r2[xp1] - r2[xm1]);
                }
            }
        }
    });

    parallel_rows_mut(gy, w, h, w * h, 16_384, |y0, chunk| {
        for (dy, out_gy) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let ym1 = reflect_idx(y as isize - 1, h);
            let yp1 = reflect_idx(y as isize + 1, h);
            let r0 = &src[ym1 * w..(ym1 + 1) * w];
            let r2 = &src[yp1 * w..(yp1 + 1) * w];

            if w >= 3 {
                let x0 = reflect_idx(-1, w);
                out_gy[0] = (r2[x0] - r0[x0]) + 2.0 * (r2[0] - r0[0]) + (r2[1] - r0[1]);

                for x in 1..w - 1 {
                    out_gy[x] = (r2[x - 1] - r0[x - 1])
                        + 2.0 * (r2[x] - r0[x])
                        + (r2[x + 1] - r0[x + 1]);
                }

                let x1 = reflect_idx(w as isize, w);
                out_gy[w - 1] =
                    (r2[w - 2] - r0[w - 2]) + 2.0 * (r2[w - 1] - r0[w - 1]) + (r2[x1] - r0[x1]);
            } else {
                for x in 0..w {
                    let xm1 = reflect_idx(x as isize - 1, w);
                    let xp1 = reflect_idx(x as isize + 1, w);
                    out_gy[x] =
                        (r2[xm1] - r0[xm1]) + 2.0 * (r2[x] - r0[x]) + (r2[xp1] - r0[xp1]);
                }
            }
        }
    });
}

/// 3x3 Sobel gradients (`gx`, `gy` as `f32`) on 2D grayscale image (`u8`/`u16`/`f32`).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_sobel_v1(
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
    let n = w * h;
    let gx = unsafe { std::slice::from_raw_parts_mut(dst_gx_ptr, n) };
    let gy = unsafe { std::slice::from_raw_parts_mut(dst_gy_ptr, n) };

    match sample_bytes {
        1 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
            let src_f: Vec<f32> = src.iter().map(|&v| v as f32).collect();
            sobel_3x3_f32(&src_f, gx, gy, w, h);
            0
        }
        2 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u16, n) };
            let src_f: Vec<f32> = src.iter().map(|&v| v as f32).collect();
            sobel_3x3_f32(&src_f, gx, gy, w, h);
            0
        }
        4 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, n) };
            sobel_3x3_f32(src, gx, gy, w, h);
            0
        }
        _ => -3,
    }
}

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
            std::thread::scope(|scope| {
                for t in 0..threads {
                    let s0 = t * per;
                    let s1 = ((t + 1) * per).min(strips);
                    if s0 < s1 {
                        scope.spawn(move || {
                            for s in s0..s1 {
                                process_strip(s);
                            }
                        });
                    }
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

/// Separable box morphology on 2D plane: `op=0` erode, `op=1` dilate.
/// `sample_bytes`: 1 (`u8`), 2 (`u16`), 4 (`f32`).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_morph_v1(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    width: u32,
    height: u32,
    ksize: u32,
    op: i32,
    sample_bytes: u32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || width == 0 || height == 0 {
        return -1;
    }
    if op != 0 && op != 1 {
        return -2;
    }
    let w = width as usize;
    let h = height as usize;
    let n = w * h;
    let k = (ksize as usize).max(1);
    let is_dilate = op == 1;

    match sample_bytes {
        1 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, n) };
            morph_box_t(src, dst, w, h, k, is_dilate);
            0
        }
        2 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u16, n) };
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u16, n) };
            morph_box_t(src, dst, w, h, k, is_dilate);
            0
        }
        4 => {
            let src = unsafe { std::slice::from_raw_parts(src_ptr as *const f32, n) };
            let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, n) };
            morph_box_t(src, dst, w, h, k, is_dilate);
            0
        }
        _ => -3,
    }
}

/// Richardson-Lucy deconvolution for a symmetric Gaussian PSF on a 2D `f32` plane.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_richardson_lucy_v1(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    width: u32,
    height: u32,
    sigma: f32,
    iterations: u32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let w = width as usize;
    let h = height as usize;
    let n = w * h;
    let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
    let est = unsafe { std::slice::from_raw_parts_mut(dst_ptr, n) };

    est.copy_from_slice(src);
    if iterations == 0 || sigma <= 0.05 {
        return 0;
    }

    let mut conv = vec![0.0_f32; n];
    let mut ratio = vec![0.0_f32; n];
    let mut corr = vec![0.0_f32; n];
    let eps = 1e-4_f32;

    for _ in 0..iterations {
        gaussian_blur_f32_plane(est, &mut conv, w, h, sigma);
        for i in 0..n {
            ratio[i] = src[i] / conv[i].max(eps);
        }
        gaussian_blur_f32_plane(&ratio, &mut corr, w, h, sigma);
        for i in 0..n {
            est[i] *= corr[i];
        }
    }
    0
}

/// Fast Immerkaer 3x3 noise sigma estimate (normalized to `[0, 1]`) on `u8` 1ch/3ch BGR.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_noise_sigma_v1(
    src_ptr: *const u8,
    width: u32,
    height: u32,
    channels: u32,
    sample_bytes: u32,
    out_sigma: *mut f32,
) -> i32 {
    if src_ptr.is_null() || out_sigma.is_null() || width < 4 || height < 4 || sample_bytes != 1 {
        return -1;
    }
    let ch = channels as usize;
    if ch != 1 && ch != 3 {
        return -2;
    }
    let w = width as usize;
    let h = height as usize;
    let src = unsafe { std::slice::from_raw_parts(src_ptr, w * h * ch) };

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
        let mut locals = vec![[0_u32; 1024]; threads];
        std::thread::scope(|scope| {
            for (t, lh) in locals.iter_mut().enumerate() {
                let y0 = 1 + t * per;
                let y1 = (1 + (t + 1) * per).min(h - 1);
                if y0 < y1 {
                    scope.spawn(move || process_band(y0, y1, lh));
                }
            }
        });
        for lh in &locals {
            for (d, &s) in hist.iter_mut().zip(lh.iter()) {
                *d += s;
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
    if cur.is_null() || prev.is_null() || out.is_null() || w == 0 || h == 0 || !alpha.is_finite() {
        return -1;
    }
    let Some(bytes) = w.checked_mul(h).and_then(|p| p.checked_mul(4)) else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }
    let a = alpha.clamp(0.01, 0.99);
    let one_m_a = 1.0 - a;
    let thr = motion_threshold as u32;
    let cur_s = unsafe { std::slice::from_raw_parts(cur, bytes) };
    let prev_s = unsafe { std::slice::from_raw_parts(prev, bytes) };
    let out_s = unsafe { std::slice::from_raw_parts_mut(out, bytes) };

    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut raw_motion = vec![0u8; bw * bh];
    let row_bytes = w * 4;

    for (by, m_row) in raw_motion.chunks_exact_mut(bw).enumerate() {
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

    let mut dilated = vec![0u8; bw * bh];
    for by in 0..bh {
        let y_lo = by.saturating_sub(1);
        let y_hi = (by + 1).min(bh - 1);
        for bx in 0..bw {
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
            dilated[by * bw + bx] = hit;
        }
    }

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
                        out_row[px] = (one_m_a * p_row[px] as f32 + a * c_row[px] as f32 + 0.5) as u8;
                        out_row[px + 1] = (one_m_a * p_row[px + 1] as f32 + a * c_row[px + 1] as f32 + 0.5) as u8;
                        out_row[px + 2] = (one_m_a * p_row[px + 2] as f32 + a * c_row[px + 2] as f32 + 0.5) as u8;
                        out_row[px + 3] = c_row[px + 3];
                    }
                }
            }
        }
    });
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gaussian_blur_constant_plane_preserved() {
        let w = 32_u32;
        let h = 24_u32;
        let src = vec![128_u8; (w * h) as usize];
        let mut dst = vec![0_u8; (w * h) as usize];
        let rc = mars_isp_gaussian_blur_v1(src.as_ptr(), dst.as_mut_ptr(), w, h, 1, 1.5, 1);
        assert_eq!(rc, 0);
        assert!(dst.iter().all(|&v| v == 128));
    }

    #[test]
    fn test_gaussian_blur_f32_smooths_impulse() {
        let w = 15_usize;
        let h = 15_usize;
        let mut src = vec![0.0_f32; w * h];
        src[7 * w + 7] = 100.0;
        let mut dst = vec![0.0_f32; w * h];
        let rc = mars_isp_gaussian_blur_v1(
            src.as_ptr() as *const u8,
            dst.as_mut_ptr() as *mut u8,
            w as u32,
            h as u32,
            1,
            1.2,
            4,
        );
        assert_eq!(rc, 0);
        assert!(dst[7 * w + 7] < 50.0 && dst[7 * w + 7] > 5.0);
        let sum: f32 = dst.iter().sum();
        assert!((sum - 100.0).abs() < 1e-3, "sum={sum}");
    }

    #[test]
    fn test_sobel_linear_ramp() {
        let w = 16_usize;
        let h = 12_usize;
        let mut src = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                src[y * w + x] = (x as f32) * 3.0 + (y as f32) * 5.0;
            }
        }
        let mut gx = vec![0.0_f32; w * h];
        let mut gy = vec![0.0_f32; w * h];
        let rc = mars_isp_sobel_v1(
            src.as_ptr() as *const u8,
            gx.as_mut_ptr(),
            gy.as_mut_ptr(),
            w as u32,
            h as u32,
            4,
        );
        assert_eq!(rc, 0);
        // Interior gradient is 8 * slope
        assert!((gx[5 * w + 8] - 24.0).abs() < 1e-4);
        assert!((gy[5 * w + 8] - 40.0).abs() < 1e-4);
    }

    #[test]
    fn test_morph_erode_dilate_u8() {
        let w = 9_usize;
        let h = 9_usize;
        let mut src = vec![10_u8; w * h];
        src[4 * w + 4] = 200;
        let mut dil = vec![0_u8; w * h];
        let mut ero = vec![0_u8; w * h];

        assert_eq!(
            mars_isp_morph_v1(src.as_ptr(), dil.as_mut_ptr(), w as u32, h as u32, 3, 1, 1),
            0
        );
        assert_eq!(dil[3 * w + 3], 200);
        assert_eq!(dil[5 * w + 5], 200);
        assert_eq!(dil[0], 10);

        assert_eq!(
            mars_isp_morph_v1(dil.as_ptr(), ero.as_mut_ptr(), w as u32, h as u32, 3, 0, 1),
            0
        );
        // Dilated 3x3 block eroded back by 3x3 restores center peak
        assert_eq!(ero[4 * w + 4], 200);
        assert_eq!(ero[3 * w + 3], 10);
    }

    #[test]
    fn test_richardson_lucy_sharpens_blurred_spot() {
        let w = 21_usize;
        let h = 21_usize;
        let mut clean = vec![10.0_f32; w * h];
        clean[10 * w + 10] = 200.0;
        let mut blurred = vec![0.0_f32; w * h];
        gaussian_blur_f32_plane(&clean, &mut blurred, w, h, 1.3);

        let mut deconv = vec![0.0_f32; w * h];
        let rc = mars_isp_richardson_lucy_v1(
            blurred.as_ptr(),
            deconv.as_mut_ptr(),
            w as u32,
            h as u32,
            1.3,
            12,
        );
        assert_eq!(rc, 0);
        assert!(deconv[10 * w + 10] > blurred[10 * w + 10] * 1.5);
    }

    #[test]
    fn test_temporal_denoise_bgra_static_and_motion() {
        let (w, h) = (16usize, 16usize);
        let prev = vec![100u8; w * h * 4];
        let mut cur = vec![104u8; w * h * 4];
        // High-contrast moving block at top-left (0..4, 0..4)
        for y in 0..4 {
            for x in 0..4 {
                let p = (y * w + x) * 4;
                cur[p] = 200;
                cur[p + 1] = 200;
                cur[p + 2] = 200;
            }
        }
        let mut out = vec![0u8; w * h * 4];
        let rc = unsafe {
            mars_isp_temporal_denoise_bgra_v1(
                cur.as_ptr(),
                prev.as_ptr(),
                out.as_mut_ptr(),
                w,
                h,
                0.25,
                10,
            )
        };
        assert_eq!(rc, 0);
        // Moving block copied directly
        assert_eq!(out[0], 200);
        // Far static block blended: 0.75 * 100 + 0.25 * 104 = 101
        let far = (12 * w + 12) * 4;
        assert_eq!(out[far], 101);
    }
}
