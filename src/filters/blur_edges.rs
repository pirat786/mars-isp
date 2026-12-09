use crate::parallel_rows_mut;
use super::reflect_idx;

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

pub(super) fn gaussian_blur_f32_plane(src: &[f32], dst: &mut [f32], w: usize, h: usize, sigma: f32) {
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
