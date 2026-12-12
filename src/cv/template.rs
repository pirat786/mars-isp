use crate::{checked_samples, ffi_slice, ffi_slice_mut, parallel_for, parallel_rows_mut, parallel_threads};
use realfft::RealFftPlanner;
use rustfft::{FftPlanner, num_complex::Complex};

fn next_smooth_235_even(n: usize) -> usize {
    if n <= 2 {
        return 2;
    }
    let mut best = n.next_power_of_two();
    let mut p2 = 2usize;
    while p2 < best {
        let mut p23 = p2;
        while p23 < best {
            let mut v = p23;
            while v < n {
                v = v.saturating_mul(5);
            }
            if v < best {
                best = v;
            }
            p23 = p23.saturating_mul(3);
        }
        p2 = p2.saturating_mul(2);
    }
    best
}

fn transpose_tiled(src: &[Complex<f32>], dst: &mut [Complex<f32>], w: usize, h: usize) {
    const B: usize = 32;
    let bh = h.div_ceil(B);
    let threads = parallel_threads(bh, w * h, 16_384);
    let per = bh.div_ceil(threads);
    let dst_addr = dst.as_mut_ptr() as usize;
    parallel_for(threads, threads, |t| {
        let by0 = t * per;
        if by0 >= bh {
            return;
        }
        let by1 = (by0 + per).min(bh);
        let dp = dst_addr as *mut Complex<f32>;
        for by in by0..by1 {
            let y0 = by * B;
            let y1 = (y0 + B).min(h);
            for x0 in (0..w).step_by(B) {
                let x1 = (x0 + B).min(w);
                for y in y0..y1 {
                    let sr = &src[y * w..];
                    for x in x0..x1 {
                        unsafe { *dp.add(x * h + y) = sr[x]; }
                    }
                }
            }
        }
    });
}

pub(super) fn rfft2d_forward_colmajor(
    real_in: &mut [f32],
    colmajor_out: &mut [Complex<f32>],
    pw: usize,
    ph: usize,
    r2c: &dyn realfft::RealToComplex<f32>,
    col_fft: &dyn rustfft::Fft<f32>,
) {
    let cw = pw / 2 + 1;
    let out_addr = colmajor_out.as_mut_ptr() as usize;
    parallel_rows_mut(real_in, pw, ph, pw * ph, 8_192, |y0, r_chunk| {
        let mut scratch = r2c.make_scratch_vec();
        let mut row_spec = vec![Complex::default(); cw];
        let tp = out_addr as *mut Complex<f32>;
        for (dy, r_row) in r_chunk.chunks_exact_mut(pw).enumerate() {
            let y = y0 + dy;
            let _ = r2c.process_with_scratch(r_row, &mut row_spec, &mut scratch);
            for (x, &v) in row_spec.iter().enumerate() {
                unsafe { *tp.add(x * ph + y) = v; }
            }
        }
    });

    parallel_rows_mut(colmajor_out, ph, cw, cw * ph, 8_192, |_, chunk| {
        let mut scratch = vec![Complex::default(); col_fft.get_inplace_scratch_len()];
        for col in chunk.chunks_exact_mut(ph) {
            col_fft.process_with_scratch(col, &mut scratch);
        }
    });
}

pub(super) fn inverse_2d(
    col_spec: &mut [Complex<f32>],
    row_spec: &mut [Complex<f32>],
    real_buf: &mut [f32],
    pw: usize,
    ph: usize,
    c2r: &dyn realfft::ComplexToReal<f32>,
    col_inv: &dyn rustfft::Fft<f32>,
) {
    let cw = pw / 2 + 1;
    let spec_len = cw * ph;
    parallel_rows_mut(col_spec, ph, cw, spec_len, 8_192, |_, chunk| {
        let mut scratch = vec![Complex::default(); col_inv.get_inplace_scratch_len()];
        for col in chunk.chunks_exact_mut(ph) {
            col_inv.process_with_scratch(col, &mut scratch);
        }
    });
    // Single transpose back to row-major (ph, cw) before c2r
    transpose_tiled(col_spec, row_spec, ph, cw);

    // Enforce realfft Hermitian endpoints (DC and Nyquist imaginary parts == 0) before c2r
    parallel_rows_mut(row_spec, cw, ph, spec_len, 8_192, |_, chunk| {
        for row in chunk.chunks_exact_mut(cw) {
            row[0].im = 0.0;
            if pw % 2 == 0 { row[cw - 1].im = 0.0; }
        }
    });

    let real_addr = real_buf.as_mut_ptr() as usize;
    parallel_rows_mut(row_spec, cw, ph, spec_len, 8_192, |y0, s_chunk| {
        let mut scratch = c2r.make_scratch_vec();
        let rp = real_addr as *mut f32;
        for (dy, s_row) in s_chunk.chunks_exact_mut(cw).enumerate() {
            let y = y0 + dy;
            let out_row = unsafe { core::slice::from_raw_parts_mut(rp.add(y * pw), pw) };
            let _ = c2r.process_with_scratch(s_row, out_row, &mut scratch);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn match_template_zncc_fft<T: Copy + Sync>(
    img: &[T],
    iw: usize,
    ih: usize,
    t_zm: &[f32],
    tw: usize,
    th: usize,
    ch: usize,
    dst: &mut [f32],
    ow: usize,
    oh: usize,
    t_norm: f64,
    to_f32: fn(T) -> f32,
) {
    let pw = next_smooth_235_even(iw);
    let ph = next_smooth_235_even(ih);
    let cw = pw / 2 + 1;
    let spec_len = cw * ph;

    // 2D prefix sums for O(1) window sum_i and sum_ii (single parallel row pass + parallel column prefix)
    let sw = iw + 1;
    let mut s1 = vec![0.0f64; sw * (ih + 1)];
    let mut s2 = vec![0.0f64; sw * (ih + 1)];
    let s2_addr = s2.as_mut_ptr() as usize;
    parallel_rows_mut(&mut s1[sw..], sw, ih, iw * ih, 32_768, |y0, s1_chunk| {
        let s2p = s2_addr as *mut f64;
        for (dy, r1_slice) in s1_chunk.chunks_exact_mut(sw).enumerate() {
            let y = y0 + dy;
            let mut r1 = 0.0f64;
            let mut r2 = 0.0f64;
            let src_row = &img[y * iw * ch..];
            let r2_off = (y + 1) * sw;
            for x in 0..iw {
                let base = x * ch;
                for c in 0..ch {
                    let v = f64::from(to_f32(src_row[base + c]));
                    r1 += v;
                    r2 += v * v;
                }
                r1_slice[x + 1] = r1;
                unsafe { *s2p.add(r2_off + x + 1) = r2; }
            }
        }
    });
    let col_threads = parallel_threads(ih, iw * ih, 32_768).min(iw);
    let cols_per = iw.div_ceil(col_threads);
    let s1_addr = s1.as_mut_ptr() as usize;
    parallel_for(col_threads, col_threads, |t| {
        let c0 = 1 + t * cols_per;
        if c0 >= sw { return; }
        let c1 = (c0 + cols_per).min(sw);
        let p1 = s1_addr as *mut f64;
        let p2 = s2_addr as *mut f64;
        for y in 0..ih {
            let prev = y * sw;
            let cur = (y + 1) * sw;
            for x in c0..c1 {
                unsafe {
                    *p1.add(cur + x) += *p1.add(prev + x);
                    *p2.add(cur + x) += *p2.add(prev + x);
                }
            }
        }
    });

    let mut r_planner = RealFftPlanner::<f32>::new();
    let r2c = r_planner.plan_fft_forward(pw);
    let c2r = r_planner.plan_fft_inverse(pw);
    let mut c_planner = FftPlanner::<f32>::new();
    let col_fwd = c_planner.plan_fft_forward(ph);
    let col_inv = c_planner.plan_fft_inverse(ph);

    let mut real_buf = vec![0.0f32; pw * ph];
    let mut img_spec = vec![Complex::new(0.0f32, 0.0f32); spec_len];
    let mut tmpl_spec = vec![Complex::new(0.0f32, 0.0f32); spec_len];
    let mut acc_spec = if ch > 1 { vec![Complex::new(0.0f32, 0.0f32); spec_len] } else { Vec::new() };

    for c in 0..ch {
        real_buf.fill(0.0);
        for y in 0..ih {
            let dst_row = &mut real_buf[y * pw..y * pw + iw];
            let src_row = &img[y * iw * ch..];
            for x in 0..iw {
                dst_row[x] = to_f32(src_row[x * ch + c]);
            }
        }
        rfft2d_forward_colmajor(&mut real_buf, &mut img_spec, pw, ph, r2c.as_ref(), col_fwd.as_ref());

        real_buf.fill(0.0);
        for y in 0..th {
            let dst_row = &mut real_buf[y * pw..y * pw + tw];
            let src_row = &t_zm[y * tw * ch..];
            for x in 0..tw {
                dst_row[x] = src_row[x * ch + c];
            }
        }
        rfft2d_forward_colmajor(&mut real_buf, &mut tmpl_spec, pw, ph, r2c.as_ref(), col_fwd.as_ref());

        if ch == 1 {
            for (fi, &ft) in img_spec.iter_mut().zip(tmpl_spec.iter()) {
                *fi *= ft.conj();
            }
        } else {
            for (acc, (&fi, &ft)) in acc_spec.iter_mut().zip(img_spec.iter().zip(tmpl_spec.iter())) {
                *acc += fi * ft.conj();
            }
        }
    }

    let col_spec = if ch == 1 { &mut img_spec } else { &mut acc_spec };
    inverse_2d(col_spec, &mut tmpl_spec, &mut real_buf, pw, ph, c2r.as_ref(), col_inv.as_ref());

    let inv_n = 1.0f64 / ((pw * ph) as f64);
    let t_count = (tw * th * ch) as f64;
    parallel_rows_mut(dst, ow, oh, ow * oh, 4_096, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(ow).enumerate() {
            let oy = y0 + dy;
            let y_top = oy * sw;
            let y_bot = (oy + th) * sw;
            let corr_row = &real_buf[oy * pw..];
            for ox in 0..ow {
                let x_r = ox + tw;
                let sum_i = s1[y_bot + x_r] - s1[y_top + x_r] - s1[y_bot + ox] + s1[y_top + ox];
                let sum_ii = s2[y_bot + x_r] - s2[y_top + x_r] - s2[y_bot + ox] + s2[y_top + ox];
                let var_i = (sum_ii - (sum_i * sum_i) / t_count).max(0.0);
                let denom = var_i.sqrt() * t_norm;
                let sum_it = f64::from(corr_row[ox]) * inv_n;
                d_row[ox] = if denom > 1e-12 { (sum_it / denom) as f32 } else { 0.0 };
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn match_template_typed<T: Copy + Sync>(
    img: &[T],
    iw: usize,
    ih: usize,
    templ: &[T],
    tw: usize,
    th: usize,
    ch: usize,
    dst: &mut [f32],
    ow: usize,
    oh: usize,
    method: i32,
    to_f32: fn(T) -> f32,
) {
    let t_count = (tw * th * ch) as f64;
    let t_f32: Vec<f32> = templ.iter().map(|&v| to_f32(v)).collect();
    let t_mean = t_f32.iter().map(|&v| f64::from(v)).sum::<f64>() / t_count;
    let t_zm: Vec<f32> = t_f32.iter().map(|&v| (f64::from(v) - t_mean) as f32).collect();
    let t_norm = t_zm.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();

    if method == 1 && tw * th > 64 {
        match_template_zncc_fft(img, iw, ih, &t_zm, tw, th, ch, dst, ow, oh, t_norm, to_f32);
        return;
    }

    let img_stride = iw * ch;
    let t_stride = tw * ch;
    parallel_rows_mut(dst, ow, oh, ow * oh, 4_096, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(ow).enumerate() {
            let oy = y0 + dy;
            for ox in 0..ow {
                if method == 0 {
                    let mut sad = 0.0f64;
                    for ty in 0..th {
                        let ir = &img[(oy + ty) * img_stride + ox * ch..];
                        let tr = &t_f32[ty * t_stride..];
                        for k in 0..t_stride {
                            sad += f64::from((to_f32(ir[k]) - tr[k]).abs());
                        }
                    }
                    d_row[ox] = sad as f32;
                } else {
                    let mut sum_i = 0.0f64;
                    let mut sum_ii = 0.0f64;
                    let mut sum_it = 0.0f64;
                    for ty in 0..th {
                        let ir = &img[(oy + ty) * img_stride + ox * ch..];
                        let tr = &t_zm[ty * t_stride..];
                        for k in 0..t_stride {
                            let iv = f64::from(to_f32(ir[k]));
                            sum_i += iv;
                            sum_ii += iv * iv;
                            sum_it += iv * f64::from(tr[k]);
                        }
                    }
                    let var_i = (sum_ii - (sum_i * sum_i) / t_count).max(0.0);
                    let denom = var_i.sqrt() * t_norm;
                    d_row[ox] = if denom > 1e-12 { (sum_it / denom) as f32 } else { 0.0 };
                }
            }
        }
    });
}

/// Template matching (`method`: 0=SAD, 1=ZNCC) on `u8`/`f32` (`1/3`ch) -> `(ih - th + 1) x (iw - tw + 1)` `f32`.
///
/// # Safety
/// `img`, `templ`, and `dst` must be valid, aligned, and `dst` must hold `(ih - th + 1) * (iw - tw + 1)` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_match_template_v1(
    img: *const u8,
    iw: usize,
    ih: usize,
    templ: *const u8,
    tw: usize,
    th: usize,
    channels: usize,
    sample_bytes: usize,
    dst: *mut f32,
    method: i32,
) -> i32 {
    if !matches!(channels, 1 | 3) || tw == 0 || th == 0 || tw > iw || th > ih || (method != 0 && method != 1) {
        return -1;
    }
    let ow = iw - tw + 1;
    let oh = ih - th + 1;
    let Some(i_len) = checked_samples(iw, ih, channels) else { return -1; };
    let Some(t_len) = checked_samples(tw, th, channels) else { return -1; };
    let Some(d_len) = checked_samples(ow, oh, 1) else { return -1; };
    let Some(d) = (unsafe { ffi_slice_mut(dst, d_len) }) else { return -1; };
    match sample_bytes {
        1 => {
            let (Some(im), Some(tm)) = (unsafe { ffi_slice(img, i_len) }, unsafe { ffi_slice(templ, t_len) }) else { return -1; };
            match_template_typed(im, iw, ih, tm, tw, th, channels, d, ow, oh, method, f32::from);
            0
        }
        4 => {
            let (Some(im), Some(tm)) = (unsafe { ffi_slice(img.cast::<f32>(), i_len) }, unsafe { ffi_slice(templ.cast::<f32>(), t_len) }) else { return -1; };
            match_template_typed(im, iw, ih, tm, tw, th, channels, d, ow, oh, method, |v| v);
            0
        }
        _ => -1,
    }
}
