use crate::parallel_rows_mut;
#[cfg(target_arch = "x86_64")]
use super::{bilinear_u8_row_avx2, polar_u8_row_avx2};
#[cfg(target_arch = "aarch64")]
use super::{bilinear_u8_row_neon, polar_u8_row_neon};
use super::{GeoSample, bicubic_sample, bicubic_u8_fast, bilinear_sample, bilinear_u8_fast, sample_nearest};

#[inline(always)]
fn map_coord(v: f32, lim: usize, border_mode: i32) -> Option<f32> {
    let max_v = (lim - 1) as f32;
    if v >= 0.0 && v <= max_v {
        Some(v)
    } else if border_mode == 1 {
        Some(v.clamp(0.0, max_v))
    } else if border_mode == 2 && lim > 1 {
        let mut t = v;
        if t < 0.0 { t = -t; }
        let period = 2.0 * max_v;
        t %= period;
        if t > max_v { t = period - t; }
        Some(t)
    } else {
        None
    }
}

fn remap_typed<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    dst: &mut [T],
    dw: usize,
    dh: usize,
    map_x: &[f32],
    map_y: &[f32],
    ch: usize,
    interp: i32,
    border_mode: i32,
    border_val: T,
) {
    let d_row = dw * ch;
    let d_pixels = dw * dh;
    parallel_rows_mut(dst, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
        for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
            let y = y0 + dy;
            let mx_row = &map_x[y * dw..(y + 1) * dw];
            let my_row = &map_y[y * dw..(y + 1) * dw];
            for x in 0..dw {
                let px = &mut dr[x * ch..(x + 1) * ch];
                if interp == 0 {
                    sample_nearest(src, sw, sh, ch, mx_row[x], my_row[x], border_mode, border_val, px);
                } else if let (Some(fx), Some(fy)) = (map_coord(mx_row[x], sw, border_mode), map_coord(my_row[x], sh, border_mode)) {
                    if interp == 2 {
                        bicubic_sample(src, sw, sh, ch, fx, fy, px);
                    } else {
                        bilinear_sample(src, sw, sh, ch, fx, fy, px);
                    }
                } else {
                    px.fill(border_val);
                }
            }
        }
    });
}

/// Multi-threaded remap (`interp`: 0=nearest, 1=bilinear; `border_mode`: 0=constant, 1=replicate, 2=reflect).
///
/// # Safety
/// All pointers must be valid, aligned, and non-overlapping for their respective dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_remap_v1(
    src: *const u8,
    sw: usize,
    sh: usize,
    dst: *mut u8,
    dw: usize,
    dh: usize,
    map_x: *const f32,
    map_y: *const f32,
    channels: usize,
    sample_bytes: usize,
    interp: i32,
    border_mode: i32,
    border_val: u16,
) -> i32 {
    if src.is_null() || dst.is_null() || map_x.is_null() || map_y.is_null()
        || sw == 0 || sh == 0 || dw == 0 || dh == 0 || (channels != 1 && channels != 3)
    {
        return -1;
    }
    let Some(s_samples) = crate::checked_samples(sw, sh, channels) else { return -1; };
    let Some(d_pixels) = crate::checked_samples(dw, dh, 1) else { return -1; };
    let Some(d_samples) = d_pixels.checked_mul(channels) else { return -1; };
    let (Some(mx), Some(my)) = (
        unsafe { crate::ffi_slice(map_x, d_pixels) },
        unsafe { crate::ffi_slice(map_y, d_pixels) },
    ) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src, s_samples) }, unsafe { crate::ffi_slice_mut(dst, d_samples) }) else { return -1; };
            let bv = border_val.min(255) as u8;
            if interp == 1 && border_mode == 0 && bv == 0 {
                let d_row = dw * channels;
                #[allow(unused_variables)]
                let use_avx2 = crate::has_avx2();
                parallel_rows_mut(d, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
                    for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                        let y = y0 + dy;
                        let mx_row = &mx[y * dw..(y + 1) * dw];
                        let my_row = &my[y * dw..(y + 1) * dw];
                        #[cfg(target_arch = "x86_64")]
                        let x_start = if use_avx2 {
                            unsafe { bilinear_u8_row_avx2(s, sw, sh, channels, mx_row, my_row, dr) }
                        } else {
                            0
                        };
                        #[cfg(target_arch = "aarch64")]
                        let x_start = unsafe { bilinear_u8_row_neon(s, sw, sh, channels, mx_row, my_row, dr) };
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        let x_start = 0usize;
                        for x in x_start..dw {
                            bilinear_u8_fast(s, sw, sh, channels, mx_row[x], my_row[x], &mut dr[x * channels..(x + 1) * channels]);
                        }
                    }
                });
            } else if interp == 2 && border_mode == 0 && bv == 0 {
                let d_row = dw * channels;
                parallel_rows_mut(d, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
                    for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                        let y = y0 + dy;
                        let mx_row = &mx[y * dw..(y + 1) * dw];
                        let my_row = &my[y * dw..(y + 1) * dw];
                        for x in 0..dw {
                            bicubic_u8_fast(s, sw, sh, channels, mx_row[x], my_row[x], &mut dr[x * channels..(x + 1) * channels]);
                        }
                    }
                });
            } else {
                remap_typed(s, sw, sh, d, dw, dh, mx, my, channels, interp, border_mode, bv);
            }
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src.cast::<u16>(), s_samples) }, unsafe { crate::ffi_slice_mut(dst.cast::<u16>(), d_samples) }) else { return -1; };
            remap_typed(s, sw, sh, d, dw, dh, mx, my, channels, interp, border_mode, border_val);
            0
        }
        _ => -1,
    }
}

#[allow(clippy::too_many_arguments)]
fn polar_unwrap_typed<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    dst: &mut [T],
    ow: usize,
    oh: usize,
    cx: f32,
    cy: f32,
    r_inner: f32,
    r_outer: f32,
    start_angle_rad: f32,
    sweep_rad: f32,
    ch: usize,
    interp: i32,
    border_val: T,
) {
    let mut cos_tab = Vec::with_capacity(ow);
    let mut sin_tab = Vec::with_capacity(ow);
    let step_a = sweep_rad / ow as f32;
    for x in 0..ow {
        let (s, c) = (start_angle_rad + x as f32 * step_a).sin_cos();
        cos_tab.push(c);
        sin_tab.push(s);
    }
    let dr = if oh > 1 { (r_outer - r_inner) / (oh - 1) as f32 } else { 0.0 };
    let d_row = ow * ch;
    let d_pixels = ow * oh;
    parallel_rows_mut(dst, d_row, oh, d_pixels, 16_384, |y0, d_chunk| {
        for (dy, row) in d_chunk.chunks_exact_mut(d_row).enumerate() {
            let rho = r_inner + (y0 + dy) as f32 * dr;
            for x in 0..ow {
                let fx = cx + rho * cos_tab[x];
                let fy = cy + rho * sin_tab[x];
                let px = &mut row[x * ch..(x + 1) * ch];
                if interp == 0 {
                    sample_nearest(src, sw, sh, ch, fx, fy, 0, border_val, px);
                } else if interp == 2 {
                    bicubic_sample(src, sw, sh, ch, fx, fy, px);
                    if border_val.to_f32() != 0.0 && !(fx >= 0.0 && fy >= 0.0 && fx <= (sw - 1) as f32 && fy <= (sh - 1) as f32) {
                        px.fill(border_val);
                    }
                } else {
                    bilinear_sample(src, sw, sh, ch, fx, fy, px);
                    if border_val.to_f32() != 0.0 && !(fx >= 0.0 && fy >= 0.0 && fx <= (sw - 1) as f32 && fy <= (sh - 1) as f32) {
                        px.fill(border_val);
                    }
                }
            }
        }
    });
}

/// Direct polar ring unwrap with configurable start angle, sweep, interpolation, and border value.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_polar_unwrap_v1(
    src: *const u8,
    sw: usize,
    sh: usize,
    dst: *mut u8,
    ow: usize,
    oh: usize,
    cx: f32,
    cy: f32,
    r_inner: f32,
    r_outer: f32,
    start_angle_rad: f32,
    sweep_rad: f32,
    channels: usize,
    sample_bytes: usize,
    interp: i32,
    border_val: u16,
) -> i32 {
    if src.is_null() || dst.is_null() || sw == 0 || sh == 0 || ow == 0 || oh == 0
        || (channels != 1 && channels != 3 && channels != 4) || !cx.is_finite() || !cy.is_finite()
        || !r_inner.is_finite() || !r_outer.is_finite()
        || !start_angle_rad.is_finite() || !sweep_rad.is_finite()
    {
        return -1;
    }
    let Some(s_samples) = crate::checked_samples(sw, sh, channels) else { return -1; };
    let Some(d_samples) = crate::checked_samples(ow, oh, channels) else { return -1; };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src, s_samples) }, unsafe { crate::ffi_slice_mut(dst, d_samples) }) else { return -1; };
            let bv = border_val.min(255) as u8;
            if interp == 1 && bv == 0 {
                let mut cos_tab = Vec::with_capacity(ow);
                let mut sin_tab = Vec::with_capacity(ow);
                let step_a = sweep_rad / ow as f32;
                for x in 0..ow {
                    let (sn, cs) = (start_angle_rad + x as f32 * step_a).sin_cos();
                    cos_tab.push(cs);
                    sin_tab.push(sn);
                }
                let dr = if oh > 1 { (r_outer - r_inner) / (oh - 1) as f32 } else { 0.0 };
                let d_row = ow * channels;
                #[allow(unused_variables)]
                let use_avx2 = crate::has_avx2();
                parallel_rows_mut(d, d_row, oh, ow * oh, 16_384, |y0, d_chunk| {
                    for (dy, row) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                        let rho = r_inner + (y0 + dy) as f32 * dr;
                        #[cfg(target_arch = "x86_64")]
                        let x_start = if use_avx2 {
                            unsafe { polar_u8_row_avx2(s, sw, sh, channels, &cos_tab, &sin_tab, cx, cy, rho, row) }
                        } else {
                            0
                        };
                        #[cfg(target_arch = "aarch64")]
                        let x_start = unsafe { polar_u8_row_neon(s, sw, sh, channels, &cos_tab, &sin_tab, cx, cy, rho, row) };
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        let x_start = 0usize;
                        for x in x_start..ow {
                            bilinear_u8_fast(
                                s, sw, sh, channels,
                                cx + rho * cos_tab[x], cy + rho * sin_tab[x],
                                &mut row[x * channels..(x + 1) * channels],
                            );
                        }
                    }
                });
            } else {
                polar_unwrap_typed(s, sw, sh, d, ow, oh, cx, cy, r_inner, r_outer, start_angle_rad, sweep_rad, channels, interp, bv);
            }
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src.cast::<u16>(), s_samples) }, unsafe { crate::ffi_slice_mut(dst.cast::<u16>(), d_samples) }) else { return -1; };
            polar_unwrap_typed(s, sw, sh, d, ow, oh, cx, cy, r_inner, r_outer, start_angle_rad, sweep_rad, channels, interp, border_val);
            0
        }
        _ => -1,
    }
}

/// Rotate an image (`u8`/`u16`, 1ch/3ch) around `(cx, cy)` by `angle_deg` counter-clockwise.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_rotate_v1(
    src: *const u8,
    sw: usize,
    sh: usize,
    dst: *mut u8,
    dw: usize,
    dh: usize,
    angle_deg: f32,
    cx: f32,
    cy: f32,
    scale: f32,
    channels: usize,
    sample_bytes: usize,
    border_val: u16,
) -> i32 {
    if src.is_null() || dst.is_null() || sw == 0 || sh == 0 || dw == 0 || dh == 0
        || (channels != 1 && channels != 3 && channels != 4) || !angle_deg.is_finite()
        || !cx.is_finite() || !cy.is_finite() || !scale.is_finite() || scale <= 0.0
    {
        return -1;
    }
    let Some(s_samples) = crate::checked_samples(sw, sh, channels) else { return -1; };
    let Some(d_samples) = crate::checked_samples(dw, dh, channels) else { return -1; };
    let (sn, cs) = (-angle_deg.to_radians()).sin_cos();
    let inv_s = 1.0 / scale;
    let dcx = (dw as f32 - 1.0) * 0.5;
    let dcy = (dh as f32 - 1.0) * 0.5;
    fn run_rotate<T: GeoSample>(
        s: &[T], d: &mut [T], sw: usize, sh: usize, dw: usize, dh: usize, channels: usize,
        cx: f32, cy: f32, dcx: f32, dcy: f32, cs: f32, sn: f32, inv_s: f32, bv: T,
        sample_fn: impl Fn(&[T], usize, usize, usize, f32, f32, &mut [T]) + Sync,
    ) {
        let d_row = dw * channels;
        parallel_rows_mut(d, d_row, dh, dw * dh, 16_384, |y0, d_chunk| {
            for (dy, row) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let y = (y0 + dy) as f32 - dcy;
                for x in 0..dw {
                    let dx = x as f32 - dcx;
                    let fx = cx + (dx * cs - y * sn) * inv_s;
                    let fy = cy + (dx * sn + y * cs) * inv_s;
                    let px = &mut row[x * channels..(x + 1) * channels];
                    if fx >= 0.0 && fy >= 0.0 && fx <= (sw - 1) as f32 && fy <= (sh - 1) as f32 {
                        sample_fn(s, sw, sh, channels, fx, fy, px);
                    } else {
                        px.fill(bv);
                    }
                }
            }
        });
    }
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src, s_samples) }, unsafe { crate::ffi_slice_mut(dst, d_samples) }) else { return -1; };
            run_rotate(s, d, sw, sh, dw, dh, channels, cx, cy, dcx, dcy, cs, sn, inv_s, border_val.min(255) as u8, bilinear_u8_fast);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src.cast::<u16>(), s_samples) }, unsafe { crate::ffi_slice_mut(dst.cast::<u16>(), d_samples) }) else { return -1; };
            run_rotate(s, d, sw, sh, dw, dh, channels, cx, cy, dcx, dcy, cs, sn, inv_s, border_val, bilinear_sample);
            0
        }
        _ => -1,
    }
}

fn rotate90_typed<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    k: i32,
) {
    let k_norm = k.rem_euclid(4);
    if k_norm == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let (out_w, out_h) = if k_norm == 2 { (w, h) } else { (h, w) };
    let dst_row_elems = out_w * ch;
    let src_row_elems = w * ch;
    parallel_rows_mut(dst, dst_row_elems, out_h, w * h, 65_536, |y0, d_chunk| {
        for (row_off, d_row) in d_chunk.chunks_exact_mut(dst_row_elems).enumerate() {
            let dy = y0 + row_off;
            match k_norm {
                1 => {
                    let sx_off = (w - 1 - dy) * ch;
                    for dx in 0..out_w {
                        let s_idx = dx * src_row_elems + sx_off;
                        let d_idx = dx * ch;
                        d_row[d_idx..d_idx + ch].copy_from_slice(&src[s_idx..s_idx + ch]);
                    }
                }
                2 => {
                    let src_row = &src[(h - 1 - dy) * src_row_elems..(h - dy) * src_row_elems];
                    for dx in 0..out_w {
                        let s_idx = (w - 1 - dx) * ch;
                        let d_idx = dx * ch;
                        d_row[d_idx..d_idx + ch].copy_from_slice(&src_row[s_idx..s_idx + ch]);
                    }
                }
                _ => {
                    let sx_off = dy * ch;
                    for dx in 0..out_w {
                        let s_idx = (h - 1 - dx) * src_row_elems + sx_off;
                        let d_idx = dx * ch;
                        d_row[d_idx..d_idx + ch].copy_from_slice(&src[s_idx..s_idx + ch]);
                    }
                }
            }
        }
    });
}

macro_rules! dispatch_geo_samples {
    ($src:expr, $dst:expr, $s_len:expr, $d_len:expr, $sample_bytes:expr, $fn_name:ident ($($arg:expr),*)) => {
        match $sample_bytes {
            1 => {
                let (Some(s), Some(d)) = (unsafe { crate::ffi_slice($src, $s_len) }, unsafe { crate::ffi_slice_mut($dst, $d_len) }) else {
                    return -1;
                };
                $fn_name(s, d, $($arg),*);
                0
            }
            2 => {
                let (Some(s), Some(d)) = (unsafe { crate::ffi_slice($src.cast::<u16>(), $s_len) }, unsafe { crate::ffi_slice_mut($dst.cast::<u16>(), $d_len) }) else {
                    return -1;
                };
                $fn_name(s, d, $($arg),*);
                0
            }
            4 => {
                let (Some(s), Some(d)) = (unsafe { crate::ffi_slice($src.cast::<u32>(), $s_len) }, unsafe { crate::ffi_slice_mut($dst.cast::<u32>(), $d_len) }) else {
                    return -1;
                };
                $fn_name(s, d, $($arg),*);
                0
            }
            _ => -1,
        }
    };
}

/// Rotate contiguous 1/3/4-channel (`u8`/`u16`/`f32`) image by `k * 90` degrees counter-clockwise (`np.rot90`).
/// `k` is normalized modulo 4: `0` = copy, `1` = 90 deg CCW, `2` = 180 deg, `3` = 270 deg CCW (90 deg CW).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_rotate90_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    k: i32,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) {
        return -1;
    }
    let Some(samples) = crate::checked_samples(width, height, channels) else {
        return -1;
    };
    dispatch_geo_samples!(src, dst, samples, samples, sample_bytes, rotate90_typed(width, height, channels, k))
}

fn flip_typed<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    hflip: bool,
    vflip: bool,
) {
    let row_elems = w * ch;
    parallel_rows_mut(dst, row_elems, h, w * h, 65_536, |y0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(row_elems).enumerate() {
            let sy = if vflip { h - 1 - (y0 + dy) } else { y0 + dy };
            let s_row = &src[sy * row_elems..(sy + 1) * row_elems];
            if hflip {
                for x in 0..w {
                    let sx = (w - 1 - x) * ch;
                    let dx = x * ch;
                    d_row[dx..dx + ch].copy_from_slice(&s_row[sx..sx + ch]);
                }
            } else {
                d_row.copy_from_slice(s_row);
            }
        }
    });
}

/// Flip contiguous 1/3/4-channel (`u8`/`u16`/`f32`) image horizontally and/or vertically.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_flip_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    hflip: i32,
    vflip: i32,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) {
        return -1;
    }
    let Some(samples) = crate::checked_samples(width, height, channels) else {
        return -1;
    };
    dispatch_geo_samples!(src, dst, samples, samples, sample_bytes, flip_typed(width, height, channels, hflip != 0, vflip != 0))
}

fn transpose_typed<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    w: usize,
    h: usize,
    ch: usize,
    transverse: bool,
) {
    let (out_w, out_h) = (h, w);
    let src_row = w * ch;
    let dst_row = out_w * ch;
    parallel_rows_mut(dst, dst_row, out_h, w * h, 65_536, |y0, d_chunk| {
        for (row_off, d_row) in d_chunk.chunks_exact_mut(dst_row).enumerate() {
            let dy = y0 + row_off;
            let sx = if transverse { w - 1 - dy } else { dy };
            for dx in 0..out_w {
                let sy = if transverse { h - 1 - dx } else { dx };
                let s_idx = sy * src_row + sx * ch;
                let d_idx = dx * ch;
                d_row[d_idx..d_idx + ch].copy_from_slice(&src[s_idx..s_idx + ch]);
            }
        }
    });
}

/// Transpose (`(y, x) -> (x, y)`) or transverse (`(y, x) -> (W-1-x, H-1-y)`) a 1/3/4-channel (`u8`/`u16`/`f32`) image.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `width * height * channels` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_transpose_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    transverse: i32,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) {
        return -1;
    }
    let Some(samples) = crate::checked_samples(width, height, channels) else {
        return -1;
    };
    dispatch_geo_samples!(src, dst, samples, samples, sample_bytes, transpose_typed(width, height, channels, transverse != 0))
}

fn crop_typed<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    sw: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch_h: usize,
    channels: usize,
) {
    let src_row = sw * channels;
    let dst_row = cw * channels;
    let x_off = x0 * channels;
    parallel_rows_mut(dst, dst_row, ch_h, cw * ch_h, 65_536, |ry0, d_chunk| {
        for (dy, d_row) in d_chunk.chunks_exact_mut(dst_row).enumerate() {
            let s_start = (y0 + ry0 + dy) * src_row + x_off;
            d_row.copy_from_slice(&src[s_start..s_start + dst_row]);
        }
    });
}

/// Crop a contiguous `(cw x ch_h)` region at `(x0, y0)` from a 1/3/4-channel (`u8`/`u16`/`f32`) image.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for their respective dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_crop_v1(
    src: *const u8,
    sw: usize,
    sh: usize,
    dst: *mut u8,
    x0: usize,
    y0: usize,
    cw: usize,
    ch_h: usize,
    channels: usize,
    sample_bytes: usize,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4)
        || x0.checked_add(cw).is_none_or(|e| e > sw)
        || y0.checked_add(ch_h).is_none_or(|e| e > sh)
    {
        return -1;
    }
    let Some(s_len) = crate::checked_samples(sw, sh, channels) else {
        return -1;
    };
    let Some(d_len) = crate::checked_samples(cw, ch_h, channels) else {
        return -1;
    };
    dispatch_geo_samples!(src, dst, s_len, d_len, sample_bytes, crop_typed(sw, x0, y0, cw, ch_h, channels))
}

#[allow(clippy::too_many_arguments)]
fn pad_typed<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    sw: usize,
    sh: usize,
    top: usize,
    left: usize,
    dw: usize,
    dh: usize,
    channels: usize,
    border_mode: i32,
    fill: T,
) {
    let src_row = sw * channels;
    let dst_row = dw * channels;
    let map_coord = |c: usize, pad: usize, len: usize| -> Option<usize> {
        let i = c as isize - pad as isize;
        if i >= 0 && (i as usize) < len {
            return Some(i as usize);
        }
        match border_mode {
            1 => {
                if len <= 1 {
                    Some(0)
                } else {
                    let period = (2 * (len - 1)) as isize;
                    let rem = i.rem_euclid(period) as usize;
                    Some(if rem < len { rem } else { 2 * (len - 1) - rem })
                }
            }
            2 => Some(i.clamp(0, (len - 1) as isize) as usize),
            _ => None,
        }
    };
    parallel_rows_mut(dst, dst_row, dh, dw * dh, 65_536, |y0, d_chunk| {
        for (dy_off, d_row) in d_chunk.chunks_exact_mut(dst_row).enumerate() {
            let dy = y0 + dy_off;
            let Some(sy) = map_coord(dy, top, sh) else {
                d_row.fill(fill);
                continue;
            };
            let s_row = &src[sy * src_row..(sy + 1) * src_row];
            let right_start = left + sw;
            if left > 0 {
                if border_mode == 0 {
                    d_row[..left * channels].fill(fill);
                } else {
                    for dx in 0..left {
                        let sx = map_coord(dx, left, sw).unwrap_or(0) * channels;
                        d_row[dx * channels..(dx + 1) * channels].copy_from_slice(&s_row[sx..sx + channels]);
                    }
                }
            }
            d_row[left * channels..right_start * channels].copy_from_slice(s_row);
            if right_start < dw {
                if border_mode == 0 {
                    d_row[right_start * channels..].fill(fill);
                } else {
                    for dx in right_start..dw {
                        let sx = map_coord(dx, left, sw).unwrap_or(0) * channels;
                        d_row[dx * channels..(dx + 1) * channels].copy_from_slice(&s_row[sx..sx + channels]);
                    }
                }
            }
        }
    });
}

/// Pad a 1/3/4-channel (`u8`/`u16`/`f32`) image (`border_mode`: 0=constant, 1=reflect, 2=edge).
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and disjoint for `(sw*sh*channels)` and `((sw+left+right)*(sh+top+bottom)*channels)` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_pad_v1(
    src: *const u8,
    sw: usize,
    sh: usize,
    dst: *mut u8,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    channels: usize,
    sample_bytes: usize,
    border_mode: i32,
    border_val: f32,
) -> i32 {
    if !matches!(channels, 1 | 3 | 4) || !(0..=2).contains(&border_mode) {
        return -1;
    }
    let Some(dw) = sw.checked_add(left).and_then(|v| v.checked_add(right)) else {
        return -1;
    };
    let Some(dh) = sh.checked_add(top).and_then(|v| v.checked_add(bottom)) else {
        return -1;
    };
    let Some(s_len) = crate::checked_samples(sw, sh, channels) else {
        return -1;
    };
    let Some(d_len) = crate::checked_samples(dw, dh, channels) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src, s_len) }, unsafe { crate::ffi_slice_mut(dst, d_len) }) else {
                return -1;
            };
            let fill = border_val.round().clamp(0.0, 255.0) as u8;
            pad_typed(s, d, sw, sh, top, left, dw, dh, channels, border_mode, fill);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src.cast::<u16>(), s_len) }, unsafe { crate::ffi_slice_mut(dst.cast::<u16>(), d_len) }) else {
                return -1;
            };
            let fill = border_val.round().clamp(0.0, 65535.0) as u16;
            pad_typed(s, d, sw, sh, top, left, dw, dh, channels, border_mode, fill);
            0
        }
        4 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src.cast::<u32>(), s_len) }, unsafe { crate::ffi_slice_mut(dst.cast::<u32>(), d_len) }) else {
                return -1;
            };
            pad_typed(s, d, sw, sh, top, left, dw, dh, channels, border_mode, border_val.to_bits());
            0
        }
        _ => -1,
    }
}

