use crate::parallel_rows_mut;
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
    let Some(s_samples) = sw.checked_mul(sh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let Some(d_pixels) = dw.checked_mul(dh) else { return -1; };
    let Some(d_samples) = d_pixels.checked_mul(channels) else { return -1; };
    let mx = unsafe { core::slice::from_raw_parts(map_x, d_pixels) };
    let my = unsafe { core::slice::from_raw_parts(map_y, d_pixels) };
    match sample_bytes {
        1 if s_samples <= isize::MAX as usize && d_samples <= isize::MAX as usize => {
            let s = unsafe { core::slice::from_raw_parts(src, s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst, d_samples) };
            let bv = border_val.min(255) as u8;
            if interp == 1 && border_mode == 0 && bv == 0 {
                let d_row = dw * channels;
                parallel_rows_mut(d, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
                    for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                        let y = y0 + dy;
                        let mx_row = &mx[y * dw..(y + 1) * dw];
                        let my_row = &my[y * dw..(y + 1) * dw];
                        for x in 0..dw {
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
        2 if s_samples <= isize::MAX as usize / 2 && d_samples <= isize::MAX as usize / 2
            && src.cast::<u16>().is_aligned() && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { core::slice::from_raw_parts(src.cast::<u16>(), s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), d_samples) };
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
    let Some(s_samples) = sw.checked_mul(sh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let Some(d_samples) = ow.checked_mul(oh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    match sample_bytes {
        1 if s_samples <= isize::MAX as usize && d_samples <= isize::MAX as usize => {
            let s = unsafe { core::slice::from_raw_parts(src, s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst, d_samples) };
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
                parallel_rows_mut(d, d_row, oh, ow * oh, 16_384, |y0, d_chunk| {
                    for (dy, row) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                        let rho = r_inner + (y0 + dy) as f32 * dr;
                        for x in 0..ow {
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
        2 if s_samples <= isize::MAX as usize / 2 && d_samples <= isize::MAX as usize / 2
            && src.cast::<u16>().is_aligned() && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { core::slice::from_raw_parts(src.cast::<u16>(), s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), d_samples) };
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
    let Some(s_samples) = sw.checked_mul(sh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let Some(d_samples) = dw.checked_mul(dh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let (sn, cs) = (-angle_deg.to_radians()).sin_cos();
    let inv_s = 1.0 / scale;
    let dcx = (dw as f32 - 1.0) * 0.5;
    let dcy = (dh as f32 - 1.0) * 0.5;
    match sample_bytes {
        1 if s_samples <= isize::MAX as usize && d_samples <= isize::MAX as usize => {
            let s = unsafe { core::slice::from_raw_parts(src, s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst, d_samples) };
            let bv = border_val.min(255) as u8;
            let d_row = dw * channels;
            parallel_rows_mut(d, d_row, dh, dw * dh, 16_384, |y0, d_chunk| {
                for (dy, row) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                    let y = (y0 + dy) as f32 - dcy;
                    for x in 0..dw {
                        let dx = x as f32 - dcx;
                        let fx = cx + (dx * cs - y * sn) * inv_s;
                        let fy = cy + (dx * sn + y * cs) * inv_s;
                        if bv == 0 {
                            bilinear_u8_fast(s, sw, sh, channels, fx, fy, &mut row[x * channels..(x + 1) * channels]);
                        } else if fx >= 0.0 && fy >= 0.0 && fx <= (sw - 1) as f32 && fy <= (sh - 1) as f32 {
                            bilinear_u8_fast(s, sw, sh, channels, fx, fy, &mut row[x * channels..(x + 1) * channels]);
                        } else {
                            row[x * channels..(x + 1) * channels].fill(bv);
                        }
                    }
                }
            });
            0
        }
        2 if s_samples <= isize::MAX as usize / 2 && d_samples <= isize::MAX as usize / 2
            && src.cast::<u16>().is_aligned() && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { core::slice::from_raw_parts(src.cast::<u16>(), s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), d_samples) };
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
                            bilinear_sample(s, sw, sh, channels, fx, fy, px);
                        } else {
                            px.fill(border_val);
                        }
                    }
                }
            });
            0
        }
        _ => -1,
    }
}

