//! Geometry, polar unwrap, resize, and strip stitching (align + feather blend).

use crate::parallel_rows_mut;

trait GeoSample: Copy + Default + Send + Sync {
    fn from_f32(v: f32) -> Self;
    fn to_f32(self) -> f32;
}

impl GeoSample for u8 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 255.0) as u8
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

impl GeoSample for u16 {
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v.round().clamp(0.0, 65535.0) as u16
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

#[inline(always)]
fn bilinear_sample<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    out: &mut [T],
) {
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    if !(fx >= 0.0 && fy >= 0.0 && fx <= max_x && fy <= max_y) {
        for v in out.iter_mut() {
            *v = T::default();
        }
        return;
    }
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = if x0 + 1 < sw { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < sh { y0 + 1 } else { y0 };
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let row0 = y0 * sw * ch;
    let row1 = y1 * sw * ch;
    let i00 = row0 + x0 * ch;
    let i10 = row0 + x1 * ch;
    let i01 = row1 + x0 * ch;
    let i11 = row1 + x1 * ch;
    unsafe {
        for c in 0..ch {
            let v = src.get_unchecked(i00 + c).to_f32() * w00
                + src.get_unchecked(i10 + c).to_f32() * w10
                + src.get_unchecked(i01 + c).to_f32() * w01
                + src.get_unchecked(i11 + c).to_f32() * w11;
            *out.get_unchecked_mut(c) = T::from_f32(v);
        }
    }
}

#[inline(always)]
fn bilinear_u8_fast(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    out: &mut [u8],
) {
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    if !(fx >= 0.0 && fy >= 0.0 && fx <= max_x && fy <= max_y) {
        for v in out.iter_mut() {
            *v = 0;
        }
        return;
    }
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = if x0 + 1 < sw { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < sh { y0 + 1 } else { y0 };
    let tx = ((fx - x0 as f32) * 256.0 + 0.5) as u32;
    let ty = ((fy - y0 as f32) * 256.0 + 0.5) as u32;
    let ix = 256 - tx;
    let iy = 256 - ty;
    let w00 = ix * iy;
    let w10 = tx * iy;
    let w01 = ix * ty;
    let w11 = tx * ty;
    let row0 = y0 * sw * ch;
    let row1 = y1 * sw * ch;
    let i00 = row0 + x0 * ch;
    let i10 = row0 + x1 * ch;
    let i01 = row1 + x0 * ch;
    let i11 = row1 + x1 * ch;
    unsafe {
        if ch == 3 {
            let p00 = src.as_ptr().add(i00);
            let p10 = src.as_ptr().add(i10);
            let p01 = src.as_ptr().add(i01);
            let p11 = src.as_ptr().add(i11);
            let dp = out.as_mut_ptr();
            for c in 0..3 {
                let s = u32::from(*p00.add(c)) * w00
                    + u32::from(*p10.add(c)) * w10
                    + u32::from(*p01.add(c)) * w01
                    + u32::from(*p11.add(c)) * w11;
                *dp.add(c) = ((s + 32768) >> 16) as u8;
            }
        } else {
            let s = u32::from(*src.get_unchecked(i00)) * w00
                + u32::from(*src.get_unchecked(i10)) * w10
                + u32::from(*src.get_unchecked(i01)) * w01
                + u32::from(*src.get_unchecked(i11)) * w11;
            *out.get_unchecked_mut(0) = ((s + 32768) >> 16) as u8;
        }
    }
}

#[inline(always)]
fn sample_nearest<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    ch: usize,
    fx: f32,
    fy: f32,
    border_mode: i32,
    border_val: T,
    out: &mut [T],
) {
    let mut ix = fx.round() as isize;
    let mut iy = fy.round() as isize;
    if ix < 0 || iy < 0 || ix >= sw as isize || iy >= sh as isize {
        if border_mode == 1 {
            ix = ix.clamp(0, sw as isize - 1);
            iy = iy.clamp(0, sh as isize - 1);
        } else {
            out.fill(border_val);
            return;
        }
    }
    let idx = (iy as usize * sw + ix as usize) * ch;
    out.copy_from_slice(&src[idx..idx + ch]);
}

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
                    bilinear_sample(src, sw, sh, ch, fx, fy, px);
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
        || (channels != 1 && channels != 3) || !cx.is_finite() || !cy.is_finite()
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
        || (channels != 1 && channels != 3) || !angle_deg.is_finite()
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

fn resize_typed<T: GeoSample>(
    src: &[T],
    sw: usize,
    sh: usize,
    dst: &mut [T],
    dw: usize,
    dh: usize,
    ch: usize,
    area: bool,
) {
    let d_row = dw * ch;
    let d_pixels = dw * dh;
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    let use_area = area && dw <= sw && dh <= sh && (scale_x > 1.05 || scale_y > 1.05);

    parallel_rows_mut(dst, d_row, dh, d_pixels, 16_384, |y0, d_chunk| {
        if use_area {
            for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let y = y0 + dy;
                let sy0 = (y as f32 * scale_y).floor() as usize;
                let sy1 = (((y + 1) as f32 * scale_y).ceil() as usize).min(sh).max(sy0 + 1);
                for x in 0..dw {
                    let sx0 = (x as f32 * scale_x).floor() as usize;
                    let sx1 = (((x + 1) as f32 * scale_x).ceil() as usize).min(sw).max(sx0 + 1);
                    let mut acc = [0.0f32; 3];
                    let cnt = ((sy1 - sy0) * (sx1 - sx0)) as f32;
                    for sy in sy0..sy1 {
                        let rbase = sy * sw * ch;
                        for sx in sx0..sx1 {
                            let idx = rbase + sx * ch;
                            for c in 0..ch {
                                acc[c] += src[idx + c].to_f32();
                            }
                        }
                    }
                    let inv = 1.0 / cnt;
                    for c in 0..ch {
                        dr[x * ch + c] = T::from_f32(acc[c] * inv);
                    }
                }
            }
        } else {
            for (dy, dr) in d_chunk.chunks_exact_mut(d_row).enumerate() {
                let fy = ((y0 + dy) as f32 + 0.5) * scale_y - 0.5;
                let fy_c = fy.clamp(0.0, (sh - 1) as f32);
                for x in 0..dw {
                    let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
                    bilinear_sample(src, sw, sh, ch, fx, fy_c, &mut dr[x * ch..(x + 1) * ch]);
                }
            }
        }
    });
}

/// Multi-threaded image resize (`mode=0` bilinear, `mode=1` area downsample) for `u8`/`u16` 1ch/3ch.
///
/// # Safety
/// `src` and `dst` must be valid, aligned, and non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_resize_v1(
    src: *const u8,
    sw: usize,
    sh: usize,
    dst: *mut u8,
    dw: usize,
    dh: usize,
    channels: usize,
    sample_bytes: usize,
    mode: i32,
) -> i32 {
    if src.is_null() || dst.is_null() || sw == 0 || sh == 0 || dw == 0 || dh == 0
        || (channels != 1 && channels != 3)
    {
        return -1;
    }
    let Some(s_samples) = sw.checked_mul(sh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let Some(d_samples) = dw.checked_mul(dh).and_then(|p| p.checked_mul(channels)) else { return -1; };
    let area = mode == 1;
    match sample_bytes {
        1 if s_samples <= isize::MAX as usize && d_samples <= isize::MAX as usize => {
            let s = unsafe { core::slice::from_raw_parts(src, s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst, d_samples) };
            resize_typed(s, sw, sh, d, dw, dh, channels, area);
            0
        }
        2 if s_samples <= isize::MAX as usize / 2 && d_samples <= isize::MAX as usize / 2
            && src.cast::<u16>().is_aligned() && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { core::slice::from_raw_parts(src.cast::<u16>(), s_samples) };
            let d = unsafe { core::slice::from_raw_parts_mut(dst.cast::<u16>(), d_samples) };
            resize_typed(s, sw, sh, d, dw, dh, channels, area);
            0
        }
        _ => -1,
    }
}

/// Coarse-to-fine SAD overlap aligner for two `u8` frames (1ch or 3ch), ported from `corestitch`.
/// Returns `(dx, dy, confidence)` in `out_*`.
///
/// # Safety
/// `a` and `b` must be valid for their dimensions; `out_dx`, `out_dy`, `out_conf` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_align_sad_v1(
    a: *const u8,
    aw: usize,
    ah: usize,
    b: *const u8,
    bw: usize,
    bh: usize,
    channels: usize,
    min_overlap_x: usize,
    max_overlap_x: usize,
    max_dy: i32,
    stride_step: usize,
    out_dx: *mut i32,
    out_dy: *mut i32,
    out_conf: *mut f32,
) -> i32 {
    if a.is_null() || b.is_null() || out_dx.is_null() || out_dy.is_null() || out_conf.is_null()
        || aw == 0 || ah == 0 || bw == 0 || bh == 0 || (channels != 1 && channels != 3)
    {
        return -1;
    }
    let a_slice = unsafe { core::slice::from_raw_parts(a, aw * ah * channels) };
    let b_slice = unsafe { core::slice::from_raw_parts(b, bw * bh * channels) };
    let max_ov = max_overlap_x.min(aw).min(bw);
    let min_ov = min_overlap_x.max(1).min(max_ov);
    let step = stride_step.max(1);
    let dy_lim = max_dy.max(0);

    let eval_sad = |ov: usize, dy: i32| -> f32 {
        let ax0 = aw - ov;
        let y_start = 0i32.max(-dy) as usize;
        let y_end = (ah as i32).min(bh as i32 - dy).max(0) as usize;
        if y_end <= y_start {
            return f32::INFINITY;
        }
        let mut sum = 0u64;
        let mut cnt = 0u64;
        for y in (y_start..y_end).step_by(step) {
            let by = (y as i32 + dy) as usize;
            let ar = &a_slice[(y * aw + ax0) * channels..];
            let br = &b_slice[(by * bw) * channels..];
            for x in (0..ov).step_by(step) {
                let o = x * channels;
                for c in 0..channels {
                    sum += u64::from(ar[o + c].abs_diff(br[o + c]));
                }
                cnt += channels as u64;
            }
        }
        if cnt == 0 { f32::INFINITY } else { sum as f32 / cnt as f32 }
    };

    let mut best_ov = min_ov;
    let mut best_dy = 0i32;
    let mut best_sad = f32::INFINITY;
    let coarse_step = if max_ov - min_ov > 48 { 4 } else { 1 };
    for ov in (min_ov..=max_ov).step_by(coarse_step) {
        for dy in -dy_lim..=dy_lim {
            let sad = eval_sad(ov, dy);
            if sad < best_sad {
                best_sad = sad;
                best_ov = ov;
                best_dy = dy;
            }
        }
    }
    if coarse_step > 1 {
        let lo = best_ov.saturating_sub(coarse_step).max(min_ov);
        let hi = (best_ov + coarse_step).min(max_ov);
        for ov in lo..=hi {
            for dy in -dy_lim..=dy_lim {
                let sad = eval_sad(ov, dy);
                if sad < best_sad {
                    best_sad = sad;
                    best_ov = ov;
                    best_dy = dy;
                }
            }
        }
    }
    let conf = if best_sad.is_finite() { (1.0 - best_sad / 255.0).clamp(0.0, 1.0) } else { 0.0 };
    unsafe {
        *out_dx = (aw - best_ov) as i32;
        *out_dy = best_dy;
        *out_conf = conf;
    }
    0
}

/// Horizontal feather blend (`cosine != 0` uses cosine ramp, else linear) of `left` and `right` `u8` strips into `dst`.
///
/// # Safety
/// `left`, `right`, and `dst` must be valid for their dimensions; `dst` must be `dw * dh * channels` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_blend_feather_v1(
    left: *const u8,
    lw: usize,
    lh: usize,
    right: *const u8,
    rw: usize,
    rh: usize,
    dst: *mut u8,
    dw: usize,
    dh: usize,
    dx: usize,
    dy: i32,
    channels: usize,
    cosine: i32,
) -> i32 {
    if left.is_null() || right.is_null() || dst.is_null()
        || lw == 0 || lh == 0 || rw == 0 || rh == 0 || dw == 0 || dh == 0
        || (channels != 1 && channels != 3)
    {
        return -1;
    }
    let l_slice = unsafe { core::slice::from_raw_parts(left, lw * lh * channels) };
    let r_slice = unsafe { core::slice::from_raw_parts(right, rw * rh * channels) };
    let d_slice = unsafe { core::slice::from_raw_parts_mut(dst, dw * dh * channels) };
    d_slice.fill(0);

    let overlap = lw.saturating_sub(dx).min(rw);
    let mut weights = Vec::with_capacity(overlap);
    for i in 0..overlap {
        let t = (i as f32 + 0.5) / overlap.max(1) as f32;
        let w = if cosine != 0 {
            0.5 * (1.0 - (std::f32::consts::PI * t).cos())
        } else {
            t
        };
        weights.push(w);
    }

    for y in 0..lh.min(dh) {
        let copy_w = lw.min(dw) * channels;
        d_slice[y * dw * channels..y * dw * channels + copy_w]
            .copy_from_slice(&l_slice[y * lw * channels..y * lw * channels + copy_w]);
    }
    for ry in 0..rh {
        let out_y = ry as i32 + dy;
        if out_y < 0 || out_y >= dh as i32 {
            continue;
        }
        let oy = out_y as usize;
        let r_row = &r_slice[ry * rw * channels..(ry + 1) * rw * channels];
        let d_row = &mut d_slice[oy * dw * channels..(oy + 1) * dw * channels];
        let max_rx = rw.min(dw.saturating_sub(dx));
        for rx in 0..max_rx {
            let ox = dx + rx;
            if rx < overlap && oy < lh {
                let w = weights[rx];
                let iw = 1.0 - w;
                for c in 0..channels {
                    let lv = f32::from(d_row[ox * channels + c]);
                    let rv = f32::from(r_row[rx * channels + c]);
                    d_row[ox * channels + c] = (lv * iw + rv * w).round().clamp(0.0, 255.0) as u8;
                }
            } else {
                for c in 0..channels {
                    d_row[ox * channels + c] = r_row[rx * channels + c];
                }
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remap_and_resize_and_polar_unwrap_work() {
        let src = vec![100u8; 16 * 16 * 3];
        let mut dst = vec![0u8; 8 * 8 * 3];
        let mx = vec![4.0f32; 8 * 8];
        let my = vec![4.0f32; 8 * 8];
        unsafe {
            assert_eq!(mars_isp_remap_v1(src.as_ptr(), 16, 16, dst.as_mut_ptr(), 8, 8, mx.as_ptr(), my.as_ptr(), 3, 1, 1, 0, 0), 0);
        }
        assert_eq!(dst[0], 100);

        let mut resized = vec![0u8; 8 * 8 * 3];
        unsafe {
            assert_eq!(mars_isp_resize_v1(src.as_ptr(), 16, 16, resized.as_mut_ptr(), 8, 8, 3, 1, 1), 0);
        }
        assert_eq!(resized[0], 100);

        let mut pan = vec![0u8; 32 * 4 * 3];
        unsafe {
            assert_eq!(mars_isp_polar_unwrap_v1(src.as_ptr(), 16, 16, pan.as_mut_ptr(), 32, 4, 8.0, 8.0, 2.0, 6.0, 0.0, std::f32::consts::TAU, 3, 1, 1, 0), 0);
        }
        assert_eq!(pan[0], 100);

        let mut rot = vec![0u8; 16 * 16 * 3];
        unsafe {
            assert_eq!(mars_isp_rotate_v1(src.as_ptr(), 16, 16, rot.as_mut_ptr(), 16, 16, 45.0, 7.5, 7.5, 1.0, 3, 1, 0), 0);
        }
        assert_eq!(rot[8 * 16 * 3 + 8 * 3], 100);
    }

    #[test]
    fn align_sad_and_feather_blend_work() {
        let (w, h) = (64, 16);
        let mut full = vec![0u8; 96 * h];
        for y in 0..h {
            for x in 0..96 {
                full[y * 96 + x] = ((x * 7 + y * 13) & 0xFF) as u8;
            }
        }
        let mut left = vec![0u8; w * h];
        let mut right = vec![0u8; w * h];
        for y in 0..h {
            left[y * w..(y + 1) * w].copy_from_slice(&full[y * 96..y * 96 + w]);
            right[y * w..(y + 1) * w].copy_from_slice(&full[y * 96 + 32..y * 96 + 32 + w]);
        }
        let (mut dx, mut dy, mut conf) = (0i32, 0i32, 0.0f32);
        unsafe {
            assert_eq!(
                mars_isp_align_sad_v1(left.as_ptr(), w, h, right.as_ptr(), w, h, 1, 16, 48, 2, 1, &mut dx, &mut dy, &mut conf),
                0
            );
        }
        assert_eq!((dx, dy), (32, 0));
        assert!(conf > 0.99);

        let mut blended = vec![0u8; 96 * h];
        unsafe {
            assert_eq!(
                mars_isp_blend_feather_v1(left.as_ptr(), w, h, right.as_ptr(), w, h, blended.as_mut_ptr(), 96, h, 32, 0, 1, 1),
                0
            );
        }
        assert_eq!(blended, full);
    }
}
