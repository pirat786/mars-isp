use core::{mem::size_of, slice};
use crate::median9_f32;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sharpen_y_delta_row_avx2(
    rm: &[f32],
    r0: &[f32],
    rp: &[f32],
    delta_row: &mut [f32],
    width: usize,
    amount: f32,
    spike_thresh: f32,
    top: f32,
) -> usize {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn cs(a: &mut __m256, b: &mut __m256) {
        unsafe {
            let lo = _mm256_min_ps(*a, *b);
            let hi = _mm256_max_ps(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let abs_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let inv9 = _mm256_set1_ps(1.0 / 9.0);
    let amt_v = _mm256_set1_ps(amount);
    let thr_v = _mm256_set1_ps(spike_thresh);
    let zero = _mm256_setzero_ps();
    let top_v = _mm256_set1_ps(top);
    let do_spike = spike_thresh > 0.0;

    let mut x = 1usize;
    while x + 8 <= width - 1 {
        unsafe {
            let n0 = _mm256_loadu_ps(rm.as_ptr().add(x - 1));
            let n1 = _mm256_loadu_ps(rm.as_ptr().add(x));
            let n2 = _mm256_loadu_ps(rm.as_ptr().add(x + 1));
            let n3 = _mm256_loadu_ps(r0.as_ptr().add(x - 1));
            let n4 = _mm256_loadu_ps(r0.as_ptr().add(x));
            let n5 = _mm256_loadu_ps(r0.as_ptr().add(x + 1));
            let n6 = _mm256_loadu_ps(rp.as_ptr().add(x - 1));
            let n7 = _mm256_loadu_ps(rp.as_ptr().add(x));
            let n8 = _mm256_loadu_ps(rp.as_ptr().add(x + 1));

            let s = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(n0, n1), _mm256_add_ps(n2, n3)),
                _mm256_add_ps(_mm256_add_ps(n4, n5), _mm256_add_ps(n6, _mm256_add_ps(n7, n8))),
            );
            let blur = _mm256_mul_ps(s, inv9);

            let y_clean = if do_spike {
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8) =
                    (n0, n1, n2, n3, n4, n5, n6, n7, n8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v1, &mut v2); cs(&mut v4, &mut v5); cs(&mut v7, &mut v8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v0, &mut v3); cs(&mut v3, &mut v6); cs(&mut v0, &mut v3);
                cs(&mut v1, &mut v4); cs(&mut v4, &mut v7); cs(&mut v1, &mut v4);
                cs(&mut v2, &mut v5); cs(&mut v5, &mut v8); cs(&mut v2, &mut v5);
                cs(&mut v1, &mut v3); cs(&mut v5, &mut v7);
                cs(&mut v2, &mut v6); cs(&mut v4, &mut v6); cs(&mut v2, &mut v4);
                let diff = _mm256_and_ps(_mm256_sub_ps(n4, v4), abs_mask);
                let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(diff, thr_v);
                _mm256_blendv_ps(n4, v4, mask)
            } else {
                n4
            };

            let y_new = _mm256_min_ps(
                _mm256_max_ps(_mm256_add_ps(y_clean, _mm256_mul_ps(amt_v, _mm256_sub_ps(y_clean, blur))), zero),
                top_v,
            );
            _mm256_storeu_ps(delta_row.as_mut_ptr().add(x), _mm256_sub_ps(y_new, n4));
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn sharpen_y_delta_row_neon(
    rm: &[f32],
    r0: &[f32],
    rp: &[f32],
    delta_row: &mut [f32],
    width: usize,
    amount: f32,
    spike_thresh: f32,
    top: f32,
) -> usize {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn cs(a: &mut float32x4_t, b: &mut float32x4_t) {
        unsafe {
            let lo = vminq_f32(*a, *b);
            let hi = vmaxq_f32(*a, *b);
            *a = lo;
            *b = hi;
        }
    }

    let inv9 = unsafe { vdupq_n_f32(1.0 / 9.0) };
    let amt_v = unsafe { vdupq_n_f32(amount) };
    let thr_v = unsafe { vdupq_n_f32(spike_thresh) };
    let zero = unsafe { vdupq_n_f32(0.0) };
    let top_v = unsafe { vdupq_n_f32(top) };
    let do_spike = spike_thresh > 0.0;

    let mut x = 1usize;
    while x + 4 <= width - 1 {
        unsafe {
            let n0 = vld1q_f32(rm.as_ptr().add(x - 1));
            let n1 = vld1q_f32(rm.as_ptr().add(x));
            let n2 = vld1q_f32(rm.as_ptr().add(x + 1));
            let n3 = vld1q_f32(r0.as_ptr().add(x - 1));
            let n4 = vld1q_f32(r0.as_ptr().add(x));
            let n5 = vld1q_f32(r0.as_ptr().add(x + 1));
            let n6 = vld1q_f32(rp.as_ptr().add(x - 1));
            let n7 = vld1q_f32(rp.as_ptr().add(x));
            let n8 = vld1q_f32(rp.as_ptr().add(x + 1));

            let s = vaddq_f32(
                vaddq_f32(vaddq_f32(n0, n1), vaddq_f32(n2, n3)),
                vaddq_f32(vaddq_f32(n4, n5), vaddq_f32(n6, vaddq_f32(n7, n8))),
            );
            let blur = vmulq_f32(s, inv9);

            let y_clean = if do_spike {
                let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8) =
                    (n0, n1, n2, n3, n4, n5, n6, n7, n8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v1, &mut v2); cs(&mut v4, &mut v5); cs(&mut v7, &mut v8);
                cs(&mut v0, &mut v1); cs(&mut v3, &mut v4); cs(&mut v6, &mut v7);
                cs(&mut v0, &mut v3); cs(&mut v3, &mut v6); cs(&mut v0, &mut v3);
                cs(&mut v1, &mut v4); cs(&mut v4, &mut v7); cs(&mut v1, &mut v4);
                cs(&mut v2, &mut v5); cs(&mut v5, &mut v8); cs(&mut v2, &mut v5);
                cs(&mut v1, &mut v3); cs(&mut v5, &mut v7);
                cs(&mut v2, &mut v6); cs(&mut v4, &mut v6); cs(&mut v2, &mut v4);
                let diff = vabdq_f32(n4, v4);
                let mask = vcgtq_f32(diff, thr_v);
                vbslq_f32(mask, v4, n4)
            } else {
                n4
            };

            let y_new = vminq_f32(vmaxq_f32(vaddq_f32(y_clean, vmulq_f32(amt_v, vsubq_f32(y_clean, blur))), zero), top_v);
            vst1q_f32(delta_row.as_mut_ptr().add(x), vsubq_f32(y_new, n4));
        }
        x += 4;
    }
    x
}

fn sharpen_y_impl<T: Copy + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    amount: f32,
    spike_thresh: f32,
    top: f32,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    let n = width * height;
    let mut y_plane = vec![0.0f32; n];
    let row_samples = width * 3;
    crate::parallel_zip_rows(buf, &mut y_plane, row_samples, width, height, n, 131_072, |_, bc, yc| {
        for (i, px) in bc.chunks_exact(3).enumerate() {
            yc[i] = 0.299 * to_f32(px[0]) + 0.587 * to_f32(px[1]) + 0.114 * to_f32(px[2]);
        }
    });

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _use_avx2 = false;

    let process = |y0: usize, chunk: &mut [T]| {
        let rows = chunk.len() / row_samples;
        let mut delta_row = vec![0.0f32; width];
        for dy in 0..rows {
            let y = y0 + dy;
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(height - 1);
            let rm = &y_plane[ym * width..(ym + 1) * width];
            let r0 = &y_plane[y * width..(y + 1) * width];
            let rp = &y_plane[yp * width..(yp + 1) * width];
            let out_row = &mut chunk[dy * row_samples..(dy + 1) * row_samples];

            #[allow(unused_mut)]
            let mut x_tail = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && width >= 10 {
                {
                    let x = 0usize;
                    let xm = 0usize;
                    let xp = 1.min(width - 1);
                    let yc = r0[x];
                    let nbs = [rm[xm], rm[x], rm[xp], r0[xm], yc, r0[xp], rp[xm], rp[x], rp[xp]];
                    let mut y_clean = yc;
                    if spike_thresh > 0.0 {
                        let med = median9_f32(nbs);
                        if (yc - med).abs() > spike_thresh { y_clean = med; }
                    }
                    let blur = (nbs[0] + nbs[1] + nbs[2] + nbs[3] + nbs[4] + nbs[5] + nbs[6] + nbs[7] + nbs[8]) * (1.0 / 9.0);
                    delta_row[x] = (y_clean + amount * (y_clean - blur)).clamp(0.0, top) - yc;
                }
                x_tail = unsafe { sharpen_y_delta_row_avx2(rm, r0, rp, &mut delta_row, width, amount, spike_thresh, top) };
            }
            #[cfg(target_arch = "aarch64")]
            if width >= 6 {
                {
                    let x = 0usize;
                    let xm = 0usize;
                    let xp = 1.min(width - 1);
                    let yc = r0[x];
                    let nbs = [rm[xm], rm[x], rm[xp], r0[xm], yc, r0[xp], rp[xm], rp[x], rp[xp]];
                    let mut y_clean = yc;
                    if spike_thresh > 0.0 {
                        let med = median9_f32(nbs);
                        if (yc - med).abs() > spike_thresh { y_clean = med; }
                    }
                    let blur = (nbs[0] + nbs[1] + nbs[2] + nbs[3] + nbs[4] + nbs[5] + nbs[6] + nbs[7] + nbs[8]) * (1.0 / 9.0);
                    delta_row[x] = (y_clean + amount * (y_clean - blur)).clamp(0.0, top) - yc;
                }
                x_tail = unsafe { sharpen_y_delta_row_neon(rm, r0, rp, &mut delta_row, width, amount, spike_thresh, top) };
            }

            for x in x_tail..width {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(width - 1);
                let yc = r0[x];
                let nbs = [
                    rm[xm], rm[x], rm[xp],
                    r0[xm], yc,    r0[xp],
                    rp[xm], rp[x], rp[xp],
                ];
                let mut y_clean = yc;
                if spike_thresh > 0.0 {
                    let med = median9_f32(nbs);
                    if (yc - med).abs() > spike_thresh {
                        y_clean = med;
                    }
                }
                let blur = (nbs[0] + nbs[1] + nbs[2] + nbs[3] + nbs[4] + nbs[5] + nbs[6] + nbs[7] + nbs[8]) * (1.0 / 9.0);
                let y_new = (y_clean + amount * (y_clean - blur)).clamp(0.0, top);
                delta_row[x] = y_new - yc;
            }
            for x in 0..width {
                let delta = delta_row[x];
                let o = x * 3;
                out_row[o] = from_f32((to_f32(out_row[o]) + delta).clamp(0.0, top));
                out_row[o + 1] = from_f32((to_f32(out_row[o + 1]) + delta).clamp(0.0, top));
                out_row[o + 2] = from_f32((to_f32(out_row[o + 2]) + delta).clamp(0.0, top));
            }
        }
    };

    crate::parallel_rows_mut(buf, row_samples, height, n, 131_072, process);
}

/// Despeckle single-pixel luma spikes and sharpen luminance in-place (RGB uint8/uint16).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_sharpen_y_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    amount: f32,
    spike_thresh: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null() || width == 0 || height == 0 || !amount.is_finite() || !spike_thresh.is_finite() {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            sharpen_y_impl(buf, width, height, amount, spike_thresh, 255.0, |v| v as f32, |v| (v + 0.5) as u8);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            sharpen_y_impl(buf, width, height, amount, spike_thresh * 257.0, 65535.0, |v| v as f32, |v| (v + 0.5) as u16);
            0
        }
        _ => -1,
    }
}

fn lsc_mesh_impl<T: Copy + Send + Sync>(
    buf: &mut [T],
    width: usize,
    height: usize,
    mesh: &[f32],
    mesh_w: usize,
    mesh_h: usize,
    channels: usize,
    top_val: f32,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    let sx = (mesh_w - 1) as f32 / (width - 1).max(1) as f32;
    let sy = (mesh_h - 1) as f32 / (height - 1).max(1) as f32;
    let max_mx = (mesh_w - 1) as f32;
    let max_my = (mesh_h - 1) as f32;

    let mut x_tab = Vec::with_capacity(width);
    for x in 0..width {
        let fx = (x as f32 * sx).clamp(0.0, max_mx);
        let x0 = fx as usize;
        let x1 = (x0 + 1).min(mesh_w - 1);
        x_tab.push((x0, x1, fx - x0 as f32));
    }
    let elem_per_px = if channels == 3 { 3 } else { 1 };
    let row_elems = width * elem_per_px;

    let process = |y0_row: usize, chunk: &mut [T]| {
        let rows = chunk.len() / row_elems;
        for dy in 0..rows {
            let y = y0_row + dy;
            let fy = (y as f32 * sy).clamp(0.0, max_my);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(mesh_h - 1);
            let wy = fy - y0 as f32;
            let r0_base = y0 * mesh_w;
            let r1_base = y1 * mesh_w;
            let row_slice = &mut chunk[dy * row_elems..(dy + 1) * row_elems];
            if channels == 4 {
                let y_odd = (y & 1) * 2;
                for (x, &(x0, x1, wx)) in x_tab.iter().enumerate() {
                    let ch = y_odd + (x & 1);
                    let g00 = mesh[(r0_base + x0) * 4 + ch];
                    let g01 = mesh[(r0_base + x1) * 4 + ch];
                    let g10 = mesh[(r1_base + x0) * 4 + ch];
                    let g11 = mesh[(r1_base + x1) * 4 + ch];
                    let top = g00 + (g01 - g00) * wx;
                    let bot = g10 + (g11 - g10) * wx;
                    let gain = top + (bot - top) * wy;
                    row_slice[x] = from_f32((to_f32(row_slice[x]) * gain + 0.5).clamp(0.0, top_val));
                }
            } else {
                for (x, &(x0, x1, wx)) in x_tab.iter().enumerate() {
                    let i00 = (r0_base + x0) * 3;
                    let i01 = (r0_base + x1) * 3;
                    let i10 = (r1_base + x0) * 3;
                    let i11 = (r1_base + x1) * 3;
                    let o = x * 3;
                    for ch in 0..3 {
                        let g00 = mesh[i00 + ch];
                        let g01 = mesh[i01 + ch];
                        let g10 = mesh[i10 + ch];
                        let g11 = mesh[i11 + ch];
                        let top = g00 + (g01 - g00) * wx;
                        let bot = g10 + (g11 - g10) * wx;
                        let gain = top + (bot - top) * wy;
                        row_slice[o + ch] = from_f32((to_f32(row_slice[o + ch]) * gain + 0.5).clamp(0.0, top_val));
                    }
                }
            }
        }
    };

    crate::parallel_rows_mut(buf, row_elems, height, width * height, 131_072, process);
}

/// Apply 2D per-channel LSC gain mesh in-place (4 channels for Bayer 2D, 3 channels for RGB).
/// `mesh` layout: `[mesh_h, mesh_w, channels]` float32 gains.
///
/// # Safety
/// `buf` and `mesh` must be valid and aligned for their respective sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_lsc_mesh_v1(
    buf: *mut u8,
    width: usize,
    height: usize,
    mesh: *const f32,
    mesh_w: usize,
    mesh_h: usize,
    channels: usize,
    sample_bytes: usize,
) -> i32 {
    if buf.is_null() || mesh.is_null() || width == 0 || height == 0 || mesh_w < 2 || mesh_h < 2 {
        return -1;
    }
    if channels != 3 && channels != 4 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let elem_per_px = if channels == 3 { 3 } else { 1 };
    let Some(samples) = pixels.checked_mul(elem_per_px) else {
        return -1;
    };
    let mesh_slice = unsafe { slice::from_raw_parts(mesh, mesh_w * mesh_h * channels) };

    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let s = unsafe { slice::from_raw_parts_mut(buf, samples) };
            lsc_mesh_impl(s, width, height, mesh_slice, mesh_w, mesh_h, channels, 255.0, |v| v as f32, |v| v as u8);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && buf.cast::<u16>().is_aligned() => {
            let s = unsafe { slice::from_raw_parts_mut(buf.cast::<u16>(), samples) };
            lsc_mesh_impl(s, width, height, mesh_slice, mesh_w, mesh_h, channels, 65535.0, |v| v as f32, |v| v as u16);
            0
        }
        _ => -1,
    }
}

/// Subtract a percentage black-level pedestal from a 2D `u8`/`u16` plane in-place and rescale to `white_level`.
///
/// # Safety
/// `buf` must be valid and aligned for `width * height * sample_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_black_level_v1(
    buf: *mut u8,
    width: usize,
    height: usize,
    black_pct: f32,
    white_level: f32,
    sample_bytes: usize,
) -> i32 {
    if buf.is_null() || width == 0 || height == 0 || !black_pct.is_finite() || !white_level.is_finite() {
        return -1;
    }
    if black_pct <= 0.0 {
        return 0;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let wl = white_level.max(1.0);
    let pedestal = wl * (black_pct / 100.0);
    let scale = wl / (wl - pedestal).max(1.0);
    match sample_bytes {
        1 if pixels <= isize::MAX as usize => {
            let mut lut = [0u8; 256];
            for (i, slot) in lut.iter_mut().enumerate() {
                let v = ((i as f32 - pedestal).clamp(0.0, wl) * scale).round();
                *slot = v.clamp(0.0, 255.0) as u8;
            }
            let s = unsafe { slice::from_raw_parts_mut(buf, pixels) };
            crate::parallel_rows_mut(s, width, height, pixels, 262_144, |_, chunk| {
                for px in chunk.iter_mut() {
                    *px = lut[*px as usize];
                }
            });
            0
        }
        2 if pixels <= isize::MAX as usize / size_of::<u16>() && buf.cast::<u16>().is_aligned() => {
            let mut lut = vec![0u16; 65536];
            for (i, slot) in lut.iter_mut().enumerate() {
                let v = ((i as f32 - pedestal).clamp(0.0, wl) * scale).round();
                *slot = v.clamp(0.0, 65535.0) as u16;
            }
            let s = unsafe { slice::from_raw_parts_mut(buf.cast::<u16>(), pixels) };
            crate::parallel_rows_mut(s, width, height, pixels, 262_144, |_, chunk| {
                for px in chunk.iter_mut() {
                    *px = lut[*px as usize];
                }
            });
            0
        }
        _ => -1,
    }
}

/// Estimate 4 CFA channel black levels `(R, Gr, Gb, B)` with configurable rim/thresholds/percentile.
///
/// `dtype_code`: `0 = u8`, `1 = u16`, `2 = f32`.
/// `pattern`: `0 = RGGB`, `1 = BGGR`, `2 = GRBG`, `3 = GBRG`.
/// `rim_frac`: `<= 0.0` samples full frame; `!finite` defaults to `0.90`.
///
/// # Safety
/// `raw` must be valid for `w * h` elements and `out_levels` for 4 `f32` values.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mars_isp_estimate_cfa_black_v2(
    raw: *const u8,
    w: usize,
    h: usize,
    dtype_code: u32,
    pattern: u32,
    white_level: f32,
    max_dn8: f32,
    skip_dn8: f32,
    rim_frac: f32,
    hi_rim_frac: f32,
    hi_fb_frac: f32,
    percentile: f32,
    out_levels: *mut f32,
) -> i32 {
    if raw.is_null() || out_levels.is_null() || w < 2 || h < 2 || !white_level.is_finite() || white_level <= 0.0 {
        return -1;
    }
    let Some(pixels) = w.checked_mul(h) else {
        return -1;
    };
    let even_h = h & !1;
    let even_w = w & !1;
    let cy = (even_h as f32 - 1.0) * 0.5;
    let cx = (even_w as f32 - 1.0) * 0.5;
    let rmax = cy.min(cx).max(1.0);
    let rf = if rim_frac.is_finite() { rim_frac } else { 0.90 };
    let rim_r2 = if rf > 0.0 { (rf * rmax) * (rf * rmax) } else { 0.0 };
    let hrf = if hi_rim_frac.is_finite() && hi_rim_frac > 0.0 { hi_rim_frac } else { 0.15 };
    let hff = if hi_fb_frac.is_finite() && hi_fb_frac > 0.0 { hi_fb_frac } else { 0.08 };
    let pct = if percentile.is_finite() && percentile > 0.0 && percentile < 1.0 { percentile } else { 0.05 };
    let hi_rim = white_level * hrf;
    let hi_fallback = white_level * hff;
    let cap = (max_dn8 * white_level / 255.0).max(0.0);
    let skip = (skip_dn8 * white_level / 255.0).max(0.0);

    let offsets: [(usize, usize); 4] = match pattern {
        1 => [(1, 1), (0, 1), (1, 0), (0, 0)], // BGGR
        2 => [(0, 1), (0, 0), (1, 1), (1, 0)], // GRBG
        3 => [(1, 0), (0, 0), (1, 1), (0, 1)], // GBRG
        _ => [(0, 0), (0, 1), (1, 0), (1, 1)], // RGGB
    };

    let read_val: fn(*const u8, usize) -> f32 = match dtype_code {
        0 => |p, i| unsafe { *p.add(i) as f32 },
        1 if raw.cast::<u16>().is_aligned() && pixels <= isize::MAX as usize / size_of::<u16>() => {
            |p, i| unsafe { *p.cast::<u16>().add(i) as f32 }
        }
        2 if raw.cast::<f32>().is_aligned() && pixels <= isize::MAX as usize / size_of::<f32>() => {
            |p, i| unsafe { *p.cast::<f32>().add(i) }
        }
        _ => return -1,
    };

    let mut rim_samples: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut fb_samples: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for (ch_idx, &(r0, c0)) in offsets.iter().enumerate() {
        let mut y = r0;
        while y < even_h {
            let dy = y as f32 - cy;
            let dy2 = dy * dy;
            let row_off = y * w;
            let mut x = c0;
            while x < even_w {
                let v = read_val(raw, row_off + x);
                if v > 0.0 && v < hi_rim {
                    let dx = x as f32 - cx;
                    if dy2 + dx * dx >= rim_r2 {
                        rim_samples[ch_idx].push(v);
                    }
                    if v < hi_fallback {
                        fb_samples[ch_idx].push(v);
                    }
                }
                x += 2;
            }
            y += 2;
        }
    }

    let mut levels = [0.0f32; 4];
    for ch_idx in 0..4 {
        let buf = if rim_samples[ch_idx].len() >= 32 {
            &mut rim_samples[ch_idx]
        } else {
            &mut fb_samples[ch_idx]
        };
        if buf.len() < 16 {
            levels[ch_idx] = 0.0;
            continue;
        }
        let n = buf.len();
        let pos = pct * (n - 1) as f32;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let frac = pos - lo as f32;
        buf.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
        let v_lo = buf[lo];
        let v_hi = if hi > lo {
            buf[lo + 1..].iter().copied().fold(f32::INFINITY, f32::min)
        } else {
            v_lo
        };
        let est = v_lo + frac * (v_hi - v_lo);
        levels[ch_idx] = est.clamp(0.0, cap);
    }

    let max_l = levels.iter().copied().fold(0.0f32, f32::max);
    if max_l < skip {
        levels = [0.0; 4];
    }
    unsafe {
        std::ptr::copy_nonoverlapping(levels.as_ptr(), out_levels, 4);
    }
    0
}

/// Estimate 4 CFA channel black levels `(R, Gr, Gb, B)` from the dark outer rim (`>= 0.90 * rmax`).
///
/// # Safety
/// `raw` must be valid for `w * h` elements and `out_levels` for 4 `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_estimate_cfa_black_v1(
    raw: *const u8,
    w: usize,
    h: usize,
    dtype_code: u32,
    pattern: u32,
    white_level: f32,
    max_dn8: f32,
    skip_dn8: f32,
    out_levels: *mut f32,
) -> i32 {
    unsafe {
        mars_isp_estimate_cfa_black_v2(
            raw, w, h, dtype_code, pattern, white_level, max_dn8, skip_dn8, 0.90, 0.15, 0.08, 0.05, out_levels,
        )
    }
}

