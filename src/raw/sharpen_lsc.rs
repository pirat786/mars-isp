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
    while x + 8 < width {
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
    radius: usize,
    threshold: f32,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) {
    let n = width * height;
    let mut y_plane = vec![0.0f32; n];
    let row_samples = width * 3;
    crate::parallel_zip_rows(buf, &mut y_plane, row_samples, width, height, n, 131_072, |_, bc, yc| {
        for (i, px) in bc.as_chunks::<3>().0.iter().enumerate() {
            yc[i] = crate::rgb_to_y_bt601(to_f32(px[0]), to_f32(px[1]), to_f32(px[2]));
        }
    });

    if radius != 1 || threshold != 0.0 {
        // Sliding box with replicated edges. Keep spike detection local (3x3).
        // f64 sums prevent drift across long rows and different strip heights.
        let diameter = 2 * radius + 1;
        let area = (diameter * diameter) as f64;
        let row = |y: usize| &y_plane[y * width..(y + 1) * width];
        crate::parallel_rows_mut(buf, row_samples, height, n, 131_072, |start, chunk| {
            let mut columns = vec![0.0f64; width];
            for dy in 0..diameter {
                let src = row((start + dy).saturating_sub(radius).min(height - 1));
                for (sum, &v) in columns.iter_mut().zip(src) {
                    *sum += f64::from(v);
                }
            }
            for (dy, dest) in chunk.chunks_exact_mut(row_samples).enumerate() {
                let y = start + dy;
                if dy > 0 {
                    let add = row((y + radius).min(height - 1));
                    let sub = row((y - 1).saturating_sub(radius));
                    for x in 0..width {
                        columns[x] += f64::from(add[x]) - f64::from(sub[x]);
                    }
                }
                let a = row(y.saturating_sub(1));
                let b = row(y);
                let c = row((y + 1).min(height - 1));
                let mut sum: f64 = (0..diameter)
                    .map(|x| columns[x.saturating_sub(radius).min(width - 1)]).sum();
                for (x, pixel) in dest.chunks_exact_mut(3).enumerate() {
                    let mut clean = b[x];
                    if spike_thresh > 0.0 {
                        let l = x.saturating_sub(1);
                        let r = (x + 1).min(width - 1);
                        let median = median9_f32([a[l], a[x], a[r], b[l], b[x], b[r], c[l], c[x], c[r]]);
                        if (clean - median).abs() > spike_thresh { clean = median; }
                    }
                    let detail = clean - (sum / area) as f32;
                    let boost = if detail.abs() > threshold * top { detail * amount } else { 0.0 };
                    let delta = (clean + boost).clamp(0.0, top) - b[x];
                    for channel in pixel {
                        *channel = from_f32((to_f32(*channel) + delta).clamp(0.0, top));
                    }
                    sum += columns[(x + radius + 1).min(width - 1)] - columns[x.saturating_sub(radius)];
                }
            }
        });
        return;
    }

    #[allow(unused_variables)]
    let use_avx2 = crate::has_avx2();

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

            let mut x_tail = 0usize;
            let use_simd = crate::simd_dispatch!(use_avx2; avx2 => width >= 10, neon => width >= 6, fallback => false);
            if use_simd {
                let xm = 0usize;
                let xp = 1.min(width - 1);
                let yc = r0[0];
                let nbs = [rm[xm], rm[0], rm[xp], r0[xm], yc, r0[xp], rp[xm], rp[0], rp[xp]];
                let mut y_clean = yc;
                if spike_thresh > 0.0 {
                    let med = median9_f32(nbs);
                    if (yc - med).abs() > spike_thresh { y_clean = med; }
                }
                let blur = (nbs[0] + nbs[1] + nbs[2] + nbs[3] + nbs[4] + nbs[5] + nbs[6] + nbs[7] + nbs[8]) * (1.0 / 9.0);
                delta_row[0] = (y_clean + amount * (y_clean - blur)).clamp(0.0, top) - yc;
                x_tail = crate::simd_dispatch!(
                    use_avx2;
                    avx2 => unsafe { sharpen_y_delta_row_avx2(rm, r0, rp, &mut delta_row, width, amount, spike_thresh, top) },
                    neon => unsafe { sharpen_y_delta_row_neon(rm, r0, rp, &mut delta_row, width, amount, spike_thresh, top) },
                    fallback => 0usize,
                );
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
    unsafe { mars_isp_sharpen_y_v2(rgb, width, height, amount, spike_thresh, sample_bytes, 1, 0., 0, 0) }
}

/// Threshold is a fraction of full scale. Budget is in bytes.
/// # Safety
/// Same writable sample requirements as mars_isp_sharpen_y_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_sharpen_y_v2(
    rgb: *mut u8, width: usize, height: usize, amount: f32, spike_thresh: f32,
    sample_bytes: usize, radius: usize, threshold: f32, tile: usize, budget: usize,
) -> i32 {
    if !(1..=64).contains(&radius) || !(0.0..=1.0).contains(&threshold)
        || !amount.is_finite() || !spike_thresh.is_finite() {
        return -1;
    }
    let Some(samples) = crate::checked_samples(width, height, 3) else {
        return -1;
    };
    match sample_bytes {
        1 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb, samples) }) else { return -1; };
            super::filter_strips(buf, width, height, 3, radius, tile, budget, 12, |strip, h| {
                sharpen_y_impl(strip, width, h, amount, spike_thresh, 255.0, radius, threshold, |v| v as f32, |v| (v + 0.5) as u8);
            })
        }
        2 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb.cast::<u16>(), samples) }) else { return -1; };
            super::filter_strips(buf, width, height, 3, radius, tile, budget, 12, |strip, h| {
                sharpen_y_impl(strip, width, h, amount, spike_thresh * 257.0, 65535.0, radius, threshold, |v| v as f32, |v| (v + 0.5) as u16);
            })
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
    if mesh_w < 2 || mesh_h < 2 || (channels != 3 && channels != 4) {
        return -1;
    }
    let elem_per_px = if channels == 3 { 3 } else { 1 };
    let Some(samples) = crate::checked_samples(width, height, elem_per_px) else {
        return -1;
    };
    let Some(mesh_len) = crate::checked_samples(mesh_w, mesh_h, channels) else {
        return -1;
    };
    let Some(mesh_slice) = (unsafe { crate::ffi_slice(mesh, mesh_len) }) else {
        return -1;
    };

    match sample_bytes {
        1 => {
            let Some(s) = (unsafe { crate::ffi_slice_mut(buf, samples) }) else { return -1; };
            lsc_mesh_impl(s, width, height, mesh_slice, mesh_w, mesh_h, channels, 255.0, |v| v as f32, |v| v as u8);
            0
        }
        2 => {
            let Some(s) = (unsafe { crate::ffi_slice_mut(buf.cast::<u16>(), samples) }) else { return -1; };
            lsc_mesh_impl(s, width, height, mesh_slice, mesh_w, mesh_h, channels, 65535.0, |v| v as f32, |v| v as u16);
            0
        }
        _ => -1,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn black_level_u16_avx2(chunk: &mut [u16], pedestal: f32, wl: f32, scale: f32) -> usize {
    use core::arch::x86_64::*;
    let len = chunk.len();
    let ped_v = _mm256_set1_ps(pedestal);
    let wl_v = _mm256_set1_ps(wl);
    let scale_v = _mm256_set1_ps(scale);
    let zero_v = _mm256_setzero_ps();
    let max_u16_v = _mm256_set1_ps(65535.0);
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let u16_8 = _mm_loadu_si128(chunk.as_ptr().add(i).cast());
            let f8 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(u16_8));
            let sub = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(f8, ped_v), zero_v), wl_v);
            let res = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(sub, scale_v), zero_v), max_u16_v);
            let i32_8 = _mm256_cvtps_epi32(res);
            let lo = _mm256_castsi256_si128(i32_8);
            let hi = _mm256_extracti128_si256::<1>(i32_8);
            let packed = _mm_packus_epi32(lo, hi);
            _mm_storeu_si128(chunk.as_mut_ptr().add(i).cast(), packed);
        }
        i += 8;
    }
    i
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn black_level_u16_neon(chunk: &mut [u16], pedestal: f32, wl: f32, scale: f32) -> usize {
    use core::arch::aarch64::*;
    let len = chunk.len();
    unsafe {
        let ped_v = vdupq_n_f32(pedestal);
        let wl_v = vdupq_n_f32(wl);
        let scale_v = vdupq_n_f32(scale);
        let zero_v = vdupq_n_f32(0.0);
        let max_u16_v = vdupq_n_f32(65535.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let v16 = vld1q_u16(chunk.as_ptr().add(i));
            let lo_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v16)));
            let hi_f = vcvtq_f32_u32(vmovl_high_u16(v16));
            let lo_s = vminq_f32(vmaxq_f32(vsubq_f32(lo_f, ped_v), zero_v), wl_v);
            let hi_s = vminq_f32(vmaxq_f32(vsubq_f32(hi_f, ped_v), zero_v), wl_v);
            let lo_r = vminq_f32(vmaxq_f32(vmulq_f32(lo_s, scale_v), zero_v), max_u16_v);
            let hi_r = vminq_f32(vmaxq_f32(vmulq_f32(hi_s, scale_v), zero_v), max_u16_v);
            let lo_u = vqmovn_u32(vcvtnq_u32_f32(lo_r));
            let hi_u = vqmovn_u32(vcvtnq_u32_f32(hi_r));
            vst1q_u16(chunk.as_mut_ptr().add(i), vcombine_u16(lo_u, hi_u));
            i += 8;
        }
        i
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
        1 => {
            let Some(s) = (unsafe { crate::ffi_slice_mut(buf, pixels) }) else { return -1; };
            let mut lut = [0u8; 256];
            for (i, slot) in lut.iter_mut().enumerate() {
                let v = ((i as f32 - pedestal).clamp(0.0, wl) * scale).round();
                *slot = v.clamp(0.0, 255.0) as u8;
            }
            crate::parallel_rows_mut(s, width, height, pixels, 262_144, |_, chunk| {
                for px in chunk.iter_mut() {
                    *px = lut[*px as usize];
                }
            });
            0
        }
        2 => {
            let Some(s) = (unsafe { crate::ffi_slice_mut(buf.cast::<u16>(), pixels) }) else { return -1; };
            let use_avx2 = crate::has_avx2();
            crate::parallel_rows_mut(s, width, height, pixels, 262_144, |_, chunk| {
                let i = crate::simd_dispatch!(
                    use_avx2;
                    avx2 => unsafe { black_level_u16_avx2(chunk, pedestal, wl, scale) },
                    neon => unsafe { black_level_u16_neon(chunk, pedestal, wl, scale) },
                    fallback => 0usize,
                );
                for px in &mut chunk[i..] {
                    let v = ((f32::from(*px) - pedestal).clamp(0.0, wl) * scale).round();
                    *px = v.clamp(0.0, 65535.0) as u16;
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

    let offsets = crate::bayer::cfa_offsets(pattern as usize).unwrap_or(crate::bayer::CFA_OFFSETS[0]);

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

    let mut levels = [0.0f32; 4];

    if dtype_code == 0 || dtype_code == 1 {
        let hist_len = (hi_rim.ceil().max(1.0) as usize + 1).min(65_536);
        let max_rim_v = (hist_len - 1) as f32;
        let pair_rows = even_h / 2;
        let threads = crate::parallel_threads(pair_rows, pixels, 65_536);

        let raw_u8 = if dtype_code == 0 {
            Some(unsafe { slice::from_raw_parts(raw, pixels) })
        } else {
            None
        };
        let raw_u16 = if dtype_code == 1 {
            Some(unsafe { slice::from_raw_parts(raw.cast::<u16>(), pixels) })
        } else {
            None
        };

        fn scan_slice<T: Copy>(
            s: &[T],
            to_usize: impl Fn(T) -> usize,
            py0: usize,
            py1: usize,
            w: usize,
            even_w: usize,
            cx: f32,
            cy: f32,
            rim_r2: f32,
            hi_rim: f32,
            max_rim_v: f32,
            hi_fallback: f32,
            offsets: &[(usize, usize); 4],
            r_hist: &mut [Vec<u32>; 4],
            f_hist: &mut [Vec<u32>; 4],
        ) {
            for py in py0..py1 {
                let y0 = py * 2;
                let row0 = &s[y0 * w..(y0 + 1) * w];
                let row1 = &s[(y0 + 1) * w..(y0 + 2) * w];
                let dy0 = y0 as f32 - cy;
                let dy1 = (y0 + 1) as f32 - cy;
                let dy2_0 = dy0 * dy0;
                let dy2_1 = dy1 * dy1;
                for (ch_idx, &(r0, c0)) in offsets.iter().enumerate() {
                    let (row, dy2) = if r0 == 0 { (row0, dy2_0) } else { (row1, dy2_1) };
                    let rh = &mut r_hist[ch_idx];
                    let fh = &mut f_hist[ch_idx];
                    let mut x = c0;
                    while x < even_w {
                        let vi = to_usize(row[x]);
                        let vf = vi as f32;
                        if vi > 0 && vf < hi_rim && vf <= max_rim_v {
                            let dx = x as f32 - cx;
                            if dy2 + dx * dx >= rim_r2 {
                                rh[vi] += 1;
                            }
                            if vf < hi_fallback {
                                fh[vi] += 1;
                            }
                        }
                        x += 2;
                    }
                }
            }
        }

        let scan_pairs = |py0: usize, py1: usize| -> ([Vec<u32>; 4], [Vec<u32>; 4]) {
            let mut r_hist = [
                vec![0u32; hist_len],
                vec![0u32; hist_len],
                vec![0u32; hist_len],
                vec![0u32; hist_len],
            ];
            let mut f_hist = [
                vec![0u32; hist_len],
                vec![0u32; hist_len],
                vec![0u32; hist_len],
                vec![0u32; hist_len],
            ];
            if let Some(s) = raw_u8 {
                scan_slice(s, usize::from, py0, py1, w, even_w, cx, cy, rim_r2, hi_rim, max_rim_v, hi_fallback, &offsets, &mut r_hist, &mut f_hist);
            } else if let Some(s) = raw_u16 {
                scan_slice(s, usize::from, py0, py1, w, even_w, cx, cy, rim_r2, hi_rim, max_rim_v, hi_fallback, &offsets, &mut r_hist, &mut f_hist);
            }
            (r_hist, f_hist)
        };

        let (mut rim_hist, mut fb_hist) = if threads > 1 && pair_rows >= 64 {
            let chunk = pair_rows.div_ceil(threads);
            let n_chunks = pair_rows.div_ceil(chunk);
            let acc: std::sync::Mutex<Option<([Vec<u32>; 4], [Vec<u32>; 4])>> = std::sync::Mutex::new(None);
            crate::parallel_for(n_chunks, threads, |t| {
                let py0 = t * chunk;
                let py1 = (py0 + chunk).min(pair_rows);
                let (r_p, f_p) = scan_pairs(py0, py1);
                if let Ok(mut guard) = acc.lock() {
                    if let Some((ref mut r_acc, ref mut f_acc)) = *guard {
                        for ch in 0..4 {
                            for (a, &b) in r_acc[ch].iter_mut().zip(r_p[ch].iter()) {
                                *a += b;
                            }
                            for (a, &b) in f_acc[ch].iter_mut().zip(f_p[ch].iter()) {
                                *a += b;
                            }
                        }
                    } else {
                        *guard = Some((r_p, f_p));
                    }
                }
            });
            acc.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| scan_pairs(0, pair_rows))
        } else {
            scan_pairs(0, pair_rows)
        };

        let hist_percentile = |hist: &[u32]| -> f32 {
            let total: usize = hist.iter().map(|&c| c as usize).sum();
            if total < 16 {
                return 0.0;
            }
            let pos = pct * (total - 1) as f32;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(total - 1);
            let frac = pos - lo as f32;
            let mut acc = 0usize;
            let mut v_lo = 0usize;
            let mut v_hi = 0usize;
            let mut got_lo = false;
            for (val, &cnt) in hist.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                acc += cnt as usize;
                if !got_lo && acc > lo {
                    v_lo = val;
                    got_lo = true;
                }
                if acc > hi {
                    v_hi = val;
                    break;
                }
            }
            (v_lo as f32 + frac * (v_hi - v_lo) as f32).clamp(0.0, cap)
        };

        for ch_idx in 0..4 {
            let r_cnt: usize = rim_hist[ch_idx].iter().map(|&c| c as usize).sum();
            let buf = if r_cnt >= 32 {
                &mut rim_hist[ch_idx]
            } else {
                &mut fb_hist[ch_idx]
            };
            levels[ch_idx] = hist_percentile(buf);
        }
    } else {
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

/// Single-pass multi-threaded trimmed-mean stack accumulator for `u16` planes.
/// Updates `sum[i] += plane[i] as f32`, `mn[i] = mn[i].min(plane[i])`, `mx[i] = mx[i].max(plane[i])`.
///
/// # Safety
/// All pointers must be valid, aligned and disjoint for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stack_accum_u16_v1(
    plane: *const u16,
    sum: *mut f32,
    mn: *mut u16,
    mx: *mut u16,
    len: usize,
) -> i32 {
    if plane.is_null() || sum.is_null() || mn.is_null() || mx.is_null()
        || !plane.is_aligned() || !sum.is_aligned() || !mn.is_aligned() || !mx.is_aligned()
    {
        return -1;
    }
    if len == 0 {
        return 0;
    }
    if len > isize::MAX as usize / size_of::<f32>() {
        return -1;
    }
    let p_s = unsafe { slice::from_raw_parts(plane, len) };
    let sum_s = unsafe { slice::from_raw_parts_mut(sum, len) };
    let mn_s = unsafe { slice::from_raw_parts_mut(mn, len) };
    let mx_s = unsafe { slice::from_raw_parts_mut(mx, len) };

    let threads = crate::parallel_threads(len.div_ceil(crate::pool::array_chunk()), len, 131_072);
    let update_chunk = |p_c: &[u16], s_c: &mut [f32], n_c: &mut [u16], x_c: &mut [u16]| {
        for (((&pv, sv), nv), xv) in p_c.iter().zip(s_c.iter_mut()).zip(n_c.iter_mut()).zip(x_c.iter_mut()) {
            *sv += f32::from(pv);
            if pv < *nv { *nv = pv; }
            if pv > *xv { *xv = pv; }
        }
    };

    if threads > 1 {
        let chunk = len.div_ceil(threads);
        let n_chunks = len.div_ceil(chunk);
        let p_addr = p_s.as_ptr() as usize;
        let sum_addr = sum_s.as_mut_ptr() as usize;
        let mn_addr = mn_s.as_mut_ptr() as usize;
        let mx_addr = mx_s.as_mut_ptr() as usize;
        crate::parallel_for(n_chunks, threads, |t| {
            let start = t * chunk;
            let count = (len - start).min(chunk);
            unsafe {
                let p_c = slice::from_raw_parts((p_addr as *const u16).add(start), count);
                let s_c = slice::from_raw_parts_mut((sum_addr as *mut f32).add(start), count);
                let n_c = slice::from_raw_parts_mut((mn_addr as *mut u16).add(start), count);
                let x_c = slice::from_raw_parts_mut((mx_addr as *mut u16).add(start), count);
                update_chunk(p_c, s_c, n_c, x_c);
            }
        });
    } else {
        update_chunk(p_s, sum_s, mn_s, mx_s);
    }
    0
}

/// Multi-threaded histogram median+MAD defect map builder for `u16` Bayer/grayscale planes.
/// Writes `(y, x)` pairs into `out_ys`/`out_xs` up to `max_out` and total count into `out_count`.
///
/// # Safety
/// `plane` must be valid for `w * h` `u16` elements; `out_ys`/`out_xs` for `max_out` `i32` elements.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mars_isp_defect_map_u16_v1(
    plane: *const u16,
    w: usize,
    h: usize,
    white_level: f32,
    ref_white_level: f32,
    sigma: f32,
    min_dn_10bit: f32,
    out_ys: *mut i32,
    out_xs: *mut i32,
    max_out: usize,
    out_count: *mut usize,
) -> i32 {
    if plane.is_null() || out_count.is_null() || !plane.is_aligned() || w == 0 || h == 0 {
        return -1;
    }
    let Some(pixels) = w.checked_mul(h) else {
        return -1;
    };
    if pixels > isize::MAX as usize / size_of::<u16>() {
        return -1;
    }
    let s = unsafe { slice::from_raw_parts(plane, pixels) };
    let threads = crate::parallel_threads(h, pixels, 131_072);

    let mut hist = if threads > 1 {
        let chunk = pixels.div_ceil(threads);
        let n_chunks = pixels.div_ceil(chunk);
        let acc = std::sync::Mutex::new(vec![0u32; 65_536]);
        crate::parallel_for(n_chunks, threads, |t| {
            let start = t * chunk;
            let end = (start + chunk).min(pixels);
            let mut h_loc = vec![0u32; 65_536];
            for &v in &s[start..end] {
                h_loc[usize::from(v)] += 1;
            }
            if let Ok(mut g) = acc.lock() {
                for (a, &b) in g.iter_mut().zip(h_loc.iter()) {
                    *a += b;
                }
            }
        });
        acc.into_inner().unwrap_or_else(|e| e.into_inner())
    } else {
        let mut h_loc = vec![0u32; 65_536];
        for &v in s {
            h_loc[usize::from(v)] += 1;
        }
        h_loc
    };

    let mid_lo = (pixels - 1) / 2;
    let mid_hi = pixels / 2;
    let mut acc = 0usize;
    let mut v_lo = 0usize;
    let mut v_hi = 0usize;
    let mut got_lo = false;
    for (val, &cnt) in hist.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        acc += cnt as usize;
        if !got_lo && acc > mid_lo {
            v_lo = val;
            got_lo = true;
        }
        if acc > mid_hi {
            v_hi = val;
            break;
        }
    }
    let med = 0.5 * (v_lo as f64 + v_hi as f64);

    let mut dists: Vec<(f64, u32)> = hist
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(v, &c)| ((v as f64 - med).abs(), c))
        .collect();
    dists.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut d_acc = 0usize;
    let mut m_lo = 0.0f64;
    let mut m_hi = 0.0f64;
    let mut got_mlo = false;
    for &(d, cnt) in &dists {
        d_acc += cnt as usize;
        if !got_mlo && d_acc > mid_lo {
            m_lo = d;
            got_mlo = true;
        }
        if d_acc > mid_hi {
            m_hi = d;
            break;
        }
    }
    let mad = 0.5 * (m_lo + m_hi);
    drop(hist.drain(..0));

    let scale = f64::from(white_level) / f64::from(ref_white_level).max(1.0);
    let thr_f = (med + f64::from(sigma) * mad.max(scale)).max(f64::from(min_dn_10bit) * scale);
    let thr_u32 = thr_f.ceil().clamp(0.0, 65536.0) as u32;

    let coords: Vec<(i32, i32)> = if thr_u32 >= 65536 {
        Vec::new()
    } else if threads > 1 {
        let rows_per = h.div_ceil(threads);
        let n_chunks = h.div_ceil(rows_per);
        let slots: Vec<std::sync::Mutex<Vec<(i32, i32)>>> =
            (0..n_chunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        crate::parallel_for(n_chunks, threads, |t_idx| {
            let y_base = t_idx * rows_per;
            let y_end = (y_base + rows_per).min(h);
            let mut pts = Vec::new();
            for y in y_base..y_end {
                let row = &s[y * w..(y + 1) * w];
                let yi = y as i32;
                for (x, &v) in row.iter().enumerate() {
                    if u32::from(v) >= thr_u32 {
                        pts.push((yi, x as i32));
                    }
                }
            }
            if let Ok(mut g) = slots[t_idx].lock() {
                *g = pts;
            }
        });
        let parts: Vec<Vec<(i32, i32)>> = slots
            .into_iter()
            .filter_map(|m| m.into_inner().ok())
            .collect();
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut p in parts {
            all.append(&mut p);
        }
        all
    } else {
        let mut pts = Vec::new();
        for (y, row) in s.chunks_exact(w).enumerate() {
            let yi = y as i32;
            for (x, &v) in row.iter().enumerate() {
                if u32::from(v) >= thr_u32 {
                    pts.push((yi, x as i32));
                }
            }
        }
        pts
    };

    let total = coords.len();
    unsafe { *out_count = total };
    if total > 0 && max_out > 0 && !out_ys.is_null() && !out_xs.is_null() {
        let n_copy = total.min(max_out);
        let ys_out = unsafe { slice::from_raw_parts_mut(out_ys, n_copy) };
        let xs_out = unsafe { slice::from_raw_parts_mut(out_xs, n_copy) };
        for i in 0..n_copy {
            ys_out[i] = coords[i].0;
            xs_out[i] = coords[i].1;
        }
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


/// Finish an accumulated Bayer stack without modifying its state.
///
/// # Safety
/// All input planes contain len samples. The float32 output must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stack_finish_u16_v1(
    sum: *const f32, low: *const u16, high: *const u16, dst: *mut f32,
    len: usize, count: usize,
) -> i32 {
    if count == 0 { return -1; }
    let Some(s) = (unsafe { crate::ffi_slice(sum, len) }) else { return -1 };
    let Some(lo) = (unsafe { crate::ffi_slice(low, len) }) else { return -1 };
    let Some(hi) = (unsafe { crate::ffi_slice(high, len) }) else { return -1 };
    let Some(out) = (unsafe { crate::ffi_slice_mut(dst, len) }) else { return -1 };
    if count < 3 {
        for (d, &v) in out.iter_mut().zip(s) { *d = v / count as f32; }
    } else {
        for i in 0..len {
            out[i] = (s[i] - lo[i] as f32 - hi[i] as f32) / (count - 2) as f32;
        }
    }
    0
}
