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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rgb_u8_to_y_neon(src: &[u8], dst: &mut [f32]) -> usize {
    use core::arch::aarch64::*;
    let kr = vdupq_n_f32(0.299);
    let kg = vdupq_n_f32(0.587);
    let kb = vdupq_n_f32(0.114);
    let n = dst.len();
    let mut x = 0usize;
    unsafe {
        while x + 8 <= n {
            let px = vld3_u8(src.as_ptr().add(x * 3));
            let r16 = vmovl_u8(px.0);
            let g16 = vmovl_u8(px.1);
            let b16 = vmovl_u8(px.2);
            let r0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16)));
            let r1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16)));
            let g0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16)));
            let g1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
            let b0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16)));
            let b1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16)));
            let y0 = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r0), kg, g0), kb, b0);
            let y1 = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r1), kg, g1), kb, b1);
            vst1q_f32(dst.as_mut_ptr().add(x), y0);
            vst1q_f32(dst.as_mut_ptr().add(x + 4), y1);
            x += 8;
        }
    }
    x
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sharpen_apply_u8_row_neon(out_row: &mut [u8], delta_row: &[f32]) -> usize {
    use core::arch::aarch64::*;
    let n = delta_row.len();
    let zero = vdupq_n_f32(0.0);
    let top = vdupq_n_f32(255.0);
    let half = vdupq_n_f32(0.5);
    let mut x = 0usize;
    unsafe {
        while x + 8 <= n {
            let d0 = vld1q_f32(delta_row.as_ptr().add(x));
            let d1 = vld1q_f32(delta_row.as_ptr().add(x + 4));
            if vmaxvq_f32(vmaxq_f32(vabsq_f32(d0), vabsq_f32(d1))) == 0.0 {
                x += 8;
                continue;
            }
            let dp = out_row.as_mut_ptr().add(x * 3);
            let px = vld3_u8(dp);
            let r16 = vmovl_u8(px.0);
            let g16 = vmovl_u8(px.1);
            let b16 = vmovl_u8(px.2);

            let r_lo = vminq_f32(vmaxq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), d0), zero), top);
            let r_hi = vminq_f32(vmaxq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), d1), zero), top);
            let g_lo = vminq_f32(vmaxq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), d0), zero), top);
            let g_hi = vminq_f32(vmaxq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), d1), zero), top);
            let b_lo = vminq_f32(vmaxq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), d0), zero), top);
            let b_hi = vminq_f32(vmaxq_f32(vaddq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), d1), zero), top);

            let ru = vcombine_u16(
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(r_lo, half))),
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(r_hi, half))),
            );
            let gu = vcombine_u16(
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(g_lo, half))),
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(g_hi, half))),
            );
            let bu = vcombine_u16(
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(b_lo, half))),
                vqmovn_u32(vcvtq_u32_f32(vaddq_f32(b_hi, half))),
            );
            vst3_u8(dp, uint8x8x3_t(vqmovn_u16(ru), vqmovn_u16(gu), vqmovn_u16(bu)));
            x += 8;
        }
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
        let mut start = 0usize;
        if size_of::<T>() == 1 {
            let bc_u8 = unsafe { core::slice::from_raw_parts(bc.as_ptr().cast::<u8>(), bc.len()) };
            start = crate::simd_dispatch!(
                avx2 => 0usize,
                neon => unsafe { rgb_u8_to_y_neon(bc_u8, yc) },
                fallback => 0,
            );
        }
        for (i, px) in bc[start * 3..].as_chunks::<3>().0.iter().enumerate() {
            yc[start + i] = crate::rgb_to_y_bt601(to_f32(px[0]), to_f32(px[1]), to_f32(px[2]));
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
            let mut apply_start = 0usize;
            if size_of::<T>() == 1 {
                let out_u8 = unsafe { core::slice::from_raw_parts_mut(out_row.as_mut_ptr().cast::<u8>(), out_row.len()) };
                apply_start = crate::simd_dispatch!(
                    avx2 => 0usize,
                    neon => unsafe { sharpen_apply_u8_row_neon(out_u8, &delta_row) },
                    fallback => 0,
                );
            }
            for x in apply_start..width {
                let delta = delta_row[x];
                if delta == 0.0 {
                    continue;
                }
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
