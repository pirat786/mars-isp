
/// Apply radial shading gain in-place (hyperbolic falloff/boost matching server_360).
/// Supports `sample_bytes` = 1 (uint8), 2 (uint16), or 4 (float32).
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_radial_shade_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    edge: f32,
    start: f32,
    slope: f32,
    ref_r: f32,
    boost: f32,
    sample_bytes: usize,
) -> i32 {
    if rgb.is_null()
        || width == 0
        || height == 0
        || !cx.is_finite()
        || !cy.is_finite()
        || !edge.is_finite()
        || !start.is_finite()
        || !slope.is_finite()
        || slope <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let ref_scale = if ref_r > start && boost > 1.0 {
        1.0 + (ref_r - start) / slope
    } else {
        1.0
    };
    let max_gain = if ref_r > start && boost > 1.0 { boost } else { 1.0 };
    let inv_slope = 1.0 / slope;
    let row_samples = width * 3;

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn gains8_avx2(
        x_base: f32,
        cx: f32,
        dy2: f32,
        start: f32,
        inv_slope: f32,
        ref_scale: f32,
        max_gain: f32,
        edge: f32,
        out: &mut [f32; 8],
    ) {
        use core::arch::x86_64::*;
        let offsets = _mm256_set_ps(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0);
        let dx = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(x_base), offsets), _mm256_set1_ps(cx));
        let d = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_set1_ps(dy2)));
        let zero = _mm256_setzero_ps();
        let over = _mm256_max_ps(_mm256_sub_ps(d, _mm256_set1_ps(start)), zero);
        let denom = _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_mul_ps(over, _mm256_set1_ps(inv_slope)));
        let mut g = _mm256_div_ps(_mm256_set1_ps(1.0), denom);
        if ref_scale > 1.0 {
            g = _mm256_min_ps(_mm256_mul_ps(g, _mm256_set1_ps(ref_scale)), _mm256_set1_ps(max_gain));
        }
        g = _mm256_max_ps(g, _mm256_set1_ps(edge));
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), g); }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn gains4_neon(
        x_base: f32,
        cx: f32,
        dy2: f32,
        start: f32,
        inv_slope: f32,
        ref_scale: f32,
        max_gain: f32,
        edge: f32,
        out: &mut [f32; 4],
    ) {
        use core::arch::aarch64::*;
        let offsets: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
        unsafe {
            let dx = vsubq_f32(vaddq_f32(vdupq_n_f32(x_base), vld1q_f32(offsets.as_ptr())), vdupq_n_f32(cx));
            let d = vsqrtq_f32(vaddq_f32(vmulq_f32(dx, dx), vdupq_n_f32(dy2)));
            let over = vmaxq_f32(vsubq_f32(d, vdupq_n_f32(start)), vdupq_n_f32(0.0));
            let denom = vfmaq_f32(vdupq_n_f32(1.0), over, vdupq_n_f32(inv_slope));
            let mut g = vdivq_f32(vdupq_n_f32(1.0), denom);
            if ref_scale > 1.0 {
                g = vminq_f32(vmulq_f32(g, vdupq_n_f32(ref_scale)), vdupq_n_f32(max_gain));
            }
            g = vmaxq_f32(g, vdupq_n_f32(edge));
            vst1q_f32(out.as_mut_ptr(), g);
        }
    }

    let gain_at = |dx: f32, dy2: f32| -> f32 {
        let d = (dx * dx + dy2).sqrt();
        let over = (d - start).max(0.0);
        let mut g = 1.0 / (1.0 + over * inv_slope);
        if ref_scale > 1.0 {
            g = (g * ref_scale).min(max_gain);
        }
        g.max(edge)
    };

    let use_avx2 = crate::has_avx2();

    fn shade_typed<T: Copy + Send + Sync>(
        buf: &mut [T],
        width: usize,
        height: usize,
        pixels: usize,
        row_samples: usize,
        cx: f32,
        cy: f32,
        start: f32,
        inv_slope: f32,
        ref_scale: f32,
        max_gain: f32,
        edge: f32,
        use_avx2: bool,
        gain_at: impl Fn(f32, f32) -> f32 + Sync,
        scale_px: impl Fn(T, f32) -> T + Sync,
    ) {
        crate::parallel_rows_mut(buf, row_samples, height, pixels, 131_072, |y0, chunk| {
            for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                let dy = (y0 + dy_i) as f32 - cy;
                let dy2 = dy * dy;
                let mut x = 0usize;
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    let mut gains = [0.0f32; 8];
                    while x + 8 <= width {
                        unsafe {
                            gains8_avx2(x as f32, cx, dy2, start, inv_slope, ref_scale, max_gain, edge, &mut gains);
                        }
                        let base = x * 3;
                        for (k, &g) in gains.iter().enumerate() {
                            let o = base + k * 3;
                            row[o] = scale_px(row[o], g);
                            row[o + 1] = scale_px(row[o + 1], g);
                            row[o + 2] = scale_px(row[o + 2], g);
                        }
                        x += 8;
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    let _ = use_avx2;
                    let mut gains = [0.0f32; 4];
                    while x + 4 <= width {
                        unsafe {
                            gains4_neon(x as f32, cx, dy2, start, inv_slope, ref_scale, max_gain, edge, &mut gains);
                        }
                        let base = x * 3;
                        for (k, &g) in gains.iter().enumerate() {
                            let o = base + k * 3;
                            row[o] = scale_px(row[o], g);
                            row[o + 1] = scale_px(row[o + 1], g);
                            row[o + 2] = scale_px(row[o + 2], g);
                        }
                        x += 4;
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let _ = (use_avx2, start, inv_slope, ref_scale, max_gain, edge);
                while x < width {
                    let g = gain_at(x as f32 - cx, dy2);
                    let o = x * 3;
                    row[o] = scale_px(row[o], g);
                    row[o + 1] = scale_px(row[o + 1], g);
                    row[o + 2] = scale_px(row[o + 2], g);
                    x += 1;
                }
            }
        });
    }

    match sample_bytes {
        4 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb.cast::<f32>(), samples) }) else { return -1; };
            shade_typed(buf, width, height, pixels, row_samples, cx, cy, start, inv_slope, ref_scale, max_gain, edge, use_avx2, gain_at, |v, g| v * g);
            0
        }
        2 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb.cast::<u16>(), samples) }) else { return -1; };
            shade_typed(buf, width, height, pixels, row_samples, cx, cy, start, inv_slope, ref_scale, max_gain, edge, use_avx2, gain_at, |v, g| {
                (v as f32 * g + 0.5).clamp(0.0, 65535.0) as u16
            });
            0
        }
        1 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb, samples) }) else { return -1; };
            shade_typed(buf, width, height, pixels, row_samples, cx, cy, start, inv_slope, ref_scale, max_gain, edge, use_avx2, gain_at, |v, g| {
                (v as f32 * g + 0.5).clamp(0.0, 255.0) as u8
            });
            0
        }
        _ => -1,
    }
}

/// Zero out pixels outside `rim_mask` or inside `core_mask` around `(cx, cy)`.
///
/// # Safety
/// `rgb` must be valid, writable and aligned for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_mask_ring_v1(
    rgb: *mut u8,
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    core_mask: f32,
    rim_mask: f32,
    sample_bytes: usize,
) -> i32 {
    if !cx.is_finite() || !cy.is_finite() {
        return -1;
    }
    let Some(samples) = crate::checked_samples(width, height, 3) else {
        return -1;
    };
    if core_mask <= 0.0 && rim_mask <= 0.0 {
        return if rgb.is_null() { -1 } else { 0 };
    }
    let row_samples = width * 3;
    let rim2 = rim_mask * rim_mask;
    let core2 = core_mask * core_mask;

    fn mask_rows<T: Default + Copy>(
        y0: usize,
        chunk: &mut [T],
        width: usize,
        row_samples: usize,
        cx: f32,
        cy: f32,
        core_mask: f32,
        rim_mask: f32,
        core2: f32,
        rim2: f32,
    ) {
        let zero = T::default();
        for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
            let dy = (y0 + dy_i) as f32 - cy;
            let ady = dy.abs();
            if rim_mask > 0.0 {
                if ady >= rim_mask {
                    row.fill(zero);
                    continue;
                }
                let half = (rim2 - dy * dy).sqrt();
                let left = ((cx - half).ceil().max(0.0) as usize).min(width);
                let right = (((cx + half) as isize + 1).max(0) as usize).min(width);
                row[..left * 3].fill(zero);
                row[right * 3..].fill(zero);
            }
            if core_mask > 0.0 && ady < core_mask {
                let inner = (core2 - dy * dy).sqrt();
                let c0 = ((cx - inner).floor().max(0.0) as usize).min(width);
                let c1 = (((cx + inner) as isize + 1).max(0) as usize).min(width);
                if c0 < c1 {
                    row[c0 * 3..c1 * 3].fill(zero);
                }
            }
        }
    }

    match sample_bytes {
        1 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb, samples) }) else { return -1; };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        2 => {
            let Some(buf) = (unsafe { crate::ffi_slice_mut(rgb.cast::<u16>(), samples) }) else { return -1; };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        _ => -1,
    }
}

