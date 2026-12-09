use core::{mem::size_of, slice};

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

    let gain_at = |dx: f32, dy2: f32| -> f32 {
        let d = (dx * dx + dy2).sqrt();
        let over = (d - start).max(0.0);
        let mut g = 1.0 / (1.0 + over * inv_slope);
        if ref_scale > 1.0 {
            g = (g * ref_scale).min(max_gain);
        }
        g.max(edge)
    };

    fn shade_typed<T: Copy + Send + Sync>(
        buf: &mut [T],
        height: usize,
        pixels: usize,
        row_samples: usize,
        cx: f32,
        cy: f32,
        gain_at: impl Fn(f32, f32) -> f32 + Sync,
        scale_px: impl Fn(T, f32) -> T + Sync,
    ) {
        crate::parallel_rows_mut(buf, row_samples, height, pixels, 131_072, |y0, chunk| {
            for (dy_i, row) in chunk.chunks_exact_mut(row_samples).enumerate() {
                let dy = (y0 + dy_i) as f32 - cy;
                let dy2 = dy * dy;
                for (x, px) in row.chunks_exact_mut(3).enumerate() {
                    let g = gain_at(x as f32 - cx, dy2);
                    px[0] = scale_px(px[0], g);
                    px[1] = scale_px(px[1], g);
                    px[2] = scale_px(px[2], g);
                }
            }
        });
    }

    match sample_bytes {
        4 if samples <= isize::MAX as usize / size_of::<f32>() && rgb.cast::<f32>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<f32>(), samples) };
            shade_typed(buf, height, pixels, row_samples, cx, cy, gain_at, |v, g| v * g);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            shade_typed(buf, height, pixels, row_samples, cx, cy, gain_at, |v, g| {
                (v as f32 * g + 0.5).clamp(0.0, 65535.0) as u16
            });
            0
        }
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            shade_typed(buf, height, pixels, row_samples, cx, cy, gain_at, |v, g| {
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
    if rgb.is_null() || width == 0 || height == 0 || !cx.is_finite() || !cy.is_finite() {
        return -1;
    }
    if core_mask <= 0.0 && rim_mask <= 0.0 {
        return 0;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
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
        1 if samples <= isize::MAX as usize => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb, samples) };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>() && rgb.cast::<u16>().is_aligned() => {
            let buf = unsafe { slice::from_raw_parts_mut(rgb.cast::<u16>(), samples) };
            mask_rows(0, buf, width, row_samples, cx, cy, core_mask, rim_mask, core2, rim2);
            0
        }
        _ => -1,
    }
}

