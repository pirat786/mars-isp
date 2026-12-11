//! Dynamic-programming minimum-error seam stitching for vertical overlaps.

use crate::stitch::image::{ImageBuf, ImageView, StitchError};

/// Stitches two same-width images vertically with overlap `top.height - dy`
/// along a minimum-error DP seam curve `seam_y[x]`, optionally matching RGB gain
/// and applying a narrow cosine feather (`feather_radius` px) across the seam.
pub fn stitch_vertical_dp_seam(
    top: ImageView<'_>,
    bottom: ImageView<'_>,
    dy: usize,
    feather_radius: usize,
    gain_match: bool,
    gain_clamp: (f32, f32),
) -> Result<ImageBuf, StitchError> {
    if top.format != bottom.format {
        return Err(StitchError::FormatMismatch {
            expected: top.format,
            actual: bottom.format,
        });
    }
    if top.width != bottom.width || top.width == 0 || top.height == 0 || bottom.height == 0 {
        return Err(StitchError::InvalidDimensions);
    }
    if dy >= top.height {
        return Err(StitchError::OutOfBounds);
    }

    let w = top.width;
    let ch = top.format.channels();
    let overlap = (top.height - dy).min(bottom.height);
    if overlap < 2 {
        return Err(StitchError::InvalidDimensions);
    }
    let out_h = dy + bottom.height;
    let mut out = ImageBuf::new(w, out_h, top.format)?;

    // 1. Optional per-channel RGB/Gray gain match of `bottom` to `top` on overlap interior.
    let mut gains = [1.0f32; 4];
    if gain_match {
        let mut sum_t = [0.0f64; 4];
        let mut sum_b = [0.0f64; 4];
        let x0 = w / 10;
        let x1 = (w - x0).max(x0 + 1);
        for y in 0..overlap {
            let tr = top.row(dy + y);
            let br = bottom.row(y);
            for x in x0..x1 {
                let o = x * ch;
                for c in 0..ch.min(3) {
                    sum_t[c] += f64::from(tr[o + c]);
                    sum_b[c] += f64::from(br[o + c]);
                }
            }
        }
        let (lo, hi) = if gain_clamp.0 > 0.0 && gain_clamp.1 >= gain_clamp.0 {
            gain_clamp
        } else {
            (0.75, 1.35)
        };
        for c in 0..ch.min(3) {
            if sum_b[c] > 1.0 {
                gains[c] = ((sum_t[c] / sum_b[c]) as f32).clamp(lo, hi);
            }
        }
    }

    // 2. Build per-pixel seam cost map in column-major layout (parallel across column bands).
    let margin = feather_radius.min(overlap / 4);
    let y_lo = margin;
    let y_hi = overlap.saturating_sub(1 + margin).max(y_lo);
    let band_h = y_hi - y_lo + 1;

    let mut costs = vec![0.0f32; w * band_h];
    let threads = crate::parallel_threads(band_h, w * band_h, 32_768).min(w);
    let cols_per = w.div_ceil(threads);
    crate::parallel_rows_mut(&mut costs, band_h, w, w * band_h, 32_768, |x0, c_chunk| {
        for (dx, col_costs) in c_chunk.chunks_exact_mut(band_h).enumerate() {
            let x = x0 + dx;
            let o = x * ch;
            for (i, slot) in col_costs.iter_mut().enumerate() {
                let y_ov = y_lo + i;
                let tr = top.row(dy + y_ov);
                let br = bottom.row(y_ov);
                let mut diff = 0.0f32;
                for c in 0..ch.min(3) {
                    let tv = f32::from(tr[o + c]);
                    let bv = (f32::from(br[o + c]) * gains[c]).clamp(0.0, 255.0);
                    diff += (tv - bv).abs();
                }
                let mut grad = 0.0f32;
                if y_ov + 1 < overlap {
                    let tr2 = top.row(dy + y_ov + 1);
                    for c in 0..ch.min(3) {
                        grad += (f32::from(tr[o + c]) - f32::from(tr2[o + c])).abs();
                    }
                }
                *slot = diff + 0.15 * grad;
            }
        }
    });
    let _ = cols_per;

    let mut prev_cost = vec![0.0f32; band_h];
    prev_cost.copy_from_slice(&costs[..band_h]);
    let mut curr_cost = vec![0.0f32; band_h];
    let mut backtrack = vec![0i8; w * band_h];

    let step_pen = 6.0f32;
    for x in 1..w {
        let col_off = x * band_h;
        let col_costs = &costs[col_off..col_off + band_h];
        for i in 0..band_h {
            let mut best = prev_cost[i];
            let mut dir = 0i8;
            if i > 0 {
                let c_up = prev_cost[i - 1] + step_pen;
                if c_up < best {
                    best = c_up;
                    dir = -1;
                }
            }
            if i + 1 < band_h {
                let c_dn = prev_cost[i + 1] + step_pen;
                if c_dn < best {
                    best = c_dn;
                    dir = 1;
                }
            }
            curr_cost[i] = best + col_costs[i];
            backtrack[col_off + i] = dir;
        }
        core::mem::swap(&mut prev_cost, &mut curr_cost);
    }

    // 3. Backtrack optimal seam_y[x] in overlap coordinates [y_lo..=y_hi].
    let mut best_i = 0usize;
    let mut best_val = f32::INFINITY;
    for (i, &v) in prev_cost.iter().enumerate() {
        if v < best_val {
            best_val = v;
            best_i = i;
        }
    }
    let mut seam_y = vec![0usize; w];
    let mut cur_i = best_i;
    for x in (0..w).rev() {
        seam_y[x] = y_lo + cur_i;
        if x > 0 {
            let d = backtrack[x * band_h + cur_i];
            cur_i = (cur_i as isize + d as isize).clamp(0, (band_h - 1) as isize) as usize;
        }
    }

    // 4. Composite output image in parallel across rows.
    let row_bytes = w * ch;
    let top_tail = dy * row_bytes;
    crate::parallel_rows_mut(&mut out.data[..top_tail], row_bytes, dy, dy * w, 65_536, |y0, chunk| {
        for (ly, dst) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            dst.copy_from_slice(&top.row(y0 + ly)[..row_bytes]);
        }
    });

    let bot_rem = bottom.height.saturating_sub(overlap);
    let mut gain_lut = [[0u8; 256]; 3];
    for c in 0..3 {
        let g = gains[c];
        for v in 0..256 {
            gain_lut[c][v] = (v as f32 * g).round().clamp(0.0, 255.0) as u8;
        }
    }
    if bot_rem > 0 {
        let bot_start = (dy + overlap) * row_bytes;
        let bot_end = (dy + bottom.height) * row_bytes;
        crate::parallel_rows_mut(
            &mut out.data[bot_start..bot_end],
            row_bytes,
            bot_rem,
            bot_rem * w,
            65_536,
            |y0, chunk| {
                for (ly, dst) in chunk.chunks_exact_mut(row_bytes).enumerate() {
                    let br = bottom.row(overlap + y0 + ly);
                    if gain_match {
                        for x in 0..w {
                            let o = x * ch;
                            for c in 0..ch.min(3) {
                                dst[o + c] = gain_lut[c][usize::from(br[o + c])];
                            }
                            if ch == 4 {
                                dst[o + 3] = br[o + 3];
                            }
                        }
                    } else {
                        dst.copy_from_slice(&br[..row_bytes]);
                    }
                }
            },
        );
    }

    let r = feather_radius as f32;
    let w_bot_lut: Vec<f32> = if feather_radius > 0 {
        (-(feather_radius as isize)..=(feather_radius as isize))
            .map(|d| {
                let t = (d as f32 + r) / (2.0 * r);
                0.5 * (1.0 - (core::f32::consts::PI * t).cos())
            })
            .collect()
    } else {
        Vec::new()
    };
    let ov_start = dy * row_bytes;
    let ov_end = (dy + overlap) * row_bytes;
    crate::parallel_rows_mut(
        &mut out.data[ov_start..ov_end],
        row_bytes,
        overlap,
        overlap * w,
        65_536,
        |y0, chunk| {
            for (ly, dst) in chunk.chunks_exact_mut(row_bytes).enumerate() {
                let y_ov = y0 + ly;
                let tr = top.row(dy + y_ov);
                let br = bottom.row(y_ov);
                for x in 0..w {
                    let o = x * ch;
                    let sy = seam_y[x];
                    if feather_radius == 0 {
                        if y_ov < sy {
                            dst[o..o + ch].copy_from_slice(&tr[o..o + ch]);
                        } else {
                            for c in 0..ch.min(3) {
                                dst[o + c] = gain_lut[c][usize::from(br[o + c])];
                            }
                            if ch == 4 {
                                dst[o + 3] = br[o + 3];
                            }
                        }
                    } else {
                        let delta_i = y_ov as isize - sy as isize;
                        let r_i = feather_radius as isize;
                        if delta_i <= -r_i {
                            dst[o..o + ch].copy_from_slice(&tr[o..o + ch]);
                        } else if delta_i >= r_i {
                            for c in 0..ch.min(3) {
                                dst[o + c] = gain_lut[c][usize::from(br[o + c])];
                            }
                            if ch == 4 {
                                dst[o + 3] = br[o + 3];
                            }
                        } else {
                            let w_bot = w_bot_lut[(delta_i + r_i) as usize];
                            let w_top = 1.0 - w_bot;
                            for c in 0..ch.min(3) {
                                let tv = f32::from(tr[o + c]);
                                let bv = f32::from(gain_lut[c][usize::from(br[o + c])]);
                                dst[o + c] = (tv * w_top + bv * w_bot).round().clamp(0.0, 255.0) as u8;
                            }
                            if ch == 4 {
                                dst[o + 3] = tr[o + 3];
                            }
                        }
                    }
                }
            }
        },
    );

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stitch::image::PixelFormat;

    #[test]
    fn dp_seam_avoids_bright_defect_in_overlap() {
        let w = 32;
        let h = 40;
        let dy = 20;
        let mut top = ImageBuf::new(w, h, PixelFormat::Rgb8).unwrap();
        let mut bot = ImageBuf::new(w, h, PixelFormat::Rgb8).unwrap();
        top.data.fill(100);
        bot.data.fill(100);
        for x in 0..w {
            let idx = ((dy + 10) * w + x) * 3;
            top.data[idx] = 250;
            top.data[idx + 1] = 250;
            top.data[idx + 2] = 250;
        }
        let out = stitch_vertical_dp_seam(top.as_view(), bot.as_view(), dy, 2, false, (0.75, 1.35)).unwrap();
        assert_eq!(out.width, w);
        assert_eq!(out.height, dy + h);
        let sample = out.data[((dy + 10) * w + w / 2) * 3];
        assert!(sample < 150, "expected DP seam to avoid bright artifact, got {sample}");
    }
}
