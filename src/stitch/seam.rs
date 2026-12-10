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

    // 2. Build per-pixel seam cost map: color difference + mild vertical gradient penalty.
    let margin = feather_radius.min(overlap / 4);
    let y_lo = margin;
    let y_hi = overlap.saturating_sub(1 + margin).max(y_lo);
    let band_h = y_hi - y_lo + 1;

    let mut prev_cost = vec![0.0f32; band_h];
    let mut curr_cost = vec![0.0f32; band_h];
    let mut backtrack = vec![0i8; w * band_h];

    let pixel_cost = |y_ov: usize, x: usize| -> f32 {
        let tr = top.row(dy + y_ov);
        let br = bottom.row(y_ov);
        let o = x * ch;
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
        diff + 0.15 * grad
    };

    for i in 0..band_h {
        prev_cost[i] = pixel_cost(y_lo + i, 0);
    }

    let step_pen = 6.0f32;
    for x in 1..w {
        let col_off = x * band_h;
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
            curr_cost[i] = best + pixel_cost(y_lo + i, x);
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

    // 4. Composite output image.
    let row_bytes = w * ch;
    for y in 0..dy {
        let dst = &mut out.data[y * row_bytes..(y + 1) * row_bytes];
        dst.copy_from_slice(&top.row(y)[..row_bytes]);
    }
    for y in overlap..bottom.height {
        let dst = &mut out.data[(dy + y) * row_bytes..(dy + y + 1) * row_bytes];
        let br = bottom.row(y);
        if gain_match {
            for x in 0..w {
                let o = x * ch;
                for c in 0..ch.min(3) {
                    dst[o + c] = (f32::from(br[o + c]) * gains[c]).round().clamp(0.0, 255.0) as u8;
                }
                if ch == 4 {
                    dst[o + 3] = br[o + 3];
                }
            }
        } else {
            dst.copy_from_slice(&br[..row_bytes]);
        }
    }

    let r = feather_radius as f32;
    for y_ov in 0..overlap {
        let dst = &mut out.data[(dy + y_ov) * row_bytes..(dy + y_ov + 1) * row_bytes];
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
                        dst[o + c] = (f32::from(br[o + c]) * gains[c]).round().clamp(0.0, 255.0) as u8;
                    }
                    if ch == 4 {
                        dst[o + 3] = br[o + 3];
                    }
                }
            } else {
                let delta = y_ov as f32 - sy as f32;
                if delta <= -r {
                    dst[o..o + ch].copy_from_slice(&tr[o..o + ch]);
                } else if delta >= r {
                    for c in 0..ch.min(3) {
                        dst[o + c] = (f32::from(br[o + c]) * gains[c]).round().clamp(0.0, 255.0) as u8;
                    }
                    if ch == 4 {
                        dst[o + 3] = br[o + 3];
                    }
                } else {
                    let t = (delta + r) / (2.0 * r);
                    let w_bot = 0.5 * (1.0 - (core::f32::consts::PI * t).cos());
                    let w_top = 1.0 - w_bot;
                    for c in 0..ch.min(3) {
                        let tv = f32::from(tr[o + c]);
                        let bv = (f32::from(br[o + c]) * gains[c]).clamp(0.0, 255.0);
                        dst[o + c] = (tv * w_top + bv * w_bot).round().clamp(0.0, 255.0) as u8;
                    }
                    if ch == 4 {
                        dst[o + 3] = tr[o + 3];
                    }
                }
            }
        }
    }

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
