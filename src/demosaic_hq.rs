//! High-quality Bayer demosaicing algorithms: RCD (Ratio Corrected Demosaicing) and AHD (Adaptive Homogeneity-Directed).
use core::mem::size_of;
use core::slice;

use crate::bayer::{Sample, bayer_colors, reflect_cfa};

const BAND_ROWS: usize = 256;

#[inline(always)]
fn clamp_i32(v: i32, hi: i32) -> i32 {
    v.clamp(0, hi)
}

#[inline(always)]
fn clamp_f32_to_u32(v: f32, max_val: i32) -> u32 {
    (v + 0.5).clamp(0.0, max_val as f32) as u32
}

/// Fast directional green + color-difference RCD (Ratio Corrected Demosaicing) on a padded band.
fn rcd_band<T: Sample>(
    src: &[T],
    dst_band: &mut [T],
    y0: usize,
    y1: usize,
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
) {
    let pad = 4usize;
    let a = y0.saturating_sub(pad);
    let b = (y1 + pad).min(height);
    let bh = b - a;
    let n = bh * width;

    // 1. Store raw float and compute directional H/V green candidates + weights
    let mut raw = vec![0.0f32; n];
    for by in 0..bh {
        let y = a + by;
        let s_row = &src[y * width..(y + 1) * width];
        let r_row = &mut raw[by * width..(by + 1) * width];
        for x in 0..width {
            r_row[x] = s_row[x].to_u32() as f32;
        }
    }

    let mut green = raw.clone();
    for by in 0..bh {
        let y = a + by;
        let row_colors = &colors[(y % 2) * 2..][..2];
        let ym2 = reflect_cfa(by as isize - 2, bh);
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let yp2 = reflect_cfa(by as isize + 2, bh);
        let rm2 = &raw[ym2 * width..(ym2 + 1) * width];
        let rm1 = &raw[ym1 * width..(ym1 + 1) * width];
        let r0 = &raw[by * width..(by + 1) * width];
        let rp1 = &raw[yp1 * width..(yp1 + 1) * width];
        let rp2 = &raw[yp2 * width..(yp2 + 1) * width];
        let g_row = &mut green[by * width..(by + 1) * width];

        for x in 0..width {
            if row_colors[x % 2] == 1 {
                continue;
            }
            let xm2 = reflect_cfa(x as isize - 2, width);
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);
            let xp2 = reflect_cfa(x as isize + 2, width);

            let c = r0[x];
            let l = r0[xm1];
            let r = r0[xp1];
            let ll = r0[xm2];
            let rr = r0[xp2];
            let u = rm1[x];
            let d = rp1[x];
            let uu = rm2[x];
            let dd = rp2[x];

            let h_grad = (l - r).abs() + (2.0 * c - ll - rr).abs() + 1e-3;
            let v_grad = (u - d).abs() + (2.0 * c - uu - dd).abs() + 1e-3;

            let g_h = 0.5 * (l + r) + 0.25 * (2.0 * c - ll - rr);
            let g_v = 0.5 * (u + d) + 0.25 * (2.0 * c - uu - dd);

            let hw = v_grad * v_grad;
            let vw = h_grad * h_grad;
            let g_est = (hw * g_h + vw * g_v) / (hw + vw);
            g_row[x] = g_est.clamp(0.0, max_val as f32);
        }
    }

    // 2. Output RGB: interpolate R-G and B-G using diagonal & cardinal gradients
    let mut r_out = vec![0.0f32; n];
    let mut b_out = vec![0.0f32; n];

    // Pass 2a: R and B at known sites + opposite chroma at R/B sites (diagonal directional)
    for by in 0..bh {
        let y = a + by;
        let row_colors = &colors[(y % 2) * 2..][..2];
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let r0 = &raw[by * width..(by + 1) * width];
        let gm1 = &green[ym1 * width..(ym1 + 1) * width];
        let g0 = &green[by * width..(by + 1) * width];
        let gp1 = &green[yp1 * width..(yp1 + 1) * width];
        let rm1 = &raw[ym1 * width..(ym1 + 1) * width];
        let rp1 = &raw[yp1 * width..(yp1 + 1) * width];

        for x in 0..width {
            let color = row_colors[x % 2];
            let idx = by * width + x;
            if color == 1 {
                continue;
            }
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);

            let d_nw = rm1[xm1] - gm1[xm1];
            let d_ne = rm1[xp1] - gm1[xp1];
            let d_sw = rp1[xm1] - gp1[xm1];
            let d_se = rp1[xp1] - gp1[xp1];

            let g_nwse = (rm1[xm1] - rp1[xp1]).abs() + (d_nw - d_se).abs() + 1e-3;
            let g_nesw = (rm1[xp1] - rp1[xm1]).abs() + (d_ne - d_sw).abs() + 1e-3;

            let w_nwse = g_nesw * g_nesw;
            let w_nesw = g_nwse * g_nwse;
            let opp_diff = (w_nwse * 0.5 * (d_nw + d_se) + w_nesw * 0.5 * (d_ne + d_sw)) / (w_nwse + w_nesw);
            let opp = (g0[x] + opp_diff).clamp(0.0, max_val as f32);

            if color == 0 {
                r_out[idx] = r0[x];
                b_out[idx] = opp;
            } else {
                b_out[idx] = r0[x];
                r_out[idx] = opp;
            }
        }
    }

    // Pass 2b: R and B at G sites using cardinal color-difference gradients
    let stride = width * 3;
    for (local_y, y) in (y0..y1).enumerate() {
        let by = y - a;
        let row_colors = &colors[(y % 2) * 2..][..2];
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let g0 = &green[by * width..(by + 1) * width];
        let gm1 = &green[ym1 * width..(ym1 + 1) * width];
        let gp1 = &green[yp1 * width..(yp1 + 1) * width];
        let out_row = &mut dst_band[local_y * stride..(local_y + 1) * stride];

        for x in 0..width {
            let color = row_colors[x % 2];
            let idx = by * width + x;
            let (rv, gv, bv) = if color == 1 {
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let g_c = g0[x];

                let dr_l = r_out[by * width + xm1] - g0[xm1];
                let dr_r = r_out[by * width + xp1] - g0[xp1];
                let dr_u = r_out[ym1 * width + x] - gm1[x];
                let dr_d = r_out[yp1 * width + x] - gp1[x];

                let db_l = b_out[by * width + xm1] - g0[xm1];
                let db_r = b_out[by * width + xp1] - g0[xp1];
                let db_u = b_out[ym1 * width + x] - gm1[x];
                let db_d = b_out[yp1 * width + x] - gp1[x];

                let h_w = (g0[xm1] - g0[xp1]).abs() + (dr_l - dr_r).abs() + (db_l - db_r).abs() + 1e-3;
                let v_w = (gm1[x] - gp1[x]).abs() + (dr_u - dr_d).abs() + (db_u - db_d).abs() + 1e-3;
                let wh = v_w * v_w;
                let wv = h_w * h_w;

                let r_est = g_c + (wh * 0.5 * (dr_l + dr_r) + wv * 0.5 * (dr_u + dr_d)) / (wh + wv);
                let b_est = g_c + (wh * 0.5 * (db_l + db_r) + wv * 0.5 * (db_u + db_d)) / (wh + wv);
                (
                    clamp_f32_to_u32(r_est, max_val),
                    clamp_f32_to_u32(g_c, max_val),
                    clamp_f32_to_u32(b_est, max_val),
                )
            } else {
                (
                    clamp_f32_to_u32(r_out[idx], max_val),
                    clamp_f32_to_u32(g0[x], max_val),
                    clamp_f32_to_u32(b_out[idx], max_val),
                )
            };
            let o = x * 3;
            out_row[o] = T::from_u32(rv);
            out_row[o + 1] = T::from_u32(gv);
            out_row[o + 2] = T::from_u32(bv);
        }
    }
}

/// Adaptive Homogeneity-Directed (AHD) demosaicing on a padded band.
fn ahd_band<T: Sample>(
    src: &[T],
    dst_band: &mut [T],
    y0: usize,
    y1: usize,
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
) {
    let pad = 4usize;
    let a = y0.saturating_sub(pad);
    let b = (y1 + pad).min(height);
    let bh = b - a;
    let n = bh * width;

    let mut raw = vec![0.0f32; n];
    for by in 0..bh {
        let y = a + by;
        let s_row = &src[y * width..(y + 1) * width];
        let r_row = &mut raw[by * width..(by + 1) * width];
        for x in 0..width {
            r_row[x] = s_row[x].to_u32() as f32;
        }
    }

    // 1. Directional H and V green planes (Hamilton-Adams)
    let mut gh = raw.clone();
    let mut gv = raw.clone();
    for by in 0..bh {
        let y = a + by;
        let row_colors = &colors[(y % 2) * 2..][..2];
        let ym2 = reflect_cfa(by as isize - 2, bh);
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let yp2 = reflect_cfa(by as isize + 2, bh);
        let rm2 = &raw[ym2 * width..(ym2 + 1) * width];
        let rm1 = &raw[ym1 * width..(ym1 + 1) * width];
        let r0 = &raw[by * width..(by + 1) * width];
        let rp1 = &raw[yp1 * width..(yp1 + 1) * width];
        let rp2 = &raw[yp2 * width..(yp2 + 1) * width];
        for x in 0..width {
            if row_colors[x % 2] == 1 {
                continue;
            }
            let xm2 = reflect_cfa(x as isize - 2, width);
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);
            let xp2 = reflect_cfa(x as isize + 2, width);
            let c = r0[x];
            gh[by * width + x] = (0.5 * (r0[xm1] + r0[xp1]) + 0.25 * (2.0 * c - r0[xm2] - r0[xp2])).clamp(0.0, max_val as f32);
            gv[by * width + x] = (0.5 * (rm1[x] + rp1[x]) + 0.25 * (2.0 * c - rm2[x] - rp2[x])).clamp(0.0, max_val as f32);
        }
    }

    // 2. Interpolate R and B for both H and V hypotheses
    let interp_rb = |g_plane: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut r_pl = vec![0.0f32; n];
        let mut b_pl = vec![0.0f32; n];
        // R/B at opposite R/B sites (diagonal average of color difference)
        for by in 0..bh {
            let y = a + by;
            let row_colors = &colors[(y % 2) * 2..][..2];
            let ym1 = reflect_cfa(by as isize - 1, bh);
            let yp1 = reflect_cfa(by as isize + 1, bh);
            for x in 0..width {
                let color = row_colors[x % 2];
                let idx = by * width + x;
                if color == 1 {
                    continue;
                }
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let opp_d = 0.25
                    * ((raw[ym1 * width + xm1] - g_plane[ym1 * width + xm1])
                        + (raw[ym1 * width + xp1] - g_plane[ym1 * width + xp1])
                        + (raw[yp1 * width + xm1] - g_plane[yp1 * width + xm1])
                        + (raw[yp1 * width + xp1] - g_plane[yp1 * width + xp1]));
                let opp = (g_plane[idx] + opp_d).clamp(0.0, max_val as f32);
                if color == 0 {
                    r_pl[idx] = raw[idx];
                    b_pl[idx] = opp;
                } else {
                    b_pl[idx] = raw[idx];
                    r_pl[idx] = opp;
                }
            }
        }
        // R/B at G sites
        for by in 0..bh {
            let y = a + by;
            let row_colors = &colors[(y % 2) * 2..][..2];
            let ym1 = reflect_cfa(by as isize - 1, bh);
            let yp1 = reflect_cfa(by as isize + 1, bh);
            let red_row = row_colors.contains(&0);
            for x in 0..width {
                if row_colors[x % 2] != 1 {
                    continue;
                }
                let idx = by * width + x;
                let xm1 = reflect_cfa(x as isize - 1, width);
                let xp1 = reflect_cfa(x as isize + 1, width);
                let g_c = g_plane[idx];
                let h_r = 0.5 * ((r_pl[by * width + xm1] - g_plane[by * width + xm1]) + (r_pl[by * width + xp1] - g_plane[by * width + xp1]));
                let v_r = 0.5 * ((r_pl[ym1 * width + x] - g_plane[ym1 * width + x]) + (r_pl[yp1 * width + x] - g_plane[yp1 * width + x]));
                let h_b = 0.5 * ((b_pl[by * width + xm1] - g_plane[by * width + xm1]) + (b_pl[by * width + xp1] - g_plane[by * width + xp1]));
                let v_b = 0.5 * ((b_pl[ym1 * width + x] - g_plane[ym1 * width + x]) + (b_pl[yp1 * width + x] - g_plane[yp1 * width + x]));
                if red_row {
                    r_pl[idx] = (g_c + h_r).clamp(0.0, max_val as f32);
                    b_pl[idx] = (g_c + v_b).clamp(0.0, max_val as f32);
                } else {
                    r_pl[idx] = (g_c + v_r).clamp(0.0, max_val as f32);
                    b_pl[idx] = (g_c + h_b).clamp(0.0, max_val as f32);
                }
            }
        }
        (r_pl, b_pl)
    };

    let (rh, bh_pl) = interp_rb(&gh);
    let (rv, bv_pl) = interp_rb(&gv);

    // 3. Perceptual Y, Cb, Cr for H and V homogeneity comparison
    let mut yh = vec![0.0f32; n];
    let mut cbh = vec![0.0f32; n];
    let mut crh = vec![0.0f32; n];
    let mut yv = vec![0.0f32; n];
    let mut cbv = vec![0.0f32; n];
    let mut crv = vec![0.0f32; n];
    for i in 0..n {
        let yy_h = 0.299 * rh[i] + 0.587 * gh[i] + 0.114 * bh_pl[i];
        yh[i] = yy_h;
        crh[i] = rh[i] - yy_h;
        cbh[i] = bh_pl[i] - yy_h;

        let yy_v = 0.299 * rv[i] + 0.587 * gv[i] + 0.114 * bv_pl[i];
        yv[i] = yy_v;
        crv[i] = rv[i] - yy_v;
        cbv[i] = bv_pl[i] - yy_v;
    }

    // 4. Local homogeneity voting in 3x3 window
    let stride = width * 3;
    for (local_y, y) in (y0..y1).enumerate() {
        let by = y - a;
        let ym1 = reflect_cfa(by as isize - 1, bh);
        let yp1 = reflect_cfa(by as isize + 1, bh);
        let out_row = &mut dst_band[local_y * stride..(local_y + 1) * stride];

        for x in 0..width {
            let xm1 = reflect_cfa(x as isize - 1, width);
            let xp1 = reflect_cfa(x as isize + 1, width);
            let c = by * width + x;

            let nbs = [
                ym1 * width + xm1, ym1 * width + x, ym1 * width + xp1,
                by * width + xm1,                    by * width + xp1,
                yp1 * width + xm1, yp1 * width + x, yp1 * width + xp1,
            ];

            let mut max_lh = 0.0f32;
            let mut max_ch = 0.0f32;
            let mut max_lv = 0.0f32;
            let mut max_cv = 0.0f32;
            for &nb in &nbs {
                max_lh = max_lh.max((yh[c] - yh[nb]).abs());
                max_ch = max_ch.max((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs());
                max_lv = max_lv.max((yv[c] - yv[nb]).abs());
                max_cv = max_cv.max((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs());
            }
            let eps_l = max_lh.min(max_lv) + 1e-3;
            let eps_c = max_ch.min(max_cv) + 1e-3;

            let mut score_h = 0i32;
            let mut score_v = 0i32;
            for &nb in &nbs {
                if (yh[c] - yh[nb]).abs() <= eps_l && ((crh[c] - crh[nb]).abs() + (cbh[c] - cbh[nb]).abs()) <= eps_c {
                    score_h += 1;
                }
                if (yv[c] - yv[nb]).abs() <= eps_l && ((crv[c] - crv[nb]).abs() + (cbv[c] - cbv[nb]).abs()) <= eps_c {
                    score_v += 1;
                }
            }

            let (rf, gf, bf) = if score_h > score_v {
                (rh[c], gh[c], bh_pl[c])
            } else if score_v > score_h {
                (rv[c], gv[c], bv_pl[c])
            } else {
                (0.5 * (rh[c] + rv[c]), 0.5 * (gh[c] + gv[c]), 0.5 * (bh_pl[c] + bv_pl[c]))
            };

            let o = x * 3;
            out_row[o] = T::from_u32(clamp_i32((rf + 0.5) as i32, max_val) as u32);
            out_row[o + 1] = T::from_u32(clamp_i32((gf + 0.5) as i32, max_val) as u32);
            out_row[o + 2] = T::from_u32(clamp_i32((bf + 0.5) as i32, max_val) as u32);
        }
    }
}

fn run_banded<T: Sample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
    mode: usize,
) {
    let stride = width * 3;
    let pixels = width * height;
    let band_fn = if mode == 0 { rcd_band::<T> } else { ahd_band::<T> };
    #[cfg(not(target_os = "android"))]
    {
        if height >= 128 && pixels >= 131_072 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(height);
            if threads > 1 {
                let rows_per = height.div_ceil(threads).max(BAND_ROWS.min(height));
                let band_elems = rows_per * stride;
                std::thread::scope(|scope| {
                    for (b_idx, chunk) in dst.chunks_mut(band_elems).enumerate() {
                        let y0 = b_idx * rows_per;
                        let y1 = (y0 + chunk.len() / stride).min(height);
                        scope.spawn(move || band_fn(src, chunk, y0, y1, width, height, colors, max_val));
                    }
                });
                return;
            }
        }
    }
    band_fn(src, dst, 0, height, width, height, colors, max_val);
}

fn demosaic_hq_abi(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
    mode: usize,
) -> i32 {
    let Some(colors) = bayer_colors(pattern) else {
        return -1;
    };
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    if pixels == 0 || src.is_null() || dst.is_null() {
        return -1;
    }
    unsafe {
        match sample_bytes {
            1 if samples <= isize::MAX as usize => {
                run_banded(
                    slice::from_raw_parts(src, pixels),
                    slice::from_raw_parts_mut(dst, samples),
                    width,
                    height,
                    colors,
                    255,
                    mode,
                );
                0
            }
            2 if samples <= isize::MAX as usize / size_of::<u16>()
                && src.cast::<u16>().is_aligned()
                && dst.cast::<u16>().is_aligned() =>
            {
                run_banded(
                    slice::from_raw_parts(src.cast::<u16>(), pixels),
                    slice::from_raw_parts_mut(dst.cast::<u16>(), samples),
                    width,
                    height,
                    colors,
                    65535,
                    mode,
                );
                0
            }
            _ => -1,
        }
    }
}

/// Demosaic Bayer8 or Bayer16 with Ratio Corrected Demosaicing (RCD).
///
/// # Safety
/// `src` must be valid for `width * height` samples and `dst` for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_rcd_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    demosaic_hq_abi(src, dst, width, height, pattern, sample_bytes, 0)
}

/// Demosaic Bayer8 or Bayer16 with Adaptive Homogeneity-Directed (AHD) interpolation.
///
/// # Safety
/// `src` must be valid for `width * height` samples and `dst` for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_ahd_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    demosaic_hq_abi(src, dst, width, height, pattern, sample_bytes, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcd_and_ahd_preserve_uniform_colors_u8_u16() {
        let w = 16usize;
        let h = 16usize;
        for pat in 0..4usize {
            let colors = bayer_colors(pat).unwrap();
            let mut bayer8 = vec![0u8; w * h];
            let mut bayer16 = vec![0u16; w * h];
            let vals = [180u16, 110u16, 55u16];
            let vals16 = [18000u16, 11000u16, 5500u16];
            for y in 0..h {
                for x in 0..w {
                    let c = colors[(y % 2) * 2 + (x % 2)];
                    bayer8[y * w + x] = vals[c] as u8;
                    bayer16[y * w + x] = vals16[c];
                }
            }
            for func in [mars_isp_demosaic_rcd_v1, mars_isp_demosaic_ahd_v1] {
                let mut rgb8 = vec![0u8; w * h * 3];
                let mut rgb16 = vec![0u16; w * h * 3];
                unsafe {
                    assert_eq!(func(bayer8.as_ptr(), rgb8.as_mut_ptr(), w, h, pat, 1), 0);
                    assert_eq!(func(bayer16.as_ptr().cast::<u8>(), rgb16.as_mut_ptr().cast::<u8>(), w, h, pat, 2), 0);
                }
                for px in rgb8.chunks_exact(3) {
                    assert_eq!(px, [180, 110, 55]);
                }
                for px in rgb16.chunks_exact(3) {
                    assert_eq!(px, [18000, 11000, 5500]);
                }
            }
        }
    }
}
