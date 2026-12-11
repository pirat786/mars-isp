use core::{mem::size_of, slice};
use super::clamp_idx;

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn apply_chroma_u8_avx2(
    src_row: &[u8],
    dst_row: &mut [u8],
    cr_row: &[f32],
    cb_row: &[f32],
) -> usize {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let top = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let kr = _mm256_set1_ps(0.299);
    let kg = _mm256_set1_ps(0.587);
    let kb = _mm256_set1_ps(0.114);
    let k_cr_r = _mm256_set1_ps(1.403);
    let k_cr_g = _mm256_set1_ps(-0.714);
    let k_cb_g = _mm256_set1_ps(-0.344);
    let k_cb_b = _mm256_set1_ps(1.773);

    let width = cr_row.len();
    let mut x = 0usize;
    let r_mask = _mm256_setr_epi8(
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
    );
    let g_mask = _mm256_setr_epi8(
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
    );
    let b_mask = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
    );
    let pack_r = _mm256_setr_epi8(
        0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1, -1,
        0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1, -1,
    );
    let pack_g = _mm256_setr_epi8(
        -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1,
        -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1, -1,
    );
    let pack_b = _mm256_setr_epi8(
        -1, -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1,
        -1, -1, 0, -1, -1, 4, -1, -1, 8, -1, -1, 12, -1, -1, -1, -1,
    );
    while x + 10 <= width {
        unsafe {
            let sp = src_row.as_ptr().add(x * 3);
            let v0 = _mm_loadu_si128(sp.cast());
            let v1 = _mm_loadu_si128(sp.add(12).cast());
            let v = _mm256_set_m128i(v1, v0);
            let r = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, r_mask));
            let g = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, g_mask));
            let b = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(v, b_mask));

            let yv = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(kr, r), _mm256_mul_ps(kg, g)), _mm256_mul_ps(kb, b));
            let cr = _mm256_loadu_ps(cr_row.as_ptr().add(x));
            let cb = _mm256_loadu_ps(cb_row.as_ptr().add(x));

            let r_out = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(yv, _mm256_mul_ps(k_cr_r, cr)), zero), top);
            let g_out = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(yv, _mm256_add_ps(_mm256_mul_ps(k_cr_g, cr), _mm256_mul_ps(k_cb_g, cb))), zero), top);
            let b_out = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(yv, _mm256_mul_ps(k_cb_b, cb)), zero), top);

            let ri = _mm256_cvttps_epi32(_mm256_add_ps(r_out, half));
            let gi = _mm256_cvttps_epi32(_mm256_add_ps(g_out, half));
            let bi = _mm256_cvttps_epi32(_mm256_add_ps(b_out, half));
            let packed = _mm256_or_si256(
                _mm256_or_si256(_mm256_shuffle_epi8(ri, pack_r), _mm256_shuffle_epi8(gi, pack_g)),
                _mm256_shuffle_epi8(bi, pack_b),
            );
            let dp = dst_row.as_mut_ptr().add(x * 3);
            _mm_storeu_si128(dp.cast(), _mm256_castsi256_si128(packed));
            _mm_storeu_si128(dp.add(12).cast(), _mm256_extracti128_si256(packed, 1));
        }
        x += 8;
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_chroma_u8_neon(
    src_row: &[u8],
    dst_row: &mut [u8],
    cr_row: &[f32],
    cb_row: &[f32],
) -> usize {
    use core::arch::aarch64::*;
    let zero = unsafe { vdupq_n_f32(0.0) };
    let top = unsafe { vdupq_n_f32(255.0) };
    let half = unsafe { vdupq_n_f32(0.5) };
    let kr = unsafe { vdupq_n_f32(0.299) };
    let kg = unsafe { vdupq_n_f32(0.587) };
    let kb = unsafe { vdupq_n_f32(0.114) };
    let k_cr_r = unsafe { vdupq_n_f32(1.403) };
    let k_cr_g = unsafe { vdupq_n_f32(-0.714) };
    let k_cb_g = unsafe { vdupq_n_f32(-0.344) };
    let k_cb_b = unsafe { vdupq_n_f32(1.773) };

    let width = cr_row.len();
    let mut x = 0usize;
    while x + 8 <= width {
        unsafe {
            let px = vld3_u8(src_row.as_ptr().add(x * 3));
            let r16 = vmovl_u8(px.0);
            let g16 = vmovl_u8(px.1);
            let b16 = vmovl_u8(px.2);

            let r_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16)));
            let g_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16)));
            let b_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16)));
            let y_lo = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r_lo), kg, g_lo), kb, b_lo);
            let cr_lo = vld1q_f32(cr_row.as_ptr().add(x));
            let cb_lo = vld1q_f32(cb_row.as_ptr().add(x));
            let ro_lo = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_lo, k_cr_r, cr_lo), zero), top), half));
            let go_lo = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(vfmaq_f32(y_lo, k_cr_g, cr_lo), k_cb_g, cb_lo), zero), top), half));
            let bo_lo = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_lo, k_cb_b, cb_lo), zero), top), half));

            let r_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16)));
            let g_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
            let b_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16)));
            let y_hi = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, r_hi), kg, g_hi), kb, b_hi);
            let cr_hi = vld1q_f32(cr_row.as_ptr().add(x + 4));
            let cb_hi = vld1q_f32(cb_row.as_ptr().add(x + 4));
            let ro_hi = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_hi, k_cr_r, cr_hi), zero), top), half));
            let go_hi = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(vfmaq_f32(y_hi, k_cr_g, cr_hi), k_cb_g, cb_hi), zero), top), half));
            let bo_hi = vcvtq_u32_f32(vaddq_f32(vminq_f32(vmaxq_f32(vfmaq_f32(y_hi, k_cb_b, cb_hi), zero), top), half));

            let out_rgb = uint8x8x3_t(
                vqmovn_u16(vcombine_u16(vqmovn_u32(ro_lo), vqmovn_u32(ro_hi))),
                vqmovn_u16(vcombine_u16(vqmovn_u32(go_lo), vqmovn_u32(go_hi))),
                vqmovn_u16(vcombine_u16(vqmovn_u32(bo_lo), vqmovn_u32(bo_hi))),
            );
            vst3_u8(dst_row.as_mut_ptr().add(x * 3), out_rgb);
        }
        x += 8;
    }
    x
}

trait ChromaSample: Copy + Send + Sync {
    fn to_u32(self) -> u32;
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
    fn apply_chroma_row_simd(
        _src_row: &[Self],
        _dst_row: &mut [Self],
        _cr_row: &[f32],
        _cb_row: &[f32],
        _use_avx2: bool,
    ) -> usize {
        0
    }
}

impl ChromaSample for u8 {
    #[inline(always)]
    fn to_u32(self) -> u32 { self as u32 }
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5) as u8 }
    #[inline(always)]
    fn apply_chroma_row_simd(
        src_row: &[Self],
        dst_row: &mut [Self],
        cr_row: &[f32],
        cb_row: &[f32],
        use_avx2: bool,
    ) -> usize {
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_avx2 && cr_row.len() >= 8 {
            return unsafe { apply_chroma_u8_avx2(src_row, dst_row, cr_row, cb_row) };
        }
        #[cfg(target_arch = "aarch64")]
        if cr_row.len() >= 8 {
            return unsafe { apply_chroma_u8_neon(src_row, dst_row, cr_row, cb_row) };
        }
        let _ = (src_row, dst_row, cr_row, cb_row, use_avx2);
        0
    }
}

impl ChromaSample for u16 {
    #[inline(always)]
    fn to_u32(self) -> u32 { self as u32 }
    #[inline(always)]
    fn to_f32(self) -> f32 { self as f32 }
    #[inline(always)]
    fn from_f32(v: f32) -> Self { (v + 0.5) as u16 }
}

use crate::median9_f32;

fn median_and_blur_plane(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut med = vec![0.0f32; n];
    crate::parallel_rows_mut(&mut med, w, h, n, 16_384, |y0, chunk| {
        for (dy, out_m) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let ym = clamp_idx(y as isize - 1, h);
            let yp = clamp_idx(y as isize + 1, h);
            let r_m = &src[ym * w..(ym + 1) * w];
            let r_0 = &src[y * w..(y + 1) * w];
            let r_p = &src[yp * w..(yp + 1) * w];
            if w > 2 {
                out_m[0] = median9_f32([
                    r_m[0], r_m[0], r_m[1],
                    r_0[0], r_0[0], r_0[1],
                    r_p[0], r_p[0], r_p[1],
                ]);
                for x in 1..w - 1 {
                    out_m[x] = median9_f32([
                        r_m[x - 1], r_m[x], r_m[x + 1],
                        r_0[x - 1], r_0[x], r_0[x + 1],
                        r_p[x - 1], r_p[x], r_p[x + 1],
                    ]);
                }
                let lx = w - 1;
                out_m[lx] = median9_f32([
                    r_m[lx - 1], r_m[lx], r_m[lx],
                    r_0[lx - 1], r_0[lx], r_0[lx],
                    r_p[lx - 1], r_p[lx], r_p[lx],
                ]);
            } else {
                for x in 0..w {
                    let xm = clamp_idx(x as isize - 1, w);
                    let xp = clamp_idx(x as isize + 1, w);
                    out_m[x] = median9_f32([
                        r_m[xm], r_m[x], r_m[xp],
                        r_0[xm], r_0[x], r_0[xp],
                        r_p[xm], r_p[x], r_p[xp],
                    ]);
                }
            }
        }
    });
    // Separable Gaussian sigma=1.0 (radius 3)
    const GK: [f32; 7] = [0.004433, 0.054006, 0.242036, 0.399050, 0.242036, 0.054006, 0.004433];
    let mut tmp = vec![0.0f32; n];
    crate::parallel_rows_mut(&mut tmp, w, h, n, 16_384, |y0, chunk| {
        for (dy, t_row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let m_row = &med[y * w..(y + 1) * w];
            if w > 6 {
                for x in 0..3 {
                    let mut acc = 0.0f32;
                    for (ki, &kw) in GK.iter().enumerate() {
                        acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                    }
                    t_row[x] = acc;
                }
                for x in 3..w - 3 {
                    t_row[x] = m_row[x - 3] * GK[0]
                        + m_row[x - 2] * GK[1]
                        + m_row[x - 1] * GK[2]
                        + m_row[x] * GK[3]
                        + m_row[x + 1] * GK[4]
                        + m_row[x + 2] * GK[5]
                        + m_row[x + 3] * GK[6];
                }
                for x in w - 3..w {
                    let mut acc = 0.0f32;
                    for (ki, &kw) in GK.iter().enumerate() {
                        acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                    }
                    t_row[x] = acc;
                }
            } else {
                for x in 0..w {
                    let mut acc = 0.0f32;
                    for (ki, &kw) in GK.iter().enumerate() {
                        acc += m_row[clamp_idx(x as isize + ki as isize - 3, w)] * kw;
                    }
                    t_row[x] = acc;
                }
            }
        }
    });
    // Reuse `med` as output buffer to avoid a 3rd full-plane allocation
    crate::parallel_rows_mut(&mut med, w, h, n, 16_384, |y0, chunk| {
        for (dy, o_row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let ym3 = clamp_idx(y as isize - 3, h);
            let ym2 = clamp_idx(y as isize - 2, h);
            let ym1 = clamp_idx(y as isize - 1, h);
            let yp1 = clamp_idx(y as isize + 1, h);
            let yp2 = clamp_idx(y as isize + 2, h);
            let yp3 = clamp_idx(y as isize + 3, h);
            let r_m3 = &tmp[ym3 * w..(ym3 + 1) * w];
            let r_m2 = &tmp[ym2 * w..(ym2 + 1) * w];
            let r_m1 = &tmp[ym1 * w..(ym1 + 1) * w];
            let r_0 = &tmp[y * w..(y + 1) * w];
            let r_p1 = &tmp[yp1 * w..(yp1 + 1) * w];
            let r_p2 = &tmp[yp2 * w..(yp2 + 1) * w];
            let r_p3 = &tmp[yp3 * w..(yp3 + 1) * w];
            for x in 0..w {
                o_row[x] = r_m3[x] * GK[0]
                    + r_m2[x] * GK[1]
                    + r_m1[x] * GK[2]
                    + r_0[x] * GK[3]
                    + r_p1[x] * GK[4]
                    + r_p2[x] * GK[5]
                    + r_p3[x] * GK[6];
            }
        }
    });
    med
}

/// Configurable parameters for `mars_isp_denoise_chroma_v3`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ChromaDenoiseConfig {
    pub gray_floor: i32,
    pub gray_y_lo: f32,
    pub gray_y_span: f32,
}

impl Default for ChromaDenoiseConfig {
    fn default() -> Self {
        Self {
            gray_floor: 1,
            gray_y_lo: 12.0,
            gray_y_span: 36.0,
        }
    }
}

impl ChromaDenoiseConfig {
    fn sanitize(self) -> Self {
        let d = Self::default();
        let gray_y_lo = if self.gray_y_lo.is_finite() && self.gray_y_lo >= 0.0 {
            self.gray_y_lo
        } else {
            d.gray_y_lo
        };
        let gray_y_span = if self.gray_y_span.is_finite() && self.gray_y_span > 0.0 {
            self.gray_y_span
        } else {
            d.gray_y_span
        };
        Self {
            gray_floor: self.gray_floor,
            gray_y_lo,
            gray_y_span,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn denoise_chroma_impl<T: ChromaSample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    strength: usize,
    k_scale: f32,
    mid: f32,
    top: f32,
    cfg: ChromaDenoiseConfig,
) {
    let scale = strength.max(1);
    let sw = (width / scale).max(1);
    let sh = (height / scale).max(1);
    let sn = sw * sh;
    let mut sy_buf = vec![0.0f32; sn];
    let mut scr_buf = vec![0.0f32; sn];
    let mut scb_buf = vec![0.0f32; sn];

    let step_y = height as f32 / sh as f32;
    let step_x = width as f32 / sw as f32;
    let mut x_bounds = Vec::with_capacity(sw);
    for ox in 0..sw {
        let x0 = ((ox as f32) * step_x) as usize;
        let x1 = (((ox + 1) as f32) * step_x).ceil() as usize;
        x_bounds.push((x0, x1.clamp(x0 + 1, width)));
    }

    let fast_4x4 = width == sw * 4 && height == sh * 4;
    let downsample_chunk = |oy_start: usize, sy_c: &mut [f32], scr_c: &mut [f32], scb_c: &mut [f32]| {
        let rows_in_chunk = sy_c.len() / sw;
        let mut row_r = vec![0u32; sw];
        let mut row_g = vec![0u32; sw];
        let mut row_b = vec![0u32; sw];
        for dy in 0..rows_in_chunk {
            let oy = oy_start + dy;
            row_r.fill(0);
            row_g.fill(0);
            row_b.fill(0);
            if fast_4x4 {
                let y0 = oy * 4;
                for y in y0..y0 + 4 {
                    let row = &src[y * width * 3..(y + 1) * width * 3];
                    for (ox, grp) in row.chunks_exact(12).enumerate() {
                        row_r[ox] += grp[0].to_u32() + grp[3].to_u32() + grp[6].to_u32() + grp[9].to_u32();
                        row_g[ox] += grp[1].to_u32() + grp[4].to_u32() + grp[7].to_u32() + grp[10].to_u32();
                        row_b[ox] += grp[2].to_u32() + grp[5].to_u32() + grp[8].to_u32() + grp[11].to_u32();
                    }
                }
                let base = dy * sw;
                let inv_16 = 1.0f32 / 16.0f32;
                for ox in 0..sw {
                    let r = row_r[ox] as f32 * inv_16;
                    let g = row_g[ox] as f32 * inv_16;
                    let b = row_b[ox] as f32 * inv_16;
                    let y_val = 0.299 * r + 0.587 * g + 0.114 * b;
                    sy_c[base + ox] = y_val;
                    scr_c[base + ox] = (r - y_val) * 0.713 + mid;
                    scb_c[base + ox] = (b - y_val) * 0.564 + mid;
                }
            } else {
                let y0 = ((oy as f32) * step_y) as usize;
                let y1 = (((oy + 1) as f32) * step_y).ceil() as usize;
                let y1 = y1.clamp(y0 + 1, height);
                let y_cnt = (y1 - y0) as u32;
                for y in y0..y1 {
                    let row = &src[y * width * 3..(y + 1) * width * 3];
                    for (ox, &(x0, x1)) in x_bounds.iter().enumerate() {
                        let mut sr = 0u32;
                        let mut sg = 0u32;
                        let mut sb = 0u32;
                        for px in row[x0 * 3..x1 * 3].chunks_exact(3) {
                            sr += px[0].to_u32();
                            sg += px[1].to_u32();
                            sb += px[2].to_u32();
                        }
                        row_r[ox] += sr;
                        row_g[ox] += sg;
                        row_b[ox] += sb;
                    }
                }
                let base = dy * sw;
                for (ox, &(x0, x1)) in x_bounds.iter().enumerate() {
                    let inv_cnt = 1.0 / (y_cnt * (x1 - x0) as u32) as f32;
                    let r = row_r[ox] as f32 * inv_cnt;
                    let g = row_g[ox] as f32 * inv_cnt;
                    let b = row_b[ox] as f32 * inv_cnt;
                    let y_val = 0.299 * r + 0.587 * g + 0.114 * b;
                    sy_c[base + ox] = y_val;
                    scr_c[base + ox] = (r - y_val) * 0.713 + mid;
                    scb_c[base + ox] = (b - y_val) * 0.564 + mid;
                }
            }
        }
    };

    let threads = crate::resolve_max_threads();

    if sh >= 64 && width * height >= 131_072 && threads > 1 {
        let ds_threads = threads.min(sh);
        let rows_per = sh.div_ceil(ds_threads);
        let n_chunks = sh.div_ceil(rows_per);
        let mut sy_chunks: Vec<&mut [f32]> = sy_buf.chunks_mut(rows_per * sw).collect();
        let mut cr_chunks: Vec<&mut [f32]> = scr_buf.chunks_mut(rows_per * sw).collect();
        let mut cb_chunks: Vec<&mut [f32]> = scb_buf.chunks_mut(rows_per * sw).collect();
        let slots: Vec<std::sync::Mutex<Option<(&mut [f32], &mut [f32], &mut [f32])>>> = sy_chunks
            .drain(..)
            .zip(cr_chunks.drain(..))
            .zip(cb_chunks.drain(..))
            .map(|((a, b), c)| std::sync::Mutex::new(Some((a, b, c))))
            .collect();
        crate::parallel_for(n_chunks, ds_threads, |t_idx| {
            let oy_start = t_idx * rows_per;
            if let Ok(mut g) = slots[t_idx].lock() {
                if let Some((sy_c, scr_c, scb_c)) = g.take() {
                    downsample_chunk(oy_start, sy_c, scr_c, scb_c);
                }
            }
        });
    } else {
        downsample_chunk(0, &mut sy_buf, &mut scr_buf, &mut scb_buf);
    }

    let mut cr_clean = median_and_blur_plane(&scr_buf, sw, sh);
    let mut cb_clean = median_and_blur_plane(&scb_buf, sw, sh);

    if cfg.gray_floor != 0 {
        let y_lo = cfg.gray_y_lo * k_scale;
        let inv_y_span = 1.0 / (cfg.gray_y_span * k_scale).max(1e-3);
        crate::parallel_zip_rows(&sy_buf, &mut cr_clean, sw, sw, sh, sn, 16_384, |_, sy_c, cr_c| {
            for (y_v, cr_v) in sy_c.iter().zip(cr_c.iter_mut()) {
                let t = ((*y_v - y_lo) * inv_y_span).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                *cr_v = mid + (*cr_v - mid) * smooth;
            }
        });
        crate::parallel_zip_rows(&sy_buf, &mut cb_clean, sw, sw, sh, sn, 16_384, |_, sy_c, cb_c| {
            for (y_v, cb_v) in sy_c.iter().zip(cb_c.iter_mut()) {
                let t = ((*y_v - y_lo) * inv_y_span).clamp(0.0, 1.0);
                let smooth = t * t * (3.0 - 2.0 * t);
                *cb_v = mid + (*cb_v - mid) * smooth;
            }
        });
    }

    let scale_y = sh as f32 / height as f32;
    let scale_x = sw as f32 / width as f32;
    let mut x_sample = Vec::with_capacity(width);
    for x in 0..width {
        let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
        let x0 = fx as usize;
        let x1 = (x0 + 1).min(sw - 1);
        x_sample.push((x0, x1, fx - x0 as f32));
    }

    let row_samples = width * 3;
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    let use_avx2 = false;

    let fast_upsample_4x = width == sw * 4 && sw >= 2;
    let process_rows = |y_start: usize, dst_chunk: &mut [T]| {
        let cr_ref = &cr_clean;
        let cb_ref = &cb_clean;
        let x_map = &x_sample;
        let mut cr_y = vec![0.0f32; sw];
        let mut cb_y = vec![0.0f32; sw];
        let mut cr_row = vec![0.0f32; width];
        let mut cb_row = vec![0.0f32; width];
        for (dy, dst_row) in dst_chunk.chunks_exact_mut(row_samples).enumerate() {
            let y = y_start + dy;
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let cr_r0 = &cr_ref[y0 * sw..(y0 + 1) * sw];
            let cr_r1 = &cr_ref[y1 * sw..(y1 + 1) * sw];
            let cb_r0 = &cb_ref[y0 * sw..(y0 + 1) * sw];
            let cb_r1 = &cb_ref[y1 * sw..(y1 + 1) * sw];
            for ox in 0..sw {
                cr_y[ox] = (cr_r0[ox] + (cr_r1[ox] - cr_r0[ox]) * wy) - mid;
                cb_y[ox] = (cb_r0[ox] + (cb_r1[ox] - cb_r0[ox]) * wy) - mid;
            }
            if fast_upsample_4x {
                cr_row[0] = cr_y[0];
                cr_row[1] = cr_y[0];
                cb_row[0] = cb_y[0];
                cb_row[1] = cb_y[0];
                for ox in 0..sw - 1 {
                    let base = ox * 4 + 2;
                    let cr0 = cr_y[ox];
                    let dcr = cr_y[ox + 1] - cr0;
                    cr_row[base] = cr0 + dcr * 0.125;
                    cr_row[base + 1] = cr0 + dcr * 0.375;
                    cr_row[base + 2] = cr0 + dcr * 0.625;
                    cr_row[base + 3] = cr0 + dcr * 0.875;

                    let cb0 = cb_y[ox];
                    let dcb = cb_y[ox + 1] - cb0;
                    cb_row[base] = cb0 + dcb * 0.125;
                    cb_row[base + 1] = cb0 + dcb * 0.375;
                    cb_row[base + 2] = cb0 + dcb * 0.625;
                    cb_row[base + 3] = cb0 + dcb * 0.875;
                }
                cr_row[width - 2] = cr_y[sw - 1];
                cr_row[width - 1] = cr_y[sw - 1];
                cb_row[width - 2] = cb_y[sw - 1];
                cb_row[width - 1] = cb_y[sw - 1];
            } else {
                for (x, &(x0, x1, wx)) in x_map.iter().enumerate() {
                    cr_row[x] = cr_y[x0] + (cr_y[x1] - cr_y[x0]) * wx;
                    cb_row[x] = cb_y[x0] + (cb_y[x1] - cb_y[x0]) * wx;
                }
            }
            let src_row = &src[y * row_samples..(y + 1) * row_samples];
            let done = T::apply_chroma_row_simd(src_row, dst_row, &cr_row, &cb_row, use_avx2);
            for x in done..width {
                let sp = &src_row[x * 3..x * 3 + 3];
                let dp = &mut dst_row[x * 3..x * 3 + 3];
                let r = sp[0].to_f32();
                let g = sp[1].to_f32();
                let b = sp[2].to_f32();
                let y_val = 0.299 * r + 0.587 * g + 0.114 * b;
                let cr = cr_row[x];
                let cb = cb_row[x];
                dp[0] = T::from_f32((y_val + 1.403 * cr).clamp(0.0, top));
                dp[1] = T::from_f32((y_val - 0.714 * cr - 0.344 * cb).clamp(0.0, top));
                dp[2] = T::from_f32((y_val + 1.773 * cb).clamp(0.0, top));
            }
        }
    };

    crate::parallel_rows_mut(dst, row_samples, height, width * height, 131_072, process_rows);
}

/// Denoise chroma (Cr/Cb at reduced resolution) with configurable shadow gray-floor thresholds.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
/// `cfg` may be null (uses defaults) or point to a valid `ChromaDenoiseConfig`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_chroma_v3(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: usize,
    cfg: *const ChromaDenoiseConfig,
    sample_bytes: usize,
) -> i32 {
    if src.is_null() || dst.is_null() || width == 0 || height == 0 || strength == 0 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(samples) = pixels.checked_mul(3) else {
        return -1;
    };
    let config = if cfg.is_null() {
        ChromaDenoiseConfig::default()
    } else {
        unsafe { *cfg }.sanitize()
    };
    match sample_bytes {
        1 if samples <= isize::MAX as usize => {
            let s = unsafe { slice::from_raw_parts(src, samples) };
            let d = unsafe { slice::from_raw_parts_mut(dst, samples) };
            denoise_chroma_impl(s, d, width, height, strength, 1.0, 128.0, 255.0, config);
            0
        }
        2 if samples <= isize::MAX as usize / size_of::<u16>()
            && src.cast::<u16>().is_aligned()
            && dst.cast::<u16>().is_aligned() =>
        {
            let s = unsafe { slice::from_raw_parts(src.cast::<u16>(), samples) };
            let d = unsafe { slice::from_raw_parts_mut(dst.cast::<u16>(), samples) };
            denoise_chroma_impl(s, d, width, height, strength, 257.0, 32768.0, 65535.0, config);
            0
        }
        _ => -1,
    }
}

/// Denoise chroma (Cr/Cb at reduced resolution) with optional deep-shadow gray floor.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_chroma_v2(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: usize,
    gray_floor: i32,
    sample_bytes: usize,
) -> i32 {
    let cfg = ChromaDenoiseConfig {
        gray_floor,
        ..ChromaDenoiseConfig::default()
    };
    unsafe { mars_isp_denoise_chroma_v3(src, dst, width, height, strength, &cfg, sample_bytes) }
}

/// Denoise chroma (Cr/Cb at reduced resolution) while preserving full luminance sharpness.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height * 3` samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_denoise_chroma_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: usize,
    sample_bytes: usize,
) -> i32 {
    unsafe { mars_isp_denoise_chroma_v2(src, dst, width, height, strength, 1, sample_bytes) }
}

