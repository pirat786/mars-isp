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
    let k_cr_r = _mm256_set1_ps(1.403);
    let k_cr_g = _mm256_set1_ps(-0.714);
    let k_cb_g = _mm256_set1_ps(-0.344);
    let k_cb_b = _mm256_set1_ps(1.773);
    let kr_q7 = _mm256_set1_epi16(38);
    let kg_q7 = _mm256_set1_epi16(75);
    let kb_q7 = _mm256_set1_epi16(15);
    let c64_q7 = _mm256_set1_epi16(64);
    let mask_ff = _mm256_set1_epi16(0x00FF);

    let width = cr_row.len();
    let mut x = 0usize;
    let r_mask = _mm256_setr_epi8(
        0, -1, 3, -1, 6, -1, 9, -1, 0, -1, 3, -1, 6, -1, 9, -1,
        0, -1, 3, -1, 6, -1, 9, -1, 0, -1, 3, -1, 6, -1, 9, -1,
    );
    let g_mask = _mm256_setr_epi8(
        1, -1, 4, -1, 7, -1, 10, -1, 1, -1, 4, -1, 7, -1, 10, -1,
        1, -1, 4, -1, 7, -1, 10, -1, 1, -1, 4, -1, 7, -1, 10, -1,
    );
    let b_mask = _mm256_setr_epi8(
        2, -1, 5, -1, 8, -1, 11, -1, 2, -1, 5, -1, 8, -1, 11, -1,
        2, -1, 5, -1, 8, -1, 11, -1, 2, -1, 5, -1, 8, -1, 11, -1,
    );
    // Pack 8 RGB pixels per 128-bit lane? Each lane has 8 pixels -> 24 bytes, so pack 4 pixels (12 bytes) per lane
    let pack_r = _mm256_setr_epi8(
        0, -1, -1, 2, -1, -1, 4, -1, -1, 6, -1, -1, -1, -1, -1, -1,
        0, -1, -1, 2, -1, -1, 4, -1, -1, 6, -1, -1, -1, -1, -1, -1,
    );
    let pack_g = _mm256_setr_epi8(
        -1, 0, -1, -1, 2, -1, -1, 4, -1, -1, 6, -1, -1, -1, -1, -1,
        -1, 0, -1, -1, 2, -1, -1, 4, -1, -1, 6, -1, -1, -1, -1, -1,
    );
    let pack_b = _mm256_setr_epi8(
        -1, -1, 0, -1, -1, 2, -1, -1, 4, -1, -1, 6, -1, -1, -1, -1,
        -1, -1, 0, -1, -1, 2, -1, -1, 4, -1, -1, 6, -1, -1, -1, -1,
    );

    // 16 pixels (48 bytes) per iteration
    while x + 18 <= width {
        unsafe {
            let sp = src_row.as_ptr().add(x * 3);
            let v0 = _mm_loadu_si128(sp.cast());
            let v1 = _mm_loadu_si128(sp.add(12).cast());
            let v2 = _mm_loadu_si128(sp.add(24).cast());
            let v3 = _mm_loadu_si128(sp.add(36).cast());

            // 16 pixels: r_lo (px 0..7 in u16), r_hi (px 8..15 in u16)
            // First 8 pixels: p0 = [v0 | v1], next 8: p1 = [v2 | v3]
            let p0 = _mm256_set_m128i(v1, v0);
            let p1 = _mm256_set_m128i(v3, v2);

            // Shuffle extracts 4 pixels per 128-bit lane -> 8 pixels per __m256i in i16!
            let r0 = _mm256_shuffle_epi8(p0, r_mask);
            let g0 = _mm256_shuffle_epi8(p0, g_mask);
            let b0 = _mm256_shuffle_epi8(p0, b_mask);
            let r1 = _mm256_shuffle_epi8(p1, r_mask);
            let g1 = _mm256_shuffle_epi8(p1, g_mask);
            let b1 = _mm256_shuffle_epi8(p1, b_mask);

            // Luma in Q7 i16: (r*38 + g*75 + b*15 + 64) >> 7
            let y0 = _mm256_srli_epi16::<7>(_mm256_add_epi16(
                _mm256_add_epi16(_mm256_mullo_epi16(r0, kr_q7), _mm256_mullo_epi16(g0, kg_q7)),
                _mm256_add_epi16(_mm256_mullo_epi16(b0, kb_q7), c64_q7),
            ));
            let y1 = _mm256_srli_epi16::<7>(_mm256_add_epi16(
                _mm256_add_epi16(_mm256_mullo_epi16(r1, kr_q7), _mm256_mullo_epi16(g1, kg_q7)),
                _mm256_add_epi16(_mm256_mullo_epi16(b1, kb_q7), c64_q7),
            ));

            // Cr/Cb deltas for pixels 0..8 and 8..16
            let cr_a = _mm256_loadu_ps(cr_row.as_ptr().add(x));
            let cb_a = _mm256_loadu_ps(cb_row.as_ptr().add(x));
            let cr_b = _mm256_loadu_ps(cr_row.as_ptr().add(x + 8));
            let cb_b = _mm256_loadu_ps(cb_row.as_ptr().add(x + 8));

            let dr_a = _mm256_cvtps_epi32(_mm256_mul_ps(k_cr_r, cr_a));
            let dr_b = _mm256_cvtps_epi32(_mm256_mul_ps(k_cr_r, cr_b));
            let dg_a = _mm256_cvtps_epi32(_mm256_add_ps(_mm256_mul_ps(k_cr_g, cr_a), _mm256_mul_ps(k_cb_g, cb_a)));
            let dg_b = _mm256_cvtps_epi32(_mm256_add_ps(_mm256_mul_ps(k_cr_g, cr_b), _mm256_mul_ps(k_cb_g, cb_b)));
            let db_a = _mm256_cvtps_epi32(_mm256_mul_ps(k_cb_b, cb_a));
            let db_b = _mm256_cvtps_epi32(_mm256_mul_ps(k_cb_b, cb_b));

            // Pack i32 -> i16 (permute4x64 0xD8 restores linear 0..15 order)
            let dr16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(dr_a, dr_b));
            let dg16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(dg_a, dg_b));
            let db16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(db_a, db_b));

            // Split 16 i16 deltas into first 8 (dr0) and second 8 (dr1)
            let dr0 = _mm256_permute2x128_si256::<0x20>(dr16, dr16); // [0..3 | 0..3]? Wait: 0x00 is lo|lo, 0x11 is hi|hi!
            let _ = dr0;
            // Even simpler: compute for 8 pixels in [0..7] -> packs_epi32(dr_a, dg_a) etc., or use extracti128!
            // Actually _mm256_packs_epi32(dr_a, dr_b) has: lo128=[0..3 of a, 0..3 of b], hi128=[4..7 of a, 4..7 of b]!
            // So permute4x64::<0xD8> gives lo128=[0..7 of a], hi128=[0..7 of b]!
            let dr_lo = _mm256_castsi256_si128(dr16);
            let dr_hi = _mm256_extracti128_si256::<1>(dr16);
            let dg_lo = _mm256_castsi256_si128(dg16);
            let dg_hi = _mm256_extracti128_si256::<1>(dg16);
            let db_lo = _mm256_castsi256_si128(db16);
            let db_hi = _mm256_extracti128_si256::<1>(db16);

            // Wait: y0 has [px0..3 in lo128, px4..7 in hi128], which matches _mm256_set_m128i(hi, lo)?
            // Better: pack [0..3 | 4..7] directly! dr_a already has [0..3 in lo128, 4..7 in hi128]!
            let _ = (dr_lo, dr_hi, dg_lo, dg_hi, db_lo, db_hi);

            let dr0_8 = _mm256_packs_epi32(dr_a, dr_a); // lo128=[0..3, 0..3], hi128=[4..7, 4..7]
            let dg0_8 = _mm256_packs_epi32(dg_a, dg_a);
            let db0_8 = _mm256_packs_epi32(db_a, db_a);
            let dr1_8 = _mm256_packs_epi32(dr_b, dr_b);
            let dg1_8 = _mm256_packs_epi32(dg_b, dg_b);
            let db1_8 = _mm256_packs_epi32(db_b, db_b);

            let clamp_u8_16 = |v: __m256i| -> __m256i {
                let zero16 = _mm256_setzero_si256();
                let top16 = _mm256_set1_epi16(255);
                _mm256_and_si256(_mm256_min_epi16(_mm256_max_epi16(v, zero16), top16), mask_ff)
            };

            let ro0 = clamp_u8_16(_mm256_add_epi16(y0, dr0_8));
            let go0 = clamp_u8_16(_mm256_add_epi16(y0, dg0_8));
            let bo0 = clamp_u8_16(_mm256_add_epi16(y0, db0_8));
            let ro1 = clamp_u8_16(_mm256_add_epi16(y1, dr1_8));
            let go1 = clamp_u8_16(_mm256_add_epi16(y1, dg1_8));
            let bo1 = clamp_u8_16(_mm256_add_epi16(y1, db1_8));

            let pk0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_shuffle_epi8(ro0, pack_r), _mm256_shuffle_epi8(go0, pack_g)),
                _mm256_shuffle_epi8(bo0, pack_b),
            );
            let pk1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_shuffle_epi8(ro1, pack_r), _mm256_shuffle_epi8(go1, pack_g)),
                _mm256_shuffle_epi8(bo1, pack_b),
            );

            let l0 = _mm256_castsi256_si128(pk0);
            let h0 = _mm256_extracti128_si256::<1>(pk0);
            let l1 = _mm256_castsi256_si128(pk1);
            let h1 = _mm256_extracti128_si256::<1>(pk1);

            let out0 = _mm_or_si128(l0, _mm_slli_si128::<12>(h0));
            let out1 = _mm_or_si128(_mm_srli_si128::<4>(h0), _mm_slli_si128::<8>(l1));
            let out2 = _mm_or_si128(_mm_srli_si128::<8>(l1), _mm_slli_si128::<4>(h1));
            let dp = dst_row.as_mut_ptr().add(x * 3);
            _mm_storeu_si128(dp.cast(), out0);
            _mm_storeu_si128(dp.add(16).cast(), out1);
            _mm_storeu_si128(dp.add(32).cast(), out2);
        }
        x += 16;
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
    let kr = unsafe { vdupq_n_f32(crate::LUMA_R) };
    let kg = unsafe { vdupq_n_f32(crate::LUMA_G) };
    let kb = unsafe { vdupq_n_f32(crate::LUMA_B) };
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

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn downsample_4x_u8_row_avx2(row: &[u8], row_r: &mut [u32], row_g: &mut [u32], row_b: &mut [u32]) -> usize {
    use core::arch::x86_64::*;
    let sw = row_r.len().min(row_g.len()).min(row_b.len());
    let max_ox = (row.len() / 12).min(sw);
    if max_ox < 5 {
        return 0;
    }
    let shuf256 = _mm256_setr_epi8(
        0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1,
        0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1,
    );
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut ox = 0usize;
    unsafe {
        let rp = row.as_ptr();
        while ox + 4 < max_ox {
            let v0 = _mm_loadu_si128(rp.add(ox * 12).cast());
            let v1 = _mm_loadu_si128(rp.add(ox * 12 + 12).cast());
            let v2 = _mm_loadu_si128(rp.add(ox * 12 + 24).cast());
            let v3 = _mm_loadu_si128(rp.add(ox * 12 + 36).cast());
            let p01 = _mm256_shuffle_epi8(_mm256_set_m128i(v1, v0), shuf256);
            let p23 = _mm256_shuffle_epi8(_mm256_set_m128i(v3, v2), shuf256);
            let s01 = _mm256_madd_epi16(_mm256_maddubs_epi16(p01, ones_u8), ones_i16);
            let s23 = _mm256_madd_epi16(_mm256_maddubs_epi16(p23, ones_u8), ones_i16);

            let a0 = _mm256_castsi256_si128(s01); // [R0, G0, B0, 0]
            let a1 = _mm256_extracti128_si256::<1>(s01); // [R1, G1, B1, 0]
            let a2 = _mm256_castsi256_si128(s23); // [R2, G2, B2, 0]
            let a3 = _mm256_extracti128_si256::<1>(s23); // [R3, G3, B3, 0]

            let t0 = _mm_unpacklo_epi32(a0, a1); // [R0, R1, G0, G1]
            let t1 = _mm_unpacklo_epi32(a2, a3); // [R2, R3, G2, G3]
            let t2 = _mm_unpackhi_epi32(a0, a1); // [B0, B1, 0, 0]
            let t3 = _mm_unpackhi_epi32(a2, a3); // [B2, B3, 0, 0]

            let r4 = _mm_unpacklo_epi64(t0, t1);
            let g4 = _mm_unpackhi_epi64(t0, t1);
            let b4 = _mm_unpacklo_epi64(t2, t3);

            let pr = row_r.as_mut_ptr().add(ox);
            let pg = row_g.as_mut_ptr().add(ox);
            let pb = row_b.as_mut_ptr().add(ox);
            _mm_storeu_si128(pr.cast(), _mm_add_epi32(_mm_loadu_si128(pr.cast()), r4));
            _mm_storeu_si128(pg.cast(), _mm_add_epi32(_mm_loadu_si128(pg.cast()), g4));
            _mm_storeu_si128(pb.cast(), _mm_add_epi32(_mm_loadu_si128(pb.cast()), b4));
            ox += 4;
        }
    }
    ox
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn downsample_4x_u8_row_neon(row: &[u8], row_r: &mut [u32], row_g: &mut [u32], row_b: &mut [u32]) -> usize {
    use core::arch::aarch64::*;
    let n_blocks = row_r.len().min(row.len() / 12);
    unsafe {
        let mut ox = 0usize;
        while ox + 4 <= n_blocks {
            let px = vld3q_u8(row.as_ptr().add(ox * 12));
            let r32 = vpaddlq_u16(vpaddlq_u8(px.0));
            let g32 = vpaddlq_u16(vpaddlq_u8(px.1));
            let b32 = vpaddlq_u16(vpaddlq_u8(px.2));
            vst1q_u32(row_r.as_mut_ptr().add(ox), vaddq_u32(vld1q_u32(row_r.as_ptr().add(ox)), r32));
            vst1q_u32(row_g.as_mut_ptr().add(ox), vaddq_u32(vld1q_u32(row_g.as_ptr().add(ox)), g32));
            vst1q_u32(row_b.as_mut_ptr().add(ox), vaddq_u32(vld1q_u32(row_b.as_ptr().add(ox)), b32));
            ox += 4;
        }
        ox
    }
}

pub(crate) trait ChromaSample: Copy + Send + Sync {
    fn to_u32(self) -> u32;
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
    fn downsample_4x_row(_row: &[Self], _row_r: &mut [u32], _row_g: &mut [u32], _row_b: &mut [u32]) -> usize {
        0
    }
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
    fn downsample_4x_row(row: &[Self], row_r: &mut [u32], row_g: &mut [u32], row_b: &mut [u32]) -> usize {
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if crate::has_avx2() {
            return unsafe { downsample_4x_u8_row_avx2(row, row_r, row_g, row_b) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { downsample_4x_u8_row_neon(row, row_r, row_g, row_b) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (row, row_r, row_g, row_b);
            0
        }
    }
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
    pub(crate) fn sanitize(self) -> Self {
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

pub(crate) struct ChromaPlanes {
    pub cr: Vec<f32>,
    pub cb: Vec<f32>,
    pub sw: usize,
    pub sh: usize,
    pub mid: f32,
    pub scale_y: f32,
    pub x_sample: Vec<(usize, usize, f32)>,
    pub fast_upsample_4x: bool,
}

pub(crate) struct ChromaRowScratch {
    cr_y: Vec<f32>,
    cb_y: Vec<f32>,
    cr_row: Vec<f32>,
    cb_row: Vec<f32>,
}

impl ChromaRowScratch {
    pub(crate) fn new(sw: usize, width: usize) -> Self {
        Self {
            cr_y: vec![0.0f32; sw],
            cb_y: vec![0.0f32; sw],
            cr_row: vec![0.0f32; width],
            cb_row: vec![0.0f32; width],
        }
    }
}

pub(crate) fn compute_chroma_planes<T: ChromaSample>(
    src: &[T],
    width: usize,
    height: usize,
    strength: usize,
    k_scale: f32,
    mid: f32,
    cfg: ChromaDenoiseConfig,
) -> ChromaPlanes {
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
                    let ox_start = T::downsample_4x_row(row, &mut row_r, &mut row_g, &mut row_b);
                    for (k, grp) in row[ox_start * 12..].as_chunks::<12>().0.iter().enumerate() {
                        let ox = ox_start + k;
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
                    let y_val = crate::rgb_to_y_bt601(r, g, b);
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
                        for px in row[x0 * 3..x1 * 3].as_chunks::<3>().0 {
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
                    let y_val = crate::rgb_to_y_bt601(r, g, b);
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
            if let Ok(mut g) = slots[t_idx].lock()
                && let Some((sy_c, scr_c, scb_c)) = g.take() {
                    downsample_chunk(oy_start, sy_c, scr_c, scb_c);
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
        let threads = crate::parallel_threads(sh, sn, 16_384);
        let rows_per = sh.div_ceil(threads);
        let n_chunks = sh.div_ceil(rows_per);
        let cr_addr = cr_clean.as_mut_ptr() as usize;
        let cb_addr = cb_clean.as_mut_ptr() as usize;
        crate::parallel_for(n_chunks, threads, |t| {
            let y0 = t * rows_per;
            let y1 = (y0 + rows_per).min(sh);
            let st = y0 * sw;
            let len = (y1 - y0) * sw;
            let sy_s = &sy_buf[st..st + len];
            let cr_s = unsafe { core::slice::from_raw_parts_mut((cr_addr as *mut f32).add(st), len) };
            let cb_s = unsafe { core::slice::from_raw_parts_mut((cb_addr as *mut f32).add(st), len) };
            for i in 0..len {
                let t_val = ((sy_s[i] - y_lo) * inv_y_span).clamp(0.0, 1.0);
                let smooth = t_val * t_val * (3.0 - 2.0 * t_val);
                cr_s[i] = mid + (cr_s[i] - mid) * smooth;
                cb_s[i] = mid + (cb_s[i] - mid) * smooth;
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

    let fast_upsample_4x = width == sw * 4 && sw >= 2;
    ChromaPlanes {
        cr: cr_clean,
        cb: cb_clean,
        sw,
        sh,
        mid,
        scale_y,
        x_sample,
        fast_upsample_4x,
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn chroma_lerp_and_upsample_4x_avx2(
    cr_r0: &[f32],
    cr_r1: &[f32],
    cb_r0: &[f32],
    cb_r1: &[f32],
    wy: f32,
    mid: f32,
    cr_y: &mut [f32],
    cb_y: &mut [f32],
    cr_row: &mut [f32],
    cb_row: &mut [f32],
    fast_4x: bool,
) {
    use core::arch::x86_64::*;
    let sw = cr_y.len();
    let wy_v = _mm256_set1_ps(wy);
    let mid_v = _mm256_set1_ps(mid);
    let mut ox = 0usize;
    unsafe {
        while ox + 8 <= sw {
            let r0 = _mm256_loadu_ps(cr_r0.as_ptr().add(ox));
            let r1 = _mm256_loadu_ps(cr_r1.as_ptr().add(ox));
            let b0 = _mm256_loadu_ps(cb_r0.as_ptr().add(ox));
            let b1 = _mm256_loadu_ps(cb_r1.as_ptr().add(ox));
            let cr = _mm256_sub_ps(_mm256_add_ps(r0, _mm256_mul_ps(_mm256_sub_ps(r1, r0), wy_v)), mid_v);
            let cb = _mm256_sub_ps(_mm256_add_ps(b0, _mm256_mul_ps(_mm256_sub_ps(b1, b0), wy_v)), mid_v);
            _mm256_storeu_ps(cr_y.as_mut_ptr().add(ox), cr);
            _mm256_storeu_ps(cb_y.as_mut_ptr().add(ox), cb);
            ox += 8;
        }
    }
    while ox < sw {
        cr_y[ox] = (cr_r0[ox] + (cr_r1[ox] - cr_r0[ox]) * wy) - mid;
        cb_y[ox] = (cb_r0[ox] + (cb_r1[ox] - cb_r0[ox]) * wy) - mid;
        ox += 1;
    }

    if fast_4x {
        cr_row[0] = cr_y[0];
        cr_row[1] = cr_y[0];
        cb_row[0] = cb_y[0];
        cb_row[1] = cb_y[0];
        let w4 = _mm_setr_ps(0.125, 0.375, 0.625, 0.875);
        let mut x = 0usize;
        unsafe {
            while x + 4 < sw {
                let c0 = _mm_loadu_ps(cr_y.as_ptr().add(x));
                let c1 = _mm_loadu_ps(cr_y.as_ptr().add(x + 1));
                let dc = _mm_sub_ps(c1, c0);
                let b0 = _mm_loadu_ps(cb_y.as_ptr().add(x));
                let b1 = _mm_loadu_ps(cb_y.as_ptr().add(x + 1));
                let db = _mm_sub_ps(b1, b0);

                let base = x * 4 + 2;
                let cr_p = cr_row.as_mut_ptr().add(base);
                let cb_p = cb_row.as_mut_ptr().add(base);

                _mm_storeu_ps(cr_p, _mm_add_ps(_mm_shuffle_ps::<0x00>(c0, c0), _mm_mul_ps(_mm_shuffle_ps::<0x00>(dc, dc), w4)));
                _mm_storeu_ps(cr_p.add(4), _mm_add_ps(_mm_shuffle_ps::<0x55>(c0, c0), _mm_mul_ps(_mm_shuffle_ps::<0x55>(dc, dc), w4)));
                _mm_storeu_ps(cr_p.add(8), _mm_add_ps(_mm_shuffle_ps::<0xAA>(c0, c0), _mm_mul_ps(_mm_shuffle_ps::<0xAA>(dc, dc), w4)));
                _mm_storeu_ps(cr_p.add(12), _mm_add_ps(_mm_shuffle_ps::<0xFF>(c0, c0), _mm_mul_ps(_mm_shuffle_ps::<0xFF>(dc, dc), w4)));

                _mm_storeu_ps(cb_p, _mm_add_ps(_mm_shuffle_ps::<0x00>(b0, b0), _mm_mul_ps(_mm_shuffle_ps::<0x00>(db, db), w4)));
                _mm_storeu_ps(cb_p.add(4), _mm_add_ps(_mm_shuffle_ps::<0x55>(b0, b0), _mm_mul_ps(_mm_shuffle_ps::<0x55>(db, db), w4)));
                _mm_storeu_ps(cb_p.add(8), _mm_add_ps(_mm_shuffle_ps::<0xAA>(b0, b0), _mm_mul_ps(_mm_shuffle_ps::<0xAA>(db, db), w4)));
                _mm_storeu_ps(cb_p.add(12), _mm_add_ps(_mm_shuffle_ps::<0xFF>(b0, b0), _mm_mul_ps(_mm_shuffle_ps::<0xFF>(db, db), w4)));
                x += 4;
            }
        }
        while x + 1 < sw {
            let base = x * 4 + 2;
            let cr0 = cr_y[x];
            let dcr = cr_y[x + 1] - cr0;
            cr_row[base] = cr0 + dcr * 0.125;
            cr_row[base + 1] = cr0 + dcr * 0.375;
            cr_row[base + 2] = cr0 + dcr * 0.625;
            cr_row[base + 3] = cr0 + dcr * 0.875;

            let cb0 = cb_y[x];
            let dcb = cb_y[x + 1] - cb0;
            cb_row[base] = cb0 + dcb * 0.125;
            cb_row[base + 1] = cb0 + dcb * 0.375;
            cb_row[base + 2] = cb0 + dcb * 0.625;
            cb_row[base + 3] = cb0 + dcb * 0.875;
            x += 1;
        }
        let w = cr_row.len();
        cr_row[w - 2] = cr_y[sw - 1];
        cr_row[w - 1] = cr_y[sw - 1];
        cb_row[w - 2] = cb_y[sw - 1];
        cb_row[w - 1] = cb_y[sw - 1];
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_chroma_row<T: ChromaSample>(
    planes: &ChromaPlanes,
    src_row: &[T],
    dst_row: &mut [T],
    y: usize,
    width: usize,
    top: f32,
    use_avx2: bool,
    sc: &mut ChromaRowScratch,
) {
    let sw = planes.sw;
    let sh = planes.sh;
    let mid = planes.mid;
    let fy = ((y as f32 + 0.5) * planes.scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
    let y0 = fy as usize;
    let y1 = (y0 + 1).min(sh - 1);
    let wy = fy - y0 as f32;
    let cr_r0 = &planes.cr[y0 * sw..(y0 + 1) * sw];
    let cr_r1 = &planes.cr[y1 * sw..(y1 + 1) * sw];
    let cb_r0 = &planes.cb[y0 * sw..(y0 + 1) * sw];
    let cb_r1 = &planes.cb[y1 * sw..(y1 + 1) * sw];
    let mut handled_upsample = false;
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if use_avx2 && sw >= 8 {
        unsafe {
            chroma_lerp_and_upsample_4x_avx2(
                cr_r0, cr_r1, cb_r0, cb_r1, wy, mid,
                &mut sc.cr_y, &mut sc.cb_y, &mut sc.cr_row, &mut sc.cb_row,
                planes.fast_upsample_4x,
            );
        }
        handled_upsample = planes.fast_upsample_4x;
    } else {
        for ox in 0..sw {
            sc.cr_y[ox] = (cr_r0[ox] + (cr_r1[ox] - cr_r0[ox]) * wy) - mid;
            sc.cb_y[ox] = (cb_r0[ox] + (cb_r1[ox] - cb_r0[ox]) * wy) - mid;
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    for ox in 0..sw {
        sc.cr_y[ox] = (cr_r0[ox] + (cr_r1[ox] - cr_r0[ox]) * wy) - mid;
        sc.cb_y[ox] = (cb_r0[ox] + (cb_r1[ox] - cb_r0[ox]) * wy) - mid;
    }
    if !handled_upsample {
        if planes.fast_upsample_4x {
            sc.cr_row[0] = sc.cr_y[0];
            sc.cr_row[1] = sc.cr_y[0];
            sc.cb_row[0] = sc.cb_y[0];
            sc.cb_row[1] = sc.cb_y[0];
            for ox in 0..sw - 1 {
                let base = ox * 4 + 2;
                let cr0 = sc.cr_y[ox];
                let dcr = sc.cr_y[ox + 1] - cr0;
                sc.cr_row[base] = cr0 + dcr * 0.125;
                sc.cr_row[base + 1] = cr0 + dcr * 0.375;
                sc.cr_row[base + 2] = cr0 + dcr * 0.625;
                sc.cr_row[base + 3] = cr0 + dcr * 0.875;

                let cb0 = sc.cb_y[ox];
                let dcb = sc.cb_y[ox + 1] - cb0;
                sc.cb_row[base] = cb0 + dcb * 0.125;
                sc.cb_row[base + 1] = cb0 + dcb * 0.375;
                sc.cb_row[base + 2] = cb0 + dcb * 0.625;
                sc.cb_row[base + 3] = cb0 + dcb * 0.875;
            }
            sc.cr_row[width - 2] = sc.cr_y[sw - 1];
            sc.cr_row[width - 1] = sc.cr_y[sw - 1];
            sc.cb_row[width - 2] = sc.cb_y[sw - 1];
            sc.cb_row[width - 1] = sc.cb_y[sw - 1];
        } else {
            for (x, &(x0, x1, wx)) in planes.x_sample.iter().enumerate() {
                sc.cr_row[x] = sc.cr_y[x0] + (sc.cr_y[x1] - sc.cr_y[x0]) * wx;
                sc.cb_row[x] = sc.cb_y[x0] + (sc.cb_y[x1] - sc.cb_y[x0]) * wx;
            }
        }
    }
    let done = T::apply_chroma_row_simd(src_row, dst_row, &sc.cr_row, &sc.cb_row, use_avx2);
    for x in done..width {
        let sp = &src_row[x * 3..x * 3 + 3];
        let dp = &mut dst_row[x * 3..x * 3 + 3];
        let r = sp[0].to_f32();
        let g = sp[1].to_f32();
        let b = sp[2].to_f32();
        let y_val = crate::rgb_to_y_bt601(r, g, b);
        let cr = sc.cr_row[x];
        let cb = sc.cb_row[x];
        dp[0] = T::from_f32((y_val + 1.403 * cr).clamp(0.0, top));
        dp[1] = T::from_f32((y_val - 0.714 * cr - 0.344 * cb).clamp(0.0, top));
        dp[2] = T::from_f32((y_val + 1.773 * cb).clamp(0.0, top));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_chroma_impl<T: ChromaSample>(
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
    let planes = compute_chroma_planes(src, width, height, strength, k_scale, mid, cfg);
    let row_samples = width * 3;
    let use_avx2 = crate::has_avx2();

    crate::parallel_rows_mut(dst, row_samples, height, width * height, 131_072, |y_start, dst_chunk| {
        let mut sc = ChromaRowScratch::new(planes.sw, width);
        for (dy, dst_row) in dst_chunk.chunks_exact_mut(row_samples).enumerate() {
            let y = y_start + dy;
            let src_row = &src[y * row_samples..(y + 1) * row_samples];
            apply_chroma_row(&planes, src_row, dst_row, y, width, top, use_avx2, &mut sc);
        }
    });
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
    if strength == 0 {
        return -1;
    }
    let Some(samples) = crate::checked_samples(width, height, 3) else {
        return -1;
    };
    let config = if cfg.is_null() {
        ChromaDenoiseConfig::default()
    } else {
        unsafe { *cfg }.sanitize()
    };
    match sample_bytes {
        1 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src, samples) }, unsafe { crate::ffi_slice_mut(dst, samples) }) else { return -1; };
            denoise_chroma_impl(s, d, width, height, strength, 1.0, 128.0, 255.0, config);
            0
        }
        2 => {
            let (Some(s), Some(d)) = (unsafe { crate::ffi_slice(src.cast::<u16>(), samples) }, unsafe { crate::ffi_slice_mut(dst.cast::<u16>(), samples) }) else { return -1; };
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

