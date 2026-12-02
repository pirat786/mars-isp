use core::{mem::size_of, slice};

pub(crate) const PATTERNS: [[usize; 4]; 4] = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];

pub(crate) fn bayer_colors(pattern: usize) -> Option<[usize; 4]> {
    PATTERNS.get(pattern).copied()
}

pub(crate) trait Sample: Copy + Default + Send + Sync {
    fn to_u32(self) -> u32;
    fn from_u32(v: u32) -> Self;
    fn demosaic_row_simd(
        _top: &[Self],
        _row: &[Self],
        _bottom: &[Self],
        _inner_dst: &mut [Self],
        _inner_px: usize,
        _red_row: bool,
        _first_is_green: bool,
        _use_simd: bool,
    ) -> usize {
        0
    }
    fn malvar_row_simd(
        _r_m2: &[Self],
        _r_m1: &[Self],
        _r_0: &[Self],
        _r_p1: &[Self],
        _r_p2: &[Self],
        _out_row: &mut [Self],
        _width: usize,
        _red_row: bool,
        _first_is_green: bool,
        _use_simd: bool,
    ) -> usize {
        0
    }
}

impl Sample for u8 {
    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u8
    }
    #[inline(always)]
    fn demosaic_row_simd(
        top: &[Self],
        row: &[Self],
        bottom: &[Self],
        inner_dst: &mut [Self],
        inner_px: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        if !use_simd || inner_px < 16 {
            return 0;
        }
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        {
            return unsafe {
                demosaic_row_u8_avx2(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe {
                demosaic_row_u8_neon(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(not(any(all(target_arch = "x86_64", not(target_os = "android")), target_arch = "aarch64")))]
        0
    }
    #[inline(always)]
    fn malvar_row_simd(
        r_m2: &[Self],
        r_m1: &[Self],
        r_0: &[Self],
        r_p1: &[Self],
        r_p2: &[Self],
        out_row: &mut [Self],
        width: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_simd && width >= 12 {
            return unsafe { malvar_row_u8_avx2(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 8 {
            return unsafe { malvar_row_u8_neon(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        let _ = (r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green, use_simd);
        0
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u16
    }
    #[inline(always)]
    fn demosaic_row_simd(
        top: &[Self],
        row: &[Self],
        bottom: &[Self],
        inner_dst: &mut [Self],
        inner_px: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        if !use_simd || inner_px < 16 {
            return 0;
        }
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        {
            return unsafe {
                demosaic_row_u16_avx2(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(target_arch = "aarch64")]
        {
            return unsafe {
                demosaic_row_u16_neon(top, row, bottom, inner_dst, inner_px, red_row, first_is_green)
            };
        }
        #[cfg(not(any(all(target_arch = "x86_64", not(target_os = "android")), target_arch = "aarch64")))]
        0
    }
    #[inline(always)]
    fn malvar_row_simd(
        r_m2: &[Self],
        r_m1: &[Self],
        r_0: &[Self],
        r_p1: &[Self],
        r_p2: &[Self],
        out_row: &mut [Self],
        width: usize,
        red_row: bool,
        first_is_green: bool,
        use_simd: bool,
    ) -> usize {
        #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
        if use_simd && width >= 12 {
            return unsafe { malvar_row_u16_avx2(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        #[cfg(target_arch = "aarch64")]
        if width >= 8 {
            return unsafe { malvar_row_u16_neon(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green) };
        }
        let _ = (r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green, use_simd);
        0
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn demosaic_row_u8_avx2(
    top: &[u8],
    row: &[u8],
    bottom: &[u8],
    inner_dst: &mut [u8],
    inner_px: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::x86_64::*;

    let chroma_mask = if first_is_green {
        _mm_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1)
    } else {
        _mm_setr_epi8(-1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0)
    };
    let all_ones = _mm_set1_epi8(-1);
    let two_u16 = _mm256_set1_epi16(2);

    let shuf_r0 = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
    let shuf_g0 = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
    let shuf_b0 = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);

    let shuf_r1 = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1);
    let shuf_g1 = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10);
    let shuf_b1 = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1);

    let shuf_r2 = _mm_setr_epi8(-1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1);
    let shuf_g2 = _mm_setr_epi8(-1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1);
    let shuf_b2 = _mm_setr_epi8(10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15);

    let chunks = inner_px / 16;
    let top_ptr = top.as_ptr();
    let row_ptr = row.as_ptr();
    let bot_ptr = bottom.as_ptr();
    let dst_ptr = inner_dst.as_mut_ptr();

    for k in 0..chunks {
        let x = 1 + k * 16;
        unsafe {
            let tl = _mm_loadu_si128(top_ptr.add(x - 1).cast::<__m128i>());
            let up = _mm_loadu_si128(top_ptr.add(x).cast::<__m128i>());
            let tr = _mm_loadu_si128(top_ptr.add(x + 1).cast::<__m128i>());
            let left = _mm_loadu_si128(row_ptr.add(x - 1).cast::<__m128i>());
            let center = _mm_loadu_si128(row_ptr.add(x).cast::<__m128i>());
            let right = _mm_loadu_si128(row_ptr.add(x + 1).cast::<__m128i>());
            let bl = _mm_loadu_si128(bot_ptr.add(x - 1).cast::<__m128i>());
            let down = _mm_loadu_si128(bot_ptr.add(x).cast::<__m128i>());
            let br = _mm_loadu_si128(bot_ptr.add(x + 1).cast::<__m128i>());

            let horiz = _mm_avg_epu8(left, right);
            let vert = _mm_avg_epu8(up, down);
            let diff_h = _mm_sub_epi8(_mm_max_epu8(left, right), _mm_min_epu8(left, right));
            let diff_v = _mm_sub_epi8(_mm_max_epu8(up, down), _mm_min_epu8(up, down));
            let use_vert = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_max_epu8(diff_h, diff_v), diff_v), all_ones);
            let g_chroma = _mm_blendv_epi8(horiz, vert, use_vert);

            let sum_top = _mm256_add_epi16(_mm256_cvtepu8_epi16(tl), _mm256_cvtepu8_epi16(tr));
            let sum_bot = _mm256_add_epi16(_mm256_cvtepu8_epi16(bl), _mm256_cvtepu8_epi16(br));
            let opp16 = _mm256_srli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(sum_top, sum_bot), two_u16));
            let opp = _mm_packus_epi16(_mm256_castsi256_si128(opp16), _mm256_extracti128_si256::<1>(opp16));

            let g = _mm_blendv_epi8(center, g_chroma, chroma_mask);
            let (r, b) = if red_row {
                (_mm_blendv_epi8(horiz, center, chroma_mask), _mm_blendv_epi8(vert, opp, chroma_mask))
            } else {
                (_mm_blendv_epi8(vert, opp, chroma_mask), _mm_blendv_epi8(horiz, center, chroma_mask))
            };

            let out0 = _mm_or_si128(_mm_shuffle_epi8(r, shuf_r0), _mm_or_si128(_mm_shuffle_epi8(g, shuf_g0), _mm_shuffle_epi8(b, shuf_b0)));
            let out1 = _mm_or_si128(_mm_shuffle_epi8(r, shuf_r1), _mm_or_si128(_mm_shuffle_epi8(g, shuf_g1), _mm_shuffle_epi8(b, shuf_b1)));
            let out2 = _mm_or_si128(_mm_shuffle_epi8(r, shuf_r2), _mm_or_si128(_mm_shuffle_epi8(g, shuf_g2), _mm_shuffle_epi8(b, shuf_b2)));

            let d = dst_ptr.add(k * 48);
            _mm_storeu_si128(d.cast::<__m128i>(), out0);
            _mm_storeu_si128(d.add(16).cast::<__m128i>(), out1);
            _mm_storeu_si128(d.add(32).cast::<__m128i>(), out2);
        }
    }
    chunks * 16
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn demosaic_row_u16_avx2(
    top: &[u16],
    row: &[u16],
    bottom: &[u16],
    inner_dst: &mut [u16],
    inner_px: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::x86_64::*;

    let chroma_mask = if first_is_green {
        _mm256_setr_epi16(0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1)
    } else {
        _mm256_setr_epi16(-1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0)
    };
    let all_ones = _mm256_set1_epi16(-1);
    let two_u32 = _mm256_set1_epi32(2);

    let chunks = inner_px / 16;
    let top_ptr = top.as_ptr();
    let row_ptr = row.as_ptr();
    let bot_ptr = bottom.as_ptr();
    let dst_ptr = inner_dst.as_mut_ptr();

    for k in 0..chunks {
        let x = 1 + k * 16;
        unsafe {
            let tl = _mm256_loadu_si256(top_ptr.add(x - 1).cast::<__m256i>());
            let up = _mm256_loadu_si256(top_ptr.add(x).cast::<__m256i>());
            let tr = _mm256_loadu_si256(top_ptr.add(x + 1).cast::<__m256i>());
            let left = _mm256_loadu_si256(row_ptr.add(x - 1).cast::<__m256i>());
            let center = _mm256_loadu_si256(row_ptr.add(x).cast::<__m256i>());
            let right = _mm256_loadu_si256(row_ptr.add(x + 1).cast::<__m256i>());
            let bl = _mm256_loadu_si256(bot_ptr.add(x - 1).cast::<__m256i>());
            let down = _mm256_loadu_si256(bot_ptr.add(x).cast::<__m256i>());
            let br = _mm256_loadu_si256(bot_ptr.add(x + 1).cast::<__m256i>());

            let horiz = _mm256_avg_epu16(left, right);
            let vert = _mm256_avg_epu16(up, down);
            let diff_h = _mm256_sub_epi16(_mm256_max_epu16(left, right), _mm256_min_epu16(left, right));
            let diff_v = _mm256_sub_epi16(_mm256_max_epu16(up, down), _mm256_min_epu16(up, down));
            let use_vert = _mm256_andnot_si256(_mm256_cmpeq_epi16(_mm256_max_epu16(diff_h, diff_v), diff_v), all_ones);
            let g_chroma = _mm256_blendv_epi8(horiz, vert, use_vert);

            let opp_lo = _mm256_srli_epi32::<2>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(tl)), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(tr))),
                    _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bl)), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(br))),
                ),
                two_u32,
            ));
            let opp_hi = _mm256_srli_epi32::<2>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(tl)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(tr))),
                    _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(bl)), _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(br))),
                ),
                two_u32,
            ));
            let opp = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(opp_lo, opp_hi));

            let g = _mm256_blendv_epi8(center, g_chroma, chroma_mask);
            let (r, b) = if red_row {
                (_mm256_blendv_epi8(horiz, center, chroma_mask), _mm256_blendv_epi8(vert, opp, chroma_mask))
            } else {
                (_mm256_blendv_epi8(vert, opp, chroma_mask), _mm256_blendv_epi8(horiz, center, chroma_mask))
            };

            let mut r_arr = [0u16; 16];
            let mut g_arr = [0u16; 16];
            let mut b_arr = [0u16; 16];
            _mm256_storeu_si256(r_arr.as_mut_ptr().cast::<__m256i>(), r);
            _mm256_storeu_si256(g_arr.as_mut_ptr().cast::<__m256i>(), g);
            _mm256_storeu_si256(b_arr.as_mut_ptr().cast::<__m256i>(), b);
            let d = core::slice::from_raw_parts_mut(dst_ptr.add(k * 48), 48);
            for i in 0..16 {
                d[i * 3] = r_arr[i];
                d[i * 3 + 1] = g_arr[i];
                d[i * 3 + 2] = b_arr[i];
            }
        }
    }
    chunks * 16
}

#[cfg(target_arch = "aarch64")]
unsafe fn demosaic_row_u8_neon(
    top: &[u8],
    row: &[u8],
    bottom: &[u8],
    inner_dst: &mut [u8],
    inner_px: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::aarch64::*;

    let chroma_mask = if first_is_green {
        unsafe { vld1q_u8([0u8, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255].as_ptr()) }
    } else {
        unsafe { vld1q_u8([255u8, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0].as_ptr()) }
    };
    let chunks = inner_px / 16;
    let top_ptr = top.as_ptr();
    let row_ptr = row.as_ptr();
    let bot_ptr = bottom.as_ptr();
    let dst_ptr = inner_dst.as_mut_ptr();

    for k in 0..chunks {
        let x = 1 + k * 16;
        unsafe {
            let tl = vld1q_u8(top_ptr.add(x - 1));
            let up = vld1q_u8(top_ptr.add(x));
            let tr = vld1q_u8(top_ptr.add(x + 1));
            let left = vld1q_u8(row_ptr.add(x - 1));
            let center = vld1q_u8(row_ptr.add(x));
            let right = vld1q_u8(row_ptr.add(x + 1));
            let bl = vld1q_u8(bot_ptr.add(x - 1));
            let down = vld1q_u8(bot_ptr.add(x));
            let br = vld1q_u8(bot_ptr.add(x + 1));

            let horiz = vrhaddq_u8(left, right);
            let vert = vrhaddq_u8(up, down);
            let use_vert = vcgtq_u8(vabdq_u8(left, right), vabdq_u8(up, down));
            let g_chroma = vbslq_u8(use_vert, vert, horiz);

            let s_top_lo = vaddl_u8(vget_low_u8(tl), vget_low_u8(tr));
            let s_bot_lo = vaddl_u8(vget_low_u8(bl), vget_low_u8(br));
            let opp_lo = vrshrn_n_u16::<2>(vaddq_u16(s_top_lo, s_bot_lo));

            let s_top_hi = vaddl_high_u8(tl, tr);
            let s_bot_hi = vaddl_high_u8(bl, br);
            let opp_hi = vrshrn_n_u16::<2>(vaddq_u16(s_top_hi, s_bot_hi));
            let opp = vcombine_u8(opp_lo, opp_hi);

            let g = vbslq_u8(chroma_mask, g_chroma, center);
            let (r, b) = if red_row {
                (vbslq_u8(chroma_mask, center, horiz), vbslq_u8(chroma_mask, opp, vert))
            } else {
                (vbslq_u8(chroma_mask, opp, vert), vbslq_u8(chroma_mask, center, horiz))
            };
            vst3q_u8(dst_ptr.add(k * 48), uint8x16x3_t(r, g, b));
        }
    }
    chunks * 16
}

#[cfg(target_arch = "aarch64")]
unsafe fn demosaic_row_u16_neon(
    top: &[u16],
    row: &[u16],
    bottom: &[u16],
    inner_dst: &mut [u16],
    inner_px: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::aarch64::*;

    if inner_px < 8 {
        return 0;
    }
    let chroma_mask = if first_is_green {
        unsafe { vld1q_u16([0u16, 0xFFFF, 0, 0xFFFF, 0, 0xFFFF, 0, 0xFFFF].as_ptr()) }
    } else {
        unsafe { vld1q_u16([0xFFFFu16, 0, 0xFFFF, 0, 0xFFFF, 0, 0xFFFF, 0].as_ptr()) }
    };
    let chunks = inner_px / 8;
    let top_ptr = top.as_ptr();
    let row_ptr = row.as_ptr();
    let bot_ptr = bottom.as_ptr();
    let dst_ptr = inner_dst.as_mut_ptr();

    for k in 0..chunks {
        let x = 1 + k * 8;
        unsafe {
            let tl = vld1q_u16(top_ptr.add(x - 1));
            let up = vld1q_u16(top_ptr.add(x));
            let tr = vld1q_u16(top_ptr.add(x + 1));
            let left = vld1q_u16(row_ptr.add(x - 1));
            let center = vld1q_u16(row_ptr.add(x));
            let right = vld1q_u16(row_ptr.add(x + 1));
            let bl = vld1q_u16(bot_ptr.add(x - 1));
            let down = vld1q_u16(bot_ptr.add(x));
            let br = vld1q_u16(bot_ptr.add(x + 1));

            let horiz = vrhaddq_u16(left, right);
            let vert = vrhaddq_u16(up, down);
            let use_vert = vcgtq_u16(vabdq_u16(left, right), vabdq_u16(up, down));
            let g_chroma = vbslq_u16(use_vert, vert, horiz);

            let s_top_lo = vaddl_u16(vget_low_u16(tl), vget_low_u16(tr));
            let s_bot_lo = vaddl_u16(vget_low_u16(bl), vget_low_u16(br));
            let opp_lo = vrshrn_n_u32::<2>(vaddq_u32(s_top_lo, s_bot_lo));

            let s_top_hi = vaddl_high_u16(tl, tr);
            let s_bot_hi = vaddl_high_u16(bl, br);
            let opp_hi = vrshrn_n_u32::<2>(vaddq_u32(s_top_hi, s_bot_hi));
            let opp = vcombine_u16(opp_lo, opp_hi);

            let g = vbslq_u16(chroma_mask, g_chroma, center);
            let (r, b) = if red_row {
                (vbslq_u16(chroma_mask, center, horiz), vbslq_u16(chroma_mask, opp, vert))
            } else {
                (vbslq_u16(chroma_mask, opp, vert), vbslq_u16(chroma_mask, center, horiz))
            };
            vst3q_u16(dst_ptr.add(k * 24), uint16x8x3_t(r, g, b));
        }
    }
    chunks * 8
}

#[inline(always)]
fn average(a: u32, b: u32) -> u32 {
    (a + b + 1) >> 1
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_green_pixel<T: Sample>(
    pixel: &mut [T],
    center: T,
    left: u32,
    right: u32,
    up: u32,
    down: u32,
    red_row: bool,
) {
    let horizontal = average(left, right);
    let vertical = average(up, down);
    let (red, blue) = if red_row {
        (horizontal, vertical)
    } else {
        (vertical, horizontal)
    };
    pixel[0] = T::from_u32(red);
    pixel[1] = center;
    pixel[2] = T::from_u32(blue);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_chroma_pixel<T: Sample>(
    pixel: &mut [T],
    center: T,
    color: usize,
    left: u32,
    right: u32,
    up: u32,
    down: u32,
    tl: u32,
    tr: u32,
    bl: u32,
    br: u32,
) {
    let green = if left.abs_diff(right) > up.abs_diff(down) {
        average(up, down)
    } else {
        average(left, right)
    };
    let opposite = (tl + tr + bl + br + 2) >> 2;
    pixel[color] = center;
    pixel[1] = T::from_u32(green);
    pixel[2 - color] = T::from_u32(opposite);
}

fn demosaic_rows<T: Sample>(
    src: &[T],
    dst_rows: &mut [T],
    y_start: usize,
    width: usize,
    colors: [usize; 4],
    use_simd: bool,
) {
    let stride = width * 3;
    let row_count = dst_rows.len() / stride;
    for dy in 0..row_count {
        let y = y_start + dy;
        let top = &src[(y - 1) * width..y * width];
        let row = &src[y * width..(y + 1) * width];
        let bottom = &src[(y + 1) * width..(y + 2) * width];
        let output = &mut dst_rows[dy * stride..(dy + 1) * stride];
        let row_colors = &colors[(y % 2) * 2..][..2];
        let red_row = row_colors.contains(&0);
        let first_is_green = row_colors[1] == 1;
        let chroma_color = if first_is_green {
            row_colors[0]
        } else {
            row_colors[1]
        };

        let inner = &mut output[3..stride - 3];
        let inner_px = width - 2;
        let simd_done = T::demosaic_row_simd(
            top,
            row,
            bottom,
            inner,
            inner_px,
            red_row,
            first_is_green,
            use_simd,
        );
        let rem = inner_px - simd_done;
        let pairs = rem / 2;

        if first_is_green {
            for p in 0..pairs {
                let x = 1 + simd_done + p * 2;
                let out_p = &mut inner[(simd_done + p * 2) * 3..(simd_done + p * 2 + 2) * 3];
                write_green_pixel(
                    &mut out_p[..3],
                    row[x],
                    row[x - 1].to_u32(),
                    row[x + 1].to_u32(),
                    top[x].to_u32(),
                    bottom[x].to_u32(),
                    red_row,
                );
                let x2 = x + 1;
                write_chroma_pixel(
                    &mut out_p[3..6],
                    row[x2],
                    chroma_color,
                    row[x2 - 1].to_u32(),
                    row[x2 + 1].to_u32(),
                    top[x2].to_u32(),
                    bottom[x2].to_u32(),
                    top[x2 - 1].to_u32(),
                    top[x2 + 1].to_u32(),
                    bottom[x2 - 1].to_u32(),
                    bottom[x2 + 1].to_u32(),
                );
            }
            if rem % 2 == 1 {
                let x = width - 2;
                let out_p = &mut inner[(inner_px - 1) * 3..inner_px * 3];
                write_green_pixel(
                    out_p,
                    row[x],
                    row[x - 1].to_u32(),
                    row[x + 1].to_u32(),
                    top[x].to_u32(),
                    bottom[x].to_u32(),
                    red_row,
                );
            }
        } else {
            for p in 0..pairs {
                let x = 1 + simd_done + p * 2;
                let out_p = &mut inner[(simd_done + p * 2) * 3..(simd_done + p * 2 + 2) * 3];
                write_chroma_pixel(
                    &mut out_p[..3],
                    row[x],
                    chroma_color,
                    row[x - 1].to_u32(),
                    row[x + 1].to_u32(),
                    top[x].to_u32(),
                    bottom[x].to_u32(),
                    top[x - 1].to_u32(),
                    top[x + 1].to_u32(),
                    bottom[x - 1].to_u32(),
                    bottom[x + 1].to_u32(),
                );
                let x2 = x + 1;
                write_green_pixel(
                    &mut out_p[3..6],
                    row[x2],
                    row[x2 - 1].to_u32(),
                    row[x2 + 1].to_u32(),
                    top[x2].to_u32(),
                    bottom[x2].to_u32(),
                    red_row,
                );
            }
            if rem % 2 == 1 {
                let x = width - 2;
                let out_p = &mut inner[(inner_px - 1) * 3..inner_px * 3];
                write_chroma_pixel(
                    out_p,
                    row[x],
                    chroma_color,
                    row[x - 1].to_u32(),
                    row[x + 1].to_u32(),
                    top[x].to_u32(),
                    bottom[x].to_u32(),
                    top[x - 1].to_u32(),
                    top[x + 1].to_u32(),
                    bottom[x - 1].to_u32(),
                    bottom[x + 1].to_u32(),
                );
            }
        }

        output.copy_within(3..6, 0);
        output.copy_within(stride - 6..stride - 3, stride - 3);
    }
}

fn demosaic<T: Sample>(src: &[T], dst: &mut [T], width: usize, height: usize, colors: [usize; 4]) {
    if width < 3 || height < 3 {
        dst.fill(T::default());
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_simd = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    let use_simd = true;
    #[cfg(not(any(all(target_arch = "x86_64", not(target_os = "android")), target_arch = "aarch64")))]
    let use_simd = false;

    let stride = width * 3;
    let inner_rows = height - 2;
    let inner_dst = &mut dst[stride..(height - 1) * stride];

    #[cfg(not(target_os = "android"))]
    {
        if inner_rows >= 128 && width * height >= 262_144 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(inner_rows);
            if threads > 1 {
                let rows_per = inner_rows.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in inner_dst.chunks_mut(rows_per * stride).enumerate() {
                        let y_start = 1 + t_idx * rows_per;
                        scope.spawn(move || {
                            demosaic_rows(src, chunk, y_start, width, colors, use_simd);
                        });
                    }
                });
                dst.copy_within(stride..2 * stride, 0);
                dst.copy_within(
                    (height - 2) * stride..(height - 1) * stride,
                    (height - 1) * stride,
                );
                return;
            }
        }
    }

    demosaic_rows(src, inner_dst, 1, width, colors, use_simd);
    dst.copy_within(stride..2 * stride, 0);
    dst.copy_within(
        (height - 2) * stride..(height - 1) * stride,
        (height - 1) * stride,
    );
}

/// Edge-aware Bayer conversion to interleaved RGB, with 8- or 16-bit samples.
///
/// # Safety
/// The buffers must be aligned for the sample type, contiguous and disjoint,
/// and contain width * height input samples and three times as many output samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    let Some(&colors) = PATTERNS.get(pattern) else {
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
            1 if samples <= isize::MAX as usize => demosaic(
                slice::from_raw_parts(src, pixels),
                slice::from_raw_parts_mut(dst, samples),
                width,
                height,
                colors,
            ),
            2 if samples <= isize::MAX as usize / size_of::<u16>()
                && src.cast::<u16>().is_aligned()
                && dst.cast::<u16>().is_aligned() =>
            {
                demosaic(
                    slice::from_raw_parts(src.cast::<u16>(), pixels),
                    slice::from_raw_parts_mut(dst.cast::<u16>(), samples),
                    width,
                    height,
                    colors,
                )
            }
            _ => return -1,
        }
    }
    0
}

#[inline(always)]
fn malvar_pixel<T: Sample>(
    r_m2: &[T],
    r_m1: &[T],
    r_0: &[T],
    r_p1: &[T],
    r_p2: &[T],
    xm2: usize,
    xm1: usize,
    x0: usize,
    xp1: usize,
    xp2: usize,
    color: usize,
    red_row: bool,
    max_val: i32,
) -> [T; 3] {
    let c = r_0[x0].to_u32() as i32;
    let l = r_0[xm1].to_u32() as i32;
    let r = r_0[xp1].to_u32() as i32;
    let u = r_m1[x0].to_u32() as i32;
    let d = r_p1[x0].to_u32() as i32;
    let ll = r_0[xm2].to_u32() as i32;
    let rr = r_0[xp2].to_u32() as i32;
    let uu = r_m2[x0].to_u32() as i32;
    let dd = r_p2[x0].to_u32() as i32;
    let ul = r_m1[xm1].to_u32() as i32;
    let ur = r_m1[xp1].to_u32() as i32;
    let bl = r_p1[xm1].to_u32() as i32;
    let br = r_p1[xp1].to_u32() as i32;

    if color == 1 {
        let diag = ul + ur + bl + br;
        let h_val = (8 * (l + r) + 10 * c - 2 * (ll + rr + diag) + (uu + dd) + 8) >> 4;
        let v_val = (8 * (u + d) + 10 * c - 2 * (uu + dd + diag) + (ll + rr) + 8) >> 4;
        let (rv, bv) = if red_row { (h_val, v_val) } else { (v_val, h_val) };
        [
            T::from_u32(rv.clamp(0, max_val) as u32),
            r_0[x0],
            T::from_u32(bv.clamp(0, max_val) as u32),
        ]
    } else {
        let cross = uu + dd + ll + rr;
        let gv = (4 * (u + d + l + r) + 8 * c - 2 * cross + 8) >> 4;
        let ov = (4 * (ul + ur + bl + br) + 12 * c - 3 * cross + 8) >> 4;
        let g = T::from_u32(gv.clamp(0, max_val) as u32);
        let o = T::from_u32(ov.clamp(0, max_val) as u32);
        if color == 0 {
            [r_0[x0], g, o]
        } else {
            [o, g, r_0[x0]]
        }
    }
}

#[inline(always)]
pub(crate) fn reflect_cfa(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if i < 0 {
        ((-i) as usize).min(len - 1)
    } else if i as usize >= len {
        (2 * len - 2).saturating_sub(i as usize).min(len - 1)
    } else {
        i as usize
    }
}


#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn malvar_row_u16_avx2(
    r_m2: &[u16],
    r_m1: &[u16],
    r_0: &[u16],
    r_p1: &[u16],
    r_p2: &[u16],
    out_row: &mut [u16],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::x86_64::*;
    let inner = width - 4;
    let chunks = inner / 8;
    let chroma_mask = if first_is_green {
        _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1)
    } else {
        _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0)
    };
    let zero = _mm256_setzero_si256();
    let max_v = _mm256_set1_epi32(65535);
    let eight = _mm256_set1_epi32(8);

    #[inline(always)]
    unsafe fn load8_u16(ptr: *const u16) -> __m256i {
        unsafe { _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr.cast::<__m128i>())) }
    }

    for k in 0..chunks {
        let x = 2 + k * 8;
        unsafe {
            let c = load8_u16(r_0.as_ptr().add(x));
            let u = load8_u16(r_m1.as_ptr().add(x));
            let d = load8_u16(r_p1.as_ptr().add(x));
            let l = load8_u16(r_0.as_ptr().add(x - 1));
            let r = load8_u16(r_0.as_ptr().add(x + 1));
            let uu = load8_u16(r_m2.as_ptr().add(x));
            let dd = load8_u16(r_p2.as_ptr().add(x));
            let ll = load8_u16(r_0.as_ptr().add(x - 2));
            let rr = load8_u16(r_0.as_ptr().add(x + 2));
            let ul = load8_u16(r_m1.as_ptr().add(x - 1));
            let ur = load8_u16(r_m1.as_ptr().add(x + 1));
            let bl = load8_u16(r_p1.as_ptr().add(x - 1));
            let br = load8_u16(r_p1.as_ptr().add(x + 1));

            let ud = _mm256_add_epi32(u, d);
            let lr = _mm256_add_epi32(l, r);
            let uudd = _mm256_add_epi32(uu, dd);
            let llrr = _mm256_add_epi32(ll, rr);
            let cross = _mm256_add_epi32(uudd, llrr);
            let diag = _mm256_add_epi32(_mm256_add_epi32(ul, ur), _mm256_add_epi32(bl, br));

            let g_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(_mm256_add_epi32(ud, lr)), _mm256_slli_epi32::<3>(c)),
                    _mm256_slli_epi32::<1>(cross),
                ),
                eight,
            ));
            let o_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(diag), _mm256_mullo_epi32(c, _mm256_set1_epi32(12))),
                    _mm256_mullo_epi32(cross, _mm256_set1_epi32(3)),
                ),
                eight,
            ));
            let ten_c = _mm256_mullo_epi32(c, _mm256_set1_epi32(10));
            let h_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(lr)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, uudd)),
                    ),
                    llrr,
                ),
                eight,
            ));
            let v_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(ud)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, llrr)),
                    ),
                    uudd,
                ),
                eight,
            ));

            let g = _mm256_min_epi32(_mm256_max_epi32(_mm256_blendv_epi8(c, g_at_c, chroma_mask), zero), max_v);
            let (rv, bv) = if red_row {
                (_mm256_blendv_epi8(h_val, c, chroma_mask), _mm256_blendv_epi8(v_val, o_at_c, chroma_mask))
            } else {
                (_mm256_blendv_epi8(v_val, o_at_c, chroma_mask), _mm256_blendv_epi8(h_val, c, chroma_mask))
            };
            let r_cl = _mm256_min_epi32(_mm256_max_epi32(rv, zero), max_v);
            let b_cl = _mm256_min_epi32(_mm256_max_epi32(bv, zero), max_v);

            let mut r_arr = [0i32; 8];
            let mut g_arr = [0i32; 8];
            let mut b_arr = [0i32; 8];
            _mm256_storeu_si256(r_arr.as_mut_ptr().cast::<__m256i>(), r_cl);
            _mm256_storeu_si256(g_arr.as_mut_ptr().cast::<__m256i>(), g);
            _mm256_storeu_si256(b_arr.as_mut_ptr().cast::<__m256i>(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dst.add(i * 3) = r_arr[i] as u16;
                *dst.add(i * 3 + 1) = g_arr[i] as u16;
                *dst.add(i * 3 + 2) = b_arr[i] as u16;
            }
        }
    }
    chunks * 8
}

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
unsafe fn malvar_row_u8_avx2(
    r_m2: &[u8],
    r_m1: &[u8],
    r_0: &[u8],
    r_p1: &[u8],
    r_p2: &[u8],
    out_row: &mut [u8],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::x86_64::*;
    let inner = width - 4;
    let chunks = inner / 8;
    let chroma_mask = if first_is_green {
        _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1)
    } else {
        _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0)
    };
    let zero = _mm256_setzero_si256();
    let max_v = _mm256_set1_epi32(255);
    let eight = _mm256_set1_epi32(8);

    #[inline(always)]
    unsafe fn load8_u8(ptr: *const u8) -> __m256i {
        unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(ptr.cast::<__m128i>())) }
    }

    for k in 0..chunks {
        let x = 2 + k * 8;
        unsafe {
            let c = load8_u8(r_0.as_ptr().add(x));
            let u = load8_u8(r_m1.as_ptr().add(x));
            let d = load8_u8(r_p1.as_ptr().add(x));
            let l = load8_u8(r_0.as_ptr().add(x - 1));
            let r = load8_u8(r_0.as_ptr().add(x + 1));
            let uu = load8_u8(r_m2.as_ptr().add(x));
            let dd = load8_u8(r_p2.as_ptr().add(x));
            let ll = load8_u8(r_0.as_ptr().add(x - 2));
            let rr = load8_u8(r_0.as_ptr().add(x + 2));
            let ul = load8_u8(r_m1.as_ptr().add(x - 1));
            let ur = load8_u8(r_m1.as_ptr().add(x + 1));
            let bl = load8_u8(r_p1.as_ptr().add(x - 1));
            let br = load8_u8(r_p1.as_ptr().add(x + 1));

            let ud = _mm256_add_epi32(u, d);
            let lr = _mm256_add_epi32(l, r);
            let uudd = _mm256_add_epi32(uu, dd);
            let llrr = _mm256_add_epi32(ll, rr);
            let cross = _mm256_add_epi32(uudd, llrr);
            let diag = _mm256_add_epi32(_mm256_add_epi32(ul, ur), _mm256_add_epi32(bl, br));

            let g_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(_mm256_add_epi32(ud, lr)), _mm256_slli_epi32::<3>(c)),
                    _mm256_slli_epi32::<1>(cross),
                ),
                eight,
            ));
            let o_at_c = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_sub_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<2>(diag), _mm256_mullo_epi32(c, _mm256_set1_epi32(12))),
                    _mm256_mullo_epi32(cross, _mm256_set1_epi32(3)),
                ),
                eight,
            ));
            let ten_c = _mm256_mullo_epi32(c, _mm256_set1_epi32(10));
            let h_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(lr)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, uudd)),
                    ),
                    llrr,
                ),
                eight,
            ));
            let v_val = _mm256_srai_epi32::<4>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_sub_epi32(
                        _mm256_add_epi32(ten_c, _mm256_slli_epi32::<3>(ud)),
                        _mm256_slli_epi32::<1>(_mm256_add_epi32(diag, llrr)),
                    ),
                    uudd,
                ),
                eight,
            ));

            let g = _mm256_min_epi32(_mm256_max_epi32(_mm256_blendv_epi8(c, g_at_c, chroma_mask), zero), max_v);
            let (rv, bv) = if red_row {
                (_mm256_blendv_epi8(h_val, c, chroma_mask), _mm256_blendv_epi8(v_val, o_at_c, chroma_mask))
            } else {
                (_mm256_blendv_epi8(v_val, o_at_c, chroma_mask), _mm256_blendv_epi8(h_val, c, chroma_mask))
            };
            let r_cl = _mm256_min_epi32(_mm256_max_epi32(rv, zero), max_v);
            let b_cl = _mm256_min_epi32(_mm256_max_epi32(bv, zero), max_v);

            let mut r_arr = [0i32; 8];
            let mut g_arr = [0i32; 8];
            let mut b_arr = [0i32; 8];
            _mm256_storeu_si256(r_arr.as_mut_ptr().cast::<__m256i>(), r_cl);
            _mm256_storeu_si256(g_arr.as_mut_ptr().cast::<__m256i>(), g);
            _mm256_storeu_si256(b_arr.as_mut_ptr().cast::<__m256i>(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..8 {
                *dst.add(i * 3) = r_arr[i] as u8;
                *dst.add(i * 3 + 1) = g_arr[i] as u8;
                *dst.add(i * 3 + 2) = b_arr[i] as u8;
            }
        }
    }
    chunks * 8
}

#[cfg(target_arch = "aarch64")]
unsafe fn malvar_row_u16_neon(
    r_m2: &[u16],
    r_m1: &[u16],
    r_0: &[u16],
    r_p1: &[u16],
    r_p2: &[u16],
    out_row: &mut [u16],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::aarch64::*;
    let inner = width - 4;
    let chunks = inner / 4;
    let mask_arr: [u32; 4] = if first_is_green { [0, !0, 0, !0] } else { [!0, 0, !0, 0] };
    let chroma_mask = unsafe { vld1q_u32(mask_arr.as_ptr()) };
    let zero = unsafe { vdupq_n_s32(0) };
    let max_v = unsafe { vdupq_n_s32(65535) };
    let eight = unsafe { vdupq_n_s32(8) };

    #[inline(always)]
    unsafe fn load4_u16(ptr: *const u16) -> int32x4_t {
        unsafe { vreinterpretq_s32_u32(vmovl_u16(vld1_u16(ptr))) }
    }

    for k in 0..chunks {
        let x = 2 + k * 4;
        unsafe {
            let c = load4_u16(r_0.as_ptr().add(x));
            let u = load4_u16(r_m1.as_ptr().add(x));
            let d = load4_u16(r_p1.as_ptr().add(x));
            let l = load4_u16(r_0.as_ptr().add(x - 1));
            let r = load4_u16(r_0.as_ptr().add(x + 1));
            let uu = load4_u16(r_m2.as_ptr().add(x));
            let dd = load4_u16(r_p2.as_ptr().add(x));
            let ll = load4_u16(r_0.as_ptr().add(x - 2));
            let rr = load4_u16(r_0.as_ptr().add(x + 2));
            let ul = load4_u16(r_m1.as_ptr().add(x - 1));
            let ur = load4_u16(r_m1.as_ptr().add(x + 1));
            let bl = load4_u16(r_p1.as_ptr().add(x - 1));
            let br = load4_u16(r_p1.as_ptr().add(x + 1));

            let ud = vaddq_s32(u, d);
            let lr = vaddq_s32(l, r);
            let uudd = vaddq_s32(uu, dd);
            let llrr = vaddq_s32(ll, rr);
            let cross = vaddq_s32(uudd, llrr);
            let diag = vaddq_s32(vaddq_s32(ul, ur), vaddq_s32(bl, br));

            let g_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(vaddq_s32(ud, lr)), vshlq_n_s32::<3>(c)), vshlq_n_s32::<1>(cross)),
                eight,
            ));
            let o_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(diag), vmulq_n_s32(c, 12)), vmulq_n_s32(cross, 3)),
                eight,
            ));
            let ten_c = vmulq_n_s32(c, 10);
            let h_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(lr)), vshlq_n_s32::<1>(vaddq_s32(diag, uudd))), llrr),
                eight,
            ));
            let v_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(ud)), vshlq_n_s32::<1>(vaddq_s32(diag, llrr))), uudd),
                eight,
            ));

            let g = vminq_s32(vmaxq_s32(vbslq_s32(chroma_mask, g_at_c, c), zero), max_v);
            let (rv, bv) = if red_row {
                (vbslq_s32(chroma_mask, c, h_val), vbslq_s32(chroma_mask, o_at_c, v_val))
            } else {
                (vbslq_s32(chroma_mask, o_at_c, v_val), vbslq_s32(chroma_mask, c, h_val))
            };
            let r_cl = vminq_s32(vmaxq_s32(rv, zero), max_v);
            let b_cl = vminq_s32(vmaxq_s32(bv, zero), max_v);

            let mut ra = [0i32; 4];
            let mut ga = [0i32; 4];
            let mut ba = [0i32; 4];
            vst1q_s32(ra.as_mut_ptr(), r_cl);
            vst1q_s32(ga.as_mut_ptr(), g);
            vst1q_s32(ba.as_mut_ptr(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..4 {
                *dst.add(i * 3) = ra[i] as u16;
                *dst.add(i * 3 + 1) = ga[i] as u16;
                *dst.add(i * 3 + 2) = ba[i] as u16;
            }
        }
    }
    chunks * 4
}

#[cfg(target_arch = "aarch64")]
unsafe fn malvar_row_u8_neon(
    r_m2: &[u8],
    r_m1: &[u8],
    r_0: &[u8],
    r_p1: &[u8],
    r_p2: &[u8],
    out_row: &mut [u8],
    width: usize,
    red_row: bool,
    first_is_green: bool,
) -> usize {
    use core::arch::aarch64::*;
    let inner = width - 4;
    let chunks = inner / 4;
    let mask_arr: [u32; 4] = if first_is_green { [0, !0, 0, !0] } else { [!0, 0, !0, 0] };
    let chroma_mask = unsafe { vld1q_u32(mask_arr.as_ptr()) };
    let zero = unsafe { vdupq_n_s32(0) };
    let max_v = unsafe { vdupq_n_s32(255) };
    let eight = unsafe { vdupq_n_s32(8) };

    #[inline(always)]
    unsafe fn load4_u8(ptr: *const u8) -> int32x4_t {
        unsafe {
            let b = [
                i32::from(*ptr),
                i32::from(*ptr.add(1)),
                i32::from(*ptr.add(2)),
                i32::from(*ptr.add(3)),
            ];
            vld1q_s32(b.as_ptr())
        }
    }

    for k in 0..chunks {
        let x = 2 + k * 4;
        unsafe {
            let c = load4_u8(r_0.as_ptr().add(x));
            let u = load4_u8(r_m1.as_ptr().add(x));
            let d = load4_u8(r_p1.as_ptr().add(x));
            let l = load4_u8(r_0.as_ptr().add(x - 1));
            let r = load4_u8(r_0.as_ptr().add(x + 1));
            let uu = load4_u8(r_m2.as_ptr().add(x));
            let dd = load4_u8(r_p2.as_ptr().add(x));
            let ll = load4_u8(r_0.as_ptr().add(x - 2));
            let rr = load4_u8(r_0.as_ptr().add(x + 2));
            let ul = load4_u8(r_m1.as_ptr().add(x - 1));
            let ur = load4_u8(r_m1.as_ptr().add(x + 1));
            let bl = load4_u8(r_p1.as_ptr().add(x - 1));
            let br = load4_u8(r_p1.as_ptr().add(x + 1));

            let ud = vaddq_s32(u, d);
            let lr = vaddq_s32(l, r);
            let uudd = vaddq_s32(uu, dd);
            let llrr = vaddq_s32(ll, rr);
            let cross = vaddq_s32(uudd, llrr);
            let diag = vaddq_s32(vaddq_s32(ul, ur), vaddq_s32(bl, br));

            let g_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(vaddq_s32(ud, lr)), vshlq_n_s32::<3>(c)), vshlq_n_s32::<1>(cross)),
                eight,
            ));
            let o_at_c = vshrq_n_s32::<4>(vaddq_s32(
                vsubq_s32(vaddq_s32(vshlq_n_s32::<2>(diag), vmulq_n_s32(c, 12)), vmulq_n_s32(cross, 3)),
                eight,
            ));
            let ten_c = vmulq_n_s32(c, 10);
            let h_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(lr)), vshlq_n_s32::<1>(vaddq_s32(diag, uudd))), llrr),
                eight,
            ));
            let v_val = vshrq_n_s32::<4>(vaddq_s32(
                vaddq_s32(vsubq_s32(vaddq_s32(ten_c, vshlq_n_s32::<3>(ud)), vshlq_n_s32::<1>(vaddq_s32(diag, llrr))), uudd),
                eight,
            ));

            let g = vminq_s32(vmaxq_s32(vbslq_s32(chroma_mask, g_at_c, c), zero), max_v);
            let (rv, bv) = if red_row {
                (vbslq_s32(chroma_mask, c, h_val), vbslq_s32(chroma_mask, o_at_c, v_val))
            } else {
                (vbslq_s32(chroma_mask, o_at_c, v_val), vbslq_s32(chroma_mask, c, h_val))
            };
            let r_cl = vminq_s32(vmaxq_s32(rv, zero), max_v);
            let b_cl = vminq_s32(vmaxq_s32(bv, zero), max_v);

            let mut ra = [0i32; 4];
            let mut ga = [0i32; 4];
            let mut ba = [0i32; 4];
            vst1q_s32(ra.as_mut_ptr(), r_cl);
            vst1q_s32(ga.as_mut_ptr(), g);
            vst1q_s32(ba.as_mut_ptr(), b_cl);
            let dst = out_row.as_mut_ptr().add(x * 3);
            for i in 0..4 {
                *dst.add(i * 3) = ra[i] as u8;
                *dst.add(i * 3 + 1) = ga[i] as u8;
                *dst.add(i * 3 + 2) = ba[i] as u8;
            }
        }
    }
    chunks * 4
}

fn demosaic_malvar_rows<T: Sample>(
    src: &[T],
    dst_rows: &mut [T],
    y_start: usize,
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
    use_simd: bool,
) {
    let stride = width * 3;
    let row_count = dst_rows.len() / stride;
    for dy in 0..row_count {
        let y = y_start + dy;
        let ym2 = reflect_cfa(y as isize - 2, height);
        let ym1 = reflect_cfa(y as isize - 1, height);
        let yp1 = reflect_cfa(y as isize + 1, height);
        let yp2 = reflect_cfa(y as isize + 2, height);
        let r_m2 = &src[ym2 * width..(ym2 + 1) * width];
        let r_m1 = &src[ym1 * width..(ym1 + 1) * width];
        let r_0 = &src[y * width..(y + 1) * width];
        let r_p1 = &src[yp1 * width..(yp1 + 1) * width];
        let r_p2 = &src[yp2 * width..(yp2 + 1) * width];

        let out_row = &mut dst_rows[dy * stride..(dy + 1) * stride];
        let row_colors = &colors[(y % 2) * 2..][..2];
        let red_row = row_colors.contains(&0);
        let first_is_green = row_colors[0] == 1;

        for x in 0..2.min(width) {
            let rgb = malvar_pixel(
                r_m2, r_m1, r_0, r_p1, r_p2,
                reflect_cfa(x as isize - 2, width),
                reflect_cfa(x as isize - 1, width),
                x,
                reflect_cfa(x as isize + 1, width),
                reflect_cfa(x as isize + 2, width),
                row_colors[x % 2],
                red_row,
                max_val,
            );
            out_row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
        }

        if width > 4 {
            let done = T::malvar_row_simd(r_m2, r_m1, r_0, r_p1, r_p2, out_row, width, red_row, first_is_green, use_simd);
            if done < width - 4 {
                let start = 2 + done;
                for x in start..width - 2 {
                    let rgb = malvar_pixel(
                        r_m2, r_m1, r_0, r_p1, r_p2,
                        x - 2, x - 1, x, x + 1, x + 2,
                        row_colors[x % 2], red_row, max_val,
                    );
                    out_row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
                }
            }
        }

        for x in (width.saturating_sub(2)).max(2)..width {
            let rgb = malvar_pixel(
                r_m2, r_m1, r_0, r_p1, r_p2,
                reflect_cfa(x as isize - 2, width),
                reflect_cfa(x as isize - 1, width),
                x,
                reflect_cfa(x as isize + 1, width),
                reflect_cfa(x as isize + 2, width),
                row_colors[x % 2],
                red_row,
                max_val,
            );
            out_row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
        }
    }
}

fn demosaic_malvar<T: Sample>(
    src: &[T],
    dst: &mut [T],
    width: usize,
    height: usize,
    colors: [usize; 4],
    max_val: i32,
) {
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    let use_simd = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "android"))))]
    let use_simd = false;

    let stride = width * 3;
    #[cfg(not(target_os = "android"))]
    {
        if height >= 128 && width * height >= 262_144 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(height);
            if threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t_idx, chunk) in dst.chunks_mut(rows_per * stride).enumerate() {
                        let y_start = t_idx * rows_per;
                        scope.spawn(move || {
                            demosaic_malvar_rows(src, chunk, y_start, width, height, colors, max_val, use_simd);
                        });
                    }
                });
                return;
            }
        }
    }
    demosaic_malvar_rows(src, dst, 0, width, height, colors, max_val, use_simd);
}

/// 5x5 Malvar-He-Cutler (HQ Linear) Bayer conversion to interleaved RGB (8- or 16-bit).
///
/// # Safety
/// The buffers must be aligned for the sample type, contiguous and disjoint,
/// and contain width * height input samples and three times as many output samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_malvar_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    let Some(&colors) = PATTERNS.get(pattern) else {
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
            1 if samples <= isize::MAX as usize => demosaic_malvar(
                slice::from_raw_parts(src, pixels),
                slice::from_raw_parts_mut(dst, samples),
                width,
                height,
                colors,
                255,
            ),
            2 if samples <= isize::MAX as usize / size_of::<u16>()
                && src.cast::<u16>().is_aligned()
                && dst.cast::<u16>().is_aligned() =>
            {
                demosaic_malvar(
                    slice::from_raw_parts(src.cast::<u16>(), pixels),
                    slice::from_raw_parts_mut(dst.cast::<u16>(), samples),
                    width,
                    height,
                    colors,
                    65535,
                )
            }
            _ => return -1,
        }
    }
    0
}

fn unpack_mono10_rows(
    input: &[u8],
    output: &mut [u16],
    width: usize,
    stride: usize,
    row_bytes: usize,
) {
    for (row, out) in input.chunks_exact(stride).zip(output.chunks_exact_mut(width)) {
        for (packed, pixels) in row[..row_bytes]
            .chunks_exact(5)
            .zip(out.chunks_exact_mut(4))
        {
            let low = u16::from(packed[4]);
            pixels[0] = (u16::from(packed[0]) << 2) | (low & 3);
            pixels[1] = (u16::from(packed[1]) << 2) | ((low >> 2) & 3);
            pixels[2] = (u16::from(packed[2]) << 2) | ((low >> 4) & 3);
            pixels[3] = (u16::from(packed[3]) << 2) | ((low >> 6) & 3);
        }
    }
}

/// Decode the Mars/Hikrobot format that stores four high bytes followed by one
/// byte containing the four low two-bit samples.
///
/// # Safety
/// src must be valid for height * stride bytes and dst for width * height
/// aligned u16 samples. The buffers must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_unpack_mono10_v1(
    src: *const u8,
    dst: *mut u16,
    width: usize,
    height: usize,
    stride: usize,
) -> i32 {
    let Some(row_bytes) = (width / 4).checked_mul(5) else {
        return -1;
    };
    let Some(input_len) = stride.checked_mul(height) else {
        return -1;
    };
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0
        || width % 4 != 0
        || stride < row_bytes
        || src.is_null()
        || dst.is_null()
        || !dst.is_aligned()
        || input_len > isize::MAX as usize
        || pixels > isize::MAX as usize / size_of::<u16>()
    {
        return -1;
    }
    let input = unsafe { slice::from_raw_parts(src, input_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, pixels) };

    #[cfg(not(target_os = "android"))]
    {
        if height >= 128 && pixels >= 262_144 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(height);
            if threads > 1 {
                let rows_per = height.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (in_chunk, out_chunk) in input
                        .chunks(rows_per * stride)
                        .zip(output.chunks_mut(rows_per * width))
                    {
                        scope.spawn(move || {
                            unpack_mono10_rows(in_chunk, out_chunk, width, stride, row_bytes);
                        });
                    }
                });
                return 0;
            }
        }
    }

    unpack_mono10_rows(input, output, width, stride, row_bytes);
    0
}

fn bayer_cells_rows<T: Sample>(
    src: &[T],
    dst_rows: &mut [T],
    oy_start: usize,
    src_width: usize,
    out_width: usize,
    pattern: usize,
    step: usize,
) {
    let dst_stride = out_width * 3;
    let out_rows = dst_rows.len() / dst_stride;
    let stride2 = step * 2;
    for doy in 0..out_rows {
        let sy = (oy_start + doy) * stride2;
        let r0 = &src[sy * src_width..(sy + 1) * src_width];
        let r1 = &src[(sy + 1) * src_width..(sy + 2) * src_width];
        let out_row = &mut dst_rows[doy * dst_stride..(doy + 1) * dst_stride];
        for ox in 0..out_width {
            let sx = ox * stride2;
            let (a, b, c, d) = (
                r0[sx].to_u32(),
                r0[sx + 1].to_u32(),
                r1[sx].to_u32(),
                r1[sx + 1].to_u32(),
            );
            let (r, g, bl) = match pattern {
                0 => (a, (b + c) >> 1, d),
                1 => (d, (b + c) >> 1, a),
                2 => (b, (a + d) >> 1, c),
                _ => (c, (a + d) >> 1, b),
            };
            let base = ox * 3;
            out_row[base] = T::from_u32(r);
            out_row[base + 1] = T::from_u32(g);
            out_row[base + 2] = T::from_u32(bl);
        }
    }
}

/// Downsample 2x2 Bayer cells into RGB with step `cell_step` (8- or 16-bit).
///
/// # Safety
/// `src` must contain `width * height` samples and `dst` must contain `out_h * out_w * 3`
/// samples, aligned for `u16` when `sample_bytes == 2`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_bayer_cells_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    cell_step: usize,
    sample_bytes: usize,
) -> i32 {
    if pattern >= 4 || src.is_null() || dst.is_null() || width < 2 || height < 2 {
        return -1;
    }
    let even_w = width & !1;
    let even_h = height & !1;
    let step = cell_step.max(1);
    let out_w = (even_w / 2).div_ceil(step);
    let out_h = (even_h / 2).div_ceil(step);
    let Some(src_pixels) = width.checked_mul(height) else {
        return -1;
    };
    let Some(dst_samples) = out_w.checked_mul(out_h).and_then(|p| p.checked_mul(3)) else {
        return -1;
    };

    let run = |s_u8: Option<&[u8]>, d_u8: Option<&mut [u8]>, s_u16: Option<&[u16]>, d_u16: Option<&mut [u16]>| {
        let dst_stride = out_w * 3;
        match (s_u8, d_u8, s_u16, d_u16) {
            (Some(s), Some(d), _, _) => {
                #[cfg(not(target_os = "android"))]
                if out_h >= 128 && out_w * out_h >= 65_536 {
                    let threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8)
                        .min(out_h);
                    if threads > 1 {
                        let rows_per = out_h.div_ceil(threads);
                        std::thread::scope(|scope| {
                            for (t_idx, chunk) in d.chunks_mut(rows_per * dst_stride).enumerate() {
                                let oy_start = t_idx * rows_per;
                                scope.spawn(move || {
                                    bayer_cells_rows(s, chunk, oy_start, width, out_w, pattern, step);
                                });
                            }
                        });
                        return;
                    }
                }
                bayer_cells_rows(s, d, 0, width, out_w, pattern, step);
            }
            (_, _, Some(s), Some(d)) => {
                #[cfg(not(target_os = "android"))]
                if out_h >= 128 && out_w * out_h >= 65_536 {
                    let threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(8)
                        .min(out_h);
                    if threads > 1 {
                        let rows_per = out_h.div_ceil(threads);
                        std::thread::scope(|scope| {
                            for (t_idx, chunk) in d.chunks_mut(rows_per * dst_stride).enumerate() {
                                let oy_start = t_idx * rows_per;
                                scope.spawn(move || {
                                    bayer_cells_rows(s, chunk, oy_start, width, out_w, pattern, step);
                                });
                            }
                        });
                        return;
                    }
                }
                bayer_cells_rows(s, d, 0, width, out_w, pattern, step);
            }
            _ => {}
        }
    };

    unsafe {
        match sample_bytes {
            1 if dst_samples <= isize::MAX as usize => {
                run(
                    Some(slice::from_raw_parts(src, src_pixels)),
                    Some(slice::from_raw_parts_mut(dst, dst_samples)),
                    None,
                    None,
                );
            }
            2 if dst_samples <= isize::MAX as usize / size_of::<u16>()
                && src.cast::<u16>().is_aligned()
                && dst.cast::<u16>().is_aligned() =>
            {
                run(
                    None,
                    None,
                    Some(slice::from_raw_parts(src.cast::<u16>(), src_pixels)),
                    Some(slice::from_raw_parts_mut(dst.cast::<u16>(), dst_samples)),
                );
            }
            _ => return -1,
        }
    }
    0
}

#[inline(always)]
fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if i < 0 {
        ((-i - 1) as usize) % len
    } else if i as usize >= len {
        let over = i as usize - len;
        (len - 1).saturating_sub(over % len)
    } else {
        i as usize
    }
}

#[inline(always)]
fn median9(mut v: [f32; 9]) -> f32 {
    for i in 1..9 {
        let key = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > key {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = key;
    }
    v[4]
}

#[inline(always)]
fn cfa_median_at(src: &[f32], width: usize, height: usize, y: usize, x: usize) -> f32 {
    let py = y % 2;
    let px = x % 2;
    let cy = y / 2;
    let cx = x / 2;
    let ch_h = (height - py).div_ceil(2);
    let ch_w = (width - px).div_ceil(2);
    let mut vals = [0.0f32; 9];
    let mut k = 0;
    for dy in -1..=1isize {
        let ry = reflect_idx(cy as isize + dy, ch_h) * 2 + py;
        let row = &src[ry * width..(ry + 1) * width];
        for dx in -1..=1isize {
            let rx = reflect_idx(cx as isize + dx, ch_w) * 2 + px;
            vals[k] = row[rx];
            k += 1;
        }
    }
    median9(vals)
}

fn dpc_rows(
    src: &[f32],
    dst_rows: &mut [f32],
    y_start: usize,
    width: usize,
    height: usize,
    abs_thr: f32,
    rel_thr: f32,
) -> usize {
    let mut fixed = 0usize;
    let row_count = dst_rows.len() / width;
    for dy_local in 0..row_count {
        let y = y_start + dy_local;
        let py = y % 2;
        let cy = y / 2;
        let ch_h = (height - py).div_ceil(2);
        let ry_m1 = reflect_idx(cy as isize - 1, ch_h) * 2 + py;
        let ry_p1 = reflect_idx(cy as isize + 1, ch_h) * 2 + py;
        let r_top = &src[ry_m1 * width..(ry_m1 + 1) * width];
        let r_mid = &src[y * width..(y + 1) * width];
        let r_bot = &src[ry_p1 * width..(ry_p1 + 1) * width];
        let out_row = &mut dst_rows[dy_local * width..(dy_local + 1) * width];

        for x in 0..width {
            let px = x % 2;
            let cx = x / 2;
            let ch_w = (width - px).div_ceil(2);
            let rx_m1 = reflect_idx(cx as isize - 1, ch_w) * 2 + px;
            let rx_p1 = reflect_idx(cx as isize + 1, ch_w) * 2 + px;

            let n0 = r_top[rx_m1];
            let n1 = r_top[x];
            let n2 = r_top[rx_p1];
            let n3 = r_mid[rx_m1];
            let center = r_mid[x];
            let n5 = r_mid[rx_p1];
            let n6 = r_bot[rx_m1];
            let n7 = r_bot[x];
            let n8 = r_bot[rx_p1];

            let mn = n0.min(n1).min(n2).min(n3).min(n5).min(n6).min(n7).min(n8);
            let mx = n0.max(n1).max(n2).max(n3).max(n5).max(n6).max(n7).max(n8);

            let thr_hi = abs_thr.max(rel_thr * mx);
            let thr_lo = abs_thr.max(rel_thr * mn);
            if center > mx + thr_hi || center < mn - thr_lo {
                out_row[x] = median9([n0, n1, n2, n3, center, n5, n6, n7, n8]);
                fixed += 1;
            } else {
                out_row[x] = center;
            }
        }
    }
    fixed
}

/// Defect pixel correction on a 2D Bayer plane in float32.
///
/// # Safety
/// `src` and `dst` must be valid, aligned and disjoint for `width * height` `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_dpc_v1(
    src: *const f32,
    dst: *mut f32,
    width: usize,
    height: usize,
    white_level: f32,
    abs_thr_10bit: f32,
    rel_thr: f32,
    defect_ys: *const i32,
    defect_xs: *const i32,
    defect_count: usize,
    out_fixed: *mut usize,
) -> i32 {
    if src.is_null()
        || dst.is_null()
        || !src.is_aligned()
        || !dst.is_aligned()
        || !white_level.is_finite()
        || white_level <= 0.0
    {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 || pixels > isize::MAX as usize / size_of::<f32>() {
        return -1;
    }
    let src_slice = unsafe { slice::from_raw_parts(src, pixels) };
    let dst_slice = unsafe { slice::from_raw_parts_mut(dst, pixels) };
    let abs_thr = abs_thr_10bit * white_level / 1023.0;

    let mut fixed: usize;
    #[cfg(not(target_os = "android"))]
    {
        if height >= 128 && pixels >= 262_144 {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(height);
            if threads > 1 {
                let rows_per = height.div_ceil(threads);
                let counts: std::vec::Vec<usize> = std::thread::scope(|scope| {
                    let mut handles = std::vec::Vec::with_capacity(threads);
                    for (t_idx, chunk) in dst_slice.chunks_mut(rows_per * width).enumerate() {
                        let y_start = t_idx * rows_per;
                        handles.push(scope.spawn(move || {
                            dpc_rows(src_slice, chunk, y_start, width, height, abs_thr, rel_thr)
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap_or(0)).collect()
                });
                fixed = counts.into_iter().sum();
            } else {
                fixed = dpc_rows(src_slice, dst_slice, 0, width, height, abs_thr, rel_thr);
            }
        } else {
            fixed = dpc_rows(src_slice, dst_slice, 0, width, height, abs_thr, rel_thr);
        }
    }
    #[cfg(target_os = "android")]
    {
        fixed = dpc_rows(src_slice, dst_slice, 0, width, height, abs_thr, rel_thr);
    }

    if defect_count > 0 && !defect_ys.is_null() && !defect_xs.is_null() {
        let ys = unsafe { slice::from_raw_parts(defect_ys, defect_count) };
        let xs = unsafe { slice::from_raw_parts(defect_xs, defect_count) };
        for (&y_i, &x_i) in ys.iter().zip(xs.iter()) {
            if y_i >= 0 && x_i >= 0 {
                let (y, x) = (y_i as usize, x_i as usize);
                if y < height && x < width {
                    let idx = y * width + x;
                    let med = cfa_median_at(src_slice, width, height, y, x);
                    if dst_slice[idx] == src_slice[idx] && dst_slice[idx] != med {
                        fixed += 1;
                    }
                    dst_slice[idx] = med;
                }
            }
        }
    }

    if !out_fixed.is_null() {
        unsafe { *out_fixed = fixed };
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demosaic_rejects_unaligned_u16_and_bad_args() {
        let raw = [0u8; 64];
        let mut out = [0u8; 192];
        unsafe {
            assert_eq!(
                mars_isp_demosaic_v1(raw.as_ptr().add(1), out.as_mut_ptr(), 4, 4, 0, 2),
                -1
            );
            assert_eq!(mars_isp_demosaic_v1(raw.as_ptr(), out.as_mut_ptr(), 4, 4, 9, 1), -1);
            assert_eq!(mars_isp_demosaic_v1(raw.as_ptr(), out.as_mut_ptr(), 4, 4, 0, 4), -1);
        }
    }

    #[test]
    fn demosaic_u8_all_patterns_and_small_dims() {
        let small = [10u8; 4];
        let mut small_out = [99u8; 12];
        unsafe {
            assert_eq!(
                mars_isp_demosaic_v1(small.as_ptr(), small_out.as_mut_ptr(), 2, 2, 0, 1),
                0
            );
        }
        assert!(small_out.iter().all(|&v| v == 0));

        // 5x5 uniform green, red, blue checks on all 4 patterns
        let (w, h) = (5, 5);
        for pat in 0..4 {
            let mut bayer = vec![0u8; w * h];
            let colors = PATTERNS[pat];
            for y in 0..h {
                for x in 0..w {
                    let c = colors[(y % 2) * 2 + (x % 2)];
                    bayer[y * w + x] = match c {
                        0 => 200,
                        1 => 120,
                        _ => 40,
                    };
                }
            }
            let mut rgb = vec![0u8; w * h * 3];
            unsafe {
                assert_eq!(
                    mars_isp_demosaic_v1(bayer.as_ptr(), rgb.as_mut_ptr(), w, h, pat, 1),
                    0
                );
            }
            for px in rgb.chunks_exact(3) {
                assert_eq!(px, &[200, 120, 40], "pattern {pat}");
            }
        }
    }

    #[test]
    fn demosaic_u16_edge_aware_green() {
        let (w, h) = (5, 5);
        let mut bayer = vec![100u16; w * h];
        // Center (2, 2) in RGGB is Red; horizontal neighbors (1,2) and (3,2) have strong edge
        bayer[2 * w + 1] = 100;
        bayer[2 * w + 3] = 500;
        bayer[1 * w + 2] = 200;
        bayer[3 * w + 2] = 200;
        let mut rgb = vec![0u16; w * h * 3];
        unsafe {
            assert_eq!(
                mars_isp_demosaic_v1(
                    bayer.as_ptr().cast::<u8>(),
                    rgb.as_mut_ptr().cast::<u8>(),
                    w,
                    h,
                    0,
                    2
                ),
                0
            );
        }
        let center = (2 * w + 2) * 3;
        assert_eq!(rgb[center], 100);
        // Should pick vertical green (200) since |100 - 500| > |200 - 200|
        assert_eq!(rgb[center + 1], 200);
    }

    #[test]
    fn unpack_mono10_with_padding() {
        // 4 pixels + 2 padding bytes = 7 bytes/row, 2 rows
        let src = [
            10u8, 20, 30, 40, 0b11_10_01_00, 0xAA, 0xBB,
            50u8, 60, 70, 80, 0b00_01_10_11, 0xCC, 0xDD,
        ];
        let mut dst = [0u16; 8];
        unsafe {
            assert_eq!(mars_isp_unpack_mono10_v1(src.as_ptr(), dst.as_mut_ptr(), 4, 2, 7), 0);
        }
        assert_eq!(
            dst,
            [
                (10 << 2) | 0,
                (20 << 2) | 1,
                (30 << 2) | 2,
                (40 << 2) | 3,
                (50 << 2) | 3,
                (60 << 2) | 2,
                (70 << 2) | 1,
                (80 << 2) | 0,
            ]
        );
    }

    #[test]
    fn bayer_cells_u8_u16_and_step() {
        // 4x4 RGGB: two 2x2 cells per row, 2 rows of cells
        let src = [
            100u8, 40, 200, 60,
            60, 20, 80, 30,
            10, 50, 20, 70,
            50, 80, 70, 90,
        ];
        let mut dst = [0u8; 2 * 2 * 3];
        unsafe {
            assert_eq!(mars_isp_bayer_cells_v1(src.as_ptr(), dst.as_mut_ptr(), 4, 4, 0, 1, 1), 0);
        }
        assert_eq!(&dst[0..3], &[100, 50, 20]); // cell (0,0): R=100, G=(40+60)/2=50, B=20
        assert_eq!(&dst[3..6], &[200, 70, 30]); // cell (0,1): R=200, G=(60+80)/2=70, B=30
        assert_eq!(&dst[6..9], &[10, 50, 80]);

        let mut dst_step2 = [0u8; 3];
        unsafe {
            assert_eq!(mars_isp_bayer_cells_v1(src.as_ptr(), dst_step2.as_mut_ptr(), 4, 4, 0, 2, 1), 0);
        }
        assert_eq!(&dst_step2, &[100, 50, 20]);

        let src16: [u16; 16] = src.map(|v| u16::from(v) * 4);
        let mut dst16 = [0u16; 12];
        unsafe {
            assert_eq!(
                mars_isp_bayer_cells_v1(
                    src16.as_ptr().cast::<u8>(),
                    dst16.as_mut_ptr().cast::<u8>(),
                    4,
                    4,
                    0,
                    1,
                    2,
                ),
                0
            );
        }
        assert_eq!(&dst16[0..3], &[400, 200, 80]);
    }

    #[test]
    fn dpc_fixes_hot_cold_and_static_defects() {
        let (w, h) = (8, 8);
        let mut src = vec![200.0f32; w * h];
        src[2 * w + 2] = 950.0; // hot pixel
        src[4 * w + 4] = 5.0;   // cold pixel
        src[0] = 200.0;         // static defect at (0,0) with neighbor value 200
        let mut dst = vec![0.0f32; w * h];
        let mut fixed = 0usize;
        let dys = [2i32, 0];
        let dxs = [2i32, 0];
        unsafe {
            assert_eq!(
                mars_isp_dpc_v1(
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    w,
                    h,
                    1023.0,
                    12.0,
                    0.30,
                    dys.as_ptr(),
                    dxs.as_ptr(),
                    2,
                    &mut fixed,
                ),
                0
            );
        }
        assert_eq!(fixed, 2);
        assert_eq!(dst[2 * w + 2], 200.0);
        assert_eq!(dst[4 * w + 4], 200.0);
    }

    #[test]
    fn demosaic_simd_matches_scalar_on_odd_widths() {
        for (w, h) in [(37usize, 19usize), (65, 33)] {
            let src8: Vec<u8> = (0..w * h).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let src16: Vec<u16> = (0..w * h).map(|i| ((i * 257 + 19) & 0x3FF) as u16).collect();
            for pat in 0..4 {
                let colors = PATTERNS[pat];
                let mut dst_simd8 = vec![0u8; w * h * 3];
                let mut dst_scal8 = vec![0u8; w * h * 3];
                demosaic_rows(&src8, &mut dst_simd8[w * 3..(h - 1) * w * 3], 1, w, colors, true);
                demosaic_rows(&src8, &mut dst_scal8[w * 3..(h - 1) * w * 3], 1, w, colors, false);
                assert_eq!(dst_simd8, dst_scal8, "u8 pat={pat} {w}x{h}");

                let mut dst_simd16 = vec![0u16; w * h * 3];
                let mut dst_scal16 = vec![0u16; w * h * 3];
                demosaic_rows(&src16, &mut dst_simd16[w * 3..(h - 1) * w * 3], 1, w, colors, true);
                demosaic_rows(&src16, &mut dst_scal16[w * 3..(h - 1) * w * 3], 1, w, colors, false);
                assert_eq!(dst_simd16, dst_scal16, "u16 pat={pat} {w}x{h}");
            }
        }
    }

    #[test]
    fn demosaic_malvar_u8_u16_all_patterns_uniform_colors() {
        let (w, h) = (12, 10);
        for pat in 0..4 {
            let colors = PATTERNS[pat];
            let mut bayer8 = vec![0u8; w * h];
            let mut bayer16 = vec![0u16; w * h];
            for y in 0..h {
                for x in 0..w {
                    let c = colors[(y % 2) * 2 + (x % 2)];
                    let v = match c {
                        0 => 180,
                        1 => 110,
                        _ => 60,
                    };
                    bayer8[y * w + x] = v;
                    bayer16[y * w + x] = u16::from(v) * 16;
                }
            }
            let mut rgb8 = vec![0u8; w * h * 3];
            let mut rgb16 = vec![0u16; w * h * 3];
            unsafe {
                assert_eq!(mars_isp_demosaic_malvar_v1(bayer8.as_ptr(), rgb8.as_mut_ptr(), w, h, pat, 1), 0);
                assert_eq!(
                    mars_isp_demosaic_malvar_v1(
                        bayer16.as_ptr().cast::<u8>(),
                        rgb16.as_mut_ptr().cast::<u8>(),
                        w,
                        h,
                        pat,
                        2,
                    ),
                    0
                );
            }
            for px in rgb8.chunks_exact(3) {
                assert_eq!(px, &[180, 110, 60], "u8 pat={pat}");
            }
            for px in rgb16.chunks_exact(3) {
                assert_eq!(px, &[180 * 16, 110 * 16, 60 * 16], "u16 pat={pat}");
            }
        }
    }
}
