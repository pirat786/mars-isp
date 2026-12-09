use core::{mem::size_of, slice};
use super::{PATTERNS, Sample};

#[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn demosaic_row_u8_avx2(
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
pub(super) unsafe fn demosaic_row_u16_avx2(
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
pub(super) unsafe fn demosaic_row_u8_neon(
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
pub(super) unsafe fn demosaic_row_u16_neon(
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

#[inline(always)]
fn demosaic_single_row<T: Sample>(
    src: &[T],
    width: usize,
    y: usize,
    colors: [usize; 4],
    output: &mut [T],
    use_simd: bool,
) {
    let stride = width * 3;
    let top = &src[(y - 1) * width..y * width];
    let row = &src[y * width..(y + 1) * width];
    let bottom = &src[(y + 1) * width..(y + 2) * width];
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

#[cfg(not(target_os = "android"))]
pub(crate) fn demosaic_u8_single_row(
    src: &[u8],
    width: usize,
    height: usize,
    y: usize,
    pattern: usize,
    output: &mut [u8],
    use_simd: bool,
) -> bool {
    let Some(&colors) = PATTERNS.get(pattern) else {
        return false;
    };
    if width < 3 || height < 3 {
        output.fill(0);
        return true;
    }
    let cy = y.clamp(1, height - 2);
    demosaic_single_row(src, width, cy, colors, output, use_simd);
    true
}

pub(super) fn demosaic_rows<T: Sample>(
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
        let output = &mut dst_rows[dy * stride..(dy + 1) * stride];
        demosaic_single_row(src, width, y_start + dy, colors, output, use_simd);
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

    crate::parallel_rows_mut(inner_dst, stride, inner_rows, width * height, 262_144, |dy, chunk| {
        demosaic_rows(src, chunk, 1 + dy, width, colors, use_simd);
    });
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

