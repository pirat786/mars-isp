use core::slice;
use super::Sample;
#[cfg(test)]
use super::{
    PATTERNS, ea_demosaic::demosaic_rows, mars_isp_demosaic_malvar_v1, mars_isp_demosaic_v1,
    mars_isp_dpc_v1,
};

fn unpack_mono10_rows(
    input: &[u8],
    output: &mut [u16],
    width: usize,
    stride: usize,
    row_bytes: usize,
) {
    for (row, out) in input.chunks_exact(stride).zip(output.chunks_exact_mut(width)) {
        for (packed, pixels) in row[..row_bytes]
            .as_chunks::<5>().0.iter()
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
        || !width.is_multiple_of(4)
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

    crate::parallel_zip_rows(input, output, stride, width, height, pixels, 262_144, |_, in_chunk, out_chunk| {
        unpack_mono10_rows(in_chunk, out_chunk, width, stride, row_bytes);
    });
    0
}

// Packed little-endian bit streams restart at bit zero on every row.
// The final sample may end partway through the last byte.
fn unpack_lsb<const BITS: usize>(row: &[u8], dst: &mut [u16]) {
    let mut pending = 0u32;
    let mut available = 0;
    let mut bytes = row.iter();
    for pixel in dst {
        while available < BITS {
            pending |= u32::from(*bytes.next().unwrap()) << available;
            available += 8;
        }
        *pixel = (pending & ((1 << BITS) - 1)) as u16;
        pending >>= BITS;
        available -= BITS;
    }
}

fn unpack_row(format: u32, row: &[u8], dst: &mut [u16]) {
    match format {
        10 => unpack_mono10_rows(row, dst, dst.len(), row.len(), row.len()),
        12 => {
            for (p, d) in row.as_chunks::<3>().0.iter().zip(dst.as_chunks_mut::<2>().0) {
                d[0] = (u16::from(p[0]) << 4) | u16::from(p[2] & 15);
                d[1] = (u16::from(p[1]) << 4) | u16::from(p[2] >> 4);
            }
        }
        14 => {
            for (p, d) in row.as_chunks::<7>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
                let low = u32::from_le_bytes([p[4], p[5], p[6], 0]);
                for i in 0..4 {
                    d[i] = (u16::from(p[i]) << 6) | ((low >> (6 * i)) & 63) as u16;
                }
            }
        }
        112 => {
            let (chunks, rem_in) = row.as_chunks::<3>();
            let pairs = chunks.len().min(dst.len() / 2);
            for (p, d) in chunks[..pairs].iter().zip(dst[..pairs * 2].as_chunks_mut::<2>().0) {
                d[0] = u16::from(p[0]) | (u16::from(p[1] & 0x0F) << 8);
                d[1] = (u16::from(p[1]) >> 4) | (u16::from(p[2]) << 4);
            }
            if pairs * 2 < dst.len() {
                let consumed = pairs * 3;
                let tail_in = if consumed < row.len() { &row[consumed..] } else { rem_in };
                unpack_lsb::<12>(tail_in, &mut dst[pairs * 2..]);
            }
        }
        114 => {
            let (chunks, rem_in) = row.as_chunks::<7>();
            let quads = chunks.len().min(dst.len() / 4);
            for (p, d) in chunks[..quads].iter().zip(dst[..quads * 4].as_chunks_mut::<4>().0) {
                let w = u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], 0]);
                d[0] = (w & 0x3FFF) as u16;
                d[1] = ((w >> 14) & 0x3FFF) as u16;
                d[2] = ((w >> 28) & 0x3FFF) as u16;
                d[3] = ((w >> 42) & 0x3FFF) as u16;
            }
            if quads * 4 < dst.len() {
                let consumed = quads * 7;
                let tail_in = if consumed < row.len() { &row[consumed..] } else { rem_in };
                unpack_lsb::<14>(tail_in, &mut dst[quads * 4..]);
            }
        }
        _ => unreachable!(),
    }
}

/// Decode packed Bayer rows. The last row need not include trailing padding.
/// # Safety
/// src and dst must cover the declared byte and u16 sample counts respectively.
/// The caller must exclusively own the output for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_unpack_raw_v1(
    src: *const u8, src_bytes: usize, dst: *mut u16, dst_samples: usize,
    width: usize, height: usize, stride: usize, format: u32,
) -> i32 {
    let Some(pixels) = crate::checked_samples(width, height, 1) else { return -1 };
    let bits = match format {
        10 | 14 if width.is_multiple_of(4) => format,
        12 if width.is_multiple_of(2) => 12,
        112 | 114 => format - 100,
        _ => return -1,
    };
    let Some(row_bits) = width.checked_mul(bits as usize) else { return -1 };
    let row_bytes = row_bits.div_ceil(8);
    let Some(len) = (height - 1).checked_mul(stride).and_then(|v| v.checked_add(row_bytes)) else {
        return -1;
    };
    if stride < row_bytes || src_bytes < len || dst_samples < pixels {
        return -1;
    }
    let Some(dst_bytes) = pixels.checked_mul(2) else { return -1 };
    let Some(end_in) = (src as usize).checked_add(len) else { return -1 };
    let Some(end_out) = (dst as usize).checked_add(dst_bytes) else { return -1 };
    if (src as usize) < end_out && (dst as usize) < end_in {
        return -1;
    }
    let Some(input) = (unsafe { crate::ffi_slice(src, len) }) else { return -1 };
    let Some(output) = (unsafe { crate::ffi_slice_mut(dst, pixels) }) else { return -1 };
    crate::parallel_rows_mut(output, width, height, pixels, 262_144, |y0, block| {
        for (dy, dst) in block.chunks_exact_mut(width).enumerate() {
            let start = (y0 + dy) * stride;
            unpack_row(format, &input[start..start + row_bytes], dst);
        }
    });
    0
}

#[cfg(test)]
#[test]
fn packed_raw_checks_bounds_before_writing() {
    let src = [0x12u8, 0xab, 0xc3, 0xff, 0xfe, 0, 0xff, 0xf0];
    let mut dst = [99u16; 4];
    let p = dst.as_mut_ptr();
    unsafe {
        for (n, cap, stride, format) in [(7, 4, 5, 12), (8, 3, 5, 12), (8, 4, 2, 12),
                                         (8, 4, usize::MAX, 12), (8, 4, 5, 14), (8, 4, 5, 9)] {
            assert_eq!(mars_isp_unpack_raw_v1(src.as_ptr(), n, p, cap, 2, 2, stride, format), -1);
        }
        assert_eq!(mars_isp_unpack_raw_v1(p.cast(), 8, p, 4, 2, 2, 5, 12), -1);
        assert_eq!(dst, [99; 4]);
        assert_eq!(mars_isp_unpack_raw_v1(src.as_ptr(), 8, p, 4, 2, 2, 5, 12), 0);
    }
    assert_eq!(dst, [0x123, 0xabc, 0, 4095]);
}

#[cfg(test)]
#[test]
fn block_raw12le_raw14le_match_bitstream() {
    let bytes: Vec<u8> = (0u8..=255).cycle().take(64).collect();
    for width in [1usize, 2, 3, 4, 5, 7, 16, 17] {
        let mut expected12 = vec![0u16; width];
        let mut actual12 = vec![0u16; width];
        let row_bytes12 = (width * 12).div_ceil(8);
        unpack_lsb::<12>(&bytes[..row_bytes12], &mut expected12);
        unpack_row(112, &bytes[..row_bytes12], &mut actual12);
        assert_eq!(actual12, expected12, "raw12le width={width}");

        let mut expected14 = vec![0u16; width];
        let mut actual14 = vec![0u16; width];
        let row_bytes14 = (width * 14).div_ceil(8);
        unpack_lsb::<14>(&bytes[..row_bytes14], &mut expected14);
        unpack_row(114, &bytes[..row_bytes14], &mut actual14);
        assert_eq!(actual14, expected14, "raw14le width={width}");
    }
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
        let [(ry, rx), (gry, grx), (gby, gbx), (by, bx)] =
            super::cfa_offsets(pattern).unwrap_or(super::CFA_OFFSETS[0]);
        for ox in 0..out_width {
            let sx = ox * stride2;
            let cell = [
                [r0[sx].to_u32(), r0[sx + 1].to_u32()],
                [r1[sx].to_u32(), r1[sx + 1].to_u32()],
            ];
            let r = cell[ry][rx];
            let g = (cell[gry][grx] + cell[gby][gbx]) >> 1;
            let bl = cell[by][bx];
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

    let run_typed = |s: &[u8], d: &mut [u8]| {
        let dst_stride = out_w * 3;
        crate::parallel_rows_mut(d, dst_stride, out_h, out_w * out_h, 65_536, |oy_start, chunk| {
            bayer_cells_rows(s, chunk, oy_start, width, out_w, pattern, step);
        });
    };
    let run_typed_u16 = |s: &[u16], d: &mut [u16]| {
        let dst_stride = out_w * 3;
        crate::parallel_rows_mut(d, dst_stride, out_h, out_w * out_h, 65_536, |oy_start, chunk| {
            bayer_cells_rows(s, chunk, oy_start, width, out_w, pattern, step);
        });
    };

    unsafe {
        match sample_bytes {
            1 => {
                let (Some(s), Some(d)) = (
                    crate::ffi_slice(src, src_pixels),
                    crate::ffi_slice_mut(dst, dst_samples),
                ) else {
                    return -1;
                };
                run_typed(s, d);
            }
            2 => {
                let (Some(s), Some(d)) = (
                    crate::ffi_slice(src.cast::<u16>(), src_pixels),
                    crate::ffi_slice_mut(dst.cast::<u16>(), dst_samples),
                ) else {
                    return -1;
                };
                run_typed_u16(s, d);
            }
            _ => return -1,
        }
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
