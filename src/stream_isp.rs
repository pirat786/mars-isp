#[cfg(target_arch = "aarch64")]
use crate::neon;
use crate::{parallel_rows_mut, parallel_threads};

#[inline(always)]
unsafe fn apply_isp_chunk(
    src: *const u8,
    dst: *mut u8,
    pixels: usize,
    matrix: &[i16; 9],
    wb: &[[u8; 256]; 3],
    tone: &[u8; 256],
) {
    #[cfg(target_arch = "aarch64")]
    let processed = unsafe { neon::apply(src, dst, pixels, matrix, wb, tone) };
    #[cfg(not(target_arch = "aarch64"))]
    let processed = 0;

    let [m0, m1, m2, m3, m4, m5, m6, m7, m8] = matrix.map(i32::from);
    let wb0 = &wb[0];
    let wb1 = &wb[1];
    let wb2 = &wb[2];

    for i in processed..pixels {
        unsafe {
            let input = src.add(3 * i);
            let output = dst.add(3 * i);
            let r = i32::from(wb0[usize::from(*input)]);
            let g = i32::from(wb1[usize::from(*input.add(1))]);
            let b = i32::from(wb2[usize::from(*input.add(2))]);
            let c0 = ((r * m0 + g * m1 + b * m2 + 512) >> 10).clamp(0, 255) as usize;
            let c1 = ((r * m3 + g * m4 + b * m5 + 512) >> 10).clamp(0, 255) as usize;
            let c2 = ((r * m6 + g * m7 + b * m8 + 512) >> 10).clamp(0, 255) as usize;
            *output = tone[c0];
            *output.add(1) = tone[c1];
            *output.add(2) = tone[c2];
        }
    }
}

/// Apply three channel-major WB tables, a row-major Q10 matrix and a tone table.
///
/// # Safety
/// `src` and `dst` must be valid for `pixels * 3` bytes and either identical
/// or disjoint. `matrix`, `wb` and `tone` must point to immutable arrays of
/// 9, 768 and 256 elements, disjoint from the destination.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call_camera_isp_apply_v1(
    src: *const u8,
    dst: *mut u8,
    pixels: usize,
    matrix: *const [i16; 9],
    wb: *const [[u8; 256]; 3],
    tone: *const [u8; 256],
) {
    if pixels == 0
        || src.is_null()
        || dst.is_null()
        || matrix.is_null()
        || wb.is_null()
        || tone.is_null()
    {
        return;
    }
    let (matrix, wb, tone) = unsafe { (&*matrix, &*wb, &*tone) };
    #[cfg(not(target_os = "android"))]
    {
        let n_threads = parallel_threads(pixels, pixels, 262_144);
        if n_threads > 1 {
            let src_base = src as usize;
            let dst_base = dst as usize;
            let chunk = pixels.div_ceil(n_threads);
            std::thread::scope(|s| {
                for t in 0..n_threads {
                    let start = t * chunk;
                    if start >= pixels {
                        break;
                    }
                    let count = (pixels - start).min(chunk);
                    let s_ptr = src_base + start * 3;
                    let d_ptr = dst_base + start * 3;
                    s.spawn(move || unsafe {
                        apply_isp_chunk(s_ptr as *const u8, d_ptr as *mut u8, count, matrix, wb, tone);
                    });
                }
            });
            return;
        }
    }
    unsafe { apply_isp_chunk(src, dst, pixels, matrix, wb, tone) };
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_isp_pixel(
    px: [u8; 3],
    m: &[i32; 9],
    wb: &[[u8; 256]; 3],
    tone: &[u8; 256],
) -> [u8; 3] {
    let r = i32::from(wb[0][usize::from(px[0])]);
    let g = i32::from(wb[1][usize::from(px[1])]);
    let b = i32::from(wb[2][usize::from(px[2])]);
    let c0 = ((r * m[0] + g * m[1] + b * m[2] + 512) >> 10).clamp(0, 255) as usize;
    let c1 = ((r * m[3] + g * m[4] + b * m[5] + 512) >> 10).clamp(0, 255) as usize;
    let c2 = ((r * m[6] + g * m[7] + b * m[8] + 512) >> 10).clamp(0, 255) as usize;
    [tone[c0], tone[c1], tone[c2]]
}

/// Apply WB, Q10 matrix, tone LUT and optional horizontal/vertical flip in one pass.
///
/// # Safety
/// `src` and `dst` must be valid for `width * height * 3` bytes and either identical
/// or disjoint. `matrix`, `wb` and `tone` must be valid, non-null and disjoint from `dst`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_apply_flipped_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    hflip: i32,
    vflip: i32,
    matrix: *const [i16; 9],
    wb: *const [[u8; 256]; 3],
    tone: *const [u8; 256],
) -> i32 {
    if src.is_null() || dst.is_null() || matrix.is_null() || wb.is_null() || tone.is_null() {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 {
        return 0;
    }
    let Some(bytes) = pixels.checked_mul(3) else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }
    if hflip == 0 && vflip == 0 {
        unsafe { call_camera_isp_apply_v1(src, dst, pixels, matrix, wb, tone) };
        return 0;
    }
    let (matrix, wb, tone) = unsafe { (&*matrix, &*wb, &*tone) };
    let m = matrix.map(i32::from);
    let hf = hflip != 0;
    let vf = vflip != 0;

    if core::ptr::eq(src, dst) {
        let buf = unsafe { core::slice::from_raw_parts_mut(dst, bytes) };
        if hf && vf {
            let half = pixels / 2;
            for i in 0..half {
                let j = pixels - 1 - i;
                let a = [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]];
                let b = [buf[j * 3], buf[j * 3 + 1], buf[j * 3 + 2]];
                let oa = apply_isp_pixel(b, &m, wb, tone);
                let ob = apply_isp_pixel(a, &m, wb, tone);
                buf[i * 3..i * 3 + 3].copy_from_slice(&oa);
                buf[j * 3..j * 3 + 3].copy_from_slice(&ob);
            }
            if pixels % 2 == 1 {
                let i = half;
                let a = [buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]];
                let oa = apply_isp_pixel(a, &m, wb, tone);
                buf[i * 3..i * 3 + 3].copy_from_slice(&oa);
            }
        } else if vf {
            let row_bytes = width * 3;
            for y in 0..height / 2 {
                let my = height - 1 - y;
                let (top, bot) = buf.split_at_mut(my * row_bytes);
                let r1 = &mut top[y * row_bytes..(y + 1) * row_bytes];
                let r2 = &mut bot[..row_bytes];
                for x in 0..width {
                    let o = x * 3;
                    let a = [r1[o], r1[o + 1], r1[o + 2]];
                    let b = [r2[o], r2[o + 1], r2[o + 2]];
                    let oa = apply_isp_pixel(b, &m, wb, tone);
                    let ob = apply_isp_pixel(a, &m, wb, tone);
                    r1[o..o + 3].copy_from_slice(&oa);
                    r2[o..o + 3].copy_from_slice(&ob);
                }
            }
            if height % 2 == 1 {
                let y = height / 2;
                let r = &mut buf[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..width {
                    let o = x * 3;
                    let a = [r[o], r[o + 1], r[o + 2]];
                    let oa = apply_isp_pixel(a, &m, wb, tone);
                    r[o..o + 3].copy_from_slice(&oa);
                }
            }
        } else {
            // hflip only, in-place
            let row_bytes = width * 3;
            for row in buf.chunks_exact_mut(row_bytes) {
                for x in 0..width / 2 {
                    let mx = width - 1 - x;
                    let o1 = x * 3;
                    let o2 = mx * 3;
                    let a = [row[o1], row[o1 + 1], row[o1 + 2]];
                    let b = [row[o2], row[o2 + 1], row[o2 + 2]];
                    let oa = apply_isp_pixel(b, &m, wb, tone);
                    let ob = apply_isp_pixel(a, &m, wb, tone);
                    row[o1..o1 + 3].copy_from_slice(&oa);
                    row[o2..o2 + 3].copy_from_slice(&ob);
                }
                if width % 2 == 1 {
                    let o = (width / 2) * 3;
                    let a = [row[o], row[o + 1], row[o + 2]];
                    let oa = apply_isp_pixel(a, &m, wb, tone);
                    row[o..o + 3].copy_from_slice(&oa);
                }
            }
        }
        return 0;
    }

    let src_slice = unsafe { core::slice::from_raw_parts(src, bytes) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, bytes) };
    let row_bytes = width * 3;

    let process_rows = |dst_rows: &mut [u8], y_start: usize| {
        for (dy, dst_row) in dst_rows.chunks_exact_mut(row_bytes).enumerate() {
            let y = y_start + dy;
            let sy = if vf { height - 1 - y } else { y };
            let src_row = &src_slice[sy * row_bytes..(sy + 1) * row_bytes];
            if hf {
                for x in 0..width {
                    let sx = width - 1 - x;
                    let px = [src_row[sx * 3], src_row[sx * 3 + 1], src_row[sx * 3 + 2]];
                    let out_px = apply_isp_pixel(px, &m, wb, tone);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&out_px);
                }
            } else {
                for x in 0..width {
                    let px = [src_row[x * 3], src_row[x * 3 + 1], src_row[x * 3 + 2]];
                    let out_px = apply_isp_pixel(px, &m, wb, tone);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&out_px);
                }
            }
        }
    };

    parallel_rows_mut(dst_slice, row_bytes, height, pixels, 262_144, |y0, chunk| {
        process_rows(chunk, y0);
    });
    0
}

/// Fused Bayer8 edge-aware demosaic + WB + Q10 matrix + tone LUT + flip in one pass.
///
/// # Safety
/// `bayer` must be valid for `width * height` bytes, `dst` must be valid and disjoint
/// for `width * height * 3` bytes, and `matrix`, `wb`, `tone` must be valid and non-null.
#[cfg(not(target_os = "android"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_bayer8_stream_v1(
    bayer: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    hflip: i32,
    vflip: i32,
    matrix: *const [i16; 9],
    wb: *const [[u8; 256]; 3],
    tone: *const [u8; 256],
) -> i32 {
    if bayer.is_null() || dst.is_null() || matrix.is_null() || wb.is_null() || tone.is_null() {
        return -1;
    }
    if pattern > 3 {
        return -1;
    }
    let Some(pixels) = width.checked_mul(height) else {
        return -1;
    };
    if pixels == 0 {
        return 0;
    }
    let Some(bytes) = pixels.checked_mul(3) else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }

    let bayer_slice = unsafe { core::slice::from_raw_parts(bayer, pixels) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst, bytes) };
    let (matrix, wb, tone) = unsafe { (&*matrix, &*wb, &*tone) };
    let m = matrix.map(i32::from);
    let hf = hflip != 0;
    let vf = vflip != 0;
    let row_bytes = width * 3;

    #[cfg(target_arch = "x86_64")]
    let use_simd = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    let use_simd = true;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let use_simd = false;

    let process_chunk = |y0: usize, chunk: &mut [u8]| {
        let mut tmp_row = vec![0u8; row_bytes];
        for (dy, dst_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            let y = y0 + dy;
            let sy = if vf { height - 1 - y } else { y };
            crate::bayer::demosaic_u8_single_row(
                bayer_slice,
                width,
                height,
                sy,
                pattern,
                &mut tmp_row,
                use_simd,
            );
            if hf {
                for x in 0..width {
                    let sx = width - 1 - x;
                    let px = [tmp_row[sx * 3], tmp_row[sx * 3 + 1], tmp_row[sx * 3 + 2]];
                    let out_px = apply_isp_pixel(px, &m, wb, tone);
                    dst_row[x * 3..x * 3 + 3].copy_from_slice(&out_px);
                }
            } else {
                unsafe { apply_isp_chunk(tmp_row.as_ptr(), dst_row.as_mut_ptr(), width, matrix, wb, tone) };
            }
        }
    };

    let threads = parallel_threads(height, pixels, 262_144).min(4);
    if threads > 1 && row_bytes > 0 {
        let rows_per = height.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t_idx, chunk) in dst_slice.chunks_mut(rows_per * row_bytes).enumerate() {
                let y0 = t_idx * rows_per;
                scope.spawn(move || process_chunk(y0, chunk));
            }
        });
    } else {
        process_chunk(0, dst_slice);
    }
    0
}

#[cfg(all(test, not(target_os = "android")))]
mod tests {
    use super::*;

    #[test]
    fn bayer8_stream_matches_demosaic_plus_apply() {
        let (w, h) = (40, 24);
        let bayer: Vec<u8> = (0..w * h).map(|i| ((i * 37 + 13) & 255) as u8).collect();
        let matrix: [i16; 9] = [1314, 90, -380, -410, 1949, -515, -80, -451, 1554];
        let mut wb = [[0u8; 256]; 3];
        let mut tone = [0u8; 256];
        for i in 0..256 {
            wb[0][i] = ((i * 3 / 2).min(255)) as u8;
            wb[1][i] = i as u8;
            wb[2][i] = ((i * 7 / 4).min(255)) as u8;
            tone[i] = ((i as f32 / 255.0).powf(0.45) * 255.0).round() as u8;
        }
        for (hf, vf) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let mut rgb = vec![0u8; w * h * 3];
            let mut ref_out = vec![0u8; w * h * 3];
            let mut fused_out = vec![0u8; w * h * 3];
            unsafe {
                assert_eq!(crate::bayer::mars_isp_demosaic_v1(bayer.as_ptr(), rgb.as_mut_ptr(), w, h, 0, 1), 0);
                assert_eq!(mars_isp_apply_flipped_v1(rgb.as_ptr(), ref_out.as_mut_ptr(), w, h, hf, vf, &matrix, &wb, &tone), 0);
                assert_eq!(mars_isp_bayer8_stream_v1(bayer.as_ptr(), fused_out.as_mut_ptr(), w, h, 0, hf, vf, &matrix, &wb, &tone), 0);
            }
            assert_eq!(fused_out, ref_out, "mismatch for hflip={hf} vflip={vf}");
        }
    }
}
