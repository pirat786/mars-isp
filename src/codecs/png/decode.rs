use super::filters::paeth_predictor;
use core::ffi::c_void;

pub(crate) fn decode_png_bytes(data: &[u8]) -> Option<(Vec<u8>, usize, usize, usize, usize)> {
    use std::io::Read;

    if data.len() < 8 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut pos = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut have_ihdr = false;
    let mut plte: &[u8] = &[];
    let mut idat_chunks: Vec<&[u8]> = Vec::new();
    let mut idat_total = 0usize;

    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
        let ctype = &data[pos + 4..pos + 8];
        let payload_start = pos + 8;
        let payload_end = payload_start.checked_add(len)?;
        let crc_end = payload_end.checked_add(4)?;
        if crc_end > data.len() {
            return None;
        }
        let payload = &data[payload_start..payload_end];
        match ctype {
            b"IHDR" => {
                if have_ihdr || pos != 8 || payload.len() != 13 {
                    return None;
                }
                w = u32::from_be_bytes(payload[0..4].try_into().ok()?) as usize;
                h = u32::from_be_bytes(payload[4..8].try_into().ok()?) as usize;
                bit_depth = payload[8];
                color_type = payload[9];
                if w == 0 || h == 0 || payload[10] != 0 || payload[11] != 0 || payload[12] != 0 {
                    return None;
                }
                if !matches!((color_type, bit_depth), (0 | 2 | 4 | 6, 8 | 16) | (3, 8)) {
                    return None;
                }
                have_ihdr = true;
            }
            b"PLTE" => plte = payload,
            b"IDAT" => {
                idat_chunks.push(payload);
                idat_total = idat_total.checked_add(payload.len())?;
            }
            b"IEND" => break,
            _ => {}
        }
        pos = crc_end;
    }
    if !have_ihdr || idat_total == 0 {
        return None;
    }

    let raw_ch = match color_type {
        0 | 3 => 1usize,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return None,
    };
    let sample_bytes = usize::from(bit_depth / 8);
    let bpp = raw_ch * sample_bytes;
    let row_bytes = w.checked_mul(bpp)?;
    let expected_raw = row_bytes.checked_add(1)?.checked_mul(h)?;

    let mut raw = vec![0u8; expected_raw];
    if idat_chunks.len() == 1 {
        let mut decoder = flate2::read::ZlibDecoder::new(idat_chunks[0]);
        decoder.read_exact(&mut raw).ok()?;
    } else {
        let mut joined = Vec::with_capacity(idat_total);
        for c in idat_chunks {
            joined.extend_from_slice(c);
        }
        let mut decoder = flate2::read::ZlibDecoder::new(joined.as_slice());
        decoder.read_exact(&mut raw).ok()?;
    }

    let mut pixels = vec![0u8; row_bytes.checked_mul(h)?];
    for y in 0..h {
        let src_row = &raw[y * (row_bytes + 1)..(y + 1) * (row_bytes + 1)];
        let ftype = src_row[0];
        let filt = &src_row[1..];
        let dst_off = y * row_bytes;
        let (prev_rows, cur_rows) = pixels.split_at_mut(dst_off);
        let cur = &mut cur_rows[..row_bytes];
        let prev = if y > 0 { &prev_rows[dst_off - row_bytes..] } else { &[] };

        match ftype {
            0 => cur.copy_from_slice(filt),
            1 => {
                cur[..bpp].copy_from_slice(&filt[..bpp]);
                for i in bpp..row_bytes {
                    cur[i] = filt[i].wrapping_add(cur[i - bpp]);
                }
            }
            2 => {
                if y == 0 {
                    cur.copy_from_slice(filt);
                } else {
                    #[allow(unused_mut)]
                    let mut i = 0usize;
                    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
                    if crate::has_avx2() && row_bytes >= 32 {
                        unsafe {
                            use core::arch::x86_64::*;
                            while i + 32 <= row_bytes {
                                let fv = _mm256_loadu_si256(filt.as_ptr().add(i).cast());
                                let pv = _mm256_loadu_si256(prev.as_ptr().add(i).cast());
                                _mm256_storeu_si256(cur.as_mut_ptr().add(i).cast(), _mm256_add_epi8(fv, pv));
                                i += 32;
                            }
                        }
                    }
                    for j in i..row_bytes {
                        cur[j] = filt[j].wrapping_add(prev[j]);
                    }
                }
            }
            3 => {
                if y == 0 {
                    cur[..bpp].copy_from_slice(&filt[..bpp]);
                    for i in bpp..row_bytes {
                        cur[i] = filt[i].wrapping_add(cur[i - bpp] >> 1);
                    }
                } else {
                    for i in 0..bpp {
                        cur[i] = filt[i].wrapping_add(prev[i] >> 1);
                    }
                    for i in bpp..row_bytes {
                        let avg = ((u16::from(cur[i - bpp]) + u16::from(prev[i])) >> 1) as u8;
                        cur[i] = filt[i].wrapping_add(avg);
                    }
                }
            }
            4 => {
                if y == 0 {
                    cur[..bpp].copy_from_slice(&filt[..bpp]);
                    for i in bpp..row_bytes {
                        cur[i] = filt[i].wrapping_add(cur[i - bpp]);
                    }
                } else {
                    for i in 0..bpp {
                        cur[i] = filt[i].wrapping_add(prev[i]);
                    }
                    for i in bpp..row_bytes {
                        cur[i] = filt[i].wrapping_add(paeth_predictor(cur[i - bpp], prev[i], prev[i - bpp]));
                    }
                }
            }
            _ => return None,
        }
    }

    if sample_bytes == 2 {
        #[cfg(target_endian = "little")]
        for pair in pixels.chunks_exact_mut(2) {
            pair.swap(0, 1);
        }
    }

    match color_type {
        3 => {
            if plte.len() < 3 || plte.len() % 3 != 0 {
                return None;
            }
            let n_entries = plte.len() / 3;
            let mut rgb = vec![0u8; w.checked_mul(h)?.checked_mul(3)?];
            for (i, &idx) in pixels.iter().enumerate() {
                let ci = usize::from(idx);
                if ci >= n_entries {
                    return None;
                }
                rgb[i * 3..i * 3 + 3].copy_from_slice(&plte[ci * 3..ci * 3 + 3]);
            }
            Some((rgb, w, h, 3, 1))
        }
        4 => {
            let out_bytes = w.checked_mul(h)?.checked_mul(4)?.checked_mul(sample_bytes)?;
            let mut rgba = vec![0u8; out_bytes];
            for (src_px, dst_px) in pixels.chunks_exact(2 * sample_bytes).zip(rgba.chunks_exact_mut(4 * sample_bytes)) {
                let (g, a) = src_px.split_at(sample_bytes);
                dst_px[0..sample_bytes].copy_from_slice(g);
                dst_px[sample_bytes..2 * sample_bytes].copy_from_slice(g);
                dst_px[2 * sample_bytes..3 * sample_bytes].copy_from_slice(g);
                dst_px[3 * sample_bytes..4 * sample_bytes].copy_from_slice(a);
            }
            Some((rgba, w, h, 4, sample_bytes))
        }
        _ => Some((pixels, w, h, raw_ch, sample_bytes)),
    }
}

/// Decode PNG bytes (8/16-bit Gray/RGB/RGBA/GA/Palette) and deliver raw pixels to `visitor`.
///
/// # Safety
/// `data` must be valid for `len` bytes, and `visitor` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_decode_png_v1(
    data: *const u8,
    len: usize,
    visitor: crate::ImageDecodeVisitor,
    context: *mut c_void,
) -> i32 {
    let Some(visit) = visitor else { return -1 };
    let Some(bytes) = (unsafe { crate::ffi_slice(data, len) }) else {
        return -1;
    };
    let Some((pixels, w, h, ch, sb)) = decode_png_bytes(bytes) else {
        return -2;
    };
    unsafe { visit(pixels.as_ptr(), pixels.len(), w, h, ch, sb, context) };
    0
}
