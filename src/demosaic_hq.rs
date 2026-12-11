//! High-quality Bayer demosaicing algorithms: RCD (Ratio Corrected Demosaicing) and AHD (Adaptive Homogeneity-Directed).
use core::mem::size_of;
use core::slice;

use crate::bayer::{Sample, bayer_colors};
use rcd::rcd_band;
use ahd::ahd_band;

const BAND_ROWS: usize = 256;

#[inline(always)]
pub(super) fn clamp_i32(v: i32, hi: i32) -> i32 {
    v.clamp(0, hi)
}

#[inline(always)]
pub(super) fn clamp_f32_to_u32(v: f32, max_val: i32) -> u32 {
    (v + 0.5).clamp(0.0, max_val as f32) as u32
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
    let threads = crate::parallel_threads(height, pixels, 131_072);
    if threads > 1 {
        let rows_per = height.div_ceil(threads).max(BAND_ROWS.min(height));
        let band_elems = rows_per * stride;
        let slots: Vec<std::sync::Mutex<Option<(usize, &mut [T])>>> = dst
            .chunks_mut(band_elems)
            .enumerate()
            .map(|(b_idx, chunk)| std::sync::Mutex::new(Some((b_idx * rows_per, chunk))))
            .collect();
        crate::parallel_for(slots.len(), threads, |b_idx| {
            if let Ok(mut g) = slots[b_idx].lock() {
                if let Some((y0, chunk)) = g.take() {
                    let y1 = (y0 + chunk.len() / stride).min(height);
                    band_fn(src, chunk, y0, y1, width, height, colors, max_val);
                }
            }
        });
        return;
    }
    band_fn(src, dst, 0, height, width, height, colors, max_val);
}

pub(super) fn demosaic_hq_abi(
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

mod rcd;
mod ahd;

pub use rcd::mars_isp_demosaic_rcd_v1;
pub use ahd::mars_isp_demosaic_ahd_v1;

mod tests {
    #[allow(unused_imports)]
    use super::{bayer_colors, mars_isp_demosaic_ahd_v1, mars_isp_demosaic_rcd_v1};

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
