//! Image filtering primitives: separable Gaussian blur, 3x3 Sobel,
//! separable morphological erode/dilate, and Richardson-Lucy deconvolution.


#[inline]
pub(super) fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    let mut x = i;
    while x < 0 || x >= n {
        if x < 0 {
            x = -x - 1;
        }
        if x >= n {
            x = 2 * n - 1 - x;
        }
    }
    x as usize
}

/// Build normalized 1D Gaussian kernel (`OpenCV`-compatible radius: `ceil(3*sigma)`).
use super::{blur_edges, morph_denoise};

pub use blur_edges::{mars_isp_gaussian_blur_v1, mars_isp_richardson_lucy_v1, mars_isp_sobel_v1};
pub use morph_denoise::{mars_isp_morph_v1, mars_isp_noise_sigma_v1, mars_isp_temporal_denoise_bgra_v1};

#[cfg(test)]
mod tests {
    use super::{blur_edges::gaussian_blur_f32_plane, *};

    #[test]
    fn test_gaussian_blur_constant_plane_preserved() {
        let w = 32_u32;
        let h = 24_u32;
        let src = vec![128_u8; (w * h) as usize];
        let mut dst = vec![0_u8; (w * h) as usize];
        let rc = unsafe { mars_isp_gaussian_blur_v1(src.as_ptr(), dst.as_mut_ptr(), w, h, 1, 1.5, 1) };
        assert_eq!(rc, 0);
        assert!(dst.iter().all(|&v| v == 128));
    }

    #[test]
    fn test_gaussian_blur_f32_smooths_impulse() {
        let w = 15_usize;
        let h = 15_usize;
        let mut src = vec![0.0_f32; w * h];
        src[7 * w + 7] = 100.0;
        let mut dst = vec![0.0_f32; w * h];
        let rc = unsafe {
            mars_isp_gaussian_blur_v1(
                src.as_ptr() as *const u8,
                dst.as_mut_ptr() as *mut u8,
                w as u32,
                h as u32,
                1,
                1.2,
                4,
            )
        };
        assert_eq!(rc, 0);
        assert!(dst[7 * w + 7] < 50.0 && dst[7 * w + 7] > 5.0);
        let sum: f32 = dst.iter().sum();
        assert!((sum - 100.0).abs() < 1e-3, "sum={sum}");
    }

    #[test]
    fn test_sobel_linear_ramp() {
        let w = 16_usize;
        let h = 12_usize;
        let mut src = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                src[y * w + x] = (x as f32) * 3.0 + (y as f32) * 5.0;
            }
        }
        let mut gx = vec![0.0_f32; w * h];
        let mut gy = vec![0.0_f32; w * h];
        let rc = unsafe {
            mars_isp_sobel_v1(
                src.as_ptr() as *const u8,
                gx.as_mut_ptr(),
                gy.as_mut_ptr(),
                w as u32,
                h as u32,
                4,
            )
        };
        assert_eq!(rc, 0);
        // Interior gradient is 8 * slope
        assert!((gx[5 * w + 8] - 24.0).abs() < 1e-4);
        assert!((gy[5 * w + 8] - 40.0).abs() < 1e-4);
    }

    #[test]
    fn test_morph_erode_dilate_u8() {
        let w = 9_usize;
        let h = 9_usize;
        let mut src = vec![10_u8; w * h];
        src[4 * w + 4] = 200;
        let mut dil = vec![0_u8; w * h];
        let mut ero = vec![0_u8; w * h];

        assert_eq!(
            unsafe { mars_isp_morph_v1(src.as_ptr(), dil.as_mut_ptr(), w as u32, h as u32, 3, 1, 1) },
            0
        );
        assert_eq!(dil[3 * w + 3], 200);
        assert_eq!(dil[5 * w + 5], 200);
        assert_eq!(dil[0], 10);

        assert_eq!(
            unsafe { mars_isp_morph_v1(dil.as_ptr(), ero.as_mut_ptr(), w as u32, h as u32, 3, 0, 1) },
            0
        );
        // Dilated 3x3 block eroded back by 3x3 restores center peak
        assert_eq!(ero[4 * w + 4], 200);
        assert_eq!(ero[3 * w + 3], 10);
    }

    #[test]
    fn test_richardson_lucy_sharpens_blurred_spot() {
        let w = 21_usize;
        let h = 21_usize;
        let mut clean = vec![10.0_f32; w * h];
        clean[10 * w + 10] = 200.0;
        let mut blurred = vec![0.0_f32; w * h];
        gaussian_blur_f32_plane(&clean, &mut blurred, w, h, 1.3);

        let mut deconv = vec![0.0_f32; w * h];
        let rc = unsafe {
            mars_isp_richardson_lucy_v1(
                blurred.as_ptr(),
                deconv.as_mut_ptr(),
                w as u32,
                h as u32,
                1.3,
                12,
            )
        };
        assert_eq!(rc, 0);
        assert!(deconv[10 * w + 10] > blurred[10 * w + 10] * 1.5);
    }

    #[test]
    fn test_temporal_denoise_bgra_static_and_motion() {
        let (w, h) = (16usize, 16usize);
        let prev = vec![100u8; w * h * 4];
        let mut cur = vec![104u8; w * h * 4];
        // High-contrast moving block at top-left (0..4, 0..4)
        for y in 0..4 {
            for x in 0..4 {
                let p = (y * w + x) * 4;
                cur[p] = 200;
                cur[p + 1] = 200;
                cur[p + 2] = 200;
            }
        }
        let mut out = vec![0u8; w * h * 4];
        let rc = unsafe {
            mars_isp_temporal_denoise_bgra_v1(
                cur.as_ptr(),
                prev.as_ptr(),
                out.as_mut_ptr(),
                w,
                h,
                0.25,
                10,
            )
        };
        assert_eq!(rc, 0);
        // Moving block copied directly
        assert_eq!(out[0], 200);
        // Far static block blended: 0.75 * 100 + 0.25 * 104 = 101
        let far = (12 * w + 12) * 4;
        assert_eq!(out[far], 101);
    }
}
