#![cfg(not(target_os = "android"))]

use call_camera_isp::*;

fn samples(n: usize) -> Vec<u16> {
    let mut state = 42u32;
    (0..n).map(|_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 16) as u16
    }).collect()
}

#[test]
fn median_matches_sorted_windows() {
    for w in [1, 2, 3, 10, 17, 18, 33, 34, 65, 103] {
        for h in [1, 5] {
            for ch in [1, 3, 4] {
                let src = samples(w * h * ch);
                let bytes: Vec<_> = src.iter().map(|&v| v as u8).collect();
                for k in [3usize, 5] {
                    let mut wide = vec![0u16; src.len()];
                    let mut narrow = vec![0u8; src.len()];
                    unsafe {
                        assert_eq!(mars_isp_median_blur_v1(
                            src.as_ptr().cast(), wide.as_mut_ptr().cast(), w, h, ch, 2, k,
                        ), 0);
                        assert_eq!(mars_isp_median_blur_v1(
                            bytes.as_ptr(), narrow.as_mut_ptr(), w, h, ch, 1, k,
                        ), 0);
                    }
                    for i in 0..src.len() {
                        let x = i / ch % w;
                        let y = i / ch / w;
                        let mut window = Vec::new();
                        for dy in 0..k {
                            for dx in 0..k {
                                let yy = (y + dy).saturating_sub(k / 2).min(h - 1);
                                let xx = (x + dx).saturating_sub(k / 2).min(w - 1);
                                window.push(src[(yy * w + xx)*ch + i % ch]);
                            }
                        }
                        window.sort_unstable();
                        assert_eq!(wide[i], window[k * k / 2]);
                        window.sort_unstable_by_key(|&v| v as u8);
                        assert_eq!(narrow[i], window[k * k / 2] as u8);
                    }
                }
            }
        }
    }
}

#[test]
fn rgb_filter_preserves_rounding_and_channel_stride() {
    let kernel = [0.0, 0.25, 0.0, -0.5, 0.75, 0.5, 0.0, 0.0, 0.0];
    for ch in [3, 4] {
        for w in 1..40 {
            let src: Vec<_> = samples(w * ch * 3).into_iter().map(|v| v as u8).collect();
            let mut out = vec![0; src.len()];
            unsafe {
                assert_eq!(mars_isp_filter2d_v1(
                    src.as_ptr(), out.as_mut_ptr(), w, 3, ch, 1, kernel.as_ptr(), 3, 3,
                ), 0);
            }
            for i in 0..src.len() {
                let x = i / ch % w;
                let top = if i < w * ch { i } else { i - w * ch };
                let l = if x == 0 { i } else { i - ch };
                let r = if x + 1 == w { i } else { i + ch };
                let expected = 0.25 * src[top] as f32 - 0.5 * src[l] as f32 + 0.75 * src[i] as f32 + 0.5 * src[r] as f32;
                assert_eq!(out[i], expected.round() as u8);
            }
        }
    }
}

#[test]
fn histogram_and_masks_handle_partial_chunks() {
    let n = 524_309;
    let src = samples(n * 3);
    let mut bins = vec![99; 65537];
    let mut expected = vec![0; bins.len()];
    for &v in &src { expected[v as usize] += 1; }
    let mut out = vec![0; n];
    let lo = [200.25, 8000., 0.];
    let hi = [25000.75, 65535., 32000.];
    unsafe {
        assert_eq!(mars_isp_histogram_v1(
            src.as_ptr().cast(), src.len(), 2, bins.as_mut_ptr(), bins.len(),
        ), 0);
        assert_eq!(mars_isp_in_range_v1(
            src.as_ptr().cast(), out.as_mut_ptr(), n, 3, 2, lo.as_ptr(), hi.as_ptr(),
        ), 0);
    }
    assert_eq!(bins, expected);
    for (px, mask) in src.chunks_exact(3).zip(out) {
        let ok = (0..3).all(|c| (lo[c]..=hi[c]).contains(&(px[c] as f32)));
        assert_eq!(mask, if ok { 255 } else { 0 });
    }
}

#[test]
fn dpc_integer_and_float_outputs_agree_on_thresholds() {
    let (w, h) = (103, 37);
    let src = samples(w * h);
    let mut ints = vec![0u16; src.len()];
    let mut floats = vec![0f32; src.len()];
    for (abs, rel) in [(0.0, 0.0), (12.75, 0.1), (102.5, 0.99999)] {
        let mut a = 0;
        let mut b = 0;
        unsafe {
            assert_eq!(mars_isp_dpc_u16_v1(
                src.as_ptr(), ints.as_mut_ptr(), w, h, 65535.0, abs, rel,
                std::ptr::null(), std::ptr::null(), 0, &mut a,
            ), 0);
            assert_eq!(mars_isp_dpc_u16_to_f32_v1(
                src.as_ptr(), floats.as_mut_ptr(), w, h, 65535.0, abs, rel,
                std::ptr::null(), std::ptr::null(), 0, &mut b,
            ), 0);
        }
        assert_eq!(a, b);
        assert!(ints.iter().zip(&floats).all(|(&x, &y)| f32::from(x) == y));
    }
}

#[test]
fn channel_roundtrip_preserves_every_sample() {
    let n = 524_309;
    for ch in [3, 4] {
        let src = samples(n * ch);
        let mut out = vec![0u16; src.len()];
        let mut planes = vec![vec![0u16; n]; ch];
        let ptrs: Vec<*mut u8> = planes.iter_mut().map(|p| p.as_mut_ptr().cast()).collect();
        unsafe {
            assert_eq!(mars_isp_split_channels_v1(
                src.as_ptr().cast(), ptrs.as_ptr(), n, ch, 2,
            ), 0);
        }
        for (c, plane) in planes.iter().enumerate() {
            assert!(src.iter().skip(c).step_by(ch).eq(plane));
        }
        let ptrs: Vec<*const u8> = planes.iter().map(|p| p.as_ptr().cast()).collect();
        unsafe {
            assert_eq!(mars_isp_merge_channels_v1(
                ptrs.as_ptr(), out.as_mut_ptr().cast(), n, ch, 2,
            ), 0);
        }
        assert_eq!(src, out);
    }
}

#[test]
fn weighted_rounds_and_saturates_like_scalar() {
    let a = samples(103);
    let b: Vec<_> = a.iter().rev().copied().collect();
    let mut dst = vec![0u16; a.len()];
    for (alpha, beta, bias) in [(0.25, 0.75, 0.5), (-1.0, 2.0, -0.5), (0.0, 0.0, 0.49999997)] {
        unsafe {
            assert_eq!(mars_isp_add_weighted_v1(
                a.as_ptr().cast(), b.as_ptr().cast(), dst.as_mut_ptr().cast(),
                a.len(), alpha, beta, bias, 2,
            ), 0);
        }
        for i in 0..a.len() {
            let v = f32::from(a[i]) * alpha + f32::from(b[i]) * beta + bias;
            assert_eq!(dst[i], v.round() as u16);
        }
    }
}
