//! Additional RAW/ISP filters: CFA hot-pixel MAD filter, Bayer Anscombe denoiser,
//! luma despeckle+sharpen, and 2D per-channel LSC mesh.

mod calibration;

pub(super) trait Median8Sample: Ord + Copy {
    fn abs_diff(self, other: Self) -> Self;
    fn avg2(a: Self, b: Self) -> Self;
    fn to_f32(self) -> f32;
}

impl Median8Sample for u16 {
    #[inline(always)]
    fn abs_diff(self, other: Self) -> Self {
        u16::abs_diff(self, other)
    }
    #[inline(always)]
    fn avg2(a: Self, b: Self) -> Self {
        ((u32::from(a) + u32::from(b) + 1) >> 1) as u16
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

impl Median8Sample for u8 {
    #[inline(always)]
    fn abs_diff(self, other: Self) -> Self {
        u8::abs_diff(self, other)
    }
    #[inline(always)]
    fn avg2(a: Self, b: Self) -> Self {
        ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

#[inline(always)]
pub(super) fn median8<T: Median8Sample>(mut v: [T; 8]) -> T {
    #[inline(always)]
    fn cmp_swap<T: Ord + Copy>(v: &mut [T; 8], a: usize, b: usize) {
        let va = v[a];
        let vb = v[b];
        v[a] = va.min(vb);
        v[b] = va.max(vb);
    }
    cmp_swap(&mut v, 0, 1);
    cmp_swap(&mut v, 2, 3);
    cmp_swap(&mut v, 4, 5);
    cmp_swap(&mut v, 6, 7);

    cmp_swap(&mut v, 0, 2);
    cmp_swap(&mut v, 1, 3);
    cmp_swap(&mut v, 4, 6);
    cmp_swap(&mut v, 5, 7);

    cmp_swap(&mut v, 1, 2);
    cmp_swap(&mut v, 5, 6);

    cmp_swap(&mut v, 0, 4);
    cmp_swap(&mut v, 1, 5);
    cmp_swap(&mut v, 2, 6);
    cmp_swap(&mut v, 3, 7);

    cmp_swap(&mut v, 2, 4);
    cmp_swap(&mut v, 3, 5);

    cmp_swap(&mut v, 3, 4);
    T::avg2(v[3], v[4])
}

pub(super) fn cfa_subplanes_process<T, S, F, G, H>(
    buf: &mut [T],
    width: usize,
    height: usize,
    to_sub: F,
    process_sub: G,
    from_sub: H,
) where
    T: Copy + Send + Sync,
    S: Send,
    F: Fn(T) -> S + Sync,
    G: Fn(&[S], usize, usize) -> Vec<S> + Sync,
    H: Fn(S) -> T + Sync,
{
    let process_phase = |oy: usize, ox: usize| -> (usize, usize, Vec<S>) {
        let sh = (height - oy).div_ceil(2);
        let sw = (width - ox).div_ceil(2);
        let mut sub = Vec::with_capacity(sw * sh);
        for sy in 0..sh {
            let row = &buf[(oy + sy * 2) * width..];
            for sx in 0..sw {
                sub.push(to_sub(row[ox + sx * 2]));
            }
        }
        (sw, sh, process_sub(&sub, sw, sh))
    };

    let phases = [(0usize, 0usize), (0, 1), (1, 0), (1, 1)];
    let slots: [std::sync::Mutex<Option<(usize, usize, Vec<S>)>>; 4] = Default::default();
    crate::parallel_for(4, crate::resolve_max_threads().min(4), |idx| {
        let (oy, ox) = phases[idx];
        let res = process_phase(oy, ox);
        if let Ok(mut g) = slots[idx].lock() {
            *g = Some(res);
        }
    });

    for ((oy, ox), slot) in phases.into_iter().zip(slots) {
        let Some((sw, sh, clean)) = slot.into_inner().ok().flatten() else {
            continue;
        };
        let mut it = clean.into_iter();
        for sy in 0..sh {
            let row = &mut buf[(oy + sy * 2) * width..];
            for sx in 0..sw {
                if let Some(v) = it.next() {
                    row[ox + sx * 2] = from_sub(v);
                }
            }
        }
    }
}


// Full-width strips retain unmodified halo rows across in-place writes.
// scratch_bpp bounds kernel image buffers including one row per worker.
fn filter_strips<T: Copy>(
    data: &mut [T], width: usize, height: usize, channels: usize, halo: usize,
    tile: usize, budget: usize, scratch_bpp: usize, apply: impl Fn(&mut [T], usize),
) -> i32 {
    let stride = width * channels;
    let mut rows = if tile == 0 { height } else { height.min(tile) };
    if rows == height && (budget == 0 || height <= budget / width / scratch_bpp) {
        apply(data, height);
        return 0;
    }
    let bpp = channels * core::mem::size_of::<T>();
    if budget != 0 {
        let available = (budget / width).saturating_sub(halo * bpp);
        rows = rows.min((available / (scratch_bpp + bpp)).saturating_sub(2 * halo));
        if rows == 0 { return -2; }
    }
    let mut block = Vec::with_capacity((rows + 2 * halo).min(height) * stride);
    let mut history = Vec::with_capacity(halo.min(height) * stride);
    for start in (0..height).step_by(rows) {
        let end = (start + rows).min(height);
        let bottom = (end + halo).min(height);
        let offset = history.len();
        block.clear();
        block.extend_from_slice(&history);
        block.extend_from_slice(&data[start * stride..bottom * stride]);
        let stop = offset + (end - start) * stride;
        history.clear();
        history.extend_from_slice(&block[stop.saturating_sub(halo.min(height) * stride)..stop]);
        let count = block.len() / stride;
        apply(&mut block, count);
        data[start * stride..end * stride].copy_from_slice(&block[offset..stop]);
    }
    0
}

mod hotpix;
mod bayer_denoise;
mod sharpen_lsc;

pub use hotpix::mars_isp_hotpix_cfa_v1;
pub use bayer_denoise::{mars_isp_denoise_bayer_v1, mars_isp_denoise_bayer_v2};
mod black_level;
mod stack;
pub use black_level::{
    mars_isp_black_level_v1, mars_isp_estimate_cfa_black_v1, mars_isp_estimate_cfa_black_v2,
};
pub use sharpen_lsc::{mars_isp_lsc_mesh_v1, mars_isp_sharpen_y_v1, mars_isp_sharpen_y_v2};
pub use stack::{mars_isp_defect_map_u16_v1, mars_isp_stack_accum_u16_v1};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_filter_rejects_bad_options_before_writes() {
        let mut data = [42u8; 8 * 8 * 3];
        let ptr = data.as_mut_ptr();
        unsafe {
            assert_eq!(mars_isp_sharpen_y_v2(ptr, 8, 8, 1., 0., 1, 0, 0., 0, 0), -1);
            assert_eq!(mars_isp_sharpen_y_v2(ptr, 8, 8, 1., 0., 1, 1, f32::NAN, 1, 0), -1);
            assert_eq!(mars_isp_denoise_bayer_v2(ptr, 8, 8, 1., 255., 1, 9, 0, 0), -1);
            assert_eq!(mars_isp_denoise_bayer_v2(ptr, 8, 8, 1., 255., 1, 2, 1, 1), -2);
        }
        assert_eq!(data, [42u8; 8 * 8 * 3]);
    }

    #[test]
    fn strips_preserve_phase_and_original_halos() {
        let mut input: Vec<u8> = (0..31 * 39 * 3).map(|i| (i * 13 + i / 7) as u8).collect();
        let mut tiled = input.clone();
        unsafe {
            for (buf, rows) in [(&mut input, 0), (&mut tiled, 3)] {
                assert_eq!(mars_isp_denoise_bayer_v2(buf.as_mut_ptr(), 39, 31, 4., 255., 1, 3, rows, 0), 0);
                assert_eq!(mars_isp_sharpen_y_v2(buf.as_mut_ptr(), 39, 31, 1., 6., 1, 4, 0.02, rows, 0), 0);
            }
        }
        assert_eq!(input, tiled);
    }

    #[test]
    fn hotpix_cfa_fixes_single_outlier_and_keeps_uniform() {
        let (w, h) = (80, 16);
        let mut bayer = vec![100u16; w * h];
        bayer[6 * w + 6] = 900;
        bayer[6 * w + 24] = 2;
        unsafe {
            assert_eq!(mars_isp_hotpix_cfa_v1(bayer.as_mut_ptr().cast::<u8>(), w, h, 6.0, 2), 0);
        }
        assert_eq!(bayer[6 * w + 6], 100);
        assert_eq!(bayer[6 * w + 24], 100);
        assert_eq!(bayer[0], 100);

        let mut bayer8 = vec![100u8; w * h];
        bayer8[6 * w + 10] = 240;
        bayer8[6 * w + 42] = 5;
        unsafe {
            assert_eq!(mars_isp_hotpix_cfa_v1(bayer8.as_mut_ptr(), w, h, 6.0, 1), 0);
        }
        assert_eq!(bayer8[6 * w + 10], 100);
        assert_eq!(bayer8[6 * w + 42], 100);
        assert_eq!(bayer8[0], 100);
    }

    #[test]
    fn denoise_bayer_and_sharpen_y_and_lsc_mesh() {
        let (w, h) = (16, 16);
        let mut bayer = vec![400u16; w * h];
        bayer[4 * w + 4] = 430;
        unsafe {
            assert_eq!(mars_isp_denoise_bayer_v1(bayer.as_mut_ptr().cast::<u8>(), w, h, 1.0, 1023.0, 2), 0);
        }
        assert!(bayer[4 * w + 4] < 430);

        let mut rgb = vec![100u8; w * h * 3];
        rgb[(8 * w + 8) * 3] = 200;
        rgb[(8 * w + 8) * 3 + 1] = 200;
        rgb[(8 * w + 8) * 3 + 2] = 200;
        unsafe {
            assert_eq!(mars_isp_sharpen_y_v1(rgb.as_mut_ptr(), w, h, 0.25, 10.0, 1), 0);
        }
        assert!(rgb[(8 * w + 8) * 3] < 200);

        let mut bayer8 = vec![100u8; w * h];
        let mesh = vec![2.0f32; 2 * 2 * 4];
        unsafe {
            assert_eq!(mars_isp_lsc_mesh_v1(bayer8.as_mut_ptr(), w, h, mesh.as_ptr(), 2, 2, 4, 1), 0);
        }
        assert_eq!(bayer8[0], 200);

        let mut bl = vec![100u16, 1023, 50];
        unsafe {
            assert_eq!(mars_isp_black_level_v1(bl.as_mut_ptr().cast::<u8>(), 3, 1, 10.0, 1023.0, 2), 0);
        }
        assert_eq!(bl[0], 0);
        assert_eq!(bl[1], 1023);
        assert_eq!(bl[2], 0);

        let (bw, bh) = (64, 64);
        let plane = vec![40u16; bw * bh];
        let mut levels = [0.0f32; 4];
        unsafe {
            assert_eq!(
                mars_isp_estimate_cfa_black_v1(
                    plane.as_ptr().cast::<u8>(),
                    bw,
                    bh,
                    1,
                    0,
                    1023.0,
                    20.0,
                    1.0,
                    levels.as_mut_ptr(),
                ),
                0
            );
        }
        for v in levels {
            assert!((v - 40.0).abs() < 1e-3, "level={v}");
        }
    }
}
