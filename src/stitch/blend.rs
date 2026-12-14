use std::cell::RefCell;
use std::f32::consts::PI;

/// Blending curve used across the overlap zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RampCurve {
    Linear,
    Cosine,
}

/// Strategy for blending an overlap region between two strips.
pub trait Blender: Send + Sync {
    /// Blends `dst` (existing canvas pixel slice) with `src` (incoming frame slice)
    /// across `overlap_pixels` pixels along a single row.
    fn blend_row_overlap(
        &self,
        dst: &mut [u8],
        src: &[u8],
        overlap_pixels: usize,
        channels: usize,
    );
}

/// Overwrite blender: writes all incoming pixels as-is (100% original colors, no seam cut).
#[derive(Debug, Clone, Copy, Default)]
pub struct OverwriteBlender;

impl Blender for OverwriteBlender {
    fn blend_row_overlap(
        &self,
        dst: &mut [u8],
        src: &[u8],
        overlap_pixels: usize,
        channels: usize,
    ) {
        let byte_end = overlap_pixels * channels;
        dst[..byte_end].copy_from_slice(&src[..byte_end]);
    }
}

/// Hard-cut blender: overwrites the second half of the overlap with `src`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HardCutBlender;

impl Blender for HardCutBlender {
    fn blend_row_overlap(
        &self,
        dst: &mut [u8],
        src: &[u8],
        overlap_pixels: usize,
        channels: usize,
    ) {
        let mid = overlap_pixels / 2;
        let byte_start = mid * channels;
        let byte_end = overlap_pixels * channels;
        dst[byte_start..byte_end].copy_from_slice(&src[byte_start..byte_end]);
    }
}

/// Smooth feather blender using a linear or cosine alpha ramp.
///
/// If `max_blend_width` is set and smaller than the overlap, blending is
/// restricted to a narrow centered band of `max_blend_width` pixels while
/// keeping all pixels outside that band 100% original (no blur or color shift).
#[derive(Debug, Clone, Copy)]
pub struct FeatherBlender {
    pub curve: RampCurve,
    pub max_blend_width: Option<usize>,
}

impl Default for FeatherBlender {
    fn default() -> Self {
        Self {
            curve: RampCurve::Cosine,
            max_blend_width: None,
        }
    }
}

impl FeatherBlender {
    pub const fn new(curve: RampCurve) -> Self {
        Self {
            curve,
            max_blend_width: None,
        }
    }

    pub const fn with_max_width(curve: RampCurve, max_blend_width: usize) -> Self {
        Self {
            curve,
            max_blend_width: Some(max_blend_width),
        }
    }
}

thread_local! {
    static FEATHER_LUT_CACHE: RefCell<(RampCurve, usize, Vec<(f32, f32)>)> =
        const { RefCell::new((RampCurve::Cosine, 0, Vec::new())) };
}

fn with_feather_lut<F: FnOnce(&[(f32, f32)])>(curve: RampCurve, band: usize, f: F) {
    FEATHER_LUT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.0 != curve || cache.1 != band || cache.2.len() != band {
            cache.0 = curve;
            cache.1 = band;
            cache.2.clear();
            cache.2.reserve(band);
            for i in 0..band {
                let alpha_src = if band <= 1 {
                    0.5
                } else {
                    let t = i as f32 / (band - 1) as f32;
                    match curve {
                        RampCurve::Linear => t,
                        RampCurve::Cosine => 0.5 * (1.0 - (PI * t).cos()),
                    }
                };
                cache.2.push((1.0 - alpha_src, alpha_src));
            }
        }
        f(&cache.2);
    });
}

impl Blender for FeatherBlender {
    fn blend_row_overlap(
        &self,
        dst: &mut [u8],
        src: &[u8],
        overlap_pixels: usize,
        channels: usize,
    ) {
        let band = self
            .max_blend_width
            .map(|w| w.min(overlap_pixels))
            .unwrap_or(overlap_pixels);

        if band == 0 {
            HardCutBlender.blend_row_overlap(dst, src, overlap_pixels, channels);
            return;
        }

        let start = (overlap_pixels - band) / 2;
        let end = start + band;

        // Left side stays 100% dst (original), right side copies 100% src (original).
        if end < overlap_pixels {
            dst[end * channels..overlap_pixels * channels]
                .copy_from_slice(&src[end * channels..overlap_pixels * channels]);
        }

        with_feather_lut(self.curve, band, |lut| {
            for (i, &(alpha_dst, alpha_src)) in lut.iter().enumerate() {
                let x = start + i;
                let base = x * channels;
                for c in 0..channels {
                    let d = dst[base + c] as f32;
                    let s = src[base + c] as f32;
                    dst[base + c] = (d * alpha_dst + s * alpha_src).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    }
}

/// Two-band (frequency-separated) blender:
/// - Smoothly blends low-frequency illumination across the full overlap (eliminates brightness bands),
/// - Keeps high-frequency texture crisp by switching details over a narrow `high_blend_width` band.
#[derive(Debug, Clone, Copy)]
pub struct TwoBandBlender {
    pub blur_radius: usize,
    pub high_blend_width: usize,
}

impl Default for TwoBandBlender {
    fn default() -> Self {
        Self {
            blur_radius: 24,
            high_blend_width: 8,
        }
    }
}

impl TwoBandBlender {
    pub const fn new(blur_radius: usize, high_blend_width: usize) -> Self {
        Self {
            blur_radius,
            high_blend_width,
        }
    }
}

fn box_blur_1d_into<T: crate::SampleConvert>(
    src: &[T],
    overlap_pixels: usize,
    channels: usize,
    radius: usize,
    out: &mut Vec<f32>,
    prefix: &mut Vec<f32>,
) {
    let needed = overlap_pixels * channels;
    out.resize(needed, 0.0);
    if overlap_pixels == 0 {
        return;
    }
    let r = radius.max(1);
    for c in 0..channels {
        prefix.clear();
        prefix.push(0.0f32);
        let mut acc = 0.0f32;
        for x in 0..overlap_pixels {
            acc += src[x * channels + c].to_f32();
            prefix.push(acc);
        }
        for x in 0..overlap_pixels {
            let lo = x.saturating_sub(r);
            let hi = (x + r + 1).min(overlap_pixels);
            out[x * channels + c] = (prefix[hi] - prefix[lo]) / ((hi - lo) as f32);
        }
    }
}

struct TwoBandCache {
    low_dst: Vec<f32>,
    low_src: Vec<f32>,
    prefix: Vec<f32>,
    lut_overlap: usize,
    lut_high_width: usize,
    alphas: Vec<(f32, f32)>,
}

impl TwoBandCache {
    const fn new() -> Self {
        Self {
            low_dst: Vec::new(),
            low_src: Vec::new(),
            prefix: Vec::new(),
            lut_overlap: 0,
            lut_high_width: 0,
            alphas: Vec::new(),
        }
    }

    fn ensure_alphas(&mut self, overlap_pixels: usize, high_blend_width: usize) {
        if self.lut_overlap == overlap_pixels
            && self.lut_high_width == high_blend_width
            && self.alphas.len() == overlap_pixels
        {
            return;
        }
        self.lut_overlap = overlap_pixels;
        self.lut_high_width = high_blend_width;
        self.alphas.clear();
        self.alphas.reserve(overlap_pixels);
        let high_band = high_blend_width.min(overlap_pixels);
        let high_start = (overlap_pixels - high_band) / 2;
        let high_end = high_start + high_band;
        let denom_low = (overlap_pixels - 1) as f32;
        for x in 0..overlap_pixels {
            let t_low = x as f32 / denom_low;
            let a_low = 0.5 * (1.0 - (PI * t_low).cos());
            let a_high = if x < high_start {
                0.0
            } else if x >= high_end || high_band <= 1 {
                1.0
            } else {
                let t_high = (x - high_start) as f32 / (high_band - 1) as f32;
                0.5 * (1.0 - (PI * t_high).cos())
            };
            self.alphas.push((a_low, a_high));
        }
    }
}

thread_local! {
    static TWOBAND_SCRATCH: RefCell<TwoBandCache> = const { RefCell::new(TwoBandCache::new()) };
}

impl Blender for TwoBandBlender {
    fn blend_row_overlap(
        &self,
        dst: &mut [u8],
        src: &[u8],
        overlap_pixels: usize,
        channels: usize,
    ) {
        if overlap_pixels <= 1 {
            return;
        }
        TWOBAND_SCRATCH.with(|cell| {
            let cache = &mut *cell.borrow_mut();
            cache.ensure_alphas(overlap_pixels, self.high_blend_width);
            box_blur_1d_into(
                dst,
                overlap_pixels,
                channels,
                self.blur_radius,
                &mut cache.low_dst,
                &mut cache.prefix,
            );
            box_blur_1d_into(
                src,
                overlap_pixels,
                channels,
                self.blur_radius,
                &mut cache.low_src,
                &mut cache.prefix,
            );

            for (x, &(a_low, a_high)) in cache.alphas.iter().enumerate() {
                let inv_low = 1.0 - a_low;
                let inv_high = 1.0 - a_high;
                let base = x * channels;
                for c in 0..channels {
                    let ld = cache.low_dst[base + c];
                    let ls = cache.low_src[base + c];
                    let hd = (dst[base + c] as f32) - ld;
                    let hs = (src[base + c] as f32) - ls;

                    let blended_low = ld * inv_low + ls * a_low;
                    let blended_high = hd * inv_high + hs * a_high;
                    dst[base + c] = (blended_low + blended_high).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    }
}

/// Equalizes a vertical radial brightness gradient across `strip` (`width * height * channels`)
/// so its bottom `tail_rows` match the smoothed per-column brightness of `tail` (`width * tail_rows * channels`).
///
/// Applies a linear gain ramp from `1.0` at row `0` to `clamped(b_top / b_bot)` at `height - 1`.
/// Skips modification when all column gains are within `0.02` of `1.0`.
pub fn equalize_vertical_ramp(
    strip: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
    tail: &[u8],
    tail_rows: usize,
    smooth_radius: usize,
    gain_clamp: (f32, f32),
) {
    if width == 0 || height <= 1 || channels == 0 || tail_rows == 0 || tail_rows > height {
        return;
    }
    let row_bytes = width * channels;
    if strip.len() < height * row_bytes || tail.len() < tail_rows * row_bytes {
        return;
    }

    let mut mean_bot = vec![0.0f32; row_bytes];
    let mut mean_top = vec![0.0f32; row_bytes];
    let inv_m = 1.0 / (tail_rows as f32);

    let bot_start_row = height - tail_rows;
    for r in 0..tail_rows {
        let b_row = &strip[(bot_start_row + r) * row_bytes..(bot_start_row + r + 1) * row_bytes];
        let t_row = &tail[r * row_bytes..(r + 1) * row_bytes];
        for i in 0..row_bytes {
            mean_bot[i] += b_row[i] as f32;
            mean_top[i] += t_row[i] as f32;
        }
    }
    for i in 0..row_bytes {
        mean_bot[i] *= inv_m;
        mean_top[i] *= inv_m;
    }

    let mut smooth_bot = Vec::new();
    let mut smooth_top = Vec::new();
    let mut prefix = Vec::with_capacity(width + 1);
    box_blur_1d_into(&mean_bot, width, channels, smooth_radius, &mut smooth_bot, &mut prefix);
    box_blur_1d_into(&mean_top, width, channels, smooth_radius, &mut smooth_top, &mut prefix);

    let (g_min, g_max) = (gain_clamp.0.min(gain_clamp.1), gain_clamp.0.max(gain_clamp.1));
    let mut gain = vec![1.0f32; row_bytes];
    let mut max_dev = 0.0f32;
    for i in 0..row_bytes {
        let g = ((smooth_top[i] + 4.0) / (smooth_bot[i] + 4.0)).clamp(g_min, g_max);
        gain[i] = g;
        let dev = (g - 1.0).abs();
        if dev > max_dev {
            max_dev = dev;
        }
    }
    if max_dev < 0.02 {
        return;
    }

    let denom = (height - 1) as f32;
    let delta: Vec<f32> = gain.iter().map(|&g| g - 1.0).collect();
    if height < 32 {
        for y in 0..height {
            let w = (y as f32) / denom;
            let row = &mut strip[y * row_bytes..(y + 1) * row_bytes];
            for i in 0..row_bytes {
                let scale = 1.0 + w * delta[i];
                row[i] = (row[i] as f32 * scale).round().clamp(0.0, 255.0) as u8;
            }
        }
    } else {
        let delta_ref = &delta;
        crate::parallel_rows_mut(
            &mut strip[..height * row_bytes],
            row_bytes,
            height,
            height * row_bytes,
            32 * row_bytes,
            |y_start, chunk| {
                for (dy, row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
                    let w = ((y_start + dy) as f32) / denom;
                    for i in 0..row_bytes {
                        let scale = 1.0 + w * delta_ref[i];
                        row[i] = (row[i] as f32 * scale).round().clamp(0.0, 255.0) as u8;
                    }
                }
            },
        );
    }
}

/// Three frequency bands along the seam normal. Only fine detail uses the narrow ramp.
pub struct MultiBandBlender {
    radius: usize,
    detail_width: usize,
}

impl MultiBandBlender {
    pub const fn new(radius: usize, detail_width: usize) -> Self {
        Self { radius, detail_width }
    }
}

thread_local! {
    static MIDBAND_SCRATCH: std::cell::RefCell<TwoBandCache> =
        const { std::cell::RefCell::new(TwoBandCache::new()) };
}

impl Blender for MultiBandBlender {
    fn blend_row_overlap(&self, dst: &mut [u8], src: &[u8], n: usize, ch: usize) {
        if n <= 1 { return; }
        TWOBAND_SCRATCH.with(|outer| MIDBAND_SCRATCH.with(|inner| {
            let low = &mut *outer.borrow_mut();
            let mid = &mut *inner.borrow_mut();
            let width = self.detail_width.min(n);
            low.ensure_alphas(n, width);
            mid.ensure_alphas(n, width + (n - width) / 2);
            let radius = self.radius.clamp(1, n);
            for (cache, r) in [(&mut *low, radius), (&mut *mid, (radius / 4).max(1))] {
                box_blur_1d_into(dst, n, ch, r, &mut cache.low_dst, &mut cache.prefix);
                box_blur_1d_into(src, n, ch, r, &mut cache.low_src, &mut cache.prefix);
            }
            // Blend differences of successive low-pass levels, then reconstruct.
            for (x, &(a, c)) in low.alphas.iter().enumerate() {
                let b = mid.alphas[x].1;
                for i in x * ch..(x + 1) * ch {
                    let coarse = low.low_src[i] - low.low_dst[i];
                    let smooth = mid.low_src[i] - mid.low_dst[i];
                    let delta = src[i] as f32 - dst[i] as f32;
                    let value = dst[i] as f32 + a * coarse + b * (smooth - coarse)
                        + c * (delta - smooth);
                    dst[i] = value.round().clamp(0.0, 255.0) as u8;
                }
            }
        }));
    }
}

/// Resolve C ABI curve IDs and defaults once, independent of the output sink.
pub(super) enum Configured {
    Feather(FeatherBlender),
    Two(TwoBandBlender),
    Multi(MultiBandBlender),
    Hard,
    Overwrite,
}

impl Configured {
    pub(super) fn from_config(cfg: super::MarsStitchConfig) -> Self {
        let width = usize::try_from(cfg.blend_width).ok();
        let low = usize::try_from(cfg.low_band_width).unwrap_or(32);
        match cfg.curve {
            2 => Self::Two(TwoBandBlender::new(low, width.unwrap_or(8))),
            3 => Self::Hard,
            4 => Self::Overwrite,
            5 => Self::Multi(MultiBandBlender::new(low, width.unwrap_or(8))),
            _ => {
                let ramp = if cfg.curve == 1 { RampCurve::Linear } else { RampCurve::Cosine };
                Self::Feather(match width {
                    Some(w) => FeatherBlender::with_max_width(ramp, w),
                    None => FeatherBlender::new(ramp),
                })
            }
        }
    }
}

impl Blender for Configured {
    fn blend_row_overlap(&self, dst: &mut [u8], src: &[u8], n: usize, ch: usize) {
        let blender: &dyn Blender = match self {
            Self::Feather(b) => b,
            Self::Two(b) => b,
            Self::Multi(b) => b,
            Self::Hard => &HardCutBlender,
            Self::Overwrite => &OverwriteBlender,
        };
        blender.blend_row_overlap(dst, src, n, ch);
    }
}
