use crate::stitch::align::{Aligner, Alignment};
use crate::stitch::blend::Blender;
use crate::stitch::image::{ImageBuf, ImageView, StitchError};
use crate::stitch::sink::{FrameSink, MemoryCanvas};

/// Stitching direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    Horizontal,
    Vertical,
}

/// Gain matching mode across frame overlaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GainMode {
    /// Single scalar brightness multiplier across all channels (preserves hue/saturation).
    #[default]
    Luma,
    /// Independent per-channel multiplier (compensates white-balance drift).
    Rgb,
}

/// Pipeline configuration.
#[derive(Debug, Clone, Copy)]
pub struct StitchConfig {
    pub axis: Axis,
    /// When true, matches luminance/color of each incoming frame to the
    /// previous frame's overlap zone (eliminates brightness steps).
    pub gain_match: bool,
    /// Gain matching mode (`Luma` or `Rgb`).
    pub gain_mode: GainMode,
    /// Allowed `(min, max)` multiplier range for gain matching.
    pub gain_clamp: (f32, f32),
    /// Damping factor `[0.0, 1.0]` pulling accumulated gain back toward `1.0` to prevent drift on long runs.
    pub gain_anchor: f32,
}

impl Default for StitchConfig {
    fn default() -> Self {
        Self {
            axis: Axis::Horizontal,
            gain_match: false,
            gain_mode: GainMode::Luma,
            gain_clamp: (0.75, 1.35),
            gain_anchor: 0.1,
        }
    }
}

fn validate_frames(frames: &[ImageView<'_>]) -> Result<(), StitchError> {
    let expected = frames.first().ok_or(StitchError::EmptyInput)?.format;
    for frame in &frames[1..] {
        if frame.format != expected {
            return Err(StitchError::FormatMismatch { expected, actual: frame.format });
        }
    }
    Ok(())
}

/// Both placement modes translate the top-left corner to the canvas origin.
fn init_canvas(
    sink: &mut impl FrameSink,
    frames: &[ImageView<'_>],
    positions: impl ExactSizeIterator<Item = (isize, isize)>,
) -> Result<(isize, isize), StitchError> {
    if positions.len() != frames.len() { return Err(StitchError::EmptyInput); }
    let (mut left, mut top) = (isize::MAX, isize::MAX);
    let (mut right, mut bottom) = (isize::MIN, isize::MIN);
    for ((x, y), frame) in positions.zip(frames) {
        left = left.min(x);
        top = top.min(y);
        right = right.max(x.checked_add_unsigned(frame.width).ok_or(StitchError::OutOfBounds)?);
        bottom = bottom.max(y.checked_add_unsigned(frame.height).ok_or(StitchError::OutOfBounds)?);
    }
    let width = right.checked_sub(left).ok_or(StitchError::OutOfBounds)?;
    let height = bottom.checked_sub(top).ok_or(StitchError::OutOfBounds)?;
    sink.init(width as usize, height as usize, frames[0].format)?;
    Ok((left, top))
}

/// Composable stitching pipeline.
pub struct StitchPipeline<A: Aligner, B: Blender> {
    pub aligner: A,
    pub blender: B,
    pub config: StitchConfig,
}

impl<A: Aligner, B: Blender> StitchPipeline<A, B> {
    pub fn new(aligner: A, blender: B, config: StitchConfig) -> Self {
        Self {
            aligner,
            blender,
            config,
        }
    }

    /// Stitches a sequence of frames into an `ImageBuf` in memory.
    pub fn stitch_to_memory(&self, frames: &[ImageView<'_>]) -> Result<(ImageBuf, Vec<Alignment>), StitchError> {
        let mut canvas = MemoryCanvas::new();
        let alignments = self.stitch_into(frames, &mut canvas)?;
        Ok((canvas.into_image()?, alignments))
    }

    /// Stitches frames at explicit `(x, y)` placements into an `ImageBuf` in memory.
    ///
    /// Overlap width is computed per-axis when a frame overlaps the bounding box
    /// of previously placed frames along X.
    pub fn stitch_placed_to_memory(
        &self,
        frames: &[ImageView<'_>],
        placements: &[(isize, isize)],
    ) -> Result<ImageBuf, StitchError> {
        let mut canvas = MemoryCanvas::new();
        self.stitch_placed_into(frames, placements, &mut canvas)?;
        canvas.into_image()
    }

    /// Stitches frames at explicit `(x, y)` placements into any `FrameSink`.
    pub fn stitch_placed_into<S: FrameSink>(
        &self,
        frames: &[ImageView<'_>],
        placements: &[(isize, isize)],
        sink: &mut S,
    ) -> Result<(), StitchError> {
        validate_frames(frames)?;
        let format = frames[0].format;
        let (min_x, min_y) = init_canvas(sink, frames, placements.iter().copied())?;

        let mut placed: Vec<(isize, isize, usize, usize)> = Vec::with_capacity(frames.len());
        for (&(px, py), &frame) in placements.iter().zip(frames.iter()) {
            // Work in (along, across) coordinates so both axes use the same overlap rule.
            let project = |x, y, w, h| match self.config.axis {
                Axis::Horizontal => (x, y, w, h),
                Axis::Vertical => (y, x, h, w),
            };
            let (x, y, w, h) = project(px, py, frame.width, frame.height);
            // Split where transverse coverage changes. Newly exposed rows or
            // columns must be copied directly, never blended against empty canvas.
            let mut cuts = vec![0, h];
            let mut spans = Vec::new();
            for &(ox, oy, ow, oh) in &placed {
                let (u, v, a, b) = project(ox, oy, ow, oh);
                if y < v + b as isize && y + h as isize > v && u <= x && u + a as isize > x {
                    let n = (u + a as isize - x) as usize;
                    if n < w {
                        let lo = (v.max(y) - y) as usize;
                        let hi = ((v + b as isize).min(y + h as isize) - y) as usize;
                        cuts.extend([lo, hi]);
                        spans.push((lo, hi, n));
                    }
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            for cut in cuts.windows(2) {
                let start = cut[0];
                let len = cut[1] - start;
                let overlap = spans.iter().filter(|&&(lo, hi, _)| lo <= start && start < hi)
                    .map(|&(_, _, n)| n).max().unwrap_or(0);
                let (vx, vy, vw, vh) = project(0, start as isize, w, len);
                let offset = vy as usize * frame.stride + vx as usize * format.channels();
                let strip = ImageView::with_stride(vw, vh, frame.stride, format, &frame.data[offset..])?;
                let (cx, cy) = (px - min_x + vx, py - min_y + vy);
                match self.config.axis {
                    Axis::Horizontal => sink.blit_frame(strip, cx, cy, overlap, &self.blender)?,
                    Axis::Vertical => sink.blit_frame_vertical(strip, cx, cy, overlap, &self.blender)?,
                }
            }
            placed.push((px, py, frame.width, frame.height));
        }
        Ok(())
    }

    /// Stitches a sequence of frames into any `FrameSink` implementation.
    pub fn stitch_into<S: FrameSink>(
        &self,
        frames: &[ImageView<'_>],
        sink: &mut S,
    ) -> Result<Vec<Alignment>, StitchError> {
        validate_frames(frames)?;
        let mut placements: Vec<(isize, isize, usize)> = Vec::with_capacity(frames.len());
        let mut alignments: Vec<Alignment> = Vec::with_capacity(frames.len().saturating_sub(1));

        let mut cur_x = 0isize;
        let mut cur_y = 0isize;
        placements.push((cur_x, cur_y, 0));

        for idx in 1..frames.len() {
            let prev = frames[idx - 1];
            let next = frames[idx];
            let align = self.aligner.align(prev, next)?;
            alignments.push(align);

            cur_x = cur_x.checked_add(align.dx).ok_or(StitchError::OutOfBounds)?;
            cur_y = cur_y.checked_add(align.dy).ok_or(StitchError::OutOfBounds)?;
            let (size, step) = match self.config.axis {
                Axis::Horizontal => (prev.width, align.dx),
                Axis::Vertical => (prev.height, align.dy),
            };
            let overlap = size.saturating_add_signed(step.saturating_neg());
            placements.push((cur_x, cur_y, overlap));
        }

        let origins = placements.iter().map(|&(x, y, _)| (x, y));
        let (min_x, min_y) = init_canvas(sink, frames, origins)?;
        let mut series = SeriesGain::new();
        for (idx, ((px, py, overlap), frame)) in
            placements.into_iter().zip(frames.iter().copied()).enumerate()
        {
            let previous = idx.checked_sub(1);
            let (dx, dy) = previous.map(|i| (alignments[i].dx, alignments[i].dy)).unwrap_or_default();
            let src_view = series.apply(self.config, previous.map(|i| frames[i]), frame, overlap, dx, dy)?;
            match self.config.axis {
                Axis::Horizontal => {
                    sink.blit_frame(src_view, px - min_x, py - min_y, overlap, &self.blender)?;
                }
                Axis::Vertical => {
                    sink.blit_frame_vertical(src_view, px - min_x, py - min_y, overlap, &self.blender)?;
                }
            }
        }

        Ok(alignments)
    }
}

pub(super) struct SeriesGain {
    gains: [f32; 4],
    adjusted: Vec<u8>,
}

impl SeriesGain {
    pub(super) fn new() -> Self {
        Self { gains: [1.0; 4], adjusted: Vec::new() }
    }

    pub(super) fn apply<'a>(
        &'a mut self, config: StitchConfig, previous: Option<ImageView<'_>>,
        frame: ImageView<'a>, overlap: usize, dx: isize, dy: isize,
    ) -> Result<ImageView<'a>, StitchError> {
        let format = frame.format;
        let gains = &mut self.gains;
        let adjusted_buf = &mut self.adjusted;
        let (g_min, g_max) = (
            config.gain_clamp.0.max(0.1),
            config.gain_clamp.1.max(config.gain_clamp.0.max(0.1)),
        );
        if config.gain_match && previous.is_some() && overlap > 0 {
            let prev = previous.unwrap();
            let local = compute_overlap_gains(prev, frame, config, overlap, dx, dy, (g_min, g_max));
            let anchor = config.gain_anchor.clamp(0.0, 1.0);
            for c in 0..4 {
                let g = (gains[c] * local[c]).powf(1.0 - anchor);
                gains[c] = g.clamp(g_min, g_max);
            }
        } else if previous.is_none() {
            *gains = [1.0f32; 4];
        }

        let channels = format.channels();
        let view_to_blit = if gains[..channels].iter().any(|&g| (g - 1.0).abs() > 0.005) {
            let needed = frame.width * frame.height * channels;
            adjusted_buf.resize(needed, 0);
            let mut luts = [[0u8; 256]; 4];
            for c in 0..channels {
                let g = gains[c];
                for (v, out) in luts[c].iter_mut().enumerate() {
                    *out = ((v as f32) * g).round().clamp(0.0, 255.0) as u8;
                }
            }
            let row_bytes = frame.width * channels;
            for y in 0..frame.height {
                let src_row = frame.row(y);
                let dst_row = &mut adjusted_buf[y * row_bytes..(y + 1) * row_bytes];
                match channels {
                    1 => {
                        let lut0 = &luts[0];
                        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                            *d = lut0[s as usize];
                        }
                    }
                    3 => {
                        let (lut0, lut1, lut2) = (&luts[0], &luts[1], &luts[2]);
                        for (d, s) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(src_row.chunks_exact(3)) {
                            d[0] = lut0[s[0] as usize];
                            d[1] = lut1[s[1] as usize];
                            d[2] = lut2[s[2] as usize];
                        }
                    }
                    4 => {
                        let (lut0, lut1, lut2, lut3) = (&luts[0], &luts[1], &luts[2], &luts[3]);
                        for (d, s) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(src_row.chunks_exact(4)) {
                            d[0] = lut0[s[0] as usize];
                            d[1] = lut1[s[1] as usize];
                            d[2] = lut2[s[2] as usize];
                            d[3] = lut3[s[3] as usize];
                        }
                    }
                    _ => {}
                }
            }
            Some(ImageView::new(frame.width, frame.height, format, adjusted_buf)?)
        } else {
            None
        };

        Ok(view_to_blit.unwrap_or(frame))
    }
}

fn finalize_overlap_gains(
    sum_prev: &[u64; 4],
    sum_next: &[u64; 4],
    channels: usize,
    mode: GainMode,
    clamp_range: (f32, f32),
) -> [f32; 4] {
    match mode {
        GainMode::Luma => {
            let sp: u64 = sum_prev[..channels].iter().sum();
            let sn: u64 = sum_next[..channels].iter().sum();
            let g = if sn == 0 {
                1.0
            } else {
                (sp as f32 / sn as f32).clamp(clamp_range.0, clamp_range.1)
            };
            [g; 4]
        }
        GainMode::Rgb => {
            let mut out = [1.0f32; 4];
            for c in 0..channels {
                out[c] = if sum_next[c] == 0 {
                    1.0
                } else {
                    (sum_prev[c] as f32 / sum_next[c] as f32).clamp(clamp_range.0, clamp_range.1)
                };
            }
            out
        }
    }
}

fn compute_overlap_gains(
    prev: ImageView<'_>, next: ImageView<'_>, config: StitchConfig,
    overlap: usize, dx: isize, dy: isize, clamp: (f32, f32),
) -> [f32; 4] {
    // Along the stitch axis use the trailing strip. Across it account for drift.
    let along = |a: usize, b: usize| {
        let n = overlap.min(a).min(b);
        (a - n, 0, n)
    };
    let across = |a: usize, b: usize, delta: isize| {
        let p = delta.max(0) as usize;
        let q = delta.min(0).unsigned_abs();
        (p, q, a.saturating_sub(p).min(b.saturating_sub(q)))
    };
    let ((px, nx, width), (py, ny, height)) = match config.axis {
        Axis::Horizontal => (along(prev.width, next.width), across(prev.height, next.height, dy)),
        Axis::Vertical => (across(prev.width, next.width, dx), along(prev.height, next.height)),
    };
    if width == 0 || height == 0 { return [1.0; 4]; }
    let channels = prev.format.channels();
    let mut sum_prev = [0u64; 4];
    let mut sum_next = [0u64; 4];
    for y in (0..height).step_by(2) {
        let a = &prev.row(py + y)[px * channels..];
        let b = &next.row(ny + y)[nx * channels..];
        for x in (0..width).step_by(2) {
            for c in 0..channels {
                sum_prev[c] += a[x * channels + c] as u64;
                sum_next[c] += b[x * channels + c] as u64;
            }
        }
    }
    finalize_overlap_gains(&sum_prev, &sum_next, channels, config.gain_mode, clamp)
}
