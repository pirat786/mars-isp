use crate::stitch::image::{ImageBuf, ImageView, StitchError};

/// Relative shift of the next frame with respect to the previous frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alignment {
    /// Horizontal offset in pixels (advance along X).
    pub dx: isize,
    /// Vertical offset in pixels (advance/drift along Y).
    pub dy: isize,
    /// Normalized confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Strategy for estimating relative alignment between two consecutive frames.
pub trait Aligner: Send + Sync {
    fn align(&self, prev: ImageView<'_>, next: ImageView<'_>) -> Result<Alignment, StitchError>;
}

/// Instant aligner for calibrated rigs with a known constant step.
#[derive(Debug, Clone, Copy)]
pub struct FixedStepAligner {
    pub dx: isize,
    pub dy: isize,
}

impl FixedStepAligner {
    pub const fn new(dx: isize, dy: isize) -> Self {
        Self { dx, dy }
    }
}

impl Aligner for FixedStepAligner {
    fn align(&self, prev: ImageView<'_>, next: ImageView<'_>) -> Result<Alignment, StitchError> {
        if prev.format != next.format {
            return Err(StitchError::FormatMismatch {
                expected: prev.format,
                actual: next.format,
            });
        }
        Ok(Alignment {
            dx: self.dx,
            dy: self.dy,
            confidence: 1.0,
        })
    }
}

/// Matching metric used by `SadAligner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignMetric {
    /// Standard Sum of Absolute Differences.
    #[default]
    Sad,
    /// Zero-mean SAD (subtracts overlap patch mean per channel; robust to brightness shifts).
    ZeroMeanSad,
    /// Zero-mean Normalized Cross-Correlation (invariant to brightness and contrast shifts).
    Zncc,
}

/// Fast multi-threaded Sum-of-Absolute-Differences (SAD) aligner with automatic
/// coarse-to-fine acceleration for large search windows.
#[derive(Debug, Clone, Copy)]
pub struct SadAligner {
    /// Minimum overlap width in pixels.
    pub min_overlap_x: usize,
    /// Maximum overlap width in pixels.
    pub max_overlap_x: usize,
    /// Maximum vertical drift `[-max_dy, +max_dy]`.
    pub max_dy: isize,
    /// Subsampling step for speed (1 = every pixel, 2 = every 2nd pixel).
    pub stride_step: usize,
    /// Comparison metric (`Sad` or `ZeroMeanSad`).
    pub metric: AlignMetric,
    /// Fraction `[0.0, 0.45]` trimmed from top & bottom during scoring to ignore background/tray edges.
    pub roi_margin: f32,
    /// Enable coarse-to-fine downscaled pre-search for large search windows.
    pub coarse_to_fine: bool,
    /// Minimum required confidence `[0.0, 1.0]`. Values `> 0.0` reject poor matches with `StitchError::LowConfidence`.
    pub min_confidence: f32,
}

impl Default for SadAligner {
    fn default() -> Self {
        Self {
            min_overlap_x: 16,
            max_overlap_x: 128,
            max_dy: 8,
            stride_step: 2,
            metric: AlignMetric::Sad,
            roi_margin: 0.0,
            coarse_to_fine: true,
            min_confidence: 0.0,
        }
    }
}

pub(super) fn downscale_view(view: ImageView<'_>, factor: usize) -> Result<ImageBuf, StitchError> {
    let f = factor.max(1);
    let new_w = (view.width / f).max(16);
    let new_h = (view.height / f).max(16);
    let channels = view.format.channels();
    let mut out = ImageBuf::new(new_w, new_h, view.format)?;
    let row_bytes = new_w * channels;
    let run_rows = |y_start: usize, chunk: &mut [u8]| {
        for (dy, dst_row) in chunk.chunks_exact_mut(row_bytes).enumerate() {
            let y = y_start + dy;
            let sy0 = (y * f).min(view.height - 1);
            let sy1 = ((y + 1) * f).min(view.height).max(sy0 + 1);
            for x in 0..new_w {
                let sx0 = (x * f).min(view.width - 1);
                let sx1 = ((x + 1) * f).min(view.width).max(sx0 + 1);
                let count = ((sy1 - sy0) * (sx1 - sx0)) as u32;
                let d_idx = x * channels;
                for c in 0..channels {
                    let mut sum = 0u32;
                    for sy in sy0..sy1 {
                        let src_row = view.row(sy);
                        for sx in sx0..sx1 {
                            sum += src_row[sx * channels + c] as u32;
                        }
                    }
                    dst_row[d_idx + c] = (sum / count) as u8;
                }
            }
        }
    };
    if new_h < 32 {
        run_rows(0, &mut out.data);
    } else {
        crate::parallel_rows_mut(&mut out.data, row_bytes, new_h, new_w * new_h, 32 * 32, run_rows);
    }
    Ok(out)
}

fn search_sad_parallel(
    prev: ImageView<'_>,
    next: ImageView<'_>,
    min_ov: usize,
    max_ov: usize,
    dy_min: isize,
    dy_max: isize,
    step: usize,
    metric: AlignMetric,
    roi_margin: f32,
) -> (usize, isize, u64) {
    let channels = prev.format.channels();
    let overlaps: Vec<usize> = (min_ov..=max_ov).step_by(step).collect();
    if overlaps.is_empty() {
        return (min_ov, 0, u64::MAX);
    }

    let margin = roi_margin.clamp(0.0, 0.45);
    let threads = crate::resolve_max_threads().min(overlaps.len()).max(1);
    let chunk_size = overlaps.len().div_ceil(threads);
    let n_chunks = overlaps.len().div_ceil(chunk_size);
    let global_best = std::sync::Mutex::new((min_ov, 0isize, u64::MAX));

    crate::parallel_for(n_chunks, threads, |t_idx| {
        let start = t_idx * chunk_size;
        let end = (start + chunk_size).min(overlaps.len());
        let chunk = &overlaps[start..end];
        let mut best_sad = u64::MAX;
        let mut best_ov = chunk[0];
        let mut best_dy = 0isize;

                for &overlap in chunk {
                    let prev_x0 = prev.width - overlap;
                    for dy in dy_min..=dy_max {
                        let raw_y_start = 0isize.max(dy) as usize;
                        let raw_y_end = (prev.height as isize)
                            .min(next.height as isize + dy)
                            .max(0) as usize;
                        if raw_y_end <= raw_y_start {
                            continue;
                        }
                        let trim = (((raw_y_end - raw_y_start) as f32) * margin) as usize;
                        let y_start = raw_y_start + trim;
                        let y_end = raw_y_end.saturating_sub(trim);
                        if y_end <= y_start {
                            continue;
                        }

                        let mut sad = 0u64;
                        let mut samples = 0u64;

                        match metric {
                            AlignMetric::Sad => {
                                for y in (y_start..y_end).step_by(step) {
                                    let prev_row = prev.row(y);
                                    let next_row = next.row((y as isize - dy) as usize);
                                    match channels {
                                        1 => {
                                            for x in (0..overlap).step_by(step) {
                                                sad += prev_row[prev_x0 + x].abs_diff(next_row[x]) as u64;
                                                samples += 1;
                                            }
                                        }
                                        3 => {
                                            for x in (0..overlap).step_by(step) {
                                                let p_idx = (prev_x0 + x) * 3;
                                                let n_idx = x * 3;
                                                sad += prev_row[p_idx].abs_diff(next_row[n_idx]) as u64
                                                    + prev_row[p_idx + 1].abs_diff(next_row[n_idx + 1]) as u64
                                                    + prev_row[p_idx + 2].abs_diff(next_row[n_idx + 2]) as u64;
                                                samples += 3;
                                            }
                                        }
                                        4 => {
                                            for x in (0..overlap).step_by(step) {
                                                let p_idx = (prev_x0 + x) * 4;
                                                let n_idx = x * 4;
                                                sad += prev_row[p_idx].abs_diff(next_row[n_idx]) as u64
                                                    + prev_row[p_idx + 1].abs_diff(next_row[n_idx + 1]) as u64
                                                    + prev_row[p_idx + 2].abs_diff(next_row[n_idx + 2]) as u64
                                                    + prev_row[p_idx + 3].abs_diff(next_row[n_idx + 3]) as u64;
                                                samples += 4;
                                            }
                                        }
                                        _ => {
                                            for x in (0..overlap).step_by(step) {
                                                let p_idx = (prev_x0 + x) * channels;
                                                let n_idx = x * channels;
                                                for c in 0..channels {
                                                    sad += prev_row[p_idx + c].abs_diff(next_row[n_idx + c]) as u64;
                                                }
                                                samples += channels as u64;
                                            }
                                        }
                                    }
                                }
                            }
                            AlignMetric::ZeroMeanSad => {
                                let mut sum_p = [0u64; 4];
                                let mut sum_n = [0u64; 4];
                                let mut px_count = 0u64;
                                for y in (y_start..y_end).step_by(step) {
                                    let prev_row = prev.row(y);
                                    let next_row = next.row((y as isize - dy) as usize);
                                    for x in (0..overlap).step_by(step) {
                                        let p_idx = (prev_x0 + x) * channels;
                                        let n_idx = x * channels;
                                        for c in 0..channels {
                                            sum_p[c] += prev_row[p_idx + c] as u64;
                                            sum_n[c] += next_row[n_idx + c] as u64;
                                        }
                                        px_count += 1;
                                    }
                                }
                                if px_count > 0 {
                                    let mut mean_p = [0i32; 4];
                                    let mut mean_n = [0i32; 4];
                                    for c in 0..channels {
                                        mean_p[c] = (sum_p[c] / px_count) as i32;
                                        mean_n[c] = (sum_n[c] / px_count) as i32;
                                    }
                                    for y in (y_start..y_end).step_by(step) {
                                        let prev_row = prev.row(y);
                                        let next_row = next.row((y as isize - dy) as usize);
                                        for x in (0..overlap).step_by(step) {
                                            let p_idx = (prev_x0 + x) * channels;
                                            let n_idx = x * channels;
                                            for c in 0..channels {
                                                let dp = prev_row[p_idx + c] as i32 - mean_p[c];
                                                let dn = next_row[n_idx + c] as i32 - mean_n[c];
                                                sad += dp.abs_diff(dn) as u64;
                                            }
                                            samples += channels as u64;
                                        }
                                    }
                                }
                            }
                            AlignMetric::Zncc => {
                                let mut sum_p = 0.0f64;
                                let mut sum_n = 0.0f64;
                                let mut sum_pp = 0.0f64;
                                let mut sum_nn = 0.0f64;
                                let mut sum_pn = 0.0f64;
                                let mut count = 0.0f64;
                                for y in (y_start..y_end).step_by(step) {
                                    let prev_row = prev.row(y);
                                    let next_row = next.row((y as isize - dy) as usize);
                                    for x in (0..overlap).step_by(step) {
                                        let p_idx = (prev_x0 + x) * channels;
                                        let n_idx = x * channels;
                                        for c in 0..channels {
                                            let p = prev_row[p_idx + c] as f64;
                                            let n = next_row[n_idx + c] as f64;
                                            sum_p += p;
                                            sum_n += n;
                                            sum_pp += p * p;
                                            sum_nn += n * n;
                                            sum_pn += p * n;
                                            count += 1.0;
                                        }
                                    }
                                }
                                if count > 0.0 {
                                    let var_p = (count * sum_pp - sum_p * sum_p).max(0.0);
                                    let var_n = (count * sum_nn - sum_n * sum_n).max(0.0);
                                    // Require std >= 3.0 to ignore uniform dark/blank regions.
                                    let min_var = 9.0 * count * count;
                                    if var_p > min_var && var_n > min_var {
                                        let cov = count * sum_pn - sum_p * sum_n;
                                        let zncc = (cov / (var_p * var_n).sqrt()).clamp(0.0, 1.0);
                                        let score = ((1.0 - zncc) * 1_000_000.0).round() as u64;
                                        if score < best_sad {
                                            best_sad = score;
                                            best_ov = overlap;
                                            best_dy = dy;
                                        }
                                    }
                                }
                            }
                        }

                        if samples > 0 {
                            let normalized = (sad * 1024) / samples;
                            if normalized < best_sad {
                                best_sad = normalized;
                                best_ov = overlap;
                                best_dy = dy;
                            }
                        }
                    }
                }
        if let Ok(mut g) = global_best.lock()
            && best_sad < g.2 {
                *g = (best_ov, best_dy, best_sad);
            }
    });
    global_best.into_inner().unwrap_or((min_ov, 0, u64::MAX))
}

/// Transposes an `ImageView` (`H x W` -> `W x H`) into an owned `ImageBuf` using cache-friendly 32x32 tiles in parallel.
pub fn transpose_view(view: ImageView<'_>) -> Result<ImageBuf, StitchError> {
    let mut out = ImageBuf::new(view.height, view.width, view.format)?;
    let channels = view.format.channels();
    let w = view.width;
    let h = view.height;
    let dst_stride = h * channels;
    let threads = crate::resolve_max_threads().min(w.max(1));

    const TILE: usize = 32;
    if threads <= 1 || w * h < 16384 {
        for y0 in (0..h).step_by(TILE) {
            let y1 = (y0 + TILE).min(h);
            for x0 in (0..w).step_by(TILE) {
                let x1 = (x0 + TILE).min(w);
                for y in y0..y1 {
                    let src_row = view.row(y);
                    for x in x0..x1 {
                        let s_idx = x * channels;
                        let d_idx = x * dst_stride + y * channels;
                        out.data[d_idx..d_idx + channels]
                            .copy_from_slice(&src_row[s_idx..s_idx + channels]);
                    }
                }
            }
        }
    } else {
        let cols_per = w.div_ceil(threads);
        let slots: Vec<std::sync::Mutex<Option<(usize, &mut [u8])>>> = out
            .data
            .chunks_mut(cols_per * dst_stride)
            .enumerate()
            .map(|(t_idx, dst_chunk)| std::sync::Mutex::new(Some((t_idx * cols_per, dst_chunk))))
            .collect();
        crate::parallel_for(slots.len(), threads, |t_idx| {
            let Some((x_start, dst_chunk)) = slots[t_idx].lock().ok().and_then(|mut g| g.take()) else {
                return;
            };
            let x_end = (x_start + cols_per).min(w);
            for y0 in (0..h).step_by(TILE) {
                let y1 = (y0 + TILE).min(h);
                for x0 in (x_start..x_end).step_by(TILE) {
                    let x1 = (x0 + TILE).min(x_end);
                    for y in y0..y1 {
                        let src_row = view.row(y);
                        for x in x0..x1 {
                            let s_idx = x * channels;
                            let d_idx = (x - x_start) * dst_stride + y * channels;
                            dst_chunk[d_idx..d_idx + channels]
                                .copy_from_slice(&src_row[s_idx..s_idx + channels]);
                        }
                    }
                }
            }
        });
    }
    Ok(out)
}

impl Aligner for SadAligner {
    fn align(&self, prev: ImageView<'_>, next: ImageView<'_>) -> Result<Alignment, StitchError> {
        if prev.format != next.format {
            return Err(StitchError::FormatMismatch {
                expected: prev.format,
                actual: next.format,
            });
        }

        let step = self.stride_step.max(1);
        let max_ov = self.max_overlap_x.min(prev.width).min(next.width);
        let min_ov = self.min_overlap_x.min(max_ov).max(1);

        let (best_ov, best_dy, best_sad) = if self.coarse_to_fine
            && max_ov.saturating_sub(min_ov) >= 128
            && prev.width.min(prev.height).min(next.width).min(next.height) >= 256
        {
            let min_dim = prev.width.min(prev.height).min(next.width).min(next.height);
            let factor = if min_dim >= 800 && max_ov.saturating_sub(min_ov) >= 512 { 8usize } else { 4usize };
            let prev_s = downscale_view(prev, factor)?;
            let next_s = downscale_view(next, factor)?;
            let (c_ov, c_dy, _) = search_sad_parallel(
                prev_s.as_view(),
                next_s.as_view(),
                (min_ov / factor).max(8),
                (max_ov / factor).max(12).min(prev_s.width).min(next_s.width),
                -(self.max_dy / factor as isize).max(2),
                (self.max_dy / factor as isize).max(2),
                1,
                self.metric,
                self.roi_margin,
            );
            let approx_ov = c_ov * factor;
            let approx_dy = c_dy * factor as isize;
            let ov_pad = factor * 6;
            let dy_pad = (factor * 4) as isize;
            let ov_lo = approx_ov.saturating_sub(ov_pad).max(min_ov);
            let ov_hi = (approx_ov + ov_pad).min(max_ov);
            let dy_lo = (approx_dy - dy_pad).max(-self.max_dy);
            let dy_hi = (approx_dy + dy_pad).min(self.max_dy);
            search_sad_parallel(prev, next, ov_lo, ov_hi, dy_lo, dy_hi, step, self.metric, self.roi_margin)
        } else {
            search_sad_parallel(prev, next, min_ov, max_ov, -self.max_dy, self.max_dy, step, self.metric, self.roi_margin)
        };

        let confidence = if self.metric == AlignMetric::Zncc {
            if best_sad == u64::MAX {
                0.0
            } else {
                (1.0 - (best_sad as f32) / 1_000_000.0).clamp(0.0, 1.0)
            }
        } else {
            let mean_diff = if best_sad == u64::MAX {
                255.0
            } else {
                (best_sad as f32) / 1024.0
            };
            (1.0 - (mean_diff / 255.0)).clamp(0.0, 1.0)
        };
        if self.min_confidence > 0.0 && confidence < self.min_confidence {
            return Err(StitchError::LowConfidence {
                confidence_x1000: (confidence * 1000.0).round() as u16,
                threshold_x1000: (self.min_confidence * 1000.0).round() as u16,
            });
        }

        Ok(Alignment {
            dx: prev.width as isize - best_ov as isize,
            dy: best_dy,
            confidence,
        })
    }
}

#[inline]
fn subpixel_peak_1d(scores: &[f32], idx: usize) -> f32 {
    if idx > 0 && idx + 1 < scores.len() {
        let y0 = scores[idx - 1] as f64;
        let y1 = scores[idx] as f64;
        let y2 = scores[idx + 1] as f64;
        let denom = y0 - 2.0 * y1 + y2;
        if denom < -1e-9 {
            let off = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            return (idx as f32) + (off as f32);
        }
    }
    idx as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let len = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
            let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va0, vb0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(va1, vb1));
        }
        i += 16;
    }
    let mut sum_v = _mm256_add_ps(acc0, acc1);
    while i + 8 <= len {
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            sum_v = _mm256_add_ps(sum_v, _mm256_mul_ps(va, vb));
        }
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), sum_v); }
    let mut sum = tmp.iter().sum::<f32>();
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let len = a.len().min(b.len());
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let va0 = vld1q_f32(a.as_ptr().add(i));
            let vb0 = vld1q_f32(b.as_ptr().add(i));
            let va1 = vld1q_f32(a.as_ptr().add(i + 4));
            let vb1 = vld1q_f32(b.as_ptr().add(i + 4));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < len {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

#[inline(always)]
fn dot_f32_slice(a: &[f32], b: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && a.len() >= 16 {
        return unsafe { dot_f32_avx2(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx2;
        if a.len() >= 8 {
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = use_avx2;
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

/// Computes normalized cross-correlation (TM_CCOEFF_NORMED) across `sectors` vertical strips
/// in parallel for vertical shifts `s in start_row..=end_row`.
///
/// `top` and `bottom` are row-major `f32` images of shape `(rows, cols)`.
/// Returns `(best_shifts, best_nccs)` of length `sectors` with 3-point subpixel refinement.
fn parallel_sector_ncc<F>(
    out_shifts: &mut [f32],
    out_nccs: &mut [f32],
    n_shifts: usize,
    eval_sector: F,
) where
    F: Fn(usize, &mut [f32]) -> (f32, f32) + Sync,
{
    let sectors = out_shifts.len();
    let threads = crate::resolve_max_threads().min(sectors).max(1);
    let chunk_sec = sectors.div_ceil(threads);
    let slots: Vec<std::sync::Mutex<Option<(usize, &mut [f32], &mut [f32])>>> = out_shifts
        .chunks_mut(chunk_sec)
        .zip(out_nccs.chunks_mut(chunk_sec))
        .enumerate()
        .map(|(t_idx, (sh_chunk, ncc_chunk))| {
            std::sync::Mutex::new(Some((t_idx * chunk_sec, sh_chunk, ncc_chunk)))
        })
        .collect();

    crate::parallel_for(slots.len(), threads, |t_idx| {
        let Some((q_base, sh_chunk, ncc_chunk)) = slots[t_idx].lock().ok().and_then(|mut g| g.take()) else {
            return;
        };
        let mut scores = vec![-1.0f32; n_shifts];
        for local_q in 0..sh_chunk.len() {
            let (shift, ncc) = eval_sector(q_base + local_q, &mut scores);
            sh_chunk[local_q] = shift;
            ncc_chunk[local_q] = ncc;
        }
    });
}

pub fn align_vertical_sectors_ncc(
    top: &[f32],
    bottom: &[f32],
    rows: usize,
    cols: usize,
    sectors: usize,
    start_row: usize,
    end_row: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut out_shifts = vec![start_row as f32; sectors];
    let mut out_nccs = vec![-1.0f32; sectors];
    if sectors == 0 || rows == 0 || cols < sectors || end_row < start_row || end_row >= rows {
        return (out_shifts, out_nccs);
    }
    let h_tpl = rows - end_row;
    if h_tpl < 20 || top.len() < rows * cols || bottom.len() < rows * cols {
        return (out_shifts, out_nccs);
    }

    let sector_w = cols / sectors;
    let n_shifts = end_row - start_row + 1;
    let n_elem = (h_tpl * sector_w) as f64;

    let use_avx2 = crate::has_avx2();

    parallel_sector_ncc(&mut out_shifts, &mut out_nccs, n_shifts, |q, scores| {
        let c0 = q * sector_w;

        // Precompute bottom template mean & variance for this sector.
        let mut sum_b = 0.0f64;
        let mut sum_bb = 0.0f64;
        for y in 0..h_tpl {
            let row = &bottom[y * cols + c0..y * cols + c0 + sector_w];
            for &v in row {
                let vf = v as f64;
                sum_b += vf;
                sum_bb += vf * vf;
            }
        }
        let var_b = (sum_bb - (sum_b * sum_b) / n_elem).max(0.0);

        // Precompute per-row sums & sum-of-squares for top[start_row..rows, c0..c1]
        // so we can slide the template in O(1) for mean/var per shift.
        let top_h = rows - start_row;
        let mut row_sum = vec![0.0f64; top_h];
        let mut row_sq = vec![0.0f64; top_h];
        for y in 0..top_h {
            let row = &top[(start_row + y) * cols + c0..(start_row + y) * cols + c0 + sector_w];
            let mut rs = 0.0f64;
            let mut rq = 0.0f64;
            for &v in row {
                let vf = v as f64;
                rs += vf;
                rq += vf * vf;
            }
            row_sum[y] = rs;
            row_sq[y] = rq;
        }

        let mut win_sum = row_sum[..h_tpl].iter().sum::<f64>();
        let mut win_sq = row_sq[..h_tpl].iter().sum::<f64>();

        let mut best_idx = 0usize;
        let mut best_val = -1.0f32;

        for s_idx in 0..n_shifts {
            if s_idx > 0 {
                win_sum += row_sum[s_idx + h_tpl - 1] - row_sum[s_idx - 1];
                win_sq += row_sq[s_idx + h_tpl - 1] - row_sq[s_idx - 1];
            }
            let var_a = (win_sq - (win_sum * win_sum) / n_elem).max(0.0);
            let denom = (var_a * var_b).sqrt();
            let ncc = if denom > 1e-9 {
                let mut dot = 0.0f64;
                for y in 0..h_tpl {
                    let ta = &top[(start_row + s_idx + y) * cols + c0
                        ..(start_row + s_idx + y) * cols + c0 + sector_w];
                    let tb = &bottom[y * cols + c0..y * cols + c0 + sector_w];
                    dot += dot_f32_slice(ta, tb, use_avx2) as f64;
                }
                ((dot - (win_sum * sum_b) / n_elem) / denom) as f32
            } else {
                0.0f32
            };
            scores[s_idx] = ncc;
            if ncc > best_val {
                best_val = ncc;
                best_idx = s_idx;
            }
        }

        ((start_row as f32) + subpixel_peak_1d(scores, best_idx), best_val)
    });

    (out_shifts, out_nccs)
}

/// Computes horizontal circular-wrapped NCC across `sectors` strips at the seam
/// for shifts `d in -(limit as isize)..=(limit as isize)`.
///
/// `sa` and `sb` are row-major `f32` images of shape `(band, cols)`.
/// Returns `(best_dxs, best_nccs)` of length `sectors` with 3-point subpixel refinement.
pub fn align_horizontal_sectors_ncc(
    sa: &[f32],
    sb: &[f32],
    band: usize,
    cols: usize,
    sectors: usize,
    limit: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut out_dx = vec![0.0f32; sectors];
    let mut out_nccs = vec![-1.0f32; sectors];
    if sectors == 0 || band == 0 || cols < sectors || sa.len() < band * cols || sb.len() < band * cols {
        return (out_dx, out_nccs);
    }

    let sector_w = cols / sectors;
    let lim = limit as isize;
    let n_shifts = 2 * limit + 1;
    let n_elem = (band * sector_w) as f64;

    // Precompute column sums & prefix sums for `sb` so `sum_b`/`sum_bb` for any shift are O(1).
    let mut col_sum = vec![0.0f64; cols];
    let mut col_sq = vec![0.0f64; cols];
    for y in 0..band {
        let rb = &sb[y * cols..(y + 1) * cols];
        for (x, &v) in rb.iter().enumerate() {
            let vf = v as f64;
            col_sum[x] += vf;
            col_sq[x] += vf * vf;
        }
    }
    let mut pref_sum = vec![0.0f64; cols + 1];
    let mut pref_sq = vec![0.0f64; cols + 1];
    for x in 0..cols {
        pref_sum[x + 1] = pref_sum[x] + col_sum[x];
        pref_sq[x + 1] = pref_sq[x] + col_sq[x];
    }

    let use_avx2 = crate::has_avx2();

    parallel_sector_ncc(&mut out_dx, &mut out_nccs, n_shifts, |q, scores| {
        let c0 = q * sector_w;

        let mut sum_a = 0.0f64;
        let mut sum_aa = 0.0f64;
        for y in 0..band {
            let row = &sa[y * cols + c0..y * cols + c0 + sector_w];
            for &v in row {
                let vf = v as f64;
                sum_a += vf;
                sum_aa += vf * vf;
            }
        }
        let var_a = (sum_aa - (sum_a * sum_a) / n_elem).max(0.0);

                    let mut best_idx = limit;
                    let mut best_val = -1.0f32;

                    for (s_idx, d) in (-lim..=lim).enumerate() {
                        let shift_c = ((c0 as isize + d).rem_euclid(cols as isize)) as usize;
                        let (sum_b, sum_bb) = if shift_c + sector_w <= cols {
                            (
                                pref_sum[shift_c + sector_w] - pref_sum[shift_c],
                                pref_sq[shift_c + sector_w] - pref_sq[shift_c],
                            )
                        } else {
                            let tail = shift_c + sector_w - cols;
                            (
                                (pref_sum[cols] - pref_sum[shift_c]) + pref_sum[tail],
                                (pref_sq[cols] - pref_sq[shift_c]) + pref_sq[tail],
                            )
                        };
                        let var_b = (sum_bb - (sum_b * sum_b) / n_elem).max(0.0);
                        let denom = (var_a * var_b).sqrt();
                        let ncc = if denom > 1e-9 {
                            let mut dot = 0.0f64;
                            for y in 0..band {
                                let ra = &sa[y * cols + c0..y * cols + c0 + sector_w];
                                let rb = &sb[y * cols..(y + 1) * cols];
                                if shift_c + sector_w <= cols {
                                    dot += dot_f32_slice(ra, &rb[shift_c..shift_c + sector_w], use_avx2) as f64;
                                } else {
                                    let part1 = cols - shift_c;
                                    dot += dot_f32_slice(&ra[..part1], &rb[shift_c..cols], use_avx2) as f64;
                                    dot += dot_f32_slice(&ra[part1..], &rb[..sector_w - part1], use_avx2) as f64;
                                }
                            }
                            ((dot - (sum_a * sum_b) / n_elem) / denom) as f32
                        } else {
                            0.0f32
                        };
                        scores[s_idx] = ncc;
                        if ncc > best_val {
                            best_val = ncc;
                            best_idx = s_idx;
                        }
                    }

        (subpixel_peak_1d(scores, best_idx) - (limit as f32), best_val)
    });

    (out_dx, out_nccs)
}
