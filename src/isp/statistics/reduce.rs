use super::{StatisticsConfig, parallel_for, parallel_threads};
use std::sync::OnceLock;

pub(super) const COUNT: u32 = 1;
pub(super) const NONZERO: u32 = 2;
pub(super) const SUM: u32 = 4;
pub(super) const MIN: u32 = 8;
pub(super) const MAX: u32 = 16;
pub(super) const MEAN: u32 = 32;
pub(super) const STD: u32 = 128;
pub(super) const ARGMIN: u32 = 256;
pub(super) const ARGMAX: u32 = 512;
pub(super) const DEFAULT: u32 = 255;
pub(super) const MOMENTS: u32 = 64 | STD;
pub(super) const NEED_SUM: u32 = SUM | MEAN | MOMENTS;

#[repr(C)]
#[derive(Default, Debug, Copy, Clone)]
pub struct StatisticsResultV2 {
    pub count: u64,
    pub nonzero: u64,
    pub integer_sum: u64,
    pub argmin: u64,
    pub argmax: u64,
    pub sum: f64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub variance: f64,
    pub stddev: f64,
}

#[derive(Default)]
struct Partial {
    result: StatisticsResultV2,
    correction: f64,
    squares: u128,
    samples: Vec<f32>,
}

impl Partial {
    // Neumaier compensation also handles cancellation when |x| exceeds |sum|.
    fn add(&mut self, x: f64) {
        let sum = self.result.sum;
        let next = sum + x;
        self.correction += if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        self.result.sum = next;
    }

    fn extrema(&mut self, fields: u32, lo: f64, hi: f64, i: u64, j: u64) {
        let r = &mut self.result;
        if fields & (MIN | ARGMIN) != 0 && (r.count == 0 || lo < r.min) {
            r.min = lo;
            r.argmin = i;
        }
        if fields & (MAX | ARGMAX) != 0 && (r.count == 0 || hi > r.max) {
            r.max = hi;
            r.argmax = j;
        }
    }

    fn merge(&mut self, other: Self, fields: u32) {
        let r = other.result;
        if r.count == 0 { return; }
        self.extrema(fields, r.min, r.max, r.argmin, r.argmax);
        self.result.count += r.count;
        self.result.nonzero += r.nonzero;
        self.result.integer_sum += r.integer_sum;
        self.squares += other.squares;
        self.add(r.sum);
        self.add(other.correction);
        self.samples.extend(other.samples);
    }
}

fn visit<T: Copy + Into<f64>>(
    src: &[T], mask: Option<&[u8]>, c: &StatisticsConfig, rows: std::ops::Range<usize>,
    mut take: impl FnMut(usize, u64, f64),
) {
    for y in rows {
        let first = y * c.width + c.x;
        let row = &src[first * c.channels..][..c.roi_width * c.channels];
        if mask.is_none() && (c.per_channel == 0 || c.channels == 1) {
            let base = first * c.channels;
            for (i, &v) in row.iter().enumerate() {
                take(0, (base + i) as u64, v.into());
            }
            continue;
        }
        for (x, pixel) in row.chunks_exact(c.channels).enumerate() {
            let p = first + x;
            if mask.is_some_and(|m| m[p] == 0) { continue; }
            for (ch, &value) in pixel.iter().enumerate() {
                let index = if c.per_channel == 1 { p } else { p * c.channels + ch };
                take(ch * c.per_channel, index as u64, value.into());
            }
        }
    }
}

// Keep the inner integer loop free of conversions to f64 and flag checks.
pub(super) fn simple_integer<T: Copy + Into<u64> + Sync>(
    src: &[T], c: &StatisticsConfig, fields: u32, out: &mut [StatisticsResultV2],
) {
    let samples = c.roi_width * c.roi_height * c.channels;
    let n = (samples / out.len()) as u64;
    out.fill(StatisticsResultV2 { count: n, ..Default::default() });
    if fields == COUNT { return; }
    let threads = parallel_threads(c.roi_height, samples, 131072);
    let rows = c.roi_height.div_ceil(threads);
    let parts: Vec<_> = (0..threads).map(|_| OnceLock::new()).collect();
    parallel_for(threads, threads, |i| {
        parts[i].get_or_init(|| {
            let mut sums = [0u64; 4];
            let first = c.y + i * rows;
            for y in first..(first + rows).min(c.y + c.roi_height) {
                let offset = (y * c.width + c.x) * c.channels;
                let row = &src[offset..][..c.roi_width * c.channels];
                if out.len() == 1 {
                    sums[0] += row.iter().copied().map(Into::<u64>::into).sum::<u64>();
                } else {
                    for pixel in row.chunks_exact(c.channels) {
                        for (dst, &x) in sums.iter_mut().zip(pixel) {
                            *dst += x.into();
                        }
                    }
                }
            }
            sums
        });
    });
    for part in parts {
        for (r, sum) in out.iter_mut().zip(part.into_inner().unwrap()) {
            r.integer_sum += sum;
        }
    }
    for r in out {
        r.sum = r.integer_sum as f64;
        if fields & MEAN != 0 { r.mean = r.sum / n as f64; }
    }
}

// Fixed row blocks and ordered combination keep rounding and ties independent
// of the configured worker count. Only F32 percentile requests retain samples.
#[allow(clippy::too_many_arguments)]
pub(super) fn reduce<T: Copy + Into<f64> + Sync>(
    src: &[T], mask: Option<&[u8]>, c: &StatisticsConfig, fields: u32, omit: bool,
    qs: &[f64], vals: &mut [f64], out: &mut [StatisticsResultV2],
) -> i32 {
    let float = size_of::<T>() == 4;
    let ddof = if fields & MOMENTS != 0 { c.ddof as u64 } else { 0 };
    let rows = (65536 / (c.roi_width * c.channels)).max(1).max(c.roi_height.div_ceil(256));
    let blocks = c.roi_height.div_ceil(rows);
    let threads = parallel_threads(blocks, c.roi_width * c.roi_height * c.channels, 131072);
    let range = |b: usize| {
        let start = c.y + b * rows;
        start..(start + rows).min(c.y + c.roi_height)
    };
    let parts: Vec<_> = (0..blocks).map(|_| OnceLock::new()).collect();
    parallel_for(blocks, threads, |b| {
        parts[b].get_or_init(|| {
            let mut local: [Partial; 4] = Default::default();
            let mut invalid = false;
            visit(src, mask, c, range(b), |g, index, v| {
                if float && !v.is_finite() {
                    invalid = !omit;
                    return;
                }
                let p = &mut local[g];
                p.extrema(fields, v, v, index, index);
                p.result.count += 1;
                if fields & NONZERO != 0 && v != 0.0 { p.result.nonzero += 1; }
                if fields & NEED_SUM != 0 {
                    if float {
                        p.add(v);
                    } else {
                        let u = v as u64;
                        p.result.integer_sum += u;
                        if fields & MOMENTS != 0 { p.squares += u128::from(u * u); }
                    }
                }
                if !qs.is_empty() { p.samples.push(v as f32); }
            });
            (!invalid).then_some(local)
        });
    });
    let mut total: [Partial; 4] = Default::default();
    for slot in parts {
        let Some(local) = slot.into_inner().flatten() else { return -3 };
        for (dst, p) in total.iter_mut().zip(local) {
            dst.merge(p, fields);
        }
    }
    for (r, p) in out.iter_mut().zip(&mut total) {
        *r = p.result;
        if r.count <= ddof { return -2; }
        r.sum = if float { r.sum + p.correction } else { r.integer_sum as f64 };
        if fields & MEAN != 0 || (float && fields & MOMENTS != 0) {
            r.mean = r.sum / r.count as f64;
        }
    }
    if float && fields & MOMENTS != 0 {
        // Center before squaring to avoid cancellation for high DC offsets.
        let centered: Vec<_> = (0..blocks).map(|_| OnceLock::new()).collect();
        parallel_for(blocks, threads, |b| {
            centered[b].get_or_init(|| {
                let mut sums = [0.0; 4];
                visit(src, mask, c, range(b), |g, _, v| {
                    if v.is_finite() { sums[g] += (v - out[g].mean).powi(2); }
                });
                sums
            });
        });
        for slot in centered {
            for (r, sum) in out.iter_mut().zip(slot.into_inner().unwrap()) {
                r.variance += sum;
            }
        }
    }
    for (g, r) in out.iter_mut().enumerate() {
        if fields & MOMENTS != 0 {
            if float {
                r.variance /= (r.count - ddof) as f64;
            } else {
                let num = total[g].squares * u128::from(r.count) - u128::from(r.integer_sum).pow(2);
                r.variance = num as f64 / (r.count as f64 * (r.count - ddof) as f64);
            }
            if fields & STD != 0 { r.stddev = r.variance.sqrt(); }
        }
        if !qs.is_empty() {
            let data = &mut total[g].samples;
            data.sort_unstable_by(f32::total_cmp);
            for (i, q) in qs.iter().enumerate() {
                let rank = (q / 100.0) * (data.len() - 1) as f64;
                let lo = data[rank as usize] as f64;
                let hi = data[rank.ceil() as usize] as f64;
                vals[g * qs.len() + i] = lo + (hi - lo) * rank.fract();
            }
        }
    }
    0
}
