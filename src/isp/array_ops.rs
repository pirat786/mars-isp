//! Packed arrays are split into outer blocks, axis elements and inner lanes.
use crate::{ffi_slice, ffi_slice_mut, parallel_for, parallel_rows_mut, parallel_threads, parallel_zip_rows};
use crate::pool::array_chunk;

const PARALLEL: usize = 131_072;

trait Sample: Copy + Send + Sync {
    type Sum: Copy + Send + From<Self> + std::ops::Add<Output = Self::Sum>;
    fn diff(self, prev: Self) -> Self;
}

impl Sample for u8 {
    type Sum = u64;
    fn diff(self, prev: Self) -> Self { self.wrapping_sub(prev) }
}
impl Sample for u16 {
    type Sum = u64;
    fn diff(self, prev: Self) -> Self { self.wrapping_sub(prev) }
}
impl Sample for f32 {
    type Sum = f32;
    fn diff(self, prev: Self) -> Self { self - prev }
}

macro_rules! dispatch {
    ($bytes:expr, $kernel:ident, $($arg:expr),+) => {
        match $bytes {
            1 => unsafe { $kernel::<u8>($($arg),+) },
            2 => unsafe { $kernel::<u16>($($arg),+) },
            4 => unsafe { $kernel::<f32>($($arg),+) },
            _ => None,
        }.map_or(-1, |_| 0)
    };
}

unsafe fn axis<T: Sample>(
    src: *const u8, dst: *mut u8, outer: usize, n: usize, inner: usize, op: u32, shift: usize,
) -> Option<()> {
    let block = n.checked_mul(inner)?;
    let len = outer.checked_mul(block)?;
    let s = unsafe { ffi_slice(src.cast::<T>(), len) }?;
    if op == 1 {
        let d = unsafe { ffi_slice_mut(dst.cast::<T::Sum>(), len) }?;
        if outer == 1 && inner >= 64 && len >= PARALLEL {
            const STRIP: usize = 256;
            let n_strips = inner.div_ceil(STRIP);
            let threads = parallel_threads(n_strips, len, PARALLEL);
            if threads > 1 {
                #[derive(Clone, Copy)]
                struct SendMut<U>(*mut U);
                unsafe impl<U> Send for SendMut<U> {}
                unsafe impl<U> Sync for SendMut<U> {}
                let d_ptr = SendMut(d.as_mut_ptr());
                parallel_for(n_strips, threads, |strip_idx| {
                    let c0 = strip_idx * STRIP;
                    let c1 = (c0 + STRIP).min(inner);
                    let dp = d_ptr;
                    for c in c0..c1 {
                        unsafe { *dp.0.add(c) = T::Sum::from(s[c]); }
                    }
                    for row in 1..n {
                        let base = row * inner;
                        let prev = base - inner;
                        for c in c0..c1 {
                            unsafe {
                                *dp.0.add(base + c) = *dp.0.add(prev + c) + T::Sum::from(s[base + c]);
                            }
                        }
                    }
                });
                return Some(());
            }
        }
        parallel_zip_rows(s, d, block, block, outer, len, PARALLEL, |_, a, b| {
            for (input, output) in a.chunks_exact(block).zip(b.chunks_exact_mut(block)) {
                for i in 0..inner { output[i] = T::Sum::from(input[i]); }
                for i in inner..block {
                    output[i] = output[i - inner] + T::Sum::from(input[i]);
                }
            }
        });
    } else {
        let out_block = if op == 0 { block - inner } else { block };
        let d = unsafe { ffi_slice_mut(dst.cast::<T>(), outer * out_block) }?;
        if outer == 1 && len >= PARALLEL {
            let chunk = array_chunk().max(65_536);
            if op == 0 {
                parallel_rows_mut(d, chunk, out_block.div_ceil(chunk), out_block, PARALLEL, |r0, sub| {
                    let start = r0 * chunk;
                    for (i, dst) in sub.iter_mut().enumerate() {
                        *dst = s[start + i + inner].diff(s[start + i]);
                    }
                });
            } else {
                let cut = (n - shift) * inner;
                let split = block - cut;
                parallel_rows_mut(d, chunk, block.div_ceil(chunk), block, PARALLEL, |r0, sub| {
                    let start = r0 * chunk;
                    let end = start + sub.len();
                    if start < split {
                        let left_end = end.min(split);
                        let left_len = left_end - start;
                        sub[..left_len].copy_from_slice(&s[cut + start..cut + left_end]);
                        if end > split {
                            let right_len = end - split;
                            sub[left_len..].copy_from_slice(&s[..right_len]);
                        }
                    } else {
                        let r_start = start - split;
                        sub.copy_from_slice(&s[r_start..r_start + sub.len()]);
                    }
                });
            }
            return Some(());
        }
        parallel_zip_rows(s, d, block, out_block, outer, len, PARALLEL, |_, a, b| {
            for (input, output) in a.chunks_exact(block).zip(b.chunks_exact_mut(out_block)) {
                if op == 0 {
                    for (i, dst) in output.iter_mut().enumerate() {
                        *dst = input[i + inner].diff(input[i]);
                    }
                } else {
                    let cut = (n - shift) * inner;
                    let (left, right) = output.split_at_mut(block - cut);
                    left.copy_from_slice(&input[cut..]);
                    right.copy_from_slice(&input[..cut]);
                }
            }
        });
    }
    Some(())
}

/// # Safety
/// Input and output must be disjoint, aligned and sized as in aravis_capture.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_axis_v1(
    src: *const u8, dst: *mut u8, outer: usize, n: usize, inner: usize,
    bytes: usize, op: u32, shift: usize,
) -> i32 {
    if outer == 0 || inner == 0 || n == 0 || op > 2 || (op == 0 && n < 2)
        || shift >= n || (op == 1 && bytes < 4 && n as u64 > u64::MAX / 65535)
    {
        return -1;
    }
    dispatch!(bytes, axis, src, dst, outer, n, inner, op, shift)
}

fn select_groups<T: Copy, const C: usize>(mask: &[u8], a: &[T], b: &[T], dst: &mut [T], start: usize) {
    for (i, group) in dst.as_chunks_mut::<C>().0.iter_mut().enumerate() {
        let input = if mask[start / C + i] != 0 { a } else { b };
        if input.len() == 1 {
            group.fill(input[0]);
        } else {
            let offset = start + i * C;
            group.copy_from_slice(&input[offset..offset + C]);
        }
    }
}

unsafe fn choose<T: Sample>(
    mask: *const u8, x: *const u8, y: *const u8, dst: *mut u8,
    len: usize, repeat: usize, scalars: u32,
) -> Option<()> {
    let m = unsafe { ffi_slice(mask, len / repeat) }?;
    let a = unsafe { ffi_slice(x.cast::<T>(), if scalars & 1 == 0 { len } else { 1 }) }?;
    let b = unsafe { ffi_slice(y.cast::<T>(), if scalars & 2 == 0 { len } else { 1 }) }?;
    let d = unsafe { ffi_slice_mut(dst.cast::<T>(), len) }?;
    let chunk = array_chunk() * repeat;
    parallel_rows_mut(d, chunk, len.div_ceil(chunk), len, PARALLEL, |row, sub| {
        let start = row * chunk;
        match repeat {
            1 => select_groups::<_, 1>(m, a, b, sub, start),
            2 => select_groups::<_, 2>(m, a, b, sub, start),
            3 => select_groups::<_, 3>(m, a, b, sub, start),
            4 => select_groups::<_, 4>(m, a, b, sub, start),
            _ => unreachable!(),
        }
    });
    Some(())
}

/// Stretch the full U8/U16 range with exact endpoints and ties rounded up.
///
/// # Safety
/// src and dst must span len aligned samples and be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_normalize_uint_v1(
    src: *const u8, dst: *mut u8, len: usize, bytes: usize, lo: u32, hi: u32,
) -> i32 {
    if !matches!(bytes, 1 | 2) || lo > hi || hi >= 1u32 << (8 * bytes) {
        return -1;
    }
    let (mut low, mut high) = (0., 0.);
    let rc = unsafe { super::mars_isp_minmax_v1(src, len, bytes, &mut low, &mut high) };
    if rc != 0 { return rc; }
    let span = (high - low) as u64;
    let convert = |x: usize| {
        // A lookup table also contains entries outside the observed interval.
        let delta = (x as u64).saturating_sub(low as u64).min(span);
        lo as u64 + (delta * (hi - lo) as u64 + span / 2) / span.max(1)
    };
    if bytes == 1 {
        let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1 };
        let Some(d) = (unsafe { ffi_slice_mut(dst, len) }) else { return -1 };
        super::array::map_integer::<_, _, 256>(s, d, |x| convert(x) as u8);
    } else {
        let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1 };
        let Some(d) = (unsafe { ffi_slice_mut(dst.cast::<u16>(), len) }) else { return -1 };
        super::array::map_integer::<_, _, 65536>(s, d, |x| convert(x) as u16);
    }
    0
}

/// # Safety
/// Each input spans len samples or one scalar. Mask spans len/repeat bytes.
/// Destination must be separate, aligned and writable for len samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_where_v1(
    mask: *const u8, x: *const u8, y: *const u8, dst: *mut u8,
    len: usize, repeat: usize, bytes: usize, scalars: u32,
) -> i32 {
    if len == 0 || !(1..=4).contains(&repeat) || len % repeat != 0 || scalars > 3 {
        return -1;
    }
    dispatch!(bytes, choose, mask, x, y, dst, len, repeat, scalars)
}

fn interpolate(x: f64, xp: &[f64], fp: &[f64]) -> f32 {
    let last = xp.len() - 1;
    if x.is_nan() { return f32::NAN; }
    if x <= xp[0] { return fp[0] as f32; }
    if x >= xp[last] { return fp[last] as f32; }
    let i = xp.partition_point(|&k| k <= x) - 1;
    let t = (x - xp[i]) / (xp[i + 1] - xp[i]);
    (fp[i] + t * (fp[i + 1] - fp[i])) as f32
}

/// # Safety
/// xp and fp each hold n doubles. The separate src and dst span len samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_interp_v1(
    src: *const u8, dst: *mut f32, len: usize, bytes: usize,
    xp: *const f64, fp: *const f64, n: usize,
) -> i32 {
    let Some(xs) = (unsafe { ffi_slice(xp, n) }) else { return -1 };
    let Some(ys) = (unsafe { ffi_slice(fp, n) }) else { return -1 };
    if len == 0 || n == 0 || xs.windows(2).any(|p| p[0] >= p[1])
        || xs.iter().chain(ys).any(|&v| !(v as f32).is_finite())
    {
        return -1;
    }
    let Some(d) = (unsafe { ffi_slice_mut(dst, len) }) else { return -1 };
    match bytes {
        1 => {
            let Some(s) = (unsafe { ffi_slice(src, len) }) else { return -1 };
            super::array::map_integer::<_, _, 256>(s, d, |x| interpolate(x as f64, xs, ys));
        }
        2 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<u16>(), len) }) else { return -1 };
            super::array::map_integer::<_, _, 65536>(s, d, |x| interpolate(x as f64, xs, ys));
        }
        4 => {
            let Some(s) = (unsafe { ffi_slice(src.cast::<f32>(), len) }) else { return -1 };
            parallel_zip_rows(s, d, array_chunk(), array_chunk(), len.div_ceil(array_chunk()), len, PARALLEL, |_, a, b| {
                for (&x, y) in a.iter().zip(b) { *y = interpolate(x as f64, xs, ys); }
            });
        }
        _ => return -1,
    }
    0
}

/// # Safety
/// src and sizes each span count entries. Input i spans rows*sizes[i] bytes.
/// Output must be disjoint from all inputs and writable for the combined size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_join_v1(
    src: *const *const u8, sizes: *const usize, count: usize, rows: usize, dst: *mut u8,
) -> i32 {
    if count == 0 || rows == 0 { return -1; }
    let Some(ptrs) = (unsafe { ffi_slice(src, count) }) else { return -1 };
    let Some(sizes) = (unsafe { ffi_slice(sizes, count) }) else { return -1 };
    let Some(stride) = sizes.iter().copied().try_fold(0usize, usize::checked_add) else { return -1 };
    let Some(len) = stride.checked_mul(rows) else { return -1 };
    if sizes.contains(&0) { return -1; }
    let Some(d) = (unsafe { ffi_slice_mut(dst, len) }) else { return -1 };
    let mut inputs = Vec::with_capacity(count);
    for (&ptr, &size) in ptrs.iter().zip(sizes) {
        let Some(s) = (unsafe { ffi_slice(ptr, rows * size) }) else { return -1 };
        inputs.push(s);
    }
    if rows == 1 {
        let chunk = array_chunk().max(65_536);
        let mut offset = 0usize;
        for (s, &size) in inputs.iter().zip(sizes) {
            let dst_slice = &mut d[offset..offset + size];
            if size >= PARALLEL {
                parallel_zip_rows(s, dst_slice, chunk, chunk, size.div_ceil(chunk), size, PARALLEL, |_, a, b| {
                    b.copy_from_slice(a);
                });
            } else {
                dst_slice.copy_from_slice(s);
            }
            offset += size;
        }
        return 0;
    }
    parallel_rows_mut(d, stride, rows, len, PARALLEL, |start, sub| {
        for (i, row) in sub.chunks_exact_mut(stride).enumerate() {
            let mut offset = 0;
            for (s, &size) in inputs.iter().zip(sizes) {
                let first = (start + i) * size;
                row[offset..offset + size].copy_from_slice(&s[first..first + size]);
                offset += size;
            }
        }
    });
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_lanes_and_wrapping() {
        let a = [10u8, 2, 1, 3, 42, 8];
        let mut d = [0u8; 6];
        let mut sums = [0u64; 6];
        unsafe {
            assert_eq!(mars_isp_axis_v1(a.as_ptr(), d.as_mut_ptr(), 1, 3, 2, 1, 0, 0), 0);
            assert_eq!(&d[..4], &[247, 1, 41, 5]);
            assert_eq!(mars_isp_axis_v1(a.as_ptr(), d.as_mut_ptr(), 1, 3, 2, 1, 2, 1), 0);
            assert_eq!(d, [42, 8, 10, 2, 1, 3]);
            assert_eq!(mars_isp_axis_v1(a.as_ptr(), sums.as_mut_ptr().cast(), 1, 3, 2, 1, 1, 0), 0);
            assert_eq!(sums, [10, 2, 11, 5, 53, 13]);
            assert_eq!(mars_isp_axis_v1(a.as_ptr(), d.as_mut_ptr(), 1, 3, 2, 1, 2, 3), -1);
            assert_eq!(mars_isp_axis_v1(a.as_ptr(), d.as_mut_ptr(), 1, usize::MAX, 2, 1, 2, 0), -1);
        }
    }

    #[test]
    fn scalar_selection_and_unequal_blocks() {
        let a = [1u8, 2, 3, 4];
        let b = [5u8, 6];
        let sizes = [2usize, 1];
        let mut dst = [0u8; 6];
        unsafe {
            assert_eq!(mars_isp_join_v1([a.as_ptr(), b.as_ptr()].as_ptr(), sizes.as_ptr(),
                                        2, 2, dst.as_mut_ptr()), 0);
            assert_eq!(dst, [1, 2, 5, 3, 4, 6]);
            assert_eq!(mars_isp_where_v1([0, 2].as_ptr(), a.as_ptr(), b.as_ptr(),
                                         dst.as_mut_ptr(), 4, 2, 1, 2), 0);
            assert_eq!(&dst[..4], &[5, 5, 3, 4]);
        }
    }

    #[test]
    fn normalize_highlights_preserves_endpoints() {
        let src = [65520u16, 65521, 65535];
        let mut dst = [0u16; 3];
        unsafe {
            assert_eq!(mars_isp_normalize_uint_v1(src.as_ptr().cast(), dst.as_mut_ptr().cast(),
                                                  3, 2, 0, 65535), 0);
        }
        assert_eq!(dst, [0, 4369, 65535]);
    }

    #[test]
    fn lut_matches_direct_for_every_u16() {
        let data: Vec<u16> = (0..=u16::MAX).cycle().take(4 * 65536).collect();
        let mut result = vec![0f32; data.len()];
        let x = [10., 63., 4095., 65000.];
        let y = [2., 0., -3., 1.];
        unsafe {
            assert_eq!(mars_isp_interp_v1(data.as_ptr().cast(), result.as_mut_ptr(),
                                         data.len(), 2, x.as_ptr(), y.as_ptr(), 4), 0);
        }
        for (&v, &r) in data.iter().zip(&result) {
            assert_eq!(r, interpolate(v.into(), &x, &y));
        }
    }
}
