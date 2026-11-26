use core::{mem::size_of, slice};

const PATTERNS: [[usize; 4]; 4] = [[0, 1, 1, 2], [2, 1, 1, 0], [1, 0, 2, 1], [1, 2, 0, 1]];

#[inline]
fn average(a: u32, b: u32) -> u32 {
    (a + b + 1) / 2
}

fn demosaic<T>(src: &[T], dst: &mut [T], width: usize, height: usize, colors: [usize; 4])
where
    T: Copy + Default + Into<u32> + TryFrom<u32>,
{
    if width < 3 || height < 3 {
        dst.fill(T::default());
        return;
    }
    let stride = width * 3;
    for y in 1..height - 1 {
        let top = &src[(y - 1) * width..y * width];
        let row = &src[y * width..(y + 1) * width];
        let bottom = &src[(y + 1) * width..(y + 2) * width];
        let output = &mut dst[y * stride..(y + 1) * stride];
        let row_colors = &colors[(y % 2) * 2..][..2];
        let red_row = row_colors.contains(&0);

        for (index, (((above, center), below), pixel)) in top
            .windows(3)
            .zip(row.windows(3))
            .zip(bottom.windows(3))
            .zip(output[3..stride - 3].chunks_exact_mut(3))
            .enumerate()
        {
            let color = row_colors[(index + 1) % 2];
            let left = center[0].into();
            let right = center[2].into();
            let up = above[1].into();
            let down = below[1].into();
            let center = center[1];
            let horizontal = average(left, right);
            let vertical = average(up, down);
            if color == 1 {
                let (red, blue) = if red_row { (horizontal, vertical) } else { (vertical, horizontal) };
                pixel[0] = T::try_from(red).unwrap_or_default();
                pixel[1] = center;
                pixel[2] = T::try_from(blue).unwrap_or_default();
            } else {
                let green = if left.abs_diff(right) > up.abs_diff(down) { vertical } else { horizontal };
                let opposite = (above[0].into() + above[2].into() + below[0].into() + below[2].into() + 2) / 4;
                pixel[color] = center;
                pixel[1] = T::try_from(green).unwrap_or_default();
                pixel[2 - color] = T::try_from(opposite).unwrap_or_default();
            }
        }
        output.copy_within(3..6, 0);
        output.copy_within(stride - 6..stride - 3, stride - 3);
    }
    dst.copy_within(stride..2 * stride, 0);
    dst.copy_within((height - 2) * stride..(height - 1) * stride, (height - 1) * stride);
}

/// Edge-aware Bayer conversion to interleaved RGB, with 8- or 16-bit samples.
///
/// # Safety
/// The buffers must be aligned for the sample type, contiguous and disjoint,
/// and contain width * height input samples and three times as many output samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_demosaic_v1(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    pattern: usize,
    sample_bytes: usize,
) -> i32 {
    let Some(&colors) = PATTERNS.get(pattern) else { return -1 };
    let Some(pixels) = width.checked_mul(height) else { return -1 };
    let Some(samples) = pixels.checked_mul(3) else { return -1 };
    if pixels == 0 || src.is_null() || dst.is_null() {
        return -1;
    }
    unsafe {
        match sample_bytes {
            1 if samples <= isize::MAX as usize => demosaic(
                slice::from_raw_parts(src, pixels), slice::from_raw_parts_mut(dst, samples),
                width, height, colors,
            ),
            2 if samples <= isize::MAX as usize / size_of::<u16>() => demosaic(
                slice::from_raw_parts(src.cast::<u16>(), pixels),
                slice::from_raw_parts_mut(dst.cast::<u16>(), samples), width, height, colors,
            ),
            _ => return -1,
        }
    }
    0
}

/// Decode the Mars/Hikrobot format that stores four high bytes followed by one
/// byte containing the four low two-bit samples.
///
/// # Safety
/// src must be valid for height * stride bytes and dst for width * height
/// aligned u16 samples. The buffers must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_unpack_mono10_v1(
    src: *const u8,
    dst: *mut u16,
    width: usize,
    height: usize,
    stride: usize,
) -> i32 {
    let Some(row_bytes) = (width / 4).checked_mul(5) else { return -1 };
    let Some(input_len) = stride.checked_mul(height) else { return -1 };
    let Some(pixels) = width.checked_mul(height) else { return -1 };
    if pixels == 0 || width % 4 != 0 || stride < row_bytes || src.is_null() || dst.is_null()
        || input_len > isize::MAX as usize || pixels > isize::MAX as usize / size_of::<u16>()
    {
        return -1;
    }
    let input = unsafe { slice::from_raw_parts(src, input_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, pixels) };
    for (row, out) in input.chunks_exact(stride).zip(output.chunks_exact_mut(width)) {
        for (packed, pixels) in row[..row_bytes].chunks_exact(5).zip(out.chunks_exact_mut(4)) {
            for (index, pixel) in pixels.iter_mut().enumerate() {
                *pixel = (u16::from(packed[index]) << 2) | (u16::from(packed[4] >> (2 * index)) & 3);
            }
        }
    }
    0
}
