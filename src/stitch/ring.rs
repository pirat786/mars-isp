//! Small in-plane rotation and closure of already unwrapped panoramas.
use super::pyramid::{correlation, gray_sample};
use super::{
    blend::{Blender, FeatherBlender}, ImageBuf, ImageView, MarsStitchFrame, MarsStitchResult,
    PixelFormat, collect_views, transpose_view,
};
use crate::{ffi_slice_mut, mars_isp_phase_correlate_v1, parallel_rows_mut};

fn patch(view: ImageView<'_>, x: usize, y: usize, dst: &mut ImageBuf) {
    let c = view.format.channels();
    for (j, row) in dst.data.chunks_exact_mut(dst.width).enumerate() {
        let pixels = &view.row(y + j)[x * c..];
        for (v, p) in row.iter_mut().zip(pixels.chunks_exact(c)) {
            *v = gray_sample(p);
        }
    }
}

fn gray(w: usize, h: usize) -> Result<ImageBuf, i32> {
    ImageBuf::new(w, h, PixelFormat::Gray8).map_err(|_| -1)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    (v[v.len()/2] + v[(v.len()-1)/2]) * 0.5
}

// A pair of displacement vectors cancels translation. Estimate the change in
// orientation of the baseline between their centers and discard outliers.
fn rotation(a: ImageView<'_>, b: ImageView<'_>, dx: isize, dy: isize) -> Result<[f64; 3], i32> {
    let (ax, ay) = (dx.max(0) as usize, dy.max(0) as usize);
    let (bx, by) = (dx.min(0).unsigned_abs(), dy.min(0).unsigned_abs());
    let w = a.width.saturating_sub(ax).min(b.width.saturating_sub(bx));
    let h = a.height.saturating_sub(ay).min(b.height.saturating_sub(by));
    if a.format != b.format || w.min(h) < 32 || w.max(h) < 64 {
        return Err(-1);
    }
    let opt = crate::settings::current();
    let size = (w.min(h) / 2).clamp(32, opt.rotation_tile as usize);
    let mut left = gray(size, size)?;
    let mut right = gray(size, size)?;
    let mut points = Vec::new();
    let positions = |n: usize| {
        let span = (n - size).min(8 * size);
        let start = (n - size - span) / 2;
        let count = if span == 0 { 1 } else if span < size { 2 } else { 4 };
        (0..count).map(move |i| start + span * i / (count - 1).max(1))
    };
    for y in positions(h) {
        for x in positions(w) {
            patch(a, ax + x, ay + y, &mut left);
            patch(b, bx + x, by + y, &mut right);
            let mut shift = [0.; 3];
            // Two packed gray squares and a separate output triple.
            let rc = unsafe {
                mars_isp_phase_correlate_v1(left.data.as_ptr(), right.data.as_ptr(),
                    size, size, 1, 1, 1, shift.as_mut_ptr())
            };
            let [u, v, gap] = shift;
            if rc == 0 && gap >= opt.rotation_gap && u.abs().max(v.abs()) < size as f64 * 0.42 {
                points.push((x as f64, y as f64, u, v, gap));
            }
        }
    }
    if points.len() < 3 { return Err(-2); }
    let mut angles = Vec::new();
    for (i, &(x, y, u, v, _)) in points.iter().enumerate() {
        for &(xx, yy, uu, vv, _) in &points[..i] {
            let (px, py) = (x - xx, y - yy);
            if px.hypot(py) < (size as f64 * 0.55) { continue; }
            let (qx, qy) = (px + u - uu, py + v - vv);
            angles.push((px*qy - py*qx).atan2(px*qx + py*qy).to_degrees());
        }
    }
    if angles.len() < 2 { return Err(-2); }
    let angle = median(&mut angles);
    let mut deviations: Vec<_> = angles.iter().map(|v| (v - angle).abs()).collect();
    let spread = median(&mut deviations);
    if spread > opt.max_mad || angle.abs() > opt.max_angle { return Err(-2); }
    let gap = points.iter().map(|p| p.4).sum::<f64>() / points.len() as f64;
    Ok([angle, gap, spread])
}

/// # Safety
/// Both frames must describe readable packed rows. Output is three separate doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_estimate_rotation_v1(
    reference: MarsStitchFrame, moving: MarsStitchFrame, dx: isize, dy: isize, out: *mut f64,
) -> i32 {
    let frames = [reference, moving];
    let Ok(v) = (unsafe { collect_views(frames.as_ptr(), 2) }) else { return -1 };
    let Some(dst) = (unsafe { ffi_slice_mut(out, 3) }) else { return -1 };
    match rotation(v[0], v[1], dx, dy) {
        Ok(values) => { dst.copy_from_slice(&values); 0 }
        Err(code) => code,
    }
}

fn close(
    src: ImageView<'_>, min: usize, max: usize, drift: usize, threshold: f64,
) -> Result<(ImageBuf, [f64; 3]), i32> {
    let (w, h) = (src.width, src.height);
    if min < 8 || min > max || max > w/2 || h < 8 || drift > h/2
        || !(0.0..=1.0).contains(&threshold) {
        return Err(-1);
    }
    let mut head = gray(max, h)?;
    let mut tail = gray(max, h)?;
    patch(src, 0, 0, &mut head);
    patch(src, w - max, 0, &mut tail);
    let mut scores = vec![(-2., 0isize, -2.); max-min+1];
    let count = scores.len();
    let work = count.saturating_mul(2*drift+1).saturating_mul(4096);
    parallel_rows_mut(&mut scores, 1, count, work, 262_144, |start, chunk| {
        for (i, row) in chunk.iter_mut().enumerate() {
            let x = max - (min + start + i);
            for y in -(drift as isize)..=drift as isize {
                if let Some(value) = correlation(&tail, &head, x, y) {
                    if value > row.0 {
                        *row = (value, y, row.0);
                    } else {
                        row.2 = row.2.max(value);
                    }
                }
            }
        }
    });
    let (index, &(best, dy, second)) = scores.iter().enumerate()
        .max_by(|a, b| a.1.0.total_cmp(&b.1.0)).ok_or(-2)?;
    if best < threshold || best - second <= 1e-6
        || scores.iter().enumerate().any(|(i, s)| i != index && best - s.0 <= 1e-6) {
        return Err(-2);
    }
    let overlap = min + index;
    let period = w - overlap;
    let c = src.format.channels();
    let height = h - dy.unsigned_abs();
    let mut image = ImageBuf::new(period, height, src.format).map_err(|_| -1)?;
    // The overlap at the head and the repeat at the tail have constant offsets.
    // Spread their difference over the intervening arc, cropping unsupported rows.
    let start = (-dy).max(0) as usize;
    let end = dy.max(0) as usize;
    let span = period - overlap;
    let stride = period * c;
    let blender = FeatherBlender::default();
    parallel_rows_mut(&mut image.data, stride, height, period*height, 32_768, |y0, chunk| {
        for (j, row) in chunk.chunks_exact_mut(stride).enumerate() {
            let y = y0 + j;
            let first = src.row(y + start);
            let last = src.row(y + end);
            row[..overlap*c].copy_from_slice(&last[period*c..]);
            blender.blend_row_overlap(row, first, overlap, c);
            if dy == 0 {
                row[overlap*c..].copy_from_slice(&first[overlap*c..stride]);
                continue;
            }
            for x in overlap..period {
                let t = (x - overlap + 1) as f64 / (span + 1) as f64;
                let sy = (start as f64 + dy as f64*t).clamp(0., dy.unsigned_abs() as f64);
                let top = y + sy.floor() as usize;
                let a = src.row(top);
                let b = src.row((top+1).min(h-1));
                for k in x*c..(x+1)*c {
                    row[k] = (a[k] as f64 + (b[k] as f64 - a[k] as f64)*sy.fract()).round() as u8;
                }
            }
        }
    });
    Ok((image, [overlap as f64, dy as f64, best]))
}

/// # Safety
/// Frame rows must be readable. Output is three separate doubles. Release
/// returned image storage with mars_isp_stitch_free_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_close_panorama_v1(
    frame: MarsStitchFrame, min: usize, max: usize, drift: usize, vertical: u32,
    threshold: f64, out: *mut f64,
) -> MarsStitchResult {
    let Ok(views) = (unsafe { collect_views(&frame, 1) }) else { return MarsStitchResult::error(-1) };
    let Some(dst) = (unsafe { ffi_slice_mut(out, 3) }) else { return MarsStitchResult::error(-1) };
    let transposed;
    let src = match vertical {
        0 => views[0],
        1 => {
            let Ok(tmp) = transpose_view(views[0]) else { return MarsStitchResult::error(-1) };
            transposed = tmp;
            transposed.as_view()
        }
        _ => return MarsStitchResult::error(-1),
    };
    match close(src, min, max, drift, threshold) {
        Err(code) => MarsStitchResult::error(code),
        Ok((mut image, values)) => {
            if vertical == 1 {
                let Ok(tmp) = transpose_view(image.as_view()) else { return MarsStitchResult::error(-1) };
                image = tmp;
            }
            dst.copy_from_slice(&values);
            MarsStitchResult::from_image(image)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_repeat_and_weak_texture() {
        let mut frame = gray(80, 32).unwrap();
        assert_eq!(close(frame.as_view(), 12, 20, 2, 0.5).unwrap_err(), -2);
        for (i, p) in frame.data.iter_mut().enumerate() {
            let k = (i / 80) * 64 + (i % 80) % 64;
            *p = ((k * k + k * 31 + 17) % 251) as u8;
        }
        let (image, report) = close(frame.as_view(), 12, 20, 2, 0.5).unwrap();
        assert_eq!(report, [16., 0., 1.]);
        assert_eq!(image.width, 64);
        for y in 0..32 {
            assert_eq!(image.as_view().row(y), &frame.as_view().row(y)[..64]);
        }
    }

    #[test]
    fn reject_invalid_or_flat_rotation() {
        let a = gray(128, 128).unwrap();
        assert_eq!(rotation(a.as_view(), a.as_view(), isize::MIN, 0), Err(-1));
        assert_eq!(rotation(a.as_view(), a.as_view(), 0, 0), Err(-2));
    }
}
