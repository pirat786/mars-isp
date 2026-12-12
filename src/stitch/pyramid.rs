//! Forward strip registration. Coordinates describe frame origins on the canvas.
use super::{ImageBuf, ImageView, MarsStitchFrame, PixelFormat};
use crate::{ffi_slice_mut, mars_isp_phase_correlate_v1};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PyramidPlacement {
    pub x: f64,
    pub y: f64,
    pub dx: f64,
    pub dy: f64,
    pub confidence: f64,
    pub phase_gap: f64,
    pub method: u32,
    pub levels: u32,
    pub linked: u32,
}

pub(super) fn gray_sample(p: &[u8]) -> u8 {
    if p.len() == 1 { p[0] } else {
        ((77*p[0] as u32 + 150*p[1] as u32 + 29*p[2] as u32 + 128) >> 8) as u8
    }
}

fn pyramid(view: ImageView<'_>, vertical: bool, overlap: usize) -> Result<Vec<ImageBuf>, i32> {
    let (w, h) = if vertical { (view.height, view.width) } else { (view.width, view.height) };
    let mut gray = ImageBuf::new(w, h, PixelFormat::Gray8).map_err(|_| -1)?;
    let c = view.format.channels();
    for y in 0..view.height {
        for (x, p) in view.row(y).chunks_exact(c).enumerate() {
            let i = if vertical { x*w + y } else { y*w + x };
            gray.data[i] = gray_sample(p);
        }
    }
    let opt = crate::settings::current();
    let mut levels = vec![gray];
    while let Some(last) = levels.last() {
        if (opt.levels > 0 && levels.len() >= opt.levels as usize)
            || last.width.max(last.height) <= opt.coarse_size as usize
            || last.width.min(last.height) < 48 {
            break;
        }
        let smaller = if opt.scale == 0.5 {
            // Preserve the original integer box filter and rounding.
            if overlap >> levels.len() < 6 { break; }
            super::align::downscale_view(last.as_view(), 2).map_err(|_| -1)?
        } else {
            let nw = (last.width as f64 * opt.scale).round() as usize;
            let nh = (last.height as f64 * opt.scale).round() as usize;
            if nw.min(nh) < 16 || overlap as f64 * (nw as f64 / w as f64) < 6.0 { break; }
            let mut dst = ImageBuf::new(nw, nh, PixelFormat::Gray8).map_err(|_| -1)?;
            // Packed grayscale allocations are distinct and sized for their dimensions.
            let rc = unsafe {
                crate::mars_isp_resize_v1(last.data.as_ptr(), last.width, last.height,
                                         dst.data.as_mut_ptr(), nw, nh, 1, 1, 1)
            };
            if rc != 0 { return Err(-1); }
            dst
        };
        levels.push(smaller);
    }
    Ok(levels)
}

#[derive(Clone, Copy, Default)]
struct Candidate {
    x: isize,
    y: isize,
    rank: f64,
    ncc: f64,
}

// Sample the common rectangle only. ZNCC also validates SAD matches so
// featureless patches cannot be accepted just because their SAD is small.
fn score(a: &ImageBuf, b: &ImageBuf, x: isize, y: isize, sad: bool) -> Option<Candidate> {
    let (w, h) = (a.width, a.height);
    if x < 0 || x as usize >= w || y.unsigned_abs() >= h { return None; }
    let (nx, ny) = (w - x as usize, h - y.unsigned_abs());
    if nx < 5 || ny < 5 { return None; }
    let (mut sx, mut sy, mut xx, mut yy, mut xy, mut diff, mut n) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let stride = ((nx*ny) as f64 / 4096.).sqrt().ceil() as usize;
    for j in (0..ny).step_by(stride) {
        let ai = (j+y.max(0) as usize)*w + x as usize;
        let bi = (j+(-y).max(0) as usize)*w;
        for i in (0..nx).step_by(stride) {
            let u = a.data[ai+i] as u64;
            let v = b.data[bi+i] as u64;
            sx += u;
            sy += v;
            xx += u*u;
            yy += v*v;
            xy += u*v;
            diff += u.abs_diff(v);
            n += 1;
        }
    }
    let vx = (xx*n - sx*sx) as f64;
    let vy = (yy*n - sy*sy) as f64;
    if vx.min(vy) < 0.01*(n*n) as f64 { return None; }
    let ncc = ((xy*n) as f64 - (sx*sy) as f64) / (vx*vy).sqrt();
    let rank = if sad { 1. - diff as f64/(255.*n as f64) } else { ncc };
    Some(Candidate { x, y, rank, ncc })
}

pub(super) fn correlation(a: &ImageBuf, b: &ImageBuf, x: usize, y: isize) -> Option<f64> {
    score(a, b, x as isize, y, false).map(|p| p.ncc)
}

fn search(a: &ImageBuf, b: &ImageBuf, bounds: (isize, isize),
          seed: Option<(isize, isize)>, sad: bool) -> Option<Candidate> {
    let (mx, my) = bounds;
    let r = crate::settings::current().radius as isize;
    let (x0, x1, y0, y1) = match seed {
        Some((x,y)) => ((x-r).max(0), (x+r).min(mx), (y-r).max(-my), (y+r).min(my)),
        None => (0, mx, -my, my),
    };
    if x0 > x1 || y0 > y1 { return None; }
    let scan = |x| {
        let mut best = Candidate { rank: -2., ..Default::default() };
        let mut tied = false;
        for y in y0..=y1 {
            let Some(p) = score(a, b, x, y, sad) else { continue };
            if p.rank > best.rank + 1e-9 {
                best = p;
                tied = false;
            } else if (p.rank-best.rank).abs() <= 1e-9 {
                tied = true;
            }
        }
        (best, tied)
    };
    let mut columns = vec![(Candidate::default(), false); (x1-x0+1) as usize];
    let work = columns.len().saturating_mul((y1-y0+1) as usize)
        .saturating_mul((a.width*a.height).min(4096));
    let count = columns.len();
    crate::parallel_rows_mut(&mut columns, 1, count, work, 262_144, |i, chunk| {
        for (off, col) in chunk.iter_mut().enumerate() {
            *col = scan(x0 + (i+off) as isize);
        }
    });
    let &(best, tied) = columns.iter().max_by(|a,b| a.0.rank.total_cmp(&b.0.rank))?;
    let ambiguous = columns.iter().any(|(p,_)| p.x != best.x && (p.rank-best.rank).abs() <= 1e-9);
    (best.rank > -2. && !tied && !ambiguous).then_some(best)
}

fn refine(a: &ImageBuf, b: &ImageBuf, p: Candidate) -> [f64; 2] {
    let offset = |dx, dy| {
        if p.ncc >= 0.999999 { return 0.; }
        let Some(l) = score(a,b,p.x-dx,p.y-dy,false) else { return 0. };
        let Some(r) = score(a,b,p.x+dx,p.y+dy,false) else { return 0. };
        let curvature = 2.*p.ncc - l.ncc - r.ncc;
        if curvature > 1e-6 && p.ncc >= l.ncc.max(r.ncc) {
            0.5*(r.ncc-l.ncc)/curvature
        } else { 0. }
    };
    [p.x as f64 + offset(1,0), p.y as f64 + offset(0,1)]
}

struct Options {
    overlap: usize,
    drift: usize,
    threshold: f64,
    minimum: f64,
    sad: bool,
}

fn pair(a: &[ImageBuf], b: &[ImageBuf], opt: &Options) -> Option<PyramidPlacement> {
    let top = a.len()-1;
    let (w,h) = (a[top].width, a[top].height);
    let mut phase = [0.; 3];
    let settings = crate::settings::current();
    if settings.phase_enabled != 0 {
        // Both gray buffers are packed and the output is a separate three-double array.
        let rc = unsafe {
            mars_isp_phase_correlate_v1(a[top].data.as_ptr(), b[top].data.as_ptr(),
                                       w, h, 1, 1, settings.window, phase.as_mut_ptr())
        };
        if rc != 0 { return None; }
    }
    let run = |fallback: bool| {
        let mut seed = if fallback { None } else {
            // Phase measures motion of image content, opposite to frame placement.
            let mut dx = -phase[0].round() as isize;
            if dx < 0 { dx += w as isize; }
            Some((dx, -phase[1].round() as isize))
        };
        let mut found = None;
        for level in (0..=top).rev() {
            let bounds = if settings.scale == 0.5 {
                let scale = 1usize << level;
                ((a[0].width-opt.overlap).div_ceil(scale) as isize,
                 opt.drift.div_ceil(scale) as isize)
            } else {
                let scaled = |v, dim, full| (v as f64 * dim as f64 / full as f64).ceil() as isize;
                (scaled(a[0].width-opt.overlap, a[level].width, a[0].width),
                 scaled(opt.drift, a[level].height, a[0].height))
            };
            let p = search(&a[level], &b[level], bounds, seed, fallback && opt.sad)?;
            if level > 0 {
                let expand = |v, dim, larger| {
                    if settings.scale == 0.5 { 2*v }
                    else { (v as f64 * larger as f64 / dim as f64).round() as isize }
                };
                seed = Some((expand(p.x, a[level].width, a[level-1].width),
                             expand(p.y, a[level].height, a[level-1].height)));
            }
            found = Some(p);
        }
        found.filter(|p| p.ncc >= opt.minimum)
    };
    let initial = if phase[2] > 0. && phase[2] >= opt.threshold { run(false) } else { None };
    let (p, method) = match initial {
        Some(p) => (p, 1),
        None => (run(true)?, if opt.sad { 2 } else { 3 }),
    };
    let [dx,dy] = refine(&a[0], &b[0], p);
    Some(PyramidPlacement {
        dx: dx.min((a[0].width-opt.overlap) as f64),
        dy: dy.clamp(-(opt.drift as f64),opt.drift as f64),
        confidence: p.ncc, phase_gap: phase[2], method, levels: a.len() as u32,
        ..Default::default()
    })
}

// Equal-weight least squares over increments d[i]. A link adds the constraint
// d[i-1] + d[i] = shift(i-2, i). The normal equations are tridiagonal.
fn compensate(rows: &mut [PyramidPlacement], links: &[Option<[f64;2]>]) {
    let mut diag = vec![1.; rows.len()];
    for (i, link) in links.iter().enumerate() {
        if let Some([x,y]) = *link {
            rows[i].linked = 1;
            for k in [i-1,i] {
                diag[k] += 1.;
                rows[k].x += x;
                rows[k].y += y;
            }
        }
    }
    for i in 1..rows.len() {
        rows[i].x += rows[i].dx;
        rows[i].y += rows[i].dy;
        if links[i].is_some() {
            diag[i] -= 1./diag[i-1];
            rows[i].x -= rows[i-1].x / diag[i-1];
            rows[i].y -= rows[i-1].y / diag[i-1];
        }
    }
    for i in (1..rows.len()).rev() {
        if i+1 < rows.len() && links[i+1].is_some() {
            rows[i].x -= rows[i+1].x;
            rows[i].y -= rows[i+1].y;
        }
        rows[i].x /= diag[i];
        rows[i].y /= diag[i];
    }
    for i in 1..rows.len() {
        rows[i].x += rows[i-1].x;
        rows[i].y += rows[i-1].y;
    }
}

/// # Safety
/// Supply count valid frame descriptors and a separate writable array of count placements.
/// A positive return identifies the zero-based frame at which registration failed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stitch_pyramid_v1(
    frames: *const MarsStitchFrame, count: usize, overlap: usize, drift: usize,
    vertical: u32, sad: u32, threshold: f64, minimum: f64, correct: u32,
    out: *mut PyramidPlacement,
) -> i32 {
    if count == 0 || count > i32::MAX as usize || vertical > 1 || sad > 1 || correct > 1
        || !(0.0..=1.0).contains(&threshold) || !(0.0..=1.0).contains(&minimum)
        || !frames.is_aligned() { return -1; }
    let Some(rows) = (unsafe { ffi_slice_mut(out,count) }) else { return -1 };
    let Ok(views) = (unsafe { super::collect_views(frames,count) }) else { return -1 };
    let first = views[0];
    let (w,h) = if vertical == 1 { (first.height,first.width) } else { (first.width,first.height) };
    if w.min(h) < 16 || overlap < 8 || overlap > w || drift > h/2
        || views.iter().any(|f| (f.width,f.height,f.format) != (first.width,first.height,first.format))
    { return -1; }
    let opt = Options { overlap, drift, threshold, minimum, sad: sad == 1 };
    let mut links = vec![None;count];
    let mut older: Option<Vec<ImageBuf>> = None;
    let Ok(mut prev) = pyramid(first,vertical == 1,overlap) else { return -1 };
    rows[0] = PyramidPlacement { confidence: 1., levels: prev.len() as u32, ..Default::default() };
    for i in 1..count {
        let Ok(next) = pyramid(views[i],vertical == 1,overlap) else { return -1 };
        let Some(step) = pair(&prev,&next,&opt) else { return i as i32 };
        rows[i] = step;
        if let Some(old) = &older {
            let x = step.dx + rows[i-1].dx;
            let y = step.dy + rows[i-1].dy;
            let limit = (w - (w/8).max(8)) as isize;
            let seed = (x.round() as isize,y.round() as isize);
            if seed.0 <= limit {
                if let Some(p) = search(&old[0],&next[0],(limit,(h/2) as isize),Some(seed),false) {
                    if p.ncc >= minimum.max(crate::settings::current().link_threshold) {
                        links[i] = Some(refine(&old[0],&next[0],p));
                    }
                }
            }
        }
        if correct == 1 { older = Some(prev); }
        prev = next;
    }
    compensate(rows,&links);
    if vertical == 1 {
        for r in rows {
            std::mem::swap(&mut r.x,&mut r.y);
            std::mem::swap(&mut r.dx,&mut r.dy);
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constraints_reduce_bias_without_erasing_motion() {
        let mut rows = vec![PyramidPlacement::default(); 5];
        for r in &mut rows[1..] {
            r.dx = 12.25;
            r.dy = -1.;
        }
        let mut links = vec![Some([24., -2.]); 5];
        links[..2].fill(None);
        compensate(&mut rows, &links);
        assert!(rows[4].x > 48. && rows[4].x < 48.5);
        assert!((rows[4].y + 4.).abs() < 1e-9);
        assert_eq!(rows[2].linked, 1);
    }

    #[test]
    fn without_links_positions_are_cumulative() {
        let mut rows = [PyramidPlacement::default(); 3];
        rows[1].dx = 15.4;
        rows[2].dx = 15.4;
        compensate(&mut rows, &[None; 3]);
        assert_eq!(rows[2].x, 30.8);
        assert_eq!(rows[2].linked, 0);
    }
}
