use core::{mem::size_of, slice};

/// Single-pass multi-threaded trimmed-mean stack accumulator for `u16` planes.
/// Updates `sum[i] += plane[i] as f32`, `mn[i] = mn[i].min(plane[i])`, `mx[i] = mx[i].max(plane[i])`.
///
/// # Safety
/// All pointers must be valid, aligned and disjoint for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stack_accum_u16_v1(
    plane: *const u16,
    sum: *mut f32,
    mn: *mut u16,
    mx: *mut u16,
    len: usize,
) -> i32 {
    if plane.is_null() || sum.is_null() || mn.is_null() || mx.is_null()
        || !plane.is_aligned() || !sum.is_aligned() || !mn.is_aligned() || !mx.is_aligned()
    {
        return -1;
    }
    if len == 0 {
        return 0;
    }
    if len > isize::MAX as usize / size_of::<f32>() {
        return -1;
    }
    let p_s = unsafe { slice::from_raw_parts(plane, len) };
    let sum_s = unsafe { slice::from_raw_parts_mut(sum, len) };
    let mn_s = unsafe { slice::from_raw_parts_mut(mn, len) };
    let mx_s = unsafe { slice::from_raw_parts_mut(mx, len) };

    let threads = crate::parallel_threads(len.div_ceil(crate::pool::array_chunk()), len, 131_072);
    let update_chunk = |p_c: &[u16], s_c: &mut [f32], n_c: &mut [u16], x_c: &mut [u16]| {
        for (((&pv, sv), nv), xv) in p_c.iter().zip(s_c.iter_mut()).zip(n_c.iter_mut()).zip(x_c.iter_mut()) {
            *sv += f32::from(pv);
            if pv < *nv { *nv = pv; }
            if pv > *xv { *xv = pv; }
        }
    };

    if threads > 1 {
        let chunk = len.div_ceil(threads);
        let n_chunks = len.div_ceil(chunk);
        let p_addr = p_s.as_ptr() as usize;
        let sum_addr = sum_s.as_mut_ptr() as usize;
        let mn_addr = mn_s.as_mut_ptr() as usize;
        let mx_addr = mx_s.as_mut_ptr() as usize;
        crate::parallel_for(n_chunks, threads, |t| {
            let start = t * chunk;
            let count = (len - start).min(chunk);
            unsafe {
                let p_c = slice::from_raw_parts((p_addr as *const u16).add(start), count);
                let s_c = slice::from_raw_parts_mut((sum_addr as *mut f32).add(start), count);
                let n_c = slice::from_raw_parts_mut((mn_addr as *mut u16).add(start), count);
                let x_c = slice::from_raw_parts_mut((mx_addr as *mut u16).add(start), count);
                update_chunk(p_c, s_c, n_c, x_c);
            }
        });
    } else {
        update_chunk(p_s, sum_s, mn_s, mx_s);
    }
    0
}

/// Multi-threaded histogram median+MAD defect map builder for `u16` Bayer/grayscale planes.
/// Writes `(y, x)` pairs into `out_ys`/`out_xs` up to `max_out` and total count into `out_count`.
///
/// # Safety
/// `plane` must be valid for `w * h` `u16` elements; `out_ys`/`out_xs` for `max_out` `i32` elements.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mars_isp_defect_map_u16_v1(
    plane: *const u16,
    w: usize,
    h: usize,
    white_level: f32,
    ref_white_level: f32,
    sigma: f32,
    min_dn_10bit: f32,
    out_ys: *mut i32,
    out_xs: *mut i32,
    max_out: usize,
    out_count: *mut usize,
) -> i32 {
    if plane.is_null() || out_count.is_null() || !plane.is_aligned() || w == 0 || h == 0 {
        return -1;
    }
    let Some(pixels) = w.checked_mul(h) else {
        return -1;
    };
    if pixels > isize::MAX as usize / size_of::<u16>() {
        return -1;
    }
    let s = unsafe { slice::from_raw_parts(plane, pixels) };
    let threads = crate::parallel_threads(h, pixels, 131_072);

    let mut hist = if threads > 1 {
        let chunk = pixels.div_ceil(threads);
        let n_chunks = pixels.div_ceil(chunk);
        let acc = std::sync::Mutex::new(vec![0u32; 65_536]);
        crate::parallel_for(n_chunks, threads, |t| {
            let start = t * chunk;
            let end = (start + chunk).min(pixels);
            let mut h_loc = vec![0u32; 65_536];
            for &v in &s[start..end] {
                h_loc[usize::from(v)] += 1;
            }
            if let Ok(mut g) = acc.lock() {
                for (a, &b) in g.iter_mut().zip(h_loc.iter()) {
                    *a += b;
                }
            }
        });
        acc.into_inner().unwrap_or_else(|e| e.into_inner())
    } else {
        let mut h_loc = vec![0u32; 65_536];
        for &v in s {
            h_loc[usize::from(v)] += 1;
        }
        h_loc
    };

    let mid_lo = (pixels - 1) / 2;
    let mid_hi = pixels / 2;
    let mut acc = 0usize;
    let mut v_lo = 0usize;
    let mut v_hi = 0usize;
    let mut got_lo = false;
    for (val, &cnt) in hist.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        acc += cnt as usize;
        if !got_lo && acc > mid_lo {
            v_lo = val;
            got_lo = true;
        }
        if acc > mid_hi {
            v_hi = val;
            break;
        }
    }
    let med = 0.5 * (v_lo as f64 + v_hi as f64);

    let mut dists: Vec<(f64, u32)> = hist
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(v, &c)| ((v as f64 - med).abs(), c))
        .collect();
    dists.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut d_acc = 0usize;
    let mut m_lo = 0.0f64;
    let mut m_hi = 0.0f64;
    let mut got_mlo = false;
    for &(d, cnt) in &dists {
        d_acc += cnt as usize;
        if !got_mlo && d_acc > mid_lo {
            m_lo = d;
            got_mlo = true;
        }
        if d_acc > mid_hi {
            m_hi = d;
            break;
        }
    }
    let mad = 0.5 * (m_lo + m_hi);
    drop(hist.drain(..0));

    let scale = f64::from(white_level) / f64::from(ref_white_level).max(1.0);
    let thr_f = (med + f64::from(sigma) * mad.max(scale)).max(f64::from(min_dn_10bit) * scale);
    let thr_u32 = thr_f.ceil().clamp(0.0, 65536.0) as u32;

    let coords: Vec<(i32, i32)> = if thr_u32 >= 65536 {
        Vec::new()
    } else if threads > 1 {
        let rows_per = h.div_ceil(threads);
        let n_chunks = h.div_ceil(rows_per);
        let slots: Vec<std::sync::Mutex<Vec<(i32, i32)>>> =
            (0..n_chunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        crate::parallel_for(n_chunks, threads, |t_idx| {
            let y_base = t_idx * rows_per;
            let y_end = (y_base + rows_per).min(h);
            let mut pts = Vec::new();
            for y in y_base..y_end {
                let row = &s[y * w..(y + 1) * w];
                let yi = y as i32;
                for (x, &v) in row.iter().enumerate() {
                    if u32::from(v) >= thr_u32 {
                        pts.push((yi, x as i32));
                    }
                }
            }
            if let Ok(mut g) = slots[t_idx].lock() {
                *g = pts;
            }
        });
        let parts: Vec<Vec<(i32, i32)>> = slots
            .into_iter()
            .filter_map(|m| m.into_inner().ok())
            .collect();
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut p in parts {
            all.append(&mut p);
        }
        all
    } else {
        let mut pts = Vec::new();
        for (y, row) in s.chunks_exact(w).enumerate() {
            let yi = y as i32;
            for (x, &v) in row.iter().enumerate() {
                if u32::from(v) >= thr_u32 {
                    pts.push((yi, x as i32));
                }
            }
        }
        pts
    };

    let total = coords.len();
    unsafe { *out_count = total };
    if total > 0 && max_out > 0 && !out_ys.is_null() && !out_xs.is_null() {
        let n_copy = total.min(max_out);
        let ys_out = unsafe { slice::from_raw_parts_mut(out_ys, n_copy) };
        let xs_out = unsafe { slice::from_raw_parts_mut(out_xs, n_copy) };
        for i in 0..n_copy {
            ys_out[i] = coords[i].0;
            xs_out[i] = coords[i].1;
        }
    }
    0
}

/// Finish an accumulated Bayer stack without modifying its state.
///
/// # Safety
/// All input planes contain len samples. The float32 output must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_stack_finish_u16_v1(
    sum: *const f32, low: *const u16, high: *const u16, dst: *mut f32,
    len: usize, count: usize,
) -> i32 {
    if count == 0 { return -1; }
    let Some(s) = (unsafe { crate::ffi_slice(sum, len) }) else { return -1 };
    let Some(lo) = (unsafe { crate::ffi_slice(low, len) }) else { return -1 };
    let Some(hi) = (unsafe { crate::ffi_slice(high, len) }) else { return -1 };
    let Some(out) = (unsafe { crate::ffi_slice_mut(dst, len) }) else { return -1 };
    if count < 3 {
        for (d, &v) in out.iter_mut().zip(s) { *d = v / count as f32; }
    } else {
        for i in 0..len {
            out[i] = (s[i] - lo[i] as f32 - hi[i] as f32) / (count - 2) as f32;
        }
    }
    0
}
