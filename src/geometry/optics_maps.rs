//! Parallel native remap-table builders for fisheye undistortion and borehole 360 unwrap.
use core::f64::consts::PI;
use core::slice;

/// Build float32 equirectangular fisheye remap tables (`map_x`, `map_y`, optional `dx`, `dy`).
///
/// `proj_id`: 0 = linear/equidistant, 1 = equisolid, 2 = stereographic, 3 = orthographic.
///
/// # Safety
/// `map_x` and `map_y` must be valid, aligned, and disjoint for `(y1 - y0) * (x1 - x0)` `f32` values.
/// If non-null, `dx_out` and `dy_out` must also be valid for the same count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_fisheye_maps_v1(
    out_w: usize,
    out_h: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    cx: f32,
    cy: f32,
    radius: f32,
    proj_id: i32,
    fov_deg: f32,
    theta_min_deg: f32,
    map_x: *mut f32,
    map_y: *mut f32,
    dx_out: *mut f32,
    dy_out: *mut f32,
) -> i32 {
    if map_x.is_null() || map_y.is_null() || out_w == 0 || out_h == 0 || x1 <= x0 || y1 <= y0 || x1 > out_w || y1 > out_h {
        return -1;
    }
    let rw = x1 - x0;
    let rh = y1 - y0;
    let Some(total) = rw.checked_mul(rh) else {
        return -1;
    };
    if total > isize::MAX as usize / core::mem::size_of::<f32>() {
        return -1;
    }

    let theta_max = ((f64::from(fov_deg) * 0.5).clamp(1.0, 180.0)).to_radians();
    let mut theta_min = (f64::from(theta_min_deg).clamp(0.0, 89.0)).to_radians();
    if theta_min >= theta_max {
        theta_min = 0.0;
    }

    let mut cos_lon = vec![0.0f32; rw];
    let mut sin_lon = vec![0.0f32; rw];
    let inv_ow = (2.0 * PI) / (out_w as f64);
    for i in 0..rw {
        let lon = ((x0 + i) as f64) * inv_ow - PI;
        cos_lon[i] = lon.cos() as f32;
        sin_lon[i] = lon.sin() as f32;
    }

    let Some(mx_slice) = (unsafe { crate::ffi_slice_mut(map_x, total) }) else {
        return -1;
    };
    let Some(my_slice) = (unsafe { crate::ffi_slice_mut(map_y, total) }) else {
        return -1;
    };
    let has_delta = !dx_out.is_null() && !dy_out.is_null();
    if has_delta && (!dx_out.is_aligned() || !dy_out.is_aligned()) {
        return -1;
    }
    let dx_addr = dx_out as usize;
    let dy_addr = dy_out as usize;

    let rad = f64::from(radius);
    let inv_oh = theta_max / (out_h as f64);
    let s_eqs = (theta_max * 0.5).sin();
    let t_ste = (theta_max * 0.5).tan();
    let s_ort = theta_max.sin();

    let row_r = |v: usize| -> (f32, bool) {
        let theta = (v as f64) * inv_oh;
        let masked = theta_min > 1e-6 && theta < theta_min;
        let r = match proj_id {
            1 => {
                if s_eqs.abs() > 1e-6 { rad * (theta * 0.5).sin() / s_eqs } else { rad * theta / theta_max }
            }
            2 => {
                if t_ste.abs() > 1e-6 && t_ste.abs() < 1e6 {
                    rad * (theta.min(PI - 1e-6) * 0.5).tan() / t_ste
                } else {
                    rad * theta / theta_max
                }
            }
            3 => {
                if s_ort.abs() > 1e-6 { rad * theta.sin() / s_ort } else { rad * theta / theta_max }
            }
            _ => {
                if theta_max > 1e-6 { rad * (theta / theta_max) } else { 0.0 }
            }
        };
        let rf = if r.is_nan() {
            0.0
        } else if r.is_infinite() {
            if r.is_sign_positive() { radius } else { 0.0 }
        } else {
            r as f32
        };
        (rf, masked)
    };

    let threads = crate::parallel_threads(rh, total, 131_072);
    let rows_per = rh.div_ceil(threads);
    let mx_addr = mx_slice.as_mut_ptr() as usize;
    let my_addr = my_slice.as_mut_ptr() as usize;

    let work = |t_idx: usize| {
        let r_start = t_idx * rows_per;
        if r_start >= rh {
            return;
        }
        let r_end = (r_start + rows_per).min(rh);
        for ry in r_start..r_end {
            let (r_val, masked) = row_r(y0 + ry);
            let off = ry * rw;
            let mx_row = unsafe { slice::from_raw_parts_mut((mx_addr as *mut f32).add(off), rw) };
            let my_row = unsafe { slice::from_raw_parts_mut((my_addr as *mut f32).add(off), rw) };
            if has_delta {
                let dx_row = unsafe { slice::from_raw_parts_mut((dx_addr as *mut f32).add(off), rw) };
                let dy_row = unsafe { slice::from_raw_parts_mut((dy_addr as *mut f32).add(off), rw) };
                for i in 0..rw {
                    let dx = r_val * cos_lon[i];
                    let dy = r_val * sin_lon[i];
                    dx_row[i] = dx;
                    dy_row[i] = dy;
                    if masked {
                        mx_row[i] = -1.0;
                        my_row[i] = -1.0;
                    } else {
                        mx_row[i] = cx + dx;
                        my_row[i] = cy + dy;
                    }
                }
            } else if masked {
                mx_row.fill(-1.0);
                my_row.fill(-1.0);
            } else {
                for i in 0..rw {
                    mx_row[i] = cx + r_val * cos_lon[i];
                    my_row[i] = cy + r_val * sin_lon[i];
                }
            }
        }
    };

    if threads > 1 {
        crate::parallel_for(threads, threads, work);
    } else {
        work(0);
    }
    0
}

/// Build `(map_x, map_y)` polar remap tables from a 1D `rho_values` array of length `n_rows`.
///
/// # Safety
/// `rho_values` must contain `n_rows` `f32` values; `map_x` and `map_y` must be valid for `n_rows * n_cols` `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_polar_maps_v1(
    cx: f32,
    cy: f32,
    rho_values: *const f32,
    n_rows: usize,
    n_cols: usize,
    map_x: *mut f32,
    map_y: *mut f32,
) -> i32 {
    if rho_values.is_null() || map_x.is_null() || map_y.is_null() || n_rows == 0 || n_cols == 0 {
        return -1;
    }
    let Some(total) = n_rows.checked_mul(n_cols) else {
        return -1;
    };
    if total > isize::MAX as usize / core::mem::size_of::<f32>() {
        return -1;
    }

    let Some(rhos) = (unsafe { crate::ffi_slice(rho_values, n_rows) }) else {
        return -1;
    };
    if !map_x.is_aligned() || !map_y.is_aligned() {
        return -1;
    }
    let mut cos_a = vec![0.0f32; n_cols];
    let mut sin_a = vec![0.0f32; n_cols];
    let step = (2.0 * PI) / (n_cols as f64);
    for c in 0..n_cols {
        let a = (c as f64) * step;
        cos_a[c] = a.cos() as f32;
        sin_a[c] = a.sin() as f32;
    }

    let threads = crate::parallel_threads(n_rows, total, 131_072);
    let rows_per = n_rows.div_ceil(threads);
    let mx_addr = map_x as usize;
    let my_addr = map_y as usize;

    let work = |t_idx: usize| {
        let r_start = t_idx * rows_per;
        if r_start >= n_rows {
            return;
        }
        let r_end = (r_start + rows_per).min(n_rows);
        for ry in r_start..r_end {
            let r_val = rhos[ry];
            let off = ry * n_cols;
            let mx_row = unsafe { slice::from_raw_parts_mut((mx_addr as *mut f32).add(off), n_cols) };
            let my_row = unsafe { slice::from_raw_parts_mut((my_addr as *mut f32).add(off), n_cols) };
            for c in 0..n_cols {
                mx_row[c] = cx + r_val * cos_a[c];
                my_row[c] = cy + r_val * sin_a[c];
            }
        }
    };

    if threads > 1 {
        crate::parallel_for(threads, threads, work);
    } else {
        work(0);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fisheye_and_polar_maps_fill_expected_bounds() {
        let (ow, oh) = (64, 32);
        let mut mx = vec![0.0f32; ow * oh];
        let mut my = vec![0.0f32; ow * oh];
        unsafe {
            assert_eq!(
                mars_isp_fisheye_maps_v1(
                    ow, oh, 0, ow, 0, oh, 100.0, 80.0, 50.0, 1, 180.0, 10.0,
                    mx.as_mut_ptr(), my.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut(),
                ),
                0
            );
        }
        assert_eq!(mx[0], -1.0);
        assert!(mx[ow * (oh - 1)] >= 49.0 && mx[ow * (oh - 1)] <= 151.0);

        let rhos = [10.0f32, 20.0, 30.0];
        let mut pmx = vec![0.0f32; 3 * 16];
        let mut pmy = vec![0.0f32; 3 * 16];
        unsafe {
            assert_eq!(
                mars_isp_polar_maps_v1(50.0, 60.0, rhos.as_ptr(), 3, 16, pmx.as_mut_ptr(), pmy.as_mut_ptr()),
                0
            );
        }
        assert!((pmx[0] - 60.0).abs() < 1e-4);
        assert!((pmy[0] - 60.0).abs() < 1e-4);
        assert!((pmx[32] - 80.0).abs() < 1e-4);
    }
}
