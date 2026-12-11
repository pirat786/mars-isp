#![cfg_attr(target_os = "android", no_std)]

#[cfg(target_os = "android")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod aravis;

mod bayer;
#[cfg(not(target_os = "android"))]
mod jpeg_enc;
#[cfg(not(target_os = "android"))]
mod png;

#[cfg(not(target_os = "android"))]
mod demosaic_hq;
#[cfg(not(target_os = "android"))]
pub use demosaic_hq::{mars_isp_demosaic_ahd_v1, mars_isp_demosaic_rcd_v1};

#[cfg(not(target_os = "android"))]
mod post;

#[cfg(not(target_os = "android"))]
mod geometry;
#[cfg(not(target_os = "android"))]
mod stitch;
#[cfg(not(target_os = "android"))]
pub use geometry::{
    mars_isp_align_sad_v1, mars_isp_blend_feather_v1, mars_isp_fisheye_maps_v1,
    mars_isp_polar_maps_v1, mars_isp_polar_unwrap_v1, mars_isp_remap_v1, mars_isp_resize_v1,
    mars_isp_rotate_v1,
};
#[cfg(not(target_os = "android"))]
pub use stitch::{
    mars_isp_stitch_align_horizontal_sectors_v1, mars_isp_stitch_align_sad_v1,
    mars_isp_stitch_align_vertical_sectors_v1, mars_isp_stitch_equalize_ramp_v1,
    mars_isp_stitch_fixed_to_png_v1, mars_isp_stitch_fixed_to_raw_v1,
    mars_isp_stitch_fixed_v1, mars_isp_stitch_free_v1, mars_isp_stitch_placed_v1,
    mars_isp_stitch_sad_v1, mars_isp_stitch_vertical_seam_v1,
};

#[cfg(not(target_os = "android"))]
mod raw_extra;

#[cfg(not(target_os = "android"))]
mod filters;
#[cfg(not(target_os = "android"))]
pub use filters::{
    mars_isp_gaussian_blur_v1, mars_isp_morph_v1, mars_isp_noise_sigma_v1,
    mars_isp_richardson_lucy_v1, mars_isp_sobel_v1, mars_isp_temporal_denoise_bgra_v1,
};
#[cfg(not(target_os = "android"))]
pub use raw_extra::{
    mars_isp_black_level_v1, mars_isp_defect_map_u16_v1, mars_isp_denoise_bayer_v1,
    mars_isp_estimate_cfa_black_v1, mars_isp_estimate_cfa_black_v2, mars_isp_hotpix_cfa_v1,
    mars_isp_lsc_mesh_v1, mars_isp_sharpen_y_v1, mars_isp_stack_accum_u16_v1,
};
#[allow(unused_imports)]
pub use bayer::{mars_isp_dpc_u16_to_f32_v1, mars_isp_dpc_u16_v1};

/// Return the native library ABI version (currently 4).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_abi_version() -> u32 {
    4
}

#[cfg(not(target_os = "android"))]
static MAX_THREADS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(not(target_os = "android"))]
pub(crate) fn resolve_max_threads() -> usize {
    let explicit = MAX_THREADS.load(core::sync::atomic::Ordering::Relaxed);
    if explicit > 0 {
        return explicit;
    }
    static ENV_THREADS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env_val = *ENV_THREADS.get_or_init(|| {
        std::env::var("MARS_ISP_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
    });
    if let Some(n) = env_val {
        return n;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
}

/// Set the maximum number of worker threads (`0` resets to auto/env). Returns the effective limit.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_set_num_threads_v1(n: usize) -> usize {
    #[cfg(target_os = "android")]
    {
        let _ = n;
        return 1;
    }
    #[cfg(not(target_os = "android"))]
    {
        MAX_THREADS.store(n, core::sync::atomic::Ordering::Relaxed);
        resolve_max_threads()
    }
}

/// Return the effective maximum number of worker threads.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_get_num_threads_v1() -> usize {
    #[cfg(target_os = "android")]
    {
        1
    }
    #[cfg(not(target_os = "android"))]
    {
        resolve_max_threads()
    }
}

/// Return SIMD capability bitmask: bit 0 = AVX2 (`x86_64`), bit 1 = NEON (`aarch64`).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_simd_caps_v1() -> u32 {
    let mut caps = 0u32;
    #[cfg(all(target_arch = "x86_64", not(target_os = "android")))]
    if std::arch::is_x86_feature_detected!("avx2") {
        caps |= 1;
    }
    #[cfg(target_arch = "aarch64")]
    {
        caps |= 2;
    }
    caps
}

#[cfg(target_arch = "aarch64")]
mod neon;

#[inline(always)]
pub(crate) fn median9_f32(mut v: [f32; 9]) -> f32 {
    #[inline(always)]
    fn cs(v: &mut [f32; 9], a: usize, b: usize) {
        let lo = v[a].min(v[b]);
        let hi = v[a].max(v[b]);
        v[a] = lo;
        v[b] = hi;
    }
    cs(&mut v, 0, 1); cs(&mut v, 3, 4); cs(&mut v, 6, 7);
    cs(&mut v, 1, 2); cs(&mut v, 4, 5); cs(&mut v, 7, 8);
    cs(&mut v, 0, 1); cs(&mut v, 3, 4); cs(&mut v, 6, 7);
    cs(&mut v, 0, 3); cs(&mut v, 3, 6); cs(&mut v, 0, 3);
    cs(&mut v, 1, 4); cs(&mut v, 4, 7); cs(&mut v, 1, 4);
    cs(&mut v, 2, 5); cs(&mut v, 5, 8); cs(&mut v, 2, 5);
    cs(&mut v, 1, 3); cs(&mut v, 5, 7);
    cs(&mut v, 2, 6); cs(&mut v, 4, 6); cs(&mut v, 2, 4);
    v[4]
}

pub(crate) fn parallel_threads(rows: usize, pixels: usize, min_pixels: usize) -> usize {
    #[cfg(target_os = "android")]
    {
        let _ = (rows, pixels, min_pixels);
        return 1;
    }
    #[cfg(not(target_os = "android"))]
    {
        if rows < 128 || pixels < min_pixels {
            return 1;
        }
        resolve_max_threads().min(rows)
    }
}

#[cfg(not(target_os = "android"))]
mod pool {
    use core::cell::Cell;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};

    thread_local! {
        static IN_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
    }

    struct JobState {
        job_id: u64,
        n_tasks: usize,
        active_workers: usize,
        target_workers: usize,
        claimed_workers: usize,
        fn_ptr: usize,
        ctx_ptr: usize,
    }

    struct WorkerPool {
        dispatch_lock: Mutex<()>,
        state: Mutex<JobState>,
        cv_worker: Condvar,
        cv_done: Condvar,
        next_task: AtomicUsize,
        workers_spawned: AtomicUsize,
    }

    static POOL: OnceLock<WorkerPool> = OnceLock::new();

    fn get_pool() -> &'static WorkerPool {
        POOL.get_or_init(|| WorkerPool {
            dispatch_lock: Mutex::new(()),
            state: Mutex::new(JobState {
                job_id: 0,
                n_tasks: 0,
                active_workers: 0,
                target_workers: 0,
                claimed_workers: 0,
                fn_ptr: 0,
                ctx_ptr: 0,
            }),
            cv_worker: Condvar::new(),
            cv_done: Condvar::new(),
            next_task: AtomicUsize::new(0),
            workers_spawned: AtomicUsize::new(0),
        })
    }

    fn worker_loop(pool: &'static WorkerPool) {
        IN_POOL_WORKER.with(|flag| flag.set(true));
        let mut last_job_id = 0u64;
        loop {
            let (_job_id, n_tasks, fn_ptr, ctx_ptr) = {
                let mut guard = match pool.state.lock() {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
                loop {
                    if guard.job_id != last_job_id && guard.claimed_workers < guard.target_workers {
                        last_job_id = guard.job_id;
                        guard.claimed_workers += 1;
                        guard.active_workers += 1;
                        break (guard.job_id, guard.n_tasks, guard.fn_ptr, guard.ctx_ptr);
                    }
                    last_job_id = guard.job_id;
                    guard = match pool.cv_worker.wait(guard) {
                        Ok(g) => g,
                        Err(e) => e.into_inner(),
                    };
                }
            };

            if fn_ptr != 0 {
                let func: unsafe fn(usize, usize) = unsafe { core::mem::transmute(fn_ptr) };
                loop {
                    let idx = pool.next_task.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_tasks {
                        break;
                    }
                    unsafe { func(ctx_ptr, idx) };
                }
            }

            let mut guard = match pool.state.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            guard.active_workers = guard.active_workers.saturating_sub(1);
            if guard.active_workers == 0 {
                pool.cv_done.notify_all();
            }
        }
    }

    unsafe fn call_task<F: Fn(usize) + Sync>(ctx_ptr: usize, idx: usize) {
        let f = unsafe { &*(ctx_ptr as *const F) };
        f(idx);
    }

    pub(crate) fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, max_threads: usize, f: &F) {
        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || max_threads <= 1 || IN_POOL_WORKER.with(|c| c.get()) {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }

        let pool = get_pool();
        let Ok(_dispatch_guard) = pool.dispatch_lock.try_lock() else {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        };

        let workers_needed = (max_threads - 1).min(n_tasks - 1);
        let current_spawned = pool.workers_spawned.load(Ordering::Acquire);
        if current_spawned < workers_needed {
            for _ in current_spawned..workers_needed {
                if std::thread::Builder::new()
                    .name("mars_isp_worker".into())
                    .spawn(move || worker_loop(pool))
                    .is_ok()
                {
                    pool.workers_spawned.fetch_add(1, Ordering::Release);
                } else {
                    break;
                }
            }
        }
        let target_workers = workers_needed.min(pool.workers_spawned.load(Ordering::Acquire));
        if target_workers == 0 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }

        let fn_ptr = call_task::<F> as *const () as usize;
        let ctx_ptr = (f as *const F) as usize;

        {
            let mut guard = match pool.state.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            pool.next_task.store(0, Ordering::Release);
            guard.job_id = guard.job_id.wrapping_add(1).max(1);
            guard.n_tasks = n_tasks;
            guard.target_workers = target_workers;
            guard.claimed_workers = 0;
            guard.active_workers = 0;
            guard.fn_ptr = fn_ptr;
            guard.ctx_ptr = ctx_ptr;
            pool.cv_worker.notify_all();
        }

        loop {
            let idx = pool.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }

        let mut guard = match pool.state.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        while guard.active_workers > 0 {
            guard = match pool.cv_done.wait(guard) {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
        }
        guard.fn_ptr = 0;
        guard.ctx_ptr = 0;
        guard.target_workers = 0;
    }
}

#[cfg(not(target_os = "android"))]
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, max_threads: usize, f: F) {
    pool::parallel_for(n_tasks, max_threads, &f);
}

#[cfg(target_os = "android")]
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, _max_threads: usize, f: F) {
    for i in 0..n_tasks {
        f(i);
    }
}

struct SendMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SendMutPtr<T> {}
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

struct SendConstPtr<T>(*const T);
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

pub(crate) fn parallel_rows_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    buf: &mut [T],
    row_elems: usize,
    rows: usize,
    pixels: usize,
    min_pixels: usize,
    f: F,
) {
    let threads = parallel_threads(rows, pixels, min_pixels);
    if threads > 1 && row_elems > 0 {
        let rows_per = rows.div_ceil(threads);
        let chunks: Vec<(usize, SendMutPtr<T>, usize)> = buf
            .chunks_mut(rows_per * row_elems)
            .enumerate()
            .map(|(t_idx, chunk)| (t_idx * rows_per, SendMutPtr(chunk.as_mut_ptr()), chunk.len()))
            .collect();
        parallel_for(chunks.len(), threads, |i| {
            let (y0, ptr, len) = &chunks[i];
            let slice = unsafe { core::slice::from_raw_parts_mut(ptr.0, *len) };
            f(*y0, slice);
        });
    } else {
        f(0, buf);
    }
}

pub(crate) fn parallel_zip_rows<S: Sync, D: Send, F: Fn(usize, &[S], &mut [D]) + Sync>(
    src: &[S],
    dst: &mut [D],
    src_row: usize,
    dst_row: usize,
    rows: usize,
    pixels: usize,
    min_pixels: usize,
    f: F,
) {
    let threads = parallel_threads(rows, pixels, min_pixels);
    if threads > 1 && src_row > 0 && dst_row > 0 {
        let rows_per = rows.div_ceil(threads);
        let chunks: Vec<(usize, SendConstPtr<S>, usize, SendMutPtr<D>, usize)> = src
            .chunks(rows_per * src_row)
            .zip(dst.chunks_mut(rows_per * dst_row))
            .enumerate()
            .map(|(t_idx, (sc, dc))| {
                (
                    t_idx * rows_per,
                    SendConstPtr(sc.as_ptr()),
                    sc.len(),
                    SendMutPtr(dc.as_mut_ptr()),
                    dc.len(),
                )
            })
            .collect();
        parallel_for(chunks.len(), threads, |i| {
            let (y0, sp, sl, dp, dl) = &chunks[i];
            let sc = unsafe { core::slice::from_raw_parts(sp.0, *sl) };
            let dc = unsafe { core::slice::from_raw_parts_mut(dp.0, *dl) };
            f(*y0, sc, dc);
        });
    } else {
        f(0, src, dst);
    }
}


mod stream_isp;
pub use stream_isp::{call_camera_isp_apply_v1, mars_isp_apply_flipped_v1};

mod still_finish;
pub use still_finish::{
    mars_isp_still_finish_u16_v1, mars_isp_still_finish_v1, mars_isp_still_finish_v2,
    mars_isp_still_finish_v3,
};

mod color_ops;
#[cfg(not(target_os = "android"))]
pub use color_ops::{
    mars_isp_auto_wb_lift_u16_v1, mars_isp_auto_wb_lift_u16_v2, mars_isp_auto_wb_lift_v1,
    mars_isp_auto_wb_lift_v2, mars_isp_auto_wb_lift_v3, mars_isp_flip_rgb_v1,
    mars_isp_frame_stats_v1, mars_isp_frame_stats_v2, mars_isp_neutralize_clipped_v1,
    mars_isp_neutralize_clipped_v2, mars_isp_srgb_lut_v1,
};
