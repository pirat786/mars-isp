// Flat buffers use synthetic rows to partition work on aligned boundaries.
#[cfg(not(target_os = "android"))]
#[inline]
pub(crate) fn array_chunk() -> usize {
    crate::settings::current().block_size as usize
}

/// Each kernel supplies the workload at which two participants pay off.
/// Scale with work, without allocating more workers than independent rows.
/// A row can represent a tile, strip, or array chunk, not just a scanline.
#[cfg(not(target_os = "android"))]
fn work_limit(rows: usize, pixels: usize, min_pixels: usize) -> usize {
    if rows < 2 || pixels < min_pixels {
        return 1;
    }
    let per_thread = (min_pixels / 2).max(1);
    rows.min(pixels / per_thread).max(1)
}

#[cfg(not(target_os = "android"))]
pub(crate) fn parallel_threads(rows: usize, pixels: usize, min_pixels: usize) -> usize {
    let useful = work_limit(rows, pixels, min_pixels);
    if useful == 1 {
        return 1;
    }
    crate::resolve_max_threads().min(useful)
}

#[cfg(target_os = "android")]
pub(crate) fn parallel_threads(rows: usize, pixels: usize, min_pixels: usize) -> usize {
    let _ = (rows, pixels, min_pixels);
    1
}

#[cfg(not(target_os = "android"))]
mod worker_pool {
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

    struct ActiveWorkerGuard {
        pool: &'static WorkerPool,
    }

    impl Drop for ActiveWorkerGuard {
        fn drop(&mut self) {
            let mut guard = match self.pool.state.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            guard.active_workers = guard.active_workers.saturating_sub(1);
            if guard.active_workers == 0 {
                self.pool.cv_done.notify_all();
            }
        }
    }

    struct WaitWorkersGuard {
        pool: &'static WorkerPool,
    }

    impl Drop for WaitWorkersGuard {
        fn drop(&mut self) {
            let mut guard = match self.pool.state.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            while guard.active_workers > 0 {
                guard = match self.pool.cv_done.wait(guard) {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
            }
            guard.fn_ptr = 0;
            guard.ctx_ptr = 0;
            guard.target_workers = 0;
        }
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

            let _active_guard = ActiveWorkerGuard { pool };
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
            // The pool can retain more workers than this operation needs.
            // Avoid waking the entire pool for a small job.
            if target_workers >= current_spawned {
                pool.cv_worker.notify_all();
            } else {
                for _ in 0..target_workers {
                    pool.cv_worker.notify_one();
                }
            }
        }

        let _wait_guard = WaitWorkersGuard { pool };
        loop {
            let idx = pool.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }
    }
}

#[cfg(not(target_os = "android"))]
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, max_threads: usize, f: F) {
    let options = crate::settings::current();
    let legacy = crate::settings::legacy_malvar();
    worker_pool::parallel_for(n_tasks, max_threads, &|i| crate::settings::scoped(options, legacy, || f(i)));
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

pub(crate) fn parallel_zip2_mut<D1: Send, D2: Send, F: Fn(usize, &mut [D1], &mut [D2]) + Sync>(
    dst1: &mut [D1],
    dst2: &mut [D2],
    row_elems: usize,
    rows: usize,
    pixels: usize,
    min_pixels: usize,
    f: F,
) {
    let threads = parallel_threads(rows, pixels, min_pixels);
    if threads > 1 && row_elems > 0 {
        let rows_per = rows.div_ceil(threads);
        let size = rows_per * row_elems;
        let bands = dst1.chunks_mut(size).zip(dst2.chunks_mut(size));
        parallel_mut_bands(bands, rows_per, threads, f);
    } else {
        f(0, dst1, dst2);
    }
}

pub(crate) fn parallel_mirrored_rows<T: Send, F: Fn(&mut [T], &mut [T]) + Sync>(
    top: &mut [T], bottom: &mut [T], width: usize, f: F,
) {
    debug_assert_eq!(top.len(), bottom.len());
    let rows = top.len() / width;
    let threads = parallel_threads(rows, top.len() * 2, 65_536);
    if threads <= 1 {
        f(top, bottom);
        return;
    }
    let rows_per = rows.div_ceil(threads);
    let size = rows_per * width;
    let bands = top.chunks_mut(size).zip(bottom.rchunks_mut(size));
    parallel_mut_bands(bands, rows_per, threads, |_, a, b| f(a, b));
}

fn parallel_mut_bands<'a, A: Send + 'a, B: Send + 'a>(
    bands: impl Iterator<Item = (&'a mut [A], &'a mut [B])>,
    rows_per: usize,
    threads: usize,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    // Each exclusive pair is consumed by one task before parallel_for returns.
    let chunks: Vec<_> = bands.map(|(a, b)| {
        (SendMutPtr(a.as_mut_ptr()), a.len(), SendMutPtr(b.as_mut_ptr()), b.len())
    }).collect();
    parallel_for(chunks.len(), threads, |i| {
        let (p1, l1, p2, l2) = &chunks[i];
        let a = unsafe { core::slice::from_raw_parts_mut(p1.0, *l1) };
        let b = unsafe { core::slice::from_raw_parts_mut(p2.0, *l2) };
        f(i * rows_per, a, b);
    });
}

#[cfg(all(test, not(target_os = "android")))]
mod tests {
    use super::*;

    #[test]
    fn workload_scales_with_kernel_cost_and_independent_rows() {
        assert_eq!(work_limit(0, 0, 0), 1);
        assert_eq!(work_limit(1, 1_000_000, 1), 1);
        assert_eq!(work_limit(480, 65_535, 65_536), 1);
        assert_eq!(work_limit(480, 65_536, 65_536), 2);
        assert_eq!(work_limit(480, 131_072, 65_536), 4);
        assert_eq!(work_limit(480, 131_072, 16_384), 16);
        assert_eq!(work_limit(3, 10_000_000, 1), 3);
        assert_eq!(work_limit(100, usize::MAX, 1), 100);
    }

    #[test]
    fn varying_team_sizes_process_every_task_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for threads in [4, 2, 1, 3, 2, 4] {
            let hits = [const { AtomicUsize::new(0) }; 97];
            parallel_for(hits.len(), threads, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
        }
    }
}
