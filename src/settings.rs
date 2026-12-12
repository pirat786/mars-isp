//! Per-calling-thread processing overrides. Workers inherit the submitting scope.
use std::cell::Cell;

#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct ProcessingOptions {
    pub threads: u32,
    pub disable_avx2: u32,
    pub block_size: u32,
    pub levels: u32,
    pub coarse_size: u32,
    pub radius: u32,
    pub phase_enabled: u32,
    pub window: u32,
    pub band_divisor: u32,
    pub grid: u32,
    pub guard: u32,
    pub rotation_tile: u32,
    pub dark_level: u32,
    pub bright_level: u32,
    pub scale: f64,
    pub link_threshold: f64,
    pub residual: f64,
    pub max_angle: f64,
    pub rotation_gap: f64,
    pub max_mad: f64,
}

impl ProcessingOptions {
    const DEFAULT: Self = Self {
        threads: 0, disable_avx2: 0, block_size: 4096,
        levels: 0, coarse_size: 128, radius: 2, phase_enabled: 1, window: 0,
        band_divisor: 6, grid: 384, guard: 2, rotation_tile: 96,
        dark_level: 5, bright_level: 250, scale: 0.5, link_threshold: 0.75,
        residual: 0.22, max_angle: 5.0, rotation_gap: 0.055, max_mad: 0.4,
    };

    fn valid(self) -> bool {
        self.threads <= 1024 && self.disable_avx2 <= 1
            && (64..=1048576).contains(&self.block_size)
            && self.levels <= 32 && (16..=65536).contains(&self.coarse_size)
            && (1..=64).contains(&self.radius) && self.phase_enabled <= 1 && self.window <= 1
            && (2..=64).contains(&self.band_divisor) && (16..=4096).contains(&self.grid)
            && self.guard <= 64 && (32..=512).contains(&self.rotation_tile)
            && self.dark_level < self.bright_level && self.bright_level <= 255
            && (0.25..=0.9).contains(&self.scale)
            && (0.0..=1.0).contains(&self.link_threshold)
            && (0.0..=0.5).contains(&self.residual)
            && (0.0..=45.0).contains(&self.max_angle)
            && (0.0..=1.0).contains(&self.rotation_gap)
            && (0.0..=45.0).contains(&self.max_mad)
    }
}

thread_local! {
    static LEGACY_MALVAR: Cell<bool> = const { Cell::new(false) };
    static CURRENT: Cell<ProcessingOptions> = const { Cell::new(ProcessingOptions::DEFAULT) };
}

#[inline]
pub(crate) fn current() -> ProcessingOptions {
    CURRENT.with(Cell::get)
}

#[inline]
pub(crate) fn legacy_malvar() -> bool {
    LEGACY_MALVAR.with(Cell::get)
}

/// Keep ProcessingOptions v1 layout stable for existing callers.
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_swap_legacy_malvar_v1(value: i32) -> i32 {
    if !matches!(value, 0 | 1) { return -1; }
    LEGACY_MALVAR.with(|c| c.replace(value == 1) as i32)
}

pub(crate) fn scoped<T>(options: ProcessingOptions, legacy: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(ProcessingOptions, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|c| c.set(self.0));
            LEGACY_MALVAR.with(|c| c.set(self.1));
        }
    }
    let _reset = Restore(CURRENT.with(|c| c.replace(options)), LEGACY_MALVAR.with(|c| c.replace(legacy)));
    f()
}

/// Temporarily lower the caller's processing limit without changing other options.
/// Returns the previous thread-local value (zero inherits the global limit).
#[unsafe(no_mangle)]
pub extern "C" fn mars_isp_swap_thread_limit_v1(threads: u32) -> i32 {
    if threads > 1024 { return -1; }
    CURRENT.with(|cell| {
        let saved = cell.get();
        cell.set(ProcessingOptions { threads, ..saved });
        saved.threads as i32
    })
}

/// Exchange settings for this calling thread. The returned state restores the prior scope.
/// # Safety
/// The pointer must be writable and aligned for one initialized ProcessingOptions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mars_isp_swap_options_v1(options: *mut ProcessingOptions) -> i32 {
    let Some([item]) = (unsafe { crate::ffi_slice_mut(options, 1) }) else { return -1 };
    if !item.valid() { return -1; }
    *item = CURRENT.with(|c| c.replace(*item));
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_mode_is_scoped_and_inherited() {
        scoped(current(), true, || {
            assert_eq!(mars_isp_swap_legacy_malvar_v1(2), -1);
            crate::parallel_for(8, 2, |_| assert!(legacy_malvar()));
            assert_eq!(mars_isp_swap_legacy_malvar_v1(0), 1);
            assert_eq!(mars_isp_swap_legacy_malvar_v1(1), 0);
        });
        assert!(!legacy_malvar());
    }

    #[test]
    fn thread_limit_preserves_other_overrides() {
        let saved = ProcessingOptions { threads: 8, disable_avx2: 1, ..current() };
        scoped(saved, false, || {
            assert_eq!(mars_isp_swap_thread_limit_v1(2), 8);
            assert_eq!(current(), ProcessingOptions { threads: 2, ..saved });
            assert_eq!(mars_isp_swap_thread_limit_v1(1025), -1);
            assert_eq!(mars_isp_swap_thread_limit_v1(8), 2);
            assert_eq!(current(), saved);
        });
    }

    #[test]
    fn workers_inherit_options_and_invalid_settings_do_not_leak() {
        let mut opt = ProcessingOptions { threads: 2, block_size: 128, ..current() };
        let saved = opt;
        assert_eq!(unsafe { mars_isp_swap_options_v1(&mut opt) }, 0);
        crate::parallel_for(8, 2, |_| assert_eq!(current(), saved));
        let mut invalid = ProcessingOptions { scale: f64::NAN, ..current() };
        assert_eq!(unsafe { mars_isp_swap_options_v1(&mut invalid) }, -1);
        assert_eq!(current(), saved);
        assert_eq!(unsafe { mars_isp_swap_options_v1(&mut opt) }, 0);
        assert_eq!(current(), ProcessingOptions::DEFAULT);
    }
}
