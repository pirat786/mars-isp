#![cfg(not(target_os = "android"))]

use call_camera_isp::{mars_isp_get_num_threads_v1 as get, mars_isp_set_num_threads_v1 as set};

// Isolate the global override and the once-per-process environment lookup.
#[test]
fn thread_limit_precedence_and_reset() {
    if let Ok(expected) = std::env::var("MARS_TEST_EXPECTED_THREADS") {
        let expected = expected.parse::<usize>().unwrap();
        assert_eq!(get(), expected);
        for n in [2, 1, 16, 4] {
            assert_eq!(set(n), n);
            assert_eq!(get(), n);
        }
        assert_eq!(set(0), expected);
        assert_eq!(get(), expected);
        return;
    }
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    #[cfg(windows)]
    let available = {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn GetProcessAffinityMask(handle: *mut core::ffi::c_void, mask: *mut usize, system: *mut usize) -> i32;
            fn SetProcessAffinityMask(handle: *mut core::ffi::c_void, mask: usize) -> i32;
        }
        let mut mask = 0usize;
        let mut system = 0usize;
        let handle = unsafe { GetCurrentProcess() };
        if unsafe { GetProcessAffinityMask(handle, &mut mask, &mut system) } != 0 && mask != 0 {
            // Only this integration test process and its children are restricted.
            let first = mask & mask.wrapping_neg();
            let rest = mask ^ first;
            let two = first | (rest & rest.wrapping_neg());
            assert_ne!(unsafe { SetProcessAffinityMask(handle, two) }, 0);
            available.min(two.count_ones() as usize)
        } else {
            available
        }
    };
    for (value, expected) in [("", available), ("0", available), ("invalid", available), ("2", 2)] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.env("MARS_TEST_EXPECTED_THREADS", expected.to_string());
        if value.is_empty() {
            child.env_remove("MARS_ISP_THREADS");
        } else {
            child.env("MARS_ISP_THREADS", value);
        }
        let output = child.output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
    }
}
