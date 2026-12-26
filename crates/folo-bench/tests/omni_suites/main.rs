//! Integration tests for the specialized Omni benchmark suites.

mod autonomous;
mod calibration;
mod generalization;
mod long_memory;
mod multimodal;
mod readiness;
mod tracker_h2h;

fn in_pool<T: Send>(threads: usize, f: &(dyn Fn() -> T + Sync)) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}
