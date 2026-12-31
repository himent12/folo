//! `save_pipeline_caches` ends the background compilation that `GpuContext::precompile` started. No other test of
//! this program may precompile: the save stops the workers of every context in the process.

use folo_core::DType;
use folo_gpu::{GpuContext, GpuOptions};
use folo_test_support::TestDir;

use super::{TEST_LOCK, f32s, gpu_vec, private_dev_opts};

#[test]
fn saving_the_caches_waits_for_every_precompile_worker() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let dir = TestDir::new("gpu-precompile-exit");
    let context = || {
        private_dev_opts(GpuOptions { pipeline_cache_dir: Some(dir.to_path_buf()), ..GpuOptions::from_env() })
    };
    let work = |dev| {
        let x = gpu_vec(vec![1.0, -2.0, 3.0, -4.0], [2, 2], dev, DType::F32);
        assert_eq!(f32s(&x.matmul(&x).unwrap()), [-5.0, 6.0, -9.0, 10.0]);
    };
    let Some((dev, first)) = context() else { return };
    first.precompile("test", "exit");
    work(dev);
    first.save_kernel_lists();
    drop(first);

    let (dev, second) = context().expect("a second context on the same adapter");
    assert!(second.precompile("test", "exit") > 0, "the first context recorded its kernels");
    assert!(GpuContext::precompile_workers() > 0, "the workers are registered");
    folo_gpu::save_pipeline_caches();
    assert_eq!(GpuContext::precompile_workers(), 0, "the save waited for every worker");
    work(dev);
}
