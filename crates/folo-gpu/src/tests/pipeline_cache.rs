//! The persistent pipeline cache on a real device: written on drop, reused, and survives corruption.

use super::{ADD_N, cached_ctx, gpu, zeros};
use crate::pipeline::{Params, Spec};
use crate::{DType, GpuContext, GpuOptions};
use folo_test_support::TestDir;

fn run(dir: &std::path::Path) -> Option<(std::path::PathBuf, bool, usize)> {
    let ctx = cached_ctx(dir);
    let (file, n) = (ctx.pipeline_cache_file()?.to_path_buf(), ctx.pipeline_cache_data_len().unwrap_or(0));
    let t = zeros(&ctx, 100, DType::F32);
    for k in [1, 2] {
        let ker = ctx.kernel(&ADD_N, Spec::new().u32("N", k)).unwrap();
        ctx.dispatch(&ker, &[t.raw()], &Params::new().u(100), [2, 1, 1]).unwrap();
    }
    assert_eq!(t.to_vec().unwrap(), [3.0; 100]);
    Some((file, ctx.pipeline_cache_loaded(), n))
}

#[test]
fn pipeline_cache_is_written_reused_and_survives_corruption() {
    let (_shared, dir) = (gpu!(), TestDir::new("gpu-pipeline-cache"));
    let Some((file, loaded, n0)) = run(&dir) else { return };
    assert!(!loaded);
    let mut bytes = std::fs::read(&file).expect("cache file written on drop");
    assert!(bytes.len() > 64);
    let (_, loaded2, n1) = run(&dir).unwrap();
    assert!(loaded2 && n1 > n0);
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    std::fs::write(&file, &bytes).unwrap();
    assert_eq!(run(&dir).unwrap(), (file.clone(), false, n0));
    assert!(crate::pipeline_cache::decode_for_test(&std::fs::read(&file).unwrap()));
}

#[test]
fn no_folder_no_cache() {
    let _shared = gpu!();
    let opts = GpuOptions { pipeline_cache_dir: None, ..GpuOptions::from_env() };
    let ctx = GpuContext::with_options(&opts).unwrap();
    assert!(ctx.pipeline_cache_file().is_none() && !ctx.pipeline_cache_loaded());
}
