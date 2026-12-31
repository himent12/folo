//! ONNX export of depth models: parity with FOLO in onnxruntime.

use folo_test_support::TestDir;
use folo_vision::depth::{DepthRange, FoloDepthModel};
use folo_vision::export::onnx::{DynamicAxes, OnnxOptions};
use serde_json::json;

use crate::onnx::{dump, push_case, randomize_and_copy, required, run_onnx_check};
use crate::*;

fn images(dims: [usize; 4], seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, 0.0, 1.0, &mut CoreRng::seed(seed))
}

/// A fused model with varied weights and batch statistics that fit them.
fn depth(cfg: &ModelConfig, seed: u64) -> FoloDepthModel {
    let range = DepthRange { min_depth: 0.5, max_depth: 12.0 };
    let new = |c: &ModelConfig| FoloDepthModel::new(c, range, &mut CoreRng::seed(0)).unwrap();
    let (cal, mut m) = (new(&ModelConfig { bn_momentum: 0.999, ..cfg.clone() }), new(cfg));
    let warmup = || drop(cal.forward(&images([4, 3, 128, 128], seed + 500)).unwrap());
    randomize_and_copy(&cal, &m, seed, false, warmup);
    m.fuse().unwrap();
    m
}

#[test]
fn depth_graphs_match_folo_in_onnxruntime() {
    let Some(py) = onnx_python() else {
        let why = "no ONNX Python (set FOLO_ONNX_PYTHON or create the venv at D:/folo-venvs/onnx)";
        assert!(!required(), "FOLO_ONNX_REQUIRED is set but there is {why}");
        eprintln!("skipped: {why}");
        return;
    };
    let (dir, mut cases) = (TestDir::new("vision-onnx-depth"), Vec::new());
    let full = OnnxOptions::new(64);
    let half = OnnxOptions { half: true, ..full.clone() };
    let one = [images([1, 3, 64, 64], 3)];
    let any = [images([1, 3, 64, 96], 4), images([3, 3, 96, 32], 5)];
    let _g = no_grad();
    let v2 = v2_cfg("n", 1).with_mhc_neck(true).to_model_config().unwrap();
    for (version, cfg) in [ModelConfig::new("n", 1).unwrap(), v2].iter().enumerate() {
        let m = depth(cfg, 27 + version as u64);
        for (kind, opts, axes, xs) in [
            ("fixed", &full, DynamicAxes::STATIC, &one[..]),
            ("dynamic", &full, DynamicAxes::ALL, &any[..]),
            ("half", &half, DynamicAxes::STATIC, &one[..]),
        ] {
            let name = format!("depth-v{}-{kind}", version + 1);
            let exp = m.to_onnx_with_axes(opts, axes).unwrap();
            push_case(
                &mut cases,
                &dir,
                &name,
                &exp,
                opts,
                xs,
                |i, x| json!({ "depth": dump(&dir, &format!("{name}-{i}.f32"), &m.forward(x).unwrap()) }),
            );
        }
    }
    run_onnx_check(&py, &dir, cases);
}
