//! Integration test suite for `folo-omni` engines (`OmniRolloutEngine`, `TemporalDetectEngine`,
//! `BatchedOmniRolloutEngine`, `OmniReflexRunner`), `OmniNeck` algebraic optimizations, ODE
//! hoisting, and Object-Aware GPU MPC planner (`ObjectAwareBranchScorer`, `OmniPlanner`).

#[path = "../common/mod.rs"]
pub mod common;

mod batched;
mod fast_inference_mpc;
mod neck_algebra_parity;
mod planner;
mod rollout_and_temporal;
mod sampler_and_hoist;
mod speed_and_temporal_plans;

pub use common::{
    assert_bits_eq, assert_close, gpu, gpu_plan_lock, make_test_image, make_tiny_latent_model,
    make_tiny_model, max_abs_diff, perturb_zero_inits, to_cpu_f32,
};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::Module;
use folo_vision::nms::Detection;
use folo_world::SymlogTwoHot;

use folo_omni::{FoloOmniModel, OmniActorCritic, OmniActorCriticConfig};

pub fn gpu_supports_f16(dev: Device) -> bool {
    folo_gpu::context_for(dev).is_some_and(|ctx| ctx.caps().shader_f16)
}

pub fn assert_all_finite(t: &Tensor, label: &str) {
    let vals = to_cpu_f32(t);
    assert!(!vals.is_empty() && vals.iter().all(|v| v.is_finite()), "{label}: empty or non-finite");
}

pub fn max_and_mean_abs_diff(got: &Tensor, want: &Tensor) -> (f32, f32) {
    assert_eq!(got.dims(), want.dims(), "shape mismatch: {:?} vs {:?}", got.dims(), want.dims());
    let (g, w) = (to_cpu_f32(got), to_cpu_f32(want));
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f64;
    for (&a, &b) in g.iter().zip(&w) {
        let d = (a - b).abs();
        if d > max_d {
            max_d = d;
        }
        sum_d += d as f64;
    }
    (max_d, (sum_d / g.len().max(1) as f64) as f32)
}

pub fn assert_max_abs(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    let (diff, _) = max_and_mean_abs_diff(got, want);
    assert!(diff < tol, "{label}: max_abs_diff {diff:.6e} >= {tol:.6e}");
}

pub fn tensor_max_abs(a: &Tensor, b: &Tensor) -> f32 {
    max_abs_diff(&to_cpu_f32(a), &to_cpu_f32(b))
}

pub fn clone_eval_on(base: &FoloOmniModel, dev: Device, dt: DType) -> FoloOmniModel {
    let mut m = base.clone_weights().unwrap();
    if dt != DType::F32 {
        m.to_dtype(dt).unwrap();
    }
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
}

pub fn boost_cls_bias(model: &FoloOmniModel, val: f32) {
    let _ng = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
            folo_nn::init::constant_(&p, val).unwrap();
        }
    }
}

pub fn make_perturbed_actor_critic(model: &FoloOmniModel, seed: u64, bias_val: f32) -> OmniActorCritic {
    let ac_cfg = OmniActorCriticConfig::for_model(model.config())
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(seed)).unwrap();
    {
        let _ng = no_grad();
        for nt in ac.critics.named_tensors() {
            if nt.name.ends_with(".out.bias") {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                *b.last_mut().unwrap() = bias_val;
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    ac.eval();
    ac
}

pub fn assert_dets_close(got: &[Detection], want: &[Detection], score_tol: f32, box_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: count mismatch ({} vs {})", got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.class, b.class, "{label}[{i}]: class mismatch");
        assert!((a.score - b.score).abs() <= score_tol, "{label}[{i}]: score {} vs {}", a.score, b.score);
        assert!(
            (a.bbox.x1 - b.bbox.x1).abs() <= box_tol
                && (a.bbox.y1 - b.bbox.y1).abs() <= box_tol
                && (a.bbox.x2 - b.bbox.x2).abs() <= box_tol
                && (a.bbox.y2 - b.bbox.y2).abs() <= box_tol,
            "{label}[{i}]: bbox {:?} vs {:?}",
            a.bbox,
            b.bbox
        );
    }
}
