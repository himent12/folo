//! Integration test suite for `folo-omni` engines (`OmniRolloutEngine`, `TemporalDetectEngine`,
//! `BatchedOmniRolloutEngine`) and Object-Aware GPU MPC planner (`ObjectAwareBranchScorer`,
//! `OmniPlanner`).

mod batched;
mod fast_inference_mpc_cfg;
mod fast_inference_review_regressions;
mod neck_algebra_parity;
mod ode_hoist_parity;
mod planner;
mod rollout_and_temporal;
mod sampler_calibration;
mod speed_parity;
mod speed_review_fixes;

use std::sync::{Mutex, MutexGuard};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_nn::Module;
use folo_world::{WorldActionConfig, WorldVae, WorldVaeConfig};

use folo_omni::{FoloOmniModel, LatentOmniModel, OmniModelConfig, OmniScale};

/// Serialize GPU tests that assert exact `ForwardPlans` replay counts against the process-global
/// `GpuContext` plan store (`MAX_PLANS = 8`, single active recorder).
pub fn gpu_plan_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

pub fn perturb_zero_inits(model: &FoloOmniModel, rng: &mut Rng) {
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, rng)).unwrap();
        }
    }
}

pub fn make_test_image(w: u32, h: u32, phase: u8) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 7 + phase as u32 * 19) & 0xFF) as u8);
            data.push(((y * 11 + phase as u32 * 31) & 0xFF) as u8);
            data.push((((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8);
        }
    }
    Image { width: w, height: h, data }
}

pub fn make_tiny_model(
    action: WorldActionConfig,
    context_len: usize,
    memory_channels: usize,
    o2o_head: bool,
    seed: u64,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, context_len, action)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(memory_channels)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_o2o_head(o2o_head);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();
    model
}

pub fn make_tiny_latent_model(seed: u64) -> LatentOmniModel {
    let mut rng = Rng::seed(seed);
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8);
    let vae = WorldVae::new(vae_cfg, &mut rng).unwrap();
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [128, 128],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
    .with_latent(4, 4)
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);
    let omni = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&omni, &mut rng);
    let latent = LatentOmniModel::new(omni, vae).unwrap();
    latent.eval();
    latent
}
