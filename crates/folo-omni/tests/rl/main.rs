//! Integration tests for `folo_omni::rl` (DreamerV3 / TD-MPC2 Imagination Actor-Critic RL)
//! and Policy-Guided GPU MPC (`OmniPlanner` + `OmniActorCritic`).

mod geospatial_and_q;
mod geospatial_planner;
mod imagination_and_mpc;
mod model_and_grad;
mod offline;
mod r2_regressions;
mod r3_regressions;
mod regressions;
mod returns_and_io;
mod sota_trainer_and_convergence;

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{WorldDataset, WorldSynthConfig, env_entity_classes, open_world, write_world_synth};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale};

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
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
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
    seed: u64,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, context_len, action)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(memory_channels)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();
    model
}

pub fn tiny_arena_model_cfg(context_len: usize, memory_channels: usize) -> OmniModelConfig {
    let classes: Vec<String> =
        env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect();
    OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        classes.len(),
        context_len,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes)
    .with_memory_channels(memory_channels)
}

pub fn make_arena_world_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction: 0.0,
        resolution: [32, 32],
        max_steps,
        seed,
        include_boxes,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).expect("write synthetic arena dataset");
    let loaded = open_world(dir.path()).expect("open synthetic arena dataset");
    Arc::new(loaded.train)
}
