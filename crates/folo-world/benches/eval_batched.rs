//! GPU benchmark measuring end-to-end wall-clock speedup of [`WorldEvaluator::evaluate_env`] and
//! [`WorldEvaluator::evaluate_dataset`] across `eval_batch_size = 1` vs `4` vs `8`.

#[path = "common/mod.rs"]
mod common;

use std::time::Instant;

use common::{GpuBenchEnv, build_latent_flow, build_pixel_flow, sync};
use folo_core::Device;
use folo_data::world::{
    ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset,
};
use folo_data::{Image, Split};
use folo_world::vae::VaeUpsample;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, WorldEvalConfig, WorldEvalResult, WorldEvaluator};

fn synth_dataset(size: u32, num_episodes: usize, frames_per_ep: usize) -> InMemoryWorldDataset {
    let n_trans = frames_per_ep - 1;
    let episodes = (0..num_episodes)
        .map(|ep| {
            let frames = (0..frames_per_ep)
                .map(|k| Image::new(size, size, [((ep * 29 + k * 7) % 256) as u8, 64, 128]))
                .collect();
            let mut dones = vec![DoneFlag::Running; n_trans];
            if ep % 2 == 0 {
                dones[n_trans - 1] = DoneFlag::Terminated;
            }
            InMemoryEpisode {
                id: format!("ep_{ep}"),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: (0..n_trans).map(|t| ((ep + t) % 9) as u32).collect(),
                    actions_continuous: Vec::new(),
                    rewards: Some(vec![0.25f32; n_trans]),
                    dones: Some(dones),
                },
                meta_json: None,
            }
        })
        .collect();
    InMemoryWorldDataset {
        split: Split::Val,
        action_space: ActionSpace::Discrete { names: (0..9).map(|i| format!("a{i}")).collect() },
        fps: 15.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    }
}

fn sweep_batch_sizes(
    label: &str,
    base_eval: &WorldEvalConfig,
    dev: Device,
    mut run: impl FnMut(&WorldEvalConfig) -> WorldEvalResult,
) {
    let mut base_ms = 0.0;
    for b in [1usize, 4, 8] {
        let ev = base_eval.clone().with_eval_batch_size(b);
        let _ = run(&WorldEvalConfig { horizon: 1, counterfactual_pairs: 0, ..ev.clone() });
        sync(dev);
        let t0 = Instant::now();
        let res = run(&ev);
        sync(dev);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if b == 1 {
            base_ms = wall_ms;
        }
        println!(
            "{label:<28} | B={b} | wall: {wall_ms:7.1} ms | speedup: {:5.2}x | step_ms: {:5.2} ms ({:6.1} FPS)",
            base_ms / wall_ms,
            res.report.step_ms,
            res.report.fps,
        );
    }
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    println!("=== WorldEvaluator Batched GPU Benchmark (eval_batch_size = 1 vs 4 vs 8) ===");
    env.print_adapter();
    let sample = SampleConfig::new(OdeSolver::Euler, 3);
    let base_eval = WorldEvalConfig {
        sample,
        horizon: 8,
        max_episodes: 8,
        counterfactual_pairs: 4,
        counterfactual_horizon: 4,
        entity_color_tol: 36,
        seed: 42,
        eval_batch_size: 1,
    };
    let warm1 = WorldEvalConfig { max_episodes: 1, counterfactual_pairs: 0, horizon: 1, ..base_eval.clone() };
    let env_cfg = EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: 32, continuous: Some(false) };
    let (ds64, ds256) = (synth_dataset(64, 8, 20), synth_dataset(256, 8, 20));

    for (dt_name, dtype) in env.dtypes() {
        println!("{:-<108}", "");
        let mut eng = RolloutEngine::new(build_pixel_flow(9, true, 0, dtype, env.dev), sample, 7).unwrap();
        let _ = WorldEvaluator::evaluate_env(&mut eng, "arena", env_cfg.clone(), &warm1).unwrap();
        sync(env.dev);
        sweep_batch_sizes(&format!("{dt_name} 64x64 evaluate_env"), &base_eval, env.dev, |c| {
            WorldEvaluator::evaluate_env(&mut eng, "arena", env_cfg.clone(), c).unwrap()
        });
        sweep_batch_sizes(&format!("{dt_name} 64x64 evaluate_dataset"), &base_eval, env.dev, |c| {
            WorldEvaluator::evaluate_dataset(&mut eng, &ds64, c).unwrap()
        });
    }
    for (dt_name, dtype) in env.dtypes() {
        println!("{:-<108}", "");
        let mut eng =
            RolloutEngine::new(build_latent_flow(9, true, VaeUpsample::Nearest, dtype, env.dev), sample, 7)
                .unwrap();
        let _ = WorldEvaluator::evaluate_dataset(&mut eng, &ds256, &warm1).unwrap();
        sync(env.dev);
        sweep_batch_sizes(&format!("{dt_name} 256x256 latent dataset"), &base_eval, env.dev, |c| {
            WorldEvaluator::evaluate_dataset(&mut eng, &ds256, c).unwrap()
        });
    }
}
