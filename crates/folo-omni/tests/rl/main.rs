//! Integration tests for `folo_omni::rl` (DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination
//! Actor-Critic RL, `GeoSpatial`, `SimNorm`, Q-Critics, offline distillation) and Policy-Guided GPU MPC.

#[path = "../common/mod.rs"]
pub mod common;

mod collect_and_features_parity;
mod imagination_and_mpc;
mod model_and_grad;
mod offline;
mod planner_and_cache_regressions;
mod regressions;
mod sota_trainer_and_convergence;

#[allow(hidden_glob_reexports)]
pub use common::prelude::*;
pub use common::*;

use folo_data::world::{
    EnvConfig, Environment, LoadedWorldDataset, WorldSynthConfig, create_env, open_world, write_world_synth,
};
use folo_world::symlog_f32;

pub fn make_tiny_model(action: WorldActionConfig, ctx_len: usize, mem_ch: usize, seed: u64) -> FoloOmniModel {
    common::make_tiny_model(action, ctx_len, mem_ch, false, seed)
}

pub fn sample_1_det() -> SampleConfig {
    common::sample_euler(1, true)
}

pub fn make_drive_ds(dir: &TestDir, seed: u64) -> LoadedWorldDataset {
    write_world_synth(
        &set_fields!(WorldSynthConfig::default(); environment = "drive".into(), episodes = 2, val_fraction = 0.0, resolution = [32, 32], max_steps = 6, seed = seed, include_boxes = false),
        dir.path(),
    )
    .unwrap();
    open_world(dir.path()).unwrap()
}

fn make_ep(frames: usize, val: f32, acts: Vec<u32>, rewards: Option<Vec<f32>>) -> OmniRlEpisode {
    let t = frames - 1;
    OmniRlEpisode {
        num_frames: frames,
        frame_shape: [3, 32, 32],
        frames: vec![val; frames * 3 * 32 * 32],
        actions_discrete: acts,
        actions_continuous: Vec::new(),
        rewards,
        dones: vec![DoneFlag::Running; t],
    }
}

pub fn make_synthetic_episode(frames: usize, num_actions: usize, val: f32) -> OmniRlEpisode {
    let t = frames - 1;
    make_ep(frames, val, (0..t).map(|i| (i % num_actions) as u32).collect(), Some(vec![0.5f32; t]))
}

/// Wire a `FoloOmniModel`'s `cond_embed` + `reward_done_head` deterministically so discrete Action 2
/// produces strong positive neural reward while all other actions produce negative reward.
pub fn wire_reward_favors_action_2(model: &FoloOmniModel) {
    let _ng = no_grad();
    let params: std::collections::HashMap<String, Tensor> = model.named_parameters().into_iter().collect();
    let spec = model.config().scale.spec();
    let cond_off = 2 * spec.dynamics[3] + 2 * spec.dynamics[0];
    let write = |k: &str, f: &dyn Fn(&[usize], usize) -> Vec<f32>| {
        if let Some(p) = params.get(k) {
            p.copy_from(&Tensor::from_vec(f(p.dims(), p.numel()), p.dims()).unwrap()).unwrap();
        }
    };
    write("dynamics.reward_done_head.fc1.weight", &|_, n| {
        let mut w = vec![0.0f32; n];
        w[cond_off] = 1.0;
        w
    });
    write("dynamics.reward_done_head.reward_out.weight", &|_, n| {
        let mut w = vec![0.0f32; n];
        w[0] = 3.0;
        w
    });
    write("dynamics.reward_done_head.reward_out.bias", &|_, n| vec![symlog_f32(0.0); n]);
    write("dynamics.reward_done_head.done_out.bias", &|_, _| vec![4.0, -4.0]);
    for z in [
        "dynamics.reward_done_head.fc1.bias",
        "dynamics.reward_done_head.done_out.weight",
        "dynamics.cond_embed.time_fc2.weight",
        "dynamics.cond_embed.time_fc2.bias",
        "dynamics.cond_embed.tau_fc2.weight",
        "dynamics.cond_embed.tau_fc2.bias",
        "dynamics.cond_embed.action.proj.bias",
        "dynamics.cond_embed.out_fc1.bias",
        "dynamics.cond_embed.out_fc2.bias",
    ] {
        write(z, &|_, n| vec![0.0; n]);
    }
    for k in ["dynamics.cond_embed.action.emb.weight", "dynamics.cond_embed.action_embed.weight"] {
        write(k, &|d, n| {
            let mut w = vec![-1.5; n];
            w[2 * d[1]..3 * d[1]].fill(3.0);
            w
        });
    }
    for k in [
        "dynamics.cond_embed.action.proj.weight",
        "dynamics.cond_embed.out_fc1.weight",
        "dynamics.cond_embed.out_fc2.weight",
        "dynamics.cond_embed.mlp1.weight",
        "dynamics.cond_embed.mlp2.weight",
    ] {
        write(k, &|d, n| {
            let mut w = vec![0.0; n];
            (0..d[0].min(d[1])).for_each(|i| w[i * d[1] + i] = 1.0);
            w
        });
    }
}

fn arena_env(side: u32, max_steps: u32) -> Box<dyn Environment> {
    create_env("arena", EnvConfig { resolution: [side, side], fps: 15.0, max_steps, continuous: Some(false) })
        .unwrap()
}

fn drive_config(ds: &dyn WorldDataset) -> OmniModelConfig {
    OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::from_action_space(ds.action_space()).unwrap(),
    )
}

fn arena_training(cfg: OmniRlTrainConfig) -> OmniRlTrainConfig {
    cfg.with_batch_size(4)
        .with_imagination_horizon(3)
        .with_offline_critic_weight(0.5)
        .with_bc_weight(0.1)
        .with_objectives(vec![
            OmniPlanObjective::Approach {
                actor_class: "player".into(),
                target_class: "star".into(),
                weight: 2.0,
            },
            OmniPlanObjective::NeuralReward { weight: 1.0 },
        ])
        .with_sample(sample_1_det())
        .with_nms(nms_conf(0.05))
}

fn assert_finite_training(report: &OmniRlTrainReport, iterations: usize) {
    assert!(
        report.iterations_completed == iterations
            && report.final_critic_loss.is_finite()
            && report.final_actor_loss.is_finite()
    );
}

fn unrewarded_episode(value: f32, actions: [u32; 3]) -> OmniRlEpisode {
    make_ep(4, value, actions.to_vec(), None)
}
