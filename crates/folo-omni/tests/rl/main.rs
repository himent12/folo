//! Integration tests for `folo_omni::rl` (DreamerV3 / TD-MPC2 / PPO / Expected-Q Imagination
//! Actor-Critic RL, `GeoSpatial`, `SimNorm`, Q-Critics, offline distillation) and Policy-Guided GPU MPC.

#[path = "../common/mod.rs"]
pub mod common;

mod imagination_and_mpc;
mod model_and_grad;
mod offline;
mod planner_and_cache_regressions;
mod regressions;
mod sota_trainer_and_convergence;

pub use common::*;

use folo_api::OmniPlanObjective;
use folo_core::{Tensor, no_grad};
use folo_data::world::{
    DoneFlag, EnvConfig, Environment, LoadedWorldDataset, WorldDataset, WorldSynthConfig, create_env,
    open_world, write_world_synth,
};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainReport, OmniScale,
};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{SampleConfig, WorldActionConfig, symlog_f32};

pub fn make_tiny_model(action: WorldActionConfig, ctx_len: usize, mem_ch: usize, seed: u64) -> FoloOmniModel {
    common::make_tiny_model(action, ctx_len, mem_ch, false, seed)
}

pub fn sample_1_det() -> SampleConfig {
    common::sample_euler(1, true)
}

pub fn make_drive_ds(dir: &TestDir, seed: u64) -> LoadedWorldDataset {
    write_world_synth(
        &WorldSynthConfig {
            environment: "drive".into(),
            episodes: 2,
            val_fraction: 0.0,
            resolution: [32, 32],
            max_steps: 6,
            seed,
            include_boxes: false,
            ..Default::default()
        },
        dir.path(),
    )
    .unwrap();
    open_world(dir.path()).unwrap()
}

pub fn make_synthetic_episode(frames: usize, num_actions: usize, val: f32) -> OmniRlEpisode {
    let t = frames - 1;
    OmniRlEpisode {
        num_frames: frames,
        frame_shape: [3, 32, 32],
        frames: vec![val; frames * 3 * 32 * 32],
        actions_discrete: (0..t).map(|i| (i % num_actions) as u32).collect(),
        actions_continuous: Vec::new(),
        rewards: Some(vec![0.5f32; t]),
        dones: vec![DoneFlag::Running; t],
    }
}

/// Wire a `FoloOmniModel`'s `cond_embed` + `reward_done_head` deterministically so discrete Action 2
/// produces strong positive neural reward while all other actions produce negative reward.
pub fn wire_reward_favors_action_2(model: &FoloOmniModel) {
    let _ng = no_grad();
    let params: std::collections::HashMap<String, Tensor> = model.named_parameters().into_iter().collect();
    let spec = model.config().scale.spec();
    let cond_off = 2 * spec.dynamics[3] + 2 * spec.dynamics[0];
    if let Some(fc1_w) = params.get("dynamics.reward_done_head.fc1.weight") {
        let [od, id] = [fc1_w.dims()[0], fc1_w.dims()[1]];
        let mut w = vec![0.0f32; od * id];
        w[cond_off] = 1.0;
        fc1_w.copy_from(&Tensor::from_vec(w, [od, id]).unwrap()).unwrap();
    }
    if let Some(rew_w) = params.get("dynamics.reward_done_head.reward_out.weight") {
        let mut w = vec![0.0f32; rew_w.numel()];
        w[0] = 3.0;
        rew_w.copy_from(&Tensor::from_vec(w, rew_w.dims()).unwrap()).unwrap();
    }
    if let Some(rb) = params.get("dynamics.reward_done_head.reward_out.bias") {
        rb.copy_from(&Tensor::full(rb.dims(), symlog_f32(0.0))).unwrap();
    }
    if let Some(db) = params.get("dynamics.reward_done_head.done_out.bias") {
        db.copy_from(&Tensor::from_vec(vec![4.0f32, -4.0], db.dims()).unwrap()).unwrap();
    }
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
        if let Some(p) = params.get(z) {
            p.copy_from(&Tensor::zeros(p.dims())).unwrap();
        }
    }
    for emb_key in ["dynamics.cond_embed.action.emb.weight", "dynamics.cond_embed.action_embed.weight"] {
        if let Some(ae) = params.get(emb_key) {
            let [r, c] = [ae.dims()[0], ae.dims()[1]];
            let mut w = vec![0.0f32; r * c];
            for row in 0..r {
                w[row * c..(row + 1) * c].fill(if row == 2 { 3.0 } else { -1.5 });
            }
            ae.copy_from(&Tensor::from_vec(w, [r, c]).unwrap()).unwrap();
        }
    }
    for id_k in [
        "dynamics.cond_embed.action.proj.weight",
        "dynamics.cond_embed.out_fc1.weight",
        "dynamics.cond_embed.out_fc2.weight",
        "dynamics.cond_embed.mlp1.weight",
        "dynamics.cond_embed.mlp2.weight",
    ] {
        if let Some(mw) = params.get(id_k) {
            let [r, c] = [mw.dims()[0], mw.dims()[1]];
            let mut w = vec![0.0f32; r * c];
            for i in 0..r.min(c) {
                w[i * c + i] = 1.0;
            }
            mw.copy_from(&Tensor::from_vec(w, [r, c]).unwrap()).unwrap();
        }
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
        .with_nms(NmsConfig { conf: 0.05, ..NmsConfig::default() })
}

fn assert_finite_training(report: &OmniRlTrainReport, iterations: usize) {
    assert_eq!(report.iterations_completed, iterations);
    assert!(report.final_critic_loss.is_finite());
    assert!(report.final_actor_loss.is_finite());
}

fn unrewarded_episode(value: f32, actions: [u32; 3]) -> OmniRlEpisode {
    OmniRlEpisode {
        num_frames: 4,
        frame_shape: [3, 32, 32],
        frames: vec![value; 4 * 3 * 32 * 32],
        actions_discrete: actions.to_vec(),
        actions_continuous: Vec::new(),
        rewards: None,
        dones: vec![DoneFlag::Running; 3],
    }
}
