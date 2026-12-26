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

pub use common::{
    assert_close, cont_space, disc_space, gpu, make_arena_world_ds, make_test_image, map_err,
    perturb_zero_inits, small_ac_cfg, small_sota_ac_cfg, tiny_arena_model_cfg, tiny_disc_cfg,
    with_named_params,
};

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{DoneFlag, LoadedWorldDataset, WorldSynthConfig, open_world, write_world_synth};
use folo_data::world::{EnvConfig, Environment, WorldDataset, create_env};
use folo_nn::Module;
use folo_omni::{OmniModelConfig, OmniRlTrainConfig, OmniRlTrainReport, OmniScale};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{SampleConfig, WorldActionConfig, symlog_f32};

use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniPerceptionContext, OmniRlEpisode,
};

pub fn make_tiny_model(action: WorldActionConfig, ctx_len: usize, mem_ch: usize, seed: u64) -> FoloOmniModel {
    common::make_tiny_model(action, ctx_len, mem_ch, false, seed)
}

pub fn sample_1_det() -> SampleConfig {
    common::sample_euler(1, true)
}

pub fn neural_obj() -> Vec<OmniPlanObjective> {
    vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]
}

pub fn new_ac(cfg: OmniActorCriticConfig, seed: u64) -> OmniActorCritic {
    OmniActorCritic::new(cfg, &mut Rng::seed(seed)).unwrap()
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

pub fn set_critic_bias_ends(m: &dyn Module, bins: usize, val: f32, split_first_lo: bool) {
    let _ng = no_grad();
    for nt in m.named_tensors() {
        if nt.name.ends_with(".out.bias") {
            let mut b = vec![0.0f32; nt.tensor.numel()];
            for ch in b.chunks_mut(bins) {
                if split_first_lo && nt.name.starts_with('1') {
                    ch[0] = val;
                } else {
                    *ch.last_mut().unwrap() = val;
                }
            }
            nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
        }
    }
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

pub fn synthetic_ctx(n3: Tensor, s3: Tensor, delta_n3: Tensor, n5: Tensor) -> OmniPerceptionContext {
    let b = n3.dims()[0];
    OmniPerceptionContext {
        n4: n3.clone(),
        s4: s3.clone(),
        s5: s3.clone(),
        scene_vec: Tensor::zeros([b, 4]),
        n3,
        n5,
        s3,
        delta_n3,
    }
}

pub fn check_param_grads(params: &[Tensor], loss_fn: impl Fn() -> Tensor, eps: f32, atol: f32, rtol: f32) {
    let grads = loss_fn().backward().unwrap();
    for (p_idx, p) in params.iter().enumerate() {
        let g = grads.get(p).expect("param grad").to_vec::<f32>().unwrap();
        let orig = p.to_vec::<f32>().unwrap();
        for elem in (0..orig.len()).step_by((orig.len() / 4).max(1)) {
            let eval = |delta: f32| {
                let mut v = orig.clone();
                v[elem] += delta;
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(v, p.dims()).unwrap()).unwrap();
                loss_fn().item::<f32>().unwrap()
            };
            let num = (eval(eps) - eval(-eps)) / (2.0 * eps);
            {
                let _ng = no_grad();
                p.copy_from(&Tensor::from_vec(orig.clone(), p.dims()).unwrap()).unwrap();
            }
            assert!(
                (g[elem] - num).abs() <= atol + rtol * g[elem].abs().max(num.abs()),
                "param[{p_idx}][{elem}]: ana={} num={num}",
                g[elem]
            );
        }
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

pub fn perturb_critic_out_weights(m: &dyn Module, std: f32, rng: &mut Rng) {
    let _ng = no_grad();
    for nt in m.named_tensors() {
        if nt.name.ends_with(".out.weight") {
            nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, std, rng)).unwrap();
        }
    }
}

fn devices() -> impl Iterator<Item = Device> {
    std::iter::once(Device::Cpu).chain(gpu())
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
