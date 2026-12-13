//! Compare actor-only reward on the same real pixel observations and training budget.
//! cargo bench -p folo-omni --bench omni_rl -- arena /path/to/arena-nano.folo
//! Also supports breakout and pong. No dataset or expert labels are used at evaluation.

use std::path::Path;
use std::time::Instant;

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::{Tensor, no_grad};
use folo_data::world::{
    EnvConfig, FrameCodec, Policy, PolicyKind, ScriptedPolicy, WorldSynthConfig, create_env, open_world,
    write_world_synth,
};
use folo_data::{Image, Rng, mix_seed};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniRlTrainConfig, OmniRlTrainer,
    load_omni_weights,
};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

const DISCRETE_SEED: u64 = 1_947_421;
const CONTINUOUS_SEED: u64 = 8_397_177;
const BATCH: usize = 32;
const N: usize = 256;
const STEPS: u32 = 48;
const IMAGE: usize = 3 * 64 * 64;
const CONTEXT: usize = 4;

fn objectives(game: &str) -> Vec<OmniPlanObjective> {
    use OmniPlanObjective::*;
    let mut out = vec![NeuralReward { weight: 1.0 }];
    match game {
        "arena" => {
            out.push(Approach { actor_class: "player".into(), target_class: "star".into(), weight: 0.55 });
            out.push(Avoid {
                actor_class: "player".into(),
                hazard_class: "obstacle".into(),
                min_dist_norm: 0.16,
                penalty: 0.25,
            });
        }
        "pong" | "breakout" => {
            out.push(AlignAxis {
                actor_class: "paddle".into(),
                target_class: "ball".into(),
                axis: if game == "pong" { OmniAxis::Y } else { OmniAxis::X },
                weight: 0.65,
            });
            if game == "breakout" {
                out.push(KeepVisible { class_name: "ball".into(), bonus: 0.1 });
            }
        }
        _ => panic!("expected arena, breakout or pong"),
    }
    out
}

fn fill(dst: &mut [f32], frame: &Image) {
    for (i, rgb) in frame.data.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            dst[c * 4096 + i] = rgb[c] as f32 * (2.0 / 255.0) - 1.0;
        }
    }
}

/// Greedy closed-loop evaluation. Reuse the previous P3 like the reflex runner.
/// The controller receives only RGB, never the simulator's object positions.
fn evaluate(game: &str, model: &FoloOmniModel, ac: &OmniActorCritic, eval_seed: u64) -> Vec<f32> {
    let _ng = no_grad();
    let mut scores = vec![0.0; N];
    let continuous = matches!(model.config().action, WorldActionConfig::Continuous { .. });
    let cfg =
        EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: STEPS + 8, continuous: Some(continuous) };
    for (batch, totals) in scores.as_chunks_mut::<BATCH>().0.iter_mut().enumerate() {
        let mut envs: Vec<_> = (0..BATCH).map(|_| create_env(game, cfg.clone()).unwrap()).collect();
        let space = envs[0].action_space();
        let mut states = Vec::with_capacity(BATCH);
        let mut pixels = vec![0.0; BATCH * CONTEXT * IMAGE];
        for (i, env) in envs.iter_mut().enumerate() {
            let id = (batch * BATCH + i) as u64;
            let mut obs = env.reset(mix_seed(&[eval_seed, 0x0A16_C105, id]));
            let mut rng = Rng::derive(&[eval_seed, 0x0A16_AA01, id]);
            let mut warmup = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.2 });
            warmup.reset();
            for t in 0..CONTEXT - 1 {
                let start = (i * CONTEXT + t) * IMAGE;
                fill(&mut pixels[start..start + IMAGE], &obs.frame);
                obs = env.step(&warmup.act(game, &space, &obs.info, &mut rng));
            }
            states.push(obs);
        }
        let mut prev = None;
        for step in 0..STEPS {
            if step > 0 {
                for context in pixels.as_chunks_mut::<{ CONTEXT * IMAGE }>().0 {
                    context.copy_within(IMAGE.., 0);
                }
            }
            for (i, obs) in states.iter().enumerate() {
                let start = ((i + 1) * CONTEXT - 1) * IMAGE;
                fill(&mut pixels[start..start + IMAGE], &obs.frame);
            }
            let input = Tensor::from_slice(&pixels, [BATCH, CONTEXT * 3, 64, 64])
                .unwrap()
                .to_device(model.device())
                .unwrap();
            let ctx = model.extract_perception_context_with_prev_n3(&input, prev.as_ref()).unwrap();
            let feats = ac.extract_features_from_ctx(&ctx, None).unwrap();
            prev = Some(ctx.n3);
            let actions = ac.forward_actor(feats.as_tensor()).unwrap().greedy_actions(&space).unwrap();
            for (i, env) in envs.iter_mut().enumerate() {
                if !states[i].done.is_done() {
                    states[i] = env.step(&actions[i]);
                    totals[i] += states[i].reward;
                }
            }
            if states.iter().all(|s| s.done.is_done()) {
                break;
            }
        }
    }
    scores
}

fn compare(game: &str, weights: &Path) {
    let objectives = objectives(game);
    folo_gpu::request_tensor_cores();
    let device = folo_gpu::init().expect("GPU with AMP support");
    let (mut model, _) = load_omni_weights(weights).unwrap();
    let cfg = model.config();
    assert_eq!(cfg.image_size, [64, 64]);
    assert_eq!(cfg.context_len, CONTEXT);
    assert!(!cfg.latent_space && cfg.memory_channels == 0, "use a pixel model without recurrent memory");
    let continuous = matches!(cfg.action, WorldActionConfig::Continuous { .. });
    let eval_seed = if continuous { CONTINUOUS_SEED } else { DISCRETE_SEED };
    model.to_device(device).unwrap();
    model.eval();
    let tmp = TestDir::new("omni-rl-bench");
    let data = WorldSynthConfig {
        environment: game.into(),
        episodes: 220,
        val_fraction: 1.0 / 11.0,
        resolution: [64, 64],
        fps: 15.0,
        max_steps: 32,
        continuous: Some(continuous),
        policy: PolicyKind::Mixed { expert_prob: 0.45, sticky_prob: 0.25, edge_probe_prob: 0.15 },
        codec: FrameCodec::RawRgb24,
        seed: 42 ^ 0x0A11_DA7A,
        include_boxes: true,
        ..Default::default()
    };
    write_world_synth(&data, tmp.path()).unwrap();
    let ds = open_world(tmp.path()).unwrap();
    // Match optimizer settings, imitation weight, rollout budget and evaluation starts.
    // Only the representation, SimNorm and action comparisons change.
    let common = OmniRlTrainConfig::ranked_for_model(model.config());
    for seed in [42, 97, 103, 910] {
        for ranked in [false, true] {
            let arch = if ranked {
                OmniActorCriticConfig::ranked_for_model(model.config())
            } else {
                OmniActorCriticConfig::sota_for_model(model.config()).with_hidden_dim(128)
            };
            let train = OmniRlTrainConfig {
                iterations: 200,
                rank_actions: ranked,
                objectives: objectives.clone(),
                amp: true,
                device,
                seed: seed ^ 0x524C_0001,
                ..common.clone()
            };
            let start = Instant::now();
            let mut tr = OmniRlTrainer::new(model.clone_weights().unwrap(), arch, train, &ds.train).unwrap();
            let setup = start.elapsed().as_secs_f64();
            let start = Instant::now();
            tr.train().unwrap();
            let training = start.elapsed().as_secs_f64();
            let actor = tr.actor_critic();
            actor.eval();
            let scores = evaluate(game, &model, actor, eval_seed);
            let mean = scores.iter().sum::<f32>() / N as f32;
            println!(
                "{}",
                serde_json::json!({"game":game,"continuous":continuous,"ranked":ranked,"seed":seed,"evaluation_seed":eval_seed,
                "mean_return":mean,"setup_s":setup,"training_s":training,"scores":scores})
            );
        }
    }
}
fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).filter(|s| s != "--bench").collect();
    let [game, weights] = args.as_slice() else {
        eprintln!("cargo bench -p folo-omni --bench omni_rl -- <arena|breakout|pong> <weights.folo>");
        return;
    };
    compare(game.to_str().unwrap(), Path::new(weights));
}
