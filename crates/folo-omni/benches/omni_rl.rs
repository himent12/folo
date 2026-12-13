//! Compare actor-only reward on the same real pixel observations and training budget.
//! cargo bench -p folo-omni --bench omni_rl -- arena /path/to/arena-nano.folo
//! Also supports breakout and pong. No dataset or expert labels are used at evaluation.
//! Append `--sparse SEED` to isolate guidance on one random replay draw with either action space.
//! The sparse comparison also accepts Snake and Drive because it only needs recorded rewards.
//! Use `--direct SEED [TRAIN_EPISODES]` to compare saved motion and replay policies without optimizer steps.
//! Use `--steer SEED` to try active search on a continuous model, including Drive and Racer3D.

use std::path::Path;
use std::time::Instant;

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{
    EnvConfig, FrameCodec, InMemoryEpisode, InMemoryWorldDataset, Policy, PolicyKind, ScriptedPolicy,
    WorldDataset, WorldSynthConfig, create_env, open_world, write_world_synth,
};
use folo_data::{Image, Rng, mix_seed};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniRlTrainConfig, OmniRlTrainer,
    OmniSteeringPolicy, OmniSteeringState, load_omni_actor_critic, load_omni_weights, save_omni_actor_critic,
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
    evaluate_steps(game, model, ac, eval_seed, STEPS, None)
}

fn evaluate_steps(
    game: &str,
    model: &FoloOmniModel,
    ac: &OmniActorCritic,
    eval_seed: u64,
    steps: u32,
    steering: Option<&OmniSteeringPolicy>,
) -> Vec<f32> {
    let _ng = no_grad();
    let mut scores = vec![0.0; N];
    let continuous = matches!(model.config().action, WorldActionConfig::Continuous { .. });
    let cfg =
        EnvConfig { resolution: [64, 64], fps: 15.0, max_steps: steps + 8, continuous: Some(continuous) };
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
        let mut trackers = std::array::from_fn::<_, BATCH, _>(|_| OmniSteeringState::default());
        for step in 0..steps {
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
            let actions = if let Some(control) = steering {
                let rows = feats.as_tensor().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
                rows.chunks_exact(feats.feature_dim())
                    .zip(&mut trackers)
                    .map(|(row, state)| control.action(&space, row, state).unwrap())
                    .collect()
            } else {
                ac.forward_actor(feats.as_tensor()).unwrap().greedy_actions(&space).unwrap()
            };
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

fn direct(
    game: &str,
    model: FoloOmniModel,
    replay: &dyn WorldDataset,
    seed: u64,
    eval_seed: u64,
    path: &Path,
) {
    // Both fits see the same frozen model, random actions and logged rewards.
    // Time the whole fit, including perception. Evaluate the reloaded checkpoint.
    let device = model.device();
    let evaluate_policy = |model: &FoloOmniModel, kind: &str, policy: &OmniActorCritic, fit_s: f64| {
        let file = path.join(format!("{kind}.folo"));
        save_omni_actor_critic(&file, policy, replay.action_space(), None).unwrap();
        let (saved, _) = load_omni_actor_critic(&file, device).unwrap();
        let scores = evaluate(game, model, &saved, eval_seed);
        let mean = scores.iter().sum::<f32>() / N as f32;
        println!(
            "{}",
            serde_json::json!({"game":game,"seed":seed,"evaluation_seed":eval_seed,
            "actor":kind,"train_episodes":replay.len(),"fit_s":fit_s,"bytes":file.metadata().unwrap().len(),"mean_return":mean,"scores":scores})
        );
    };
    let start = Instant::now();
    match OmniActorCritic::fit_from_motion(&model, replay) {
        Ok(motion) => evaluate_policy(&model, "motion", &motion, start.elapsed().as_secs_f64()),
        Err(folo_omni::OmniError::Invalid(reason))
            if reason == "no usable link between object motion and logged rewards"
                || reason == "replay needs variation in every control or coverage of every action" =>
        {
            println!(
                "{}",
                serde_json::json!({"game":game,"seed":seed,"actor":"motion","train_episodes":replay.len(),"skipped":true,"reason":reason})
            );
        }
        Err(e) => panic!("motion fit failed: {e}"),
    }
    let arch = OmniActorCriticConfig::ranked_for_model(model.config());
    let config = OmniRlTrainConfig {
        device,
        relation_weight: 1.,
        bc_weight: 0.,
        offline_critic_weight: 0.,
        ..OmniRlTrainConfig::ranked_for_model(model.config())
    };
    let start = Instant::now();
    let mut trainer = OmniRlTrainer::new(model, arch, config, replay).unwrap();
    if let Some(actor) = trainer.relation_actor().unwrap() {
        evaluate_policy(trainer.world_model(), "relations", &actor, start.elapsed().as_secs_f64());
    } else {
        println!(
            "{}",
            serde_json::json!({"game":game,"seed":seed,"actor":"relations","train_episodes":replay.len(),"skipped":true})
        );
    }
}

fn steering(game: &str, model: &FoloOmniModel, data: &dyn WorldDataset, seed: u64) {
    const TEST_SEED: u64 = 86_107_349;
    // Give both arms a budget of 256 starts. Search needs at most 195,
    // leaving a common prefix of 61 random episodes for its incumbent.
    assert_eq!(data.len(), 256);
    let replay = InMemoryWorldDataset {
        split: data.split(),
        action_space: data.action_space().clone(),
        fps: data.fps(),
        resolution: data.resolution(),
        has_rewards: true,
        has_dones: true,
        episodes: (0..61)
            .map(|i| InMemoryEpisode {
                id: data.episode_id(i).to_owned(),
                frames: (0..data.episode_len(i)).map(|t| data.get_frame(i, t).unwrap()).collect(),
                transitions: data.get_transitions(i).unwrap(),
                meta_json: None,
            })
            .collect(),
    };
    let env = create_env(
        game,
        EnvConfig { resolution: [64, 64], fps: 15., max_steps: 104, continuous: Some(true) },
    )
    .unwrap();
    let t = Instant::now();
    let full = OmniActorCritic::fit_from_motion(model, data).unwrap();
    let full_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let actor = OmniActorCritic::fit_from_motion(model, &replay).unwrap();
    let actor_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let found = OmniSteeringPolicy::search(model, &actor, &*env, 93, seed).unwrap();
    let search_s = t.elapsed().as_secs_f64();
    let bytes = serde_json::to_vec(&found).unwrap();
    let saved: Option<OmniSteeringPolicy> = serde_json::from_slice(&bytes).unwrap();
    let reference = evaluate_steps(game, model, &full, TEST_SEED, 96, None);
    let initial = evaluate_steps(game, model, &actor, TEST_SEED, 96, None);
    let selected = saved.as_ref().map(|p| evaluate_steps(game, model, &actor, TEST_SEED, 96, Some(p)));
    let scores = selected.as_ref().unwrap_or(&initial);
    let avg = |x: &[f32]| x.iter().sum::<f32>() / N as f32;
    println!(
        "{}",
        serde_json::json!({"game":game,"seed":seed,"evaluation_seed":TEST_SEED,"policy":saved,
         "full_s":full_s,"actor_s":actor_s,"search_s":search_s,"return":[avg(&reference),avg(&initial),avg(scores)],
         "scores":[reference,initial,scores]})
    );
}

fn compare(game: &str, weights: &Path, sparse: Option<u64>, mode: &str, train: usize) {
    let steer = mode == "--steer";
    folo_gpu::request_tensor_cores();
    let device = folo_gpu::init().expect("GPU with AMP support");
    let (mut model, _) = load_omni_weights(weights).unwrap();
    let cfg = model.config();
    assert_eq!(cfg.image_size, [64, 64]);
    assert_eq!(cfg.context_len, CONTEXT);
    assert!(!cfg.latent_space && cfg.memory_channels == 0, "use a pixel model without recurrent memory");
    let continuous = matches!(cfg.action, WorldActionConfig::Continuous { .. });
    let eval_seed = if continuous { CONTINUOUS_SEED } else { DISCRETE_SEED };
    let mut common = OmniRlTrainConfig::ranked_for_model(cfg);
    let mut seeds = &[42, 97, 103, 910][..];
    let policy = if let Some(seed) = &sparse {
        seeds = std::slice::from_ref(seed);
        common.bc_weight = 0.0;
        PolicyKind::Random { sticky_prob: 0.2 }
    } else {
        common.objectives = objectives(game);
        PolicyKind::Mixed { expert_prob: 0.45, sticky_prob: 0.25, edge_probe_prob: 0.15 }
    };
    model.to_device(device).unwrap();
    model.eval();
    let tmp = TestDir::new("omni-rl-bench");
    let val = train.div_ceil(10);
    let episodes = train.checked_add(val).expect("episode count overflow");
    let data = WorldSynthConfig {
        environment: game.into(),
        episodes: if steer { 272 } else { episodes },
        val_fraction: if steer { 1. / 17. } else { val as f32 / episodes as f32 },
        resolution: [64, 64],
        fps: 15.0,
        max_steps: if steer { 96 } else { 32 },
        continuous: Some(continuous),
        policy,
        codec: FrameCodec::RawRgb24,
        seed: sparse.unwrap_or(42) ^ 0x0A11_DA7A,
        include_boxes: sparse.is_none(),
        ..Default::default()
    };
    write_world_synth(&data, tmp.path()).unwrap();
    let ds = open_world(tmp.path()).unwrap();
    if steer {
        assert!(continuous, "steering needs continuous actions");
        return steering(game, &model, &ds.train, sparse.unwrap());
    }
    if mode == "--direct" {
        assert_eq!(ds.train.len(), train);
        return direct(game, model, &ds.train, sparse.unwrap(), eval_seed, tmp.path());
    }
    for &seed in seeds {
        // The sparse comparison changes just the auxiliary weight. Alternate
        // order across seeds to share cold-start overhead between arms.
        let mut variants =
            if sparse.is_some() { [(true, 0.0), (true, 3.0)] } else { [(false, 0.0), (true, 0.0)] };
        if sparse.is_some() && seed % 2 == 1 {
            variants.reverse();
        }
        for (ranked, relation_weight) in variants {
            let arch = if ranked {
                OmniActorCriticConfig::ranked_for_model(model.config())
            } else {
                OmniActorCriticConfig::sota_for_model(model.config()).with_hidden_dim(128)
            };
            let train = OmniRlTrainConfig {
                iterations: 200,
                rank_actions: ranked,
                relation_weight,
                amp: true,
                device,
                seed: seed ^ 0x524C_0001,
                ..common.clone()
            };
            let start = Instant::now();
            let mut tr = OmniRlTrainer::new(model.clone_weights().unwrap(), arch, train, &ds.train).unwrap();
            let setup = start.elapsed().as_secs_f64();
            let mut training = 0.0;
            let mut iterations = 0;
            let chunks = if sparse.is_some() { &[30, 170][..] } else { &[200][..] };
            for &steps in chunks {
                let start = Instant::now();
                let report = tr.train_iterations(steps).unwrap();
                training += start.elapsed().as_secs_f64();
                iterations += steps;
                let actor = tr.actor_critic();
                actor.eval();
                let scores = evaluate(game, &model, actor, eval_seed);
                let mean = scores.iter().sum::<f32>() / N as f32;
                println!(
                    "{}",
                    serde_json::json!({"game":game,"continuous":continuous,"ranked":ranked,"seed":seed,"evaluation_seed":eval_seed,
                    "replay_seed":data.seed,"sparse":sparse.is_some(),"iterations":iterations,
                    "relation_weight":relation_weight,"relation_prior_active":report.relation_prior_active,
                    "mean_return":mean,"setup_s":setup,"training_s":training,"scores":scores})
                );
            }
        }
    }
}
fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).filter(|s| s != "--bench").collect();
    let (args, train) = match args.as_slice() {
        [_, _, flag, _, count] if flag == "--direct" => {
            let n: usize = count.to_str().unwrap().parse().expect("expected a training episode count");
            assert!(n >= 2, "expected at least two training episodes");
            (&args[..4], n)
        }
        args => (args, 200),
    };
    let (game, weights, sparse, mode) = match args {
        [game, weights] => (game, weights, None, ""),
        [game, weights, flag, seed] if flag == "--sparse" || flag == "--direct" || flag == "--steer" => (
            game,
            weights,
            Some(seed.to_str().unwrap().parse().expect("expected a numeric seed")),
            flag.to_str().unwrap(),
        ),
        _ => {
            eprintln!(
                "cargo bench -p folo-omni --bench omni_rl -- <arena|breakout|pong> <weights.folo> [--sparse SEED | --direct SEED [TRAIN_EPISODES]]\n\
                 cargo bench -p folo-omni --bench omni_rl -- <snake|drive> <weights.folo> (--sparse SEED | --direct SEED [TRAIN_EPISODES])\n\
                 cargo bench -p folo-omni --bench omni_rl -- <continuous-env> <weights.folo> --steer SEED"
            );
            return;
        }
    };
    compare(game.to_str().unwrap(), Path::new(weights), sparse, mode, train);
}
