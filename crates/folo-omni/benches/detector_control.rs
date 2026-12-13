//! Greedy control from a detector and random replay, without adapting a world model.
//! cargo bench -p folo-omni --bench detector_control -- arena detector.folo 42 4 [continuous]

use std::time::Instant;

use folo_core::rng::Rng as InitRng;
use folo_data::world::{
    Action, ActionSpace, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy,
    PolicyKind, ScriptedPolicy, create_env,
};
use folo_data::{Rng, Split, mix_seed};
use folo_nn::Module;
use folo_omni::DetectorMotionPolicy;
use folo_vision::model::Detector;

const EVAL_SEED: u64 = 93_179_627;
const N: usize = 64;
const STEPS: u32 = 48;

// Match the service's initial collection, including the RNG draw before step zero.
fn collect(game: &str, seed: u64, count: usize, continuous: bool) -> InMemoryWorldDataset {
    let cfg = EnvConfig { resolution: [64, 64], fps: 15., max_steps: 64, continuous: Some(continuous) };
    let mut env = create_env(game, cfg).unwrap();
    let space = env.action_space();
    let mut rng = InitRng::seed(mix_seed(&[seed, 0x434F_4C4C]));
    let mut explore = || match &space {
        ActionSpace::Discrete { names } => Action::Discrete((rng.next_u64() as usize % names.len()) as u32),
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|i| rng.uniform(low[i], high[i])).collect())
        }
    };
    let mut episodes = Vec::with_capacity(count);
    for i in 0..count {
        let reset = env.reset(mix_seed(&[seed, 0, i as u64, 0x4550_5344]));
        let mut frames = vec![reset.frame];
        let mut actions_discrete = Vec::new();
        let mut actions_continuous = Vec::new();
        let (mut rewards, mut dones) = (Vec::new(), Vec::new());
        let mut action = explore();
        for step in 0..64 {
            if step % 3 == 0 {
                action = explore();
            }
            let out = env.step(&action);
            frames.push(out.frame);
            match &action {
                Action::Discrete(a) => actions_discrete.push(*a),
                Action::Continuous(u) => actions_continuous.extend_from_slice(u),
            }
            rewards.push(out.reward);
            dones.push(out.done);
            if out.done.is_done() {
                break;
            }
        }
        let transitions = EpisodeTransitions {
            actions_discrete,
            actions_continuous,
            rewards: Some(rewards),
            dones: Some(dones),
        };
        episodes.push(InMemoryEpisode { id: format!("env0_ep{i}"), frames, meta_json: None, transitions });
    }
    InMemoryWorldDataset {
        split: Split::Train,
        action_space: space,
        fps: 15.,
        resolution: [64, 64],
        has_rewards: true,
        has_dones: true,
        episodes,
    }
}

fn evaluate(game: &str, model: &Detector, policy: &DetectorMotionPolicy) -> Vec<f32> {
    let mut scores = vec![0.; N];
    let space = policy.action_space();
    let cfg = EnvConfig {
        resolution: [64, 64],
        fps: 15.,
        max_steps: STEPS + 8,
        continuous: Some(space.is_continuous()),
    };
    let mut envs: Vec<_> = (0..N).map(|_| create_env(game, cfg.clone()).unwrap()).collect();
    let mut states = Vec::with_capacity(N);
    for (i, env) in envs.iter_mut().enumerate() {
        let obs = env.reset(mix_seed(&[EVAL_SEED, 0x0A16_C105, i as u64]));
        let mut rng = Rng::derive(&[EVAL_SEED, 0x0A16_AA01, i as u64]);
        let mut warmup = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.2 });
        warmup.reset();
        states.push(env.step(&warmup.act(game, space, &obs.info, &mut rng)));
    }
    for _ in 0..STEPS {
        let active: Vec<_> = (0..N).filter(|&i| !states[i].done.is_done()).collect();
        if active.is_empty() {
            break;
        }
        let images: Vec<_> = active.iter().map(|&i| &states[i].frame).collect();
        let actions = policy.actions(model, &images).unwrap();
        for (i, action) in active.into_iter().zip(actions) {
            states[i] = envs[i].step(&action);
            scores[i] += states[i].reward;
        }
    }
    scores
}

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).filter(|s| s != "--bench").collect();
    if !(args.len() == 4 || (args.len() == 5 && args[4] == "continuous")) {
        eprintln!(
            "cargo bench -p folo-omni --bench detector_control -- GAME DETECTOR.folo SEED EPISODES [continuous]"
        );
        return;
    }
    let game = args[0].to_str().unwrap();
    let seed = args[2].to_str().unwrap().parse::<u64>().unwrap();
    let count = args[3].to_str().unwrap().parse::<usize>().unwrap();
    let continuous = args.len() == 5;
    let mut model = Detector::open(&args[1]).unwrap();
    if !model.is_fused() {
        model.fuse().unwrap();
    }
    model.eval();
    let data = collect(game, seed, count, continuous);
    let classes: Vec<_> = (0..model.num_classes()).collect();
    let start = Instant::now();
    let policy = DetectorMotionPolicy::fit(&model, &data, &classes).unwrap();
    let fit_s = start.elapsed().as_secs_f64();
    let bytes = serde_json::to_vec(&policy).unwrap();
    let saved = serde_json::from_slice(&bytes).unwrap();
    let start = Instant::now();
    let scores = evaluate(game, &model, &saved);
    let eval_s = start.elapsed().as_secs_f64();
    let mean_return = scores.iter().sum::<f32>() / N as f32;
    println!(
        "{}",
        serde_json::json!({
            "game":game,"seed":seed,"episodes":count,"continuous":continuous,"evaluation_seed":EVAL_SEED,
            "classes":model.classes(),"fit_s":fit_s,"bytes":bytes.len(),"eval_s":eval_s,
            "mean_return":mean_return,"scores":scores,
        })
    );
}
