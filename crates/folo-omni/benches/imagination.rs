//! Object-aware and policy-guided MPC decisions, plus imagination RL iterations.
//!
//! Uses only public APIs so the same file builds on two revisions. Alternate the two executables and
//! compare the medians. Matching fingerprints mean both revisions chose bit-identical plans and trained
//! bit-identical actors.
//!
//! `cargo bench --profile fast -p folo-omni --bench imagination -- [--cpu] [--only SUBSTRING] [--samples N]`

mod common;

use std::time::Instant;

use common::{
    WorkMeter, arena_classes, discrete_space, init_bench_device, make_arena_omni, make_synth_arena,
    median_ms, mix, module_hash, place_eval,
};
use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, DoneFlag, WorldDataset};
use folo_nn::Module;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniPlanner,
    OmniPlannerConfig, OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainer, OmniScale,
};
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, PlannerConfig, SampleConfig, WorldActionConfig};

struct Args {
    only: Option<String>,
    samples: usize,
}

impl Args {
    fn wants(&self, label: &str) -> bool {
        self.only.as_ref().is_none_or(|s| label.contains(s.as_str()))
    }
}

/// Random weights leave several output layers at zero. Give them values so actions, rewards and boxes
/// differ between branches.
fn perturbed(m: FoloOmniModel, dtype: DType, dev: Device) -> FoloOmniModel {
    let mut rng = Rng::seed(43);
    {
        let _ng = no_grad();
        for (name, p) in m.named_parameters() {
            if ["spatial_proj.", "cond_fc2.", "out_conv.", "film.proj."].iter().any(|k| name.contains(k)) {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.05, &mut rng)).unwrap();
            }
        }
    }
    place_eval(m, dtype, dev)
}

fn model(num_actions: usize, dtype: DType, dev: Device) -> FoloOmniModel {
    perturbed(make_arena_omni(OmniScale::Nano, 64, 4, num_actions, 0, true, 42), dtype, dev)
}

/// The same model steered by two continuous controls, with two random replay episodes.
fn continuous(dtype: DType, dev: Device) -> (FoloOmniModel, ActionSpace, Vec<OmniRlEpisode>) {
    let mut cfg = make_arena_omni(OmniScale::Nano, 64, 4, 1, 0, true, 42).config().clone();
    cfg.action = WorldActionConfig::Continuous { dim: 2 };
    let m = FoloOmniModel::new(cfg, &mut Rng::seed(42)).unwrap();
    let space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0; 2],
        high: vec![1.0; 2],
        names: vec!["x".into(), "y".into()],
    };
    let mut rng = Rng::seed(5);
    let episodes = (0..2)
        .map(|_| OmniRlEpisode {
            num_frames: 13,
            frame_shape: [3, 64, 64],
            frames: (0..13 * 3 * 64 * 64).map(|_| rng.uniform(-1.0, 1.0)).collect(),
            actions_discrete: Vec::new(),
            actions_continuous: (0..12 * 2).map(|_| rng.uniform(-0.9, 0.9)).collect(),
            rewards: Some((0..12).map(|_| rng.uniform(-1.0, 1.0)).collect()),
            dones: vec![DoneFlag::Running; 12],
        })
        .collect();
    (perturbed(m, dtype, dev), space, episodes)
}

/// Milliseconds, waits, submissions and dispatches of each call to `f`.
fn measure(label: &str, dev: Device, samples: usize, mut f: impl FnMut() -> u64) {
    for _ in 0..3 {
        f();
    }
    let meter = WorkMeter::start(dev);
    let mut fingerprint = 0xcbf2_9ce4_8422_2325;
    let mut ms: Vec<f64> = (0..samples)
        .map(|_| {
            let start = Instant::now();
            let bits = f();
            let elapsed = start.elapsed().as_secs_f64() * 1e3;
            mix(&mut fingerprint, bits);
            elapsed
        })
        .collect();
    let work = meter.report(samples as u64);
    let min = ms.iter().copied().fold(f64::INFINITY, f64::min);
    println!("{label:<34} median={:.3} min={min:.3} ms{work} fp={fingerprint:016x}", median_ms(&mut ms));
}

fn objectives(object_aware: bool) -> Vec<OmniPlanObjective> {
    let mut out = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    if object_aware {
        let c = arena_classes();
        out.push(OmniPlanObjective::Approach {
            actor_class: c[0].clone(),
            target_class: c[1].clone(),
            weight: 0.5,
        });
        out.push(OmniPlanObjective::Avoid {
            actor_class: c[0].clone(),
            hazard_class: c[2].clone(),
            min_dist_norm: 0.2,
            penalty: 1.0,
        });
    }
    out
}

fn planners(name: &str, dtype: DType, dev: Device, args: &Args) {
    let sample = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let context = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    let cem = PlannerConfig::cem(6, 16, 4, 2);
    for (label, planner, objects, policy) in [
        ("cem reward", cem.clone(), false, false),
        ("cem objects", cem.clone(), true, false),
        ("mppi objects", PlannerConfig::mppi(6, 16, 1.0), true, false),
        ("beam objects", PlannerConfig::beam_search(6, 4), true, false),
        ("cem4x16 objects", PlannerConfig::cem(6, 64, 8, 1), true, false),
        ("exhaustive objects", PlannerConfig::exhaustive(3), true, false),
        ("cem reward policy", cem.clone(), false, true),
        ("cem objects policy", cem.clone(), true, true),
    ] {
        let label = format!("{name} {label}");
        if !args.wants(&label) {
            continue;
        }
        let mut engine = BatchedOmniRolloutEngine::new(model(4, dtype, dev), sample, 16, 42).unwrap();
        engine.reset_tensor_broadcast(context.clone(), Some(42)).unwrap();
        let root = engine.state().branch_state(0).unwrap();
        // Untrained class scores sit near 0.01. A low cutoff keeps box decoding and NMS in the measurement.
        let nms = NmsConfig { conf: 0.01, iou: 0.45, ..NmsConfig::default() };
        let config = OmniPlannerConfig::new(planner.with_seed(42), objectives(objects)).with_nms(nms);
        let ac = policy.then(|| {
            let cfg = OmniActorCriticConfig::for_model(engine.model().config());
            place_eval(OmniActorCritic::new(cfg, &mut Rng::seed(99)).unwrap(), dtype, dev)
        });
        let mut p = OmniPlanner::from_engine(engine, discrete_space(4), config).unwrap();
        if let Some(ac) = ac {
            p = p.with_actor_critic(ac).unwrap();
        }
        measure(&label, dev, args.samples, || {
            let plan = p.plan_from_state(&root).unwrap();
            let mut h = u64::from(plan.expected_return.to_bits());
            mix(&mut h, u64::from(plan.survival_prob.to_bits()));
            for a in &plan.action_sequence {
                let Action::Discrete(a) = a else { unreachable!() };
                mix(&mut h, u64::from(*a));
            }
            h
        });
    }
}

fn imagination(name: &str, dtype: DType, dev: Device, data: &dyn WorldDataset, args: &Args) {
    for (label, objects, future, sota, steer) in [
        ("rl default", false, false, false, false),
        ("rl default objects", true, false, false, false),
        ("rl future features", false, true, false, false),
        ("rl sota", false, true, true, false),
        ("rl sota continuous", false, true, true, true),
    ] {
        let label = format!("{name} {label}");
        if !args.wants(&label) {
            continue;
        }
        let config = OmniRlTrainConfig {
            objectives: objectives(objects),
            nms: NmsConfig { conf: 0.01, iou: 0.45, ..NmsConfig::default() },
            sample: SampleConfig::new(OdeSolver::Euler, 1),
            use_future_pyramid_features: future,
            seed: 17,
            device: dev,
            ..if sota { OmniRlTrainConfig::sota() } else { OmniRlTrainConfig::default() }
        };
        let ac_config = |m: &FoloOmniModel| {
            if sota {
                OmniActorCriticConfig::sota_for_model(m.config())
            } else {
                OmniActorCriticConfig::for_model(m.config())
            }
        };
        let mut trainer = if steer {
            let (m, space, episodes) = continuous(dtype, dev);
            let ac = OmniActorCritic::new(ac_config(&m), &mut Rng::seed(99)).unwrap();
            OmniRlTrainer::from_episodes(m, ac, space, config, episodes).unwrap()
        } else {
            let m = model(9, dtype, dev);
            let ac = ac_config(&m);
            OmniRlTrainer::new(m, ac, config, data).unwrap()
        };
        measure(&label, dev, args.samples, || {
            let r = trainer.train_iterations(1).unwrap();
            let mut h = u64::from(r.final_imagined_return.to_bits());
            for v in [r.critic_losses[0], r.actor_losses[0], r.entropies[0], r.mean_critic_values[0]] {
                mix(&mut h, u64::from(v.to_bits()));
            }
            h
        });
        println!("{label:<34} actor_critic={:016x}", module_hash(trainer.actor_critic()));
    }
}

fn main() {
    let raw: Vec<String> = std::env::args().collect();
    let value = |flag: &str| raw.iter().position(|a| a == flag).and_then(|i| raw.get(i + 1)).cloned();
    let args = Args {
        only: value("--only"),
        samples: value("--samples").map_or(12, |v| v.parse().expect("--samples N")),
    };
    assert!(args.samples > 0, "--samples must be at least 1");
    let (dev, dtypes) = init_bench_device(&raw, None, false);
    let dir = TestDir::new("omni-imagination-bench");
    let (data, _) = make_synth_arena(&dir, 64, 2, 0.0, 12, 5);
    for (name, dtype) in dtypes {
        planners(name, dtype, dev, &args);
        imagination(name, dtype, dev, data.as_ref(), &args);
    }
}
