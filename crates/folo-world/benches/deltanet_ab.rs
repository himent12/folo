//! Real GPU A/B training, rollout-quality, latency, and long-horizon associative recall benchmark
//! comparing baseline `FlowWorldModel` (`MemoryKind::ConvGru` + standard Rectified Flow +
//! `OdeSolver::Euler`) against upgraded `FlowWorldModel` (`MemoryKind::DeltaNet` + Split-MeanFlow
//! + `OdeSolver::UniPc2`).

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;
use std::time::Instant;

use common::{GpuBenchEnv, sync};
use folo_core::{Device, Tensor};
use folo_data::world::{
    Action, ActionSpace, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy,
    PolicyKind, ScriptedPolicy, WorldDataset, create_env,
};
use folo_data::{Image, Rng, Split};
use folo_nn::Module;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, MemoryKind, OdeSolver, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldEvalConfig, WorldEvaluator, WorldModel, WorldModelConfig, WorldOptimizerChoice,
    WorldScale, WorldTrainConfig, WorldTrainer,
};

fn generate_arena_dataset(
    split: Split,
    size: u32,
    episodes: usize,
    steps: usize,
    base_seed: u64,
) -> Arc<InMemoryWorldDataset> {
    let mut env = create_env(
        "arena",
        EnvConfig {
            resolution: [size, size],
            fps: 10.0,
            max_steps: steps as u32 + 4,
            continuous: Some(false),
        },
    )
    .unwrap();
    let space = env.action_space().clone();
    let mut policy = ScriptedPolicy::new(PolicyKind::default());
    let mut rng = Rng::new(base_seed ^ 0xA1E4);
    let mut eps = Vec::with_capacity(episodes);
    for ep in 0..episodes {
        let mut frames = Vec::with_capacity(steps + 1);
        let mut actions = Vec::with_capacity(steps);
        let mut rewards = Vec::with_capacity(steps);
        let mut dones = Vec::with_capacity(steps);
        let init = env.reset(base_seed + ep as u64 * 97);
        frames.push(init.frame);
        let mut cur_info = init.info;
        policy.reset();
        for _ in 0..steps {
            let act = policy.act("arena", &space, &cur_info, &mut rng);
            let a_id = match act {
                Action::Discrete(i) => i,
                _ => unreachable!(),
            };
            let tr = env.step(&act);
            actions.push(a_id);
            rewards.push(tr.reward);
            dones.push(tr.done);
            frames.push(tr.frame);
            cur_info = tr.info;
        }
        eps.push(InMemoryEpisode {
            id: format!("arena_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: actions,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split,
        action_space: space,
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes: eps,
    })
}

fn build_quadrant_cue_image(size: u32, quadrant: usize, rgb: [u8; 3]) -> Image {
    let mut img = Image::new(size, size, [96, 96, 96]);
    let half = size / 2;
    let (qx, qy) = (if quadrant % 2 == 1 { half } else { 0 }, if quadrant >= 2 { half } else { 0 });
    for y in qy..(qy + half) {
        for x in qx..(qx + half) {
            let idx = ((y * size + x) * 3) as usize;
            img.data[idx..idx + 3].copy_from_slice(&rgb);
        }
    }
    img
}

/// 4 distinct (quadrant, color) cues shown at step 0, followed by `gap` identical gray distractor
/// frames (`gap >> context_len`), then a reveal action at step `gap + 1`.
fn build_associative_recall_dataset(size: u32, gap: usize) -> (Arc<InMemoryWorldDataset>, Vec<Image>) {
    let cues = vec![
        build_quadrant_cue_image(size, 0, [235, 35, 35]),
        build_quadrant_cue_image(size, 1, [35, 220, 55]),
        build_quadrant_cue_image(size, 2, [40, 80, 235]),
        build_quadrant_cue_image(size, 3, [235, 210, 35]),
    ];
    let gray = Image::new(size, size, [120, 120, 120]);
    let mut episodes = Vec::new();
    for (ci, cue) in cues.iter().enumerate() {
        let mut frames = Vec::with_capacity(gap + 4);
        frames.push(cue.clone());
        for _ in 0..gap {
            frames.push(gray.clone());
        }
        frames.push(cue.clone());
        frames.push(gray.clone());
        frames.push(gray.clone());
        let mut acts = vec![0u32; frames.len() - 1];
        acts[gap] = 1; // reveal trigger after `gap` distractor steps
        episodes.push(InMemoryEpisode {
            id: format!("cue_{ci}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete: acts,
                actions_continuous: Vec::new(),
                rewards: None,
                dones: None,
            },
            meta_json: None,
        });
    }
    let ds = Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["hold".into(), "recall".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: false,
        has_dones: false,
        episodes,
    });
    (ds, cues)
}

fn frame_mse(a: &Image, b: &Image) -> f64 {
    a.data.iter().zip(&b.data).map(|(&x, &y)| ((x as f64 - y as f64) / 255.0).powi(2)).sum::<f64>()
        / a.data.len() as f64
}

fn eval_recall(model: &FlowWorldModel, cues: &[Image], gap: usize, dev: Device) -> (f64, usize) {
    let mut eval_m = model.clone_structure(1).unwrap();
    {
        let _ng = folo_core::no_grad();
        for (d, s) in eval_m.named_tensors().iter().zip(model.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    eval_m.to_device(dev).unwrap();
    eval_m.eval();
    let mut eng =
        RolloutEngine::new(eval_m, SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true), 7)
            .unwrap();
    let mut mse_sum = 0.0f64;
    let mut correct = 0usize;
    for (ci, cue) in cues.iter().enumerate() {
        eng.reset_frames(std::slice::from_ref(cue), Some(7)).unwrap();
        let mut pred = None;
        for step in 0..=gap {
            let out = eng.step(&Action::Discrete(if step == gap { 1 } else { 0 })).unwrap();
            if step == gap {
                pred = Some(out.frame_image().unwrap());
            }
        }
        let img = pred.unwrap();
        let best = cues
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| frame_mse(&img, a).total_cmp(&frame_mse(&img, b)))
            .unwrap()
            .0;
        if best == ci {
            correct += 1;
        }
        mse_sum += frame_mse(&img, cue);
    }
    let mse = mse_sum / cues.len() as f64;
    let psnr = if mse <= 1e-12 { 100.0 } else { -10.0 * mse.log10() };
    (psnr, correct)
}

fn measure_latency(model: &FlowWorldModel, sample: SampleConfig, dev: Device) -> (f64, f64, u64) {
    let mut eval_m = model.clone_structure(2).unwrap();
    {
        let _ng = folo_core::no_grad();
        for (d, s) in eval_m.named_tensors().iter().zip(model.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    eval_m.to_device(dev).unwrap();
    eval_m.eval();
    let (w, h, ctx_ch, action_size) = {
        let cfg = eval_m.config();
        (cfg.image_size[0], cfg.image_size[1], cfg.context_channels(), cfg.action.size())
    };
    let init_ctx =
        Tensor::zeros_with([1, ctx_ch, h as usize, w as usize], eval_m.weight_dtype(), dev).unwrap();
    let mut eng = RolloutEngine::new(eval_m, sample, 42).unwrap();
    eng.reset_tensor(init_ctx, Some(42)).unwrap();
    for i in 0..6u32 {
        eng.step(&Action::Discrete(i % action_size as u32)).unwrap();
    }
    sync(dev);
    let iters = 30usize;
    let t0 = Instant::now();
    for i in 0..iters {
        eng.step(&Action::Discrete((i % action_size) as u32)).unwrap();
    }
    sync(dev);
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    (ms, 1000.0 / ms, eng.plan_replays())
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else {
        println!("skipping deltanet_ab: no GPU adapter");
        return;
    };
    env.print_adapter();
    let dev = env.dev;

    // -------------------------------------------------------------------------
    // Benchmark 1: Synthetic Arena 32x32 real GPU training A/B
    // -------------------------------------------------------------------------
    println!("\n=== Benchmark 1: Arena 32x32 Real GPU Training A/B ===");
    let size = 32u32;
    let train_ds = generate_arena_dataset(Split::Train, size, 32, 24, 1001);
    let val_ds = generate_arena_dataset(Split::Val, size, 6, 16, 9001);
    let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space()).unwrap();

    let train_arm = |label: &str, mem_kind: MemoryKind, mf_weight: f32| -> FlowWorldModel {
        let t0 = Instant::now();
        let mcfg = WorldModelConfig::new(WorldScale::Nano, [size, size], 4, action_cfg.clone())
            .with_memory_channels(32)
            .with_memory_kind(mem_kind)
            .with_reward_done(false);
        let flow = FlowObjectiveConfig { context_noise_prob: 0.15, cfg_drop_prob: 0.1, ..Default::default() }
            .with_meanflow(mf_weight, 0.25, 0.25);
        let cfg = WorldTrainConfig {
            model: mcfg,
            flow,
            sample: SampleConfig::new(OdeSolver::Euler, 2),
            optimizer: WorldOptimizerChoice::AdamW,
            epochs: 20,
            batch_size: 16,
            lr0: 8e-4,
            lrf: 0.1,
            weight_decay: 1e-2,
            warmup_iters: 15,
            bptt_steps: 2,
            use_ema: true,
            amp: env.f16_ok,
            seed: 42,
            device: dev,
            eval_every: 0,
            self_forcing_prob: 0.0,
            terminal_oversample: 1,
            ..Default::default()
        };
        let mut tr = WorldTrainer::new(cfg, train_ds.clone(), None).unwrap();
        let sum = tr.train().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "[{label}] trained {} epochs ({} steps) in {:.2}s | final_loss={:.5}",
            sum.epochs_completed, sum.steps_completed, secs, sum.final_train_loss.total
        );
        let model = tr.ema_model().unwrap_or(tr.model()).clone_structure(99).unwrap();
        {
            let _ng = folo_core::no_grad();
            let src = tr.ema_model().unwrap_or(tr.model());
            for (d, s) in model.named_tensors().iter().zip(src.named_tensors()) {
                d.tensor.copy_from(&s.tensor).unwrap();
            }
        }
        model
    };

    let base_m = train_arm("Baseline (ConvGru + StdFlow)", MemoryKind::ConvGru, 0.0);
    let upg_m = train_arm("Upgraded (DeltaNet + MeanFlow)", MemoryKind::DeltaNet, 0.25);

    println!("\nArena 32x32 Validation Rollout Comparison (same held-out episodes):");
    println!(
        "{:<36} | {:>9} | {:>9} | {:>9} | {:>8} | {:>8}",
        "Config", "1-step dB", "4-step dB", "8-step dB", "ms/step", "Hz"
    );
    println!("{}", "-".repeat(92));
    for (tag, model, solver, steps) in [
        ("Baseline + Euler 1-NFE", &base_m, OdeSolver::Euler, 1),
        ("Upgraded + UniPc2 1-NFE", &upg_m, OdeSolver::UniPc2, 1),
        ("Baseline + Euler 2-NFE", &base_m, OdeSolver::Euler, 2),
        ("Baseline + UniPc2 2-NFE", &base_m, OdeSolver::UniPc2, 2),
        ("Upgraded + UniPc2 2-NFE", &upg_m, OdeSolver::UniPc2, 2),
        ("Baseline + Midpoint 2-step (4-NFE)", &base_m, OdeSolver::Midpoint, 2),
        ("Baseline + Euler 4-NFE", &base_m, OdeSolver::Euler, 4),
        ("Upgraded + UniPc2 4-NFE", &upg_m, OdeSolver::UniPc2, 4),
    ] {
        let sc = SampleConfig::new(solver, steps).with_deterministic_init(true);
        let mut eval_m = model.clone_structure(5).unwrap();
        {
            let _ng = folo_core::no_grad();
            for (d, s) in eval_m.named_tensors().iter().zip(model.named_tensors()) {
                d.tensor.copy_from(&s.tensor).unwrap();
            }
        }
        eval_m.to_device(dev).unwrap();
        eval_m.eval();
        let mut eng = RolloutEngine::new(eval_m, sc, 777).unwrap();
        let ev = WorldEvaluator::evaluate_dataset(
            &mut eng,
            val_ds.as_ref(),
            &WorldEvalConfig {
                sample: sc,
                horizon: 8,
                max_episodes: 6,
                counterfactual_pairs: 0,
                counterfactual_horizon: 1,
                entity_color_tol: 36,
                seed: 777,
                eval_batch_size: 1,
            },
        )
        .unwrap();
        let p1 = ev.report.psnr_1step.unwrap_or(0.0);
        let p4 = ev.report.rollout.iter().find(|r| r.horizon == 4).and_then(|r| r.psnr).unwrap_or(0.0);
        let p8 = ev.report.rollout.iter().find(|r| r.horizon == 8).and_then(|r| r.psnr).unwrap_or(0.0);
        let (ms, hz, replays) = measure_latency(model, sc, dev);
        println!(
            "{:<36} | {:>9.2} | {:>9.2} | {:>9.2} | {:>8.2} | {:>7.1} (replays={replays})",
            tag, p1, p4, p8, ms, hz
        );
    }

    // -------------------------------------------------------------------------
    // Benchmark 2: 4-Cue Spatial Associative Recall (gap=8 >> context_len=2)
    // -------------------------------------------------------------------------
    println!("\n=== Benchmark 2: 4-Cue Spatial Associative Recall (16x16, gap=8, context_len=2) ===");
    let gap = 8usize;
    let (recall_ds, cues) = build_associative_recall_dataset(16, gap);
    for (label, mem_ch, kind) in [
        ("Stateless (mem=0)", 0usize, MemoryKind::ConvGru),
        ("ConvGru   (mem=16)", 16, MemoryKind::ConvGru),
        ("DeltaNet  (mem=16)", 16, MemoryKind::DeltaNet),
    ] {
        let mut mcfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_memory_channels(mem_ch);
        if mem_ch > 0 {
            mcfg = mcfg.with_memory_kind(kind);
        }
        let cfg = WorldTrainConfig {
            model: mcfg,
            flow: FlowObjectiveConfig {
                t_zero_prob: 1.0,
                x1_loss_weighting: true,
                l1_loss_weight: 0.0,
                edge_loss_weight: 0.0,
                context_noise_prob: 0.0,
                cfg_drop_prob: 0.0,
                ..Default::default()
            },
            optimizer: WorldOptimizerChoice::MuSgd,
            epochs: 120,
            batch_size: 4,
            lr0: 6e-2,
            lrf: 0.2,
            weight_decay: 0.0,
            warmup_iters: 3,
            bptt_steps: gap + 2,
            use_ema: false,
            amp: false,
            seed: 42,
            device: dev,
            eval_every: 0,
            self_forcing_prob: 0.0,
            terminal_oversample: 1,
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut tr = WorldTrainer::new(cfg, recall_ds.clone(), None).unwrap();
        let sum = tr.train().unwrap();
        let (psnr, correct) = eval_recall(tr.model(), &cues, gap, dev);
        println!(
            "{:<20} | time={:>5.2}s | loss={:.5} | recall_psnr={:>6.2} dB | cue_acc={}/{}",
            label,
            t0.elapsed().as_secs_f64(),
            sum.final_train_loss.total,
            psnr,
            correct,
            cues.len()
        );
    }
}
