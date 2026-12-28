//! Real GPU A/B training, rollout-quality, latency, and long-horizon associative recall benchmark
//! comparing baseline `FlowWorldModel` (`MemoryKind::ConvGru` + standard Rectified Flow +
//! `OdeSolver::Euler`) against upgraded `FlowWorldModel` (`MemoryKind::DeltaNet` + Split-MeanFlow
//! + `OdeSolver::UniPc2`).

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;
use std::time::Instant;

use common::{GpuBenchEnv, clone_eval_flow, synth_arena_dataset, time_ms};
use folo_core::{Device, Tensor};
use folo_data::world::{
    Action, ActionSpace, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, PolicyKind, WorldDataset,
};
use folo_data::{Image, Split};
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, MemoryKind, OdeSolver, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldEvalConfig, WorldEvaluator, WorldModel, WorldModelConfig, WorldOptimizerChoice,
    WorldScale, WorldTrainConfig, WorldTrainer,
};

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
    let cues: Vec<Image> = [[235, 35, 35], [35, 220, 55], [40, 80, 235], [235, 210, 35]]
        .into_iter()
        .enumerate()
        .map(|(q, rgb)| build_quadrant_cue_image(size, q, rgb))
        .collect();
    let gray = Image::new(size, size, [120, 120, 120]);
    let episodes = cues
        .iter()
        .enumerate()
        .map(|(ci, cue)| {
            let mut frames = Vec::with_capacity(gap + 4);
            frames.push(cue.clone());
            frames.extend(std::iter::repeat_n(gray.clone(), gap));
            frames.extend([cue.clone(), gray.clone(), gray.clone()]);
            let mut acts = vec![0u32; frames.len() - 1];
            acts[gap] = 1; // reveal trigger after `gap` distractor steps
            InMemoryEpisode {
                id: format!("cue_{ci}"),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: acts,
                    actions_continuous: Vec::new(),
                    rewards: None,
                    dones: None,
                },
                meta_json: None,
            }
        })
        .collect();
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
    let eval_m = clone_eval_flow(model, 1, Some(dev));
    let mut eng =
        RolloutEngine::new(eval_m, SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true), 7)
            .unwrap();
    let (mut mse_sum, mut correct) = (0.0f64, 0usize);
    for (ci, cue) in cues.iter().enumerate() {
        eng.reset_frames(std::slice::from_ref(cue), Some(7)).unwrap();
        let mut pred = None;
        for step in 0..=gap {
            let out = eng.step(&Action::Discrete(u32::from(step == gap))).unwrap();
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
        correct += usize::from(best == ci);
        mse_sum += frame_mse(&img, cue);
    }
    let mse = mse_sum / cues.len() as f64;
    let psnr = if mse <= 1e-12 { 100.0 } else { -10.0 * mse.log10() };
    (psnr, correct)
}

fn measure_latency(model: &FlowWorldModel, sample: SampleConfig, dev: Device) -> (f64, f64, u64) {
    let eval_m = clone_eval_flow(model, 2, Some(dev));
    let cfg = eval_m.config();
    let ([w, h], ctx_ch, action_size) = (cfg.image_size, cfg.context_channels(), cfg.action.size());
    let init_ctx =
        Tensor::zeros_with([1, ctx_ch, h as usize, w as usize], eval_m.weight_dtype(), dev).unwrap();
    let mut eng = RolloutEngine::new(eval_m, sample, 42).unwrap();
    eng.reset_tensor(init_ctx, Some(42)).unwrap();
    let ms = time_ms(dev, 6, 30, |i| {
        eng.step(&Action::Discrete((i % action_size) as u32)).unwrap();
    });
    (ms, 1000.0 / ms, eng.plan_replays())
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else {
        println!("skipping deltanet_ab: no GPU adapter");
        return;
    };
    env.print_adapter();
    let dev = env.dev;

    println!("\n=== Benchmark 1: Arena 32x32 Real GPU Training A/B ===");
    let size = 32u32;
    let train_ds = synth_arena_dataset(Split::Train, size, 10.0, 32, 24, 1001, true, PolicyKind::default());
    let val_ds = synth_arena_dataset(Split::Val, size, 10.0, 6, 16, 9001, true, PolicyKind::default());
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
        println!(
            "[{label}] trained {} epochs ({} steps) in {:.2}s | final_loss={:.5}",
            sum.epochs_completed,
            sum.steps_completed,
            t0.elapsed().as_secs_f64(),
            sum.final_train_loss.total
        );
        clone_eval_flow(tr.ema_model().unwrap_or(tr.model()), 99, None)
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
        let mut eng = RolloutEngine::new(clone_eval_flow(model, 5, Some(dev)), sc, 777).unwrap();
        let ev = WorldEvaluator::evaluate_dataset(
            &mut eng,
            val_ds.as_ref(),
            &WorldEvalConfig {
                sample: sc,
                horizon: 8,
                max_episodes: 6,
                counterfactual_pairs: 0,
                counterfactual_horizon: 1,
                seed: 777,
                eval_batch_size: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let p1 = ev.report.psnr_1step.unwrap_or(0.0);
        let h_psnr =
            |h| ev.report.rollout.iter().find(|r| r.horizon == h).and_then(|r| r.psnr).unwrap_or(0.0);
        let (ms, hz, replays) = measure_latency(model, sc, dev);
        println!(
            "{tag:<36} | {p1:>9.2} | {:>9.2} | {:>9.2} | {ms:>8.2} | {hz:>7.1} (replays={replays})",
            h_psnr(4),
            h_psnr(8),
        );
    }

    println!("\n=== Benchmark 2: 4-Cue Spatial Associative Recall (16x16, gap=8, context_len=2) ===");
    let gap = 8usize;
    let (recall_ds, cues) = build_associative_recall_dataset(16, gap);
    for (label, mem_ch, kind) in [
        ("Stateless (mem=0)", 0usize, MemoryKind::ConvGru),
        ("ConvGru   (mem=16)", 16, MemoryKind::ConvGru),
        ("DeltaNet  (mem=16)", 16, MemoryKind::DeltaNet),
    ] {
        let mcfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_memory_channels(mem_ch)
        .with_memory_kind(kind);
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
            seed: 42,
            device: dev,
            eval_every: 0,
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut tr = WorldTrainer::new(cfg, recall_ds.clone(), None).unwrap();
        let sum = tr.train().unwrap();
        let (psnr, correct) = eval_recall(tr.model(), &cues, gap, dev);
        println!(
            "{label:<20} | time={:>5.2}s | loss={:.5} | recall_psnr={psnr:>6.2} dB | cue_acc={correct}/{}",
            t0.elapsed().as_secs_f64(),
            sum.final_train_loss.total,
            cues.len()
        );
    }
}
