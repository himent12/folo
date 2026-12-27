//! Sample-efficiency learning curve benchmark for `folo-omni`.
//!
//! Compares `OmniAdaptScope::Full` vs `OmniAdaptScope::DynamicsNormAndBridges` + sequence
//! augmentation (HSV + horizontal-flip action symmetry) across 5 / 20 / 50-episode regimes,
//! reporting `val_psnr_1step`, `val_map50`, trainable parameter ratio, and wall-clock time as
//! both an ASCII table and structured JSON.
//!
//! Quick verification: `cargo bench -p folo-omni --bench sample_efficiency -- --fast-smoke`
//! Full benchmark:     `cargo bench -p folo-omni --bench sample_efficiency`

mod common;

use std::sync::Arc;
use std::time::Instant;

use common::{make_arena_omni, make_synth_arena, sync};
use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_data::world::{SequenceAugmentConfig, WorldDataset, infer_flip_action_map};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniAdaptScope, OmniScale, OmniTrainConfig, OmniTrainer};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, SampleConfig};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct CurveRow {
    episodes: usize,
    strategy: &'static str,
    adapt_scope: &'static str,
    augmented: bool,
    trainable_params: u64,
    total_params: u64,
    trainable_pct: f64,
    val_psnr_1step: Option<f32>,
    val_map50: Option<f32>,
    final_train_loss: f32,
    wall_clock_s: f64,
}

fn count_scope_params(model: &FoloOmniModel, scope: OmniAdaptScope) -> (u64, u64) {
    let mut trainable = 0u64;
    let mut total = 0u64;
    for (name, p) in model.named_parameters() {
        let n = p.numel() as u64;
        total += n;
        if scope.trains_param(&name) {
            trainable += n;
        }
    }
    (trainable, total)
}

#[allow(clippy::too_many_arguments)]
fn run_point(
    episodes: usize,
    strategy: &'static str,
    scope: OmniAdaptScope,
    scope_name: &'static str,
    augmented: bool,
    scale: OmniScale,
    size: usize,
    epochs: u32,
    batch_size: usize,
    train_ds: Arc<dyn WorldDataset>,
    val_ds: Arc<dyn WorldDataset>,
    dev: Device,
) -> CurveRow {
    let model = make_arena_omni(scale, size, 2, 9, 0, true, 42);
    let (trainable_params, total_params) = count_scope_params(&model, scope);
    let trainable_pct =
        if total_params > 0 { 100.0 * (trainable_params as f64) / (total_params as f64) } else { 0.0 };

    let augment = if augmented {
        let flip_map = infer_flip_action_map(train_ds.action_space());
        SequenceAugmentConfig {
            hsv: [0.015, 0.25, 0.25],
            flip_lr: if flip_map.is_some() { 0.5 } else { 0.0 },
            flip_action_map: flip_map,
            ..SequenceAugmentConfig::default()
        }
    } else {
        SequenceAugmentConfig::default()
    };

    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs,
        batch_size,
        lr0: 1e-3,
        warmup_epochs: 0.0,
        adapt_scope: scope,
        use_ema: true,
        amp: false,
        bptt_steps: 1,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        augment,
        sample: SampleConfig::new(OdeSolver::Euler, 2),
        val_every: epochs,
        val_episodes: val_ds.len().min(4),
        val_horizon: 2,
        cache_ram: true,
        loader_workers: 0,
        seed: 2026,
        device: dev,
        ..OmniTrainConfig::default()
    };

    let mut trainer = OmniTrainer::new_world(model, train_ds, Some(val_ds), cfg, None).expect("trainer");
    sync(dev);
    let t0 = Instant::now();
    let summary = trainer.run(None, None).expect("trainer.run");
    sync(dev);
    let wall_clock_s = t0.elapsed().as_secs_f64();

    let last = summary.epoch_reports.last();
    CurveRow {
        episodes,
        strategy,
        adapt_scope: scope_name,
        augmented,
        trainable_params,
        total_params,
        trainable_pct,
        val_psnr_1step: last.and_then(|r| r.val_psnr_1step),
        val_map50: last.and_then(|r| r.val_map50),
        final_train_loss: summary.final_train_loss.total,
        wall_clock_s,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let fast_smoke = args.iter().any(|a| a == "--fast-smoke");
    let force_cpu = fast_smoke || args.iter().any(|a| a == "--cpu");

    let dev = if force_cpu {
        Device::Cpu
    } else if folo_gpu::GpuContext::shared().is_ok() {
        folo_gpu::init().unwrap_or(Device::Cpu)
    } else {
        Device::Cpu
    };

    let (scale, size, ep_counts, max_steps, epochs, batch_size, val_eps) = if fast_smoke {
        (OmniScale::TinyTest, 32usize, vec![2usize, 4usize], 6u32, 2u32, 4usize, 2usize)
    } else {
        (OmniScale::Nano, 64usize, vec![5usize, 20usize, 50usize], 16u32, 6u32, 8usize, 6usize)
    };

    let val_dir = TestDir::new("omni-sample-eff-val");
    let (val_ds, _) = make_synth_arena(&val_dir, size as u32, val_eps, 0.0, max_steps, 9001);

    let mut rows = Vec::new();
    for &eps in &ep_counts {
        let tr_dir = TestDir::new(&format!("omni-sample-eff-tr-{eps}"));
        let (tr_ds, _) = make_synth_arena(&tr_dir, size as u32, eps, 0.0, max_steps, 1000 + eps as u64);

        for (strat, scope, scope_name, aug) in [
            ("full", OmniAdaptScope::Full, "full", false),
            (
                "peft_norm_bridges_aug_frozen_init_map",
                OmniAdaptScope::DynamicsNormAndBridges,
                "dynamics_norm_and_bridges",
                true,
            ),
        ] {
            rows.push(run_point(
                eps,
                strat,
                scope,
                scope_name,
                aug,
                scale,
                size,
                epochs,
                batch_size,
                tr_ds.clone(),
                val_ds.clone(),
                dev,
            ));
        }
    }

    println!(
        "=== FOLO-Omni Sample-Efficiency Learning Curve ({}, {}x{}, {:?}, fast_smoke={fast_smoke}) ===",
        scale, size, size, dev
    );
    println!(
        "{:<8} | {:<22} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8}",
        "Episodes", "Strategy", "Train%", "ValPSNR", "ValmAP50", "Loss", "Time(s)"
    );
    println!("{:-<94}", "");
    for r in &rows {
        let psnr = r.val_psnr_1step.map_or_else(|| "n/a".into(), |v| format!("{v:.2}"));
        let map = r.val_map50.map_or_else(|| "n/a".into(), |v| format!("{v:.4}"));
        println!(
            "{:<8} | {:<22} | {:>9.1}% | {:>10} | {:>9} | {:>9.4} | {:>8.2}",
            r.episodes, r.strategy, r.trainable_pct, psnr, map, r.final_train_loss, r.wall_clock_s
        );
    }
    println!("\n{}", serde_json::to_string_pretty(&rows).expect("serialize JSON"));
}
