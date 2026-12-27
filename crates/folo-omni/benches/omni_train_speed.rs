//! GPU (and CPU fallback) training throughput & validation microbenchmark suite for `folo-omni`
//! (`folo-omni-n` @ `Nano` scale):
//!
//! Benchmarks real `OmniTrainer` training steps (`Joint`, F32 & F16 AMP, `64x64` & `128x128`,
//! `bptt=1` & `bptt=2`, Self-Forcing `sf_steps=2`, EMA self-perceptual loss, `sota()`, `sota_v2()`,
//! gradient accumulation) plus in-loop Joint validation (`val_psnr_1step` + `val_det_loss`).
//!
//! Run on GPU in release mode: `cargo bench -p folo-omni --bench omni_train_speed`

mod common;

use std::sync::Arc;
use std::time::Instant;

use common::{init_bench_device, make_arena_omni, make_synth_arena, sync};
use folo_api::OmniTrainMode;
use folo_core::{DType, Device};
use folo_data::world::WorldDataset;
use folo_omni::{FoloOmniModel, OmniObjectiveConfig, OmniScale, OmniTrainConfig, OmniTrainer};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, SampleConfig};

fn make_model(size: usize, memory_channels: usize, seed: u64) -> FoloOmniModel {
    make_arena_omni(OmniScale::Nano, size, 4, 9, memory_channels, true, seed)
}

struct TrainCase {
    label: &'static str,
    size: usize,
    batch_size: usize,
    grad_accum: usize,
    bptt_steps: usize,
    memory_channels: usize,
    amp: bool,
    self_forcing_prob: f32,
    self_forcing_steps: usize,
    objective: OmniObjectiveConfig,
    adaptive_task_balance: bool,
    warmup_steps: u64,
    bench_steps: u64,
}

impl TrainCase {
    fn base(
        label: &'static str,
        size: usize,
        batch_size: usize,
        amp: bool,
        warmup_steps: u64,
        bench_steps: u64,
    ) -> Self {
        Self {
            label,
            size,
            batch_size,
            grad_accum: 1,
            bptt_steps: 1,
            memory_channels: 0,
            amp,
            self_forcing_prob: 0.0,
            self_forcing_steps: 1,
            objective: OmniObjectiveConfig::default(),
            adaptive_task_balance: false,
            warmup_steps,
            bench_steps,
        }
    }
}

fn run_train_case(case: &TrainCase, train_ds: Arc<dyn WorldDataset>, dev: Device) {
    let cfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 100,
        batch_size: case.batch_size,
        grad_accum_steps: case.grad_accum,
        lr0: 3e-4,
        weight_decay: 1e-2,
        warmup_epochs: 0.0,
        use_ema: true,
        amp: case.amp,
        bptt_steps: case.bptt_steps,
        self_forcing_prob: case.self_forcing_prob,
        self_forcing_steps: case.self_forcing_steps,
        self_forcing_ramp_epochs: 0,
        context_noise_std: 0.0,
        terminal_oversample: 1,
        adaptive_task_balance: case.adaptive_task_balance,
        val_every: 0,
        cache_ram: true,
        loader_workers: 0,
        seed: 77,
        device: dev,
        objective: case.objective.clone(),
        ..OmniTrainConfig::default()
    };

    let mut trainer =
        OmniTrainer::new_world(make_model(case.size, case.memory_channels, 42), train_ds, None, cfg, None)
            .expect("OmniTrainer::new_world");
    let _ = trainer.run_steps(case.warmup_steps, None, None).expect("warmup");
    sync(dev);
    let t0 = Instant::now();
    let out = trainer.run_steps(case.bench_steps, None, None).expect("bench");
    sync(dev);
    let ms_per_step = t0.elapsed().as_secs_f64() * 1000.0 / (out.steps_taken.max(1) as f64);
    let samples_per_sec =
        ((case.batch_size * case.grad_accum * case.bptt_steps) as f64) * 1000.0 / ms_per_step;
    println!(
        "{:<46} | {:7.2} ms/step | {:7.1} samples/s | loss={:.4} (skip={})",
        case.label, ms_per_step, samples_per_sec, out.final_train_loss.total, out.steps_skipped
    );
}

fn bench_validation(
    train_ds: Arc<dyn WorldDataset>,
    val_ds: Arc<dyn WorldDataset>,
    amp: bool,
    dev: Device,
    label: &str,
) {
    let make_trainer = |val_every: u32| {
        let cfg = OmniTrainConfig {
            mode: OmniTrainMode::Joint,
            epochs: 10,
            batch_size: 4,
            lr0: 3e-4,
            warmup_epochs: 0.0,
            use_ema: true,
            amp,
            bptt_steps: 1,
            self_forcing_prob: 0.0,
            terminal_oversample: 1,
            val_every,
            val_episodes: 4,
            val_horizon: 8,
            sample: SampleConfig::new(OdeSolver::Euler, 4),
            cache_ram: true,
            loader_workers: 0,
            seed: 101,
            device: dev,
            ..OmniTrainConfig::default()
        };
        OmniTrainer::new_world(make_model(64, 0, 99), train_ds.clone(), Some(val_ds.clone()), cfg, None)
            .expect("trainer")
    };

    let (mut t_noval, mut t_val) = (make_trainer(0), make_trainer(1));
    let noval_ms = common::measure_ms(dev, 1, 3, |ep| {
        let _ = t_noval.train_epoch(ep as u32, None).expect("noval");
    });
    let (mut last_psnr, mut last_det) = (None, None);
    let val_epoch_ms = common::measure_ms(dev, 1, 3, |ep| {
        let rep = t_val.train_epoch(ep as u32, None).expect("val").expect("report");
        (last_psnr, last_det) = (rep.val_psnr_1step, rep.val_det_loss);
    });
    println!(
        "{:<46} | {:7.2} ms/val  | (epoch={:6.2}ms, train={:6.2}ms) | psnr={:?} det={:?}",
        label,
        (val_epoch_ms - noval_ms).max(0.0),
        val_epoch_ms,
        noval_ms,
        last_psnr,
        last_det
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dev, dtypes) = init_bench_device(&args, Some("FOLO-Omni Training Speed Microbenchmarks"), false);
    let has_f16 = dtypes.iter().any(|(_, dt)| *dt == DType::F16);

    let (dir64, dir128, dir_val) = (
        TestDir::new("omni-train-bench-64"),
        TestDir::new("omni-train-bench-128"),
        TestDir::new("omni-train-bench-val"),
    );
    let (ds64, _) = make_synth_arena(&dir64, 64, 16, 0.0, 20, 123);
    let (ds128, _) = make_synth_arena(&dir128, 128, 8, 0.0, 14, 124);
    let (val_train_ds, val_ds_opt) = make_synth_arena(&dir_val, 64, 8, 0.5, 16, 125);
    let val_ds = val_ds_opt.expect("val split");

    println!("\n=== 1. Joint Training Step Throughput (folo-omni-n / Nano) ===");
    println!("{:-<108}", "");

    let mut cases = vec![
        TrainCase::base("Joint 64x64  B=8  F32  bptt=1", 64, 8, false, 4, 12),
        TrainCase {
            objective: OmniObjectiveConfig::sota(),
            ..TrainCase::base("Joint 64x64  B=8  F32  sota()", 64, 8, false, 4, 12)
        },
        TrainCase {
            objective: OmniObjectiveConfig::sota_v2(),
            adaptive_task_balance: true,
            ..TrainCase::base("Joint 64x64  B=8  F32  sota_v2()", 64, 8, false, 4, 12)
        },
        TrainCase {
            bptt_steps: 2,
            memory_channels: 16,
            self_forcing_prob: 1.0,
            ..TrainCase::base("Joint 64x64  B=4  F32  bptt=2 mem=16 SF=1", 64, 4, false, 4, 10)
        },
        TrainCase::base("Joint 128x128 B=4 F32  bptt=1", 128, 4, false, 3, 8),
    ];
    if has_f16 {
        cases.extend([
            TrainCase::base("Joint 64x64  B=8  AMP  bptt=1", 64, 8, true, 6, 12),
            TrainCase {
                objective: OmniObjectiveConfig::sota(),
                ..TrainCase::base("Joint 64x64  B=8  AMP  sota()", 64, 8, true, 6, 12)
            },
            TrainCase {
                objective: OmniObjectiveConfig::sota_v2(),
                adaptive_task_balance: true,
                ..TrainCase::base("Joint 64x64  B=8  AMP  sota_v2()", 64, 8, true, 6, 12)
            },
            TrainCase {
                self_forcing_prob: 1.0,
                self_forcing_steps: 2,
                ..TrainCase::base("Joint 64x64  B=8  AMP  bptt=1 SF=1 (k=2)", 64, 8, true, 6, 10)
            },
            TrainCase {
                bptt_steps: 2,
                memory_channels: 16,
                self_forcing_prob: 1.0,
                ..TrainCase::base("Joint 64x64  B=4  AMP  bptt=2 mem=16 SF=1", 64, 4, true, 6, 10)
            },
            TrainCase {
                objective: OmniObjectiveConfig {
                    perceptual_loss_weight: 0.2,
                    ..OmniObjectiveConfig::default()
                },
                ..TrainCase::base("Joint 64x64  B=8  AMP  bptt=1 perc=0.2", 64, 8, true, 6, 10)
            },
            TrainCase {
                grad_accum: 2,
                ..TrainCase::base("Joint 64x64  B=4x2 AMP grad_accum=2", 64, 4, true, 6, 10)
            },
            TrainCase::base("Joint 128x128 B=4 AMP  bptt=1", 128, 4, true, 5, 8),
            TrainCase {
                objective: OmniObjectiveConfig::sota_v2(),
                adaptive_task_balance: true,
                ..TrainCase::base("Joint 128x128 B=4 AMP  sota_v2()", 128, 4, true, 5, 8)
            },
        ]);
    }
    for case in &cases {
        run_train_case(case, if case.size == 64 { ds64.clone() } else { ds128.clone() }, dev);
    }

    println!("\n=== 2. In-Loop Joint Validation (64x64 Nano, 4 val eps, horizon=8, 4-step Euler) ===");
    println!("{:-<108}", "");
    bench_validation(
        val_train_ds.clone(),
        val_ds.clone(),
        false,
        dev,
        "Val Joint 64x64 F32 (4 eps, H=8, 4-step)",
    );
    if has_f16 {
        bench_validation(val_train_ds, val_ds, true, dev, "Val Joint 64x64 AMP (4 eps, H=8, 4-step)");
    }
}
