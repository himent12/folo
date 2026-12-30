//! GPU (and CPU fallback) training throughput & validation microbenchmark suite for `folo-omni`
//! (`folo-omni-n` @ `Nano` scale):
//!
//! Benchmarks real `OmniTrainer` training steps (`Joint`, F32 & F16 AMP, `64x64` & `128x128`,
//! `bptt=1` & `bptt=2`, Self-Forcing `sf_steps=2`, EMA self-perceptual loss, `sota()`, `sota_v2()`,
//! gradient accumulation) plus in-loop Joint validation (`val_psnr_1step` + `val_det_loss`).
//!
//! Run on GPU in release mode: `cargo bench -p folo-omni --bench omni_train_speed -- [--cpu] [--only SUBSTRING]`
//! `weights=` hashes the trained model, so two revisions with equal hashes trained bit-identically.

mod common;

use std::sync::Arc;
use std::time::Instant;

use common::{WorkMeter, init_bench_device, make_arena_omni, make_synth_arena, module_hash, sync};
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

fn base_joint_cfg(epochs: u32, batch_size: usize, amp: bool, seed: u64, dev: Device) -> OmniTrainConfig {
    OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs,
        batch_size,
        lr0: 3e-4,
        warmup_epochs: 0.0,
        use_ema: true,
        amp,
        bptt_steps: 1,
        self_forcing_prob: 0.0,
        terminal_oversample: 1,
        val_every: 0,
        cache_ram: true,
        loader_workers: 0,
        seed,
        device: dev,
        ..OmniTrainConfig::default()
    }
}

fn run_train_case(case: &TrainCase, train_ds: Arc<dyn WorldDataset>, dev: Device) {
    let cfg = OmniTrainConfig {
        grad_accum_steps: case.grad_accum,
        weight_decay: 1e-2,
        bptt_steps: case.bptt_steps,
        self_forcing_prob: case.self_forcing_prob,
        self_forcing_steps: case.self_forcing_steps,
        self_forcing_ramp_epochs: 0,
        context_noise_std: 0.0,
        adaptive_task_balance: case.adaptive_task_balance,
        objective: case.objective.clone(),
        ..base_joint_cfg(100, case.batch_size, case.amp, 77, dev)
    };
    let mut trainer =
        OmniTrainer::new_world(make_model(case.size, case.memory_channels, 42), train_ds, None, cfg, None)
            .expect("OmniTrainer::new_world");
    let _ = trainer.run_steps(case.warmup_steps, None, None).expect("warmup");
    let meter = WorkMeter::start(dev);
    let t0 = Instant::now();
    let out = trainer.run_steps(case.bench_steps, None, None).expect("bench");
    sync(dev);
    let ms_per_step = t0.elapsed().as_secs_f64() * 1000.0 / (out.steps_taken.max(1) as f64);
    let work = meter.report(out.steps_taken);
    let sps = ((case.batch_size * case.grad_accum * case.bptt_steps) as f64) * 1000.0 / ms_per_step;
    println!(
        "{:<46} | {:7.2} ms/step | {:7.1} samples/s | loss={:.4} (skip={}){work} weights={:016x}",
        case.label,
        ms_per_step,
        sps,
        out.final_train_loss.total,
        out.steps_skipped,
        module_hash(trainer.model())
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
            val_every,
            val_episodes: 4,
            val_horizon: 8,
            sample: SampleConfig::new(OdeSolver::Euler, 4),
            ..base_joint_cfg(10, 4, amp, 101, dev)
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
        "{label:<46} | {:7.2} ms/val  | (epoch={val_epoch_ms:6.2}ms, train={noval_ms:6.2}ms) | psnr={last_psnr:?} det={last_det:?}",
        (val_epoch_ms - noval_ms).max(0.0)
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

    let mk = |label, size, batch_size, amp, warmup_steps, bench_steps, f: fn(&mut TrainCase)| {
        let mut c = TrainCase::base(label, size, batch_size, amp, warmup_steps, bench_steps);
        f(&mut c);
        c
    };
    let noop: fn(&mut TrainCase) = |_| {};
    let sota: fn(&mut TrainCase) = |c| c.objective = OmniObjectiveConfig::sota();
    let sota2: fn(&mut TrainCase) = |c| {
        c.objective = OmniObjectiveConfig::sota_v2();
        c.adaptive_task_balance = true;
    };
    let bptt2: fn(&mut TrainCase) = |c| (c.bptt_steps, c.memory_channels, c.self_forcing_prob) = (2, 16, 1.0);
    let mut cases = vec![
        mk("Joint 64x64  B=8  F32  bptt=1", 64, 8, false, 4, 12, noop),
        mk("Joint 64x64  B=8  F32  sota()", 64, 8, false, 4, 12, sota),
        mk("Joint 64x64  B=8  F32  sota_v2()", 64, 8, false, 4, 12, sota2),
        mk("Joint 64x64  B=4  F32  bptt=2 mem=16 SF=1", 64, 4, false, 4, 10, bptt2),
        mk("Joint 128x128 B=4 F32  bptt=1", 128, 4, false, 3, 8, noop),
    ];
    if has_f16 {
        cases.extend([
            mk("Joint 64x64  B=8  AMP  bptt=1", 64, 8, true, 6, 12, noop),
            mk("Joint 64x64  B=8  AMP  sota()", 64, 8, true, 6, 12, sota),
            mk("Joint 64x64  B=8  AMP  sota_v2()", 64, 8, true, 6, 12, sota2),
            mk("Joint 64x64  B=8  AMP  bptt=1 SF=1 (k=2)", 64, 8, true, 6, 10, |c| {
                (c.self_forcing_prob, c.self_forcing_steps) = (1.0, 2)
            }),
            mk("Joint 64x64  B=4  AMP  bptt=2 mem=16 SF=1", 64, 4, true, 6, 10, bptt2),
            mk("Joint 64x64  B=8  AMP  bptt=1 perc=0.2", 64, 8, true, 6, 10, |c| {
                c.objective.perceptual_loss_weight = 0.2
            }),
            mk("Joint 64x64  B=4x2 AMP grad_accum=2", 64, 4, true, 6, 10, |c| c.grad_accum = 2),
            mk("Joint 128x128 B=4 AMP  bptt=1", 128, 4, true, 5, 8, noop),
            mk("Joint 128x128 B=4 AMP  sota_v2()", 128, 4, true, 5, 8, sota2),
        ]);
    }
    let only = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1));
    for case in cases.iter().filter(|c| only.is_none_or(|s| c.label.contains(s.as_str()))) {
        run_train_case(case, if case.size == 64 { ds64.clone() } else { ds128.clone() }, dev);
    }

    if only.is_some() {
        return;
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
