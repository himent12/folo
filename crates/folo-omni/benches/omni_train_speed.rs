//! GPU (and CPU fallback) training throughput & validation microbenchmark suite for `folo-omni`
//! (`folo-omni-n` @ `Nano` scale):
//!
//! Benchmarks real `OmniTrainer` training steps (`Joint`, F32 & F16 AMP, `64x64` & `128x128`,
//! `bptt=1` & `bptt=2`, Self-Forcing `sf_steps=2`, EMA self-perceptual loss, `sota()`, `sota_v2()`,
//! gradient accumulation) plus in-loop Joint validation (`val_psnr_1step` + `val_det_loss`),
//! reporting exact ms/step and samples/sec.
//!
//! Run on GPU in release mode:
//! ```sh
//! cargo bench -p folo-omni --bench omni_train_speed
//! cargo bench -p folo-omni --bench omni_train_speed -- --tensor-cores
//! ```

use std::sync::Arc;
use std::time::Instant;

use folo_api::OmniTrainMode;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{WorldDataset, WorldSynthConfig, env_entity_classes, open_world, write_world_synth};
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniObjectiveConfig, OmniScale, OmniTrainConfig, OmniTrainer,
};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().expect("GPU sync");
    }
}

fn arena_classes() -> Vec<String> {
    env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect()
}

fn make_synth_ds(
    dir: &TestDir,
    size: u32,
    episodes: usize,
    val_fraction: f32,
    max_steps: u32,
    seed: u64,
) -> (Arc<dyn WorldDataset>, Option<Arc<dyn WorldDataset>>) {
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction,
        resolution: [size, size],
        max_steps,
        seed,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&cfg, dir.path()).expect("write_world_synth");
    let loaded = open_world(dir.path()).expect("open_world");
    let val = (!loaded.val.is_empty()).then(|| Arc::new(loaded.val) as Arc<dyn WorldDataset>);
    (Arc::new(loaded.train), val)
}

fn make_model(size: usize, memory_channels: usize, seed: u64) -> FoloOmniModel {
    let classes = arena_classes();
    let cfg = OmniModelConfig::new(
        OmniScale::Nano,
        [size, size],
        classes.len(),
        4,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes)
    .with_memory_channels(memory_channels)
    .with_reward_done(true)
    .with_iou_head(true)
    .with_predictive_fusion(true);
    FoloOmniModel::new(cfg, &mut Rng::seed(seed)).expect("FoloOmniModel::new")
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

fn run_train_case(case: &TrainCase, train_ds: Arc<dyn WorldDataset>, dev: Device) {
    let model = make_model(case.size, case.memory_channels, 42);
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
        OmniTrainer::new_world(model, train_ds, None, cfg, None).expect("OmniTrainer::new_world");
    let _ = trainer.run_steps(case.warmup_steps, None, None).expect("warmup");
    sync(dev);

    let t0 = Instant::now();
    let out = trainer.run_steps(case.bench_steps, None, None).expect("bench");
    sync(dev);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let ms_per_step = elapsed_s * 1000.0 / (out.steps_taken.max(1) as f64);
    let samples_per_step = (case.batch_size * case.grad_accum * case.bptt_steps) as f64;
    let samples_per_sec = samples_per_step * 1000.0 / ms_per_step;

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
        let model = make_model(64, 0, 99);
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
        OmniTrainer::new_world(model, train_ds.clone(), Some(val_ds.clone()), cfg, None).expect("trainer")
    };

    let mut t_noval = make_trainer(0);
    let mut t_val = make_trainer(1);
    let _ = t_noval.train_epoch(0, None).expect("warmup noval");
    let _ = t_val.train_epoch(0, None).expect("warmup val");
    sync(dev);

    let iters = 3u32;
    let t0 = Instant::now();
    for ep in 1..=iters {
        let _ = t_noval.train_epoch(ep, None).expect("noval");
    }
    sync(dev);
    let noval_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    let t1 = Instant::now();
    let mut last_psnr = None;
    let mut last_det = None;
    for ep in 1..=iters {
        let rep = t_val.train_epoch(ep, None).expect("val").expect("report");
        last_psnr = rep.val_psnr_1step;
        last_det = rep.val_det_loss;
    }
    sync(dev);
    let val_epoch_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let pure_val_ms = (val_epoch_ms - noval_ms).max(0.0);

    println!(
        "{:<46} | {:7.2} ms/val  | (epoch={:6.2}ms, train={:6.2}ms) | psnr={:?} det={:?}",
        label, pure_val_ms, val_epoch_ms, noval_ms, last_psnr, last_det
    );
}

fn main() {
    let force_cpu = std::env::args().any(|a| a == "--cpu");
    let use_tensor_cores = std::env::args().any(|a| a == "--tensor-cores");
    if use_tensor_cores {
        let _ = folo_gpu::request_tensor_cores();
    }

    let (dev, has_f16) = if force_cpu {
        println!("=== FOLO-Omni Training Speed Microbenchmarks (CPU mode) ===");
        (Device::Cpu, false)
    } else {
        match folo_gpu::GpuContext::shared() {
            Ok(ctx) => {
                let dev = folo_gpu::init().expect("init folo-gpu");
                let sum = ctx.summary();
                println!("=== FOLO-Omni Training Speed Microbenchmarks (GPU mode) ===");
                println!(
                    "Adapter: {} ({}, shader_f16={}, tensor_cores={})",
                    sum.name,
                    sum.backend,
                    ctx.caps().shader_f16,
                    ctx.tensor_cores_status(),
                );
                (dev, ctx.caps().shader_f16)
            }
            Err(e) => {
                eprintln!("No GPU adapter available ({e}); falling back to CPU.");
                (Device::Cpu, false)
            }
        }
    };

    let dir64 = TestDir::new("omni-train-bench-64");
    let (ds64, _) = make_synth_ds(&dir64, 64, 16, 0.0, 20, 123);

    let dir128 = TestDir::new("omni-train-bench-128");
    let (ds128, _) = make_synth_ds(&dir128, 128, 8, 0.0, 14, 124);

    let dir_val = TestDir::new("omni-train-bench-val");
    let (val_train_ds, val_ds_opt) = make_synth_ds(&dir_val, 64, 8, 0.5, 16, 125);
    let val_ds = val_ds_opt.expect("val split");

    println!("\n=== 1. Joint Training Step Throughput (folo-omni-n / Nano) ===");
    println!("{:-<108}", "");

    let mut cases = vec![
        TrainCase {
            label: "Joint 64x64  B=8  F32  bptt=1",
            size: 64,
            batch_size: 8,
            grad_accum: 1,
            bptt_steps: 1,
            memory_channels: 0,
            amp: false,
            self_forcing_prob: 0.0,
            self_forcing_steps: 1,
            objective: OmniObjectiveConfig::default(),
            adaptive_task_balance: false,
            warmup_steps: 4,
            bench_steps: 12,
        },
        TrainCase {
            label: "Joint 64x64  B=8  F32  sota()",
            size: 64,
            batch_size: 8,
            grad_accum: 1,
            bptt_steps: 1,
            memory_channels: 0,
            amp: false,
            self_forcing_prob: 0.0,
            self_forcing_steps: 1,
            objective: OmniObjectiveConfig::sota(),
            adaptive_task_balance: false,
            warmup_steps: 4,
            bench_steps: 12,
        },
        TrainCase {
            label: "Joint 64x64  B=8  F32  sota_v2()",
            size: 64,
            batch_size: 8,
            grad_accum: 1,
            bptt_steps: 1,
            memory_channels: 0,
            amp: false,
            self_forcing_prob: 0.0,
            self_forcing_steps: 1,
            objective: OmniObjectiveConfig::sota_v2(),
            adaptive_task_balance: true,
            warmup_steps: 4,
            bench_steps: 12,
        },
        TrainCase {
            label: "Joint 64x64  B=4  F32  bptt=2 mem=16 SF=1",
            size: 64,
            batch_size: 4,
            grad_accum: 1,
            bptt_steps: 2,
            memory_channels: 16,
            amp: false,
            self_forcing_prob: 1.0,
            self_forcing_steps: 1,
            objective: OmniObjectiveConfig::default(),
            adaptive_task_balance: false,
            warmup_steps: 4,
            bench_steps: 10,
        },
        TrainCase {
            label: "Joint 128x128 B=4 F32  bptt=1",
            size: 128,
            batch_size: 4,
            grad_accum: 1,
            bptt_steps: 1,
            memory_channels: 0,
            amp: false,
            self_forcing_prob: 0.0,
            self_forcing_steps: 1,
            objective: OmniObjectiveConfig::default(),
            adaptive_task_balance: false,
            warmup_steps: 3,
            bench_steps: 8,
        },
    ];

    if has_f16 {
        cases.extend([
            TrainCase {
                label: "Joint 64x64  B=8  AMP  bptt=1",
                size: 64,
                batch_size: 8,
                grad_accum: 1,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 0.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig::default(),
                adaptive_task_balance: false,
                warmup_steps: 6,
                bench_steps: 12,
            },
            TrainCase {
                label: "Joint 64x64  B=8  AMP  sota()",
                size: 64,
                batch_size: 8,
                grad_accum: 1,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 0.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig::sota(),
                adaptive_task_balance: false,
                warmup_steps: 6,
                bench_steps: 12,
            },
            TrainCase {
                label: "Joint 64x64  B=8  AMP  sota_v2()",
                size: 64,
                batch_size: 8,
                grad_accum: 1,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 0.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig::sota_v2(),
                adaptive_task_balance: true,
                warmup_steps: 6,
                bench_steps: 12,
            },
            TrainCase {
                label: "Joint 64x64  B=8  AMP  bptt=1 SF=1 (k=2)",
                size: 64,
                batch_size: 8,
                grad_accum: 1,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 1.0,
                self_forcing_steps: 2,
                objective: OmniObjectiveConfig::default(),
                adaptive_task_balance: false,
                warmup_steps: 6,
                bench_steps: 10,
            },
            TrainCase {
                label: "Joint 64x64  B=4  AMP  bptt=2 mem=16 SF=1",
                size: 64,
                batch_size: 4,
                grad_accum: 1,
                bptt_steps: 2,
                memory_channels: 16,
                amp: true,
                self_forcing_prob: 1.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig::default(),
                adaptive_task_balance: false,
                warmup_steps: 6,
                bench_steps: 10,
            },
            TrainCase {
                label: "Joint 64x64  B=8  AMP  bptt=1 perc=0.2",
                size: 64,
                batch_size: 8,
                grad_accum: 1,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 0.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig {
                    perceptual_loss_weight: 0.2,
                    ..OmniObjectiveConfig::default()
                },
                adaptive_task_balance: false,
                warmup_steps: 6,
                bench_steps: 10,
            },
            TrainCase {
                label: "Joint 64x64  B=4x2 AMP grad_accum=2",
                size: 64,
                batch_size: 4,
                grad_accum: 2,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 0.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig::default(),
                adaptive_task_balance: false,
                warmup_steps: 6,
                bench_steps: 10,
            },
            TrainCase {
                label: "Joint 128x128 B=4 AMP  bptt=1",
                size: 128,
                batch_size: 4,
                grad_accum: 1,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 0.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig::default(),
                adaptive_task_balance: false,
                warmup_steps: 5,
                bench_steps: 8,
            },
            TrainCase {
                label: "Joint 128x128 B=4 AMP  sota_v2()",
                size: 128,
                batch_size: 4,
                grad_accum: 1,
                bptt_steps: 1,
                memory_channels: 0,
                amp: true,
                self_forcing_prob: 0.0,
                self_forcing_steps: 1,
                objective: OmniObjectiveConfig::sota_v2(),
                adaptive_task_balance: true,
                warmup_steps: 5,
                bench_steps: 8,
            },
        ]);
    }

    for case in &cases {
        let ds = if case.size == 64 { ds64.clone() } else { ds128.clone() };
        run_train_case(case, ds, dev);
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
