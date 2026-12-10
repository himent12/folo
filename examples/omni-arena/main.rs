//! End-to-end 6-Axis Head-to-Head SOTA Benchmark Suite (`examples/omni-arena/`):
//!
//! Trains 3 matched `Nano` models on the EXACT SAME box-annotated synthetic world episodes
//! (`arena` and `breakout` @ 64x64):
//! 1. `FoloOmniModel` (`folo-omni-n`) via `OmniTrainer` (`Joint`)
//! 2. Standalone `FlowWorldModel` (`folo-world-n`) via `WorldTrainer`
//! 3. Standalone `FoloV2Model` (`folo2-n`) via `folo_vision::Trainer` on YOLO-exported frames
//!
//! Then evaluates ALL contestants apples-to-apples on the EXACT SAME held-out episodes using
//! `folo_bench::omni::evaluate_omni_entry` (Axes 1–5) plus closed-loop MPC rollouts (Axis 6).
//!
//! Run on GPU:
//! ```sh
//! cargo run --release -p folo-omni --example omni-arena -- --device gpu --env both --tensor-cores
//! ```

mod entries;
mod mpc_eval;
mod train_models;

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use folo_api::OmniEvalReport;
use folo_bench::omni::{OmniBenchConfig, evaluate_omni_entry};
use folo_core::Device;
use folo_data::world::{
    FrameCodec, PolicyKind, WorldSynthConfig, env_entity_classes, export_world_split_to_yolo,
    write_world_synth,
};
use folo_omni::OmniScale;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, PlannerConfig, SampleConfig};
use serde::Serialize;

use entries::{FoloOmniEntry, StandaloneVisionEntry, StandaloneWorldEntry, omni_objectives_for_env};
use mpc_eval::{ClosedLoopShowdown, run_closed_loop_showdown};
use train_models::{ShowdownTrainParams, train_all_three};

#[derive(Clone, Debug)]
struct CliArgs {
    device: String,
    envs: Vec<String>,
    scale: OmniScale,
    size: u32,
    train_episodes: usize,
    episode_steps: u32,
    test_episodes: usize,
    horizon: usize,
    mpc_episodes: usize,
    mpc_steps: u32,
    omni_epochs: u32,
    world_epochs: u32,
    vision_epochs: u32,
    rl_iters: Option<usize>,
    batch_size: usize,
    lr: f64,
    amp: bool,
    tensor_cores: bool,
    seed: u64,
    work_dir: Option<PathBuf>,
    json_out: Option<PathBuf>,
    keep_work_dir: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            device: "gpu".into(),
            envs: vec!["arena".into(), "breakout".into()],
            scale: OmniScale::Nano,
            size: 64,
            train_episodes: 200,
            episode_steps: 32,
            test_episodes: 24,
            horizon: 16,
            mpc_episodes: 16,
            mpc_steps: 48,
            omni_epochs: 12,
            world_epochs: 12,
            vision_epochs: 12,
            rl_iters: None,
            batch_size: 32,
            lr: 1.0e-3,
            amp: false,
            tensor_cores: false,
            seed: 42,
            work_dir: None,
            json_out: None,
            keep_work_dir: false,
        }
    }
}

fn parse_args() -> CliArgs {
    let mut cfg = CliArgs::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--device" if i + 1 < args.len() => {
                i += 1;
                cfg.device = args[i].to_ascii_lowercase();
            }
            "--gpu" => cfg.device = "gpu".into(),
            "--cpu" => cfg.device = "cpu".into(),
            "--env" if i + 1 < args.len() => {
                i += 1;
                cfg.envs = match args[i].to_ascii_lowercase().as_str() {
                    "both" => vec!["arena".into(), "breakout".into()],
                    other => vec![other.to_string()],
                };
            }
            "--scale" if i + 1 < args.len() => {
                i += 1;
                cfg.scale = OmniScale::parse(&args[i]).expect("valid omni scale");
            }
            "--size" if i + 1 < args.len() => {
                i += 1;
                cfg.size = args[i].parse().expect("valid size");
            }
            "--train-episodes" if i + 1 < args.len() => {
                i += 1;
                cfg.train_episodes = args[i].parse().expect("valid train-episodes");
            }
            "--episode-steps" if i + 1 < args.len() => {
                i += 1;
                cfg.episode_steps = args[i].parse().expect("valid episode-steps");
            }
            "--test-episodes" if i + 1 < args.len() => {
                i += 1;
                cfg.test_episodes = args[i].parse().expect("valid test-episodes");
            }
            "--horizon" if i + 1 < args.len() => {
                i += 1;
                cfg.horizon = args[i].parse().expect("valid horizon");
            }
            "--mpc-episodes" if i + 1 < args.len() => {
                i += 1;
                cfg.mpc_episodes = args[i].parse().expect("valid mpc-episodes");
            }
            "--mpc-steps" if i + 1 < args.len() => {
                i += 1;
                cfg.mpc_steps = args[i].parse().expect("valid mpc-steps");
            }
            "--epochs" if i + 1 < args.len() => {
                i += 1;
                let e: u32 = args[i].parse().expect("valid epochs");
                cfg.omni_epochs = e;
                cfg.world_epochs = e;
                cfg.vision_epochs = e;
            }
            "--omni-epochs" if i + 1 < args.len() => {
                i += 1;
                cfg.omni_epochs = args[i].parse().expect("valid omni-epochs");
            }
            "--world-epochs" if i + 1 < args.len() => {
                i += 1;
                cfg.world_epochs = args[i].parse().expect("valid world-epochs");
            }
            "--vision-epochs" if i + 1 < args.len() => {
                i += 1;
                cfg.vision_epochs = args[i].parse().expect("valid vision-epochs");
            }
            "--rl-iters" if i + 1 < args.len() => {
                i += 1;
                cfg.rl_iters = Some(args[i].parse().expect("valid rl-iters"));
            }
            "--batch-size" if i + 1 < args.len() => {
                i += 1;
                cfg.batch_size = args[i].parse().expect("valid batch-size");
            }
            "--lr" if i + 1 < args.len() => {
                i += 1;
                cfg.lr = args[i].parse().expect("valid lr");
            }
            "--amp" => cfg.amp = true,
            "--no-amp" => cfg.amp = false,
            "--tensor-cores" => cfg.tensor_cores = true,
            "--no-tensor-cores" => cfg.tensor_cores = false,
            "--seed" if i + 1 < args.len() => {
                i += 1;
                cfg.seed = args[i].parse().expect("valid seed");
            }
            "--work-dir" if i + 1 < args.len() => {
                i += 1;
                cfg.work_dir = Some(PathBuf::from(&args[i]));
            }
            "--json-out" if i + 1 < args.len() => {
                i += 1;
                cfg.json_out = Some(PathBuf::from(&args[i]));
            }
            "--keep-work-dir" => cfg.keep_work_dir = true,
            "--fast-smoke" => {
                cfg.scale = OmniScale::TinyTest;
                cfg.size = 64;
                cfg.train_episodes = 24;
                cfg.episode_steps = 16;
                cfg.test_episodes = 4;
                cfg.horizon = 8;
                cfg.mpc_episodes = 4;
                cfg.mpc_steps = 16;
                cfg.omni_epochs = 4;
                cfg.world_epochs = 4;
                cfg.vision_epochs = 4;
                cfg.rl_iters = Some(8);
                cfg.batch_size = 16;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                eprintln!(
                    "Usage: omni-arena [--device gpu|cpu] [--env arena|breakout|both] [--scale folo-omni-n] \
                     [--size 64] [--train-episodes N] [--episode-steps N] [--test-episodes N] [--horizon 16] \
                     [--mpc-episodes 16] [--mpc-steps 48] [--epochs N] [--rl-iters 200] [--batch-size 32] [--lr 1e-3] \
                     [--amp|--no-amp] [--tensor-cores|--no-tensor-cores] [--seed 42] [--json-out PATH] [--fast-smoke]"
                );
                std::process::exit(2);
            }
        }
        i += 1;
    }
    cfg
}

#[derive(Serialize)]
struct EnvShowdownReport {
    env_name: String,
    scale: String,
    resolution: [u32; 2],
    train_episodes: usize,
    test_episodes: usize,
    horizon: usize,
    omni_steps: u64,
    world_steps: u64,
    omni_train_s: f64,
    rl_train_s: f64,
    rl_iters: usize,
    world_train_s: f64,
    vision_train_s: f64,
    omni_fusion_on: OmniEvalReport,
    omni_fusion_off: OmniEvalReport,
    standalone_world: OmniEvalReport,
    standalone_vision: OmniEvalReport,
    closed_loop: ClosedLoopShowdown,
}

fn fmt_opt(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) => format!("{x:.prec$}"),
        None => "—".into(),
    }
}

fn print_env_summary(rep: &EnvShowdownReport) {
    println!(
        "\n============================================================================================"
    );
    println!(
        "  HEAD-TO-HEAD SHOWDOWN SUMMARY: {} ({} @ {}x{}, {} train eps, {} test eps, H={})",
        rep.env_name.to_uppercase(),
        rep.scale,
        rep.resolution[0],
        rep.resolution[1],
        rep.train_episodes,
        rep.test_episodes,
        rep.horizon
    );
    println!("============================================================================================");

    // Axis 1: Clean Detection
    println!("\n### Axis 1 — Clean Single-Frame Detection");
    println!("| Model | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | F1 | Latency (ms) |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (r, supports_det) in
        [(&rep.omni_fusion_on, true), (&rep.standalone_vision, true), (&rep.standalone_world, false)]
    {
        if supports_det {
            println!(
                "| {:<24} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.2} |",
                r.entry_name,
                r.detection.map50,
                r.detection.map50_95,
                r.detection.precision,
                r.detection.recall,
                r.detection.f1,
                r.speed.detect_ms
            );
        } else {
            println!("| {:<24} | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |", r.entry_name);
        }
    }

    // Axis 2: Temporal Stress & Occlusion Recovery
    println!("\n### Axis 2 — Temporal Stress & Occlusion Recovery (Severity 3)");
    println!("| Model | Condition | Stateless mAP@0.50 | Temporal mAP@0.50 | Recovery Delta |");
    println!("|---|---|---:|---:|---:|");
    for r in [&rep.omni_fusion_on, &rep.omni_fusion_off, &rep.standalone_vision] {
        for s in &r.stress_detection {
            println!(
                "| {:<24} | {:<10} | {} | {:.4} | {} |",
                r.entry_name,
                s.condition,
                fmt_opt(s.stateless_map50, 4),
                s.temporal_map50,
                s.recovery_delta_map50.map_or_else(|| "—".into(), |d| format!("{d:+.4}"))
            );
        }
    }

    // Axis 3: Anticipatory Future Detection
    println!("\n### Axis 3 — Anticipatory Future Detection (FuturePyramid, Zero Pixel Re-encode)");
    println!("| Model | h=1 mAP@0.50 | h=2 mAP@0.50 | h=4 mAP@0.50 | h=8 mAP@0.50 | h=16 mAP@0.50 |");
    println!("|---|---:|---:|---:|---:|---:|");
    for (r, supports_forecast) in
        [(&rep.omni_fusion_on, true), (&rep.standalone_vision, false), (&rep.standalone_world, false)]
    {
        if !supports_forecast {
            println!("| {:<24} | — (n/a) | — (n/a) | — (n/a) | — (n/a) | — (n/a) |", r.entry_name);
            continue;
        }
        let map_at = |h: u32| -> String {
            r.forecast
                .iter()
                .find(|f| f.horizon == h)
                .map_or_else(|| "—".into(), |f| format!("{:.4}", f.map50))
        };
        println!(
            "| {:<24} | {} | {} | {} | {} | {} |",
            r.entry_name,
            map_at(1),
            map_at(2),
            map_at(4),
            map_at(8),
            map_at(16)
        );
    }

    // Axis 4 & 5: World Rollout Fidelity, Entity Persistence & Counterfactual ACS
    println!("\n### Axes 4 & 5 — World Rollout Fidelity, Entity Persistence, Counterfactual ACS & Speed");
    println!(
        "| Model | PSNR@1 | PSNR@1..H (mean) | SSIM@1 | SSIM@1..H (mean) | ΔCL-PSNR | Ent-F1 | CentErr | Rew-MAE | Done-F1 | Pix-ACS | Obj-ACS | FPS |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (r, supports_obj_acs) in [(&rep.omni_fusion_on, true), (&rep.standalone_world, false)] {
        let w = &r.world;
        let obj_acs = if supports_obj_acs { fmt_opt(w.object_acs_accuracy, 3) } else { "— (n/a)".into() };
        println!(
            "| {:<24} | {} | {} | {:.4} | {:.4} | {} | {} | {} | {} | {} | {} | {} | {:.1} |",
            r.entry_name,
            fmt_opt(w.psnr_1, 2),
            fmt_opt(w.psnr_mean, 2),
            w.ssim_1,
            w.ssim_mean,
            w.copy_last_delta_psnr.map_or_else(|| "—".into(), |d| format!("{d:+.2}")),
            fmt_opt(w.entity_f1, 4),
            fmt_opt(w.entity_centroid_err, 4),
            fmt_opt(w.reward_mae, 4),
            fmt_opt(w.done_f1, 4),
            fmt_opt(w.acs_accuracy, 3),
            obj_acs,
            r.speed.rollout_fps
        );
    }

    // Axis 6: Closed-Loop Control (Imagination RL Actor, Policy-Guided MPC, Object-Aware MPC, World MPC, Random)
    println!(
        "\n### Axis 6 — Closed-Loop RL & MPC Control ({} episodes, RL trained {} iters in {:.1}s)",
        rep.closed_loop.omni_mpc.episodes, rep.rl_iters, rep.rl_train_s
    );
    println!("| Policy | Mean Return | Mean Survival Steps | Plan Latency (ms) | Plan Hz |");
    println!("|---|---:|---:|---:|---:|");
    for m in [
        &rep.closed_loop.omni_rl_actor,
        &rep.closed_loop.omni_policy_mpc,
        &rep.closed_loop.omni_mpc,
        &rep.closed_loop.world_mpc,
        &rep.closed_loop.random,
    ] {
        println!(
            "| {:<26} | {:+.3} | {:.2} | {:.2} | {:.1} |",
            m.policy_name, m.mean_return, m.mean_survival_steps, m.plan_ms_mean, m.plan_hz
        );
    }
}

fn run_for_env(args: &CliArgs, env_name: &str, device: Device, scratch_root: &Path) -> EnvShowdownReport {
    let t_env = Instant::now();
    let classes: Vec<String> =
        env_entity_classes(env_name).expect("supported env").iter().map(|s| (*s).to_string()).collect();
    let context_len = 4usize;

    let env_root = create_unique_dir(scratch_root, &format!("omni_arena_{env_name}"));
    let world_dir = env_root.join("world_ds");
    let yolo_dir = env_root.join("yolo_ds");

    // 1. Synthesize deterministic box-annotated world dataset + export exact same frames to YOLO.
    let val_episodes = (args.train_episodes / 10).max(10);
    let synth_episodes = args.train_episodes + val_episodes;
    let val_fraction = (val_episodes as f64 / synth_episodes as f64) as f32;
    println!(
        "\n[Data] Synthesizing {env_name} {}x{} ({} train + {val_episodes} val = {synth_episodes} episodes, {} steps, include_boxes=true)...",
        args.size, args.size, args.train_episodes, args.episode_steps
    );
    let synth_cfg = WorldSynthConfig {
        environment: env_name.into(),
        episodes: synth_episodes,
        val_fraction,
        resolution: [args.size, args.size],
        fps: 15.0,
        max_steps: args.episode_steps,
        continuous: Some(false),
        policy: PolicyKind::Mixed { expert_prob: 0.45, sticky_prob: 0.25, edge_probe_prob: 0.15 },
        codec: FrameCodec::RawRgb24,
        seed: args.seed ^ 0x0A11_DA7A,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    let written = write_world_synth(&synth_cfg, &world_dir).expect("write_world_synth");
    println!(
        "   wrote train={} eps ({} frames), val={} eps ({} frames)",
        written.episodes[0], written.frames[0], written.episodes[1], written.frames[1]
    );

    let n_train_yolo = export_world_split_to_yolo(&world_dir, "train", &yolo_dir, 1).expect("export train");
    let n_val_yolo = export_world_split_to_yolo(&world_dir, "val", &yolo_dir, 1).expect("export val");
    println!("   exported exact YOLO frames: train={n_train_yolo}, val={n_val_yolo}");

    // 2. Train all 3 matched Nano models + SOTA GeoSpatial/SimNorm/Q-Critic OmniActorCritic on the EXACT SAME training data.
    let rl_iters = args.rl_iters.unwrap_or(if device.is_cpu() { 8 } else { 200 });
    let train_params = ShowdownTrainParams {
        env_name: env_name.into(),
        scale: args.scale,
        size: args.size,
        context_len,
        omni_epochs: args.omni_epochs,
        world_epochs: args.world_epochs,
        vision_epochs: args.vision_epochs,
        rl_iters,
        batch_size: args.batch_size,
        lr: args.lr,
        amp: args.amp,
        seed: args.seed,
        device,
        device_str: if device.is_cpu() { "cpu".into() } else { "gpu:0".into() },
    };
    let trained = train_all_three(&train_params, &world_dir, &yolo_dir, &classes);

    // 3. Evaluate ALL 4 entries on the EXACT SAME held-out 6-axis benchmark split!
    let eval_sample = SampleConfig::new(OdeSolver::Euler, 3).with_deterministic_init(true);
    let eval_nms = NmsConfig { conf: 0.001, iou: 0.65, ..NmsConfig::default() };
    let bench_cfg = OmniBenchConfig {
        env_name: env_name.into(),
        resolution: [args.size, args.size],
        episodes: args.test_episodes,
        context_len,
        horizon: args.horizon,
        forecast_horizons: vec![1, 2, 4, 8, 16],
        stress_conditions: vec![("occlusion".into(), 3), ("noise".into(), 3), ("low_light".into(), 3)],
        counterfactual_pairs: 16,
        policy: PolicyKind::Mixed { expert_prob: 0.45, sticky_prob: 0.25, edge_probe_prob: 0.15 },
        seed: args.seed ^ 0xE7A1_7E57,
        eval_mpc_episodes: 0, // Axis 6 runs full closed-loop comparison with survival steps & random below!
        continuous: false,
    };

    println!(
        "\n[Eval 1/4] Evaluating FoloOmniModel (Fusion ON) on {} test episodes (H={})...",
        args.test_episodes, args.horizon
    );
    let mut entry_omni_on = FoloOmniEntry::new(
        format!("{} (fusion=ON)", args.scale),
        &trained.omni,
        eval_sample,
        eval_nms.clone(),
        true,
        None,
        args.seed,
    )
    .expect("FoloOmniEntry ON");
    let omni_fusion_on = evaluate_omni_entry(&bench_cfg, &mut entry_omni_on).expect("eval omni ON");

    println!("[Eval 2/4] Evaluating FoloOmniModel (Fusion OFF ablation)...");
    let mut entry_omni_off = FoloOmniEntry::new(
        format!("{} (fusion=OFF)", args.scale),
        &trained.omni,
        eval_sample,
        eval_nms,
        false,
        None,
        args.seed,
    )
    .expect("FoloOmniEntry OFF");
    let omni_fusion_off = evaluate_omni_entry(&bench_cfg, &mut entry_omni_off).expect("eval omni OFF");

    println!("[Eval 3/4] Evaluating Standalone FlowWorldModel...");
    let mut entry_world = StandaloneWorldEntry::new(
        format!("{} (world)", args.scale.to_world_scale()),
        &trained.world,
        eval_sample,
        None,
        args.seed,
    )
    .expect("StandaloneWorldEntry");
    let standalone_world = evaluate_omni_entry(&bench_cfg, &mut entry_world).expect("eval world");

    println!("[Eval 4/4] Evaluating Standalone FoloV2Model ({})...", trained.v2_arch);
    let mut entry_vision =
        StandaloneVisionEntry::new(format!("{} (vision)", trained.v2_arch), trained.vision);
    let standalone_vision = evaluate_omni_entry(&bench_cfg, &mut entry_vision).expect("eval vision");

    // 4. Axis 6 — Closed-loop RL & MPC showdown (RL Actor vs Policy-Guided MPC vs Object-Aware MPC vs World MPC vs Random)
    println!(
        "\n[Axis 6] Closed-Loop RL & MPC Showdown on {env_name} ({} episodes x {} steps)...",
        args.mpc_episodes, args.mpc_steps
    );
    let mpc_sample = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let mpc_planner_cfg = match env_name {
        "breakout" => PlannerConfig::beam_search(6, 5)
            .with_discount(0.95)
            .with_terminal_penalty(2.0)
            .with_seed(args.seed),
        _ => PlannerConfig::cem(6, 24, 6, 2)
            .with_discount(0.95)
            .with_terminal_penalty(1.0)
            .with_seed(args.seed),
    };
    let _ = omni_objectives_for_env(env_name); // validate env objectives
    let closed_loop = run_closed_loop_showdown(
        env_name,
        args.size,
        context_len,
        args.mpc_episodes,
        args.mpc_steps,
        args.seed ^ 0xA6A6_1009,
        mpc_sample,
        &mpc_planner_cfg,
        &trained.omni,
        trained.actor_critic,
        &trained.world,
    );

    if !args.keep_work_dir {
        let _ = std::fs::remove_dir_all(&env_root);
    }

    let report = EnvShowdownReport {
        env_name: env_name.into(),
        scale: args.scale.as_str().into(),
        resolution: [args.size, args.size],
        train_episodes: written.episodes[0],
        test_episodes: args.test_episodes,
        horizon: args.horizon,
        omni_steps: trained.omni_steps,
        world_steps: trained.world_steps,
        omni_train_s: trained.omni_train_s,
        rl_train_s: trained.rl_train_s,
        rl_iters: trained.rl_iters,
        world_train_s: trained.world_train_s,
        vision_train_s: trained.vision_train_s,
        omni_fusion_on,
        omni_fusion_off,
        standalone_world,
        standalone_vision,
        closed_loop,
    };
    print_env_summary(&report);
    println!("\n[{env_name} total elapsed: {:.1}s]", t_env.elapsed().as_secs_f64());
    report
}

fn create_unique_dir(parent: &Path, prefix: &str) -> PathBuf {
    std::fs::create_dir_all(parent).expect("create parent scratch dir");
    let pid = std::process::id();
    let unix_ms = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
    for attempt in 0u32..10_000 {
        let name = if attempt == 0 {
            format!("{prefix}_{pid}_{unix_ms}")
        } else {
            format!("{prefix}_{pid}_{unix_ms}_{attempt}")
        };
        let candidate = parent.join(name);
        match std::fs::create_dir(&candidate) {
            Ok(()) => return candidate,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("failed to create work dir {}: {e}", candidate.display()),
        }
    }
    panic!("failed to allocate unique work dir under {}", parent.display());
}

fn resolve_scratch_dir(explicit: Option<&PathBuf>) -> (PathBuf, bool) {
    if let Some(p) = explicit {
        std::fs::create_dir_all(p).expect("create explicit work dir");
        return (p.clone(), false);
    }
    let base = if let Ok(tmp) = std::env::var("FOLO_TEST_TMP")
        && !tmp.trim().is_empty()
    {
        PathBuf::from(tmp)
    } else {
        std::env::temp_dir()
    };
    (create_unique_dir(&base, "folo-omni-arena"), true)
}

fn main() {
    let args = parse_args();
    let device = if args.device == "cpu" {
        Device::Cpu
    } else {
        if args.tensor_cores || args.amp {
            let ok = folo_gpu::request_tensor_cores();
            println!("Requested tensor cores (coop_f16): accepted={ok}");
        }
        let ctx = folo_gpu::GpuContext::shared().expect("GPU context required for --device gpu");
        let sum = ctx.summary();
        println!(
            "GPU Adapter: {} ({}, shader_f16={}, tensor_cores={})",
            sum.name,
            sum.backend,
            ctx.caps().shader_f16,
            ctx.tensor_cores()
        );
        folo_gpu::init().expect("init GPU")
    };

    let (scratch, owns_scratch_root) = resolve_scratch_dir(args.work_dir.as_ref());

    let mut reports = Vec::with_capacity(args.envs.len());
    for env_name in &args.envs {
        reports.push(run_for_env(&args, env_name, device, &scratch));
    }

    if let Some(ref out_path) = args.json_out {
        if let Some(parent) = out_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let json = serde_json::to_string_pretty(&reports).expect("serialize reports");
        std::fs::write(out_path, json).expect("write json_out");
        println!("\nSaved full JSON report to {}", out_path.display());
    }

    if !args.keep_work_dir && owns_scratch_root {
        let _ = std::fs::remove_dir_all(&scratch);
    }
}
