//! End-to-end CPU integration tests for the Wave-2 `folo omni` CLI additions:
//! - `folo omni rl-train` (pixel & latent models, `--resume`, `--objective`, validation errors)
//! - `folo omni plan --policy` (TD-MPC2 Policy-Guided MPC + prior range checks)
//! - `folo omni train` SOTA flags (`--sota`, `--best-metric joint-composite`, `--freeze-encoder-epochs`,
//!   `--encoder-lr-scale`, `--dynamics-lr-scale`, `--aux-vision`, `--vae` latent training & resume, `best_val_map50`)
//! - `folo omni detect --no-anticipate` (and conflict error with `--anticipate > 0`)

mod common;

use std::path::Path;

use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, EnvConfig, create_env, env_entity_classes, export_world_split_to_yolo};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig, WorldVae, WorldVaeConfig, WorldVaeMeta, save_world_vae};

use common::{cmd_err, cmd_json, cmd_ok, s, varr, write_rgb};

fn save_tiny_omni(path: &Path, env_name: &str, context_len: usize) {
    let env = create_env(
        env_name,
        EnvConfig { resolution: [32, 32], max_steps: 16, continuous: Some(false), ..EnvConfig::default() },
    )
    .expect("built-in env");
    let space: ActionSpace = env.action_space();
    let act_cfg = WorldActionConfig::from_action_space(&space).expect("action config");
    let classes: Vec<String> =
        env_entity_classes(env_name).expect("env classes").iter().map(|c| (*c).to_string()).collect();
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), context_len, act_cfg)
        .with_class_names(classes)
        .with_reward_done(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(19)).expect("construct tiny omni");
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).expect("omni meta");
    save_omni_weights(path, &model, &meta, None).expect("save tiny omni");
}

fn save_tiny_vae(path: &Path) -> WorldVaeConfig {
    let cfg = WorldVaeConfig {
        downsample: 4,
        latent_channels: 4,
        base_channels: 8,
        groups: 4,
        latent_scale: 1.0,
        ..WorldVaeConfig::default()
    };
    let vae = WorldVae::new(cfg.clone(), &mut Rng::seed(23)).expect("tiny WorldVae");
    let meta = WorldVaeMeta::new(cfg.clone()).expect("WorldVaeMeta");
    save_world_vae(path, &vae, &meta, None).expect("save tiny WorldVae");
    cfg
}

#[test]
fn omni_rl_train_and_policy_guided_plan() {
    let dir = TestDir::new("cli-omni-rl-plan");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 5 --size 32 --val-fraction 0.34 --seed 31",
    );
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2);

    // 1. Train an OmniActorCritic policy via `folo omni rl-train --json`.
    let policy_path = dir.join("policy.folo");
    let rl_done = cmd_ok(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&policy_path),
            "--objective",
            "neural-reward:1.0",
            "--objective",
            "approach:player:star:0.5",
        ],
        "--iterations 2 --batch-size 2 --horizon 2 --hidden-dim 32 --critics 2 --steps 1 --solver euler --no-amp --seed 7 --device cpu",
    );
    assert_eq!(rl_done["event"], "done");
    assert_eq!(rl_done["latent_space"], false);
    assert_eq!(rl_done["hidden_dim"], 32);
    assert_eq!(rl_done["critics"], 2);
    assert_eq!(rl_done["report"]["iterations_completed"], 2);
    assert!(rl_done["report"]["actor_steps"].as_u64().unwrap() >= 1);
    assert!(rl_done["report"]["critic_steps"].as_u64().unwrap() >= 1);
    assert!(policy_path.is_file());

    // 2. Resume the policy from `--resume` for 1 more iteration.
    let policy2 = dir.join("policy_resumed.folo");
    let res_done = cmd_ok(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--resume",
            s(&policy_path),
            "--output",
            s(&policy2),
        ],
        "--iterations 1 --batch-size 2 --horizon 2 --steps 1 --seed 8 --device cpu",
    );
    assert_eq!(res_done["event"], "done");
    assert_eq!(res_done["report"]["iterations_completed"], 1);
    assert!(policy2.is_file());

    // 3. Plan with TD-MPC2 Policy-Guided MPC (`--policy`) in both `cem` and `beam`.
    let plan_cem = cmd_ok(
        &[
            "omni",
            "plan",
            "--model",
            s(&model),
            "--policy",
            s(&policy_path),
            "--env",
            "arena",
            "--objective",
            "neural-reward:1.0",
            "--objective",
            "approach:player:star:0.5",
        ],
        "--strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --policy-prior-fraction 0.5 --policy-prior-weight 0.2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_eq!(plan_cem["event"], "done");
    assert_eq!(plan_cem["policy_guided"], true);
    assert_eq!(plan_cem["strategy"], "cem");
    assert_eq!(plan_cem["steps_executed"], 1);

    let plan_beam = cmd_ok(
        &["omni", "plan", "--model", s(&model), "--policy", s(&policy_path), "--env", "arena"],
        "--strategy beam --horizon 2 --beam-width 2 --policy-prior-weight 0.25 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_eq!(plan_beam["event"], "done");
    assert_eq!(plan_beam["policy_guided"], true);

    // 4. Fail-fast validation errors on `rl-train` and `plan --policy*`.
    let vae_path = dir.join("tiny_vae.folo");
    save_tiny_vae(&vae_path);
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--vae",
            s(&vae_path),
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("bad.folo")),
        ],
        "--iterations 1 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("bad2.folo")),
            "--objective",
            "survive:1.0",
        ],
        "--iterations 1 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["omni", "plan", "--model", s(&model), "--env", "arena"],
        "--policy-prior-fraction 1.5 --horizon 1 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["omni", "plan", "--model", s(&model), "--env", "arena"],
        "--policy-prior-weight -0.1 --horizon 1 --device cpu",
        2,
        "invalid_config",
    );
}

#[test]
fn omni_train_sota_best_metric_freeze_and_aux_vision() {
    let dir = TestDir::new("cli-omni-sota-aux");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 7 --size 32 --val-fraction 0.34 --seed 41",
    );
    let aux_yolo = dir.join("arena_yolo");
    let n_aux = export_world_split_to_yolo(&ds, "train", &aux_yolo, 2).expect("export yolo");
    assert!(n_aux > 0);

    // Train 1 epoch with `--sota`, `--best-metric joint-composite`, `--freeze-encoder-epochs 1`,
    // differential LR scales, `--aux-vision`, and in-loop validation so `best_val_map50` is reported.
    let run_dir = dir.join("run_sota");
    let (code, lines, stderr) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--aux-vision", s(&aux_yolo), "--output", s(&run_dir)],
        "--scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --sota --motion-flow-weight 1.5 --jepa-cosine-weight 0.4 --context-corrupt-prob 0.2 --freeze-encoder-epochs 1 --encoder-lr-scale 0.5 --dynamics-lr-scale 1.2 --best-metric joint-composite --aux-vision-every 1 --aux-vision-weight 0.5 --val-every 1 --seed 9",
    );
    assert_eq!(code, 0, "sota+aux train failed: {stderr}");
    let ep_ev = lines.iter().find(|v| v["event"] == "epoch").expect("epoch event");
    assert!(ep_ev["val_psnr_1step"].is_number(), "expected val_psnr_1step in {ep_ev}");
    assert!(ep_ev["val_map50"].is_number(), "expected val_map50 in {ep_ev}");
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["sota"], true);
    assert_eq!(done["freeze_encoder_epochs"], 1);
    assert_eq!(done["aux_vision_every"], 1);
    assert!(done["best_val_map50"].is_number(), "expected best_val_map50 in {done}");
    assert!(run_dir.join("weights").join("best.folo").is_file());
    assert!(run_dir.join("weights").join("last.folo").is_file());
}

#[test]
fn omni_train_and_rl_train_latent_with_vae() {
    let dir = TestDir::new("cli-omni-latent");
    let vae_path = dir.join("tiny_vae.folo");
    save_tiny_vae(&vae_path);

    // downsample=4 requires 32*4 = 128x128 pixel frames -> 32x32 latent operating grid.
    let ds = dir.join("arena_128");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 4 --size 128 --val-fraction 0.0 --seed 51",
    );

    let run_dir = dir.join("run_latent");
    let done = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--vae", s(&vae_path), "--output", s(&run_dir)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --size 128 --context 2 --no-ema --seed 5",
    );
    assert_eq!(done["event"], "done");
    assert_eq!(done["latent_space"], true);
    assert_eq!(done["latent_channels"], 4);
    assert_eq!(done["latent_downsample"], 4);
    let last_ckpt = run_dir.join("weights").join("last.folo");
    let best_weights = run_dir.join("weights").join("best.folo");
    assert!(last_ckpt.is_file());
    assert!(best_weights.is_file());

    // Resuming latent checkpoint without `--vae` must fail fast with `invalid_config`.
    cmd_err(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_dir), "--resume", s(&last_ckpt)],
        "--device cpu --steps 1",
        2,
        "invalid_config",
    );

    // Resuming latent checkpoint WITH `--vae` succeeds.
    let resumed = cmd_ok(
        &[
            "omni",
            "train",
            "--dataset",
            s(&ds),
            "--vae",
            s(&vae_path),
            "--output",
            s(&run_dir),
            "--resume",
            s(&last_ckpt),
        ],
        "--device cpu --steps 1",
    );
    assert_eq!(resumed["event"], "done");
    assert_eq!(resumed["latent_space"], true);
    assert_eq!(resumed["steps_completed"], 2);

    // Latent `rl-train` rejects missing `--vae`, and succeeds when `--vae` is supplied.
    let policy_path = dir.join("latent_policy.folo");
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&best_weights),
            "--dataset",
            s(&ds),
            "--output",
            s(&policy_path),
        ],
        "--iterations 1 --batch-size 1 --horizon 1 --device cpu",
        2,
        "invalid_config",
    );
    let rl_latent = cmd_ok(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&best_weights),
            "--vae",
            s(&vae_path),
            "--dataset",
            s(&ds),
            "--output",
            s(&policy_path),
        ],
        "--iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu",
    );
    assert_eq!(rl_latent["event"], "done");
    assert_eq!(rl_latent["latent_space"], true);
    assert!(policy_path.is_file());
}

#[test]
fn omni_detect_no_anticipate_and_conflict_error() {
    let dir = TestDir::new("cli-omni-no-anticipate");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2);

    let frames_dir = dir.join("frames");
    write_rgb(&frames_dir.join("0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&frames_dir.join("0001.png"), 32, 32, [35, 130, 210]);

    // `--no-anticipate` disables speculative next-frame anticipation cleanly.
    let (code, lines, stderr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--no-anticipate --conf 0.001 --device cpu",
    );
    assert_eq!(code, 0, "detect --no-anticipate failed: {stderr}");
    let frame_events: Vec<_> = lines.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(frame_events.len(), 2);
    for fe in &frame_events {
        assert!(
            varr(&fe["anticipated_detections"]).is_empty(),
            "expected empty anticipated_detections: {fe}"
        );
    }
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["emit_anticipated"], false);
    assert_eq!(done["anticipate_horizon"], 0);

    // Conflicting `--no-anticipate --anticipate 1` fails fast with exit 2 (`invalid_config`).
    cmd_err(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--no-anticipate --anticipate 1 --device cpu",
        2,
        "invalid_config",
    );
}
