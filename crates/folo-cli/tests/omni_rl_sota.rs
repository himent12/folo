//! End-to-end CPU integration tests for the Wave-2 `folo omni` CLI additions:
//! - `folo omni rl-train` (pixel & latent models, `--resume`, `--objective`, validation errors)
//! - `folo omni plan --policy` (TD-MPC2 Policy-Guided MPC + prior range checks)
//! - `folo omni train` SOTA flags (`--sota`, `--best-metric joint-composite`, `--freeze-encoder-epochs`,
//!   `--encoder-lr-scale`, `--dynamics-lr-scale`, `--aux-vision`, `--vae` latent training & resume, `best_val_map50`)
//! - `folo omni detect --no-anticipate` (and conflict error with `--anticipate > 0`)

mod common;

use std::path::Path;

use folo_core::rng::Rng;
use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{ActionSpace, EnvConfig, create_env, env_entity_classes, export_world_split_to_yolo};
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniScale, OmniWeightsMeta,
    save_omni_actor_critic, save_omni_weights,
};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig, WorldVae, WorldVaeConfig, WorldVaeMeta, save_world_vae};

use common::{cmd_err, cmd_json, cmd_ok, s, varr, write_rgb};

fn save_tiny_omni_with_options(
    path: &Path,
    env_name: &str,
    context_len: usize,
    continuous: bool,
    save_action_space: bool,
) -> (OmniModelConfig, ActionSpace) {
    let env = create_env(
        env_name,
        EnvConfig {
            resolution: [32, 32],
            max_steps: 16,
            continuous: Some(continuous),
            ..EnvConfig::default()
        },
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
    let meta =
        OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 1, save_action_space.then(|| space.clone()))
            .expect("omni meta");
    save_omni_weights(path, &model, &meta, None).expect("save tiny omni");
    (cfg, space)
}

fn save_tiny_omni(path: &Path, env_name: &str, context_len: usize) {
    let _ = save_tiny_omni_with_options(path, env_name, context_len, false, true);
}

fn save_tiny_policy(path: &Path, mcfg: &OmniModelConfig, space: &ActionSpace, seed: u64) {
    let ac_cfg = OmniActorCriticConfig::for_model(mcfg).with_hidden_dim(16).with_num_critics(1);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(seed)).expect("construct tiny policy");
    save_omni_actor_critic(path, &ac, space, None).expect("save tiny policy");
}

fn save_tiny_vae_with(path: &Path, seed: u64, latent_scale: f32) -> WorldVaeConfig {
    let cfg = WorldVaeConfig {
        downsample: 4,
        latent_channels: 4,
        base_channels: 8,
        groups: 4,
        latent_scale,
        ..WorldVaeConfig::default()
    };
    let vae = WorldVae::new(cfg.clone(), &mut Rng::seed(seed)).expect("tiny WorldVae");
    let meta = WorldVaeMeta::new(cfg.clone()).expect("WorldVaeMeta");
    save_world_vae(path, &vae, &meta, None).expect("save tiny WorldVae");
    cfg
}

fn save_tiny_vae(path: &Path) -> WorldVaeConfig {
    save_tiny_vae_with(path, 23, 1.0)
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
    // Use a sub-1e-9-ULP scale so exact `f32::to_string()` round-tripping on `best.folo` and
    // exported weights is exercised directly.
    let vae_scale = 0.0012345678_f32;
    save_tiny_vae_with(&vae_path, 23, vae_scale);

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

    // Latent inference weights (`best.folo`), checkpoints (`last.folo`), and `omni export` outputs
    // all carry `folo.omni.vae_fingerprint` + exact `vae_latent_scale`: mismatched WorldVae
    // weights (identical config, different seed) or mismatched latent_scale must fail fast without
    // creating output directories, while the matching WorldVae succeeds.
    let exported_f16 = dir.join("latent_best_f16.folo");
    cmd_ok(&["omni", "export", "--model", s(&best_weights), "--output", s(&exported_f16)], "--dtype f16");
    let wrong_vae_weights = dir.join("wrong_vae_weights.folo");
    save_tiny_vae_with(&wrong_vae_weights, 99, vae_scale);
    let wrong_vae_scale = dir.join("wrong_vae_scale.folo");
    save_tiny_vae_with(&wrong_vae_scale, 23, 0.5);
    let stray_parent = dir.join("should_not_exist_latent");
    for (label, target_weights) in
        [("best.folo", &best_weights), ("last.folo", &last_ckpt), ("exported_f16", &exported_f16)]
    {
        cmd_err(
            &[
                "omni",
                "rl-train",
                "--weights",
                s(target_weights),
                "--vae",
                s(&wrong_vae_weights),
                "--dataset",
                s(&ds),
                "--output",
                s(&stray_parent.join("policy.folo")),
            ],
            "--iterations 1 --batch-size 1 --horizon 1 --device cpu",
            2,
            "invalid_config",
        );
        assert!(
            !stray_parent.exists(),
            "{label}: preflight VAE fingerprint mismatch must not create output parent dir"
        );
        cmd_err(
            &[
                "omni",
                "rl-train",
                "--weights",
                s(target_weights),
                "--vae",
                s(&wrong_vae_scale),
                "--dataset",
                s(&ds),
                "--output",
                s(&stray_parent.join("policy.folo")),
            ],
            "--iterations 1 --batch-size 1 --horizon 1 --device cpu",
            2,
            "invalid_config",
        );
        assert!(
            !stray_parent.exists(),
            "{label}: preflight VAE scale mismatch must not create output parent dir"
        );
    }

    let policy_from_ckpt = dir.join("latent_policy_ckpt.folo");
    let rl_ckpt = cmd_ok(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&last_ckpt),
            "--vae",
            s(&vae_path),
            "--dataset",
            s(&ds),
            "--output",
            s(&policy_from_ckpt),
        ],
        "--iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu",
    );
    assert_eq!(rl_ckpt["event"], "done");
    assert_eq!(rl_ckpt["latent_space"], true);
    assert!(policy_from_ckpt.is_file());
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

#[test]
fn omni_rl_train_path_alias_empty_flags_survive_zero_and_deferred_output_dir() {
    let dir = TestDir::new("cli-omni-rl-guards");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 61",
    );
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2);
    let vae = dir.join("tiny_vae.folo");
    save_tiny_vae(&vae);

    // 1. Overwriting `--weights` or `--vae` via canonical / parent-dir aliases (and case variants
    //    on Windows) must be rejected upfront with exit 2 (`usage`).
    let weights_alias = dir.join("nested").join("..").join("tiny_omni.folo");
    cmd_err(
        &["omni", "rl-train", "--weights", s(&model), "--dataset", s(&ds), "--output", s(&weights_alias)],
        "--iterations 1 --device cpu",
        2,
        "usage",
    );
    let vae_alias = dir.join("nested").join("..").join("tiny_vae.folo");
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--vae",
            s(&vae),
            "--dataset",
            s(&ds),
            "--output",
            s(&vae_alias),
        ],
        "--iterations 1 --device cpu",
        2,
        "usage",
    );
    #[cfg(windows)]
    {
        cmd_err(
            &[
                "omni",
                "rl-train",
                "--weights",
                s(&model),
                "--dataset",
                s(&ds),
                "--output",
                s(&dir.join("TINY_OMNI.FOLO")),
            ],
            "--iterations 1 --device cpu",
            2,
            "usage",
        );
        cmd_err(
            &[
                "omni",
                "rl-train",
                "--weights",
                s(&model),
                "--vae",
                s(&vae),
                "--dataset",
                s(&ds),
                "--output",
                s(&dir.join("TINY_VAE.FOLO")),
            ],
            "--iterations 1 --device cpu",
            2,
            "usage",
        );
    }

    // 1b. `--output` aliasing `--dataset` (explicit `world.yaml` or directory's `world.yaml`)
    //     must fail upfront with exit 2 (`usage`) and leave the dataset manifest intact.
    let world_yaml = ds.join("world.yaml");
    let yaml_before = std::fs::read(&world_yaml).expect("read world.yaml");
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&world_yaml),
            "--output",
            s(&world_yaml),
        ],
        "--iterations 1 --device cpu",
        2,
        "usage",
    );
    cmd_err(
        &["omni", "rl-train", "--weights", s(&model), "--dataset", s(&ds), "--output", s(&world_yaml)],
        "--iterations 1 --device cpu",
        2,
        "usage",
    );
    assert_eq!(std::fs::read(&world_yaml).expect("re-read world.yaml"), yaml_before);

    // 2. Empty `--vae ""` and `--resume ""` fail upfront with exit 2 (`usage`).
    let out_policy = dir.join("out.folo");
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--vae",
            "",
            "--dataset",
            s(&ds),
            "--output",
            s(&out_policy),
        ],
        "--iterations 1 --device cpu",
        2,
        "usage",
    );
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--resume",
            "",
            "--dataset",
            s(&ds),
            "--output",
            s(&out_policy),
        ],
        "--iterations 1 --device cpu",
        2,
        "usage",
    );

    // 3. `--objective survive:0.0` alongside a valid objective must still be rejected cleanly,
    //    and preflight errors must never create stray parent directories for `--output`.
    let stray_dir = dir.join("never_created_rl_out");
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&stray_dir.join("policy.folo")),
            "--objective",
            "neural-reward:1.0",
            "--objective",
            "survive:0.0",
        ],
        "--iterations 1 --device cpu",
        2,
        "invalid_config",
    );
    assert!(!stray_dir.exists(), "survive:0.0 rejection must not create output parent dir");
}

#[test]
fn omni_policy_action_space_validation_and_legacy_image_adoption() {
    let dir = TestDir::new("cli-omni-policy-space");

    // --- Discrete swapped action names ---
    let disc_ds = dir.join("arena_disc");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&disc_ds)],
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 71",
    );
    let disc_model = dir.join("disc_model.folo");
    let (disc_cfg, disc_space) = save_tiny_omni_with_options(&disc_model, "arena", 2, false, true);
    let ActionSpace::Discrete { mut names } = disc_space.clone() else {
        panic!("expected discrete arena action space");
    };
    names.swap(0, 1);
    let swapped_space = ActionSpace::Discrete { names };
    let swapped_policy = dir.join("swapped_disc_policy.folo");
    save_tiny_policy(&swapped_policy, &disc_cfg, &swapped_space, 72);

    // Reject swapped discrete names in `rl-train --resume`.
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&disc_model),
            "--dataset",
            s(&disc_ds),
            "--resume",
            s(&swapped_policy),
            "--output",
            s(&dir.join("disc_resumed.folo")),
        ],
        "--iterations 1 --batch-size 1 --horizon 1 --steps 1 --device cpu",
        2,
        "invalid_config",
    );
    // Reject swapped discrete names in `plan --policy --env`.
    cmd_err(
        &["omni", "plan", "--model", s(&disc_model), "--policy", s(&swapped_policy), "--env", "arena"],
        "--horizon 1 --steps 1 --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );
    // Reject swapped discrete names in `plan --policy --image` when model has saved `action_space`.
    let seed_img = dir.join("seed.png");
    write_rgb(&seed_img, 32, 32, [40, 90, 160]);
    cmd_err(
        &["omni", "plan", "--model", s(&disc_model), "--policy", s(&swapped_policy), "--image", s(&seed_img)],
        "--horizon 1 --steps 1 --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );

    // Legacy weights without saved `action_space`: `plan --policy --image` adopts the policy's
    // validated `action_space` instead of fabricating `action_0` defaults.
    let legacy_model = dir.join("legacy_disc_model.folo");
    let (legacy_cfg, legacy_space) = save_tiny_omni_with_options(&legacy_model, "arena", 2, false, false);
    let ActionSpace::Discrete { names: legacy_names } = legacy_space else {
        panic!("expected discrete legacy arena action space");
    };
    let custom_names: Vec<String> = (0..legacy_names.len()).map(|i| format!("custom_move_{i}")).collect();
    let custom_space = ActionSpace::Discrete { names: custom_names.clone() };
    let custom_policy = dir.join("custom_legacy_policy.folo");
    save_tiny_policy(&custom_policy, &legacy_cfg, &custom_space, 73);
    let plan_legacy = cmd_ok(
        &[
            "omni",
            "plan",
            "--model",
            s(&legacy_model),
            "--policy",
            s(&custom_policy),
            "--image",
            s(&seed_img),
        ],
        "--strategy beam --horizon 1 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_eq!(plan_legacy["event"], "done");
    assert_eq!(plan_legacy["policy_guided"], true);
    let best_desc = plan_legacy["best_action_desc"].as_str().expect("best_action_desc");
    assert!(
        custom_names.iter().any(|n| n == best_desc),
        "expected adopted policy action name in {custom_names:?}, got {best_desc:?}"
    );

    // --- Continuous mismatched bounds ---
    let cont_ds = dir.join("arena_cont");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&cont_ds)],
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --continuous --seed 74",
    );
    let cont_model = dir.join("cont_model.folo");
    let (cont_cfg, cont_space) = save_tiny_omni_with_options(&cont_model, "arena", 2, true, true);
    let ActionSpace::Continuous { dim, names: cnames, low, high } = cont_space else {
        panic!("expected continuous arena action space");
    };
    let wider_space = ActionSpace::Continuous {
        dim,
        names: cnames,
        low: low.iter().map(|v| v * 2.0).collect(),
        high: high.iter().map(|v| v * 2.0).collect(),
    };
    let wider_policy = dir.join("wider_cont_policy.folo");
    save_tiny_policy(&wider_policy, &cont_cfg, &wider_space, 75);

    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&cont_model),
            "--dataset",
            s(&cont_ds),
            "--resume",
            s(&wider_policy),
            "--output",
            s(&dir.join("cont_resumed.folo")),
        ],
        "--iterations 1 --batch-size 1 --horizon 1 --steps 1 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["omni", "plan", "--model", s(&cont_model), "--policy", s(&wider_policy), "--env", "arena"],
        "--strategy cem --horizon 1 --samples 2 --iterations 1 --elites 1 --steps 1 --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );
    // Incompatible continuous policy against discrete legacy model also fails fast.
    cmd_err(
        &["omni", "plan", "--model", s(&legacy_model), "--policy", s(&wider_policy), "--image", s(&seed_img)],
        "--horizon 1 --steps 1 --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );
}

#[test]
fn omni_train_world_self_supervised_aux_vision_and_bidirectional_resume() {
    let dir = TestDir::new("cli-omni-aux-resume");

    // 1. Create an unboxed world dataset (`folo world synth`, no `*_boxes.json`) and a multi-class
    //    synthetic YOLO dataset whose classes differ from `arena`'s 3 entity classes.
    let unboxed_ds = dir.join("world_unboxed");
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&unboxed_ds)],
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 81",
    );
    let yolo_ds = dir.join("custom_yolo");
    write_yolo(
        &SyntheticConfig { images: 4, imgsz: 32, seed: 82, ..Default::default() },
        &yolo_ds,
        ImageFormat::Png,
    )
    .expect("write custom multi-class yolo");
    let expected_classes = folo_data::open(&yolo_ds).expect("open custom yolo").classes;
    assert_ne!(expected_classes.len(), 3, "custom YOLO classes must differ from arena's 3 classes");

    // `world-self-supervised` + `--aux-vision` must derive (num_classes, class_names) from
    // `--aux-vision` so multi-class custom YOLO co-training succeeds cleanly.
    let run_aux = dir.join("run_wss_aux");
    let done_aux = cmd_ok(
        &["omni", "train", "--dataset", s(&unboxed_ds), "--aux-vision", s(&yolo_ds), "--output", s(&run_aux)],
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --sota --aux-vision-every 1 --aux-vision-weight 0.5 --seed 83",
    );
    assert_eq!(done_aux["event"], "done");
    assert_eq!(done_aux["mode"], "world_self_supervised");
    assert_eq!(done_aux["sota"], true);
    assert_eq!(done_aux["num_classes"], expected_classes.len());
    let got_classes: Vec<&str> = varr(&done_aux["class_names"]).iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(got_classes, expected_classes.iter().map(String::as_str).collect::<Vec<_>>());
    let aux_ckpt = run_aux.join("weights").join("last.folo");
    assert!(aux_ckpt.is_file());

    // 2. Omitting `--aux-vision` when resuming a co-trained checkpoint must fail fast BEFORE
    //    claiming `--output` (leaving the fresh `--output` directory completely absent/clean).
    let clean_out = dir.join("never_claimed_out");
    cmd_err(
        &["omni", "train", "--dataset", s(&unboxed_ds), "--resume", s(&aux_ckpt), "--output", s(&clean_out)],
        "--device cpu --steps 1",
        2,
        "invalid_config",
    );
    assert!(!clean_out.exists(), "omitting --aux-vision on resume must fail before claiming --output");

    // 3. Re-passing `--aux-vision` on resume succeeds AND preserves `"sota": true` even when
    //    `--sota` is not re-specified on the resume command line.
    let resumed_aux = cmd_ok(
        &[
            "omni",
            "train",
            "--dataset",
            s(&unboxed_ds),
            "--aux-vision",
            s(&yolo_ds),
            "--resume",
            s(&aux_ckpt),
            "--output",
            s(&run_aux),
        ],
        "--device cpu --steps 1",
    );
    assert_eq!(resumed_aux["event"], "done");
    assert_eq!(resumed_aux["steps_completed"], 2);
    assert_eq!(resumed_aux["sota"], true);

    // 4. Adding `--aux-vision` when resuming a checkpoint trained WITHOUT `--aux-vision` must fail
    //    fast before claiming `--output`.
    let run_plain = dir.join("run_wss_plain");
    let done_plain = cmd_ok(
        &["omni", "train", "--dataset", s(&unboxed_ds), "--output", s(&run_plain)],
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 84",
    );
    assert_eq!(done_plain["event"], "done");
    assert_eq!(done_plain["sota"], false);
    let plain_ckpt = run_plain.join("weights").join("last.folo");
    let clean_out2 = dir.join("never_claimed_out_2");
    cmd_err(
        &[
            "omni",
            "train",
            "--dataset",
            s(&unboxed_ds),
            "--aux-vision",
            s(&yolo_ds),
            "--resume",
            s(&plain_ckpt),
            "--output",
            s(&clean_out2),
        ],
        "--device cpu --steps 1",
        2,
        "invalid_config",
    );
    assert!(
        !clean_out2.exists(),
        "adding --aux-vision to non-aux checkpoint must fail before claiming --output"
    );

    // 5. In `world-self-supervised` mode, `--aux-vision` also takes precedence over an unused
    //    world box sidecar (`folo omni synth` has `train_boxes.json` with 3 arena classes) so
    //    co-training with a custom YOLO dataset of different classes succeeds cleanly.
    let boxed_ds = dir.join("world_boxed");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&boxed_ds)],
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 85",
    );
    let run_boxed_aux = dir.join("run_wss_boxed_aux");
    let done_boxed_aux = cmd_ok(
        &[
            "omni",
            "train",
            "--dataset",
            s(&boxed_ds),
            "--aux-vision",
            s(&yolo_ds),
            "--output",
            s(&run_boxed_aux),
        ],
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --aux-vision-every 1 --seed 86",
    );
    assert_eq!(done_boxed_aux["event"], "done");
    assert_eq!(done_boxed_aux["mode"], "world_self_supervised");
    assert_eq!(done_boxed_aux["num_classes"], expected_classes.len());
    let got_boxed_classes: Vec<&str> =
        varr(&done_boxed_aux["class_names"]).iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(got_boxed_classes, expected_classes.iter().map(String::as_str).collect::<Vec<_>>());
}
