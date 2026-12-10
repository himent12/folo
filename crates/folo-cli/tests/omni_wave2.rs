//! End-to-end CPU integration tests for Wave-2 `folo omni` CLI additions:
//! - `folo omni train`: `--sota-v2`, `--adaptive-task-balance`, `--laplacian-flow-weight`,
//!   `--flow-straightness-weight`, `--prior-grad-scale`, `--small-entity-knockout-prob`,
//!   `--tensor-cores`, `--resume`, and `--transfer-from` low-coverage warning reporting
//! - `folo omni rl-train`: `--sota` (`GeoSpatial + SimNorm + 65-bin Q-critic`), `--feature-mode`,
//!   `--q-critic` / `--no-q-critic`, `--simnorm-groups`, `--tensor-cores`, and `--resume` guards
//! - `folo omni plan`: `--policy` with a v2 `GeoSpatial + SimNorm + Q-critic` policy,
//!   `--fast-future-prior`, `--fast-future-rl`, `--tensor-cores`
//! - `folo omni detect`: `--no-reward-done`, `--tensor-cores`
//! - `folo omni rollout`: `--tensor-cores`

mod common;

use std::path::Path;

use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, EnvConfig, create_env, env_entity_classes};
use folo_nn::io::ModelConfig;
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
use folo_test_support::TestDir;
use folo_vision::model::FoloModel;
use folo_world::{OdeSolver, WorldActionConfig};

use common::{cmd_err, cmd_json, cmd_ok, s, write_rgb};

fn save_tiny_omni(
    path: &Path,
    env_name: &str,
    context_len: usize,
    continuous: bool,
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
    let space = env.action_space();
    let act_cfg = WorldActionConfig::from_action_space(&space).expect("action config");
    let classes: Vec<String> =
        env_entity_classes(env_name).expect("env classes").iter().map(|c| (*c).to_string()).collect();
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), context_len, act_cfg)
        .with_class_names(classes)
        .with_reward_done(true)
        .with_object_prior(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(109)).expect("construct tiny omni");
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 1, Some(space.clone())).expect("meta");
    save_omni_weights(path, &model, &meta, None).expect("save tiny omni");
    (cfg, space)
}

#[test]
fn omni_train_sota_v2_adaptive_balance_and_low_coverage_transfer_warning() {
    let dir = TestDir::new("cli-omni-wave2-train");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 101",
    );

    // 1. `--sota-v2` + `--adaptive-task-balance` + explicit Wave-1 objective overrides + `--tensor-cores`.
    let run_dir = dir.join("run_v2");
    let done = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_dir)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --sota-v2 --adaptive-task-balance --laplacian-flow-weight 0.3 --flow-straightness-weight 0.2 --prior-grad-scale 0.25 --small-entity-knockout-prob 0.3 --tensor-cores --seed 11",
    );
    assert_eq!(done["event"], "done");
    assert_eq!(done["sota"], true);
    assert_eq!(done["sota_v2"], true);
    assert_eq!(done["adaptive_task_balance"], true);
    assert_eq!(done["tensor_cores"], true);
    let last_ckpt = run_dir.join("weights").join("last.folo");
    assert!(last_ckpt.is_file());

    // Resume cleanly preserving `--sota-v2` and `--adaptive-task-balance`.
    let resumed = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_dir), "--resume", s(&last_ckpt)],
        "--device cpu --steps 1",
    );
    assert_eq!(resumed["event"], "done");
    assert_eq!(resumed["sota_v2"], true);
    assert_eq!(resumed["adaptive_task_balance"], true);

    // 2. Low-coverage transfer warning surfaced in both `transfer` event and `done.transfer` JSON.
    let v1_n = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(102)).unwrap();
    let v1_n_path = dir.join("folo_n_coco.folo");
    v1_n.save(&v1_n_path).unwrap();
    let run_xfer = dir.join("run_xfer");
    let (code, lines, stderr) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--transfer-from", s(&v1_n_path), "--output", s(&run_xfer)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 12",
    );
    assert_eq!(code, 0, "transfer train failed: {stderr}");
    assert_eq!(
        stderr.matches("warning: low warm-start transfer coverage").count(),
        1,
        "low-coverage warning must be emitted exactly once by CLI progress (not duplicated by library eprintln!): {stderr}"
    );
    let xfer_ev = lines.iter().find(|v| v["event"] == "transfer").expect("transfer event");
    assert!(xfer_ev["coverage"].as_f64().unwrap() < 0.25);
    assert!(
        xfer_ev["low_coverage_warning"].as_str().is_some_and(|w| w.contains("BatchNorm2d")),
        "expected BatchNorm2d low_coverage_warning in {xfer_ev}"
    );
    let done_xfer = lines.last().unwrap();
    assert!(done_xfer["transfer"]["low_coverage_warning"].is_string());

    // 3. Invalid Wave-1 override bounds fail fast.
    cmd_err(
        &["omni", "train", "--dataset", s(&ds)],
        "--scale tiny-test --device cpu --steps 1 --prior-grad-scale 1.5",
        2,
        "invalid_config",
    );
    cmd_err(
        &["omni", "train", "--dataset", s(&ds)],
        "--scale tiny-test --device cpu --steps 1 --small-entity-knockout-prob -0.1",
        2,
        "invalid_config",
    );
}

#[test]
fn omni_rl_train_sota_geospatial_q_critic_fast_plan_detect_and_rollout() {
    let dir = TestDir::new("cli-omni-wave2-rl-plan");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 111",
    );
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2, false);

    // 1. `rl-train --sota` produces GeoSpatial + SimNorm-8 + 65-bin Q-critic policy with SOTA LRs (5e-4 / 2e-3)!
    let sota_policy = dir.join("sota_policy.folo");
    let rl_sota = cmd_ok(
        &["omni", "rl-train", "--weights", s(&model), "--dataset", s(&ds), "--output", s(&sota_policy)],
        "--sota --iterations 1 --batch-size 2 --horizon 2 --hidden-dim 32 --critics 2 --steps 1 --no-amp --tensor-cores --seed 5 --device cpu",
    );
    assert_eq!(rl_sota["event"], "done");
    assert_eq!(rl_sota["sota"], true);
    assert_eq!(rl_sota["feature_mode"], "geospatial");
    assert_eq!(rl_sota["use_q_critic"], true);
    assert_eq!(rl_sota["simnorm_groups"], 8);
    assert_eq!(rl_sota["twohot_bins"], 65);
    assert_eq!(rl_sota["tensor_cores"], true);
    assert!((rl_sota["actor_lr"].as_f64().unwrap() - 5e-4).abs() < 1e-12);
    assert!((rl_sota["critic_lr"].as_f64().unwrap() - 2e-3).abs() < 1e-12);
    assert!(sota_policy.is_file());

    // Explicit `--actor-lr` / `--critic-lr` override `--sota` LR defaults cleanly.
    let sota_lr_policy = dir.join("sota_lr_override.folo");
    let rl_sota_lr = cmd_ok(
        &["omni", "rl-train", "--weights", s(&model), "--dataset", s(&ds), "--output", s(&sota_lr_policy)],
        "--sota --actor-lr 0.0001 --critic-lr 0.0007 --iterations 1 --batch-size 2 --horizon 1 --hidden-dim 32 --critics 2 --steps 1 --no-amp --seed 5 --device cpu",
    );
    assert_eq!(rl_sota_lr["event"], "done");
    assert!((rl_sota_lr["actor_lr"].as_f64().unwrap() - 1e-4).abs() < 1e-12);
    assert!((rl_sota_lr["critic_lr"].as_f64().unwrap() - 7e-4).abs() < 1e-12);

    // Invalid `--simnorm-groups` divisibility (`32 % 6 != 0`) fails fast.
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("bad_simnorm.folo")),
        ],
        "--hidden-dim 32 --simnorm-groups 6 --iterations 1 --device cpu",
        2,
        "invalid_config",
    );

    // 2. Explicit `--feature-mode legacy --q-critic --simnorm-groups 4` works cleanly too.
    let custom_policy = dir.join("custom_policy.folo");
    let rl_custom = cmd_ok(
        &["omni", "rl-train", "--weights", s(&model), "--dataset", s(&ds), "--output", s(&custom_policy)],
        "--feature-mode legacy --q-critic --simnorm-groups 4 --iterations 1 --batch-size 2 --horizon 1 --hidden-dim 16 --critics 2 --steps 1 --no-amp --seed 6 --device cpu",
    );
    assert_eq!(rl_custom["event"], "done");
    assert_eq!(rl_custom["sota"], false);
    assert_eq!(rl_custom["feature_mode"], "legacy");
    assert_eq!(rl_custom["use_q_critic"], true);
    assert_eq!(rl_custom["simnorm_groups"], 4);

    // Conflicting `--feature-mode` / `--no-q-critic` on `--resume` fails fast.
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&model),
            "--dataset",
            s(&ds),
            "--resume",
            s(&sota_policy),
            "--output",
            s(&dir.join("bad_resume.folo")),
        ],
        "--feature-mode legacy --iterations 1 --device cpu",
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
            "--resume",
            s(&sota_policy),
            "--output",
            s(&dir.join("bad_resume2.folo")),
        ],
        "--no-q-critic --iterations 1 --device cpu",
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
            "--resume",
            s(&sota_policy),
            "--output",
            s(&dir.join("bad_resume3.folo")),
        ],
        "--simnorm-groups 4 --iterations 1 --device cpu",
        2,
        "invalid_config",
    );

    // `--q-critic` on a continuous action space fails fast.
    let cont_ds = dir.join("drive_cont_ds");
    cmd_ok(
        &["omni", "synth", "--env", "drive", "--out", s(&cont_ds)],
        "--continuous --episodes 2 --steps 5 --size 32 --val-fraction 0.0 --seed 112",
    );
    let cont_model = dir.join("tiny_omni_cont.folo");
    save_tiny_omni(&cont_model, "drive", 2, true);
    cmd_err(
        &[
            "omni",
            "rl-train",
            "--weights",
            s(&cont_model),
            "--dataset",
            s(&cont_ds),
            "--output",
            s(&dir.join("bad_cont_q.folo")),
        ],
        "--q-critic --iterations 1 --hidden-dim 32 --device cpu",
        2,
        "invalid_config",
    );

    // 3. `folo omni plan` with v2 GeoSpatial + Q-critic policy + `--fast-future-prior` + `--fast-future-rl` + `--tensor-cores`.
    let plan_cem = cmd_ok(
        &["omni", "plan", "--model", s(&model), "--policy", s(&sota_policy), "--env", "arena"],
        "--strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --policy-prior-fraction 0.5 --fast-future-prior --fast-future-rl --tensor-cores --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_eq!(plan_cem["event"], "done");
    assert_eq!(plan_cem["policy_guided"], true);
    assert_eq!(plan_cem["fast_future_prior"], true);
    assert_eq!(plan_cem["fast_future_rl"], true);
    assert_eq!(plan_cem["tensor_cores"], true);

    let plan_beam = cmd_ok(
        &["omni", "plan", "--model", s(&model), "--policy", s(&sota_policy), "--env", "arena"],
        "--strategy beam --horizon 2 --beam-width 2 --fast-future-prior --fast-future-rl --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_eq!(plan_beam["event"], "done");
    assert_eq!(plan_beam["policy_guided"], true);
    assert_eq!(plan_beam["fast_future_prior"], true);
    assert_eq!(plan_beam["fast_future_rl"], true);

    // 4. `folo omni detect --no-reward-done --tensor-cores` skips reward/done head cleanly.
    let frames_dir = dir.join("frames");
    write_rgb(&frames_dir.join("0000.png"), 32, 32, [40, 120, 200]);
    write_rgb(&frames_dir.join("0001.png"), 32, 32, [45, 130, 210]);
    let (code, lines, stderr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--no-reward-done --tensor-cores --conf 0.001 --device cpu",
    );
    assert_eq!(code, 0, "detect --no-reward-done failed: {stderr}");
    for fe in lines.iter().filter(|v| v["event"] == "frame") {
        assert!(fe["reward"].is_null(), "expected null reward with --no-reward-done: {fe}");
        assert!(fe["done_prob"].is_null(), "expected null done_prob with --no-reward-done: {fe}");
    }
    let done_det = lines.last().unwrap();
    assert_eq!(done_det["event"], "done");
    assert_eq!(done_det["emit_reward_done"], false);
    assert_eq!(done_det["tensor_cores"], true);

    // 5. `folo omni rollout --tensor-cores` executes cleanly and reports `tensor_cores: true`.
    let rollout_done = cmd_ok(
        &["omni", "rollout", "--model", s(&model), "--env", "arena"],
        "--horizon 2 --denoise-steps 1 --tensor-cores --device cpu",
    );
    assert_eq!(rollout_done["event"], "done");
    assert_eq!(rollout_done["tensor_cores"], true);
}
