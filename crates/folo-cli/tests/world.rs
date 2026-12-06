//! End-to-end integration tests for `folo world` (`envs`, `synth`, `stats`, `check`, `train`, `eval`,
//! `bench`, `rollout`, `export`, `inspect`) on deterministic CPU fixtures.

mod common;

use folo_test_support::TestDir;
use serde_json::Value;

use common::{cmd_err, cmd_json, cmd_ok, s, save_tiny_model, varr, vs};

#[test]
fn world_envs_and_describe() {
    let envs = cmd_ok(&["world", "envs"], "");
    let list = varr(&envs["envs"]);
    let ids: Vec<&str> = list.iter().map(|e| vs(&e["id"])).collect();
    assert_eq!(ids, folo_data::world::ALL_ENV_NAMES);
    for e in list {
        assert!(!vs(&e["description"]).is_empty());
        assert_eq!(e["default_resolution"], 64);
        assert_eq!(e["default_steps"], 32);
        assert!(e["fps"].as_f64().unwrap() > 0.0);
        assert!(e["action_space"]["kind"].is_string());
    }

    let desc = cmd_ok(&["describe", "world"], "");
    let subs: Vec<&str> = varr(&desc["subcommands"]).iter().map(|c| vs(&c["name"])).collect();
    for want in ["envs", "synth", "stats", "check", "train", "eval", "bench", "rollout", "export", "inspect"]
    {
        assert!(subs.contains(&want), "missing `folo world {want}` in {subs:?}");
    }

    let train_desc = cmd_ok(&["describe", "world", "train"], "");
    let train_args: Vec<&str> = varr(&train_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in [
        "self_forcing_steps",
        "self_forcing_ramp_epochs",
        "shortcut_weight",
        "shortcut_dt",
        "shortcut_fraction",
        "context_noise",
        "context_noise_prob",
        "schedule",
        "cfg",
        "cfg_rescale",
    ] {
        assert!(train_args.contains(&want), "missing `folo world train` arg `{want}` in {train_args:?}");
    }

    let eval_desc = cmd_ok(&["describe", "world", "eval"], "");
    let eval_args: Vec<&str> = varr(&eval_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in ["eval_batch_size", "schedule", "cfg_rescale"] {
        assert!(eval_args.contains(&want), "missing `folo world eval` arg `{want}` in {eval_args:?}");
    }

    let roll_desc = cmd_ok(&["describe", "world", "rollout"], "");
    let roll_args: Vec<&str> = varr(&roll_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in ["schedule", "cfg_rescale"] {
        assert!(roll_args.contains(&want), "missing `folo world rollout` arg `{want}` in {roll_args:?}");
    }
}

#[test]
fn world_synth_stats_check_packed_and_frames() {
    let dir = TestDir::new("cli-world-synth");

    // 1. Packed (.fep) dataset.
    let packed = dir.join("arena_packed");
    let done = cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&packed)],
        "--episodes 4 --steps 8 --size 32 --format packed --policy mixed --val-fraction 0.25 --seed 7",
    );
    assert_eq!(done["event"], "done");
    assert_eq!(done["format"], "packed");
    assert_eq!(done["environment"], "arena");
    assert_eq!(done["episodes"]["train"], 3);
    assert_eq!(done["episodes"]["val"], 1);
    assert!(packed.join("world.yaml").is_file());

    let st = cmd_ok(&["world", "stats", s(&packed)], "");
    assert_eq!(st["storage"], "packed");
    assert_eq!(st["splits"]["train"], 3);
    assert_eq!(st["splits"]["val"], 1);
    assert_eq!(st["stats"]["total_episodes"], 4);
    assert!(st["stats"]["total_frames"].as_u64().unwrap() >= 8);
    assert_eq!(st["action_space"]["kind"], "discrete");

    let chk = cmd_ok(&["world", "check", s(&packed)], "");
    assert_eq!(chk["ok"], true);
    assert_eq!(chk["counts"]["error"], 0);
    assert_eq!(chk["episodes_checked"], 4);

    // Non-empty output dir is refused with output_exists (exit 1).
    cmd_err(
        &["world", "synth", "--env", "arena", "--out", s(&packed)],
        "--episodes 2 --steps 4 --size 32",
        1,
        "output_exists",
    );

    // 2. Loose `frames` dataset.
    let frames = dir.join("breakout_frames");
    let done_f = cmd_ok(
        &["world", "synth", "--env", "breakout", "--out", s(&frames)],
        "--episodes 4 --steps 8 --size 32 --format frames --policy explore --val-fraction 0.25 --seed 9",
    );
    assert_eq!(done_f["format"], "frames");
    assert_eq!(done_f["episodes"]["train"], 3);
    assert_eq!(done_f["episodes"]["val"], 1);

    let st_f = cmd_ok(&["world", "stats", s(&frames)], "");
    assert_eq!(st_f["storage"], "frames");
    assert_eq!(st_f["stats"]["total_episodes"], 4);

    let chk_f = cmd_ok(&["world", "check", s(&frames)], "");
    assert_eq!(chk_f["ok"], true);
    assert_eq!(chk_f["counts"]["error"], 0);

    // 3. Corrupt dataset fails `world check` with exit 1 (`dataset_issues`).
    let broken = dir.join("broken_ds");
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::write(broken.join("world.yaml"), "not_valid_world_manifest: true\n").unwrap();
    cmd_err(&["world", "check", s(&broken)], "", 1, "dataset_issues");
}

#[test]
fn world_train_inspect_eval_bench_rollout_export_end_to_end() {
    let dir = TestDir::new("cli-world-e2e");
    let ds = dir.join("arena_ds");
    let run_dir = dir.join("run");

    // Generate compact 32x32 dataset.
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 8 --size 32 --format packed --policy random --val-fraction 0.25 --seed 3",
    );

    // Train 1 epoch of `tiny` on CPU, streaming step + epoch + done NDJSON events.
    let (code, lines, stderr) = cmd_json(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 8 --size 32 --context 2 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 5",
    );
    assert_eq!(code, 0, "world train failed: {stderr}");
    assert!(lines.iter().any(|v| v["event"] == "step"), "expected step event in {lines:?}");
    assert!(lines.iter().any(|v| v["event"] == "epoch"), "expected epoch event in {lines:?}");
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["status"], "completed");
    assert_eq!(done["epochs_completed"], 1);
    assert_eq!(done["scale"], "folo-world-tiny");

    let last_ckpt = run_dir.join("weights").join("last.folo");
    let best_wt = run_dir.join("weights").join("best.folo");
    assert!(last_ckpt.is_file(), "missing last.folo");
    assert!(best_wt.is_file(), "missing best.folo");

    // Resume to epoch 2.
    let resumed = cmd_ok(
        &["world", "train", "--data", s(&ds), "--resume", s(&last_ckpt), "--out", s(&run_dir)],
        "--epochs 2 --device cpu",
    );
    assert_eq!(resumed["event"], "done");
    assert_eq!(resumed["epochs_completed"], 2);

    // Inspect best weights.
    let insp = cmd_ok(&["world", "inspect", s(&best_wt)], "");
    assert_eq!(insp["task"], "world");
    assert_eq!(insp["kind"], "weights");
    assert_eq!(insp["scale"], "folo-world-tiny");
    assert_eq!(insp["image_size"], serde_json::json!([32, 32]));
    assert_eq!(insp["context_len"], 2);
    assert_eq!(insp["precision"], "f32");
    assert!(insp["params"].as_u64().unwrap() > 0);
    assert!(insp["bytes"].as_u64().unwrap() > 0);

    // Eval on dataset split (request more episodes than available to verify `episodes` reports actual count).
    let ev_ds = cmd_ok(
        &["world", "eval", "--model", s(&best_wt), "--data", s(&ds)],
        "--split val --horizon 2 --episodes 99 --denoise-steps 2 --device cpu --seed 42",
    );
    assert_eq!(ev_ds["source"], "dataset");
    assert_eq!(ev_ds["split"], "val");
    assert_eq!(ev_ds["episodes"], 1);
    assert_eq!(varr(&ev_ds["report"]["rollout"]).len(), 2);
    assert!(ev_ds["report"]["psnr_1step"].as_f64().is_some());

    // Eval on built-in env.
    let ev_env = cmd_ok(
        &["world", "eval", "--model", s(&best_wt)],
        "--env arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42",
    );
    assert_eq!(ev_env["source"], "env");
    assert_eq!(ev_env["env"], "arena");
    assert_eq!(ev_env["episodes"], 1);
    assert_eq!(varr(&ev_env["report"]["rollout"]).len(), 2);
    assert!(ev_env["entity_presence_recall"].as_f64().is_some());

    // 4-axis bench suite.
    let bench = cmd_ok(
        &["world", "bench", "--model", s(&best_wt)],
        "--envs arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42",
    );
    let score = bench["composite_score"].as_f64().unwrap();
    assert!((0.0..=100.0).contains(&score), "unexpected composite_score {score}");
    assert_eq!(varr(&bench["report"]["envs"]).len(), 1);
    assert!(bench["step_ms"].as_f64().unwrap() > 0.0);
    assert!(bench["fps"].as_f64().unwrap() > 0.0);
    assert_eq!(vs(&bench["fingerprint"]).len(), 32);

    // Autoregressive rollout from env with named actions + PNG filmstrip (GT top + pred bottom).
    let filmstrip = dir.join("rollout_strip.png");
    let (rc, rlines, rerr) = cmd_json(
        &["world", "rollout", "--model", s(&best_wt), "--out", s(&filmstrip)],
        "--env arena --actions up,right,down --denoise-steps 2 --device cpu --seed 1",
    );
    assert_eq!(rc, 0, "world rollout failed: {rerr}");
    let step_events: Vec<&Value> = rlines.iter().filter(|v| v["event"] == "step").collect();
    assert_eq!(step_events.len(), 3);
    let rdone = rlines.last().unwrap();
    assert_eq!(rdone["event"], "done");
    assert_eq!(rdone["steps"], 3);
    assert_eq!(rdone["has_ground_truth"], true);
    assert_eq!(rdone["filmstrip_size"], serde_json::json!([96, 64]));
    let img = image::open(&filmstrip).expect("valid PNG filmstrip");
    assert_eq!((img.width(), img.height()), (96, 64));

    // Autoregressive rollout from dataset episode.
    let r_ds = cmd_ok(
        &["world", "rollout", "--model", s(&best_wt), "--data", s(&ds)],
        "--split val --episode 0 --steps 2 --denoise-steps 2 --device cpu",
    );
    assert_eq!(r_ds["event"], "done");
    assert_eq!(r_ds["source"], "dataset");
    assert_eq!(r_ds["steps"], 2);

    // Export to f16 and inspect.
    let f16_path = dir.join("exported-f16.folo");
    let exp = cmd_ok(&["world", "export", "--model", s(&last_ckpt), "--output", s(&f16_path)], "--dtype f16");
    assert_eq!(exp["format"], "folo-f16");
    assert_eq!(exp["dtype"], "f16");
    assert!(exp["bytes"].as_u64().unwrap() > 0);
    assert!(f16_path.is_file());

    let insp_f16 = cmd_ok(&["world", "inspect", s(&f16_path)], "");
    assert_eq!(insp_f16["precision"], "f16");
    assert_eq!(insp_f16["kind"], "weights");
    assert_eq!(insp_f16["scale"], "folo-world-tiny");

    // Export f16 -> f32 round-trip.
    let f32_path = dir.join("exported-f32.folo");
    let exp_f32 =
        cmd_ok(&["world", "export", "--model", s(&f16_path), "--output", s(&f32_path)], "--dtype f32");
    assert_eq!(exp_f32["format"], "folo-f32");
    assert_eq!(exp_f32["dtype"], "f32");
    let insp_f32 = cmd_ok(&["world", "inspect", s(&f32_path)], "");
    assert_eq!(insp_f32["precision"], "f32");
}

#[test]
fn world_error_paths_and_exit_codes() {
    let dir = TestDir::new("cli-world-errors");
    let missing_model = dir.join("nope.folo");
    let missing_data = dir.join("no_ds");

    // Bad env name -> exit 3 (world_env_not_found).
    cmd_err(
        &["world", "synth", "--env", "bogus", "--out", s(&dir.join("x"))],
        "--episodes 2 --steps 4 --size 32",
        3,
        "world_env_not_found",
    );
    cmd_err(
        &["world", "eval", "--model", s(&missing_model), "--env", "bogus"],
        "--device cpu",
        3,
        "world_env_not_found",
    );
    cmd_err(
        &["world", "bench", "--model", s(&missing_model)],
        "--envs bogus --device cpu",
        3,
        "world_env_not_found",
    );
    cmd_err(
        &["world", "rollout", "--model", s(&missing_model), "--env", "bogus"],
        "--device cpu",
        3,
        "world_env_not_found",
    );

    // Missing model -> exit 3 (world_model_not_found).
    cmd_err(&["world", "inspect", s(&missing_model)], "", 3, "world_model_not_found");
    cmd_err(&["world", "export", "--model", s(&missing_model)], "--dtype f16", 3, "world_model_not_found");
    cmd_err(
        &["world", "eval", "--model", s(&missing_model), "--env", "arena"],
        "--device cpu",
        3,
        "world_model_not_found",
    );

    // Missing dataset -> exit 3 (world_dataset_not_found).
    cmd_err(&["world", "stats", s(&missing_data)], "", 3, "world_dataset_not_found");
    cmd_err(&["world", "check", s(&missing_data)], "", 3, "world_dataset_not_found");

    // Detection `.folo` model passed to `world inspect` and `world export` -> exit 1 (invalid_weights).
    let det_model = dir.join("detect.folo");
    save_tiny_model(&det_model, &["circle", "square"], Some(64), 0);
    cmd_err(&["world", "inspect", s(&det_model)], "", 1, "invalid_weights");
    cmd_err(&["world", "export", "--model", s(&det_model)], "--dtype f16", 1, "invalid_weights");

    // Invalid flag bounds -> exit 2 (invalid_config / usage).
    cmd_err(
        &["world", "synth", "--env", "arena", "--out", s(&dir.join("bad_ep"))],
        "--episodes 0 --steps 4 --size 32",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "synth", "--env", "arena", "--out", s(&dir.join("bad_vf"))],
        "--episodes 2 --steps 4 --size 32 --val-fraction 1.5",
        2,
        "invalid_config",
    );
    cmd_err(&["world", "train", "--data", s(&missing_data)], "--size 17 --device cpu", 2, "invalid_config");
    cmd_err(&["world", "train", "--data", s(&missing_data)], "--amp --device cpu", 4, "not_supported");
    // Missing required `--data` or `--env` on `eval` -> clap usage error (exit 2).
    cmd_err(&["world", "eval", "--model", s(&missing_model)], "", 2, "usage");

    // Out-of-range discrete action on rollout -> exit 2 (invalid_action).
    let ds = dir.join("act_ds");
    let run_dir = dir.join("act_run");
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 6 --size 32 --policy random --val-fraction 0.0 --seed 1",
    );
    cmd_ok(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu",
    );
    let model = run_dir.join("weights").join("best.folo");
    cmd_err(
        &["world", "rollout", "--model", s(&model)],
        "--env arena --actions 99 --device cpu",
        2,
        "invalid_action",
    );

    // Non-world folder passed to `stats` returns `unknown_format` (not `invalid_dataset`).
    let non_world = dir.join("not_a_world_ds");
    std::fs::create_dir_all(&non_world).unwrap();
    cmd_err(&["world", "stats", s(&non_world)], "", 1, "unknown_format");

    // Fresh `world train --out` must refuse overwriting an existing non-empty run directory.
    cmd_err(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu",
        1,
        "output_exists",
    );

    // Passing only `--reward` or only `--done` is rejected (shared head requires both or neither).
    cmd_err(
        &["world", "train", "--data", s(&ds)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --reward --device cpu",
        2,
        "invalid_config",
    );
    // Resuming a no-reward/done checkpoint with explicit `--reward --done` fails with `invalid_config`.
    let ckpt = run_dir.join("weights").join("last.folo");
    cmd_err(
        &["world", "train", "--data", s(&ds), "--resume", s(&ckpt)],
        "--epochs 2 --reward --done --device cpu",
        2,
        "invalid_config",
    );

    // Short auto-detected validation split fails upfront before burning an epoch (exit 2).
    let short_ds = dir.join("short_val_ds");
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&short_ds)],
        "--episodes 4 --steps 4 --size 32 --val-fraction 0.25 --seed 1",
    );
    cmd_err(
        &["world", "train", "--data", s(&short_ds)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 4 --eval-every 1 --eval-horizon 8 --device cpu",
        2,
        "invalid_config",
    );

    // Existing empty folder already claimed by another writer must NOT be wiped by a losing synth!
    let claimed = dir.join("claimed_empty");
    let _winner = folo_data::unfinished::claim(&claimed).unwrap();
    let winner_file = claimed.join("world.yaml");
    std::fs::write(&winner_file, "# winner in progress\n").unwrap();
    cmd_err(
        &["world", "synth", "--env", "arena", "--out", s(&claimed)],
        "--episodes 2 --steps 4 --size 32",
        1,
        "output_exists",
    );
    assert!(claimed.join(folo_data::unfinished::MARKER).is_file(), "winner marker must survive");
    assert!(winner_file.is_file(), "winner files must survive");

    // Continuous drive model:
    // 1. Auto-inferred `world bench` must only run `drive` (NOT `arena`, despite both being continuous(2)).
    // 2. Explicit `--envs arena` must fail with `invalid_config`.
    // 3. Negative comma-separated `--actions -0.5,0.2` must parse cleanly (`allow_hyphen_values`).
    // 4. Out-of-bounds continuous `--actions [[2.0,0.0]]` must fail with `invalid_action`.
    let drive_ds = dir.join("drive_cont_ds");
    let drive_run = dir.join("drive_cont_run");
    cmd_ok(
        &["world", "synth", "--env", "drive", "--out", s(&drive_ds)],
        "--episodes 2 --steps 6 --size 32 --continuous --val-fraction 0.0 --seed 2",
    );
    cmd_ok(
        &["world", "train", "--data", s(&drive_ds), "--out", s(&drive_run)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu",
    );
    let drive_model = drive_run.join("weights").join("best.folo");
    let drive_bench = cmd_ok(
        &["world", "bench", "--model", s(&drive_model)],
        "--horizon 1 --episodes 1 --denoise-steps 1 --device cpu",
    );
    let benched_envs: Vec<&str> =
        varr(&drive_bench["report"]["envs"]).iter().map(|e| vs(&e["env"])).collect();
    assert_eq!(benched_envs, ["drive"], "continuous drive model must only auto-bench drive");
    cmd_err(
        &["world", "bench", "--model", s(&drive_model)],
        "--envs arena --horizon 1 --episodes 1 --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );
    let neg_roll = cmd_ok(
        &["world", "rollout", "--model", s(&drive_model)],
        "--env drive --actions -0.5,0.2 --steps 2 --denoise-steps 1 --device cpu",
    );
    assert_eq!(neg_roll["steps"], 2);
    cmd_err(
        &["world", "rollout", "--model", s(&drive_model)],
        "--env drive --actions [[2.0,0.0]] --denoise-steps 1 --device cpu",
        2,
        "invalid_action",
    );

    // Repeating `--reward --done` when resuming a spec-1 checkpoint trained with legacy 0.5/0.5
    // reward/done weights must preserve the saved weights and succeed.
    let v1_ckpt = dir.join("v1_reward_done_last.folo");
    let v1_out = dir.join("v1_resume_out");
    {
        let loaded = folo_data::world::open_world(&ds).unwrap();
        let train_ds: std::sync::Arc<dyn folo_data::world::WorldDataset> = std::sync::Arc::new(loaded.train);
        let model_cfg = folo_world::WorldModelConfig::new(
            folo_world::WorldScale::TinyTest,
            [32, 32],
            2,
            folo_world::WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_reward_done(true);
        let legacy_flow: folo_world::FlowObjectiveConfig =
            serde_json::from_str(r#"{"reward_loss_weight":0.5,"done_loss_weight":0.5}"#).unwrap();
        let train_cfg = folo_world::WorldTrainConfig {
            model: model_cfg.clone(),
            flow: legacy_flow,
            epochs: 1,
            batch_size: 4,
            lr0: 1e-3,
            use_ema: true,
            amp: false,
            seed: 42,
            device: folo_core::Device::Cpu,
            eval_every: 0,
            terminal_oversample: 1,
            self_forcing_prob: 0.0,
            ..folo_world::WorldTrainConfig::default()
        };
        let mut init_rng = folo_core::rng::Rng::seed(folo_data::mix_seed(&[42, 0x1717_0001]));
        let v1_model = folo_world::FlowWorldModel::new_for_spec(
            model_cfg.clone(),
            folo_world::WORLD_FORMAT_SPEC_V1,
            &mut init_rng,
        )
        .unwrap();
        let ema_shadow = v1_model.clone_structure(43).unwrap();
        let ema = folo_nn::ModelEma::with_power(ema_shadow, &v1_model, train_cfg.ema_power).unwrap();
        let opt = train_cfg.build_optimizer(&v1_model).unwrap();
        let loader = folo_data::world::SequenceLoader::new(
            train_ds.clone(),
            folo_data::world::SequenceLoaderConfig {
                batch_size: train_cfg.batch_size,
                context_len: model_cfg.context_len,
                rollout_len: 1,
                size: model_cfg.image_size,
                u8_frames: false,
                normalize: folo_data::world::FrameNormalize::NegOneToOne,
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let sched = train_cfg.build_schedule(loader.batches_per_epoch() as u64).unwrap();
        let meta = folo_world::WorldWeightsMeta::new_with_spec(
            model_cfg,
            folo_world::WORLD_FORMAT_SPEC_V1,
            train_cfg.sample.solver,
            train_cfg.sample.num_steps,
            Some(train_ds.action_space().clone()),
        )
        .unwrap();
        let rng_state = folo_nn::io::RngState {
            seed: 42,
            streams: std::collections::BTreeMap::from([(
                "flow".to_string(),
                folo_core::rng::Rng::seed(folo_data::mix_seed(&[42, 0xF100_0001])),
            )]),
        };
        let train_json = serde_json::to_value(&train_cfg).unwrap();
        folo_world::save_world_checkpoint(
            &v1_ckpt,
            &folo_world::WorldCheckpointParts {
                model: &v1_model,
                meta: &meta,
                ema: Some(&ema),
                optimizer: opt.as_ref(),
                schedule: &sched,
                scaler: None,
                rng: &rng_state,
                epoch: 1,
                best: folo_nn::io::BestState::default(),
                best_from_val: false,
                train_config: &train_json,
                metrics: None,
            },
        )
        .unwrap();
    }
    let resumed_cli = cmd_ok(
        &["world", "train", "--data", s(&ds), "--resume", s(&v1_ckpt), "--out", s(&v1_out)],
        "--epochs 2 --reward --done --no-val --denoise-steps 1 --device cpu",
    );
    assert_eq!(resumed_cli["epochs_completed"], 2);
}
