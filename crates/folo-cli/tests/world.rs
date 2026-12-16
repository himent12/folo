//! End-to-end integration tests for `folo world` (`envs`, `synth`, `stats`, `check`, `train`, `eval`,
//! `bench`, `rollout`, `export`, `inspect`) on deterministic CPU fixtures.

mod common;

use common::{assert_describe_has, assert_match, cmd_err, cmd_json, cmd_ok, s, save_tiny_model, varr, vs};
use folo_test_support::TestDir;
use serde_json::json;

#[test]
fn world_envs_and_describe() {
    let envs = cmd_ok(&["world", "envs"], "");
    let list = varr(&envs["envs"]);
    let ids: Vec<&str> = list.iter().map(|e| vs(&e["id"])).collect();
    assert_eq!(ids, folo_data::world::ALL_ENV_NAMES);
    for e in list {
        assert_match(e, json!({"default_resolution": 64, "default_steps": 32}));
        assert!(
            !vs(&e["description"]).is_empty()
                && e["fps"].as_f64().unwrap() > 0.0
                && e["action_space"]["kind"].is_string()
        );
    }

    assert_describe_has(
        &["world"],
        "subcommands",
        &["envs", "synth", "stats", "check", "train", "eval", "bench", "rollout", "export", "inspect"],
    );
    assert_describe_has(
        &["world", "train"],
        "args",
        &[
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
        ],
    );
    assert_describe_has(
        &["world", "eval"],
        "args",
        &[
            "eval_batch_size",
            "schedule",
            "cfg_rescale",
            "color_feedback",
            "motion_feedback",
            "forecast_noise",
        ],
    );
    assert_describe_has(
        &["world", "rollout"],
        "args",
        &["schedule", "cfg_rescale", "color_feedback", "motion_feedback", "forecast_noise"],
    );
}

#[test]
fn world_synth_stats_check_packed_and_frames() {
    let dir = TestDir::new("cli-world-synth");

    for (name, env, fmt, policy, seed) in [
        ("arena_packed", "arena", "packed", "mixed", 7),
        ("breakout_frames", "breakout", "frames", "explore", 9),
    ] {
        let out = dir.join(name);
        let done = cmd_ok(
            &["world", "synth", "--env", env, "--out", s(&out)],
            &format!(
                "--episodes 4 --steps 8 --size 32 --format {fmt} --policy {policy} --val-fraction 0.25 --seed {seed}"
            ),
        );
        assert_match(
            &done,
            json!({"event": "done", "format": fmt, "environment": env, "episodes": {"train": 3, "val": 1}}),
        );
        assert!(out.join("world.yaml").is_file());

        let st = cmd_ok(&["world", "stats", s(&out)], "");
        assert_match(
            &st,
            json!({"storage": fmt, "splits": {"train": 3, "val": 1}, "stats": {"total_episodes": 4}, "action_space": {"kind": "discrete"}}),
        );
        assert!(st["stats"]["total_frames"].as_u64().unwrap() >= 8);

        let chk = cmd_ok(&["world", "check", s(&out)], "");
        assert_match(&chk, json!({"ok": true, "counts": {"error": 0}, "episodes_checked": 4}));
    }

    cmd_err(
        &["world", "synth", "--env", "arena", "--out", s(&dir.join("arena_packed"))],
        "--episodes 2 --steps 4 --size 32",
        1,
        "output_exists",
    );

    let broken = dir.join("broken_ds");
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::write(broken.join("world.yaml"), "not_valid_world_manifest: true\n").unwrap();
    cmd_err(&["world", "check", s(&broken)], "", 1, "dataset_issues");
}

#[test]
fn world_train_inspect_eval_bench_rollout_export_end_to_end() {
    let dir = TestDir::new("cli-world-e2e");
    let (ds, run_dir) = (dir.join("arena_ds"), dir.join("run"));
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 8 --size 32 --format packed --policy random --val-fraction 0.25 --seed 3",
    );

    let (code, lines, stderr) = cmd_json(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 8 --size 32 --context 2 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 5",
    );
    assert_eq!(code, 0, "{stderr}");
    assert!(lines.iter().any(|v| v["event"] == "step") && lines.iter().any(|v| v["event"] == "epoch"));
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "status": "completed", "epochs_completed": 1, "scale": "folo-world-tiny"}),
    );
    let (last_ckpt, best_wt) = (run_dir.join("weights/last.folo"), run_dir.join("weights/best.folo"));
    assert!(last_ckpt.is_file() && best_wt.is_file());

    let resumed = cmd_ok(
        &["world", "train", "--data", s(&ds), "--resume", s(&last_ckpt), "--out", s(&run_dir)],
        "--epochs 2 --device cpu",
    );
    assert_match(&resumed, json!({"event": "done", "epochs_completed": 2}));

    let insp = cmd_ok(&["world", "inspect", s(&best_wt)], "");
    assert_match(
        &insp,
        json!({"task": "world", "kind": "weights", "scale": "folo-world-tiny", "image_size": [32, 32], "context_len": 2, "precision": "f32"}),
    );
    assert!(insp["params"].as_u64().unwrap() > 0 && insp["bytes"].as_u64().unwrap() > 0);

    let ev_ds = cmd_ok(
        &["world", "eval", "--model", s(&best_wt), "--data", s(&ds)],
        "--split val --horizon 2 --episodes 99 --denoise-steps 2 --device cpu --seed 42 --color-feedback --forecast-noise antithetic",
    );
    assert_match(
        &ev_ds,
        json!({"source": "dataset", "split": "val", "episodes": 1, "color_feedback":true, "forecast_noise":"antithetic"}),
    );
    assert!(varr(&ev_ds["report"]["rollout"]).len() == 2 && ev_ds["report"]["psnr_1step"].is_f64());

    let ev_env = cmd_ok(
        &["world", "eval", "--model", s(&best_wt)],
        "--env arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42 --motion-feedback",
    );
    assert_match(
        &ev_env,
        json!({"source": "env", "env": "arena", "episodes": 1,"color_feedback":false,"motion_feedback":true, "forecast_noise":"gaussian"}),
    );
    assert!(varr(&ev_env["report"]["rollout"]).len() == 2 && ev_env["entity_presence_recall"].is_f64());

    let bench = cmd_ok(
        &["world", "bench", "--model", s(&best_wt)],
        "--envs arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42",
    );
    assert!(
        (0.0..=100.0).contains(&bench["composite_score"].as_f64().unwrap())
            && varr(&bench["report"]["envs"]).len() == 1
            && bench["step_ms"].as_f64().unwrap() > 0.0
            && bench["fps"].as_f64().unwrap() > 0.0
            && vs(&bench["fingerprint"]).len() == 32
    );

    let filmstrip = dir.join("rollout_strip.png");
    let (rc, rlines, rerr) = cmd_json(
        &["world", "rollout", "--model", s(&best_wt), "--out", s(&filmstrip)],
        "--env arena --actions up,right,down --denoise-steps 2 --device cpu --seed 1",
    );
    assert_eq!(rc, 0, "{rerr}");
    assert_eq!(rlines.iter().filter(|v| v["event"] == "step").count(), 3);
    assert_match(
        rlines.last().unwrap(),
        json!({"event": "done", "steps": 3, "has_ground_truth": true, "filmstrip_size": [96, 64]}),
    );
    let img = image::open(&filmstrip).unwrap();
    assert_eq!((img.width(), img.height()), (96, 64));

    let r_ds = cmd_ok(
        &["world", "rollout", "--model", s(&best_wt), "--data", s(&ds)],
        "--split val --episode 0 --steps 2 --denoise-steps 2 --device cpu --color-feedback --forecast-noise zero",
    );
    assert_match(
        &r_ds,
        json!({"event": "done", "source": "dataset", "steps": 2,"color_feedback":true, "forecast_noise":"zero"}),
    );

    // Export f16 then round-trip to f32.
    let (f16_path, f32_path) = (dir.join("exported-f16.folo"), dir.join("exported-f32.folo"));
    for (src, dst, dt, fmt) in
        [(&last_ckpt, &f16_path, "f16", "folo-f16"), (&f16_path, &f32_path, "f32", "folo-f32")]
    {
        let exp =
            cmd_ok(&["world", "export", "--model", s(src), "--output", s(dst)], &format!("--dtype {dt}"));
        assert_match(&exp, json!({"format": fmt, "dtype": dt}));
        assert!(exp["bytes"].as_u64().unwrap() > 0 && dst.is_file());
        let insp_e = cmd_ok(&["world", "inspect", s(dst)], "");
        assert_match(&insp_e, json!({"precision": dt, "kind": "weights", "scale": "folo-world-tiny"}));
    }
}

#[test]
fn world_error_paths_and_exit_codes() {
    let dir = TestDir::new("cli-world-errors");
    let (missing_model, missing_data, det_model, non_world) =
        (dir.join("nope.folo"), dir.join("no_ds"), dir.join("detect.folo"), dir.join("not_a_world_ds"));
    save_tiny_model(&det_model, &["circle", "square"], Some(64), 0);
    std::fs::create_dir_all(&non_world).unwrap();

    let xdir_p = dir.join("x");
    let (mm, md, dm, nw, xdir) =
        (s(&missing_model), s(&missing_data), s(&det_model), s(&non_world), s(&xdir_p));
    for (prefix, flags, exit, code) in [
        (
            &["world", "synth", "--env", "bogus", "--out", xdir][..],
            "--episodes 2 --steps 4 --size 32",
            3,
            "world_env_not_found",
        ),
        (&["world", "eval", "--model", mm, "--env", "bogus"], "--device cpu", 3, "world_env_not_found"),
        (&["world", "bench", "--model", mm], "--envs bogus --device cpu", 3, "world_env_not_found"),
        (&["world", "rollout", "--model", mm, "--env", "bogus"], "--device cpu", 3, "world_env_not_found"),
        (&["world", "inspect", mm], "", 3, "world_model_not_found"),
        (&["world", "export", "--model", mm], "--dtype f16", 3, "world_model_not_found"),
        (&["world", "eval", "--model", mm, "--env", "arena"], "--device cpu", 3, "world_model_not_found"),
        (&["world", "stats", md], "", 3, "world_dataset_not_found"),
        (&["world", "check", md], "", 3, "world_dataset_not_found"),
        (&["world", "inspect", dm], "", 1, "invalid_weights"),
        (&["world", "export", "--model", dm], "--dtype f16", 1, "invalid_weights"),
        (
            &["world", "synth", "--env", "arena", "--out", xdir],
            "--episodes 0 --steps 4 --size 32",
            2,
            "invalid_config",
        ),
        (
            &["world", "synth", "--env", "arena", "--out", xdir],
            "--episodes 2 --steps 4 --size 32 --val-fraction 1.5",
            2,
            "invalid_config",
        ),
        (&["world", "train", "--data", md], "--size 17 --device cpu", 2, "invalid_config"),
        (&["world", "train", "--data", md], "--amp --device cpu", 4, "not_supported"),
        (&["world", "eval", "--model", mm], "", 2, "usage"),
        (&["world", "stats", nw], "", 1, "unknown_format"),
    ] {
        cmd_err(prefix, flags, exit, code);
    }

    let (ds, run_dir) = (dir.join("act_ds"), dir.join("act_run"));
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 6 --size 32 --policy random --val-fraction 0.0 --seed 1",
    );
    cmd_ok(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu",
    );
    let (model, ckpt) = (run_dir.join("weights/best.folo"), run_dir.join("weights/last.folo"));
    cmd_err(
        &["world", "rollout", "--model", s(&model)],
        "--env arena --actions 99 --device cpu",
        2,
        "invalid_action",
    );
    cmd_err(
        &["world", "train", "--data", s(&ds), "--out", s(&run_dir)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu",
        1,
        "output_exists",
    );
    cmd_err(
        &["world", "train", "--data", s(&ds)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --reward --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "train", "--data", s(&ds), "--resume", s(&ckpt)],
        "--epochs 2 --reward --done --device cpu",
        2,
        "invalid_config",
    );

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

    // Existing empty folder claimed by another writer must NOT be wiped by a losing synth.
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
    assert!(claimed.join(folo_data::unfinished::MARKER).is_file() && winner_file.is_file());

    // Continuous drive model: auto-bench, negative actions, out-of-bounds actions.
    let (drive_ds, drive_run) = (dir.join("drive_cont_ds"), dir.join("drive_cont_run"));
    cmd_ok(
        &["world", "synth", "--env", "drive", "--out", s(&drive_ds)],
        "--episodes 2 --steps 6 --size 32 --continuous --val-fraction 0.0 --seed 2",
    );
    cmd_ok(
        &["world", "train", "--data", s(&drive_ds), "--out", s(&drive_run)],
        "--scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu",
    );
    let dm_cont = drive_run.join("weights/best.folo");
    let db = cmd_ok(
        &["world", "bench", "--model", s(&dm_cont)],
        "--horizon 1 --episodes 1 --denoise-steps 1 --device cpu",
    );
    let benched: Vec<&str> = varr(&db["report"]["envs"]).iter().map(|e| vs(&e["env"])).collect();
    assert_eq!(benched, ["drive"]);
    cmd_err(
        &["world", "bench", "--model", s(&dm_cont)],
        "--envs arena --horizon 1 --episodes 1 --denoise-steps 1 --device cpu",
        2,
        "invalid_config",
    );
    assert_eq!(
        cmd_ok(
            &["world", "rollout", "--model", s(&dm_cont)],
            "--env drive --actions -0.5,0.2 --steps 2 --denoise-steps 1 --device cpu",
        )["steps"],
        2
    );
    cmd_err(
        &["world", "rollout", "--model", s(&dm_cont)],
        "--env drive --actions [[2.0,0.0]] --denoise-steps 1 --device cpu",
        2,
        "invalid_action",
    );

    // Repeating `--reward --done` when resuming a spec-1 checkpoint with legacy 0.5/0.5 weights succeeds.
    let (v1_ckpt, v1_out) = (dir.join("v1_reward_done_last.folo"), dir.join("v1_resume_out"));
    write_v1_reward_done_ckpt(&ds, &v1_ckpt);
    let res = cmd_ok(
        &["world", "train", "--data", s(&ds), "--resume", s(&v1_ckpt), "--out", s(&v1_out)],
        "--epochs 2 --reward --done --no-val --denoise-steps 1 --device cpu",
    );
    assert_eq!(res["epochs_completed"], 2);
}

fn write_v1_reward_done_ckpt(ds: &std::path::Path, ckpt: &std::path::Path) {
    use folo_data::world::{FrameNormalize, SequenceLoader, SequenceLoaderConfig, WorldDataset, open_world};
    use folo_world::{
        FlowObjectiveConfig, FlowWorldModel, WORLD_FORMAT_SPEC_V1, WorldActionConfig, WorldCheckpointParts,
        WorldModelConfig, WorldScale, WorldTrainConfig, WorldWeightsMeta, save_world_checkpoint,
    };
    let train_ds: std::sync::Arc<dyn WorldDataset> = std::sync::Arc::new(open_world(ds).unwrap().train);
    let mcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_reward_done(true);
    let legacy_flow: FlowObjectiveConfig =
        serde_json::from_str(r#"{"reward_loss_weight":0.5,"done_loss_weight":0.5}"#).unwrap();
    let tcfg = WorldTrainConfig {
        model: mcfg.clone(),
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
        ..Default::default()
    };
    let mut init_rng = folo_core::rng::Rng::seed(folo_data::mix_seed(&[42, 0x1717_0001]));
    let v1_model = FlowWorldModel::new_for_spec(mcfg.clone(), WORLD_FORMAT_SPEC_V1, &mut init_rng).unwrap();
    let ema = folo_nn::ModelEma::with_power(v1_model.clone_structure(43).unwrap(), &v1_model, tcfg.ema_power)
        .unwrap();
    let opt = tcfg.build_optimizer(&v1_model).unwrap();
    let loader = SequenceLoader::new(
        train_ds.clone(),
        SequenceLoaderConfig {
            batch_size: tcfg.batch_size,
            context_len: mcfg.context_len,
            rollout_len: 1,
            size: mcfg.image_size,
            u8_frames: false,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let sched = tcfg.build_schedule(loader.batches_per_epoch() as u64).unwrap();
    let meta = WorldWeightsMeta::new_with_spec(
        mcfg,
        WORLD_FORMAT_SPEC_V1,
        tcfg.sample.solver,
        tcfg.sample.num_steps,
        Some(train_ds.action_space().clone()),
    )
    .unwrap();
    let rng = folo_nn::io::RngState {
        seed: 42,
        streams: std::collections::BTreeMap::from([(
            "flow".into(),
            folo_core::rng::Rng::seed(folo_data::mix_seed(&[42, 0xF100_0001])),
        )]),
    };
    let train_json = serde_json::to_value(&tcfg).unwrap();
    save_world_checkpoint(
        ckpt,
        &WorldCheckpointParts {
            model: &v1_model,
            meta: &meta,
            ema: Some(&ema),
            optimizer: opt.as_ref(),
            schedule: &sched,
            scaler: None,
            rng: &rng,
            epoch: 1,
            best: Default::default(),
            best_from_val: false,
            train_config: &train_json,
            metrics: None,
        },
    )
    .unwrap();
}
