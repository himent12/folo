//! End-to-end integration tests for `folo world` (`envs`, `synth`, `stats`, `check`, `train`, `eval`,
//! `bench`, `rollout`, `export`, `inspect`) on deterministic CPU fixtures.

mod common;
#[path = "world/plan.rs"]
mod world_plan;
#[path = "world/ux.rs"]
mod world_ux;

use common::{
    Cli, assert_describe_words, assert_match, damage, events_of, save_tiny_model, varr, vf, vmap_str, vs, vu,
};
use serde_json::json;

#[test]
fn world_envs_and_describe() {
    let envs = Cli::bare().ok("world envs");
    assert_eq!(vmap_str(&envs["envs"], "id"), folo_data::world::ALL_ENV_NAMES);
    for e in varr(&envs["envs"]) {
        assert_match(e, json!({"default_resolution": 64, "default_steps": 32}));
        assert!(
            !vs(&e["description"]).is_empty() && vf(&e["fps"]) > 0.0 && e["action_space"]["kind"].is_string()
        );
    }
    for &(path, field, wants) in &[
        (&["world"][..], "subcommands", "envs synth stats check train eval bench rollout export inspect"),
        (
            &["world", "train"],
            "args",
            "self_forcing_steps self_forcing_ramp_epochs shortcut_weight shortcut_dt shortcut_fraction context_noise context_noise_prob schedule cfg cfg_rescale",
        ),
        (
            &["world", "eval"],
            "args",
            "eval_batch_size schedule cfg_rescale color_feedback motion_feedback forecast_noise",
        ),
        (&["world", "rollout"], "args", "schedule cfg_rescale color_feedback motion_feedback forecast_noise"),
    ] {
        assert_describe_words(path, field, wants);
    }
}

#[test]
fn world_synth_stats_check_packed_and_frames() {
    let t = Cli::new("cli-world-synth");
    for (name, env, fmt, policy, seed) in [
        ("arena_packed", "arena", "packed", "mixed", 7),
        ("breakout_frames", "breakout", "frames", "explore", 9),
    ] {
        let s_v = t.ok(&format!("world synth --env {env} --out @{name} --episodes 4 --steps 8 --size 32 --format {fmt} --policy {policy} --val-fraction 0.25 --seed {seed}"));
        assert_match(
            &s_v,
            json!({"event": "done", "format": fmt, "environment": env, "episodes": {"train": 3, "val": 1}}),
        );
        assert!(t.join(name).join("world.yaml").is_file());
        let st = t.ok(&format!("world stats @{name}"));
        assert_match(
            &st,
            json!({"storage": fmt, "splits": {"train": 3, "val": 1}, "stats": {"total_episodes": 4}}),
        );
        assert!(st["action_space"]["kind"] == "discrete" && vu(&st["stats"]["total_frames"]) >= 8);
        let ck = t.ok(&format!("world check @{name}"));
        assert_match(&ck, json!({"ok": true, "counts": {"error": 0}, "episodes_checked": 4}));
    }
    t.exists("world synth --env arena --out @arena_packed --episodes 2 --steps 4 --size 32");

    std::fs::create_dir_all(t.join("broken_ds")).unwrap();
    std::fs::write(t.join("broken_ds/world.yaml"), "not_valid_world_manifest: true\n").unwrap();
    t.err(1, "dataset_issues", "world check @broken_ds");
}

#[test]
fn world_train_inspect_eval_bench_rollout_export_end_to_end() {
    let t = Cli::new("cli-world-e2e");
    t.ok("world synth --env arena --out @arena_ds --episodes 4 --steps 8 --size 32 --format packed --policy random --val-fraction 0.25 --seed 3");

    let lines = t.lines("world train --data @arena_ds --out @run --scale tiny --epochs 1 --batch 8 --size 32 --context 2 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 5");
    assert!(lines.iter().any(|v| v["event"] == "step") && lines.iter().any(|v| v["event"] == "epoch"));
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "status": "completed", "epochs_completed": 1}),
    );
    assert_eq!(lines.last().unwrap()["scale"], "folo-world-tiny");
    assert!(t.join("run/weights/last.folo").is_file() && t.join("run/weights/best.folo").is_file());

    let res = t.ok(
        "world train --data @arena_ds --resume @run/weights/last.folo --out @run --epochs 2 --device cpu",
    );
    assert_match(&res, json!({"event": "done", "epochs_completed": 2}));
    let insp = t.ok("world inspect @run/weights/best.folo");
    assert_match(
        &insp,
        json!({"task": "world", "kind": "weights", "scale": "folo-world-tiny", "image_size": [32, 32]}),
    );
    assert!(
        insp["context_len"] == 2
            && insp["precision"] == "f32"
            && vu(&insp["params"]) > 0
            && vu(&insp["bytes"]) > 0
    );

    let ev_ds = t.ok("world eval --model @run/weights/best.folo --data @arena_ds --split val --horizon 2 --episodes 99 --denoise-steps 2 --device cpu --seed 42 --color-feedback --forecast-noise antithetic");
    assert_match(&ev_ds, json!({"source": "dataset", "split": "val", "episodes": 1, "color_feedback": true}));
    assert!(
        ev_ds["forecast_noise"] == "antithetic"
            && varr(&ev_ds["report"]["rollout"]).len() == 2
            && ev_ds["report"]["psnr_1step"].is_f64()
    );

    let ev_env = t.ok("world eval --model @run/weights/best.folo --env arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42 --motion-feedback");
    assert_match(&ev_env, json!({"source": "env", "env": "arena", "episodes": 1, "color_feedback": false}));
    assert!(ev_env["motion_feedback"] == true && ev_env["forecast_noise"] == "gaussian");
    assert!(varr(&ev_env["report"]["rollout"]).len() == 2 && ev_env["entity_presence_recall"].is_f64());

    let bench = t.ok("world bench --model @run/weights/best.folo --envs arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42");
    assert!(
        (0.0..=100.0).contains(&vf(&bench["composite_score"])) && varr(&bench["report"]["envs"]).len() == 1
    );
    assert!(vf(&bench["step_ms"]) > 0.0 && vf(&bench["fps"]) > 0.0 && vs(&bench["fingerprint"]).len() == 32);

    let rlines = t.lines("world rollout --model @run/weights/best.folo --out @rollout_strip.png --env arena --actions up,right,down --denoise-steps 2 --device cpu --seed 1");
    assert_eq!(events_of(&rlines, "step").len(), 3);
    assert_match(rlines.last().unwrap(), json!({"event": "done", "steps": 3, "has_ground_truth": true}));
    assert_eq!(rlines.last().unwrap()["filmstrip_size"], json!([96, 64]));
    let img = image::open(t.join("rollout_strip.png")).unwrap();
    assert_eq!((img.width(), img.height()), (96, 64));

    let rd = t.ok("world rollout --model @run/weights/best.folo --data @arena_ds --split val --episode 0 --steps 2 --denoise-steps 2 --device cpu --color-feedback --forecast-noise zero");
    assert_match(&rd, json!({"event": "done", "source": "dataset", "steps": 2, "color_feedback": true}));
    assert_eq!(rd["forecast_noise"], "zero");

    for (src, dst, dt, fmt) in [
        ("@run/weights/last.folo", "exported-f16.folo", "f16", "folo-f16"),
        ("@exported-f16.folo", "exported-f32.folo", "f32", "folo-f32"),
    ] {
        let exp = t.ok(&format!("world export --model {src} --output @{dst} --dtype {dt}"));
        assert_match(&exp, json!({"format": fmt, "dtype": dt}));
        assert!(vu(&exp["bytes"]) > 0 && t.join(dst).is_file());
        let inf = t.ok(&format!("world inspect @{dst}"));
        assert_match(&inf, json!({"precision": dt, "kind": "weights", "scale": "folo-world-tiny"}));
    }

    // An export reads the averaged weights, so only damage in those stops it.
    let (last, bad) = (t.join("run/weights/last.folo"), t.join("bad.folo"));
    std::fs::copy(&last, &bad).unwrap();
    damage(&bad, "cond_embed.action.emb.weight");
    t.ok("world export --model @bad.folo --output @from-averaged.folo");
    damage(&bad, "ema.cond_embed.action.emb.weight");
    let says = "bad.folo does not match its checksum: it is damaged";
    t.err_msg(1, "invalid_weights", says, "world export --model @bad.folo --output @from-bad.folo");
    assert!(!t.join("from-bad.folo").exists());
}

#[test]
fn world_error_paths_and_exit_codes() {
    let t = Cli::new("cli-world-errors");
    save_tiny_model(&t.join("detect.folo"), &["circle", "square"], Some(64), 0);
    std::fs::create_dir_all(t.join("not_a_world_ds")).unwrap();
    t.errs(&[
        (3, "world_env_not_found", "world synth --env bogus --out @x --episodes 2 --steps 4 --size 32"),
        (3, "world_env_not_found", "world eval --model @nope.folo --env bogus --device cpu"),
        (3, "world_env_not_found", "world bench --model @nope.folo --envs bogus --device cpu"),
        (3, "world_env_not_found", "world rollout --model @nope.folo --env bogus --device cpu"),
        (3, "world_model_not_found", "world inspect @nope.folo"),
        (3, "world_model_not_found", "world export --model @nope.folo --dtype f16"),
        (3, "world_model_not_found", "world eval --model @nope.folo --env arena --device cpu"),
        (3, "world_dataset_not_found", "world stats @no_ds"),
        (3, "world_dataset_not_found", "world check @no_ds"),
        (1, "invalid_weights", "world inspect @detect.folo"),
        (1, "invalid_weights", "world export --model @detect.folo --dtype f16"),
        (2, "invalid_config", "world synth --env arena --out @x --episodes 0 --steps 4 --size 32"),
        (
            2,
            "invalid_config",
            "world synth --env arena --out @x --episodes 2 --steps 4 --size 32 --val-fraction 1.5",
        ),
        (2, "invalid_config", "world train --data @no_ds --size 17 --device cpu"),
        (4, "not_supported", "world train --data @no_ds --amp --device cpu"),
        (2, "usage", "world eval --model @nope.folo"),
        (1, "unknown_format", "world stats @not_a_world_ds"),
    ]);

    t.ok("world synth --env arena --out @act_ds --episodes 2 --steps 6 --size 32 --policy random --val-fraction 0.0 --seed 1");
    t.ok("world train --data @act_ds --out @act_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu");
    t.ok("world synth --env arena --out @short_val_ds --episodes 4 --steps 4 --size 32 --val-fraction 0.25 --seed 1");
    t.errs(&[
        (2, "invalid_action", "world rollout --model @act_run/weights/best.folo --env arena --actions 99 --device cpu"),
        (1, "output_exists", "world train --data @act_ds --out @act_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu"),
        (2, "invalid_config", "world train --data @act_ds --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --reward --device cpu"),
        (2, "invalid_config", "world train --data @act_ds --resume @act_run/weights/last.folo --epochs 2 --reward --done --device cpu"),
        (2, "invalid_config", "world train --data @short_val_ds --scale tiny --epochs 1 --batch 4 --size 32 --context 4 --eval-every 1 --eval-horizon 8 --device cpu"),
    ]);

    let claimed = t.join("claimed_empty");
    let _winner = folo_data::unfinished::claim(&claimed).unwrap();
    let winner_file = claimed.join("world.yaml");
    std::fs::write(&winner_file, "# winner in progress\n").unwrap();
    t.exists("world synth --env arena --out @claimed_empty --episodes 2 --steps 4 --size 32");
    assert!(claimed.join(folo_data::unfinished::MARKER).is_file() && winner_file.is_file());

    t.ok("world synth --env drive --out @drive_cont_ds --episodes 2 --steps 6 --size 32 --continuous --val-fraction 0.0 --seed 2");
    t.ok("world train --data @drive_cont_ds --out @drive_cont_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu");
    let db = t.ok("world bench --model @drive_cont_run/weights/best.folo --horizon 1 --episodes 1 --denoise-steps 1 --device cpu");
    assert_eq!(vmap_str(&db["report"]["envs"], "env"), ["drive"]);
    t.bad("world bench --model @drive_cont_run/weights/best.folo --envs arena --horizon 1 --episodes 1 --denoise-steps 1 --device cpu");
    let cr = t.ok("world rollout --model @drive_cont_run/weights/best.folo --env drive --actions -0.5,0.2 --steps 2 --denoise-steps 1 --device cpu");
    assert_eq!(cr["steps"], 2);
    t.err(2, "invalid_action", "world rollout --model @drive_cont_run/weights/best.folo --env drive --actions [[2.0,0.0]] --denoise-steps 1 --device cpu");

    write_v1_reward_done_ckpt(&t.join("act_ds"), &t.join("v1_reward_done_last.folo"));
    let v1r = t.ok("world train --data @act_ds --resume @v1_reward_done_last.folo --out @v1_resume_out --epochs 2 --reward --done --no-val --denoise-steps 1 --device cpu");
    assert_eq!(v1r["epochs_completed"], 2);
}

fn write_v1_reward_done_ckpt(ds: &std::path::Path, ckpt: &std::path::Path) {
    use folo_data::world::{FrameNormalize, SequenceLoader, SequenceLoaderConfig, WorldDataset, open_world};
    use folo_world::{
        FlowWorldModel, WORLD_FORMAT_SPEC_V1, WorldActionConfig, WorldCheckpointParts, WorldModelConfig,
        WorldScale, WorldTrainConfig, WorldWeightsMeta, save_world_checkpoint,
    };
    let train_ds: std::sync::Arc<dyn WorldDataset> = std::sync::Arc::new(open_world(ds).unwrap().train);
    let act = WorldActionConfig::Discrete { num_actions: 9 };
    let mcfg = WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, act).with_reward_done(true);
    let tcfg = WorldTrainConfig {
        model: mcfg.clone(),
        flow: serde_json::from_str(r#"{"reward_loss_weight":0.5,"done_loss_weight":0.5}"#).unwrap(),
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
