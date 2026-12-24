//! End-to-end integration tests for `folo omni` (`synth`, `train`, `detect`, `rollout`, `plan`,
//! `bench`, `export`) and `folo describe omni` on deterministic CPU (`tiny-test`, `32x32`) fixtures.

#[path = "omni/adaptive_crops.rs"]
mod adaptive_crops;
mod common;
#[path = "omni/diagnose.rs"]
mod diagnose;
#[path = "omni/latent.rs"]
mod latent;
#[path = "omni/p2_head.rs"]
mod p2_head;
#[path = "omni/stream.rs"]
mod stream;
#[path = "omni/sub_stride.rs"]
mod sub_stride;
#[path = "omni/temporal_confidence.rs"]
mod temporal_confidence;

use std::path::Path;

use common::{
    assert_describe_has, assert_match, cmd_err, cmd_json, cmd_ok, s, save_tiny_omni, synth_cli, varr, vs,
    write_rgb,
};
use folo_api::{OmniEvalReport, OmniRealWorldScorecard};
use folo_core::rng::Rng;
use folo_data::world::{WorldBoxSidecar, open_world};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;
use serde_json::json;

fn tiny_omni(path: &Path, env: &str, ctx: usize) {
    let _ = save_tiny_omni(path, env, ctx, false, true, false, None, 7);
}

#[test]
fn describe_omni_covers_every_subcommand_and_flag() {
    assert_describe_has(
        &["omni"],
        "subcommands",
        &[
            "synth",
            "train",
            "rl-train",
            "rl-fit",
            "detect",
            "diagnose",
            "rollout",
            "plan",
            "bench",
            "readiness",
            "export",
        ],
    );
    assert_describe_has(
        &["omni", "readiness"],
        "args",
        &["baseline", "weights", "env", "episodes", "seed", "conf", "iou", "device", "out"],
    );
    let train = assert_describe_has(
        &["omni", "train"],
        "args",
        &[
            "dataset",
            "output",
            "scale",
            "mode",
            "device",
            "steps",
            "batch",
            "lr",
            "resume",
            "transfer_from",
            "rare_class_oversample",
            "sota",
            "motion_flow_weight",
            "jepa_cosine_weight",
            "jepa_use_ema_target",
            "no_jepa_use_ema_target",
            "context_corrupt_prob",
            "freeze_encoder_epochs",
            "encoder_lr_scale",
            "dynamics_lr_scale",
            "best_metric",
            "aux_vision",
            "aux_vision_every",
            "aux_vision_weight",
            "vae",
            "p2_head",
            "seed",
            "amp",
        ],
    );
    let detect = assert_describe_has(
        &["omni", "detect"],
        "args",
        &[
            "model",
            "vae",
            "image",
            "frames",
            "stdin_rgb24",
            "reset_tags",
            "dataset",
            "predictive_fusion",
            "anticipate",
            "no_anticipate",
            "temporal_confidence",
            "conf",
            "iou",
            "device",
        ],
    );
    assert_describe_has(
        &["omni", "rollout"],
        "args",
        &[
            "model",
            "vae",
            "env",
            "image",
            "dataset",
            "device",
            "color_feedback",
            "motion_feedback",
            "forecast_noise",
            "refine_forecast_boxes",
        ],
    );
    assert_describe_has(
        &["omni", "plan"],
        "args",
        &[
            "model",
            "vae",
            "strategy",
            "horizon",
            "samples",
            "objectives",
            "policy",
            "policy_prior_fraction",
            "policy_prior_weight",
            "env",
            "image",
            "device",
        ],
    );
    assert_describe_has(
        &["omni", "rl-fit"],
        "args",
        &["weights", "vae", "dataset", "output", "device", "tensor_cores"],
    );
    assert_describe_has(
        &["omni", "rl-train"],
        "args",
        &[
            "weights",
            "vae",
            "dataset",
            "output",
            "resume",
            "objectives",
            "iterations",
            "batch_size",
            "horizon",
            "gamma",
            "lambda",
            "actor_lr",
            "critic_lr",
            "offline_critic_weight",
            "bc_weight",
            "steps",
            "solver",
            "hidden_dim",
            "critics",
            "amp",
            "no_amp",
            "seed",
            "device",
        ],
    );
    let bench = assert_describe_has(
        &["omni", "bench"],
        "args",
        &["model", "vae", "env", "episodes", "horizon", "eval_autonomous", "eval_passive_stress"],
    );
    let diagnose = assert_describe_has(
        &["omni", "diagnose"],
        "args",
        &[
            "model",
            "vae",
            "dataset",
            "split",
            "conf",
            "nms_conf",
            "iou",
            "max_det",
            "center_radius",
            "nwd_scale",
            "iou_alpha",
            "stal_min_px",
            "min_box_size",
            "nwd_weight",
            "batch",
            "max_images",
            "device",
            "out",
        ],
    );
    let arg = |d: &serde_json::Value, n: &str| {
        varr(&d["args"]).iter().find(|a| vs(&a["name"]) == n).unwrap().clone()
    };
    assert_match(&arg(&diagnose, "nwd_scale"), json!({"bounds": {"exclusive_minimum": 0.0}}));
    assert_match(&arg(&diagnose, "stal_min_px"), json!({"bounds": {"minimum": 0.0}}));
    assert_match(&arg(&diagnose, "batch"), json!({"bounds": {"minimum": 1}}));
    assert_match(&arg(&train, "rare_class_oversample"), json!({"bounds": {"minimum": 1, "maximum": 16}}));
    assert_match(&arg(&train, "dfl_margin"), json!({"bounds": {"minimum": 0, "maximum": 4}}));
    assert_match(&arg(&train, "mal_gamma"), json!({"bounds": {"minimum": 0.0, "maximum": 5.0}}));
    assert_match(&arg(&train, "box_nwd_weight"), json!({"bounds": {"minimum": 0.0, "maximum": 1.0}}));
    assert_match(&arg(&train, "tal_nwd_weight"), json!({"bounds": {"minimum": 0.0, "maximum": 1.0}}));
    assert_match(&arg(&detect, "reset_tags"), json!({"requires": ["--stdin-rgb24"]}));
    for (desc, name) in [
        (&train, "val_every"),
        (&detect, "anticipate"),
        (&bench, "counterfactual_pairs"),
        (&bench, "mpc_episodes"),
    ] {
        assert_eq!(arg(desc, name)["bounds"]["minimum"], 0, "minimum: 0 for {name}");
    }
}

#[test]
fn rl_fit_protects_loose_recordings_before_creating_output_directories() {
    let dir = TestDir::new("cli-omni-fit-recordings");
    let ds = dir.join("replay");
    let model = dir.join("world.folo");
    tiny_omni(&model, "arena", 2);
    cmd_ok(
        &["world", "synth", "--env", "arena", "--out", s(&ds)],
        "--format frames --episodes 2 --steps 2 --size 32 --val-fraction 0",
    );
    let data = open_world(&ds).unwrap();
    let steps = data.loose_episode_files().find(|p| p.ends_with("steps.jsonl")).unwrap();
    let reject = |output: &Path| {
        cmd_err(
            &["omni", "rl-fit", "--weights", s(&model), "--dataset", s(&ds), "--output", s(output)],
            "--device cpu",
            2,
            "usage",
        );
    };
    reject(steps);
    let policies = ds.join("episodes/train/policies");
    reject(&policies.join("actor.folo"));
    assert!(!policies.exists());
    #[cfg(unix)]
    {
        let external = dir.join("recording.jsonl");
        std::fs::rename(steps, &external).unwrap();
        std::os::unix::fs::symlink(&external, steps).unwrap();
        reject(&external);
    }
    assert_eq!(open_world(&ds).unwrap().split_sizes(), [2, 0, 0]);
}

#[test]
fn omni_synth_generates_box_annotated_dataset() {
    let dir = TestDir::new("cli-omni-synth");
    let ds = dir.join("arena_omni");
    let done = cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 6 --size 32 --val-fraction 0.25 --seed 3",
    );
    assert_match(
        &done,
        json!({"event": "done", "environment": "arena", "include_boxes": true, "episodes": {"train": 3, "val": 1}}),
    );
    for k in ["total", "train", "val"] {
        assert!(done["boxes"][k].as_u64().unwrap() > 0);
    }
    assert_eq!(varr(&done["classes"]).len(), 4);
    for f in ["world.yaml", "train_boxes.json", "val_boxes.json"] {
        assert!(ds.join(f).is_file(), "missing {f}");
    }
    cmd_err(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 4 --size 32",
        1,
        "output_exists",
    );
}

#[test]
fn omni_train_joint_resume_transfer_and_modes() {
    let dir = TestDir::new("cli-omni-train");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 5 --size 32 --val-fraction 0.34 --seed 11",
    );

    let run1 = dir.join("run_joint");
    let (code, lines, stderr) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run1)],
        "--scale tiny-test --mode joint --device cpu --steps 2 --batch 2 --context 2 --lr 0.001 --seed 1 --no-ema",
    );
    assert_eq!(code, 0, "{stderr}");
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "status": "completed", "mode": "joint", "scale": "folo-omni-tiny", "steps_completed": 2}),
    );
    let (last_ckpt, best_weights) = (run1.join("weights/last.folo"), run1.join("weights/best.folo"));
    assert!(last_ckpt.is_file() && best_weights.is_file());
    let best_before_resume = std::fs::read(&best_weights).unwrap();

    // Resume in place: step reports 1/1 (total 3) and preserves existing best.folo.
    let (rc, res_lines, res_err) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run1), "--resume", s(&last_ckpt)],
        "--device cpu --steps 1",
    );
    assert_eq!(rc, 0, "{res_err}");
    assert_match(
        res_lines.iter().find(|v| v["event"] == "step").unwrap(),
        json!({"step": 1, "target_steps": 1, "total_step": 3}),
    );
    assert_match(res_lines.last().unwrap(), json!({"event": "done", "steps_completed": 3}));
    assert_eq!(std::fs::read(&best_weights).unwrap(), best_before_resume);

    // Short validation split fails upfront BEFORE creating --output.
    let (short_ds, uncreated) = (dir.join("short_arena"), dir.join("should_not_exist"));
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&short_ds)],
        "--episodes 2 --steps 2 --size 32 --val-fraction 0.5 --seed 12",
    );
    cmd_err(
        &["omni", "train", "--dataset", s(&short_ds), "--output", s(&uncreated)],
        "--scale tiny-test --mode joint --device cpu --epochs 1 --batch 2 --context 2 --val-every 1 --no-ema",
        2,
        "invalid_config",
    );
    assert!(!uncreated.exists());

    // Transfer-from warm start in world-self-supervised mode.
    let ss = cmd_ok(
        &[
            "omni",
            "train",
            "--dataset",
            s(&ds),
            "--output",
            s(&dir.join("run_ss")),
            "--transfer-from",
            s(&best_weights),
        ],
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema",
    );
    assert_match(&ss, json!({"event": "done", "mode": "world_self_supervised"}));
    assert!(ss["transfer"]["loaded"].as_u64().unwrap() > 0);

    // Vision-only mode with non-square canvas on tiny YOLO dataset.
    let yolo_ds = dir.join("yolo_ds");
    synth_cli(&yolo_ds, 4, 32, "--val-frac 0.25 --seed 5");
    let vis = cmd_ok(
        &["omni", "train", "--dataset", s(&yolo_ds), "--output", s(&dir.join("run_vis"))],
        "--scale tiny-test --mode vision-only --device cpu --steps 1 --batch 2 --size 64x32 --context 2 --no-ema",
    );
    assert_match(&vis, json!({"event": "done", "mode": "vision_only", "steps_completed": 1}));
}

#[test]
fn omni_train_rare_class_oversample_epochs_steps_and_resume() {
    let dir = TestDir::new("cli-omni-rare-os");
    let ds = dir.join("imbalanced_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 5 --size 32 --val-fraction 0.0 --seed 21",
    );

    let sidecar_path = ds.join("train_boxes.json");
    let mut sidecar: WorldBoxSidecar =
        serde_json::from_str(&std::fs::read_to_string(&sidecar_path).unwrap()).unwrap();
    let first_ep = sidecar.episodes.keys().next().unwrap().clone();
    for (ep_id, frames) in &mut sidecar.episodes {
        for (fi, boxes) in frames.iter_mut().enumerate() {
            boxes.clear();
            boxes.push(folo_data::world::FrameBox { class_id: 0, cx: 0.3, cy: 0.3, w: 0.2, h: 0.2 });
            if ep_id == &first_ep && fi == 2 {
                boxes.push(folo_data::world::FrameBox { class_id: 1, cx: 0.7, cy: 0.7, w: 0.2, h: 0.2 });
            }
        }
    }
    std::fs::write(&sidecar_path, serde_json::to_string(&sidecar).unwrap()).unwrap();

    for bad in ["0", "17"] {
        cmd_err(
            &["omni", "train", "--dataset", s(&ds)],
            &format!("--scale tiny-test --device cpu --steps 1 --rare-class-oversample {bad}"),
            2,
            "invalid_config",
        );
    }

    let base = "--scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --no-ema --no-val --seed 3";
    let ep1 = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&dir.join("run_ep_1"))],
        &format!("{base} --rare-class-oversample 1"),
    );
    let ep4 = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&dir.join("run_ep_4"))],
        &format!("{base} --rare-class-oversample 4"),
    );
    assert_eq!((&ep1["rare_class_oversample"], &ep4["rare_class_oversample"]), (&json!(1), &json!(4)));
    assert!(ep4["steps_completed"].as_u64().unwrap() > ep1["steps_completed"].as_u64().unwrap());

    let run_st = dir.join("run_steps");
    let st = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_st)],
        "--scale tiny-test --mode joint --device cpu --steps 2 --batch 4 --context 2 --rare-class-oversample 4 --no-ema --seed 3",
    );
    assert_match(&st, json!({"rare_class_oversample": 4, "steps_completed": 2}));
    let st_ckpt = run_st.join("weights/last.folo");
    let res_args = ["omni", "train", "--dataset", s(&ds), "--output", s(&run_st), "--resume", s(&st_ckpt)];
    cmd_err(&res_args, "--device cpu --steps 1 --rare-class-oversample 2", 2, "invalid_config");
    assert_match(
        &cmd_ok(&res_args, "--device cpu --steps 1 --rare-class-oversample 4"),
        json!({"rare_class_oversample": 4, "steps_completed": 3}),
    );
    assert_match(
        &cmd_ok(&res_args, "--device cpu --steps 1"),
        json!({"rare_class_oversample": 4, "steps_completed": 4}),
    );

    // Resuming grad_accum_steps=2 via --steps 1 matches OmniTrainer::run_steps(1) bit-for-bit.
    let train_ds: std::sync::Arc<dyn folo_data::world::WorldDataset> =
        std::sync::Arc::new(open_world(&ds).unwrap().train);
    let act_cfg = WorldActionConfig::from_action_space(train_ds.action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], sidecar.classes.len(), 2, act_cfg)
        .with_class_names(sidecar.classes)
        .with_reward_done(true);
    let run_ga = dir.join("run_grad_accum");
    let ga_cfg = OmniTrainConfig {
        mode: folo_api::OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 4,
        grad_accum_steps: 2,
        rare_class_oversample: 4,
        use_ema: false,
        val_every: 0,
        seed: 5,
        device: folo_core::Device::Cpu,
        ..OmniTrainConfig::default()
    };
    let mut ga_trainer = OmniTrainer::new_world(
        FoloOmniModel::new(mcfg, &mut Rng::seed(5)).unwrap(),
        std::sync::Arc::clone(&train_ds),
        None,
        ga_cfg,
        Some(run_ga.clone()),
    )
    .unwrap();
    let steps_before = ga_trainer.train_epoch(0, None).unwrap().unwrap().steps_completed;
    drop(ga_trainer);
    let ga_ckpt = run_ga.join("weights/last.folo");

    let mut ref_trainer = OmniTrainer::resume(&ga_ckpt, train_ds, None, None).unwrap();
    let ref_out = ref_trainer.run_steps(1, None, None).unwrap();
    assert_eq!((ref_out.steps_completed, ref_out.steps_skipped), (steps_before + 1, 0));

    let (ga_code, ga_lines, ga_err) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_ga), "--resume", s(&ga_ckpt)],
        "--device cpu --steps 1",
    );
    assert_eq!(ga_code, 0, "{ga_err}");
    let step_evs: Vec<_> = ga_lines.iter().filter(|v| v["event"] == "step").collect();
    assert_eq!(step_evs.len(), 1);
    assert_match(step_evs[0], json!({"total_step": steps_before + 1, "skipped": false}));
    assert_match(ga_lines.last().unwrap(), json!({"steps_completed": steps_before + 1, "steps_skipped": 0}));

    let cli_file = folo_nn::io::FoloFile::open(&ga_ckpt).unwrap();
    for nt in folo_nn::Module::named_tensors(ref_trainer.model()) {
        let bits = |t: &folo_core::Tensor| {
            t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        assert_eq!(bits(&cli_file.tensor(&nt.name).unwrap()), bits(&nt.tensor), "weight `{}`", nt.name);
    }
}

#[test]
fn omni_detect_single_temporal_and_anticipate() {
    let dir = TestDir::new("cli-omni-detect");
    let model = dir.join("tiny_omni.folo");
    tiny_omni(&model, "arena", 2);

    let img = dir.join("frame.png");
    write_rgb(&img, 32, 32, [40, 180, 220]);
    let single = cmd_ok(
        &["omni", "detect", "--model", s(&model), "--image", s(&img)],
        "--conf 0.25 --iou 0.7 --device cpu",
    );
    assert_match(&single, json!({"event": "done", "mode": "single", "frames": 1}));
    assert!(single["detections"].is_array());

    let frames_dir = dir.join("frames");
    write_rgb(&frames_dir.join("0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&frames_dir.join("0001.png"), 32, 32, [35, 130, 210]);
    let (code, lines, stderr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--predictive-fusion on --anticipate 2 --actions 1,2 --device cpu",
    );
    assert_eq!(code, 0, "{stderr}");
    let fe: Vec<_> = lines.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!((fe.len(), &fe[0]["used_prior"], &fe[1]["used_prior"]), (2, &json!(false), &json!(true)));
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "mode": "temporal", "predictive_fusion": true}));
    assert_eq!(varr(&done["anticipated"]).len(), 2);

    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.5 --seed 2",
    );
    let ep_det = cmd_ok(
        &["omni", "detect", "--model", s(&model), "--dataset", s(&ds)],
        "--split val --episode 0 --max-frames 3 --predictive-fusion off --device cpu",
    );
    assert_match(&ep_det, json!({"event": "done", "predictive_fusion": false, "frames": 3}));

    // Non-model-sized image (64x48 on 32x32 model): single and temporal emit identical scaled boxes.
    let rect_img = dir.join("rect_64x48.png");
    write_rgb(&rect_img, 64, 48, [80, 140, 200]);
    let (sc, sl, se) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--image", s(&rect_img)],
        "--conf 0.001 --iou 0.7 --device cpu",
    );
    let (tc, tl, te) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--image", s(&rect_img)],
        "--anticipate 1 --conf 0.001 --iou 0.7 --device cpu",
    );
    assert!(sc == 0 && tc == 0, "{se}\n{te}");
    let sf = sl.iter().find(|v| v["event"] == "frame").unwrap();
    let tf = tl.iter().find(|v| v["event"] == "frame").unwrap();
    let ta = tl.iter().find(|v| v["event"] == "anticipate").unwrap();
    assert_eq!(
        (&sf["image"], &tf["image"], &ta["image"]),
        (&json!([64, 48]), &json!([64, 48]), &json!([64, 48]))
    );
    assert_eq!(sf["detections"], tf["detections"]);
    let dets = varr(&sf["detections"]);
    assert!(!dets.is_empty());
    let mut scaled_beyond_32 = false;
    for b in dets {
        let (x1, y1, x2, y2) = (
            b["x1"].as_f64().unwrap(),
            b["y1"].as_f64().unwrap(),
            b["x2"].as_f64().unwrap(),
            b["y2"].as_f64().unwrap(),
        );
        assert!((0.0..=64.0).contains(&x1) && (0.0..=64.0).contains(&x2));
        assert!((0.0..=48.0).contains(&y1) && (0.0..=48.0).contains(&y2));
        scaled_beyond_32 |= x2 > 32.0 || y2 > 32.0;
    }
    assert!(scaled_beyond_32);

    // Calibrated `.folo` weights wire `meta.calibration` through `anticipate_calibrated`, populating
    // `uncertainty` on both NDJSON `anticipate` events and `done.anticipated[*]`, while uncalibrated
    // weights omit it cleanly.
    assert!(ta.get("uncertainty").is_none(), "uncalibrated weights must omit anticipate.uncertainty");
    let (cal_model_p, _space) = {
        let p = dir.join("tiny_omni_calibrated.folo");
        let (cfg, space) = save_tiny_omni(&p, "arena", 2, false, true, false, None, 7);
        let m = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(7)).unwrap();
        let cal = folo_omni::OmniCalibration {
            cls_temperature: 1.5,
            horizon_decay_lambda: 0.25,
            ..folo_omni::OmniCalibration::default()
        };
        let meta = folo_omni::OmniWeightsMeta::new(cfg, folo_world::OdeSolver::Euler, 1, Some(space.clone()))
            .unwrap()
            .with_calibration(cal)
            .unwrap();
        folo_omni::save_omni_weights(&p, &m, &meta, None).unwrap();
        (p, space)
    };
    let (cc, cl, ce) = cmd_json(
        &["omni", "detect", "--model", s(&cal_model_p), "--image", s(&img)],
        "--anticipate 2 --conf 0.001 --iou 0.7 --device cpu",
    );
    assert_eq!(cc, 0, "{ce}");
    let ant_evs: Vec<_> = cl.iter().filter(|v| v["event"] == "anticipate").collect();
    assert_eq!(ant_evs.len(), 2);
    let r1 = ant_evs[0]["uncertainty"]["reliability"].as_f64().expect("h=1 anticipate uncertainty");
    let r2 = ant_evs[1]["uncertainty"]["reliability"].as_f64().expect("h=2 anticipate uncertainty");
    assert!((r1 - 1.0).abs() < 1e-4, "expected h=1 reliability ~1.0, got {r1}");
    assert!((r2 - (-0.25f64).exp()).abs() < 1e-4, "expected h=2 reliability ~exp(-0.25), got {r2}");
    let cal_done = cl.last().unwrap();
    let cal_ant = varr(&cal_done["anticipated"]);
    assert_eq!(cal_ant.len(), 2);
    assert!((cal_ant[0]["uncertainty"]["reliability"].as_f64().unwrap() - r1).abs() < 1e-6);
    assert!((cal_ant[1]["uncertainty"]["reliability"].as_f64().unwrap() - r2).abs() < 1e-6);
}

#[test]
fn omni_rollout_env_and_image_with_saved_frames() {
    let dir = TestDir::new("cli-omni-rollout");
    let model = dir.join("tiny_omni.folo");
    tiny_omni(&model, "arena", 2);

    let (code, lines, stderr) = cmd_json(
        &["omni", "rollout", "--model", s(&model), "--env", "arena"],
        "--actions 1,2,3 --horizon 3 --solver heun --denoise-steps 1 --device cpu",
    );
    assert_eq!(code, 0, "{stderr}");
    let steps: Vec<_> = lines.iter().filter(|v| v["event"] == "step").collect();
    assert_eq!(steps.len(), 3);
    for st in steps {
        assert!(
            st["anticipated_detections"].is_array()
                && st["reward"].is_number()
                && st["done"].is_string()
                && st["psnr"].is_number()
        );
    }
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "solver": "heun", "horizon": 3}));
    assert!(done["fps"].as_f64().unwrap() > 0.0);

    let (img, out_dir) = (dir.join("seed.png"), dir.join("pred_frames"));
    write_rgb(&img, 32, 32, [20, 60, 100]);
    let img_args = ["omni", "rollout", "--model", s(&model), "--image", s(&img), "--out-dir", s(&out_dir)];
    let done_img = cmd_ok(
        &img_args,
        "--actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu --color-feedback --forecast-noise antithetic",
    );
    assert_eq!(done_img["color_feedback"], true);
    assert_eq!(done_img["motion_feedback"], false);
    cmd_err(&img_args, "--actions 0 --horizon 1 --motion-feedback --color-feedback", 2, "usage");
    assert_eq!(done_img["forecast_noise"], "antithetic");
    assert_eq!((&done_img["event"], varr(&done_img["saved_frames"]).len()), (&json!("done"), 2));
    assert!(out_dir.join("step_0001.png").is_file() && out_dir.join("step_0002.png").is_file());
    cmd_err(
        &img_args,
        "--actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu",
        1,
        "output_exists",
    );
}

#[test]
fn forecast_filter_preserves_the_first_step_and_only_changes_detections() {
    let dir = TestDir::new("cli-forecast-boxes");
    let model = dir.join("omni.folo");
    tiny_omni(&model, "arena", 2);
    let run = |extra: &str| {
        let (code, lines, stderr) = cmd_json(
            &["omni", "rollout", "--model", s(&model), "--env", "arena"],
            &format!(
                "--actions 1,2 --horizon 2 --solver euler --denoise-steps 1 --device cpu --conf 0 {extra}"
            ),
        );
        assert_eq!(code, 0, "{stderr}");
        lines
    };
    let raw = run("");
    let filtered = run("--refine-forecast-boxes");
    assert_eq!(raw.last().unwrap()["refine_forecast_boxes"], false);
    assert_eq!(filtered.last().unwrap()["refine_forecast_boxes"], true);
    for (i, (a, b)) in raw.iter().zip(&filtered).take(2).enumerate() {
        assert_eq!(a["event"], "step");
        for key in ["reward", "done_prob", "psnr", "step"] {
            assert_eq!(a[key], b[key]);
        }
        let (before, after) = (varr(&a["anticipated_detections"]), varr(&b["anticipated_detections"]));
        assert!(!before.is_empty() && !after.is_empty());
        if i == 0 {
            assert_eq!(before, after);
        } else {
            assert_ne!(before, after);
            assert!(after.windows(2).all(|p| p[0]["score"].as_f64() >= p[1]["score"].as_f64()));
        }
    }
}

#[test]
fn omni_plan_strategies_and_objectives() {
    let dir = TestDir::new("cli-omni-plan");
    let model = dir.join("tiny_omni.folo");
    tiny_omni(&model, "breakout", 2);

    let beam = cmd_ok(
        &[
            "omni",
            "plan",
            "--model",
            s(&model),
            "--env",
            "breakout",
            "--objective",
            "neural-reward:1.0",
            "--objective",
            "approach:paddle:ball:2.0",
            "--objective",
            "avoid:paddle:brick:1.0",
            "--objective",
            "align-axis:paddle:ball:x:0.5",
            "--objective",
            "keep-visible:ball:0.5",
            "--objective",
            "survive:2.0",
        ],
        "--strategy beam --horizon 2 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(&beam, json!({"event": "done", "strategy": "beam", "steps_executed": 1}));
    assert!(
        varr(&beam["objectives"]).len() == 6
            && beam["best_action"].is_u64()
            && beam["best_action_desc"].is_string()
    );

    let img = dir.join("seed.png");
    write_rgb(&img, 32, 32, [10, 20, 30]);
    for (strategy, extra) in [
        ("exhaustive", "--horizon 1 --samples 4"),
        ("cem", "--horizon 2 --samples 4 --iterations 1 --elites 2"),
        ("mppi", "--horizon 2 --samples 4 --iterations 1"),
    ] {
        let (code, lines, stderr) = cmd_json(
            &["omni", "plan", "--model", s(&model), "--image", s(&img), "--strategy", strategy],
            &format!("{extra} --denoise-steps 1 --steps 1 --device cpu"),
        );
        assert_eq!(code, 0, "{strategy}: {stderr}");
        assert!(lines.iter().find(|v| v["event"] == "decision").unwrap()["imagined_reward"].is_number());
        let done = lines.last().unwrap();
        assert_match(done, json!({"event": "done", "strategy": strategy}));
        assert!(done["mean_planning_ms"].as_f64().unwrap() >= 0.0);
    }
}

#[test]
fn omni_bench_and_export() {
    let dir = TestDir::new("cli-omni-bench-export");
    let model = dir.join("tiny_omni.folo");
    tiny_omni(&model, "breakout", 2);

    let report_path = dir.join("report.json");
    let raw = cmd_ok(
        &["omni", "bench", "--model", s(&model), "--out", s(&report_path)],
        "--env breakout --episodes 1 --horizon 2 --stress occlusion:2 --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5",
    );
    let report: OmniEvalReport = serde_json::from_value(raw.clone()).unwrap();
    let raw_obj = raw.as_object().unwrap();
    assert!(
        !raw_obj.contains_key("autonomous_forecast")
            && !raw_obj.contains_key("autonomous_world")
            && !raw_obj.contains_key("passive_stress_detection"),
        "default omni bench JSON must omit optional autonomous/passive fields"
    );
    assert!(
        report.env_name == "breakout"
            && !report.fingerprint.is_empty()
            && report.detection.num_frames > 0
            && report.stress_detection.len() == 1
            && report.stress_detection[0].condition == "occlusion"
            && report.stress_detection[0].severity == 2
            && !report.forecast.is_empty()
            && report.world.psnr_1.is_some()
            && report.speed.rollout_fps >= 0.0
    );
    let saved: OmniEvalReport =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(saved.fingerprint, report.fingerprint);

    let (auto_code, auto_lines, auto_stderr) = cmd_json(
        &["omni", "bench", "--model", s(&model)],
        "--env breakout --episodes 1 --horizon 2 --stress occlusion:2 --counterfactual-pairs 0 --denoise-steps 1 --device cpu --seed 5 --eval-autonomous --eval-passive-stress",
    );
    assert_eq!(auto_code, 0, "{auto_stderr}");
    assert!(auto_stderr.contains("axis 3 vs 3b") && auto_stderr.contains("axis 2b passive"));
    let auto_rep: OmniEvalReport = serde_json::from_value(auto_lines.last().unwrap().clone()).unwrap();
    assert_eq!(auto_rep.autonomous_forecast.len(), auto_rep.forecast.len());
    let aw = auto_rep.autonomous_world.expect("autonomous_world present");
    assert!(
        aw.psnr_1.is_some_and(f64::is_finite)
            && aw.psnr_mean.is_some_and(f64::is_finite)
            && aw.copy_last_delta_psnr.is_some_and(f64::is_finite)
            && aw.oracle_gap_map50_h1.is_some_and(f64::is_finite)
            && aw.oracle_gap_map50_mean.is_some_and(f64::is_finite)
    );
    assert_eq!(auto_rep.passive_stress_detection.len(), 1);
    assert_eq!(auto_rep.passive_stress_detection[0].condition, "occlusion");
    assert_ne!(auto_rep.fingerprint, report.fingerprint);

    let info1 = cmd_ok(&["omni", "export", "--model", s(&model), "--info"], "");
    assert_match(
        &info1,
        json!({"mode": "inspect", "task": "omni", "arch": "folo-omni-tiny", "num_classes": 3}),
    );
    let info2 = cmd_ok(&["omni", "export", "--model", s(&model)], "");
    assert_match(&info2, json!({"mode": "inspect", "params": info1["params"]}));

    for (dtype, file) in [("f16", "tiny-f16.folo"), ("f32", "tiny-f32.folo")] {
        let out_p = dir.join(file);
        let exp = cmd_ok(
            &["omni", "export", "--model", s(&model), "--output", s(&out_p)],
            &format!("--dtype {dtype}"),
        );
        assert_match(&exp, json!({"mode": "export", "dtype": dtype, "params": info1["params"]}));
        assert!(out_p.is_file());
        let insp = cmd_ok(&["omni", "export", "--model", s(&out_p), "--info"], "");
        assert_match(&insp, json!({"precision": dtype, "params": info1["params"]}));
    }

    cmd_err(&["omni", "export", "--model", s(&model), "--output", s(&model)], "", 2, "usage");
    cmd_err(
        &["omni", "export", "--model", s(&model), "--output", s(&dir.join("tiny-f16.folo"))],
        "",
        1,
        "output_exists",
    );
}

#[test]
fn omni_bench_continuous_workflow_and_class_remap_validation() {
    let dir = TestDir::new("cli-omni-bench-cont-classes");
    let (cont_ds, cont_run) = (dir.join("arena_cont"), dir.join("run_cont"));
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&cont_ds)],
        "--episodes 3 --steps 5 --size 32 --val-fraction 0.34 --continuous --seed 4",
    );
    cmd_ok(
        &["omni", "train", "--dataset", s(&cont_ds), "--output", s(&cont_run)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema",
    );
    let cont_rep: OmniEvalReport = serde_json::from_value(cmd_ok(
        &["omni", "bench", "--model", s(&cont_run.join("weights/best.folo"))],
        "--env arena --episodes 1 --horizon 2 --stress none --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 3",
    ))
    .unwrap();
    assert!(cont_rep.env_name == "arena" && cont_rep.world.psnr_1.is_some());

    let permuted = dir.join("breakout_permuted.folo");
    save_tiny_omni(
        &permuted,
        "breakout",
        2,
        false,
        true,
        false,
        Some(vec!["brick".into(), "ball".into(), "paddle".into()]),
        7,
    );
    let perm_rep: OmniEvalReport = serde_json::from_value(cmd_ok(
        &["omni", "bench", "--model", s(&permuted)],
        "--episodes 1 --horizon 2 --stress none --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5",
    ))
    .unwrap();
    assert_eq!(perm_rep.env_name, "breakout");

    let mismatched = dir.join("breakout_bad_classes.folo");
    save_tiny_omni(
        &mismatched,
        "breakout",
        2,
        false,
        true,
        false,
        Some(vec!["paddle".into(), "ball".into(), "alien".into()]),
        7,
    );
    for extra in ["--env breakout", ""] {
        cmd_err(
            &["omni", "bench", "--model", s(&mismatched)],
            &format!("{extra} --episodes 1 --horizon 1 --stress none --device cpu"),
            2,
            "invalid_config",
        );
    }
}

#[test]
fn omni_readiness_baselines_and_weights_roundtrip() {
    let dir = TestDir::new("cli-omni-readiness");
    let out_json = dir.join("tracker_scorecard.json");
    let raw = cmd_ok(
        &["omni", "readiness", "--baseline", "tracker", "--out", s(&out_json)],
        "--episodes 1 --seed 3",
    );
    let card: OmniRealWorldScorecard = serde_json::from_value(raw).unwrap();
    assert_eq!(card.entry_name, "detector-kalman-tracker");
    assert_eq!(card.engine_version, folo_api::OMNI_READINESS_ENGINE_VERSION);
    assert_eq!(card.capabilities.len(), 8);
    assert_eq!(card.sustained_occlusion_map50.len(), 4);
    assert_eq!(card.resolution_scaling.len(), 2);
    assert_eq!(card.vs_tracker_delta_map50, 0.0);
    assert_eq!(card.fingerprint.len(), 32);
    assert!(card.is_finite());

    let saved_bytes = std::fs::read(&out_json).unwrap();
    let saved: OmniRealWorldScorecard = serde_json::from_slice(&saved_bytes).unwrap();
    assert_eq!(saved.fingerprint, card.fingerprint);
    assert_eq!(saved.entry_name, card.entry_name);
    assert_eq!(saved.capabilities.len(), card.capabilities.len());

    // Re-running with an existing `--out` path refuses to overwrite (`output_exists`, exit 1).
    cmd_err(
        &["omni", "readiness", "--baseline", "tracker", "--out", s(&out_json)],
        "--episodes 1 --seed 3",
        1,
        "output_exists",
    );
    assert_eq!(std::fs::read(&out_json).unwrap(), saved_bytes);

    // Invalid `--device` is rejected even in `--baseline` mode.
    cmd_err(
        &["omni", "readiness", "--baseline", "tracker"],
        "--episodes 1 --device bogus",
        2,
        "invalid_config",
    );

    // Saved `.folo` omni weights run cleanly through `folo omni readiness --weights`.
    let model = dir.join("tiny_omni.folo");
    tiny_omni(&model, "arena", 2);
    let raw_w = cmd_ok(
        &["omni", "readiness", "--weights", s(&model)],
        "--env arena --episodes 1 --seed 5 --denoise-steps 1 --device cpu",
    );
    let w_card: OmniRealWorldScorecard = serde_json::from_value(raw_w).unwrap();
    assert_eq!(w_card.entry_name, "tiny_omni");
    assert_eq!(w_card.capabilities.len(), 8);
    assert!(w_card.is_finite());

    // Neither `--baseline` nor `--weights` fails with usage error.
    cmd_err(&["omni", "readiness"], "--episodes 1", 2, "usage");
}

#[test]
fn omni_error_codes_and_invalid_args() {
    let dir = TestDir::new("cli-omni-errors");
    let (missing, model, bogus) =
        (dir.join("missing.folo"), dir.join("tiny_omni.folo"), dir.join("bogus.folo"));
    tiny_omni(&model, "arena", 2);
    std::fs::write(&bogus, b"not a folo file").unwrap();
    let (out_d, out_fp) = (dir.join("out"), dir.join("out.folo"));
    let (ms, bs, out_s, out_f) = (s(&model), s(&bogus), s(&out_d), s(&out_fp));

    for (prefix, flags, exit, code) in [
        (
            &["omni", "synth", "--env", "nonexistent", "--out", out_s][..],
            "--episodes 1 --steps 2 --size 32",
            3,
            "world_env_not_found",
        ),
        (&["omni", "export", "--model", s(&missing), "--info"], "", 3, "model_not_found"),
        (&["omni", "export", "--model", bs, "--info"], "", 1, "invalid_weights"),
        (&["omni", "detect", "--model", ms, "--image", bs], "--conf 1.5 --device cpu", 2, "invalid_config"),
        (
            &["omni", "plan", "--model", ms, "--env", "arena", "--objective", "bogus:1"],
            "--horizon 1 --device cpu",
            2,
            "invalid_config",
        ),
        (
            &[
                "omni",
                "plan",
                "--model",
                ms,
                "--env",
                "arena",
                "--objective",
                "reach-zone:player:0.1,0.1,0.9,0.9:1.0",
            ],
            "--horizon 1 --device cpu",
            2,
            "invalid_config",
        ),
        (
            &["omni", "bench", "--model", ms, "--env", "arena"],
            "--stress bogus:3 --episodes 1 --horizon 1 --device cpu",
            2,
            "invalid_config",
        ),
        (
            &["omni", "rollout", "--model", ms, "--env", "arena"],
            "--actions 999 --horizon 1 --device cpu",
            2,
            "invalid_action",
        ),
        (&["omni", "detect", "--model", ms], "", 2, "usage"),
        (&["omni", "export", "--model", ms, "--info", "--output", out_f], "", 2, "usage"),
    ] {
        cmd_err(prefix, flags, exit, code);
    }
}
