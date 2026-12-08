//! End-to-end integration tests for `folo omni` (`synth`, `train`, `detect`, `rollout`, `plan`,
//! `bench`, `export`) and `folo describe omni` on fast deterministic CPU (`tiny-test`, `32x32`)
//! fixtures.

mod common;

use std::path::Path;

use folo_api::OmniEvalReport;
use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, EnvConfig, create_env, env_entity_classes};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig};

use common::{cmd_err, cmd_json, cmd_ok, s, synth_cli, varr, vs, write_rgb};

/// Save a tiny deterministic 32x32 `FoloOmniModel` compatible with `env_name` (`arena` by default).
fn save_tiny_omni(path: &Path, env_name: &str, context_len: usize) {
    let env = create_env(env_name, EnvConfig { resolution: [32, 32], max_steps: 16, ..EnvConfig::default() })
        .expect("built-in env");
    let space: ActionSpace = env.action_space();
    let act_cfg = WorldActionConfig::from_action_space(&space).expect("action config");
    let classes: Vec<String> =
        env_entity_classes(env_name).expect("env classes").iter().map(|c| (*c).to_string()).collect();
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), context_len, act_cfg)
        .with_class_names(classes)
        .with_reward_done(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(7)).expect("construct tiny omni");
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).expect("omni meta");
    save_omni_weights(path, &model, &meta, None).expect("save tiny omni");
}

#[test]
fn describe_omni_covers_every_subcommand_and_flag() {
    let desc = cmd_ok(&["describe", "omni"], "");
    let subs: Vec<&str> = varr(&desc["subcommands"]).iter().map(|c| vs(&c["name"])).collect();
    for want in ["synth", "train", "detect", "rollout", "plan", "bench", "export"] {
        assert!(subs.contains(&want), "missing `folo omni {want}` in {subs:?}");
    }

    let train_desc = cmd_ok(&["describe", "omni", "train"], "");
    let train_args: Vec<&str> = varr(&train_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in [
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
        "seed",
        "amp",
    ] {
        assert!(train_args.contains(&want), "missing `folo omni train` arg `{want}` in {train_args:?}");
    }

    let detect_desc = cmd_ok(&["describe", "omni", "detect"], "");
    let detect_args: Vec<&str> = varr(&detect_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in
        ["model", "image", "frames", "dataset", "predictive_fusion", "anticipate", "conf", "iou", "device"]
    {
        assert!(detect_args.contains(&want), "missing `folo omni detect` arg `{want}` in {detect_args:?}");
    }

    let plan_desc = cmd_ok(&["describe", "omni", "plan"], "");
    let plan_args: Vec<&str> = varr(&plan_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in ["model", "strategy", "horizon", "samples", "objectives", "env", "image", "device"] {
        assert!(plan_args.contains(&want), "missing `folo omni plan` arg `{want}` in {plan_args:?}");
    }
}

#[test]
fn omni_synth_generates_box_annotated_dataset() {
    let dir = TestDir::new("cli-omni-synth");
    let ds = dir.join("arena_omni");

    let done = cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 4 --steps 6 --size 32 --val-fraction 0.25 --seed 3",
    );
    assert_eq!(done["event"], "done");
    assert_eq!(done["environment"], "arena");
    assert_eq!(done["include_boxes"], true);
    assert_eq!(done["episodes"]["train"], 3);
    assert_eq!(done["episodes"]["val"], 1);
    assert!(done["boxes"]["total"].as_u64().unwrap() > 0);
    assert!(done["boxes"]["train"].as_u64().unwrap() > 0);
    assert!(done["boxes"]["val"].as_u64().unwrap() > 0);
    assert_eq!(varr(&done["classes"]).len(), 4);
    assert!(ds.join("world.yaml").is_file());
    assert!(ds.join("train_boxes.json").is_file());
    assert!(ds.join("val_boxes.json").is_file());

    // Refuses non-empty output folder with exit 1 (`output_exists`).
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

    // 1. Joint training for 2 steps on CPU.
    let run1 = dir.join("run_joint");
    let (code, lines, stderr) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run1)],
        "--scale tiny-test --mode joint --device cpu --steps 2 --batch 2 --context 2 --lr 0.001 --seed 1 --no-ema",
    );
    assert_eq!(code, 0, "joint train failed: {stderr}");
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["status"], "completed");
    assert_eq!(done["mode"], "joint");
    assert_eq!(done["scale"], "folo-omni-tiny");
    assert_eq!(done["steps_completed"], 2);
    let last_ckpt = run1.join("weights").join("last.folo");
    let best_weights = run1.join("weights").join("best.folo");
    assert!(last_ckpt.is_file());
    assert!(best_weights.is_file());

    // 2. Resume in place from weights/last.folo for 1 more step.
    let resumed = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run1), "--resume", s(&last_ckpt)],
        "--device cpu --steps 1",
    );
    assert_eq!(resumed["event"], "done");
    assert_eq!(resumed["steps_completed"], 3);

    // 3. Transfer-from warm start in world-self-supervised mode.
    let run_ss = dir.join("run_ss");
    let ss = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_ss), "--transfer-from", s(&best_weights)],
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema",
    );
    assert_eq!(ss["event"], "done");
    assert_eq!(ss["mode"], "world_self_supervised");
    assert!(ss["transfer"]["loaded"].as_u64().unwrap() > 0);

    // 4. Vision-only mode on a tiny YOLO dataset.
    let yolo_ds = dir.join("yolo_ds");
    synth_cli(&yolo_ds, 4, 32, "--val-frac 0.25 --seed 5");
    let run_vis = dir.join("run_vis");
    let vis = cmd_ok(
        &["omni", "train", "--dataset", s(&yolo_ds), "--output", s(&run_vis)],
        "--scale tiny-test --mode vision-only --device cpu --steps 1 --batch 2 --size 32 --context 2 --no-ema",
    );
    assert_eq!(vis["event"], "done");
    assert_eq!(vis["mode"], "vision_only");
    assert_eq!(vis["steps_completed"], 1);
}

#[test]
fn omni_detect_single_temporal_and_anticipate() {
    let dir = TestDir::new("cli-omni-detect");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2);

    // 1. Single-image detection.
    let img = dir.join("frame.png");
    write_rgb(&img, 32, 32, [40, 180, 220]);
    let single = cmd_ok(
        &["omni", "detect", "--model", s(&model), "--image", s(&img)],
        "--conf 0.25 --iou 0.7 --device cpu",
    );
    assert_eq!(single["event"], "done");
    assert_eq!(single["mode"], "single");
    assert_eq!(single["frames"], 1);
    assert!(single["detections"].is_array());

    // 2. Frame directory temporal detection with predictive fusion on + anticipate.
    let frames_dir = dir.join("frames");
    write_rgb(&frames_dir.join("0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&frames_dir.join("0001.png"), 32, 32, [35, 130, 210]);
    let (code, lines, stderr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)],
        "--predictive-fusion on --anticipate 2 --actions 1,2 --device cpu",
    );
    assert_eq!(code, 0, "temporal detect failed: {stderr}");
    let frame_events: Vec<_> = lines.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(frame_events.len(), 2);
    assert_eq!(frame_events[0]["used_prior"], false);
    assert_eq!(frame_events[1]["used_prior"], true);
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["mode"], "temporal");
    assert_eq!(done["predictive_fusion"], true);
    assert_eq!(varr(&done["anticipated"]).len(), 2);

    // 3. World dataset episode temporal detection with predictive fusion off.
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.5 --seed 2",
    );
    let ep_det = cmd_ok(
        &["omni", "detect", "--model", s(&model), "--dataset", s(&ds)],
        "--split val --episode 0 --max-frames 3 --predictive-fusion off --device cpu",
    );
    assert_eq!(ep_det["event"], "done");
    assert_eq!(ep_det["predictive_fusion"], false);
    assert_eq!(ep_det["frames"], 3);
}

#[test]
fn omni_rollout_env_and_image_with_saved_frames() {
    let dir = TestDir::new("cli-omni-rollout");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2);

    // 1. Rollout from env with explicit actions & Heun solver.
    let (code, lines, stderr) = cmd_json(
        &["omni", "rollout", "--model", s(&model), "--env", "arena"],
        "--actions 1,2,3 --horizon 3 --solver heun --denoise-steps 1 --device cpu",
    );
    assert_eq!(code, 0, "env rollout failed: {stderr}");
    let step_events: Vec<_> = lines.iter().filter(|v| v["event"] == "step").collect();
    assert_eq!(step_events.len(), 3);
    for st in &step_events {
        assert!(st["anticipated_detections"].is_array());
        assert!(st["reward"].is_number());
        assert!(st["done"].is_string());
        assert!(st["psnr"].is_number());
    }
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["solver"], "heun");
    assert_eq!(done["horizon"], 3);
    assert!(done["fps"].as_f64().unwrap() > 0.0);

    // 2. Rollout from image writing predicted PNG frames into --out-dir.
    let img = dir.join("seed.png");
    write_rgb(&img, 32, 32, [20, 60, 100]);
    let out_dir = dir.join("pred_frames");
    let done_img = cmd_ok(
        &["omni", "rollout", "--model", s(&model), "--image", s(&img), "--out-dir", s(&out_dir)],
        "--actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu",
    );
    assert_eq!(done_img["event"], "done");
    assert_eq!(varr(&done_img["saved_frames"]).len(), 2);
    assert!(out_dir.join("step_0001.png").is_file());
    assert!(out_dir.join("step_0002.png").is_file());
}

#[test]
fn omni_plan_strategies_and_objectives() {
    let dir = TestDir::new("cli-omni-plan");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "breakout", 2);

    // 1. Beam search on env with repeatable object-aware objectives.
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
            "reach-zone:paddle:0.1,0.5,0.9,1.0:0.5",
            "--objective",
            "survive:2.0",
        ],
        "--strategy beam --horizon 2 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_eq!(beam["event"], "done");
    assert_eq!(beam["strategy"], "beam");
    assert_eq!(beam["steps_executed"], 1);
    assert_eq!(varr(&beam["objectives"]).len(), 5);
    assert!(beam["best_action"].is_u64(), "expected discrete action id, got {}", beam["best_action"]);
    assert!(beam["best_action_desc"].is_string());

    // 2. Exhaustive, CEM, and MPPI from an image.
    let img = dir.join("seed.png");
    write_rgb(&img, 32, 32, [10, 20, 30]);
    for (strategy, extra) in [
        ("exhaustive", "--horizon 1 --samples 4"),
        ("cem", "--horizon 2 --samples 4 --iterations 1 --elites 2"),
        ("mppi", "--horizon 2 --samples 4 --iterations 1"),
    ] {
        let done = cmd_ok(
            &["omni", "plan", "--model", s(&model), "--image", s(&img), "--strategy", strategy],
            &format!("{extra} --denoise-steps 1 --steps 1 --device cpu"),
        );
        assert_eq!(done["event"], "done");
        assert_eq!(done["strategy"], strategy);
        assert!(done["mean_planning_ms"].as_f64().unwrap() >= 0.0);
    }
}

#[test]
fn omni_bench_and_export() {
    let dir = TestDir::new("cli-omni-bench-export");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "breakout", 2);

    // 1. 6-axis bench producing structured OmniEvalReport + saved JSON file.
    let report_path = dir.join("report.json");
    let raw = cmd_ok(
        &["omni", "bench", "--model", s(&model), "--out", s(&report_path)],
        "--env breakout --episodes 1 --horizon 2 --stress occlusion:2 --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5",
    );
    let report: OmniEvalReport = serde_json::from_value(raw).expect("stdout parses as OmniEvalReport");
    assert_eq!(report.env_name, "breakout");
    assert!(!report.fingerprint.is_empty());
    assert!(report.detection.num_frames > 0);
    assert_eq!(report.stress_detection.len(), 1);
    assert_eq!(report.stress_detection[0].condition, "occlusion");
    assert_eq!(report.stress_detection[0].severity, 2);
    assert!(!report.forecast.is_empty());
    assert!(report.world.psnr_1.is_some());
    assert!(report.speed.rollout_fps >= 0.0);
    let saved: OmniEvalReport =
        serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).expect("saved report JSON");
    assert_eq!(saved.fingerprint, report.fingerprint);

    // 2. Export --info and no-output metadata inspection.
    let info1 = cmd_ok(&["omni", "export", "--model", s(&model), "--info"], "");
    assert_eq!(info1["mode"], "inspect");
    assert_eq!(info1["task"], "omni");
    assert_eq!(info1["arch"], "folo-omni-tiny");
    assert_eq!(info1["num_classes"], 3);

    let info2 = cmd_ok(&["omni", "export", "--model", s(&model)], "");
    assert_eq!(info2["mode"], "inspect");
    assert_eq!(info2["params"], info1["params"]);

    // 3. Export F16 and F32 weights and verify inspected precision.
    let f16_path = dir.join("tiny-f16.folo");
    let exp16 = cmd_ok(&["omni", "export", "--model", s(&model), "--output", s(&f16_path)], "--dtype f16");
    assert_eq!(exp16["mode"], "export");
    assert_eq!(exp16["dtype"], "f16");
    assert!(f16_path.is_file());
    let inspect16 = cmd_ok(&["omni", "export", "--model", s(&f16_path), "--info"], "");
    assert_eq!(inspect16["precision"], "f16");

    let f32_path = dir.join("tiny-f32.folo");
    let exp32 = cmd_ok(&["omni", "export", "--model", s(&model), "--output", s(&f32_path)], "--dtype f32");
    assert_eq!(exp32["mode"], "export");
    assert_eq!(exp32["dtype"], "f32");
    assert!(f32_path.is_file());
    let inspect32 = cmd_ok(&["omni", "export", "--model", s(&f32_path), "--info"], "");
    assert_eq!(inspect32["precision"], "f32");
}

#[test]
fn omni_error_codes_and_invalid_args() {
    let dir = TestDir::new("cli-omni-errors");
    let missing_model = dir.join("missing.folo");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2);

    // Unknown built-in environment -> exit 3 (`world_env_not_found`).
    cmd_err(
        &["omni", "synth", "--env", "nonexistent", "--out", s(&dir.join("out"))],
        "--episodes 1 --steps 2 --size 32",
        3,
        "world_env_not_found",
    );

    // Missing model -> exit 3 (`model_not_found`).
    cmd_err(&["omni", "export", "--model", s(&missing_model), "--info"], "", 3, "model_not_found");

    // Corrupt / non-omni file -> exit 1 (`invalid_weights`).
    let bogus = dir.join("bogus.folo");
    std::fs::write(&bogus, b"not a folo file").unwrap();
    cmd_err(&["omni", "export", "--model", s(&bogus), "--info"], "", 1, "invalid_weights");

    // Invalid numeric bounds -> exit 2 (`invalid_config`).
    cmd_err(
        &["omni", "detect", "--model", s(&model), "--image", s(&bogus)],
        "--conf 1.5 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["omni", "plan", "--model", s(&model), "--env", "arena", "--objective", "bogus:1"],
        "--horizon 1 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["omni", "bench", "--model", s(&model), "--env", "arena"],
        "--stress bogus:3 --episodes 1 --horizon 1 --device cpu",
        2,
        "invalid_config",
    );

    // Invalid action index -> exit 2 (`invalid_action`).
    cmd_err(
        &["omni", "rollout", "--model", s(&model), "--env", "arena"],
        "--actions 999 --horizon 1 --device cpu",
        2,
        "invalid_action",
    );

    // Clap usage error (missing required input group / conflicting flags) -> exit 2 (`usage`).
    cmd_err(&["omni", "detect", "--model", s(&model)], "", 2, "usage");
    cmd_err(
        &["omni", "export", "--model", s(&model), "--info", "--output", s(&dir.join("out.folo"))],
        "",
        2,
        "usage",
    );
}
