//! End-to-end integration tests for `folo omni` (`synth`, `train`, `detect`, `rollout`, `plan`,
//! `bench`, `export`) and `folo describe omni` on fast deterministic CPU (`tiny-test`, `32x32`)
//! fixtures.

mod common;

use std::path::Path;

use folo_api::OmniEvalReport;
use folo_core::rng::Rng;
use folo_data::world::{ActionSpace, EnvConfig, WorldBoxSidecar, create_env, env_entity_classes, open_world};
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer, OmniWeightsMeta,
    save_omni_weights,
};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig};

use common::{cmd_err, cmd_json, cmd_ok, s, synth_cli, varr, vs, write_rgb};

/// Save a tiny deterministic 32x32 `FoloOmniModel` compatible with `env_name` (`arena` by default).
fn save_tiny_omni(path: &Path, env_name: &str, context_len: usize) {
    save_tiny_omni_custom(path, env_name, context_len, false, None);
}

fn save_tiny_omni_custom(
    path: &Path,
    env_name: &str,
    context_len: usize,
    continuous: bool,
    class_override: Option<Vec<String>>,
) {
    let env = create_env(
        env_name,
        EnvConfig {
            resolution: [32, 32],
            max_steps: 16,
            continuous: continuous.then_some(true),
            ..EnvConfig::default()
        },
    )
    .expect("built-in env");
    let space: ActionSpace = env.action_space();
    let act_cfg = WorldActionConfig::from_action_space(&space).expect("action config");
    let classes: Vec<String> = class_override.unwrap_or_else(|| {
        env_entity_classes(env_name).expect("env classes").iter().map(|c| (*c).to_string()).collect()
    });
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
    for want in ["synth", "train", "rl-train", "detect", "rollout", "plan", "bench", "export"] {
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
        "seed",
        "amp",
    ] {
        assert!(train_args.contains(&want), "missing `folo omni train` arg `{want}` in {train_args:?}");
    }
    let rare_arg = varr(&train_desc["args"])
        .iter()
        .find(|a| vs(&a["name"]) == "rare_class_oversample")
        .expect("rare_class_oversample arg");
    assert_eq!(rare_arg["bounds"]["minimum"], 1);
    assert_eq!(rare_arg["bounds"]["maximum"], 16);

    let detect_desc = cmd_ok(&["describe", "omni", "detect"], "");
    let detect_args: Vec<&str> = varr(&detect_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in [
        "model",
        "image",
        "frames",
        "dataset",
        "predictive_fusion",
        "anticipate",
        "no_anticipate",
        "conf",
        "iou",
        "device",
    ] {
        assert!(detect_args.contains(&want), "missing `folo omni detect` arg `{want}` in {detect_args:?}");
    }

    let plan_desc = cmd_ok(&["describe", "omni", "plan"], "");
    let plan_args: Vec<&str> = varr(&plan_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in [
        "model",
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
    ] {
        assert!(plan_args.contains(&want), "missing `folo omni plan` arg `{want}` in {plan_args:?}");
    }

    let rl_desc = cmd_ok(&["describe", "omni", "rl-train"], "");
    let rl_args: Vec<&str> = varr(&rl_desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for want in [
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
    ] {
        assert!(rl_args.contains(&want), "missing `folo omni rl-train` arg `{want}` in {rl_args:?}");
    }

    // Verify non-negative bounds are advertised in `folo describe`.
    let bench_desc = cmd_ok(&["describe", "omni", "bench"], "");
    let assert_min_zero = |desc: &serde_json::Value, arg_name: &str| {
        let arg = varr(&desc["args"])
            .iter()
            .find(|a| vs(&a["name"]) == arg_name)
            .unwrap_or_else(|| panic!("missing arg `{arg_name}`"));
        assert_eq!(arg["bounds"]["minimum"], 0, "expected minimum: 0 for `{arg_name}`, got {arg}");
    };
    assert_min_zero(&train_desc, "val_every");
    assert_min_zero(&detect_desc, "anticipate");
    assert_min_zero(&bench_desc, "counterfactual_pairs");
    assert_min_zero(&bench_desc, "mpc_episodes");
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
    let best_before_resume = std::fs::read(&best_weights).unwrap();

    // 2. Resume in place from weights/last.folo for 1 more step:
    //    - step progress reports 1/1 (not 3/1),
    //    - existing weights/best.folo is NOT overwritten.
    let (res_code, res_lines, res_err) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run1), "--resume", s(&last_ckpt)],
        "--device cpu --steps 1",
    );
    assert_eq!(res_code, 0, "resume train failed: {res_err}");
    let step_ev = res_lines.iter().find(|v| v["event"] == "step").expect("step event");
    assert_eq!(step_ev["step"], 1);
    assert_eq!(step_ev["target_steps"], 1);
    assert_eq!(step_ev["total_step"], 3);
    let resumed = res_lines.last().unwrap();
    assert_eq!(resumed["event"], "done");
    assert_eq!(resumed["steps_completed"], 3);
    assert_eq!(
        std::fs::read(&best_weights).unwrap(),
        best_before_resume,
        "resumed --steps must not overwrite existing weights/best.folo"
    );

    // 2b. Short validation split fails upfront BEFORE claiming/creating --output.
    let short_ds = dir.join("short_arena");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&short_ds)],
        "--episodes 2 --steps 2 --size 32 --val-fraction 0.5 --seed 12",
    );
    let uncreated_run = dir.join("should_not_exist");
    cmd_err(
        &["omni", "train", "--dataset", s(&short_ds), "--output", s(&uncreated_run)],
        "--scale tiny-test --mode joint --device cpu --epochs 1 --batch 2 --context 2 --val-every 1 --no-ema",
        2,
        "invalid_config",
    );
    assert!(
        !uncreated_run.exists(),
        "failed preflight must not create or leave behind {}",
        uncreated_run.display()
    );

    // 3. Transfer-from warm start in world-self-supervised mode.
    let run_ss = dir.join("run_ss");
    let ss = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_ss), "--transfer-from", s(&best_weights)],
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema",
    );
    assert_eq!(ss["event"], "done");
    assert_eq!(ss["mode"], "world_self_supervised");
    assert!(ss["transfer"]["loaded"].as_u64().unwrap() > 0);

    // 4. Vision-only mode with a non-square canvas on a tiny YOLO dataset.
    let yolo_ds = dir.join("yolo_ds");
    synth_cli(&yolo_ds, 4, 32, "--val-frac 0.25 --seed 5");
    let run_vis = dir.join("run_vis");
    let vis = cmd_ok(
        &["omni", "train", "--dataset", s(&yolo_ds), "--output", s(&run_vis)],
        "--scale tiny-test --mode vision-only --device cpu --steps 1 --batch 2 --size 64x32 --context 2 --no-ema",
    );
    assert_eq!(vis["event"], "done");
    assert_eq!(vis["mode"], "vision_only");
    assert_eq!(vis["steps_completed"], 1);
}

#[test]
fn omni_train_rare_class_oversample_epochs_steps_and_resume() {
    let dir = TestDir::new("cli-omni-rare-os");
    let ds = dir.join("imbalanced_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 5 --size 32 --val-fraction 0.0 --seed 21",
    );

    // Rewrite `train_boxes.json` with a strong class imbalance: class 0 on every frame,
    // class 1 only on frame 2 of the first episode -> 2 rare windows repeated 4x (+6 windows).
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

    // 1. Out-of-range values rejected upfront with exit 2 (`invalid_config`).
    for bad in ["0", "17"] {
        cmd_err(
            &["omni", "train", "--dataset", s(&ds)],
            &format!("--scale tiny-test --device cpu --steps 1 --rare-class-oversample {bad}"),
            2,
            "invalid_config",
        );
    }

    // 2. `--epochs 1` with `--rare-class-oversample 4` runs more steps than `1`.
    let run_ep1 = dir.join("run_ep_1");
    let done_ep1 = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_ep1)],
        "--scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --rare-class-oversample 1 --no-ema --no-val --seed 3",
    );
    let run_ep4 = dir.join("run_ep_4");
    let done_ep4 = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_ep4)],
        "--scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --rare-class-oversample 4 --no-ema --no-val --seed 3",
    );
    assert_eq!(done_ep1["rare_class_oversample"], 1);
    assert_eq!(done_ep4["rare_class_oversample"], 4);
    assert!(
        done_ep4["steps_completed"].as_u64().unwrap() > done_ep1["steps_completed"].as_u64().unwrap(),
        "rare_class_oversample=4 must increase steps per epoch ({} vs {})",
        done_ep4["steps_completed"],
        done_ep1["steps_completed"]
    );

    // 3. `--steps 2` persists rare_class_oversample=4; resuming rejects conflicting flag and honors matching/omitted.
    let run_st = dir.join("run_steps");
    let done_st = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_st)],
        "--scale tiny-test --mode joint --device cpu --steps 2 --batch 4 --context 2 --rare-class-oversample 4 --no-ema --seed 3",
    );
    assert_eq!(done_st["rare_class_oversample"], 4);
    assert_eq!(done_st["steps_completed"], 2);
    let st_ckpt = run_st.join("weights").join("last.folo");

    cmd_err(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_st), "--resume", s(&st_ckpt)],
        "--device cpu --steps 1 --rare-class-oversample 2",
        2,
        "invalid_config",
    );
    let res_same = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_st), "--resume", s(&st_ckpt)],
        "--device cpu --steps 1 --rare-class-oversample 4",
    );
    assert_eq!(res_same["rare_class_oversample"], 4);
    assert_eq!(res_same["steps_completed"], 3);

    let res_omitted = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_st), "--resume", s(&st_ckpt)],
        "--device cpu --steps 1",
    );
    assert_eq!(res_omitted["rare_class_oversample"], 4);
    assert_eq!(res_omitted["steps_completed"], 4);

    // 4. Resuming a checkpoint with `grad_accum_steps = 2` via `--steps 1` performs 1 accumulated
    //    optimizer update (consuming 2 minibatches, bit-identical to `OmniTrainer::run_steps(1)`).
    let loaded = open_world(&ds).unwrap();
    let train_ds: std::sync::Arc<dyn folo_data::world::WorldDataset> = std::sync::Arc::new(loaded.train);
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
    let ep0 = ga_trainer.train_epoch(0, None).unwrap().unwrap();
    let steps_before = ep0.steps_completed;
    drop(ga_trainer);
    let ga_ckpt = run_ga.join("weights").join("last.folo");

    // Compute exact reference weights from `OmniTrainer::resume` + `run_steps(1)` (2 accumulated batches).
    let mut ref_trainer = OmniTrainer::resume(&ga_ckpt, train_ds, None, None).unwrap();
    let ref_out = ref_trainer.run_steps(1, None, None).unwrap();
    assert_eq!(ref_out.steps_completed, steps_before + 1);
    assert_eq!(ref_out.steps_skipped, 0);

    let (ga_code, ga_lines, ga_err) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_ga), "--resume", s(&ga_ckpt)],
        "--device cpu --steps 1",
    );
    assert_eq!(ga_code, 0, "grad_accum resume failed: {ga_err}");
    let step_events: Vec<_> = ga_lines.iter().filter(|v| v["event"] == "step").collect();
    assert_eq!(step_events.len(), 1, "expected 1 optimizer step event");
    assert_eq!(step_events[0]["total_step"], steps_before + 1);
    assert_eq!(step_events[0]["skipped"], false);
    let ga_done = ga_lines.last().unwrap();
    assert_eq!(ga_done["steps_completed"], steps_before + 1);
    assert_eq!(ga_done["steps_skipped"], 0);

    // Every saved model weight in the CLI's resumed checkpoint must match `OmniTrainer::run_steps(1)` bit-for-bit.
    let cli_file = folo_nn::io::FoloFile::open(&ga_ckpt).unwrap();
    for nt in folo_nn::Module::named_tensors(ref_trainer.model()) {
        let want: Vec<u32> = nt.tensor.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        let got: Vec<u32> = cli_file
            .tensor(&nt.name)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(got, want, "CLI --steps 1 weight `{}` diverged from OmniTrainer::run_steps(1)", nt.name);
    }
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

    // 4. Non-model-sized image (64x48 on a 32x32 model): single-image and temporal+anticipate
    //    must emit identical observed box coordinates scaled to source-image [0..64, 0..48] space.
    let rect_img = dir.join("rect_64x48.png");
    write_rgb(&rect_img, 64, 48, [80, 140, 200]);
    let (sc, single_lines, serr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--image", s(&rect_img)],
        "--conf 0.001 --iou 0.7 --device cpu",
    );
    assert_eq!(sc, 0, "rect single detect failed: {serr}");
    let (tc, temp_lines, terr) = cmd_json(
        &["omni", "detect", "--model", s(&model), "--image", s(&rect_img)],
        "--anticipate 1 --conf 0.001 --iou 0.7 --device cpu",
    );
    assert_eq!(tc, 0, "rect temporal detect failed: {terr}");

    let s_frame = single_lines.iter().find(|v| v["event"] == "frame").expect("single frame");
    let t_frame = temp_lines.iter().find(|v| v["event"] == "frame").expect("temporal frame");
    let t_ant = temp_lines.iter().find(|v| v["event"] == "anticipate").expect("anticipate event");
    assert_eq!(s_frame["image"], serde_json::json!([64, 48]));
    assert_eq!(t_frame["image"], serde_json::json!([64, 48]));
    assert_eq!(t_ant["image"], serde_json::json!([64, 48]));
    assert_eq!(s_frame["detections"], t_frame["detections"]);
    let dets = varr(&s_frame["detections"]);
    assert!(!dets.is_empty(), "low conf threshold should emit detections");
    let mut saw_scaled_beyond_32 = false;
    for b in dets {
        let x1 = b["x1"].as_f64().unwrap();
        let y1 = b["y1"].as_f64().unwrap();
        let x2 = b["x2"].as_f64().unwrap();
        let y2 = b["y2"].as_f64().unwrap();
        assert!((0.0..=64.0).contains(&x1) && (0.0..=64.0).contains(&x2), "x out of 0..=64: {b}");
        assert!((0.0..=48.0).contains(&y1) && (0.0..=48.0).contains(&y2), "y out of 0..=48: {b}");
        if x2 > 32.0 || y2 > 32.0 {
            saw_scaled_beyond_32 = true;
        }
    }
    assert!(saw_scaled_beyond_32, "expected scaled coordinates > 32 in 64x48 source image space");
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

    // Re-running into the same --out-dir fails upfront with `output_exists`.
    cmd_err(
        &["omni", "rollout", "--model", s(&model), "--image", s(&img), "--out-dir", s(&out_dir)],
        "--actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu",
        1,
        "output_exists",
    );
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
            "align-axis:paddle:ball:x:0.5",
            "--objective",
            "keep-visible:ball:0.5",
            "--objective",
            "survive:2.0",
        ],
        "--strategy beam --horizon 2 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_eq!(beam["event"], "done");
    assert_eq!(beam["strategy"], "beam");
    assert_eq!(beam["steps_executed"], 1);
    assert_eq!(varr(&beam["objectives"]).len(), 6);
    assert!(beam["best_action"].is_u64(), "expected discrete action id, got {}", beam["best_action"]);
    assert!(beam["best_action_desc"].is_string());

    // 2. Exhaustive, CEM, and MPPI from an image (every step executes a rollout transition).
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
        assert_eq!(code, 0, "omni plan {strategy} failed: {stderr}");
        let dec = lines.iter().find(|v| v["event"] == "decision").expect("decision event");
        assert!(dec["imagined_reward"].is_number(), "expected executed step reward for {strategy}: {dec}");
        let done = lines.last().unwrap();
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

    // 3. Export F16 and F32 weights and verify inspected precision and consistent params count.
    let f16_path = dir.join("tiny-f16.folo");
    let exp16 = cmd_ok(&["omni", "export", "--model", s(&model), "--output", s(&f16_path)], "--dtype f16");
    assert_eq!(exp16["mode"], "export");
    assert_eq!(exp16["dtype"], "f16");
    assert_eq!(exp16["params"], info1["params"], "export and export --info must report identical params");
    assert!(f16_path.is_file());
    let inspect16 = cmd_ok(&["omni", "export", "--model", s(&f16_path), "--info"], "");
    assert_eq!(inspect16["precision"], "f16");
    assert_eq!(inspect16["params"], info1["params"]);

    let f32_path = dir.join("tiny-f32.folo");
    let exp32 = cmd_ok(&["omni", "export", "--model", s(&model), "--output", s(&f32_path)], "--dtype f32");
    assert_eq!(exp32["mode"], "export");
    assert_eq!(exp32["dtype"], "f32");
    assert_eq!(exp32["params"], info1["params"]);
    assert!(f32_path.is_file());
    let inspect32 = cmd_ok(&["omni", "export", "--model", s(&f32_path), "--info"], "");
    assert_eq!(inspect32["precision"], "f32");

    // Export refuses --output == --model (`usage`) and existing output (`output_exists`).
    cmd_err(&["omni", "export", "--model", s(&model), "--output", s(&model)], "", 2, "usage");
    cmd_err(&["omni", "export", "--model", s(&model), "--output", s(&f16_path)], "", 1, "output_exists");
}

#[test]
fn omni_bench_continuous_workflow_and_class_remap_validation() {
    let dir = TestDir::new("cli-omni-bench-cont-classes");

    // 1. Continuous synth -> train -> bench end-to-end on `arena --continuous`.
    let cont_ds = dir.join("arena_cont");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&cont_ds)],
        "--episodes 3 --steps 5 --size 32 --val-fraction 0.34 --continuous --seed 4",
    );
    let cont_run = dir.join("run_cont");
    cmd_ok(
        &["omni", "train", "--dataset", s(&cont_ds), "--output", s(&cont_run)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema",
    );
    let cont_model = cont_run.join("weights").join("best.folo");
    let cont_raw = cmd_ok(
        &["omni", "bench", "--model", s(&cont_model)],
        "--env arena --episodes 1 --horizon 2 --stress none --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 3",
    );
    let cont_rep: OmniEvalReport = serde_json::from_value(cont_raw).expect("continuous OmniEvalReport");
    assert_eq!(cont_rep.env_name, "arena");
    assert!(cont_rep.world.psnr_1.is_some());

    // 2. Permuted class names are accepted and remapped (including when --env is inferred).
    let permuted = dir.join("breakout_permuted.folo");
    save_tiny_omni_custom(
        &permuted,
        "breakout",
        2,
        false,
        Some(vec!["brick".into(), "ball".into(), "paddle".into()]),
    );
    let perm_raw = cmd_ok(
        &["omni", "bench", "--model", s(&permuted)],
        "--episodes 1 --horizon 2 --stress none --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5",
    );
    let perm_rep: OmniEvalReport = serde_json::from_value(perm_raw).expect("permuted OmniEvalReport");
    assert_eq!(perm_rep.env_name, "breakout");

    // 3. Unknown / mismatched class names are rejected with `invalid_config` (both explicit and inferred).
    let mismatched = dir.join("breakout_bad_classes.folo");
    save_tiny_omni_custom(
        &mismatched,
        "breakout",
        2,
        false,
        Some(vec!["paddle".into(), "ball".into(), "alien".into()]),
    );
    cmd_err(
        &["omni", "bench", "--model", s(&mismatched), "--env", "breakout"],
        "--episodes 1 --horizon 1 --stress none --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["omni", "bench", "--model", s(&mismatched)],
        "--episodes 1 --horizon 1 --stress none --device cpu",
        2,
        "invalid_config",
    );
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
        &[
            "omni",
            "plan",
            "--model",
            s(&model),
            "--env",
            "arena",
            "--objective",
            "reach-zone:player:0.1,0.1,0.9,0.9:1.0",
        ],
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
