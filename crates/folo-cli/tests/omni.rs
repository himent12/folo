//! End-to-end integration tests for `folo omni` (`synth`, `train`, `detect`, `rollout`, `plan`,
//! `bench`, `export`) and `folo describe omni` on deterministic CPU (`tiny-test`, `32x32`) fixtures.

#[path = "omni/adaptive_crops.rs"]
mod adaptive_crops;
mod common;
#[path = "omni/diagnose.rs"]
mod diagnose;
#[path = "omni/latent.rs"]
mod latent;
#[path = "omni/rl_sota.rs"]
mod omni_rl_sota;
#[path = "omni/track.rs"]
mod omni_track;
#[path = "omni/wave2.rs"]
mod omni_wave2;
#[path = "omni/p2_head.rs"]
mod p2_head;
#[path = "omni/stream.rs"]
mod stream;
#[path = "omni/sub_stride.rs"]
mod sub_stride;
#[path = "omni/temporal_confidence.rs"]
mod temporal_confidence;

use common::{
    Cli, OmniOptions, assert_describe_words, assert_described_args, assert_files, assert_match, assert_near,
    assert_omits, assert_scores_desc, damage, described_arg, events_of, first_event, read_json,
    save_tiny_omni, tiny_omni, varr, vf, vs, vu, write_rgb,
};
use folo_api::{OmniEvalReport, OmniRealWorldScorecard};
use folo_core::rng::Rng;
use folo_data::world::{WorldBoxSidecar, open_world};
use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniTrainConfig, OmniTrainer};
use folo_world::WorldActionConfig;
use serde_json::json;

#[test]
fn describe_omni_covers_every_subcommand_and_flag() {
    for &(path, field, wants) in &[
        (
            &["omni"][..],
            "subcommands",
            "synth train rl-train rl-fit detect diagnose rollout plan bench readiness export",
        ),
        (&["omni", "readiness"], "args", "baseline weights env episodes seed conf iou device out"),
        (
            &["omni", "rollout"],
            "args",
            "model vae env image dataset device color_feedback motion_feedback forecast_noise refine_forecast_boxes",
        ),
        (
            &["omni", "plan"],
            "args",
            "model vae strategy horizon samples objectives policy policy_prior_fraction policy_prior_weight env image device",
        ),
        (&["omni", "rl-fit"], "args", "weights vae dataset output device tensor_cores"),
        (
            &["omni", "rl-train"],
            "args",
            "weights vae dataset output resume objectives iterations batch_size horizon gamma lambda actor_lr critic_lr offline_critic_weight bc_weight steps solver hidden_dim critics amp no_amp seed device",
        ),
    ] {
        assert_describe_words(path, field, wants);
    }
    let train = assert_describe_words(
        &["omni", "train"],
        "args",
        "dataset output scale mode device steps batch lr resume transfer_from rare_class_oversample sota motion_flow_weight jepa_cosine_weight jepa_use_ema_target no_jepa_use_ema_target context_corrupt_prob freeze_encoder_epochs encoder_lr_scale dynamics_lr_scale best_metric aux_vision aux_vision_every aux_vision_weight vae p2_head seed amp",
    );
    let detect = assert_describe_words(
        &["omni", "detect"],
        "args",
        "model vae image frames stdin_rgb24 reset_tags dataset predictive_fusion anticipate no_anticipate temporal_confidence conf iou device",
    );
    let bench = assert_describe_words(
        &["omni", "bench"],
        "args",
        "model vae env episodes horizon eval_autonomous eval_passive_stress",
    );
    let diag = assert_describe_words(
        &["omni", "diagnose"],
        "args",
        "model vae dataset split conf nms_conf iou max_det center_radius nwd_scale iou_alpha stal_min_px min_box_size nwd_weight batch max_images device out",
    );
    assert_described_args(
        &diag,
        &[
            ("nwd_scale", json!({"bounds": {"exclusive_minimum": 0.0}})),
            ("stal_min_px", json!({"bounds": {"minimum": 0.0}})),
            ("batch", json!({"bounds": {"minimum": 1}})),
        ],
    );
    assert_described_args(
        &train,
        &[
            ("rare_class_oversample", json!({"bounds": {"minimum": 1, "maximum": 16}})),
            ("dfl_margin", json!({"bounds": {"minimum": 0, "maximum": 4}})),
            ("mal_gamma", json!({"bounds": {"minimum": 0.0, "maximum": 5.0}})),
            ("box_nwd_weight", json!({"bounds": {"minimum": 0.0, "maximum": 1.0}})),
            ("tal_nwd_weight", json!({"bounds": {"minimum": 0.0, "maximum": 1.0}})),
        ],
    );
    assert_match(described_arg(&detect, "reset_tags"), json!({"requires": ["--stdin-rgb24"]}));
    for (desc, name) in [
        (&train, "val_every"),
        (&detect, "anticipate"),
        (&bench, "counterfactual_pairs"),
        (&bench, "mpc_episodes"),
    ] {
        assert_eq!(described_arg(desc, name)["bounds"]["minimum"], 0, "minimum: 0 for {name}");
    }
}

#[test]
fn rl_fit_protects_loose_recordings_before_creating_output_directories() {
    let t = Cli::omni("cli-omni-fit-recordings", "world.folo", "arena");
    t.ok("world synth --env arena --out @replay --format frames --episodes 2 --steps 2 --size 32 --val-fraction 0");
    let ds = t.join("replay");
    let data = open_world(&ds).unwrap();
    let steps = data.loose_episode_files().find(|p| p.ends_with("steps.jsonl")).unwrap().to_path_buf();
    let t = t.with(&[&steps]);
    t.usage("omni rl-fit --weights @world.folo --dataset @replay --output {0} --device cpu");
    t.usage("omni rl-fit --weights @world.folo --dataset @replay --output @replay/episodes/train/policies/actor.folo --device cpu");
    assert!(!ds.join("episodes/train/policies").exists());
    #[cfg(unix)]
    {
        let external = t.join("recording.jsonl");
        std::fs::rename(&steps, &external).unwrap();
        std::os::unix::fs::symlink(&external, &steps).unwrap();
        t.usage("omni rl-fit --weights @world.folo --dataset @replay --output @recording.jsonl --device cpu");
    }
    assert_eq!(open_world(&ds).unwrap().split_sizes(), [2, 0, 0]);
}

#[test]
fn omni_synth_generates_box_annotated_dataset() {
    let t = Cli::new("cli-omni-synth");
    let done = t.ok("omni synth --env arena --out @arena_omni --episodes 4 --steps 6 --size 32 --val-fraction 0.25 --seed 3");
    assert_match(&done, json!({"event": "done", "environment": "arena", "include_boxes": true}));
    assert_match(&done["episodes"], json!({"train": 3, "val": 1}));
    assert!(["total", "train", "val"].iter().all(|k| vu(&done["boxes"][k]) > 0));
    assert_eq!(varr(&done["classes"]).len(), 4);
    assert_files(&t.join("arena_omni"), &["world.yaml", "train_boxes.json", "val_boxes.json"]);
    t.exists("omni synth --env arena --out @arena_omni --episodes 2 --steps 4 --size 32");
}

#[test]
fn omni_train_joint_resume_transfer_and_modes() {
    let t = Cli::new("cli-omni-train");
    t.ok("omni synth --env arena --out @arena_ds --episodes 3 --steps 5 --size 32 --val-fraction 0.34 --seed 11");
    let lines = t.lines("omni train --dataset @arena_ds --output @run_joint --scale tiny-test --mode joint --device cpu --steps 2 --batch 2 --context 2 --lr 0.001 --seed 1 --no-ema");
    assert_match(lines.last().unwrap(), json!({"event": "done", "status": "completed", "mode": "joint"}));
    assert_match(lines.last().unwrap(), json!({"scale": "folo-omni-tiny", "steps_completed": 2}));
    let (last_ckpt, best_w) = (t.join("run_joint/weights/last.folo"), t.join("run_joint/weights/best.folo"));
    assert!(last_ckpt.is_file() && best_w.is_file());
    let best_before = std::fs::read(&best_w).unwrap();

    let res = t.lines("omni train --dataset @arena_ds --output @run_joint --resume @run_joint/weights/last.folo --device cpu --steps 1");
    assert_match(first_event(&res, "step"), json!({"step": 1, "target_steps": 1, "total_step": 3}));
    assert_match(res.last().unwrap(), json!({"event": "done", "steps_completed": 3}));
    assert_eq!(std::fs::read(&best_w).unwrap(), best_before);

    std::fs::copy(&last_ckpt, t.join("bad.folo")).unwrap();
    t.ok("omni export --model @bad.folo --output @from-whole.folo");
    damage(&t.join("bad.folo"), "detect_head.");
    let says = "bad.folo does not match its checksum: it is damaged";
    t.err_msg(1, "invalid_weights", says, "omni export --model @bad.folo --output @from-bad.folo");
    assert!(!t.join("from-bad.folo").exists());

    t.ok("omni synth --env arena --out @short_arena --episodes 2 --steps 2 --size 32 --val-fraction 0.5 --seed 12");
    t.bad("omni train --dataset @short_arena --output @should_not_exist --scale tiny-test --mode joint --device cpu --epochs 1 --batch 2 --context 2 --val-every 1 --no-ema");
    assert!(!t.join("should_not_exist").exists());

    let ss = t.ok("omni train --dataset @arena_ds --output @run_ss --transfer-from @run_joint/weights/best.folo --scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema");
    assert_match(&ss, json!({"event": "done", "mode": "world_self_supervised"}));
    assert!(vu(&ss["transfer"]["loaded"]) > 0);

    t.ok("dataset synth @yolo_ds --images 4 --imgsz 32 --val-frac 0.25 --seed 5");
    let vis = t.ok("omni train --dataset @yolo_ds --output @run_vis --scale tiny-test --mode vision-only --device cpu --steps 1 --batch 2 --size 64x32 --context 2 --no-ema");
    assert_match(&vis, json!({"event": "done", "mode": "vision_only", "steps_completed": 1}));
}

/// The schedule has two steps. A run that goes on past them stays resumable, and a larger `--epochs` extends it.
#[test]
fn omni_train_steps_resume_past_the_schedule() {
    let t = Cli::new("cli-omni-past-schedule");
    t.ok("omni synth --env arena --out @ds --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 61");
    t.ok("omni train --dataset @ds --output @run --scale tiny-test --mode joint --device cpu --steps 2 --batch 4 --context 2 --no-ema");
    for (extra, done, past) in [("--steps 2", 4, Some(2)), ("--steps 2", 6, Some(4)), ("--epochs 4", 8, None)]
    {
        let (code, lines, err) = t.run(&format!(
            "omni train --dataset @ds --output @run --resume @run/weights/last.folo --device cpu {extra}"
        ));
        assert_eq!(code, 0, "{extra}: {err}");
        assert_match(lines.last().unwrap(), json!({"event": "done", "steps_completed": done}));
        // Said once, as text and as a log record.
        let logs = events_of(&lines, "log");
        assert_eq!(
            (logs.len(), err.matches("schedule ended").count()),
            (past.iter().len(), past.iter().len())
        );
        if let Some(step) = past {
            let want = format!(
                "ended at step 2; training continues from step {step} at a constant base rate of 3.00e-4"
            );
            assert!(vs(&logs[0]["message"]).contains(&want) && err.contains(&want), "{extra}: {err}");
        }
    }
}

#[test]
fn omni_train_rare_class_oversample_epochs_steps_and_resume() {
    let t = Cli::new("cli-omni-rare-os");
    t.ok("omni synth --env arena --out @imbalanced_ds --episodes 3 --steps 5 --size 32 --val-fraction 0.0 --seed 21");
    let ds = t.join("imbalanced_ds");

    let sidecar_path = ds.join("train_boxes.json");
    let mut sidecar: WorldBoxSidecar = read_json(&sidecar_path);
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

    t.bads(&[
        "omni train --dataset @imbalanced_ds --scale tiny-test --device cpu --steps 1 --rare-class-oversample 0",
        "omni train --dataset @imbalanced_ds --scale tiny-test --device cpu --steps 1 --rare-class-oversample 17",
    ]);

    let ep1 = t.ok("omni train --dataset @imbalanced_ds --output @run_ep_1 --scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --no-ema --no-val --seed 3 --rare-class-oversample 1");
    let ep4 = t.ok("omni train --dataset @imbalanced_ds --output @run_ep_4 --scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --no-ema --no-val --seed 3 --rare-class-oversample 4");
    assert!(ep1["rare_class_oversample"] == 1 && ep4["rare_class_oversample"] == 4);
    assert!(vu(&ep4["steps_completed"]) > vu(&ep1["steps_completed"]));

    let st0 = t.ok("omni train --dataset @imbalanced_ds --output @run_steps --scale tiny-test --mode joint --device cpu --steps 2 --batch 4 --context 2 --rare-class-oversample 4 --no-ema --seed 3");
    assert_match(&st0, json!({"rare_class_oversample": 4, "steps_completed": 2}));
    t.bad("omni train --dataset @imbalanced_ds --output @run_steps --resume @run_steps/weights/last.folo --device cpu --steps 1 --rare-class-oversample 2");
    let st3 = t.ok("omni train --dataset @imbalanced_ds --output @run_steps --resume @run_steps/weights/last.folo --device cpu --steps 1 --rare-class-oversample 4");
    let st4 = t.ok("omni train --dataset @imbalanced_ds --output @run_steps --resume @run_steps/weights/last.folo --device cpu --steps 1");
    assert_match(&st3, json!({"rare_class_oversample": 4, "steps_completed": 3}));
    assert_match(&st4, json!({"rare_class_oversample": 4, "steps_completed": 4}));

    // Resuming grad_accum_steps=2 via --steps 1 matches OmniTrainer::run_steps(1) bit-for-bit.
    let train_ds: std::sync::Arc<dyn folo_data::world::WorldDataset> =
        std::sync::Arc::new(open_world(&ds).unwrap().train);
    let act = WorldActionConfig::from_action_space(train_ds.action_space()).unwrap();
    let mcfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], sidecar.classes.len(), 2, act)
        .with_class_names(sidecar.classes)
        .with_reward_done(true);
    let run_ga = t.join("run_grad_accum");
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
        ..Default::default()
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

    let ga_lines = t.lines("omni train --dataset @imbalanced_ds --output @run_grad_accum --resume @run_grad_accum/weights/last.folo --device cpu --steps 1");
    let step_evs = events_of(&ga_lines, "step");
    assert_eq!(step_evs.len(), 1);
    assert_match(step_evs[0], json!({"total_step": steps_before + 1, "skipped": false}));
    assert_match(ga_lines.last().unwrap(), json!({"steps_completed": steps_before + 1, "steps_skipped": 0}));

    let cli_file = folo_nn::io::FoloFile::open(&ga_ckpt).unwrap();
    let bits =
        |x: &folo_core::Tensor| x.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for nt in folo_nn::Module::named_tensors(ref_trainer.model()) {
        assert_eq!(bits(&cli_file.tensor(&nt.name).unwrap()), bits(&nt.tensor), "weight `{}`", nt.name);
    }
}

#[test]
fn omni_detect_single_temporal_and_anticipate() {
    let t = Cli::omni("cli-omni-detect", "tiny_omni.folo", "arena");
    write_rgb(&t.join("frame.png"), 32, 32, [40, 180, 220]);
    let single =
        t.ok("omni detect --model @tiny_omni.folo --image @frame.png --conf 0.25 --iou 0.7 --device cpu");
    assert_match(&single, json!({"event": "done", "mode": "single", "frames": 1}));
    assert!(single["detections"].is_array());

    write_rgb(&t.join("frames/0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&t.join("frames/0001.png"), 32, 32, [35, 130, 210]);
    let lines = t.lines("omni detect --model @tiny_omni.folo --frames @frames --predictive-fusion on --anticipate 2 --actions 1,2 --device cpu");
    let fe = events_of(&lines, "frame");
    assert!(fe.len() == 2 && fe[0]["used_prior"] == false && fe[1]["used_prior"] == true);
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "mode": "temporal", "predictive_fusion": true}));
    assert_eq!(varr(&done["anticipated"]).len(), 2);

    t.ok(
        "omni synth --env arena --out @arena_ds --episodes 2 --steps 4 --size 32 --val-fraction 0.5 --seed 2",
    );
    let dsv = t.ok("omni detect --model @tiny_omni.folo --dataset @arena_ds --split val --episode 0 --max-frames 3 --predictive-fusion off --device cpu");
    assert_match(&dsv, json!({"event": "done", "predictive_fusion": false, "frames": 3}));

    write_rgb(&t.join("rect_64x48.png"), 64, 48, [80, 140, 200]);
    let sl = t.lines(
        "omni detect --model @tiny_omni.folo --image @rect_64x48.png --conf 0.001 --iou 0.7 --device cpu",
    );
    let tl = t.lines("omni detect --model @tiny_omni.folo --image @rect_64x48.png --anticipate 1 --conf 0.001 --iou 0.7 --device cpu");
    let (sf, tf, ta) = (first_event(&sl, "frame"), first_event(&tl, "frame"), first_event(&tl, "anticipate"));
    assert!(
        sf["image"] == json!([64, 48]) && tf["image"] == json!([64, 48]) && ta["image"] == json!([64, 48])
    );
    assert_eq!(sf["detections"], tf["detections"]);
    let dets = varr(&sf["detections"]);
    assert!(!dets.is_empty());
    let mut scaled_beyond_32 = false;
    for b in dets {
        let (x1, y1, x2, y2) = (vf(&b["x1"]), vf(&b["y1"]), vf(&b["x2"]), vf(&b["y2"]));
        assert!((0.0..=64.0).contains(&x1) && (0.0..=64.0).contains(&x2));
        assert!((0.0..=48.0).contains(&y1) && (0.0..=48.0).contains(&y2));
        scaled_beyond_32 |= x2 > 32.0 || y2 > 32.0;
    }
    assert!(scaled_beyond_32 && ta.get("uncertainty").is_none());

    // Calibrated weights populate `uncertainty` on both NDJSON `anticipate` events and `done.anticipated[*]`.
    let cal_p = t.join("tiny_omni_calibrated.folo");
    let (cfg, space) = tiny_omni(&cal_p, "arena", 7);
    let m = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(7)).unwrap();
    let cal =
        folo_omni::OmniCalibration { cls_temperature: 1.5, horizon_decay_lambda: 0.25, ..Default::default() };
    let meta = folo_omni::OmniWeightsMeta::new(cfg, folo_world::OdeSolver::Euler, 1, Some(space))
        .unwrap()
        .with_calibration(cal)
        .unwrap();
    folo_omni::save_omni_weights(&cal_p, &m, &meta, None).unwrap();

    let cl = t.lines("omni detect --model @tiny_omni_calibrated.folo --image @frame.png --anticipate 2 --conf 0.001 --iou 0.7 --device cpu");
    let (ant_evs, cal_ant) = (events_of(&cl, "anticipate"), varr(&cl.last().unwrap()["anticipated"]));
    assert_eq!((ant_evs.len(), cal_ant.len()), (2, 2));
    assert_near(&ant_evs[0]["uncertainty"]["reliability"], 1.0, 1e-4);
    assert_near(&ant_evs[1]["uncertainty"]["reliability"], (-0.25f64).exp(), 1e-4);
    for i in 0..2 {
        assert_near(
            &cal_ant[i]["uncertainty"]["reliability"],
            vf(&ant_evs[i]["uncertainty"]["reliability"]),
            1e-6,
        );
    }
}

#[test]
fn omni_rollout_env_and_image_with_saved_frames() {
    let t = Cli::omni("cli-omni-rollout", "tiny_omni.folo", "arena");
    let lines = t.lines("omni rollout --model @tiny_omni.folo --env arena --actions 1,2,3 --horizon 3 --solver heun --denoise-steps 1 --device cpu");
    let steps = events_of(&lines, "step");
    assert_eq!(steps.len(), 3);
    assert!(steps.iter().all(|st| st["anticipated_detections"].is_array() && st["reward"].is_number()));
    assert!(steps.iter().all(|st| st["done"].is_string() && st["psnr"].is_number()));
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "solver": "heun", "horizon": 3}));
    assert!(vf(&done["fps"]) > 0.0);

    write_rgb(&t.join("seed.png"), 32, 32, [20, 60, 100]);
    let di = t.ok("omni rollout --model @tiny_omni.folo --image @seed.png --out-dir @pred_frames --actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu --color-feedback --forecast-noise antithetic");
    assert_match(&di, json!({"event": "done", "color_feedback": true, "motion_feedback": false}));
    assert_eq!((&di["forecast_noise"], varr(&di["saved_frames"]).len()), (&json!("antithetic"), 2));
    assert_files(&t.join("pred_frames"), &["step_0001.png", "step_0002.png"]);
    t.usage("omni rollout --model @tiny_omni.folo --image @seed.png --out-dir @pred_frames --actions 0 --horizon 1 --motion-feedback --color-feedback");
    t.exists("omni rollout --model @tiny_omni.folo --image @seed.png --out-dir @pred_frames --actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu");
}

#[test]
fn forecast_filter_preserves_the_first_step_and_only_changes_detections() {
    let t = Cli::omni("cli-forecast-boxes", "omni.folo", "arena");
    let raw = t.lines("omni rollout --model @omni.folo --env arena --actions 1,2 --horizon 2 --solver euler --denoise-steps 1 --device cpu --conf 0");
    let flt = t.lines("omni rollout --model @omni.folo --env arena --actions 1,2 --horizon 2 --solver euler --denoise-steps 1 --device cpu --conf 0 --refine-forecast-boxes");
    assert!(
        raw.last().unwrap()["refine_forecast_boxes"] == false
            && flt.last().unwrap()["refine_forecast_boxes"] == true
    );
    for (i, (a, b)) in raw.iter().zip(&flt).take(2).enumerate() {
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
            assert_scores_desc(after);
        }
    }
}

#[test]
fn omni_plan_strategies_and_objectives() {
    let t = Cli::omni("cli-omni-plan", "tiny_omni.folo", "breakout");
    let beam = t.ok("omni plan --model @tiny_omni.folo --env breakout --objective neural-reward:1.0 --objective approach:paddle:ball:2.0 --objective avoid:paddle:brick:1.0 --objective align-axis:paddle:ball:x:0.5 --objective keep-visible:ball:0.5 --objective survive:2.0 --strategy beam --horizon 2 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu");
    assert_match(&beam, json!({"event": "done", "strategy": "beam", "steps_executed": 1}));
    assert!(
        varr(&beam["objectives"]).len() == 6
            && beam["best_action"].is_u64()
            && beam["best_action_desc"].is_string()
    );

    write_rgb(&t.join("seed.png"), 32, 32, [10, 20, 30]);
    for (strat, extra) in [
        ("exhaustive", "--horizon 1 --samples 4"),
        ("cem", "--horizon 2 --samples 4 --iterations 1 --elites 2"),
        ("mppi", "--horizon 2 --samples 4 --iterations 1"),
    ] {
        let s = format!(
            "omni plan --model @tiny_omni.folo --image @seed.png --strategy {strat} {extra} --denoise-steps 1 --steps 1 --device cpu"
        );
        let lines = t.lines(&s);
        assert!(first_event(&lines, "decision")["imagined_reward"].is_number());
        let done = lines.last().unwrap();
        assert_match(done, json!({"event": "done", "strategy": strat}));
        assert!(vf(&done["mean_planning_ms"]) >= 0.0);
    }
}

#[test]
fn omni_bench_and_export() {
    let t = Cli::omni("cli-omni-bench-export", "tiny_omni.folo", "breakout");
    let raw = t.ok("omni bench --model @tiny_omni.folo --out @report.json --env breakout --episodes 1 --horizon 2 --stress occlusion:2 --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5");
    assert_omits(&raw, &["autonomous_forecast", "autonomous_world", "passive_stress_detection"]);
    let r: OmniEvalReport = serde_json::from_value(raw).unwrap();
    assert!(r.env_name == "breakout" && !r.fingerprint.is_empty() && r.detection.num_frames > 0);
    assert!(
        r.stress_detection.len() == 1
            && r.stress_detection[0].condition == "occlusion"
            && r.stress_detection[0].severity == 2
    );
    assert!(!r.forecast.is_empty() && r.world.psnr_1.is_some() && r.speed.rollout_fps >= 0.0);
    assert_eq!(read_json::<OmniEvalReport>(&t.join("report.json")).fingerprint, r.fingerprint);

    let (ac, al, aerr) = t.run("omni bench --model @tiny_omni.folo --env breakout --episodes 1 --horizon 2 --stress occlusion:2 --counterfactual-pairs 0 --denoise-steps 1 --device cpu --seed 5 --eval-autonomous --eval-passive-stress");
    assert!(ac == 0 && aerr.contains("axis 3 vs 3b") && aerr.contains("axis 2b passive"), "{aerr}");
    let ar: OmniEvalReport = serde_json::from_value(al.last().unwrap().clone()).unwrap();
    let aw = ar.autonomous_world.expect("autonomous_world present");
    assert!(ar.autonomous_forecast.len() == ar.forecast.len() && ar.fingerprint != r.fingerprint);
    assert!(aw.psnr_1.is_some_and(f64::is_finite) && aw.psnr_mean.is_some_and(f64::is_finite));
    assert!(
        aw.copy_last_delta_psnr.is_some_and(f64::is_finite)
            && aw.oracle_gap_map50_h1.is_some_and(f64::is_finite)
    );
    assert!(aw.oracle_gap_map50_mean.is_some_and(f64::is_finite) && ar.passive_stress_detection.len() == 1);
    assert_eq!(ar.passive_stress_detection[0].condition, "occlusion");

    let info1 = t.ok("omni export --model @tiny_omni.folo --info");
    let w = json!({"mode": "inspect", "task": "omni", "arch": "folo-omni-tiny", "num_classes": 3});
    assert_match(&info1, w);
    let w2 = json!({"mode": "inspect", "params": info1["params"]});
    assert_match(&t.ok("omni export --model @tiny_omni.folo"), w2);

    for (dt, file) in [("f16", "tiny-f16.folo"), ("f32", "tiny-f32.folo")] {
        let exp = t.ok(&format!("omni export --model @tiny_omni.folo --output @{file} --dtype {dt}"));
        assert_match(&exp, json!({"mode": "export", "dtype": dt, "params": info1["params"]}));
        assert!(t.join(file).is_file());
        let inf = t.ok(&format!("omni export --model @{file} --info"));
        assert_match(&inf, json!({"precision": dt, "params": info1["params"]}));
    }
    t.usage("omni export --model @tiny_omni.folo --output @tiny_omni.folo");
    t.exists("omni export --model @tiny_omni.folo --output @tiny-f16.folo");
}

#[test]
fn omni_bench_continuous_workflow_and_class_remap_validation() {
    let t = Cli::new("cli-omni-bench-cont-classes");
    t.ok("omni synth --env arena --out @arena_cont --episodes 3 --steps 5 --size 32 --val-fraction 0.34 --continuous --seed 4");
    t.ok("omni train --dataset @arena_cont --output @run_cont --scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema");
    let raw = t.ok("omni bench --model @run_cont/weights/best.folo --env arena --episodes 1 --horizon 2 --stress none --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 3");
    let cont_rep: OmniEvalReport = serde_json::from_value(raw).unwrap();
    assert!(cont_rep.env_name == "arena" && cont_rep.world.psnr_1.is_some());

    for (file, names) in [
        ("breakout_permuted.folo", ["brick", "ball", "paddle"]),
        ("breakout_bad_classes.folo", ["paddle", "ball", "alien"]),
    ] {
        save_tiny_omni(
            &t.join(file),
            "breakout",
            7,
            OmniOptions { classes: Some(names.map(str::to_owned).into()), ..Default::default() },
        );
    }
    let perm_raw = t.ok("omni bench --model @breakout_permuted.folo --episodes 1 --horizon 2 --stress none --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5");
    assert_eq!(serde_json::from_value::<OmniEvalReport>(perm_raw).unwrap().env_name, "breakout");
    t.bads(&[
        "omni bench --model @breakout_bad_classes.folo --env breakout --episodes 1 --horizon 1 --stress none --device cpu",
        "omni bench --model @breakout_bad_classes.folo --episodes 1 --horizon 1 --stress none --device cpu",
    ]);
}

#[test]
fn omni_readiness_baselines_and_weights_roundtrip() {
    let t = Cli::new("cli-omni-readiness");
    let raw = t.ok("omni readiness --baseline tracker --out @tracker_scorecard.json --episodes 1 --seed 3");
    let card: OmniRealWorldScorecard = serde_json::from_value(raw).unwrap();
    assert!(
        card.entry_name == "detector-kalman-tracker"
            && card.engine_version == folo_api::OMNI_READINESS_ENGINE_VERSION
    );
    assert!(
        card.capabilities.len() == 8
            && card.sustained_occlusion_map50.len() == 4
            && card.resolution_scaling.len() == 2
    );
    assert!(card.vs_tracker_delta_map50 == 0.0 && card.fingerprint.len() == 32 && card.is_finite());
    let saved_bytes = std::fs::read(t.join("tracker_scorecard.json")).unwrap();
    let saved: OmniRealWorldScorecard = serde_json::from_slice(&saved_bytes).unwrap();
    assert!(
        saved.fingerprint == card.fingerprint
            && saved.entry_name == card.entry_name
            && saved.capabilities.len() == 8
    );

    t.exists("omni readiness --baseline tracker --out @tracker_scorecard.json --episodes 1 --seed 3");
    assert_eq!(std::fs::read(t.join("tracker_scorecard.json")).unwrap(), saved_bytes);
    t.bad("omni readiness --baseline tracker --episodes 1 --device bogus");

    tiny_omni(&t.join("tiny_omni.folo"), "arena", 7);
    let w_raw = t.ok("omni readiness --weights @tiny_omni.folo --env arena --episodes 1 --seed 5 --denoise-steps 1 --device cpu");
    let w_card: OmniRealWorldScorecard = serde_json::from_value(w_raw).unwrap();
    assert!(w_card.entry_name == "tiny_omni" && w_card.capabilities.len() == 8 && w_card.is_finite());
    t.usage("omni readiness --episodes 1");
}

#[test]
fn omni_error_codes_and_invalid_args() {
    let t = Cli::omni("cli-omni-errors", "tiny_omni.folo", "arena");
    let e = t.bad("omni diagnose --model missing.folo --dataset unused --max-det 0 --nwd-weight 2");
    assert_eq!(e["message"], "--max-det must be at least 1, got 0");
    let e = t.bad("omni plan --model missing.folo --image unused.jpg --policy-prior-fraction 2 --policy-prior-weight NaN");
    assert_eq!(e["message"], "--policy-prior-fraction must be finite in 0..=1, got 2");
    let e = t.bad("omni plan --model missing.folo --image unused.jpg --terminal-penalty=-1");
    assert_eq!(e["message"], "--terminal-penalty must be finite and >= 0, got -1");
    std::fs::write(t.join("bogus.folo"), b"not a folo file").unwrap();
    t.errs(&[
        (3, "world_env_not_found", "omni synth --env nonexistent --out @out --episodes 1 --steps 2 --size 32"),
        (3, "model_not_found", "omni export --model @missing.folo --info"),
        (1, "invalid_weights", "omni export --model @bogus.folo --info"),
        (2, "invalid_config", "omni detect --model @tiny_omni.folo --image @bogus.folo --conf 1.5 --device cpu"),
        (2, "invalid_config", "omni plan --model @tiny_omni.folo --env arena --objective bogus:1 --horizon 1 --device cpu"),
        (2, "invalid_config", "omni plan --model @tiny_omni.folo --env arena --objective reach-zone:player:0.1,0.1,0.9,0.9:1.0 --horizon 1 --device cpu"),
        (2, "invalid_config", "omni bench --model @tiny_omni.folo --env arena --stress bogus:3 --episodes 1 --horizon 1 --device cpu"),
        (2, "invalid_action", "omni rollout --model @tiny_omni.folo --env arena --actions 999 --horizon 1 --device cpu"),
        (2, "usage", "omni detect --model @tiny_omni.folo"),
        (2, "usage", "omni export --model @tiny_omni.folo --info --output @out.folo"),
    ]);
}
