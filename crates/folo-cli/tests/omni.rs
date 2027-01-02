//! End-to-end integration tests for `folo omni` (`synth`, `train`, `detect`, `rollout`, `plan`,
//! `bench`, `readiness`, `export`, `rl-fit`) and `folo describe omni` on deterministic CPU fixtures.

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
    Cli, OmniOptions, assert_files, assert_match, assert_near, assert_omits, assert_scores_desc, events_of,
    first_event, log_messages, read_json, save_tiny_omni, tiny_omni, varr, vf, vu, write_rgb,
};
use folo_api::{OmniEvalReport, OmniRealWorldScorecard};
use folo_core::rng::Rng;
use folo_data::world::{WorldBoxSidecar, open_world};
use folo_omni::FoloOmniModel;
use serde_json::json;

#[test]
fn omni_synth_train_resume_transfer_modes_and_past_schedule() {
    let t = Cli::new("cli-omni-train");

    // 1. `omni synth` generates box-annotated dataset and refuses overwrite.
    let done = t.ok("omni synth --env arena --out @arena_ds --episodes 4 --steps 5 --size 32 --val-fraction 0.25 --seed 11");
    assert_match(
        &done,
        json!({"event": "done", "environment": "arena", "include_boxes": true, "episodes": {"train": 3, "val": 1}}),
    );
    assert!(
        ["total", "train", "val"].iter().all(|k| vu(&done["boxes"][k]) > 0)
            && varr(&done["classes"]).len() == 4
    );
    assert_files(&t.join("arena_ds"), &["world.yaml", "train_boxes.json", "val_boxes.json"]);
    t.exists("omni synth --env arena --out @arena_ds --episodes 2 --steps 4 --size 32");

    // 3. Joint train + resume preserving best weights, short-val guard, transfer, vision-only.
    let lines = t.lines("omni train --dataset @arena_ds --output @run_joint --scale tiny-test --mode joint --device cpu --steps 2 --batch 2 --context 2 --lr 0.001 --seed 1 --no-ema");
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "status": "completed", "mode": "joint", "scale": "folo-omni-tiny", "steps_completed": 2}),
    );
    let (last_ckpt, best_w) = (t.join("run_joint/weights/last.folo"), t.join("run_joint/weights/best.folo"));
    assert!(last_ckpt.is_file() && best_w.is_file());
    let best_before = std::fs::read(&best_w).unwrap();
    let res = t.lines("omni train --dataset @arena_ds --output @run_joint --resume @run_joint/weights/last.folo --device cpu --steps 1");
    assert_match(first_event(&res, "step"), json!({"step": 1, "target_steps": 1, "total_step": 3}));
    assert_match(res.last().unwrap(), json!({"event": "done", "steps_completed": 3}));
    assert_eq!(std::fs::read(&best_w).unwrap(), best_before);

    t.ok("omni synth --env arena --out @short_arena --episodes 2 --steps 2 --size 32 --val-fraction 0.5 --seed 12");
    t.bad("omni train --dataset @short_arena --output @should_not_exist --scale tiny-test --mode joint --device cpu --epochs 1 --batch 2 --context 2 --val-every 1 --no-ema");
    assert!(!t.join("should_not_exist").exists());

    let ss = t.ok("omni train --dataset @arena_ds --output @run_ss --transfer-from @run_joint/weights/best.folo --scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema");
    assert!(ss["mode"] == "world_self_supervised" && vu(&ss["transfer"]["loaded"]) > 0);
    t.ok("dataset synth @yolo_ds --images 4 --imgsz 32 --val-frac 0.25 --seed 5");
    assert_match(&t.ok("omni train --dataset @yolo_ds --output @run_vis --scale tiny-test --mode vision-only --device cpu --steps 1 --batch 2 --size 64x32 --context 2 --no-ema"), json!({"event": "done", "mode": "vision_only", "steps_completed": 1}));

    // 3. Resuming past the 2-step schedule warns once; `--epochs 4` extends it.
    t.ok("omni synth --env arena --out @ds_sched --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 61");
    t.ok("omni train --dataset @ds_sched --output @run_sched --scale tiny-test --mode joint --device cpu --steps 2 --batch 4 --context 2 --no-ema");
    for (extra, steps_done, past) in [("--steps 2", 4, true), ("--epochs 4", 8, false)] {
        let (lines, err) = t.both(&format!(
            "omni train --dataset @ds_sched --output @run_sched --resume @run_sched --device cpu {extra}"
        ));
        assert_match(lines.last().unwrap(), json!({"event": "done", "steps_completed": steps_done}));
        assert_eq!(
            (log_messages(&lines).len(), err.matches("schedule ended").count()),
            (usize::from(past), usize::from(past))
        );
    }
}

#[test]
fn omni_train_rare_class_oversample_and_resume() {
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

    t.bad("omni train --dataset @imbalanced_ds --scale tiny-test --device cpu --steps 1 --rare-class-oversample 0");
    let ep1 = t.ok("omni train --dataset @imbalanced_ds --output @run_ep_1 --scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --no-ema --no-val --seed 3 --rare-class-oversample 1");
    let ep4 = t.ok("omni train --dataset @imbalanced_ds --output @run_ep_4 --scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --no-ema --no-val --seed 3 --rare-class-oversample 4");
    assert!(
        ep1["rare_class_oversample"] == 1
            && ep4["rare_class_oversample"] == 4
            && vu(&ep4["steps_completed"]) > vu(&ep1["steps_completed"])
    );
    t.bad("omni train --dataset @imbalanced_ds --output @run_ep_4 --resume @run_ep_4/weights/last.folo --device cpu --steps 1 --rare-class-oversample 2");
}

#[test]
fn omni_detect_rollout_forecast_filter_and_rl_fit_guards() {
    let t = Cli::omni("cli-omni-detect-rollout", "tiny_omni.folo", "arena");
    write_rgb(&t.join("frame.png"), 32, 32, [40, 180, 220]);
    write_rgb(&t.join("frames/0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&t.join("frames/0001.png"), 32, 32, [35, 130, 210]);
    write_rgb(&t.join("rect_64x48.png"), 64, 48, [80, 140, 200]);

    // 1. Detect: single, temporal + anticipate, dataset split, rectangular scaling, calibrated uncertainty.
    let single =
        t.ok("omni detect --model @tiny_omni.folo --image @frame.png --conf 0.25 --iou 0.7 --device cpu");
    assert!(single["mode"] == "single" && single["frames"] == 1 && single["detections"].is_array());
    let lines = t.lines("omni detect --model @tiny_omni.folo --frames @frames --predictive-fusion on --anticipate 2 --actions 1,2 --device cpu");
    let fe = events_of(&lines, "frame");
    assert!(
        fe.len() == 2
            && fe[0]["used_prior"] == false
            && fe[1]["used_prior"] == true
            && varr(&lines.last().unwrap()["anticipated"]).len() == 2
    );
    t.ok(
        "omni synth --env arena --out @arena_ds --episodes 2 --steps 4 --size 32 --val-fraction 0.5 --seed 2",
    );
    assert_match(&t.ok("omni detect --model @tiny_omni.folo --dataset @arena_ds --split val --episode 0 --max-frames 3 --predictive-fusion off --device cpu"), json!({"event": "done", "predictive_fusion": false, "frames": 3}));

    let sl = t.lines(
        "omni detect --model @tiny_omni.folo --image @rect_64x48.png --conf 0.001 --iou 0.7 --device cpu",
    );
    let tl = t.lines("omni detect --model @tiny_omni.folo --image @rect_64x48.png --anticipate 1 --conf 0.001 --iou 0.7 --device cpu");
    let (sf, tf, ta) = (first_event(&sl, "frame"), first_event(&tl, "frame"), first_event(&tl, "anticipate"));
    assert!(
        sf["image"] == json!([64, 48])
            && sf["detections"] == tf["detections"]
            && ta.get("uncertainty").is_none()
    );
    let dets = varr(&sf["detections"]);
    assert!(
        !dets.is_empty()
            && dets.iter().all(|b| (0.0..=64.0).contains(&vf(&b["x1"]))
                && (0.0..=64.0).contains(&vf(&b["x2"]))
                && (0.0..=48.0).contains(&vf(&b["y1"]))
                && (0.0..=48.0).contains(&vf(&b["y2"])))
    );
    assert!(dets.iter().any(|b| vf(&b["x2"]) > 32.0 || vf(&b["y2"]) > 32.0));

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
    assert_near(&ant_evs[0]["uncertainty"]["reliability"], 1.0, 1e-4);
    assert_near(&ant_evs[1]["uncertainty"]["reliability"], (-0.25f64).exp(), 1e-4);
    assert_near(
        &cal_ant[1]["uncertainty"]["reliability"],
        vf(&ant_evs[1]["uncertainty"]["reliability"]),
        1e-6,
    );

    // 2. Rollout (env, saved frames, feedback conflict/exists, and `--refine-forecast-boxes`).
    let rl = t.lines("omni rollout --model @tiny_omni.folo --env arena --actions 1,2,3 --horizon 3 --solver heun --denoise-steps 1 --device cpu");
    let steps = events_of(&rl, "step");
    assert!(
        steps.len() == 3
            && steps.iter().all(|st| st["anticipated_detections"].is_array()
                && st["reward"].is_number()
                && st["done"].is_string()
                && st["psnr"].is_number())
    );
    assert!(rl.last().unwrap()["solver"] == "heun" && vf(&rl.last().unwrap()["fps"]) > 0.0);

    let di = t.ok("omni rollout --model @tiny_omni.folo --image @frame.png --out-dir @pred_frames --actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu --color-feedback --forecast-noise antithetic");
    assert_match(
        &di,
        json!({"event": "done", "color_feedback": true, "motion_feedback": false, "forecast_noise": "antithetic"}),
    );
    assert_files(&t.join("pred_frames"), &["step_0001.png", "step_0002.png"]);
    t.usage("omni rollout --model @tiny_omni.folo --image @frame.png --out-dir @pred_frames --actions 0 --horizon 1 --motion-feedback --color-feedback");
    t.exists("omni rollout --model @tiny_omni.folo --image @frame.png --out-dir @pred_frames --actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu");

    let raw = t.lines("omni rollout --model @tiny_omni.folo --env arena --actions 1,2 --horizon 2 --solver euler --denoise-steps 1 --device cpu --conf 0");
    let flt = t.lines("omni rollout --model @tiny_omni.folo --env arena --actions 1,2 --horizon 2 --solver euler --denoise-steps 1 --device cpu --conf 0 --refine-forecast-boxes");
    assert!(
        raw.last().unwrap()["refine_forecast_boxes"] == false
            && flt.last().unwrap()["refine_forecast_boxes"] == true
    );
    for (i, (a, b)) in raw.iter().zip(&flt).take(2).enumerate() {
        for k in ["reward", "done_prob", "psnr", "step"] {
            assert_eq!(a[k], b[k]);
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

    // 3. `rl-fit` protects loose recordings (including Unix symlinks) before creating output dirs.
    t.ok("world synth --env arena --out @replay --format frames --episodes 2 --steps 2 --size 32 --val-fraction 0");
    let ds = t.join("replay");
    let steps_p = open_world(&ds)
        .unwrap()
        .loose_episode_files()
        .find(|p| p.ends_with("steps.jsonl"))
        .unwrap()
        .to_path_buf();
    let tw = t.sub("").with(&[&steps_p]);
    tw.usage("omni rl-fit --weights @tiny_omni.folo --dataset @replay --output {0} --device cpu");
    tw.usage("omni rl-fit --weights @tiny_omni.folo --dataset @replay --output @replay/episodes/train/policies/actor.folo --device cpu");
    assert!(!ds.join("episodes/train/policies").exists());
    #[cfg(unix)]
    {
        let external = t.join("recording.jsonl");
        std::fs::rename(&steps_p, &external).unwrap();
        std::os::unix::fs::symlink(&external, &steps_p).unwrap();
        tw.usage(
            "omni rl-fit --weights @tiny_omni.folo --dataset @replay --output @recording.jsonl --device cpu",
        );
    }
    assert_eq!(open_world(&ds).unwrap().split_sizes(), [2, 0, 0]);
}

#[test]
fn omni_plan_bench_export_readiness_and_errors() {
    let t = Cli::omni("cli-omni-plan-bench", "tiny_omni.folo", "breakout");
    write_rgb(&t.join("seed.png"), 32, 32, [10, 20, 30]);

    // 1. Plan strategies (`beam`, `exhaustive`, `cem`, `mppi`) + objectives.
    let beam = t.ok("omni plan --model @tiny_omni.folo --env breakout --objective neural-reward:1.0 --objective approach:paddle:ball:2.0 --objective avoid:paddle:brick:1.0 --objective align-axis:paddle:ball:x:0.5 --objective keep-visible:ball:0.5 --objective survive:2.0 --strategy beam --horizon 2 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu");
    assert!(
        beam["strategy"] == "beam"
            && varr(&beam["objectives"]).len() == 6
            && beam["best_action"].is_u64()
            && beam["best_action_desc"].is_string()
    );
    let cem = t.lines("omni plan --model @tiny_omni.folo --image @seed.png --strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --denoise-steps 1 --steps 1 --device cpu");
    assert!(
        first_event(&cem, "decision")["imagined_reward"].is_number()
            && cem.last().unwrap()["strategy"] == "cem"
            && vf(&cem.last().unwrap()["mean_planning_ms"]) >= 0.0
    );

    // 2. Bench (standard, autonomous + passive stress, continuous, class remap validation) + export.
    let raw = t.ok("omni bench --model @tiny_omni.folo --out @report.json --env breakout --episodes 1 --horizon 2 --stress occlusion:2 --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5");
    assert_omits(&raw, &["autonomous_forecast", "autonomous_world", "passive_stress_detection"]);
    let r: OmniEvalReport = serde_json::from_value(raw).unwrap();
    assert!(
        r.env_name == "breakout"
            && !r.fingerprint.is_empty()
            && r.stress_detection.len() == 1
            && r.world.psnr_1.is_some()
    );
    assert_eq!(read_json::<OmniEvalReport>(&t.join("report.json")).fingerprint, r.fingerprint);

    let (ac, al, aerr) = t.run("omni bench --model @tiny_omni.folo --env breakout --episodes 1 --horizon 2 --stress occlusion:2 --counterfactual-pairs 0 --denoise-steps 1 --device cpu --seed 5 --eval-autonomous --eval-passive-stress");
    assert!(ac == 0 && aerr.contains("axis 3 vs 3b") && aerr.contains("axis 2b passive"));
    let ar: OmniEvalReport = serde_json::from_value(al.last().unwrap().clone()).unwrap();
    let aw = ar.autonomous_world.expect("autonomous_world present");
    assert!(
        ar.autonomous_forecast.len() == ar.forecast.len()
            && ar.fingerprint != r.fingerprint
            && aw.psnr_1.is_some_and(f64::is_finite)
            && aw.oracle_gap_map50_mean.is_some_and(f64::is_finite)
            && ar.passive_stress_detection.len() == 1
    );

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
    assert_eq!(serde_json::from_value::<OmniEvalReport>(t.ok("omni bench --model @breakout_permuted.folo --episodes 1 --horizon 2 --stress none --counterfactual-pairs 1 --denoise-steps 1 --device cpu --seed 5")).unwrap().env_name, "breakout");
    t.bad("omni bench --model @breakout_bad_classes.folo --env breakout --episodes 1 --horizon 1 --stress none --device cpu");

    let info1 = t.ok("omni export --model @tiny_omni.folo --info");
    assert_match(
        &info1,
        json!({"mode": "inspect", "task": "omni", "arch": "folo-omni-tiny", "num_classes": 3}),
    );
    assert_match(
        &t.ok("omni export --model @tiny_omni.folo --output @tiny-f16.folo --dtype f16"),
        json!({"mode": "export", "dtype": "f16", "params": info1["params"]}),
    );
    assert_match(
        &t.ok("omni export --model @tiny-f16.folo --info"),
        json!({"precision": "f16", "params": info1["params"]}),
    );
    t.usage("omni export --model @tiny_omni.folo --output @tiny_omni.folo");
    t.exists("omni export --model @tiny_omni.folo --output @tiny-f16.folo");

    // 3. Readiness baseline roundtrip.
    let card: OmniRealWorldScorecard = serde_json::from_value(
        t.ok("omni readiness --baseline tracker --out @tracker_scorecard.json --episodes 1 --seed 3"),
    )
    .unwrap();
    assert!(
        card.entry_name == "detector-kalman-tracker"
            && card.engine_version == folo_api::OMNI_READINESS_ENGINE_VERSION
            && card.capabilities.len() == 8
            && card.fingerprint.len() == 32
            && card.is_finite()
    );
    let saved_bytes = std::fs::read(t.join("tracker_scorecard.json")).unwrap();
    assert_eq!(
        serde_json::from_slice::<OmniRealWorldScorecard>(&saved_bytes).unwrap().fingerprint,
        card.fingerprint
    );
    t.exists("omni readiness --baseline tracker --out @tracker_scorecard.json --episodes 1 --seed 3");

    // 4. Error codes & argument validation.
    std::fs::write(t.join("bogus.folo"), b"not a folo file").unwrap();
    t.errs(&[
        (
            3,
            "world_env_not_found",
            "omni synth --env nonexistent --out @out --episodes 1 --steps 2 --size 32",
        ),
        (1, "invalid_weights", "omni export --model @bogus.folo --info"),
        (
            2,
            "invalid_action",
            "omni rollout --model @tiny_omni.folo --env breakout --actions 999 --horizon 1 --device cpu",
        ),
        (2, "usage", "omni detect --model @tiny_omni.folo"),
    ]);
}
