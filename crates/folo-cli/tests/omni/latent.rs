//! End-to-end CPU integration tests for `LatentOmniModel` (`--vae`) across
//! `folo omni detect`, `folo omni rollout`, `folo omni plan`, and `folo omni bench`,
//! plus error-path validation when `--vae` is omitted, mismatched, or passed for a pixel model.

use std::path::Path;

use folo_api::OmniEvalReport;
use folo_core::rng::Rng;
use folo_data::world::{EnvConfig, create_env, env_entity_classes};
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, export_omni_f16, save_omni_weights,
    vae_fingerprint,
};
use folo_test_support::TestDir;
use folo_world::{OdeSolver, WorldActionConfig, WorldVae, WorldVaeConfig, WorldVaeMeta, save_world_vae};
use serde_json::json;

use super::common::{
    assert_match, cmd_err, cmd_json, cmd_ok, edit_folo_meta, s, save_tiny_omni, varr, write_rgb,
};

fn save_tiny_latent_omni_and_vae(
    omni_path: &Path,
    vae_path: &Path,
    env_name: &str,
    downsample: usize,
    latent_channels: usize,
    seed: u64,
) {
    let size = 32 * downsample;
    let vae_cfg = WorldVaeConfig::new(latent_channels, downsample)
        .with_base_channels(8)
        .with_groups(4)
        .with_latent_scale(0.5);
    let vae = WorldVae::new(vae_cfg.clone(), &mut Rng::seed(seed + 100)).expect("WorldVae::new");
    save_world_vae(vae_path, &vae, &WorldVaeMeta::new(vae_cfg).unwrap(), None).expect("save vae");

    let env = create_env(
        env_name,
        EnvConfig { resolution: [size as u32, size as u32], max_steps: 16, ..Default::default() },
    )
    .expect("create env");
    let space = env.action_space();
    let act_cfg = WorldActionConfig::from_action_space(&space).expect("action config");
    let classes: Vec<String> =
        env_entity_classes(env_name).expect("classes").iter().map(|c| (*c).to_string()).collect();
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [size, size], classes.len(), 2, act_cfg)
        .with_latent(latent_channels, downsample)
        .with_class_names(classes)
        .with_reward_done(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(seed)).expect("FoloOmniModel::new");
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).expect("meta");
    save_omni_weights(omni_path, &model, &meta, None).expect("save latent omni");

    let fp = vae_fingerprint(&vae).expect("vae fingerprint");
    edit_folo_meta(omni_path, |m| {
        m.insert("folo.omni.vae_latent_scale".into(), json!("0.5"));
        m.insert("folo.omni.vae_fingerprint".into(), json!(fp.to_string()));
    });
}

#[test]
fn omni_latent_vae_detect_rollout_plan_bench_and_guards() {
    let dir = TestDir::new("cli-omni-latent-infer");
    let latent_model = dir.join("tiny_latent_omni.folo");
    let vae_path = dir.join("tiny_vae_d4.folo");
    let wrong_vae_fp = dir.join("wrong_vae_fp.folo");
    let wrong_vae_ch = dir.join("wrong_vae_ch.folo");
    let pixel_model = dir.join("tiny_pixel_omni.folo");

    save_tiny_latent_omni_and_vae(&latent_model, &vae_path, "arena", 4, 4, 41);
    save_tiny_omni(&pixel_model, "arena", 2, false, true, false, None, 42);

    // Mismatched VAEs: (a) different weights -> fingerprint mismatch, (b) different channels.
    let vae_other = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(999),
    )
    .unwrap();
    save_world_vae(&wrong_vae_fp, &vae_other, &WorldVaeMeta::new(vae_other.config().clone()).unwrap(), None)
        .unwrap();
    let vae_ch8 = WorldVae::new(
        WorldVaeConfig::new(8, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(998),
    )
    .unwrap();
    save_world_vae(&wrong_vae_ch, &vae_ch8, &WorldVaeMeta::new(vae_ch8.config().clone()).unwrap(), None)
        .unwrap();

    let img = dir.join("frame_128.png");
    let frames_dir = dir.join("frames_128");
    write_rgb(&img, 128, 128, [40, 90, 140]);
    write_rgb(&frames_dir.join("0000.png"), 128, 128, [40, 90, 140]);
    write_rgb(&frames_dir.join("0001.png"), 128, 128, [50, 100, 150]);

    // 1. `folo omni detect` (single-image & streaming temporal + anticipate) with `--vae`.
    let det_single = cmd_ok(
        &["omni", "detect", "--model", s(&latent_model), "--vae", s(&vae_path), "--image", s(&img)],
        "--conf 0.001 --device cpu",
    );
    assert_match(&det_single, json!({"event": "done", "mode": "single", "latent_space": true, "frames": 1}));
    assert!(det_single["vae"].is_string());

    let (rc, det_lines, det_err) = cmd_json(
        &["omni", "detect", "--model", s(&latent_model), "--vae", s(&vae_path), "--frames", s(&frames_dir)],
        "--anticipate 2 --conf 0.001 --device cpu",
    );
    assert_eq!(rc, 0, "{det_err}");
    assert_match(
        det_lines.last().unwrap(),
        json!({"event": "done", "mode": "temporal", "latent_space": true, "frames": 2, "anticipate_horizon": 2}),
    );

    // 2. `folo omni rollout` with `--vae` and PNG output.
    let out_dir = dir.join("latent_rollout_frames");
    let roll = cmd_ok(
        &[
            "omni",
            "rollout",
            "--model",
            s(&latent_model),
            "--vae",
            s(&vae_path),
            "--image",
            s(&img),
            "--out-dir",
            s(&out_dir),
        ],
        "--actions 0,1 --horizon 2 --solver euler --denoise-steps 1 --device cpu",
    );
    assert_match(&roll, json!({"event": "done", "latent_space": true, "horizon": 2}));
    assert_eq!(varr(&roll["saved_frames"]).len(), 2);
    assert!(out_dir.join("step_0001.png").is_file() && out_dir.join("step_0002.png").is_file());

    // 3. `folo omni plan` with `--vae` (env and image modes).
    let plan_env = cmd_ok(
        &["omni", "plan", "--model", s(&latent_model), "--vae", s(&vae_path), "--env", "arena"],
        "--strategy beam --horizon 1 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(
        &plan_env,
        json!({"event": "done", "latent_space": true, "strategy": "beam", "steps_executed": 1}),
    );
    assert!(plan_env["best_action"].is_u64());

    let plan_img = cmd_ok(
        &["omni", "plan", "--model", s(&latent_model), "--vae", s(&vae_path), "--image", s(&img)],
        "--strategy cem --horizon 1 --samples 2 --iterations 1 --elites 1 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(&plan_img, json!({"event": "done", "latent_space": true, "strategy": "cem"}));

    // 4. `folo omni bench` with `--vae`.
    let report_path = dir.join("latent_bench_report.json");
    let bench_raw = cmd_ok(
        &["omni", "bench", "--model", s(&latent_model), "--vae", s(&vae_path), "--out", s(&report_path)],
        "--env arena --episodes 1 --horizon 1 --stress none --counterfactual-pairs 0 --denoise-steps 1 --device cpu --seed 3",
    );
    let report: OmniEvalReport = serde_json::from_value(bench_raw).unwrap();
    assert!(
        report.env_name == "arena"
            && report.detection.num_frames > 0
            && report.world.psnr_1.is_some()
            && report_path.is_file()
    );

    // 5. Missing `--vae` for a latent checkpoint is rejected with `invalid_config` on all 4 commands.
    let (lm, pm, vs, img_s) = (s(&latent_model), s(&pixel_model), s(&vae_path), s(&img));
    for (prefix, flags) in [
        (&["omni", "detect", "--model", lm, "--image", img_s][..], "--device cpu"),
        (&["omni", "rollout", "--model", lm, "--image", img_s][..], "--horizon 1 --device cpu"),
        (&["omni", "plan", "--model", lm, "--image", img_s][..], "--horizon 1 --steps 1 --device cpu"),
        (
            &["omni", "bench", "--model", lm, "--env", "arena"][..],
            "--episodes 1 --horizon 1 --stress none --counterfactual-pairs 0 --device cpu",
        ),
    ] {
        cmd_err(prefix, flags, 2, "invalid_config");
    }

    let err = cmd_err(
        &["omni", "rollout", "--model", lm, "--image", img_s],
        "--color-feedback --horizon 1 --device cpu",
        2,
        "invalid_config",
    );
    assert!(
        err["message"].as_str().unwrap().contains("--color-feedback requires an RGB pixel model"),
        "{err}"
    );

    // 6. Passing `--vae` for a pixel checkpoint is rejected with `invalid_config` on all 4 commands.
    for (prefix, flags) in [
        (&["omni", "detect", "--model", pm, "--vae", vs, "--image", img_s][..], "--device cpu"),
        (&["omni", "rollout", "--model", pm, "--vae", vs, "--image", img_s][..], "--horizon 1 --device cpu"),
        (
            &["omni", "plan", "--model", pm, "--vae", vs, "--image", img_s][..],
            "--horizon 1 --steps 1 --device cpu",
        ),
        (
            &["omni", "bench", "--model", pm, "--vae", vs, "--env", "arena"][..],
            "--episodes 1 --horizon 1 --stress none --counterfactual-pairs 0 --device cpu",
        ),
    ] {
        cmd_err(prefix, flags, 2, "invalid_config");
    }

    // 7. Distinct diagnostics: structural checks (wrong channels, wrong stride) run BEFORE
    //    fingerprint verification, and a legacy checkpoint without pairing metadata accepts a
    //    compatible VAE while rejecting structural mismatches cleanly.
    let wrong_vae_ds = dir.join("wrong_vae_ds.folo");
    let vae_ds8 = WorldVae::new(
        WorldVaeConfig::new(4, 8).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(997),
    )
    .unwrap();
    save_world_vae(&wrong_vae_ds, &vae_ds8, &WorldVaeMeta::new(vae_ds8.config().clone()).unwrap(), None)
        .unwrap();

    let err_fp = cmd_err(
        &["omni", "detect", "--model", lm, "--vae", s(&wrong_vae_fp), "--image", img_s],
        "--device cpu",
        2,
        "invalid_config",
    );
    assert!(err_fp["message"].as_str().unwrap_or("").contains("fingerprint"), "{err_fp}");

    let err_ch = cmd_err(
        &["omni", "detect", "--model", lm, "--vae", s(&wrong_vae_ch), "--image", img_s],
        "--device cpu",
        2,
        "invalid_config",
    );
    assert!(err_ch["message"].as_str().unwrap_or("").contains("latent_channels"), "{err_ch}");

    let err_ds = cmd_err(
        &["omni", "detect", "--model", lm, "--vae", s(&wrong_vae_ds), "--image", img_s],
        "--device cpu",
        2,
        "invalid_config",
    );
    assert!(err_ds["message"].as_str().unwrap_or("").contains("downsample"), "{err_ds}");

    // Legacy checkpoint without `folo.omni.vae_fingerprint` / `vae_latent_scale`: compatible VAE
    // works while wrong channels / wrong stride still fail with distinct structural errors.
    let legacy_model = dir.join("legacy_latent_omni.folo");
    std::fs::copy(&latent_model, &legacy_model).unwrap();
    edit_folo_meta(&legacy_model, |m| {
        m.remove("folo.omni.vae_fingerprint");
        m.remove("folo.omni.vae_latent_scale");
    });
    let leg_s = s(&legacy_model);
    let (code, leg_recs, stderr) =
        cmd_json(&["omni", "detect", "--model", leg_s, "--vae", vs, "--image", img_s], "--device cpu");
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(leg_recs.last().unwrap()["latent_space"], json!(true));
    let leg_ch = cmd_err(
        &["omni", "detect", "--model", leg_s, "--vae", s(&wrong_vae_ch), "--image", img_s],
        "--device cpu",
        2,
        "invalid_config",
    );
    assert!(leg_ch["message"].as_str().unwrap_or("").contains("latent_channels"), "{leg_ch}");
    let leg_ds = cmd_err(
        &["omni", "detect", "--model", leg_s, "--vae", s(&wrong_vae_ds), "--image", img_s],
        "--device cpu",
        2,
        "invalid_config",
    );
    assert!(leg_ds["message"].as_str().unwrap_or("").contains("downsample"), "{leg_ds}");

    // F16-exported latent omni paired with an F32 WorldVae verifies fingerprint on CPU and runs cleanly.
    let f16_model = dir.join("tiny_latent_omni_f16.folo");
    let (loaded_lat, loaded_meta) = folo_omni::load_omni_weights(&latent_model).unwrap();
    export_omni_f16(&f16_model, &loaded_lat, &loaded_meta, None).unwrap();
    let (code, f16_recs, stderr) = cmd_json(
        &["omni", "detect", "--model", s(&f16_model), "--vae", vs, "--image", img_s],
        "--device cpu",
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(f16_recs.last().unwrap()["latent_space"], json!(true));
}
