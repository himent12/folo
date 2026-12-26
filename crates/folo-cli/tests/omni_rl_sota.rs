//! End-to-end CPU integration tests for `folo omni`:
//! `rl-train` (pixel & latent, `--resume`, `--objective`, path/action-space guards),
//! `plan --policy` (TD-MPC2 Policy-Guided MPC), `train` SOTA flags (`--sota`, `--best-metric`,
//! `--freeze-encoder-epochs`, `--aux-vision`, `--vae` latent training & resume), and `detect --no-anticipate`.

mod common;

use std::path::Path;

use common::{
    assert_match, cmd_err, cmd_lines, cmd_ok, invalid_config, omni_train, rl_resume, rl_train, s,
    save_tiny_omni, save_tiny_policy, save_tiny_vae, synth_arena, varr, write_rgb,
};
use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{ActionSpace, export_world_split_to_yolo};
use folo_test_support::TestDir;
use serde_json::json;

fn aux_train<'a>(data: &'a Path, aux: &'a Path, resume: Option<&'a Path>, out: &'a Path) -> Vec<&'a str> {
    let mut args = vec!["omni", "train", "--dataset", s(data), "--aux-vision", s(aux)];
    if let Some(path) = resume {
        args.extend(["--resume", s(path)]);
    }
    args.extend(["--output", s(out)]);
    args
}

fn image_plan<'a>(model: &'a Path, policy: &'a Path, image: &'a Path) -> [&'a str; 8] {
    ["omni", "plan", "--model", s(model), "--policy", s(policy), "--image", s(image)]
}

fn latent_rl<'a>(weights: &'a Path, vae: &'a Path, dataset: &'a Path, output: &'a Path) -> Vec<&'a str> {
    let mut args = vec!["omni", "rl-train", "--weights", s(weights), "--vae", s(vae)];
    args.extend(["--dataset", s(dataset), "--output", s(output)]);
    args
}

#[test]
fn omni_rl_train_and_policy_guided_plan() {
    let dir = TestDir::new("cli-omni-rl-plan");
    let ds = dir.join("arena_ds");
    synth_arena("omni", &ds, "--episodes 3 --steps 5 --size 32 --val-fraction 0.34 --seed 31");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2, false, true, false, None, 19);

    let policy_path = dir.join("policy.folo");
    let objectives = "--objective neural-reward:1.0 --objective approach:player:star:0.5";
    let rl_done = cmd_ok(
        &common::argv(&rl_train(&model, &ds, &policy_path), objectives),
        "--iterations 2 --batch-size 2 --horizon 2 --hidden-dim 32 --critics 2 --steps 1 --solver euler --no-amp --seed 7 --device cpu",
    );
    assert_match(
        &rl_done,
        json!({"event": "done", "latent_space": false, "hidden_dim": 32, "critics": 2, "report": {"iterations_completed": 2}}),
    );
    assert!(
        rl_done["report"]["actor_steps"].as_u64().unwrap() >= 1
            && rl_done["report"]["critic_steps"].as_u64().unwrap() >= 1
            && policy_path.is_file()
    );

    let policy2 = dir.join("policy_resumed.folo");
    let res_done = cmd_ok(
        &rl_resume(&model, &ds, &policy_path, &policy2),
        "--iterations 1 --batch-size 2 --horizon 2 --steps 1 --seed 8 --device cpu",
    );
    assert_match(&res_done, json!({"event": "done", "report": {"iterations_completed": 1}}));
    assert!(policy2.is_file());

    let plan = ["omni", "plan", "--model", s(&model), "--policy", s(&policy_path), "--env", "arena"];
    let plan_cem = cmd_ok(
        &common::argv(&plan, objectives),
        "--strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --policy-prior-fraction 0.5 --policy-prior-weight 0.2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(
        &plan_cem,
        json!({"event": "done", "policy_guided": true, "strategy": "cem", "steps_executed": 1}),
    );

    let plan_beam = cmd_ok(
        &plan,
        "--strategy beam --horizon 2 --beam-width 2 --policy-prior-weight 0.25 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(&plan_beam, json!({"event": "done", "policy_guided": true}));

    let vae_path = dir.join("tiny_vae.folo");
    save_tiny_vae(&vae_path, 23, 1.0);
    let (bad1_p, bad2_p) = (dir.join("bad.folo"), dir.join("bad2.folo"));
    invalid_config(&latent_rl(&model, &vae_path, &ds, &bad1_p), "--iterations 1 --device cpu");
    invalid_config(&rl_train(&model, &ds, &bad2_p), "--objective survive:1.0 --iterations 1 --device cpu");
    for flags in [
        "--policy-prior-fraction 1.5 --horizon 1 --device cpu",
        "--policy-prior-weight -0.1 --horizon 1 --device cpu",
    ] {
        invalid_config(&["omni", "plan", "--model", s(&model), "--env", "arena"], flags);
    }
}

#[test]
fn omni_train_sota_best_metric_freeze_and_aux_vision() {
    let dir = TestDir::new("cli-omni-sota-aux");
    let ds = dir.join("arena_ds");
    synth_arena("omni", &ds, "--episodes 3 --steps 7 --size 32 --val-fraction 0.34 --seed 41");
    let aux_yolo = dir.join("arena_yolo");
    assert!(export_world_split_to_yolo(&ds, "train", &aux_yolo, 2).unwrap() > 0);

    let run_dir = dir.join("run_sota");
    let lines = cmd_lines(
        &aux_train(&ds, &aux_yolo, None, &run_dir),
        "--scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --sota --motion-flow-weight 1.5 --jepa-cosine-weight 0.4 --context-corrupt-prob 0.2 --freeze-encoder-epochs 1 --encoder-lr-scale 0.5 --dynamics-lr-scale 1.2 --best-metric joint-composite --aux-vision-every 1 --aux-vision-weight 0.5 --val-every 1 --seed 9",
    );
    let ep_ev = lines.iter().find(|v| v["event"] == "epoch").unwrap();
    assert!(ep_ev["val_psnr_1step"].is_number() && ep_ev["val_map50"].is_number());
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({"event": "done", "sota": true, "freeze_encoder_epochs": 1, "aux_vision_every": 1}),
    );
    assert!(
        done["best_val_map50"].is_number()
            && run_dir.join("weights/best.folo").is_file()
            && run_dir.join("weights/last.folo").is_file()
    );
}

#[test]
fn omni_train_and_rl_train_latent_with_vae() {
    let dir = TestDir::new("cli-omni-latent");
    let vae_path = dir.join("tiny_vae.folo");
    let vae_scale = 0.0012345678_f32;
    save_tiny_vae(&vae_path, 23, vae_scale);

    let ds = dir.join("arena_128");
    synth_arena("omni", &ds, "--episodes 2 --steps 4 --size 128 --val-fraction 0.0 --seed 51");

    let run_dir = dir.join("run_latent");
    let mut latent_train =
        vec!["omni", "train", "--dataset", s(&ds), "--vae", s(&vae_path), "--output", s(&run_dir)];
    let done = cmd_ok(
        &latent_train,
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --size 128 --context 2 --no-ema --seed 5",
    );
    assert_match(
        &done,
        json!({"event": "done", "latent_space": true, "latent_channels": 4, "latent_downsample": 4}),
    );
    let (last_ckpt, best_weights) = (run_dir.join("weights/last.folo"), run_dir.join("weights/best.folo"));
    assert!(last_ckpt.is_file() && best_weights.is_file());

    // Resuming latent checkpoint requires --vae.
    invalid_config(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_dir), "--resume", s(&last_ckpt)],
        "--device cpu --steps 1",
    );
    latent_train.extend(["--resume", s(&last_ckpt)]);
    let resumed = cmd_ok(&latent_train, "--device cpu --steps 1");
    assert_match(&resumed, json!({"event": "done", "latent_space": true, "steps_completed": 2}));

    // Latent rl-train requires --vae and succeeds with matching VAE.
    let policy_path = dir.join("latent_policy.folo");
    invalid_config(
        &rl_train(&best_weights, &ds, &policy_path),
        "--iterations 1 --batch-size 1 --horizon 1 --device cpu",
    );
    let rl_latent = cmd_ok(
        &latent_rl(&best_weights, &vae_path, &ds, &policy_path),
        "--iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu",
    );
    assert_match(&rl_latent, json!({"event": "done", "latent_space": true}));
    assert!(policy_path.is_file());

    // Mismatched VAE weights or scale rejected before creating output dirs across best/last/exported_f16.
    let exported_f16 = dir.join("latent_best_f16.folo");
    cmd_ok(&["omni", "export", "--model", s(&best_weights), "--output", s(&exported_f16)], "--dtype f16");
    let (wrong_wt, wrong_sc, stray) = (
        dir.join("wrong_vae_weights.folo"),
        dir.join("wrong_vae_scale.folo"),
        dir.join("should_not_exist_latent"),
    );
    save_tiny_vae(&wrong_wt, 99, vae_scale);
    save_tiny_vae(&wrong_sc, 23, 0.5);
    let stray_pol = stray.join("policy.folo");
    for target in [&best_weights, &last_ckpt, &exported_f16] {
        for bad_vae in [&wrong_wt, &wrong_sc] {
            invalid_config(
                &latent_rl(target, bad_vae, &ds, &stray_pol),
                "--iterations 1 --batch-size 1 --horizon 1 --device cpu",
            );
            assert!(!stray.exists());
        }
    }

    let policy_from_ckpt = dir.join("latent_policy_ckpt.folo");
    let rl_ckpt = cmd_ok(
        &latent_rl(&last_ckpt, &vae_path, &ds, &policy_from_ckpt),
        "--iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu",
    );
    assert_match(&rl_ckpt, json!({"event": "done", "latent_space": true}));
    assert!(policy_from_ckpt.is_file());
}

#[test]
fn omni_detect_no_anticipate_and_conflict_error() {
    let dir = TestDir::new("cli-omni-no-anticipate");
    let model = dir.join("tiny_omni.folo");
    save_tiny_omni(&model, "arena", 2, false, true, false, None, 19);
    let frames_dir = dir.join("frames");
    write_rgb(&frames_dir.join("0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&frames_dir.join("0001.png"), 32, 32, [35, 130, 210]);

    let base = ["omni", "detect", "--model", s(&model), "--frames", s(&frames_dir)];
    let lines = cmd_lines(&base, "--no-anticipate --conf 0.001 --device cpu");
    let fe: Vec<_> = lines.iter().filter(|v| v["event"] == "frame").collect();
    assert_eq!(fe.len(), 2);
    assert!(fe.iter().all(|f| varr(&f["anticipated_detections"]).is_empty()));
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "emit_anticipated": false, "anticipate_horizon": 0}),
    );
    invalid_config(&base, "--no-anticipate --anticipate 1 --device cpu");
}

#[test]
fn omni_rl_train_path_alias_empty_flags_survive_zero_and_deferred_output_dir() {
    let dir = TestDir::new("cli-omni-rl-guards");
    let ds = dir.join("arena_ds");
    synth_arena("omni", &ds, "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 61");
    let (model, vae) = (dir.join("tiny_omni.folo"), dir.join("tiny_vae.folo"));
    save_tiny_omni(&model, "arena", 2, false, true, false, None, 19);
    save_tiny_vae(&vae, 23, 1.0);
    let world_yaml = ds.join("world.yaml");
    let yaml_before = std::fs::read(&world_yaml).unwrap();
    let usage = |extra: &[&str], dataset: &Path, output: &Path| {
        let mut args = vec!["omni", "rl-train", "--weights", s(&model)];
        args.extend_from_slice(extra);
        args.extend(["--dataset", s(dataset), "--output", s(output)]);
        cmd_err(&args, "--iterations 1 --device cpu", 2, "usage");
    };
    usage(&[], &ds, &dir.join("nested/../tiny_omni.folo"));
    usage(&["--vae", s(&vae)], &ds, &dir.join("nested/../tiny_vae.folo"));
    usage(&[], &world_yaml, &world_yaml);
    usage(&[], &ds, &world_yaml);
    for flag in ["--vae", "--resume"] {
        usage(&[flag, ""], &ds, &dir.join("out.folo"));
    }
    if cfg!(windows) {
        usage(&[], &ds, &dir.join("TINY_OMNI.FOLO"));
        usage(&["--vae", s(&vae)], &ds, &dir.join("TINY_VAE.FOLO"));
    }
    assert_eq!(std::fs::read(&world_yaml).unwrap(), yaml_before);

    let stray_dir = dir.join("never_created_rl_out");
    invalid_config(
        &rl_train(&model, &ds, &stray_dir.join("policy.folo")),
        "--objective neural-reward:1.0 --objective survive:0.0 --iterations 1 --device cpu",
    );
    assert!(!stray_dir.exists());
}

#[test]
fn omni_policy_action_space_validation_and_legacy_image_adoption() {
    let dir = TestDir::new("cli-omni-policy-space");

    // Discrete swapped action names.
    let disc_ds = dir.join("arena_disc");
    synth_arena("omni", &disc_ds, "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 71");
    let disc_model = dir.join("disc_model.folo");
    let (disc_cfg, disc_space) = save_tiny_omni(&disc_model, "arena", 2, false, true, false, None, 19);
    let ActionSpace::Discrete { mut names } = disc_space else { panic!("discrete") };
    names.swap(0, 1);
    let swapped_policy = dir.join("swapped_disc_policy.folo");
    save_tiny_policy(&swapped_policy, &disc_cfg, &ActionSpace::Discrete { names }, 72);
    let seed_img = dir.join("seed.png");
    write_rgb(&seed_img, 32, 32, [40, 90, 160]);

    let reject_policy =
        |model: &Path, data: &Path, policy: &Path, out: &Path, image_model: &Path, plan_flags: &str| {
            invalid_config(
                &rl_resume(model, data, policy, out),
                "--iterations 1 --batch-size 1 --horizon 1 --steps 1 --device cpu",
            );
            invalid_config(
                &["omni", "plan", "--model", s(model), "--policy", s(policy), "--env", "arena"],
                plan_flags,
            );
            invalid_config(
                &image_plan(image_model, policy, &seed_img),
                "--horizon 1 --steps 1 --denoise-steps 1 --device cpu",
            );
        };
    reject_policy(
        &disc_model,
        &disc_ds,
        &swapped_policy,
        &dir.join("disc_resumed.folo"),
        &disc_model,
        "--horizon 1 --steps 1 --denoise-steps 1 --device cpu",
    );

    // Legacy weights without saved action_space adopt the policy's validated action_space.
    let legacy_model = dir.join("legacy_disc_model.folo");
    let (legacy_cfg, legacy_space) = save_tiny_omni(&legacy_model, "arena", 2, false, false, false, None, 19);
    let ActionSpace::Discrete { names: legacy_names } = legacy_space else { panic!("discrete") };
    let custom_names: Vec<String> = (0..legacy_names.len()).map(|i| format!("custom_move_{i}")).collect();
    let custom_policy = dir.join("custom_legacy_policy.folo");
    save_tiny_policy(&custom_policy, &legacy_cfg, &ActionSpace::Discrete { names: custom_names.clone() }, 73);
    let plan_legacy = cmd_ok(
        &image_plan(&legacy_model, &custom_policy, &seed_img),
        "--strategy beam --horizon 1 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu",
    );
    assert_match(&plan_legacy, json!({"event": "done", "policy_guided": true}));
    let best_desc = plan_legacy["best_action_desc"].as_str().unwrap();
    assert!(custom_names.iter().any(|n| n == best_desc), "got {best_desc:?}");

    // Continuous mismatched bounds.
    let cont_ds = dir.join("arena_cont");
    synth_arena(
        "omni",
        &cont_ds,
        "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --continuous --seed 74",
    );
    let cont_model = dir.join("cont_model.folo");
    let (cont_cfg, cont_space) = save_tiny_omni(&cont_model, "arena", 2, true, true, false, None, 19);
    let ActionSpace::Continuous { dim, names: cnames, low, high } = cont_space else { panic!("continuous") };
    let wider_space = ActionSpace::Continuous {
        dim,
        names: cnames,
        low: low.iter().map(|v| v * 2.0).collect(),
        high: high.iter().map(|v| v * 2.0).collect(),
    };
    let wider_policy = dir.join("wider_cont_policy.folo");
    save_tiny_policy(&wider_policy, &cont_cfg, &wider_space, 75);

    reject_policy(
        &cont_model,
        &cont_ds,
        &wider_policy,
        &dir.join("cont_resumed.folo"),
        &legacy_model,
        "--strategy cem --horizon 1 --samples 2 --iterations 1 --elites 1 --steps 1 --denoise-steps 1 --device cpu",
    );
}

#[test]
fn omni_train_world_self_supervised_aux_vision_and_bidirectional_resume() {
    let dir = TestDir::new("cli-omni-aux-resume");
    let (unboxed_ds, yolo_ds) = (dir.join("world_unboxed"), dir.join("custom_yolo"));
    synth_arena("world", &unboxed_ds, "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 81");
    write_yolo(
        &SyntheticConfig { images: 4, imgsz: 32, seed: 82, ..Default::default() },
        &yolo_ds,
        ImageFormat::Png,
    )
    .unwrap();
    let expected_classes = folo_data::open(&yolo_ds).unwrap().classes;
    assert_ne!(expected_classes.len(), 3);

    let run_aux = dir.join("run_wss_aux");
    let done_aux = cmd_ok(
        &aux_train(&unboxed_ds, &yolo_ds, None, &run_aux),
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --sota --aux-vision-every 1 --aux-vision-weight 0.5 --seed 83",
    );
    assert_match(
        &done_aux,
        json!({"event": "done", "mode": "world_self_supervised", "sota": true, "num_classes": expected_classes.len(), "class_names": expected_classes}),
    );
    let aux_ckpt = run_aux.join("weights/last.folo");
    assert!(aux_ckpt.is_file());

    // Omitting --aux-vision on resume fails before creating --output.
    let clean_out = dir.join("never_claimed_out");
    invalid_config(
        &["omni", "train", "--dataset", s(&unboxed_ds), "--resume", s(&aux_ckpt), "--output", s(&clean_out)],
        "--device cpu --steps 1",
    );
    assert!(!clean_out.exists());

    // Re-passing --aux-vision succeeds and preserves sota: true.
    let resumed_aux =
        cmd_ok(&aux_train(&unboxed_ds, &yolo_ds, Some(&aux_ckpt), &run_aux), "--device cpu --steps 1");
    assert_match(&resumed_aux, json!({"event": "done", "steps_completed": 2, "sota": true}));

    // Adding --aux-vision when resuming a non-aux checkpoint fails before creating --output.
    let run_plain = dir.join("run_wss_plain");
    let done_plain = cmd_ok(
        &omni_train(&unboxed_ds, &run_plain),
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 84",
    );
    assert_match(&done_plain, json!({"event": "done", "sota": false}));
    let clean_out2 = dir.join("never_claimed_out_2");
    invalid_config(
        &aux_train(&unboxed_ds, &yolo_ds, Some(&run_plain.join("weights/last.folo")), &clean_out2),
        "--device cpu --steps 1",
    );
    assert!(!clean_out2.exists());

    // In world-self-supervised mode, --aux-vision takes precedence over unused world box sidecars.
    let (boxed_ds, run_boxed_aux) = (dir.join("world_boxed"), dir.join("run_wss_boxed_aux"));
    synth_arena("omni", &boxed_ds, "--episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 85");
    let done_boxed = cmd_ok(
        &aux_train(&boxed_ds, &yolo_ds, None, &run_boxed_aux),
        "--scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --aux-vision-every 1 --seed 86",
    );
    assert_match(
        &done_boxed,
        json!({"event": "done", "mode": "world_self_supervised", "num_classes": expected_classes.len(), "class_names": expected_classes}),
    );
}
