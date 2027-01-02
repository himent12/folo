//! End-to-end CPU integration tests for `folo omni`:
//! `rl-train` (pixel & latent, `--resume`, `--objective`, path/action-space guards),
//! `plan --policy`, `train` SOTA/aux-vision flags, and `detect --no-anticipate`.

use crate::common::{
    Cli, OmniOptions, assert_match, events_of, first_event, save_tiny_omni, save_tiny_policy, save_tiny_vae,
    tiny_omni, varr, vu, write_rgb,
};
use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{ActionSpace, export_world_split_to_yolo};
use serde_json::json;

#[test]
fn omni_rl_train_policy_plan_sota_aux_and_guards() {
    let t = Cli::new("cli-omni-rl-plan");
    t.ok("omni synth --env arena --out @arena_ds --episodes 3 --steps 7 --size 32 --val-fraction 0.34 --seed 31");
    tiny_omni(&t.join("tiny_omni.folo"), "arena", 19);
    save_tiny_vae(&t.join("tiny_vae.folo"), 23, 1.0);

    // 1. Pixel `rl-train`, resume, and policy-guided `plan` (CEM + Beam).
    let rl = t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @policy.folo --objective neural-reward:1.0 --objective approach:player:star:0.5 --iterations 2 --batch-size 2 --horizon 2 --hidden-dim 32 --critics 2 --steps 1 --solver euler --no-amp --seed 7 --device cpu");
    assert_match(
        &rl,
        json!({"event": "done", "latent_space": false, "hidden_dim": 32, "critics": 2, "report": {"iterations_completed": 2}}),
    );
    assert!(
        vu(&rl["report"]["actor_steps"]) >= 1
            && vu(&rl["report"]["critic_steps"]) >= 1
            && t.join("policy.folo").is_file()
    );
    assert_match(&t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --resume @policy.folo --output @policy_resumed.folo --iterations 1 --batch-size 2 --horizon 2 --steps 1 --seed 8 --device cpu"), json!({"event": "done", "report": {"iterations_completed": 1}}));

    assert_match(&t.ok("omni plan --model @tiny_omni.folo --policy @policy.folo --env arena --objective neural-reward:1.0 --objective approach:player:star:0.5 --strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --policy-prior-fraction 0.5 --policy-prior-weight 0.2 --denoise-steps 1 --steps 1 --device cpu"), json!({"event": "done", "policy_guided": true, "strategy": "cem", "steps_executed": 1}));
    assert_match(&t.ok("omni plan --model @tiny_omni.folo --policy @policy.folo --env arena --strategy beam --horizon 2 --beam-width 2 --policy-prior-weight 0.25 --denoise-steps 1 --steps 1 --device cpu"), json!({"event": "done", "policy_guided": true}));

    // 2. SOTA train with `--aux-vision`, `--freeze-encoder-epochs`, and `--best-metric joint-composite`.
    assert!(export_world_split_to_yolo(&t.join("arena_ds"), "train", &t.join("arena_yolo"), 2).unwrap() > 0);
    let sota_lines = t.lines("omni train --dataset @arena_ds --aux-vision @arena_yolo --output @run_sota --scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --sota --motion-flow-weight 1.5 --jepa-cosine-weight 0.4 --context-corrupt-prob 0.2 --freeze-encoder-epochs 1 --encoder-lr-scale 0.5 --dynamics-lr-scale 1.2 --best-metric joint-composite --aux-vision-every 1 --aux-vision-weight 0.5 --val-every 1 --seed 9");
    let ep = first_event(&sota_lines, "epoch");
    assert!(ep["val_psnr_1step"].is_number() && ep["val_map50"].is_number());
    let done = sota_lines.last().unwrap();
    assert_match(
        done,
        json!({"event": "done", "sota": true, "freeze_encoder_epochs": 1, "aux_vision_every": 1}),
    );
    assert!(done["best_val_map50"].is_number() && t.join("run_sota/weights/best.folo").is_file());

    // 3. `detect --no-anticipate` and conflict check.
    write_rgb(&t.join("frames/0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&t.join("frames/0001.png"), 32, 32, [35, 130, 210]);
    let dl = t.lines(
        "omni detect --model @tiny_omni.folo --frames @frames --no-anticipate --conf 0.001 --device cpu",
    );
    assert!(events_of(&dl, "frame").iter().all(|f| varr(&f["anticipated_detections"]).is_empty()));
    assert_match(
        dl.last().unwrap(),
        json!({"event": "done", "emit_anticipated": false, "anticipate_horizon": 0}),
    );
    t.bad("omni detect --model @tiny_omni.folo --frames @frames --no-anticipate --anticipate 1 --device cpu");

    // 4. `rl-train` path-alias, empty-flag, survive:0, and deferred output-dir guards.
    let yaml = t.join("arena_ds/world.yaml");
    let yaml_before = std::fs::read(&yaml).unwrap();
    let rl_cmd = t.sub("omni rl-train --weights @tiny_omni.folo").suffix("--iterations 1 --device cpu");
    rl_cmd.usages(&[
        "--dataset @arena_ds --output @nested/../tiny_omni.folo",
        "--dataset @arena_ds --output @arena_ds/world.yaml",
    ]);
    rl_cmd.err_extra(2, "usage", "--dataset @arena_ds --output @out.folo", &["--vae", ""]);
    assert_eq!(std::fs::read(&yaml).unwrap(), yaml_before);
    t.bads(&[
        "omni rl-train --weights @tiny_omni.folo --vae @tiny_vae.folo --dataset @arena_ds --output @bad.folo --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @never_created_rl_out/policy.folo --objective neural-reward:1.0 --objective survive:0.0 --iterations 1 --device cpu",
        "omni plan --model @tiny_omni.folo --env arena --policy-prior-fraction 1.5 --horizon 1 --device cpu",
    ]);
    assert!(!t.join("never_created_rl_out").exists());
}

#[test]
fn omni_train_and_rl_train_latent_with_vae() {
    let t = Cli::new("cli-omni-latent");
    let vae_scale = 0.0012345678_f32;
    save_tiny_vae(&t.join("tiny_vae.folo"), 23, vae_scale);
    t.ok("omni synth --env arena --out @arena_128 --episodes 2 --steps 4 --size 128 --val-fraction 0.0 --seed 51");

    assert_match(&t.ok("omni train --dataset @arena_128 --vae @tiny_vae.folo --output @run_latent --scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --size 128 --context 2 --no-ema --seed 5"), json!({"event": "done", "latent_space": true, "latent_channels": 4, "latent_downsample": 4}));
    t.bad("omni train --dataset @arena_128 --output @run_latent --resume @run_latent/weights/last.folo --device cpu --steps 1");
    assert_match(&t.ok("omni train --dataset @arena_128 --vae @tiny_vae.folo --output @run_latent --resume @run_latent/weights/last.folo --device cpu --steps 1"), json!({"event": "done", "latent_space": true, "steps_completed": 2}));

    t.bad("omni rl-train --weights @run_latent/weights/best.folo --dataset @arena_128 --output @latent_policy.folo --iterations 1 --batch-size 1 --horizon 1 --device cpu");
    assert_match(&t.ok("omni rl-train --weights @run_latent/weights/best.folo --vae @tiny_vae.folo --dataset @arena_128 --output @latent_policy.folo --iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu"), json!({"event": "done", "latent_space": true}));
    assert_match(&t.ok("omni rl-train --weights @run_latent/weights/last.folo --vae @tiny_vae.folo --dataset @arena_128 --output @latent_policy_ckpt.folo --iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu"), json!({"event": "done", "latent_space": true}));

    save_tiny_vae(&t.join("wrong_vae_weights.folo"), 99, vae_scale);
    save_tiny_vae(&t.join("wrong_vae_scale.folo"), 23, 0.5);
    for bad_vae in ["@wrong_vae_weights.folo", "@wrong_vae_scale.folo"] {
        t.bad(&format!("omni rl-train --weights @run_latent/weights/best.folo --vae {bad_vae} --dataset @arena_128 --output @should_not_exist_latent/policy.folo --iterations 1 --batch-size 1 --horizon 1 --device cpu"));
        assert!(!t.join("should_not_exist_latent").exists());
    }
}

#[test]
fn omni_policy_action_space_and_wss_aux_resume() {
    let t = Cli::new("cli-omni-policy-aux");
    t.ok("omni synth --env arena --out @arena_disc --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 71");
    let (disc_cfg, disc_space) = tiny_omni(&t.join("disc_model.folo"), "arena", 19);
    let ActionSpace::Discrete { mut names } = disc_space else { panic!("discrete") };
    names.swap(0, 1);
    save_tiny_policy(&t.join("swapped_disc_policy.folo"), &disc_cfg, &ActionSpace::Discrete { names }, 72);
    write_rgb(&t.join("seed.png"), 32, 32, [40, 90, 160]);
    t.bads(&[
        "omni rl-train --weights @disc_model.folo --dataset @arena_disc --resume @swapped_disc_policy.folo --output @disc_resumed.folo --iterations 1 --batch-size 1 --horizon 1 --steps 1 --device cpu",
        "omni plan --model @disc_model.folo --policy @swapped_disc_policy.folo --env arena --horizon 1 --steps 1 --denoise-steps 1 --device cpu",
    ]);

    // Legacy weights without action_space adopt the policy's validated action_space.
    let (legacy_cfg, legacy_space) = save_tiny_omni(
        &t.join("legacy_disc_model.folo"),
        "arena",
        19,
        OmniOptions { omit_action_space: true, ..Default::default() },
    );
    let ActionSpace::Discrete { names: legacy_names } = legacy_space else { panic!("discrete") };
    let custom_names: Vec<String> = (0..legacy_names.len()).map(|i| format!("custom_move_{i}")).collect();
    save_tiny_policy(
        &t.join("custom_legacy_policy.folo"),
        &legacy_cfg,
        &ActionSpace::Discrete { names: custom_names.clone() },
        73,
    );
    let plan_leg = t.ok("omni plan --model @legacy_disc_model.folo --policy @custom_legacy_policy.folo --image @seed.png --strategy beam --horizon 1 --beam-width 2 --denoise-steps 1 --steps 1 --device cpu");
    assert!(
        plan_leg["policy_guided"] == true
            && custom_names.iter().any(|n| n == plan_leg["best_action_desc"].as_str().unwrap())
    );

    // Continuous mismatched bounds.
    t.ok("omni synth --env arena --out @arena_cont --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --continuous --seed 74");
    let (cont_cfg, cont_space) = save_tiny_omni(
        &t.join("cont_model.folo"),
        "arena",
        19,
        OmniOptions { continuous: true, ..Default::default() },
    );
    let ActionSpace::Continuous { dim, names: cnames, low, high } = cont_space else { panic!("continuous") };
    save_tiny_policy(
        &t.join("wider_cont_policy.folo"),
        &cont_cfg,
        &ActionSpace::Continuous {
            dim,
            names: cnames,
            low: low.iter().map(|v| v * 2.0).collect(),
            high: high.iter().map(|v| v * 2.0).collect(),
        },
        75,
    );
    t.bads(&[
        "omni rl-train --weights @cont_model.folo --dataset @arena_cont --resume @wider_cont_policy.folo --output @cont_resumed.folo --iterations 1 --batch-size 1 --horizon 1 --steps 1 --device cpu",
        "omni plan --model @legacy_disc_model.folo --policy @wider_cont_policy.folo --image @seed.png --horizon 1 --steps 1 --denoise-steps 1 --device cpu",
    ]);

    // World-self-supervised `--aux-vision` bidirectional resume validation.
    t.ok("world synth --env arena --out @world_unboxed --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 81");
    write_yolo(
        &SyntheticConfig { images: 4, imgsz: 32, seed: 82, ..Default::default() },
        &t.join("custom_yolo"),
        ImageFormat::Png,
    )
    .unwrap();
    let cls = folo_data::open(t.join("custom_yolo")).unwrap().classes;
    assert_match(&t.ok("omni train --dataset @world_unboxed --aux-vision @custom_yolo --output @run_wss_aux --scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --sota --aux-vision-every 1 --aux-vision-weight 0.5 --seed 83"), json!({"mode": "world_self_supervised", "sota": true, "num_classes": cls.len(), "class_names": cls}));
    t.bad("omni train --dataset @world_unboxed --output @never_claimed_out --resume @run_wss_aux/weights/last.folo --device cpu --steps 1");
    assert_match(&t.ok("omni train --dataset @world_unboxed --aux-vision @custom_yolo --resume @run_wss_aux/weights/last.folo --output @run_wss_aux --device cpu --steps 1"), json!({"steps_completed": 2, "sota": true}));
    assert_match(&t.ok("omni train --dataset @world_unboxed --output @run_wss_plain --scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 84"), json!({"sota": false}));
    t.bad("omni train --dataset @world_unboxed --aux-vision @custom_yolo --resume @run_wss_plain/weights/last.folo --output @never_claimed_out_2 --device cpu --steps 1");
    assert!(!t.join("never_claimed_out").exists() && !t.join("never_claimed_out_2").exists());
}
