//! End-to-end CPU integration tests for `folo omni`:
//! `rl-train` (pixel & latent, `--resume`, `--objective`, path/action-space guards),
//! `plan --policy` (TD-MPC2 Policy-Guided MPC), `train` SOTA flags (`--sota`, `--best-metric`,
//! `--freeze-encoder-epochs`, `--aux-vision`, `--vae` latent training & resume), and `detect --no-anticipate`.

use crate::common::{
    self, Cli, OmniOptions, assert_match, events_of, first_event, save_tiny_omni, save_tiny_policy,
    save_tiny_vae, tiny_omni, varr, vu, write_rgb,
};
use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_data::world::{ActionSpace, export_world_split_to_yolo};
use serde_json::json;

#[test]
fn omni_rl_train_and_policy_guided_plan() {
    let t = Cli::new("cli-omni-rl-plan");
    t.ok("omni synth --env arena --out @arena_ds --episodes 3 --steps 5 --size 32 --val-fraction 0.34 --seed 31");
    tiny_omni(&t.join("tiny_omni.folo"), "arena", 19);

    let rl = t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @policy.folo --objective neural-reward:1.0 --objective approach:player:star:0.5 --iterations 2 --batch-size 2 --horizon 2 --hidden-dim 32 --critics 2 --steps 1 --solver euler --no-amp --seed 7 --device cpu");
    assert_match(&rl, json!({"event": "done", "latent_space": false, "hidden_dim": 32, "critics": 2}));
    assert!(rl["report"]["iterations_completed"] == 2 && vu(&rl["report"]["actor_steps"]) >= 1);
    assert!(vu(&rl["report"]["critic_steps"]) >= 1 && t.join("policy.folo").is_file());

    let res = t.ok("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --resume @policy.folo --output @policy_resumed.folo --iterations 1 --batch-size 2 --horizon 2 --steps 1 --seed 8 --device cpu");
    assert_match(&res, json!({"event": "done", "report": {"iterations_completed": 1}}));
    assert!(t.join("policy_resumed.folo").is_file());

    let p1 = t.ok("omni plan --model @tiny_omni.folo --policy @policy.folo --env arena --objective neural-reward:1.0 --objective approach:player:star:0.5 --strategy cem --horizon 2 --samples 4 --iterations 1 --elites 2 --policy-prior-fraction 0.5 --policy-prior-weight 0.2 --denoise-steps 1 --steps 1 --device cpu");
    let wp = json!({"event": "done", "policy_guided": true, "strategy": "cem", "steps_executed": 1});
    assert_match(&p1, wp);
    let p2 = t.ok("omni plan --model @tiny_omni.folo --policy @policy.folo --env arena --strategy beam --horizon 2 --beam-width 2 --policy-prior-weight 0.25 --denoise-steps 1 --steps 1 --device cpu");
    assert_match(&p2, json!({"event": "done", "policy_guided": true}));

    save_tiny_vae(&t.join("tiny_vae.folo"), 23, 1.0);
    t.bads(&[
        "omni rl-train --weights @tiny_omni.folo --vae @tiny_vae.folo --dataset @arena_ds --output @bad.folo --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @bad2.folo --objective survive:1.0 --iterations 1 --device cpu",
        "omni plan --model @tiny_omni.folo --env arena --policy-prior-fraction 1.5 --horizon 1 --device cpu",
        "omni plan --model @tiny_omni.folo --env arena --policy-prior-weight -0.1 --horizon 1 --device cpu",
    ]);
}

#[test]
fn omni_train_sota_best_metric_freeze_and_aux_vision() {
    let t = Cli::new("cli-omni-sota-aux");
    t.ok("omni synth --env arena --out @arena_ds --episodes 3 --steps 7 --size 32 --val-fraction 0.34 --seed 41");
    assert!(export_world_split_to_yolo(&t.join("arena_ds"), "train", &t.join("arena_yolo"), 2).unwrap() > 0);

    let lines = t.lines("omni train --dataset @arena_ds --aux-vision @arena_yolo --output @run_sota --scale tiny-test --mode joint --device cpu --epochs 1 --batch 4 --context 2 --sota --motion-flow-weight 1.5 --jepa-cosine-weight 0.4 --context-corrupt-prob 0.2 --freeze-encoder-epochs 1 --encoder-lr-scale 0.5 --dynamics-lr-scale 1.2 --best-metric joint-composite --aux-vision-every 1 --aux-vision-weight 0.5 --val-every 1 --seed 9");
    let ep = first_event(&lines, "epoch");
    assert!(ep["val_psnr_1step"].is_number() && ep["val_map50"].is_number());
    let done = lines.last().unwrap();
    let w = json!({"event": "done", "sota": true, "freeze_encoder_epochs": 1, "aux_vision_every": 1});
    assert_match(done, w);
    assert!(done["best_val_map50"].is_number() && t.join("run_sota/weights/best.folo").is_file());
    assert!(t.join("run_sota/weights/last.folo").is_file());
}

#[test]
fn omni_train_and_rl_train_latent_with_vae() {
    let t = Cli::new("cli-omni-latent");
    let vae_scale = 0.0012345678_f32;
    save_tiny_vae(&t.join("tiny_vae.folo"), 23, vae_scale);
    t.ok("omni synth --env arena --out @arena_128 --episodes 2 --steps 4 --size 128 --val-fraction 0.0 --seed 51");

    let tr = t.ok("omni train --dataset @arena_128 --vae @tiny_vae.folo --output @run_latent --scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --size 128 --context 2 --no-ema --seed 5");
    let w = json!({"event": "done", "latent_space": true, "latent_channels": 4, "latent_downsample": 4});
    assert_match(&tr, w);
    assert!(
        t.join("run_latent/weights/last.folo").is_file() && t.join("run_latent/weights/best.folo").is_file()
    );

    t.bad("omni train --dataset @arena_128 --output @run_latent --resume @run_latent/weights/last.folo --device cpu --steps 1");
    let tr2 = t.ok("omni train --dataset @arena_128 --vae @tiny_vae.folo --output @run_latent --resume @run_latent/weights/last.folo --device cpu --steps 1");
    assert_match(&tr2, json!({"event": "done", "latent_space": true, "steps_completed": 2}));

    t.bad("omni rl-train --weights @run_latent/weights/best.folo --dataset @arena_128 --output @latent_policy.folo --iterations 1 --batch-size 1 --horizon 1 --device cpu");
    let p1 = t.ok("omni rl-train --weights @run_latent/weights/best.folo --vae @tiny_vae.folo --dataset @arena_128 --output @latent_policy.folo --iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu");
    assert_match(&p1, json!({"event": "done", "latent_space": true}));
    assert!(t.join("latent_policy.folo").is_file());

    t.ok("omni export --model @run_latent/weights/best.folo --output @latent_best_f16.folo --dtype f16");
    save_tiny_vae(&t.join("wrong_vae_weights.folo"), 99, vae_scale);
    save_tiny_vae(&t.join("wrong_vae_scale.folo"), 23, 0.5);
    for target in ["@run_latent/weights/best.folo", "@run_latent/weights/last.folo", "@latent_best_f16.folo"]
    {
        for bad_vae in ["@wrong_vae_weights.folo", "@wrong_vae_scale.folo"] {
            t.bad(&format!("omni rl-train --weights {target} --vae {bad_vae} --dataset @arena_128 --output @should_not_exist_latent/policy.folo --iterations 1 --batch-size 1 --horizon 1 --device cpu"));
            assert!(!t.join("should_not_exist_latent").exists());
        }
    }
    let p2 = t.ok("omni rl-train --weights @run_latent/weights/last.folo --vae @tiny_vae.folo --dataset @arena_128 --output @latent_policy_ckpt.folo --iterations 1 --batch-size 1 --horizon 1 --hidden-dim 16 --critics 1 --steps 1 --device cpu");
    assert_match(&p2, json!({"event": "done", "latent_space": true}));
    assert!(t.join("latent_policy_ckpt.folo").is_file());
}

#[test]
fn omni_detect_no_anticipate_and_conflict_error() {
    let t = Cli::new("cli-omni-no-anticipate");
    tiny_omni(&t.join("tiny_omni.folo"), "arena", 19);
    write_rgb(&t.join("frames/0000.png"), 32, 32, [30, 120, 200]);
    write_rgb(&t.join("frames/0001.png"), 32, 32, [35, 130, 210]);

    let lines = t.lines(
        "omni detect --model @tiny_omni.folo --frames @frames --no-anticipate --conf 0.001 --device cpu",
    );
    let fe = events_of(&lines, "frame");
    assert!(fe.len() == 2 && fe.iter().all(|f| varr(&f["anticipated_detections"]).is_empty()));
    let w = json!({"event": "done", "emit_anticipated": false, "anticipate_horizon": 0});
    assert_match(lines.last().unwrap(), w);
    t.bad("omni detect --model @tiny_omni.folo --frames @frames --no-anticipate --anticipate 1 --device cpu");
}

#[test]
fn omni_rl_train_path_alias_empty_flags_survive_zero_and_deferred_output_dir() {
    let t = Cli::new("cli-omni-rl-guards");
    t.ok("omni synth --env arena --out @arena_ds --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 61");
    tiny_omni(&t.join("tiny_omni.folo"), "arena", 19);
    save_tiny_vae(&t.join("tiny_vae.folo"), 23, 1.0);
    let yaml = t.join("arena_ds/world.yaml");
    let yaml_before = std::fs::read(&yaml).unwrap();
    t.usages(&[
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @nested/../tiny_omni.folo --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --vae @tiny_vae.folo --dataset @arena_ds --output @nested/../tiny_vae.folo --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds/world.yaml --output @arena_ds/world.yaml --iterations 1 --device cpu",
        "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @arena_ds/world.yaml --iterations 1 --device cpu",
    ]);
    let (w, ds, out) = (t.join("tiny_omni.folo"), t.join("arena_ds"), t.join("out.folo"));
    let ps = common::s;
    for flag in ["--vae", "--resume"] {
        let a = [
            "omni",
            "rl-train",
            "--weights",
            ps(&w),
            flag,
            "",
            "--dataset",
            ps(&ds),
            "--output",
            ps(&out),
            "--iterations",
            "1",
            "--device",
            "cpu",
            "--json",
        ];
        common::folo_err(&a, 2, "usage");
    }
    if cfg!(windows) {
        t.usages(&[
            "omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @TINY_OMNI.FOLO --iterations 1 --device cpu",
            "omni rl-train --weights @tiny_omni.folo --vae @tiny_vae.folo --dataset @arena_ds --output @TINY_VAE.FOLO --iterations 1 --device cpu",
        ]);
    }
    assert_eq!(std::fs::read(&yaml).unwrap(), yaml_before);

    t.bad("omni rl-train --weights @tiny_omni.folo --dataset @arena_ds --output @never_created_rl_out/policy.folo --objective neural-reward:1.0 --objective survive:0.0 --iterations 1 --device cpu");
    assert!(!t.join("never_created_rl_out").exists());
}

#[test]
fn omni_policy_action_space_validation_and_legacy_image_adoption() {
    let t = Cli::new("cli-omni-policy-space");
    t.ok("omni synth --env arena --out @arena_disc --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 71");
    let (disc_cfg, disc_space) = tiny_omni(&t.join("disc_model.folo"), "arena", 19);
    let ActionSpace::Discrete { mut names } = disc_space else { panic!("discrete") };
    names.swap(0, 1);
    save_tiny_policy(&t.join("swapped_disc_policy.folo"), &disc_cfg, &ActionSpace::Discrete { names }, 72);
    write_rgb(&t.join("seed.png"), 32, 32, [40, 90, 160]);

    t.bads(&[
        "omni rl-train --weights @disc_model.folo --dataset @arena_disc --resume @swapped_disc_policy.folo --output @disc_resumed.folo --iterations 1 --batch-size 1 --horizon 1 --steps 1 --device cpu",
        "omni plan --model @disc_model.folo --policy @swapped_disc_policy.folo --env arena --horizon 1 --steps 1 --denoise-steps 1 --device cpu",
        "omni plan --model @disc_model.folo --policy @swapped_disc_policy.folo --image @seed.png --horizon 1 --steps 1 --denoise-steps 1 --device cpu",
    ]);

    // Legacy weights without saved action_space adopt the policy's validated action_space.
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
    assert_match(&plan_leg, json!({"event": "done", "policy_guided": true}));
    assert!(custom_names.iter().any(|n| n == plan_leg["best_action_desc"].as_str().unwrap()));

    // Continuous mismatched bounds.
    t.ok("omni synth --env arena --out @arena_cont --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --continuous --seed 74");
    let (cont_cfg, cont_space) = save_tiny_omni(
        &t.join("cont_model.folo"),
        "arena",
        19,
        OmniOptions { continuous: true, ..Default::default() },
    );
    let ActionSpace::Continuous { dim, names: cnames, low, high } = cont_space else { panic!("continuous") };
    let wider = ActionSpace::Continuous {
        dim,
        names: cnames,
        low: low.iter().map(|v| v * 2.0).collect(),
        high: high.iter().map(|v| v * 2.0).collect(),
    };
    save_tiny_policy(&t.join("wider_cont_policy.folo"), &cont_cfg, &wider, 75);
    t.bads(&[
        "omni rl-train --weights @cont_model.folo --dataset @arena_cont --resume @wider_cont_policy.folo --output @cont_resumed.folo --iterations 1 --batch-size 1 --horizon 1 --steps 1 --device cpu",
        "omni plan --model @cont_model.folo --policy @wider_cont_policy.folo --env arena --strategy cem --horizon 1 --samples 2 --iterations 1 --elites 1 --steps 1 --denoise-steps 1 --device cpu",
        "omni plan --model @legacy_disc_model.folo --policy @wider_cont_policy.folo --image @seed.png --horizon 1 --steps 1 --denoise-steps 1 --device cpu",
    ]);
}

#[test]
fn omni_train_world_self_supervised_aux_vision_and_bidirectional_resume() {
    let t = Cli::new("cli-omni-aux-resume");
    t.ok("world synth --env arena --out @world_unboxed --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 81");
    write_yolo(
        &SyntheticConfig { images: 4, imgsz: 32, seed: 82, ..Default::default() },
        &t.join("custom_yolo"),
        ImageFormat::Png,
    )
    .unwrap();
    let cls = folo_data::open(t.join("custom_yolo")).unwrap().classes;
    assert_ne!(cls.len(), 3);

    let v1 = t.ok("omni train --dataset @world_unboxed --aux-vision @custom_yolo --output @run_wss_aux --scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --sota --aux-vision-every 1 --aux-vision-weight 0.5 --seed 83");
    assert_match(&v1, json!({"event": "done", "mode": "world_self_supervised", "sota": true}));
    assert_match(&v1, json!({"num_classes": cls.len(), "class_names": cls}));
    assert!(t.join("run_wss_aux/weights/last.folo").is_file());

    t.bad("omni train --dataset @world_unboxed --output @never_claimed_out --resume @run_wss_aux/weights/last.folo --device cpu --steps 1");
    assert!(!t.join("never_claimed_out").exists());
    let v2 = t.ok("omni train --dataset @world_unboxed --aux-vision @custom_yolo --resume @run_wss_aux/weights/last.folo --output @run_wss_aux --device cpu --steps 1");
    assert_match(&v2, json!({"event": "done", "steps_completed": 2, "sota": true}));

    let v3 = t.ok("omni train --dataset @world_unboxed --output @run_wss_plain --scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 84");
    assert_match(&v3, json!({"event": "done", "sota": false}));
    t.bad("omni train --dataset @world_unboxed --aux-vision @custom_yolo --resume @run_wss_plain/weights/last.folo --output @never_claimed_out_2 --device cpu --steps 1");
    assert!(!t.join("never_claimed_out_2").exists());

    t.ok("omni synth --env arena --out @world_boxed --episodes 2 --steps 4 --size 32 --val-fraction 0.0 --seed 85");
    let v4 = t.ok("omni train --dataset @world_boxed --aux-vision @custom_yolo --output @run_wss_boxed_aux --scale tiny-test --mode world-self-supervised --device cpu --steps 1 --batch 2 --context 2 --aux-vision-every 1 --seed 86");
    assert_match(&v4, json!({"event": "done", "mode": "world_self_supervised"}));
    assert_match(&v4, json!({"num_classes": cls.len(), "class_names": cls}));
}
