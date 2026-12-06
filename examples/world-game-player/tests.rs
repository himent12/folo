//! Deterministic unit & end-to-end smoke tests for `world-game-player`.

use folo_core::{Device, rng::Rng as CoreRng};
use folo_data::world::{
    ActionSpace, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, Policy, ScriptedPolicy,
};
use folo_data::{Image, Split};
use folo_test_support::TestDir;
use folo_world::{
    DiTScale, DiTWorldConfig, DiTWorldModel, LatentEpisodeCache, OdeSolver, WorldActionConfig,
    WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig, WorldVaeMeta, save_world_vae,
};

use crate::args::{
    Backbone, Command, DemoArgs, DeviceChoice, DreamArgs, DreamControl, ModelMode, ModelSize, PlannerArgs,
    PlannerChoice, PlayArgs, SamplingArgs, TrainArgs, parse_args,
};
use crate::dit_batch::{collate_latent_batch, unpack_self_force_prefix, unpack_step};
use crate::dit_train::apply_step1_self_forcing;
use crate::dream::run_dream;
use crate::games::{GAME_NAMES, GAME_SPECS, find_game};
use crate::model_io::{DiTWeightsMeta, load_any_world_model, load_dit_weights, save_dit_weights};
use crate::play::run_play;
use crate::run_demo;
use crate::train::{choose_dit_patch_size, run_train};

fn to_strings(slice: &[&str]) -> Vec<String> {
    slice.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn all_nine_games_construct_envs_policies_and_planners() {
    assert_eq!(GAME_NAMES.len(), 9);
    assert_eq!(GAME_SPECS.len(), 9);
    for &name in &GAME_NAMES {
        let spec = find_game(name).expect("registered game");
        assert_eq!(spec.name, name);
        let mut env = spec.make_env(Some([32, 32]), 8, None).expect("make_env");
        let space = env.action_space();
        let init = env.reset(7);
        assert_eq!(init.frame.width, 32);
        assert_eq!(init.frame.height, 32);

        let mut policy = ScriptedPolicy::new(spec.data_policy());
        policy.reset();
        let mut rng = folo_data::Rng::new(11);
        let act = policy.act(name, &space, &init.info, &mut rng);
        let out = env.step(&act);
        assert_eq!(out.frame.width, 32);
        assert!(!crate::games::format_action(&act, &space).is_empty());

        let planner_cfg = spec
            .planner_config(&space, PlannerChoice::Auto, Some(2), None, Some(2), Some(1), 0.99, None, 1)
            .expect("valid default planner config");
        planner_cfg.validate(&space).expect("planner config validates");

        // Zero branches must return Err across all planners instead of panicking or clamping.
        for choice in
            [PlannerChoice::Exhaustive, PlannerChoice::BeamSearch, PlannerChoice::Cem, PlannerChoice::Mppi]
        {
            let res = spec.planner_config(&space, choice, Some(2), Some(0), Some(2), Some(1), 0.99, None, 1);
            assert!(res.is_err(), "{name} / {choice:?} with branches=0 must fail validation");
        }
    }
}

#[test]
fn cli_parses_train_play_dream_and_demo() {
    match parse_args(&to_strings(&[
        "train",
        "--game",
        "racer3d",
        "--mode",
        "latent",
        "--backbone",
        "dit",
        "--size",
        "tiny",
        "--width",
        "64",
        "--height",
        "64",
        "--episodes",
        "4",
        "--epochs",
        "2",
        "--vae-epochs",
        "2",
        "--bptt",
        "2",
        "--self-forcing",
        "0.2",
        "--self-forcing-steps",
        "2",
        "--self-forcing-warmup-epochs",
        "3",
        "--shortcut-weight",
        "0.25",
        "--shortcut-dt",
        "0.25",
        "--shortcut-fraction",
        "0.5",
        "--context-noise",
        "0.1",
        "--context-noise-prob",
        "0.4",
        "--value-head",
        "--value-epochs",
        "6",
        "--value-gamma",
        "0.98",
        "--value-lambda",
        "0.92",
        "--value-lr",
        "0.0005",
        "--amp",
        "--device",
        "cpu",
        "--seed",
        "9",
    ]))
    .expect("parse train")
    {
        Command::Train(t) => {
            assert_eq!(t.game, "racer3d");
            assert_eq!(t.mode, ModelMode::Latent);
            assert_eq!(t.backbone, Backbone::Dit);
            assert_eq!(t.size, ModelSize::Tiny);
            assert_eq!(t.width, Some(64));
            assert_eq!(t.height, Some(64));
            assert_eq!(t.bptt, 2);
            assert_eq!(t.self_forcing_steps, 2);
            assert_eq!(t.self_forcing_warmup_epochs, 3);
            assert!((t.shortcut_weight - 0.25).abs() < 1e-6);
            assert!((t.shortcut_dt - 0.25).abs() < 1e-6);
            assert!((t.shortcut_fraction - 0.5).abs() < 1e-6);
            assert!((t.context_noise - 0.1).abs() < 1e-6);
            assert!((t.context_noise_prob - 0.4).abs() < 1e-6);
            assert!(t.value_head);
            assert_eq!(t.value_epochs, 6);
            assert!((t.value_gamma - 0.98).abs() < 1e-6);
            assert!((t.value_lambda - 0.92).abs() < 1e-6);
            assert!((t.value_lr - 5e-4).abs() < 1e-12);
            assert!(t.amp);
            assert_eq!(t.device, DeviceChoice::Cpu);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    match parse_args(&to_strings(&[
        "play",
        "--game",
        "pong",
        "--model",
        "m.folo",
        "--value-head",
        "vh.folo",
        "--value-weight",
        "0.75",
        "--planner",
        "beam",
        "--horizon",
        "3",
        "--beam-width",
        "4",
        "--steps",
        "12",
        "--episodes",
        "2",
        "--html-out",
        "out.html",
    ]))
    .expect("parse play")
    {
        Command::Play(p) => {
            assert_eq!(p.game, "pong");
            assert_eq!(p.value_head.as_deref(), Some(std::path::Path::new("vh.folo")));
            assert!((p.value_weight - 0.75).abs() < 1e-6);
            assert_eq!(p.planner.planner, PlannerChoice::BeamSearch);
            assert_eq!(p.planner.horizon, Some(3));
            assert_eq!(p.planner.beam_width, Some(4));
            assert_eq!(p.steps, 12);
            assert_eq!(p.episodes, 2);
            assert!(p.html_out.is_some());
        }
        other => panic!("unexpected command: {other:?}"),
    }

    match parse_args(&to_strings(&[
        "dream",
        "--game",
        "fps3d",
        "--model",
        "m.folo",
        "--value-head",
        "vh.folo",
        "--value-weight",
        "1.25",
        "--control",
        "scripted",
        "--steps",
        "10",
        "--solver",
        "heun",
        "--ode-steps",
        "2",
        "--deterministic-init",
    ]))
    .expect("parse dream")
    {
        Command::Dream(d) => {
            assert_eq!(d.game, "fps3d");
            assert_eq!(d.value_head.as_deref(), Some(std::path::Path::new("vh.folo")));
            assert!((d.value_weight - 1.25).abs() < 1e-6);
            assert_eq!(d.control, DreamControl::Scripted);
            assert_eq!(d.steps, 10);
            assert!(d.sampling.deterministic_init);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    match parse_args(&to_strings(&[
        "all-in-one",
        "--game",
        "snake",
        "--value-head",
        "--value-weight",
        "0.8",
        "--shortcut-weight",
        "0.2",
        "--context-noise",
        "0.05",
        "--self-forcing-steps",
        "2",
        "--self-forcing-warmup-epochs",
        "2",
        "--planner",
        "mppi",
        "--play-steps",
        "8",
        "--dream-steps",
        "6",
    ]))
    .expect("parse all-in-one")
    {
        Command::Demo(demo) => {
            assert_eq!(demo.train.game, "snake");
            assert!(demo.train.value_head);
            assert!((demo.value_weight - 0.8).abs() < 1e-6);
            assert!((demo.train.shortcut_weight - 0.2).abs() < 1e-6);
            assert!((demo.train.context_noise - 0.05).abs() < 1e-6);
            assert_eq!(demo.train.self_forcing_steps, 2);
            assert_eq!(demo.train.self_forcing_warmup_epochs, 2);
            assert_eq!(demo.planner.planner, PlannerChoice::Mppi);
            assert_eq!(demo.play_steps, 8);
            assert_eq!(demo.dream_steps, 6);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    assert!(parse_args(&to_strings(&["train", "--bogus"])).is_err());
}

#[test]
fn non_square_patch_size_divides_both_dimensions() {
    assert_eq!(choose_dit_patch_size([64, 66], ModelMode::Pixel, 1, None), 2);
    assert_eq!(choose_dit_patch_size([64, 65], ModelMode::Pixel, 1, None), 1);
    assert_eq!(choose_dit_patch_size([32, 36], ModelMode::Latent, 4, None), 1);
    assert_eq!(choose_dit_patch_size([32, 40], ModelMode::Latent, 4, None), 2);
}

#[test]
fn latent_collation_preserves_truncated_vs_terminated_and_step1_self_forcing_replaces_context() {
    let space = ActionSpace::Discrete { names: vec!["noop".into(), "up".into(), "down".into()] };
    let frames = vec![
        Image::new(16, 16, [10, 20, 30]),
        Image::new(16, 16, [50, 60, 70]),
        Image::new(16, 16, [120, 130, 140]),
        Image::new(16, 16, [210, 220, 230]),
    ];
    let ds = InMemoryWorldDataset {
        split: Split::Train,
        action_space: space.clone(),
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: true,
        has_dones: true,
        episodes: vec![
            InMemoryEpisode {
                id: "ep_term".into(),
                frames: frames.clone(),
                transitions: EpisodeTransitions {
                    actions_discrete: vec![0, 1, 2],
                    actions_continuous: Vec::new(),
                    rewards: Some(vec![0.0, 0.5, -1.0]),
                    dones: Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Terminated]),
                },
                meta_json: None,
            },
            InMemoryEpisode {
                id: "ep_trunc".into(),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: vec![0, 1, 2],
                    actions_continuous: Vec::new(),
                    rewards: Some(vec![0.0, 0.5, 0.0]),
                    dones: Some(vec![DoneFlag::Running, DoneFlag::Running, DoneFlag::Truncated]),
                },
                meta_json: None,
            },
        ],
    };
    let vae =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut CoreRng::seed(1))
            .expect("vae");
    let cache = LatentEpisodeCache::build(&ds, &vae, [16, 16], 4).expect("cache");
    // target0_step = 2 selects transition 2 (Terminated in ep 0, Truncated in ep 1), with prefix_offset = 1.
    let batch = collate_latent_batch(&cache, &[(0, 2), (1, 2)], 2, 1, 1, 4, 4, 4).expect("collate");
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_latent_channels(4)
    .with_reward_done(true);

    let (_x1, gt_ctx, _act, _rew, done) = unpack_step(&batch, 1, &cfg, Device::Cpu).expect("unpack");
    assert_eq!(
        done.expect("done").to_vec::<u8>().unwrap(),
        vec![1, 0],
        "Terminated must map to 1 and Truncated must map to 0"
    );

    // Verify bptt=1 Self-Forcing actually replaces the newest context slot when eligible.
    let prefix = unpack_self_force_prefix(&batch, &cfg, Device::Cpu)
        .expect("prefix")
        .expect("both samples have valid non-terminal predecessor");
    assert_eq!(prefix.mask, vec![1.0, 1.0]);
    let dit_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_patch_size(2)
    .with_latent_channels(4);
    let dit = DiTWorldModel::new(dit_cfg, &mut CoreRng::seed(2)).expect("dit");
    let sf_ctx = apply_step1_self_forcing(&dit, &gt_ctx, &prefix, false, &mut CoreRng::seed(3)).expect("sf");
    let orig = gt_ctx.to_vec::<f32>().unwrap();
    let replaced = sf_ctx.to_vec::<f32>().unwrap();
    let max_diff = orig.iter().zip(replaced.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff > 1e-4, "bptt=1 Self-Forcing must replace context slot (max_diff={max_diff})");
}

#[test]
fn dit_meta_validation_rejects_bad_spec_and_mismatched_arch() {
    let dir = TestDir::new("wgp-dit-meta");
    let dit_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_patch_size(2);
    let dit = DiTWorldModel::new(dit_cfg.clone(), &mut CoreRng::seed(5)).expect("dit");
    let mut bad_spec = DiTWeightsMeta::new(dit_cfg.clone(), OdeSolver::Euler, 2, None).expect("meta");
    bad_spec.spec = 99;
    assert!(bad_spec.validate().is_err());
    assert!(save_dit_weights(dir.path().join("bad.folo"), &dit, &bad_spec, None).is_err());

    let other_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [32, 32],
        3,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_patch_size(2);
    let other_meta = DiTWeightsMeta::new(other_cfg, OdeSolver::Euler, 2, None).expect("other meta");
    assert!(save_dit_weights(dir.path().join("mismatch.folo"), &dit, &other_meta, None).is_err());

    let good_meta = DiTWeightsMeta::new(dit_cfg, OdeSolver::Euler, 2, None).expect("good meta");
    let good_path = dir.path().join("good.folo");
    save_dit_weights(&good_path, &dit, &good_meta, None).expect("save good");
    let (_loaded, meta) = load_dit_weights(&good_path).expect("load good");
    assert_eq!(meta.spec, crate::model_io::DIT_WORLD_FORMAT_SPEC);
}

#[test]
fn smoke_2d_pong_pixel_unet_train_play_dream_and_game_mismatch_rejection() {
    let dir = TestDir::new("wgp-pong-2d");
    let demo = DemoArgs {
        train: TrainArgs {
            game: "pong".into(),
            mode: ModelMode::Pixel,
            backbone: Backbone::Unet,
            size: ModelSize::Tiny,
            width: Some(32),
            height: Some(32),
            episodes: 2,
            val_episodes: 1,
            episode_len: Some(6),
            context_len: 2,
            memory_channels: 8,
            patch_size: None,
            continuous: Some(false),
            vae_epochs: 1,
            epochs: 1,
            batch_size: 4,
            lr: 1e-3,
            bptt: 1,
            self_forcing: 0.0,
            amp: false,
            device: DeviceChoice::Cpu,
            out: dir.path().to_path_buf(),
            seed: 7,
            ..TrainArgs::default()
        },
        planner: PlannerArgs {
            planner: PlannerChoice::Exhaustive,
            horizon: Some(2),
            branches: Some(16),
            beam_width: None,
            iterations: None,
            discount: 0.99,
            terminal_penalty: Some(1.0),
        },
        value_weight: 1.0,
        play_steps: 4,
        play_episodes: 1,
        dream_steps: 4,
        dream_control: DreamControl::Mpc,
        sampling: SamplingArgs { ode_steps: 1, deterministic_init: true, ..Default::default() },
    };
    run_demo(&demo).expect("2D pong demo succeeds");

    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["game"], "pong");
    assert!(summary["val_psnr_1step"].is_number(), "held-out val_psnr_1step should be reported");
    let play_html = std::fs::read_to_string(dir.path().join("play_replay.html")).unwrap();
    assert!(play_html.contains("<!doctype html>") && play_html.contains("data:image/png;base64,"));
    assert!(play_html.contains("<svg") && play_html.contains("BASE_FPS"));
    assert!(dir.path().join("dream_sheet.png").metadata().unwrap().len() > 100);

    // Passing a Pong checkpoint to Breakout (both have 3 discrete actions!) must fail loudly.
    let wrong_game = PlayArgs {
        model: dir.path().join("model.folo"),
        game: "breakout".into(),
        steps: 2,
        episodes: 1,
        device: DeviceChoice::Cpu,
        out: dir.path().to_path_buf(),
        ..PlayArgs::default()
    };
    assert!(run_play(&wrong_game).is_err(), "Pong model must be rejected when playing Breakout");
}

#[test]
fn smoke_3d_racer3d_latent_dit_failed_retrain_safety_and_vae_fingerprint() {
    let dir = TestDir::new("wgp-racer3d-3d");
    let base_train = TrainArgs {
        game: "racer3d".into(),
        mode: ModelMode::Latent,
        backbone: Backbone::Dit,
        size: ModelSize::Tiny,
        width: Some(32),
        height: Some(32),
        episodes: 2,
        val_episodes: 1,
        episode_len: Some(6),
        context_len: 2,
        memory_channels: 8,
        patch_size: Some(2),
        continuous: Some(true),
        vae_epochs: 1,
        epochs: 1,
        batch_size: 4,
        lr: 1e-3,
        bptt: 1,
        self_forcing: 0.5,
        self_forcing_steps: 2,
        self_forcing_warmup_epochs: 1,
        shortcut_weight: 0.25,
        context_noise: 0.05,
        value_head: true,
        value_epochs: 1,
        amp: false,
        device: DeviceChoice::Cpu,
        out: dir.path().to_path_buf(),
        seed: 13,
        ..TrainArgs::default()
    };
    let demo = DemoArgs {
        train: base_train.clone(),
        planner: PlannerArgs {
            planner: PlannerChoice::Cem,
            horizon: Some(2),
            branches: Some(4),
            beam_width: None,
            iterations: Some(1),
            discount: 0.99,
            terminal_penalty: Some(1.0),
        },
        value_weight: 0.5,
        play_steps: 3,
        play_episodes: 1,
        dream_steps: 3,
        dream_control: DreamControl::Scripted,
        sampling: SamplingArgs { ode_steps: 1, deterministic_init: true, ..Default::default() },
    };
    run_demo(&demo).expect("3D racer3d latent DiT demo succeeds");

    // Failed retrain into the same `--out` (invalid patch_size=3) must NOT corrupt existing vae.folo.
    let vae_bytes_before = std::fs::read(dir.path().join("vae.folo")).unwrap();
    let bad_retrain = TrainArgs { patch_size: Some(3), seed: 999, ..base_train.clone() };
    assert!(run_train(&bad_retrain).is_err());
    assert_eq!(std::fs::read(dir.path().join("vae.folo")).unwrap(), vae_bytes_before);
    assert!(load_any_world_model(&dir.path().join("model.folo"), None, Device::Cpu).is_ok());

    // Manually swapping vae.folo with a different shape-compatible VAE must fail fingerprint verification.
    let wrong_vae = WorldVae::new(
        WorldVaeConfig::new(8, 4)
            .with_base_channels(16)
            .with_groups(8)
            .with_upsample(folo_world::vae::VaeUpsample::PixelShuffle),
        &mut CoreRng::seed(777),
    )
    .expect("wrong vae");
    let wrong_vae_path = dir.path().join("wrong_vae.folo");
    save_world_vae(&wrong_vae_path, &wrong_vae, &WorldVaeMeta::from_model(&wrong_vae).unwrap(), None)
        .unwrap();
    assert!(
        load_any_world_model(&dir.path().join("model.folo"), Some(&wrong_vae_path), Device::Cpu).is_err(),
        "mismatched VAE fingerprint must be rejected on load"
    );

    // `--bptt > --episode-len` must be rejected up front; `--episode-len 1` with `--context-len 2`
    // and `--val-episodes 1` must skip held-out PSNR cleanly and still write `summary.json`.
    let bptt_too_long = TrainArgs {
        mode: ModelMode::Pixel,
        backbone: Backbone::Unet,
        episode_len: Some(2),
        bptt: 3,
        ..base_train.clone()
    };
    assert!(run_train(&bptt_too_long).is_err());

    let short_dir = TestDir::new("wgp-short-val");
    let short_train = TrainArgs {
        game: "pong".into(),
        mode: ModelMode::Pixel,
        backbone: Backbone::Unet,
        episode_len: Some(1),
        context_len: 2,
        bptt: 1,
        val_episodes: 1,
        continuous: Some(false),
        out: short_dir.path().to_path_buf(),
        ..base_train
    };
    let short_sum = run_train(&short_train).expect("short episode train with val skips val_psnr cleanly");
    assert!(short_sum.val_psnr_1step.is_none());
    assert!(short_dir.path().join("summary.json").exists());
}

#[test]
fn validation_rejects_invalid_sota_and_value_head_flags() {
    let dir = TestDir::new("wgp-sota-val");
    let base = TrainArgs {
        game: "pong".into(),
        mode: ModelMode::Pixel,
        backbone: Backbone::Unet,
        size: ModelSize::Tiny,
        width: Some(32),
        height: Some(32),
        episodes: 1,
        val_episodes: 0,
        episode_len: Some(4),
        context_len: 2,
        epochs: 1,
        batch_size: 2,
        device: DeviceChoice::Cpu,
        out: dir.path().to_path_buf(),
        ..TrainArgs::default()
    };

    // Self-forcing steps must be in 1..=context_len (for both UNet and DiT).
    assert!(run_train(&TrainArgs { self_forcing_steps: 0, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { self_forcing_steps: 3, ..base.clone() }).is_err());
    assert!(
        run_train(&TrainArgs { backbone: Backbone::Dit, self_forcing_steps: 3, ..base.clone() }).is_err()
    );

    // Shortcut parameters validation.
    assert!(run_train(&TrainArgs { shortcut_weight: -0.1, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { shortcut_dt: 0.0, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { shortcut_dt: 0.6, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { shortcut_fraction: 0.0, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { shortcut_fraction: 1.5, ..base.clone() }).is_err());

    // Diffusion Forcing context noise validation.
    assert!(run_train(&TrainArgs { context_noise: -0.05, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { backbone: Backbone::Dit, context_noise: -0.05, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { context_noise_prob: 1.2, ..base.clone() }).is_err());

    // Value head training flag validation.
    assert!(run_train(&TrainArgs { value_epochs: 0, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { value_gamma: 0.0, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { value_gamma: 1.5, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { value_lambda: -0.1, ..base.clone() }).is_err());
    assert!(run_train(&TrainArgs { value_lr: 0.0, ..base.clone() }).is_err());

    // Negative / NaN `--value-weight` rejected in play, dream, and demo.
    assert!(run_play(&PlayArgs { value_weight: -0.5, ..PlayArgs::default() }).is_err());
    assert!(run_dream(&DreamArgs { value_weight: f32::NAN, ..DreamArgs::default() }).is_err());
    assert!(run_demo(&DemoArgs { train: base, value_weight: -1.0, ..DemoArgs::default() }).is_err());
}

#[test]
fn smoke_pixel_sota_train_value_head_and_bootstrapped_mpc_play_dream() {
    let dir = TestDir::new("wgp-sota-value-e2e");
    let train_args = TrainArgs {
        game: "pong".into(),
        mode: ModelMode::Pixel,
        backbone: Backbone::Unet,
        size: ModelSize::Tiny,
        width: Some(32),
        height: Some(32),
        episodes: 2,
        val_episodes: 0,
        episode_len: Some(6),
        context_len: 2,
        memory_channels: 8,
        continuous: Some(false),
        epochs: 1,
        batch_size: 4,
        lr: 1e-3,
        bptt: 1,
        self_forcing: 0.5,
        self_forcing_steps: 2,
        self_forcing_warmup_epochs: 1,
        shortcut_weight: 0.25,
        shortcut_dt: 0.25,
        shortcut_fraction: 0.5,
        context_noise: 0.1,
        context_noise_prob: 0.5,
        value_head: true,
        value_epochs: 2,
        value_gamma: 0.99,
        value_lambda: 0.95,
        value_lr: 3e-4,
        amp: false,
        device: DeviceChoice::Cpu,
        out: dir.path().to_path_buf(),
        seed: 21,
        ..TrainArgs::default()
    };

    let train_rep = run_train(&train_args).expect("SOTA pixel train + WorldValueHead succeeds");
    let vh_path = train_rep.value_head_path.as_ref().expect("value_head_path recorded").clone();
    assert!(vh_path.exists(), "value_head.folo written to --out");
    assert!(train_rep.value_final_loss.is_some_and(f32::is_finite));
    assert_eq!(train_rep.self_forcing_steps, 2);
    assert_eq!(train_rep.self_forcing_warmup_epochs, 1);
    assert!((train_rep.shortcut_weight - 0.25).abs() < 1e-6);
    assert!((train_rep.context_noise_std - 0.1).abs() < 1e-6);

    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("summary.json")).unwrap()).unwrap();
    assert!(summary["value_head_path"].is_string());
    assert!(summary["value_final_loss"].is_number());

    // Run 1-episode play with ValueBootstrappedScorer and inspect JSON + HTML5 header badge.
    let play_html_path = dir.path().join("play_value.html");
    let play_args = PlayArgs {
        model: train_rep.model_path.clone(),
        vae: None,
        value_head: Some(vh_path.clone()),
        value_weight: 0.75,
        game: "pong".into(),
        continuous: Some(false),
        planner: PlannerArgs {
            planner: PlannerChoice::Exhaustive,
            horizon: Some(2),
            branches: Some(16),
            beam_width: None,
            iterations: None,
            discount: 0.99,
            terminal_penalty: Some(1.0),
        },
        steps: 4,
        episodes: 1,
        seed: 21,
        device: DeviceChoice::Cpu,
        sampling: SamplingArgs { ode_steps: 1, deterministic_init: true, ..Default::default() },
        out: dir.path().to_path_buf(),
        html_out: Some(play_html_path.clone()),
    };
    let play_rep = run_play(&play_args).expect("value-bootstrapped MPC play succeeds");
    assert!(play_rep.value_bootstrapped_mpc);
    assert!((play_rep.value_weight - 0.75).abs() < 1e-6);
    assert_eq!(play_rep.value_head_path.as_deref(), Some(vh_path.as_path()));

    let play_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("play_report.json")).unwrap()).unwrap();
    assert_eq!(play_json["value_bootstrapped_mpc"], true);
    let play_html = std::fs::read_to_string(&play_html_path).unwrap();
    assert!(
        play_html.contains("DreamerV3 Value-Bootstrapped MPC (w=0.75)"),
        "HTML5 replay viewer must surface active DreamerV3 Value-Bootstrapped MPC header badge"
    );

    // Run MPC neural dream with the same value head and inspect JSON + HTML5 header badge.
    let dream_html_path = dir.path().join("dream_value.html");
    let dream_args = DreamArgs {
        model: train_rep.model_path,
        vae: None,
        value_head: Some(vh_path),
        value_weight: 0.75,
        game: "pong".into(),
        continuous: Some(false),
        control: DreamControl::Mpc,
        planner: play_args.planner,
        steps: 2,
        seed: 21,
        device: DeviceChoice::Cpu,
        sampling: play_args.sampling,
        out: dir.path().to_path_buf(),
        html_out: Some(dream_html_path.clone()),
        sheet_out: Some(dir.path().join("dream_value_sheet.png")),
    };
    let dream_rep = run_dream(&dream_args).expect("value-bootstrapped MPC dream succeeds");
    assert!(dream_rep.value_bootstrapped_mpc);
    let dream_html = std::fs::read_to_string(&dream_html_path).unwrap();
    assert!(
        dream_html.contains("DreamerV3 Value-Bootstrapped MPC (w=0.75)"),
        "HTML5 dream viewer must surface active DreamerV3 Value-Bootstrapped MPC header badge"
    );
}
