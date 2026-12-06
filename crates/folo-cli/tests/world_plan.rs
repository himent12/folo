//! End-to-end integration tests for `folo world plan` (CPU smoke tests for discrete, continuous,
//! latent VAE, `--env`, `--frames`, synthetic initial state, `--compare-random`, `--json` schema,
//! `folo describe world plan`, and error exit codes).

mod common;

use std::path::Path;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{ActionSpace, EnvConfig, create_env};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_world::{
    FlowWorldModel, OdeSolver, WorldActionConfig, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig,
    WorldVaeMeta, WorldWeightsMeta, save_world_vae, save_world_weights,
};
use image::{Rgb, RgbImage};
use serde_json::Value;

use common::{cmd_err, cmd_json, cmd_ok, folo, s, varr, vs};

fn save_tiny_world(path: &Path, cfg: WorldModelConfig, space: Option<ActionSpace>, seed: u64) {
    let model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    let mut rng = Rng::seed(seed.wrapping_add(73));
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("reward_done_head.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.12, &mut rng)).unwrap();
            }
        }
    }
    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, space).unwrap();
    save_world_weights(path, &model, &meta, None).unwrap();
}

#[test]
fn world_plan_describe_and_discrete_env_frames_synthetic_e2e() {
    // 1. `folo describe world plan --json` exposes all flags, bounds, and conflicts.
    let desc = cmd_ok(&["describe", "world", "plan"], "");
    assert_eq!(desc["name"], "plan");
    let args = varr(&desc["args"]);
    let arg_names: Vec<&str> = args.iter().map(|a| vs(&a["name"])).collect();
    for want in [
        "model",
        "vae",
        "env",
        "frames",
        "planner",
        "horizon",
        "branches",
        "beam_width",
        "iterations",
        "discount",
        "steps",
        "episodes",
        "compare_random",
        "device",
        "seed",
    ] {
        assert!(arg_names.contains(&want), "missing arg `{want}` in {arg_names:?}");
    }

    let dir = TestDir::new("cli-world-plan-e2e");
    let breakout_space = create_env(
        "breakout",
        EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
    )
    .unwrap()
    .action_space();
    let model_path = dir.join("breakout_tiny.folo");
    save_tiny_world(
        &model_path,
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: breakout_space.size() },
        )
        .with_reward_done(true),
        Some(breakout_space),
        11,
    );

    // 2. Closed-loop `--env breakout --compare-random` with default discrete planner (`beam`).
    let (code, lines, stderr) = cmd_json(
        &["world", "plan", "--model", s(&model_path)],
        "--env breakout --horizon 2 --beam-width 2 --steps 2 --episodes 2 --compare-random --device cpu --seed 5",
    );
    assert_eq!(code, 0, "world plan --env breakout failed: {stderr}");
    let ep_events: Vec<&Value> = lines.iter().filter(|v| v["event"] == "episode").collect();
    assert_eq!(ep_events.len(), 2);
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["planner"], "beam");
    assert_eq!(done["source"], "env");
    assert_eq!(done["env"], "breakout");
    assert_eq!(done["episodes"], 2);
    assert_eq!(done["steps"], 2);
    assert!(done["mean_return"].is_f64());
    assert!(done["mean_planning_ms"].as_f64().unwrap() >= 0.0);
    assert!(done["decisions_per_sec"].as_f64().unwrap() >= 0.0);
    assert!(done["random_mean_return"].is_f64());
    assert!(done["return_gain"].is_f64());
    assert_eq!(varr(&done["episode_returns"]).len(), 2);
    assert_eq!(varr(&done["random_episode_returns"]).len(), 2);

    // 3. Arcade env (`pong`) with `--planner exhaustive` in human text mode.
    let pong_space =
        create_env("pong", EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() })
            .unwrap()
            .action_space();
    let pong_model = dir.join("pong_tiny.folo");
    save_tiny_world(
        &pong_model,
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: pong_space.size() },
        )
        .with_reward_done(true),
        Some(pong_space),
        13,
    );
    let (code, stdout, stderr) = folo(&[
        "world",
        "plan",
        "--model",
        s(&pong_model),
        "--env",
        "pong",
        "--planner",
        "exhaustive",
        "--horizon",
        "2",
        "--branches",
        "16",
        "--steps",
        "2",
        "--episodes",
        "1",
        "--compare-random",
        "--device",
        "cpu",
        "--seed",
        "3",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("mpc (exhaustive)"), "stdout: {stdout}");
    assert!(stdout.contains("random"), "stdout: {stdout}");
    assert!(stdout.contains("return_gain"), "stdout: {stdout}");

    // 4. `--frames <dir>` imagined MPC with `--planner cem`.
    let frames_dir = dir.join("seed_frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    for i in 0..2u8 {
        let img = RgbImage::from_pixel(32, 32, Rgb([20 * i, 80, 140]));
        img.save(frames_dir.join(format!("frame_{i:02}.png"))).unwrap();
    }
    let frames_done = cmd_ok(
        &["world", "plan", "--model", s(&model_path), "--frames", s(&frames_dir)],
        "--planner cem --horizon 2 --branches 4 --iterations 2 --steps 2 --episodes 1 --compare-random --device cpu --seed 9",
    );
    assert_eq!(frames_done["event"], "done");
    assert_eq!(frames_done["source"], "frames");
    assert_eq!(frames_done["planner"], "cem");
    assert!(frames_done["random_mean_return"].is_f64());

    // 5. Synthetic initial state (neither `--env` nor `--frames`) with `--planner mppi` and non-terminating
    //    model verifying exact `--action-repeat 2` cadence on an odd transition budget (`steps=5 -> 3 decisions`).
    let nonterm_model = dir.join("breakout_nonterm.folo");
    let nonterm_space = create_env(
        "breakout",
        EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
    )
    .unwrap()
    .action_space();
    save_tiny_world(
        &nonterm_model,
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: nonterm_space.size() },
        )
        .with_reward_done(false),
        Some(nonterm_space),
        17,
    );
    let synth_done = cmd_ok(
        &["world", "plan", "--model", s(&nonterm_model)],
        "--planner mppi --horizon 2 --branches 4 --temperature 0.8 --action-repeat 2 --steps 5 --episodes 1 --compare-random --device cpu --seed 4",
    );
    assert_eq!(synth_done["event"], "done");
    assert_eq!(synth_done["source"], "synthetic");
    assert_eq!(synth_done["planner"], "mppi");
    assert_eq!(synth_done["action_repeat"], 2);
    assert_eq!(synth_done["total_decisions"], 3);
    assert_eq!(synth_done["mean_steps"], 5.0);
    assert!(synth_done["random_mean_return"].is_f64());
}

#[test]
fn world_plan_continuous_latent_and_error_paths() {
    let dir = TestDir::new("cli-world-plan-cont-latent");

    // 1. Continuous model (`drive`) defaults to `cem`.
    let drive_space =
        create_env("drive", EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() })
            .unwrap()
            .action_space();
    let drive_model = dir.join("drive_tiny.folo");
    save_tiny_world(
        &drive_model,
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Continuous { dim: drive_space.size() },
        )
        .with_reward_done(true),
        Some(drive_space),
        19,
    );
    let cont_done = cmd_ok(
        &["world", "plan", "--model", s(&drive_model)],
        "--env drive --horizon 2 --branches 4 --iterations 1 --steps 2 --episodes 1 --compare-random --device cpu --seed 2",
    );
    assert_eq!(cont_done["planner"], "cem");
    assert_eq!(cont_done["env"], "drive");
    assert!(cont_done["return_gain"].is_f64());

    // Exhaustive on continuous model -> exit 2 (`invalid_config`).
    cmd_err(
        &["world", "plan", "--model", s(&drive_model)],
        "--env drive --planner exhaustive --horizon 1 --steps 1 --device cpu",
        2,
        "invalid_config",
    );

    // 2. Latent VAE world model (`--vae`).
    let breakout_space = create_env(
        "breakout",
        EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
    )
    .unwrap()
    .action_space();
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.8);
    let vae = WorldVae::new(vae_cfg.clone(), &mut Rng::seed(23)).unwrap();
    let vae_path = dir.join("tiny_vae.folo");
    save_world_vae(&vae_path, &vae, &WorldVaeMeta::new(vae_cfg).unwrap(), None).unwrap();

    let latent_model = dir.join("latent_world.folo");
    save_tiny_world(
        &latent_model,
        WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: breakout_space.size() },
        )
        .with_latent_channels(4)
        .with_reward_done(true),
        Some(breakout_space),
        29,
    );
    let latent_done = cmd_ok(
        &["world", "plan", "--model", s(&latent_model), "--vae", s(&vae_path)],
        "--env breakout --horizon 2 --beam-width 2 --steps 1 --episodes 1 --device cpu --seed 1",
    );
    assert_eq!(latent_done["latent_space"], true);
    assert_eq!(latent_done["planner"], "beam");

    // Latent model without `--vae` -> exit 2 (`invalid_config`).
    cmd_err(
        &["world", "plan", "--model", s(&latent_model)],
        "--env breakout --steps 1 --device cpu",
        2,
        "invalid_config",
    );

    // 3. Error exit codes.
    let missing_model = dir.join("missing.folo");
    cmd_err(&["world", "plan", "--model", s(&missing_model)], "--device cpu", 3, "world_model_not_found");
    cmd_err(
        &["world", "plan", "--model", s(&drive_model)],
        "--env nonexistent --device cpu",
        3,
        "world_env_not_found",
    );
    let missing_frames = dir.join("no_such_dir");
    cmd_err(
        &["world", "plan", "--model", s(&drive_model), "--frames", s(&missing_frames)],
        "--device cpu",
        3,
        "path_not_found",
    );
    let empty_frames = dir.join("empty_frames");
    std::fs::create_dir_all(&empty_frames).unwrap();
    cmd_err(
        &["world", "plan", "--model", s(&drive_model), "--frames", s(&empty_frames)],
        "--device cpu",
        1,
        "invalid_dataset",
    );
    cmd_err(
        &["world", "plan", "--model", s(&drive_model)],
        "--discount 0.0 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "plan", "--model", s(&missing_model)],
        "--discount 1.00000001 --device cpu",
        2,
        "invalid_config",
    );
    cmd_err(
        &["world", "plan", "--model", s(&missing_model)],
        "--terminal-penalty=-1e-50 --device cpu",
        2,
        "invalid_config",
    );
}
