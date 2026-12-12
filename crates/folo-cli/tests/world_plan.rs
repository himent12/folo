//! End-to-end integration tests for `folo world plan` (discrete, continuous, latent VAE, `--env`,
//! `--frames`, synthetic initial state, `--compare-random`, `--json` schema, `describe`, and error codes).

mod common;

use common::{
    assert_describe_has, assert_match, cmd_err, cmd_json, cmd_ok, folo, s, save_tiny_vae, save_tiny_world,
    varr, write_rgb,
};
use folo_test_support::TestDir;
use serde_json::json;

#[test]
fn world_plan_describe_and_discrete_env_frames_synthetic_e2e() {
    let desc = assert_describe_has(
        &["world", "plan"],
        "args",
        &[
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
        ],
    );
    assert_eq!(desc["name"], "plan");

    let dir = TestDir::new("cli-world-plan-e2e");
    let model_path = dir.join("breakout_tiny.folo");
    save_tiny_world(&model_path, "breakout", false, None, true, 11);

    // Closed-loop `--env breakout --compare-random` with default discrete planner (`beam`).
    let (code, lines, stderr) = cmd_json(
        &["world", "plan", "--model", s(&model_path)],
        "--env breakout --horizon 2 --beam-width 2 --steps 2 --episodes 2 --compare-random --device cpu --seed 5",
    );
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(lines.iter().filter(|v| v["event"] == "episode").count(), 2);
    let done = lines.last().unwrap();
    assert_match(
        done,
        json!({"event": "done", "planner": "beam", "source": "env", "env": "breakout", "episodes": 2, "steps": 2}),
    );
    assert!(
        done["mean_return"].is_f64()
            && done["mean_planning_ms"].as_f64().unwrap() >= 0.0
            && done["decisions_per_sec"].as_f64().unwrap() >= 0.0
            && done["random_mean_return"].is_f64()
            && done["return_gain"].is_f64()
            && varr(&done["episode_returns"]).len() == 2
            && varr(&done["random_episode_returns"]).len() == 2
    );

    // Arcade env (`pong`) with `--planner exhaustive` in human text mode.
    let pong_model = dir.join("pong_tiny.folo");
    save_tiny_world(&pong_model, "pong", false, None, true, 13);
    let (code, stdout, stderr) = folo(&common::argv(
        &["world", "plan", "--model", s(&pong_model)],
        "--env pong --planner exhaustive --horizon 2 --branches 16 --steps 2 --episodes 1 --compare-random --device cpu --seed 3",
    ));
    assert!(
        code == 0
            && stdout.contains("mpc (exhaustive)")
            && stdout.contains("random")
            && stdout.contains("return_gain"),
        "code={code}\nstdout={stdout}\nstderr={stderr}"
    );

    // `--frames <dir>` imagined MPC with `--planner cem`.
    let frames_dir = dir.join("seed_frames");
    for i in 0..2u8 {
        write_rgb(&frames_dir.join(format!("frame_{i:02}.png")), 32, 32, [20 * i, 80, 140]);
    }
    let frames_done = cmd_ok(
        &["world", "plan", "--model", s(&model_path), "--frames", s(&frames_dir)],
        "--planner cem --horizon 2 --branches 4 --iterations 2 --steps 2 --episodes 1 --compare-random --device cpu --seed 9",
    );
    assert_match(&frames_done, json!({"event": "done", "source": "frames", "planner": "cem"}));
    assert!(frames_done["random_mean_return"].is_f64());

    // Synthetic initial state with `--planner mppi` and `--action-repeat 2` (steps=5 -> 3 decisions).
    let nonterm_model = dir.join("breakout_nonterm.folo");
    save_tiny_world(&nonterm_model, "breakout", false, None, false, 17);
    let synth_done = cmd_ok(
        &["world", "plan", "--model", s(&nonterm_model)],
        "--planner mppi --horizon 2 --branches 4 --temperature 0.8 --action-repeat 2 --steps 5 --episodes 1 --compare-random --device cpu --seed 4",
    );
    assert_match(
        &synth_done,
        json!({"event": "done", "source": "synthetic", "planner": "mppi", "action_repeat": 2, "total_decisions": 3, "mean_steps": 5.0}),
    );
    assert!(synth_done["random_mean_return"].is_f64());
}

#[test]
fn world_plan_continuous_latent_and_error_paths() {
    let dir = TestDir::new("cli-world-plan-cont-latent");

    let drive_model = dir.join("drive_tiny.folo");
    save_tiny_world(&drive_model, "drive", true, None, true, 19);
    let cont_done = cmd_ok(
        &["world", "plan", "--model", s(&drive_model)],
        "--env drive --horizon 2 --branches 4 --iterations 1 --steps 2 --episodes 1 --compare-random --device cpu --seed 2",
    );
    assert_match(&cont_done, json!({"planner": "cem", "env": "drive"}));
    assert!(cont_done["return_gain"].is_f64());

    let (vae_path, latent_model) = (dir.join("tiny_vae.folo"), dir.join("latent_world.folo"));
    save_tiny_vae(&vae_path, 23, 0.8);
    save_tiny_world(&latent_model, "breakout", false, Some(4), true, 29);
    let latent_done = cmd_ok(
        &["world", "plan", "--model", s(&latent_model), "--vae", s(&vae_path)],
        "--env breakout --horizon 2 --beam-width 2 --steps 1 --episodes 1 --device cpu --seed 1",
    );
    assert_match(&latent_done, json!({"latent_space": true, "planner": "beam"}));

    let (missing, missing_frames, empty_frames) =
        (dir.join("missing.folo"), dir.join("no_such_dir"), dir.join("empty_frames"));
    std::fs::create_dir_all(&empty_frames).unwrap();
    let (dm, lm, mm) = (s(&drive_model), s(&latent_model), s(&missing));
    for (prefix, flags, exit, code) in [
        (
            &["world", "plan", "--model", dm][..],
            "--env drive --planner exhaustive --horizon 1 --steps 1 --device cpu",
            2,
            "invalid_config",
        ),
        (&["world", "plan", "--model", lm], "--env breakout --steps 1 --device cpu", 2, "invalid_config"),
        (&["world", "plan", "--model", mm], "--device cpu", 3, "world_model_not_found"),
        (&["world", "plan", "--model", dm], "--env nonexistent --device cpu", 3, "world_env_not_found"),
        (
            &["world", "plan", "--model", dm, "--frames", s(&missing_frames)],
            "--device cpu",
            3,
            "path_not_found",
        ),
        (
            &["world", "plan", "--model", dm, "--frames", s(&empty_frames)],
            "--device cpu",
            1,
            "invalid_dataset",
        ),
        (&["world", "plan", "--model", dm], "--discount 0.0 --device cpu", 2, "invalid_config"),
        (&["world", "plan", "--model", mm], "--discount 1.00000001 --device cpu", 2, "invalid_config"),
        (&["world", "plan", "--model", mm], "--terminal-penalty=-1e-50 --device cpu", 2, "invalid_config"),
    ] {
        cmd_err(prefix, flags, exit, code);
    }
}
