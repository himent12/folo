//! End-to-end integration tests for `folo world plan` (discrete, continuous, latent VAE, `--env`,
//! `--frames`, synthetic initial state, `--compare-random`, `--json` schema, `describe`, and error codes).

mod common;

use common::{
    Cli, assert_contains_all, assert_describe_words, assert_match, events_of, folo_cmd, run_cmd,
    save_tiny_vae, save_tiny_world, varr, vf, write_frames,
};
use serde_json::json;

#[test]
fn world_plan_describe_and_discrete_env_frames_synthetic_e2e() {
    let desc = assert_describe_words(
        &["world", "plan"],
        "args",
        "model vae env frames planner horizon branches beam_width iterations discount steps episodes compare_random device seed",
    );
    assert_eq!(desc["name"], "plan");

    let t = Cli::new("cli-world-plan-e2e");
    save_tiny_world(&t.join("breakout_tiny.folo"), "breakout", false, None, true, 11);

    let lines = t.lines("world plan --model @breakout_tiny.folo --env breakout --horizon 2 --beam-width 2 --steps 2 --episodes 2 --compare-random --device cpu --seed 5");
    assert_eq!(events_of(&lines, "episode").len(), 2);
    let d = lines.last().unwrap();
    assert_match(
        d,
        json!({"event": "done", "planner": "beam", "source": "env", "env": "breakout", "episodes": 2, "steps": 2}),
    );
    assert!(
        d["mean_return"].is_f64() && vf(&d["mean_planning_ms"]) >= 0.0 && vf(&d["decisions_per_sec"]) >= 0.0
    );
    assert!(d["random_mean_return"].is_f64() && d["return_gain"].is_f64());
    assert!(varr(&d["episode_returns"]).len() == 2 && varr(&d["random_episode_returns"]).len() == 2);

    save_tiny_world(&t.join("pong_tiny.folo"), "pong", false, None, true, 13);
    let args = t.args("world plan --model @pong_tiny.folo --env pong --planner exhaustive --horizon 2 --branches 16 --steps 2 --episodes 1 --compare-random --device cpu --seed 3");
    let (code, stdout, stderr) = run_cmd(folo_cmd().args(args));
    assert_eq!(code, 0, "{stderr}");
    assert_contains_all(&stdout, &["mpc (exhaustive)", "random", "return_gain"]);

    write_frames(
        &t.join("seed_frames"),
        2,
        32,
        32,
        |i| format!("frame_{i:02}.png"),
        |i| [20 * i as u8, 80, 140],
    );
    let fd = t.ok("world plan --model @breakout_tiny.folo --frames @seed_frames --planner cem --horizon 2 --branches 4 --iterations 2 --steps 2 --episodes 1 --compare-random --device cpu --seed 9");
    assert_match(&fd, json!({"event": "done", "source": "frames", "planner": "cem"}));
    assert!(fd["random_mean_return"].is_f64());

    save_tiny_world(&t.join("breakout_nonterm.folo"), "breakout", false, None, false, 17);
    let sd = t.ok("world plan --model @breakout_nonterm.folo --planner mppi --horizon 2 --branches 4 --temperature 0.8 --action-repeat 2 --steps 5 --episodes 1 --compare-random --device cpu --seed 4");
    assert_match(&sd, json!({"event": "done", "source": "synthetic", "planner": "mppi", "action_repeat": 2}));
    assert!(sd["total_decisions"] == 3 && sd["mean_steps"] == 5.0 && sd["random_mean_return"].is_f64());
}

#[test]
fn world_plan_continuous_latent_and_error_paths() {
    let t = Cli::new("cli-world-plan-cont-latent");
    save_tiny_world(&t.join("drive_tiny.folo"), "drive", true, None, true, 19);
    let cd = t.ok("world plan --model @drive_tiny.folo --env drive --horizon 2 --branches 4 --iterations 1 --steps 2 --episodes 1 --compare-random --device cpu --seed 2");
    assert_match(&cd, json!({"planner": "cem", "env": "drive"}));
    assert!(cd["return_gain"].is_f64());

    save_tiny_vae(&t.join("tiny_vae.folo"), 23, 0.8);
    save_tiny_world(&t.join("latent_world.folo"), "breakout", false, Some(4), true, 29);
    let ld = t.ok("world plan --model @latent_world.folo --vae @tiny_vae.folo --env breakout --horizon 2 --beam-width 2 --steps 1 --episodes 1 --device cpu --seed 1");
    assert_match(&ld, json!({"latent_space": true, "planner": "beam"}));

    std::fs::create_dir_all(t.join("empty_frames")).unwrap();
    t.errs(&[
        (2, "invalid_config", "world plan --model @drive_tiny.folo --env drive --planner exhaustive --horizon 1 --steps 1 --device cpu"),
        (2, "invalid_config", "world plan --model @latent_world.folo --env breakout --steps 1 --device cpu"),
        (3, "world_model_not_found", "world plan --model @missing.folo --device cpu"),
        (3, "world_env_not_found", "world plan --model @drive_tiny.folo --env nonexistent --device cpu"),
        (3, "path_not_found", "world plan --model @drive_tiny.folo --frames @no_such_dir --device cpu"),
        (1, "invalid_dataset", "world plan --model @drive_tiny.folo --frames @empty_frames --device cpu"),
        (2, "invalid_config", "world plan --model @drive_tiny.folo --discount 0.0 --device cpu"),
        (2, "invalid_config", "world plan --model @missing.folo --discount 1.00000001 --device cpu"),
        (2, "invalid_config", "world plan --model @missing.folo --terminal-penalty=-1e-50 --device cpu"),
    ]);
}
