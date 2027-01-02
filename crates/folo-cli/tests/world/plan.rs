//! End-to-end integration tests for `folo world plan` (discrete, continuous, latent VAE, `--env`,
//! `--frames`, synthetic initial state, `--compare-random`, `--json` schema, and error codes).

use crate::common::{
    Cli, assert_contains_all, assert_match, events_of, save_tiny_vae, save_tiny_world, varr, vf, write_frames,
};
use serde_json::json;

#[test]
fn world_plan_discrete_continuous_latent_and_errors() {
    let t = Cli::new("cli-world-plan-e2e");
    save_tiny_world(&t.join("breakout_tiny.folo"), "breakout", false, None, true, 11);
    save_tiny_world(&t.join("pong_tiny.folo"), "pong", false, None, true, 13);
    save_tiny_world(&t.join("breakout_nonterm.folo"), "breakout", false, None, false, 17);
    save_tiny_world(&t.join("drive_tiny.folo"), "drive", true, None, true, 19);
    save_tiny_vae(&t.join("tiny_vae.folo"), 23, 0.8);
    save_tiny_world(&t.join("latent_world.folo"), "breakout", false, Some(4), true, 29);

    // 1. Discrete env (`beam` + `exhaustive` human text), `--frames` (`cem`), synthetic (`mppi`).
    let lines = t.lines("world plan --model @breakout_tiny.folo --env breakout --horizon 2 --beam-width 2 --steps 2 --episodes 2 --compare-random --device cpu --seed 5");
    assert_eq!(events_of(&lines, "episode").len(), 2);
    let d = lines.last().unwrap();
    assert_match(
        d,
        json!({"event": "done", "planner": "beam", "source": "env", "env": "breakout", "episodes": 2, "steps": 2}),
    );
    assert!(
        d["mean_return"].is_f64()
            && vf(&d["mean_planning_ms"]) >= 0.0
            && d["return_gain"].is_f64()
            && varr(&d["episode_returns"]).len() == 2
            && varr(&d["random_episode_returns"]).len() == 2
    );

    assert_contains_all(&t.text("world plan --model @pong_tiny.folo --env pong --planner exhaustive --horizon 2 --branches 16 --steps 2 --episodes 1 --compare-random --device cpu --seed 3"), &["mpc (exhaustive)", "random", "return_gain"]);
    write_frames(
        &t.join("seed_frames"),
        2,
        32,
        32,
        |i| format!("frame_{i:02}.png"),
        |i| [20 * i as u8, 80, 140],
    );
    assert_match(&t.ok("world plan --model @breakout_tiny.folo --frames @seed_frames --planner cem --horizon 2 --branches 4 --iterations 2 --steps 2 --episodes 1 --compare-random --device cpu --seed 9"), json!({"source": "frames", "planner": "cem"}));
    assert_match(&t.ok("world plan --model @breakout_nonterm.folo --planner mppi --horizon 2 --branches 4 --temperature 0.8 --action-repeat 2 --steps 5 --episodes 1 --compare-random --device cpu --seed 4"), json!({"source": "synthetic", "planner": "mppi", "action_repeat": 2, "total_decisions": 3, "mean_steps": 5.0}));

    // 2. Continuous (`cem`) and latent VAE (`beam`) planning.
    assert_match(&t.ok("world plan --model @drive_tiny.folo --env drive --horizon 2 --branches 4 --iterations 1 --steps 2 --episodes 1 --compare-random --device cpu --seed 2"), json!({"planner": "cem", "env": "drive"}));
    assert_match(&t.ok("world plan --model @latent_world.folo --vae @tiny_vae.folo --env breakout --horizon 2 --beam-width 2 --steps 1 --episodes 1 --device cpu --seed 1"), json!({"latent_space": true, "planner": "beam"}));

    // 3. Error paths.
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
