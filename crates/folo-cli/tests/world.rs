//! End-to-end integration tests for `folo world` (`envs`, `synth`, `stats`, `check`, `train`, `eval`,
//! `bench`, `rollout`, `export`, `inspect`) on deterministic CPU fixtures.

mod common;
#[path = "world/plan.rs"]
mod world_plan;
#[path = "world/ux.rs"]
mod world_ux;

use common::{Cli, assert_match, events_of, save_tiny_model, varr, vf, vmap_str, vs, vu};
use serde_json::json;

#[test]
fn world_envs_synth_train_eval_bench_rollout_export_e2e() {
    let envs = Cli::bare().ok("world envs");
    assert_eq!(vmap_str(&envs["envs"], "id"), folo_data::world::ALL_ENV_NAMES);
    assert!(varr(&envs["envs"]).iter().all(|e| e["default_resolution"] == 64
        && e["default_steps"] == 32
        && !vs(&e["description"]).is_empty()
        && vf(&e["fps"]) > 0.0
        && e["action_space"]["kind"].is_string()));

    let t = Cli::new("cli-world-e2e");
    // 1. `synth`, `stats`, `check` for both packed and frames storage, plus overwrite & corrupt manifest.
    for (name, env, fmt, policy, seed) in
        [("arena_ds", "arena", "packed", "mixed", 7), ("breakout_frames", "breakout", "frames", "explore", 9)]
    {
        assert_match(&t.ok(&format!("world synth --env {env} --out @{name} --episodes 4 --steps 8 --size 32 --format {fmt} --policy {policy} --val-fraction 0.25 --seed {seed}")), json!({"event": "done", "format": fmt, "environment": env, "episodes": {"train": 3, "val": 1}}));
        let st = t.ok(&format!("world stats @{name}"));
        assert_match(
            &st,
            json!({"storage": fmt, "splits": {"train": 3, "val": 1}, "stats": {"total_episodes": 4}}),
        );
        assert!(st["action_space"]["kind"] == "discrete" && vu(&st["stats"]["total_frames"]) >= 8);
        assert_match(
            &t.ok(&format!("world check @{name}")),
            json!({"ok": true, "counts": {"error": 0}, "episodes_checked": 4}),
        );
    }
    t.exists("world synth --env arena --out @arena_ds --episodes 2 --steps 4 --size 32");
    std::fs::create_dir_all(t.join("broken_ds")).unwrap();
    std::fs::write(t.join("broken_ds/world.yaml"), "not_valid_world_manifest: true\n").unwrap();
    t.err(1, "dataset_issues", "world check @broken_ds");

    // 2. Train -> resume -> inspect -> eval (dataset & env) -> bench -> rollout (env & dataset) -> export (f16 & f32).
    let lines = t.lines("world train --data @arena_ds --out @run --scale tiny --epochs 1 --batch 8 --size 32 --context 2 --eval-every 1 --eval-episodes 1 --eval-horizon 2 --denoise-steps 2 --device cpu --seed 5");
    assert!(lines.iter().any(|v| v["event"] == "step") && lines.iter().any(|v| v["event"] == "epoch"));
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "status": "completed", "epochs_completed": 1, "scale": "folo-world-tiny"}),
    );
    assert!(t.join("run/weights/last.folo").is_file() && t.join("run/weights/best.folo").is_file());
    assert_match(
        &t.ok("world train --data @arena_ds --resume @run --out @run --epochs 2 --device cpu"),
        json!({"epochs_completed": 2}),
    );

    let insp = t.ok("world inspect @run/weights/best.folo");
    assert_match(
        &insp,
        json!({"task": "world", "kind": "weights", "scale": "folo-world-tiny", "image_size": [32, 32], "context_len": 2, "precision": "f32"}),
    );
    assert!(vu(&insp["params"]) > 0 && vu(&insp["bytes"]) > 0);

    let ev_ds = t.ok("world eval --model @run/weights/best.folo --data @arena_ds --split val --horizon 2 --episodes 99 --denoise-steps 2 --device cpu --seed 42 --color-feedback --forecast-noise antithetic");
    assert!(
        ev_ds["source"] == "dataset"
            && ev_ds["episodes"] == 1
            && ev_ds["color_feedback"] == true
            && ev_ds["forecast_noise"] == "antithetic"
            && varr(&ev_ds["report"]["rollout"]).len() == 2
            && ev_ds["report"]["psnr_1step"].is_f64()
    );

    let ev_env = t.ok("world eval --model @run/weights/best.folo --env arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42 --motion-feedback");
    assert!(
        ev_env["source"] == "env"
            && ev_env["motion_feedback"] == true
            && ev_env["forecast_noise"] == "gaussian"
            && ev_env["entity_presence_recall"].is_f64()
    );

    let bench = t.ok("world bench --model @run/weights/best.folo --envs arena --horizon 2 --episodes 1 --denoise-steps 2 --device cpu --seed 42");
    assert!(
        (0.0..=100.0).contains(&vf(&bench["composite_score"]))
            && varr(&bench["report"]["envs"]).len() == 1
            && vf(&bench["step_ms"]) > 0.0
            && vs(&bench["fingerprint"]).len() == 32
    );

    let rlines = t.lines("world rollout --model @run/weights/best.folo --out @rollout_strip.png --env arena --actions up,right,down --denoise-steps 2 --device cpu --seed 1");
    assert!(
        events_of(&rlines, "step").len() == 3 && rlines.last().unwrap()["filmstrip_size"] == json!([96, 64])
    );
    let img = image::open(t.join("rollout_strip.png")).unwrap();
    assert_eq!((img.width(), img.height()), (96, 64));
    assert_match(&t.ok("world rollout --model @run/weights/best.folo --data @arena_ds --split val --episode 0 --steps 2 --denoise-steps 2 --device cpu --color-feedback --forecast-noise zero"), json!({"source": "dataset", "steps": 2, "color_feedback": true, "forecast_noise": "zero"}));

    for (src, dst, dt, fmt) in [
        ("@run/weights/last.folo", "exported-f16.folo", "f16", "folo-f16"),
        ("@exported-f16.folo", "exported-f32.folo", "f32", "folo-f32"),
    ] {
        let exp = t.ok(&format!("world export --model {src} --output @{dst} --dtype {dt}"));
        assert!(exp["format"] == fmt && exp["dtype"] == dt && vu(&exp["bytes"]) > 0 && t.join(dst).is_file());
        assert_match(
            &t.ok(&format!("world inspect @{dst}")),
            json!({"precision": dt, "kind": "weights", "scale": "folo-world-tiny"}),
        );
    }
}

#[test]
fn world_error_paths_and_continuous() {
    let t = Cli::new("cli-world-errors");
    save_tiny_model(&t.join("detect.folo"), &["circle", "square"], Some(64), 0);
    std::fs::create_dir_all(t.join("not_a_world_ds")).unwrap();
    t.errs(&[
        (3, "world_env_not_found", "world synth --env bogus --out @x --episodes 2 --steps 4 --size 32"),
        (3, "world_model_not_found", "world inspect @nope.folo"),
        (3, "world_dataset_not_found", "world stats @no_ds"),
        (1, "invalid_weights", "world inspect @detect.folo"),
        (2, "invalid_config", "world synth --env arena --out @x --episodes 0 --steps 4 --size 32"),
        (4, "not_supported", "world train --data @no_ds --amp --device cpu"),
        (2, "usage", "world eval --model @nope.folo"),
        (1, "unknown_format", "world stats @not_a_world_ds"),
    ]);

    t.ok("world synth --env arena --out @act_ds --episodes 2 --steps 6 --size 32 --policy random --val-fraction 0.0 --seed 1");
    t.ok("world train --data @act_ds --out @act_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu");
    t.errs(&[
        (2, "invalid_action", "world rollout --model @act_run/weights/best.folo --env arena --actions 99 --device cpu"),
        (1, "output_exists", "world train --data @act_ds --out @act_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu"),
        (2, "invalid_config", "world train --data @act_ds --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --reward --device cpu"),
    ]);

    // Unfinished claim marker prevents concurrent synth overwrite.
    let claimed = t.join("claimed_empty");
    let _winner = folo_data::unfinished::claim(&claimed).unwrap();
    let winner_file = claimed.join("world.yaml");
    std::fs::write(&winner_file, "# winner in progress\n").unwrap();
    t.exists("world synth --env arena --out @claimed_empty --episodes 2 --steps 4 --size 32");
    assert!(claimed.join(folo_data::unfinished::MARKER).is_file() && winner_file.is_file());

    // Continuous env workflow + action bounds validation.
    t.ok("world synth --env drive --out @drive_cont_ds --episodes 2 --steps 6 --size 32 --continuous --val-fraction 0.0 --seed 2");
    t.ok("world train --data @drive_cont_ds --out @drive_cont_run --scale tiny --epochs 1 --batch 4 --size 32 --context 2 --no-val --denoise-steps 1 --device cpu");
    assert_eq!(vmap_str(&t.ok("world bench --model @drive_cont_run/weights/best.folo --horizon 1 --episodes 1 --denoise-steps 1 --device cpu")["report"]["envs"], "env"), ["drive"]);
    t.bad("world bench --model @drive_cont_run/weights/best.folo --envs arena --horizon 1 --episodes 1 --denoise-steps 1 --device cpu");
    assert_eq!(t.ok("world rollout --model @drive_cont_run/weights/best.folo --env drive --actions -0.5,0.2 --steps 2 --denoise-steps 1 --device cpu")["steps"], 2);
    t.err(2, "invalid_action", "world rollout --model @drive_cont_run/weights/best.folo --env drive --actions [[2.0,0.0]] --denoise-steps 1 --device cpu");
}
