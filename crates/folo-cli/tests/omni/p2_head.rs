//! End-to-end CPU integration tests for `folo omni train --p2-head` (joint & vision-only),
//! `--resume` compatibility guards, and `folo omni export --info` `"p2_head"` reporting.

use folo_test_support::TestDir;
use serde_json::json;

use super::common::{assert_match, cmd_err, cmd_json, cmd_ok, s, synth_cli};

#[test]
fn omni_cli_p2_head_train_resume_guard_and_export_info() {
    let dir = TestDir::new("cli-omni-p2-head");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 3 --steps 5 --size 32 --val-fraction 0.34 --seed 41",
    );

    // 1. Default (`--p2-head` omitted) emits `"p2_head": false` in train `done` and `export --info`.
    let run_off = dir.join("run_off");
    let done_off = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_off)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 1",
    );
    assert_match(&done_off, json!({"event": "done", "mode": "joint", "p2_head": false}));
    let ckpt_off = run_off.join("weights/last.folo");
    let best_off = run_off.join("weights/best.folo");
    let info_off = cmd_ok(&["omni", "export", "--model", s(&best_off), "--info"], "");
    assert_match(&info_off, json!({"mode": "inspect", "p2_head": false}));

    // Resume guard: adding `--p2-head` onto a `p2_head = false` checkpoint fails with exit 2.
    cmd_err(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_off), "--resume", s(&ckpt_off)],
        "--p2-head --device cpu --steps 1",
        2,
        "invalid_config",
    );

    // 2. Fresh joint run with `--p2-head` emits `"p2_head": true` in train `done` and `export --info`.
    let run_on = dir.join("run_on");
    let (code, lines, stderr) = cmd_json(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_on)],
        "--scale tiny-test --mode joint --p2-head --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 2",
    );
    assert_eq!(code, 0, "{stderr}");
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "mode": "joint", "p2_head": true, "steps_completed": 1}),
    );
    let ckpt_on = run_on.join("weights/last.folo");
    let best_on = run_on.join("weights/best.folo");
    let info_on = cmd_ok(&["omni", "export", "--model", s(&best_on), "--info"], "");
    assert_match(&info_on, json!({"mode": "inspect", "p2_head": true}));

    // Resuming a `p2_head = true` checkpoint succeeds both without and with `--p2-head`.
    let res1 = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_on), "--resume", s(&ckpt_on)],
        "--device cpu --steps 1",
    );
    assert_match(&res1, json!({"event": "done", "p2_head": true, "steps_completed": 2}));
    let res2 = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&run_on), "--resume", s(&ckpt_on)],
        "--p2-head --device cpu --steps 1",
    );
    assert_match(&res2, json!({"event": "done", "p2_head": true, "steps_completed": 3}));

    // 3. Vision-only mode with `--p2-head` on tiny YOLO dataset.
    let yolo_ds = dir.join("yolo_ds");
    synth_cli(&yolo_ds, 4, 32, "--val-frac 0.25 --seed 7");
    let vis = cmd_ok(
        &["omni", "train", "--dataset", s(&yolo_ds), "--output", s(&dir.join("run_vis_p2"))],
        "--scale tiny-test --mode vision-only --p2-head --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 3",
    );
    assert_match(
        &vis,
        json!({"event": "done", "mode": "vision_only", "p2_head": true, "steps_completed": 1}),
    );
}
