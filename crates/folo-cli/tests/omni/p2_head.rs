//! End-to-end CPU integration tests for `folo omni train --p2-head` (joint & vision-only),
//! `--resume` compatibility guards, and `folo omni export --info` `"p2_head"` reporting.

use serde_json::json;

use super::common::{Cli, TINY_JOINT_STEP, assert_match};

#[test]
fn omni_cli_p2_head_train_resume_guard_and_export_info() {
    let t = Cli::new("cli-omni-p2-head");
    t.ok("omni synth --env arena --out @arena_ds --episodes 3 --steps 5 --size 32 --val-fraction 0.34 --seed 41");

    let r0 = t.ok(&format!("omni train --dataset @arena_ds --output @run_off {TINY_JOINT_STEP} --seed 1"));
    assert_match(&r0, json!({"event": "done", "mode": "joint", "p2_head": false}));
    let i0 = t.ok("omni export --model @run_off/weights/best.folo --info");
    assert_match(&i0, json!({"mode": "inspect", "p2_head": false}));
    t.bad("omni train --dataset @arena_ds --output @run_off --resume @run_off/weights/last.folo --p2-head --device cpu --steps 1");

    let r1 = t
        .ok(&format!("omni train --dataset @arena_ds --output @run_on {TINY_JOINT_STEP} --p2-head --seed 2"));
    assert_match(&r1, json!({"event": "done", "mode": "joint", "p2_head": true, "steps_completed": 1}));
    let i1 = t.ok("omni export --model @run_on/weights/best.folo --info");
    assert_match(&i1, json!({"mode": "inspect", "p2_head": true}));

    for (extra, steps) in [("", 2), (" --p2-head", 3)] {
        let v = t.ok(&format!("omni train --dataset @arena_ds --output @run_on --resume @run_on/weights/last.folo --device cpu --steps 1{extra}"));
        assert_match(&v, json!({"event": "done", "p2_head": true, "steps_completed": steps}));
    }

    t.ok("dataset synth @yolo_ds --images 4 --imgsz 32 --val-frac 0.25 --seed 7");
    let rv = t.ok("omni train --dataset @yolo_ds --output @run_vis_p2 --scale tiny-test --mode vision-only --p2-head --device cpu --steps 1 --batch 2 --context 2 --no-ema --seed 3");
    assert_match(&rv, json!({"event": "done", "mode": "vision_only", "p2_head": true, "steps_completed": 1}));
}
