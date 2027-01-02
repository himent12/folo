//! End-to-end CPU CLI integration tests for opt-in `dfl_margin` and sub-stride assignment /
//! classification loss flags on `folo omni train` and `folo omni export --info`.

use folo_nn::io::FoloFile;
use folo_omni::load_omni_weights;
use serde_json::json;

use super::common::{Cli, TINY_JOINT_STEP, assert_match};

#[test]
fn omni_train_sub_stride_flags_inspect_resume_and_bounds() {
    let t = Cli::new("cli-omni-sub-stride");
    t.ok(
        "omni synth --env arena --out @arena_ds --episodes 2 --steps 5 --size 32 --val-fraction 0 --seed 71",
    );

    let r0 =
        t.ok(&format!("omni train --dataset @arena_ds --output @run_m0 {TINY_JOINT_STEP} --no-val --seed 1"));
    assert_match(&r0, json!({"event": "done", "status": "completed", "dfl_margin": 0}));
    let i0 = t.ok("omni export --model @run_m0/weights/best.folo --info");
    assert_match(&i0, json!({"mode": "inspect", "dfl_margin": 0}));
    let raw_m0 = FoloFile::open(t.join("run_m0/weights/best.folo"))
        .unwrap()
        .as_custom_metadata()
        .unwrap()
        .config
        .to_string();
    assert!(!raw_m0.contains("dfl_margin"), "{raw_m0}");

    let rv = t.ok(&format!("omni train --dataset @arena_ds --output @run_vfl_m4 {TINY_JOINT_STEP} --no-val --seed 2 --dfl-margin 4 --stal-min-px 16 --min-box-size 0 --cls-loss vfl --vfl-alpha 0.75 --vfl-gamma 2.0 --box-nwd-weight 0.5 --tal-nwd-weight 0.5 --iou-loss-weight 0.25"));
    assert_match(&rv, json!({"event": "done", "status": "completed", "dfl_margin": 4}));
    let iv = t.ok("omni export --model @run_vfl_m4/weights/best.folo --info");
    assert_match(&iv, json!({"mode": "inspect", "dfl_margin": 4}));
    let (loaded_model, loaded_meta) = load_omni_weights(t.join("run_vfl_m4/weights/best.folo")).unwrap();
    assert_eq!((loaded_meta.model.dfl_margin, loaded_model.detect_head.dfl_margin), (4, 4));

    for cfg in ["--seed 3 --cls-loss qfl --qfl-beta 2.0", "--seed 4 --cls-loss bce --mal-gamma 1.5"] {
        let v = t.ok(&format!("omni train --dataset @arena_ds {TINY_JOINT_STEP} --no-val {cfg}"));
        assert_match(&v, json!({"event":"done","status":"completed","dfl_margin":0}));
    }
    let res = t.sub("omni train --dataset @arena_ds --resume @run_vfl_m4/weights/last.folo --device cpu --steps 1 --no-val");
    assert_match(&res.ok(""), json!({"event":"done","status":"completed","dfl_margin":4}));
    res.err_msg(2, "invalid_config", "--dfl-margin", "--dfl-margin 0");

    t.sub("omni train --dataset @arena_ds --scale tiny-test --device cpu --steps 1 --no-val").bads(&[
        "--dfl-margin 5",
        "--stal-min-px -1",
        "--cls-loss vfl --mal-gamma 1.0",
        "--box-nwd-weight 1.5",
    ]);
}
