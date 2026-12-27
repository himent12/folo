//! End-to-end CPU CLI integration tests for opt-in `dfl_margin` and sub-stride assignment /
//! classification loss flags on `folo omni train` and `folo omni export --info`.

use folo_nn::io::FoloFile;
use folo_omni::load_omni_weights;
use serde_json::json;

use super::common::{Cli, TINY_JOINT_STEP, assert_describe_words, assert_match};

#[test]
fn describe_omni_train_exposes_sub_stride_flags() {
    assert_describe_words(
        &["omni", "train"],
        "args",
        "dfl_margin stal_min_px min_box_size cls_loss mal_gamma vfl_alpha vfl_gamma qfl_beta box_nwd_weight tal_nwd_weight iou_loss_weight",
    );
}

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
    for extra in ["", " --dfl-margin 4"] {
        let v = t.ok(&format!("omni train --dataset @arena_ds --resume @run_vfl_m4/weights/last.folo --device cpu --steps 1 --no-val{extra}"));
        assert_match(&v, json!({"event":"done","status":"completed","dfl_margin":4}));
    }
    t.bad_msgs(&[
        ("--dfl-margin", "omni train --dataset @arena_ds --resume @run_vfl_m4/weights/last.folo --device cpu --steps 1 --no-val --dfl-margin 0"),
        ("--dfl-margin", "omni train --dataset @arena_ds --resume @run_vfl_m4/weights/last.folo --device cpu --steps 1 --no-val --dfl-margin 2"),
    ]);

    for bad in [
        "--dfl-margin 5",
        "--stal-min-px -1",
        "--min-box-size -0.5",
        "--cls-loss vfl --mal-gamma 1.0",
        "--cls-loss qfl --mal-gamma 0.5",
        "--mal-gamma 5.5",
        "--mal-gamma -0.1",
        "--vfl-alpha 0",
        "--vfl-gamma -1",
        "--qfl-beta 0.5",
        "--qfl-beta -1",
        "--box-nwd-weight 1.5",
        "--tal-nwd-weight -0.1",
        "--iou-loss-weight -0.25",
    ] {
        t.bad(&format!(
            "omni train --dataset @arena_ds --scale tiny-test --device cpu --steps 1 --no-val {bad}"
        ));
    }
}
