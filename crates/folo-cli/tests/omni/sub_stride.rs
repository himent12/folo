//! End-to-end CPU CLI integration tests for opt-in `dfl_margin` and sub-stride assignment /
//! classification loss flags on `folo omni train` and `folo omni export --info`.

use folo_nn::io::FoloFile;
use folo_omni::load_omni_weights;
use folo_test_support::TestDir;
use serde_json::json;

use super::common::{assert_describe_has, assert_match, cmd_err, cmd_ok, s};

#[test]
fn describe_omni_train_exposes_sub_stride_flags() {
    let _ = assert_describe_has(
        &["omni", "train"],
        "args",
        &[
            "dfl_margin",
            "stal_min_px",
            "min_box_size",
            "cls_loss",
            "mal_gamma",
            "vfl_alpha",
            "vfl_gamma",
            "qfl_beta",
            "box_nwd_weight",
            "tal_nwd_weight",
            "iou_loss_weight",
        ],
    );
}

#[test]
fn omni_train_sub_stride_flags_inspect_resume_and_bounds() {
    let dir = TestDir::new("cli-omni-sub-stride");
    let ds = dir.join("arena_ds");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&ds)],
        "--episodes 2 --steps 5 --size 32 --val-fraction 0 --seed 71",
    );

    // 1. Default run (`dfl_margin = 0`) emits `dfl_margin: 0` in done + inspect, and omits key in `.folo`.
    let out_m0 = dir.join("run_m0");
    let done_m0 = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&out_m0)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --no-val --seed 1",
    );
    assert_match(&done_m0, json!({"event": "done", "status": "completed", "dfl_margin": 0}));
    let info_m0 = cmd_ok(&["omni", "export", "--model", s(&out_m0.join("weights/best.folo"))], "--info");
    assert_match(&info_m0, json!({"mode": "inspect", "dfl_margin": 0}));
    let raw_m0 = FoloFile::open(out_m0.join("weights/best.folo"))
        .unwrap()
        .as_custom_metadata()
        .unwrap()
        .config
        .to_string();
    assert!(!raw_m0.contains("dfl_margin"), "default dfl_margin=0 must omit field in .folo config: {raw_m0}");

    // 2. Opt-in `--dfl-margin 4` + STAL + VFL + NWD + IoU weight overrides.
    let out_vfl = dir.join("run_vfl_m4");
    let done_vfl = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--output", s(&out_vfl)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --no-val --seed 2 --dfl-margin 4 --stal-min-px 16 --min-box-size 0 --cls-loss vfl --vfl-alpha 0.75 --vfl-gamma 2.0 --box-nwd-weight 0.5 --tal-nwd-weight 0.5 --iou-loss-weight 0.25",
    );
    assert_match(&done_vfl, json!({"event": "done", "status": "completed", "dfl_margin": 4}));
    let best_vfl = out_vfl.join("weights/best.folo");
    let last_vfl = out_vfl.join("weights/last.folo");
    let info_vfl = cmd_ok(&["omni", "export", "--model", s(&best_vfl)], "--info");
    assert_match(&info_vfl, json!({"mode": "inspect", "dfl_margin": 4}));
    let (loaded_model, loaded_meta) = load_omni_weights(&best_vfl).unwrap();
    assert_eq!(loaded_meta.model.dfl_margin, 4);
    assert_eq!(loaded_model.detect_head.dfl_margin, 4);

    // 3. `--cls-loss qfl` and `--cls-loss bce --mal-gamma 1.5` smoke cleanly.
    let done_qfl = cmd_ok(
        &["omni", "train", "--dataset", s(&ds)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --no-val --seed 3 --cls-loss qfl --qfl-beta 2.0",
    );
    assert_match(&done_qfl, json!({"event": "done", "status": "completed", "dfl_margin": 0}));
    let done_mal = cmd_ok(
        &["omni", "train", "--dataset", s(&ds)],
        "--scale tiny-test --mode joint --device cpu --steps 1 --batch 2 --context 2 --no-ema --no-val --seed 4 --cls-loss bce --mal-gamma 1.5",
    );
    assert_match(&done_mal, json!({"event": "done", "status": "completed", "dfl_margin": 0}));

    // 4. Resume preserves `dfl_margin=4` when omitted or matching, and rejects changing `--dfl-margin`.
    let res_ok = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--resume", s(&last_vfl)],
        "--device cpu --steps 1 --no-val",
    );
    assert_match(&res_ok, json!({"event": "done", "status": "completed", "dfl_margin": 4}));
    let res_same = cmd_ok(
        &["omni", "train", "--dataset", s(&ds), "--resume", s(&last_vfl)],
        "--device cpu --steps 1 --no-val --dfl-margin 4",
    );
    assert_match(&res_same, json!({"event": "done", "status": "completed", "dfl_margin": 4}));
    for bad_margin in ["0", "2"] {
        let err = cmd_err(
            &["omni", "train", "--dataset", s(&ds), "--resume", s(&last_vfl)],
            &format!("--device cpu --steps 1 --no-val --dfl-margin {bad_margin}"),
            2,
            "invalid_config",
        );
        assert!(err["message"].as_str().unwrap().contains("--dfl-margin"), "{err}");
    }

    // 5. Invalid bounds and incompatible flag combinations fail upfront with exit 2 (`invalid_config`).
    for bad_flags in [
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
        cmd_err(
            &["omni", "train", "--dataset", s(&ds)],
            &format!("--scale tiny-test --device cpu --steps 1 --no-val {bad_flags}"),
            2,
            "invalid_config",
        );
    }
}
