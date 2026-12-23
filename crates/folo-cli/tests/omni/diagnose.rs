//! End-to-end CPU tests for `folo omni diagnose` on box-annotated world and static vision datasets.

use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_omni::OmniDiagnoseReport;
use folo_test_support::TestDir;

use crate::common::{cmd_err, cmd_ok, s, save_tiny_omni};
use crate::tiny_omni;

#[test]
fn omni_diagnose_runs_on_world_and_vision_datasets_and_writes_json() {
    let dir = TestDir::new("cli-omni-diagnose");

    // 1. Box-annotated world dataset (`arena`, 32x32).
    let world_ds = dir.join("arena_world");
    let model = dir.join("arena_omni.folo");
    cmd_ok(
        &["omni", "synth", "--env", "arena", "--out", s(&world_ds)],
        "--episodes 4 --steps 4 --size 32 --val-fraction 0.25 --seed 11",
    );
    tiny_omni(&model, "arena", 2);

    let out_json = dir.join("diag_world.json");
    let rec = cmd_ok(
        &[
            "omni",
            "diagnose",
            "--model",
            s(&model),
            "--dataset",
            s(&world_ds),
            "--split",
            "val",
            "--out",
            s(&out_json),
        ],
        "--device cpu --batch 2 --stal-min-px 16 --iou-alpha 0.0",
    );
    assert_eq!(rec["source"], "world");
    assert_eq!(rec["split"], "val");
    assert_eq!(rec["iou_alpha"], 0.0);
    assert!(rec["num_images"].as_u64().unwrap() >= 1);
    assert!(rec["o2m_assign"]["overall"]["gt_count"].as_u64().unwrap() >= 1);
    assert!(rec["o2o_assign"].is_null(), "default tiny_omni has o2o_head=false");

    let saved: OmniDiagnoseReport =
        serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(saved.source, "world");
    assert_eq!(saved.num_images, rec["num_images"].as_u64().unwrap());

    // Refuses to overwrite an existing `--out` path.
    cmd_err(
        &["omni", "diagnose", "--model", s(&model), "--dataset", s(&world_ds), "--out", s(&out_json)],
        "--device cpu",
        1,
        "output_exists",
    );
    // Rejects invalid numeric bounds cleanly.
    cmd_err(
        &["omni", "diagnose", "--model", s(&model), "--dataset", s(&world_ds)],
        "--device cpu --nwd-scale 0",
        2,
        "invalid_config",
    );

    // 2. Static YOLO vision dataset (6 classes matching SyntheticConfig::default(), 32x32).
    let vis_ds = dir.join("yolo_vis");
    let syn_cfg = SyntheticConfig { images: 4, imgsz: 32, seed: 5, ..Default::default() };
    write_yolo(&syn_cfg, &vis_ds, ImageFormat::Png).unwrap();
    let vis_classes = folo_data::open(&vis_ds).unwrap().classes;
    let vis_model = dir.join("vis_omni.folo");
    let _ = save_tiny_omni(&vis_model, "pong", 2, false, true, false, Some(vis_classes), 13);
    let vrec = cmd_ok(
        &["omni", "diagnose", "--model", s(&vis_model), "--dataset", s(&vis_ds), "--split", "train"],
        "--device cpu --max-images 2 --batch 2",
    );
    assert_eq!(vrec["source"], "vision");
    assert_eq!(vrec["split"], "train");
    assert_eq!(vrec["num_images"], 2);
    assert_eq!(vrec["tiny"]["num_images"], 2);
}
