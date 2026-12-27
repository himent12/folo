//! End-to-end CPU tests for `folo omni diagnose` on box-annotated world and static vision datasets.

use folo_data::ImageFormat;
use folo_data::synthetic::{SyntheticConfig, write_yolo};
use folo_omni::OmniDiagnoseReport;
use serde_json::json;

use crate::common::{Cli, OmniOptions, assert_match, read_json, save_tiny_omni, vu};

#[test]
fn omni_diagnose_runs_on_world_and_vision_datasets_and_writes_json() {
    let t = Cli::omni("cli-omni-diagnose", "arena_omni.folo", "arena");
    t.ok("omni synth --env arena --out @arena_world --episodes 4 --steps 4 --size 32 --val-fraction 0.25 --seed 11");

    let rec = t.ok("omni diagnose --model @arena_omni.folo --dataset @arena_world --split val --out @diag_world.json --device cpu --batch 2 --stal-min-px 16 --iou-alpha 0.0");
    assert_match(&rec, json!({"source": "world", "split": "val", "iou_alpha": 0.0}));
    assert!(vu(&rec["num_images"]) >= 1 && vu(&rec["o2m_assign"]["overall"]["gt_count"]) >= 1);
    assert!(rec["o2o_assign"].is_null());

    let saved_val: serde_json::Value = read_json(&t.join("diag_world.json"));
    assert_eq!(saved_val, rec);
    let saved: OmniDiagnoseReport = serde_json::from_value(saved_val).unwrap();
    assert_eq!((saved.source.as_str(), saved.num_images), ("world", vu(&rec["num_images"])));

    t.ok("omni synth --env arena --out @arena_world_yml --episodes 2 --steps 4 --size 32 --val-fraction 0.5 --seed 12");
    std::fs::rename(t.join("arena_world_yml/world.yaml"), t.join("arena_world_yml/world.yml")).unwrap();
    for ds in ["@arena_world_yml", "@arena_world_yml/world.yml"] {
        let v = t.ok(&format!(
            "omni diagnose --model @arena_omni.folo --dataset {ds} --split val --device cpu --max-images 1"
        ));
        assert_eq!(v["source"], "world");
    }

    t.exists(
        "omni diagnose --model @arena_omni.folo --dataset @arena_world --out @diag_world.json --device cpu",
    );
    t.bads(&[
        "omni diagnose --model @arena_omni.folo --dataset @arena_world --device cpu --nwd-scale 0",
        "omni diagnose --model @arena_omni.folo --dataset @arena_world --device cpu --conf -0.1",
    ]);

    let vis_ds = t.join("yolo_vis");
    write_yolo(
        &SyntheticConfig { images: 4, imgsz: 32, seed: 5, ..Default::default() },
        &vis_ds,
        ImageFormat::Png,
    )
    .unwrap();
    save_tiny_omni(
        &t.join("vis_omni.folo"),
        "pong",
        13,
        OmniOptions { classes: Some(folo_data::open(&vis_ds).unwrap().classes), ..Default::default() },
    );
    let v = t.ok("omni diagnose --model @vis_omni.folo --dataset @yolo_vis --split train --device cpu --max-images 2 --batch 2");
    assert_match(
        &v,
        json!({"source": "vision", "split": "train", "num_images": 2, "tiny": {"num_images": 2}}),
    );
}
