//! HTTP API tests for inference presets (`fast`, `balanced`, `accurate`), checkpoint-aware resolution
//! (`coco_fit` gating), F16 export `folo.coco_fit` propagation, native parity, and `/profile`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::{
    Dataset, FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE, Health, InferencePreset,
    InferenceProfileReport, InferenceTask, PredictResponse, ScoredBox, ValReport,
};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::{Image, ImageFormat};
use folo_nn::Module;
use folo_nn::io::{FloatDType, ModelConfig, ModelFile};
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::preset::{
    COCO_CLASSES, PresetOverrides, metadata_coco_fit, resolve_inference, synthetic_probe_image,
};
use folo_vision::{Detector, FoloModel, Predictor};
use serde_json::{Value, json};

use crate::common::{Http, make_confident, merge, multipart, png_bytes, write_files};

fn save_detector(home: &Path, name: &str, seed: u64, v2: bool, coco_fit: bool) -> PathBuf {
    let classes: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();
    let path = home.join("models").join(format!("{name}.folo"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut rng = Rng::seed(seed);
    if v2 {
        let mut m = FoloV2Model::with_rng(FoloV2Config::new("n", 80).unwrap(), &mut rng).unwrap();
        m.set_classes(classes).unwrap();
        m.set_imgsz(64);
        m.set_coco_fit(coco_fit);
        m.eval();
        m.save(&path).unwrap();
    } else {
        let mut cfg = ModelConfig::new("n", classes.len()).unwrap();
        cfg.bn_momentum = 0.999;
        let mut m = FoloModel::with_rng(cfg, &mut rng).unwrap();
        {
            let _g = no_grad();
            let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(5));
            m.forward(&x).unwrap();
        }
        m.set_classes(classes).unwrap();
        m.set_imgsz(64);
        m.set_coco_fit(coco_fit);
        make_confident(&m);
        m.eval();
        m.save(&path).unwrap();
    }
    path
}

fn native_boxes(weights: &Path, img: &Image, preset: InferencePreset) -> Vec<ScoredBox> {
    let det = Detector::open(weights).unwrap();
    let ov = PresetOverrides { conf: Some(0.01), ..Default::default() };
    let res =
        resolve_inference(&det.checkpoint_profile(), Some(preset), InferenceTask::Predict, &ov).unwrap();
    let pred = Predictor::from_resolved(det, &res).unwrap();
    let boxes = pred.predict(img).unwrap().scored_boxes(pred.classes());
    assert!(!boxes.is_empty(), "{preset:?} finds nothing");
    boxes
}

#[tokio::test]
async fn mock_presets_validation_and_profile_endpoint() {
    let c = Http::mock_app();
    let health: Health = c.get("/api/health").await;
    assert!(health.features.iter().any(|f| f == FEATURE_INFERENCE_PRESETS));
    assert!(health.features.iter().any(|f| f == FEATURE_INFERENCE_PROFILE));

    let img_id = c.ds_imgs("ds_5a1e", "?limit=1").await.images[0].id.clone();
    let img =
        |extra| merge(json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "image_id": img_id }), extra);
    let oeff = c.predict(img(json!({ "model_id": "m_31ab", "preset": "accurate" }))).await.effective.unwrap();
    assert_eq!(
        (oeff.head.as_str(), oeff.checkpoint_profile.as_str(), oeff.fusion.as_str()),
        ("o2o", "o2o", "none")
    );

    let prof: InferenceProfileReport = c
        .post(
            "/api/models/m_31aa/profile",
            json!({ "budget_ms": 0.01, "override_preset": "balanced", "warmup": 1, "repeats": 3 }),
        )
        .await;
    assert_eq!(
        (prof.recommended, prof.selected, prof.overridden, prof.meets_budget),
        (InferencePreset::Fast, InferencePreset::Balanced, true, Some(false))
    );

    let run: folo_api::Run =
        c.post("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 1, "batch": 4 })).await;
    c.err_post("/api/models/m_31aa/profile", json!({}), 409, "run_active").await;
    c.run_stop(&run.id).await;

    c.err_posts(
        "/api/predict",
        &[
            (img(json!({ "preset": "turbo" })), 400, "invalid_body", "preset"),
            (
                img(json!({ "refine_edges": true, "tta": { "scales": [1.0] } })),
                400,
                "invalid_body",
                "refine_edges",
            ),
        ],
    )
    .await;
    c.err_post(
        "/api/val",
        json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "max_det": 3001 }),
        400,
        "invalid_body",
    )
    .await;
    c.err_posts(
        "/api/models/m_31aa/profile",
        &[
            (json!({ "budget_ms": 0.0 }), 400, "invalid_body", "budget_ms"),
            (json!({ "dataset_id": "ds_5a1e" }), 400, "invalid_body", "dataset_id"),
        ],
    )
    .await;
    c.err_post("/api/models/m_missing/profile", json!({}), 404, "model_not_found").await;
}

#[tokio::test]
async fn real_store_presets_coco_tier_native_parity_and_profile() {
    let dir = TestDir::new("real-presets-http");
    let probe_img = synthetic_probe_image(128, 256);
    let probe_png = folo_data::encode(&probe_img, ImageFormat::Png).unwrap();
    let coco_fit_path = save_detector(dir.path(), "coco80_fit", 9, false, true);
    save_detector(dir.path(), "coco80_custom", 11, false, false);
    save_detector(dir.path(), "v2_coco_fit", 13, true, true);

    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu"));
    let c = Http::from_store(store.clone());
    let models = store.list_models().unwrap();
    let id_of = |name: &str| models.iter().find(|m| m.name == name).unwrap().id.clone();
    let (fit_id, custom_id, v2_fit_id) = (id_of("coco80_fit"), id_of("coco80_custom"), id_of("v2_coco_fit"));
    let probe = async |fields: &[(&str, &str)]| {
        let f = ("image", "probe.png", Some("image/png"), probe_png.as_slice());
        c.ok::<PredictResponse>(multipart("/api/predict", fields, &[f])).await
    };

    // Verified COCO resolves `coco_o2m` and matches native `Predictor::from_resolved` box-for-box.
    for (preset, score, edges) in [("balanced", "dfl-rank", false), ("accurate", "dfl-rank", true)] {
        let resp = probe(&[("model_id", &fit_id), ("preset", preset), ("conf", "0.01")]).await;
        let eff = resp.effective.as_ref().unwrap();
        assert_eq!(
            (eff.checkpoint_profile.as_str(), eff.fusion.as_str(), eff.score.as_str(), eff.refine_edges),
            ("coco_o2m", "sebf", score, edges)
        );
        assert_eq!(resp.boxes, native_boxes(&coco_fit_path, &probe_img, preset.parse().unwrap()));
    }
    let ueff =
        probe(&[("model_id", &custom_id), ("preset", "accurate"), ("conf", "0.01")]).await.effective.unwrap();
    assert_eq!(
        (ueff.checkpoint_profile.as_str(), ueff.score.as_str(), ueff.refine_edges),
        ("custom_o2m", "dfl-loop", false)
    );

    // Legacy `iou` skips presets; overrides (`soft_gaussian`, `tta` note, `tile/tta` max_det) work.
    let leff = probe(&[("model_id", &fit_id), ("iou", "0.7")]).await.effective.unwrap();
    assert_eq!((leff.preset, leff.fusion.as_str(), leff.iou), (None, "none", 0.7));
    let sfeff = probe(&[
        ("model_id", &fit_id),
        ("preset", "balanced"),
        ("nms_kind", r#"{"kind":"soft_gaussian","sigma":0.4}"#),
    ])
    .await
    .effective
    .unwrap();
    assert_eq!(
        (sfeff.nms_kind.as_str(), sfeff.nms_sigma, sfeff.fusion.as_str()),
        ("soft_gaussian", Some(0.4), "none")
    );
    let teff =
        probe(&[("model_id", &fit_id), ("preset", "accurate"), ("tta", r#"{"scales":[1.0],"hflip":false}"#)])
            .await
            .effective
            .unwrap();
    assert!(!teff.refine_edges && teff.notes.iter().any(|n| n.contains("refine_edges skipped")));
    let tile_r = probe(&[
        ("model_id", &fit_id),
        ("conf", "0.01"),
        ("max_det", "300"),
        ("tile", r#"{"tile_width":64,"tile_height":64,"max_det":2}"#),
    ])
    .await;
    assert!(tile_r.effective.unwrap().max_det == 2 && tile_r.boxes.len() <= 2);

    // F16 download & export preserve `folo.coco_fit` on verified v1/v2 only.
    for (id, want) in [(&fit_id, Some(true)), (&custom_id, None), (&v2_fit_id, Some(true))] {
        let dl_f =
            ModelFile::from_bytes(c.bytes(&format!("/api/models/{id}/weights?format=f16")).await.1).unwrap();
        let exp_f = ModelFile::open(&c.model_export(id, json!({ "format": "folo-f16" })).await.path).unwrap();
        for f in [&dl_f, &exp_f] {
            assert_eq!(
                (f.metadata().dtype, f.metadata().fused, metadata_coco_fit(f.metadata())),
                (FloatDType::F16, true, want)
            );
        }
    }

    // Real CPU `/profile` + `/val` legacy & Matrix-NMS.
    let coco_ds_dir = dir.join("coco80_ds");
    let yaml = format!(
        "val: images/val\nnames:\n{}",
        COCO_CLASSES.iter().enumerate().map(|(i, n)| format!("  {i}: {n}\n")).collect::<String>()
    );
    write_files(&coco_ds_dir, &[("data.yaml", yaml.as_str()), ("labels/val/v0.txt", "0 0.5 0.5 0.3 0.3\n")]);
    std::fs::create_dir_all(coco_ds_dir.join("images/val")).unwrap();
    std::fs::write(coco_ds_dir.join("images/val/v0.png"), png_bytes(10, 64, 64)).unwrap();
    let ds: Dataset =
        c.post("/api/datasets", json!({ "path": coco_ds_dir, "name": "coco80_val", "format": "yolo" })).await;
    let img_id = c.ds_imgs(&ds.id, "?split=val&limit=1").await.images[0].id.clone();

    let prof: InferenceProfileReport = c
        .post(
            &format!("/api/models/{fit_id}/profile"),
            json!({ "budget_ms": 10000.0, "warmup": 1, "repeats": 2 }),
        )
        .await;
    assert_eq!(
        (prof.device.as_str(), prof.presets.len(), prof.recommended, prof.meets_budget),
        ("cpu", 3, InferencePreset::Accurate, Some(true))
    );
    let tight: InferenceProfileReport = c.post(&format!("/api/models/{custom_id}/profile"), json!({ "budget_ms": 0.001, "override_preset": "accurate", "dataset_id": ds.id, "image_id": img_id, "warmup": 1, "repeats": 2 })).await;
    assert_eq!(
        (tight.selected, tight.overridden, tight.meets_budget, tight.probe_source.as_str()),
        (InferencePreset::Accurate, true, Some(false), "image")
    );

    let raw: Value = c
        .post(
            "/api/val",
            json!({ "model_id": fit_id, "dataset_id": ds.id, "split": "val", "conf": 0.001, "iou": 0.7 }),
        )
        .await;
    let eff = serde_json::from_value::<ValReport>(raw).unwrap().effective.unwrap();
    assert_eq!((eff.preset, eff.fusion.as_str(), eff.iou), (None, "none", 0.7));
    assert_eq!(
        c.val_report(
            json!({ "model_id": custom_id, "dataset_id": ds.id, "split": "val", "nms_kind": "matrix_linear" })
        )
        .await
        .effective
        .unwrap()
        .nms_kind,
        "matrix_linear"
    );
    store.shutdown();
}
