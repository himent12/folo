//! HTTP API tests for inference presets (`fast`, `balanced`, `accurate`), backward compatibility,
//! checkpoint-aware resolution (`coco_fit` gating), `nms_sigma`, F16 export `folo.coco_fit` propagation,
//! native `Predictor::from_resolved` parity, and `POST /api/models/{id}/profile`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::{
    Dataset, ExportResult, FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE, Health, InferencePreset,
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

use crate::common::{Http, make_confident, merge, multipart, png_bytes, write_shapes};

/// Saves a detector for images of 64 px. The boxes of a v1 model depend on the image: the signal of a new model fades out
/// before its head, so here batch norm gets the statistics of one batch.
fn save_detector(home: &Path, name: &str, classes: &[&str], seed: u64, v2: bool, coco_fit: bool) -> PathBuf {
    let classes: Vec<String> = classes.iter().map(|s| (*s).to_string()).collect();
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
            let _guard = no_grad();
            m.forward(&Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(5))).unwrap();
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

fn save_coco_model(home: &Path, name: &str, seed: u64, v2: bool, coco_fit: bool) -> PathBuf {
    save_detector(home, name, &COCO_CLASSES, seed, v2, coco_fit)
}

/// The boxes of the Rust API at a confidence of 0.01. Checks first that a wrong image or shape gives others, because a
/// comparison with them would otherwise pass on anything.
fn native_boxes(weights: &Path, img: &Image, preset: InferencePreset) -> Vec<ScoredBox> {
    let predictor = |rect| {
        let det = Detector::open(weights).unwrap();
        let ov = PresetOverrides { conf: Some(0.01), rect, ..Default::default() };
        let resolved =
            resolve_inference(&det.checkpoint_profile(), Some(preset), InferenceTask::Predict, &ov).unwrap();
        Predictor::from_resolved(det, &resolved).unwrap()
    };
    let find = |p: &Predictor, img: &Image| p.predict(img).unwrap().scored_boxes(p.classes());
    let changed = |change: fn(&mut [u8; 3])| {
        let mut img = img.clone();
        img.data.as_chunks_mut::<3>().0.iter_mut().for_each(change);
        img
    };
    let (default, square) = (predictor(None), predictor(Some(false)));
    let want = find(&default, img);
    assert!(!want.is_empty(), "{preset:?} finds nothing");
    for (what, other) in [
        ("the negative", find(&default, &changed(|px| *px = px.map(|v| !v)))),
        ("red and blue swapped", find(&default, &changed(|px| px.swap(0, 2)))),
        ("a square canvas", find(&square, img)),
    ] {
        assert_ne!(other, want, "{preset:?} gives the same boxes for {what}");
    }
    want
}

#[track_caller]
fn assert_capped(view: &str, response: PredictResponse) {
    assert_eq!(response.effective.as_ref().expect(view).max_det, 2, "{view}");
    assert!(response.boxes.len() <= 2, "{view} returned {} boxes", response.boxes.len());
}

#[tokio::test]
async fn mock_presets_compatibility_and_profile_endpoint() {
    let c = Http::mock_app();
    let health: Health = c.get("/api/health").await;
    assert!(health.features.iter().any(|f| f == FEATURE_INFERENCE_PRESETS));
    assert!(health.features.iter().any(|f| f == FEATURE_INFERENCE_PROFILE));

    let img_id = c.ds_imgs("ds_5a1e", "?limit=1").await.images[0].id.clone();

    let val = |extra| merge(json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e" }), extra);
    let image = |extra| val(merge(json!({ "image_id": img_id }), extra));
    let predict = async |extra| c.post::<PredictResponse>("/api/predict", image(extra)).await;

    // Omitted preset + no postproc override defaults to `balanced`.
    let eff = predict(json!({})).await.effective.expect("effective settings");
    assert_eq!(
        (
            eff.preset,
            eff.task,
            eff.rect,
            eff.fusion.as_str(),
            eff.score.as_str(),
            eff.refine_edges,
            eff.nms_sigma
        ),
        (Some(InferencePreset::Balanced), InferenceTask::Predict, true, "sebf", "none", false, None)
    );

    // Omitted preset + explicit legacy `iou: 1.0` preserves raw legacy mode (`preset: null`, `fusion: none`).
    let leff = predict(json!({ "conf": 0.001, "iou": 1.0 })).await.effective.expect("effective settings");
    assert_eq!(
        (leff.preset, leff.iou, leff.fusion.as_str(), leff.score.as_str(), leff.refine_edges),
        (None, 1.0, "none", "none", false)
    );

    // Explicit `preset` + `iou` resolves the preset and overrides `iou` on top of it.
    let peff =
        predict(json!({ "preset": "balanced", "iou": 0.65 })).await.effective.expect("effective settings");
    assert_eq!(
        (peff.preset, peff.fusion.as_str(), peff.iou),
        (Some(InferencePreset::Balanced), "sebf", 0.65)
    );
    assert!(peff.overrides.iter().any(|o| o == "iou"));

    // Tagged Gaussian Soft-NMS reports `nms_sigma` in `effective`.
    let seff =
        predict(json!({ "preset": "balanced", "nms_kind": { "kind": "soft_gaussian", "sigma": 0.4 } }))
            .await
            .effective
            .expect("effective settings");
    assert_eq!(
        (seff.nms_kind.as_str(), seff.nms_sigma, seff.fusion.as_str()),
        ("soft_gaussian", Some(0.4), "none")
    );

    // `o2o` mock model (`m_31ab`) uses NMS-free top-k regardless of preset.
    let oeff = predict(json!({ "model_id": "m_31ab", "preset": "accurate" })).await.effective.unwrap();
    assert_eq!(
        (oeff.preset, oeff.head.as_str(), oeff.checkpoint_profile.as_str(), oeff.fusion.as_str()),
        (Some(InferencePreset::Accurate), "o2o", "o2o", "none")
    );

    // `POST /api/val`: default `balanced` keeps val conf (0.001) and square canvas (`rect: false`).
    let veff = c.post::<ValReport>("/api/val", val(json!({}))).await.effective.unwrap();
    assert_eq!(
        (veff.preset, veff.task, veff.rect, veff.multi_label, veff.conf),
        (Some(InferencePreset::Balanced), InferenceTask::Val, false, true, 0.001)
    );

    // Explicit `preset: "accurate"` + `rect: true` override on `/api/val`.
    let accurate = val(json!({ "preset": "accurate", "rect": true }));
    let vaeff = c.post::<ValReport>("/api/val", accurate).await.effective.unwrap();
    assert_eq!(
        (vaeff.preset, vaeff.rect, vaeff.score.as_str(), vaeff.iou),
        (Some(InferencePreset::Accurate), true, "dfl-loop", 0.78)
    );

    // Tile / TTA `max_det` caps BOTH returned boxes and `effective.max_det`.
    for (mode, options) in [
        ("tile", json!({ "tile_width": 640, "tile_height": 640, "max_det": 2 })),
        ("tta", json!({ "scales": [1.0], "hflip": false, "max_det": 2 })),
    ] {
        let response = predict(json!({ "max_det": 300, "conf": 0.0, (mode): options })).await;
        assert_capped(mode, response);
    }

    // `POST /api/models/{id}/profile` with budget, override, and dataset probe image.
    let prof: InferenceProfileReport = c
        .post(
            "/api/models/m_31aa/profile",
            json!({ "budget_ms": 0.01, "override_preset": "balanced", "warmup": 1, "repeats": 3 }),
        )
        .await;
    assert_eq!(
        (prof.model_id.as_deref(), prof.presets.len(), prof.recommended, prof.selected, prof.overridden),
        (Some("m_31aa"), 3, InferencePreset::Fast, InferencePreset::Balanced, true)
    );
    assert_eq!(prof.meets_budget, Some(false));

    let prof_ok: InferenceProfileReport = c
        .post(
            "/api/models/m_31aa/profile",
            json!({
                "budget_ms": 500.0, "dataset_id": "ds_5a1e", "image_id": img_id,
                "task": "val", "warmup": 1, "repeats": 3
            }),
        )
        .await;
    assert_eq!(
        (prof_ok.recommended, prof_ok.meets_budget, prof_ok.probe_source.as_str(), prof_ok.task),
        (InferencePreset::Accurate, Some(true), "image", InferenceTask::Val)
    );

    // MockStore enforces `409 run_active` on `/api/models/{id}/profile` while a user run is active.
    let run: folo_api::Run =
        c.post("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 1, "batch": 4 })).await;
    c.err_post("/api/models/m_31aa/profile", json!({}), 409, "run_active").await;
    let _: folo_api::Run = c.post(&format!("/api/runs/{}/stop", run.id), json!({})).await;

    // Validation & unsupported combinations.
    let turbo = image(json!({ "preset": "turbo" }));
    let refine_tta = image(json!({ "refine_edges": true, "tta": { "scales": [1.0] } }));
    c.err_posts(
        "/api/predict",
        &[(turbo, 400, "invalid_body", "preset"), (refine_tta, 400, "invalid_body", "refine_edges")],
    )
    .await;
    c.err_post("/api/val", val(json!({ "max_det": 3001 })), 400, "invalid_body").await;
    c.err_posts(
        "/api/models/m_31aa/profile",
        &[
            (json!({ "budget_ms": -1.0 }), 400, "invalid_body", "budget_ms"),
            (json!({ "budget_ms": 0.0 }), 400, "invalid_body", "budget_ms"),
            (json!({ "override_preset": "turbo" }), 400, "invalid_body", "override_preset"),
            (json!({ "dataset_id": "ds_5a1e" }), 400, "invalid_body", "dataset_id"),
            (json!({ "repeats": 0 }), 400, "invalid_body", "repeats"),
            (json!({ "repeats": 101 }), 400, "invalid_body", "repeats"),
            (json!({ "warmup": 21 }), 400, "invalid_body", "warmup"),
            (json!({ "imgsz": 4096 }), 400, "invalid_body", "imgsz"),
            (json!({ "imgsz": 2048, "warmup": 10, "repeats": 40 }), 400, "invalid_body", "repeats"),
            (json!({ "max_det": 0 }), 400, "invalid_body", "max_det"),
            (json!({ "max_det": 3001 }), 400, "invalid_body", "max_det"),
        ],
    )
    .await;
    c.err_post("/api/models/m_missing/profile", json!({}), 404, "model_not_found").await;
}

#[tokio::test]
async fn real_store_presets_coco_tier_native_parity_and_profile() {
    let dir = TestDir::new("real-presets-http");
    let ds_dir = dir.join("shapes_ds");
    write_shapes(&ds_dir, 6, 17);
    // The image of every prediction here, also of those from the dataset. Its canvas is 32x64, or 64x64 when it is square.
    let probe_img = synthetic_probe_image(128, 256);
    let probe_png = folo_data::encode(&probe_img, ImageFormat::Png).unwrap();
    for entry in std::fs::read_dir(ds_dir.join("images/val")).unwrap() {
        std::fs::write(entry.unwrap().path(), &probe_png).unwrap();
    }
    let custom_path = save_detector(dir.path(), "custom", &["circle", "square", "triangle"], 7, false, false);
    let coco_fit_path = save_coco_model(dir.path(), "coco80_fit", 9, false, true);
    let _coco_unmarked_path = save_coco_model(dir.path(), "coco80_custom", 11, false, false);
    let _v2_fit_path = save_coco_model(dir.path(), "v2_coco_fit", 13, true, true);
    let _v2_unmarked_path = save_coco_model(dir.path(), "v2_coco_custom", 15, true, false);

    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu"));
    let c = Http::from_store(store.clone());
    let ds: Dataset =
        c.post("/api/datasets", json!({ "path": ds_dir, "name": "shapes", "format": "yolo" })).await;
    let models = store.list_models().unwrap();
    let id_of = |name: &str| models.iter().find(|m| m.name == name).unwrap().id.clone();
    let custom_id = id_of("custom");
    let coco_fit_id = id_of("coco80_fit");
    let coco_unmarked_id = id_of("coco80_custom");
    let v2_fit_id = id_of("v2_coco_fit");
    let v2_unmarked_id = id_of("v2_coco_custom");
    let img_id = c.ds_imgs(&ds.id, "?split=val&limit=1").await.images[0].id.clone();

    // 1. Verified COCO (`folo.coco_fit = "true"`) resolves `coco_o2m` across fast/balanced/accurate
    //    and matches native `Predictor::from_resolved` box-for-box.
    let probe = async |fields: &[(&str, &str)]| {
        let file = ("image", "probe.png", Some("image/png"), probe_png.as_slice());
        c.ok::<PredictResponse>(multipart("/api/predict", fields, &[file])).await
    };
    for (preset, want_fusion, want_score, want_iou, want_edges) in [
        ("fast", "none", "none", 0.70f32, false),
        ("balanced", "sebf", "dfl-rank", 0.78f32, false),
        ("accurate", "sebf", "dfl-rank", 0.78f32, true),
    ] {
        let resp = probe(&[("model_id", &coco_fit_id), ("preset", preset), ("conf", "0.01")]).await;
        let eff = resp.effective.as_ref().unwrap();
        assert_eq!(
            (
                eff.checkpoint_profile.as_str(),
                eff.fusion.as_str(),
                eff.score.as_str(),
                eff.iou,
                eff.refine_edges,
                eff.nms_sigma,
            ),
            ("coco_o2m", want_fusion, want_score, want_iou, want_edges, None),
            "coco preset {preset}"
        );

        let native = native_boxes(&coco_fit_path, &probe_img, preset.parse().unwrap());
        assert_eq!(resp.boxes, native, "native parity for coco {preset}");
    }

    // 2. Unmarked 80-class custom checkpoint MUST stay on `custom_o2m` (never inherit COCO fits).
    let ueff = probe(&[("model_id", &coco_unmarked_id), ("preset", "accurate"), ("conf", "0.01")])
        .await
        .effective
        .unwrap();
    assert_eq!(
        (ueff.checkpoint_profile.as_str(), ueff.fusion.as_str(), ueff.score.as_str(), ueff.refine_edges),
        ("custom_o2m", "sebf", "dfl-loop", false)
    );

    // 3. Held-out before/after compatibility regression:
    //    - Omitted `preset` + explicit `iou = 0.7` yields IDENTICAL raw legacy post-processing on BOTH
    //      verified COCO (`coco_fit = true`) and unmarked custom models.
    //    - Omitting BOTH `preset` and `iou` resolves `Balanced` (`dfl-rank` on COCO, `sebf + none` on custom).
    //    - Explicit `preset = "balanced"` + `iou = 0.65` resolves the preset and overrides `iou`.
    for (label, model_id) in [("coco_fit", &coco_fit_id), ("coco_unmarked", &coco_unmarked_id)] {
        let leff = probe(&[("model_id", model_id), ("iou", "0.7")]).await.effective.unwrap();
        assert_eq!(
            (leff.preset, leff.fusion.as_str(), leff.score.as_str(), leff.refine_edges, leff.iou),
            (None, "none", "none", false, 0.7),
            "legacy explicit iou=0.7 on {label}"
        );
    }
    for (model, score, iou) in [(&coco_fit_id, "dfl-rank", 0.78), (&coco_unmarked_id, "none", 0.70)] {
        let eff = probe(&[("model_id", model)]).await.effective.unwrap();
        assert_eq!(
            (eff.preset, eff.fusion.as_str(), eff.score.as_str(), eff.iou),
            (Some(InferencePreset::Balanced), "sebf", score, iou),
            "default prediction for {model}"
        );
    }
    let pieff = probe(&[("model_id", &coco_fit_id), ("preset", "balanced"), ("iou", "0.65")])
        .await
        .effective
        .unwrap();
    assert_eq!(
        (pieff.preset, pieff.fusion.as_str(), pieff.score.as_str(), pieff.iou),
        (Some(InferencePreset::Balanced), "sebf", "dfl-rank", 0.65)
    );
    assert!(pieff.overrides.iter().any(|o| o == "iou"));

    // 4. `nms_sigma` propagation on multipart Gaussian Soft-NMS.
    let sfeff = probe(&[
        ("model_id", &coco_fit_id),
        ("preset", "balanced"),
        ("nms_kind", r#"{"kind":"soft_gaussian","sigma":0.4}"#),
    ])
    .await
    .effective
    .unwrap();
    assert_eq!(
        (sfeff.nms_kind.as_str(), sfeff.nms_sigma, sfeff.fusion.as_str(), sfeff.score.as_str()),
        ("soft_gaussian", Some(0.4), "none", "none")
    );

    // 5. Accurate + TTA on COCO gracefully skips `refine_edges` with a note, and tile `max_det`
    //    caps both returned boxes and `effective.max_det`.
    let tta_resp = probe(&[
        ("model_id", &coco_fit_id),
        ("preset", "accurate"),
        ("tta", r#"{"scales":[1.0],"hflip":false}"#),
    ])
    .await;
    let teff = tta_resp.effective.as_ref().unwrap();
    assert!(!teff.refine_edges && teff.notes.iter().any(|n| n.contains("refine_edges skipped")));

    for view in [
        ("tile", r#"{"tile_width":64,"tile_height":64,"max_det":2}"#),
        ("tta", r#"{"scales":[1.0],"hflip":false,"max_det":2}"#),
    ] {
        let response = probe(&[("model_id", &coco_fit_id), ("conf", "0.01"), ("max_det", "300"), view]).await;
        assert_capped(view.0, response);
    }

    // 6. `GET /api/models/{id}/weights?format=f16` and `POST /api/models/{id}/export` (`folo-f16`)
    //    preserve `folo.coco_fit = "true"` for verified COCO checkpoints (v1 & v2) and NEVER grant it
    //    to unmarked custom 80-class checkpoints (v1 & v2).
    let mut downloaded_v1_fit_bytes = Vec::new();
    for (tag, id, expect_fit) in [
        ("v1_fit", &coco_fit_id, Some(true)),
        ("v1_custom80", &coco_unmarked_id, None),
        ("v2_fit", &v2_fit_id, Some(true)),
        ("v2_custom80", &v2_unmarked_id, None),
    ] {
        let (_, dl_bytes) = c.bytes(&format!("/api/models/{id}/weights?format=f16")).await;
        let dl_file = ModelFile::from_bytes(dl_bytes.clone()).unwrap();
        assert_eq!(dl_file.metadata().dtype, FloatDType::F16, "{tag} weights f16 dtype");
        assert!(dl_file.metadata().fused, "{tag} weights f16 fused");
        assert_eq!(metadata_coco_fit(dl_file.metadata()), expect_fit, "{tag} weights f16 coco_fit");
        if tag == "v1_fit" {
            downloaded_v1_fit_bytes = dl_bytes;
        }

        let exported: ExportResult =
            c.post(&format!("/api/models/{id}/export"), json!({ "format": "folo-f16" })).await;
        let exp_file = ModelFile::open(&exported.path).unwrap();
        assert_eq!(exp_file.metadata().dtype, FloatDType::F16, "{tag} export f16 dtype");
        assert!(exp_file.metadata().fused, "{tag} export f16 fused");
        assert_eq!(metadata_coco_fit(exp_file.metadata()), expect_fit, "{tag} export f16 coco_fit");
    }

    // Re-loading the downloaded F16 weights of a verified COCO model resolves `coco_o2m`.
    let dl_model_path = dir.path().join("models/coco80_fit_dl_f16.folo");
    std::fs::write(&dl_model_path, &downloaded_v1_fit_bytes).unwrap();
    let dl_id = store.list_models().unwrap().into_iter().find(|m| m.name == "coco80_fit_dl_f16").unwrap().id;
    let dleff = probe(&[("model_id", &dl_id), ("preset", "accurate")]).await.effective.unwrap();
    assert_eq!(
        (dleff.checkpoint_profile.as_str(), dleff.score.as_str(), dleff.refine_edges),
        ("coco_o2m", "dfl-rank", true)
    );

    // 7. 3-class custom checkpoint: `accurate` uses analytical `dfl-loop` and matches native `Predictor::from_resolved`.
    let custom_acc: PredictResponse = c
        .post(
            "/api/predict",
            json!({
                "model_id": custom_id, "dataset_id": ds.id, "image_id": img_id,
                "preset": "accurate", "conf": 0.01
            }),
        )
        .await;
    let ceff = custom_acc.effective.as_ref().unwrap();
    assert_eq!(
        (ceff.checkpoint_profile.as_str(), ceff.fusion.as_str(), ceff.score.as_str(), ceff.refine_edges),
        ("custom_o2m", "sebf", "dfl-loop", false)
    );
    let img_bytes = store.image(&ds.id, &img_id, None).unwrap().bytes;
    let decoded = folo_data::decode(&img_bytes).unwrap();
    assert_eq!(custom_acc.boxes, native_boxes(&custom_path, &decoded, InferencePreset::Accurate));

    // 8. `POST /api/models/{id}/profile` executes real profiling on CPU and recommends accurately.
    let prof: InferenceProfileReport = c
        .post(
            &format!("/api/models/{coco_fit_id}/profile"),
            json!({ "budget_ms": 10000.0, "warmup": 1, "repeats": 2 }),
        )
        .await;
    assert_eq!(
        (
            prof.model_id.as_deref(),
            prof.device.as_str(),
            prof.presets.len(),
            prof.recommended,
            prof.meets_budget
        ),
        (Some(coco_fit_id.as_str()), "cpu", 3, InferencePreset::Accurate, Some(true))
    );
    assert!(prof.presets.iter().all(|p| p.median_ms > 0.0 && p.p95_ms >= p.median_ms));
    assert!(prof.presets[2].effective.refine_edges);

    let tight: InferenceProfileReport = c
        .post(
            &format!("/api/models/{custom_id}/profile"),
            json!({
                "budget_ms": 0.001, "override_preset": "accurate",
                "dataset_id": ds.id, "image_id": img_id, "warmup": 1, "repeats": 2
            }),
        )
        .await;
    let fastest_measured =
        tight.presets.iter().min_by(|a, b| a.median_ms.total_cmp(&b.median_ms)).unwrap().preset;
    assert_eq!(
        (
            tight.recommended,
            tight.selected,
            tight.overridden,
            tight.meets_budget,
            tight.probe_source.as_str()
        ),
        (fastest_measured, InferencePreset::Accurate, true, Some(false), "image")
    );

    // 9. Real `POST /api/val` #1246 held-out compatibility regression (80-class COCO dataset):
    //    explicit `iou: 0.7` with omitted `preset` preserves identical raw legacy settings (omitting
    //    `effective.preset` in JSON) on both verified COCO and unmarked custom models; omitting `iou`
    //    resolves `Balanced` per checkpoint tier; Matrix-NMS runs cleanly under the 1,024-candidate cap.
    let coco_ds_dir = dir.join("coco80_ds");
    std::fs::create_dir_all(coco_ds_dir.join("images/val")).unwrap();
    std::fs::create_dir_all(coco_ds_dir.join("labels/val")).unwrap();
    let mut yaml = String::from("val: images/val\nnames:\n");
    for (idx, name) in COCO_CLASSES.iter().enumerate() {
        yaml.push_str(&format!("  {idx}: {name}\n"));
    }
    std::fs::write(coco_ds_dir.join("data.yaml"), yaml).unwrap();
    for i in 0..2 {
        std::fs::write(coco_ds_dir.join(format!("images/val/v{i}.png")), png_bytes(10 + i, 64, 64)).unwrap();
        std::fs::write(coco_ds_dir.join(format!("labels/val/v{i}.txt")), "0 0.5 0.5 0.3 0.3\n").unwrap();
    }
    let coco_ds: Dataset =
        c.post("/api/datasets", json!({ "path": coco_ds_dir, "name": "coco80_val", "format": "yolo" })).await;
    let val = |model_id: &str, extra| {
        merge(json!({ "model_id": model_id, "dataset_id": coco_ds.id, "split": "val" }), extra)
    };
    for (label, model_id) in [("coco_fit", &coco_fit_id), ("coco_unmarked", &coco_unmarked_id)] {
        let legacy = val(model_id, json!({ "conf": 0.001, "iou": 0.7 }));
        let raw_val: Value = c.post("/api/val", legacy).await;
        assert!(raw_val["effective"].get("preset").is_none(), "raw val omits preset on {label}");
        let parsed: ValReport = serde_json::from_value(raw_val).unwrap();
        let eff = parsed.effective.as_ref().unwrap();
        assert_eq!(
            (
                eff.preset,
                eff.fusion.as_str(),
                eff.score.as_str(),
                eff.refine_edges,
                eff.iou,
                eff.rect,
                eff.multi_label
            ),
            (None, "none", "none", false, 0.7, false, true),
            "legacy val explicit iou=0.7 on {label}"
        );
    }
    for (model, profile, score, iou) in
        [(&coco_fit_id, "coco_o2m", "dfl-rank", 0.78), (&coco_unmarked_id, "custom_o2m", "none", 0.70)]
    {
        let report: ValReport = c.post("/api/val", val(model, json!({}))).await;
        let eff = report.effective.unwrap();
        assert_eq!(
            (eff.preset, eff.checkpoint_profile.as_str(), eff.fusion.as_str(), eff.score.as_str(), eff.iou),
            (Some(InferencePreset::Balanced), profile, "sebf", score, iou),
            "default validation for {model}"
        );
    }
    let matrix = val(&coco_unmarked_id, json!({ "nms_kind": "matrix_linear" }));
    let mat_val: ValReport = c.post("/api/val", matrix).await;
    assert_eq!(mat_val.effective.as_ref().unwrap().nms_kind, "matrix_linear");

    store.shutdown();
}
