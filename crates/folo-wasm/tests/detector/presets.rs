//! Inference preset (`fast`, `balanced`, `accurate`), post-processing override, and automatic device/model
//! profiling parity tests for `folo-wasm`'s [`Detector`] on CPU and WebGPU.

use std::sync::OnceLock;

use folo_api::{InferencePreset, InferenceTask};
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_nn::Module;
use folo_nn::io::{FloatDType, ModelFile, Purpose, export_tensors};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::nms::{DEFAULT_SOFT_NMS_SIGMA, NmsKind};
use folo_vision::preset::{
    COCO_CLASSES, PresetOverrides, metadata_coco_fit, propagate_coco_fit, resolve_inference,
};
use folo_vision::{Detector as VisionDetector, FoloModel, FoloV2Config, FoloV2Model, ModelConfig, Predictor};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, DetectOptions, Precision, ProfileOptions, TileDetectOptions, TtaDetectOptions,
};

use super::{
    assert_boxes_close, folo2_iou_bytes, folo2_o2o_bytes, has_gpu, load_det, model_bytes, rgba, save_to_bytes,
};

fn fill_cls_biases(m: &impl Module, val: f32) {
    let _g = no_grad();
    for t in m.named_tensors() {
        if t.name.starts_with("head.cls.") && t.name.ends_with(".out.bias") {
            let filled = Tensor::from_vec(vec![val; t.tensor.numel()], t.tensor.dims()).unwrap();
            t.tensor.copy_from(&filled).unwrap();
        }
    }
}

fn build_80_class_model_bytes(tag: &str, name: &str, coco_fit: bool) -> Vec<u8> {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(31)).unwrap();
    let names: Vec<String> = COCO_CLASSES.iter().map(|s| (*s).to_string()).collect();
    m.set_classes(names).unwrap();
    m.set_coco_fit(coco_fit);
    // Positive cls bias keeps high-entropy random boxes above `conf = 0.3` even after calibrated `dfl-rank` rescoring.
    fill_cls_biases(&m, 2.0);
    save_to_bytes(tag, name, |p| m.save(p).unwrap())
}

fn coco_model_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| build_80_class_model_bytes("wasm-coco-preset", "coco-n.folo", true)).clone()
}

fn unmarked_coco_classes_model_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| build_80_class_model_bytes("wasm-unmarked-80", "unmarked-80.folo", false)).clone()
}

fn derive_f16_bytes(src_bytes: Vec<u8>, tag: &str, name: &str) -> Vec<u8> {
    let file = ModelFile::from_bytes(src_bytes).unwrap();
    let mut meta = file.metadata().clone();
    propagate_coco_fit(&file, &mut meta);
    let tensors = file.inference_tensors().unwrap();
    save_to_bytes(tag, name, |p| export_tensors(p, &meta, tensors, FloatDType::F16).unwrap())
}

fn coco_f16_derived_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| derive_f16_bytes(coco_model_bytes(), "wasm-coco-f16", "coco-n-f16.folo")).clone()
}

fn folo2_attn_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let mut cfg = FoloV2Config::new("n", 3).unwrap();
            cfg.area_attn = true;
            cfg.aifi_layers = 1;
            let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(29)).unwrap();
            m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
            fill_cls_biases(&m, 0.0);
            save_to_bytes("wasm-v2-attn", "m2-attn.folo", |p| m.save(p).unwrap())
        })
        .clone()
}

fn native_predictor(
    bytes: Vec<u8>,
    gpu: bool,
    imgsz: u32,
    preset: Option<InferencePreset>,
    ov: &PresetOverrides,
) -> Predictor {
    let file = ModelFile::from_bytes(bytes).unwrap();
    let (mut m, _) = VisionDetector::from_file(&file, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    if gpu {
        m.to_device(folo_gpu::init().unwrap()).unwrap();
    }
    let profile = m.checkpoint_profile();
    let mut ov = ov.clone();
    if ov.imgsz.is_none() && imgsz != profile.imgsz {
        ov.imgsz = Some(imgsz);
    }
    let resolved = resolve_inference(&profile, preset, InferenceTask::Predict, &ov).unwrap();
    Predictor::from_resolved(m, &resolved).unwrap()
}

#[test]
fn coco_presets_overrides_legacy_compat_and_multiview_match_predictor() {
    let bytes = coco_model_bytes();
    let det = load_det(bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(det.info().checkpoint_profile, "coco_o2m");

    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();

    // 1. Default omitted preset resolves to Balanced (SEBF + DFL-Rank + iou 0.78, no edge refine).
    let def_res = pollster::block_on(det.detect(&img, w, h, DetectOptions::default())).unwrap();
    let eff = def_res.response.effective.as_ref().expect("effective populated");
    assert_eq!(
        (
            eff.preset,
            eff.fusion.as_str(),
            eff.score.as_str(),
            eff.iou,
            eff.refine_edges,
            eff.checkpoint_profile.as_str()
        ),
        (Some(InferencePreset::Balanced), "sebf", "dfl-rank", 0.78, false, "coco_o2m")
    );

    // 2. Fast, Balanced, and Accurate match native Predictor box-for-box (including RGB edge refinement).
    for (preset, want_fusion, want_score, want_iou, want_edges) in [
        (InferencePreset::Fast, "none", "none", 0.70f32, false),
        (InferencePreset::Balanced, "sebf", "dfl-rank", 0.78f32, false),
        (InferencePreset::Accurate, "sebf", "dfl-rank", 0.78f32, true),
    ] {
        let opts = DetectOptions { conf: 0.3, max_det: 40, preset: Some(preset), ..Default::default() };
        let got = pollster::block_on(det.detect(&img, w, h, opts)).unwrap();
        let eff = got.response.effective.as_ref().unwrap();
        assert_eq!(
            (eff.preset, eff.fusion.as_str(), eff.score.as_str(), eff.iou, eff.refine_edges),
            (Some(preset), want_fusion, want_score, want_iou, want_edges),
            "{preset}"
        );
        let ov = PresetOverrides { conf: Some(0.3), max_det: Some(40), ..Default::default() };
        let pred = native_predictor(bytes.clone(), false, 128, Some(preset), &ov);
        let want = pred.predict(&rgb).unwrap().scored_boxes(pred.classes());
        assert!(!want.is_empty(), "{preset} needs detections");
        assert_eq!(got.response.boxes, want, "{preset} CPU parity mismatch");
    }

    // 3. Explicit JS legacy `{ iou: 0.7 }` without preset preserves raw mode (fusion=none, score=none)
    //    and omits `preset` and `nms_sigma` from serialized JSON.
    let legacy_opts: DetectOptions = serde_json::from_str(r#"{"conf":0.3,"iou":0.7,"maxDet":40}"#).unwrap();
    let legacy_res = pollster::block_on(det.detect(&img, w, h, legacy_opts)).unwrap();
    let leff = legacy_res.response.effective.as_ref().unwrap();
    assert_eq!(
        (leff.preset, leff.fusion.as_str(), leff.score.as_str(), leff.iou, leff.refine_edges, leff.nms_sigma),
        (None, "none", "none", 0.70, false, None)
    );
    let legacy_json = serde_json::to_value(&legacy_res).unwrap();
    let legacy_eff_obj = legacy_json["effective"].as_object().unwrap();
    assert!(!legacy_eff_obj.contains_key("preset"), "raw mode must omit effective.preset");
    assert!(!legacy_eff_obj.contains_key("nms_sigma"), "standard NMS must omit effective.nms_sigma");
    let fast_res = pollster::block_on(det.detect(
        &img,
        w,
        h,
        DetectOptions { conf: 0.3, max_det: 40, preset: Some(InferencePreset::Fast), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(legacy_res.response.boxes, fast_res.response.boxes);

    // 4. Explicit override on Balanced (`{"preset":"balanced","iou":0.7}`) overrides iou to 0.7 while keeping SEBF + DFL-Rank.
    let ov_opts: DetectOptions =
        serde_json::from_str(r#"{"preset":"balanced","conf":0.3,"iou":0.7,"maxDet":40}"#).unwrap();
    let ov_res = pollster::block_on(det.detect(&img, w, h, ov_opts)).unwrap();
    let oeff = ov_res.response.effective.as_ref().unwrap();
    assert_eq!(
        (oeff.preset, oeff.fusion.as_str(), oeff.score.as_str(), oeff.iou),
        (Some(InferencePreset::Balanced), "sebf", "dfl-rank", 0.70)
    );
    assert!(oeff.overrides.iter().any(|k| k == "iou"));

    // 5. Explicit soft/matrix NMS clears preset exclusive-cluster fusion/score cleanly and reports `nms_sigma`
    //    strictly for Gaussian NMS variants.
    let soft_opts: DetectOptions =
        serde_json::from_str(r#"{"preset":"balanced","conf":0.3,"maxDet":40,"nmsKind":"soft_linear"}"#)
            .unwrap();
    let soft_res = pollster::block_on(det.detect(&img, w, h, soft_opts)).unwrap();
    let seff = soft_res.response.effective.as_ref().unwrap();
    assert_eq!(
        (seff.nms_kind.as_str(), seff.nms_sigma, seff.fusion.as_str(), seff.score.as_str()),
        ("soft_linear", None, "none", "none")
    );
    assert!(seff.notes.iter().any(|n| n.contains("soft/matrix NMS")));

    for gauss_kind in ["soft_gaussian", "matrix_gaussian"] {
        let g_opts: DetectOptions = serde_json::from_str(&format!(
            r#"{{"preset":"balanced","conf":0.3,"maxDet":40,"nmsKind":"{gauss_kind}"}}"#
        ))
        .unwrap();
        let g_res = pollster::block_on(det.detect(&img, w, h, g_opts)).unwrap();
        let geff = g_res.response.effective.as_ref().unwrap();
        assert_eq!(
            (geff.nms_kind.as_str(), geff.nms_sigma, geff.fusion.as_str(), geff.score.as_str()),
            (gauss_kind, Some(DEFAULT_SOFT_NMS_SIGMA), "none", "none"),
            "{gauss_kind}"
        );
        let g_json = serde_json::to_value(&g_res).unwrap();
        assert_eq!(
            g_json["effective"]["nms_sigma"].as_f64().unwrap() as f32,
            DEFAULT_SOFT_NMS_SIGMA,
            "{gauss_kind} serialized nms_sigma"
        );
    }

    // 6. Multi-view (tiled & TTA): Accurate skips refine_edges with advisory note, explicit refineEdges:true
    //    rejects, and maxDet caps BOTH returned boxes and effective.max_det.
    let tile_full: TileDetectOptions =
        serde_json::from_str(r#"{"preset":"accurate","conf":0.3,"maxDet":40,"tileSize":112,"overlap":0.25}"#)
            .unwrap();
    let tile_full_res = pollster::block_on(det.detect_tiled(&img, w, h, tile_full)).unwrap();
    assert!(tile_full_res.response.boxes.len() > 1, "tiled needs >1 box to verify maxDet cap");
    let tile_acc: TileDetectOptions =
        serde_json::from_str(r#"{"preset":"accurate","conf":0.3,"maxDet":1,"tileSize":112,"overlap":0.25}"#)
            .unwrap();
    let tile_res = pollster::block_on(det.detect_tiled(&img, w, h, tile_acc)).unwrap();
    let teff = tile_res.response.effective.as_ref().unwrap();
    assert!(!teff.refine_edges);
    assert_eq!((tile_res.response.boxes.len(), teff.max_det), (1, 1));
    assert!(teff.notes.iter().any(|n| n.contains("SAHI tiled inference")));
    let tile_bad: TileDetectOptions = serde_json::from_str(r#"{"refineEdges":true,"tileSize":112}"#).unwrap();
    assert!(pollster::block_on(det.detect_tiled(&img, w, h, tile_bad)).unwrap_err().contains("refine_edges"));

    let tta_full: TtaDetectOptions =
        serde_json::from_str(r#"{"preset":"accurate","conf":0.3,"maxDet":40,"scales":[0.75,1.0]}"#).unwrap();
    let tta_full_res = pollster::block_on(det.detect_tta(&img, w, h, tta_full)).unwrap();
    assert!(tta_full_res.response.boxes.len() > 1, "TTA needs >1 box to verify maxDet cap");
    let tta_acc: TtaDetectOptions =
        serde_json::from_str(r#"{"preset":"accurate","conf":0.3,"maxDet":1,"scales":[0.75,1.0]}"#).unwrap();
    let tta_res = pollster::block_on(det.detect_tta(&img, w, h, tta_acc)).unwrap();
    let aeff = tta_res.response.effective.as_ref().unwrap();
    assert!(!aeff.refine_edges);
    assert_eq!((tta_res.response.boxes.len(), aeff.max_det), (1, 1));
    assert!(aeff.notes.iter().any(|n| n.contains("TTA")));
    let tta_bad: TtaDetectOptions = serde_json::from_str(r#"{"refineEdges":true,"scales":[1.0]}"#).unwrap();
    assert!(pollster::block_on(det.detect_tta(&img, w, h, tta_bad)).unwrap_err().contains("refine_edges"));
}

#[test]
fn coco_fit_requires_explicit_metadata_and_survives_derived_f16_export() {
    let (w, h) = (160, 128);
    let img = rgba(w, h);

    // 1. Unmarked 80-class model with canonical COCO names must NOT resolve `coco_o2m` from class names alone.
    let unmarked_bytes = unmarked_coco_classes_model_bytes();
    let unmarked_file = ModelFile::from_bytes(unmarked_bytes.clone()).unwrap();
    assert_eq!(metadata_coco_fit(unmarked_file.metadata()), None);
    let unmarked = load_det(unmarked_bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(unmarked.info().checkpoint_profile, "custom_o2m");
    let u_bal = pollster::block_on(unmarked.detect(&img, w, h, DetectOptions::default())).unwrap();
    let u_bal_eff = u_bal.response.effective.as_ref().unwrap();
    assert_eq!(
        (
            u_bal_eff.checkpoint_profile.as_str(),
            u_bal_eff.fusion.as_str(),
            u_bal_eff.score.as_str(),
            u_bal_eff.iou,
            u_bal_eff.refine_edges
        ),
        ("custom_o2m", "sebf", "none", 0.70, false)
    );
    let u_acc = pollster::block_on(unmarked.detect(
        &img,
        w,
        h,
        DetectOptions::default().with_preset(InferencePreset::Accurate),
    ))
    .unwrap();
    let u_acc_eff = u_acc.response.effective.as_ref().unwrap();
    assert_eq!(
        (
            u_acc_eff.checkpoint_profile.as_str(),
            u_acc_eff.fusion.as_str(),
            u_acc_eff.score.as_str(),
            u_acc_eff.iou,
            u_acc_eff.refine_edges
        ),
        ("custom_o2m", "sebf", "dfl-loop", 0.78, false)
    );
    let unmarked_f16 = derive_f16_bytes(unmarked_bytes, "wasm-unmarked-f16", "unmarked-80-f16.folo");
    let unmarked_f16_det = load_det(unmarked_f16, BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(unmarked_f16_det.info().checkpoint_profile, "custom_o2m");

    // 2. Derived F16 export of a COCO-fit checkpoint (matching `GET /api/models/{id}/weights?format=f16`)
    //    carries `folo.coco_fit = "true"` and resolves `coco_o2m` identically in browser loading.
    let f16_bytes = coco_f16_derived_bytes();
    let f16_file = ModelFile::from_bytes(f16_bytes.clone()).unwrap();
    assert_eq!(f16_file.metadata().dtype, FloatDType::F16);
    assert_eq!(metadata_coco_fit(f16_file.metadata()), Some(true));
    let f16_det = load_det(f16_bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(f16_det.info().checkpoint_profile, "coco_o2m");
    let f16_bal = pollster::block_on(f16_det.detect(&img, w, h, DetectOptions::default())).unwrap();
    let f16_bal_eff = f16_bal.response.effective.as_ref().unwrap();
    assert_eq!(
        (
            f16_bal_eff.preset,
            f16_bal_eff.checkpoint_profile.as_str(),
            f16_bal_eff.fusion.as_str(),
            f16_bal_eff.score.as_str(),
            f16_bal_eff.iou,
            f16_bal_eff.refine_edges
        ),
        (Some(InferencePreset::Balanced), "coco_o2m", "sebf", "dfl-rank", 0.78, false)
    );
    let f16_acc = pollster::block_on(f16_det.detect(
        &img,
        w,
        h,
        DetectOptions::default().with_preset(InferencePreset::Accurate),
    ))
    .unwrap();
    let f16_acc_eff = f16_acc.response.effective.as_ref().unwrap();
    assert_eq!(
        (f16_acc_eff.preset, f16_acc_eff.checkpoint_profile.as_str(), f16_acc_eff.refine_edges),
        (Some(InferencePreset::Accurate), "coco_o2m", true)
    );
    let rgb = rgba_to_image(&img, w, h).unwrap();
    let pred_f16 =
        native_predictor(f16_bytes, false, 128, Some(InferencePreset::Accurate), &PresetOverrides::default());
    assert_eq!(f16_acc.response.boxes, pred_f16.predict(&rgb).unwrap().scored_boxes(pred_f16.classes()));
}

#[test]
fn custom_iou_head_and_o2o_checkpoint_tiers_and_head_override_match_predictor() {
    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();

    // Custom 3-class o2m: Balanced -> SEBF + score=none + iou 0.70; Accurate -> SEBF + dfl-loop + iou 0.78.
    let custom_bytes = model_bytes();
    let custom = load_det(custom_bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(custom.info().checkpoint_profile, "custom_o2m");
    for (preset, want_score, want_iou) in
        [(InferencePreset::Balanced, "none", 0.70f32), (InferencePreset::Accurate, "dfl-loop", 0.78f32)]
    {
        let got = pollster::block_on(custom.detect(
            &img,
            w,
            h,
            DetectOptions { conf: 0.3, max_det: 40, preset: Some(preset), ..Default::default() },
        ))
        .unwrap();
        let eff = got.response.effective.as_ref().unwrap();
        assert_eq!(
            (eff.fusion.as_str(), eff.score.as_str(), eff.iou, eff.refine_edges),
            ("sebf", want_score, want_iou, false)
        );
        let ov = PresetOverrides { conf: Some(0.3), max_det: Some(40), ..Default::default() };
        let pred = native_predictor(custom_bytes.clone(), false, 128, Some(preset), &ov);
        let want = pred.predict(&rgb).unwrap().scored_boxes(pred.classes());
        assert_eq!(got.response.boxes, want, "custom {preset}");
    }

    // FOLO v2 iou_head: preserves native iou_head scoring & honors explicit iouAlpha override.
    let iou_bytes = folo2_iou_bytes();
    let iou_det = load_det(iou_bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(iou_det.info().checkpoint_profile, "iou_head");
    let custom_alpha = DetectOptions {
        conf: 0.3,
        max_det: 40,
        preset: Some(InferencePreset::Balanced),
        iou_alpha: Some(0.25),
        ..Default::default()
    };
    let got_iou = pollster::block_on(iou_det.detect(&img, w, h, custom_alpha)).unwrap();
    let ieff = got_iou.response.effective.as_ref().unwrap();
    assert_eq!((ieff.fusion.as_str(), ieff.score.as_str(), ieff.iou_alpha), ("sebf", "none", 0.25));
    let pred_iou = native_predictor(
        iou_bytes.clone(),
        false,
        128,
        Some(InferencePreset::Balanced),
        &PresetOverrides { conf: Some(0.3), max_det: Some(40), iou_alpha: Some(0.25), ..Default::default() },
    );
    assert_eq!(got_iou.response.boxes, pred_iou.predict(&rgb).unwrap().scored_boxes(pred_iou.classes()));

    // FOLO v2 iou_head + `iouRankBlend` (`#1251`, requires `iou_alpha == 0.0`) matches Predictor on CPU
    // across both `dfl-rank` and non-`dfl-rank` rescoring rules (`dfl-loop`, `consensus`).
    for (rule_str, rule) in [
        ("dfl-rank", ScoreRule::DflRank),
        ("dfl-loop", ScoreRule::DflLoop),
        ("consensus", ScoreRule::Consensus),
    ] {
        let rank_blend_opts: DetectOptions = serde_json::from_str(&format!(
            r#"{{"conf":0.3,"maxDet":40,"fusion":"sebf","score":"{rule_str}","iouAlpha":0.0,"iouRankBlend":0.5}}"#
        ))
        .unwrap();
        let got_blend = pollster::block_on(iou_det.detect(&img, w, h, rank_blend_opts)).unwrap();
        let pred_blend = native_predictor(
            iou_bytes.clone(),
            false,
            128,
            None,
            &PresetOverrides {
                conf: Some(0.3),
                max_det: Some(40),
                fusion: Some(BoxFusion::Sebf),
                score: Some(rule),
                iou_alpha: Some(0.0),
                iou_rank_blend: Some(0.5),
                ..Default::default()
            },
        );
        assert_eq!(
            got_blend.response.boxes,
            pred_blend.predict(&rgb).unwrap().scored_boxes(pred_blend.classes()),
            "cpu iou_rank_blend {rule_str}"
        );
    }

    // Tagged Gaussian NMS sigma and single-view scaled TTA `effective.imgsz`.
    let custom_sigma: DetectOptions =
        serde_json::from_str(r#"{"preset":"balanced","nmsKind":{"kind":"soft_gaussian","sigma":0.4}}"#)
            .unwrap();
    let sigma_res = pollster::block_on(custom.detect(&img, w, h, custom_sigma)).unwrap();
    assert_eq!(sigma_res.response.effective.as_ref().unwrap().nms_sigma, Some(0.4));

    let single_tta: TtaDetectOptions =
        serde_json::from_str(r#"{"hflip":false,"scales":[0.5],"conf":0.3}"#).unwrap();
    let single_tta_res = pollster::block_on(custom.detect_tta(&img, w, h, single_tta)).unwrap();
    assert_eq!(single_tta_res.response.effective.as_ref().unwrap().imgsz, 64);

    // FOLO v2 o2o: NMS-free top-k by default, and per-call `head: "o2m"` does not mutate default head.
    let o2o_bytes = folo2_o2o_bytes();
    let o2o_det = load_det(o2o_bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(
        (o2o_det.info().head_mode.as_str(), o2o_det.info().checkpoint_profile.as_str()),
        ("o2o", "o2o")
    );
    let o2m_call: DetectOptions =
        serde_json::from_str(r#"{"preset":"balanced","conf":0.3,"maxDet":40,"head":"o2m"}"#).unwrap();
    let res_o2m = pollster::block_on(o2o_det.detect(&img, w, h, o2m_call)).unwrap();
    assert_eq!(res_o2m.response.effective.as_ref().unwrap().head, "o2m");
    assert_eq!(o2o_det.info().head_mode, "o2o");
    let res_default = pollster::block_on(o2o_det.detect(&img, w, h, DetectOptions::default())).unwrap();
    assert_eq!(res_default.response.effective.as_ref().unwrap().head, "o2o");
}

#[test]
fn browser_profile_recommends_respects_budget_override_and_deduplicates_o2o() {
    let det = load_det(coco_model_bytes(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();

    // Generous budget recommends Accurate on CocoO2m with synthetic probe.
    let generous = pollster::block_on(det.profile(
        None,
        ProfileOptions {
            budget_ms: Some(1_000_000.0),
            warmup: Some(0),
            repeats: Some(1),
            ..Default::default()
        },
    ))
    .unwrap();
    assert_eq!(
        (
            generous.backend,
            generous.report.probe_source.as_str(),
            generous.report.recommended,
            generous.report.selected,
            generous.report.overridden,
            generous.report.meets_budget,
            generous.report.presets.len(),
        ),
        (
            Backend::Cpu,
            "synthetic",
            InferencePreset::Accurate,
            InferencePreset::Accurate,
            false,
            Some(true),
            3
        )
    );
    assert!(generous.report.presets.iter().all(|e| e.median_ms > 0.0 && e.p90_ms >= e.median_ms));

    // Impossible budget with explicit override: recommends the lowest-median distinct tier (`meets_budget=false`),
    // while `selected` honors the explicit override (`Accurate`, `overridden=true`).
    let (w, h) = (96, 64);
    let img = rgba(w, h);
    let tight = pollster::block_on(det.profile(
        Some((&img, w, h)),
        ProfileOptions {
            budget_ms: Some(1e-6),
            override_preset: Some(InferencePreset::Accurate),
            warmup: Some(0),
            repeats: Some(2),
            ..Default::default()
        },
    ))
    .unwrap();
    let fastest =
        tight.report.presets.iter().min_by(|a, b| a.median_ms.total_cmp(&b.median_ms)).unwrap().preset;
    assert_eq!(
        (
            tight.report.probe_source.as_str(),
            tight.report.probe_size.width,
            tight.report.probe_size.height,
            tight.report.recommended,
            tight.report.selected,
            tight.report.overridden,
            tight.report.meets_budget,
        ),
        ("image", w, h, fastest, InferencePreset::Accurate, true, Some(false))
    );

    // O2o model deduplicates all three presets to identical measurements.
    let o2o = load_det(folo2_o2o_bytes(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let o2o_prof = pollster::block_on(o2o.profile(
        Some((&img, w, h)),
        ProfileOptions { warmup: Some(0), repeats: Some(1), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(o2o_prof.report.recommended, InferencePreset::Balanced);
    assert_eq!(
        o2o_prof.report.presets[0].median_ms.to_bits(),
        o2o_prof.report.presets[1].median_ms.to_bits()
    );
    assert_eq!(
        o2o_prof.report.presets[1].median_ms.to_bits(),
        o2o_prof.report.presets[2].median_ms.to_bits()
    );

    // Val task profiling uses val defaults (multi_label=true, rect=false, conf=0.001) and valid timings.
    let val_prof = pollster::block_on(det.profile(
        Some((&img, w, h)),
        ProfileOptions {
            task: Some(InferenceTask::Val),
            warmup: Some(0),
            repeats: Some(1),
            ..Default::default()
        },
    ))
    .unwrap();
    assert_eq!(val_prof.report.task, InferenceTask::Val);
    assert!(val_prof.report.presets.iter().all(|e| {
        e.effective.task == InferenceTask::Val
            && e.effective.multi_label
            && !e.effective.rect
            && (e.effective.conf - 0.001).abs() < 1e-6
            && e.median_ms.is_finite()
            && e.median_ms >= 0.0
            && e.p90_ms >= e.median_ms
    }));

    // Invalid profile options and JSON preset/score/nmsKind strings reject cleanly.
    for bad in [
        ProfileOptions { budget_ms: Some(0.0), ..Default::default() },
        ProfileOptions { budget_ms: Some(-5.0), ..Default::default() },
        ProfileOptions { budget_ms: Some(f64::NAN), ..Default::default() },
        ProfileOptions { warmup: Some(101), ..Default::default() },
        ProfileOptions { repeats: Some(0), ..Default::default() },
        ProfileOptions { repeats: Some(501), ..Default::default() },
    ] {
        assert!(pollster::block_on(det.profile(None, bad)).is_err());
    }
    assert!(serde_json::from_str::<DetectOptions>(r#"{"preset":"turbo"}"#).is_err());
    assert!(serde_json::from_str::<ProfileOptions>(r#"{"overridePreset":"ultra"}"#).is_err());
    assert!(serde_json::from_str::<ProfileOptions>(r#"{"task":"train"}"#).is_err());
    assert!(serde_json::from_str::<DetectOptions>(r#"{"nmsKind":"bogus"}"#).is_err());
    let bad_combo = DetectOptions {
        preset: Some(InferencePreset::Fast),
        fusion: Some(BoxFusion::Sebf),
        nms_kind: Some(NmsKind::SoftLinear),
        score: Some(ScoreRule::DflRank),
        ..Default::default()
    };
    assert!(pollster::block_on(det.detect(&img, w, h, bad_combo)).is_err());
}

#[test]
fn gpu_presets_dfl_stats_edge_refine_and_profile_match_native() {
    if !has_gpu() {
        return;
    }
    let bytes = coco_model_bytes();
    let gpu_det = load_det(bytes.clone(), BackendChoice::Webgpu, Some(Precision::F32), 128).unwrap();
    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();

    // Fast, Balanced (inline GPU DFL moments + entropy -> SEBF + DFL-Rank), and Accurate (+ RGB edge refine).
    for preset in [InferencePreset::Fast, InferencePreset::Balanced, InferencePreset::Accurate] {
        let opts = DetectOptions { conf: 0.3, max_det: 40, preset: Some(preset), ..Default::default() };
        let got = pollster::block_on(gpu_det.detect(&img, w, h, opts)).unwrap();
        let ov = PresetOverrides { conf: Some(0.3), max_det: Some(40), ..Default::default() };
        let pred = native_predictor(bytes.clone(), true, 128, Some(preset), &ov);
        let want = pred.predict(&rgb).unwrap().scored_boxes(pred.classes());
        assert_eq!(got.backend, Backend::Webgpu);
        assert_boxes_close(&got.response.boxes, &want, 1e-4, 0.05, true, &format!("gpu-{preset}"));
    }

    // Derived F16 export with `folo.coco_fit = "true"` resolves `coco_o2m` identically on WebGPU.
    let gpu_f16_file =
        load_det(coco_f16_derived_bytes(), BackendChoice::Webgpu, Some(Precision::F32), 128).unwrap();
    assert_eq!(gpu_f16_file.info().checkpoint_profile, "coco_o2m");
    let gpu_f16_res = pollster::block_on(gpu_f16_file.detect(&img, w, h, DetectOptions::default())).unwrap();
    let gpu_f16_eff = gpu_f16_res.response.effective.as_ref().unwrap();
    assert_eq!(
        (
            gpu_f16_eff.preset,
            gpu_f16_eff.checkpoint_profile.as_str(),
            gpu_f16_eff.fusion.as_str(),
            gpu_f16_eff.score.as_str(),
            gpu_f16_eff.iou
        ),
        (Some(InferencePreset::Balanced), "coco_o2m", "sebf", "dfl-rank", 0.78)
    );

    // Dense GPU fallback with DFL stats (`iou_head` + `SEBF` + non-default `iou_alpha`).
    let iou_bytes = folo2_iou_bytes();
    let gpu_iou = load_det(iou_bytes.clone(), BackendChoice::Webgpu, Some(Precision::F32), 128).unwrap();
    let ov =
        PresetOverrides { conf: Some(0.3), max_det: Some(40), iou_alpha: Some(0.25), ..Default::default() };
    let pred_iou = native_predictor(iou_bytes.clone(), true, 128, Some(InferencePreset::Balanced), &ov);
    let got_iou = pollster::block_on(gpu_iou.detect(
        &img,
        w,
        h,
        DetectOptions {
            conf: 0.3,
            max_det: 40,
            preset: Some(InferencePreset::Balanced),
            iou_alpha: Some(0.25),
            ..Default::default()
        },
    ))
    .unwrap();
    let want_iou = pred_iou.predict(&rgb).unwrap().scored_boxes(pred_iou.classes());
    assert_boxes_close(&got_iou.response.boxes, &want_iou, 1e-4, 0.05, true, "gpu-iou-sebf");

    // Dense GPU fallback with `iou_rank_blend` (`#1251`: `iou_alpha == 0.0` forwards `iou_logits` across
    // all active rescoring rules, not only `dfl-rank`).
    for rule in [ScoreRule::DflRank, ScoreRule::DflLoop, ScoreRule::Consensus] {
        let gpu_blend = pollster::block_on(gpu_iou.detect(
            &img,
            w,
            h,
            DetectOptions {
                conf: 0.3,
                max_det: 40,
                fusion: Some(BoxFusion::Sebf),
                score: Some(rule),
                iou_alpha: Some(0.0),
                iou_rank_blend: Some(0.5),
                ..Default::default()
            },
        ))
        .unwrap();
        let pred_gpu_blend = native_predictor(
            iou_bytes.clone(),
            true,
            128,
            None,
            &PresetOverrides {
                conf: Some(0.3),
                max_det: Some(40),
                fusion: Some(BoxFusion::Sebf),
                score: Some(rule),
                iou_alpha: Some(0.0),
                iou_rank_blend: Some(0.5),
                ..Default::default()
            },
        );
        let want_gpu_blend = pred_gpu_blend.predict(&rgb).unwrap().scored_boxes(pred_gpu_blend.classes());
        assert_boxes_close(
            &gpu_blend.response.boxes,
            &want_gpu_blend,
            1e-4,
            0.05,
            true,
            &format!("gpu-iou-rank-blend-{rule:?}"),
        );
    }

    // FOLO v2 o2o (`PeakSuppress`) and v2 AreaAttention + AIFI (`flash_attn`) execute cleanly on WebGPU.
    let gpu_o2o = load_det(folo2_o2o_bytes(), BackendChoice::Webgpu, Some(Precision::F32), 128).unwrap();
    let gpu_o2o_res = pollster::block_on(gpu_o2o.detect(&img, w, h, DetectOptions::default())).unwrap();
    assert_eq!(gpu_o2o_res.response.effective.as_ref().unwrap().head, "o2o");

    let attn_bytes = folo2_attn_bytes();
    let gpu_attn = load_det(attn_bytes.clone(), BackendChoice::Webgpu, Some(Precision::F32), 128).unwrap();
    let cpu_attn = load_det(attn_bytes, BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let attn_opts = DetectOptions { conf: 0.3, max_det: 40, ..Default::default() };
    let gpu_attn_res = pollster::block_on(gpu_attn.detect(&img, w, h, attn_opts.clone())).unwrap();
    let cpu_attn_res = pollster::block_on(cpu_attn.detect(&img, w, h, attn_opts)).unwrap();
    assert_eq!(gpu_attn_res.backend, Backend::Webgpu);
    assert_boxes_close(
        &gpu_attn_res.response.boxes,
        &cpu_attn_res.response.boxes,
        1e-4,
        0.05,
        true,
        "gpu-v2-attn",
    );

    // WebGPU browser profiling completes and returns valid stage timings.
    let prof = pollster::block_on(gpu_det.profile(
        Some((&img, w, h)),
        ProfileOptions { budget_ms: Some(500.0), warmup: Some(1), repeats: Some(2), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(
        (prof.backend, prof.report.recommended, prof.report.presets.len()),
        (Backend::Webgpu, InferencePreset::Accurate, 3)
    );
}
