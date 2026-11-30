//! ONNX export tests for independent [`DynamicAxes`] (`batch` vs `hw`) and FOLO v2-Iso ([`FoloV2Model`]).
//!
//! Includes both deterministic structural/metadata checks (always run) and real `onnx.checker` + `onnxruntime`
//! forward-pass parity checks across multiple batch sizes and stride-32 resolutions when the Python ONNX venv
//! (`FOLO_ONNX_PYTHON` or `D:/folo-venvs/onnx`) is available.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::io::ModelFile;
use folo_nn::{Module, init};
use folo_test_support::TestDir;
use folo_vision::Error;
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{
    DynamicAxes, OnnxOptions, export_detector, export_detector_with_axes, export_file, export_file_with_axes,
    export_v2, export_v2_with_axes,
};
use folo_vision::model::v2::{
    DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model, HeadOutputV2, WsQARepConv3x3,
};
use folo_vision::model::{Detector, FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::{NmsConfig, topk_detections};
use serde_json::{Value, json};

/// Element-wise relative tolerance `(max, mean)` for `f32` raw head tensors.
const TOL_F32_RAW: (f64, f64) = (2e-4, 1e-5);
/// Element-wise relative tolerance `(max, mean)` for `f32` decoded pixel boxes (stride-32 coordinates near 0
/// amplify ~1.5e-5 grid-unit SIMD/FMA differences by 32× across Linux/Windows CPUs while mean error stays ~1e-6).
const TOL_F32_DEC: (f64, f64) = (1e-3, 1e-5);
/// Element-wise relative tolerance `(max, mean)` for `f16` raw/e2e graphs (11-bit mantissa vs FOLO's `f32`).
const TOL_F16_RAW: (f64, f64) = (1e-1, 5e-3);
/// Element-wise relative tolerance `(max, mean)` for `f16` decoded dense boxes (stride-32 pixel edges near 0
/// can shift by ~0.4 px from 11-bit mantissa rounding while mean error stays ~1e-3).
const TOL_F16_DEC: (f64, f64) = (0.5, 5e-3);

fn python() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FOLO_ONNX_PYTHON") {
        return Some(p.into());
    }
    let venv =
        std::env::var_os("FOLO_ONNX_VENV").map_or_else(|| PathBuf::from("D:/folo-venvs/onnx"), PathBuf::from);
    ["Scripts/python.exe", "bin/python"].iter().map(|p| venv.join(p)).find(|p| p.is_file())
}

fn required() -> bool {
    std::env::var("FOLO_ONNX_REQUIRED").is_ok_and(|v| !v.is_empty() && v != "0")
}

#[test]
fn v1_independent_dynamic_axes_shapes_and_ops() {
    let mut m = FoloModel::new(ModelConfig::new("n", 4).unwrap()).unwrap();
    m.fuse().unwrap();
    let opts = OnnxOptions { decode: true, batch: 2, height: 96, width: 128, ..OnnxOptions::new(96) };
    let expected_a = (96 / 8) * (128 / 8) + (96 / 16) * (128 / 16) + (96 / 32) * (128 / 32);

    // Static default via `to_onnx` vs `DynamicAxes::STATIC` are bit-identical.
    let s1 = m.to_onnx(&opts).unwrap();
    let s2 = m.to_onnx_with_axes(&opts, DynamicAxes::STATIC).unwrap();
    assert_eq!(s1.bytes, s2.bytes);
    assert_eq!(s1.inputs[0].shape, [2, 3, 96, 128].map(Dim::Value));
    assert_eq!(s1.outputs[0].shape, [2, expected_a, 8].map(Dim::Value));
    assert!(!s1.ops.iter().any(|op| op == "Range"));
    assert_eq!(s1.metadata["folo.onnx.dynamic"], "false");
    assert_eq!(s1.metadata["folo.onnx.dynamic_batch"], "false");
    assert_eq!(s1.metadata["folo.onnx.dynamic_hw"], "false");

    // Batch-only dynamic: symbolic `"batch"`, fixed H/W and constant anchor grid (no `Range`).
    let b = m.to_onnx_with_axes(&opts, DynamicAxes::BATCH).unwrap();
    assert_eq!(
        b.inputs[0].shape,
        [Dim::Param("batch".into()), Dim::Value(3), Dim::Value(96), Dim::Value(128)]
    );
    assert_eq!(b.outputs[0].shape, [Dim::Param("batch".into()), Dim::Value(expected_a), Dim::Value(8)]);
    assert!(!b.ops.iter().any(|op| op == "Range"), "batch-only dynamic keeps constant anchors");
    assert_eq!(b.metadata["folo.onnx.batch"], "dynamic");
    assert_eq!(b.metadata["folo.onnx.dynamic"], "true");
    assert_eq!(b.metadata["folo.onnx.dynamic_batch"], "true");
    assert_eq!(b.metadata["folo.onnx.dynamic_hw"], "false");

    // H/W-only dynamic: fixed batch `2`, symbolic `"height"` / `"width"` / `"anchors"`, dynamic anchor grid.
    let hw = m.to_onnx_with_axes(&opts, DynamicAxes::HW).unwrap();
    assert_eq!(
        hw.inputs[0].shape,
        [Dim::Value(2), Dim::Value(3), Dim::Param("height".into()), Dim::Param("width".into())]
    );
    assert_eq!(hw.outputs[0].shape, [Dim::Value(2), Dim::Param("anchors".into()), Dim::Value(8)]);
    assert!(hw.ops.iter().any(|op| op == "Range"), "hw dynamic computes anchor grid in graph");
    assert_eq!(hw.metadata["folo.onnx.batch"], "2");
    assert_eq!(hw.metadata["folo.onnx.dynamic"], "true");
    assert_eq!(hw.metadata["folo.onnx.dynamic_batch"], "false");
    assert_eq!(hw.metadata["folo.onnx.dynamic_hw"], "true");

    // Full dynamic matches `OnnxOptions { dynamic: true, .. }`.
    let d1 = m.to_onnx(&OnnxOptions { dynamic: true, ..opts.clone() }).unwrap();
    let d2 = m.to_onnx_with_axes(&opts, DynamicAxes::ALL).unwrap();
    assert_eq!(d1.bytes, d2.bytes);
    assert_eq!(
        d1.inputs[0].shape,
        [Dim::Param("batch".into()), Dim::Value(3), Dim::Param("height".into()), Dim::Param("width".into())]
    );
    assert_eq!(
        d1.outputs[0].shape,
        [Dim::Param("batch".into()), Dim::Param("anchors".into()), Dim::Value(8)]
    );
}

#[test]
fn v2_export_rejects_unfused_models_and_blocks() {
    let m = FoloV2Model::new(FoloV2Config::new("n", 3).unwrap()).unwrap();
    let err = export_v2(&m, &OnnxOptions::new(64)).err().unwrap();
    assert!(matches!(err, Error::Unsupported(_)));
    assert!(err.to_string().contains("fused"), "{err}");

    let mut m = FoloV2Model::new(FoloV2Config::new("n", 3).unwrap()).unwrap();
    m.fuse().unwrap();
    let mut rng = Rng::seed(1);
    let mut init_ctx = folo_vision::model::blocks::Init { rng: &mut rng, bn_eps: 1e-3, bn_momentum: 0.03 };
    m.head.levels[0].box_branch.conv0 = WsQARepConv3x3::new(64, 48, &mut init_ctx);
    let err = m.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string();
    assert!(err.contains("head.box.p3.conv0") && err.contains("fused"), "{err}");
}

#[test]
fn v2_export_covers_all_scales_and_variants() {
    for scale in ["n", "s", "m", "l", "x"] {
        let mut m = FoloV2Model::new(FoloV2Config::new(scale, 5).unwrap()).unwrap();
        m.fuse().unwrap();
        let x = m.to_onnx(&OnnxOptions::new(64)).unwrap();
        let a = 8 * 8 + 4 * 4 + 2 * 2;
        assert_eq!(x.inputs[0].shape, [1, 3, 64, 64].map(Dim::Value));
        assert_eq!(x.outputs.len(), 2);
        assert_eq!(x.outputs[0].shape, [1, 64, a].map(Dim::Value));
        assert_eq!(x.outputs[1].shape, [1, 5, a].map(Dim::Value));
        assert_eq!(x.metadata["folo.arch"], format!("folo2-{scale}"));
        assert!(x.ops.iter().any(|op| op == "SpaceToDepth"), "folo2-{scale} uses SpaceToDepth");
        assert!(x.ops.iter().any(|op| op == "ReduceMean"), "folo2-{scale} FullPadGate uses g_scene");
    }

    // Variant matrix on `folo2-n`: spd_stem=false, fullpad=false, plus=true, iou_head=true, o2o.
    let cfg = FoloV2Config::new("n", 4)
        .unwrap()
        .with_spd_stem(false)
        .with_fullpad(false)
        .with_plus(true)
        .with_iou_head(true)
        .with_head(HeadMode::O2o);
    let mut m = FoloV2Model::new(cfg).unwrap();
    m.fuse().unwrap();
    assert_eq!(m.head_mode(), HeadMode::O2o);

    // Raw o2o with iou_head emits [box_raw, cls_raw, iou_raw], no ReduceMean when fullpad=false.
    let raw = m.to_onnx(&OnnxOptions::new(96)).unwrap();
    let a = 12 * 12 + 6 * 6 + 3 * 3;
    assert_eq!(raw.outputs.len(), 3);
    assert_eq!(raw.outputs[2].name, "iou_raw");
    assert_eq!(raw.outputs[2].shape, [1, 1, a].map(Dim::Value));
    assert_eq!(raw.metadata["folo.onnx.iou_head"], "true");
    assert_eq!(raw.metadata["folo.v2.fullpad"], "false");
    assert!(!raw.ops.iter().any(|op| op == "ReduceMean"), "no dead ReduceMean when fullpad=false");
    assert!(raw.ops.iter().any(|op| op == "Softplus"), "o2o PeakSuppress uses Softplus");

    // Decoded o2o with iou_head fuses scores via Sqrt and outputs end-to-end [B, K, 6] in F32 even for F16.
    let e2e = export_v2_with_axes(
        &m,
        &OnnxOptions { decode: true, half: true, max_det: 25, ..OnnxOptions::new(96) },
        DynamicAxes::BATCH,
    )
    .unwrap();
    assert_eq!(e2e.outputs.len(), 1);
    assert_eq!(e2e.outputs[0].dtype, "float");
    assert_eq!(e2e.outputs[0].shape, [Dim::Param("batch".into()), Dim::Value(25), Dim::Value(6)]);
    assert!(e2e.ops.iter().any(|op| op == "Sqrt"), "iou_head decode fuses scores via Sqrt");
    assert_eq!(e2e.metadata["folo.onnx.iou_fusion_alpha"], DEFAULT_IOU_FUSION_ALPHA.to_string());
    assert_eq!(e2e.metadata["folo.onnx.outputs"], "end2end");

    // Switch to o2m on the same model: drops o2o tensors cleanly.
    m.set_head_mode(HeadMode::O2m).unwrap();
    let dec =
        m.to_onnx_with_axes(&OnnxOptions { decode: true, ..OnnxOptions::new(96) }, DynamicAxes::HW).unwrap();
    assert_eq!(dec.outputs[0].shape, [Dim::Value(1), Dim::Param("anchors".into()), Dim::Value(8)]);
    assert!(!dec.ops.iter().any(|op| op == "Softplus"));
    assert_eq!(dec.metadata["folo.onnx.head"], "o2m");

    // Reusing metadata from a decoded o2o+iou export on a raw o2m model without iou_head must clear stale
    // conditional exporter-owned keys on both v1 and v2.
    let stale_meta = e2e.metadata.clone();
    assert!(stale_meta.contains_key("folo.onnx.max_det"));
    assert!(stale_meta.contains_key("folo.onnx.iou_head"));
    assert!(stale_meta.contains_key("folo.onnx.iou_fusion_alpha"));
    let mut plain_v2 = FoloV2Model::new(FoloV2Config::new("n", 4).unwrap()).unwrap();
    plain_v2.fuse().unwrap();
    let reused_v2 =
        plain_v2.to_onnx(&OnnxOptions { metadata: stale_meta.clone(), ..OnnxOptions::new(64) }).unwrap();
    assert!(!reused_v2.metadata.contains_key("folo.onnx.max_det"));
    assert!(!reused_v2.metadata.contains_key("folo.onnx.iou_head"));
    assert!(!reused_v2.metadata.contains_key("folo.onnx.iou_fusion_alpha"));
    let mut plain_v1 = FoloModel::new(ModelConfig::new("n", 4).unwrap()).unwrap();
    plain_v1.fuse().unwrap();
    let reused_v1 = plain_v1.to_onnx(&OnnxOptions { metadata: stale_meta, ..OnnxOptions::new(64) }).unwrap();
    assert!(!reused_v1.metadata.contains_key("folo.onnx.max_det"));
    assert!(!reused_v1.metadata.contains_key("folo.onnx.iou_head"));
    assert!(!reused_v1.metadata.contains_key("folo.onnx.iou_fusion_alpha"));
    assert!(!reused_v1.metadata.keys().any(|k| k.starts_with("folo.v2.")));

    // Custom `in_channels = 1` (grayscale) + non-default `reg_max = 8` + `o2o` `K` capped by `A = 84 < max_det`.
    let mut custom_cfg = FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    custom_cfg.in_channels = 1;
    custom_cfg.reg_max = 8;
    let mut custom = FoloV2Model::new(custom_cfg).unwrap();
    custom.fuse().unwrap();
    let custom_raw = custom.to_onnx(&OnnxOptions::new(64)).unwrap();
    assert_eq!(custom_raw.inputs[0].shape, [1, 1, 64, 64].map(Dim::Value));
    assert_eq!(custom_raw.outputs[0].shape, [1, 32, 84].map(Dim::Value));
    assert_eq!(custom_raw.metadata["folo.onnx.reg_max"], "8");
    let custom_e2e = custom
        .to_onnx(&OnnxOptions { decode: true, half: true, max_det: 300, ..OnnxOptions::new(64) })
        .unwrap();
    assert_eq!(custom_e2e.outputs[0].shape, [1, 84, 6].map(Dim::Value));
    assert_eq!(custom_e2e.outputs[0].dtype, "float");
    // In F16 e2e with iou_head, box decoding and logits are already F32 before Sigmoid and stay F32 straight
    // into TopK (zero Casts between Sqrt and TopK: no F16 narrowing or redundant widening).
    let sqrt_pos = custom_e2e.ops.iter().position(|op| op == "Sqrt").expect("Sqrt op");
    let topk_pos = custom_e2e.ops.iter().position(|op| op == "TopK").expect("TopK op");
    assert!(sqrt_pos < topk_pos);
    let casts_between = custom_e2e.ops[sqrt_pos..topk_pos].iter().filter(|op| *op == "Cast").count();
    assert_eq!(casts_between, 0, "boxes and scores are already F32 between Sqrt and TopK");
}

#[test]
fn v2_export_file_and_detector_preserve_classes_and_options() {
    let dir = TestDir::new("vision-onnx-v2-file");
    let classes = vec!["cat".to_string(), "dog".to_string(), "bird".to_string()];
    let cfg = FoloV2Config::new("n", classes.len())
        .unwrap()
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_fullpad(true);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(19)).unwrap();
    m.set_classes(classes.clone()).unwrap();
    m.set_imgsz(320);

    // Save unfused `.folo` weights and export via `export_file` / `export_file_with_axes`.
    let raw_path = dir.join("folo2-n-unfused.folo");
    m.save(&raw_path).unwrap();
    let mf = ModelFile::open(&raw_path).unwrap();

    let opts_e2e = OnnxOptions { decode: true, max_det: 50, ..OnnxOptions::new(96) };
    let from_file = export_file_with_axes(&mf, &opts_e2e, DynamicAxes::ALL).unwrap();
    assert_eq!(from_file.metadata["names"], r#"{"0":"cat","1":"dog","2":"bird"}"#);
    assert_eq!(from_file.metadata["folo.classes"], r#"["cat","dog","bird"]"#);
    assert_eq!(from_file.metadata["folo.arch"], "folo2-n");
    assert_eq!(from_file.metadata["folo.imgsz"], "320");
    assert_eq!(from_file.metadata["folo.fused"], "true");
    assert_eq!(from_file.metadata["folo.onnx.head"], "o2o");
    assert_eq!(from_file.metadata["folo.onnx.outputs"], "end2end");
    assert_eq!(from_file.metadata["folo.onnx.iou_head"], "true");
    let cfg_json: Value = serde_json::from_str(&from_file.metadata["folo.config"]).unwrap();
    assert_eq!(cfg_json["family"], "folo2");

    // Must match `Detector::from_file` -> `fuse()` -> `to_onnx_with_axes` bit for bit.
    let (mut det, _) = Detector::from_file(&mf, folo_nn::io::Purpose::Inference).unwrap();
    det.fuse().unwrap();
    let from_det = det.to_onnx_with_axes(&opts_e2e, DynamicAxes::ALL).unwrap();
    assert_eq!(from_file.bytes, from_det.bytes);
    assert_eq!(from_file.metadata, from_det.metadata);

    // `opts.head = Some(HeadMode::O2m)` switches exported branch cleanly on `folo2` files.
    let opts_o2m = OnnxOptions { head: Some(HeadMode::O2m), ..OnnxOptions::new(96) };
    let o2m_exp = export_file(&mf, &opts_o2m).unwrap();
    assert_eq!(o2m_exp.metadata["folo.onnx.head"], "o2m");
    assert_eq!(o2m_exp.outputs.len(), 3);
    assert!(!o2m_exp.ops.iter().any(|op| op == "Softplus"));

    // Fused `.folo` export also works through `export_file`.
    let fused_path = dir.join("folo2-n-fused.folo");
    m.export(&fused_path, folo_nn::io::FloatDType::F32).unwrap();
    let fused_mf = ModelFile::open(&fused_path).unwrap();
    let from_fused = export_file_with_axes(&fused_mf, &opts_e2e, DynamicAxes::ALL).unwrap();
    assert_eq!(from_fused.bytes, from_file.bytes);

    // `export_detector` / `Detector::to_onnx` match `FoloModel::to_onnx` on v1 too.
    let mut v1 = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
    v1.set_classes(classes).unwrap();
    v1.fuse().unwrap();
    let v1_direct = v1.to_onnx(&OnnxOptions::new(64)).unwrap();
    let det_v1 = Detector::from(v1);
    let v1_via_det = export_detector(&det_v1, &OnnxOptions::new(64)).unwrap();
    assert_eq!(v1_direct.bytes, v1_via_det.bytes);
    assert_eq!(
        v1_direct.bytes,
        export_detector_with_axes(&det_v1, &OnnxOptions::new(64), DynamicAxes::STATIC).unwrap().bytes
    );

    // Requesting `head: Some(HeadMode::O2o)` on an `o2m`-only `folo2` file fails cleanly with `Error::Config`.
    let o2m_only = FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(23)).unwrap();
    let o2m_path = dir.join("folo2-n-o2m.folo");
    o2m_only.save(&o2m_path).unwrap();
    let err = export_file(
        &ModelFile::open(&o2m_path).unwrap(),
        &OnnxOptions { head: Some(HeadMode::O2o), ..OnnxOptions::new(64) },
    )
    .err()
    .expect("o2m-only folo2 refuses o2o export");
    assert!(matches!(err, Error::Config(_)), "{err}");
}

// ---------------------------------------------------------------------------------------------------------
// Real onnx.checker + onnxruntime numerical parity tests
// ---------------------------------------------------------------------------------------------------------

fn calibrated_v1(scale: &str, nc: usize, seed: u64, head: &str) -> FoloModel {
    let mut cfg = ModelConfig::new(scale, nc).unwrap();
    cfg.head = head.into();
    let base = cfg.clone();
    cfg.bn_momentum = 0.999;
    let cal = FoloModel::new(cfg).unwrap();
    let mut rng = Rng::seed(seed);
    for t in cal.named_tensors() {
        let n = &t.name;
        let (lo, hi) = if n.ends_with("bn.weight") {
            (0.4, 0.5)
        } else if n.ends_with("bn.bias") {
            (-0.1, 0.1)
        } else if n.ends_with("out.bias") {
            (-1.0, 1.0)
        } else {
            continue;
        };
        init::copy_(&t.tensor, &Tensor::rand_uniform(t.tensor.shape().clone(), lo, hi, &mut rng)).unwrap();
    }
    {
        let _g = no_grad();
        cal.forward(&Tensor::rand_uniform([4, cal.config().in_channels, 128, 128], 0.0, 1.0, &mut rng))
            .unwrap();
    }
    let m = FoloModel::new(base).unwrap();
    let src: HashMap<String, Tensor> = cal.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    for t in m.named_tensors() {
        init::copy_(&t.tensor, &src[&t.name]).unwrap();
    }
    m
}

fn calibrated_v2(cfg: FoloV2Config, seed: u64) -> FoloV2Model {
    let mut cal_cfg = cfg.clone();
    cal_cfg.bn_momentum = 0.999;
    let cal = FoloV2Model::with_rng(cal_cfg, &mut Rng::seed(seed)).unwrap();
    let mut rng = Rng::seed(seed + 1000);
    for t in cal.named_tensors() {
        let n = &t.name;
        let (lo, hi) = if n.ends_with("bn.weight") {
            (0.4, 0.5)
        } else if n.ends_with("bn.bias") {
            (-0.1, 0.1)
        } else if n.ends_with("out.bias") || n.ends_with("iou_out.bias") {
            (-1.0, 1.0)
        } else if n.contains("pad_p") && n.ends_with(".weight") {
            // Non-zero FullPadGate weights so the FiLM gate actively modulates head inputs!
            (-0.15, 0.15)
        } else if n.contains("pad_p") && n.ends_with(".bias") {
            (-0.1, 0.1)
        } else {
            continue;
        };
        init::copy_(&t.tensor, &Tensor::rand_uniform(t.tensor.shape().clone(), lo, hi, &mut rng)).unwrap();
    }
    {
        let _g = no_grad();
        cal.forward(&Tensor::rand_uniform([4, cal.config().in_channels, 128, 128], 0.0, 1.0, &mut rng))
            .unwrap();
    }
    let m = FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap();
    let src: HashMap<String, Tensor> = cal.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    for t in m.named_tensors() {
        init::copy_(&t.tensor, &src[&t.name]).unwrap();
    }
    m
}

fn dump(dir: &Path, name: &str, t: &Tensor) -> Value {
    let bytes: Vec<u8> = t.to_vec::<f32>().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(name), bytes).unwrap();
    json!({ "file": name, "shape": t.dims() })
}

fn ref_v1(out: &HeadOutput, head: HeadMode, decode: bool, max_det: usize, dir: &Path, tag: &str) -> Value {
    let _g = no_grad();
    if decode && head == HeadMode::O2o {
        let nc = out.num_classes;
        let k = max_det.min(out.num_anchors());
        let pool_k = (k + 16).min(out.num_anchors());
        let select = |lim: usize| -> Tensor {
            let nms = NmsConfig {
                conf: f32::NEG_INFINITY,
                max_det: lim,
                multi_label: true,
                ..NmsConfig::default()
            };
            let mut rows = Vec::new();
            for (boxes, scores) in out.decode_images().unwrap() {
                let d = topk_detections(&boxes, &scores, nc, &nms);
                assert_eq!(d.len(), lim, "{tag}: {lim} rows");
                for d in d {
                    rows.extend([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.score, d.class as f32]);
                }
            }
            Tensor::from_vec(rows, [out.batch(), lim, 6]).unwrap()
        };
        let mut spec = dump(dir, &format!("{tag}-detections.f32"), &select(k));
        spec["match"] = json!("rows");
        spec["pool"] = dump(dir, &format!("{tag}-pool.f32"), &select(pool_k));
        json!({ "detections": spec })
    } else if decode {
        json!({ "detections": dump(dir, &format!("{tag}-detections.f32"), &out.decode().unwrap()) })
    } else {
        json!({
            "box_raw": dump(dir, &format!("{tag}-box_raw.f32"), &out.box_raw),
            "cls_raw": dump(dir, &format!("{tag}-cls_raw.f32"), &out.cls_raw),
        })
    }
}

fn ref_v2(out: &HeadOutputV2, decode: bool, max_det: usize, dir: &Path, tag: &str) -> Value {
    let _g = no_grad();
    let alpha = if out.iou_raw.is_some() { DEFAULT_IOU_FUSION_ALPHA } else { 0.0 };
    if decode && out.mode == HeadMode::O2o {
        let nc = out.num_classes;
        let k = max_det.min(out.num_anchors());
        let pool_k = (k + 16).min(out.num_anchors() * nc);
        let decoded = out.decode_images(alpha).unwrap();
        let nms =
            NmsConfig { conf: f32::NEG_INFINITY, max_det: k, multi_label: true, ..NmsConfig::default() };
        let mut want_rows = Vec::with_capacity(out.batch() * k * 6);
        let mut pool_rows = Vec::with_capacity(out.batch() * pool_k * 6);
        for (boxes, scores) in &decoded {
            let d = topk_detections(boxes, scores, nc, &nms);
            assert_eq!(d.len(), k, "{tag}: {k} rows");
            for d in d {
                want_rows.extend([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.score, d.class as f32]);
            }
            // Pool holds the top `pool_k` (anchor, class) pairs among the top `min(pool_k, A)` anchors so
            // near-cutoff ties (including when `k == A` and `A * nc > k`) still find their runner-up row.
            let anchor_lim = pool_k.min(boxes.len());
            let mut anchors: Vec<(f32, usize)> = scores
                .chunks_exact(nc)
                .enumerate()
                .map(|(a, row)| (row.iter().copied().fold(f32::NEG_INFINITY, f32::max), a))
                .collect();
            anchors.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            anchors.truncate(anchor_lim);
            let mut pairs: Vec<(f32, usize, usize)> = Vec::with_capacity(anchor_lim * nc);
            for &(_, a) in &anchors {
                for (c, &s) in scores[a * nc..(a + 1) * nc].iter().enumerate() {
                    pairs.push((s, a, c));
                }
            }
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
            pairs.truncate(pool_k);
            assert_eq!(pairs.len(), pool_k, "{tag}: {pool_k} pool rows");
            for (s, a, c) in pairs {
                let b = boxes[a];
                pool_rows.extend([b.x1, b.y1, b.x2, b.y2, s, c as f32]);
            }
        }
        let want_t = Tensor::from_vec(want_rows, [out.batch(), k, 6]).unwrap();
        let pool_t = Tensor::from_vec(pool_rows, [out.batch(), pool_k, 6]).unwrap();
        let mut spec = dump(dir, &format!("{tag}-detections.f32"), &want_t);
        spec["match"] = json!("rows");
        spec["pool"] = dump(dir, &format!("{tag}-pool.f32"), &pool_t);
        json!({ "detections": spec })
    } else if decode {
        let nc = out.num_classes;
        let a = out.num_anchors();
        let mut flat = Vec::with_capacity(out.batch() * a * (4 + nc));
        for (boxes, scores) in out.decode_images(alpha).unwrap() {
            for (i, b) in boxes.iter().enumerate() {
                flat.extend([b.x1, b.y1, b.x2, b.y2]);
                flat.extend_from_slice(&scores[i * nc..(i + 1) * nc]);
            }
        }
        let dets = Tensor::from_vec(flat, [out.batch(), a, 4 + nc]).unwrap();
        json!({ "detections": dump(dir, &format!("{tag}-detections.f32"), &dets) })
    } else {
        let mut map = serde_json::Map::new();
        map.insert("box_raw".into(), dump(dir, &format!("{tag}-box_raw.f32"), &out.box_raw));
        map.insert("cls_raw".into(), dump(dir, &format!("{tag}-cls_raw.f32"), &out.cls_raw));
        if let Some(iou) = &out.iou_raw {
            map.insert("iou_raw".into(), dump(dir, &format!("{tag}-iou_raw.f32"), iou));
        }
        Value::Object(map)
    }
}

#[test]
fn dynamic_axes_and_v2_match_folo_in_onnxruntime() {
    let Some(py) = python() else {
        let why = "no ONNX Python (set FOLO_ONNX_PYTHON or create the venv at D:/folo-venvs/onnx)";
        assert!(!required(), "FOLO_ONNX_REQUIRED is set but there is {why}");
        eprintln!("skipped: {why}");
        return;
    };
    let dir = TestDir::new("vision-onnx-v2");
    let mut cases = Vec::new();
    let mut rng = Rng::seed(77);

    // --- Part 1: FoloModel independent DynamicAxes (BATCH, HW, ALL) ---
    let mut v1 = calibrated_v1("n", 5, 11, "o2m");
    v1.fuse().unwrap();
    let v1_batch_xs = [
        Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([4, 3, 128, 128], 0.0, 1.0, &mut rng),
    ];
    let v1_hw_xs = [
        Tensor::rand_uniform([2, 3, 96, 96], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([2, 3, 320, 320], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([2, 3, 480, 640], 0.0, 1.0, &mut rng),
    ];
    let v1_all_xs = [
        Tensor::rand_uniform([1, 3, 96, 128], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([4, 3, 64, 96], 0.0, 1.0, &mut rng),
    ];
    for (name, axes, opts, xs) in [
        (
            "v1-dyn-batch-decoded",
            DynamicAxes::BATCH,
            OnnxOptions { decode: true, ..OnnxOptions::new(128) },
            v1_batch_xs.as_slice(),
        ),
        (
            "v1-dyn-hw-decoded",
            DynamicAxes::HW,
            OnnxOptions { decode: true, batch: 2, ..OnnxOptions::new(128) },
            v1_hw_xs.as_slice(),
        ),
        (
            "v1-dyn-all-decoded",
            DynamicAxes::ALL,
            OnnxOptions { decode: true, ..OnnxOptions::new(128) },
            v1_all_xs.as_slice(),
        ),
    ] {
        let exp = v1.to_onnx_with_axes(&opts, axes).unwrap();
        exp.write_to(dir.join(format!("{name}.onnx"))).unwrap();
        let inputs: Vec<Value> =
            xs.iter().enumerate().map(|(i, x)| dump(&dir, &format!("{name}-in{i}.f32"), x)).collect();
        let expected: Vec<Value> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let _g = no_grad();
                let out = v1.forward(x).unwrap();
                ref_v1(&out, v1.head_mode(), opts.decode, opts.max_det, &dir, &format!("{name}-{i}"))
            })
            .collect();
        let tol = if opts.decode { TOL_F32_DEC } else { TOL_F32_RAW };
        cases.push(json!({
            "name": name,
            "model": format!("{name}.onnx"),
            "dtype": "float32",
            "tolerance": tol.0,
            "mean_tolerance": tol.1,
            "inputs": inputs,
            "expected": expected,
        }));
    }

    // --- Part 2: FoloV2Model full parity across variants, dtypes, and dynamic axes ---
    let mut v2_default = calibrated_v2(FoloV2Config::new("n", 5).unwrap(), 21);
    v2_default.fuse().unwrap();
    // Sanity-check that outputs depend non-trivially on the input image (so parity is never vacuous).
    {
        let _g = no_grad();
        let x0 = Tensor::rand_uniform([1, 3, 96, 96], 0.0, 1.0, &mut rng);
        let a = v2_default.forward(&x0).unwrap();
        let b = v2_default.forward(&x0.rsub_scalar(1.0).unwrap()).unwrap();
        let mean_diff = |p: &Tensor, q: &Tensor| {
            let (p, q) = (p.to_vec::<f32>().unwrap(), q.to_vec::<f32>().unwrap());
            p.iter().zip(&q).map(|(u, v)| (u - v).abs()).sum::<f32>() / p.len() as f32
        };
        assert!(mean_diff(&a.box_raw, &b.box_raw) > 0.05 && mean_diff(&a.cls_raw, &b.cls_raw) > 0.05);
    }
    let v2_xs = [
        Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([2, 3, 96, 160], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([4, 3, 64, 64], 0.0, 1.0, &mut rng),
    ];
    for (name, axes, opts, xs) in [
        ("v2-n-f32-raw-static", DynamicAxes::STATIC, OnnxOptions::new(128), &v2_xs[..1]),
        (
            "v2-n-f16-raw-static",
            DynamicAxes::STATIC,
            OnnxOptions { half: true, ..OnnxOptions::new(128) },
            &v2_xs[..1],
        ),
        (
            "v2-n-f32-decoded-dyn-all",
            DynamicAxes::ALL,
            OnnxOptions { decode: true, ..OnnxOptions::new(128) },
            &v2_xs[..],
        ),
        (
            "v2-n-f16-decoded-dyn-all",
            DynamicAxes::ALL,
            OnnxOptions { decode: true, half: true, ..OnnxOptions::new(128) },
            &v2_xs[..2],
        ),
    ] {
        let exp = v2_default.to_onnx_with_axes(&opts, axes).unwrap();
        exp.write_to(dir.join(format!("{name}.onnx"))).unwrap();
        let inputs: Vec<Value> =
            xs.iter().enumerate().map(|(i, x)| dump(&dir, &format!("{name}-in{i}.f32"), x)).collect();
        let expected: Vec<Value> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let _g = no_grad();
                let out = v2_default.forward(x).unwrap();
                ref_v2(&out, opts.decode, opts.max_det, &dir, &format!("{name}-{i}"))
            })
            .collect();
        let tol = match (opts.half, opts.decode) {
            (true, true) => TOL_F16_DEC,
            (true, false) => TOL_F16_RAW,
            (false, true) => TOL_F32_DEC,
            (false, false) => TOL_F32_RAW,
        };
        let mut case = json!({
            "name": name,
            "model": format!("{name}.onnx"),
            "dtype": if opts.half { "float16" } else { "float32" },
            "tolerance": tol.0,
            "mean_tolerance": tol.1,
            "inputs": inputs,
            "expected": expected,
        });
        if opts.half && opts.decode {
            case["score_tolerance"] = json!(0.02);
        }
        cases.push(case);
    }

    // FOLO v2 with `o2o` (`PeakSuppress`), `iou_head`, `plus=true`, `spd_stem=false`, `fullpad=false`.
    let mut v2_o2o_iou = calibrated_v2(
        FoloV2Config::new("n", 5)
            .unwrap()
            .with_head(HeadMode::O2o)
            .with_iou_head(true)
            .with_plus(true)
            .with_spd_stem(false)
            .with_fullpad(false),
        31,
    );
    v2_o2o_iou.fuse().unwrap();
    let v2_o2o_xs = [
        Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut rng),
    ];
    for (name, axes, opts, xs) in [
        ("v2-o2o-iou-f32-raw", DynamicAxes::BATCH, OnnxOptions::new(128), &v2_o2o_xs[..]),
        (
            "v2-o2o-iou-f32-e2e-dyn-batch",
            DynamicAxes::BATCH,
            OnnxOptions { decode: true, max_det: 20, ..OnnxOptions::new(128) },
            &v2_o2o_xs[..],
        ),
        (
            "v2-o2o-iou-f16-e2e-dyn-all",
            DynamicAxes::ALL,
            OnnxOptions { decode: true, half: true, max_det: 20, ..OnnxOptions::new(128) },
            &v2_xs[..2],
        ),
    ] {
        let exp = v2_o2o_iou.to_onnx_with_axes(&opts, axes).unwrap();
        exp.write_to(dir.join(format!("{name}.onnx"))).unwrap();
        let inputs: Vec<Value> =
            xs.iter().enumerate().map(|(i, x)| dump(&dir, &format!("{name}-in{i}.f32"), x)).collect();
        let expected: Vec<Value> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let _g = no_grad();
                let out = v2_o2o_iou.forward(x).unwrap();
                ref_v2(&out, opts.decode, opts.max_det, &dir, &format!("{name}-{i}"))
            })
            .collect();
        let tol = match (opts.half, opts.decode) {
            (true, true) => TOL_F16_DEC,
            (true, false) => TOL_F16_RAW,
            (false, true) => TOL_F32_DEC,
            (false, false) => TOL_F32_RAW,
        };
        let mut case = json!({
            "name": name,
            "model": format!("{name}.onnx"),
            "dtype": if opts.half { "float16" } else { "float32" },
            "tolerance": tol.0,
            "mean_tolerance": tol.1,
            "inputs": inputs,
            "expected": expected,
        });
        if opts.half && opts.decode {
            case["score_tolerance"] = json!(0.02);
        }
        cases.push(case);
    }

    // Also test `folo2-s` with `iou_head=true` in `o2m` decoded mode + `DynamicAxes::HW`.
    let mut v2_s = calibrated_v2(FoloV2Config::new("s", 5).unwrap().with_iou_head(true), 41);
    v2_s.fuse().unwrap();
    let v2_s_xs = [
        Tensor::rand_uniform([1, 3, 96, 128], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([1, 3, 128, 96], 0.0, 1.0, &mut rng),
    ];
    let opts = OnnxOptions { decode: true, ..OnnxOptions::new(128) };
    let exp = v2_s.to_onnx_with_axes(&opts, DynamicAxes::HW).unwrap();
    exp.write_to(dir.join("v2-s-iou-f32-decoded-dyn-hw.onnx")).unwrap();
    let inputs: Vec<Value> =
        v2_s_xs.iter().enumerate().map(|(i, x)| dump(&dir, &format!("v2-s-in{i}.f32"), x)).collect();
    let expected: Vec<Value> = v2_s_xs
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let _g = no_grad();
            let out = v2_s.forward(x).unwrap();
            ref_v2(&out, true, opts.max_det, &dir, &format!("v2-s-{i}"))
        })
        .collect();
    cases.push(json!({
        "name": "v2-s-iou-f32-decoded-dyn-hw",
        "model": "v2-s-iou-f32-decoded-dyn-hw.onnx",
        "dtype": "float32",
        "tolerance": TOL_F32_DEC.0,
        "mean_tolerance": TOL_F32_DEC.1,
        "inputs": inputs,
        "expected": expected,
    }));

    // Custom `in_channels = 1` + non-default `reg_max = 8` + `o2o` `iou_head` + dynamic `HW` where runtime
    // anchor count `A = 84 < max_det = 300` caps `K` dynamically, tested in both `F32` and `F16`.
    let mut custom_cfg = FoloV2Config::new("n", 4).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    custom_cfg.in_channels = 1;
    custom_cfg.reg_max = 8;
    let mut v2_custom = calibrated_v2(custom_cfg, 51);
    v2_custom.fuse().unwrap();
    let custom_xs = [
        Tensor::rand_uniform([1, 1, 64, 64], 0.0, 1.0, &mut rng),
        Tensor::rand_uniform([2, 1, 64, 96], 0.0, 1.0, &mut rng),
    ];
    for (name, half) in [("v2-custom-c1-r8-f32-e2e-cap", false), ("v2-custom-c1-r8-f16-e2e-cap", true)] {
        let opts = OnnxOptions { decode: true, half, max_det: 300, ..OnnxOptions::new(96) };
        let exp = v2_custom.to_onnx_with_axes(&opts, DynamicAxes::ALL).unwrap();
        exp.write_to(dir.join(format!("{name}.onnx"))).unwrap();
        let inputs: Vec<Value> =
            custom_xs.iter().enumerate().map(|(i, x)| dump(&dir, &format!("{name}-in{i}.f32"), x)).collect();
        let expected: Vec<Value> = custom_xs
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let _g = no_grad();
                let out = v2_custom.forward(x).unwrap();
                ref_v2(&out, true, opts.max_det, &dir, &format!("{name}-{i}"))
            })
            .collect();
        let tol = if half { TOL_F16_DEC } else { TOL_F32_DEC };
        let mut case = json!({
            "name": name,
            "model": format!("{name}.onnx"),
            "dtype": if half { "float16" } else { "float32" },
            "tolerance": tol.0,
            "mean_tolerance": tol.1,
            "inputs": inputs,
            "expected": expected,
        });
        if half {
            case["score_tolerance"] = json!(0.02);
        }
        cases.push(case);
    }

    // End-to-end `export_file_with_axes` on a saved `folo2-n` `.folo` checkpoint (`o2o` + `iou_head`,
    // `DynamicAxes::ALL`, decoded) verified directly in `onnx.checker` + `onnxruntime`.
    let v2_ckpt_model =
        calibrated_v2(FoloV2Config::new("n", 5).unwrap().with_head(HeadMode::O2o).with_iou_head(true), 61);
    let v2_ckpt_path = dir.join("v2-o2o-iou.folo");
    v2_ckpt_model.save(&v2_ckpt_path).unwrap();
    let mut v2_ckpt_ref = v2_ckpt_model;
    v2_ckpt_ref.fuse().unwrap();
    let opts = OnnxOptions { decode: true, max_det: 20, ..OnnxOptions::new(128) };
    let exp =
        export_file_with_axes(&ModelFile::open(&v2_ckpt_path).unwrap(), &opts, DynamicAxes::ALL).unwrap();
    exp.write_to(dir.join("v2-export-file-e2e.onnx")).unwrap();
    let inputs: Vec<Value> = v2_xs[..2]
        .iter()
        .enumerate()
        .map(|(i, x)| dump(&dir, &format!("v2-export-file-in{i}.f32"), x))
        .collect();
    let expected: Vec<Value> = v2_xs[..2]
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let _g = no_grad();
            let out = v2_ckpt_ref.forward(x).unwrap();
            ref_v2(&out, true, opts.max_det, &dir, &format!("v2-export-file-{i}"))
        })
        .collect();
    cases.push(json!({
        "name": "v2-export-file-e2e",
        "model": "v2-export-file-e2e.onnx",
        "dtype": "float32",
        "tolerance": TOL_F32_DEC.0,
        "mean_tolerance": TOL_F32_DEC.1,
        "inputs": inputs,
        "expected": expected,
    }));

    let manifest = dir.join("manifest.json");
    std::fs::write(&manifest, serde_json::to_vec_pretty(&json!({ "cases": cases })).unwrap()).unwrap();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/parity/onnx_check.py");
    let o = Command::new(&py).arg(&script).arg(&manifest).output().unwrap();
    let stdout = String::from_utf8_lossy(&o.stdout);
    let report: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("onnx_check.py printed no report ({e}): {stdout}\n{}", String::from_utf8_lossy(&o.stderr))
    });
    eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
    assert!(o.status.success() && report["ok"] == true, "ONNX parity failed: {report}");
}
