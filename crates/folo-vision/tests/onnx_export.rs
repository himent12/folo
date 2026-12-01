//! ONNX export tests for independent [`DynamicAxes`] (`batch` vs `hw`) and FOLO v2-Iso ([`FoloV2Model`]).

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::f32s;
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::io::ModelFile;
use folo_nn::{Module, init};
use folo_test_support::TestDir;
use folo_vision::Error;
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{
    DynamicAxes, OnnxExport, OnnxOptions, export_detector, export_detector_with_axes, export_file,
    export_file_with_axes, export_v2, export_v2_with_axes,
};
use folo_vision::model::v2::{
    DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model, HeadOutputV2, WsQARepConv3x3,
};
use folo_vision::model::{Detector, FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::{NmsConfig, topk_detections};
use serde_json::{Value, json};

const TOL_F32_RAW: (f64, f64) = (2e-4, 1e-5);
const TOL_F32_DEC: (f64, f64) = (1e-3, 1e-5);
const TOL_F16_RAW: (f64, f64) = (1e-1, 5e-3);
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
    let a = (96 / 8) * (128 / 8) + (96 / 16) * (128 / 16) + (96 / 32) * (128 / 32);
    let dp = |s: &str| Dim::Param(s.into());
    let dv = Dim::Value;

    let cases = [
        (
            DynamicAxes::STATIC,
            [dv(2), dv(3), dv(96), dv(128)],
            [dv(2), dv(a), dv(8)],
            false,
            ("2", "false", "false", "false"),
        ),
        (
            DynamicAxes::BATCH,
            [dp("batch"), dv(3), dv(96), dv(128)],
            [dp("batch"), dv(a), dv(8)],
            false,
            ("dynamic", "true", "true", "false"),
        ),
        (
            DynamicAxes::HW,
            [dv(2), dv(3), dp("height"), dp("width")],
            [dv(2), dp("anchors"), dv(8)],
            true,
            ("2", "true", "false", "true"),
        ),
        (
            DynamicAxes::ALL,
            [dp("batch"), dv(3), dp("height"), dp("width")],
            [dp("batch"), dp("anchors"), dv(8)],
            true,
            ("dynamic", "true", "true", "true"),
        ),
    ];
    for (axes, in_s, out_s, has_range, (mb, md, mdb, mdh)) in cases {
        let e = m.to_onnx_with_axes(&opts, axes).unwrap();
        assert_eq!(
            (e.inputs[0].shape.as_slice(), e.outputs[0].shape.as_slice()),
            (in_s.as_slice(), out_s.as_slice())
        );
        assert_eq!(e.ops.iter().any(|op| op == "Range"), has_range);
        assert_eq!(
            (
                e.metadata["folo.onnx.batch"].as_str(),
                e.metadata["folo.onnx.dynamic"].as_str(),
                e.metadata["folo.onnx.dynamic_batch"].as_str(),
                e.metadata["folo.onnx.dynamic_hw"].as_str()
            ),
            (mb, md, mdb, mdh)
        );
    }
    assert_eq!(
        m.to_onnx(&opts).unwrap().bytes,
        m.to_onnx_with_axes(&opts, DynamicAxes::STATIC).unwrap().bytes
    );
    assert_eq!(
        m.to_onnx(&OnnxOptions { dynamic: true, ..opts.clone() }).unwrap().bytes,
        m.to_onnx_with_axes(&opts, DynamicAxes::ALL).unwrap().bytes
    );
}

#[test]
fn v2_export_rejects_unfused_models_and_blocks() {
    let m = FoloV2Model::new(FoloV2Config::new("n", 3).unwrap()).unwrap();
    let err = export_v2(&m, &OnnxOptions::new(64)).err().unwrap();
    assert!(matches!(err, Error::Unsupported(_)) && err.to_string().contains("fused"), "{err}");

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
        assert_eq!(
            (x.outputs.len(), x.outputs[0].shape.as_slice(), x.outputs[1].shape.as_slice()),
            (2, [1, 64, a].map(Dim::Value).as_slice(), [1, 5, a].map(Dim::Value).as_slice())
        );
        assert_eq!(x.metadata["folo.arch"], format!("folo2-{scale}"));
        assert!(x.ops.iter().any(|op| op == "SpaceToDepth") && x.ops.iter().any(|op| op == "ReduceMean"));
    }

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

    let raw = m.to_onnx(&OnnxOptions::new(96)).unwrap();
    let a = 12 * 12 + 6 * 6 + 3 * 3;
    assert_eq!(
        (raw.outputs.len(), raw.outputs[2].name.as_str(), raw.outputs[2].shape.as_slice()),
        (3, "iou_raw", [1, 1, a].map(Dim::Value).as_slice())
    );
    assert_eq!(
        (raw.metadata["folo.onnx.iou_head"].as_str(), raw.metadata["folo.v2.fullpad"].as_str()),
        ("true", "false")
    );
    assert!(!raw.ops.iter().any(|op| op == "ReduceMean") && raw.ops.iter().any(|op| op == "Softplus"));

    let e2e = export_v2_with_axes(
        &m,
        &OnnxOptions { decode: true, half: true, max_det: 25, ..OnnxOptions::new(96) },
        DynamicAxes::BATCH,
    )
    .unwrap();
    assert_eq!((e2e.outputs.len(), e2e.outputs[0].dtype), (1, "float"));
    assert_eq!(e2e.outputs[0].shape, [Dim::Param("batch".into()), Dim::Value(25), Dim::Value(6)]);
    assert!(e2e.ops.iter().any(|op| op == "Sqrt"));
    assert_eq!(
        (e2e.metadata["folo.onnx.iou_fusion_alpha"].as_str(), e2e.metadata["folo.onnx.outputs"].as_str()),
        (DEFAULT_IOU_FUSION_ALPHA.to_string().as_str(), "end2end")
    );

    m.set_head_mode(HeadMode::O2m).unwrap();
    let dec =
        m.to_onnx_with_axes(&OnnxOptions { decode: true, ..OnnxOptions::new(96) }, DynamicAxes::HW).unwrap();
    assert_eq!(dec.outputs[0].shape, [Dim::Value(1), Dim::Param("anchors".into()), Dim::Value(8)]);
    assert!(!dec.ops.iter().any(|op| op == "Softplus") && dec.metadata["folo.onnx.head"] == "o2m");

    // Stale conditional metadata keys are cleared on both v2 and v1.
    let stale = e2e.metadata.clone();
    let stale_keys = ["folo.onnx.max_det", "folo.onnx.iou_head", "folo.onnx.iou_fusion_alpha"];
    assert!(stale_keys.iter().all(|k| stale.contains_key(*k)));
    let mut plain_v2 = FoloV2Model::new(FoloV2Config::new("n", 4).unwrap()).unwrap();
    plain_v2.fuse().unwrap();
    let r2 = plain_v2.to_onnx(&OnnxOptions { metadata: stale.clone(), ..OnnxOptions::new(64) }).unwrap();
    assert!(stale_keys.iter().all(|k| !r2.metadata.contains_key(*k)));
    let mut plain_v1 = FoloModel::new(ModelConfig::new("n", 4).unwrap()).unwrap();
    plain_v1.fuse().unwrap();
    let r1 = plain_v1.to_onnx(&OnnxOptions { metadata: stale, ..OnnxOptions::new(64) }).unwrap();
    assert!(
        stale_keys.iter().all(|k| !r1.metadata.contains_key(*k))
            && !r1.metadata.keys().any(|k| k.starts_with("folo.v2."))
    );

    // Custom in_channels=1, reg_max=8, and K capped at A=84 < max_det=300, with 0 Casts between Sqrt and TopK.
    let mut custom_cfg = FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    (custom_cfg.in_channels, custom_cfg.reg_max) = (1, 8);
    let mut custom = FoloV2Model::new(custom_cfg).unwrap();
    custom.fuse().unwrap();
    let custom_raw = custom.to_onnx(&OnnxOptions::new(64)).unwrap();
    assert_eq!(
        (
            custom_raw.inputs[0].shape.as_slice(),
            custom_raw.outputs[0].shape.as_slice(),
            custom_raw.metadata["folo.onnx.reg_max"].as_str()
        ),
        ([1, 1, 64, 64].map(Dim::Value).as_slice(), [1, 32, 84].map(Dim::Value).as_slice(), "8")
    );
    let custom_e2e = custom
        .to_onnx(&OnnxOptions { decode: true, half: true, max_det: 300, ..OnnxOptions::new(64) })
        .unwrap();
    assert_eq!(
        (custom_e2e.outputs[0].shape.as_slice(), custom_e2e.outputs[0].dtype),
        ([1, 84, 6].map(Dim::Value).as_slice(), "float")
    );
    let (sp, tp) = (
        custom_e2e.ops.iter().position(|op| op == "Sqrt").unwrap(),
        custom_e2e.ops.iter().position(|op| op == "TopK").unwrap(),
    );
    assert!(sp < tp && custom_e2e.ops[sp..tp].iter().all(|op| op != "Cast"));
}

#[test]
fn v2_export_file_and_detector_preserve_classes_and_options() {
    let dir = TestDir::new("vision-onnx-v2-file");
    let classes: Vec<String> = ["cat", "dog", "bird"].map(String::from).to_vec();
    let cfg =
        FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o).with_iou_head(true).with_fullpad(true);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(19)).unwrap();
    m.set_classes(classes.clone()).unwrap();
    m.set_imgsz(320);

    let raw_path = dir.join("folo2-n-unfused.folo");
    m.save(&raw_path).unwrap();
    let mf = ModelFile::open(&raw_path).unwrap();
    let opts_e2e = OnnxOptions { decode: true, max_det: 50, ..OnnxOptions::new(96) };
    let from_file = export_file_with_axes(&mf, &opts_e2e, DynamicAxes::ALL).unwrap();
    for (k, v) in [
        ("names", r#"{"0":"cat","1":"dog","2":"bird"}"#),
        ("folo.classes", r#"["cat","dog","bird"]"#),
        ("folo.arch", "folo2-n"),
        ("folo.imgsz", "320"),
        ("folo.fused", "true"),
        ("folo.onnx.head", "o2o"),
        ("folo.onnx.outputs", "end2end"),
        ("folo.onnx.iou_head", "true"),
    ] {
        assert_eq!(from_file.metadata[k], v, "{k}");
    }
    assert_eq!(serde_json::from_str::<Value>(&from_file.metadata["folo.config"]).unwrap()["family"], "folo2");

    let (mut det, _) = Detector::from_file(&mf, folo_nn::io::Purpose::Inference).unwrap();
    det.fuse().unwrap();
    let from_det = det.to_onnx_with_axes(&opts_e2e, DynamicAxes::ALL).unwrap();
    assert_eq!((&from_file.bytes, &from_file.metadata), (&from_det.bytes, &from_det.metadata));

    let o2m_exp =
        export_file(&mf, &OnnxOptions { head: Some(HeadMode::O2m), ..OnnxOptions::new(96) }).unwrap();
    assert!(
        o2m_exp.metadata["folo.onnx.head"] == "o2m"
            && o2m_exp.outputs.len() == 3
            && !o2m_exp.ops.iter().any(|op| op == "Softplus")
    );

    let fused_path = dir.join("folo2-n-fused.folo");
    m.export(&fused_path, folo_nn::io::FloatDType::F32).unwrap();
    assert_eq!(
        export_file_with_axes(&ModelFile::open(&fused_path).unwrap(), &opts_e2e, DynamicAxes::ALL)
            .unwrap()
            .bytes,
        from_file.bytes
    );

    let mut v1 = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
    v1.set_classes(classes).unwrap();
    v1.fuse().unwrap();
    let v1_direct = v1.to_onnx(&OnnxOptions::new(64)).unwrap();
    let det_v1 = Detector::from(v1);
    assert_eq!(v1_direct.bytes, export_detector(&det_v1, &OnnxOptions::new(64)).unwrap().bytes);
    assert_eq!(
        v1_direct.bytes,
        export_detector_with_axes(&det_v1, &OnnxOptions::new(64), DynamicAxes::STATIC).unwrap().bytes
    );

    let o2m_path = dir.join("folo2-n-o2m.folo");
    FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(23))
        .unwrap()
        .save(&o2m_path)
        .unwrap();
    let err = export_file(
        &ModelFile::open(&o2m_path).unwrap(),
        &OnnxOptions { head: Some(HeadMode::O2o), ..OnnxOptions::new(64) },
    )
    .err()
    .unwrap();
    assert!(matches!(err, Error::Config(_)), "{err}");
}

// ---- Real onnx.checker + onnxruntime numerical parity helpers ----

fn randomize_and_copy(
    cal: &dyn Module,
    dst: &dyn Module,
    seed: u64,
    with_fullpad: bool,
    warmup: impl FnOnce(),
) {
    let mut rng = Rng::seed(seed);
    for t in cal.named_tensors() {
        let n = &t.name;
        let (lo, hi) = if n.ends_with("bn.weight") {
            (0.4, 0.5)
        } else if n.ends_with("bn.bias") {
            (-0.1, 0.1)
        } else if n.ends_with("out.bias") || n.ends_with("iou_out.bias") {
            (-1.0, 1.0)
        } else if with_fullpad && n.contains("pad_p") && n.ends_with(".weight") {
            (-0.15, 0.15)
        } else if with_fullpad && n.contains("pad_p") && n.ends_with(".bias") {
            (-0.1, 0.1)
        } else {
            continue;
        };
        init::copy_(&t.tensor, &Tensor::rand_uniform(t.tensor.shape().clone(), lo, hi, &mut rng)).unwrap();
    }
    {
        let _g = no_grad();
        warmup();
    }
    let map: HashMap<String, Tensor> = cal.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    for t in dst.named_tensors() {
        init::copy_(&t.tensor, &map[&t.name]).unwrap();
    }
}

fn calibrated_v1(scale: &str, nc: usize, seed: u64, head: &str) -> FoloModel {
    let mut cfg = ModelConfig::new(scale, nc).unwrap();
    cfg.head = head.into();
    let mut cal_cfg = cfg.clone();
    cal_cfg.bn_momentum = 0.999;
    let (cal, m) = (FoloModel::new(cal_cfg).unwrap(), FoloModel::new(cfg).unwrap());
    let x = Tensor::rand_uniform([4, m.config().in_channels, 128, 128], 0.0, 1.0, &mut Rng::seed(seed + 500));
    randomize_and_copy(&cal, &m, seed, false, || {
        cal.forward(&x).unwrap();
    });
    m
}

fn calibrated_v2(cfg: FoloV2Config, seed: u64) -> FoloV2Model {
    let mut cal_cfg = cfg.clone();
    cal_cfg.bn_momentum = 0.999;
    let (cal, m) = (
        FoloV2Model::with_rng(cal_cfg, &mut Rng::seed(seed)).unwrap(),
        FoloV2Model::with_rng(cfg, &mut Rng::seed(seed)).unwrap(),
    );
    let x =
        Tensor::rand_uniform([4, m.config().in_channels, 128, 128], 0.0, 1.0, &mut Rng::seed(seed + 1500));
    randomize_and_copy(&cal, &m, seed + 1000, true, || {
        cal.forward(&x).unwrap();
    });
    m
}

fn dump(dir: &Path, name: &str, t: &Tensor) -> Value {
    let bytes: Vec<u8> = f32s(t).iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(name), bytes).unwrap();
    json!({ "file": name, "shape": t.dims() })
}

fn dump_o2o_spec(
    dir: &Path,
    tag: &str,
    batch: usize,
    k: usize,
    pool_k: usize,
    want_rows: Vec<f32>,
    pool_rows: Vec<f32>,
) -> Value {
    let mut spec =
        dump(dir, &format!("{tag}-detections.f32"), &Tensor::from_vec(want_rows, [batch, k, 6]).unwrap());
    spec["match"] = json!("rows");
    spec["pool"] =
        dump(dir, &format!("{tag}-pool.f32"), &Tensor::from_vec(pool_rows, [batch, pool_k, 6]).unwrap());
    json!({ "detections": spec })
}

fn ref_v1(out: &HeadOutput, head: HeadMode, decode: bool, max_det: usize, dir: &Path, tag: &str) -> Value {
    let _g = no_grad();
    if decode && head == HeadMode::O2o {
        let (nc, k) = (out.num_classes, max_det.min(out.num_anchors()));
        let pool_k = (k + 16).min(out.num_anchors());
        let select = |lim: usize| -> Vec<f32> {
            let nms =
                NmsConfig { conf: f32::NEG_INFINITY, max_det: lim, multi_label: true, ..Default::default() };
            let mut rows = Vec::new();
            for (boxes, scores) in out.decode_images().unwrap() {
                let d = topk_detections(&boxes, &scores, nc, &nms);
                assert_eq!(d.len(), lim, "{tag}: {lim} rows");
                rows.extend(
                    d.into_iter()
                        .flat_map(|d| [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.score, d.class as f32]),
                );
            }
            rows
        };
        dump_o2o_spec(dir, tag, out.batch(), k, pool_k, select(k), select(pool_k))
    } else if decode {
        json!({ "detections": dump(dir, &format!("{tag}-detections.f32"), &out.decode().unwrap()) })
    } else {
        json!({ "box_raw": dump(dir, &format!("{tag}-box_raw.f32"), &out.box_raw), "cls_raw": dump(dir, &format!("{tag}-cls_raw.f32"), &out.cls_raw) })
    }
}

fn ref_v2(out: &HeadOutputV2, decode: bool, max_det: usize, dir: &Path, tag: &str) -> Value {
    let _g = no_grad();
    let alpha = if out.iou_raw.is_some() { DEFAULT_IOU_FUSION_ALPHA } else { 0.0 };
    if decode && out.mode == HeadMode::O2o {
        let (nc, k) = (out.num_classes, max_det.min(out.num_anchors()));
        let pool_k = (k + 16).min(out.num_anchors() * nc);
        let nms = NmsConfig { conf: f32::NEG_INFINITY, max_det: k, multi_label: true, ..Default::default() };
        let (mut want_rows, mut pool_rows) = (Vec::new(), Vec::new());
        for (boxes, scores) in out.decode_images(alpha).unwrap() {
            let d = topk_detections(&boxes, &scores, nc, &nms);
            assert_eq!(d.len(), k, "{tag}: {k} rows");
            want_rows.extend(
                d.into_iter()
                    .flat_map(|d| [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.score, d.class as f32]),
            );
            let mut anchors: Vec<_> = scores
                .chunks_exact(nc)
                .enumerate()
                .map(|(a, r)| (r.iter().copied().fold(f32::NEG_INFINITY, f32::max), a))
                .collect();
            anchors.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            anchors.truncate(pool_k.min(boxes.len()));
            let mut pairs: Vec<_> = anchors
                .iter()
                .flat_map(|&(_, a)| {
                    scores[a * nc..(a + 1) * nc].iter().enumerate().map(move |(c, &s)| (s, a, c))
                })
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
            pairs.truncate(pool_k);
            assert_eq!(pairs.len(), pool_k, "{tag}: {pool_k} pool rows");
            for (s, a, c) in pairs {
                let b = boxes[a];
                pool_rows.extend([b.x1, b.y1, b.x2, b.y2, s, c as f32]);
            }
        }
        dump_o2o_spec(dir, tag, out.batch(), k, pool_k, want_rows, pool_rows)
    } else if decode {
        let (nc, a) = (out.num_classes, out.num_anchors());
        let mut flat = Vec::with_capacity(out.batch() * a * (4 + nc));
        for (boxes, scores) in out.decode_images(alpha).unwrap() {
            for (i, b) in boxes.iter().enumerate() {
                flat.extend(b.to_array());
                flat.extend_from_slice(&scores[i * nc..(i + 1) * nc]);
            }
        }
        json!({ "detections": dump(dir, &format!("{tag}-detections.f32"), &Tensor::from_vec(flat, [out.batch(), a, 4 + nc]).unwrap()) })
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

fn push_case(
    cases: &mut Vec<Value>,
    dir: &Path,
    name: &str,
    exp: &OnnxExport,
    opts: &OnnxOptions,
    xs: &[Tensor],
    mut f: impl FnMut(usize, &Tensor) -> Value,
) {
    exp.write_to(dir.join(format!("{name}.onnx"))).unwrap();
    let inputs: Vec<Value> =
        xs.iter().enumerate().map(|(i, x)| dump(dir, &format!("{name}-in{i}.f32"), x)).collect();
    let expected: Vec<Value> = xs.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    let tol = match (opts.half, opts.decode) {
        (true, true) => TOL_F16_DEC,
        (true, false) => TOL_F16_RAW,
        (false, true) => TOL_F32_DEC,
        (false, false) => TOL_F32_RAW,
    };
    let mut case = json!({
        "name": name, "model": format!("{name}.onnx"), "dtype": if opts.half { "float16" } else { "float32" },
        "tolerance": tol.0, "mean_tolerance": tol.1, "inputs": inputs, "expected": expected,
    });
    if opts.half && opts.decode {
        case["score_tolerance"] = json!(0.02);
    }
    cases.push(case);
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
    let (mut cases, mut rng) = (Vec::new(), Rng::seed(77));
    let mut u = |dims: [usize; 4]| Tensor::rand_uniform(dims, 0.0, 1.0, &mut rng);

    // Part 1: FoloModel independent DynamicAxes (BATCH, HW, ALL).
    let mut v1 = calibrated_v1("n", 5, 11, "o2m");
    v1.fuse().unwrap();
    let (v1_b, v1_hw, v1_all) = (
        [u([1, 3, 128, 128]), u([2, 3, 128, 128]), u([4, 3, 128, 128])],
        [u([2, 3, 96, 96]), u([2, 3, 320, 320]), u([2, 3, 480, 640])],
        [u([1, 3, 96, 128]), u([4, 3, 64, 96])],
    );
    let dec128 = OnnxOptions { decode: true, ..OnnxOptions::new(128) };
    for (name, axes, opts, xs) in [
        ("v1-dyn-batch-decoded", DynamicAxes::BATCH, dec128.clone(), v1_b.as_slice()),
        ("v1-dyn-hw-decoded", DynamicAxes::HW, OnnxOptions { batch: 2, ..dec128.clone() }, v1_hw.as_slice()),
        ("v1-dyn-all-decoded", DynamicAxes::ALL, dec128.clone(), v1_all.as_slice()),
    ] {
        let exp = v1.to_onnx_with_axes(&opts, axes).unwrap();
        push_case(&mut cases, &dir, name, &exp, &opts, xs, |i, x| {
            let _g = no_grad();
            ref_v1(
                &v1.forward(x).unwrap(),
                v1.head_mode(),
                opts.decode,
                opts.max_det,
                &dir,
                &format!("{name}-{i}"),
            )
        });
    }

    // Part 2: FoloV2Model parity across variants, dtypes, and dynamic axes.
    let mut v2_default = calibrated_v2(FoloV2Config::new("n", 5).unwrap(), 21);
    v2_default.fuse().unwrap();
    {
        let _g = no_grad();
        let x0 = u([1, 3, 96, 96]);
        let (a, b) =
            (v2_default.forward(&x0).unwrap(), v2_default.forward(&x0.rsub_scalar(1.0).unwrap()).unwrap());
        let md = |p: &Tensor, q: &Tensor| {
            let (p, q) = (f32s(p), f32s(q));
            p.iter().zip(&q).map(|(u, v)| (u - v).abs()).sum::<f32>() / p.len() as f32
        };
        assert!(md(&a.box_raw, &b.box_raw) > 0.05 && md(&a.cls_raw, &b.cls_raw) > 0.05);
    }
    let push_v2 = |cases: &mut Vec<Value>,
                   m: &FoloV2Model,
                   name: &str,
                   axes: DynamicAxes,
                   opts: OnnxOptions,
                   xs: &[Tensor]| {
        let exp = m.to_onnx_with_axes(&opts, axes).unwrap();
        push_case(cases, &dir, name, &exp, &opts, xs, |i, x| {
            let _g = no_grad();
            ref_v2(&m.forward(x).unwrap(), opts.decode, opts.max_det, &dir, &format!("{name}-{i}"))
        });
    };

    let v2_xs = [u([1, 3, 128, 128]), u([2, 3, 96, 160]), u([4, 3, 64, 64])];
    for (name, axes, opts, xs) in [
        ("v2-n-f32-raw-static", DynamicAxes::STATIC, OnnxOptions::new(128), &v2_xs[..1]),
        (
            "v2-n-f16-raw-static",
            DynamicAxes::STATIC,
            OnnxOptions { half: true, ..OnnxOptions::new(128) },
            &v2_xs[..1],
        ),
        ("v2-n-f32-decoded-dyn-all", DynamicAxes::ALL, dec128.clone(), &v2_xs[..]),
        (
            "v2-n-f16-decoded-dyn-all",
            DynamicAxes::ALL,
            OnnxOptions { half: true, ..dec128.clone() },
            &v2_xs[..2],
        ),
    ] {
        push_v2(&mut cases, &v2_default, name, axes, opts, xs);
    }

    let mut v2_o2o = calibrated_v2(
        FoloV2Config::new("n", 5)
            .unwrap()
            .with_head(HeadMode::O2o)
            .with_iou_head(true)
            .with_plus(true)
            .with_spd_stem(false)
            .with_fullpad(false),
        31,
    );
    v2_o2o.fuse().unwrap();
    let v2_o2o_xs = [u([1, 3, 128, 128]), u([2, 3, 128, 128])];
    let e2e20 = OnnxOptions { decode: true, max_det: 20, ..OnnxOptions::new(128) };
    for (name, axes, opts, xs) in [
        ("v2-o2o-iou-f32-raw", DynamicAxes::BATCH, OnnxOptions::new(128), &v2_o2o_xs[..]),
        ("v2-o2o-iou-f32-e2e-dyn-batch", DynamicAxes::BATCH, e2e20.clone(), &v2_o2o_xs[..]),
        (
            "v2-o2o-iou-f16-e2e-dyn-all",
            DynamicAxes::ALL,
            OnnxOptions { half: true, ..e2e20.clone() },
            &v2_xs[..2],
        ),
    ] {
        push_v2(&mut cases, &v2_o2o, name, axes, opts, xs);
    }

    let mut v2_s = calibrated_v2(FoloV2Config::new("s", 5).unwrap().with_iou_head(true), 41);
    v2_s.fuse().unwrap();
    let v2_s_xs = [u([1, 3, 96, 128]), u([1, 3, 128, 96])];
    push_v2(&mut cases, &v2_s, "v2-s-iou-f32-decoded-dyn-hw", DynamicAxes::HW, dec128, &v2_s_xs);

    let mut custom_cfg = FoloV2Config::new("n", 4).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    (custom_cfg.in_channels, custom_cfg.reg_max) = (1, 8);
    let mut v2_custom = calibrated_v2(custom_cfg, 51);
    v2_custom.fuse().unwrap();
    let custom_xs = [u([1, 1, 64, 64]), u([2, 1, 64, 96])];
    for (name, half) in [("v2-custom-c1-r8-f32-e2e-cap", false), ("v2-custom-c1-r8-f16-e2e-cap", true)] {
        push_v2(
            &mut cases,
            &v2_custom,
            name,
            DynamicAxes::ALL,
            OnnxOptions { decode: true, half, max_det: 300, ..OnnxOptions::new(96) },
            &custom_xs,
        );
    }

    let mut v2_ckpt =
        calibrated_v2(FoloV2Config::new("n", 5).unwrap().with_head(HeadMode::O2o).with_iou_head(true), 61);
    let ckpt_path = dir.join("v2-o2o-iou.folo");
    v2_ckpt.save(&ckpt_path).unwrap();
    v2_ckpt.fuse().unwrap();
    let exp = export_file_with_axes(&ModelFile::open(&ckpt_path).unwrap(), &e2e20, DynamicAxes::ALL).unwrap();
    push_case(&mut cases, &dir, "v2-export-file-e2e", &exp, &e2e20, &v2_xs[..2], |i, x| {
        let _g = no_grad();
        ref_v2(&v2_ckpt.forward(x).unwrap(), true, e2e20.max_det, &dir, &format!("v2-export-file-{i}"))
    });

    let manifest = dir.join("manifest.json");
    std::fs::write(&manifest, serde_json::to_vec_pretty(&json!({ "cases": cases })).unwrap()).unwrap();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/parity/onnx_check.py");
    let o = Command::new(&py).arg(&script).arg(&manifest).output().unwrap();
    let stdout = String::from_utf8_lossy(&o.stdout);
    let report: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("onnx_check.py failed ({e}): {stdout}\n{}", String::from_utf8_lossy(&o.stderr))
    });
    eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
    assert!(o.status.success() && report["ok"] == true, "ONNX parity failed: {report}");
}
