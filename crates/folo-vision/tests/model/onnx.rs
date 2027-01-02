//! ONNX export tests for independent [`DynamicAxes`] (`batch` vs `hw`) and FOLO v2-Iso ([`FoloV2Model`]).

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use folo_nn::init;
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::Error;
use folo_vision::classify::{ClassifierBackbone, ClassifyHeadConfig, FoloClassifier, classification_loss};
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{
    DynamicAxes, OnnxExport, OnnxOptions, export_detector, export_detector_with_axes, export_file,
    export_file_with_axes, export_projected, export_projected_file, export_v2, export_v2_with_axes,
};
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::{
    ConvNeXtBackbone, ConvNeXtSpec, DEFAULT_IOU_FUSION_ALPHA, HeadOutputV2, V2Backbone, WsQARepConv3x3,
};
use folo_vision::model::{Detector, HeadOutput};
use folo_vision::nms::topk_detections;
use folo_vision::semseg::FoloSemSegModel;
use serde_json::{Value, json};

use crate::*;

const TOL_F32_RAW: (f64, f64) = (2e-4, 1e-5);
const TOL_F32_DEC: (f64, f64) = (1e-3, 1e-5);
const TOL_F16_RAW: (f64, f64) = (1e-1, 5e-3);
const TOL_F16_DEC: (f64, f64) = (0.5, 5e-3);

pub(super) fn required() -> bool {
    std::env::var("FOLO_ONNX_REQUIRED").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The Python that runs exported graphs. `None` skips the test, which `FOLO_ONNX_REQUIRED` turns into a failure.
pub(super) fn python_or_skip() -> Option<std::path::PathBuf> {
    let py = onnx_python();
    if py.is_none() {
        let why = "no ONNX Python (set FOLO_ONNX_PYTHON or create the venv at D:/folo-venvs/onnx)";
        assert!(!required(), "FOLO_ONNX_REQUIRED is set but there is {why}");
        eprintln!("skipped: {why}");
    }
    py
}

pub(super) fn rand_images(dims: [usize; 4], seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, 0.0, 1.0, &mut CoreRng::seed(seed))
}

/// A fused model with varied weights and batch statistics that fit them. `new` builds it with a config.
pub(super) fn calibrated<M: Module>(
    cfg: &ModelConfig,
    seed: u64,
    new: impl Fn(&ModelConfig) -> M,
    forward: impl Fn(&M, &Tensor),
    fuse: impl FnOnce(&mut M),
) -> M {
    let (cal, mut m) = (new(&ModelConfig { bn_momentum: 0.999, ..cfg.clone() }), new(cfg));
    randomize_and_copy(&cal, &m, seed, false, || forward(&cal, &rand_images([4, 3, 128, 128], seed + 500)));
    fuse(&mut m);
    m
}

#[test]
fn onnx_dynamic_axes_v2_scales_variants_and_file_metadata() {
    // V1 independent DynamicAxes
    let mut m1 = v1_model("n", 4);
    m1.fuse().unwrap();
    let opts = OnnxOptions { decode: true, batch: 2, height: 96, width: 128, ..OnnxOptions::new(96) };
    let a = (96 / 8) * (128 / 8) + (96 / 16) * (128 / 16) + (96 / 32) * (128 / 32);
    let (dp, dv) = (|s: &str| Dim::Param(s.into()), Dim::Value);
    for (axes, in_s, out_s, has_range, meta_want) in [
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
    ] {
        let e = m1.to_onnx_with_axes(&opts, axes).unwrap();
        assert_eq!(
            (
                e.inputs[0].shape.as_slice(),
                e.outputs[0].shape.as_slice(),
                e.ops.iter().any(|op| op == "Range")
            ),
            (in_s.as_slice(), out_s.as_slice(), has_range)
        );
        assert_eq!(
            (
                e.metadata["folo.onnx.batch"].as_str(),
                e.metadata["folo.onnx.dynamic"].as_str(),
                e.metadata["folo.onnx.dynamic_batch"].as_str(),
                e.metadata["folo.onnx.dynamic_hw"].as_str()
            ),
            meta_want
        );
    }
    assert_eq!(
        m1.to_onnx(&opts).unwrap().bytes,
        m1.to_onnx_with_axes(&opts, DynamicAxes::STATIC).unwrap().bytes
    );
    assert_eq!(
        m1.to_onnx(&OnnxOptions { dynamic: true, ..opts.clone() }).unwrap().bytes,
        m1.to_onnx_with_axes(&opts, DynamicAxes::ALL).unwrap().bytes
    );

    // Reject unfused v2 models/blocks
    assert!(matches!(
        export_v2(&v2_model(v2_cfg("n", 3), None), &OnnxOptions::new(64)),
        Err(Error::Unsupported(_))
    ));
    let mut bad_m = v2_fused(v2_cfg("n", 3));
    bad_m.head.levels[0].box_branch.conv0 =
        WsQARepConv3x3::new(64, 48, &mut folo_vision::model::blocks::Init::new(&mut CoreRng::seed(1)));
    assert!(bad_m.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string().contains("head.box.p3.conv0"));

    // All v2 scales + variant flags + stale metadata scrubbing + custom in_channels/reg_max
    for scale in ["n", "s", "m", "l", "x"] {
        let x = v2_fused(v2_cfg(scale, 5)).to_onnx(&OnnxOptions::new(64)).unwrap();
        assert!(
            x.metadata["folo.arch"] == format!("folo2-{scale}")
                && x.ops.iter().any(|o| o == "SpaceToDepth")
                && x.ops.iter().any(|o| o == "ReduceMean")
                && x.outputs.len() == 2
        );
    }
    let mut mv = v2_fused(
        v2_cfg("n", 4)
            .with_spd_stem(false)
            .with_fullpad(false)
            .with_plus(true)
            .with_iou_head(true)
            .with_head(HeadMode::O2o),
    );
    let raw = mv.to_onnx(&OnnxOptions::new(96)).unwrap();
    assert!(
        raw.outputs.len() == 3
            && raw.outputs[2].name == "iou_raw"
            && !raw.ops.iter().any(|o| o == "ReduceMean")
            && raw.ops.iter().any(|o| o == "Softplus")
    );
    let e2e = export_v2_with_axes(
        &mv,
        &OnnxOptions { decode: true, half: true, max_det: 25, ..OnnxOptions::new(96) },
        DynamicAxes::BATCH,
    )
    .unwrap();
    assert!(
        e2e.outputs[0].dtype == "float"
            && e2e.ops.iter().any(|o| o == "Sqrt")
            && e2e.metadata["folo.onnx.iou_fusion_alpha"] == DEFAULT_IOU_FUSION_ALPHA.to_string()
    );
    mv.set_head_mode(HeadMode::O2m).unwrap();
    let dec =
        mv.to_onnx_with_axes(&OnnxOptions { decode: true, ..OnnxOptions::new(96) }, DynamicAxes::HW).unwrap();
    assert!(
        dec.outputs[0].shape == [dv(1), dp("anchors"), dv(8)] && !dec.ops.iter().any(|o| o == "Softplus")
    );
    let stale_keys = ["folo.onnx.max_det", "folo.onnx.iou_head", "folo.onnx.iou_fusion_alpha"];
    let r2 = v2_fused(v2_cfg("n", 4))
        .to_onnx(&OnnxOptions { metadata: e2e.metadata.clone(), ..OnnxOptions::new(64) })
        .unwrap();
    let r1 = m1.to_onnx(&OnnxOptions { metadata: e2e.metadata, ..OnnxOptions::new(64) }).unwrap();
    assert!(
        stale_keys.iter().all(|k| !r2.metadata.contains_key(*k) && !r1.metadata.contains_key(*k))
            && !r1.metadata.keys().any(|k| k.starts_with("folo.v2."))
    );

    let mut custom_cfg = v2_cfg("n", 3).with_head(HeadMode::O2o).with_iou_head(true);
    (custom_cfg.in_channels, custom_cfg.reg_max) = (1, 8);
    let custom_e2e = v2_fused(custom_cfg)
        .to_onnx(&OnnxOptions { decode: true, half: true, max_det: 300, ..OnnxOptions::new(64) })
        .unwrap();
    assert_eq!(
        (custom_e2e.outputs[0].shape.as_slice(), custom_e2e.outputs[0].dtype),
        ([1, 84, 6].map(dv).as_slice(), "float")
    );
    let (sp, tp) = (
        custom_e2e.ops.iter().position(|op| op == "Sqrt").unwrap(),
        custom_e2e.ops.iter().position(|op| op == "TopK").unwrap(),
    );
    assert!(sp < tp && custom_e2e.ops[sp..tp].iter().all(|op| op != "Cast"));

    // export_file & Detector wrapper metadata preservation
    let dir = TestDir::new("vision-onnx-v2-file");
    let mut mf_model =
        v2_model(v2_cfg("n", 3).with_head(HeadMode::O2o).with_iou_head(true).with_fullpad(true), Some(19));
    mf_model.set_classes(["cat", "dog", "bird"].map(String::from).to_vec()).unwrap();
    mf_model.set_imgsz(320);
    let (raw_p, fused_p) = (dir.join("u.folo"), dir.join("f.folo"));
    mf_model.save(&raw_p).unwrap();
    mf_model.export(&fused_p, folo_nn::io::FloatDType::F32).unwrap();
    let mf = ModelFile::open(&raw_p).unwrap();
    let opts_e2e = OnnxOptions { decode: true, max_det: 50, ..OnnxOptions::new(96) };
    let from_file = export_file_with_axes(&mf, &opts_e2e, DynamicAxes::ALL).unwrap();
    for (k, v) in [
        ("names", r#"{"0":"cat","1":"dog","2":"bird"}"#),
        ("folo.arch", "folo2-n"),
        ("folo.onnx.head", "o2o"),
        ("folo.onnx.outputs", "end2end"),
        ("folo.onnx.iou_head", "true"),
    ] {
        assert_eq!(from_file.metadata[k], v, "{k}");
    }
    let (mut det, _) = Detector::from_file(&mf, folo_nn::io::Purpose::Inference).unwrap();
    det.fuse().unwrap();
    assert_eq!(from_file.bytes, det.to_onnx_with_axes(&opts_e2e, DynamicAxes::ALL).unwrap().bytes);
    assert_eq!(
        from_file.bytes,
        export_file_with_axes(&ModelFile::open(&fused_p).unwrap(), &opts_e2e, DynamicAxes::ALL)
            .unwrap()
            .bytes
    );
    assert_eq!(
        export_file(&mf, &OnnxOptions { head: Some(HeadMode::O2m), ..OnnxOptions::new(96) })
            .unwrap()
            .outputs
            .len(),
        3
    );

    let det_v1 = Detector::from(m1);
    assert_eq!(
        export_detector(&det_v1, &OnnxOptions::new(64)).unwrap().bytes,
        export_detector_with_axes(&det_v1, &OnnxOptions::new(64), DynamicAxes::STATIC).unwrap().bytes
    );
    let o2m_p = dir.join("o2m.folo");
    v2_model(v2_cfg("n", 2), Some(23)).save(&o2m_p).unwrap();
    let file = ModelFile::open(&o2m_p).unwrap();
    let opts = OnnxOptions { head: Some(HeadMode::O2o), ..OnnxOptions::new(64) };
    assert!(matches!(export_file(&file, &opts), Err(Error::Config(_))));
    assert!(
        matches!(export_projected_file(&file, &OnnxOptions { half: true, ..opts }, DynamicAxes::ALL), Err(Error::Config(msg)) if msg.contains("requires an F32 graph"))
    );
}

#[test]
fn projected_neck_splits_each_weight_once_and_keeps_the_public_graph_contract() {
    let mut v1 = v1_model("n", 3);
    v1.fuse().unwrap();
    for m in [Detector::from(v1), Detector::from(v2_fused(v2_cfg("n", 3).with_plus(true)))] {
        let (mut opts, key) = (OnnxOptions::new(64), "folo.onnx.project_neck");
        opts.metadata.insert(key.into(), "stale".into());
        let plain = export_detector_with_axes(&m, &opts, DynamicAxes::ALL).unwrap();
        let split = export_projected(&m, &opts, DynamicAxes::ALL).unwrap();
        assert!(
            !plain.metadata.contains_key(key)
                && split.inputs == plain.inputs
                && split.outputs == plain.outputs
                && split.metadata[key] == "true"
        );
        let count = |g: &OnnxExport, op: &str| g.ops.iter().filter(|x| *x == op).count();
        for (op, delta) in [("Split", 2), ("Conv", 2), ("Add", 2), ("Resize", 0), ("Sigmoid", 0)] {
            assert_eq!(count(&split, op), count(&plain, op) + delta);
        }
        opts.half = true;
        assert!(matches!(export_projected(&m, &opts, DynamicAxes::ALL), Err(Error::Config(_))));
    }
}

// ---- Real onnx.checker + onnxruntime numerical parity helpers ----

pub(super) fn randomize_and_copy(
    cal: &dyn Module,
    dst: &dyn Module,
    seed: u64,
    with_fullpad: bool,
    warmup: impl FnOnce(),
) {
    let mut rng = CoreRng::seed(seed);
    for t in cal.named_tensors() {
        let n = &t.name;
        let (lo, hi) = if n.ends_with("bn.weight") {
            (0.4, 0.5)
        } else if n.ends_with("bn.bias") || (with_fullpad && n.contains("pad_p") && n.ends_with(".bias")) {
            (-0.1, 0.1)
        } else if n.ends_with("out.bias") || n.ends_with("iou_out.bias") {
            (-1.0, 1.0)
        } else if with_fullpad && n.contains("pad_p") && n.ends_with(".weight") {
            (-0.15, 0.15)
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
    let cfg = v1_head_cfg(scale, nc, head);
    let (cal, mut m) = (
        FoloModel::new(ModelConfig { bn_momentum: 0.999, ..cfg.clone() }).unwrap(),
        FoloModel::new(cfg).unwrap(),
    );
    let x =
        Tensor::rand_uniform([4, m.config().in_channels, 128, 128], 0., 1., &mut CoreRng::seed(seed + 500));
    randomize_and_copy(&cal, &m, seed, false, || {
        cal.forward(&x).unwrap();
    });
    m.fuse().unwrap();
    m
}

fn calibrated_v2(cfg: FoloV2Config, seed: u64, fuse: bool) -> FoloV2Model {
    let (cal, mut m) =
        (v2_model(FoloV2Config { bn_momentum: 0.999, ..cfg.clone() }, Some(seed)), v2_model(cfg, Some(seed)));
    let x =
        Tensor::rand_uniform([4, m.config().in_channels, 128, 128], 0., 1., &mut CoreRng::seed(seed + 1500));
    randomize_and_copy(&cal, &m, seed + 1000, true, || {
        cal.forward(&x).unwrap();
    });
    if fuse {
        m.fuse().unwrap();
    }
    m
}

pub(super) fn dump(dir: &Path, name: &str, t: &Tensor) -> Value {
    std::fs::write(dir.join(name), f32s(t).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    json!({ "file": name, "shape": t.dims() })
}

fn dump_o2o(
    dir: &Path,
    tag: &str,
    batch: usize,
    k: usize,
    pool_k: usize,
    want: Vec<f32>,
    pool: Vec<f32>,
) -> Value {
    let mut spec =
        dump(dir, &format!("{tag}-detections.f32"), &Tensor::from_vec(want, [batch, k, 6]).unwrap());
    spec["match"] = json!("rows");
    spec["pool"] =
        dump(dir, &format!("{tag}-pool.f32"), &Tensor::from_vec(pool, [batch, pool_k, 6]).unwrap());
    json!({ "detections": spec })
}

fn flat_dets(d: Vec<folo_vision::Detection>) -> impl Iterator<Item = f32> {
    d.into_iter().flat_map(|d| [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.score, d.class as f32])
}

fn ref_v1(out: &HeadOutput, head: HeadMode, decode: bool, max_det: usize, dir: &Path, tag: &str) -> Value {
    let _g = no_grad();
    if decode && head == HeadMode::O2o {
        let (nc, k) = (out.num_classes, max_det.min(out.num_anchors()));
        let pool_k = (k + 16).min(out.num_anchors());
        let sel = |lim| {
            let nms =
                NmsConfig { conf: f32::NEG_INFINITY, max_det: lim, multi_label: true, ..Default::default() };
            out.decode_images()
                .unwrap()
                .into_iter()
                .flat_map(|(b, s)| flat_dets(topk_detections(&b, &s, nc, &nms)).collect::<Vec<_>>())
                .collect()
        };
        dump_o2o(dir, tag, out.batch(), k, pool_k, sel(k), sel(pool_k))
    } else if decode {
        json!({ "detections": dump(dir, &format!("{tag}-detections.f32"), &out.decode().unwrap()) })
    } else {
        json!({ "box_raw": dump(dir, &format!("{tag}-box_raw.f32"), &out.box_raw), "cls_raw": dump(dir, &format!("{tag}-cls_raw.f32"), &out.cls_raw) })
    }
}

pub(super) fn ref_v2(out: &HeadOutputV2, decode: bool, max_det: usize, dir: &Path, tag: &str) -> Value {
    let _g = no_grad();
    let alpha = if out.iou_raw.is_some() { DEFAULT_IOU_FUSION_ALPHA } else { 0.0 };
    if decode && out.mode == HeadMode::O2o {
        let (nc, k) = (out.num_classes, max_det.min(out.num_anchors()));
        let pool_k = (k + 16).min(out.num_anchors() * nc);
        let nms = NmsConfig { conf: f32::NEG_INFINITY, max_det: k, multi_label: true, ..Default::default() };
        let (mut want_rows, mut pool_rows) = (Vec::new(), Vec::new());
        for (boxes, scores) in out.decode_images(alpha).unwrap() {
            want_rows.extend(flat_dets(topk_detections(&boxes, &scores, nc, &nms)));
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
            for (s, a, c) in pairs {
                let b = boxes[a];
                pool_rows.extend([b.x1, b.y1, b.x2, b.y2, s, c as f32]);
            }
        }
        dump_o2o(dir, tag, out.batch(), k, pool_k, want_rows, pool_rows)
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

pub(super) fn push_case(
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
    let mut case = json!({ "name": name, "model": format!("{name}.onnx"), "dtype": if opts.half { "float16" } else { "float32" }, "tolerance": tol.0, "mean_tolerance": tol.1, "inputs": inputs, "expected": expected });
    if opts.half && opts.decode {
        case["score_tolerance"] = json!(0.02);
    }
    cases.push(case);
}

pub(super) fn run_onnx_check(py: &std::path::Path, dir: &Path, cases: Vec<Value>) {
    let manifest = dir.join("manifest.json");
    std::fs::write(&manifest, serde_json::to_vec_pretty(&json!({ "cases": cases })).unwrap()).unwrap();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/parity/onnx_check.py");
    let o = Command::new(py).arg(&script).arg(&manifest).output().unwrap();
    let stdout = String::from_utf8_lossy(&o.stdout);
    let report: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("onnx_check.py failed ({e}): {stdout}\n{}", String::from_utf8_lossy(&o.stderr))
    });
    assert!(o.status.success() && report["ok"] == true, "ONNX parity failed: {report}");
}

#[test]
fn dynamic_axes_and_v2_match_folo_in_onnxruntime() {
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases, mut rng) = (TestDir::new("vision-onnx-v2"), Vec::new(), CoreRng::seed(77));
    let mut u = |dims: [usize; 4]| Tensor::rand_uniform(dims, 0.0, 1.0, &mut rng);

    let v1 = calibrated_v1("n", 5, 11, "o2m");
    let dec128 = OnnxOptions { decode: true, ..OnnxOptions::new(128) };
    let push_v1 = |cases: &mut Vec<Value>,
                   m: &FoloModel,
                   name: &str,
                   exp: &OnnxExport,
                   opts: &OnnxOptions,
                   xs: &[Tensor]| {
        push_case(cases, &dir, name, exp, opts, xs, |i, x| {
            let _g = no_grad();
            ref_v1(
                &m.forward(x).unwrap(),
                m.head_mode(),
                opts.decode,
                opts.max_det,
                &dir,
                &format!("{name}-{i}"),
            )
        });
    };
    for (name, axes, opts, xs) in [
        (
            "v1-dyn-batch-decoded",
            DynamicAxes::BATCH,
            dec128.clone(),
            vec![u([1, 3, 128, 128]), u([2, 3, 128, 128]), u([4, 3, 128, 128])],
        ),
        (
            "v1-dyn-hw-decoded",
            DynamicAxes::HW,
            OnnxOptions { batch: 2, ..dec128.clone() },
            vec![u([2, 3, 96, 96]), u([2, 3, 320, 320]), u([2, 3, 480, 640])],
        ),
        ("v1-dyn-all-decoded", DynamicAxes::ALL, dec128.clone(), vec![u([1, 3, 96, 128]), u([4, 3, 64, 96])]),
    ] {
        push_v1(&mut cases, &v1, name, &v1.to_onnx_with_axes(&opts, axes).unwrap(), &opts, &xs);
    }

    let model = Detector::from(v1);
    let exp = export_projected(&model, &dec128, DynamicAxes::ALL).unwrap();
    let Detector::V1(v1) = model else { unreachable!() };
    let mut probe = CoreRng::seed(91);
    let xs = [
        Tensor::rand_uniform([2, 3, 96, 128], 0., 1., &mut probe),
        Tensor::rand_uniform([1, 3, 64, 32], 0., 1., &mut probe),
    ];
    push_v1(&mut cases, &v1, "v1-projected", &exp, &dec128, &xs);

    let push_v2_exp = |cases: &mut Vec<Value>,
                       m: &FoloV2Model,
                       name: &str,
                       exp: &OnnxExport,
                       opts: &OnnxOptions,
                       xs: &[Tensor]| {
        push_case(cases, &dir, name, exp, opts, xs, |i, x| {
            let _g = no_grad();
            ref_v2(&m.forward(x).unwrap(), opts.decode, opts.max_det, &dir, &format!("{name}-{i}"))
        });
    };
    let push_v2 = |cases: &mut Vec<Value>,
                   m: &FoloV2Model,
                   name: &str,
                   axes: DynamicAxes,
                   opts: OnnxOptions,
                   xs: &[Tensor]| {
        push_v2_exp(cases, m, name, &m.to_onnx_with_axes(&opts, axes).unwrap(), &opts, xs);
    };

    let (v2_default, v2_xs) = (
        calibrated_v2(v2_cfg("n", 5), 21, true),
        [u([1, 3, 128, 128]), u([2, 3, 96, 160]), u([4, 3, 64, 64])],
    );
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

    let o2o_cfg = FoloV2Config { dfl_margin: 4, ..v2_cfg("n", 5) }
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_plus(true)
        .with_spd_stem(false)
        .with_fullpad(false);
    let (v2_o2o, v2_o2o_xs) = (calibrated_v2(o2o_cfg, 31, true), [u([1, 3, 128, 128]), u([2, 3, 128, 128])]);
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

    let v2_s = calibrated_v2(v2_cfg("s", 5).with_iou_head(true), 41, true);
    push_v2(
        &mut cases,
        &v2_s,
        "v2-s-iou-f32-decoded-dyn-hw",
        DynamicAxes::HW,
        dec128,
        &[u([1, 3, 96, 128]), u([1, 3, 128, 96])],
    );

    let mut custom_cfg = v2_cfg("n", 4).with_head(HeadMode::O2o).with_iou_head(true);
    (custom_cfg.in_channels, custom_cfg.reg_max) = (1, 8);
    let (v2_custom, custom_xs) =
        (calibrated_v2(custom_cfg, 51, true), [u([1, 1, 64, 64]), u([2, 1, 64, 96])]);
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

    let mut v2_ckpt = calibrated_v2(v2_cfg("n", 5).with_head(HeadMode::O2o).with_iou_head(true), 61, false);
    let ckpt_path = dir.join("v2-o2o-iou.folo");
    v2_ckpt.save(&ckpt_path).unwrap();
    v2_ckpt.fuse().unwrap();
    let ckpt_file = ModelFile::open(&ckpt_path).unwrap();
    let exp = export_file_with_axes(&ckpt_file, &e2e20, DynamicAxes::ALL).unwrap();
    push_v2_exp(&mut cases, &v2_ckpt, "v2-export-file-e2e", &exp, &e2e20, &v2_xs[..2]);

    let raw = OnnxOptions { head: Some(HeadMode::O2m), ..OnnxOptions::new(128) };
    let exp = export_projected_file(&ckpt_file, &raw, DynamicAxes::ALL).unwrap();
    v2_ckpt.set_head_mode(HeadMode::O2m).unwrap();
    push_v2_exp(&mut cases, &v2_ckpt, "v2-projected", &exp, &raw, &v2_xs[..2]);

    run_onnx_check(&py, &dir, cases);
}

/// A ConvNeXt backbone of the published layout, but small, so that the test files stay small.
fn small_convnext(widths: [usize; 4], seed: u64) -> V2Backbone {
    let mut rng = CoreRng::seed(seed);
    let spec = ConvNeXtSpec { name: "custom", dims: [8, 16, 24, 32], depths: [1, 1, 3, 1] };
    let backbone = ConvNeXtBackbone::new(spec, 3, widths, &mut Init::new(&mut rng)).unwrap();
    for blk in backbone.stages.iter().flat_map(|s| s.items()) {
        init::copy_(&blk.gamma, &Tensor::rand_uniform([blk.dim], 0.2, 0.6, &mut rng)).unwrap();
    }
    V2Backbone::ConvNeXt(Box::new(backbone))
}

/// `folo2-n` with a small ConvNeXt backbone, not fused.
pub(super) fn small_convnext_v2(seed: u64) -> FoloV2Model {
    let cfg = v2_cfg("n", 5).with_convnext_backbone(Some("convnext_t".into()));
    let mut m = v2_model(cfg, Some(seed));
    m.backbone = small_convnext(m.backbone.as_convnext().unwrap().out_channels, seed + 1);
    randomize_bn_params(&m, seed + 2, (0.4, 0.5), (-0.1, 0.1));
    m
}

#[test]
fn convnext_backbone_matches_folo_in_onnxruntime() {
    let (mut m, dir) = (small_convnext_v2(81), TestDir::new("vision-onnx-convnext"));
    m.fuse().unwrap();
    let raw = OnnxOptions::new(128);
    let exp = m.to_onnx_with_axes(&raw, DynamicAxes::ALL).unwrap();
    assert_eq!(exp.metadata["folo.v2.convnext_backbone"], "convnext_t");
    // One LayerNorm in the stem, the three downsamplers, the six blocks and at the end.
    assert_eq!(exp.ops.iter().filter(|op| *op == "Sqrt").count(), 11);
    let vit = v2_model(v2_cfg("n", 5).with_vit_backbone(Some("vit_t".into())), Some(83));
    assert!(matches!(vit.to_onnx_with_axes(&raw, DynamicAxes::ALL), Err(Error::Unsupported(_))));

    let Some(py) = python_or_skip() else { return };
    let xs = [rand_img_tensor(1, 128, 128, 84), rand_img_tensor(2, 64, 96, 85)];
    let mut cases = Vec::new();
    for (name, half, decode, axes) in [
        ("cnx-f32-raw-static", false, false, DynamicAxes::STATIC),
        ("cnx-f16-raw-static", true, false, DynamicAxes::STATIC),
        ("cnx-f32-decoded-dyn-all", false, true, DynamicAxes::ALL),
        ("cnx-f16-decoded-dyn-all", true, true, DynamicAxes::ALL),
    ] {
        let opts = OnnxOptions { half, decode, ..raw.clone() };
        let exp = m.to_onnx_with_axes(&opts, axes).unwrap();
        let xs = if axes == DynamicAxes::STATIC { &xs[..1] } else { &xs[..] };
        push_case(&mut cases, &dir, name, &exp, &opts, xs, |i, x| {
            let _g = no_grad();
            ref_v2(&m.forward(x).unwrap(), decode, opts.max_det, &dir, &format!("{name}-{i}"))
        });
    }
    run_onnx_check(&py, &dir, cases);
}

#[test]
fn convnext_classifier_trains_and_matches_folo_in_onnxruntime() {
    let mut cfg = ModelConfig::new_v2("n", 3).unwrap();
    cfg.convnext_backbone = Some("convnext_t".into());
    let head = ClassifyHeadConfig { embed: 48, dropout: 0.0 };
    let mut m = FoloClassifier::with_rng(&cfg, head, &mut CoreRng::seed(91)).unwrap();
    let ClassifierBackbone::V2(bb) = &mut m.backbone else { panic!("a folo2 classifier has a v2 backbone") };
    **bb = small_convnext(bb.as_convnext().unwrap().out_channels, 92);
    randomize_bn_params(&m, 93, (0.4, 0.5), (-0.1, 0.1));

    // The classifier reads P5 only, so just the projections to P2, P3 and P4 get no gradient.
    let loss =
        classification_loss(&m.forward(&rand_img_tensor(2, 64, 64, 94)).unwrap(), &[2, 0], 0.1).unwrap();
    let grads = loss.backward().unwrap();
    for (name, p) in m.named_parameters() {
        let grad = grads.get(&p).map(f32s).unwrap_or_default();
        assert!(grad.iter().all(|v| v.is_finite()), "{name}: the gradient is not finite");
        let peak = grad.iter().fold(0f32, |a, v| a.max(v.abs()));
        let unused = ["cnx_p2.", "cnx_p3.", "cnx_p4."].iter().any(|n| name.contains(n));
        assert_eq!(peak > 0.0, !unused, "{name}: peak gradient {peak}");
    }

    m.fuse().unwrap();
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases) = (TestDir::new("vision-onnx-convnext-classify"), Vec::new());
    let raw = OnnxOptions::new(64);
    let half = OnnxOptions { half: true, decode: true, dynamic: true, ..raw.clone() };
    let xs = [rand_img_tensor(1, 64, 64, 95), rand_img_tensor(2, 96, 64, 96)];
    for (name, opts, xs) in [("cnx-cls-raw", raw, &xs[..1]), ("cnx-cls-f16-probs-dyn", half, &xs[..])] {
        let exp = m.to_onnx(&opts).unwrap();
        push_case(&mut cases, &dir, name, &exp, &opts, xs, |i, x| {
            let _g = no_grad();
            let logits = m.forward(x).unwrap();
            let (key, t) =
                if opts.decode { ("probs", logits.softmax(1).unwrap()) } else { ("logits", logits) };
            json!({ key: dump(&dir, &format!("{name}-{i}.f32"), &t) })
        });
    }
    run_onnx_check(&py, &dir, cases);
}

#[test]
fn convnext_semantic_segmentation_matches_folo_in_onnxruntime() {
    // Its decoder also reads the backbone's P2.
    let detector = Detector::V2(Box::new(small_convnext_v2(101)));
    let mut m = FoloSemSegModel::from_detector(detector, 255, &mut CoreRng::seed(102)).unwrap();
    randomize_bn_params(&m, 103, (0.4, 0.5), (-0.1, 0.1));
    m.fuse().unwrap();
    let opts = OnnxOptions::new(64);
    let exp = m.to_onnx_with_axes(&opts, DynamicAxes::ALL).unwrap();
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases) = (TestDir::new("vision-onnx-convnext-semseg"), Vec::new());
    let xs = [rand_img_tensor(1, 64, 64, 104), rand_img_tensor(2, 96, 64, 105)];
    push_case(&mut cases, &dir, "cnx-semseg", &exp, &opts, &xs, |i, x| {
        let _g = no_grad();
        json!({ "logits": dump(&dir, &format!("cnx-semseg-{i}.f32"), &m.forward(x).unwrap()) })
    });
    run_onnx_check(&py, &dir, cases);
}
