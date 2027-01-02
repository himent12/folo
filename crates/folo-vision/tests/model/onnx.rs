//! ONNX export tests for independent [`DynamicAxes`], FOLO v1/v2, projected neck, and ConvNeXt models.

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

/// Returns `true` when `FOLO_ONNX_REQUIRED` is set to a non-zero value.
pub(super) fn required() -> bool {
    std::env::var("FOLO_ONNX_REQUIRED").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Locate the Python interpreter with `onnxruntime` installed, or skip unless `FOLO_ONNX_REQUIRED` is set.
pub(super) fn python_or_skip() -> Option<std::path::PathBuf> {
    let py = onnx_python();
    if py.is_none() {
        let why = "no ONNX Python (set FOLO_ONNX_PYTHON or FOLO_ONNX_VENV)";
        assert!(!required(), "FOLO_ONNX_REQUIRED is set but there is {why}");
        eprintln!("skipped: {why}");
    }
    py
}

/// Draw seeded uniform `[0, 1)` NCHW image inputs.
pub(super) fn rand_images(dims: [usize; 4], seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, 0.0, 1.0, &mut CoreRng::seed(seed))
}

/// Build, BN-calibrate via one warmup batch, and fuse a task model for ONNX parity testing.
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

/// Randomize BN/head/FullPad weights on `cal`, run `warmup` to populate BN stats, and copy all tensors to `dst`.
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

/// Write `t` as raw little-endian `f32` bytes under `dir/name` and return its manifest descriptor.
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
        let (nc, k, pk) = (
            out.num_classes,
            max_det.min(out.num_anchors()),
            (max_det.min(out.num_anchors()) + 16).min(out.num_anchors()),
        );
        let sel = |lim| {
            let nms =
                NmsConfig { conf: f32::NEG_INFINITY, max_det: lim, multi_label: true, ..Default::default() };
            out.decode_images()
                .unwrap()
                .into_iter()
                .flat_map(|(b, s)| flat_dets(topk_detections(&b, &s, nc, &nms)).collect::<Vec<_>>())
                .collect()
        };
        dump_o2o(dir, tag, out.batch(), k, pk, sel(k), sel(pk))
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
        let pk = (k + 16).min(out.num_anchors() * nc);
        let nms = NmsConfig { conf: f32::NEG_INFINITY, max_det: k, multi_label: true, ..Default::default() };
        let (mut want, mut pool) = (Vec::new(), Vec::new());
        for (boxes, scores) in out.decode_images(alpha).unwrap() {
            want.extend(flat_dets(topk_detections(&boxes, &scores, nc, &nms)));
            let mut anchors: Vec<_> = scores
                .chunks_exact(nc)
                .enumerate()
                .map(|(a, r)| (r.iter().copied().fold(f32::NEG_INFINITY, f32::max), a))
                .collect();
            anchors.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            anchors.truncate(pk.min(boxes.len()));
            let mut pairs: Vec<_> = anchors
                .iter()
                .flat_map(|&(_, a)| {
                    scores[a * nc..(a + 1) * nc].iter().enumerate().map(move |(c, &s)| (s, a, c))
                })
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            pairs.truncate(pk);
            for (s, a, c) in pairs {
                let b = boxes[a];
                pool.extend([b.x1, b.y1, b.x2, b.y2, s, c as f32]);
            }
        }
        dump_o2o(dir, tag, out.batch(), k, pk, want, pool)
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

/// Write an ONNX model, its inputs, and expected reference outputs into `dir` and append the test case to `cases`.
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

/// Invoke `bench/parity/onnx_check.py` against the written manifest and assert every case passes.
pub(super) fn run_onnx_check(py: &Path, dir: &Path, cases: Vec<Value>) {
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

fn small_convnext(widths: [usize; 4], seed: u64) -> V2Backbone {
    let mut rng = CoreRng::seed(seed);
    let bb = ConvNeXtBackbone::new(
        ConvNeXtSpec { name: "custom", dims: [8, 16, 24, 32], depths: [1, 1, 3, 1] },
        3,
        widths,
        &mut Init::new(&mut rng),
    )
    .unwrap();
    for blk in bb.stages.iter().flat_map(|s| s.items()) {
        init::copy_(&blk.gamma, &Tensor::rand_uniform([blk.dim], 0.2, 0.6, &mut rng)).unwrap();
    }
    V2Backbone::ConvNeXt(Box::new(bb))
}

/// Build a tiny custom ConvNeXt-backed [`FoloV2Model`] with randomized BN params for ONNX tests.
pub(super) fn small_convnext_v2(seed: u64) -> FoloV2Model {
    let mut m = v2_model(v2_cfg("n", 5).with_convnext_backbone(Some("convnext_t".into())), Some(seed));
    m.backbone = small_convnext(m.backbone.as_convnext().unwrap().out_channels, seed + 1);
    randomize_bn_params(&m, seed + 2, (0.4, 0.5), (-0.1, 0.1));
    m
}

#[test]
fn onnx_dynamic_axes_v2_variants_projected_neck_and_file_metadata() {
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
        m1.to_onnx(&OnnxOptions { dynamic: true, ..opts.clone() }).unwrap().bytes,
        m1.to_onnx_with_axes(&opts, DynamicAxes::ALL).unwrap().bytes
    );

    // Unfused error, v2 scales/variants/O2O+IoU/F16 Cast guard, metadata sanitization
    assert!(matches!(
        export_v2(&v2_model(v2_cfg("n", 3), None), &OnnxOptions::new(64)),
        Err(Error::Unsupported(_))
    ));
    let mut bad_m = v2_fused(v2_cfg("n", 3));
    bad_m.head.levels[0].box_branch.conv0 =
        WsQARepConv3x3::new(64, 48, &mut Init::new(&mut CoreRng::seed(1)));
    assert!(bad_m.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string().contains("head.box.p3.conv0"));

    for scale in ["n", "s", "x"] {
        let x = v2_fused(v2_cfg(scale, 5)).to_onnx(&OnnxOptions::new(64)).unwrap();
        assert!(
            x.metadata["folo.arch"] == format!("folo2-{scale}")
                && x.ops.iter().any(|o| o == "SpaceToDepth")
                && x.outputs.len() == 2
        );
    }
    let mv = v2_fused(
        v2_cfg("n", 4)
            .with_spd_stem(false)
            .with_fullpad(false)
            .with_plus(true)
            .with_iou_head(true)
            .with_head(HeadMode::O2o),
    );
    let raw = mv.to_onnx(&OnnxOptions::new(96)).unwrap();
    assert!(
        raw.outputs.len() == 3 && raw.outputs[2].name == "iou_raw" && raw.ops.iter().any(|o| o == "Softplus")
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
    let r1 = m1.to_onnx(&OnnxOptions { metadata: e2e.metadata, ..OnnxOptions::new(64) }).unwrap();
    assert!(
        !r1.metadata.contains_key("folo.onnx.iou_head")
            && !r1.metadata.keys().any(|k| k.starts_with("folo.v2."))
    );

    let mut ccfg = v2_cfg("n", 3).with_head(HeadMode::O2o).with_iou_head(true);
    (ccfg.in_channels, ccfg.reg_max) = (1, 8);
    let ce2e = v2_fused(ccfg)
        .to_onnx(&OnnxOptions { decode: true, half: true, max_det: 300, ..OnnxOptions::new(64) })
        .unwrap();
    let (sp, tp) = (
        ce2e.ops.iter().position(|op| op == "Sqrt").unwrap(),
        ce2e.ops.iter().position(|op| op == "TopK").unwrap(),
    );
    assert!(
        ce2e.outputs[0].shape == [1, 84, 6].map(dv)
            && sp < tp
            && ce2e.ops[sp..tp].iter().all(|op| op != "Cast")
    );

    // export_file, Detector wrapper, and projected neck op deltas
    let dir = TestDir::new("vision-onnx-v2-file");
    let mut mf_m =
        v2_model(v2_cfg("n", 3).with_head(HeadMode::O2o).with_iou_head(true).with_fullpad(true), Some(19));
    mf_m.set_classes(["cat", "dog", "bird"].map(String::from).to_vec()).unwrap();
    let raw_p = dir.join("u.folo");
    mf_m.save(&raw_p).unwrap();
    let (mf, opts_e2e) =
        (ModelFile::open(&raw_p).unwrap(), OnnxOptions { decode: true, max_det: 50, ..OnnxOptions::new(96) });
    let from_file = export_file_with_axes(&mf, &opts_e2e, DynamicAxes::ALL).unwrap();
    for (k, v) in [
        ("names", r#"{"0":"cat","1":"dog","2":"bird"}"#),
        ("folo.arch", "folo2-n"),
        ("folo.onnx.head", "o2o"),
        ("folo.onnx.outputs", "end2end"),
    ] {
        assert_eq!(from_file.metadata[k], v, "{k}");
    }
    let (mut det, _) = Detector::from_file(&mf, folo_nn::io::Purpose::Inference).unwrap();
    det.fuse().unwrap();
    assert_eq!(from_file.bytes, det.to_onnx_with_axes(&opts_e2e, DynamicAxes::ALL).unwrap().bytes);
    assert_eq!(
        export_file(&mf, &OnnxOptions { head: Some(HeadMode::O2m), ..OnnxOptions::new(96) })
            .unwrap()
            .outputs
            .len(),
        3
    );
    assert!(!export_detector(&Detector::from(m1), &OnnxOptions::new(64)).unwrap().bytes.is_empty());

    let o2m_p = dir.join("o2m.folo");
    v2_model(v2_cfg("n", 2), Some(23)).save(&o2m_p).unwrap();
    let f2 = ModelFile::open(&o2m_p).unwrap();
    let o2o_opts = OnnxOptions { head: Some(HeadMode::O2o), ..OnnxOptions::new(64) };
    assert!(matches!(export_file(&f2, &o2o_opts), Err(Error::Config(_))));
    assert!(matches!(
        export_projected_file(&f2, &OnnxOptions { half: true, ..o2o_opts }, DynamicAxes::ALL),
        Err(Error::Config(_))
    ));

    let mut v1_p = v1_model("n", 3);
    v1_p.fuse().unwrap();
    for m in [Detector::from(v1_p), Detector::from(v2_fused(v2_cfg("n", 3).with_plus(true)))] {
        let mut po = OnnxOptions::new(64);
        let (plain, split) = (
            export_detector_with_axes(&m, &po, DynamicAxes::ALL).unwrap(),
            export_projected(&m, &po, DynamicAxes::ALL).unwrap(),
        );
        assert!(
            split.inputs == plain.inputs
                && split.outputs == plain.outputs
                && split.metadata["folo.onnx.project_neck"] == "true"
        );
        let cnt = |g: &OnnxExport, op: &str| g.ops.iter().filter(|x| *x == op).count();
        for (op, d) in [("Split", 2), ("Conv", 2), ("Add", 2), ("Resize", 0)] {
            assert_eq!(cnt(&split, op), cnt(&plain, op) + d);
        }
        po.half = true;
        assert!(matches!(export_projected(&m, &po, DynamicAxes::ALL), Err(Error::Config(_))));
    }
}

#[test]
fn dynamic_axes_v2_and_convnext_match_folo_in_onnxruntime() {
    // ConvNeXt classifier gradient routing & ViT ONNX refusal always run (even without ONNX Python)
    let mut cnx_det = small_convnext_v2(81);
    cnx_det.fuse().unwrap();
    let raw128 = OnnxOptions::new(128);
    let cnx_exp = cnx_det.to_onnx_with_axes(&raw128, DynamicAxes::ALL).unwrap();
    assert!(
        cnx_exp.metadata["folo.v2.convnext_backbone"] == "convnext_t"
            && cnx_exp.ops.iter().filter(|op| *op == "Sqrt").count() == 11
    );
    assert!(matches!(
        v2_model(vit_cfg("n", 5, "vit_t"), Some(83)).to_onnx_with_axes(&raw128, DynamicAxes::ALL),
        Err(Error::Unsupported(_))
    ));

    let mut cls_cfg = ModelConfig::new_v2("n", 3).unwrap();
    cls_cfg.convnext_backbone = Some("convnext_t".into());
    let mut cls_m = FoloClassifier::with_rng(
        &cls_cfg,
        ClassifyHeadConfig { embed: 48, dropout: 0.0 },
        &mut CoreRng::seed(91),
    )
    .unwrap();
    let ClassifierBackbone::V2(bb) = &mut cls_m.backbone else { panic!("v2 backbone") };
    **bb = small_convnext(bb.as_convnext().unwrap().out_channels, 92);
    randomize_bn_params(&cls_m, 93, (0.4, 0.5), (-0.1, 0.1));
    let grads = classification_loss(&cls_m.forward(&rand_img_tensor(2, 64, 64, 94)).unwrap(), &[2, 0], 0.1)
        .unwrap()
        .backward()
        .unwrap();
    for (name, p) in cls_m.named_parameters() {
        let g = grads.get(&p).map(f32s).unwrap_or_default();
        assert!(
            g.iter().all(|v| v.is_finite())
                && (g.iter().fold(0f32, |a, v| a.max(v.abs())) > 0.0)
                    == !["cnx_p2.", "cnx_p3.", "cnx_p4."].iter().any(|n| name.contains(n)),
            "{name}"
        );
    }
    cls_m.fuse().unwrap();

    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases, mut rng) = (TestDir::new("vision-onnx-v2"), Vec::new(), CoreRng::seed(77));
    let mut u = |dims: [usize; 4]| Tensor::rand_uniform(dims, 0.0, 1.0, &mut rng);
    let dec128 = OnnxOptions { decode: true, ..raw128.clone() };

    // 1. V1 dynamic axes + projected neck
    let v1 = calibrated(
        &v1_head_cfg("n", 5, "o2m"),
        11,
        |c| FoloModel::new(c.clone()).unwrap(),
        |m, x| drop(m.forward(x).unwrap()),
        |m| m.fuse().unwrap(),
    );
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
            "v1-dyn-batch-dec",
            DynamicAxes::BATCH,
            dec128.clone(),
            vec![u([1, 3, 128, 128]), u([2, 3, 128, 128])],
        ),
        (
            "v1-dyn-hw-dec",
            DynamicAxes::HW,
            OnnxOptions { batch: 2, ..dec128.clone() },
            vec![u([2, 3, 96, 96]), u([2, 3, 320, 320])],
        ),
        ("v1-dyn-all-dec", DynamicAxes::ALL, dec128.clone(), vec![u([1, 3, 96, 128]), u([4, 3, 64, 96])]),
    ] {
        push_v1(&mut cases, &v1, name, &v1.to_onnx_with_axes(&opts, axes).unwrap(), &opts, &xs);
    }
    let det1 = Detector::from(v1);
    let exp_p1 = export_projected(&det1, &dec128, DynamicAxes::ALL).unwrap();
    let Detector::V1(v1) = det1 else { unreachable!() };
    push_v1(&mut cases, &v1, "v1-projected", &exp_p1, &dec128, &[u([2, 3, 96, 128]), u([1, 3, 64, 32])]);

    // 2. V2 static/dynamic/F16/O2O+IoU/s/c1r8/file/projected
    let cal_v2 = |cfg: FoloV2Config, seed: u64, fuse: bool| {
        let (cal, mut m) = (
            v2_model(FoloV2Config { bn_momentum: 0.999, ..cfg.clone() }, Some(seed)),
            v2_model(cfg, Some(seed)),
        );
        let x = Tensor::rand_uniform(
            [4, m.config().in_channels, 128, 128],
            0.,
            1.,
            &mut CoreRng::seed(seed + 1500),
        );
        randomize_and_copy(&cal, &m, seed + 1000, true, || drop(cal.forward(&x).unwrap()));
        if fuse {
            m.fuse().unwrap();
        }
        m
    };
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
    let (v2_def, v2_xs) = (cal_v2(v2_cfg("n", 5), 21, true), [u([1, 3, 128, 128]), u([2, 3, 96, 160])]);
    for (n, ax, o, xs) in [
        ("v2-n-f32-raw", DynamicAxes::STATIC, raw128.clone(), &v2_xs[..1]),
        ("v2-n-f16-raw", DynamicAxes::STATIC, OnnxOptions { half: true, ..raw128.clone() }, &v2_xs[..1]),
        ("v2-n-f32-dec", DynamicAxes::ALL, dec128.clone(), &v2_xs[..]),
        ("v2-n-f16-dec", DynamicAxes::ALL, OnnxOptions { half: true, ..dec128.clone() }, &v2_xs[..]),
    ] {
        push_v2(&mut cases, &v2_def, n, ax, o, xs);
    }

    let o2o_cfg = FoloV2Config { dfl_margin: 4, ..v2_cfg("n", 5) }
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_plus(true)
        .with_spd_stem(false)
        .with_fullpad(false);
    let (v2_o2o, e2e20) =
        (cal_v2(o2o_cfg, 31, true), OnnxOptions { decode: true, max_det: 20, ..raw128.clone() });
    for (n, ax, o, xs) in [
        ("v2-o2o-raw", DynamicAxes::BATCH, raw128.clone(), &[u([1, 3, 128, 128]), u([2, 3, 128, 128])][..]),
        ("v2-o2o-e2e", DynamicAxes::BATCH, e2e20.clone(), &[u([1, 3, 128, 128]), u([2, 3, 128, 128])][..]),
        ("v2-o2o-f16", DynamicAxes::ALL, OnnxOptions { half: true, ..e2e20.clone() }, &v2_xs[..]),
    ] {
        push_v2(&mut cases, &v2_o2o, n, ax, o, xs);
    }

    push_v2(
        &mut cases,
        &cal_v2(v2_cfg("s", 5).with_iou_head(true), 41, true),
        "v2-s-iou-hw",
        DynamicAxes::HW,
        dec128,
        &[u([1, 3, 96, 128]), u([1, 3, 128, 96])],
    );
    let mut ccfg = v2_cfg("n", 4).with_head(HeadMode::O2o).with_iou_head(true);
    (ccfg.in_channels, ccfg.reg_max) = (1, 8);
    let (v2_c, c_xs) = (cal_v2(ccfg, 51, true), [u([1, 1, 64, 64]), u([2, 1, 64, 96])]);
    for (n, half) in [("v2-c1r8-f32", false), ("v2-c1r8-f16", true)] {
        push_v2(
            &mut cases,
            &v2_c,
            n,
            DynamicAxes::ALL,
            OnnxOptions { decode: true, half, max_det: 300, ..OnnxOptions::new(96) },
            &c_xs,
        );
    }

    let mut v2_ckpt = cal_v2(v2_cfg("n", 5).with_head(HeadMode::O2o).with_iou_head(true), 61, false);
    let cp = dir.join("v2-o2o-iou.folo");
    v2_ckpt.save(&cp).unwrap();
    v2_ckpt.fuse().unwrap();
    let cf = ModelFile::open(&cp).unwrap();
    push_v2_exp(
        &mut cases,
        &v2_ckpt,
        "v2-file-e2e",
        &export_file_with_axes(&cf, &e2e20, DynamicAxes::ALL).unwrap(),
        &e2e20,
        &v2_xs,
    );
    let raw_o2m = OnnxOptions { head: Some(HeadMode::O2m), ..raw128.clone() };
    let exp_p2 = export_projected_file(&cf, &raw_o2m, DynamicAxes::ALL).unwrap();
    v2_ckpt.set_head_mode(HeadMode::O2m).unwrap();
    push_v2_exp(&mut cases, &v2_ckpt, "v2-projected", &exp_p2, &raw_o2m, &v2_xs);

    // 3. ConvNeXt detector + classifier + semseg
    let cnx_xs = [rand_img_tensor(1, 128, 128, 84), rand_img_tensor(2, 64, 96, 85)];
    for (n, half, decode, ax) in
        [("cnx-f32-raw", false, false, DynamicAxes::STATIC), ("cnx-f16-dec", true, true, DynamicAxes::ALL)]
    {
        push_v2(
            &mut cases,
            &cnx_det,
            n,
            ax,
            OnnxOptions { half, decode, ..raw128.clone() },
            if ax == DynamicAxes::STATIC { &cnx_xs[..1] } else { &cnx_xs[..] },
        );
    }
    let raw64 = OnnxOptions::new(64);
    let cls_xs = [rand_img_tensor(1, 64, 64, 95), rand_img_tensor(2, 96, 64, 96)];
    for (n, o, xs) in [
        ("cnx-cls-raw", raw64.clone(), &cls_xs[..1]),
        (
            "cnx-cls-f16",
            OnnxOptions { half: true, decode: true, dynamic: true, ..raw64.clone() },
            &cls_xs[..],
        ),
    ] {
        push_case(&mut cases, &dir, n, &cls_m.to_onnx(&o).unwrap(), &o, xs, |i, x| {
            let _g = no_grad();
            let l = cls_m.forward(x).unwrap();
            let (k, t) = if o.decode { ("probs", l.softmax(1).unwrap()) } else { ("logits", l) };
            json!({ k: dump(&dir, &format!("{n}-{i}.f32"), &t) })
        });
    }
    let mut ss_m = FoloSemSegModel::from_detector(
        Detector::V2(Box::new(small_convnext_v2(101))),
        255,
        &mut CoreRng::seed(102),
    )
    .unwrap();
    randomize_bn_params(&ss_m, 103, (0.4, 0.5), (-0.1, 0.1));
    ss_m.fuse().unwrap();
    push_case(
        &mut cases,
        &dir,
        "cnx-semseg",
        &ss_m.to_onnx_with_axes(&raw64, DynamicAxes::ALL).unwrap(),
        &raw64,
        &[rand_img_tensor(1, 64, 64, 104), rand_img_tensor(2, 96, 64, 105)],
        |i, x| {
            let _g = no_grad();
            json!({ "logits": dump(&dir, &format!("cnx-semseg-{i}.f32"), &ss_m.forward(x).unwrap()) })
        },
    );

    run_onnx_check(&py, &dir, cases);
}
