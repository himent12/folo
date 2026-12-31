//! ONNX export of segmentation, pose and semantic segmentation models: graph structure, and parity with FOLO in
//! onnxruntime.

use folo_data::dataset::pose::KeypointLayout;
use folo_test_support::TestDir;
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::model::DetectorOutput;
use folo_vision::pose::{FoloPoseModel, decode_point};
use folo_vision::segment::FoloSegmentModel;
use folo_vision::semseg::FoloSemSegModel;
use serde_json::{Value, json};

use crate::onnx::{dump, push_case, randomize_and_copy, required, run_onnx_check};
use crate::*;

const CLASSES: usize = 3;

fn configs() -> [ModelConfig; 2] {
    let v2 = v2_cfg("n", CLASSES).with_iou_head(true).to_model_config().unwrap();
    [ModelConfig::new("n", CLASSES).unwrap(), v2]
}

fn images(dims: [usize; 4], seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, 0.0, 1.0, &mut CoreRng::seed(seed))
}

/// A fused model with varied weights and batch statistics that fit them. `new` builds it with a config.
fn calibrated<M: Module>(
    cfg: &ModelConfig,
    seed: u64,
    new: impl Fn(&ModelConfig) -> M,
    forward: impl Fn(&M, &Tensor),
) -> M {
    let (cal, m) = (new(&ModelConfig { bn_momentum: 0.999, ..cfg.clone() }), new(cfg));
    randomize_and_copy(&cal, &m, seed, false, || forward(&cal, &images([4, 3, 128, 128], seed + 500)));
    m
}

fn segment(cfg: &ModelConfig, seed: u64) -> FoloSegmentModel {
    let mut m = calibrated(
        cfg,
        seed,
        |c| FoloSegmentModel::new(c, &mut CoreRng::seed(0)).unwrap(),
        |m, x| drop(m.forward(x).unwrap()),
    );
    m.fuse().unwrap();
    m
}

fn pose(cfg: &ModelConfig, layout: &KeypointLayout, seed: u64) -> FoloPoseModel {
    let mut m = calibrated(
        cfg,
        seed,
        |c| FoloPoseModel::new(c, layout.clone(), &mut CoreRng::seed(0)).unwrap(),
        |m, x| drop(m.forward(x).unwrap()),
    );
    m.fuse().unwrap();
    m
}

fn semseg(cfg: &ModelConfig, seed: u64) -> FoloSemSegModel {
    let mut m = calibrated(
        cfg,
        seed,
        |c| FoloSemSegModel::new(c, &mut CoreRng::seed(0)).unwrap(),
        |m, x| drop(m.forward(x).unwrap()),
    );
    m.fuse().unwrap();
    m
}

fn layouts() -> [KeypointLayout; 2] {
    [
        KeypointLayout::new([5, 3], Some(vec![1, 0, 2, 4, 3])).unwrap(),
        KeypointLayout::new([4, 2], None).unwrap(),
    ]
}

fn outputs(e: &OnnxExport) -> Vec<(&str, Vec<Dim>)> {
    e.outputs.iter().map(|o| (o.name.as_str(), o.shape.clone())).collect()
}

#[test]
fn task_graphs_declare_their_outputs_and_metadata() {
    let (v, p) = (Dim::Value, |s: &str| Dim::Param(s.into()));
    let opts = OnnxOptions { height: 64, width: 96, ..OnnxOptions::new(64) };
    let decoded = OnnxOptions { decode: true, ..opts.clone() };
    for (cfg, iou) in configs().iter().zip([false, true]) {
        let seg = segment(cfg, 1);
        let raw = seg.to_onnx(&opts).unwrap();
        let mut want =
            vec![("box_raw", vec![v(1), v(64), v(126)]), ("cls_raw", vec![v(1), v(CLASSES), v(126)])];
        if iou {
            want.push(("iou_raw", vec![v(1), v(1), v(126)]));
        }
        want.push(("coef_raw", vec![v(1), v(32), v(126)]));
        want.push(("proto_out", vec![v(1), v(32), v(16), v(24)]));
        assert_eq!(outputs(&raw), want);
        assert_eq!(raw.metadata["folo.task"], "segment");
        assert!(raw.metadata["folo.config"].contains(r#""num_protos":32"#), "{:?}", raw.metadata);
        let dynamic = seg.to_onnx_with_axes(&decoded, DynamicAxes::ALL).unwrap();
        let out = outputs(&dynamic);
        assert_eq!((out[0].0, &out[0].1[2]), ("det_out", &v(4 + CLASSES + 32)));
        assert_eq!(out[1], ("proto_out", vec![p("batch"), v(32), p("proto_height"), p("proto_width")]));
        assert_eq!(out.len(), 2);

        for layout in layouts() {
            let model = pose(cfg, &layout, 2);
            let channels = layout.kpt_shape.iter().product();
            let raw = model.to_onnx(&opts).unwrap();
            assert_eq!(outputs(&raw).last().unwrap(), &("kpt_raw", vec![v(1), v(channels), v(126)]));
            assert_eq!(
                (raw.metadata["folo.task"].as_str(), raw.outputs.len()),
                ("pose", 3 + usize::from(iou))
            );
            assert!(raw.metadata["folo.config"].contains(r#""kpt_shape""#));
            let out = model.to_onnx(&decoded).unwrap();
            assert_eq!(outputs(&out), [("det_out", vec![v(1), v(126), v(4 + CLASSES + channels)])]);
        }
        // The detector alone exports as before.
        let plain = seg.detector.to_onnx(&opts).unwrap();
        assert_eq!((plain.outputs.len(), plain.metadata.get("folo.task")), (2 + usize::from(iou), None));
    }
    let unfused = FoloSegmentModel::new(&configs()[0], &mut CoreRng::seed(0)).unwrap();
    assert!(unfused.to_onnx(&opts).is_err());
}

#[test]
fn semantic_graphs_declare_their_output_and_metadata() {
    let (v, p) = (Dim::Value, |s: &str| Dim::Param(s.into()));
    let mut opts = OnnxOptions { height: 64, width: 96, ..OnnxOptions::new(64) };
    opts.metadata.insert("folo.classes".into(), "stale".into());
    opts.metadata.insert("note".into(), "kept".into());
    let decoded = OnnxOptions { decode: true, ..opts.clone() };
    for (cfg, stride) in configs().iter().zip([8, 4]) {
        let model = semseg(cfg, 1);
        let raw = model.to_onnx(&opts).unwrap();
        assert_eq!(outputs(&raw), [("logits", vec![v(1), v(CLASSES), v(64 / stride), v(96 / stride)])]);
        assert_eq!((raw.metadata["folo.task"].as_str(), raw.metadata["note"].as_str()), ("semseg", "kept"));
        // `names` and `folo.config` have the classes, so a value of the caller could only contradict them.
        assert!(!raw.metadata.contains_key("folo.classes"));
        let names: Value = serde_json::from_str(&raw.metadata["names"]).unwrap();
        assert_eq!(names["2"], json!(model.detector.classes()[2]));
        assert!(raw.metadata["folo.config"].contains(r#""ignore_index":255"#), "{:?}", raw.metadata);
        let any = model.to_onnx_with_axes(&opts, DynamicAxes::ALL).unwrap();
        let sides = [p("logits_height"), p("logits_width")];
        assert_eq!(outputs(&any)[0].1, [&[p("batch"), v(CLASSES)], &sides[..]].concat());
        let full = model.to_onnx(&decoded).unwrap();
        assert_eq!(outputs(&full), [("scores", vec![v(1), v(CLASSES), v(64), v(96)])]);
        // Nothing of the detection head is in the file.
        assert!(!raw.bytes.windows(5).any(|name| name == b"head."));
    }
    let unfused = FoloSemSegModel::new(&configs()[0], &mut CoreRng::seed(0)).unwrap();
    assert!(unfused.to_onnx(&opts).err().unwrap().to_string().contains("fused"));
}

/// The raw outputs of the detection head.
fn raw_head(out: &DetectorOutput, dir: &std::path::Path, tag: &str) -> Value {
    let mut map = json!({
        "box_raw": dump(dir, &format!("{tag}-box.f32"), &out.head.box_raw),
        "cls_raw": dump(dir, &format!("{tag}-cls.f32"), &out.head.cls_raw),
    });
    if let Some(iou) = &out.iou_raw {
        map["iou_raw"] = dump(dir, &format!("{tag}-iou.f32"), iou);
    }
    map
}

/// `scores`: logits upsampled by `factor` with half-pixel centers, then the softmax over the classes.
fn semantic_scores(logits: &Tensor, factor: usize) -> Tensor {
    let ([b, nc, h, w], z) = (<[usize; 4]>::try_from(logits.dims()).unwrap(), f32s(logits));
    let place = |i: usize, n: usize| {
        let at = ((i as f32 + 0.5) / factor as f32 - 0.5).clamp(0.0, n as f32 - 1.0);
        (at as usize, (at as usize + 1).min(n - 1), at.fract())
    };
    let (height, width) = (h * factor, w * factor);
    let mut out = vec![0.0; b * nc * height * width];
    for (i, y, x) in (0..b * height * width).map(|i| (i / (height * width), i / width % height, i % width)) {
        let ((y0, y1, t), (x0, x1, s)) = (place(y, h), place(x, w));
        let logit = |c: usize| {
            let at = |y: usize, x: usize| z[((i * nc + c) * h + y) * w + x];
            (at(y0, x0) * (1.0 - s) + at(y0, x1) * s) * (1.0 - t)
                + (at(y1, x0) * (1.0 - s) + at(y1, x1) * s) * t
        };
        let sum: f32 = (0..nc).map(|c| logit(c).exp()).sum();
        (0..nc).for_each(|c| out[((i * nc + c) * height + y) * width + x] = logit(c).exp() / sum);
    }
    Tensor::from_vec(out, [b, nc, height, width]).unwrap()
}

/// `det_out`: boxes, scores and the columns that `extra(image, anchor)` gives.
fn decoded(out: &DetectorOutput, columns: usize, extra: impl Fn(usize, usize) -> Vec<f32>) -> Tensor {
    let images = out.decode_images(DetectorOutput::default_iou_alpha()).unwrap();
    let mut rows = Vec::new();
    for (i, (boxes, scores)) in images.iter().enumerate() {
        for (a, b) in boxes.iter().enumerate() {
            rows.extend(b.to_array());
            rows.extend_from_slice(&scores[a * CLASSES..][..CLASSES]);
            rows.extend(extra(i, a));
        }
    }
    let shape = [images.len(), out.head.num_anchors(), 4 + CLASSES + columns];
    Tensor::from_vec(rows, shape).unwrap()
}

#[test]
fn task_graphs_match_folo_in_onnxruntime() {
    let Some(py) = onnx_python() else {
        let why = "no ONNX Python (set FOLO_ONNX_PYTHON or create the venv at D:/folo-venvs/onnx)";
        assert!(!required(), "FOLO_ONNX_REQUIRED is set but there is {why}");
        eprintln!("skipped: {why}");
        return;
    };
    let (dir, mut cases) = (TestDir::new("vision-onnx-tasks"), Vec::new());
    let fixed = OnnxOptions::new(64);
    let decode = OnnxOptions { decode: true, ..fixed.clone() };
    let half = OnnxOptions { half: true, ..decode.clone() };
    let one = [images([1, 3, 64, 64], 3)];
    let any = [images([1, 3, 64, 96], 4), images([3, 3, 96, 32], 5)];
    let runs = [
        ("raw", &fixed, DynamicAxes::STATIC, &one[..]),
        ("decoded", &decode, DynamicAxes::ALL, &any[..]),
        ("half", &half, DynamicAxes::STATIC, &one[..]),
    ];
    let _g = no_grad();
    for (version, cfg) in configs().iter().enumerate() {
        let seg = segment(cfg, 7 + version as u64);
        for (kind, opts, axes, xs) in runs {
            let name = format!("segment-v{}-{kind}", version + 1);
            let exp = seg.to_onnx_with_axes(opts, axes).unwrap();
            push_case(&mut cases, &dir, &name, &exp, opts, xs, |i, x| {
                let (out, tag) = (seg.forward(x).unwrap(), format!("{name}-{i}"));
                let coef = f32s(&out.coef_raw);
                let (m, n) = (out.coef_raw.dims()[1], out.coef_raw.dims()[2]);
                let mut map = if opts.decode {
                    let columns = |i: usize, a: usize| (0..m).map(|c| coef[(i * m + c) * n + a]).collect();
                    json!({ "det_out": dump(&dir, &format!("{tag}-det.f32"), &decoded(&out.detect, m, columns)) })
                } else {
                    let mut map = raw_head(&out.detect, &dir, &tag);
                    map["coef_raw"] = dump(&dir, &format!("{tag}-coef.f32"), &out.coef_raw);
                    map
                };
                map["proto_out"] = dump(&dir, &format!("{tag}-proto.f32"), &out.protos);
                map
            });
        }
        let model = semseg(cfg, 27 + version as u64);
        for (kind, opts, axes, xs) in runs {
            let name = format!("semseg-v{}-{kind}", version + 1);
            let exp = model.to_onnx_with_axes(opts, axes).unwrap();
            push_case(&mut cases, &dir, &name, &exp, opts, xs, |i, x| {
                let (out, tag) = (model.forward(x).unwrap(), format!("{name}-{i}"));
                if !opts.decode {
                    return json!({ "logits": dump(&dir, &format!("{tag}-logits.f32"), &out) });
                }
                let scores = semantic_scores(&out, x.dims()[3] / out.dims()[3]);
                json!({ "scores": dump(&dir, &format!("{tag}-scores.f32"), &scores) })
            });
        }
        let layout = &layouts()[version];
        let [k, d] = layout.kpt_shape;
        let model = pose(cfg, layout, 17 + version as u64);
        for (kind, opts, axes, xs) in runs {
            let name = format!("pose-v{}-{kind}", version + 1);
            let exp = model.to_onnx_with_axes(opts, axes).unwrap();
            push_case(&mut cases, &dir, &name, &exp, opts, xs, |i, x| {
                let (out, tag) = (model.forward(x).unwrap(), format!("{name}-{i}"));
                if !opts.decode {
                    let mut map = raw_head(&out.detect, &dir, &tag);
                    map["kpt_raw"] = dump(&dir, &format!("{tag}-kpt.f32"), &out.kpt_raw);
                    return map;
                }
                let (raw, anchors) = (f32s(&out.kpt_raw), &out.detect.head.anchors);
                let columns = |i: usize, a: usize| {
                    let at = |c: usize| raw[(i * k * d + c) * anchors.len() + a];
                    let keypoint = |j: usize| {
                        let [x, y] =
                            decode_point([at(j * d), at(j * d + 1)], anchors.point_px(a), anchors.strides[a]);
                        let v = (d == 3).then(|| 1.0 / (1.0 + (-at(j * d + 2)).exp()));
                        [x, y].into_iter().chain(v)
                    };
                    (0..k).flat_map(keypoint).collect()
                };
                json!({ "det_out": dump(&dir, &format!("{tag}-det.f32"), &decoded(&out.detect, k * d, columns)) })
            });
        }
    }
    run_onnx_check(&py, &dir, cases);
}
