//! ONNX export of segmentation and pose models: graph structure, and parity with FOLO in onnxruntime.

use folo_data::dataset::pose::KeypointLayout;
use folo_test_support::TestDir;
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::model::DetectorOutput;
use folo_vision::pose::{FoloPoseModel, decode_point};
use folo_vision::segment::FoloSegmentModel;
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
