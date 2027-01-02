//! ONNX export of segmentation, pose, and semantic segmentation models: graph structure and onnxruntime parity.

use std::path::Path;

use folo_data::dataset::pose::KeypointLayout;
use folo_test_support::TestDir;
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::model::DetectorOutput;
use folo_vision::pose::{FoloPoseModel, decode_point};
use folo_vision::segment::FoloSegmentModel;
use folo_vision::semseg::FoloSemSegModel;
use serde_json::{Value, json};

use crate::onnx::{calibrated, dump, push_case, python_or_skip, rand_images, run_onnx_check};
use crate::*;

const CLASSES: usize = 3;

fn task_configs() -> [ModelConfig; 2] {
    [
        ModelConfig::new("n", CLASSES).unwrap(),
        v2_cfg("n", CLASSES).with_iou_head(true).to_model_config().unwrap(),
    ]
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
fn task_graphs_declare_documented_outputs_and_metadata() {
    let (v, p) = (Dim::Value, |s: &str| Dim::Param(s.into()));
    let mut opts = OnnxOptions { height: 64, width: 96, ..OnnxOptions::new(64) };
    opts.metadata.insert("folo.classes".into(), "stale".into());
    opts.metadata.insert("note".into(), "kept".into());
    let decoded = OnnxOptions { decode: true, ..opts.clone() };

    assert!(
        FoloSegmentModel::new(&task_configs()[0], &mut CoreRng::seed(0)).unwrap().to_onnx(&opts).is_err()
    );
    assert!(FoloSemSegModel::new(&task_configs()[0], &mut CoreRng::seed(0)).unwrap().to_onnx(&opts).is_err());

    for ((cfg, iou), stride) in task_configs().iter().zip([false, true]).zip([8, 4]) {
        let seg = calibrated(
            cfg,
            1,
            |c| FoloSegmentModel::new(c, &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        let raw = seg.to_onnx(&opts).unwrap();
        let mut want =
            vec![("box_raw", vec![v(1), v(64), v(126)]), ("cls_raw", vec![v(1), v(CLASSES), v(126)])];
        if iou {
            want.push(("iou_raw", vec![v(1), v(1), v(126)]));
        }
        want.extend([
            ("coef_raw", vec![v(1), v(32), v(126)]),
            ("proto_out", vec![v(1), v(32), v(16), v(24)]),
        ]);
        assert!(outputs(&raw) == want && raw.metadata["folo.task"] == "segment");
        let seg_dyn = seg.to_onnx_with_axes(&decoded, DynamicAxes::ALL).unwrap();
        let dout = outputs(&seg_dyn);
        assert_eq!(
            (dout[0].0, &dout[0].1[2], &dout[1]),
            (
                "det_out",
                &v(4 + CLASSES + 32),
                &("proto_out", vec![p("batch"), v(32), p("proto_height"), p("proto_width")])
            )
        );

        let layout = &layouts()[usize::from(iou)];
        let ch: usize = layout.kpt_shape.iter().product();
        let pm = calibrated(
            cfg,
            2,
            |c| FoloPoseModel::new(c, layout.clone(), &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        let praw = pm.to_onnx(&opts).unwrap();
        assert!(
            outputs(&praw).last().unwrap() == &("kpt_raw", vec![v(1), v(ch), v(126)])
                && praw.metadata["folo.task"] == "pose"
        );
        assert_eq!(
            outputs(&pm.to_onnx(&decoded).unwrap()),
            [("det_out", vec![v(1), v(126), v(4 + CLASSES + ch)])]
        );

        let ss = calibrated(
            cfg,
            1,
            |c| FoloSemSegModel::new(c, &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        let sraw = ss.to_onnx(&opts).unwrap();
        assert!(
            outputs(&sraw) == [("logits", vec![v(1), v(CLASSES), v(64 / stride), v(96 / stride)])]
                && sraw.metadata["note"] == "kept"
                && !sraw.metadata.contains_key("folo.classes")
                && !sraw.bytes.windows(5).any(|w| w == b"head.")
        );
        assert_eq!(
            outputs(&ss.to_onnx(&decoded).unwrap()),
            [("scores", vec![v(1), v(CLASSES), v(64), v(96)])]
        );
    }
}

fn raw_head(out: &DetectorOutput, dir: &Path, tag: &str) -> Value {
    let mut map = json!({ "box_raw": dump(dir, &format!("{tag}-box.f32"), &out.head.box_raw), "cls_raw": dump(dir, &format!("{tag}-cls.f32"), &out.head.cls_raw) });
    if let Some(iou) = &out.iou_raw {
        map["iou_raw"] = dump(dir, &format!("{tag}-iou.f32"), iou);
    }
    map
}

fn semantic_scores(logits: &Tensor, factor: usize) -> Tensor {
    let ([b, nc, h, w], z) = (<[usize; 4]>::try_from(logits.dims()).unwrap(), f32s(logits));
    let place = |i: usize, n: usize| {
        let at = ((i as f32 + 0.5) / factor as f32 - 0.5).clamp(0.0, n as f32 - 1.0);
        (at as usize, (at as usize + 1).min(n - 1), at.fract())
    };
    let (oh, ow) = (h * factor, w * factor);
    let mut out = vec![0.0; b * nc * oh * ow];
    for (i, y, x) in (0..b * oh * ow).map(|k| (k / (oh * ow), k / ow % oh, k % ow)) {
        let ((y0, y1, t), (x0, x1, s)) = (place(y, h), place(x, w));
        let logit = |c: usize| {
            let at = |yy, xx| z[((i * nc + c) * h + yy) * w + xx];
            (at(y0, x0) * (1. - s) + at(y0, x1) * s) * (1. - t) + (at(y1, x0) * (1. - s) + at(y1, x1) * s) * t
        };
        let sum: f32 = (0..nc).map(|c| logit(c).exp()).sum();
        (0..nc).for_each(|c| out[((i * nc + c) * oh + y) * ow + x] = logit(c).exp() / sum);
    }
    Tensor::from_vec(out, [b, nc, oh, ow]).unwrap()
}

fn decoded(out: &DetectorOutput, cols: usize, extra: impl Fn(usize, usize) -> Vec<f32>) -> Tensor {
    let imgs = out.decode_images(DetectorOutput::default_iou_alpha()).unwrap();
    let mut rows = Vec::new();
    for (i, (boxes, scores)) in imgs.iter().enumerate() {
        for (a, b) in boxes.iter().enumerate() {
            rows.extend(b.to_array());
            rows.extend_from_slice(&scores[a * CLASSES..][..CLASSES]);
            rows.extend(extra(i, a));
        }
    }
    Tensor::from_vec(rows, [imgs.len(), out.head.num_anchors(), 4 + CLASSES + cols]).unwrap()
}

#[test]
fn segment_pose_and_semseg_match_folo_in_onnxruntime() {
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases, _g) = (TestDir::new("vision-onnx-task-models"), Vec::new(), no_grad());
    let raw = OnnxOptions::new(64);
    let (dec, half) = (
        OnnxOptions { decode: true, ..raw.clone() },
        OnnxOptions { half: true, decode: true, ..raw.clone() },
    );
    let (one, any) =
        ([rand_images([1, 3, 64, 64], 3)], [rand_images([1, 3, 64, 96], 4), rand_images([3, 3, 96, 32], 5)]);
    let runs = [
        ("raw", &raw, DynamicAxes::STATIC, &one[..]),
        ("decoded", &dec, DynamicAxes::ALL, &any[..]),
        ("half", &half, DynamicAxes::STATIC, &one[..]),
    ];

    for (ver, cfg) in task_configs().iter().enumerate() {
        let seg = calibrated(
            cfg,
            7 + ver as u64,
            |c| FoloSegmentModel::new(c, &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        for (k, opts, ax, xs) in runs {
            let name = format!("seg-v{}-{k}", ver + 1);
            push_case(
                &mut cases,
                &dir,
                &name,
                &seg.to_onnx_with_axes(opts, ax).unwrap(),
                opts,
                xs,
                |i, x| {
                    let (out, tag) = (seg.forward(x).unwrap(), format!("{name}-{i}"));
                    let (coef, m, n) = (f32s(&out.coef_raw), out.coef_raw.dims()[1], out.coef_raw.dims()[2]);
                    let mut map = if opts.decode {
                        json!({ "det_out": dump(&dir, &format!("{tag}-det.f32"), &decoded(&out.detect, m, |bi, a| (0..m).map(|c| coef[(bi * m + c) * n + a]).collect())) })
                    } else {
                        let mut mp = raw_head(&out.detect, &dir, &tag);
                        mp["coef_raw"] = dump(&dir, &format!("{tag}-coef.f32"), &out.coef_raw);
                        mp
                    };
                    map["proto_out"] = dump(&dir, &format!("{tag}-proto.f32"), &out.protos);
                    map
                },
            );
        }
        let ss = calibrated(
            cfg,
            27 + ver as u64,
            |c| FoloSemSegModel::new(c, &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        for (k, opts, ax, xs) in runs {
            let name = format!("ss-v{}-{k}", ver + 1);
            push_case(&mut cases, &dir, &name, &ss.to_onnx_with_axes(opts, ax).unwrap(), opts, xs, |i, x| {
                let (out, tag) = (ss.forward(x).unwrap(), format!("{name}-{i}"));
                if opts.decode {
                    json!({ "scores": dump(&dir, &format!("{tag}-s.f32"), &semantic_scores(&out, x.dims()[3] / out.dims()[3])) })
                } else {
                    json!({ "logits": dump(&dir, &format!("{tag}-l.f32"), &out) })
                }
            });
        }
        let layout = &layouts()[ver];
        let [k, d] = layout.kpt_shape;
        let pm = calibrated(
            cfg,
            17 + ver as u64,
            |c| FoloPoseModel::new(c, layout.clone(), &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        for (kind, opts, ax, xs) in runs {
            let name = format!("pose-v{}-{kind}", ver + 1);
            push_case(&mut cases, &dir, &name, &pm.to_onnx_with_axes(opts, ax).unwrap(), opts, xs, |i, x| {
                let (out, tag) = (pm.forward(x).unwrap(), format!("{name}-{i}"));
                if !opts.decode {
                    let mut mp = raw_head(&out.detect, &dir, &tag);
                    mp["kpt_raw"] = dump(&dir, &format!("{tag}-k.f32"), &out.kpt_raw);
                    return mp;
                }
                let (raw_k, anc) = (f32s(&out.kpt_raw), &out.detect.head.anchors);
                json!({ "det_out": dump(&dir, &format!("{tag}-det.f32"), &decoded(&out.detect, k * d, |bi, a| {
                    let at = |c| raw_k[(bi * k * d + c) * anc.len() + a];
                    (0..k).flat_map(|j| {
                        let [px, py] = decode_point([at(j * d), at(j * d + 1)], anc.point_px(a), anc.strides[a]);
                        [px, py].into_iter().chain((d == 3).then(|| 1. / (1. + (-at(j * d + 2)).exp())))
                    }).collect()
                })) })
            });
        }
    }

    run_onnx_check(&py, &dir, cases);
}
