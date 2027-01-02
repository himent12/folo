//! ONNX export of task models (OBB, classify, segment, pose, semseg, depth): graph structure and
//! onnxruntime numerical parity.

use std::path::Path;

use folo_data::dataset::pose::KeypointLayout;
use folo_test_support::TestDir;
use folo_vision::Error;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::depth::{DepthRange, FoloDepthModel, depth_loss};
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::model::{Detector, DetectorOutput};
use folo_vision::obb::{FoloObbModel, ObbNmsConfig, angle_from_logit, dist2rbox};
use folo_vision::pose::{FoloPoseModel, decode_point};
use folo_vision::segment::FoloSegmentModel;
use folo_vision::semseg::FoloSemSegModel;
use serde_json::{Value, json};

use crate::onnx::{
    calibrated, dump, push_case, python_or_skip, rand_images, run_onnx_check, small_convnext_v2,
};
use crate::*;

const CLASSES: usize = 3;

fn task_configs() -> [ModelConfig; 2] {
    [
        ModelConfig::new("n", CLASSES).unwrap(),
        v2_cfg("n", CLASSES).with_iou_head(true).to_model_config().unwrap(),
    ]
}

fn obb_cfg(v2: bool, o2o: bool) -> ModelConfig {
    let mut c = if v2 { ModelConfig::new_v2("n", CLASSES) } else { ModelConfig::new("n", CLASSES) }.unwrap();
    c.bn_momentum = 0.999;
    if o2o {
        c.head = "o2o".into();
    }
    c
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

fn make_obb(v2: bool, o2o: bool) -> FoloObbModel {
    let mut m = FoloObbModel::with_rng(&obb_cfg(v2, o2o), &mut CoreRng::seed(5)).unwrap();
    {
        let _g = no_grad();
        m.forward(&rand_images([4, 3, 96, 96], 5)).unwrap();
    }
    m.fuse().unwrap();
    m
}

fn make_cls(v2: bool) -> FoloClassifier {
    let mut m = FoloClassifier::with_rng(
        &obb_cfg(v2, false),
        ClassifyHeadConfig { embed: 96, dropout: 0.5 },
        &mut CoreRng::seed(6),
    )
    .unwrap();
    {
        let _g = no_grad();
        m.forward(&rand_images([4, 3, 96, 96], 6)).unwrap();
    }
    m.fuse().unwrap();
    m
}

#[test]
fn task_graphs_declare_documented_outputs_and_metadata() {
    let (v, p) = (Dim::Value, |s: &str| Dim::Param(s.into()));
    let mut opts = OnnxOptions { height: 64, width: 96, ..OnnxOptions::new(64) };
    opts.metadata.insert("folo.classes".into(), "stale".into());
    opts.metadata.insert("note".into(), "kept".into());
    let decoded = OnnxOptions { decode: true, ..opts.clone() };

    // Unfused/invalid guards
    let mut open_obb = FoloObbModel::new(&obb_cfg(false, false)).unwrap();
    assert!(open_obb.to_onnx(&OnnxOptions::new(64)).is_err());
    open_obb.fuse().unwrap();
    assert!(matches!(open_obb.to_onnx(&OnnxOptions::new(70)), Err(Error::Config(_))));
    assert!(FoloClassifier::new(&obb_cfg(false, false)).unwrap().to_onnx(&OnnxOptions::new(64)).is_err());
    assert!(
        FoloSegmentModel::new(&task_configs()[0], &mut CoreRng::seed(0)).unwrap().to_onnx(&opts).is_err()
    );
    assert!(FoloSemSegModel::new(&task_configs()[0], &mut CoreRng::seed(0)).unwrap().to_onnx(&opts).is_err());

    // OBB & Classify graph outputs + metadata
    for v2 in [false, true] {
        let mut m = make_obb(v2, true);
        m.set_classes(["ship", "plane", "truck"].map(String::from).to_vec()).unwrap();
        let raw = m.to_onnx(&OnnxOptions::new(64)).unwrap();
        assert_eq!(
            raw.outputs.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(),
            ["box_raw", "cls_raw", "angle_raw"]
        );
        assert_eq!(
            (raw.metadata["folo.task"].as_str(), raw.metadata["folo.onnx.head"].as_str()),
            ("obb", "o2o")
        );
        let e2e = m.to_onnx(&OnnxOptions { decode: true, max_det: 20, ..OnnxOptions::new(64) }).unwrap();
        assert_eq!(
            (e2e.outputs[0].shape.as_slice(), e2e.metadata["folo.onnx.outputs"].as_str()),
            ([v(1), v(20), v(7)].as_slice(), "end2end")
        );
        m.set_head_mode(HeadMode::O2m).unwrap();
        let dense = m.to_onnx(&OnnxOptions { decode: true, dynamic: true, ..OnnxOptions::new(64) }).unwrap();
        assert_eq!(dense.outputs[0].shape, [p("batch"), p("anchors"), v(8)]);

        let cm = make_cls(v2);
        let logits = cm.to_onnx(&OnnxOptions { batch: 2, ..OnnxOptions::new(64) }).unwrap();
        assert_eq!(
            (
                logits.outputs[0].name.as_str(),
                logits.outputs[0].shape.as_slice(),
                logits.metadata["folo.task"].as_str()
            ),
            ("logits", [v(2), v(3)].as_slice(), "classify")
        );
        let probs = cm
            .to_onnx(&OnnxOptions { decode: true, dynamic: true, half: true, ..OnnxOptions::new(64) })
            .unwrap();
        assert_eq!(
            (probs.outputs[0].name.as_str(), probs.outputs[0].shape.as_slice(), probs.outputs[0].dtype,),
            ("probs", [p("batch"), v(3)].as_slice(), "float")
        );
    }

    // Segment, Pose, SemSeg graph outputs + metadata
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

fn obb_ref(m: &FoloObbModel, x: &Tensor, opts: &OnnxOptions, dir: &Path, tag: &str) -> Value {
    let out = m.forward(x).unwrap();
    let raw =
        [("box_raw", &out.main.box_raw), ("cls_raw", &out.main.cls_raw), ("angle_raw", &out.main.angle_raw)];
    if !opts.decode {
        return raw.iter().map(|(n, t)| (n.to_string(), dump(dir, &format!("{tag}-{n}.f32"), t))).collect();
    }
    let [boxes, classes, angles] = raw.map(|(_, t)| f32_host(t));
    let (b, n, bins, nc) = (x.dims()[0], out.anchors.len(), out.reg_max, out.num_classes);
    let rows: Vec<_> = (0..b)
        .flat_map(|i| (0..n).map(move |a| (i, a)))
        .map(|(i, a)| {
            let ltrb = std::array::from_fn(|side| {
                let (sum, mean) = (0..bins).fold((0., 0.), |(s, m), k| {
                    let e = boxes[(i * 4 * bins + side * bins + k) * n + a].exp();
                    (s + e, m + k as f32 * e)
                });
                mean / sum
            });
            let r = dist2rbox(
                ltrb,
                angle_from_logit(angles[i * n + a]),
                out.anchors.points[a],
                out.anchors.strides[a],
            );
            (
                r.to_array(),
                (0..nc).map(|c| 1. / (1. + (-classes[(i * nc + c) * n + a]).exp())).collect::<Vec<f32>>(),
            )
        })
        .collect();
    let save = |name: &str, v: Vec<f32>, w: usize| {
        let rows = v.len() / (b * w);
        dump(dir, &format!("{tag}-{name}.f32"), &Tensor::from_vec(v, [b, rows, w]).unwrap())
    };
    if m.head_mode() == HeadMode::O2m {
        return json!({ "detections": save("dense", rows.iter().flat_map(|(b, s)| b.iter().chain(s)).copied().collect(), 5 + nc) });
    }
    let row = |r: &([f32; 5], Vec<f32>), c: usize| [r.0[0], r.0[1], r.0[2], r.0[3], r.0[4], r.1[c], c as f32];
    let all = ObbNmsConfig { conf: 0.0, multi_label: true, max_det: opts.max_det, ..Default::default() };
    let (mut want, mut pool) = (Vec::new(), Vec::new());
    for ((im, dets), (bs, _)) in
        rows.chunks(n).zip(out.detections(&all).unwrap()).zip(out.decode_images().unwrap())
    {
        for d in dets {
            want.extend(row(&im[bs.iter().position(|b| *b == d.bbox).unwrap()], d.class as usize));
        }
        pool.extend(im.iter().flat_map(|r| (0..nc).flat_map(move |c| row(r, c))));
    }
    let mut spec = save("top", want, 7);
    (spec["match"], spec["pool"]) = (json!("rows"), save("pool", pool, 7));
    json!({ "detections": spec })
}

#[test]
fn all_task_models_match_folo_in_onnxruntime() {
    // ConvNeXt depth training gradient check runs even without ONNX Python
    let range = DepthRange { min_depth: 0.5, max_depth: 12.0 };
    let mut cnx_depth = FoloDepthModel::from_detector(
        Detector::V2(Box::new(small_convnext_v2(111))),
        range,
        &mut CoreRng::seed(112),
    )
    .unwrap();
    randomize_bn_params(&cnx_depth, 113, (0.4, 0.5), (-0.1, 0.1));
    let pred = cnx_depth.forward(&rand_images([2, 3, 64, 64], 114)).unwrap();
    let truth = Tensor::rand_uniform([2, 1, 16, 16], 1.0, 9.0, &mut CoreRng::seed(115));
    let grads = depth_loss(&pred, &truth, &range, &Default::default()).unwrap().total.backward().unwrap();
    for (name, p) in cnx_depth.named_parameters() {
        let g = grads.get(&p).map(f32s).unwrap_or_default();
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|&v| v != 0.0), "{name}");
    }
    cnx_depth.fuse().unwrap();

    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases, _g) = (TestDir::new("vision-onnx-all-tasks"), Vec::new(), no_grad());
    let raw = OnnxOptions::new(64);
    let (dec, half, dyn_dec, half_raw) = (
        OnnxOptions { decode: true, ..raw.clone() },
        OnnxOptions { half: true, decode: true, ..raw.clone() },
        OnnxOptions { dynamic: true, decode: true, ..raw.clone() },
        OnnxOptions { half: true, ..raw.clone() },
    );
    let (one, any) =
        ([rand_images([1, 3, 64, 64], 3)], [rand_images([1, 3, 64, 96], 4), rand_images([3, 3, 96, 32], 5)]);
    let runs = [
        ("raw", &raw, DynamicAxes::STATIC, &one[..]),
        ("decoded", &dec, DynamicAxes::ALL, &any[..]),
        ("half", &half, DynamicAxes::STATIC, &one[..]),
    ];

    // 1. OBB & Classify
    let few = OnnxOptions { max_det: 10, ..dec.clone() };
    let sizes = [rand_images([1, 3, 64, 64], 1), rand_images([2, 3, 96, 64], 2)];
    for (v2, r) in [
        (false, vec![(HeadMode::O2m, &half, &one[..]), (HeadMode::O2o, &dyn_dec, &sizes[..])]),
        (
            true,
            vec![
                (HeadMode::O2o, &raw, &one[..]),
                (HeadMode::O2o, &few, &one[..]),
                (HeadMode::O2m, &dec, &one[..]),
            ],
        ),
    ] {
        let mut m = make_obb(v2, true);
        for (mode, opts, xs) in r {
            m.set_head_mode(mode).unwrap();
            let name = format!("obb{}", cases.len());
            push_case(&mut cases, &dir, &name, &m.to_onnx(opts).unwrap(), opts, xs, |i, x| {
                obb_ref(&m, x, opts, &dir, &format!("{name}-{i}"))
            });
        }
    }
    for (v2, opts, xs) in [(false, &half, &one[..]), (true, &raw, &one[..]), (true, &dyn_dec, &sizes[..])] {
        let m = make_cls(v2);
        let name = format!("cls{}", cases.len());
        push_case(&mut cases, &dir, &name, &m.to_onnx(opts).unwrap(), opts, xs, |i, x| {
            let l = m.forward(x).unwrap();
            let (k, t) = if opts.decode { ("probs", l.softmax(1).unwrap()) } else { ("logits", l) };
            json!({ k: dump(&dir, &format!("{name}-{i}.f32"), &t) })
        });
    }

    // 2. Segment, SemSeg, Pose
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

    // 3. Depth (v1, v2+mHC, ConvNeXt)
    for (ver, cfg) in
        [ModelConfig::new("n", 1).unwrap(), v2_cfg("n", 1).with_mhc_neck(true).to_model_config().unwrap()]
            .iter()
            .enumerate()
    {
        let m = calibrated(
            cfg,
            27 + ver as u64,
            |c| FoloDepthModel::new(c, range, &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        for (kind, opts, ax, xs) in [
            ("dynamic", &raw, DynamicAxes::ALL, &any[..]),
            ("half", &half_raw, DynamicAxes::STATIC, &one[..]),
        ] {
            let name = format!("depth-v{}-{kind}", ver + 1);
            push_case(
                &mut cases,
                &dir,
                &name,
                &m.to_onnx_with_axes(opts, ax).unwrap(),
                opts,
                xs,
                |i, x| json!({ "depth": dump(&dir, &format!("{name}-{i}.f32"), &m.forward(x).unwrap()) }),
            );
        }
    }
    for (name, opts, ax, xs) in [
        ("cnx-depth-dyn", &raw, DynamicAxes::ALL, &any[..]),
        ("cnx-depth-f16", &half_raw, DynamicAxes::STATIC, &one[..]),
    ] {
        push_case(
            &mut cases,
            &dir,
            name,
            &cnx_depth.to_onnx_with_axes(opts, ax).unwrap(),
            opts,
            xs,
            |i, x| json!({ "depth": dump(&dir, &format!("{name}-{i}.f32"), &cnx_depth.forward(x).unwrap()) }),
        );
    }

    run_onnx_check(&py, &dir, cases);
}
