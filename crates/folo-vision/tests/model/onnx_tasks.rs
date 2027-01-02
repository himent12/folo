//! ONNX export of oriented-box (OBB) and classifier models: graph structure and onnxruntime parity.

use std::path::Path;

use folo_test_support::TestDir;
use folo_vision::Error;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::export::onnx::OnnxOptions;
use folo_vision::export::onnx::proto::Dim;
use folo_vision::obb::{FoloObbModel, ObbNmsConfig, angle_from_logit, dist2rbox};
use serde_json::{Value, json};

use crate::onnx::{dump, push_case, python_or_skip, run_onnx_check};
use crate::*;

const CLASSES: usize = 3;

fn images(b: usize, h: usize, w: usize) -> Tensor {
    Tensor::rand_uniform([b, 3, h, w], 0.0, 1.0, &mut CoreRng::seed((b * h + w) as u64))
}

fn obb_cfg(v2: bool, o2o: bool) -> ModelConfig {
    let mut c = if v2 { ModelConfig::new_v2("n", CLASSES) } else { ModelConfig::new("n", CLASSES) }.unwrap();
    c.bn_momentum = 0.999;
    if o2o {
        c.head = "o2o".into();
    }
    c
}

fn make_obb(v2: bool, o2o: bool) -> FoloObbModel {
    let mut m = FoloObbModel::with_rng(&obb_cfg(v2, o2o), &mut CoreRng::seed(5)).unwrap();
    {
        let _g = no_grad();
        m.forward(&images(4, 96, 96)).unwrap();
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
        m.forward(&images(4, 96, 96)).unwrap();
    }
    m.fuse().unwrap();
    m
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
fn obb_and_classify_onnx_graphs_and_onnxruntime_parity() {
    let (v, p) = (Dim::Value, |s: &str| Dim::Param(s.into()));
    let mut open_obb = FoloObbModel::new(&obb_cfg(false, false)).unwrap();
    assert!(open_obb.to_onnx(&OnnxOptions::new(64)).is_err());
    open_obb.fuse().unwrap();
    assert!(matches!(open_obb.to_onnx(&OnnxOptions::new(70)), Err(Error::Config(_))));
    assert!(FoloClassifier::new(&obb_cfg(false, false)).unwrap().to_onnx(&OnnxOptions::new(64)).is_err());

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
            (probs.outputs[0].name.as_str(), probs.outputs[0].shape.as_slice(), probs.outputs[0].dtype),
            ("probs", [p("batch"), v(3)].as_slice(), "float")
        );
    }

    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases, _g) = (TestDir::new("vision-onnx-obb-cls"), Vec::new(), no_grad());
    let raw = OnnxOptions::new(64);
    let (dec, half, dyn_dec) = (
        OnnxOptions { decode: true, ..raw.clone() },
        OnnxOptions { half: true, decode: true, ..raw.clone() },
        OnnxOptions { dynamic: true, decode: true, ..raw.clone() },
    );
    let few = OnnxOptions { max_det: 10, ..dec.clone() };
    let one = [images(1, 64, 64)];
    let sizes = [images(1, 64, 64), images(2, 96, 64)];

    for (v2, r) in [
        (
            false,
            vec![
                (HeadMode::O2m, &half, &one[..]),
                (HeadMode::O2m, &dyn_dec, &sizes[..]),
                (HeadMode::O2o, &dyn_dec, &sizes[..]),
            ],
        ),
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
    run_onnx_check(&py, &dir, cases);
}
