//! ONNX export of the oriented-box and classification models: the graph's inputs, outputs and metadata, and its values
//! in onnxruntime.

use folo_test_support::TestDir;
use folo_vision::Error;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{OnnxExport, OnnxOptions};
use folo_vision::obb::{FoloObbModel, angle_from_logit, dist2rbox};
use serde_json::{Value, json};
use std::path::Path;

use crate::onnx::{dump, push_case, python_or_skip, run_onnx_check};
use crate::*;

fn config(v2: bool, o2o: bool) -> ModelConfig {
    let mut c = if v2 { ModelConfig::new_v2("n", 3) } else { ModelConfig::new("n", 3) }.unwrap();
    // One pass over a batch sets the BatchNorm statistics.
    c.bn_momentum = 0.999;
    if o2o {
        c.head = "o2o".into();
    }
    c
}

fn images(b: usize, h: usize, w: usize) -> Tensor {
    Tensor::rand_uniform([b, 3, h, w], 0.0, 1.0, &mut CoreRng::seed((b * h + w) as u64))
}

fn obb(v2: bool, o2o: bool) -> FoloObbModel {
    let mut m = FoloObbModel::with_rng(&config(v2, o2o), &mut CoreRng::seed(5)).unwrap();
    let _g = no_grad();
    m.forward(&images(4, 96, 96)).unwrap();
    m.fuse().unwrap();
    m
}

fn classifier(v2: bool) -> FoloClassifier {
    let head = ClassifyHeadConfig { embed: 96, dropout: 0.5 };
    let mut m = FoloClassifier::with_rng(&config(v2, false), head, &mut CoreRng::seed(6)).unwrap();
    let _g = no_grad();
    m.forward(&images(4, 96, 96)).unwrap();
    m.fuse().unwrap();
    m
}

fn shape(e: &OnnxExport, i: usize) -> Vec<String> {
    let show = |d: &Dim| match d {
        Dim::Value(v) => v.to_string(),
        Dim::Param(p) => p.clone(),
    };
    e.outputs[i].shape.iter().map(show).collect()
}

#[test]
fn oriented_box_graphs_have_the_documented_outputs() {
    let mut open = FoloObbModel::new(&config(false, false)).unwrap();
    assert!(open.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string().contains("fuse"));
    open.fuse().unwrap();
    assert!(matches!(open.to_onnx(&OnnxOptions::new(70)), Err(Error::Config(_))));

    for v2 in [false, true] {
        let mut m = obb(v2, true);
        m.set_classes(["ship", "plane", "truck"].map(String::from).to_vec()).unwrap();
        let raw = m.to_onnx(&OnnxOptions::new(64)).unwrap();
        let names: Vec<_> = raw.outputs.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["box_raw", "cls_raw", "angle_raw"]);
        assert_eq!([0, 1, 2].map(|i| shape(&raw, i)[1].clone()), ["64", "3", "1"]);
        for (key, want) in [
            ("folo.task", "obb"),
            ("folo.fused", "true"),
            ("folo.onnx.outputs", "raw"),
            ("folo.onnx.head", "o2o"),
            ("folo.onnx.strides", "[8,16,32]"),
            ("names", r#"{"0":"ship","1":"plane","2":"truck"}"#),
        ] {
            assert_eq!(raw.metadata[key], want, "{key}");
        }
        let decode = OnnxOptions { decode: true, max_det: 20, ..OnnxOptions::new(64) };
        let e2e = m.to_onnx(&decode).unwrap();
        assert_eq!(
            (shape(&e2e, 0), e2e.outputs[0].name.as_str()),
            (["1", "20", "7"].map(String::from).to_vec(), "detections")
        );
        assert_eq!(e2e.metadata["folo.onnx.outputs"], "end2end");
        m.set_head_mode(HeadMode::O2m).unwrap();
        let dense = m.to_onnx(&OnnxOptions { dynamic: true, ..decode }).unwrap();
        assert_eq!(shape(&dense, 0), ["batch", "anchors", "8"]);
        assert_eq!(dense.metadata["folo.onnx.outputs"], "decoded");
    }
}

#[test]
fn classifier_graphs_have_the_documented_outputs() {
    let open = FoloClassifier::new(&config(false, false)).unwrap();
    assert!(open.to_onnx(&OnnxOptions::new(64)).err().unwrap().to_string().contains("fuse"));
    for v2 in [false, true] {
        let m = classifier(v2);
        let logits = m.to_onnx(&OnnxOptions { batch: 2, ..OnnxOptions::new(64) }).unwrap();
        assert_eq!(
            (logits.outputs[0].name.as_str(), shape(&logits, 0)),
            ("logits", vec!["2".into(), "3".into()])
        );
        assert_eq!(
            (logits.metadata["folo.task"].as_str(), logits.metadata["folo.onnx.outputs"].as_str()),
            ("classify", "raw")
        );
        let opts = OnnxOptions { decode: true, dynamic: true, half: true, ..OnnxOptions::new(64) };
        let probs = m.to_onnx(&opts).unwrap();
        assert_eq!(
            (probs.outputs[0].name.as_str(), shape(&probs, 0)),
            ("probs", vec!["batch".into(), "3".into()])
        );
        assert_eq!((probs.outputs[0].dtype, probs.metadata["folo.dtype"].as_str()), ("float", "F16"));
    }
}

/// What the graph of `m` must give for `x`.
fn obb_reference(m: &FoloObbModel, x: &Tensor, opts: &OnnxOptions, dir: &Path, tag: &str) -> Value {
    let _g = no_grad();
    let out = m.forward(x).unwrap();
    let raw =
        [("box_raw", &out.main.box_raw), ("cls_raw", &out.main.cls_raw), ("angle_raw", &out.main.angle_raw)];
    if !opts.decode {
        return raw.iter().map(|(n, t)| (n.to_string(), dump(dir, &format!("{tag}-{n}.f32"), t))).collect();
    }
    let [boxes, classes, angles] = raw.map(|(_, t)| f32_host(t));
    let (b, n, bins, nc) = (x.dims()[0], out.anchors.len(), out.reg_max, out.num_classes);
    let mut rows = Vec::new();
    for (i, a) in (0..b).flat_map(|i| (0..n).map(move |a| (i, a))) {
        let ltrb = std::array::from_fn(|side| {
            let logit = |k: usize| boxes[(i * 4 * bins + side * bins + k) * n + a];
            let (sum, mean) =
                (0..bins).fold((0.0, 0.0), |(s, m), k| (s + logit(k).exp(), m + k as f32 * logit(k).exp()));
            mean / sum
        });
        let turned = dist2rbox(
            ltrb,
            angle_from_logit(angles[i * n + a]),
            out.anchors.points[a],
            out.anchors.strides[a],
        );
        let scores = (0..nc).map(|c| 1.0 / (1.0 + (-classes[(i * nc + c) * n + a]).exp()));
        rows.push((turned.to_array(), scores.collect::<Vec<f32>>()));
    }
    let save = |name: &str, rows: Vec<f32>, width: usize| {
        let k = rows.len() / (b * width);
        dump(dir, &format!("{tag}-{name}.f32"), &Tensor::from_vec(rows, [b, k, width]).unwrap())
    };
    if m.head_mode() == HeadMode::O2m {
        let flat = rows.iter().flat_map(|(b, s)| b.iter().chain(s)).copied().collect();
        return json!({ "detections": save("dense", flat, 5 + nc) });
    }
    // The K best (box, class) pairs of the K best anchors, and every pair as the pool for ties at the end.
    let (mut want, mut pool) = (Vec::new(), Vec::new());
    for image in rows.chunks(n) {
        let k = opts.max_det.min(n);
        let best = |s: &[f32]| s.iter().copied().fold(0.0, f32::max);
        let mut anchors: Vec<_> = image.iter().collect();
        anchors.sort_by(|a, b| best(&b.1).total_cmp(&best(&a.1)));
        let pairs = |rows: &[&([f32; 5], Vec<f32>)]| -> Vec<[f32; 7]> {
            let row = |r: &([f32; 5], Vec<f32>), c: usize| {
                std::array::from_fn(|j| *r.0.get(j).unwrap_or(&[r.1[c], c as f32][j.saturating_sub(5)]))
            };
            let mut all: Vec<[f32; 7]> = rows.iter().flat_map(|r| (0..nc).map(move |c| row(r, c))).collect();
            all.sort_by(|a, b| b[5].total_cmp(&a[5]));
            all
        };
        want.extend(pairs(&anchors[..k])[..k].iter().flatten());
        pool.extend(pairs(&anchors).iter().flatten());
    }
    let mut spec = save("top", want, 7);
    spec["match"] = json!("rows");
    spec["pool"] = save("pool", pool, 7);
    json!({ "detections": spec })
}

#[test]
fn task_models_match_folo_in_onnxruntime() {
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases) = (TestDir::new("vision-onnx-tasks"), Vec::new());
    let raw = OnnxOptions::new(64);
    let decode = OnnxOptions { decode: true, ..raw.clone() };
    let dynamic = OnnxOptions { dynamic: true, ..decode.clone() };
    let half = OnnxOptions { half: true, ..decode.clone() };
    let one = [images(1, 64, 64)];
    let sizes = [images(1, 64, 64), images(2, 96, 64)];

    for (v2, o2o, opts, xs) in [
        (false, false, &raw, &one[..]),
        (false, false, &dynamic, &sizes),
        (false, false, &half, &one),
        (false, true, &dynamic, &sizes),
        (true, true, &raw, &one),
        (true, true, &OnnxOptions { max_det: 10, ..decode.clone() }, &one),
        (true, false, &decode, &one),
    ] {
        let (m, name) = (obb(v2, o2o), format!("obb{}", cases.len()));
        let e = m.to_onnx(opts).unwrap();
        push_case(&mut cases, &dir, &name, &e, opts, xs, |i, x| {
            obb_reference(&m, x, opts, &dir, &format!("{name}-{i}"))
        });
    }
    for (v2, opts, xs) in [
        (false, &raw, &one[..]),
        (false, &dynamic, &sizes),
        (false, &half, &one),
        (true, &raw, &one),
        (true, &dynamic, &sizes),
    ] {
        let (m, name) = (classifier(v2), format!("cls{}", cases.len()));
        let e = m.to_onnx(opts).unwrap();
        push_case(&mut cases, &dir, &name, &e, opts, xs, |i, x| {
            let _g = no_grad();
            let logits = m.forward(x).unwrap();
            let (key, t) =
                if opts.decode { ("probs", logits.softmax(1).unwrap()) } else { ("logits", logits) };
            json!({ key: dump(&dir, &format!("{name}-{i}.f32"), &t) })
        });
    }
    run_onnx_check(&py, &dir, cases);
}
