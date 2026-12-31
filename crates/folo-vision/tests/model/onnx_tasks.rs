//! ONNX export of the oriented-box and classification models: the graph's inputs, outputs and metadata, and its values
//! in onnxruntime.

use folo_test_support::TestDir;
use folo_vision::Error;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::export::onnx::proto::Dim;
use folo_vision::export::onnx::{OnnxExport, OnnxOptions};
use folo_vision::obb::{FoloObbModel, ObbNmsConfig, angle_from_logit, dist2rbox};
use serde_json::{Value, json};
use std::path::Path;

use crate::onnx::{dump, push_case, python_or_skip, run_onnx_check};
use crate::*;

fn config(v2: bool, o2o: bool) -> ModelConfig {
    let mut c = if v2 { ModelConfig::new_v2("n", 3) } else { ModelConfig::new("n", 3) }.unwrap();
    // One pass over a batch sets the BatchNorm statistics. A small batch gives some channels almost no variance, and
    // outputs far from those of a trained model.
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
    // FOLO's own selection. Its boxes are canonical and the graph's are as predicted, so look each one's anchor up.
    // Every (box, class) pair is in the pool, for ties at the end of the list.
    let row = |r: &([f32; 5], Vec<f32>), c: usize| {
        let [cx, cy, w, h, angle] = r.0;
        [cx, cy, w, h, angle, r.1[c], c as f32]
    };
    let all = ObbNmsConfig { conf: 0.0, multi_label: true, max_det: opts.max_det, ..ObbNmsConfig::default() };
    let (mut want, mut pool) = (Vec::new(), Vec::new());
    for ((image, dets), (boxes, _)) in
        rows.chunks(n).zip(out.detections(&all).unwrap()).zip(out.decode_images().unwrap())
    {
        assert_eq!(dets.len(), opts.max_det.min(n));
        for d in dets {
            let anchor = boxes.iter().position(|b| *b == d.bbox).unwrap();
            want.extend(row(&image[anchor], d.class as usize));
        }
        pool.extend(image.iter().flat_map(|r| (0..nc).flat_map(move |c| row(r, c))));
    }
    let mut spec = save("top", want, 7);
    spec["match"] = json!("rows");
    spec["pool"] = save("pool", pool, 7);
    json!({ "detections": spec })
}

#[test]
fn oriented_box_models_match_folo_in_onnxruntime() {
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases) = (TestDir::new("vision-onnx-obb"), Vec::new());
    let raw = OnnxOptions::new(64);
    let decode = OnnxOptions { decode: true, ..raw.clone() };
    let dynamic = OnnxOptions { dynamic: true, ..decode.clone() };
    let half = OnnxOptions { half: true, ..decode.clone() };
    let few = OnnxOptions { max_det: 10, ..decode.clone() };
    let one = [images(1, 64, 64)];
    let sizes = [images(1, 64, 64), images(2, 96, 64)];
    let (one, sizes) = (&one[..], &sizes[..]);

    // A model with both heads, so that each family is built once.
    use HeadMode::{O2m, O2o};
    for (v2, runs) in [
        (false, vec![(O2m, &half, one), (O2m, &dynamic, sizes), (O2o, &dynamic, sizes)]),
        (true, vec![(O2o, &raw, one), (O2o, &few, one), (O2m, &decode, one)]),
    ] {
        let mut m = obb(v2, true);
        for (mode, opts, xs) in runs {
            m.set_head_mode(mode).unwrap();
            let (e, name) = (m.to_onnx(opts).unwrap(), format!("obb{}", cases.len()));
            push_case(&mut cases, &dir, &name, &e, opts, xs, |i, x| {
                obb_reference(&m, x, opts, &dir, &format!("{name}-{i}"))
            });
        }
    }
    run_onnx_check(&py, &dir, cases);
}

#[test]
fn classifiers_match_folo_in_onnxruntime() {
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases) = (TestDir::new("vision-onnx-classify"), Vec::new());
    let raw = OnnxOptions::new(64);
    let decode = OnnxOptions { decode: true, ..raw.clone() };
    let half = OnnxOptions { half: true, ..decode.clone() };
    let dynamic = OnnxOptions { dynamic: true, ..decode };
    let one = [images(1, 64, 64)];
    let sizes = [images(1, 64, 64), images(2, 96, 64)];

    for (v2, runs) in
        [(false, vec![(&raw, &one[..]), (&half, &one)]), (true, vec![(&raw, &one), (&dynamic, &sizes)])]
    {
        let m = classifier(v2);
        for (opts, xs) in runs {
            let (e, name) = (m.to_onnx(opts).unwrap(), format!("cls{}", cases.len()));
            push_case(&mut cases, &dir, &name, &e, opts, xs, |i, x| {
                let _g = no_grad();
                let logits = m.forward(x).unwrap();
                let (key, t) =
                    if opts.decode { ("probs", logits.softmax(1).unwrap()) } else { ("logits", logits) };
                json!({ key: dump(&dir, &format!("{name}-{i}.f32"), &t) })
            });
        }
    }
    run_onnx_check(&py, &dir, cases);
}
