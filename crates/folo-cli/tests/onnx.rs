//! `folo export --format onnx` parity: the exported graphs run in onnxruntime (bench/parity/onnx_check.py) and
//! match FOLO's forward pass for folo-n/folo-s, f32/f16, raw/decoded, dynamic shapes, and `o2o` heads.

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread::JoinHandle;

use common::{folo_cmd, s, varr};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::{Module, init};
use folo_test_support::TestDir;
use folo_vision::HeadOutput;
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::nms::{NmsConfig, topk_detections};
use serde_json::{Value, json};

const TOL_F32: (f64, f64) = (1e-4, 1e-5);
const TOL_F16: (f64, f64) = (1e-1, 5e-3);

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

/// Calibrated, saved, and fused `folo-<scale>` whose running BN stats and moderate γ make outputs image-dependent.
fn save_calibrated(
    dir: &Path,
    file: &str,
    scale: &str,
    classes: &[String],
    seed: u64,
    head: &str,
) -> (PathBuf, FoloModel) {
    let mut cfg = ModelConfig::new(scale, classes.len()).unwrap();
    cfg.head = head.into();
    let base = cfg.clone();
    cfg.bn_momentum = 0.999;
    let cal = FoloModel::new(cfg).unwrap();
    let mut rng = Rng::seed(seed);
    for t in cal.named_tensors() {
        let (lo, hi) = if t.name.ends_with("bn.weight") {
            (0.4, 0.5)
        } else if t.name.ends_with("bn.bias") {
            (-0.1, 0.1)
        } else if t.name.ends_with("out.bias") {
            (-1.0, 1.0)
        } else {
            continue;
        };
        let r = Tensor::rand_uniform(t.tensor.shape().clone(), lo, hi, &mut rng);
        init::copy_(&t.tensor, &r).unwrap();
    }
    {
        let _g = no_grad();
        cal.forward(&Tensor::rand_uniform([4, 3, 128, 128], 0.0, 1.0, &mut rng)).unwrap();
    }
    let mut m = FoloModel::new(base).unwrap();
    let src: HashMap<String, Tensor> = cal.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    for t in m.named_tensors() {
        init::copy_(&t.tensor, &src[&t.name]).unwrap();
    }
    m.set_classes(classes.to_vec()).unwrap();
    m.set_imgsz(128);
    let weights = dir.join(file);
    m.save(&weights).unwrap();
    let mut r = FoloModel::open(&weights).unwrap();
    r.fuse().unwrap();
    (weights, r)
}

fn dump(dir: &Path, name: &str, t: &Tensor) -> Value {
    let bytes: Vec<u8> = t.to_vec::<f32>().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(name), bytes).unwrap();
    json!({"file": name, "shape": t.dims()})
}

fn forward(m: &FoloModel, x: &Tensor, tag: &str) -> HeadOutput {
    let _g = no_grad();
    let (out, other) = (m.forward(x).unwrap(), m.forward(&x.rsub_scalar(1.0).unwrap()).unwrap());
    let delta = |p: &Tensor, q: &Tensor| {
        let (p, q) = (p.to_vec::<f32>().unwrap(), q.to_vec::<f32>().unwrap());
        p.iter().zip(&q).map(|(a, b)| (a - b).abs()).sum::<f32>() / p.len() as f32
    };
    let (db, dc) = (delta(&out.box_raw, &other.box_raw), delta(&out.cls_raw, &other.cls_raw));
    assert!(db > 0.1 && dc > 0.1, "{tag}: outputs barely depend on image ({db}, {dc})");
    out
}

fn reference_k(
    out: &HeadOutput,
    head: HeadMode,
    decode: bool,
    dir: &Path,
    tag: &str,
    max_det: usize,
) -> Value {
    let _g = no_grad();
    if decode && head == HeadMode::O2o {
        let (nc, na) = (out.num_classes, out.num_anchors());
        let (k, pool_k) = (max_det.min(na), (max_det.min(na) + 16).min(na));
        let select = |max_det: usize| -> Tensor {
            let nms =
                NmsConfig { conf: f32::NEG_INFINITY, max_det, multi_label: true, ..NmsConfig::default() };
            let mut rows = Vec::new();
            for (boxes, scores) in out.decode_images().unwrap() {
                let d = topk_detections(&boxes, &scores, nc, &nms);
                assert_eq!(d.len(), max_det, "{tag}: {max_det} rows");
                for d in d {
                    rows.extend([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.score, d.class as f32]);
                }
            }
            Tensor::from_vec(rows, [out.batch(), max_det, 6]).unwrap()
        };
        let mut spec = dump(dir, &format!("{tag}-detections.f32"), &select(k));
        spec["match"] = json!("rows");
        spec["pool"] = dump(dir, &format!("{tag}-pool.f32"), &select(pool_k));
        json!({"detections": spec})
    } else if decode {
        json!({"detections": dump(dir, &format!("{tag}-detections.f32"), &out.decode().unwrap())})
    } else {
        let b = dump(dir, &format!("{tag}-box_raw.f32"), &out.box_raw);
        let c = dump(dir, &format!("{tag}-cls_raw.f32"), &out.cls_raw);
        json!({"box_raw": b, "cls_raw": c})
    }
}

fn case_entry(name: &str, half: bool, inputs: Vec<Value>, expected: Vec<Value>) -> Value {
    let (tol, dt) = if half { (TOL_F16, "float16") } else { (TOL_F32, "float32") };
    json!({
        "name": name, "model": format!("{name}.onnx"), "dtype": dt,
        "tolerance": tol.0, "mean_tolerance": tol.1, "inputs": inputs, "expected": expected,
    })
}

struct JoinAll<T>(Vec<JoinHandle<T>>);

impl<T> JoinAll<T> {
    fn finish(mut self) -> Vec<T> {
        let (mut out, mut panic) = (Vec::with_capacity(self.0.len()), None);
        for h in self.0.drain(..) {
            match h.join() {
                Ok(v) => out.push(v),
                Err(e) => {
                    panic.get_or_insert(e);
                }
            }
        }
        if let Some(e) = panic {
            std::panic::resume_unwind(e);
        }
        out
    }
}

impl<T> Drop for JoinAll<T> {
    fn drop(&mut self) {
        self.0.drain(..).for_each(|h| {
            let _ = h.join();
        });
    }
}

fn export(model: &Path, out: &Path, flags: &[&str], want: Value) -> JoinHandle<()> {
    let mut cmd = folo_cmd();
    cmd.args(["export", "--json", "--format", "onnx", "--model", s(model), "--output", s(out)]).args(flags);
    let flags: Vec<String> = flags.iter().map(|f| f.to_string()).collect();
    std::thread::spawn(move || {
        let o = cmd.output().unwrap();
        assert!(o.status.success(), "export {flags:?}: {}", String::from_utf8_lossy(&o.stderr));
        let rec: Value = serde_json::from_slice(&o.stdout).unwrap();
        for (k, v) in want.as_object().unwrap() {
            assert_eq!(&rec[k], v, "{k} of {rec}");
        }
    })
}

fn check(py: &Path, dir: &Path, part: &str, cases: Vec<Value>, exports: JoinAll<()>) -> JoinHandle<usize> {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/parity/onnx_check.py");
    let manifest = dir.join(format!("manifest-{part}.json"));
    let mut cmd = Command::new(py);
    cmd.arg(&script).arg(&manifest);
    std::thread::spawn(move || {
        exports.finish();
        std::fs::write(&manifest, serde_json::to_vec_pretty(&json!({"cases": cases})).unwrap()).unwrap();
        let o = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&o.stdout);
        let report: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
            panic!("onnx_check.py ({e}): {stdout}\n{}", String::from_utf8_lossy(&o.stderr))
        });
        eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
        assert!(o.status.success() && report["ok"] == true, "ONNX parity failed: {report}");
        varr(&report["cases"]).len()
    })
}

#[test]
fn onnx_matches_folo_in_onnxruntime() {
    let Some(py) = python() else {
        let why = "no ONNX Python (set FOLO_ONNX_PYTHON or create the venv at D:/folo-venvs/onnx)";
        assert!(!required(), "FOLO_ONNX_REQUIRED is set but there is {why}");
        eprintln!("skipped: {why}");
        return;
    };
    let dir = TestDir::new("cli-onnx");
    let classes: Vec<String> = ["circle", "square", "triangle", "star", "ring"].map(String::from).into();
    let (mut cases, mut exports, mut checkers) = (vec![], JoinAll(vec![]), JoinAll(vec![]));
    let mut flush = |part: &str, cases: &mut Vec<Value>, exports: &mut JoinAll<()>| {
        let batch = JoinAll(std::mem::take(&mut exports.0));
        checkers.0.push(check(&py, &dir, part, std::mem::take(cases), batch));
    };
    let tag_hd =
        |half: bool, dec: bool| (if half { "f16" } else { "f32" }, if dec { "decoded" } else { "raw" });

    for (k, scale) in ["n", "s"].into_iter().enumerate() {
        let f = format!("folo-{scale}.folo");
        let (weights, r) = save_calibrated(&dir, &f, scale, &classes, 7 + k as u64, "o2m");
        let x = Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(100 + k as u64));
        let input = dump(&dir, &format!("in-{scale}.f32"), &x);
        let fwd = forward(&r, &x, &format!("folo-{scale}"));
        for (half, dec) in [(false, false), (false, true), (true, false), (true, true)] {
            let (dt, mode) = tag_hd(half, dec);
            let name = format!("folo-{scale}-{dt}-{mode}");
            let flags: Vec<&str> =
                half.then_some("--half").into_iter().chain(dec.then_some("--decode")).collect();
            exports.0.push(export(
                &weights,
                &dir.join(format!("{name}.onnx")),
                &flags,
                json!({"imgsz": 128}),
            ));
            let exp = reference_k(&fwd, r.head_mode(), dec, &dir, &name, 300);
            cases.push(case_entry(&name, half, vec![input.clone()], vec![exp]));
        }
        if scale == "n" {
            // The shape of a camera: 1280x720 pictures on 128x96.
            let x = Tensor::rand_uniform([1, 3, 96, 128], 0.0, 1.0, &mut Rng::seed(150));
            let (name, fwd) = ("folo-n-f32-frame", forward(&r, &x, "folo-n-frame"));
            exports.0.push(export(
                &weights,
                &dir.join(format!("{name}.onnx")),
                &["--frame", "1280x720", "--decode"],
                json!({"imgsz": 128, "height": 96, "width": 128}),
            ));
            let exp = reference_k(&fwd, r.head_mode(), true, &dir, name, 300);
            cases.push(case_entry(name, false, vec![dump(&dir, "in-frame.f32", &x)], vec![exp]));
        }
        flush(scale, &mut cases, &mut exports);

        if scale == "n" {
            let xs = [
                Tensor::rand_uniform([2, 3, 96, 160], 0.0, 1.0, &mut Rng::seed(200)),
                Tensor::rand_uniform([1, 3, 64, 32], 0.0, 1.0, &mut Rng::seed(201)),
            ];
            let fwds: Vec<_> =
                xs.iter().enumerate().map(|(i, x)| forward(&r, x, &format!("folo-n-dyn-{i}"))).collect();
            for (half, dec) in [(false, false), (false, true), (true, true)] {
                let (dt, mode) = tag_hd(half, dec);
                let name = format!("folo-n-{dt}-dynamic-{mode}");
                let mut flags = vec!["--dynamic"];
                flags.extend(half.then_some("--half"));
                flags.extend(dec.then_some("--decode"));
                exports.0.push(export(&weights, &dir.join(format!("{name}.onnx")), &flags, json!({})));
                let ins =
                    xs.iter().enumerate().map(|(i, x)| dump(&dir, &format!("{name}-in{i}.f32"), x)).collect();
                let exp = fwds
                    .iter()
                    .enumerate()
                    .map(|(i, f)| reference_k(f, r.head_mode(), dec, &dir, &format!("{name}-{i}"), 300))
                    .collect();
                cases.push(case_entry(&name, half, ins, exp));
            }
            flush("n-dynamic", &mut cases, &mut exports);
        }
    }

    // `o2o` model: raw, end-to-end (f32, f16, dynamic, small max_det), and `--head o2m`.
    let (weights, mut r) = save_calibrated(&dir, "folo-n-o2o.folo", "n", &classes, 9, "o2o");
    assert_eq!(r.head_mode(), HeadMode::O2o);
    let x = Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(300));
    let xs = [x.clone(), Tensor::rand_uniform([1, 3, 96, 160], 0.0, 1.0, &mut Rng::seed(301))];
    let fwds: Vec<_> =
        xs.iter().enumerate().map(|(i, x)| forward(&r, x, &format!("folo-n-o2o-{i}"))).collect();
    for (name, flags, max_det, inputs) in [
        ("folo-n-o2o-f32-raw", vec!["--batch", "2"], 300, &xs[..1]),
        ("folo-n-o2o-f32-e2e", vec!["--batch", "2", "--decode"], 300, &xs[..1]),
        ("folo-n-o2o-f32-e2e-k20", vec!["--batch", "2", "--decode", "--max-det", "20"], 20, &xs[..1]),
        ("folo-n-o2o-f16-e2e", vec!["--batch", "2", "--decode", "--half"], 300, &xs[..1]),
        ("folo-n-o2o-f32-dynamic-e2e", vec!["--dynamic", "--decode"], 300, &xs[..]),
    ] {
        let (half, dec) = (flags.contains(&"--half"), flags.contains(&"--decode"));
        exports.0.push(export(&weights, &dir.join(format!("{name}.onnx")), &flags, json!({"head": "o2o"})));
        let ins =
            inputs.iter().enumerate().map(|(i, x)| dump(&dir, &format!("{name}-in{i}.f32"), x)).collect();
        let exp = fwds[..inputs.len()]
            .iter()
            .enumerate()
            .map(|(i, f)| reference_k(f, HeadMode::O2o, dec, &dir, &format!("{name}-{i}"), max_det))
            .collect();
        cases.push(case_entry(name, half, ins, exp));
    }
    let o2m_p = dir.join("folo-n-o2o-as-o2m.onnx");
    exports.0.push(export(&weights, &o2m_p, &["--batch", "2", "--head", "o2m"], json!({"head": "o2m"})));
    r.set_head_mode(HeadMode::O2m).unwrap();
    let o2m = forward(&r, &x, "folo-n-o2o-as-o2m");
    let exp = reference_k(&o2m, HeadMode::O2m, false, &dir, "folo-n-o2o-as-o2m", 300);
    let mut o2m_case =
        case_entry("folo-n-o2o-as-o2m-raw", false, vec![dump(&dir, "o2m-in.f32", &x)], vec![exp]);
    o2m_case["model"] = json!("folo-n-o2o-as-o2m.onnx");
    cases.push(o2m_case);

    flush("o2o", &mut cases, &mut exports);
    assert_eq!(checkers.finish().into_iter().sum::<usize>(), 18);
}
