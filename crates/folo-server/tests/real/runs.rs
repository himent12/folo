//! End-to-end real-store runs (train, evaluate, export, predict, fine-tune, restart reload), published
//! weights as models, and `GET /api/runs/{id}/cli` reproduction for legacy and folo2 recipes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::common::{Http, dir_names, merge, multipart, save_model_at};
use crate::{TIMEOUT, tiny};

fn count_ev(events: &[(String, Value)], name: &str) -> usize {
    events.iter().filter(|(n, _)| n == name).count()
}

fn with_metadata(bytes: &[u8], key: &str, value: Option<&str>) -> Vec<u8> {
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let meta = header["__metadata__"].as_object_mut().unwrap();
    match value {
        Some(v) => meta.insert(key.into(), v.into()),
        None => meta.remove(key),
    };
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header);
    out.extend_from_slice(&bytes[8 + n..]);
    out
}

fn write_run_with(
    home: &Path,
    id: &str,
    data: &Path,
    cfg_json: Value,
    arch_override: Option<&str>,
    weights_path: Option<&Path>,
    train: Option<&Value>,
) -> PathBuf {
    let dir = home.join("runs").join(id);
    std::fs::create_dir_all(dir.join("weights")).unwrap();
    let config: TrainConfig = serde_json::from_value(cfg_json).unwrap();
    let run = json!({
        "id": id, "name": id, "status": "stopped", "config": config, "created": "2026-11-01T00:00:00Z",
        "epoch": 1, "epochs": 3, "step": 1, "steps_per_epoch": 1, "device": "cpu",
    });
    let mut file = json!({
        "run": run,
        "dataset": { "id": "ds_legacy", "name": "legacy", "path": folo_api::json::path(data), "format": "yolo" },
    });
    if let Some(arch) = arch_override {
        file["arch_override"] = json!(arch);
    }
    if let Some(wp) = weights_path {
        file["weights"] = json!(folo_api::json::path(wp));
    }
    std::fs::write(dir.join("run.json"), file.to_string()).unwrap();
    if let Some(tr) = train {
        std::fs::write(dir.join("config.json"), json!({ "train": tr }).to_string()).unwrap();
    }
    dir
}

fn write_run(home: &Path, id: &str, data: &Path, weights: Option<&str>, train: Option<&Value>) -> PathBuf {
    let cfg = json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "weights": weights });
    write_run_with(home, id, data, cfg, None, None, train)
}

fn write_checkpoint(path: &Path, train: &Value) {
    let meta = BTreeMap::from([("folo.train".to_string(), train.to_string())]);
    let t = folo_core::Tensor::from_vec(vec![0f32], [1]).unwrap();
    folo_nn::io::safetensors::write_file(path, Some(&meta), &[("w".into(), t)]).unwrap();
}

async fn cli(app: &Http, id: &str) -> CliCommand {
    app.get(&format!("/api/runs/{id}/cli")).await
}

fn sets(c: &CliCommand) -> Vec<String> {
    c.argv.windows(2).filter(|w| w[0] == "--set").map(|w| w[1].clone()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn train_evaluate_predict_and_reload() {
    let t = TestDir::new("runs-train");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = app.synth_ds("tiny", 6).await;
    assert_eq!(ds.splits, Splits { train: 5, val: 1, test: 0 });

    app.err_posts(
        "/api/runs",
        &[
            (json!({ "dataset_id": "ds_none" }), 404, "dataset_not_found", ""),
            (json!({ "dataset_id": ds.id, "imgsz": 48 }), 400, "invalid_config", "imgsz"),
            (json!({ "dataset_id": ds.id, "optimizer": "lion" }), 400, "invalid_config", "optimizer"),
            (json!({ "dataset_id": ds.id, "epochs": 0 }), 400, "invalid_config", ""),
            (json!({ "dataset_id": ds.id, "weights": "m_none" }), 404, "model_not_found", ""),
            (json!({ "epochs": 2 }), 422, "invalid_body", ""),
        ],
    )
    .await;
    assert!(app.get::<RunList>("/api/runs").await.runs.is_empty());

    let run: Run = app.created("/api/runs", tiny(&ds.id, 2)).await;
    assert_eq!(
        (run.status, run.name.as_str(), run.epochs, run.config.imgsz),
        (RunStatus::Queued, "tiny-n", 2, 64)
    );
    assert!(run.device.contains("cpu"));
    let mut sse = app.run_sse(&run.id).await;
    assert_eq!(sse.next_json(TIMEOUT).await.0, "status");
    let events = sse.until_status(TIMEOUT, &["completed", "failed"]).await;
    assert_eq!(events.last().unwrap().1["status"], "completed");
    assert!(
        count_ev(&events, "epoch") == 2 && count_ev(&events, "step") >= 2 && count_ev(&events, "log") >= 1
    );
    let conf_ok = |c: &Value| c.as_f64().is_some_and(|c| (0.0..=1.0).contains(&c));
    for (_, v) in events.iter().filter(|(n, _)| n == "epoch") {
        assert!(conf_ok(&v["val"]["best_f1_conf"]), "SSE epoch {v}");
    }
    for (name, v) in events.iter().filter(|(n, v)| n == "step" || (n == "status" && v["status"] != "queued"))
    {
        assert_eq!((v["steps_per_epoch"].as_u64(), v["epochs"].as_u64()), (Some(2), Some(2)), "{name} {v}");
    }

    let done = app.run_get(&run.id).await;
    assert_eq!((done.status, done.epoch, done.steps_per_epoch, done.step), (RunStatus::Completed, 2, 2, 4));
    assert!(done.started.is_some() && done.finished.is_some() && done.eta_s.is_none());
    let best = done.best.unwrap();
    let model_id = done.model_id.clone().unwrap();
    assert_eq!(model_id, format!("m_{}", run.id.trim_start_matches("run_")));
    for f in
        ["run.json", "config.json", "metrics.jsonl", "log.jsonl", "weights/best.folo", "weights/last.folo"]
    {
        assert!(home.join("runs").join(&run.id).join(f).is_file(), "{f}");
    }

    let m = app.run_metrics(&run.id).await;
    assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2, 3, 4]);
    assert_eq!(m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1, 2]);
    assert!(m.epochs.iter().all(|e| e.val.best_f1_conf.is_some()));
    let jsonl = std::fs::read_to_string(home.join("runs").join(&run.id).join("metrics.jsonl")).unwrap();
    let ep_lines: Vec<Value> = jsonl
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|v| v["event"] == "epoch")
        .collect();
    assert_eq!(ep_lines.len(), 2);
    for (v, e) in ep_lines.iter().zip(&m.epochs) {
        assert!(conf_ok(&v["val"]["best_f1_conf"]));
        assert_eq!(v["val"]["best_f1_conf"].as_f64().map(|c| c as f32), e.val.best_f1_conf);
    }
    let best_epoch = &m.epochs[best.epoch as usize - 1];
    assert_eq!(best_epoch.val.map50_95, best.map50_95);
    let thin: RunMetrics = app.get(&format!("/api/runs/{}/metrics?every=3", run.id)).await;
    assert_eq!(thin.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [3, 4]);
    let logs = app.run_logs(&run.id).await;
    assert!(
        logs.lines[0].message == "queued"
            && logs.lines.iter().any(|l| l.message.contains("finished 2 epochs"))
    );
    let two: RunLogs = app.get(&format!("/api/runs/{}/logs?limit=2", run.id)).await;
    assert_eq!((two.lines.len(), &two.lines[1]), (2, logs.lines.last().unwrap()));

    let samples: RunSamples = app.get(&format!("/api/runs/{}/samples", run.id)).await;
    assert_eq!((samples.epoch, samples.samples.len()), (2, 1));
    let val = app.ds_imgs(&ds.id, "?split=val").await;
    assert_eq!(samples.samples.len(), val.images.len());
    for (sa, im) in samples.samples.iter().zip(&val.images) {
        assert_eq!((sa.image_id.as_str(), sa.dataset_id.as_str()), (im.id.as_str(), ds.id.as_str()));
        assert!(
            (sa.width, sa.height, sa.truth.len()) == (64, 64, im.boxes.len())
                && sa.pred.iter().all(|p| p.score >= 0.25)
        );
    }
    assert_eq!(app.get::<RunSamples>(&format!("/api/runs/{}/samples?epoch=1", run.id)).await.epoch, 1);
    app.err_get(&format!("/api/runs/{}/samples?epoch=3", run.id), 404, "epoch_not_available").await;

    let models: ModelList = app.get("/api/models").await;
    let ids: Vec<&str> = models.models.iter().map(|m| m.id.as_str()).collect();
    assert!(ids.contains(&model_id.as_str()) && ids.contains(&format!("{model_id}-last").as_str()));
    let model: Model = app.get(&format!("/api/models/{model_id}")).await;
    let trained = TrainedWith { amp: false, imgsz: 64, epochs: 2 };
    assert_eq!((model.arch, model.imgsz, model.name.as_str()), (Arch::N, 64, "tiny-n-best"));
    assert_eq!(
        (model.run_id.as_deref(), model.head, model.trained_with),
        (Some(run.id.as_str()), Head::O2m, Some(trained))
    );
    assert!(
        model.classes == ["circle", "square"]
            && model.params > 2_000_000
            && model.bytes > 0
            && model.flops_g > 0.0
    );
    let mm = model.metrics.unwrap();
    assert_eq!((mm.map50_95, mm.best_f1_conf), (best.map50_95, best_epoch.val.best_f1_conf));
    let resolved = done.resolved.clone().unwrap();
    assert_eq!((resolved.optimizer, resolved.accumulate), (ResolvedOptimizer::Musgd, 16));
    let last: Model = app.get(&format!("/api/models/{model_id}-last")).await;
    assert_eq!(
        (last.metrics.unwrap().map50_95, last.head, last.trained_with),
        (m.epochs[1].val.map50_95, Head::O2m, Some(trained))
    );
    for m in [&model, &last] {
        assert_eq!((m.precision, m.fused), (Some(ModelPrecision::F32), Some(false)));
    }

    let zoo = home.join("models");
    std::fs::create_dir_all(&zoo).unwrap();
    std::fs::copy(home.join("runs").join(&run.id).join("weights/best.folo"), zoo.join("copied.folo"))
        .unwrap();
    let mut cfg = folo_nn::io::ModelConfig::new("n", 2).unwrap();
    cfg.head = "o2o".into();
    let mut o2o = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(3)).unwrap();
    o2o.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    o2o.save(zoo.join("nms-free.folo")).unwrap();
    let weights = std::fs::read(zoo.join("nms-free.folo")).unwrap();
    let mut half = Vec::new();
    folo_nn::io::ModelFile::from_bytes(weights.clone())
        .unwrap()
        .export_to(&mut half, folo_nn::io::FloatDType::F16)
        .unwrap();
    std::fs::write(zoo.join("half.folo"), half).unwrap();
    for (name, key, val) in [
        ("bf16", "folo.dtype", Some("BF16")),
        ("no-dtype", "folo.dtype", None),
        ("odd-fused", "folo.fused", Some("maybe")),
    ] {
        std::fs::write(zoo.join(format!("{name}.folo")), with_metadata(&weights, key, val)).unwrap();
    }
    let listed: ModelList = app.get("/api/models").await;
    let by_name = |n: &str| listed.models.iter().find(|m| m.name == n).unwrap_or_else(|| panic!("{n}"));
    let copied = by_name("copied");
    assert_eq!(
        (copied.head, copied.trained_with, copied.run_id.as_deref()),
        (Head::O2m, Some(trained), None)
    );
    assert_eq!((by_name("nms-free").head, by_name("nms-free").trained_with), (Head::O2o, None));
    let f32 = Some(ModelPrecision::F32);
    for (name, prec, fused) in [
        ("copied", f32, Some(false)),
        ("nms-free", f32, Some(false)),
        ("half", Some(ModelPrecision::F16), Some(true)),
        ("bf16", None, Some(false)),
        ("no-dtype", None, Some(false)),
        ("odd-fused", f32, None),
    ] {
        let m = by_name(name);
        assert_eq!((m.precision, m.fused), (prec, fused), "{name}");
        let raw: Value = app.get(&format!("/api/models/{}", m.id)).await;
        assert_eq!(
            (raw.get("precision").is_some(), raw.get("fused").is_some()),
            (prec.is_some(), fused.is_some()),
            "{name}"
        );
    }
    for name in ["copied", "nms-free", "half", "bf16", "no-dtype", "odd-fused"] {
        std::fs::remove_file(zoo.join(format!("{name}.folo"))).unwrap();
    }
    app.err_get("/api/models/m_none", 404, "model_not_found").await;

    let (_, body) = app.bytes(&format!("/api/models/{model_id}/weights")).await;
    assert_eq!(body, std::fs::read(home.join("runs").join(&run.id).join("weights/best.folo")).unwrap());
    let (_, f16) = app.bytes(&format!("/api/models/{model_id}/weights?format=f16")).await;
    let f16_meta = folo_nn::io::ModelFile::from_bytes(f16.clone()).unwrap().metadata().clone();
    assert!(f16_meta.dtype == folo_nn::io::FloatDType::F16 && f16_meta.fused && f16.len() < body.len() / 2);
    let cached = |prefix: &str| {
        dir_names(&home.join("cache/weights")).into_iter().filter(|n| n.starts_with(prefix)).count()
    };
    assert_eq!(cached(&format!("{model_id}.")), 1);

    let eval_uri = format!("/api/models/{model_id}/eval");
    let eval: ModelEval = app.get(&eval_uri).await;
    assert_eq!(
        (eval.images, eval.dataset_id.as_deref(), eval.dataset_name.as_deref()),
        (1, Some(ds.id.as_str()), Some("tiny"))
    );
    assert_eq!(
        (eval.split, eval.split_fallback.as_ref(), eval.confusion_conf, eval.confusion_iou),
        (Some(Split::Val), None, Some(0.25), Some(0.45))
    );
    assert!(
        eval.confusion.len() == 3 && eval.confusion.iter().all(|r| r.len() == 3) && eval.confusion[2][2] == 0
    );
    for c in &eval.pr {
        assert!(
            (c.recall.len(), c.precision.len()) == (101, 101) && c.precision.windows(2).all(|w| w[0] >= w[1])
        );
    }
    assert_eq!(app.get::<ModelEval>(&eval_uri).await, eval);
    assert!(home.join("cache/eval").join(format!("{model_id}.json")).is_file());

    let v: ValReport =
        app.post("/api/val", json!({ "model_id": model_id, "dataset_id": ds.id, "preset": "fast" })).await;
    assert_eq!((v.split, v.images, v.imgsz), (Split::Val, 1, 64));
    assert_eq!((v.dataset_id.as_str(), v.dataset_name.as_deref()), (ds.id.as_str(), Some("tiny")));
    assert_eq!((v.val.per_class, v.val.best_f1_conf), (eval.per_class.clone(), eval.best_f1_conf));
    assert_eq!(v.effective.as_ref().and_then(|e| e.preset), Some(InferencePreset::Fast));
    let v_def: ValReport = app.post("/api/val", json!({ "model_id": model_id, "dataset_id": ds.id })).await;
    assert_eq!(v_def.effective.as_ref().and_then(|e| e.preset), Some(InferencePreset::Balanced));
    assert!(eval.best_f1_conf.is_some_and(|c| (0.0..=1.0).contains(&c)));
    assert!(v.timing.total_s > 0.0 && v.timing.per_image_ms > 0.0);
    let tr: ValReport = app
        .post(
            "/api/val",
            json!({ "model_id": model_id, "dataset_id": ds.id, "split": "train", "imgsz": 96, "conf": 0.25 }),
        )
        .await;
    assert_eq!((tr.split, tr.images, tr.imgsz), (Split::Train, 5, 96));
    app.err_posts(
        "/api/val",
        &[
            (
                json!({ "model_id": model_id, "dataset_id": ds.id, "split": "test" }),
                400,
                "invalid_dataset",
                "",
            ),
            (json!({ "model_id": model_id, "dataset_id": ds.id, "imgsz": 100 }), 400, "invalid_body", ""),
            (json!({ "model_id": model_id, "dataset_id": ds.id, "iou": 1.5 }), 400, "invalid_body", ""),
            (json!({ "model_id": "m_none", "dataset_id": ds.id }), 404, "model_not_found", ""),
            (json!({ "model_id": model_id, "dataset_id": "ds_none" }), 404, "dataset_not_found", ""),
        ],
    )
    .await;

    let exp_uri = format!("/api/models/{model_id}/export");
    let x: ExportResult = app.post(&exp_uri, json!({ "format": "folo-f16" })).await;
    assert_eq!(Path::new(&x.path), home.join("exports/tiny-n-best-f16.folo"));
    assert_eq!(std::fs::metadata(&x.path).unwrap().len(), x.bytes);
    assert_ne!(app.post::<ExportResult>(&exp_uri, json!({ "format": "folo-f16" })).await.path, x.path);
    let onnx: ExportResult = app.post(&exp_uri, json!({ "format": "onnx" })).await;
    let bytes = std::fs::read(&onnx.path).unwrap();
    assert_eq!(
        (Path::new(&onnx.path), bytes.len() as u64),
        (home.join("exports/tiny-n-best.onnx").as_path(), onnx.bytes)
    );
    assert_eq!(&bytes[..2], &[0x08, 8]);

    let p = json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": "0", "conf": 0.001 });
    let r: PredictResponse = app.post("/api/predict", p.clone()).await;
    assert_eq!(
        (r.model_id.as_str(), r.image.width, r.image.height, r.device.as_str()),
        (model_id.as_str(), 64, 64, "cpu")
    );
    assert!(!r.boxes.is_empty() && r.boxes.windows(2).all(|w| w[0].score >= w[1].score));
    assert!(r.boxes.iter().all(|b| b.score >= 0.001 && ["circle", "square"].contains(&b.name.as_str())));
    assert!(
        r.timing.inference_ms > 0.0 && r.timing.total_ms >= r.timing.preprocess_ms + r.timing.inference_ms
    );
    let img_bytes = std::fs::read(home.join("datasets/tiny").join(&val.images[0].file)).unwrap();
    let req2 = multipart(
        "/api/predict",
        &[("model_id", &model_id), ("conf", "0.001")],
        &[("image", "image.jpg", Some("application/octet-stream"), &img_bytes)],
    );
    let r2: PredictResponse = app.ok(req2).await;
    assert!((r2.image.width, r2.image.height) == (64, 64) && !r2.boxes.is_empty() && r.cold && !r2.cold);
    let bad = multipart(
        "/api/predict",
        &[("model_id", &model_id)],
        &[("image", "x.jpg", Some("application/octet-stream"), b"not an image")],
    );
    app.err(bad, 422, "image_decode_failed").await;
    app.err_post(
        "/api/predict",
        json!({ "model_id": "m_none", "dataset_id": ds.id, "image_id": "0" }),
        404,
        "model_not_found",
    )
    .await;

    let ft = merge(tiny(&ds.id, 1), json!({ "weights": model_id, "name": "tuned" }));
    let tuned: Run = app.post("/api/runs", ft).await;
    assert_eq!(app.wait_run_status(&tuned.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    assert!(app.run_logs(&tuned.id).await.lines.iter().any(|l| l.message.starts_with("transferred")));
    let runs: RunList = app.get("/api/runs").await;
    assert_eq!(
        runs.runs.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        [tuned.id.as_str(), run.id.as_str()]
    );

    let system: SystemInfo = app.get("/api/system").await;
    drop((sse, app));
    s.shutdown();
    drop(s);
    let (app, _) = Http::real_cpu(&home);
    assert_eq!((app.run_get(&run.id).await, app.run_metrics(&run.id).await), (done, m));
    assert_eq!(app.get::<ModelList>("/api/models").await.models.len(), models.models.len() + 2);
    assert_eq!(app.get::<ModelEval>(&eval_uri).await, eval);
    assert_eq!(app.post::<PredictResponse>("/api/predict", p).await.boxes, r.boxes);
    assert_eq!(app.get::<SystemInfo>("/api/system").await.gpus, system.gpus);

    let tuned_model = format!("m_{}", tuned.id.trim_start_matches("run_"));
    app.bytes(&format!("/api/models/{tuned_model}/weights?format=f16")).await;
    assert_eq!(cached(&format!("{tuned_model}.")), 1);
    app.del(&format!("/api/runs/{}", tuned.id)).await;
    assert!(!home.join("runs").join(&tuned.id).exists());
    app.err_get(&format!("/api/runs/{}", tuned.id), 404, "run_not_found").await;
    app.err_post("/api/runs", json!({ "resume_run_id": tuned.id }), 404, "run_not_found").await;
    assert_eq!(
        (app.get::<ModelList>("/api/models").await.models.len(), cached(&format!("{tuned_model}."))),
        (models.models.len(), 0)
    );
    app.err_get(&format!("/api/models/{tuned_model}/weights"), 404, "model_not_found").await;

    let yaml = home.join("datasets/tiny/data.yaml");
    let text = std::fs::read_to_string(&yaml).unwrap();
    std::fs::create_dir_all(home.join("datasets/tiny/images/none")).unwrap();
    std::fs::write(&yaml, text.replace("val: images/val", "val: images/none")).unwrap();
    let fell: ModelEval = app.get(&eval_uri).await;
    let fb = fell.split_fallback.unwrap();
    assert_eq!(
        (fell.split, fell.images, fb.requested, fb.reason.as_str()),
        (Some(Split::Train), 5, Split::Val, "empty_split")
    );
    assert!(fb.message.contains("'tiny' has no val images") && fb.message.contains("training-set"));
    std::fs::write(&yaml, &text).unwrap();
    let back: ModelEval = app.get(&eval_uri).await;
    assert_eq!((back.split, back.split_fallback), (Some(Split::Val), None));

    let swapped = text
        .replace("\"circle\"", "\"tmp\"")
        .replace("\"square\"", "\"circle\"")
        .replace("\"tmp\"", "\"square\"");
    std::fs::write(&yaml, swapped).unwrap();
    assert!(app.err_get(&eval_uri, 400, "invalid_dataset").await.message.contains("same order"));
    std::fs::write(&yaml, &text).unwrap();

    let (tiny_dir, moved) = (home.join("datasets/tiny"), home.join("datasets/tiny-moved"));
    std::fs::rename(&tiny_dir, &moved).unwrap();
    let e = app.err_get(&eval_uri, 404, "path_not_found").await;
    assert!(
        e.message.starts_with("the folder of dataset 'tiny' is gone")
            && e.hint.unwrap().contains("move the folder back")
    );
    app.del(&format!("/api/datasets/{}", ds.id)).await;
    let e = app.err_get(&eval_uri, 404, "path_not_found").await;
    assert!(
        e.message.starts_with("the folder of dataset 'tiny' this model trained on is gone")
            && !e.hint.unwrap().contains("dataset root")
    );
    std::fs::rename(&moved, &tiny_dir).unwrap();
    assert_eq!(app.get::<ModelEval>(&eval_uri).await.images, eval.images);
}

#[tokio::test(flavor = "multi_thread")]
async fn predict_maps_corrupt_and_missing_dataset_images() {
    let t = TestDir::new("predict-dataset-errors");
    let home = t.join("home");
    save_model_at(&home.join("models/tiny.folo"), "n", &["circle", "square"], 64, 1);

    let (app, _) = Http::real_cpu(&home);
    let ds = app.synth_ds("pred-errs", 2).await;
    let model_id = app.get::<ModelList>("/api/models").await.models[0].id.clone();
    let page = app.ds_imgs(&ds.id, "").await;
    let ds_dir = Path::new(&ds.path);

    std::fs::write(ds_dir.join(&page.images[0].file), b"not an image").unwrap();
    let p0 = json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": page.images[0].id });
    app.err_post("/api/predict", p0, 422, "image_decode_failed").await;

    std::fs::remove_file(ds_dir.join(&page.images[1].file)).unwrap();
    let p1 = json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": page.images[1].id });
    let e = app.err_post("/api/predict", p1, 404, "image_not_found").await;
    assert!(e.hint.as_deref().unwrap_or("").contains("reload"), "{e:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn published_weights_list_as_models_and_fine_tune_by_name() {
    let t = TestDir::new("runs-published");
    let (home, cache) = (t.join("home"), t.join("weights"));
    save_model_at(&cache.join("folo-n.folo"), "n", &["a", "b", "c"], 640, 9);

    let (plain_app, _) = Http::real_cpu(&home);
    let e = plain_app.err_get("/api/models/folo-n", 404, "model_not_found").await;
    assert!(e.hint.unwrap().contains("folo weights pull folo-n"));
    drop(plain_app);

    let s =
        Arc::new(RealStore::open(home).recheck_every(Duration::ZERO).device("cpu").published_weights(&cache));
    let app = Http::from_store(s);
    let models = app.get::<ModelList>("/api/models").await.models;
    let published: Vec<&Model> = models.iter().filter(|m| m.source == Some(ModelSource::Published)).collect();
    assert_eq!(published.len(), 1);
    let p = published[0];
    assert_eq!((p.id.as_str(), p.name.as_str(), p.arch), ("folo-n", "folo-n", Arch::N));
    assert!(p.about.as_deref().is_some_and(|a| a.contains("COCO")) && p.run_id.is_none());
    assert_eq!(p.path.as_deref(), Some(folo_api::json::path(cache.join("folo-n.folo")).as_str()));
    assert_eq!(app.get::<Model>("/api/models/folo-n").await, *p);
    let e = app.err_get("/api/models/folo-s", 404, "model_not_found").await;
    assert!(e.message.contains("not downloaded") && e.hint.unwrap().contains("folo weights pull folo-s"));

    let ds = app.synth_ds("pub", 5).await;
    let cfg = merge(tiny(&ds.id, 1), json!({ "weights": "folo-n", "arch": "folo-s" }));
    let est: RunEstimate = app.post("/api/runs/estimate", cfg.clone()).await;
    let cmd = est.cli.unwrap();
    assert!(cmd.contains(" --weights folo-n ") && !cmd.contains("--model") && est.close_mosaic == 0);
    let run: Run = app.post("/api/runs", cfg).await;
    assert_eq!((run.config.arch, run.config.weights.as_deref()), (Arch::N, Some("folo-n")));
    let c = cli(&app, &run.id).await;
    let at = |flag: &str| c.argv.iter().position(|a| a == flag).map(|i| c.argv[i + 1].as_str());
    assert_eq!((at("--weights"), at("--head")), (Some("folo-n"), Some("o2m")));
    assert!(at("--data").is_some_and(|d| Path::new(d).is_dir()));
    assert_eq!(app.wait_run_status(&run.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    let done = app.run_get(&run.id).await;
    assert_eq!(done.resolved.unwrap().close_mosaic, Some(0));
    assert!(
        app.get::<Model>(&format!("/api/models/{}", done.model_id.unwrap()))
            .await
            .path
            .unwrap()
            .ends_with("/weights/best.folo")
    );
    assert!(
        app.run_logs(&run.id)
            .await
            .lines
            .iter()
            .any(|l| l.message.contains("transferred") && l.message.contains("folo-n"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn cli_reproduction_recipes_for_legacy_transfer_and_folo2() {
    let t = TestDir::new("runs-cli-recipes");
    let (home, data) = (t.join("home"), t.join("data"));
    std::fs::create_dir_all(&data).unwrap();
    let v2_seed = t.join("seed_folo2n.folo");
    write_checkpoint(&v2_seed, &json!({ "arch": "folo2-n" }));

    // Legacy scratch + cloud checkpoint.
    write_run(
        &home,
        "run_legacy",
        &data,
        None,
        Some(&json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 3 })),
    );
    let cloud = write_run(&home, "run_cloud", &data, None, None);
    write_checkpoint(&cloud.join("weights/last.folo"), &json!({ "epochs": 3, "warmup_floor": 0 }));

    // Legacy vs current fine-tune EMA default.
    let mut new_ft = folo_vision::TrainConfig::for_arch("folo-n");
    (new_ft.epochs, new_ft.transfer, new_ft.ema_run_fraction) = (3, true, 0.25);
    for (id, train) in [
        ("run_old_ft", json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 5, "warmup_floor": 0 })),
        ("run_new_ft", serde_json::to_value(&new_ft).unwrap()),
    ] {
        write_run(&home, id, &data, Some("folo-n"), Some(&train));
    }

    // Transfer runs without weights preserving custom musgd weights.
    let custom = json!({ "muon": 0.3, "sgd": 0.7, "cls_lr": 3.0, "geo": "geo" });
    let default = json!({ "muon": 0.2, "sgd": 1.0, "cls_lr": 3.0, "geo": "geo" });
    for (id, transfer, musgd) in
        [("run_tuned", true, &default), ("run_custom", true, &custom), ("run_scratch", false, &custom)]
    {
        let mut train = serde_json::to_value(folo_vision::TrainConfig::for_arch("folo-n")).unwrap();
        let obj = train.as_object_mut().unwrap();
        for (k, v) in [
            ("epochs", json!(3)),
            ("auto_rule", json!(5)),
            ("transfer", json!(transfer)),
            ("musgd", musgd.clone()),
        ] {
            obj.insert(k.into(), v);
        }
        write_run(&home, id, &data, None, Some(&train));
    }

    // A run continued from the checkpoint of `folo train`: its API config says folo-n, batch 16, seed 0 and size 64.
    let mut continued = folo_vision::TrainConfig::for_arch("folo-s");
    (continued.batch, continued.seed) = (8, 42);
    (continued.epochs, continued.nbs, continued.clip_grad_norm) = (3, 16, 1.0);
    (continued.augment.degrees, continued.loss.cls_gain) = (5.0, 0.7);
    write_run(&home, "run_continued", &data, None, Some(&serde_json::to_value(&continued).unwrap()));
    continued.lora_rank = 4;
    write_run(&home, "run_lora", &data, None, Some(&serde_json::to_value(&continued).unwrap()));

    // folo2 legacy, transfer, current, optimizer mismatch, wd_eff, and named lr.
    let base_cfg = json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 });
    let mut legacy = folo_vision::TrainConfig { arch: "folo2-n".into(), ..Default::default() };
    legacy.auto_rule = 5;
    let mut legacy_ft = legacy.clone();
    legacy_ft.transfer = true;
    let current = folo_vision::TrainConfig::for_arch("folo2-n");
    let mut with_wd_eff = current.clone();
    (with_wd_eff.weight_decay, with_wd_eff.wd_eff) = (0.0005, Some(0.006));
    let mut named_adam = folo_vision::TrainConfig::for_arch_and_optimizer(
        "folo2-n",
        folo_vision::train::OptimizerChoice::Adamw,
    );
    named_adam.lr0 = 0.001;
    for (id, cfg, wp, train) in [
        ("run_v2_legacy_scratch", base_cfg.clone(), None, &legacy),
        (
            "run_v2_legacy_ft",
            merge(base_cfg.clone(), json!({ "weights": "m_v2seed" })),
            Some(v2_seed.as_path()),
            &legacy_ft,
        ),
        ("run_v2_legacy_transfer", base_cfg.clone(), None, &legacy_ft),
        ("run_v2_new", base_cfg.clone(), None, &current),
        (
            "run_v2_cont_opt_mismatch",
            merge(base_cfg.clone(), json!({ "optimizer": "adamw" })),
            None,
            &current,
        ),
        ("run_v2_wd_eff", base_cfg.clone(), None, &with_wd_eff),
        ("run_v2_cont_named_lr", base_cfg, None, &named_adam),
    ] {
        write_run_with(
            &home,
            id,
            &data,
            cfg,
            Some("folo2-n"),
            wp,
            Some(&serde_json::to_value(train).unwrap()),
        );
    }

    let (app, _) = Http::real_cpu(&home);
    let legacy_recipe = [
        "weight_decay=0.0005",
        "o2o_keeps_tal=false",
        "loss.box_gain=7.5",
        "loss.tal.eps_free=false",
        "loss.box_loss=ciou",
        "loss.dfl_ot_weight=0",
        "musgd.ortho=ns5",
        "musgd.geo=legacy",
        "decoupled_wd=false",
        "cautious_wd=false",
    ];
    let mut want_legacy = legacy_recipe.to_vec();
    want_legacy.extend(["auto_rule=3", "warmup_floor=100"]);
    assert_eq!(sets(&cli(&app, "run_legacy").await), want_legacy);
    let mut want_cloud = legacy_recipe.to_vec();
    want_cloud.push("auto_rule=1");
    assert_eq!(sets(&cli(&app, "run_cloud").await), want_cloud);

    let c_old = cli(&app, "run_old_ft").await;
    assert!(
        c_old.argv.iter().any(|a| a == "--weights") && sets(&c_old).iter().any(|s| s == "ema_run_fraction=0")
    );
    assert!(sets(&cli(&app, "run_new_ft").await).is_empty());

    // Their `musgd` has no `ortho`: they trained before it existed, with `ns5`.
    assert_eq!(sets(&cli(&app, "run_tuned").await), ["musgd.ortho=ns5", "auto_rule=4"]);
    assert_eq!(
        sets(&cli(&app, "run_custom").await),
        ["musgd.ortho=ns5", "auto_rule=4", "musgd.muon=0.3", "musgd.sgd=0.7"]
    );
    assert_eq!(sets(&cli(&app, "run_scratch").await), ["musgd.ortho=ns5"]);
    let c0 = cli(&app, "run_continued").await;
    assert_eq!(sets(&c0), ["nbs=16", "clip_grad_norm=1", "augment.degrees=5", "loss.cls_gain=0.7"]);
    assert!(c0.cli.contains(" --model folo-s --epochs 3 --batch 8 --seed 42 --set "), "{}", c0.cli);
    app.err_get("/api/runs/run_lora/cli", 400, "invalid_config").await;

    let c1 = cli(&app, "run_v2_legacy_scratch").await;
    let s1 = sets(&c1);
    assert!(c1.cli.contains("--model folo2-n"));
    for needle in [
        "musgd.geo=legacy",
        "loss.tal.eps_free=false",
        "loss.box_loss=ciou",
        "loss.box_gain=7.5",
        "decoupled_wd=false",
        "cautious_wd=false",
        "weight_decay=0.0005",
        "auto_rule=5",
    ] {
        assert!(s1.iter().any(|x| x == needle), "missing {needle} in {s1:?}");
    }
    let c2 = cli(&app, "run_v2_legacy_ft").await;
    let s2 = sets(&c2);
    assert!(c2.argv.iter().any(|a| a == "--weights") && !c2.argv.iter().any(|a| a == "--model"));
    assert!(s2.iter().any(|x| x == "auto_rule=5") && s2.iter().any(|x| x == "loss.box_loss=ciou"));
    let s3 = sets(&cli(&app, "run_v2_legacy_transfer").await);
    assert!(
        s3.iter().filter(|x| x.starts_with("auto_rule=")).count() == 1
            && s3.iter().any(|x| x == "auto_rule=4")
    );
    let c4 = cli(&app, "run_v2_new").await;
    assert!(c4.cli.contains("--model folo2-n") && sets(&c4).is_empty());
    let c5 = cli(&app, "run_v2_cont_opt_mismatch").await;
    assert!(!c5.cli.contains("--optimizer adamw") && sets(&c5).is_empty());
    assert_eq!(sets(&cli(&app, "run_v2_wd_eff").await), ["weight_decay=0.0005", "wd_eff=0.006"]);
    let c7 = cli(&app, "run_v2_cont_named_lr").await;
    assert!(c7.cli.contains("--optimizer adamw") && c7.cli.contains("--lr0 0.001") && sets(&c7).is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_command_of_a_run_says_when_it_loads_another_weights_file() {
    let t = TestDir::new("runs-files");
    let (home, cache, data) = (t.join("home"), t.join("weights"), t.join("data"));
    for d in [&cache, &data] {
        std::fs::create_dir_all(d).unwrap();
    }
    let sha = |bytes: &str| Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect::<String>();
    let (start, teacher) = (t.join("start.folo"), t.join("teacher.folo"));
    std::fs::write(&start, "start").unwrap();
    std::fs::write(&teacher, "teacher").unwrap();
    let (start_name, teacher_name) = (folo_api::json::path(&start), folo_api::json::path(&teacher));
    let published = folo_api::weights::find("folo-n").unwrap().sha256;
    let (old, both) = (sha("old"), format!("folo-n, {teacher_name}"));
    let differs = |name: &str, now: &str, flag: &str| {
        format!(
            "{name} is not the file this run used (SHA-256 {} now, {} then), so the result will differ. Put the \
             earlier file back or pass its path with {flag}.",
            &now[..8],
            &old[..8]
        )
    };
    let unnamed = format!(
        "This run started from weights that the command does not name (SHA-256 {}). Add them with --weights.",
        &old[..8]
    );
    let switched = format!(
        "This run changed its teacher on the way (SHA-256 {} before), so no single command repeats it.",
        &old[..8]
    );

    let path = Some(start.as_path());
    let none = json!([]);
    type Case<'a> = (&'a str, Option<&'a str>, Option<&'a Path>, &'a str, Value, Option<String>);
    let cases: [Case; 10] = [
        ("run_same", Some("m_1"), path, "", json!({ "weights": sha("start"), "teachers": none }), None),
        (
            "run_changed",
            Some("m_1"),
            path,
            "",
            json!({ "weights": old, "teachers": none }),
            Some(differs(&start_name, &sha("start"), "--weights")),
        ),
        ("run_published", Some("folo-n"), None, "", json!({ "weights": published, "teachers": none }), None),
        (
            "run_republished",
            Some("folo-n"),
            None,
            "",
            json!({ "weights": old, "teachers": none }),
            Some(differs("folo-n", published, "--weights")),
        ),
        // The model of a Colab swarm is looked up on the server, so its command takes no path.
        (
            "run_swarm",
            Some("folo-n"),
            None,
            "",
            json!({ "weights": old, "teachers": none }),
            Some(differs("folo-n", published, "").replace(" or pass its path with ", "")),
        ),
        ("run_random", None, None, "", json!({ "weights": "none", "teachers": none }), None),
        ("run_unnamed", None, None, "", json!({ "weights": old, "teachers": none }), Some(unnamed)),
        (
            "run_teachers",
            None,
            None,
            &both,
            json!({ "weights": "none", "teachers": [published, old] }),
            Some(differs(&teacher_name, &sha("teacher"), "--teacher")),
        ),
        (
            "run_switched",
            None,
            None,
            &teacher_name,
            json!({ "weights": "none", "teachers": [sha("teacher")], "earlier_teachers": [old] }),
            Some(switched),
        ),
        ("run_unrecorded", Some("m_1"), path, "", Value::Null, None),
    ];
    for (id, weights, path, teacher, files, _) in &cases {
        let mut cfg = json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64, "weights": weights });
        if *id == "run_swarm" {
            cfg["compute"] =
                json!({ "connection_id": "cc_1", "offer_id": "t4", "max_hours": 1, "swarm_size": 2 });
        }
        let dir = write_run_with(&home, id, &data, cfg, None, *path, None);
        let mut train = serde_json::to_value(folo_vision::TrainConfig::for_arch("folo-n")).unwrap();
        train["distill"] = json!({ "teacher": teacher });
        let mut config = json!({ "train": train });
        if !files.is_null() {
            config["source_sha256"] = files.clone();
        }
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        // A cloud run has the record in its checkpoint only.
        if *id == "run_changed" {
            std::fs::remove_file(dir.join("config.json")).unwrap();
            config["train"]["source_sha256"] = files.clone();
            write_checkpoint(&dir.join("weights/last.folo"), &config["train"]);
        }
    }
    let app = Http::from_store(Arc::new(RealStore::open(home).device("cpu").published_weights(&cache)));
    for (id, .., want) in &cases {
        assert_eq!(&cli(&app, id).await.warning, want, "{id}");
    }

    // Files that change while the server runs: a start file, and published weights that are downloaded now.
    std::fs::write(&start, "another start").unwrap();
    std::fs::write(cache.join("folo-n.folo"), "a mirror").unwrap();
    for (id, name) in [("run_same", start_name.as_str()), ("run_published", "folo-n")] {
        let warning = cli(&app, id).await.warning.unwrap_or_default();
        assert!(warning.starts_with(&format!("{name} is not the file this run used")), "{id}: {warning}");
    }
    // A missing file stops the command, which says so itself.
    std::fs::remove_file(&start).unwrap();
    assert_eq!(cli(&app, "run_same").await.warning, None);
}
