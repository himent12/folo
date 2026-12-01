//! A whole run: train over HTTP, evaluate, export, predict, fine-tune and reload after a restart.

use std::path::Path;

use folo_server::Store;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{
    Http, TIMEOUT, count, dataset, get_run, open_sse, run_logs, run_metrics, tiny, wait_status,
};
use crate::common::{multipart, save_model_at};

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

#[tokio::test(flavor = "multi_thread")]
async fn train_evaluate_predict_and_reload() {
    let t = TestDir::new("runs-train");
    let home = t.join("home");
    let (app, s) = Http::real_cpu(&home);
    let ds = dataset(&app, "tiny", 6).await;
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

    let run: Run = app.created("/api/runs", tiny(&ds, 2)).await;
    assert_eq!(
        (run.status, run.name.as_str(), run.epochs, run.config.imgsz),
        (RunStatus::Queued, "tiny-n", 2, 64)
    );
    assert!(run.device.contains("cpu"));
    let mut sse = open_sse(&app, &run.id).await;
    assert_eq!(sse.next_json(TIMEOUT).await.0, "status");
    let events = sse.until_status(TIMEOUT, &["completed", "failed"]).await;
    assert_eq!(events.last().unwrap().1["status"], "completed");
    assert!(count(&events, "epoch") == 2 && count(&events, "step") >= 2 && count(&events, "log") >= 1);
    let conf_ok = |c: &Value| c.as_f64().is_some_and(|c| (0.0..=1.0).contains(&c));
    for (_, v) in events.iter().filter(|(n, _)| n == "epoch") {
        assert!(conf_ok(&v["val"]["best_f1_conf"]), "SSE epoch {v}");
    }
    for (name, v) in events.iter().filter(|(n, v)| n == "step" || (n == "status" && v["status"] != "queued"))
    {
        assert_eq!((v["steps_per_epoch"].as_u64(), v["epochs"].as_u64()), (Some(2), Some(2)), "{name} {v}");
    }

    let done = get_run(&app, &run.id).await;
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

    let m = run_metrics(&app, &run.id).await;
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
    let logs = run_logs(&app, &run.id).await;
    assert!(
        logs.lines[0].message == "queued"
            && logs.lines.iter().any(|l| l.message.contains("finished 2 epochs"))
    );
    let two: RunLogs = app.get(&format!("/api/runs/{}/logs?limit=2", run.id)).await;
    assert_eq!((two.lines.len(), &two.lines[1]), (2, logs.lines.last().unwrap()));

    let samples: RunSamples = app.get(&format!("/api/runs/{}/samples", run.id)).await;
    assert_eq!((samples.epoch, samples.samples.len()), (2, 1));
    let val: ImagePage = app.get(&format!("/api/datasets/{}/images?split=val", ds.id)).await;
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
        std::fs::read_dir(home.join("cache/weights")).map_or(0, |d| {
            d.flatten().filter(|e| e.file_name().to_string_lossy().starts_with(prefix)).count()
        })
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

    let v: ValReport = app.post("/api/val", json!({ "model_id": model_id, "dataset_id": ds.id })).await;
    assert_eq!((v.split, v.images, v.imgsz), (Split::Val, 1, 64));
    assert_eq!((v.dataset_id.as_str(), v.dataset_name.as_deref()), (ds.id.as_str(), Some("tiny")));
    assert_eq!((v.val.per_class, v.val.best_f1_conf), (eval.per_class.clone(), eval.best_f1_conf));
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

    let mut ft = tiny(&ds, 1);
    (ft["weights"], ft["name"]) = (json!(model_id), json!("tuned"));
    let tuned: Run = app.post("/api/runs", ft).await;
    assert_eq!(wait_status(&app, &tuned.id, &["completed", "failed"]).await, "completed");
    assert!(run_logs(&app, &tuned.id).await.lines.iter().any(|l| l.message.starts_with("transferred")));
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
    assert_eq!((get_run(&app, &run.id).await, run_metrics(&app, &run.id).await), (done, m));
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
    assert!(e.message.starts_with("the folder of dataset 'tiny' this model trained on is gone"));
    assert!(!e.hint.unwrap().contains("dataset root"));
    std::fs::rename(&moved, &tiny_dir).unwrap();
    assert_eq!(app.get::<ModelEval>(&eval_uri).await.images, eval.images);
}

#[tokio::test(flavor = "multi_thread")]
async fn predict_maps_corrupt_and_missing_dataset_images() {
    let t = TestDir::new("predict-dataset-errors");
    let home = t.join("home");
    save_model_at(&home.join("models/tiny.folo"), "n", &["circle", "square"], 64, 1);

    let (app, _) = Http::real_cpu(&home);
    let ds = dataset(&app, "pred-errs", 2).await;
    let model_id = app.get::<ModelList>("/api/models").await.models[0].id.clone();
    let page: ImagePage = app.get(&format!("/api/datasets/{}/images", ds.id)).await;
    let ds_dir = Path::new(&ds.path);

    std::fs::write(ds_dir.join(&page.images[0].file), b"not an image").unwrap();
    let p0 = json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": page.images[0].id });
    app.err_post("/api/predict", p0, 422, "image_decode_failed").await;

    std::fs::remove_file(ds_dir.join(&page.images[1].file)).unwrap();
    let p1 = json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": page.images[1].id });
    let e = app.err_post("/api/predict", p1, 404, "image_not_found").await;
    assert!(e.hint.as_deref().unwrap_or("").contains("reload"), "{e:?}");
}
