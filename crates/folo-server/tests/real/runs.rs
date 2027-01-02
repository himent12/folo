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

use crate::common::{Http, dir_names, merge, multipart, save_model_at, write_files};
use crate::{TIMEOUT, tiny};

fn write_checkpoint(path: &Path, train: &Value) {
    let meta = BTreeMap::from([("folo.train".to_string(), train.to_string())]);
    let w = folo_core::Tensor::from_vec(vec![0f32], [1]).unwrap();
    folo_nn::io::safetensors::write_file(path, Some(&meta), &[("w".into(), w)]).unwrap();
}

fn sets(c: &CliCommand) -> Vec<String> {
    c.argv.windows(2).filter(|w| w[0] == "--set").map(|w| w[1].clone()).collect()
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
            (json!({ "epochs": 2 }), 422, "invalid_body", ""),
        ],
    )
    .await;
    assert!(app.runs_list().await.is_empty());

    let run: Run = app.created("/api/runs", tiny(&ds.id, 2)).await;
    assert_eq!((run.status, run.name.as_str(), run.epochs), (RunStatus::Queued, "tiny-n", 2));
    let mut sse = app.run_sse(&run.id).await;
    assert_eq!(sse.next_json(TIMEOUT).await.0, "status");
    let events = sse.until_status(TIMEOUT, &["completed", "failed"]).await;
    assert_eq!(events.last().unwrap().1["status"], "completed");
    assert_eq!(events.iter().filter(|(n, _)| n == "epoch").count(), 2);

    let done = app.run_get(&run.id).await;
    assert_eq!((done.status, done.epoch, done.steps_per_epoch, done.step), (RunStatus::Completed, 2, 2, 4));
    let best = done.best.unwrap();
    let model_id = done.model_id.clone().unwrap();
    for f in
        ["run.json", "config.json", "metrics.jsonl", "log.jsonl", "weights/best.folo", "weights/last.folo"]
    {
        assert!(home.join("runs").join(&run.id).join(f).is_file(), "{f}");
    }

    let m = app.run_metrics(&run.id).await;
    assert_eq!(m.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [1, 2, 3, 4]);
    assert_eq!(m.epochs.iter().map(|e| e.epoch).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(m.epochs[best.epoch as usize - 1].val.map50_95, best.map50_95);
    let thin: RunMetrics = app.get(&format!("/api/runs/{}/metrics?every=3", run.id)).await;
    assert_eq!(thin.steps.iter().map(|s| s.step).collect::<Vec<_>>(), [3, 4]);
    let logs = app.run_logs(&run.id).await;
    assert!(
        logs.lines[0].message == "queued"
            && logs.lines.iter().any(|l| l.message.contains("finished 2 epochs"))
    );
    assert_eq!(app.get::<RunLogs>(&format!("/api/runs/{}/logs?limit=2", run.id)).await.lines.len(), 2);

    let samples = app.run_samples(&run.id, "").await;
    let val = app.ds_imgs(&ds.id, "?split=val").await;
    assert_eq!((samples.epoch, samples.samples.len()), (2, val.images.len()));
    assert_eq!(app.run_samples(&run.id, "?epoch=1").await.epoch, 1);
    app.err_get(&format!("/api/runs/{}/samples?epoch=3", run.id), 404, "epoch_not_available").await;

    // Models listing, o2o/f16 metadata inspection, and weights cache.
    let models = app.models_list().await;
    let model = app.model_get(&model_id).await;
    let trained = TrainedWith { amp: false, imgsz: 64, epochs: 2 };
    assert_eq!(
        (model.arch, model.head, model.trained_with, model.precision, model.fused),
        (Arch::N, Head::O2m, Some(trained), Some(ModelPrecision::F32), Some(false))
    );
    assert_eq!(done.resolved.clone().unwrap().optimizer, ResolvedOptimizer::Musgd);

    let zoo = home.join("models");
    std::fs::create_dir_all(&zoo).unwrap();
    let mut cfg = folo_nn::io::ModelConfig::new("n", 2).unwrap();
    cfg.head = "o2o".into();
    let mut o2o = folo_vision::FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(3)).unwrap();
    o2o.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    o2o.save(zoo.join("nms-free.folo")).unwrap();
    assert_eq!(app.models_list().await.iter().find(|m| m.name == "nms-free").unwrap().head, Head::O2o);
    std::fs::remove_file(zoo.join("nms-free.folo")).unwrap();
    app.err_get("/api/models/m_none", 404, "model_not_found").await;

    let (_, body) = app.bytes(&format!("/api/models/{model_id}/weights")).await;
    let (_, f16) = app.bytes(&format!("/api/models/{model_id}/weights?format=f16")).await;
    assert!(f16.len() < body.len() / 2);
    let cached = |prefix: &str| {
        dir_names(&home.join("cache/weights")).into_iter().filter(|n| n.starts_with(prefix)).count()
    };
    assert_eq!(cached(&format!("{model_id}.")), 1);

    // Eval, val, export, and predict (JSON + multipart + errors).
    let eval_uri = format!("/api/models/{model_id}/eval");
    let eval = app.model_eval(&model_id).await;
    assert_eq!((eval.images, eval.split, eval.confusion.len()), (1, Some(Split::Val), 3));
    assert_eq!(app.model_eval(&model_id).await, eval);
    assert!(home.join("cache/eval").join(format!("{model_id}.json")).is_file());

    let v = app.val_report(json!({ "model_id": model_id, "dataset_id": ds.id, "preset": "fast" })).await;
    assert_eq!((v.split, v.images, v.val.per_class), (Split::Val, 1, eval.per_class.clone()));
    let vt = app
        .val_report(json!({ "model_id": model_id, "dataset_id": ds.id, "split": "train", "imgsz": 96 }))
        .await;
    assert_eq!(vt.images, 5);
    app.err_post("/api/val", json!({ "model_id": "m_none", "dataset_id": ds.id }), 404, "model_not_found")
        .await;

    let x = app.model_export(&model_id, json!({ "format": "folo-f16" })).await;
    assert_ne!(app.model_export(&model_id, json!({ "format": "folo-f16" })).await.path, x.path);
    let onnx = app.model_export(&model_id, json!({ "format": "onnx" })).await;
    assert_eq!(&std::fs::read(&onnx.path).unwrap()[..2], &[0x08, 8]);

    let p = json!({ "model_id": model_id, "dataset_id": ds.id, "image_id": "0", "conf": 0.001 });
    let r = app.predict(p.clone()).await;
    assert!(r.cold && !r.boxes.is_empty() && r.device == "cpu");
    let img_bytes = std::fs::read(home.join("datasets/tiny").join(&val.images[0].file)).unwrap();
    let req2 = multipart(
        "/api/predict",
        &[("model_id", &model_id), ("conf", "0.001")],
        &[("image", "image.jpg", Some("application/octet-stream"), &img_bytes)],
    );
    let r2: PredictResponse = app.ok(req2).await;
    assert!(!r2.cold && !r2.boxes.is_empty());
    app.err(
        multipart(
            "/api/predict",
            &[("model_id", &model_id)],
            &[("image", "x.jpg", Some("application/octet-stream"), b"not an image")],
        ),
        422,
        "image_decode_failed",
    )
    .await;
    app.err_post(
        "/api/predict",
        json!({ "model_id": "m_none", "dataset_id": ds.id, "image_id": "0" }),
        404,
        "model_not_found",
    )
    .await;

    // Fine-tune, restart reload, and run deletion cleanup.
    let tuned: Run =
        app.post("/api/runs", merge(tiny(&ds.id, 1), json!({ "weights": model_id, "name": "tuned" }))).await;
    assert_eq!(app.wait_run_status(&tuned.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    assert!(app.run_logs(&tuned.id).await.lines.iter().any(|l| l.message.starts_with("transferred")));

    drop((sse, app));
    s.shutdown();
    drop(s);
    let (app, _) = Http::real_cpu(&home);
    assert_eq!((app.run_get(&run.id).await, app.run_metrics(&run.id).await), (done, m));
    assert_eq!(
        (app.models_list().await.len(), app.model_eval(&model_id).await, app.predict(p).await.boxes),
        (models.len() + 2, eval.clone(), r.boxes)
    );

    let tuned_model = format!("m_{}", tuned.id.trim_start_matches("run_"));
    app.bytes(&format!("/api/models/{tuned_model}/weights?format=f16")).await;
    assert_eq!(cached(&format!("{tuned_model}.")), 1);
    app.run_del(&tuned.id).await;
    assert!(!home.join("runs").join(&tuned.id).exists() && cached(&format!("{tuned_model}.")) == 0);
    app.err_get(&format!("/api/runs/{}", tuned.id), 404, "run_not_found").await;
    app.err_post("/api/runs", json!({ "resume_run_id": tuned.id }), 404, "run_not_found").await;

    // Split fallback, swapped classes error, moved dataset error, and corrupt/missing dataset image prediction errors.
    let yaml = home.join("datasets/tiny/data.yaml");
    let text = std::fs::read_to_string(&yaml).unwrap();
    std::fs::create_dir_all(home.join("datasets/tiny/images/none")).unwrap();
    std::fs::write(&yaml, text.replace("val: images/val", "val: images/none")).unwrap();
    let fell = app.model_eval(&model_id).await;
    assert_eq!(
        (fell.split, fell.split_fallback.unwrap().reason.as_str()),
        (Some(Split::Train), "empty_split")
    );
    std::fs::write(
        &yaml,
        text.replace("\"circle\"", "\"tmp\"")
            .replace("\"square\"", "\"circle\"")
            .replace("\"tmp\"", "\"square\""),
    )
    .unwrap();
    assert!(app.err_get(&eval_uri, 400, "invalid_dataset").await.message.contains("same order"));
    std::fs::write(&yaml, &text).unwrap();

    let (tiny_dir, moved) = (home.join("datasets/tiny"), home.join("datasets/tiny-moved"));
    std::fs::rename(&tiny_dir, &moved).unwrap();
    assert!(
        app.err_get(&eval_uri, 404, "path_not_found").await.hint.unwrap().contains("move the folder back")
    );
    app.ds_del(&ds.id).await;
    assert!(!app.err_get(&eval_uri, 404, "path_not_found").await.hint.unwrap().contains("dataset root"));
    std::fs::rename(&moved, &tiny_dir).unwrap();
    assert_eq!(app.model_eval(&model_id).await.images, eval.images);

    // Corrupt and missing dataset image prediction errors.
    let ds2 = app.synth_ds("pred-errs", 2).await;
    let page = app.ds_imgs(&ds2.id, "").await;
    std::fs::write(Path::new(&ds2.path).join(&page.images[0].file), b"not an image").unwrap();
    let p_img =
        |i: usize| json!({ "model_id": model_id, "dataset_id": ds2.id, "image_id": page.images[i].id });
    app.err_post("/api/predict", p_img(0), 422, "image_decode_failed").await;
    std::fs::remove_file(Path::new(&ds2.path).join(&page.images[1].file)).unwrap();
    let e = app.err_post("/api/predict", p_img(1), 404, "image_not_found").await;
    assert!(e.hint.as_deref().unwrap_or("").contains("reload"));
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
    let p = app.model_get("folo-n").await;
    assert_eq!((p.id.as_str(), p.arch, p.source), ("folo-n", Arch::N, Some(ModelSource::Published)));

    let ds = app.synth_ds("pub", 5).await;
    let cfg = merge(tiny(&ds.id, 1), json!({ "weights": "folo-n", "arch": "folo-s" }));
    let est: RunEstimate = app.post("/api/runs/estimate", cfg.clone()).await;
    assert!(est.cli.unwrap().contains(" --weights folo-n ") && est.close_mosaic == 0);
    let run: Run = app.post("/api/runs", cfg).await;
    assert_eq!((run.config.arch, run.config.weights.as_deref()), (Arch::N, Some("folo-n")));
    assert_eq!(app.wait_run_status(&run.id, TIMEOUT, &["completed", "failed"]).await, "completed");
    let logs = app.run_logs(&run.id).await;
    assert!(logs.lines.iter().any(|l| l.message.contains("transferred") && l.message.contains("folo-n")));
}

#[tokio::test(flavor = "multi_thread")]
async fn cli_reproduction_recipes_and_source_warnings() {
    let t = TestDir::new("runs-cli-recipes");
    let (home, cache, data) = (t.join("home"), t.join("weights"), t.join("data"));
    std::fs::create_dir_all(&cache).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    let v2_seed = t.join("seed_folo2n.folo");
    write_checkpoint(&v2_seed, &json!({ "arch": "folo2-n" }));
    let base = json!({ "dataset_id": "ds_legacy", "epochs": 3, "imgsz": 64 });
    let wr = |id: &str, cfg: Value, arch: Option<&str>, wp: Option<&Path>, tr: Option<&Value>| {
        write_run_with(&home, id, &data, cfg, arch, wp, tr)
    };

    // Legacy scratch, cloud checkpoint fallback, continued overrides, LoRA rejection, and folo2 recipes.
    let leg = json!({ "dataset_id": "ds_legacy", "epochs": 3, "auto_rule": 3 });
    wr("run_legacy", base.clone(), None, None, Some(&leg));
    let cloud = wr("run_cloud", base.clone(), None, None, None);
    write_checkpoint(&cloud.join("weights/last.folo"), &json!({ "epochs": 3, "warmup_floor": 0 }));

    let mut cont = folo_vision::TrainConfig::for_arch("folo-s");
    (cont.batch, cont.seed, cont.epochs, cont.nbs, cont.clip_grad_norm) = (8, 42, 3, 16, 1.0);
    (cont.augment.degrees, cont.loss.cls_gain) = (5.0, 0.7);
    wr("run_continued", base.clone(), None, None, Some(&serde_json::to_value(&cont).unwrap()));
    cont.lora_rank = 4;
    wr("run_lora", base.clone(), None, None, Some(&serde_json::to_value(&cont).unwrap()));

    let mut v2_leg = folo_vision::TrainConfig { arch: "folo2-n".into(), ..Default::default() };
    v2_leg.auto_rule = 5;
    let mut v2_adam = folo_vision::TrainConfig::for_arch_and_optimizer(
        "folo2-n",
        folo_vision::train::OptimizerChoice::Adamw,
    );
    v2_adam.lr0 = 0.001;
    let ft_cfg = merge(base.clone(), json!({ "weights": "m_v2seed" }));
    wr("run_v2_ft", ft_cfg, Some("folo2-n"), Some(&v2_seed), Some(&serde_json::to_value(&v2_leg).unwrap()));
    wr("run_v2_adam", base.clone(), Some("folo2-n"), None, Some(&serde_json::to_value(&v2_adam).unwrap()));

    // Source SHA-256 mismatch and switched-teacher warnings.
    let sha = |b: &str| Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect::<String>();
    let (start, teacher) = (t.join("start.folo"), t.join("teacher.folo"));
    write_files(&t, &[("start.folo", "start"), ("teacher.folo", "teacher")]);
    let (start_name, teacher_name) = (folo_api::json::path(&start), folo_api::json::path(&teacher));
    let old = sha("old");
    type SrcCase<'a> = (&'a str, Option<&'a str>, Option<&'a Path>, &'a str, Value, Option<&'a str>);
    let src_cases: [SrcCase; 3] = [
        ("run_same", Some("m_1"), Some(&start), "", json!({ "weights": sha("start"), "teachers": [] }), None),
        (
            "run_changed",
            Some("m_1"),
            Some(&start),
            "",
            json!({ "weights": old, "teachers": [] }),
            Some("is not the file this run used"),
        ),
        (
            "run_switched",
            None,
            None,
            &teacher_name,
            json!({ "weights": "none", "teachers": [sha("teacher")], "earlier_teachers": [old] }),
            Some("changed its teacher"),
        ),
    ];
    for (id, weights, path, teach, files, _) in &src_cases {
        let dir = wr(id, merge(base.clone(), json!({ "weights": weights })), None, *path, None);
        let mut train = serde_json::to_value(folo_vision::TrainConfig::for_arch("folo-n")).unwrap();
        train["distill"] = json!({ "teacher": teach });
        if *id == "run_changed" {
            train["source_sha256"] = files.clone();
            write_checkpoint(&dir.join("weights/last.folo"), &train);
        } else {
            let body = json!({ "train": train, "source_sha256": files });
            std::fs::write(dir.join("config.json"), body.to_string()).unwrap();
        }
    }

    let app = Http::from_store(Arc::new(RealStore::open(home).device("cpu").published_weights(&cache)));
    assert!(sets(&app.run_cli("run_legacy").await).contains(&"auto_rule=3".into()));
    assert!(sets(&app.run_cli("run_cloud").await).contains(&"auto_rule=1".into()));
    let c0 = app.run_cli("run_continued").await;
    assert_eq!(sets(&c0), ["nbs=16", "clip_grad_norm=1", "augment.degrees=5", "loss.cls_gain=0.7"]);
    assert!(c0.cli.contains(" --model folo-s --epochs 3 --batch 8 --seed 42 --set "));
    app.err_get("/api/runs/run_lora/cli", 400, "invalid_config").await;

    let c2 = app.run_cli("run_v2_ft").await;
    assert!(c2.argv.iter().any(|a| a == "--weights") && !c2.argv.iter().any(|a| a == "--model"));
    assert!(sets(&c2).contains(&"auto_rule=5".into()));
    let ca = app.run_cli("run_v2_adam").await;
    assert!(ca.cli.contains("--optimizer adamw") && ca.cli.contains("--lr0 0.001") && sets(&ca).is_empty());

    for (id, .., want) in &src_cases {
        let got = app.run_cli(id).await.warning;
        match want {
            None => assert_eq!(got, None, "{id}"),
            Some(needle) => assert!(got.as_deref().unwrap_or("").contains(needle), "{id}: {got:?}"),
        }
    }
    std::fs::write(&start, "another start").unwrap();
    assert!(
        app.run_cli("run_same")
            .await
            .warning
            .unwrap_or_default()
            .starts_with(&format!("{start_name} is not the file"))
    );
    std::fs::remove_file(&start).unwrap();
    assert_eq!(app.run_cli("run_same").await.warning, None);
}
