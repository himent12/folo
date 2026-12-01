//! Mock metrics and their operating point, throughput, run estimates and the benchmark probe.

use std::sync::Arc;

use folo_server::api::*;
use folo_server::{MockStore, Options, Server};
use serde_json::{Value, json};

use super::common::Http;

#[tokio::test]
async fn mock_metrics_carry_the_operating_point() {
    let c = Http::mock_app();
    let conf_ok = |x: Option<f32>| {
        x.is_some_and(|v| (0.001..1.0).contains(&v) && (v * 1000.0 - (v * 1000.0).round()).abs() < 1e-3)
    };
    for m in c.get::<ModelList>("/api/models").await.models {
        let metrics = m.metrics.unwrap();
        assert!(conf_ok(metrics.best_f1_conf), "{}: {metrics:?}", m.id);
        let ev: ModelEval = c.get(&format!("/api/models/{}/eval", m.id)).await;
        assert_eq!(ev.best_f1_conf, metrics.best_f1_conf);
        let run: Run = c.get(&format!("/api/runs/{}", m.run_id.as_deref().unwrap())).await;
        let ds: Dataset = c.get(&format!("/api/datasets/{}", run.config.dataset_id)).await;
        assert_eq!((ev.dataset_id.as_deref(), ev.dataset_name.as_deref()), (Some(&*ds.id), Some(&*ds.name)));
        assert_eq!(
            (ev.split, ev.split_fallback, ev.confusion_conf, ev.confusion_iou),
            (Some(Split::Val), None, Some(0.25), Some(0.45))
        );
    }
    for r in c.get::<RunList>("/api/runs").await.runs {
        let hist: RunMetrics = c.get(&format!("/api/runs/{}/metrics", r.id)).await;
        assert!(!hist.epochs.is_empty() || r.epoch == 0);
        for e in &hist.epochs {
            assert!(conf_ok(e.val.best_f1_conf), "{} epoch {}", r.id, e.epoch);
        }
    }
    let hist: RunMetrics = c.get("/api/runs/run_1a01/metrics").await;
    assert!(serde_json::to_value(&hist.epochs[0]).unwrap()["val"]["best_f1_conf"].is_number());
    let r: ValReport =
        c.post("/api/val", json!({ "model_id": "m_31aa", "dataset_id": "ds_5a1e", "conf": 0.6 })).await;
    assert!(r.val.best_f1_conf.unwrap() >= 0.6 && r.dataset_name.as_deref() == Some("shapes-1k"));
}

#[tokio::test]
async fn mock_model_metrics_match_their_run_epoch() {
    let c = Http::mock_app();
    let models: ModelList = c.get("/api/models").await;
    let (mut bad, mut checked) = (Vec::new(), 0);
    for m in models.models.iter().filter(|m| m.run_id.is_some()) {
        let rid = m.run_id.as_deref().unwrap();
        let run: Run = c.get(&format!("/api/runs/{rid}")).await;
        let hist: RunMetrics = c.get(&format!("/api/runs/{rid}/metrics")).await;
        let best = run.best.unwrap().epoch;
        let v = &hist.epochs.iter().find(|e| e.epoch == best).unwrap().val;
        let from_run = ModelMetrics {
            map50: v.map50,
            map50_95: v.map50_95,
            precision: v.precision,
            recall: v.recall,
            best_f1_conf: v.best_f1_conf,
        };
        if m.metrics != Some(from_run) {
            bad.push(format!("{}: stored {:?} vs {rid} epoch {best}", m.id, m.metrics));
        }
        type Field = (&'static str, fn(&ClassMetrics) -> f32, f32);
        let fields: [Field; 4] = [
            ("precision", |x| x.precision, v.precision),
            ("recall", |x| x.recall, v.recall),
            ("map50", |x| x.map50, v.map50),
            ("map50_95", |x| x.map50_95, v.map50_95),
        ];
        for (name, f, overall) in fields {
            let mean = v.per_class.iter().map(f).sum::<f32>() / v.per_class.len() as f32;
            if (mean - overall).abs() > 1e-3 {
                bad.push(format!("{rid} epoch {best}: {name} {overall} vs {mean}"));
            }
        }
        let ev: ModelEval = c.get(&format!("/api/models/{}/eval", m.id)).await;
        if ev.best_f1_conf != from_run.best_f1_conf {
            bad.push(format!("{}: /eval conf {:?}", m.id, ev.best_f1_conf));
        }
        for (e, r) in ev.per_class.iter().zip(&v.per_class) {
            if (e.precision - r.precision).abs() > 0.01
                || (e.recall - r.recall).abs() > 0.01
                || (e.map50 - r.map50).abs() > 0.01
            {
                bad.push(format!("{} class {}", m.id, e.class));
            }
        }
        checked += 1;
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    assert!(checked >= 5);
}

#[tokio::test]
async fn mock_throughput_table_labels_both_sources() {
    let c = Http::mock_app();
    let s: SystemResponse = c.get("/api/system").await;
    for f in [FEATURE_THROUGHPUT, FEATURE_RUN_ESTIMATE, FEATURE_BENCHMARK] {
        assert!(s.features.iter().any(|x| x == f), "{f}");
    }
    let raw: Value = c.get("/api/system/throughput").await;
    let t: ThroughputTable = serde_json::from_value(raw.clone()).unwrap();
    assert_eq!((&*t.device, &*t.device_name), ("gpu:0", "NVIDIA GeForce RTX 4080 SUPER"));
    assert_eq!(raw["training"][0]["source"], "measured");
    let n640 = t
        .training
        .iter()
        .find(|r| r.device == "gpu:0" && r.arch == Arch::N && r.imgsz == 640 && !r.amp)
        .unwrap();
    assert_eq!((n640.source, n640.samples, n640.note.as_ref()), (ThroughputSource::Measured, 99, None));
    let m = n640.mosaic.unwrap();
    assert!(m.low <= m.imgs_per_s && m.imgs_per_s <= m.high && m.samples == 81);
    assert!(n640.close_mosaic.is_some() && n640.val.is_some() && n640.updated.is_some());
    assert!(n640.peak_vram_bytes.is_some_and(|b| b > 3_000_000_000) && n640.batch == 16);
    assert_eq!((n640.imgs_per_s, &*n640.measured_on), (m.imgs_per_s, "NVIDIA GeForce RTX 4080 SUPER"));

    let mut keys = std::collections::HashSet::new();
    for r in &t.training {
        assert!(keys.insert((r.device.clone(), r.arch, r.imgsz, r.amp)));
        if r.source == ThroughputSource::Reference {
            assert_eq!((r.samples, r.updated.as_ref()), (0, None));
            assert!(r.note.as_ref().is_some_and(|n| n.contains("docs/BENCHMARKS.md")));
        }
    }
    assert_eq!(
        t.training
            .iter()
            .find(|r| r.arch == Arch::X && r.imgsz == 640 && r.device == "gpu:0" && !r.amp)
            .unwrap()
            .source,
        ThroughputSource::Reference
    );
    assert!(
        t.training.iter().any(|r| r.device == "cpu" && !r.amp)
            && !t.training.iter().any(|r| r.device == "cpu" && r.amp)
    );
    let inf = t.inference.iter().find(|r| r.source == ThroughputSource::Measured).unwrap();
    assert_eq!((inf.arch, inf.imgsz, inf.precision, inf.samples), (Arch::N, 640, InferPrecision::F32, 214));
    assert!((inf.imgs_per_s - 1000.0 / inf.latency_ms).abs() < 0.1);
    assert!(
        t.inference
            .iter()
            .any(|r| r.precision == InferPrecision::F16 && r.source == ThroughputSource::Reference)
    );
    assert_eq!(c.get::<Value>("/api/system/throughput").await, raw);
}

#[tokio::test]
async fn mock_run_estimates() {
    let c = Http::mock_app();
    let e: RunEstimate =
        c.post("/api/runs/estimate", json!({ "dataset_id": "ds_5a1e", "epochs": 100 })).await;
    assert_eq!(
        (e.source, e.confidence, e.val_source),
        (ThroughputSource::Measured, Confidence::High, ThroughputSource::Measured)
    );
    assert!(e.basis.exact && e.basis.samples == 99 && e.basis.updated.is_some());
    assert_eq!((e.train_images, e.val_images, e.batches_per_epoch, e.epochs), (800, 200, 50, 100));
    let phases: Vec<_> = e.phases.iter().map(|p| (p.phase, p.epochs)).collect();
    assert_eq!(phases, [(PhaseKind::Mosaic, 90), (PhaseKind::CloseMosaic, 10)]);
    let sum: f64 = e.phases.iter().map(|p| p.epochs as f64 * p.epoch_s).sum::<f64>() + e.startup_s;
    assert!(
        (sum - e.est_total_s).abs() < 1.0
            && e.est_total_s_low < e.est_total_s
            && e.est_total_s < e.est_total_s_high
    );
    assert_eq!(
        (e.vram_source, e.est_peak_vram_bytes),
        (Some(ThroughputSource::Measured), Some(3_652_000_000))
    );

    let e: RunEstimate =
        c.post("/api/runs/estimate", json!({ "dataset_id": "ds_5a1e", "arch": "folo-m" })).await;
    assert_eq!(
        (e.source, e.confidence, e.basis.exact, e.basis.arch),
        (ThroughputSource::Measured, Confidence::Medium, false, Arch::S)
    );

    let cpu_req = json!({ "dataset_id": "ds_5a1e", "device": "cpu", "imgsz": 320, "epochs": 10 });
    let e: RunEstimate = c.post("/api/runs/estimate", cpu_req).await;
    assert_eq!(
        (e.source, e.confidence, &*e.device, e.close_mosaic),
        (ThroughputSource::Reference, Confidence::Low, "cpu", 5)
    );
    assert!(
        e.basis.note.contains("docs/BENCHMARKS.md")
            && e.est_peak_vram_bytes.is_none()
            && e.vram_source.is_none()
    );
    assert_eq!(e.phases.iter().map(|p| p.epochs).collect::<Vec<_>>(), [5, 5]);
    let cli = e.cli.unwrap();
    assert!(cli.starts_with("folo train --data ") && cli.ends_with("--epochs 10 --imgsz 320 --device cpu"));

    // Fine-tuning adopts the weights' arch and omits `--model` in CLI output.
    let other =
        c.get::<ModelList>("/api/models").await.models.into_iter().find(|m| m.arch != Arch::N).unwrap();
    let nano: RunEstimate =
        c.post("/api/runs/estimate", json!({ "dataset_id": "ds_5a1e", "arch": "folo-n" })).await;
    let exp: RunEstimate =
        c.post("/api/runs/estimate", json!({ "dataset_id": "ds_5a1e", "arch": other.arch })).await;
    assert_ne!(nano.est_total_s, exp.est_total_s);
    let fw: RunEstimate = c
        .post("/api/runs/estimate", json!({ "dataset_id": "ds_5a1e", "arch": "folo-n", "weights": other.id }))
        .await;
    assert_eq!((fw.est_total_s, fw.basis.arch), (exp.est_total_s, exp.basis.arch));
    let wcli = fw.cli.unwrap();
    assert!(wcli.contains("--weights ") && !wcli.contains("--model "));

    c.err_posts(
        "/api/runs/estimate",
        &[
            (json!({ "dataset_id": "ds_nope" }), 404, "dataset_not_found", ""),
            (json!({ "dataset_id": "ds_5a1e", "epochs": 0 }), 400, "invalid_config", ""),
            (json!({ "epochs": 3 }), 422, "invalid_body", ""),
            (
                json!({ "dataset_id": "ds_5a1e", "distill": { "teacher": "folo-n-coco" } }),
                400,
                "invalid_config",
                "",
            ),
            (json!({ "dataset_id": "ds_5a1e", "device": "cpu", "amp": true }), 501, "not_supported", ""),
            (json!({ "dataset_id": "ds_5a1e", "device": "gpu:1" }), 404, "device_not_found", ""),
            (json!({ "dataset_id": "ds_5a1e", "augment": { "mosaic": -1.0 } }), 400, "invalid_config", ""),
            (json!({ "dataset_id": "ds_5a1e", "resume_run_id": "run_1" }), 422, "invalid_body", ""),
            (json!({ "dataset_id": "ds_5a1e", "checkpoint": "m_31aa" }), 422, "invalid_body", ""),
        ],
    )
    .await;
    for path in ["/api/runs/estimate", "/api/runs"] {
        for typo in [
            json!({ "dataset_id": "ds_5a1e", "batch_size": 4 }),
            json!({ "dataset_id": "ds_5a1e", "augment": { "mosiac": 0.0 } }),
            json!({ "dataset_id": "ds_5a1e", "compute": { "connection_id": "cc_1", "offer_id": "o_1", "max_hour": 1.0 } }),
        ] {
            c.err_post(path, typo, 422, "invalid_body").await;
        }
    }

    let long = json!({ "dataset_id": "ds_5a1e", "name": "n".repeat(65) });
    let _: RunEstimate = c.post("/api/runs/estimate", long.clone()).await;
    c.err_post("/api/runs", long, 400, "invalid_config").await;
    assert_eq!(c.get::<RunList>("/api/runs").await.runs.len(), 7);

    let run: Run = c.post("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 3, "name": "a b" })).await;
    let cmd: CliCommand = c.get(&format!("/api/runs/{}/cli", run.id)).await;
    assert_eq!(&cmd.argv[..2], ["folo", "train"]);
    assert!(cmd.cli.ends_with("--name 'a b' --epochs 3"));
    c.err_get("/api/runs/run_nope/cli", 404, "run_not_found").await;
    assert!(c.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == FEATURE_RUN_CLI));
}

#[tokio::test]
async fn mock_benchmark_probe() {
    let c = Http::mock_app();
    let r: BenchmarkReport = c.post("/api/system/benchmark", json!({})).await;
    assert_eq!((r.training.arch, r.training.imgsz, r.training.amp), (Arch::N, 320, false));
    assert_eq!(
        (r.training.source, r.training.samples, r.training.probes),
        (ThroughputSource::Measured, 1, 1)
    );
    assert!(r.train_imgs_per_s > 300.0 && r.latency_ms > 0.0 && r.predictions >= 5);
    let t: ThroughputTable = c.get("/api/system/throughput").await;
    assert_eq!(
        t.training
            .iter()
            .find(|x| x.arch == Arch::N && x.imgsz == 320 && !x.amp && x.device == "gpu:0")
            .unwrap()
            .source,
        ThroughputSource::Measured
    );

    for bad in [json!({ "budget_s": 0.5 }), json!({ "imgsz": 100 })] {
        c.err_post("/api/system/benchmark", bad, 400, "invalid_body").await;
    }
    let none = Http(
        Server::new(
            Arc::new(MockStore::new().with_tensor_cores(folo_server::mock::MockTensorCores::None)),
            Options::default(),
        )
        .router(),
    );
    none.err_post("/api/system/benchmark", json!({ "amp": true }), 501, "not_supported").await;
    let run: Run = c.post("/api/runs", json!({ "dataset_id": "ds_5a1e", "epochs": 2 })).await;
    c.err_post("/api/system/benchmark", json!({}), 409, "run_active").await;
    let _: Run = c.post(&format!("/api/runs/{}/stop", run.id), json!({})).await;
}
