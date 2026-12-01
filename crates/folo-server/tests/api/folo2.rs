//! End-to-end `folo2` (`folo2-n`..`folo2-x`) HTTP API coverage on both `MockStore` and `RealStore`.

use std::time::Duration;

use folo_server::Store;
use folo_server::api::*;
use folo_server::store::{FEATURE_FOLO2_ARCH, TileConfig, TtaConfig};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{Http, wait_async};

const RUN_TIMEOUT: Duration = Duration::from_secs(120);

async fn wait_run(c: &Http, id: &str, what: &str, pred: impl Fn(&Run) -> bool) -> Run {
    wait_async(what, RUN_TIMEOUT, || async {
        let r: Run = c.get(&format!("/api/runs/{id}")).await;
        pred(&r).then_some(r)
    })
    .await
}

async fn assert_arch(c: &Http, id: &str, arch: &str) -> Value {
    let (h, b) = c.bytes(&format!("/api/models/{id}")).await;
    assert_eq!(h.get("x-folo-arch").and_then(|v| v.to_str().ok()), Some(arch));
    serde_json::from_slice(&b).unwrap()
}

#[tokio::test]
async fn folo2_capability_estimate_cli_and_cloud_refusal_on_mock() {
    let (c, _server, store) = Http::mock();
    assert!(c.get::<Health>("/api/health").await.features.iter().any(|f| f == FEATURE_FOLO2_ARCH));
    assert!(c.get::<SystemResponse>("/api/system").await.features.iter().any(|f| f == FEATURE_FOLO2_ARCH));
    let ds = c.get::<DatasetList>("/api/datasets").await.datasets[0].id.clone();

    let est: Value = c
        .post(
            "/api/runs/estimate",
            json!({ "dataset_id": ds, "arch": "folo2-s", "epochs": 2, "batch": 4, "imgsz": 64 }),
        )
        .await;
    assert!(est.is_object());
    let cloud = json!({ "connection_id": "cc_4d2a", "offer_id": "gpu_rtx4090" });
    c.err_post(
        "/api/runs",
        json!({ "dataset_id": ds, "arch": "folo2-n", "epochs": 1, "compute": cloud }),
        400,
        "invalid_config",
    )
    .await;

    let run: Run = c
        .post(
            "/api/runs",
            json!({ "dataset_id": ds, "name": "mock-v2", "arch": "folo2-n", "epochs": 1, "batch": 4 }),
        )
        .await;
    assert!(
        c.get::<Value>(&format!("/api/runs/{}/cli", run.id)).await["cli"]
            .as_str()
            .unwrap()
            .contains("--model folo2-n")
    );

    store.pass_time(Duration::from_secs(60));
    let done: Run = c.get(&format!("/api/runs/{}", run.id)).await;
    assert_eq!(done.status, RunStatus::Completed, "{done:?}");
    let scratch_res = done.resolved.as_ref().expect("mock folo2 scratch resolved");
    assert_eq!(scratch_res.lr0, folo_nn::optim::AUTO_V2_SCRATCH_LR0, "{scratch_res:?}");
    assert!((scratch_res.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
    assert_eq!(scratch_res.musgd.as_ref().map(|m| (m.muon, m.sgd)), Some((0.5, 0.5)));
    let mid = done.model_id.expect("mock folo2 model_id");
    let mj = assert_arch(&c, &mid, "folo2-n").await;
    assert_eq!(
        (&mj["arch_name"], &mj["params"], &mj["flops_g"]),
        (&json!("folo2-n"), &json!(1_980_992), &json!(5.43))
    );
    let list: Value = c.get("/api/models").await;
    assert_eq!(
        list["models"].as_array().unwrap().iter().find(|m| m["id"] == mid).unwrap()["arch_name"],
        "folo2-n"
    );

    for path in ["/api/runs/estimate", "/api/runs"] {
        let body = json!({ "dataset_id": ds, "weights": mid, "epochs": 1, "compute": cloud });
        c.err_post(path, body, 400, "invalid_config").await;
    }
    let ft: Run =
        c.post("/api/runs", json!({ "dataset_id": ds, "weights": mid, "epochs": 1, "batch": 4 })).await;
    assert!(ft.name.contains("folo2-n"), "mock fine-tune default name preserves folo2-n: {}", ft.name);
    store.pass_time(Duration::from_secs(60));
    let ft_done: Run = c.get(&format!("/api/runs/{}", ft.id)).await;
    let ft_res = ft_done.resolved.as_ref().expect("mock folo2 fine-tune resolved");
    assert_eq!(ft_res.lr0, 0.01, "transfer fine-tune keeps lr0=0.01: {ft_res:?}");
    assert!((ft_res.weight_decay - folo_vision::train::FOLO2_CAUTIOUS_WEIGHT_DECAY).abs() < 1e-12);
    assert_eq!(ft_res.musgd.as_ref().map(|m| (m.muon, m.sgd)), Some((0.2, 1.0)));
}

#[tokio::test]
async fn folo2_real_store_train_val_predict_and_export_end_to_end() {
    let dir = TestDir::new("api-folo2-real");
    let (c, store) = Http::real(dir.to_path_buf());
    let ds: Dataset = c.post("/api/datasets/synthetic", json!({ "name": "v2-shapes", "images": 8, "imgsz": 64, "classes": ["circle", "square"], "seed": 14 })).await;
    let run_cfg = |name: &str, epochs: u32| {
        json!({
            "dataset_id": ds.id, "name": name, "arch": "folo2-n", "epochs": epochs, "batch": 4,
            "imgsz": 64, "device": "cpu", "augment": { "close_mosaic": 1 }
        })
    };
    let created: Run = c.post("/api/runs", run_cfg("real-v2", 1)).await;
    assert!(
        c.get::<Value>(&format!("/api/runs/{}/cli", created.id)).await["cli"]
            .as_str()
            .unwrap()
            .contains("--model folo2-n")
    );

    let done = wait_run(&c, &created.id, "folo2 run", |r| {
        !matches!(r.status, RunStatus::Queued | RunStatus::Running)
    })
    .await;
    assert_eq!(done.status, RunStatus::Completed);
    let mid = done.model_id.unwrap();
    let mj = assert_arch(&c, &mid, "folo2-n").await;
    assert_eq!((&mj["arch_name"], &mj["flops_g"]), (&json!("folo2-n"), &json!(0.05)));

    let mdir = dir.join("models");
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::copy(mj["path"].as_str().unwrap(), mdir.join("fixture2.folo")).unwrap();
    let list: Value = c.get("/api/models").await;
    let arr = list["models"].as_array().unwrap();
    for (k, v) in [("id", &*mid), ("id", &*format!("{mid}-last")), ("name", "fixture2")] {
        assert_eq!(arr.iter().find(|m| m[k] == v).unwrap()["arch_name"], "folo2-n");
    }

    let cloud = json!({ "connection_id": "cc_missing", "offer_id": "off_missing" });
    let bad = json!({ "dataset_id": ds.id, "arch": "folo2-n", "epochs": 1, "batch": 4, "imgsz": 64, "compute": cloud });
    assert!(c.err_post("/api/runs", bad, 400, "invalid_config").await.message.contains("folo2"));

    let val: Value = c
        .post("/api/val", json!({ "model_id": mid, "dataset_id": ds.id, "diagnostics": true, "worst": 2 }))
        .await;
    assert_eq!(val["imgsz"], 64);
    assert!(val["diagnostics"]["images_diagnosed"].as_u64().unwrap() >= 1);

    let img_id =
        c.get::<ImagePage>(&format!("/api/datasets/{}/images?split=val&limit=1", ds.id)).await.images[0]
            .id
            .clone();
    let tile =
        TileConfig { tile_width: 32, tile_height: 32, overlap_x: 0.2, overlap_y: 0.2, ..Default::default() };
    let tta = TtaConfig { scales: vec![1.0], ..Default::default() };
    for extra in [json!({}), json!({ "tile": tile }), json!({ "tta": tta })] {
        let mut body = json!({ "model_id": mid, "dataset_id": ds.id, "image_id": img_id, "conf": 0.01 });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let p: PredictResponse = c.post("/api/predict", body).await;
        assert_eq!((p.image.width, p.image.height), (64, 64));
    }

    let ex_f16: ExportResult =
        c.post(&format!("/api/models/{mid}/export"), json!({ "format": "folo-f16" })).await;
    assert!(std::path::Path::new(&ex_f16.path).is_file() && ex_f16.bytes > 0);
    let ex_onnx: ExportResult = c
        .post(&format!("/api/models/{mid}/export"), json!({ "format": "onnx", "dynamic_batch": true }))
        .await;
    assert!(ex_onnx.path.ends_with(".onnx") && ex_onnx.bytes > 0);
    let has_names = |b: &[u8]| {
        let s = String::from_utf8_lossy(b);
        s.contains("\"0\":\"circle\"") && s.contains("\"1\":\"square\"")
    };
    assert!(has_names(&std::fs::read(&ex_onnx.path).unwrap()));
    for fmt in ["f16", "onnx"] {
        let (_, b) = c.bytes(&format!("/api/models/{mid}/weights?format={fmt}")).await;
        assert!(!b.is_empty() && (fmt != "onnx" || has_names(&b)));
    }
    assert!(c.get::<ModelEval>(&format!("/api/models/{mid}/eval")).await.images >= 1);
    let tp: ThroughputTable = c.get("/api/system/throughput").await;
    assert!(tp.training.iter().all(|r| r.source != ThroughputSource::Measured));
    assert!(tp.inference.iter().all(|r| r.source != ThroughputSource::Measured));

    // Tamper `folo.arch` to `"folo-n"` on a `folo2-n` checkpoint: `folo.config` still resolves `folo2-n`.
    let src = std::fs::read(&ex_f16.path).unwrap();
    let hlen = u64::from_le_bytes(src[..8].try_into().unwrap()) as usize;
    let mut hdr: Value = serde_json::from_slice(&src[8..8 + hlen]).unwrap();
    hdr["__metadata__"]["folo.arch"] = json!("folo-n");
    let mut hb = serde_json::to_vec(&hdr).unwrap();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    std::fs::write(
        mdir.join("tampered-v2.folo"),
        [&(hb.len() as u64).to_le_bytes()[..], &hb, &src[8 + hlen..]].concat(),
    )
    .unwrap();
    let tid = c
        .get::<ModelList>("/api/models")
        .await
        .models
        .into_iter()
        .find(|m| m.name == "tampered-v2")
        .unwrap()
        .id;
    assert_arch(&c, &tid, "folo2-n").await;

    for w in [&mid, &tid] {
        let body = json!({ "dataset_id": ds.id, "weights": w, "epochs": 1, "batch": 4, "imgsz": 64, "compute": cloud });
        c.err_post("/api/runs", body, 400, "invalid_config").await;
    }

    let long: Run = c.post("/api/runs", run_cfg("real-v2-resume", 200)).await;
    wait_run(&c, &long.id, "epoch 1", |r| r.epoch >= 1).await;
    let _: Run = c.post_empty(&format!("/api/runs/{}/stop", long.id)).await;
    let stopped_ep = wait_run(&c, &long.id, "stopped", |r| r.status == RunStatus::Stopped).await.epoch;
    for bad in [
        json!({ "resume_run_id": long.id, "arch": "folo-n" }),
        json!({ "resume_run_id": long.id, "compute": cloud }),
    ] {
        c.err_post("/api/runs", bad, 400, "invalid_config").await;
    }
    let resumed: Run = c.post("/api/runs", json!({ "resume_run_id": long.id, "arch": "folo2-n" })).await;
    assert_eq!(resumed.id, long.id);
    wait_run(&c, &long.id, "resumed epoch", |r| r.epoch > stopped_ep).await;
    let _: Run = c.post_empty(&format!("/api/runs/{}/stop", long.id)).await;
    wait_run(&c, &long.id, "clean stop", |r| {
        !matches!(r.status, RunStatus::Queued | RunStatus::Running | RunStatus::Stopping)
    })
    .await;
    store.shutdown();
}
