//! Published weights as models, fine-tuned by name.

use std::sync::Arc;
use std::time::Duration;

use folo_server::RealStore;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use super::harness::{Http, TIMEOUT, dataset, open_sse, tiny};
use crate::common::save_model_at;

#[tokio::test(flavor = "multi_thread")]
async fn published_weights_list_as_models_and_fine_tune_by_name() {
    let t = TestDir::new("runs-published");
    let (home, cache) = (t.join("home"), t.join("weights"));
    save_model_at(&cache.join("folo-n-coco.folo"), "n", &["a", "b", "c"], 640, 9);

    let (plain_app, _) = Http::real_cpu(&home);
    let e = plain_app.err_get("/api/models/folo-n-coco", 404, "model_not_found").await;
    assert!(e.hint.unwrap().contains("folo weights pull folo-n-coco"));
    drop(plain_app);

    let s =
        Arc::new(RealStore::open(home).recheck_every(Duration::ZERO).device("cpu").published_weights(&cache));
    let app = Http::from_store(s);
    let models = app.get::<ModelList>("/api/models").await.models;
    let published: Vec<&Model> = models.iter().filter(|m| m.source == Some(ModelSource::Published)).collect();
    assert_eq!(published.len(), 1);
    let p = published[0];
    assert_eq!((p.id.as_str(), p.name.as_str(), p.arch), ("folo-n-coco", "folo-n-coco", Arch::N));
    assert!(p.about.as_deref().is_some_and(|a| a.contains("COCO")) && p.run_id.is_none());
    assert_eq!(p.path.as_deref(), Some(folo_api::json::path(cache.join("folo-n-coco.folo")).as_str()));
    assert_eq!(app.get::<Model>("/api/models/folo-n-coco").await, *p);
    let e = app.err_get("/api/models/folo-n-coco-f16", 404, "model_not_found").await;
    assert!(
        e.message.contains("not downloaded") && e.hint.unwrap().contains("folo weights pull folo-n-coco-f16")
    );

    let ds = dataset(&app, "pub", 5).await;
    let mut cfg = tiny(&ds, 1);
    cfg["weights"] = json!("folo-n-coco");
    cfg["arch"] = json!("folo-s");
    let est: RunEstimate = app.post("/api/runs/estimate", cfg.clone()).await;
    let cli = est.cli.unwrap();
    assert!(cli.contains(" --weights folo-n-coco ") && !cli.contains("--model") && est.close_mosaic == 0);
    let run: Run = app.post("/api/runs", cfg).await;
    assert_eq!((run.config.arch, run.config.weights.as_deref()), (Arch::N, Some("folo-n-coco")));
    let c: CliCommand = app.get(&format!("/api/runs/{}/cli", run.id)).await;
    let at = |flag: &str| c.argv.iter().position(|a| a == flag).map(|i| c.argv[i + 1].as_str());
    assert_eq!((at("--weights"), at("--head")), (Some("folo-n-coco"), Some("o2m")));
    assert!(at("--data").is_some_and(|d| std::path::Path::new(d).is_dir()));
    let mut sse = open_sse(&app, &run.id).await;
    assert_eq!(
        sse.until_status(TIMEOUT, &["completed", "failed"]).await.last().unwrap().1["status"],
        "completed"
    );
    let done: Run = app.get(&format!("/api/runs/{}", run.id)).await;
    assert_eq!(done.resolved.unwrap().close_mosaic, Some(0));
    assert!(
        app.get::<Model>(&format!("/api/models/{}", done.model_id.unwrap()))
            .await
            .path
            .unwrap()
            .ends_with("/weights/best.folo")
    );
    let logs: RunLogs = app.get(&format!("/api/runs/{}/logs", run.id)).await;
    assert!(
        logs.lines.iter().any(|l| l.message.contains("transferred") && l.message.contains("folo-n-coco"))
    );
}
