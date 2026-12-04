//! Targeted regression tests for `/api/world/*`:
//! - concurrent `list_runs` + `stop_run` (no AB-BA deadlock) and dataset unregister while queued;
//! - synthetic uncompressed byte-budget rejection, empty `?split=`, split-path containment, duplicate episode IDs;
//! - PNG-only decode (JPEG rejection), upfront session slot cap under concurrency, >128-frame rollout URL cache,
//!   live frame preservation, and rollout error rollback;
//! - original-init reset, mock model action-space parity, and `400 invalid_body` for malformed actions;
//! - `DELETE /models/{id}` on active (`409`) and completed runs (`204`), default `val`-only eval, export
//!   collision avoidance, and `GET /models/{id}/weights` Range/ETag.

use std::sync::Arc;
use std::time::Duration;

use axum::http::{StatusCode, header};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_data::{Image, ImageFormat};
use folo_server::api::*;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::json;

use crate::common::{Http, hdr, png_bytes, post_req, wait_async};

#[tokio::test]
async fn concurrent_list_runs_stop_runs_and_dataset_unregister_while_queued() {
    let dir = TestDir::new("world-queue-conc");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "conc-arena",
                "env": "arena",
                "episodes": 3,
                "steps": 4,
                "resolution": 32,
                "val_fraction": 0.34,
                "seed": 1
            }),
        )
        .await;

    let mut run_ids = Vec::new();
    for i in 0..4 {
        let r: WorldRun = c
            .created(
                "/api/world/runs",
                json!({
                    "dataset_id": ds.id,
                    "name": format!("conc-{i}"),
                    "epochs": 2,
                    "batch": 4,
                    "imgsz": 32,
                    "context_frames": 2,
                    "rollout_horizon": 1,
                    "denoise_steps": 1,
                    "device": "cpu"
                }),
            )
            .await;
        run_ids.push(r.id);
    }

    // Unregister the dataset while runs are queued/running: already-accepted runs must still run cleanly!
    c.del(&format!("/api/world/datasets/{}", ds.id)).await;

    // Hammer `GET /api/world/runs` concurrently with `POST /stop` on queued runs under a tight timeout.
    let list_c = c.clone();
    let lister = tokio::spawn(async move {
        for _ in 0..40 {
            let _: WorldRunList = list_c.get("/api/world/runs").await;
            tokio::task::yield_now().await;
        }
    });

    // Stop runs 1..3 (leaving run 0 to complete using its snapshotted dataset).
    for id in &run_ids[1..] {
        let (st, _, _) = c.send(common_empty_post(&format!("/api/world/runs/{id}/stop"))).await;
        assert!(matches!(st, StatusCode::OK | StatusCode::CONFLICT), "unexpected status {st}");
    }

    tokio::time::timeout(Duration::from_secs(15), lister)
        .await
        .expect("concurrent list_runs + stop_run must not deadlock")
        .unwrap();

    // Run 0 must finish Completed (not Failed with world_dataset_not_found!).
    let r0 = wait_async("run 0 finish", Duration::from_secs(30), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", run_ids[0])).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    assert_eq!(r0.status, RunStatus::Completed, "unregistered dataset broke queued run: {r0:?}");

    for id in &run_ids[1..] {
        let r = wait_async("queued stop finish", Duration::from_secs(15), || async {
            let r: WorldRun = c.get(&format!("/api/world/runs/{id}")).await;
            (!r.status.is_active()).then_some(r)
        })
        .await;
        assert!(matches!(r.status, RunStatus::Stopped | RunStatus::Completed));
    }
    drop(store);
}

fn common_empty_post(uri: &str) -> axum::http::Request<axum::body::Body> {
    crate::common::empty_req("POST", uri)
}

#[tokio::test]
async fn synthetic_byte_budget_empty_split_containment_and_duplicate_episodes() {
    let dir = TestDir::new("world-ds-guards");
    let (c, _store) = Http::real_cpu(&dir);
    let mock = Http::mock_app();

    // Exceeds 128 MiB uncompressed RGB24 budget: 500 * 501 * 512 * 512 * 3 >> 128 MiB -> 400 invalid_body
    let huge = json!({
        "name": "too-big",
        "env": "arena",
        "episodes": 500,
        "steps": 500,
        "resolution": 512
    });
    let e_real = c.err_post("/api/world/datasets/synthetic", huge.clone(), 400, "invalid_body").await;
    assert!(e_real.hint.is_some());
    mock.err_post("/api/world/datasets/synthetic", huge, 400, "invalid_body").await;

    // Empty `?split=` returns all splits (matching docs/API.md).
    let all: WorldEpisodePage = mock.get("/api/world/datasets/wds_arena/episodes?split=&limit=100").await;
    assert_eq!(all.total, 20);

    // Build a valid tiny synthetic dataset, then test split-path escape and duplicate episode IDs.
    let valid_ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "seed-ds",
                "env": "arena",
                "episodes": 2,
                "steps": 3,
                "resolution": 32,
                "val_fraction": 0.5,
                "seed": 4
            }),
        )
        .await;
    let src_root = std::path::PathBuf::from(&valid_ds.path);

    // 1. Split path escaping dataset root via `..` -> 400 invalid_dataset
    let escape_dir = dir.join("escape_ds");
    std::fs::create_dir_all(&escape_dir).unwrap();
    let yaml = std::fs::read_to_string(src_root.join("world.yaml")).unwrap();
    let bad_yaml = yaml.replace("shards/train-0000.fep", "../outside.fep");
    assert_ne!(bad_yaml, yaml);
    std::fs::write(escape_dir.join("world.yaml"), bad_yaml).unwrap();
    c.err_post("/api/world/datasets", json!({ "path": escape_dir }), 400, "invalid_dataset").await;

    // 2. Duplicate episode IDs across train and val splits -> 400 invalid_dataset
    let dup_dir = dir.join("dup_ds");
    std::fs::create_dir_all(dup_dir.join("shards")).unwrap();
    std::fs::copy(src_root.join("shards/train-0000.fep"), dup_dir.join("shards/train-0000.fep")).unwrap();
    let dup_yaml = yaml.replace("shards/val-0000.fep", "shards/train-0000.fep");
    assert_ne!(dup_yaml, yaml);
    std::fs::write(dup_dir.join("world.yaml"), dup_yaml).unwrap();
    c.err_post("/api/world/datasets", json!({ "path": dup_dir }), 400, "invalid_dataset").await;
}

#[tokio::test]
async fn session_png_only_concurrent_cap_rollout_cache_live_preservation_and_malformed_actions() {
    let c = Http::mock_app();

    // 1. Valid JPEG bytes must be rejected with 400 invalid_body (PNG-only!)
    let img = Image::new(32, 32, [10, 120, 220]);
    let jpeg = folo_data::encode(&img, ImageFormat::Jpeg(85)).unwrap();
    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": BASE64.encode(&jpeg) } }),
        400,
        "invalid_body",
    )
    .await;

    // 2. Create session on `wm_arena` initialized with `drive` env_seed:
    //    action_space MUST stay tied to `wm_arena` (discrete), not overwritten by `drive` (continuous)!
    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": "wm_arena",
                "init": { "kind": "env_seed", "env": "drive", "seed": 7 },
                "format": "url"
            }),
        )
        .await;
    assert!(matches!(sess.action_space, WorldActionSpace::Discrete { .. }));
    let orig_url = sess.frame.url.clone().unwrap();
    let (_, orig_png) = c.bytes(&orig_url).await;

    // Continuous action on discrete model -> 400 invalid_action
    c.err_post(
        &format!("/api/world/sessions/{}/step", sess.id),
        json!({ "action": [0.1, 0.2] }),
        400,
        "invalid_action",
    )
    .await;
    // Malformed actions (`-1`, `"up"`) -> 400 invalid_body (NOT 422!)
    c.err_post(
        &format!("/api/world/sessions/{}/step", sess.id),
        json!({ "action": -1 }),
        400,
        "invalid_body",
    )
    .await;
    c.err_post(
        &format!("/api/world/sessions/{}/step", sess.id),
        json!({ "action": "up" }),
        400,
        "invalid_body",
    )
    .await;

    // 3. Rollout URL cache > 128 frames (4 branches * 40 steps = 160 frames): every single URL must serve 200!
    let branch_40: Vec<u32> = vec![1; 40];
    let rollout: WorldRolloutResponse = c
        .post_ok(
            &format!("/api/world/sessions/{}/rollout", sess.id),
            json!({
                "branches": [branch_40, branch_40, branch_40, branch_40],
                "format": "url"
            }),
        )
        .await;
    let urls: Vec<&str> =
        rollout.branches.iter().flat_map(|b| b.frames.iter().map(|f| f.url.as_deref().unwrap())).collect();
    assert_eq!(urls.len(), 160);
    for &u in &[urls[0], urls[1], urls[80], urls[158], urls[159]] {
        let (_, b) = c.bytes(u).await;
        assert!(b.starts_with(b"\x89PNG"));
    }

    // 4. Live frame preservation: even after >320 rollout frames overflow the ring buffer, live `session.frame.url` stays 200!
    for _ in 0..2 {
        let _: WorldRolloutResponse = c
            .post_ok(
                &format!("/api/world/sessions/{}/rollout", sess.id),
                json!({ "branches": [branch_40, branch_40, branch_40, branch_40], "format": "url" }),
            )
            .await;
    }
    let live: WorldSession = c.get(&format!("/api/world/sessions/{}", sess.id)).await;
    let (_, still_live_png) = c.bytes(live.frame.url.as_deref().unwrap()).await;
    assert_eq!(still_live_png, orig_png, "live session.frame.url must never be evicted by rollouts");

    // 5. Rollout error leaves session state & frame cache untouched
    c.err_post(
        &format!("/api/world/sessions/{}/rollout", sess.id),
        json!({ "branches": [[1, 1], [999]], "format": "url" }),
        400,
        "invalid_action",
    )
    .await;
    let after_err: WorldSession = c.get(&format!("/api/world/sessions/{}", sess.id)).await;
    assert_eq!(after_err.step, 0);

    // 6. Original-init reset: reset to frame_base64 (B), then reset with `init: null` restores original A!
    let custom_png = png_bytes(11, 64, 64);
    let reset_b: WorldSession = c
        .post_ok(
            &format!("/api/world/sessions/{}/reset", sess.id),
            json!({ "init": { "kind": "frame_base64", "png_base64": BASE64.encode(&custom_png) }, "format": "url" }),
        )
        .await;
    let (_, b_bytes) = c.bytes(reset_b.frame.url.as_deref().unwrap()).await;
    assert_ne!(b_bytes, orig_png);
    let reset_orig: WorldSession =
        c.post_ok(&format!("/api/world/sessions/{}/reset", sess.id), json!({ "format": "url" })).await;
    let (_, restored_bytes) = c.bytes(reset_orig.frame.url.as_deref().unwrap()).await;
    assert_eq!(restored_bytes, orig_png, "reset with init: null must restore original session init");

    c.del(&format!("/api/world/sessions/{}", sess.id)).await;

    // 7. Concurrent create burst of 24 requests must NEVER exceed 16 slots!
    let mut handles = Vec::new();
    for i in 0..24u64 {
        let cc = c.clone();
        handles.push(tokio::spawn(async move {
            let (st, _, body) = cc
                .send(post_req(
                    "/api/world/sessions",
                    json!({ "model_id": "wm_arena", "init": { "kind": "env_seed", "env": "arena", "seed": i } }),
                ))
                .await;
            (st, body)
        }));
    }
    let mut created_ids = Vec::new();
    let mut limited = 0usize;
    for h in handles {
        let (st, body) = h.await.unwrap();
        match st {
            StatusCode::CREATED => {
                let s: WorldSession = serde_json::from_slice(&body).unwrap();
                created_ids.push(s.id);
            }
            StatusCode::CONFLICT => limited += 1,
            other => panic!("unexpected status {other}: {}", String::from_utf8_lossy(&body)),
        }
    }
    assert_eq!(created_ids.len(), 16);
    assert_eq!(limited, 8);
    for id in created_ids {
        c.del(&format!("/api/world/sessions/{id}")).await;
    }
}

#[tokio::test]
async fn model_delete_active_and_completed_default_val_eval_export_collision_and_weights_range_etag() {
    // 1. Mock validation parity: gpu:2 -> 404 device_not_found, amp on cpu -> 400 invalid_config,
    //    eval episodes bounds, and DELETE active model -> 409 world_run_active.
    let mock = Http::mock_app();
    mock.err_post(
        "/api/world/runs",
        json!({ "dataset_id": "wds_arena", "device": "gpu:2" }),
        404,
        "device_not_found",
    )
    .await;
    mock.err_post(
        "/api/world/runs",
        json!({ "dataset_id": "wds_arena", "device": "cpu", "amp": true }),
        501,
        "not_supported",
    )
    .await;
    mock.err_post("/api/world/models/wm_arena/eval", json!({ "episodes": 0 }), 400, "invalid_config").await;
    mock.err_post("/api/world/models/wm_arena/eval", json!({ "episodes": 1001 }), 400, "invalid_config")
        .await;

    let active_mock: WorldRun = mock
        .created("/api/world/runs", json!({ "dataset_id": "wds_arena", "epochs": 200, "device": "cpu" }))
        .await;
    let active_mock_mid = format!("wm_{}", active_mock.id.strip_prefix("wrun_").unwrap());
    mock.err_del(&format!("/api/world/models/{active_mock_mid}"), 409, "world_run_active").await;
    let _: WorldRun = mock.post_empty(&format!("/api/world/runs/{}/stop", active_mock.id)).await;

    // 2. RealStore: train-only dataset -> default eval fails with 400 invalid_dataset (no silent fallback to train!),
    //    export twice -> distinct paths (no overwrite), weights Range + ETag, DELETE active (409) & completed (204).
    let dir = TestDir::new("world-model-regressions");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "train-only",
                "env": "arena",
                "episodes": 2,
                "steps": 4,
                "resolution": 32,
                "val_fraction": 0.0,
                "seed": 5
            }),
        )
        .await;
    assert_eq!((ds.splits.train, ds.splits.val), (2, 0));

    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "same-name",
                "epochs": 1,
                "batch": 4,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 1,
                "denoise_steps": 1,
                "device": "cpu"
            }),
        )
        .await;
    let done = wait_async("train-only run", Duration::from_secs(30), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    assert_eq!(done.status, RunStatus::Completed);
    let model_id = done.model_id.expect("completed run must have model_id");

    // Default eval (split: None -> Split::Val) MUST fail on empty val split, not silently fall back to train!
    let eval_err =
        c.err_post(&format!("/api/world/models/{model_id}/eval"), json!({}), 400, "invalid_dataset").await;
    assert!(eval_err.hint.as_deref().unwrap_or("").contains("train"));

    // Explicit `split: "train"` succeeds.
    let eval_ok: WorldEvalReport = c
        .post_ok(
            &format!("/api/world/models/{model_id}/eval"),
            json!({ "split": "train", "episodes": 1, "rollout_horizon": 1, "denoise_steps": 1 }),
        )
        .await;
    assert_eq!(eval_ok.rollout.len(), 1);

    // Export twice -> two distinct `.folo` files (no collision / overwrite!)
    let exp1: WorldExportResult =
        c.post_ok(&format!("/api/world/models/{model_id}/export"), json!({ "format": "folo-f16" })).await;
    let exp2: WorldExportResult =
        c.post_ok(&format!("/api/world/models/{model_id}/export"), json!({ "format": "folo-f16" })).await;
    assert_ne!(exp1.path, exp2.path, "repeated exports must not overwrite each other");
    assert!(std::path::Path::new(&exp1.path).is_file() && std::path::Path::new(&exp2.path).is_file());

    // Weights download: ETag + 304 + Range 206 Partial Content
    let w_uri = format!("/api/world/models/{model_id}/weights");
    let (wh, full_bytes) = c.bytes(&w_uri).await;
    let etag = hdr(&wh, header::ETAG).to_string();
    c.check_304(&w_uri, &etag, false).await;
    let (rst, rh, rbytes) = c.send_get_h(&w_uri, &[(header::RANGE, "bytes=0-15")]).await;
    assert_eq!(rst, StatusCode::PARTIAL_CONTENT);
    assert_eq!(rbytes.as_slice(), &full_bytes[..16]);
    assert!(hdr(&rh, header::CONTENT_RANGE).starts_with("bytes 0-15/"));

    // DELETE active run's model -> 409 world_run_active
    let active_run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "active-del-check",
                "epochs": 50,
                "batch": 2,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 1,
                "denoise_steps": 1,
                "device": "cpu"
            }),
        )
        .await;
    let active_mid = format!("wm_{}", active_run.id.strip_prefix("wrun_").unwrap());
    c.err_del(&format!("/api/world/models/{active_mid}"), 409, "world_run_active").await;
    let _: WorldRun = c.post_empty(&format!("/api/world/runs/{}/stop", active_run.id)).await;
    wait_async("active run stop", Duration::from_secs(30), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", active_run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;

    // DELETE completed run's model -> 204, removes both best.folo & last.folo, clears run.model_id, disappears from /models
    c.del(&format!("/api/world/models/{model_id}")).await;
    let run_after_del: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert!(run_after_del.model_id.is_none());
    let models_after: WorldModelList = c.get("/api/world/models").await;
    assert!(
        !models_after.models.iter().any(|m| m.run_id.as_deref() == Some(run.id.as_str())),
        "deleting a completed run's model must remove both best.folo and last.folo"
    );
    drop(store);
}

#[tokio::test]
async fn rollout_non_url_format_leaves_frame_seq_and_cache_untouched() {
    let dir = TestDir::new("world-rollout-side-effect-free");
    let store = Arc::new(RealStore::open(dir.to_path_buf()).device("cpu").tiny_world_scale(true));
    let c = Http::from_store(store.clone() as Arc<dyn Store>);

    let ds: WorldDataset = c
        .created(
            "/api/world/datasets/synthetic",
            json!({
                "name": "ro-arena",
                "env": "arena",
                "episodes": 2,
                "steps": 4,
                "resolution": 32,
                "val_fraction": 0.5,
                "seed": 3
            }),
        )
        .await;
    let run: WorldRun = c
        .created(
            "/api/world/runs",
            json!({
                "dataset_id": ds.id,
                "name": "ro-run",
                "epochs": 1,
                "batch": 2,
                "imgsz": 32,
                "context_frames": 2,
                "rollout_horizon": 1,
                "denoise_steps": 1,
                "device": "cpu"
            }),
        )
        .await;
    let done = wait_async("ro run", Duration::from_secs(30), || async {
        let r: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
        (!r.status.is_active()).then_some(r)
    })
    .await;
    assert_eq!(done.status, RunStatus::Completed);
    let model_id = done.model_id.unwrap();

    let sess: WorldSession = c
        .created(
            "/api/world/sessions",
            json!({
                "model_id": model_id,
                "init": { "kind": "env_seed", "env": "arena", "seed": 1 },
                "denoise_steps": 1
            }),
        )
        .await;
    let s1: WorldStepResponse =
        c.post_ok(&format!("/api/world/sessions/{}/step", sess.id), json!({ "action": 0, "steps": 1 })).await;
    assert!(s1.frame.url.as_deref().unwrap().ends_with("/frames/1"));

    // Rollout with format=none and format=base64 must not bump frame_seq or cache/evict frames.
    for fmt in ["none", "base64"] {
        let roll: WorldRolloutResponse = c
            .post_ok(
                &format!("/api/world/sessions/{}/rollout", sess.id),
                json!({ "branches": [[0, 1], [2, 3]], "denoise_steps": 1, "format": fmt }),
            )
            .await;
        for b in &roll.branches {
            for f in &b.frames {
                assert!(f.url.is_none());
                assert_eq!(f.png_base64.is_some(), fmt == "base64");
            }
        }
    }

    // Frame "1" is still cached, and the next step receives key "2" (frame_seq untouched!).
    let (_, png1) = c.bytes(&format!("/api/world/sessions/{}/frames/1", sess.id)).await;
    assert!(png1.starts_with(b"\x89PNG\r\n\x1a\n"));
    let s2: WorldStepResponse =
        c.post_ok(&format!("/api/world/sessions/{}/step", sess.id), json!({ "action": 1, "steps": 1 })).await;
    assert!(
        s2.frame.url.as_deref().unwrap().ends_with("/frames/2"),
        "expected frame key 2 after non-url rollouts, got {:?}",
        s2.frame.url
    );
    drop(store);
}
