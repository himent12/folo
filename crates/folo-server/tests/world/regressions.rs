//! Targeted regression tests for `/api/world/*`:
//! - concurrent `list_runs` + `stop_run` (no AB-BA deadlock) and dataset unregister while queued;
//! - synthetic uncompressed byte-budget rejection, empty `?split=`, split-path containment, duplicate episode IDs;
//! - PNG-only decode (JPEG rejection), upfront session slot cap under concurrency, >128-frame rollout URL cache,
//!   live frame preservation, rollout error rollback, original-init reset, and `400 invalid_body` for malformed actions;
//! - `DELETE /models/{id}` on active (`409`), `-last` (preserving `best.folo`), and completed runs (`204`),
//!   default `val`-only eval, export collision avoidance, and `GET /models/{id}/weights` Range/ETag.

use std::time::Duration;

use axum::http::{StatusCode, header};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_data::{Image, ImageFormat};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::json;

use crate::common::{Http, empty_req, hdr, png_bytes, post_req};
use crate::{env_session, real_world, start_world_run, synth_world, wait_wrun_done};

#[tokio::test]
async fn concurrent_list_runs_stop_runs_and_dataset_unregister_while_queued() {
    let (_dir, store, c) = real_world("world-queue-conc");
    let ds = synth_world(&c, "conc-arena", "arena", json!({ "steps": 4, "seed": 1 })).await;

    let mut run_ids = Vec::new();
    for i in 0..4 {
        let r = start_world_run(
            &c,
            &ds.id,
            json!({ "name": format!("conc-{i}"), "epochs": 2, "rollout_horizon": 1 }),
        )
        .await;
        run_ids.push(r.id);
    }

    // Unregistering while runs are queued must not break already-accepted runs.
    c.del(&format!("/api/world/datasets/{}", ds.id)).await;

    let list_c = c.clone();
    let lister = tokio::spawn(async move {
        for _ in 0..40 {
            let _: WorldRunList = list_c.get("/api/world/runs").await;
            tokio::task::yield_now().await;
        }
    });

    for id in &run_ids[1..] {
        let (st, _, _) = c.send(empty_req("POST", &format!("/api/world/runs/{id}/stop"))).await;
        assert!(matches!(st, StatusCode::OK | StatusCode::CONFLICT), "unexpected status {st}");
    }
    tokio::time::timeout(Duration::from_secs(15), lister)
        .await
        .expect("concurrent list_runs + stop_run must not deadlock")
        .unwrap();

    assert_eq!(wait_wrun_done(&c, &run_ids[0]).await.status, RunStatus::Completed);
    for id in &run_ids[1..] {
        assert!(matches!(wait_wrun_done(&c, id).await.status, RunStatus::Stopped | RunStatus::Completed));
    }
    drop(store);
}

#[tokio::test]
async fn synthetic_byte_budget_empty_split_containment_and_duplicate_episodes() {
    let dir = TestDir::new("world-ds-guards");
    let (c, _store) = Http::real_cpu(&dir);
    let mock = Http::mock_app();

    let huge = json!({ "name": "too-big", "env": "arena", "episodes": 500, "steps": 500, "resolution": 512 });
    assert!(
        c.err_post("/api/world/datasets/synthetic", huge.clone(), 400, "invalid_body").await.hint.is_some()
    );
    mock.err_post("/api/world/datasets/synthetic", huge, 400, "invalid_body").await;

    let all: WorldEpisodePage = mock.get("/api/world/datasets/wds_arena/episodes?split=&limit=100").await;
    assert_eq!(all.total, 20);

    let valid_ds = synth_world(
        &c,
        "seed-ds",
        "arena",
        json!({ "episodes": 2, "steps": 3, "val_fraction": 0.5, "seed": 4 }),
    )
    .await;
    let src_root = std::path::PathBuf::from(&valid_ds.path);
    let yaml = std::fs::read_to_string(src_root.join("world.yaml")).unwrap();

    // Split path escaping dataset root via `..` and duplicate episode IDs across splits both -> 400 invalid_dataset.
    let escape_dir = dir.join("escape_ds");
    std::fs::create_dir_all(&escape_dir).unwrap();
    let bad_yaml = yaml.replace("shards/train-0000.fep", "../outside.fep");
    assert_ne!(bad_yaml, yaml);
    std::fs::write(escape_dir.join("world.yaml"), bad_yaml).unwrap();

    let dup_dir = dir.join("dup_ds");
    std::fs::create_dir_all(dup_dir.join("shards")).unwrap();
    std::fs::copy(src_root.join("shards/train-0000.fep"), dup_dir.join("shards/train-0000.fep")).unwrap();
    let dup_yaml = yaml.replace("shards/val-0000.fep", "shards/train-0000.fep");
    assert_ne!(dup_yaml, yaml);
    std::fs::write(dup_dir.join("world.yaml"), dup_yaml).unwrap();

    c.err_posts(
        "/api/world/datasets",
        &[
            (json!({ "path": escape_dir }), 400, "invalid_dataset", ""),
            (json!({ "path": dup_dir }), 400, "invalid_dataset", ""),
        ],
    )
    .await;
}

#[tokio::test]
async fn session_png_only_concurrent_cap_rollout_cache_live_preservation_and_malformed_actions() {
    let c = Http::mock_app();

    let jpeg = folo_data::encode(&Image::new(32, 32, [10, 120, 220]), ImageFormat::Jpeg(85)).unwrap();
    c.err_post(
        "/api/world/sessions",
        json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": BASE64.encode(&jpeg) } }),
        400,
        "invalid_body",
    )
    .await;

    // `wm_arena` keeps its discrete action_space even when initialized with `drive` env_seed.
    let sess = c.session(env_session("wm_arena", "drive", 7, json!({ "format": "url" }))).await;
    assert!(matches!(sess.action_space, WorldActionSpace::Discrete { .. }));
    let (_, orig_png) = c.bytes(sess.frame.url.as_deref().unwrap()).await;

    c.err_posts(
        &format!("/api/world/sessions/{}/step", sess.id),
        &[
            (json!({ "action": [0.1, 0.2] }), 400, "invalid_action", ""),
            (json!({ "action": -1 }), 400, "invalid_body", ""),
            (json!({ "action": "up" }), 400, "invalid_body", ""),
        ],
    )
    .await;

    // Rollout URL cache > 128 frames (4 * 40 = 160) all serve 200; overflowing > 320 preserves live frame.
    let branch_40 = vec![1u32; 40];
    let rollout_uri = format!("/api/world/sessions/{}/rollout", sess.id);
    let rollout_body = json!({ "branches": [branch_40, branch_40, branch_40, branch_40], "format": "url" });
    let rollout: WorldRolloutResponse = c.post_ok(&rollout_uri, rollout_body.clone()).await;
    let urls: Vec<&str> =
        rollout.branches.iter().flat_map(|b| b.frames.iter().map(|f| f.url.as_deref().unwrap())).collect();
    assert_eq!(urls.len(), 160);
    for &u in &[urls[0], urls[1], urls[80], urls[158], urls[159]] {
        assert!(c.bytes(u).await.1.starts_with(b"\x89PNG"));
    }
    for _ in 0..2 {
        let _: WorldRolloutResponse = c.post_ok(&rollout_uri, rollout_body.clone()).await;
    }
    let live = c.live_session(&sess).await;
    assert_eq!(c.bytes(live.frame.url.as_deref().unwrap()).await.1, orig_png);

    // Rollout error leaves session untouched; reset B -> reset null restores original A.
    c.err_post(&rollout_uri, json!({ "branches": [[1, 1], [999]], "format": "url" }), 400, "invalid_action")
        .await;
    assert_eq!(c.live_session(&sess).await.step, 0);

    let reset_b = c.reset_from_png(&sess, &png_bytes(11, 64, 64), "url").await;
    assert_ne!(c.bytes(reset_b.frame.url.as_deref().unwrap()).await.1, orig_png);
    let reset_orig = c.reset(&sess, json!({ "format": "url" })).await;
    assert_eq!(c.bytes(reset_orig.frame.url.as_deref().unwrap()).await.1, orig_png);
    c.del(&format!("/api/world/sessions/{}", sess.id)).await;

    // Concurrent 24-request burst must never exceed 16 slots.
    let handles: Vec<_> = (0..24u64)
        .map(|i| {
            let cc = c.clone();
            tokio::spawn(async move {
                let body = env_session("wm_arena", "arena", i, json!({}));
                let (st, _, body) = cc.send(post_req("/api/world/sessions", body)).await;
                (st, body)
            })
        })
        .collect();
    let (mut created_ids, mut limited) = (Vec::new(), 0usize);
    for h in handles {
        let (st, body) = h.await.unwrap();
        match st {
            StatusCode::CREATED => {
                created_ids.push(serde_json::from_slice::<WorldSession>(&body).unwrap().id)
            }
            StatusCode::CONFLICT => limited += 1,
            other => panic!("unexpected status {other}: {}", String::from_utf8_lossy(&body)),
        }
    }
    assert_eq!((created_ids.len(), limited), (16, 8));
    for id in created_ids {
        c.del(&format!("/api/world/sessions/{id}")).await;
    }
}

#[tokio::test]
async fn model_delete_active_and_completed_default_val_eval_export_collision_and_weights_range_etag() {
    let mock = Http::mock_app();
    mock.err_posts(
        "/api/world/runs",
        &[
            (json!({ "dataset_id": "wds_arena", "device": "gpu:2" }), 404, "device_not_found", ""),
            (json!({ "dataset_id": "wds_arena", "device": "cpu", "amp": true }), 501, "not_supported", ""),
        ],
    )
    .await;
    mock.err_posts(
        "/api/world/models/wm_arena/eval",
        &[
            (json!({ "episodes": 0 }), 400, "invalid_config", ""),
            (json!({ "episodes": 1001 }), 400, "invalid_config", ""),
        ],
    )
    .await;

    let active_mock: WorldRun = mock
        .created("/api/world/runs", json!({ "dataset_id": "wds_arena", "epochs": 200, "device": "cpu" }))
        .await;
    let active_mock_mid = format!("wm_{}", active_mock.id.strip_prefix("wrun_").unwrap());
    mock.err_del(&format!("/api/world/models/{active_mock_mid}"), 409, "world_run_active").await;
    let _: WorldRun = mock.post_empty(&format!("/api/world/runs/{}/stop", active_mock.id)).await;

    let (dir, store, c) = real_world("world-model-regressions");
    let ds = synth_world(
        &c,
        "train-only",
        "arena",
        json!({ "episodes": 2, "steps": 4, "val_fraction": 0.0, "seed": 5 }),
    )
    .await;
    assert_eq!((ds.splits.train, ds.splits.val), (2, 0));

    let run = start_world_run(&c, &ds.id, json!({ "name": "same-name", "rollout_horizon": 1 })).await;
    let done = wait_wrun_done(&c, &run.id).await;
    assert_eq!(done.status, RunStatus::Completed);
    let model_id = done.model_id.expect("completed run must have model_id");

    // Default eval (`split: None` -> `val`) must fail on empty val split; explicit `train` succeeds.
    let eval_uri = format!("/api/world/models/{model_id}/eval");
    assert!(
        c.err_post(&eval_uri, json!({}), 400, "invalid_dataset")
            .await
            .hint
            .as_deref()
            .unwrap_or("")
            .contains("train")
    );
    let eval_ok: WorldEvalReport = c
        .post_ok(
            &eval_uri,
            json!({ "split": "train", "episodes": 1, "rollout_horizon": 1, "denoise_steps": 1 }),
        )
        .await;
    assert_eq!(eval_ok.rollout.len(), 1);

    // Export twice -> two distinct `.folo` files.
    let exp1: WorldExportResult =
        c.post_ok(&format!("/api/world/models/{model_id}/export"), json!({ "format": "folo-f16" })).await;
    let exp2: WorldExportResult =
        c.post_ok(&format!("/api/world/models/{model_id}/export"), json!({ "format": "folo-f16" })).await;
    assert_ne!(exp1.path, exp2.path);
    assert!(std::path::Path::new(&exp1.path).is_file() && std::path::Path::new(&exp2.path).is_file());

    // Weights ETag + 304 + Range 206.
    let w_uri = format!("/api/world/models/{model_id}/weights");
    let (wh, full_bytes) = c.bytes(&w_uri).await;
    c.check_304(&w_uri, hdr(&wh, header::ETAG), false).await;
    let (rst, rh, rbytes) = c.send_get_h(&w_uri, &[(header::RANGE, "bytes=0-15")]).await;
    assert_eq!((rst, rbytes.as_slice()), (StatusCode::PARTIAL_CONTENT, &full_bytes[..16]));
    assert!(hdr(&rh, header::CONTENT_RANGE).starts_with("bytes 0-15/"));

    // DELETE active run's model -> 409 world_run_active.
    let active_run = start_world_run(
        &c,
        &ds.id,
        json!({ "name": "active-del-check", "epochs": 50, "batch": 2, "rollout_horizon": 1 }),
    )
    .await;
    let active_mid = format!("wm_{}", active_run.id.strip_prefix("wrun_").unwrap());
    c.err_del(&format!("/api/world/models/{active_mid}"), 409, "world_run_active").await;
    let _: WorldRun = c.post_empty(&format!("/api/world/runs/{}/stop", active_run.id)).await;
    wait_wrun_done(&c, &active_run.id).await;

    // Deleting `-last` while `best.folo` exists removes ONLY `last.folo` and preserves `best.folo` & `run.model_id`.
    let last_id = format!("{model_id}-last");
    let wdir = dir.join("world/runs").join(&run.id).join("weights");
    assert!(wdir.join("best.folo").is_file() && wdir.join("last.folo").is_file());
    let _: WorldModel = c.get(&format!("/api/world/models/{last_id}")).await;

    // A checkpoint whose averaged weights do not match their checksum is not exported.
    let (export, last) = (format!("/api/world/models/{last_id}/export"), wdir.join("last.folo"));
    let _: WorldExportResult = c.post_ok(&export, json!({ "format": "folo-f32" })).await;
    let exported = || std::fs::read_dir(dir.join("world/models")).unwrap().count();
    let before = exported();
    let at = {
        let file = folo_nn::io::FoloFile::open(&last).unwrap();
        file.tensor_infos().iter().find(|t| t.name.starts_with("ema.")).unwrap().offsets.0
    };
    let mut bytes = std::fs::read(&last).unwrap();
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    bytes[data + at] ^= 1;
    std::fs::write(&last, bytes).unwrap();
    let error = c.err_post(&export, json!({ "format": "folo-f16" }), 422, "invalid_weights").await;
    assert!(error.message.contains("last.folo does not match its checksum"), "{}", error.message);
    assert_eq!(exported(), before);

    c.del(&format!("/api/world/models/{last_id}")).await;
    assert!(!wdir.join("last.folo").exists() && wdir.join("best.folo").is_file());
    c.err_get(&format!("/api/world/models/{last_id}"), 404, "world_model_not_found").await;
    let after_last: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert_eq!(
        (after_last.model_id.as_deref(), after_last.has_best, after_last.has_checkpoint),
        (Some(model_id.as_str()), true, true)
    );

    // Deleting the primary model removes `best.folo`, clears `run.model_id`, and removes it from `/models`.
    c.del(&format!("/api/world/models/{model_id}")).await;
    assert!(!wdir.join("best.folo").exists());
    c.err_get(&format!("/api/world/models/{model_id}"), 404, "world_model_not_found").await;
    let run_after: WorldRun = c.get(&format!("/api/world/runs/{}", run.id)).await;
    assert_eq!((run_after.model_id, run_after.has_best, run_after.has_checkpoint), (None, false, false));
    assert!(
        !c.get::<WorldModelList>("/api/world/models")
            .await
            .models
            .iter()
            .any(|m| m.run_id.as_deref() == Some(run.id.as_str()))
    );
    drop(store);
}
