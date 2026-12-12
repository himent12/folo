//! Security, confinement, shutdown, timeout, byte-budget, schema, and edge-case regression tests
//! for the world-model MCP tools and `folo://world/*` resources.

use std::io::{BufRead, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use folo_api::{
    FEATURE_WORLD_MODELS, RegisterWorldDataset, WorldActionSpace, WorldArch, WorldOdeSolver, WorldRunMetrics,
};
use folo_data::world::{FrameCodec, WorldSynthConfig, write_world_synth};
use folo_server::Store;
use folo_server::world::sessions::MAX_FRAME_BASE64_BYTES;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use crate::proxy::HttpStore;
use crate::server::capped_world_run_resource;
use crate::tools::find;
use crate::tools::tests::harness::{
    CountingListener, LoopbackServer, call_code, call_err, call_ok, call_raw, mock_mcp, proxy_mcp,
    proxy_mcp_features, real_mcp, spawn_canned_http,
};
use crate::tools::world::{MAX_INLINE_WORLD_IMAGE_BYTES, sum_finite_rewards};

fn write_tiny_world_dataset(dir: &std::path::Path, seed: u64) {
    let cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes: 3,
        val_fraction: 0.34,
        resolution: [32, 32],
        max_steps: 6,
        codec: FrameCodec::RawRgb24,
        seed,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&cfg, dir).unwrap();
}

#[tokio::test]
async fn confine_embedded_and_local_proxy_enforce_world_boundaries() {
    let root = TestDir::new("mcp-world-confine-all");
    let server_dir = root.join("server-data");
    let other_dir = root.join("other-data");
    let outside_ds_dir = root.join("outside-world-ds");
    let inside_ds_dir = server_dir.join("inside-world-ds");
    std::fs::create_dir_all(&server_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();
    write_tiny_world_dataset(&outside_ds_dir, 1);
    write_tiny_world_dataset(&inside_ds_dir, 2);

    // Pre-register outside + inside world datasets on RealStore (unconfined), train a tiny model
    // on the outside dataset, and copy its weights into world/models/ as a standalone model
    // (dataset_id: None) whose action space matches the outside dataset.
    let store =
        Arc::new(folo_server::RealStore::open(server_dir.clone()).device("cpu").tiny_world_scale(true));
    let outside_ds = store
        .worlds()
        .unwrap()
        .register_dataset(RegisterWorldDataset {
            name: Some("outside-arena".into()),
            path: folo_api::json::path(&outside_ds_dir),
            format: Default::default(),
        })
        .unwrap();
    let inside_ds = store
        .worlds()
        .unwrap()
        .register_dataset(RegisterWorldDataset {
            name: Some("inside-arena".into()),
            path: folo_api::json::path(&inside_ds_dir),
            format: Default::default(),
        })
        .unwrap();

    let unconfined = real_mcp(&store, &server_dir, false);
    let tr = call_ok(
        &unconfined,
        "world_train",
        json!({
            "dataset_id": outside_ds.id,
            "name": "outside-trained",
            "epochs": 1,
            "batch": 2,
            "imgsz": 32,
            "context_frames": 2,
            "rollout_horizon": 2,
            "denoise_steps": 2,
            "device": "cpu",
            "wait": true,
            "wait_seconds": 50
        }),
    )
    .await;
    assert_eq!(tr["status"], "completed", "{tr}");
    let trained_model_id = tr["model_id"].as_str().unwrap().to_string();
    let trained_model = store.worlds().unwrap().get_model(&trained_model_id).unwrap();
    let weights_src = std::path::PathBuf::from(trained_model.path.as_deref().unwrap());
    let standalone_dir = server_dir.join("world").join("models");
    std::fs::create_dir_all(&standalone_dir).unwrap();
    std::fs::copy(&weights_src, standalone_dir.join("standalone-arena.folo")).unwrap();
    let standalone_model_id = store
        .worlds()
        .unwrap()
        .list_models()
        .unwrap()
        .into_iter()
        .find(|m| m.dataset_id.is_none())
        .expect("standalone model discovered")
        .id;

    // Create a sneaky dataset folder INSIDE server_dir whose world.yaml references outside_ds_dir.
    let sneaky_embedded = server_dir.join("sneaky-world");
    std::fs::create_dir_all(&sneaky_embedded).unwrap();
    let escaping_yaml = "format_version: 1\nstorage: packed\ncodec: raw_rgb24\nfps: 10.0\nresolution: [32, 32]\n\
         action_space:\n  kind: discrete\n  names: [stay, up, down, left, right]\n\
         splits:\n  train: [../../outside-world-ds/shards/train-0000.fep]\n";
    std::fs::write(sneaky_embedded.join("world.yaml"), escaping_yaml).unwrap();

    // --- 1. Embedded --confine (data_dir = server_dir) ---
    let confined_emb = real_mcp(&store, &server_dir, true);

    let list = call_ok(&confined_emb, "world_datasets", json!({})).await;
    let ids: Vec<&str> =
        list["datasets"].as_array().unwrap().iter().map(|d| d["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec![inside_ds.id.as_str()], "outside dataset must be hidden");

    // Resource filter also hides outside dataset.
    let res_filtered = confined_emb
        .inner
        .confinement
        .filter_world_datasets(store.worlds().unwrap().list_datasets().unwrap())
        .unwrap();
    assert_eq!(res_filtered.len(), 1);
    assert_eq!(res_filtered[0].id, inside_ds.id);

    // Direct dataset reads, episodes, train, eval (explicit + omitted + standalone), session init all blocked.
    assert_eq!(
        call_code(&confined_emb, "world_datasets", json!({ "dataset_id": outside_ds.id })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_emb, "world_datasets", json!({ "dataset_id": outside_ds.id, "episodes": true }))
            .await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_emb, "world_synth", json!({ "path": outside_ds_dir })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_emb, "world_synth", json!({ "path": "sneaky-world" })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_emb, "world_train", json!({ "dataset_id": outside_ds.id })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(
            &confined_emb,
            "world_eval",
            json!({ "model_id": trained_model_id, "dataset_id": outside_ds.id })
        )
        .await,
        "path_outside_data_dir"
    );
    // Omitted dataset_id on model trained on outside dataset must fail closed!
    assert_eq!(
        call_code(&confined_emb, "world_eval", json!({ "model_id": trained_model_id })).await,
        "path_outside_data_dir"
    );
    // Omitted dataset_id on standalone model (dataset_id: None) whose fallback matches outside dataset must fail closed!
    assert_eq!(
        call_code(&confined_emb, "world_eval", json!({ "model_id": standalone_model_id })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(
            &confined_emb,
            "world_session_open",
            json!({
                "model_id": trained_model_id,
                "init": { "kind": "dataset_frame", "dataset_id": outside_ds.id, "episode_id": "ep_0", "frame": 0 }
            })
        )
        .await,
        "path_outside_data_dir"
    );
    // Fuzzy world_dataset_not_found hint must NOT leak outside dataset id/name!
    let typo = format!("{}x", &outside_ds.id[..outside_ds.id.len().saturating_sub(1)]);
    for probe in [typo.as_str(), "outside-arena"] {
        let err = call_err(&confined_emb, "world_datasets", json!({ "dataset_id": probe })).await;
        assert_eq!(err.body.code, "world_dataset_not_found");
        let hint = err.body.hint.as_deref().unwrap_or("");
        assert!(!hint.contains(&outside_ds.id) && !hint.contains("outside-arena"), "leaked hint: {hint}");
    }

    // --- 2. Local proxy --confine (server_dir served over loopback, MCP confined to other_dir) ---
    let srv = LoopbackServer::start(store.clone()).await;
    let confined_proxy = proxy_mcp(&srv.url, &other_dir, true);

    let sneaky_other = other_dir.join("sneaky-proxy");
    std::fs::create_dir_all(&sneaky_other).unwrap();
    std::fs::write(sneaky_other.join("world.yaml"), escaping_yaml).unwrap();

    // All server_dir datasets are outside other_dir -> hidden in listing & resource filter!
    let p_list = call_ok(&confined_proxy, "world_datasets", json!({})).await;
    assert_eq!(p_list["total"], 0);
    let c_clone = confined_proxy.inner.confinement.clone();
    let srv_url = srv.url.clone();
    let p_res = tokio::task::spawn_blocking(move || {
        let http = HttpStore::new(&srv_url, None);
        c_clone.filter_world_datasets(http.worlds().unwrap().list_datasets().unwrap())
    })
    .await
    .unwrap()
    .unwrap();
    assert!(p_res.is_empty(), "local proxy resource filter must hide datasets outside --data-dir");

    let before_count = store.worlds().unwrap().list_datasets().unwrap().len();
    assert_eq!(
        call_code(&confined_proxy, "world_synth", json!({ "path": "sneaky-proxy" })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        store.worlds().unwrap().list_datasets().unwrap().len(),
        before_count,
        "sneaky manifest must be rejected before forwarding to local proxy server"
    );
    assert_eq!(
        call_code(&confined_proxy, "world_synth", json!({ "env": "arena", "name": "blocked" })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_proxy, "world_datasets", json!({ "dataset_id": inside_ds.id })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_proxy, "world_train", json!({ "dataset_id": inside_ds.id })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(
            &confined_proxy,
            "world_eval",
            json!({ "model_id": trained_model_id, "dataset_id": inside_ds.id })
        )
        .await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_proxy, "world_eval", json!({ "model_id": trained_model_id })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(&confined_proxy, "world_eval", json!({ "model_id": standalone_model_id })).await,
        "path_outside_data_dir"
    );
    assert_eq!(
        call_code(
            &confined_proxy,
            "world_session_open",
            json!({
                "model_id": trained_model_id,
                "init": { "kind": "dataset_frame", "dataset_id": inside_ds.id, "episode_id": "ep_0", "frame": 0 }
            })
        )
        .await,
        "path_outside_data_dir"
    );
    let inside_typo = format!("{}x", &inside_ds.id[..inside_ds.id.len().saturating_sub(1)]);
    let p_err = call_err(&confined_proxy, "world_datasets", json!({ "dataset_id": inside_typo })).await;
    assert_eq!(p_err.body.code, "world_dataset_not_found");
    assert!(
        !p_err.body.hint.as_deref().unwrap_or("").contains(&inside_ds.id),
        "proxy not_found hint leaked outside dataset: {:?}",
        p_err.body.hint
    );

    srv.shutdown().await;
    store.shutdown();
}

#[tokio::test]
async fn session_shutdown_coordination_and_optional_image_fetch_resilience() {
    let home = TestDir::new("mcp-world-session-resilience");
    let store = Arc::new(folo_server::MockStore::new());
    let server = crate::server::FoloMcp::new(
        store.clone(),
        None,
        crate::tools::tests::harness::opts(home.path(), false),
    );

    // 1. After stop_session_runs(), opening a new session fails with `shutting_down` and leaks nothing.
    server.stop_session_runs().await;
    assert_eq!(
        call_code(
            &server,
            "world_session_open",
            json!({ "model_id": "wm_arena", "init": { "kind": "env_seed", "env": "arena", "seed": 1 } })
        )
        .await,
        "shutting_down"
    );
    assert!(server.inner.world_sessions.lock().unwrap().sessions.is_empty());

    // 2. When optional include_image frame GET fails AFTER create_session or step_session commits,
    //    the committed structured result (session_id, step, frame_uri) is still returned cleanly.
    let session_json = json!({
        "id": "ws_canned",
        "model_id": "wm_arena",
        "arch": "folo-world-n",
        "resolution": 32,
        "action_space": { "kind": "discrete", "names": ["stay", "up"] },
        "denoise_steps": 4,
        "solver": "euler",
        "step": 0,
        "created": "2026-12-01T00:00:00Z",
        "frame": { "index": 0, "width": 32, "height": 32, "url": "/api/world/sessions/ws_canned/frames/0" }
    });
    let step_json = json!({
        "session_id": "ws_canned",
        "step": 1,
        "frame": { "index": 1, "width": 32, "height": 32, "url": "/api/world/sessions/ws_canned/frames/1" },
        "reward": 1.5,
        "done": false,
        "latency_ms": 4.2
    });
    let srv = spawn_canned_http(vec![
        ("200 OK", session_json.to_string()),
        (
            "500 Internal Server Error",
            r#"{"error":{"code":"internal","message":"cache miss","hint":null}}"#.into(),
        ),
        ("200 OK", step_json.to_string()),
        ("404 Not Found", r#"{"error":{"code":"image_not_found","message":"evicted","hint":null}}"#.into()),
    ]);
    let proxy = proxy_mcp_features(&srv.url, home.path(), false, &[FEATURE_WORLD_MODELS]);

    let open_out = call_raw(
        &proxy,
        "world_session_open",
        json!({
            "model_id": "wm_arena",
            "init": { "kind": "env_seed", "env": "arena", "seed": 1 },
            "include_image": true
        }),
    )
    .await
    .expect("committed create_session must succeed even if optional frame fetch fails");
    assert_eq!(open_out.value["session_id"], "ws_canned");
    assert_eq!(open_out.value["frame_uri"], "folo://world/sessions/ws_canned/frame/0");
    assert!(open_out.links.is_empty());
    assert!(open_out.summary.contains("inline image unavailable"), "{}", open_out.summary);

    let step_out = call_raw(
        &proxy,
        "world_step",
        json!({ "session_id": "ws_canned", "action": 0, "include_image": true }),
    )
    .await
    .expect("committed step_session must succeed even if optional frame fetch fails");
    assert_eq!(step_out.value["session_id"], "ws_canned");
    assert_eq!(step_out.value["step"], 1);
    assert_eq!(step_out.value["frame_uri"], "folo://world/sessions/ws_canned/frame/1");
    assert!(step_out.links.is_empty());
    assert!(step_out.summary.contains("inline image unavailable"), "{}", step_out.summary);

    let _ = srv.finish();
}

#[tokio::test]
async fn world_train_wait_seconds_is_bounded_when_proxy_stalls() {
    let home = TestDir::new("mcp-world-train-stall");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let mut stub_run = folo_server::MockStore::new().worlds().unwrap().get_run("wrun_a101").unwrap();
    stub_run.id = "wrun_stall".into();
    stub_run.status = folo_api::RunStatus::Running;
    let created_run = serde_json::to_string(&stub_run).unwrap();

    let handle = std::thread::spawn(move || {
        // 1. Answer POST /api/world/runs immediately with `running`.
        if let Ok((mut s, _)) = listener.accept() {
            let mut r = std::io::BufReader::new(s.try_clone().unwrap());
            let mut cl = 0usize;
            loop {
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    cl = v.trim().parse().unwrap_or(0);
                }
            }
            if cl > 0 {
                let mut buf = vec![0u8; cl];
                let _ = r.read_exact(&mut buf);
            }
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{created_run}",
                created_run.len()
            );
        }
        // 2. Accept GET /api/world/runs/wrun_stall and stall without replying until test exits.
        if let Ok((_stalled, _)) = listener.accept() {
            while !stop_bg.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    });

    let proxy = proxy_mcp_features(&url, home.path(), false, &[FEATURE_WORLD_MODELS]);
    let t0 = Instant::now();
    let res =
        call_ok(&proxy, "world_train", json!({ "dataset_id": "wds_arena", "wait": true, "wait_seconds": 1 }))
            .await;
    let elapsed = t0.elapsed();
    stop.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(100));
    let _ = handle.join();

    assert_eq!(res["run_id"], "wrun_stall");
    assert_eq!(res["status"], "running");
    assert!(elapsed < Duration::from_secs(4), "stalled poll must return promptly near 1s, took {elapsed:?}");
}

#[tokio::test]
async fn world_byte_budgets_enforce_input_inline_proxy_and_resource_caps() {
    let home = TestDir::new("mcp-world-budgets");

    // 1. Upfront frame_base64 > 4 MiB rejected before touching proxy HTTP.
    let listener = CountingListener::start().await;
    let proxy = proxy_mcp_features(&listener.url, home.path(), false, &[FEATURE_WORLD_MODELS]);
    let oversized_b64 = "A".repeat((MAX_FRAME_BASE64_BYTES.div_ceil(3) * 4) + 8);
    assert_eq!(
        call_code(
            &proxy,
            "world_session_open",
            json!({
                "model_id": "wm_arena",
                "init": { "kind": "frame_base64", "png_base64": oversized_b64 }
            })
        )
        .await,
        "payload_too_large"
    );
    assert_eq!(listener.hits(), 0, "oversized frame_base64 must not hit proxy HTTP");
    listener.stop().await;

    // 2. Inline image exceeding MAX_INLINE_WORLD_IMAGE_BYTES is omitted cleanly without failing.
    let session_json = json!({
        "id": "ws_big",
        "model_id": "wm_arena",
        "arch": "folo-world-n",
        "resolution": 512,
        "action_space": { "kind": "discrete", "names": ["stay"] },
        "denoise_steps": 4,
        "solver": "euler",
        "step": 0,
        "created": "2026-12-01T00:00:00Z",
        "frame": { "index": 0, "width": 512, "height": 512, "url": "/api/world/sessions/ws_big/frames/0" }
    })
    .to_string();
    let huge_body = "x".repeat(MAX_INLINE_WORLD_IMAGE_BYTES + 1024);
    let srv = spawn_canned_http(vec![("200 OK", session_json), ("200 OK", huge_body)]);
    let proxy = proxy_mcp_features(&srv.url, home.path(), false, &[FEATURE_WORLD_MODELS]);
    let open = call_raw(
        &proxy,
        "world_session_open",
        json!({
            "model_id": "wm_arena",
            "init": { "kind": "env_seed", "env": "arena", "seed": 1 },
            "include_image": true
        }),
    )
    .await
    .unwrap();
    assert_eq!(open.value["session_id"], "ws_big");
    assert!(open.links.is_empty(), "oversized inline frame must not be attached");
    assert!(open.summary.contains("inline image omitted"), "{}", open.summary);
    let _ = srv.finish();

    // 3. Proxy session_frame rejects Content-Length > 4 MiB with payload_too_large without buffering.
    let cap_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let cap_addr = cap_listener.local_addr().unwrap();
    let cap_url = format!("http://{cap_addr}");
    let cap_thread = std::thread::spawn(move || {
        if let Ok((mut s, _)) = cap_listener.accept() {
            let mut r = std::io::BufReader::new(s.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            let over = crate::proxy::MAX_WORLD_FRAME_RESOURCE_BYTES + 1024;
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {over}\r\nConnection: close\r\n\r\n"
            );
        }
    });
    let frame_err = tokio::task::spawn_blocking(move || {
        let http = HttpStore::new(&cap_url, None).assume_features(vec![FEATURE_WORLD_MODELS.into()]);
        http.worlds().unwrap().session_frame("ws_big", "0").unwrap_err()
    })
    .await
    .unwrap();
    let _ = cap_thread.join();
    assert_eq!(frame_err.body.code, "payload_too_large");

    // 4. folo://world/runs/{id} tail-caps metrics history and reports metrics_total + metrics_truncated.
    let mock = folo_server::MockStore::new();
    let run = mock.worlds().unwrap().get_run("wrun_a101").unwrap();
    let base_metrics = mock.worlds().unwrap().run_metrics("wrun_a101").unwrap();
    let step_tpl = base_metrics.steps[0];
    let epoch_tpl = base_metrics.epochs[0].clone();
    let steps: Vec<_> = (1..=400)
        .map(|s| {
            let mut st = step_tpl;
            st.step = s;
            st.epoch = s as u32;
            st
        })
        .collect();
    let epochs: Vec<_> = (1..=400)
        .map(|e| {
            let mut ep = epoch_tpl.clone();
            ep.epoch = e;
            ep
        })
        .collect();
    let capped = capped_world_run_resource(run, WorldRunMetrics { steps, epochs });
    assert_eq!(capped["metrics_truncated"], true);
    assert_eq!(capped["metrics_total"]["steps"], 400);
    assert_eq!(capped["metrics_total"]["epochs"], 400);
    let kept_steps = capped["metrics"]["steps"].as_array().unwrap();
    let kept_epochs = capped["metrics"]["epochs"].as_array().unwrap();
    assert_eq!(kept_steps.len(), 200);
    assert_eq!(kept_epochs.len(), 200);
    // Tail preserved (last step/epoch is 400, first kept is 201).
    assert_eq!(kept_steps[0]["step"], 201);
    assert_eq!(kept_steps[199]["step"], 400);
    assert_eq!(kept_epochs[0]["epoch"], 201);
    assert_eq!(kept_epochs[199]["epoch"], 400);

    // Silence unused BASE64 import check if needed by asserting a valid small base64 roundtrip.
    assert_eq!(BASE64.encode(b"ok"), "b2s=");
}

#[tokio::test]
async fn world_input_schemas_enforce_one_of_and_match_dispatch() {
    let home = TestDir::new("mcp-world-schemas");
    let server = mock_mcp(home.path(), false);

    let validator = |tool: &str| {
        let schema = Value::Object(find(tool).unwrap().input_schema().as_ref().clone());
        jsonschema::validator_for(&schema).unwrap_or_else(|e| panic!("{tool} schema invalid: {e}"))
    };

    // 1. world_synth
    let synth_v = validator("world_synth");
    for ok in [
        json!({ "env": "arena", "name": "ok-synth" }),
        json!({ "env": "arena", "name": "ok-synth", "episodes": 4, "steps": 6, "resolution": 32 }),
        json!({ "path": "some-folder" }),
        json!({ "path": "some-folder", "name": "ok-reg", "format": "packed" }),
    ] {
        assert!(synth_v.is_valid(&ok), "world_synth schema must accept {ok}");
    }
    for bad in [
        json!({}),
        json!({ "env": "arena" }),
        json!({ "env": "arena", "name": "both", "path": "x" }),
        json!({ "env": "arena", "path": "x" }),
        json!({ "env": "arena", "name": "bad-fmt", "format": "packed" }),
        json!({ "path": "x", "episodes": 4 }),
    ] {
        assert!(!synth_v.is_valid(&bad), "world_synth schema must reject {bad}");
        assert_eq!(
            call_code(&server, "world_synth", bad.clone()).await,
            "invalid_arguments",
            "world_synth dispatch must reject {bad}"
        );
    }

    // 2. world_train
    let train_v = validator("world_train");
    for ok in [
        json!({ "dataset_id": "wds_arena" }),
        json!({ "dataset_id": "wds_arena", "epochs": 2, "wait": true, "wait_seconds": 10 }),
        json!({
            "dataset_id": "wds_arena",
            "width": 64,
            "height": 48,
            "memory_channels": 16,
            "bptt_steps": 2,
            "self_forcing_prob": 0.2,
            "terminal_oversample": 4,
            "cache_ram": true,
            "flip_augment": true,
            "vae_id": "wm_vae",
            "compute": { "connection_id": "cc_1", "offer_id": "gpu" }
        }),
        json!({ "stop_run_id": "wrun_a101" }),
    ] {
        assert!(train_v.is_valid(&ok), "world_train schema must accept {ok}");
    }
    for bad in [
        json!({}),
        json!({ "dataset_id": "wds_arena", "stop_run_id": "wrun_a101" }),
        json!({ "dataset_id": "wds_arena", "compute": { "connection_id": "cc_1", "offer_id": "gpu", "swarm_size": 2 } }),
        json!({ "stop_run_id": "wrun_a101", "epochs": 2 }),
        json!({ "stop_run_id": "wrun_a101", "wait": true }),
        json!({ "stop_run_id": "wrun_a101", "flip_augment": true }),
        json!({ "stop_run_id": "wrun_a101", "vae_id": "wm_vae" }),
        json!({ "epochs": 2 }),
    ] {
        assert!(!train_v.is_valid(&bad), "world_train schema must reject {bad}");
        assert_eq!(
            call_code(&server, "world_train", bad.clone()).await,
            "invalid_arguments",
            "world_train dispatch must reject {bad}"
        );
    }

    // 3. world_session_open
    let open_v = validator("world_session_open");
    let env_init = json!({ "kind": "env_seed", "env": "arena", "seed": 1 });
    for ok in [
        json!({ "model_id": "wm_arena", "init": env_init }),
        json!({ "model_id": "wm_arena", "init": env_init, "denoise_steps": 4, "solver": "euler", "include_image": true }),
        json!({ "run_id": "wrun_a101", "init": env_init }),
        json!({ "run_id": "wrun_a101", "checkpoint": "best", "init": env_init }),
        json!({ "run_id": "wrun_a101", "checkpoint": "last", "init": env_init, "denoise_steps": 2 }),
        json!({ "reset_session_id": "ws_1" }),
        json!({ "reset_session_id": "ws_1", "init": env_init, "seed": 2, "include_image": true }),
        json!({ "close_session_id": "ws_1" }),
    ] {
        assert!(open_v.is_valid(&ok), "world_session_open schema must accept {ok}");
    }
    for bad in [
        json!({}),
        json!({ "model_id": "wm_arena" }),
        json!({ "run_id": "wrun_a101" }),
        json!({ "model_id": "wm_arena", "run_id": "wrun_a101", "init": env_init }),
        json!({ "model_id": "wm_arena", "checkpoint": "best", "init": env_init }),
        json!({ "run_id": "wrun_a101", "checkpoint": "epoch1", "init": env_init }),
        json!({ "model_id": "wm_arena", "init": env_init, "close_session_id": "ws_1" }),
        json!({ "model_id": "wm_arena", "init": env_init, "reset_session_id": "ws_1" }),
        json!({ "reset_session_id": "ws_1", "close_session_id": "ws_1" }),
        json!({ "reset_session_id": "ws_1", "checkpoint": "last" }),
        json!({ "reset_session_id": "ws_1", "denoise_steps": 4 }),
        json!({ "reset_session_id": "ws_1", "solver": "heun" }),
        json!({ "close_session_id": "ws_1", "checkpoint": "best" }),
        json!({ "close_session_id": "ws_1", "include_image": true }),
        json!({ "close_session_id": "ws_1", "include_image": false }),
        json!({ "close_session_id": "ws_1", "seed": 1 }),
    ] {
        assert!(!open_v.is_valid(&bad), "world_session_open schema must reject {bad}");
        assert_eq!(
            call_code(&server, "world_session_open", bad.clone()).await,
            "invalid_arguments",
            "world_session_open dispatch must reject {bad}"
        );
    }
}

#[test]
fn world_rollout_non_finite_rewards_yield_none() {
    assert_eq!(sum_finite_rewards(None), None);
    assert_eq!(sum_finite_rewards(Some(&[])), Some(0.0));
    assert_eq!(sum_finite_rewards(Some(&[1.0, -0.25, 2.5])), Some(3.25));
    assert_eq!(sum_finite_rewards(Some(&[1.0, f32::NAN, 2.0])), None);
    assert_eq!(sum_finite_rewards(Some(&[1.0, f32::INFINITY])), None);
    assert_eq!(sum_finite_rewards(Some(&[f32::NEG_INFINITY, 1.0])), None);
    assert_eq!(sum_finite_rewards(Some(&[f32::MAX, f32::MAX])), None);
    let _ = (WorldActionSpace::Discrete { names: vec![] }, WorldArch::FoloWorldN, WorldOdeSolver::Euler);
}
