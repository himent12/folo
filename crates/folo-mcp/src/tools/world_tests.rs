//! Unit and integration tests of the nine world-model MCP tools, `folo://world/*` resources,
//! `HttpStore` proxy forwarding, `--read-only`, `--confine`, and disconnect cleanup.

use std::sync::Arc;

use base64::Engine as _;
use folo_server::Store;
use folo_test_support::TestDir;
use rmcp::model::ContentBlock;
use serde_json::{Value, json};

use crate::Options;
use crate::proxy::HttpStore;
use crate::resources::{self, FoloUri};
use crate::server::FoloMcp;
use crate::tools::tests::harness::{
    LoopbackServer, call_code, call_err, call_ok, call_raw, mock_mcp, opts, proxy_mcp, proxy_mcp_features,
    real_mcp,
};

fn read_only_mcp(store: Arc<dyn Store>, dir: &std::path::Path) -> FoloMcp {
    FoloMcp::new(
        store,
        None,
        Options {
            data_dir: dir.to_path_buf(),
            read_only: true,
            confine: false,
            device: "cpu".into(),
            published_weights: None,
        },
    )
}

fn assert_png_image_blocks(links: &[ContentBlock], expected_count: usize) {
    let imgs: Vec<Value> =
        links.iter().map(|b| serde_json::to_value(b).unwrap()).filter(|v| v["type"] == "image").collect();
    assert_eq!(imgs.len(), expected_count, "expected {expected_count} image content blocks");
    for img in imgs {
        assert_eq!(img["mimeType"], "image/png");
        let bytes = base64::engine::general_purpose::STANDARD.decode(img["data"].as_str().unwrap()).unwrap();
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "image payload must be valid PNG");
    }
}

#[tokio::test]
async fn mock_store_all_world_tools_resources_and_cleanup() {
    let home = TestDir::new("mcp-world-mock");
    let store = Arc::new(folo_server::MockStore::new());
    let server = FoloMcp::new(store.clone(), None, opts(home.path(), false));

    // 1. world_datasets: envs, list, get, episodes
    let envs = call_ok(&server, "world_datasets", json!({ "envs": true })).await;
    let env_ids: Vec<&str> =
        envs["envs"].as_array().unwrap().iter().map(|e| e["id"].as_str().unwrap()).collect();
    assert!(env_ids.contains(&"arena") && env_ids.contains(&"breakout") && env_ids.contains(&"drive"));

    let ds_list = call_ok(&server, "world_datasets", json!({})).await;
    assert_eq!(ds_list["total"], 3);
    let ds_detail = call_ok(&server, "world_datasets", json!({ "dataset_id": "wds_arena" })).await;
    assert!(ds_detail["dataset"]["stats"]["episodes"].as_u64().unwrap() > 0);
    let eps = call_ok(
        &server,
        "world_datasets",
        json!({ "dataset_id": "wds_arena", "episodes": true, "split": "train", "limit": 3 }),
    )
    .await;
    assert_eq!(eps["episodes"].as_array().unwrap().len(), 3);

    // 2. world_synth
    let synth = call_ok(
        &server,
        "world_synth",
        json!({ "env": "arena", "name": "mock-synth", "episodes": 4, "steps": 6, "resolution": 32 }),
    )
    .await;
    let synth_id = synth["id"].as_str().unwrap().to_string();
    assert_eq!(synth["env"], "arena");

    // 3. world_train (start + wait) & world_runs
    let trained = call_ok(
        &server,
        "world_train",
        json!({ "dataset_id": synth_id, "epochs": 1, "imgsz": 32, "device": "cpu", "wait": true, "wait_seconds": 15 }),
    )
    .await;
    assert!(trained["details_uri"].as_str().unwrap().starts_with("folo://world/runs/"));
    let runs = call_ok(&server, "world_runs", json!({})).await;
    assert!(runs["total"].as_u64().unwrap() >= 3);
    let run_detail = call_ok(
        &server,
        "world_runs",
        json!({ "run_id": "wrun_a101", "include_metrics": true, "include_samples": true }),
    )
    .await;
    assert_eq!(run_detail["run"]["id"], "wrun_a101");
    assert!(!run_detail["epochs"].as_array().unwrap().is_empty());

    // 4. world_models & world_eval
    let models = call_ok(&server, "world_models", json!({})).await;
    assert!(models["total"].as_u64().unwrap() >= 3);
    let model = call_ok(&server, "world_models", json!({ "model_id": "wm_arena" })).await;
    assert_eq!(model["model"]["id"], "wm_arena");
    let eval = call_ok(&server, "world_eval", json!({ "model_id": "wm_arena", "episodes": 2 })).await;
    assert!(eval["fps"].as_f64().unwrap() > 0.0 && eval["ssim_1step"].as_f64().unwrap() > 0.0);

    // 5. world_session_open + inline PNG + folo://world/sessions/{id}/frame/{key}
    let open_out = call_raw(
        &server,
        "world_session_open",
        json!({
            "model_id": "wm_arena",
            "init": { "kind": "env_seed", "env": "arena", "seed": 7 },
            "include_image": true
        }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&open_out.links, 1);
    let sid = open_out.value["session_id"].as_str().unwrap().to_string();
    let frame_uri = open_out.value["frame_uri"].as_str().unwrap().to_string();
    assert!(matches!(FoloUri::parse(&frame_uri), Some(FoloUri::WorldSessionFrame(_, _))));

    // 6. world_rollout (non-mutating counterfactual MPC lookahead)
    let branches = json!([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]);
    let roll_out = call_raw(
        &server,
        "world_rollout",
        json!({ "session_id": sid, "branches": branches, "seed": 42, "include_images": true }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&roll_out.links, 4);
    assert_eq!(roll_out.value["start_step"], 0);
    let best = roll_out.value["best_branch"].as_u64().unwrap() as usize;
    assert!(best < 4);
    // Session must remain unmutated at step 0 after rollout!
    assert_eq!(store.worlds().unwrap().get_session(&sid).unwrap().step, 0);

    // 7. world_step with best branch's action + inline PNG
    let step_out = call_raw(
        &server,
        "world_step",
        json!({ "session_id": sid, "action": best as u32, "steps": 2, "include_image": true }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&step_out.links, 1);
    assert_eq!(step_out.value["step"], 2);

    // 8. Reset and close
    let reset = call_ok(&server, "world_session_open", json!({ "reset_session_id": sid })).await;
    assert_eq!(reset["session"]["step"], 0);
    let closed = call_ok(&server, "world_session_open", json!({ "close_session_id": sid })).await;
    assert_eq!(closed["closed"], true);
    assert_eq!(
        call_code(&server, "world_step", json!({ "session_id": sid, "action": 0 })).await,
        "world_session_not_found"
    );

    // 9. Disconnect cleanup closes leaked sessions
    let leaked = call_ok(
        &server,
        "world_session_open",
        json!({ "model_id": "wm_arena", "init": { "kind": "env_seed", "env": "arena", "seed": 1 } }),
    )
    .await;
    let leaked_id = leaked["session_id"].as_str().unwrap().to_string();
    assert!(store.worlds().unwrap().get_session(&leaked_id).is_ok());
    server.stop_session_runs().await;
    assert_eq!(
        store.worlds().unwrap().get_session(&leaked_id).unwrap_err().body.code,
        "world_session_not_found"
    );

    // 10. Fuzzy not_found enrichment and tagged-union unknown argument detection
    let err = call_err(&server, "world_models", json!({ "model_id": "wm_aren" })).await;
    assert_eq!(err.body.code, "world_model_not_found");
    assert!(
        err.body.hint.as_deref().unwrap_or("").contains("did you mean `wm_arena`"),
        "{:?}",
        err.body.hint
    );

    let bad_init = call_err(
        &server,
        "world_session_open",
        json!({ "model_id": "wm_arena", "init": { "kind": "dataset_frame", "dataset_id": "wds_arena", "episod": "x" } }),
    )
    .await;
    assert_eq!(bad_init.body.code, "invalid_arguments");
    assert!(bad_init.body.message.contains("episode_id"), "{}", bad_init.body.message);

    // 11. Concrete resources list includes folo://world/*
    let res_uris: Vec<String> =
        resources::list(&*store, &|_| true).unwrap().into_iter().map(|r| r.uri).collect();
    for want in [
        "folo://world/envs",
        "folo://world/datasets",
        "folo://world/runs",
        "folo://world/runs/wrun_a101",
        "folo://world/models",
    ] {
        assert!(res_uris.iter().any(|u| u == want), "missing {want}");
    }
}

#[tokio::test]
async fn real_store_tiny_cpu_end_to_end_mpc_workflow() {
    let home = TestDir::new("mcp-world-real-mpc");
    let store = Arc::new(
        folo_server::RealStore::open(home.path().to_path_buf()).device("cpu").tiny_world_scale(true),
    );
    let server = real_mcp(&store, home.path(), false);

    // 1. world_synth (tiny 32x32 arena dataset)
    let ds = call_ok(
        &server,
        "world_synth",
        json!({
            "env": "arena",
            "name": "tiny-arena",
            "episodes": 3,
            "steps": 6,
            "resolution": 32,
            "val_fraction": 0.34,
            "seed": 1
        }),
    )
    .await;
    let ds_id = ds["id"].as_str().unwrap().to_string();
    assert_eq!(ds["resolution"], 32);

    // 2. world_train with wait: true on CPU (TinyTest scale finishes in < 2s)
    let tr = call_ok(
        &server,
        "world_train",
        json!({
            "dataset_id": ds_id,
            "name": "tiny-world",
            "epochs": 1,
            "batch": 2,
            "imgsz": 32,
            "context_frames": 2,
            "rollout_horizon": 2,
            "denoise_steps": 2,
            "device": "cpu",
            "predict_reward": true,
            "predict_done": true,
            "wait": true,
            "wait_seconds": 50
        }),
    )
    .await;
    assert_eq!(tr["status"], "completed", "world_train result: {tr}");
    let model_id = tr["model_id"].as_str().expect("completed run produces a world model").to_string();

    // 3. world_models & world_eval
    let models = call_ok(&server, "world_models", json!({})).await;
    assert!(models["models"].as_array().unwrap().iter().any(|m| m["id"] == model_id));
    let eval = call_ok(
        &server,
        "world_eval",
        json!({ "model_id": model_id, "episodes": 1, "rollout_horizon": 2, "denoise_steps": 2 }),
    )
    .await;
    assert!(eval["step_ms"].as_f64().unwrap() > 0.0 && eval["fps"].as_f64().unwrap() > 0.0);

    // 4. world_session_open
    let open = call_raw(
        &server,
        "world_session_open",
        json!({
            "model_id": model_id,
            "init": { "kind": "env_seed", "env": "arena", "seed": 11 },
            "denoise_steps": 2,
            "include_image": true
        }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&open.links, 1);
    let sid = open.value["session_id"].as_str().unwrap().to_string();

    // 5. Agent MPC lookahead via world_rollout choosing best_branch
    let candidate_seqs: [Vec<u32>; 3] = [vec![0, 0], vec![1, 1], vec![2, 2]];
    let rollout = call_ok(
        &server,
        "world_rollout",
        json!({ "session_id": sid, "branches": candidate_seqs, "denoise_steps": 2, "seed": 99 }),
    )
    .await;
    assert_eq!(rollout["start_step"], 0);
    assert_eq!(rollout["branches"].as_array().unwrap().len(), 3);
    let best_idx = rollout["best_branch"].as_u64().expect("reward head yields best_branch") as usize;
    assert!(best_idx < candidate_seqs.len());
    // Verify rollout did NOT mutate the session state!
    assert_eq!(store.worlds().unwrap().get_session(&sid).unwrap().step, 0);

    // 6. Execute best branch's first action with world_step and verify state + cached PNG resource
    let chosen_action = candidate_seqs[best_idx][0];
    let step = call_raw(
        &server,
        "world_step",
        json!({ "session_id": sid, "action": chosen_action, "denoise_steps": 2, "include_image": true }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&step.links, 1);
    assert_eq!(step.value["step"], 1);
    assert_eq!(store.worlds().unwrap().get_session(&sid).unwrap().step, 1);
    let frame_uri = step.value["frame_uri"].as_str().unwrap();
    let Some(FoloUri::WorldSessionFrame(f_sid, f_key)) = FoloUri::parse(frame_uri) else {
        panic!("bad frame_uri: {frame_uri}");
    };
    let img = store.worlds().unwrap().session_frame(&f_sid, &f_key).unwrap();
    assert!(img.content_type == "image/png" && img.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 7. Disconnect cleanup closes the session
    server.stop_session_runs().await;
    assert_eq!(store.worlds().unwrap().get_session(&sid).unwrap_err().body.code, "world_session_not_found");
    store.shutdown();
}

#[tokio::test]
async fn proxy_mode_forwards_all_world_tools_and_guards_older_servers() {
    let home = TestDir::new("mcp-world-proxy");
    let backend = Arc::new(folo_server::MockStore::new());
    let srv = LoopbackServer::start(backend.clone()).await;
    let proxy = proxy_mcp(&srv.url, home.path(), false);

    // All 9 tools through real loopback folo serve
    assert_eq!(call_ok(&proxy, "world_datasets", json!({ "envs": true })).await["total"], 3);
    assert_eq!(call_ok(&proxy, "world_datasets", json!({})).await["total"], 3);
    let synth = call_ok(
        &proxy,
        "world_synth",
        json!({ "env": "breakout", "name": "proxied", "episodes": 4, "steps": 6, "resolution": 32 }),
    )
    .await;
    let synth_id = synth["id"].as_str().unwrap().to_string();
    let run = call_ok(
        &proxy,
        "world_train",
        json!({ "dataset_id": synth_id, "epochs": 1, "imgsz": 32, "device": "cpu" }),
    )
    .await;
    assert!(run["run_id"].as_str().unwrap().starts_with("wrun_"));
    assert!(call_ok(&proxy, "world_runs", json!({})).await["total"].as_u64().unwrap() >= 3);
    assert!(call_ok(&proxy, "world_models", json!({})).await["total"].as_u64().unwrap() >= 3);
    let eval = call_ok(&proxy, "world_eval", json!({ "model_id": "wm_breakout", "episodes": 2 })).await;
    assert!(eval["fps"].as_f64().unwrap() > 0.0);

    let open = call_raw(
        &proxy,
        "world_session_open",
        json!({
            "model_id": "wm_breakout",
            "init": { "kind": "env_seed", "env": "breakout", "seed": 5 },
            "include_image": true
        }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&open.links, 1);
    let sid = open.value["session_id"].as_str().unwrap().to_string();

    let roll =
        call_ok(&proxy, "world_rollout", json!({ "session_id": sid, "branches": [[0, 1], [2, 2]] })).await;
    assert!(roll["best_branch"].is_u64());
    let step =
        call_raw(&proxy, "world_step", json!({ "session_id": sid, "action": 1, "include_image": true }))
            .await
            .unwrap();
    assert_png_image_blocks(&step.links, 1);
    assert_eq!(step.value["step"], 1);

    // Proxy session cleanup closes session on remote server
    proxy.stop_session_runs().await;
    assert_eq!(backend.worlds().unwrap().get_session(&sid).unwrap_err().body.code, "world_session_not_found");

    // subscribe_run_sse through HttpStore returns not_implemented
    let url = srv.url.clone();
    let sub_err = tokio::task::spawn_blocking(move || {
        let http = HttpStore::new(&url, None);
        http.worlds().unwrap().subscribe_run_sse("wrun_a101").err().unwrap()
    })
    .await
    .unwrap();
    assert_eq!(sub_err.body.code, "not_implemented");

    // Older server without `world_models` feature returns not_implemented
    let old = proxy_mcp_features(&srv.url, home.path(), false, &["vision_bench"]);
    assert_eq!(call_code(&old, "world_datasets", json!({})).await, "not_implemented");

    srv.shutdown().await;
}

#[tokio::test]
async fn read_only_and_confine_enforce_world_tool_policies() {
    let root = TestDir::new("mcp-world-policy");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let outside = root.join("outside-world");
    std::fs::create_dir_all(&outside).unwrap();

    // 1. --read-only hides mutating world tools (including world_eval) and allows read-only world tools (including world_rollout!)
    let store = Arc::new(folo_server::MockStore::new());
    let ro = read_only_mcp(store.clone(), &data);
    let listed: Vec<&str> = crate::tools::listed(true).map(|t| t.name).collect();
    for keep in ["world_datasets", "world_runs", "world_models", "world_rollout"] {
        assert!(listed.contains(&keep), "read-only must list {keep}");
    }
    for hide in ["world_synth", "world_train", "world_eval", "world_session_open", "world_step"] {
        assert!(!listed.contains(&hide), "read-only must hide {hide}");
        assert_eq!(call_code(&ro, hide, json!({})).await, "read_only", "{hide}");
    }
    assert_eq!(call_ok(&ro, "world_datasets", json!({ "envs": true })).await["total"], 3);
    assert!(call_ok(&ro, "world_runs", json!({})).await["total"].as_u64().unwrap() >= 2);
    assert!(call_ok(&ro, "world_models", json!({})).await["total"].as_u64().unwrap() >= 3);

    // Pre-open a session, step once (frame key "1"), and verify read-only world_rollout leaves
    // the session state, frame_seq, and cached frames completely untouched!
    let sess = store
        .worlds()
        .unwrap()
        .create_session(folo_api::CreateWorldSession {
            model_id: "wm_arena".into(),
            run_id: None,
            checkpoint: None,
            init: folo_api::WorldSessionInit::EnvSeed { env: "arena".into(), seed: 3 },
            denoise_steps: None,
            solver: None,
            seed: 0,
            format: folo_api::WorldStepFormat::Url,
        })
        .unwrap();
    let step1 = store
        .worlds()
        .unwrap()
        .step_session(
            &sess.id,
            folo_api::WorldStepRequest {
                action: folo_api::WorldAction::Discrete(0),
                steps: 1,
                denoise_steps: None,
                solver: None,
                format: folo_api::WorldStepFormat::Url,
            },
        )
        .unwrap();
    assert!(step1.frame.url.as_deref().unwrap().ends_with("/frames/1"));

    // Read-only rollout without images (uses None format) and with images (uses Base64 format):
    // run > SESSION_FRAME_CACHE total frames across calls to prove nothing is evicted or bumped.
    let roll_no_img =
        call_ok(&ro, "world_rollout", json!({ "session_id": sess.id, "branches": [[0, 1], [2, 3]] })).await;
    assert!(roll_no_img["best_branch"].is_u64());
    assert!(roll_no_img["branches"][0].get("frame_uris").is_none());
    assert!(roll_no_img["branches"][0].get("final_frame_uri").is_none());

    let roll_with_img = call_raw(
        &ro,
        "world_rollout",
        json!({ "session_id": sess.id, "branches": [[0, 1], [2, 3]], "include_images": true }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&roll_with_img.links, 2);

    // Run 2 x 200 = 400 rollout steps (> SESSION_FRAME_CACHE = 320) in read-only mode.
    let big_branches: Vec<Vec<u32>> = (0..10).map(|_| vec![0; 20]).collect();
    for _ in 0..2 {
        call_ok(&ro, "world_rollout", json!({ "session_id": sess.id, "branches": big_branches })).await;
    }
    // Session is still at step 1, frame "1" was NOT evicted, and next step gets key "2" (frame_seq untouched)!
    assert_eq!(store.worlds().unwrap().get_session(&sess.id).unwrap().step, 1);
    assert!(store.worlds().unwrap().session_frame(&sess.id, "1").is_ok());
    let step2 = store
        .worlds()
        .unwrap()
        .step_session(
            &sess.id,
            folo_api::WorldStepRequest {
                action: folo_api::WorldAction::Discrete(1),
                steps: 1,
                denoise_steps: None,
                solver: None,
                format: folo_api::WorldStepFormat::Url,
            },
        )
        .unwrap();
    assert!(
        step2.frame.url.as_deref().unwrap().ends_with("/frames/2"),
        "read-only rollout must not bump frame_seq: {:?}",
        step2.frame.url
    );

    // 2. --confine rejects registering a world dataset outside --data-dir
    let confined = mock_mcp(&data, true);
    let err: Value = json!(call_code(&confined, "world_synth", json!({ "path": outside })).await);
    assert_eq!(err, "path_outside_data_dir");
}

#[tokio::test]
async fn world_train_knobs_and_checkpoint_session_open_flow() {
    let home = TestDir::new("mcp-world-knobs-ckpt");
    let store = Arc::new(
        folo_server::RealStore::open(home.path().to_path_buf()).device("cpu").tiny_world_scale(true),
    );
    let server = real_mcp(&store, home.path(), false);

    // 1. Create a tiny synthetic arena dataset.
    let ds = call_ok(
        &server,
        "world_synth",
        json!({
            "env": "arena",
            "name": "mcp-knobs-arena",
            "episodes": 3,
            "steps": 6,
            "resolution": 32,
            "val_fraction": 0.34,
            "seed": 5
        }),
    )
    .await;
    let ds_id = ds["id"].as_str().unwrap().to_string();

    // 2. Start world_train exercising all new training knobs (rectangular WxH, recurrent memory,
    // BPTT, self_forcing_prob, terminal_oversample, cache_ram, flip_augment).
    let tr = call_ok(
        &server,
        "world_train",
        json!({
            "dataset_id": ds_id,
            "name": "mcp-knobs-run",
            "epochs": 1,
            "batch": 4,
            "imgsz": 32,
            "width": 40,
            "height": 24,
            "context_frames": 2,
            "rollout_horizon": 2,
            "denoise_steps": 1,
            "device": "cpu",
            "memory_channels": 8,
            "bptt_steps": 2,
            "self_forcing_prob": 0.0,
            "terminal_oversample": 2,
            "cache_ram": true,
            "flip_augment": true,
            "predict_reward": true,
            "predict_done": true,
            "wait": true,
            "wait_seconds": 50
        }),
    )
    .await;
    assert_eq!(tr["status"], "completed", "world_train knobs failed: {tr}");
    let run_id = tr["run_id"].as_str().unwrap().to_string();

    // Verify all new knobs were persisted on the created WorldRun config.
    let inspected = call_ok(&server, "world_runs", json!({ "run_id": run_id })).await;
    let cfg = &inspected["run"]["config"];
    assert_eq!(cfg["width"], 40);
    assert_eq!(cfg["height"], 24);
    assert_eq!(cfg["memory_channels"], 8);
    assert_eq!(cfg["bptt_steps"], 2);
    assert_eq!(cfg["self_forcing_prob"], 0.0);
    assert_eq!(cfg["terminal_oversample"], 2);
    assert_eq!(cfg["cache_ram"], true);
    assert_eq!(cfg["flip_augment"], true);

    // 3. Reject new training knobs alongside stop_run_id, and reject compute + explicit cpu device.
    assert_eq!(
        call_code(&server, "world_train", json!({ "stop_run_id": run_id, "flip_augment": true })).await,
        "invalid_arguments"
    );
    assert_eq!(
        call_code(&server, "world_train", json!({ "stop_run_id": run_id, "vae_id": "wm_1" })).await,
        "invalid_arguments"
    );
    assert_eq!(
        call_code(
            &server,
            "world_train",
            json!({
                "dataset_id": ds_id,
                "device": "cpu",
                "compute": { "connection_id": "cc_1", "offer_id": "gpu" }
            })
        )
        .await,
        "invalid_config"
    );
    assert_eq!(
        call_code(&server, "world_train", json!({ "dataset_id": ds_id, "vae_id": "wm_missing" })).await,
        "world_model_not_found"
    );

    // 4. Open an interactive session from `run_id` + `checkpoint: "last"` (without `model_id`) and step it.
    let open = call_raw(
        &server,
        "world_session_open",
        json!({
            "run_id": run_id,
            "checkpoint": "last",
            "init": { "kind": "env_seed", "env": "arena", "seed": 2 },
            "denoise_steps": 1,
            "include_image": true
        }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&open.links, 1);
    let sid = open.value["session_id"].as_str().unwrap().to_string();
    assert_eq!(open.value["session"]["width"], 40);
    assert_eq!(open.value["session"]["height"], 24);
    assert_eq!(open.value["session"]["memory_channels"], 8);

    let step =
        call_ok(&server, "world_step", json!({ "session_id": sid, "action": 1, "denoise_steps": 1 })).await;
    assert_eq!(step["step"], 1);
    call_ok(&server, "world_session_open", json!({ "close_session_id": sid })).await;

    // 5. Also open with `run_id` + `checkpoint: "best"` and verify invalid combinations are rejected.
    let open_best = call_ok(
        &server,
        "world_session_open",
        json!({
            "run_id": run_id,
            "checkpoint": "best",
            "init": { "kind": "env_seed", "env": "arena", "seed": 3 },
            "denoise_steps": 1
        }),
    )
    .await;
    let sid_best = open_best["session_id"].as_str().unwrap().to_string();
    call_ok(&server, "world_session_open", json!({ "close_session_id": sid_best })).await;

    for bad in [
        json!({
            "model_id": "wm_x",
            "run_id": run_id,
            "init": { "kind": "env_seed", "env": "arena" }
        }),
        json!({
            "model_id": "wm_x",
            "checkpoint": "best",
            "init": { "kind": "env_seed", "env": "arena" }
        }),
        json!({
            "run_id": run_id,
            "checkpoint": "epoch1",
            "init": { "kind": "env_seed", "env": "arena" }
        }),
    ] {
        assert_eq!(call_code(&server, "world_session_open", bad).await, "invalid_arguments");
    }

    store.shutdown();
}

#[tokio::test]
async fn world_latent_vae_train_summary_and_checkpoint_session() {
    let home = TestDir::new("mcp-world-latent");
    let store = Arc::new(
        folo_server::RealStore::open(home.path().to_path_buf()).device("cpu").tiny_world_scale(true),
    );
    let server = real_mcp(&store, home.path(), false);

    // 1. Save & register a tiny WorldVae, then check its `world_models` summary text.
    let vae_cfg = folo_world::WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = folo_world::WorldVae::new(vae_cfg, &mut folo_core::rng::Rng::seed(17)).unwrap();
    let vae_meta = folo_world::WorldVaeMeta::from_model(&vae).unwrap();
    let vae_src = home.join("mcp-tiny-vae.folo");
    folo_world::save_world_vae(&vae_src, &vae, &vae_meta, None).unwrap();
    let vae_model = store
        .worlds()
        .unwrap()
        .register_model(folo_server::world::RegisterWorldModel {
            name: Some("mcp-vae".into()),
            path: vae_src.to_string_lossy().into_owned(),
            vae_id: None,
        })
        .unwrap();

    let vae_inspect = call_raw(&server, "world_models", json!({ "model_id": vae_model.id })).await.unwrap();
    assert!(
        vae_inspect.summary.contains("world-vae (spatial codec)"),
        "expected world-vae summary, got: {}",
        vae_inspect.summary
    );

    // 2. Create a 32x32 synthetic dataset and train a 1-epoch latent world run via `world_train` with `vae_id`.
    let ds = call_ok(
        &server,
        "world_synth",
        json!({
            "env": "arena",
            "name": "mcp-latent-arena",
            "episodes": 3,
            "steps": 5,
            "resolution": 32,
            "val_fraction": 0.34,
            "seed": 19
        }),
    )
    .await;
    let ds_id = ds["id"].as_str().unwrap().to_string();

    let tr = call_ok(
        &server,
        "world_train",
        json!({
            "dataset_id": ds_id,
            "name": "mcp-latent-run",
            "epochs": 1,
            "batch": 4,
            "imgsz": 32,
            "context_frames": 2,
            "rollout_horizon": 2,
            "denoise_steps": 1,
            "device": "cpu",
            "vae_id": vae_model.id,
            "wait": true,
            "wait_seconds": 50
        }),
    )
    .await;
    assert_eq!(tr["status"], "completed", "latent world_train failed: {tr}");
    let run_id = tr["run_id"].as_str().unwrap().to_string();
    let run_info = call_ok(&server, "world_runs", json!({ "run_id": run_id })).await;
    assert_eq!(run_info["run"]["config"]["vae_id"], vae_model.id);

    // 3. Open a latent session from `run_id` + `checkpoint: "last"` and step it.
    let open = call_raw(
        &server,
        "world_session_open",
        json!({
            "run_id": run_id,
            "checkpoint": "last",
            "init": { "kind": "env_seed", "env": "arena", "seed": 21 },
            "denoise_steps": 1,
            "include_image": true
        }),
    )
    .await
    .unwrap();
    assert_png_image_blocks(&open.links, 1);
    assert_eq!(open.value["session"]["latent_space"], true);
    let sid = open.value["session_id"].as_str().unwrap().to_string();

    let step =
        call_ok(&server, "world_step", json!({ "session_id": sid, "action": 1, "denoise_steps": 1 })).await;
    assert_eq!(step["step"], 1);
    call_ok(&server, "world_session_open", json!({ "close_session_id": sid })).await;

    store.shutdown();
}
