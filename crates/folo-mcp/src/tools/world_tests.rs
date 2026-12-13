//! Unit and integration tests of the nine world-model MCP tools, `folo://world/*` resources,
//! `HttpStore` proxy forwarding, `--read-only`, `--confine`, shutdown, timeouts, byte budgets, and schemas.

use std::io::{BufRead, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use folo_api::{FEATURE_WORLD_MODELS, RegisterWorldDataset, WorldRunMetrics};
use folo_data::world::{FrameCodec, WorldSynthConfig, write_world_synth};
use folo_server::Store;
use folo_server::world::sessions::MAX_FRAME_BASE64_BYTES;
use folo_test_support::TestDir;
use rmcp::model::ContentBlock;
use serde_json::{Value, json};

use crate::Options;
use crate::proxy::HttpStore;
use crate::resources::{self, FoloUri};
use crate::server::{FoloMcp, capped_world_run_resource};
use crate::tools::find;
use crate::tools::tests::harness::{
    CountingListener, LoopbackServer, call_code, call_err, call_ok, call_raw, mock_mcp, opts, proxy_mcp,
    proxy_mcp_features, real_mcp, spawn_canned_http,
};
use crate::tools::world::{MAX_INLINE_WORLD_IMAGE_BYTES, sum_finite_rewards};

fn assert_png_blocks(links: &[ContentBlock], want: usize) {
    let imgs: Vec<Value> =
        links.iter().map(|b| serde_json::to_value(b).unwrap()).filter(|v| v["type"] == "image").collect();
    assert_eq!(imgs.len(), want);
    for img in imgs {
        assert_eq!(img["mimeType"], "image/png");
        let bytes = base64::engine::general_purpose::STANDARD.decode(img["data"].as_str().unwrap()).unwrap();
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}

fn write_tiny_world_ds(dir: &std::path::Path, seed: u64) {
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

/// Shared 9-tool journey on `MockStore` (run both in-process and through loopback `HttpStore`).
async fn world_mock_journey(s: &FoloMcp, store: &folo_server::MockStore, env: &str, model: &str) {
    let envs = call_ok(s, "world_datasets", json!({ "envs": true })).await;
    assert_eq!(envs["total"], 3);
    assert!(call_ok(s, "world_datasets", json!({})).await["total"].as_u64().unwrap() >= 3);
    let synth = call_ok(
        s,
        "world_synth",
        json!({ "env": env, "name": "s", "episodes": 4, "steps": 6, "resolution": 32 }),
    )
    .await;
    let synth_id = synth["id"].as_str().unwrap().to_string();
    assert_eq!(synth["env"], env);
    let tr = call_ok(s, "world_train", json!({ "dataset_id": synth_id, "epochs": 1, "imgsz": 32, "device": "cpu", "wait": true, "wait_seconds": 15 })).await;
    assert!(tr["run_id"].as_str().unwrap().starts_with("wrun_"));
    assert!(tr["details_uri"].as_str().unwrap().starts_with("folo://world/runs/"));
    assert!(call_ok(s, "world_runs", json!({})).await["total"].as_u64().unwrap() >= 3);
    assert!(call_ok(s, "world_models", json!({})).await["total"].as_u64().unwrap() >= 3);
    let ev = call_ok(s, "world_eval", json!({ "model_id": model, "episodes": 2 })).await;
    assert!(ev["fps"].as_f64().unwrap() > 0.0 && ev["ssim_1step"].as_f64().unwrap() > 0.0);

    let open = call_raw(s, "world_session_open", json!({ "model_id": model, "init": { "kind": "env_seed", "env": env, "seed": 5 }, "include_image": true })).await.unwrap();
    assert_png_blocks(&open.links, 1);
    let sid = open.value["session_id"].as_str().unwrap().to_string();
    assert!(matches!(
        FoloUri::parse(open.value["frame_uri"].as_str().unwrap()),
        Some(FoloUri::WorldSessionFrame(_, _))
    ));
    let roll = call_raw(s, "world_rollout", json!({ "session_id": sid, "branches": [[0, 0], [1, 1], [2, 2]], "seed": 42, "include_images": true })).await.unwrap();
    assert_png_blocks(&roll.links, 3);
    let best = roll.value["best_branch"].as_u64().unwrap() as usize;
    assert!(
        roll.value["start_step"] == 0
            && best < 3
            && store.worlds().unwrap().get_session(&sid).unwrap().step == 0
    );
    let step = call_raw(
        s,
        "world_step",
        json!({ "session_id": sid, "action": best as u32, "steps": 2, "include_image": true }),
    )
    .await
    .unwrap();
    assert_png_blocks(&step.links, 1);
    assert_eq!(step.value["step"], 2);
    assert_eq!(
        call_ok(s, "world_session_open", json!({ "reset_session_id": sid })).await["session"]["step"],
        0
    );
    assert_eq!(call_ok(s, "world_session_open", json!({ "close_session_id": sid })).await["closed"], true);
    assert_eq!(
        call_code(s, "world_step", json!({ "session_id": sid, "action": 0 })).await,
        "world_session_not_found"
    );

    // Leaked session closed on disconnect.
    let leak = call_ok(
        s,
        "world_session_open",
        json!({ "model_id": model, "init": { "kind": "env_seed", "env": env, "seed": 1 } }),
    )
    .await;
    let leaked_id = leak["session_id"].as_str().unwrap();
    assert!(store.worlds().unwrap().get_session(leaked_id).is_ok());
    s.stop_session_runs().await;
    assert_eq!(
        store.worlds().unwrap().get_session(leaked_id).unwrap_err().body.code,
        "world_session_not_found"
    );
}

#[tokio::test]
async fn mock_and_proxy_world_tools_resources_and_guards() {
    let home = TestDir::new("mcp-world-mock");
    let store = Arc::new(folo_server::MockStore::new());
    let server = FoloMcp::new(store.clone(), None, opts(home.path(), false));

    let ds = call_ok(&server, "world_datasets", json!({ "dataset_id": "wds_arena" })).await;
    assert!(ds["dataset"]["stats"]["episodes"].as_u64().unwrap() > 0);
    let eps = call_ok(
        &server,
        "world_datasets",
        json!({ "dataset_id": "wds_arena", "episodes": true, "split": "train", "limit": 3 }),
    )
    .await;
    assert_eq!(eps["episodes"].as_array().unwrap().len(), 3);
    let rd = call_ok(
        &server,
        "world_runs",
        json!({ "run_id": "wrun_a101", "include_metrics": true, "include_samples": true }),
    )
    .await;
    assert!(rd["run"]["id"] == "wrun_a101" && !rd["epochs"].as_array().unwrap().is_empty());
    assert_eq!(
        call_ok(&server, "world_models", json!({ "model_id": "wm_arena" })).await["model"]["id"],
        "wm_arena"
    );

    let err = call_err(&server, "world_models", json!({ "model_id": "wm_aren" })).await;
    assert!(
        err.body.code == "world_model_not_found"
            && err.body.hint.as_deref().unwrap_or("").contains("did you mean `wm_arena`")
    );
    let bad = call_err(&server, "world_session_open", json!({ "model_id": "wm_arena", "init": { "kind": "dataset_frame", "dataset_id": "wds_arena", "episod": "x" } })).await;
    assert!(bad.body.code == "invalid_arguments" && bad.body.message.contains("episode_id"));
    let uris: Vec<String> = resources::list(&*store, &|_| true).unwrap().into_iter().map(|r| r.uri).collect();
    for want in [
        "folo://world/envs",
        "folo://world/datasets",
        "folo://world/runs",
        "folo://world/runs/wrun_a101",
        "folo://world/models",
    ] {
        assert!(uris.iter().any(|u| u == want), "missing {want}");
    }
    world_mock_journey(&server, &store, "arena", "wm_arena").await;

    // Proxy mode forwards all 9 tools, refuses SSE subscribe, and gates older servers.
    let srv = LoopbackServer::start(store.clone()).await;
    let proxy = proxy_mcp(&srv.url, home.path(), false);
    world_mock_journey(&proxy, &store, "breakout", "wm_breakout").await;
    let url = srv.url.clone();
    let sub_err = tokio::task::spawn_blocking(move || {
        HttpStore::new(&url, None).worlds().unwrap().subscribe_run_sse("wrun_a101").err().unwrap()
    })
    .await
    .unwrap();
    assert_eq!(sub_err.body.code, "not_implemented");
    let old = proxy_mcp_features(&srv.url, home.path(), false, &["vision_bench"]);
    assert_eq!(call_code(&old, "world_datasets", json!({})).await, "not_implemented");
    srv.shutdown().await;
}

#[tokio::test]
async fn real_store_tiny_cpu_mpc_knobs_checkpoints_and_latent_vae() {
    let home = TestDir::new("mcp-world-real");
    let store = Arc::new(
        folo_server::RealStore::open(home.path().to_path_buf()).device("cpu").tiny_world_scale(true),
    );
    let server = real_mcp(&store, home.path(), false);

    let ds = call_ok(&server, "world_synth", json!({ "env": "arena", "name": "tiny-arena", "episodes": 3, "steps": 6, "resolution": 32, "val_fraction": 0.34, "seed": 1 })).await;
    let ds_id = ds["id"].as_str().unwrap().to_string();
    assert_eq!(ds["resolution"], 32);

    // 1. Pixel-space run with rectangular WxH & training knobs.
    let tr = call_ok(&server, "world_train", json!({
        "dataset_id": ds_id, "name": "tiny-world", "epochs": 1, "batch": 4, "imgsz": 32, "width": 40, "height": 24,
        "context_frames": 2, "rollout_horizon": 2, "denoise_steps": 1, "device": "cpu", "memory_channels": 8,
        "bptt_steps": 2, "self_forcing_prob": 0.0, "terminal_oversample": 2, "cache_ram": true, "flip_augment": true,
        "predict_reward": true, "predict_done": true, "wait": true, "wait_seconds": 50
    })).await;
    assert_eq!(tr["status"], "completed", "{tr}");
    let (run_id, model_id) =
        (tr["run_id"].as_str().unwrap().to_string(), tr["model_id"].as_str().unwrap().to_string());
    let cfg = &call_ok(&server, "world_runs", json!({ "run_id": run_id })).await["run"]["config"];
    for (k, v) in [
        ("width", json!(40)),
        ("height", json!(24)),
        ("memory_channels", json!(8)),
        ("bptt_steps", json!(2)),
        ("self_forcing_prob", json!(0.0)),
        ("terminal_oversample", json!(2)),
        ("cache_ram", json!(true)),
        ("flip_augment", json!(true)),
    ] {
        assert_eq!(cfg[k], v, "{k}");
    }

    for (tool, args, want) in [
        ("world_train", json!({ "stop_run_id": run_id, "flip_augment": true }), "invalid_arguments"),
        ("world_train", json!({ "stop_run_id": run_id, "vae_id": "wm_1" }), "invalid_arguments"),
        (
            "world_train",
            json!({ "dataset_id": ds_id, "device": "cpu", "compute": { "connection_id": "cc_1", "offer_id": "gpu" } }),
            "invalid_config",
        ),
        ("world_train", json!({ "dataset_id": ds_id, "vae_id": "wm_missing" }), "world_model_not_found"),
        (
            "world_session_open",
            json!({ "model_id": "wm_x", "run_id": run_id, "init": { "kind": "env_seed", "env": "arena" } }),
            "invalid_arguments",
        ),
        (
            "world_session_open",
            json!({ "model_id": "wm_x", "checkpoint": "best", "init": { "kind": "env_seed", "env": "arena" } }),
            "invalid_arguments",
        ),
        (
            "world_session_open",
            json!({ "run_id": run_id, "checkpoint": "epoch1", "init": { "kind": "env_seed", "env": "arena" } }),
            "invalid_arguments",
        ),
    ] {
        assert_eq!(call_code(&server, tool, args).await, want, "{tool}");
    }

    // 2. Models, eval, MPC rollout, step, cached PNG resource, and checkpoint opens.
    assert!(
        call_ok(&server, "world_models", json!({})).await["models"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["id"] == model_id)
    );
    let ev = call_ok(
        &server,
        "world_eval",
        json!({ "model_id": model_id, "episodes": 1, "rollout_horizon": 2, "denoise_steps": 1 }),
    )
    .await;
    assert!(ev["step_ms"].as_f64().unwrap() > 0.0 && ev["fps"].as_f64().unwrap() > 0.0);

    let open = call_raw(&server, "world_session_open", json!({ "model_id": model_id, "init": { "kind": "env_seed", "env": "arena", "seed": 11 }, "denoise_steps": 1, "include_image": true })).await.unwrap();
    assert_png_blocks(&open.links, 1);
    let sid = open.value["session_id"].as_str().unwrap().to_string();
    assert_eq!(
        (
            &open.value["session"]["width"],
            &open.value["session"]["height"],
            &open.value["session"]["memory_channels"]
        ),
        (&json!(40), &json!(24), &json!(8))
    );
    let seqs: [Vec<u32>; 3] = [vec![0, 0], vec![1, 1], vec![2, 2]];
    let roll = call_ok(
        &server,
        "world_rollout",
        json!({ "session_id": sid, "branches": seqs, "denoise_steps": 1, "seed": 99 }),
    )
    .await;
    let best = roll["best_branch"].as_u64().unwrap() as usize;
    assert!(roll["start_step"] == 0 && roll["branches"].as_array().unwrap().len() == 3 && best < 3);
    assert_eq!(store.worlds().unwrap().get_session(&sid).unwrap().step, 0);

    let step = call_raw(
        &server,
        "world_step",
        json!({ "session_id": sid, "action": seqs[best][0], "denoise_steps": 1, "include_image": true }),
    )
    .await
    .unwrap();
    assert_png_blocks(&step.links, 1);
    assert_eq!(
        (&step.value["step"], store.worlds().unwrap().get_session(&sid).unwrap().step),
        (&json!(1), 1)
    );
    let Some(FoloUri::WorldSessionFrame(f_sid, f_key)) =
        FoloUri::parse(step.value["frame_uri"].as_str().unwrap())
    else {
        panic!()
    };
    let img = store.worlds().unwrap().session_frame(&f_sid, &f_key).unwrap();
    assert!(img.content_type == "image/png" && img.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    for ckpt in ["last", "best"] {
        let s = call_ok(&server, "world_session_open", json!({ "run_id": run_id, "checkpoint": ckpt, "init": { "kind": "env_seed", "env": "arena", "seed": 2 }, "denoise_steps": 1 })).await["session_id"].as_str().unwrap().to_string();
        assert_eq!(
            call_ok(&server, "world_step", json!({ "session_id": s, "action": 1, "denoise_steps": 1 })).await
                ["step"],
            1
        );
        call_ok(&server, "world_session_open", json!({ "close_session_id": s })).await;
    }

    // 3. Latent WorldVae registration, latent world_train, and latent checkpoint session.
    let vae = folo_world::WorldVae::new(
        folo_world::WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4),
        &mut folo_core::rng::Rng::seed(17),
    )
    .unwrap();
    let vae_src = home.join("mcp-tiny-vae.folo");
    folo_world::save_world_vae(&vae_src, &vae, &folo_world::WorldVaeMeta::from_model(&vae).unwrap(), None)
        .unwrap();
    let vae_model = store
        .worlds()
        .unwrap()
        .register_model(folo_server::world::RegisterWorldModel {
            name: Some("mcp-vae".into()),
            path: vae_src.to_string_lossy().into_owned(),
            vae_id: None,
        })
        .unwrap();
    assert!(
        call_raw(&server, "world_models", json!({ "model_id": vae_model.id }))
            .await
            .unwrap()
            .summary
            .contains("world-vae (spatial codec)")
    );
    let ltr = call_ok(&server, "world_train", json!({
        "dataset_id": ds_id, "name": "mcp-latent-run", "epochs": 1, "batch": 4, "imgsz": 32,
        "context_frames": 2, "rollout_horizon": 2, "denoise_steps": 1, "device": "cpu", "vae_id": vae_model.id, "wait": true, "wait_seconds": 50
    })).await;
    let lrun = ltr["run_id"].as_str().unwrap().to_string();
    assert_eq!(
        (
            &ltr["status"],
            &call_ok(&server, "world_runs", json!({ "run_id": lrun })).await["run"]["config"]["vae_id"]
        ),
        (&json!("completed"), &json!(vae_model.id))
    );
    let lopen = call_raw(&server, "world_session_open", json!({ "run_id": lrun, "checkpoint": "last", "init": { "kind": "env_seed", "env": "arena", "seed": 21 }, "denoise_steps": 1, "include_image": true })).await.unwrap();
    assert_png_blocks(&lopen.links, 1);
    assert_eq!(lopen.value["session"]["latent_space"], true);
    let lsid = lopen.value["session_id"].as_str().unwrap().to_string();
    assert_eq!(
        call_ok(&server, "world_step", json!({ "session_id": lsid, "action": 1, "denoise_steps": 1 })).await
            ["step"],
        1
    );
    call_ok(&server, "world_session_open", json!({ "close_session_id": lsid })).await;

    server.stop_session_runs().await;
    assert_eq!(store.worlds().unwrap().get_session(&sid).unwrap_err().body.code, "world_session_not_found");
    store.shutdown();
}

#[tokio::test]
async fn read_only_enforces_visibility_and_rollout_side_effect_invariance() {
    let root = TestDir::new("mcp-world-ro");
    let store = Arc::new(folo_server::MockStore::new());
    let ro = FoloMcp::new(store.clone(), None, Options { read_only: true, ..opts(root.path(), false) });
    let listed: Vec<&str> = crate::tools::listed(true).map(|t| t.name).collect();
    for keep in ["world_datasets", "world_runs", "world_models", "world_rollout"] {
        assert!(listed.contains(&keep), "{keep}");
    }
    for hide in ["world_synth", "world_train", "world_eval", "world_session_open", "world_step"] {
        assert!(!listed.contains(&hide) && call_code(&ro, hide, json!({})).await == "read_only", "{hide}");
    }
    assert_eq!(call_ok(&ro, "world_datasets", json!({ "envs": true })).await["total"], 3);

    let w = store.worlds().unwrap();
    let sess = w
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
    let step_req = |a| folo_api::WorldStepRequest {
        action: folo_api::WorldAction::Discrete(a),
        steps: 1,
        denoise_steps: None,
        solver: None,
        format: folo_api::WorldStepFormat::Url,
    };
    assert!(
        w.step_session(&sess.id, step_req(0)).unwrap().frame.url.as_deref().unwrap().ends_with("/frames/1")
    );

    let r0 =
        call_ok(&ro, "world_rollout", json!({ "session_id": sess.id, "branches": [[0, 1], [2, 3]] })).await;
    assert!(
        r0["best_branch"].is_u64()
            && r0["branches"][0].get("frame_uris").is_none()
            && r0["branches"][0].get("final_frame_uri").is_none()
    );
    let r1 = call_raw(
        &ro,
        "world_rollout",
        json!({ "session_id": sess.id, "branches": [[0, 1], [2, 3]], "include_images": true }),
    )
    .await
    .unwrap();
    assert_png_blocks(&r1.links, 2);

    // > SESSION_FRAME_CACHE (320) steps in read-only mode leave step, frame "1", and frame_seq untouched.
    let big: Vec<Vec<u32>> = (0..10).map(|_| vec![0; 20]).collect();
    for _ in 0..2 {
        call_ok(&ro, "world_rollout", json!({ "session_id": sess.id, "branches": big })).await;
    }
    assert_eq!(w.get_session(&sess.id).unwrap().step, 1);
    assert!(w.session_frame(&sess.id, "1").is_ok());
    assert!(
        w.step_session(&sess.id, step_req(1)).unwrap().frame.url.as_deref().unwrap().ends_with("/frames/2")
    );
}

#[tokio::test]
async fn confine_embedded_and_local_proxy_enforce_world_boundaries() {
    let root = TestDir::new("mcp-world-confine");
    let (server_dir, other_dir, outside_ds_dir) =
        (root.join("server"), root.join("other"), root.join("outside"));
    let inside_ds_dir = server_dir.join("inside");
    for d in [&server_dir, &other_dir] {
        std::fs::create_dir_all(d).unwrap();
    }
    write_tiny_world_ds(&outside_ds_dir, 1);
    write_tiny_world_ds(&inside_ds_dir, 2);

    let store =
        Arc::new(folo_server::RealStore::open(server_dir.clone()).device("cpu").tiny_world_scale(true));
    let reg = |name: &str, dir: &std::path::Path| {
        store
            .worlds()
            .unwrap()
            .register_dataset(RegisterWorldDataset {
                name: Some(name.into()),
                path: folo_api::json::path(dir),
                format: Default::default(),
            })
            .unwrap()
    };
    let (outside_ds, inside_ds) =
        (reg("outside-arena", &outside_ds_dir), reg("inside-arena", &inside_ds_dir));
    let unconfined = real_mcp(&store, &server_dir, false);
    let tr = call_ok(&unconfined, "world_train", json!({
        "dataset_id": outside_ds.id, "name": "outside-trained", "epochs": 1, "batch": 2, "imgsz": 32,
        "context_frames": 2, "rollout_horizon": 2, "denoise_steps": 2, "device": "cpu", "wait": true, "wait_seconds": 50
    })).await;
    let trained_id = tr["model_id"].as_str().unwrap().to_string();
    let weights_src = store.worlds().unwrap().get_model(&trained_id).unwrap().path.unwrap();
    std::fs::create_dir_all(server_dir.join("world/models")).unwrap();
    std::fs::copy(weights_src, server_dir.join("world/models/standalone-arena.folo")).unwrap();
    let standalone_id = store
        .worlds()
        .unwrap()
        .list_models()
        .unwrap()
        .into_iter()
        .find(|m| m.dataset_id.is_none())
        .unwrap()
        .id;

    let escaping_yaml = "format_version: 1\nstorage: packed\ncodec: raw_rgb24\nfps: 10.0\nresolution: [32, 32]\n\
         action_space:\n  kind: discrete\n  names: [stay, up, down, left, right]\n\
         splits:\n  train: [../../outside/shards/train-0000.fep]\n";
    for sneaky in [server_dir.join("sneaky-world"), other_dir.join("sneaky-proxy")] {
        std::fs::create_dir_all(&sneaky).unwrap();
        std::fs::write(sneaky.join("world.yaml"), escaping_yaml).unwrap();
    }

    async fn check_blocked(
        srv: &FoloMcp,
        ds_id: &str,
        trained: &str,
        standalone: &str,
        extra: Vec<(&str, Value)>,
    ) {
        let mut cases = vec![
            ("world_datasets", json!({ "dataset_id": ds_id })),
            ("world_datasets", json!({ "dataset_id": ds_id, "episodes": true })),
            ("world_train", json!({ "dataset_id": ds_id })),
            ("world_eval", json!({ "model_id": trained, "dataset_id": ds_id })),
            ("world_eval", json!({ "model_id": trained })),
            ("world_eval", json!({ "model_id": standalone })),
            (
                "world_session_open",
                json!({ "model_id": trained, "init": { "kind": "dataset_frame", "dataset_id": ds_id, "episode_id": "ep_0", "frame": 0 } }),
            ),
        ];
        cases.extend(extra);
        for (tool, args) in cases {
            assert_eq!(call_code(srv, tool, args.clone()).await, "path_outside_data_dir", "{tool} {args}");
        }
    }

    let emb = real_mcp(&store, &server_dir, true);
    let listed = call_ok(&emb, "world_datasets", json!({})).await;
    assert_eq!(
        listed["datasets"].as_array().unwrap().iter().map(|d| d["id"].as_str().unwrap()).collect::<Vec<_>>(),
        [inside_ds.id.as_str()]
    );
    assert_eq!(
        emb.inner
            .confinement
            .filter_world_datasets(store.worlds().unwrap().list_datasets().unwrap())
            .unwrap()
            .len(),
        1
    );
    check_blocked(
        &emb,
        &outside_ds.id,
        &trained_id,
        &standalone_id,
        vec![
            ("world_synth", json!({ "path": outside_ds_dir })),
            ("world_synth", json!({ "path": "sneaky-world" })),
        ],
    )
    .await;
    let typo = format!("{}x", &outside_ds.id[..outside_ds.id.len().saturating_sub(1)]);
    for probe in [typo.as_str(), "outside-arena"] {
        let e = call_err(&emb, "world_datasets", json!({ "dataset_id": probe })).await;
        let hint = e.body.hint.as_deref().unwrap_or("");
        assert!(
            e.body.code == "world_dataset_not_found"
                && !hint.contains(&outside_ds.id)
                && !hint.contains("outside-arena")
        );
    }

    let srv = LoopbackServer::start(store.clone()).await;
    let proxy = proxy_mcp(&srv.url, &other_dir, true);
    assert_eq!(call_ok(&proxy, "world_datasets", json!({})).await["total"], 0);
    let (c_clone, srv_url) = (proxy.inner.confinement.clone(), srv.url.clone());
    assert!(
        tokio::task::spawn_blocking(move || c_clone.filter_world_datasets(
            HttpStore::new(&srv_url, None).worlds().unwrap().list_datasets().unwrap()
        ))
        .await
        .unwrap()
        .unwrap()
        .is_empty()
    );
    let before = store.worlds().unwrap().list_datasets().unwrap().len();
    check_blocked(
        &proxy,
        &inside_ds.id,
        &trained_id,
        &standalone_id,
        vec![
            ("world_synth", json!({ "path": "sneaky-proxy" })),
            ("world_synth", json!({ "env": "arena", "name": "blocked" })),
        ],
    )
    .await;
    assert_eq!(store.worlds().unwrap().list_datasets().unwrap().len(), before);
    let inside_typo = format!("{}x", &inside_ds.id[..inside_ds.id.len().saturating_sub(1)]);
    let pe = call_err(&proxy, "world_datasets", json!({ "dataset_id": inside_typo })).await;
    assert!(
        pe.body.code == "world_dataset_not_found"
            && !pe.body.hint.as_deref().unwrap_or("").contains(&inside_ds.id)
    );

    srv.shutdown().await;
    store.shutdown();
}

#[tokio::test]
async fn shutdown_resilience_stall_bound_and_byte_budgets() {
    let home = TestDir::new("mcp-world-resilience");
    let server = mock_mcp(home.path(), false);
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

    let sess_json = |id: &str, res: u32| {
        json!({
            "id": id, "model_id": "wm_arena", "arch": "folo-world-n", "resolution": res,
            "action_space": { "kind": "discrete", "names": ["stay", "up"] }, "denoise_steps": 4, "solver": "euler",
            "step": 0, "created": "2026-12-01T00:00:00Z",
            "frame": { "index": 0, "width": res, "height": res, "url": format!("/api/world/sessions/{id}/frames/0") }
        }).to_string()
    };
    let step_json = json!({
        "session_id": "ws_canned", "step": 1, "reward": 1.5, "done": false, "latency_ms": 4.2,
        "frame": { "index": 1, "width": 32, "height": 32, "url": "/api/world/sessions/ws_canned/frames/1" }
    })
    .to_string();

    let srv = spawn_canned_http(vec![
        ("200 OK", sess_json("ws_canned", 32)),
        ("500 Internal Server Error", r#"{"error":{"code":"internal","message":"miss","hint":null}}"#.into()),
        ("200 OK", step_json),
        ("404 Not Found", r#"{"error":{"code":"image_not_found","message":"gone","hint":null}}"#.into()),
        ("200 OK", sess_json("ws_big", 512)),
        ("200 OK", "x".repeat(MAX_INLINE_WORLD_IMAGE_BYTES + 1024)),
    ]);
    let proxy = proxy_mcp_features(&srv.url, home.path(), false, &[FEATURE_WORLD_MODELS]);
    let open = call_raw(&proxy, "world_session_open", json!({ "model_id": "wm_arena", "init": { "kind": "env_seed", "env": "arena", "seed": 1 }, "include_image": true })).await.unwrap();
    assert!(
        open.value["session_id"] == "ws_canned"
            && open.value["frame_uri"] == "folo://world/sessions/ws_canned/frame/0"
            && open.links.is_empty()
            && open.summary.contains("inline image unavailable")
    );
    let step = call_raw(
        &proxy,
        "world_step",
        json!({ "session_id": "ws_canned", "action": 0, "include_image": true }),
    )
    .await
    .unwrap();
    assert!(
        step.value["step"] == 1
            && step.value["frame_uri"] == "folo://world/sessions/ws_canned/frame/1"
            && step.links.is_empty()
            && step.summary.contains("inline image unavailable")
    );
    let big = call_raw(&proxy, "world_session_open", json!({ "model_id": "wm_arena", "init": { "kind": "env_seed", "env": "arena", "seed": 1 }, "include_image": true })).await.unwrap();
    assert!(
        big.value["session_id"] == "ws_big"
            && big.links.is_empty()
            && big.summary.contains("inline image omitted")
    );
    srv.finish();

    let listener = CountingListener::start().await;
    let p_count = proxy_mcp_features(&listener.url, home.path(), false, &[FEATURE_WORLD_MODELS]);
    let over_b64 = "A".repeat((MAX_FRAME_BASE64_BYTES.div_ceil(3) * 4) + 8);
    assert_eq!(
        call_code(
            &p_count,
            "world_session_open",
            json!({ "model_id": "wm_arena", "init": { "kind": "frame_base64", "png_base64": over_b64 } })
        )
        .await,
        "payload_too_large"
    );
    assert_eq!(listener.hits(), 0);
    listener.stop().await;

    // Stalled proxy wait_seconds bound + proxy session_frame 4 MiB Content-Length cap (dispatched by request line).
    let raw_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let raw_addr = raw_listener.local_addr().unwrap();
    let url = format!("http://{raw_addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let mut stub_run = folo_server::MockStore::new().worlds().unwrap().get_run("wrun_a101").unwrap();
    (stub_run.id, stub_run.status) = ("wrun_stall".into(), folo_api::RunStatus::Running);
    let created_run = serde_json::to_string(&stub_run).unwrap();
    let th = std::thread::spawn(move || {
        while let Ok((mut s, _)) = raw_listener.accept() {
            if stop_bg.load(Ordering::SeqCst) {
                break;
            }
            let (mut r, mut req_line, mut cl, mut line) =
                (std::io::BufReader::new(s.try_clone().unwrap()), String::new(), 0usize, String::new());
            if r.read_line(&mut req_line).unwrap_or(0) == 0 {
                continue;
            }
            while r.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" && line != "\n" {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    cl = v.trim().parse().unwrap_or(0);
                }
                line.clear();
            }
            if cl > 0 {
                let _ = r.read_exact(&mut vec![0u8; cl]);
            }
            if req_line.starts_with("POST /api/world/runs") {
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{created_run}",
                    created_run.len()
                );
            } else if req_line.starts_with("GET /api/world/sessions/ws_big/frames/0") {
                let over = crate::proxy::MAX_WORLD_FRAME_RESOURCE_BYTES + 1024;
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {over}\r\nConnection: close\r\n\r\n"
                );
            } else {
                // Stall GET /api/world/runs/wrun_stall until shutdown or client drop.
                let mut buf = [0u8; 1];
                let _ = s.set_read_timeout(Some(Duration::from_millis(50)));
                while !stop_bg.load(Ordering::SeqCst) {
                    match s.read(&mut buf) {
                        Ok(0) => break,
                        Ok(_) => {}
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) => {}
                        Err(_) => break,
                    }
                }
            }
        }
    });
    let p_stall = proxy_mcp_features(&url, home.path(), false, &[FEATURE_WORLD_MODELS]);
    let t0 = Instant::now();
    let res = call_ok(
        &p_stall,
        "world_train",
        json!({ "dataset_id": "wds_arena", "wait": true, "wait_seconds": 1 }),
    )
    .await;
    assert!(
        res["run_id"] == "wrun_stall" && res["status"] == "running" && t0.elapsed() < Duration::from_secs(4)
    );
    let frame_err = tokio::task::spawn_blocking(move || {
        HttpStore::new(&url, None)
            .assume_features(vec![FEATURE_WORLD_MODELS.into()])
            .worlds()
            .unwrap()
            .session_frame("ws_big", "0")
            .unwrap_err()
    })
    .await
    .unwrap();
    assert_eq!(frame_err.body.code, "payload_too_large");
    stop.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect_timeout(&raw_addr, Duration::from_millis(200));
    let _ = th.join();

    // folo://world/runs/{id} tail-caps metrics history.
    let mock = folo_server::MockStore::new();
    let run = mock.worlds().unwrap().get_run("wrun_a101").unwrap();
    let bm = mock.worlds().unwrap().run_metrics("wrun_a101").unwrap();
    let steps = (1..=400)
        .map(|s| {
            let mut st = bm.steps[0];
            st.step = s;
            st.epoch = s as u32;
            st
        })
        .collect();
    let epochs = (1..=400)
        .map(|e| {
            let mut ep = bm.epochs[0].clone();
            ep.epoch = e;
            ep
        })
        .collect();
    let capped = capped_world_run_resource(run, WorldRunMetrics { steps, epochs });
    assert!(
        capped["metrics_truncated"] == true
            && capped["metrics_total"]["steps"] == 400
            && capped["metrics_total"]["epochs"] == 400
    );
    let (ks, ke) =
        (capped["metrics"]["steps"].as_array().unwrap(), capped["metrics"]["epochs"].as_array().unwrap());
    assert!(
        ks.len() == 200
            && ks[0]["step"] == 201
            && ks[199]["step"] == 400
            && ke.len() == 200
            && ke[0]["epoch"] == 201
            && ke[199]["epoch"] == 400
    );
}

#[tokio::test]
async fn world_input_schemas_and_non_finite_rewards() {
    let home = TestDir::new("mcp-world-schemas");
    let server = mock_mcp(home.path(), false);
    let env_init = json!({ "kind": "env_seed", "env": "arena", "seed": 1 });

    for (tool, ok_cases, bad_cases) in [
        (
            "world_synth",
            vec![
                json!({ "env": "arena", "name": "ok-synth" }),
                json!({ "env": "arena", "name": "ok-synth", "episodes": 4, "steps": 6, "resolution": 32 }),
                json!({ "path": "some-folder" }),
                json!({ "path": "some-folder", "name": "ok-reg", "format": "packed" }),
            ],
            vec![
                json!({}),
                json!({ "env": "arena" }),
                json!({ "env": "arena", "name": "both", "path": "x" }),
                json!({ "env": "arena", "name": "bad-fmt", "format": "packed" }),
                json!({ "path": "x", "episodes": 4 }),
            ],
        ),
        (
            "world_train",
            vec![
                json!({ "dataset_id": "wds_arena" }),
                json!({ "dataset_id": "wds_arena", "width": 64, "height": 48, "memory_channels": 16, "bptt_steps": 2, "self_forcing_prob": 0.2, "terminal_oversample": 4, "cache_ram": true, "flip_augment": true, "vae_id": "wm_vae", "compute": { "connection_id": "cc_1", "offer_id": "gpu" } }),
                json!({ "stop_run_id": "wrun_a101" }),
            ],
            vec![
                json!({}),
                json!({ "dataset_id": "wds_arena", "stop_run_id": "wrun_a101" }),
                json!({ "dataset_id": "wds_arena", "compute": { "connection_id": "cc_1", "offer_id": "gpu", "swarm_size": 2 } }),
                json!({ "stop_run_id": "wrun_a101", "epochs": 2 }),
                json!({ "stop_run_id": "wrun_a101", "wait": true }),
                json!({ "stop_run_id": "wrun_a101", "flip_augment": true }),
                json!({ "stop_run_id": "wrun_a101", "vae_id": "wm_vae" }),
                json!({ "epochs": 2 }),
            ],
        ),
        (
            "world_session_open",
            vec![
                json!({ "model_id": "wm_arena", "init": env_init, "denoise_steps": 4, "solver": "euler", "include_image": true }),
                json!({ "run_id": "wrun_a101", "init": env_init }),
                json!({ "run_id": "wrun_a101", "checkpoint": "best", "init": env_init }),
                json!({ "run_id": "wrun_a101", "checkpoint": "last", "init": env_init, "denoise_steps": 2 }),
                json!({ "reset_session_id": "ws_1" }),
                json!({ "reset_session_id": "ws_1", "init": env_init, "seed": 2, "include_image": true }),
                json!({ "close_session_id": "ws_1" }),
            ],
            vec![
                json!({}),
                json!({ "model_id": "wm_arena" }),
                json!({ "run_id": "wrun_a101" }),
                json!({ "model_id": "wm_arena", "run_id": "wrun_a101", "init": env_init }),
                json!({ "model_id": "wm_arena", "checkpoint": "best", "init": env_init }),
                json!({ "run_id": "wrun_a101", "checkpoint": "epoch1", "init": env_init }),
                json!({ "model_id": "wm_arena", "init": env_init, "close_session_id": "ws_1" }),
                json!({ "reset_session_id": "ws_1", "close_session_id": "ws_1" }),
                json!({ "reset_session_id": "ws_1", "checkpoint": "last" }),
                json!({ "reset_session_id": "ws_1", "denoise_steps": 4 }),
                json!({ "reset_session_id": "ws_1", "solver": "heun" }),
                json!({ "close_session_id": "ws_1", "include_image": false }),
                json!({ "close_session_id": "ws_1", "seed": 1 }),
            ],
        ),
    ] {
        let v =
            jsonschema::validator_for(&Value::Object(find(tool).unwrap().input_schema().as_ref().clone()))
                .unwrap();
        for ok in ok_cases {
            assert!(v.is_valid(&ok), "{tool} schema must accept {ok}");
        }
        for bad in bad_cases {
            assert!(!v.is_valid(&bad), "{tool} schema must reject {bad}");
            assert_eq!(call_code(&server, tool, bad.clone()).await, "invalid_arguments", "{tool} {bad}");
        }
    }

    assert_eq!(
        (
            sum_finite_rewards(None),
            sum_finite_rewards(Some(&[])),
            sum_finite_rewards(Some(&[1.0, -0.25, 2.5]))
        ),
        (None, Some(0.0), Some(3.25))
    );
    for bad in [&[1.0, f32::NAN][..], &[1.0, f32::INFINITY], &[f32::NEG_INFINITY, 1.0], &[f32::MAX, f32::MAX]]
    {
        assert_eq!(sum_finite_rewards(Some(bad)), None);
    }
}
