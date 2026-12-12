//! End-to-end stdio JSON-RPC test of the world-model MCP tools and `folo://world/*` resources.

use base64::Engine as _;
use serde_json::json;

use super::harness::{ALL_TOOLS, spawn_old, varr, vs, vstr};

#[test]
fn mock_world_tools_mpc_rollout_and_resources_over_stdio() {
    let mut c = spawn_old(&["--mock"]);
    c.check_tools(&ALL_TOOLS);

    assert_eq!(c.chk("world_datasets", json!({"envs": true}))["total"], 3);
    assert_eq!(c.chk("world_datasets", json!({}))["total"], 3);
    assert!(c.chk("world_models", json!({}))["total"].as_u64().unwrap() >= 3);

    for (uri, key, min_len, exact) in [
        ("folo://world/envs", "envs", 3, true),
        ("folo://world/datasets", "datasets", 3, true),
        ("folo://world/runs", "runs", 2, false),
        ("folo://world/models", "models", 3, false),
    ] {
        let len = varr(&c.read_json(uri)[key]).len();
        assert!(if exact { len == min_len } else { len >= min_len }, "{uri}: {len}");
    }
    let run_res = c.read_json("folo://world/runs/wrun_a101");
    assert!(run_res["run"]["id"] == "wrun_a101" && run_res["metrics"]["epochs"].is_array());

    let open_call = c.call(
        "world_session_open",
        json!({"model_id": "wm_arena", "init": {"kind": "env_seed", "env": "arena", "seed": 42}, "include_image": true}),
    );
    assert_ne!(open_call["isError"], json!(true), "{open_call}");
    assert!(varr(&open_call["content"]).iter().any(|b| b["type"] == "image" && b["mimeType"] == "image/png"));
    let open = &open_call["structuredContent"];
    let (sid, init_frame_uri) = (vstr(&open["session_id"]), vstr(&open["frame_uri"]));
    assert!(init_frame_uri.starts_with("folo://world/sessions/"));

    let frame_blob = c.read(&init_frame_uri);
    assert_eq!(frame_blob["mimeType"], "image/png");
    let png = base64::engine::general_purpose::STANDARD.decode(vs(&frame_blob["blob"])).unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let rollout = c.chk(
        "world_rollout",
        json!({"session_id": sid, "branches": [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]], "seed": 7}),
    );
    assert!(rollout["start_step"] == 0 && varr(&rollout["branches"]).len() == 4);
    let best_branch = rollout["best_branch"].as_u64().expect("best_branch present");
    assert!(best_branch < 4);

    let step = c.chk("world_step", json!({"session_id": sid, "action": best_branch, "steps": 1}));
    assert!(step["step"] == 1 && step["reward"].is_number() && step["done"].is_boolean());
    assert_eq!(c.chk("world_session_open", json!({"close_session_id": sid}))["closed"], true);
    c.finish();
}
