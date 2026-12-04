//! End-to-end stdio JSON-RPC test of the world-model MCP tools and `folo://world/*` resources.

use base64::Engine as _;
use serde_json::json;

use super::harness::{ALL_TOOLS, spawn_old, varr, vs, vstr};

#[test]
fn mock_world_tools_mpc_rollout_and_resources_over_stdio() {
    let mut c = spawn_old(&["--mock"]);
    c.check_tools(&ALL_TOOLS);

    // 1. Inspect envs, datasets, and models
    let envs = c.chk("world_datasets", json!({ "envs": true }));
    assert_eq!(envs["total"], 3);
    let ds = c.chk("world_datasets", json!({}));
    assert_eq!(ds["total"], 3);
    let models = c.chk("world_models", json!({}));
    assert!(models["total"].as_u64().unwrap() >= 3);

    // 2. Read folo://world/* JSON resources
    assert_eq!(varr(&c.read_json("folo://world/envs")["envs"]).len(), 3);
    assert_eq!(varr(&c.read_json("folo://world/datasets")["datasets"]).len(), 3);
    assert!(varr(&c.read_json("folo://world/runs")["runs"]).len() >= 2);
    assert!(varr(&c.read_json("folo://world/models")["models"]).len() >= 3);
    let run_res = c.read_json("folo://world/runs/wrun_a101");
    assert_eq!(run_res["run"]["id"], "wrun_a101");
    assert!(run_res["metrics"]["epochs"].is_array());

    // 3. Open interactive world session with inline PNG
    let open_call = c.call(
        "world_session_open",
        json!({
            "model_id": "wm_arena",
            "init": { "kind": "env_seed", "env": "arena", "seed": 42 },
            "include_image": true
        }),
    );
    assert_ne!(open_call["isError"], json!(true), "{open_call}");
    let open_content = varr(&open_call["content"]);
    assert!(open_content.iter().any(|b| b["type"] == "image" && b["mimeType"] == "image/png"));
    let open = open_call["structuredContent"].clone();
    let sid = vstr(&open["session_id"]);
    let init_frame_uri = vstr(&open["frame_uri"]);
    assert!(init_frame_uri.starts_with("folo://world/sessions/"));

    // Read the PNG resource over MCP resources/read
    let frame_blob = c.read(&init_frame_uri);
    assert_eq!(frame_blob["mimeType"], "image/png");
    let png_bytes = base64::engine::general_purpose::STANDARD.decode(vs(&frame_blob["blob"])).unwrap();
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 4. Non-mutating counterfactual MPC lookahead via world_rollout
    let rollout = c.chk(
        "world_rollout",
        json!({
            "session_id": sid,
            "branches": [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]],
            "seed": 7
        }),
    );
    assert_eq!(rollout["start_step"], 0);
    assert_eq!(varr(&rollout["branches"]).len(), 4);
    let best_branch = rollout["best_branch"].as_u64().expect("best_branch present");
    assert!(best_branch < 4);

    // 5. Commit best action via world_step
    let step = c.chk("world_step", json!({ "session_id": sid, "action": best_branch, "steps": 1 }));
    assert_eq!(step["step"], 1);
    assert!(step["reward"].is_number() && step["done"].is_boolean());

    // 6. Close session cleanly
    let closed = c.chk("world_session_open", json!({ "close_session_id": sid }));
    assert_eq!(closed["closed"], true);

    c.finish();
}
