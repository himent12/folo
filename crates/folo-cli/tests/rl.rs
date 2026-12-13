//! Integration tests for `folo rl`: CLI discovery (`describe`), embedded local store (`agents`,
//! `envs`, `register`, `base-models`), and remote `folo serve --mock` workflows (`base-models`,
//! `generate`, `envs` filtering, `train` with `--wait` / `--no-wait` / one-shot `--agent`, `runs`,
//! and `policies`).

mod common;

use std::time::Duration;

use common::{
    DEFAULT_TIMEOUT, assert_describe_has, folo_cmd_clean, json_lines, run_cmd_timeout, s, save_tiny_omni,
    spawn_serve, varr, vs, vstr,
};
use folo_test_support::TestDir;
use serde_json::Value;

const DEADLINE: Duration = Duration::from_secs(60);

fn run_rl(args: &[&str]) -> (i32, Vec<Value>, String) {
    let mut c = folo_cmd_clean();
    c.arg("rl").args(args).arg("--json");
    c.env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter");
    let (code, stdout, stderr) = run_cmd_timeout(c, DEADLINE);
    (code, json_lines(&stdout), stderr)
}

fn rl_ok(args: &[&str]) -> Value {
    let (code, mut records, stderr) = run_rl(args);
    assert_eq!((code, records.len()), (0, 1), "{args:?}: {stderr}\n{records:?}");
    records.remove(0)
}

#[test]
fn describe_includes_rl_command_and_subcommands() {
    let (code, lines, stderr) = {
        let mut c = folo_cmd_clean();
        c.args(["describe", "--json", "--no-mcp-tools"]);
        let (code, stdout, stderr) = run_cmd_timeout(c, DEADLINE);
        (code, json_lines(&stdout), stderr)
    };
    assert_eq!((code, lines.len()), (0, 1), "{stderr}");
    let cmds: Vec<&str> = varr(&lines[0]["commands"]).iter().map(|c| vs(&c["name"])).collect();
    assert!(cmds.contains(&"rl"), "missing `rl` in {cmds:?}");

    let desc = assert_describe_has(
        &["rl"],
        "subcommands",
        &["agents", "base-models", "register", "envs", "generate", "train", "runs", "stop", "policies"],
    );
    let arg_names: Vec<&str> = varr(&desc["args"]).iter().map(|a| vs(&a["name"])).collect();
    for flag in ["data_dir", "server", "token", "tls_ca"] {
        assert!(arg_names.contains(&flag), "missing `{flag}` on `folo rl`: {arg_names:?}");
    }
}

#[test]
fn embedded_agents_envs_and_register() {
    let dir = TestDir::new("cli-rl-embedded");
    let data = dir.join("data");

    let agents_v = rl_ok(&["agents", "--data-dir", s(&data)]);
    let agents = varr(&agents_v["agents"]);
    let agent_ids: Vec<&str> = agents.iter().map(|a| vs(&a["id"])).collect();
    assert_eq!(agent_ids, vec!["claude", "codex", "antigravity"]);

    let envs_v = rl_ok(&["envs", "--data-dir", s(&data)]);
    let envs = varr(&envs_v["envs"]);
    assert_eq!(envs.len(), 10, "expected 10 built-in environments, got {}", envs.len());
    assert!(envs.iter().all(|e| vs(&e["source"]) == "builtin"));
    assert!(envs.iter().all(|e| vs(&e["id"]).starts_with("builtin:")));

    let agent_envs = rl_ok(&["envs", "--data-dir", s(&data), "--source", "agent"]);
    assert!(varr(&agent_envs["envs"]).is_empty());

    let hard_envs = rl_ok(&["envs", "--data-dir", s(&data), "--difficulty", "hard"]);
    let hard_list = varr(&hard_envs["envs"]);
    assert!(!hard_list.is_empty(), "{hard_envs}");
    assert!(hard_list.iter().all(|e| vs(&e["difficulty"]) == "hard"), "{hard_envs}");

    let ckpt = dir.join("tiny_omni.folo");
    save_tiny_omni(&ckpt, "arena", 2, false, true, false, None, 7);

    let reg = rl_ok(&["register", s(&ckpt), "--name", "tiny-arena", "--data-dir", s(&data)]);
    let reg_id = vstr(&reg["id"]);
    assert!(reg_id.starts_with("omni:"), "{reg}");
    assert_eq!(vs(&reg["kind"]), "omni");
    assert_eq!(vs(&reg["name"]), "tiny-arena");
    assert_eq!(reg["ready_for_direct_rl"], true);

    let bases = rl_ok(&["base-models", "--data-dir", s(&data)]);
    let ids: Vec<&str> = varr(&bases["models"]).iter().map(|m| vs(&m["id"])).collect();
    assert!(ids.contains(&reg_id.as_str()), "registered {reg_id} missing from {ids:?}");
}

#[test]
fn mock_server_end_to_end_generate_train_and_policies() {
    let dir = TestDir::new("cli-rl-mock-server");
    let mut serve_cmd = folo_cmd_clean();
    serve_cmd
        .args(["serve", "--mock", "--port", "0", "--json", "--web-dir", s(&dir.join("no-web"))])
        .env("FOLO_GPU_BACKEND", "webgpu");
    // Declared AFTER `TestDir` so the server child is killed before the directory is removed.
    let served = spawn_serve(serve_cmd, DEFAULT_TIMEOUT, false);
    let url = served.url.as_str();

    let agents_v = rl_ok(&["agents", "--server", url]);
    let agent_ids: Vec<&str> = varr(&agents_v["agents"]).iter().map(|a| vs(&a["id"])).collect();
    assert_eq!(agent_ids, vec!["claude", "codex", "antigravity"]);

    let bases_v = rl_ok(&["base-models", "--server", url]);
    let bases = varr(&bases_v["models"]);
    assert!(bases.len() >= 3, "{bases_v}");
    let omni_id = bases
        .iter()
        .find(|m| vs(&m["kind"]) == "omni")
        .map(|m| vstr(&m["id"]))
        .expect("seeded omni base model");

    let gen_v = rl_ok(&[
        "generate",
        "--server",
        url,
        "--agent",
        "codex",
        "--base",
        &omni_id,
        "--goal",
        "dodge hazards",
        "--count",
        "3",
        "--spread",
        "curriculum",
    ]);
    let gen_envs = varr(&gen_v["envs"]);
    assert_eq!(gen_envs.len(), 3, "{gen_v}");
    assert!(gen_v["rationale"].is_string());
    assert!(gen_v["usage"]["calls"].as_u64().unwrap_or(0) >= 1);
    let env1 = vstr(&gen_envs[0]["id"]);
    assert!(env1.starts_with("rlenv_"), "{gen_envs:?}");

    let filtered = rl_ok(&["envs", "--server", url, "--source", "agent", "--base", &omni_id]);
    assert_eq!(varr(&filtered["envs"]).len(), 3, "{filtered}");

    let hard_gen = rl_ok(&[
        "generate", "--server", url, "--agent", "codex", "--base", &omni_id, "--count", "2", "--spread",
        "hard",
    ]);
    let hard_gen_envs = varr(&hard_gen["envs"]);
    assert_eq!(hard_gen_envs.len(), 2, "{hard_gen}");
    assert!(
        hard_gen_envs.iter().all(|e| matches!(vs(&e["difficulty"]), "hard" | "adversarial")),
        "{hard_gen}"
    );

    let hard_filtered = rl_ok(&["envs", "--server", url, "--difficulty", "hard"]);
    let hard_filtered_envs = varr(&hard_filtered["envs"]);
    assert!(!hard_filtered_envs.is_empty(), "{hard_filtered}");
    assert!(hard_filtered_envs.iter().all(|e| vs(&e["difficulty"]) == "hard"), "{hard_filtered}");

    let (code, records, stderr) = run_rl(&[
        "train",
        "--server",
        url,
        "--base",
        &omni_id,
        "--envs",
        &env1,
        "--iterations",
        "2",
        "--wait",
    ]);
    assert_eq!(code, 0, "stderr:\n{stderr}\nrecords: {records:?}");
    assert!(records.len() >= 2, "{records:?}");
    assert_eq!(vs(&records[0]["event"]), "started");
    let finished = records.last().unwrap();
    assert_eq!(vs(&finished["event"]), "finished");
    assert_eq!(vs(&finished["status"]), "done");
    assert_eq!(finished["iteration"], 2);
    assert!(finished["transfer"].is_object(), "{finished}");
    assert!(!varr(&finished["env_scores"]).is_empty(), "{finished}");
    let run_id = vstr(&finished["id"]);
    let policy_id = vstr(&finished["policy_id"]);
    assert!(policy_id.starts_with("rlpol_"), "{finished}");

    let runs_v = rl_ok(&["runs", "--server", url]);
    let run_ids: Vec<&str> = varr(&runs_v["runs"]).iter().map(|r| vs(&r["id"])).collect();
    assert!(run_ids.contains(&run_id.as_str()), "{runs_v}");

    let policies_v = rl_ok(&["policies", "--server", url]);
    let pol_ids: Vec<&str> = varr(&policies_v["policies"]).iter().map(|p| vs(&p["id"])).collect();
    assert!(pol_ids.contains(&policy_id.as_str()), "{policies_v}");

    // One-shot generate + train in a single CLI invocation, plus --no-wait mode.
    let (code, oneshot, stderr) = run_rl(&[
        "train",
        "--server",
        url,
        "--base",
        &omni_id,
        "--agent",
        "claude",
        "--generate-envs",
        "2",
        "--goal",
        "collect targets",
        "--iterations",
        "2",
        "--no-wait",
    ]);
    assert_eq!(code, 0, "stderr:\n{stderr}\nrecords: {oneshot:?}");
    assert_eq!(oneshot.len(), 2, "{oneshot:?}");
    assert_eq!(vs(&oneshot[0]["event"]), "generated_envs");
    assert_eq!(varr(&oneshot[0]["envs"]).len(), 2);
    assert_eq!(varr(&oneshot[1]["env_ids"]).len(), 2);
    assert!(vstr(&oneshot[1]["id"]).starts_with("rlrun_"));

    // Combining explicit --envs with --agent --generate-envs on a detect base must inherit the
    // existing env's action space so the generated envs match and the run is accepted cleanly.
    let detect_id = bases
        .iter()
        .find(|m| vs(&m["kind"]) == "detect")
        .map(|m| vstr(&m["id"]))
        .expect("seeded detect base model");
    let (code, mixed, stderr) = run_rl(&[
        "train",
        "--server",
        url,
        "--base",
        &detect_id,
        "--envs",
        "builtin:arena",
        "--agent",
        "codex",
        "--generate-envs",
        "2",
        "--no-wait",
    ]);
    assert_eq!(code, 0, "stderr:\n{stderr}\nrecords: {mixed:?}");
    assert_eq!(mixed.len(), 2, "{mixed:?}");
    assert_eq!(vs(&mixed[0]["event"]), "generated_envs");
    assert_eq!(varr(&mixed[0]["envs"]).len(), 2);
    let mixed_env_ids: Vec<&str> = varr(&mixed[1]["env_ids"]).iter().map(vs).collect();
    assert_eq!(mixed_env_ids.len(), 3, "{mixed:?}");
    assert_eq!(mixed_env_ids[0], "builtin:arena");
}
