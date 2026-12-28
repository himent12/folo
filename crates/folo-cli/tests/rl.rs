//! Integration tests for `folo rl`: CLI discovery (`describe`), embedded local store (`agents`,
//! `envs`, `register`, `base-models`), and remote `folo serve --mock` workflows (`base-models`,
//! `generate`, `envs` filtering, `train` with `--wait` / `--no-wait` / one-shot `--agent`, `runs`,
//! and `policies`).

mod common;

use std::time::Duration;

use common::{
    DEFAULT_TIMEOUT, assert_describe_has, assert_match, folo_cmd_clean, json_lines, run_cmd_timeout, s,
    spawn_serve, tiny_omni, varr, vmap_str, vs, vstr, vstrs,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

const DEADLINE: Duration = Duration::from_secs(60);

fn run_rl(args: &[&str]) -> (i32, Vec<Value>, String) {
    let mut c = folo_cmd_clean();
    c.arg("rl").args(args).arg("--json").env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter");
    let (code, stdout, stderr) = run_cmd_timeout(c, DEADLINE);
    (code, json_lines(&stdout), stderr)
}

fn rl_ok(args: &[&str]) -> Value {
    let (code, mut records, stderr) = run_rl(args);
    assert_eq!((code, records.len()), (0, 1), "{args:?}: {stderr}\n{records:?}");
    records.remove(0)
}

fn assert_agents(conn: &[&str]) {
    assert_eq!(
        vmap_str(&rl_ok(&[&["agents"][..], conn].concat())["agents"], "id"),
        ["claude", "codex", "antigravity"]
    );
}

#[test]
fn describe_includes_rl_command_and_subcommands() {
    let mut c = folo_cmd_clean();
    c.args(["describe", "--json", "--no-mcp-tools"]);
    let (code, stdout, stderr) = run_cmd_timeout(c, DEADLINE);
    let lines = json_lines(&stdout);
    assert!(
        code == 0 && lines.len() == 1 && vmap_str(&lines[0]["commands"], "name").contains(&"rl"),
        "{stderr}"
    );

    let desc = assert_describe_has(
        &["rl"],
        "subcommands",
        &["agents", "base-models", "register", "envs", "generate", "train", "runs", "stop", "policies"],
    );
    let arg_names = vmap_str(&desc["args"], "name");
    assert!(["data_dir", "server", "token", "tls_ca"].iter().all(|f| arg_names.contains(f)), "{arg_names:?}");
}

#[test]
fn embedded_agents_envs_and_register() {
    let dir = TestDir::new("cli-rl-embedded");
    let (data, ckpt) = (dir.join("data"), dir.join("tiny_omni.folo"));
    let ds = s(&data);
    assert_agents(&["--data-dir", ds]);

    let envs_v = rl_ok(&["envs", "--data-dir", ds]);
    let envs = varr(&envs_v["envs"]);
    assert!(
        envs.len() == 10
            && envs.iter().all(|e| vs(&e["source"]) == "builtin" && vs(&e["id"]).starts_with("builtin:"))
    );
    assert!(varr(&rl_ok(&["envs", "--data-dir", ds, "--source", "agent"])["envs"]).is_empty());
    let hard = rl_ok(&["envs", "--data-dir", ds, "--difficulty", "hard"]);
    let hard_list = varr(&hard["envs"]);
    assert!(!hard_list.is_empty() && hard_list.iter().all(|e| vs(&e["difficulty"]) == "hard"));

    tiny_omni(&ckpt, "arena", 7);
    let reg = rl_ok(&["register", s(&ckpt), "--name", "tiny-arena", "--data-dir", ds]);
    let reg_id = vstr(&reg["id"]);
    assert!(reg_id.starts_with("omni:"));
    assert_match(&reg, json!({"kind": "omni", "name": "tiny-arena", "ready_for_direct_rl": true}));
    assert!(vmap_str(&rl_ok(&["base-models", "--data-dir", ds])["models"], "id").contains(&reg_id.as_str()));
}

#[test]
fn mock_server_end_to_end_generate_train_and_policies() {
    let dir = TestDir::new("cli-rl-mock-server");
    let mut serve_cmd = folo_cmd_clean();
    serve_cmd
        .args(["serve", "--mock", "--port", "0", "--json", "--web-dir", s(&dir.join("no-web"))])
        .env("FOLO_GPU_BACKEND", "webgpu");
    let served = spawn_serve(serve_cmd, DEFAULT_TIMEOUT, false);
    let url = served.url.as_str();
    let srv_lines = |spec: &str, extra: &[&str]| {
        let mut a: Vec<&str> = spec.split_whitespace().collect();
        a.extend_from_slice(extra);
        a.extend(["--server", url]);
        let (code, records, stderr) = run_rl(&a);
        assert_eq!(code, 0, "{spec}: {stderr}\n{records:?}");
        records
    };
    let srv = |spec: &str, extra: &[&str]| {
        let mut r = srv_lines(spec, extra);
        assert_eq!(r.len(), 1, "{spec}: {r:?}");
        r.remove(0)
    };
    assert_agents(&["--server", url]);

    let bases_v = srv("base-models", &[]);
    let bases = varr(&bases_v["models"]);
    assert!(bases.len() >= 3, "{bases_v}");
    let base_id = |kind: &str| vstr(&bases.iter().find(|m| vs(&m["kind"]) == kind).unwrap()["id"]);
    let omni_id = base_id("omni");

    let gen_v = srv(
        &format!("generate --agent codex --base {omni_id} --count 3 --spread curriculum"),
        &["--goal", "dodge hazards"],
    );
    let gen_envs = varr(&gen_v["envs"]);
    assert!(gen_envs.len() == 3 && gen_v["rationale"].is_string());
    assert!(gen_v["usage"]["calls"].as_u64().unwrap_or(0) >= 1);
    let env1 = vstr(&gen_envs[0]["id"]);
    assert!(env1.starts_with("rlenv_"));
    assert_eq!(varr(&srv(&format!("envs --source agent --base {omni_id}"), &[])["envs"]).len(), 3);

    let hard_gen = srv(&format!("generate --agent codex --base {omni_id} --count 2 --spread hard"), &[]);
    let hge = varr(&hard_gen["envs"]);
    assert!(hge.len() == 2 && hge.iter().all(|e| matches!(vs(&e["difficulty"]), "hard" | "adversarial")));
    let hf_v = srv("envs --difficulty hard", &[]);
    let hf = varr(&hf_v["envs"]);
    assert!(!hf.is_empty() && hf.iter().all(|e| vs(&e["difficulty"]) == "hard"));

    let records = srv_lines(&format!("train --base {omni_id} --envs {env1} --iterations 2 --wait"), &[]);
    assert!(records.len() >= 2 && records[0]["event"] == "started");
    let finished = records.last().unwrap();
    assert_match(finished, json!({"event": "finished", "status": "done", "iteration": 2}));
    assert!(finished["transfer"].is_object() && !varr(&finished["env_scores"]).is_empty());
    let (run_id, policy_id) = (vstr(&finished["id"]), vstr(&finished["policy_id"]));
    assert!(policy_id.starts_with("rlpol_"));
    assert!(vmap_str(&srv("runs", &[])["runs"], "id").contains(&run_id.as_str()));
    assert!(vmap_str(&srv("policies", &[])["policies"], "id").contains(&policy_id.as_str()));

    let oneshot = srv_lines(
        &format!("train --base {omni_id} --agent claude --generate-envs 2 --iterations 2 --no-wait"),
        &["--goal", "collect targets"],
    );
    assert!(oneshot.len() == 2 && oneshot[0]["event"] == "generated_envs", "{oneshot:?}");
    assert!(varr(&oneshot[0]["envs"]).len() == 2 && varr(&oneshot[1]["env_ids"]).len() == 2);
    assert!(vs(&oneshot[1]["id"]).starts_with("rlrun_"));

    let det_id = base_id("detect");
    let spec =
        format!("train --base {det_id} --envs builtin:arena --agent codex --generate-envs 2 --no-wait");
    let mixed = srv_lines(&spec, &[]);
    assert!(mixed.len() == 2 && mixed[0]["event"] == "generated_envs" && varr(&mixed[0]["envs"]).len() == 2);
    let mixed_ids = vstrs(&mixed[1]["env_ids"]);
    assert!(mixed_ids.len() == 3 && mixed_ids[0] == "builtin:arena");
}
