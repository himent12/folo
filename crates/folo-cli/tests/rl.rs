//! Integration tests for `folo rl`: CLI discovery (`describe`), embedded local store (`agents`,
//! `envs`, `register`, `base-models`), and remote `folo serve --mock` workflows (`base-models`,
//! `generate`, `envs` filtering, `train` with `--wait` / `--no-wait` / one-shot `--agent`, `runs`,
//! and `policies`).

mod common;

use std::path::Path;
use std::time::Duration;

use common::{
    Cli, DEFAULT_TIMEOUT, assert_describe_has, assert_match, json_lines, run_cmd_timeout, spawn_serve,
    tiny_omni, varr, vmap_str, vs, vstr, vstrs,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

const DEADLINE: Duration = Duration::from_secs(60);

fn rl(dir: &Path, conn: &str) -> Cli {
    Cli::at(dir)
        .clean()
        .env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter")
        .prefix("rl")
        .suffix(conn)
        .timeout(DEADLINE)
}

fn assert_agents(c: &Cli) {
    assert_eq!(vmap_str(&c.one("agents")["agents"], "id"), ["claude", "codex", "antigravity"]);
}

#[test]
fn describe_includes_rl_command_and_subcommands() {
    let doc = Cli::bare().clean().timeout(DEADLINE).one("describe --no-mcp-tools");
    assert!(vmap_str(&doc["commands"], "name").contains(&"rl"));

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
    let c = rl(&dir, "--data-dir @data");
    assert_agents(&c);

    let envs_v = c.one("envs");
    let envs = varr(&envs_v["envs"]);
    assert!(
        envs.len() == 10
            && envs.iter().all(|e| vs(&e["source"]) == "builtin" && vs(&e["id"]).starts_with("builtin:"))
    );
    assert!(varr(&c.one("envs --source agent")["envs"]).is_empty());
    let hard = c.one("envs --difficulty hard");
    let hard_list = varr(&hard["envs"]);
    assert!(!hard_list.is_empty() && hard_list.iter().all(|e| vs(&e["difficulty"]) == "hard"));

    tiny_omni(&dir.join("tiny_omni.folo"), "arena", 7);
    let reg = c.one("register @tiny_omni.folo --name tiny-arena");
    let reg_id = vstr(&reg["id"]);
    assert!(reg_id.starts_with("omni:"));
    assert_match(&reg, json!({"kind": "omni", "name": "tiny-arena", "ready_for_direct_rl": true}));
    assert!(vmap_str(&c.one("base-models")["models"], "id").contains(&reg_id.as_str()));
}

#[test]
fn mock_server_end_to_end_generate_train_and_policies() {
    let dir = TestDir::new("cli-rl-mock-server");
    let serve_cmd = Cli::at(dir.path())
        .clean()
        .env("FOLO_GPU_BACKEND", "webgpu")
        .cmd("serve --mock --port 0 --web-dir @no-web", true);
    let served = spawn_serve(serve_cmd, DEFAULT_TIMEOUT, false);
    let srv = rl(&dir, &format!("--server {}", served.url));
    let with_goal = |spec: &str, goal: &str| -> Vec<Value> {
        let mut cmd = srv.cmd(spec, true);
        cmd.args(["--goal", goal]);
        let (code, stdout, stderr) = run_cmd_timeout(cmd, DEADLINE);
        let recs = json_lines(&stdout);
        assert_eq!(code, 0, "{spec}: {stderr}\n{recs:?}");
        recs
    };
    assert_agents(&srv);

    let bases_v = srv.one("base-models");
    let bases = varr(&bases_v["models"]);
    assert!(bases.len() >= 3, "{bases_v}");
    let base_id = |kind: &str| vstr(&bases.iter().find(|m| vs(&m["kind"]) == kind).unwrap()["id"]);
    let omni_id = base_id("omni");

    let gen_recs = with_goal(
        &format!("generate --agent codex --base {omni_id} --count 3 --spread curriculum"),
        "dodge hazards",
    );
    assert_eq!(gen_recs.len(), 1);
    let gen_v = &gen_recs[0];
    let gen_envs = varr(&gen_v["envs"]);
    assert!(gen_envs.len() == 3 && gen_v["rationale"].is_string());
    assert!(gen_v["usage"]["calls"].as_u64().unwrap_or(0) >= 1);
    let env1 = vstr(&gen_envs[0]["id"]);
    assert!(env1.starts_with("rlenv_"));
    assert_eq!(varr(&srv.one(&format!("envs --source agent --base {omni_id}"))["envs"]).len(), 3);

    let hard_gen = srv.one(&format!("generate --agent codex --base {omni_id} --count 2 --spread hard"));
    let hge = varr(&hard_gen["envs"]);
    assert!(hge.len() == 2 && hge.iter().all(|e| matches!(vs(&e["difficulty"]), "hard" | "adversarial")));
    let hf_v = srv.one("envs --difficulty hard");
    let hf = varr(&hf_v["envs"]);
    assert!(!hf.is_empty() && hf.iter().all(|e| vs(&e["difficulty"]) == "hard"));

    let records = srv.lines(&format!("train --base {omni_id} --envs {env1} --iterations 2 --wait"));
    assert!(records.len() >= 2 && records[0]["event"] == "started");
    let finished = records.last().unwrap();
    assert_match(finished, json!({"event": "finished", "status": "done", "iteration": 2}));
    assert!(finished["transfer"].is_object() && !varr(&finished["env_scores"]).is_empty());
    let (run_id, policy_id) = (vstr(&finished["id"]), vstr(&finished["policy_id"]));
    assert!(policy_id.starts_with("rlpol_"));
    assert!(vmap_str(&srv.one("runs")["runs"], "id").contains(&run_id.as_str()));
    assert!(vmap_str(&srv.one("policies")["policies"], "id").contains(&policy_id.as_str()));

    let oneshot = with_goal(
        &format!("train --base {omni_id} --agent claude --generate-envs 2 --iterations 2 --no-wait"),
        "collect targets",
    );
    assert!(oneshot.len() == 2 && oneshot[0]["event"] == "generated_envs", "{oneshot:?}");
    assert!(varr(&oneshot[0]["envs"]).len() == 2 && varr(&oneshot[1]["env_ids"]).len() == 2);
    assert!(vs(&oneshot[1]["id"]).starts_with("rlrun_"));

    let det_id = base_id("detect");
    let mixed = srv.lines(&format!(
        "train --base {det_id} --envs builtin:arena --agent codex --generate-envs 2 --no-wait"
    ));
    assert!(mixed.len() == 2 && mixed[0]["event"] == "generated_envs" && varr(&mixed[0]["envs"]).len() == 2);
    let mixed_ids = vstrs(&mixed[1]["env_ids"]);
    assert!(mixed_ids.len() == 3 && mixed_ids[0] == "builtin:arena");
}
