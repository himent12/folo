//! Claude Code as a labeling [`Agent`]: `claude -p`, one request per call.

use std::path::Path;
use std::process::Command;

use base64::Engine;
use folo_api::{LabelAgent, LabelAgentId, LabelModel, LabelUsage};
use serde_json::{Value, json};

use super::agent::{
    Agent, AgentError, AgentReply, AgentRequest, CALL_TIMEOUT, Cli, Failure, Killed, Output, cli_hint,
    last_line, run_kept,
};

const DEFAULT_MODEL: &str = "haiku";
const MODELS: [(&str, &str); 3] = [("haiku", "Haiku"), ("sonnet", "Sonnet"), ("opus", "Opus")];
const INSTALL: &str = "Install Claude Code (https://claude.com/claude-code) on the server's machine and sign in by running `claude` once";
const ENV: [(&str, &str); 3] = [
    ("DISABLE_PROMPT_CACHING", "1"),
    ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ("CLAUDE_CODE_DISABLE_ADVISOR_TOOL", "1"),
];

/// Claude Code (`claude`, or the executable `FOLO_CLAUDE_BIN` names).
pub struct ClaudeCode {
    cli: Cli,
}

impl ClaudeCode {
    /// The agent, looking for `claude` when it is first asked.
    pub const fn new() -> ClaudeCode {
        ClaudeCode { cli: Cli::new("claude", "FOLO_CLAUDE_BIN") }
    }
}

impl Default for ClaudeCode {
    fn default() -> Self {
        ClaudeCode::new()
    }
}

impl Agent for ClaudeCode {
    fn id(&self) -> LabelAgentId {
        LabelAgentId::Claude
    }

    fn info(&self) -> LabelAgent {
        let models =
            MODELS.map(|(id, l)| LabelModel { id: id.into(), label: l.into(), fast: false }).to_vec();
        self.cli.agent_info(self.id(), INSTALL, self.cli.version(), models, Some(DEFAULT_MODEL.into()), false)
    }

    fn default_batch(&self) -> usize {
        4
    }

    fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError> {
        ended(run_kept(command(&self.cli.path()?, req), Some(stdin(req)), CALL_TIMEOUT, req.cancel))
    }

    fn hint(&self, message: &str) -> Option<String> {
        cli_hint(
            message,
            &["/login", "log in", "api key", "authenticat", "unauthorized", "oauth"],
            "run `claude` in a terminal on the server's machine and sign in, then start again",
            Some(("unknown option", "update Claude Code (`claude update`): FOLO needs version 2.1 or newer")),
            &["limit"],
            &["printed no result"],
            "run `claude -p hi` in a terminal on the server's machine to see why (a sign-in, a limit or an update it asks for)",
        )
    }
}

fn command(path: &Path, req: &AgentRequest<'_>) -> Command {
    let mut cmd = Command::new(path);
    cmd.current_dir(req.scratch)
        .args([
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--system-prompt",
            req.system,
            "--tools",
            "",
            "--strict-mcp-config",
            "--safe-mode",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--effort",
            req.effort.as_str(),
        ])
        .envs(ENV);
    if let Some(model) = req.model {
        cmd.args(["--model", model]);
    }
    cmd
}

fn stdin(req: &AgentRequest<'_>) -> Vec<u8> {
    let mut content = vec![json!({ "type": "text", "text": req.prompt })];
    for (i, jpeg) in req.images.iter().enumerate() {
        content.push(json!({ "type": "text", "text": format!("Image {}:", i + 1) }));
        content.push(json!({ "type": "image", "source": { "type": "base64", "media_type": "image/jpeg", "data": base64::engine::general_purpose::STANDARD.encode(jpeg) } }));
    }
    let mut line =
        serde_json::to_vec(&json!({ "type": "user", "message": { "role": "user", "content": content } }))
            .expect("JSON values serialize");
    line.push(b'\n');
    line
}

fn find_result(stdout: &str) -> Option<Value> {
    stdout.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).find(|v| v["type"] == "result")
}

fn parse(out: &Output) -> Result<AgentReply, AgentError> {
    let Some(result) = find_result(&out.stdout) else {
        return Err(match last_line(&out.stderr).or_else(|| last_line(&out.stdout)) {
            Some(why) if !out.success => AgentError::failed(why),
            _ => AgentError::Unavailable("`claude` printed no result".into()),
        });
    };
    let usage = usage_of(&result);
    if result["is_error"].as_bool().unwrap_or(!out.success) {
        let status = result["api_error_status"].as_u64().and_then(|s| u16::try_from(s).ok());
        return Err(AgentError::Failed(Failure { message: error_message(&result), status, used: usage }));
    }
    Ok(AgentReply { text: result["result"].as_str().unwrap_or_default().into(), usage })
}

fn ended(run: Result<Output, Killed>) -> Result<AgentReply, AgentError> {
    match run {
        Ok(out) => parse(&out),
        Err(killed) => {
            let (e, out) = *killed;
            Err(e.with_used(find_result(&out.stdout).as_ref().map(usage_of).unwrap_or_default()))
        }
    }
}

fn usage_of(result: &Value) -> LabelUsage {
    let tok = |k: &str| result["usage"][k].as_u64().unwrap_or(0);
    let cached = tok("cache_read_input_tokens");
    let usage = LabelUsage {
        calls: 1,
        input_tokens: tok("input_tokens") + tok("cache_creation_input_tokens") + cached,
        cached_input_tokens: cached,
        output_tokens: tok("output_tokens"),
        cost_usd: result["total_cost_usd"].as_f64(),
    };
    let paid = usage.input_tokens + usage.output_tokens > 0 || usage.cost_usd.is_some_and(|c| c > 0.0);
    if result["is_error"].as_bool() == Some(true) && !paid { LabelUsage::default() } else { usage }
}

fn error_message(result: &Value) -> String {
    fn add(parts: &mut Vec<String>, part: &str) {
        let p = part.trim();
        if !p.is_empty() && !parts.iter().any(|x| x.contains(p)) {
            parts.push(p.into());
        }
    }
    let mut parts = Vec::new();
    add(&mut parts, result["result"].as_str().unwrap_or_default());
    for err in result["errors"].as_array().into_iter().flatten() {
        match err {
            Value::String(s) => add(&mut parts, s),
            other => {
                add(&mut parts, &other["message"].as_str().map_or_else(|| other.to_string(), str::to_string))
            }
        }
    }
    match &result["api_error"] {
        Value::String(s) => add(&mut parts, s),
        Value::Object(_) => add(&mut parts, result["api_error"]["message"].as_str().unwrap_or_default()),
        _ => {}
    }
    if parts.is_empty()
        && let Some(status) = result["api_error_status"].as_u64()
    {
        let kind =
            result["api_error_type"].as_str().or(result["api_error_code"].as_str()).unwrap_or_default();
        add(&mut parts, &format!("API Error: {status} {kind}"));
    }
    if parts.is_empty() {
        let why = match result["subtype"].as_str() {
            Some(sub) if sub != "success" => format!("Claude Code reported an error ({sub})"),
            _ => "Claude Code reported an error".into(),
        };
        add(&mut parts, &why);
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use folo_api::LabelEffort;
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::label::agent::{BUSY, PRINT_AND_HANG, cancel_when, output, shell};

    const SUCCESS: &str = r#"{"type":"system","subtype":"init","tools":[],"mcp_servers":[],"model":"claude-haiku-5-5"}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"{\"images\":[]}"}]}}
{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"{\"images\":[{\"image\":1,\"boxes\":[]}]}","total_cost_usd":0.001055,"usage":{"input_tokens":2,"cache_creation_input_tokens":826,"cache_read_input_tokens":1084,"output_tokens":827}}"#;

    fn parse_failed(fields: &str) -> Failure {
        let s = format!("{{\"type\":\"system\",\"subtype\":\"init\"}}\n{{\"type\":\"result\",{fields}}}\n");
        let AgentError::Failed(f) = parse(&output(&s, "", false)).unwrap_err() else { panic!() };
        f
    }

    #[test]
    fn claude_parse_hints_kill_usage_and_command() {
        let reply = parse(&output(SUCCESS, "", true)).unwrap();
        let want_u = LabelUsage {
            calls: 1,
            input_tokens: 1912,
            cached_input_tokens: 1084,
            output_tokens: 827,
            cost_usd: Some(0.001055),
        };
        assert_eq!((reply.text.as_str(), reply.usage), (r#"{"images":[{"image":1,"boxes":[]}]}"#, want_u));

        let f = parse_failed(
            r#""subtype":"success","is_error":true,"result":"There's an issue with the selected model (nope).","usage":{}"#,
        );
        assert!(f.message.starts_with("There's an issue") && f.used == LabelUsage::default());
        let cc = ClaudeCode::new();
        let limit = "You've hit your session limit · resets 3pm (Europe/Berlin)";
        for (msg, needle) in [
            (f.message.as_str(), "another model"),
            ("Invalid API key · Please run /login", "sign in"),
            (limit, "usage limit was reached (resets 3pm (Europe/Berlin)): start again then"),
            ("Opus is experiencing high load, please use /model to switch to Sonnet", BUSY),
            ("error: unknown option '--safe-mode'", "update"),
        ] {
            assert!(cc.hint(msg).unwrap().contains(needle), "{msg}");
        }

        let api_err = r#"API Error: 503 {"type":"error","error":{"type":"api_error","message":"upstream connect error"}}"#;
        let f503 = parse_failed(&format!(
            r#""subtype":"error_during_execution","is_error":true,"total_cost_usd":0.0004,"usage":{{"input_tokens":1200,"output_tokens":0}},"errors":[{}]"#,
            serde_json::to_string(api_err).unwrap()
        ));
        assert!(f503.message.starts_with("API Error: 503") && f503.is_transient());
        assert_eq!(cc.hint(&f503.message).as_deref(), Some(BUSY));
        assert_eq!((f503.used.calls, f503.used.input_tokens, f503.used.cost_usd), (1, 1200, Some(0.0004)));

        let f_lim = format!(
            r#""subtype":"error_during_execution","is_error":true,"api_error_status":429,"usage":{{}},"errors":["{limit}"]"#
        );
        let c529 = r#""subtype":"success","is_error":true,"result":"","api_error_status":529,"api_error_type":"overloaded_error","usage":{}"#;
        let c503 = r#""subtype":"error_during_execution","is_error":true,"api_error_status":503,"usage":{},"errors":["upstream failed after processing 503 tokens"]"#;
        let c400 = r#""subtype":"error_during_execution","is_error":true,"api_error_status":400,"usage":{},"errors":["API Error: 503 Service Unavailable"]"#;
        for (fields, msg, st, tr) in [
            (c529, "API Error: 529 overloaded_error", Some(529), true),
            (c503, "upstream failed after processing 503 tokens", Some(503), true),
            (c400, "API Error: 503 Service Unavailable", Some(400), false),
            (f_lim.as_str(), limit, Some(429), false),
            (
                r#""subtype":"error_max_turns","is_error":true"#,
                "Claude Code reported an error (error_max_turns)",
                None,
                false,
            ),
        ] {
            let f = parse_failed(fields);
            assert_eq!(
                (f.message.as_str(), f.status, f.is_transient(), f.used),
                (msg, st, tr, Default::default())
            );
        }

        let unk = "error: unknown option '--safe-mode'";
        assert_eq!(parse(&output("", &format!("{unk}\n"), false)).unwrap_err(), AgentError::failed(unk));
        let AgentError::Unavailable(msg) = parse(&output("not json\n", "", true)).unwrap_err() else {
            panic!()
        };
        assert!(cc.hint(&msg).unwrap().contains("`claude -p hi`"));

        let dir = folo_test_support::TestDir::new("label-claude-hung");
        std::fs::write(dir.path().join("out.txt"), format!("{SUCCESS}\n")).unwrap();
        let mut cmd = shell(PRINT_AND_HANG);
        cmd.current_dir(dir.path());
        let cancel = cancel_when(dir.path().join("printed"));
        let killed = run_kept(cmd, None, std::time::Duration::from_secs(90), &cancel);
        let AgentError::Cancelled(u) = ended(killed).unwrap_err() else { panic!() };
        assert_eq!((u.calls, u.input_tokens, u.output_tokens), (1, 1912, 827));
        let empty = Err(Box::new((AgentError::Cancelled(Default::default()), output("", "", false))));
        assert_eq!(ended(empty).unwrap_err(), AgentError::Cancelled(Default::default()));

        let (schema, cancel) = (json!({}), AtomicBool::new(false));
        let imgs = [vec![0xff, 0xd8, 0xff], vec![1, 2, 3]];
        let req = crate::label::agent::test_req(
            Path::new("."),
            &imgs,
            Some("haiku"),
            LabelEffort::Medium,
            &schema,
            &cancel,
        );
        let cmd = command(Path::new("claude"), &req);
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        for flag in [
            "-p",
            "--strict-mcp-config",
            "--safe-mode",
            "--disable-slash-commands",
            "--no-session-persistence",
        ] {
            assert!(args.iter().any(|a| a == flag));
        }
        let after = |f: &str| args[args.iter().position(|a| a == f).unwrap() + 1].as_str();
        assert_eq!(
            (after("--tools"), after("--system-prompt"), after("--model"), after("--effort")),
            ("", "label things", "haiku", "medium")
        );
        assert_eq!((after("--input-format"), after("--output-format")), ("stream-json", "stream-json"));
        assert!(args.iter().all(|a| !a.contains('\n')));
        let env: Vec<_> = cmd
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_string_lossy().into_owned(), v?.to_string_lossy().into_owned())))
            .collect();
        for var in [
            "DISABLE_PROMPT_CACHING",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
            "CLAUDE_CODE_DISABLE_ADVISOR_TOOL",
        ] {
            assert!(env.contains(&(var.into(), "1".into())), "{var} missing from {env:?}");
        }
        let line = stdin(&req);
        let c =
            serde_json::from_slice::<Value>(&line).unwrap()["message"]["content"].as_array().unwrap().clone();
        assert_eq!(
            (line.last(), c.len(), c[0]["text"].as_str(), c[3]["text"].as_str()),
            (Some(&b'\n'), 5, Some("Classes: car"), Some("Image 2:"))
        );
        assert_eq!(
            (c[4]["source"]["data"].as_str(), c[2]["source"]["media_type"].as_str()),
            (Some("AQID"), Some("image/jpeg"))
        );
    }
}
