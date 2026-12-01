//! Parsing `codex exec --json` stdout events and token usage.

use folo_api::LabelUsage;
use serde_json::Value;

use super::super::agent::{AgentError, AgentReply, Failure, Output, last_line};

pub(in crate::label) fn parse(out: &Output) -> Result<AgentReply, AgentError> {
    let (mut text, mut failure, mut usage) = (None, None, None);
    for event in out.stdout.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
        match event["type"].as_str() {
            Some("item.completed") if event["item"]["type"] == "agent_message" => {
                text = event["item"]["text"].as_str().map(str::to_string);
            }
            Some("turn.completed") => usage = Some(turn_usage(&event)),
            Some("turn.failed") => failure = event["error"]["message"].as_str().map(str::to_string),
            Some("error") => failure = event["message"].as_str().map(str::to_string),
            _ => {}
        }
    }
    let (Some(text), Some(usage)) = (text, usage) else {
        let used = usage.unwrap_or_default();
        let why = failure.or_else(|| {
            (!out.success).then(|| last_line(&out.stderr).or_else(|| last_line(&out.stdout))).flatten()
        });
        return Err(match why {
            Some(why) => AgentError::Failed(Failure { used, ..Failure::new(why) }),
            None if usage.is_some() => {
                AgentError::Failed(Failure { used, ..Failure::new("`codex` printed no reply") })
            }
            None => AgentError::Unavailable("`codex` printed no reply".into()),
        });
    };
    Ok(AgentReply { text, usage })
}

pub(super) fn usage_of(stdout: &str) -> Option<LabelUsage> {
    stdout
        .lines()
        .rev()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .find(|e| e["type"] == "turn.completed")
        .map(|e| turn_usage(&e))
}

fn turn_usage(event: &Value) -> LabelUsage {
    let tok = |k: &str| event["usage"][k].as_u64().unwrap_or(0);
    LabelUsage {
        calls: 1,
        input_tokens: tok("input_tokens"),
        cached_input_tokens: tok("cached_input_tokens"),
        output_tokens: tok("output_tokens"),
        cost_usd: None,
    }
}
