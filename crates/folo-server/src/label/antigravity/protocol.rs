//! ACP v1 protocol helpers, tool-isolation setup, model/effort/mode resolution, usage merging, and error extraction.

use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine;
use folo_api::{LabelEffort, LabelUsage};
use serde_json::{Value, json};

use super::split_effort_suffix;
use crate::label::agent::{AgentError, AgentRequest, Failure, user_home};

pub(super) const LABEL_AGENT_NAME: &str = "folo-labeler";
pub(super) const LABEL_CLI_DIR: &str = "folo-label";

const LABEL_AGENT_MD: &str = "---\nname: folo-labeler\ndescription: FOLO single-turn image labeler with native tools and customizations disabled.\nmainAgent: true\nsubagent: false\ntools:\n  - send_message\ncommandExecutionPolicy: \"off\"\ninheritMcp: false\ninheritCustomizations: false\n---\nDo not call any tools or read any files; every image is already attached inline. Reply with one JSON object and nothing else.\n";
const STRICT_SETTINGS_JSON: &str = r#"{
  "agentMode": "",
  "toolPermission": "strict",
  "allowNonWorkspaceAccess": false,
  "enableTerminalSandbox": true,
  "permissions": {
    "allow": [],
    "ask": [],
    "deny": [
      "read_file(*)",
      "write_file(*)",
      "command(*)",
      "unsandboxed(*)",
      "read_url(*)",
      "execute_url(*)",
      "download_url(*)",
      "mcp(*)"
    ]
  }
}
"#;
const RESTRICTED_MODES: &[&str] =
    &["strict", "default", "request-review", "request_review", "ask", "read-only", "read_only", "plan"];
const TOKEN_KEYS: [&[&str]; 5] = [
    &["inputTokens", "input_tokens"],
    &["cachedReadTokens", "cached_read_tokens", "cachedInputTokens", "cached_input_tokens"],
    &["outputTokens", "output_tokens"],
    &[
        "thoughtTokens",
        "thought_tokens",
        "thinkingTokens",
        "thinking_tokens",
        "reasoningOutputTokens",
        "reasoning_output_tokens",
    ],
    &["totalTokens", "total_tokens"],
];

static SETTINGS_LOCK: Mutex<()> = Mutex::new(());
static SETTINGS_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) struct Isolation {
    pub work: PathBuf,
    pub log_file: PathBuf,
}

pub(super) fn resolve_executable(path: &Path) -> PathBuf {
    let has_dir = path.components().count() > 1
        || matches!(path.components().next(), Some(Component::CurDir | Component::ParentDir));
    if path.is_absolute() || !has_dir {
        return path.to_path_buf();
    }
    abs_dir(path).unwrap_or_else(|_| path.to_path_buf())
}

pub(super) fn abs_dir(path: &Path) -> std::io::Result<PathBuf> {
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir()?.join(path) };
    let path = std::fs::canonicalize(&abs).unwrap_or(abs);
    #[cfg(windows)]
    if let Some(s) = path.to_str().and_then(|s| s.strip_prefix(r"\\?\")).filter(|s| !s.starts_with("UNC\\")) {
        return Ok(PathBuf::from(s));
    }
    Ok(path)
}

pub(super) fn prepare_isolation(scratch: &Path, home: Option<&Path>) -> Result<Isolation, AgentError> {
    let err = |what: &'static str| move |e: std::io::Error| AgentError::Unavailable(format!("{what}: {e}"));
    let work_raw = scratch.join("work");
    std::fs::create_dir_all(&work_raw).map_err(err("preparing Antigravity scratch workspace"))?;
    let work = abs_dir(&work_raw).map_err(err("resolving Antigravity scratch workspace"))?;
    let scratch_abs = abs_dir(scratch).map_err(err("resolving Antigravity scratch directory"))?;
    let agent_dir = work.join(".agents/agents").join(LABEL_AGENT_NAME);
    std::fs::create_dir_all(&agent_dir).map_err(err("preparing Antigravity restricted agent"))?;
    std::fs::write(agent_dir.join("agent.md"), LABEL_AGENT_MD)
        .map_err(err("writing Antigravity restricted agent"))?;
    let home_dir = home.map(Path::to_path_buf).or_else(user_home).ok_or_else(|| {
        AgentError::Unavailable(
            "cannot establish isolated Antigravity permissions: user home directory is unset".into(),
        )
    })?;
    write_strict_settings(&home_dir)?;
    Ok(Isolation { work, log_file: scratch_abs.join("agy-acp.log") })
}

fn write_strict_settings(home: &Path) -> Result<(), AgentError> {
    let _guard = SETTINGS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = home.join(".gemini/antigravity-cli").join(LABEL_CLI_DIR);
    std::fs::create_dir_all(&dir)
        .map_err(|e| AgentError::Unavailable(format!("creating isolated Antigravity settings dir: {e}")))?;
    let path = dir.join("settings.json");
    if std::fs::read_to_string(&path).is_ok_and(|s| {
        s == STRICT_SETTINGS_JSON
            || serde_json::from_str::<Value>(&s).is_ok_and(|v| {
                v == serde_json::from_str::<Value>(STRICT_SETTINGS_JSON).expect("strict settings JSON")
            })
    }) {
        return Ok(());
    }
    let tmp = dir.join(format!(
        "settings.{}.{}.tmp",
        std::process::id(),
        SETTINGS_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, STRICT_SETTINGS_JSON)
        .map_err(|e| AgentError::Unavailable(format!("writing isolated Antigravity settings: {e}")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(&path, STRICT_SETTINGS_JSON).map_err(|w| {
            AgentError::Unavailable(format!("saving isolated Antigravity settings ({e}; fallback: {w})"))
        })?;
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ConfigOption {
    pub id: String,
    pub category: Option<String>,
    pub current_value: Option<String>,
    pub values: Vec<(String, String)>,
}

impl ConfigOption {
    pub(super) fn is_current(&self, want: &str) -> bool {
        self.current_value.as_deref().is_some_and(|c| c.eq_ignore_ascii_case(want))
    }
}

pub(super) fn parse_config_options(list: Option<&Value>) -> Vec<ConfigOption> {
    list.and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let values = item["options"]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(|o| o["options"].as_array().map(Vec::as_slice).unwrap_or(std::slice::from_ref(o)))
                .filter_map(|e| {
                    Some((e["value"].as_str()?.into(), e["name"].as_str().or(e["value"].as_str())?.into()))
                })
                .collect();
            Some(ConfigOption {
                id: item["id"].as_str()?.into(),
                category: item["category"].as_str().map(str::to_string),
                current_value: item["currentValue"].as_str().map(str::to_string),
                values,
            })
        })
        .collect()
}

fn find_option<'a>(options: &'a [ConfigOption], cat: &str, ids: &[&str]) -> Option<&'a ConfigOption> {
    options
        .iter()
        .find(|o| o.category.as_deref() == Some(cat))
        .or_else(|| options.iter().find(|o| ids.iter().any(|id| o.id.eq_ignore_ascii_case(id))))
}

pub(super) fn is_effort_option(o: &ConfigOption) -> bool {
    o.category.as_deref() == Some("thought_level")
        || ["thought_level", "thinking_level", "effort"].iter().any(|id| o.id.eq_ignore_ascii_case(id))
}
pub(super) fn find_model_option(o: &[ConfigOption]) -> Option<&ConfigOption> {
    find_option(o, "model", &["model"])
}
pub(super) fn find_effort_option(o: &[ConfigOption]) -> Option<&ConfigOption> {
    find_option(o, "thought_level", &["thought_level", "thinking_level", "effort"])
}
pub(super) fn find_mode_option(o: &[ConfigOption]) -> Option<&ConfigOption> {
    find_option(o, "mode", &["mode"])
}

pub(super) fn is_restricted_mode(mode: &str) -> bool {
    RESTRICTED_MODES.contains(&mode.trim().to_ascii_lowercase().as_str())
}

pub(super) fn pick_safe_mode(values: &[(String, String)]) -> Option<String> {
    RESTRICTED_MODES
        .iter()
        .find_map(|p| values.iter().find(|(v, _)| v.trim().eq_ignore_ascii_case(p)).map(|(v, _)| v.clone()))
}

pub(super) fn match_option_value<'a>(values: &'a [(String, String)], q: &str) -> Option<&'a str> {
    values
        .iter()
        .find(|(v, _)| v == q)
        .or_else(|| values.iter().find(|(v, _)| v.eq_ignore_ascii_case(q)))
        .or_else(|| values.iter().find(|(_, n)| n.eq_ignore_ascii_case(q)))
        .map(|(v, _)| v.as_str())
}

pub(super) fn resolve_model_and_effort(
    requested_model: Option<&str>,
    req_effort: LabelEffort,
    model_opt: Option<&ConfigOption>,
    has_effort_opt: bool,
) -> (Option<String>, String) {
    let def = req_effort.as_str();
    let Some(raw) = requested_model.map(str::trim).filter(|m| !m.is_empty()) else {
        return (None, def.into());
    };
    let values = model_opt.map_or(&[][..], |o| o.values.as_slice());
    let split = split_effort_suffix(raw);
    let (m, e) = if !has_effort_opt
        && split.is_none()
        && let Some((v, s)) = find_suffixed(values, raw, def)
    {
        (v, s)
    } else if let Some(exact) = match_option_value(values, raw) {
        (exact, split.map_or(def, |(_, s)| s))
    } else if let Some((base, suffix)) = split {
        if let Some(m) = match_option_value(values, base) {
            (m, suffix)
        } else if let Some((v, s)) = find_suffixed(values, base, suffix) {
            (v, s)
        } else if values.is_empty() {
            (base, suffix)
        } else {
            (raw, def)
        }
    } else {
        find_suffixed(values, raw, def).unwrap_or((raw, def))
    };
    (Some(m.into()), e.into())
}

fn find_suffixed<'a>(
    values: &'a [(String, String)],
    base: &str,
    desired: &str,
) -> Option<(&'a str, &'a str)> {
    let mut fallback = None;
    for (v, _) in values {
        let Some((_, os)) = split_effort_suffix(v).filter(|(ob, _)| ob.eq_ignore_ascii_case(base)) else {
            continue;
        };
        if os.eq_ignore_ascii_case(desired) {
            return Some((v.as_str(), os));
        }
        if fallback.is_none() && suffix_matches_effort(os, desired) {
            fallback = Some((v.as_str(), os));
        }
    }
    fallback
}

pub(super) fn parse_legacy_models(models: &Value) -> Vec<(String, String)> {
    models["availableModels"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            Some((m["modelId"].as_str()?.into(), m["name"].as_str().or(m["modelId"].as_str())?.into()))
        })
        .collect()
}

pub(super) fn suffix_matches_effort(suffix: &str, desired: &str) -> bool {
    suffix.eq_ignore_ascii_case(desired)
        || (desired.eq_ignore_ascii_case("low") && suffix.eq_ignore_ascii_case("minimal"))
        || (desired.eq_ignore_ascii_case("minimal") && suffix.eq_ignore_ascii_case("low"))
}

pub(super) fn resolve_effort_value(desired: &str, opt: &ConfigOption) -> Result<String, String> {
    if opt.values.is_empty() {
        return Ok(desired.to_string());
    }
    let eq = match desired.to_ascii_lowercase().as_str() {
        "low" => Some("minimal"),
        "minimal" => Some("low"),
        _ => None,
    };
    if let Some(v) = match_option_value(&opt.values, desired)
        .or_else(|| eq.and_then(|c| match_option_value(&opt.values, c)))
    {
        return Ok(v.to_string());
    }
    let offered: Vec<&str> = opt.values.iter().map(|(v, _)| v.as_str()).collect();
    Err(format!(
        "`agy acp` does not offer reasoning effort `{desired}` for this model (available: {})",
        offered.join(", ")
    ))
}

#[derive(Default)]
pub(super) struct UsageTracker {
    tokens: [Option<u64>; 5],
    cost_usd: Option<f64>,
}

impl UsageTracker {
    pub(super) fn seen(&self) -> bool {
        self.tokens[..4].iter().any(Option::is_some) || self.cost_usd.is_some()
    }

    pub(super) fn observe_usage_update(&mut self, update: &Value) {
        self.observe_cost(&update["cost"]);
        self.observe_obj(update);
        if let Some(meta) = update.get("_meta") {
            self.observe_obj(meta);
            self.observe_meta_usage(meta);
        }
    }

    pub(super) fn observe_prompt_result(&mut self, result: &Value) {
        if let Some(u) = result.get("usage") {
            self.observe_obj(u);
        }
        self.observe_cost(&result["cost"]);
        if let Some(meta) = result.get("_meta") {
            self.observe_meta_usage(meta);
            self.observe_cost(&meta["cost"]);
        }
    }

    fn observe_meta_usage(&mut self, meta: &Value) {
        for obj in
            [meta.get("usage"), meta.get("antigravity").and_then(|a| a.get("usage"))].into_iter().flatten()
        {
            self.observe_obj(obj);
        }
    }

    fn observe_cost(&mut self, cost: &Value) {
        if cost["currency"].as_str().is_some_and(|c| c.eq_ignore_ascii_case("USD"))
            && let Some(a) = cost["amount"].as_f64().filter(|a| a.is_finite() && *a >= 0.0)
        {
            self.cost_usd = Some(a);
        }
    }

    fn observe_obj(&mut self, obj: &Value) {
        for (slot, keys) in self.tokens.iter_mut().zip(TOKEN_KEYS) {
            if let Some(v) = keys.iter().find_map(|k| obj[*k].as_u64()) {
                *slot = Some(v);
            }
        }
    }

    pub(super) fn to_usage(&self, calls: u64) -> LabelUsage {
        let seen = self.seen();
        if !seen && calls == 0 {
            return LabelUsage::default();
        }
        let [raw_in, raw_cached, raw_out, raw_thought] = [0, 1, 2, 3].map(|i| self.tokens[i].unwrap_or(0));
        let total_in = if raw_cached > raw_in { raw_in + raw_cached } else { raw_in };
        let total_out = match self.tokens[4] {
            Some(t) if raw_thought > 0 && raw_in + raw_out + raw_thought == t => raw_out + raw_thought,
            Some(t) if raw_in + raw_out == t => raw_out,
            _ => raw_out + raw_thought,
        };
        LabelUsage {
            calls: if seen { calls.max(1) } else { calls },
            input_tokens: total_in,
            cached_input_tokens: raw_cached.min(total_in),
            output_tokens: total_out,
            cost_usd: self.cost_usd,
        }
    }
}

pub(super) fn rpc_failure(err: &Value, used: LabelUsage) -> Failure {
    let mut message = err["message"].as_str().unwrap_or("ACP request failed").trim().to_string();
    let mut append = |part: &str| {
        let p = part.trim();
        if !p.is_empty() && !message.contains(p) {
            if !message.is_empty() {
                message.push_str(": ");
            }
            message.push_str(p);
        }
    };
    let mut status = None;
    if let Some(d) = err.get("data") {
        let de = &d["error"];
        for v in [
            &de["status"],
            &d["status"],
            &de["reason"],
            &d["reason"],
            d,
            &d["message"],
            &d["details"],
            &d["detail"],
            &de["message"],
        ] {
            if let Some(s) = v.as_str() {
                append(s);
            }
        }
        for item in [de["details"].as_array(), d["details"].as_array()].into_iter().flatten().flatten() {
            for k in ["reason", "message"] {
                if let Some(s) = item[k].as_str() {
                    append(s);
                }
            }
            for v in item["violations"].as_array().into_iter().flatten() {
                for k in ["quotaId", "quotaMetric", "description"] {
                    if let Some(s) = v[k].as_str() {
                        append(s);
                    }
                }
            }
            if let Some(delay) = item["retryDelay"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                append(&format!("retry after {delay}"));
            }
        }
        status =
            [&d["status"], &d["httpStatus"], &d["http_status"], &d["statusCode"], &de["code"], &d["code"]]
                .into_iter()
                .filter_map(Value::as_u64)
                .find(|c| (100..600).contains(c))
                .map(|c| c as u16);
    }
    Failure { message, status, used }
}

pub(super) fn reject_permission(id: &Value, params: &Value) -> Value {
    let outcome = params["options"]
        .as_array()
        .and_then(|opts| {
            opts.iter()
                .find(|o| matches!(o["kind"].as_str(), Some("reject_once" | "reject_always")))
                .and_then(|o| o["optionId"].as_str())
        })
        .map_or_else(
            || json!({ "outcome": "cancelled" }),
            |oid| json!({ "outcome": "selected", "optionId": oid }),
        );
    json!({ "jsonrpc": "2.0", "id": id, "result": { "outcome": outcome } })
}

pub(super) fn prompt_blocks(req: &AgentRequest<'_>, system_appended: bool) -> Vec<Value> {
    let lead = if system_appended {
        req.prompt.to_string()
    } else {
        format!(
            "{}\n\nDo not call any tools or read any files; every image is already attached inline. Reply with one JSON object and nothing else.\n\n{}",
            req.system, req.prompt
        )
    };
    let mut blocks = Vec::with_capacity(1 + req.images.len() * 2);
    blocks.push(json!({ "type": "text", "text": lead }));
    for (i, jpeg) in req.images.iter().enumerate() {
        blocks.push(json!({ "type": "text", "text": format!("Image {}:", i + 1) }));
        blocks.push(json!({ "type": "image", "mimeType": "image/jpeg", "data": base64::engine::general_purpose::STANDARD.encode(jpeg) }));
    }
    blocks
}
