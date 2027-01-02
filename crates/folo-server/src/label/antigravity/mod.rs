//! Antigravity CLI (`agy`) as a labeling [`Agent`]: `agy acp`, one turn per call over ACP v1 JSON-RPC on stdio.
//!
//! Files: this one holds [`Antigravity`], its [`Agent`] implementation, and `agy models` parsing; `acp/` drives the
//! single-turn ACP v1 JSON-RPC session state machine; `process` owns the OS subprocess, bounded stdio threads, and
//! process-tree cleanup; `protocol` holds ACP config-option parsing, usage merging, and workspace isolation; `tests/`
//! holds unit and fake-subprocess tests.

mod acp;
mod process;
mod protocol;
#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::AtomicBool;

use folo_api::{LabelAgent, LabelAgentId, LabelEffort, LabelModel};

use super::agent::{
    Agent, AgentError, AgentReply, AgentRequest, CALL_TIMEOUT, Cli, Memo, PROBE_TIMEOUT, cli_hint, run,
};

const INSTALL: &str = "Install Antigravity CLI (https://antigravity.google/docs/getting-started) on the server's \
                       machine and sign in by running `agy` once";
const FALLBACK_MODELS: [(&str, &str); 5] = [
    ("gemini-4-neon", "Gemini 4 Neon"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-4-carbon", "Gemini 4 Carbon"),
    ("gemini-4-argon", "Gemini 4 Argon"),
    ("gemini-3.8-flash", "Gemini 3.8 Flash"),
];
const EFFORT_SUFFIXES: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

/// Antigravity CLI (`agy`, or the executable `FOLO_ANTIGRAVITY_BIN` names).
pub struct Antigravity {
    cli: Cli,
    catalog: Memo<Catalog>,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Catalog {
    path: Option<PathBuf>,
    version: String,
    models: Vec<LabelModel>,
}

impl Antigravity {
    /// The agent, looking for `agy` when it is first asked.
    pub const fn new() -> Antigravity {
        Antigravity { cli: Cli::new("agy", "FOLO_ANTIGRAVITY_BIN"), catalog: Memo::new() }
    }

    fn catalog(&self) -> Catalog {
        let Some((path, version)) = self.cli.found_pair() else { return Catalog::default() };
        self.catalog.get_where(
            |c| c.path.as_ref() == Some(&path) && c.version == version,
            || {
                let mut cmd = Command::new(&path);
                cmd.arg("models");
                let models = match run(cmd, None, PROBE_TIMEOUT, &AtomicBool::new(false)) {
                    Ok(out) if out.success => parse_models(&out.stdout),
                    _ => Vec::new(),
                };
                Catalog { path: Some(path.clone()), version: version.clone(), models }
            },
        )
    }
}

impl Default for Antigravity {
    fn default() -> Self {
        Antigravity::new()
    }
}

impl Agent for Antigravity {
    crate::util::delegate_methods! {
        fn id(&self) -> LabelAgentId => LabelAgentId::Antigravity;
        fn default_batch(&self) -> usize => 8;
        fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError> => process::run_acp(&self.cli.path()?, req, CALL_TIMEOUT);
    }

    fn info(&self) -> LabelAgent {
        let version = self.cli.version();
        let models = if version.is_some() { self.catalog().models } else { Vec::new() };
        self.cli.agent_info(
            self.id(),
            INSTALL,
            version,
            if models.is_empty() { fallback_models() } else { models },
            None,
            false,
        )
    }

    fn resolve_request(
        &self,
        model: Option<String>,
        effort: Option<LabelEffort>,
    ) -> Result<(Option<String>, LabelEffort), String> {
        if let Some(m) = model.as_deref()
            && let Some((base, suffix)) = split_effort_suffix(m)
        {
            let mapped = match suffix {
                "medium" => LabelEffort::Medium,
                "high" | "xhigh" | "max" => LabelEffort::High,
                _ => LabelEffort::Low,
            };
            if let Some(explicit) = effort
                && explicit != mapped
            {
                return Err(format!(
                    "model '{m}' already specifies effort '{suffix}', which conflicts with effort '{}': omit effort or pass the base model '{base}'",
                    explicit.as_str()
                ));
            }
            return Ok((model, mapped));
        }
        Ok((model, effort.unwrap_or(LabelEffort::Low)))
    }

    fn hint(&self, message: &str) -> Option<String> {
        cli_hint(
            message,
            &[
                "authenticat",
                "sign in",
                "login",
                "log in",
                "logged in",
                "unauthorized",
                "401",
                "api key",
                "oauth",
                "credentials",
            ],
            "run `agy` (or `agy acp --login`) in a terminal on the server's machine to sign in, then start again",
            None,
            &["limit", "quota", "credits", "resource_exhausted", "spend cap"],
            &["printed no reply", "exited before replying"],
            "run `agy -p hi` in a terminal on the server's machine to see why (a sign-in, a quota limit or an update it asks for)",
        )
    }
}

crate::util::delegate_methods! {
    fn fallback_models() -> Vec<LabelModel> => FALLBACK_MODELS.map(|(id, label)| LabelModel { id: id.into(), label: label.into(), fast: false }).to_vec();
}

pub(super) fn split_effort_suffix(slug: &str) -> Option<(&str, &'static str)> {
    let lower = slug.to_ascii_lowercase();
    EFFORT_SUFFIXES.into_iter().find_map(|suffix| {
        let pat_len = suffix.len() + 1;
        (lower.len() > pat_len && lower.ends_with(suffix) && lower.as_bytes()[lower.len() - pat_len] == b'-')
            .then(|| (&slug[..slug.len() - pat_len], suffix))
    })
}

fn strip_effort_label(label: &str) -> &str {
    let t = label.trim();
    if let Some(open) = t.rfind(" (")
        && let Some(inner) = t[open + 2..].strip_suffix(')')
        && EFFORT_SUFFIXES.iter().any(|e| inner.eq_ignore_ascii_case(e))
    {
        t[..open].trim_end()
    } else {
        t
    }
}

fn strip_ansi(s: &str) -> String {
    let (mut out, mut chars) = (String::with_capacity(s.len()), s.chars().peekable());
    while let Some(c) = chars.next() {
        if c != '\x1b' {
            out.push(c);
        } else {
            match chars.next() {
                Some('[') => {
                    chars.by_ref().find(|ch| ('@'..='~').contains(ch));
                }
                Some(']') => {
                    while let Some(ch) = chars.next() {
                        if ch == '\x07' || (ch == '\x1b' && chars.next_if_eq(&'\\').is_some()) {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn looks_like_model_slug(s: &str, tabular: bool, label: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty()
        || b.len() > 100
        || !b[0].is_ascii_alphabetic()
        || !b[b.len() - 1].is_ascii_alphanumeric()
        || !b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.' | b':' | b'/'))
    {
        return false;
    }
    const LOG_LEVELS: [&str; 8] = ["WARNING", "WARN", "ERROR", "ERR", "INFO", "DEBUG", "TRACE", "FATAL"];
    const STOP_SLUGS: [&str; 10] = [
        "sign-in",
        "log-in",
        "opt-in",
        "re-run",
        "rate-limit",
        "not-found",
        "non-zero",
        "no-auth",
        "pre-release",
        "model-id",
    ];
    let has_digit = b.iter().any(u8::is_ascii_digit);
    !((!has_digit && (!b.iter().any(|c| matches!(c, b'-' | b'_' | b'/')) || !tabular || label.is_empty()))
        || label
            .split_whitespace()
            .next()
            .is_some_and(|w| LOG_LEVELS.contains(&w.to_ascii_uppercase().trim_end_matches(':')))
        || STOP_SLUGS.contains(&s.to_ascii_lowercase().as_str()))
}

fn parse_models(stdout: &str) -> Vec<LabelModel> {
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for raw_line in stdout.lines() {
        let cleaned = strip_ansi(raw_line);
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (raw_slug, rest) = trimmed.split_at(trimmed.find(char::is_whitespace).unwrap_or(trimmed.len()));
        let (tabular, raw_label) = (rest.starts_with("  ") || rest.starts_with('\t'), rest.trim());
        if !looks_like_model_slug(raw_slug, tabular, raw_label)
            || raw_slug.to_ascii_lowercase().starts_with("gemini-pro-orchestrator")
        {
            continue;
        }
        let (base, label) = match split_effort_suffix(raw_slug) {
            Some((base, _)) => (base, strip_effort_label(raw_label)),
            None => (raw_slug, raw_label),
        };
        let id = base.to_string();
        if seen.insert(id.to_ascii_lowercase()) {
            out.push(LabelModel {
                label: if label.is_empty() { id.clone() } else { label.to_string() },
                id,
                fast: false,
            });
        }
    }
    out
}
