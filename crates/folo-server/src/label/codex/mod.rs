//! Codex as a labeling [`Agent`]: `codex exec`, one turn per call.
//!
//! Files: this one holds [`Codex`], its [`Agent`] implementation, scratch file layout, and `codex exec` command
//! builder; `catalog` reads `codex debug models`, checks `config.toml` conflicts, and strips tool entries into the
//! lean catalog; `parse` reads `codex exec --json` events and token usage; `tests` holds unit tests.

mod catalog;
pub(in crate::label) mod parse;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use folo_api::{LabelAgent, LabelAgentId};

use self::catalog::{Catalog, codex_home, config_conflict, refused_catalog};
use self::parse::{parse, usage_of};
use super::agent::{
    Agent, AgentError, AgentReply, AgentRequest, CALL_TIMEOUT, Cli, Memo, Output, PROBE_TIMEOUT, cli_hint,
    last_line, run, run_kept,
};

const INSTALL: &str = "Install Codex (https://developers.openai.com/codex/cli) on the server's machine and sign in with `codex login`";
const FEATURES_OFF: [&str; 14] = [
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "multi_agent",
    "image_generation",
    "view_image",
    "goals",
    "browser_use",
    "computer_use",
    "skill_search",
    "sleep_tool",
    "tool_suggest",
    "hooks",
];
const CONFIG: [&str; 7] = [
    "web_search='disabled'",
    "include_environment_context=false",
    "include_permissions_instructions=false",
    "include_collaboration_mode_instructions=false",
    "skills.include_instructions=false",
    "agents.enabled=false",
    "tools.experimental_request_user_input.enabled=false",
];
pub(super) const FAST_TIER: &str = "priority";
const PROVIDER: &str = "model_provider='openai'";
pub(super) const COSTS_MORE: &str =
    "calls go without FOLO's lean model catalog and cost about 7800 more input tokens each";

/// Codex (`codex`, or the executable `FOLO_CODEX_BIN` names).
pub struct Codex {
    cli: Cli,
    catalog: Memo<Catalog>,
    lean_refused: Mutex<BTreeSet<String>>,
}

impl Codex {
    /// The agent, looking for `codex` when it is first asked.
    pub const fn new() -> Codex {
        Codex {
            cli: Cli::new("codex", "FOLO_CODEX_BIN"),
            catalog: Memo::new(),
            lean_refused: Mutex::new(BTreeSet::new()),
        }
    }

    fn catalog(&self) -> Catalog {
        let Some((path, version)) = self.cli.found_pair() else { return Catalog::default() };
        self.catalog.get_where(
            |c| c.path.as_ref() == Some(&path) && c.version == version,
            || {
                let mut cmd = Command::new(&path);
                cmd.args(["debug", "models", "-c", PROVIDER]);
                let catalog = match run(cmd, None, PROBE_TIMEOUT, &AtomicBool::new(false)) {
                    Ok(out) if out.success => {
                        let conflict = codex_home().and_then(|h| config_conflict(&h.join("config.toml")));
                        Catalog::read(&out.stdout, conflict.as_deref())
                    }
                    Ok(out) => Catalog::unread(&format!(
                        "`codex debug models` failed ({})",
                        last_line(&out.stderr).or_else(|| last_line(&out.stdout)).unwrap_or_default()
                    )),
                    Err(_) => Catalog::unread("`codex debug models` did not run"),
                };
                Catalog { version: version.clone(), path: Some(path.clone()), ..catalog }
            },
        )
    }

    crate::util::delegate_methods! {
        fn refused(&self, catalog: &Catalog) -> bool => self.lean_refused.lock().unwrap().contains(&catalog.version);
    }

    fn refuse(&self, catalog: &Catalog) {
        self.lean_refused.lock().unwrap().insert(catalog.version.clone());
        self.cli.forget_version(&catalog.version);
        self.catalog.forget_if(|held| held.version == catalog.version && held.path == catalog.path);
    }

    fn call(&self, path: &Path, req: &AgentRequest<'_>, catalog: Option<&str>) -> Result<Output, AgentError> {
        let files = Files::write(req, catalog)
            .map_err(|e| AgentError::Unavailable(format!("preparing the call: {e}")))?;
        run_kept(command(path, req, &files), Some(req.prompt.as_bytes().to_vec()), CALL_TIMEOUT, req.cancel)
            .map_err(|killed| {
                let (e, out) = *killed;
                e.with_used(usage_of(&out.stdout).unwrap_or_default())
            })
    }
}

crate::util::delegate_methods! {
    fn toml_string(s: &str) -> String => if s.contains('\'') { format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")) } else { format!("'{s}'") };
}

fn with_lean_fallback(
    catalog: Option<&str>,
    refuse: impl FnOnce(),
    call: impl FnMut(Option<&str>) -> Result<Output, AgentError>,
) -> Result<Output, AgentError> {
    let mut call = call;
    let out = call(catalog)?;
    if catalog.is_some() && refused_catalog(&out) {
        refuse();
        return call(None);
    }
    Ok(out)
}

impl Default for Codex {
    fn default() -> Self {
        Codex::new()
    }
}

impl Agent for Codex {
    crate::util::delegate_methods! {
        fn id(&self) -> LabelAgentId => LabelAgentId::Codex;
        fn default_batch(&self) -> usize => 8;
        fn image_side(&self) -> u32 => 768;
        fn check_fast(&self, model: Option<&str>) -> Result<(), String> => self.catalog().check_fast(model);
    }

    fn info(&self) -> LabelAgent {
        let version = self.cli.version();
        let catalog = if version.is_some() { self.catalog() } else { Catalog::default() };
        let fast = catalog.check_fast(None).is_ok();
        self.cli.agent_info(self.id(), INSTALL, version, catalog.models, None, fast)
    }

    fn notice(&self) -> Option<String> {
        let catalog = self.catalog();
        if self.refused(&catalog) {
            Some(format!("Codex {} refused FOLO's lean model catalog: {COSTS_MORE}", catalog.version))
        } else {
            catalog.no_lean
        }
    }

    fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError> {
        let catalog = self.catalog();
        let path = match &catalog.path {
            Some(p) => p.clone(),
            None => self.cli.path()?,
        };
        let fast = req.fast && catalog.read;
        if fast {
            catalog.check_fast(req.model).map_err(AgentError::Unavailable)?;
        }
        let req = &AgentRequest { fast, ..*req };
        let lean = catalog.lean.as_deref().map(String::as_str).filter(|_| !self.refused(&catalog));
        parse(&with_lean_fallback(lean, || self.refuse(&catalog), |lean| self.call(&path, req, lean))?)
    }

    fn hint(&self, message: &str) -> Option<String> {
        cli_hint(
            message,
            &["login", "log in", "logged in", "api key", "authenticat", "unauthorized", "401"],
            "run `codex login` in a terminal on the server's machine, then start again",
            None,
            &["limit", "quota", "credits", "spend cap"],
            &["printed no reply"],
            "run `codex exec hi` in a terminal on the server's machine to see why (a sign-in, a limit or an update it asks for)",
        )
    }
}

struct Files {
    work: PathBuf,
    instructions: PathBuf,
    schema: PathBuf,
    catalog: Option<PathBuf>,
    images: Vec<PathBuf>,
}

impl Files {
    fn write(req: &AgentRequest<'_>, catalog: Option<&str>) -> std::io::Result<Files> {
        let files = Files {
            work: req.scratch.join("work"),
            instructions: req.scratch.join("instructions.md"),
            schema: req.scratch.join("schema.json"),
            catalog: catalog.map(|_| req.scratch.join("models.json")),
            images: (1..=req.images.len()).map(|i| req.scratch.join(format!("{i}.jpg"))).collect(),
        };
        std::fs::create_dir_all(&files.work)?;
        std::fs::write(&files.instructions, req.system)?;
        std::fs::write(&files.schema, serde_json::to_vec(req.schema).expect("JSON values serialize"))?;
        if let (Some(path), Some(catalog)) = (&files.catalog, catalog) {
            std::fs::write(path, catalog)?;
        }
        for (path, jpeg) in files.images.iter().zip(req.images) {
            std::fs::write(path, jpeg)?;
        }
        Ok(files)
    }
}

fn command(path: &Path, req: &AgentRequest<'_>, files: &Files) -> Command {
    let mut cmd = Command::new(path);
    cmd.args([
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--sandbox",
        "read-only",
    ])
    .arg("-C")
    .arg(&files.work)
    .args([
        "-c",
        &format!("model_instructions_file={}", toml_string(&folo_api::json::path(&files.instructions))),
    ])
    .args(["-c", &format!("model_reasoning_effort='{}'", req.effort.as_str())])
    .args(CONFIG.iter().flat_map(|k| ["-c", k]))
    .args(FEATURES_OFF.iter().flat_map(|f| ["-c".to_string(), format!("features.{f}=false")]));
    if let Some(catalog) = &files.catalog {
        cmd.args(["-c", &format!("model_catalog_json={}", toml_string(&folo_api::json::path(catalog)))]);
    }
    if req.fast {
        cmd.args(["-c", &format!("service_tier='{FAST_TIER}'")]);
    }
    if let Some(model) = req.model {
        cmd.args(["--model", model]);
    }
    cmd.arg("--output-schema")
        .arg(&files.schema)
        .args(files.images.iter().flat_map(|img| [std::ffi::OsStr::new("--image"), img.as_os_str()]))
        .arg("-");
    cmd
}
