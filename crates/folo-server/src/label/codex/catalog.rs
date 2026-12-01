//! Codex model catalog parsing, `config.toml` conflict detection, and lean catalog stripping.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::LabelModel;
use serde_json::Value;

use super::super::agent::{Output, user_home};
use super::{COSTS_MORE, FAST_TIER};

const CATALOG_KEYS: [&str; 4] = ["model_catalog_json", "profile", "openai_base_url", "chatgpt_base_url"];

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Catalog {
    pub(super) version: String,
    pub(super) read: bool,
    pub(super) path: Option<PathBuf>,
    pub(super) models: Vec<LabelModel>,
    pub(super) default: Option<String>,
    pub(super) fast: Vec<String>,
    pub(super) lean: Option<Arc<String>>,
    pub(super) no_lean: Option<String>,
    pub(super) no_fast: Option<String>,
}

impl Catalog {
    pub(super) fn read(json: &str, conflict: Option<&str>) -> Catalog {
        let Ok(catalog) = serde_json::from_str::<Value>(json) else {
            return Catalog::unread("`codex debug models` printed no catalog FOLO can read");
        };
        let entries = catalog["models"].as_array().cloned().unwrap_or_default();
        let mut listed: Vec<&Value> = entries.iter().filter(|m| m["visibility"] == "list").collect();
        listed.sort_by_key(|m| m["priority"].as_u64().unwrap_or(u64::MAX));
        let fast: Vec<String> = if conflict.is_some() {
            Vec::new()
        } else {
            entries
                .iter()
                .filter(|m| {
                    m["service_tiers"].as_array().is_some_and(|t| t.iter().any(|t| t["id"] == FAST_TIER))
                })
                .filter_map(|m| m["slug"].as_str().map(str::to_string))
                .collect()
        };
        let models = listed
            .iter()
            .filter(|m| m["input_modalities"].as_array().is_some_and(|a| a.iter().any(|x| x == "image")))
            .filter_map(|m| {
                let id = m["slug"].as_str()?.to_string();
                let label = m["display_name"].as_str().unwrap_or(&id).to_string();
                let fast = fast.contains(&id);
                Some(LabelModel { id, label, fast })
            })
            .collect();
        let no_fast = conflict.map(|how| {
            format!("Codex's config.toml {how}, so FOLO cannot tell which models offer Fast to its calls")
        });
        let (lean, no_lean) = match conflict {
            Some(how) => (
                None,
                Some(format!(
                    "Codex's config.toml {how}, so the model catalog FOLO reads may not be the one its calls use: \
                     {COSTS_MORE}"
                )),
            ),
            None => match lean_catalog(json) {
                Some(lean) => (Some(Arc::new(lean)), None),
                None => (None, Some(format!("`codex debug models` printed no model catalog: {COSTS_MORE}"))),
            },
        };
        Catalog {
            version: String::new(),
            read: catalog["models"].is_array(),
            path: None,
            models,
            default: listed.first().and_then(|m| m["slug"].as_str().map(str::to_string)),
            fast,
            lean,
            no_lean,
            no_fast,
        }
    }

    pub(super) fn unread(why: &str) -> Catalog {
        Catalog { no_lean: Some(format!("{why}: {COSTS_MORE}")), ..Catalog::default() }
    }

    pub(super) fn check_fast(&self, model: Option<&str>) -> Result<(), String> {
        if let Some(why) = &self.no_fast {
            return Err(why.clone());
        }
        match model.or(self.default.as_deref()) {
            Some(model) if self.fast.iter().any(|m| m == model) => Ok(()),
            Some(model) => Err(format!("Codex's model catalog lists no faster service tier for {model}")),
            None => Err(
                "Codex's model catalog could not be read, so FOLO cannot tell whether the model offers a \
                 faster service tier"
                    .into(),
            ),
        }
    }
}

pub(super) fn codex_home() -> Option<PathBuf> {
    std::env::var_os("CODEX_HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .or_else(|| user_home().map(|h| h.join(".codex")))
}

pub(super) fn config_conflict(path: &Path) -> Option<String> {
    match std::fs::read_to_string(path) {
        Ok(config) => catalog_conflict(&config),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => Some(format!("cannot be read ({e})")),
    }
}

pub(super) fn catalog_conflict(config: &str) -> Option<String> {
    match config.parse::<toml::Table>() {
        Ok(table) => CATALOG_KEYS.iter().find(|k| table.contains_key(**k)).map(|k| format!("sets `{k}`")),
        Err(_) => Some("cannot be read as TOML".into()),
    }
}

pub(super) fn refused_catalog(out: &Output) -> bool {
    let started =
        out.stdout.lines().any(|l| serde_json::from_str::<Value>(l).is_ok_and(|v| v["type"].is_string()));
    !out.success && !started && format!("{}{}", out.stderr, out.stdout).contains("model_catalog_json")
}

pub(super) fn lean_catalog(json: &str) -> Option<String> {
    let mut catalog: Value = serde_json::from_str(json).ok()?;
    for model in catalog.get_mut("models")?.as_array_mut()?.iter_mut().filter_map(Value::as_object_mut) {
        for (key, lean) in [
            ("tool_mode", Value::from("direct")),
            ("experimental_supported_tools", Value::Array(Vec::new())),
            ("apply_patch_tool_type", Value::Null),
        ] {
            if let Some(v) = model.get_mut(key) {
                *v = lean;
            }
        }
    }
    serde_json::to_string(&catalog).ok()
}
