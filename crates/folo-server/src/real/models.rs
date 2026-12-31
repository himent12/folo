//! Model catalog (run models, `<data dir>/models`, published weights) and `/eval` dataset resolution.

use axum::http::StatusCode;

use crate::error::{Error, Result};
use crate::models::{ModelRef, Models, model_of, require_detector};
use crate::runs::{DatasetRef, RunEntry, run_model_id};

use super::{RealStore, read_rw};

pub(super) fn cli_weights(m: &ModelRef) -> String {
    match m.model.source {
        Some(folo_api::ModelSource::Published) => m.model.id.clone(),
        _ => folo_api::json::path(&m.path),
    }
}

impl RealStore {
    fn run_models(&self) -> Vec<ModelRef> {
        self.runs
            .entries()
            .into_iter()
            .filter(|e| e.run().model_id.is_some())
            .flat_map(|e| [false, true].into_iter().filter_map(move |last| run_model(&self.models, &e, last)))
            .collect()
    }

    pub(super) fn all_models(&self) -> Vec<ModelRef> {
        let mut all = self.run_models();
        all.extend(self.models.scan());
        all.extend(self.models.published());
        all.sort_by(|a, b| b.model.created.cmp(&a.model.created).then_with(|| a.model.id.cmp(&b.model.id)));
        all
    }

    pub(super) fn model(&self, id: &str) -> Result<ModelRef> {
        let run = id
            .strip_prefix("m_")
            .map(|s| (format!("run_{}", s.strip_suffix("-last").unwrap_or(s)), s.ends_with("-last")));
        if let Some((r, last)) = run
            && let Ok(e) = self.runs.get(&r)
            && let Some(m) = run_model(&self.models, &e, last).filter(|m| m.model.id == id)
        {
            return Ok(m);
        }
        if let Some(p) = folo_api::weights::find(id) {
            return self.models.published_model(id).ok_or_else(|| self.published_not_found(p));
        }
        self.models.file_model(id).ok_or_else(|| Error::not_found("model", id))
    }

    /// Like [`RealStore::model`], for operations that only detection models have.
    pub(super) fn detector(&self, id: &str) -> Result<ModelRef> {
        let m = self.model(id)?;
        require_detector(&m.model)?;
        Ok(m)
    }

    fn published_not_found(&self, p: &folo_api::weights::Published) -> Error {
        let (message, hint) = match self.models.published_dir() {
            Some(dir) => (
                format!(
                    "published weights '{}' are not downloaded ({} does not exist)",
                    p.name,
                    folo_api::json::path(dir.join(p.asset))
                ),
                format!(
                    "run `folo weights pull {}` on the server's machine; it lists as model `{}` from then on, \
                     no restart needed",
                    p.name, p.name
                ),
            ),
            None => (
                format!("model '{}' does not exist (this server does not list published weights)", p.name),
                format!(
                    "copy the file `folo weights pull {}` downloads into <data dir>/models; list_models (MCP) or \
                     GET /api/models then lists it",
                    p.name
                ),
            ),
        };
        Error::new(StatusCode::NOT_FOUND, "model_not_found", message).hint(hint)
    }

    pub(super) fn eval_dataset(&self, m: &ModelRef) -> Result<(DatasetRef, Option<String>)> {
        if let Some(d) = &m.dataset {
            return match self.entry(&d.id).and_then(|e| Ok((self.dataset_ref(&e), self.fresh_index(&e)?))) {
                Ok((r, idx)) => Ok((r, Some(idx.fingerprint.hash.clone()))),
                Err(e) if !std::path::Path::new(&d.path).exists() => {
                    Err(if e.body.code == "path_not_found" { e } else { run_dataset_gone(d) })
                }
                Err(_) => Ok((d.clone(), None)),
            };
        }
        let list = read_rw(&self.entries).list.clone();
        for e in list {
            if let Ok(idx) = self.fresh_index(&e)
                && idx.classes == m.model.classes
            {
                return Ok((self.dataset_ref(&e), Some(idx.fingerprint.hash.clone())));
            }
        }
        Err(no_matching_dataset(&m.model.classes))
    }
}

fn run_dataset_gone(d: &DatasetRef) -> Error {
    let (name, path) = (&d.name, folo_data::paths::shown(&d.path));
    Error::new(
        StatusCode::NOT_FOUND,
        "path_not_found",
        format!("the folder of dataset '{name}' this model trained on is gone: '{path}' does not exist"),
    )
    .hint(
        "move the folder back (the model page evaluates it again), or validate it on another registered dataset \
         with POST /api/val",
    )
}

pub(crate) fn no_matching_dataset(classes: &[String]) -> Error {
    const SHOWN: usize = 4;
    let mut names = classes.iter().take(SHOWN).map(String::as_str).collect::<Vec<_>>().join(", ");
    if classes.len() > SHOWN {
        names.push_str(", …");
    }
    let what = if classes.len() == 1 { "class".to_string() } else { format!("{} classes", classes.len()) };
    Error::new(
        StatusCode::NOT_FOUND,
        "no_matching_dataset",
        format!("no registered dataset has this model's {what} ({names})"),
    )
    .hint("register a dataset with exactly these classes, in this order, to evaluate it")
}

fn run_model(models: &Models, e: &RunEntry, last: bool) -> Option<ModelRef> {
    let (suffix, file) = if last { ("last", "last.folo") } else { ("best", "best.folo") };
    let path = e.dir().join("weights").join(file);
    if !path.is_file() {
        return None;
    }
    let run = e.run();
    match models.meta(&path) {
        Ok(meta) => {
            let metrics = if last { e.last_metrics() } else { meta.metrics };
            let model = model_of(
                run_model_id(&run.id, last),
                format!("{}-{suffix}", run.name),
                &meta,
                Some(run.id.clone()),
                metrics,
            );
            Some(ModelRef::new(model, path, Some(e.dataset())).with_arch_name(meta.arch_name.clone()))
        }
        Err(err) => {
            models.warn_skipped(&path, &err);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_matching_dataset_names_a_few_classes_not_all() {
        let coco: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
        let e = no_matching_dataset(&coco);
        assert_eq!((e.status, e.body.code.as_str()), (StatusCode::NOT_FOUND, "no_matching_dataset"));
        assert_eq!(e.body.message, "no registered dataset has this model's 80 classes (c0, c1, c2, c3, …)");
        assert!(!e.body.hint.unwrap().contains("c4"));
        assert_eq!(
            no_matching_dataset(&["person".to_string()]).body.message,
            "no registered dataset has this model's class (person)"
        );
    }
}
